"""以色塊、假辨識器與暫存資料庫驗證三分判定和人工複核。"""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import tempfile
import threading
import unittest
import zipfile
from contextlib import asynccontextmanager, closing
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import uvicorn

import server
import test_face_export
from engine import compute_hit_and_review_segments, compute_segments_from_tracks
from face_exclusions import SegmentDecision, SegmentDecisionStore, classify_segments, partition_segments
from test_face_export import FakeRecognizer, OTHER, OWNER, picture, png_bytes
from test_fingerprint_self_test import _free_port, _http_request, _multipart_body


class ReviewRecognizer(FakeRecognizer):
    def detect_and_embed(self, *args, **kwargs):
        faces = super().detect_and_embed(*args, **kwargs)
        for face in faces:
            if np.argmax(face.emb) == 0:
                face.emb = np.array([1.0, 0.0], dtype=np.float32)
            else:
                face.emb = np.array([0.24, np.sqrt(1 - 0.24**2)], dtype=np.float32)
        return faces


def synthetic_review_video(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("無法產生測試影片")
    frames = [
        np.asarray(picture(*faces))[:, :, ::-1].copy()
        for faces in ([(OWNER, 100)], [], [(OTHER, 300)])
    ]
    try:
        for index in [0] * 20 + [1] * 17 + [2] * 20 + [1] * 17 + [2] * 20:
            writer.write(frames[index])
    finally:
        writer.release()


def synthetic_review_app(root):
    model_root = root / "model"
    (model_root / "models" / "buffalo_l").mkdir(parents=True, exist_ok=True)
    app = server.create_app(
        photos_dir=root / "empty-photos",
        model_root=model_root,
        prefer_coreml=False,
        tracker_path=root / "tracker.enc",
        self_test_dir=root / "self-test",
        self_test_config_path=root / "config.json",
        decision_path=root / "decisions.sqlite3",
    )
    lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def fake_recognizer_lifespan(instance):
        with mock.patch.object(server, "create_recognizer", lambda **_: ReviewRecognizer(model_root=model_root)):
            async with lifespan(instance):
                yield

    app.router.lifespan_context = fake_recognizer_lifespan
    return app


class ReviewVotingTests(unittest.TestCase):
    def test_same_vote_in_both_bands_with_minimum_length_and_disjoint_tracks(self):
        def track(*scores):
            return [
                {"t": i * 0.2, "sim": score, "frame_idx": i, "box": [1, 2, 3, 4]}
                for i, score in enumerate(scores)
            ]

        tracks = [
            track(.26, .21, .21, .22, .21, .21, .21, .21, .21, .21, .27),
            track(.26, .21, .21, .22, .21, .21, .21, .21, .21, .21, .21),
            track(.22, .21, .21),
            track(.219999, .21, .21),
            track(.99, .99),
        ]
        for threshold, hit_ids, review_ids in (
            (.26, [0, 0], [1, 2]),
            (.27, [], [0, 1, 2, 0]),
            (.23, [0, 0], [1, 2]),
            (.22, [0, 1, 2, 0], []),
            (.21, [0, 1, 2, 3], []),
        ):
            with self.subTest(threshold=threshold):
                hits, reviews, bands = compute_hit_and_review_segments(tracks, 4, 5, threshold, .31, .1)
                baseline = compute_segments_from_tracks(tracks, 4, 5, threshold, .31, .1)
                self.assertEqual((hits, bands), baseline)
                self.assertEqual([seg["track_id"] for seg in hits], hit_ids)
                self.assertEqual([seg["track_id"] for seg in reviews], review_ids)
        hits, reviews, _ = compute_hit_and_review_segments(tracks, 4, 5, .26, .31, .5)
        self.assertEqual((hits, reviews), ([], []))

    def test_overlap_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decisions.sqlite3"
            photo = frozenset({"photo-one", "photo-two"})
            exclusion = SegmentDecision("exclude", 2.0, 10.0, photo)
            SegmentDecisionStore(path).update("video-one", photo, {exclusion}, set())
            store = SegmentDecisionStore(path)
            matched = store.read("video-one", frozenset({"photo-two", "new-photo"}))
            self.assertEqual(matched, (exclusion,))
            self.assertEqual(store.read("video-one", frozenset({"new-photo"})), ())
            self.assertEqual(store.read("video-two", photo), ())
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        exactly_80 = {"track_id": 1, "start_s": 0.0, "end_s": 10.0}
        below_80 = {**exactly_80, "end_s": 10.01}
        different_track = {**exactly_80, "track_id": 2}
        job = {"segment_decisions": matched}
        self.assertEqual(partition_segments(job, [exactly_80, below_80]), ([below_80], [exactly_80]))
        job["decision_tracks"] = {exclusion: {1}}
        self.assertEqual(partition_segments(job, [exactly_80, different_track]), ([different_track], [exactly_80]))

    def test_confirmation_after_restart_leaves_ambiguous_faces_for_review(self):
        mark = SegmentDecision("confirm", 0, 5, frozenset({"shared"}))
        review = {"track_id": 1, "start_s": 0, "end_s": 5, "level": "review", "max_sim": .24}
        other = {**review, "track_id": 2}
        job = {"segment_decisions": (mark,)}
        self.assertEqual(classify_segments(job, [], [review, other]), ([], [review, other], []))
        job["decision_tracks"] = {mark: {1}}
        hits, pending, excluded = classify_segments(job, [], [review, other])
        self.assertEqual(hits[0]["level"], "confirmed")
        self.assertEqual((pending, excluded), ([other], []))
        job["decision_tracks"] = {mark: {1, 2}}
        hits, pending, excluded = classify_segments(job, [], [review, other])
        self.assertEqual([seg["level"] for seg in hits], ["confirmed", "confirmed"])
        self.assertEqual((pending, excluded), ([], []))


class ReviewIntegrationTests(unittest.TestCase):
    def test_review_export_and_decisions_survive_new_analysis_and_server_restart(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        path = self.root / "synthetic.mp4"
        synthetic_review_video(path)
        self.video = path.read_bytes()
        first_photo = png_bytes(picture((OWNER, 100)))
        second_photo = png_bytes(picture((OWNER, 120)))

        self.start_server()
        self.upload_reference(first_photo)
        job = self.analyze("file-before.mp4")
        self.assertEqual(len(job["result"]["segments"]), 1)
        early, late = job["result"]["review_segments"]
        self.assertLess(early["start_s"], late["start_s"])
        self.assertTrue(early["thumb_url"])
        self.assertEqual(_http_request(self.port, "GET", early["thumb_url"])[0], 200)
        path = f"/api/jobs/{job['job_id']}"

        # 上調與下降命中門檻，以及原本的 0.26 設定。
        lowered = self.post(path + "/rethreshold", {"suspect_thr": .22})
        self.assertEqual(len(lowered["result"]["segments"]), 3)
        self.assertEqual(lowered["result"]["review_segments"], [])
        raised = self.post(path + "/rethreshold", {"suspect_thr": .4})
        self.assertEqual(len(raised["result"]["review_segments"]), 2)
        job = self.post(path + "/rethreshold", {"suspect_thr": .26})
        self.assertEqual(len(job["result"]["segments"]), 1)
        self.assertEqual(len(job["result"]["review_segments"]), 2)

        with self.export(path + "/export", {}) as detailed:
            data = json.loads(detailed.read("result.json"))
            self.assertEqual((len(data["segments"]), len(data["review_segments"])), (1, 2))
            report = detailed.read("report.html").decode()
            self.assertIn("待人工複核（2 段）", report)
            self.assertEqual(report.count("data:image/jpeg;base64,"), 3)
        self.assert_complaint(1, 2, ["high"])

        review_path = path + "/segment-exclusions"
        early, late = job["result"]["review_segments"]
        self.post(review_path, {"segment_keys": [early["exclusion_key"]], "confirmed": True})
        self.assert_complaint(2, 1, ["high", "confirmed"])
        marked = self.post(review_path, {"segment_keys": [late["exclusion_key"]], "excluded": True})
        self.assertTrue(marked["result"]["review_segments"][0]["excluded"])
        self.assert_complaint(2, 0, ["high", "confirmed"])
        with self.export(path + "/export", {"include_frames": False}) as detailed:
            data = json.loads(detailed.read("result.json"))
            self.assertEqual((len(data["segments"]), data["excluded_segment_count"], data["review_segments"]), (2, 1, []))
            self.assertEqual(data["segments"][1]["level_label"], "已確認是我")

        reanalysis = self.post(path + "/reanalyze", {})
        self.assert_saved_decisions(self.wait_for_job(reanalysis))
        self.stop_server()
        self.start_server()
        self.upload_reference(second_photo)
        self.assert_complaint_after_analysis("file-after.mp4", 1, 2)
        self.upload_reference(first_photo, second_photo)
        job = self.analyze("file-renamed.mp4")
        self.assert_saved_decisions(job)

        decision_file = self.root / "decisions.sqlite3"
        with closing(sqlite3.connect(decision_file)) as connection:
            rows = connection.execute("SELECT * FROM decisions ORDER BY start_s").fetchall()
        self.assertEqual(len(rows), 2)
        for video_hash, kind, start, end, photos in rows:
            self.assertEqual(video_hash, hashlib.sha256(self.video).hexdigest())
            self.assertIn(kind, ("exclude", "confirm"))
            self.assertLess(start, end)
            self.assertEqual(json.loads(photos), [hashlib.sha256(first_photo).hexdigest()])

        review_path = f"/api/jobs/{job['job_id']}/segment-exclusions"
        excluded = job["result"]["review_segments"][0]
        self.post(review_path, {"segment_keys": [excluded["exclusion_key"]], "excluded": False})
        self.assert_complaint_after_analysis("file-renamed.mp4", 2, 1)

    def assert_saved_decisions(self, job):
        result = job["result"]
        self.assertEqual([seg["level"] for seg in result["segments"]], ["high", "confirmed"])
        self.assertEqual([seg["excluded"] for seg in result["review_segments"]], [True])

    def assert_complaint_after_analysis(self, filename, hits, pending):
        self.analyze(filename)
        self.assert_complaint(hits, pending, ["high"] if hits == 1 else ["high", "confirmed"])

    def start_server(self):
        self.port = _free_port()
        app = synthetic_review_app(self.root)
        self.web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.web.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.thread.join, 5)
        self.addCleanup(setattr, self.web, "should_exit", True)
        test_face_export.ReportExportTests.wait(lambda: self.web.started)
        test_face_export.ReportExportTests.wait(lambda: self.get("/api/status")["init_status"] == "ready")

    def stop_server(self):
        self.web.should_exit = True
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def get(self, path):
        status, _, raw = _http_request(self.port, "GET", path)
        self.assertEqual(status, 200, raw)
        return json.loads(raw)

    def post(self, path, body):
        if isinstance(body, list):
            raw, content_type = _multipart_body(body)
        else:
            raw = json.dumps(body).encode()
            content_type = "application/json"
        status, _, raw = _http_request(self.port, "POST", path, raw, {"Content-Type": content_type})
        self.assertEqual(status, 200, raw[:500])
        return json.loads(raw)

    def upload_reference(self, *photos):
        raw, content_type = _multipart_body([
            ("files", f"input-{i}.png", "image/png", photo) for i, photo in enumerate(photos)
        ])
        boundary = content_type.split("boundary=", 1)[1]
        raw = f'--{boundary}\r\nContent-Disposition: form-data; name="replace_default"\r\n\r\ntrue\r\n'.encode() + raw
        status, _, content = _http_request(self.port, "POST", "/api/template/upload", raw, {"Content-Type": content_type})
        self.assertEqual(status, 200, content)

    def analyze(self, filename):
        return self.wait_for_job(self.post("/api/analyze", [("video", filename, "video/mp4", self.video)]))

    def wait_for_job(self, job):
        path = f"/api/jobs/{job['job_id']}"
        test_face_export.ReportExportTests.wait(lambda: self.get(path)["status"] != "running")
        job = self.get(path)
        self.assertEqual(job["status"], "done", job)
        return job

    def export(self, path, body):
        status, _, raw = _http_request(
            self.port, "POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        self.assertEqual(status, 200, raw[:300])
        return zipfile.ZipFile(io.BytesIO(raw))

    def assert_complaint(self, hits, pending, levels):
        face = self.get("/api/complaint/summary")["face_match"]
        self.assertEqual((face["segment_count"], face["pending_review_count"]), (hits, pending))
        with self.export("/api/complaint/export", {"urls": "https://example.test/demo", "run_dns_lookup": False}) as pack:
            face = json.loads(pack.read("complaint_pack.json"))["face_match"]
            self.assertEqual([seg["level"] for seg in face["segments"]], levels)
