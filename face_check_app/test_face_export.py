"""參考照片逐張結果與詳細結果匯出測試。全部用程式合成圖與假辨識器，不含任何人物影像。

假辨識器依畫面中的純色方塊當作「臉」：紅色＝本人，藍色＝別人。
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import uvicorn
from PIL import Image, ImageDraw

import engine
import server
from engine import MIN_OWNER_COS, build_reference_template, load_image_upright_bgr
from face_exclusions import partition_segments, segment_key
from face_report import _clock, render_evidence_frame
from recognizers import BaseFaceRecognizer, DetectedFace, RecognizerInfo
from test_fingerprint_self_test import _free_port, _http_request, _multipart_body

OWNER = (220, 30, 30)
OTHER = (30, 30, 220)


def _vector(index: int) -> np.ndarray:
    # 用不會出現在一般數字裡的值，方便檢查特徵有沒有被寫進匯出檔
    emb = np.full(8, 0.0012345, dtype=np.float32)
    emb[index] = 0.9876543
    return emb / np.linalg.norm(emb)


class FakeRecognizer(BaseFaceRecognizer):
    info = RecognizerInfo(id="arcface", label="Fake", description="測試用", available=True)

    def load(self) -> None:
        self._loaded = True

    def detect_and_embed(self, bgr_image, det_size=640, det_thresh=0.5):
        faces = []
        b, g, r = (bgr_image[:, :, i].astype(int) for i in range(3))
        for index, mask in enumerate(((r > 150) & (g < 90) & (b < 90), (b > 150) & (g < 90) & (r < 90))):
            count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
            for x, y, w, h, area in stats[1:count]:
                if area < 400:
                    continue
                box = np.array([x, y, x + w, y + h], dtype=np.float32)
                kps = np.array(
                    [[x + w * a, y + h * c] for a, c in ((.3, .35), (.7, .35), (.5, .55), (.35, .75), (.65, .75))],
                    dtype=np.float32,
                )
                faces.append(DetectedFace(box=box, score=0.99, kps=kps, emb=_vector(index)))
        return faces


def picture(*faces: tuple[tuple[int, int, int], int], size=(640, 480), side=120) -> Image.Image:
    image = Image.new("RGB", size, (200, 200, 200))
    draw = ImageDraw.Draw(image)
    for color, x in faces:
        draw.rectangle((x, 150, x + side, 150 + side), fill=color)
    return image


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


class ReferenceDetailTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def build(self, photos: dict[str, Image.Image | bytes], **kwargs):
        paths = []
        for name, content in photos.items():
            path = self.root / name
            path.write_bytes(content if isinstance(content, bytes) else png_bytes(content))
            paths.append(path)
        return build_reference_template(
            FakeRecognizer(), self.root / "none", paths, self.root / "thumbs", use_default_dir=False, **kwargs
        )

    def test_each_photo_has_a_status_and_unused_come_first(self):
        tmpl = self.build(
            {
                "a_used.png": picture((OWNER, 100)),
                "b_used.png": picture((OWNER, 200), side=100),
                "c_noface.png": picture(),
                "d_other.png": picture((OTHER, 100), side=60),
                "e_broken.png": b"not an image",
            },
            rejected_uploads=[("f.gif", "unsupported")],
        )
        public = tmpl.to_public_dict()
        items = {it["filename"]: it for it in public["items"]}
        self.assertEqual(
            {name: it["status"] for name, it in items.items()},
            {
                "a_used.png": "used", "b_used.png": "used", "c_noface.png": "no_face",
                "d_other.png": "not_owner", "e_broken.png": "error", "f.gif": "unsupported",
            },
        )
        self.assertEqual([it["status"] == "used" for it in public["items"]], [False] * 4 + [True] * 2)
        self.assertEqual(items["d_other.png"]["threshold"], MIN_OWNER_COS)
        self.assertLess(items["d_other.png"]["score"], MIN_OWNER_COS)
        self.assertEqual(items["d_other.png"]["n_faces"], 1)
        self.assertIsNotNone(items["c_noface.png"]["thumb_url"])
        self.assertTrue((self.root / "thumbs" / f"{items['c_noface.png']['id']}.jpg").is_file())
        self.assertIsNone(items["e_broken.png"]["thumb_url"])
        self.assertEqual((public["used_count"], public["total_count"]), (2, 5))

    def test_all_photos_without_faces_are_still_listed(self):
        public = self.build({"x.png": picture(), "y.png": b""}).to_public_dict()
        self.assertEqual({it["filename"]: it["status"] for it in public["items"]},
                         {"x.png": "no_face", "y.png": "error"})

    def test_group_photo_of_others_is_pixelated(self):
        with mock.patch.object(engine, "pixelate_boxes", wraps=engine.pixelate_boxes) as pixelate:
            tmpl = self.build(
                {
                    "me.png": picture((OWNER, 100), side=200),
                    "others.png": picture((OTHER, 80), (OTHER, 360)),
                }
            )
        item = next(it for it in tmpl.items if it.filename == "others.png")
        self.assertEqual((item.status, item.n_faces), ("not_owner", 2))
        self.assertTrue(item.preview_path.is_file())
        pixelate.assert_called_once()
        self.assertEqual(len(pixelate.call_args.args[1]), 2)

    @unittest.skipUnless(shutil.which("sips"), "需要 macOS sips")
    def test_heic_content_with_jpg_name_is_readable(self):
        src, heic = self.root / "src.png", self.root / "real.heic"
        picture((OWNER, 100)).save(src)
        subprocess.run(["sips", "-s", "format", "heic", str(src), "--out", str(heic)],
                       check=True, capture_output=True)
        disguised = self.root / "photo.jpg"
        heic.rename(disguised)
        self.assertEqual(load_image_upright_bgr(disguised, self.root).shape, (480, 640, 3))


class ReportExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        patcher = mock.patch.object(server, "create_recognizer", lambda **_: FakeRecognizer(model_root=root))
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        (root / "model" / "models" / "buffalo_l").mkdir(parents=True)
        (root / "photos").mkdir()
        app = server.create_app(
            photos_dir=root / "photos",
            model_root=root / "model",
            prefer_coreml=False,
            tracker_path=root / "tracker.enc",
            self_test_dir=root / "records",
            self_test_config_path=root / "config.json",
        )
        cls.port = _free_port()
        web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="error"))
        thread = threading.Thread(target=web.run, daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join, 5)
        cls.addClassCleanup(setattr, web, "should_exit", True)
        cls.wait(lambda: web.started)
        cls.wait(lambda: cls.get_json("/api/status")["init_status"] == "ready")

        cls.upload = cls.post_files(
            "/api/template/upload",
            [
                ("files", "祕密參考照.png", "image/png", png_bytes(picture((OWNER, 100)))),
                ("files", "筆記.txt", "text/plain", b"hello"),
            ],
        )

        video = root / "clip.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
        frame = np.asarray(picture((OWNER, 100), (OTHER, 400)))[:, :, ::-1].copy()
        for _ in range(30):
            writer.write(frame)
        writer.release()
        job = cls.post_files("/api/analyze", [("video", "私密影片名稱.mp4", "video/mp4", video.read_bytes())])
        cls.job_id = job["job_id"]
        cls.wait(lambda: cls.get_json(f"/api/jobs/{cls.job_id}")["status"] != "running")

    @classmethod
    def get_json(cls, path):
        return json.loads(_http_request(cls.port, "GET", path)[2])

    @classmethod
    def post_files(cls, path, files):
        body, content_type = _multipart_body(files)
        status, _, data = _http_request(cls.port, "POST", path, body, {"Content-Type": content_type})
        assert status == 200, data
        return json.loads(data)

    @classmethod
    def post_json(cls, path, body, headers=None):
        return _http_request(cls.port, "POST", path, json.dumps(body).encode(),
                             {"Content-Type": "application/json", **(headers or {})})

    @staticmethod
    def wait(done):
        for _ in range(200):
            if done():
                return
            time.sleep(0.05)
        raise AssertionError("等待逾時")

    def export(self, **body) -> dict[str, bytes]:
        status, headers, content = self.post_json(f"/api/jobs/{self.job_id}/export", body)
        self.assertEqual(status, 200, content[:300])
        self.assertEqual(headers["cache-control"], "no-store")
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            return {name: zf.read(name) for name in zf.namelist()}

    def test_upload_lists_skipped_files(self):
        items = self.upload["template"]["items"]
        self.assertEqual([(i["filename"], i["status"]) for i in items],
                         [("筆記.txt", "unsupported"), ("祕密參考照.png", "used")])

    def test_zip_has_report_but_no_private_material(self):
        files = self.export()
        self.assertEqual(set(files), {"report.html", "segments.csv", "frames.csv", "result.json"})
        everything = b"".join(files.values()).decode("utf-8", "ignore")
        for secret in ("私密影片名稱", "祕密參考照", "筆記.txt", '"emb', "template_emb", "tracks",
                       "face_check_app_", str(_vector(0)[0])[:7], str(_vector(0)[1])[:7]):
            self.assertNotIn(secret, everything)
        report = files["report.html"].decode()
        for expected in (
            "用 1 張參考照片比對這支影片，找到 1 段疑似片段", "結果不能當證據，請自己確認",
            "<polyline", "hit-band", "data:image/jpeg;base64,", "片段 1",
            "檢查方式</th><td>平均每秒擷取 5 張畫面來檢查", "最像的一刻有多像", "這個分數不是機率", "影片長度</th><td>3秒",
            "<details><summary>點擊查看縮圖</summary>",
        ):
            self.assertIn(expected, report)
        for unexpected in ("http://", "https://", "<details open", "原始每秒畫面數", "中位分數", "訓練"):
            self.assertNotIn(unexpected, report)
        for reminder in ("縮圖可能讓人不舒服", "綠框", "馬賽克", "分享前請逐張檢查"):
            self.assertEqual(report.count(reminder), 1)
            self.assertLess(report.index(reminder), report.index("<h2>怎麼看這份報告"))
        for second in range(4):
            self.assertEqual(report.count(f">{second}秒</text>"), 1)
        data = json.loads(files["result.json"])
        self.assertEqual(data["reference_photos"]["used_count"], 1)
        self.assertEqual(len(data["segments"]), 1)
        self.assertEqual(len(data["frames"]), data["video"]["sampled_frames"])
        self.assertEqual(len(files["frames.csv"].decode("utf-8-sig").splitlines()), len(data["frames"]) + 1)

    def test_options_and_current_thresholds(self):
        files = self.export(include_frames=False, include_filename=True)
        report = files["report.html"].decode()
        self.assertNotIn("<img", report)
        self.assertNotIn("base64", report)
        self.assertNotIn("<details", report)
        self.assertNotIn("縮圖可能讓人不舒服", report)
        self.assertIn("這份報告依你的選擇沒有放任何影片畫面", report)
        self.assertIn("私密影片名稱.mp4", report)

        # 匯出時顯示實際套用的小數設定，包括片段採用的疑似本人門檻
        files = self.export(include_frames=False, suspect_thr=0.276, high_thr=0.358, vote_ratio=0.125)
        report = files["report.html"].decode()
        self.assertIn("至少 12.5% 的畫面有 0.276 分以上", report)
        self.assertIn("至少 12.5% 的畫面有 0.358 分以上", report)
        self.assertIn("達到「疑似本人」門檻（0.276 分）的畫面比例", report)

        # 沒有指定匯出門檻時，沿用目前比對結果的門檻
        rethreshold = f"/api/jobs/{self.job_id}/rethreshold"
        self.post_json(rethreshold, {"suspect_thr": 0.8, "high_thr": 0.9, "vote_ratio": 1.0})
        files = self.export(include_frames=False)
        data = json.loads(files["result.json"])
        self.assertEqual(data["settings"]["suspect_thr"], 0.8)
        self.assertIn("至少 100% 的畫面有 0.8 分以上", files["report.html"].decode())
        job = self.get_json(f"/api/jobs/{self.job_id}")
        self.assertEqual(len(data["segments"]), len(job["result"]["segments"]))
        self.post_json(rethreshold, {"suspect_thr": 0.26, "high_thr": 0.31, "vote_ratio": 0.1})

    def test_export_rejects_cross_site_and_unknown_job(self):
        path = f"/api/jobs/{self.job_id}/export"
        self.assertEqual(self.post_json(path, {}, {"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.post_json("/api/jobs/nope/export", {})[0], 404)

    def test_exclude_and_restore_updates_both_exports(self):
        job_path = f"/api/jobs/{self.job_id}"
        path = f"{job_path}/segment-exclusions"
        original = self.get_json(job_path)["result"]
        self.assertEqual(len(original["segments"]), 1)
        segment = original["segments"][0]
        key = segment["exclusion_key"]
        exclude = {"segment_keys": [key], "excluded": True}
        restore = {"segment_keys": [key], "excluded": False}
        self.addCleanup(self.post_json, path, restore)
        self.assertEqual(self.post_json(path, exclude, {"Origin": "http://other.example"})[0], 403)
        self.assertEqual(self.post_json(path, {**exclude, "segment_keys": [key, "stale"]})[0], 409)
        self.assertEqual(self.get_json(job_path)["result"], original)

        for _ in range(2):
            self.assertEqual(self.post_json(path, exclude)[0], 200)
        marked = self.get_json(job_path)["result"]
        self.assertEqual(marked["segments"], [{**segment, "excluded": True}])
        self.assertEqual(marked["bands"], {"suspect": [], "high": []})
        self.assertEqual(marked["curve"], original["curve"])
        self.assertEqual(marked["frame_boxes"], original["frame_boxes"])
        self.assertEqual(_http_request(self.port, "GET", segment["thumb_url"])[0], 200)

        files = self.export()
        detailed = json.loads(files["result.json"])
        self.assertEqual(detailed["excluded_segment_count"], 1)
        self.assertEqual(detailed["segments"], [])
        self.assertEqual(detailed["bands"], {"suspect": [], "high": []})
        self.assertTrue(all(not row["in_segment"] and not row["over_suspect"] for row in detailed["frames"]))
        self.assertEqual(len(files["segments.csv"].splitlines()), 1)
        self.assertIn("已排除 1 段", files["report.html"].decode())
        self.assertNotIn(b"data:image/jpeg;base64,", files["report.html"])

        complaint_options = {"urls": "https://example.test/demo", "run_dns_lookup": False}
        status, _, content = self.post_json("/api/complaint/export", complaint_options)
        self.assertEqual(status, 200, content[:300])
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            face = json.loads(zf.read("complaint_pack.json"))["face_match"]
            self.assertEqual((face["segment_count"], face["excluded_segment_count"], face["segments"]), (0, 1, []))
            self.assertIn("已排除 1 段", zf.read("index.html").decode())
            texts = [zf.read(name).decode() for name in zf.namelist() if name.startswith("templates/")]
            self.assertTrue(any("已排除 1 段" in draft for draft in texts))

        self.assertEqual(self.post_json(path, restore)[0], 200)
        self.assertEqual(self.get_json(job_path)["result"], original)
        restored = json.loads(self.export(include_frames=False)["result.json"])
        self.assertEqual((len(restored["segments"]), restored["excluded_segment_count"]), (1, 0))
        self.assertEqual(self.get_json("/api/complaint/summary")["face_match"]["segment_count"], 1)

    def test_exclusion_uses_track_and_time_when_segments_are_renumbered(self):
        first = {"track_id": 3, "start_s": 1.2, "end_s": 4.2, "id": "seg_001"}
        second = {"track_id": 3, "start_s": 5.2, "end_s": 8.2, "id": "seg_002"}
        job = {"excluded_segment_keys": {segment_key(first), segment_key(second)}}
        updated_first = {**first, "id": "seg_002"}
        updated_second = {**second, "id": "seg_003"}
        new_segment = {**first, "start_s": 1.0, "id": "seg_001"}
        self.assertEqual(partition_segments(job, [new_segment, updated_first, updated_second]),
                         ([new_segment], [updated_first, updated_second]))
        self.assertEqual(partition_segments({}, [updated_first, updated_second]),
                         ([updated_first, updated_second], []))

    def test_report_time_uses_chinese_units(self):
        for seconds, expected in (
            (0, "0秒"), (4.2, "4秒"), (59.6, "1分0秒"),
            (204, "3分24秒"), (3600, "1小時0分0秒"), (3723, "1小時2分3秒"),
        ):
            with self.subTest(seconds=seconds):
                self.assertEqual(_clock(seconds), expected)

    def test_unmatched_faces_are_pixelated(self):
        frame = np.random.default_rng(1).integers(0, 255, (200, 400, 3), dtype=np.uint8)
        matched, other, missed = [20, 40, 100, 120], [150, 40, 230, 120], [290, 40, 370, 120]
        out = render_evidence_frame(frame, [matched], [other], detect_boxes=lambda _: [matched, missed])

        def changed(box):
            x1, y1, x2, y2 = box
            region = (slice(y1 + 8, y2 - 8), slice(x1 + 8, x2 - 8))
            return not np.array_equal(out[region], frame[region])

        self.assertFalse(changed(matched))
        self.assertTrue(changed(other))
        self.assertTrue(changed(missed))

        # 緊鄰的臉：留白不蓋掉比中的臉，重疊的部分仍以遮住其他臉優先
        near = [106, 40, 186, 120]
        out = render_evidence_frame(frame, [matched], [near])
        np.testing.assert_array_equal(out[48:112, 84:99], frame[48:112, 84:99])
        self.assertTrue(changed(near))
        out = render_evidence_frame(frame, [matched], [[60, 40, 140, 120]])
        self.assertFalse(np.array_equal(out[48:112, 68:96], frame[48:112, 68:96]))


if __name__ == "__main__":
    unittest.main()
