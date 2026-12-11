"""用暫存合成素材驗證影片指紋取樣、裁切和匯入。"""

import base64
import io
import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import cv2
from PIL import Image, ImageOps

import fingerprint as fp
from complaint_pack import build_complaint_pack_data, build_complaint_pack_zip_bytes
from test_tracker import FIXED, URL, synthetic_photo
from tracker import (
    SCHEMA,
    TrackerStore,
    add_report,
    export_tracker_json,
    import_complaint,
    match_reupload,
    read_complaint_pack,
)


class LegacyVideoFingerprintTests(unittest.TestCase):
    def test_legacy_json_restores_original_interval(self):
        raw_frame = {"frame_number": 3, "timestamp_s": 2, "quality": 92, "pdq_hex": "a" * 64}
        for version, interval in (("1.0", None), ("1.1", 0.5), ("1.2", 0.25)):
            with self.subTest(version=version):
                raw = {"media_type": "video", "frames": [raw_frame], "seconds_per_hash": interval}
                entry, = fp.parse_imported_fingerprints_json({
                    "schema_version": f"local-pdq-vpdq/{version}", "items": [raw],
                })
                self.assertEqual(entry["seconds_per_hash"], interval or 1.0)
                self.assertEqual(entry["frames"], [raw_frame])

    def test_invalid_offset_fingerprint_is_rejected(self):
        frame = {"quality": 92, "pdq_hex": "a" * 64}
        for value in ("無效指紋", "AQID", "a" * 5000):
            with self.subTest(value=value[:10]), self.assertRaisesRegex(ValueError, "偏移裁切指紋"):
                fp.parse_imported_fingerprints_json({
                    "items": [{"media_type": "video", "frames": [{**frame, "local_features": value}]}],
                })


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "需要本機 FFmpeg 與 ffprobe")
class VideoFingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        for i in range(4):
            synthetic_photo(200 + i).save(cls.root / f"{i}.png")
        cls.video = cls.root / "測試影片.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-framerate", "1", "-i", str(cls.root / "%d.png"),
             "-r", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.video)],
            check=True, capture_output=True,
        )
        cap = cv2.VideoCapture(str(cls.video))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, 1500)
            ok, pixels = cap.read()
        finally:
            cap.release()
        if not ok:
            raise RuntimeError("無法讀取合成影片的影格。")
        image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
        cls.full = cls.root / "完整截圖.png"
        cls.cropped = cls.root / "裁切截圖.jpg"
        cls.control = cls.root / "無關圖案.jpg"
        image.save(cls.full)
        w, h = image.size
        x, y = round(w * 0.075), round(h * 0.075)
        crop = image.crop((x, y, w - x, h - y)).resize((480, 360), Image.Resampling.BILINEAR)
        ImageOps.expand(crop, border=(28, 42, 28, 42), fill="black").save(cls.cropped, quality=68)
        synthetic_photo(31415).save(cls.control, quality=68)
        cls.sparse = fp.build_fingerprint_entry(cls.video, cls.video.name, seconds_per_hash=1)
        cls.dense = fp.build_fingerprint_entry(cls.video, cls.video.name, seconds_per_hash=0.25)

    def offset_screenshot(self, time_s, crop, width=600, quality=8):
        path = self.root / f"偏移裁切-{time_s}-{crop.replace(':', '-')}.jpg"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(time_s), "-i", str(self.video),
             "-vf", f"crop={crop},scale={width}:-2", "-frames:v", "1", "-q:v", str(quality), str(path)],
            check=True, capture_output=True,
        )
        return path

    def test_interval_changes_sampling_and_is_exported(self):
        self.assertGreater(len(self.dense["frames"]), 2 * len(self.sparse["frames"]))
        payload = json.loads(json.dumps(fp.export_fingerprints_json(
            [self.dense, self.sparse], include_local_features=True,
        )))
        self.assertEqual([item["seconds_per_hash"] for item in payload["items"]], [0.25, 1.0])
        dense, sparse = fp.parse_imported_fingerprints_json(payload)
        self.assertEqual(dense["frames"], self.dense["frames"])
        bank = [dense, sparse]
        auto = fp.match_suspicious_file(self.video, self.video.name, bank, check_dihedral=False)
        self.assertEqual(auto["params"]["sample_intervals"], [0.25, 1.0])
        self.assertEqual({row["entry_id"]: row["query_seconds_per_hash"] for row in auto["comparisons"]},
                         {dense["id"]: 0.25, sparse["id"]: 1.0})
        with patch.object(fp, "extract_video_vpdq", wraps=fp.extract_video_vpdq) as extract:
            explicit = fp.match_suspicious_file(
                self.video, self.video.name, bank, check_dihedral=False, seconds_per_hash=0.5,
            )
            extract.assert_called_once()
            self.assertEqual(extract.call_args.kwargs["seconds_per_hash"], 0.5)
        self.assertEqual(explicit["query"]["seconds_per_hash"], 0.5)
        self.assertEqual(explicit["hit_count"], 2)

    def test_screenshots_match_and_control_does_not(self):
        for path, source in ((self.full, "full"), (self.cropped, "region_consensus")):
            with self.subTest(path=path.name):
                result = fp.match_suspicious_file(path, path.name, [self.dense])
                self.assertTrue(result["any_match"])
                hit = result["comparisons"][0]
                self.assertEqual(hit["match_source"], source)
                self.assertTrue(hit["matched_frames"])
        result = fp.match_suspicious_file(self.control, self.control.name, [self.dense])
        self.assertFalse(result["any_match"])

    def test_offset_crop_at_three_times_and_off_center_80_percent(self):
        samples = [
            (time_s, crop, 600, 8)
            for time_s in (0.5, 1.5, 2.5)
            for crop in ("iw*0.85:ih*0.85:0:0", "iw*0.85:ih*0.85:iw*0.15:ih*0.15", "iw:ih*0.85:0:ih*0.15")
        ]
        samples.append((3.5, "iw*0.8:ih*0.8:iw*0.15:ih*0.05", 500, 10))
        for time_s, crop, width, quality in samples:
            with self.subTest(time_s=time_s, crop=crop):
                query = self.offset_screenshot(time_s, crop, width, quality)
                result = fp.match_suspicious_file(query, query.name, [self.dense])
                self.assertTrue(result["any_match"])
                hit = result["comparisons"][0]
                self.assertEqual(hit["match_source"], "local_geometry")
                self.assertGreaterEqual(hit["local_inliers"], 12)
                self.assertTrue(any(abs(frame["target_timestamp_s"] - time_s) < 0.6
                                    for frame in hit["matched_frames"]))

    def test_single_edges_and_opposite_edges(self):
        for crop in ("iw*0.95:ih:iw*0.05:0", "iw:ih*0.7:0:0",
                     "iw*0.7:ih:0:0", "iw:ih*0.6:0:ih*0.2", "iw*0.6:ih:iw*0.2:0"):
            with self.subTest(crop=crop):
                query = self.offset_screenshot(0.5, crop)
                self.assertTrue(fp.match_suspicious_file(query, query.name, [self.dense])["any_match"])

    def test_tracker_reuses_crop_hashes_and_video_interval_from_complaint_pack(self):
        pack = build_complaint_pack_data(raw_urls=URL, fp_entries=[self.dense])
        book = {"schema_version": SCHEMA, "cases": [], "fingerprints": {}}
        import_complaint(book, read_complaint_pack(build_complaint_pack_zip_bytes(pack)))
        case = book["cases"][0]
        add_report(case, "other", FIXED.isoformat(), now=FIXED)
        hits = match_reupload(book, self.cropped, self.root)["hits"]
        self.assertEqual([hit["case_id"] for hit in hits], [case["id"]])
        self.assertTrue(all("local_features" not in frame
                            for item in book["fingerprints"].values() for frame in item["frames"]))
        self.assertEqual(match_reupload(book, self.control, self.root)["hits"], [])
        with patch.object(fp, "extract_video_vpdq", wraps=fp.extract_video_vpdq) as extract:
            self.assertTrue(match_reupload(book, self.video, self.root)["hits"])
            self.assertEqual(extract.call_args.kwargs["seconds_per_hash"], 0.25)

    def test_shared_exports_omit_local_features_and_keep_match_summary(self):
        descriptors = [
            base64.b64encode(frame["local_features"]).decode("ascii")
            for frame in self.dense["frames"] if frame.get("local_features")
        ]
        self.assertTrue(descriptors)
        public = fp.export_fingerprints_json([self.dense])
        serialized = json.dumps(public, ensure_ascii=False)
        self.assertNotIn("local_features", serialized)
        for descriptor in descriptors:
            self.assertNotIn(descriptor, serialized)
        entry, = fp.parse_imported_fingerprints_json(public)
        self.assertEqual(entry["seconds_per_hash"], 0.25)
        self.assertEqual(entry["local_point_count"], 0)
        self.assertTrue(any(frame.get("crop_hashes") for frame in entry["frames"]))

        offset = self.offset_screenshot(1.5, "iw:ih*0.85:0:ih*0.15")
        last_match = fp.match_suspicious_file(offset, offset.name, [self.dense])
        comparison = last_match["comparisons"][0]
        self.assertEqual(comparison["match_source"], "local_geometry")
        comparison["matched_segments"][0]["local_features"] = descriptors[0]
        last_match["params"]["local_features"] = descriptors[0]
        pack = build_complaint_pack_data(raw_urls=URL, fp_entries=[self.dense], last_fp_match=last_match)
        with zipfile.ZipFile(io.BytesIO(build_complaint_pack_zip_bytes(pack))) as archive:
            for name in archive.namelist():
                with self.subTest(archive_member=name):
                    content = archive.read(name).decode("utf-8")
                    self.assertNotIn("local_features", content)
                    self.assertNotIn("hashes and binary crop features", content)
                    for descriptor in descriptors:
                        self.assertNotIn(descriptor, content)
            summary = json.loads(archive.read("complaint_pack.json"))["fingerprint_match"]["hits"][0]
            self.assertIn("偏移裁切命中", summary["match_detail"])
            self.assertEqual(summary["local_inliers"], comparison["local_inliers"])
            self.assertEqual(summary["min_distance"], comparison["min_distance"])
            self.assertIn("局部 ORB 描述值與座標只留本機", archive.read("PRIVACY_CHECKLIST.txt").decode("utf-8"))

    def test_complaint_zip_rejects_local_fingerprint_data(self):
        pack = build_complaint_pack_data(raw_urls=URL, fp_entries=[self.dense])
        pack["fingerprints"] = fp.export_fingerprints_json([self.dense], include_local_features=True)
        with self.assertRaisesRegex(ValueError, "局部特徵須留在本機"):
            build_complaint_pack_zip_bytes(pack)

    def test_encrypted_tracker_retains_local_features_after_shared_reimport(self):
        pack = build_complaint_pack_data(raw_urls=URL, fp_entries=[self.dense])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = TrackerStore(Path(folder.name) / "簿冊.enc")
        password = "合成素材專用的追蹤簿測試密碼"
        key = store.initialize(password)
        with store.transaction(key, write=True) as book:
            self.assertEqual(import_complaint(book, pack)["created"], 1)
            case = book["cases"][0]
            old_ids = case["fingerprint_ids"][:]
            self.assertEqual(import_complaint(book, pack, local_entries=[self.dense])["updated"], 1)
            self.assertEqual(import_complaint(book, pack)["skipped"], 1)
            self.assertEqual(case["fingerprint_ids"], old_ids)
            add_report(case, "other", FIXED.isoformat(), now=FIXED)

        with store.transaction(store.unlock(password)) as book:
            fingerprint = book["fingerprints"][old_ids[0]]
            descriptor = next(frame["local_features"] for frame in fingerprint["frames"] if "local_features" in frame)
            self.assertNotIn(descriptor.encode("ascii"), store.path.read_bytes())
            exported = json.dumps(export_tracker_json(book))
            self.assertNotIn("local_features", exported)
            self.assertNotIn(descriptor, exported)
            query = self.offset_screenshot(1.5, "iw:ih*0.85:0:ih*0.15")
            hits = match_reupload(book, query, self.root)["hits"]
            self.assertEqual([hit["case_id"] for hit in hits], [case["id"]])
            self.assertEqual(hits[0]["distance_bits"], 192)


if __name__ == "__main__":
    unittest.main()
