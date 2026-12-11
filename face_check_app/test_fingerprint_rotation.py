"""小角度旋轉補救的單元測試：3°/5°/10° 命中、無關圖不誤中、關閉開關回歸原行為、舊 JSON 相容與影片／API 測試。"""

from __future__ import annotations

import http.client
import io
import json
import math
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

import cv2
import uvicorn
from PIL import Image

import fingerprint as fp
from server import create_app
from test_tracker import synthetic_photo


def _rotate_img(image: Image.Image, angle: float) -> Image.Image:
    return image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(24, 24, 24))


def _multipart_form(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, str, bytes]],
) -> tuple[bytes, str]:
    boundary = f"----RotTestBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(value.encode("utf-8"))
        chunks.append(b"\r\n")
    for name, filename, content_type, data in files:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode())
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class SmallRotationFingerprintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)

        cls.base_img = synthetic_photo(2026).resize((480, 320), Image.Resampling.LANCZOS)
        cls.base_path = cls.root / "base.png"
        cls.base_img.save(cls.base_path)
        cls.entry = fp.build_fingerprint_entry(cls.base_path, "base.png")

        cls.rot_paths: dict[float, Path] = {}
        for deg in (3.0, -5.0, 5.0, 10.0, -10.0, 15.0):
            p = cls.root / f"rot_{deg:+.0f}.png"
            _rotate_img(cls.base_img, deg).save(p)
            cls.rot_paths[deg] = p

        cls.unrelated_paths: list[Path] = []
        for idx in range(6):
            p = cls.root / f"unrelated_{idx}.png"
            synthetic_photo(8000 + idx * 17).resize((480, 320), Image.Resampling.LANCZOS).save(p)
            cls.unrelated_paths.append(p)

    def test_rotation_3_5_10_degrees_match_both_directions(self):
        for deg in (3.0, 5.0, -5.0, 10.0, -10.0):
            with self.subTest(angle=deg):
                res = fp.match_suspicious_file(self.rot_paths[deg], f"rot_{deg}.png", [self.entry])
                self.assertTrue(res["any_match"], f"{deg}° 應命中：{res['comparisons'][0]}")
                comp = res["comparisons"][0]
                self.assertTrue(comp["rotation_matched"])
                self.assertEqual(comp["match_source"], "rotation")
                self.assertIsNotNone(comp["estimated_tilt_deg"])
                self.assertLessEqual(abs(comp["estimated_tilt_deg"] - abs(deg)), 2.0)
                self.assertIn("轉正後差", comp["match_detail"])
                self.assertIsNotNone(comp["rotation_threshold"])
                self.assertIn(
                    f"轉正時 {comp['rotation_threshold']} 點以內才算同一張，比一般 {fp.META_DEFAULT_DISTANCE_THRESHOLD} 點更嚴格",
                    comp["match_detail"],
                )

    def test_rotation_plain_text_threshold_matches_actual_rule(self):
        # 1) 實測照片旋轉命中：白話文字中的門檻數字必等於實際套用門檻（依 base_source 對應 26 / 28 / 22）
        expected_by_source = {
            "full": fp.ROTATION_FULL_DISTANCE_MAX,
            "deborder": fp.ROTATION_FULL_DISTANCE_MAX,
            "region_consensus": fp.ROTATION_CONSENSUS_DISTANCE_MAX,
            "region_strict": fp.ROTATION_CENTER_STRICT_MAX,
        }
        pattern = re.compile(r"轉正時 (\d+) 點以內才算(同一張|同一份)，比一般 (\d+) 點更嚴格")
        for deg in (3.0, 5.0, 10.0):
            res = fp.match_suspicious_file(self.rot_paths[deg], f"rot_{deg}.png", [self.entry])
            comp = res["comparisons"][0]
            self.assertTrue(comp["matched"] and comp["rotation_matched"])
            expected_thr = expected_by_source[comp["rotation_base_source"]]
            self.assertEqual(comp["rotation_threshold"], expected_thr)
            self.assertLessEqual(comp["min_distance"], expected_thr)
            m = pattern.search(comp["match_detail"])
            self.assertIsNotNone(m, f"白話文字應明確標示轉正實際門檻：{comp['match_detail']}")
            self.assertEqual(int(m.group(1)), expected_thr)
            self.assertEqual(m.group(2), "同一張")
            self.assertEqual(int(m.group(3)), fp.META_DEFAULT_DISTANCE_THRESHOLD)

        # 2) 各規則分流（全圖 26、多區塊共識 28、中心嚴格 22、影片全圖 24、影片裁切 22）白話門檻數字須與實際一致
        cases = [
            ("image", False, "full", fp.ROTATION_FULL_DISTANCE_MAX, "同一張"),
            ("image", False, "region_consensus", fp.ROTATION_CONSENSUS_DISTANCE_MAX, "同一張"),
            ("image", False, "region_strict", fp.ROTATION_CENTER_STRICT_MAX, "同一張"),
            ("video", False, "full", fp.ROTATION_VIDEO_FULL_DISTANCE_MAX, "同一份"),
            ("video", False, "region_consensus", fp.ROTATION_VIDEO_CROP_STRICT_MAX, "同一份"),
            ("video", True, "full", fp.ROTATION_VIDEO_FULL_DISTANCE_MAX, "同一份"),
            ("video", True, "region_consensus", fp.ROTATION_VIDEO_CROP_STRICT_MAX, "同一份"),
        ]
        for target_type, is_vid_q, src, thr, expected_unit in cases:
            with self.subTest(target=target_type, vid_query=is_vid_q, src=src):
                rot_res = {
                    "entry_media_type": target_type,
                    "matched": True,
                    "min_distance": min(12, thr),
                    "match_source": src,
                    "rotation_threshold": thr,
                }
                base_comp = {"entry_media_type": target_type, "min_distance": 52}
                out = fp._finalize_rotation_match(
                    rot_res, base_comp, -5.0, fp.META_DEFAULT_DISTANCE_THRESHOLD, is_video_query=is_vid_q,
                )
                self.assertEqual(out["rotation_threshold"], thr)
                m = pattern.search(out["match_detail"])
                self.assertIsNotNone(m, out["match_detail"])
                self.assertEqual(int(m.group(1)), thr)
                self.assertEqual(m.group(2), expected_unit)
                self.assertEqual(int(m.group(3)), fp.META_DEFAULT_DISTANCE_THRESHOLD)

    def test_rotation_15_degrees_misses_under_default_12_limit(self):
        # 單獨測第一關小角度轉正（關閉第二關）：15° 超出 ±12° 上限應未命中
        res = fp.match_suspicious_file(
            self.rot_paths[15.0], "rot_15.png", [self.entry], enable_stage2_orb=False,
        )
        self.assertFalse(res["any_match"])

    def test_unrelated_photos_do_not_false_match_with_rotation_enabled(self):
        for path in self.unrelated_paths:
            with self.subTest(file=path.name):
                res = fp.match_suspicious_file(path, path.name, [self.entry], allow_small_rotation=True, max_rotation_angle=12)
                self.assertFalse(res["any_match"])

    def test_disabled_switch_behaves_like_before(self):
        # 關閉小角度歪斜（且關閉第二關）時，5° 與 10° 旋轉照片不得命中，原圖仍須直接命中
        for deg in (5.0, 10.0):
            with self.subTest(angle=deg):
                res = fp.match_suspicious_file(
                    self.rot_paths[deg], f"rot_{deg}.png", [self.entry],
                    allow_small_rotation=False, enable_stage2_orb=False,
                )
                self.assertFalse(res["any_match"])
                self.assertFalse(res["params"]["allow_small_rotation"])
                self.assertEqual(res["params"]["max_rotation_angle"], 0)
                self.assertFalse(res["comparisons"][0]["rotation_matched"])

        orig_res = fp.match_suspicious_file(
            self.base_path, "base.png", [self.entry], allow_small_rotation=False,
        )
        self.assertTrue(orig_res["any_match"])
        self.assertEqual(orig_res["comparisons"][0]["match_source"], "full")
        self.assertFalse(orig_res["comparisons"][0]["rotation_matched"])

    def test_max_angle_option_caps_search_range(self):
        # 上限設為 ±6°（關閉第二關單測第一關）時，5° 應命中而 10° 不應命中
        res5 = fp.match_suspicious_file(
            self.rot_paths[5.0], "rot_5.png", [self.entry],
            allow_small_rotation=True, max_rotation_angle=6, enable_stage2_orb=False,
        )
        self.assertTrue(res5["any_match"])
        res10 = fp.match_suspicious_file(
            self.rot_paths[10.0], "rot_10.png", [self.entry],
            allow_small_rotation=True, max_rotation_angle=6, enable_stage2_orb=False,
        )
        self.assertFalse(res10["any_match"])

    def test_legacy_json_imports_and_works_without_rebuild(self):
        # 1) 舊版 1.2 / 1.3 含 regions 的匯出 JSON：匯入後不重建即可辨識 5° 與 10° 旋轉
        exported = fp.export_fingerprints_json([self.entry])
        exported["schema_version"] = "local-pdq-vpdq/1.2"
        imported_12 = fp.parse_imported_fingerprints_json(json.loads(json.dumps(exported)))
        for deg in (3.0, 5.0, 10.0):
            res = fp.match_suspicious_file(self.rot_paths[deg], f"rot_{deg}.png", imported_12)
            self.assertTrue(res["any_match"], f"1.2 JSON 應命中 {deg}°")

        # 2) 最早期 1.0 僅含單一 pdq_hex（無 regions）的舊 JSON：照常可匯入且原圖正常命中、無關圖不誤中
        legacy_10 = {
            "schema_version": "local-pdq-vpdq/1.0",
            "items": [
                {
                    "id": "legacy_1",
                    "label": "舊版圖片",
                    "media_type": "image",
                    "quality": self.entry["quality"],
                    "pdq_hex": self.entry["pdq_hex"],
                }
            ],
        }
        imported_10 = fp.parse_imported_fingerprints_json(legacy_10)
        self.assertEqual(len(imported_10), 1)
        self.assertTrue(fp.match_suspicious_file(self.base_path, "base.png", imported_10)["any_match"])
        self.assertFalse(fp.match_suspicious_file(self.unrelated_paths[0], "u0.png", imported_10)["any_match"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "需要本機 FFmpeg 與 ffprobe")
    def test_rotated_video_and_rotated_screenshot_match_and_respect_toggle(self):
        fdir = self.root / "vid_frames"
        fdir.mkdir(exist_ok=True)
        for i in range(4):
            synthetic_photo(400 + i).resize((480, 320), Image.Resampling.LANCZOS).save(fdir / f"{i}.png")
        ref_vid = self.root / "ref.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-framerate", "1", "-i", str(fdir / "%d.png"),
             "-r", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(ref_vid)],
            check=True, capture_output=True,
        )
        vid_entry = fp.build_fingerprint_entry(ref_vid, "ref.mp4", seconds_per_hash=0.25)

        # 1) 旋轉 5° 的影片截圖
        cap = cv2.VideoCapture(str(ref_vid))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, 1500)
            ok, bgr = cap.read()
        finally:
            cap.release()
        self.assertTrue(ok)
        shot = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rot_shot_path = self.root / "rot_shot_5.png"
        _rotate_img(shot, 5.0).save(rot_shot_path)

        res_shot_on = fp.match_suspicious_file(rot_shot_path, rot_shot_path.name, [vid_entry], allow_small_rotation=True)
        self.assertTrue(res_shot_on["any_match"])
        shot_comp = res_shot_on["comparisons"][0]
        self.assertTrue(shot_comp["rotation_matched"])
        self.assertIn(
            shot_comp["rotation_threshold"],
            (fp.ROTATION_VIDEO_FULL_DISTANCE_MAX, fp.ROTATION_VIDEO_CROP_STRICT_MAX, fp.ROTATION_VIDEO_CROP_INSET_MAX),
        )
        self.assertIn(
            f"轉正時 {shot_comp['rotation_threshold']} 點以內才算同一份，比一般 {fp.META_DEFAULT_DISTANCE_THRESHOLD} 點更嚴格",
            shot_comp["match_detail"],
        )

        res_shot_off = fp.match_suspicious_file(rot_shot_path, rot_shot_path.name, [vid_entry], allow_small_rotation=False)
        self.assertFalse(res_shot_off["any_match"])

        # 2) 旋轉 5° 的整段影片
        rot_vid = self.root / "rot_5.mp4"
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(ref_vid),
             "-vf", f"rotate={math.radians(5.0):.6f}:fillcolor=#181818",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(rot_vid)],
            check=True, capture_output=True,
        )
        res_vid_on = fp.match_suspicious_file(rot_vid, rot_vid.name, [vid_entry], allow_small_rotation=True)
        self.assertTrue(res_vid_on["any_match"])
        vid_comp = res_vid_on["comparisons"][0]
        self.assertTrue(vid_comp["rotation_matched"])
        expected_vid_thr = (
            fp.ROTATION_VIDEO_FULL_DISTANCE_MAX
            if vid_comp["rotation_base_source"] in ("full", "deborder")
            else fp.ROTATION_VIDEO_CROP_STRICT_MAX
        )
        self.assertEqual(vid_comp["rotation_threshold"], expected_vid_thr)
        self.assertIn(
            f"轉正時 {expected_vid_thr} 點以內才算同一份，比一般 {fp.META_DEFAULT_DISTANCE_THRESHOLD} 點更嚴格",
            vid_comp["match_detail"],
        )

        res_vid_off = fp.match_suspicious_file(rot_vid, rot_vid.name, [vid_entry], allow_small_rotation=False)
        self.assertFalse(res_vid_off["any_match"])


class RotationApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            cls.port = int(s.getsockname()[1])
        app = create_app(
            photos_dir=cls.root / "empty_photos",
            model_root=cls.root / "empty_models",
            prefer_coreml=False,
            tracker_path=cls.root / "tracker.enc",
            self_test_dir=cls.root / "selftest",
        )
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="error")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        for _ in range(80):
            if cls.server.started:
                break
            time.sleep(0.05)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)

    def _req(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def test_match_endpoint_supports_rotation_toggle_and_max_angle(self):
        st, listing = self._req("GET", "/api/fingerprint/list")
        self.assertEqual(st, 200)
        self.assertTrue(listing["defaults"]["allow_small_rotation"])
        self.assertEqual(listing["defaults"]["max_rotation_angle"], 12)

        img = synthetic_photo(777).resize((480, 320), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        body, ctype = _multipart_form([], [("files", "known.png", "image/png", buf.getvalue())])
        st, _ = self._req("POST", "/api/fingerprint/add", body=body, headers={"Content-Type": ctype})
        self.assertEqual(st, 200)

        rot5_buf = io.BytesIO()
        _rotate_img(img, 5.0).save(rot5_buf, format="PNG")
        rot5_bytes = rot5_buf.getvalue()

        # 預設開：命中
        b_on, ct_on = _multipart_form(
            [("allow_small_rotation", "true"), ("max_rotation_angle", "12")],
            [("file", "rot5.png", "image/png", rot5_bytes)],
        )
        st, res_on = self._req("POST", "/api/fingerprint/match", body=b_on, headers={"Content-Type": ct_on})
        self.assertEqual(st, 200)
        self.assertTrue(res_on["any_match"])
        self.assertTrue(res_on["comparisons"][0]["rotation_matched"])

        # 關閉小角度開關與第二關：第一關未命中
        b_off, ct_off = _multipart_form(
            [("allow_small_rotation", "false"), ("max_rotation_angle", "12"), ("enable_stage2_orb", "false")],
            [("file", "rot5.png", "image/png", rot5_bytes)],
        )
        st, res_off = self._req("POST", "/api/fingerprint/match", body=b_off, headers={"Content-Type": ct_off})
        self.assertEqual(st, 200)
        self.assertFalse(res_off["any_match"])


if __name__ == "__main__":
    unittest.main()
