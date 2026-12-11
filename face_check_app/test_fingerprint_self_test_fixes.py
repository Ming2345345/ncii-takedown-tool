"""指紋自我測試修正：依內容認出 HEIC、指出失敗的檔案、大照片縮圖、進度查詢（全部使用合成圖）。"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import fingerprint_self_test as fst
from fingerprint import load_image_rgb
from test_fingerprint_self_test import _http_request, _multipart_body, _start_test_server
from test_tracker import synthetic_photo


def _make_images(root: Path) -> tuple[Path, Path, Path]:
    """回傳 (正常 jpg, 副檔名 .jpg 的 HEIC, 截斷的 jpg)。"""
    arr = np.random.default_rng(7).integers(0, 256, (24, 32, 3), np.uint8)
    base = Image.fromarray(arr).resize((640, 480), Image.Resampling.BICUBIC)
    good = root / "good.jpg"
    base.save(good, quality=92)
    heic = root / "real.heic"
    subprocess.run(["sips", "-s", "format", "heic", str(good), "--out", str(heic)], check=True, capture_output=True)
    disguised = root / "disguised.jpg"
    shutil.copy(heic, disguised)
    truncated = root / "truncated.jpg"
    truncated.write_bytes(good.read_bytes()[: good.stat().st_size // 2])
    return good, disguised, truncated


class SelfTestFixTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.good, self.disguised, self.truncated = _make_images(self.root)

    def test_heic_content_with_jpg_extension_loads(self):
        self.assertEqual(self.disguised.read_bytes()[4:8], b"ftyp")
        self.assertEqual(load_image_rgb(self.disguised, tmp_dir=self.root).shape, (480, 640, 3))
        self.assertEqual(list(self.root.glob("fp_heic_*")), [])

    def test_failure_names_the_file_and_reason(self):
        for source, control, role in (
            (self.good, self.truncated, "無關照片"),
            (self.truncated, self.good, "原始檔"),
        ):
            with self.assertRaises(fst.SelfTestError) as ctx:
                fst.run_self_test(source, control, self.root)
            self.assertEqual(ctx.exception.role, role)
            self.assertIn(f"「{role}」：檔案不完整", str(ctx.exception))
        broken_video = self.root / "broken.mp4"
        broken_video.write_bytes(b"not a video")
        with self.assertRaises(fst.SelfTestError) as ctx:
            fst.run_self_test(broken_video, None, self.root)
        self.assertEqual(ctx.exception.role, "原始檔")
        self.assertIn("FFmpeg", str(ctx.exception))
        junk = self.root / "junk.png"
        junk.write_bytes(b"hello")
        with self.assertRaises(fst.SelfTestError) as ctx:
            fst.run_self_test(self.good, junk, self.root)
        self.assertIn("讀不了這個格式", str(ctx.exception))

    def test_large_photos_are_downscaled_only_inside_self_test(self):
        big = self.root / "big.jpg"
        with Image.open(self.good) as im:
            im.resize((2400, 1800), Image.Resampling.BICUBIC).save(big, quality=90)
        before = big.read_bytes()
        calls: list[tuple[str, int, int]] = []
        record_dir, result = fst.SelfTestRecordStore(
            records_root=self.root / "records", config_path=self.root / "cfg.json",
        ).create_record(big, ".jpg", big, ".jpg", self.root, progress_cb=lambda *a: calls.append(a))
        note = "原照片 2400×1800，已縮到 2048×1536 測試，結果可能跟原尺寸略有不同"
        self.assertEqual(len(result["resize_notes"]), 2)
        self.assertTrue(all(note in n for n in result["resize_notes"]))
        readme = (record_dir / "README.txt").read_text(encoding="utf-8")
        self.assertIn(f"原始檔：{note}", readme)
        self.assertIn(f"無關照片：{note}", readme)
        info = result["original_info"]
        self.assertEqual((info["width"], info["tested_width"]), (2400, 2048))
        self.assertEqual(result["rows"][0]["artifact"]["width"], 2048)
        self.assertEqual(big.read_bytes(), before)
        self.assertEqual((record_dir / "original.jpg").read_bytes(), before)
        self.assertEqual(load_image_rgb(big).shape, (1800, 2400, 3))
        total = fst.IMAGE_VARIANT_COUNT
        self.assertEqual(
            calls,
            [("loading", 0, total), *[("variant", n, total) for n in range(1, total + 1)], ("control", 0, total)],
        )
        self.assertEqual(sum(r["role"] == "variant" for r in result["rows"]), total)

    def test_small_photo_has_no_resize_note(self):
        result = fst.run_self_test(self.good, None, self.root)
        self.assertEqual(result["resize_notes"], [])
        self.assertNotIn("tested_width", result["original_info"])

    def test_api_error_message_terminal_log_and_progress_while_locked(self):
        port, server, thread = _start_test_server(self.root, self.root / "records", self.root / "cfg.json")
        release, entered = threading.Event(), threading.Event()
        replies: list[tuple[int, bytes]] = []

        def post(control: Path):
            body, ctype = _multipart_body([
                ("source", "a.jpg", "image/jpeg", self.good.read_bytes()),
                ("unrelated_photo", "b.jpg", "image/jpeg", control.read_bytes()),
            ])
            status, _, data = _http_request(port, "POST", "/api/fingerprint/self-test", body, {"Content-Type": ctype})
            replies.append((status, data))

        def progress() -> dict:
            status, _, data = _http_request(port, "GET", "/api/fingerprint/self-test/progress")
            self.assertEqual(status, 200)
            return json.loads(data)

        try:
            with mock.patch("sys.stderr") as err:
                post(self.truncated)
            logged = "".join(str(c.args[0]) for c in err.write.call_args_list)
            self.assertIn("Traceback", logged)
            self.assertIn("truncated", logged)
            status, data = replies.pop()
            self.assertEqual(status, 400)
            self.assertIn("「無關照片」：檔案不完整", json.loads(data)["detail"])

            empty = self.root / "empty.jpg"
            empty.write_bytes(b"")
            with mock.patch("sys.stderr"):
                post(empty)
            self.assertIn("「無關照片」：檔案是空的", json.loads(replies.pop()[1])["detail"])
            self.assertEqual(progress(), {"running": False})

            real = fst.match_image_rgb

            def slow_match(*args, **kwargs):
                entered.set()
                release.wait(30)
                return real(*args, **kwargs)

            with mock.patch.object(fst, "match_image_rgb", slow_match):
                worker = threading.Thread(target=post, args=(self.disguised,))
                worker.start()
                self.assertTrue(entered.wait(30))
                started = time.monotonic()
                snap = progress()  # 此時 state.lock 被測試持有
                self.assertLess(time.monotonic() - started, 5)
                self.assertEqual((snap["stage"], snap["current"], snap["total"]), ("variant", 1, 20))
                self.assertIn("elapsed_s", snap)
                release.set()
                worker.join(120)
            self.assertEqual(replies.pop()[0], 200)
            self.assertEqual(progress(), {"running": False})
        finally:
            release.set()
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    unittest.main()
