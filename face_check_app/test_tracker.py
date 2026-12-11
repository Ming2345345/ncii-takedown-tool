"""以不含人物的合成圖案驗證追蹤簿。"""

from __future__ import annotations

import base64
import io
import json
import random
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, ImageDraw

from complaint_pack import build_complaint_pack_data, build_complaint_pack_zip_bytes
from fingerprint import build_fingerprint_entry
from fingerprint_self_test import run_self_test
from server import _temporary_fingerprint_input
from tracker import (
    FILE_MAGIC,
    SCHEMA,
    TrackerConflict,
    TrackerError,
    TrackerLocked,
    TrackerStore,
    add_report,
    deadlines,
    import_complaint,
    match_reupload,
    new_case,
    overdue_draft,
    read_complaint_pack,
    set_status,
    timeline_html,
)


FIXED = datetime(2026, 11, 25, 3, tzinfo=timezone.utc)
URL = "https://example.test/發現處"


def synthetic_photo(seed: int = 43) -> Image.Image:
    randomizer = random.Random(seed)
    image = Image.new("RGB", (640, 480), "#e7f2ed")
    draw = ImageDraw.Draw(image)
    for index in range(80):
        x, y = randomizer.randrange(600), randomizer.randrange(440)
        color = tuple(randomizer.randrange(256) for _ in range(3))
        bounds = (x, y, x + randomizer.randrange(10, 100), y + randomizer.randrange(10, 100))
        (draw.ellipse if index % 2 else draw.rectangle)(bounds, fill=color)
    return image


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.book = {"schema_version": SCHEMA, "cases": [], "fingerprints": {}}

    def test_create_duplicate_and_independent_status_history(self):
        case = new_case(self.book["cases"], url=URL, notes="請保留這則備註", now=FIXED)
        with self.assertRaises(TrackerConflict):
            new_case(self.book["cases"], url="https://EXAMPLE.test:443/發現處")
        add_report(case, "siarc", FIXED.isoformat(), now=FIXED)
        set_status(case, "deindexed", "搜尋結果未顯示", now=FIXED + timedelta(hours=1))
        self.assertIsNotNone(case["deindexed_at"])
        self.assertIsNone(case["removed_at"])
        set_status(case, "removed", now=FIXED + timedelta(hours=2))
        self.assertEqual([item["status"] for item in case["history"]], ["pending", "reported", "deindexed", "removed"])
        self.assertEqual(case["history"][2]["at"], (FIXED + timedelta(hours=1)).isoformat())
        self.assertEqual(case["history"][2]["notes"], "搜尋結果未顯示")
        self.assertNotEqual(case["removed_at"], case["deindexed_at"])
        self.assertEqual(case["hostname"], "example.test")

    def test_48_hours_and_receipt_correction(self):
        case = new_case([], url=URL, now=FIXED)
        report = add_report(case, "tida", FIXED.isoformat(), now=FIXED)
        first = deadlines(case, now=FIXED + timedelta(hours=48))[0]
        self.assertTrue(first["estimated"])
        self.assertTrue(first["overdue"])
        self.assertIn("依送出時間估算", overdue_draft(case, report["id"], now=FIXED + timedelta(hours=48)))

        receipt = FIXED + timedelta(hours=1)
        add_report(case, "tida", FIXED.isoformat(), receipt.isoformat(), now=receipt)
        self.assertEqual(len(case["reports"]), 1)
        self.assertEqual(case["history"][-1]["kind"], "receipt")
        self.assertFalse(deadlines(case, now=FIXED + timedelta(hours=48))[0]["overdue"])
        cutoff = FIXED + timedelta(hours=49)
        set_status(case, "deindexed", now=cutoff - timedelta(seconds=1))
        self.assertTrue(deadlines(case, now=cutoff)[0]["overdue"])
        self.assertIn("草稿，送出前請確認", overdue_draft(case, report["id"], now=cutoff))
        set_status(case, "removed", now=cutoff)
        self.assertFalse(deadlines(case, now=cutoff)[0]["overdue"])
        self.assertTrue(deadlines(case, now=cutoff)[0]["resolved"])
        with self.assertRaises(TrackerError):
            overdue_draft(case, report["id"], now=cutoff)

    def test_child_24_hours_only_after_platform_receipt(self):
        case = new_case([], url=URL, content_type="minor_suspected", now=FIXED)
        add_report(case, "iwin", FIXED.isoformat(), now=FIXED)
        self.assertEqual(deadlines(case, now=FIXED + timedelta(hours=30)), [])
        received = FIXED + timedelta(minutes=30)
        report = add_report(case, "iwin", FIXED.isoformat(), received.isoformat(), now=received)
        cutoff = received + timedelta(hours=24)
        self.assertFalse(deadlines(case, now=cutoff - timedelta(seconds=1))[0]["overdue"])
        self.assertTrue(deadlines(case, now=cutoff)[0]["overdue"])
        self.assertIn("第 8 條", overdue_draft(case, report["id"], now=cutoff))
        set_status(case, "restricted", now=cutoff)
        self.assertFalse(deadlines(case, now=cutoff)[0]["overdue"])
        self.assertIsNone(case["removed_at"])

    def test_adult_stopncii_and_unconfirmed_other_have_no_countdown(self):
        case = new_case([], url=URL, now=FIXED)
        for recipient in ("siarc", "stopncii", "other"):
            add_report(case, recipient, FIXED.isoformat(), FIXED.isoformat(), now=FIXED)
        self.assertEqual(deadlines(case, now=FIXED + timedelta(days=7)), [])

    def test_import_zip_and_json_preserves_cases_and_sanitizes_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "不應保留的檔名.png"
            synthetic_photo().save(path)
            entry = build_fingerprint_entry(path, path.name)
        pack = build_complaint_pack_data(
            raw_urls=[URL, "https://example.test/另一處", "無法解析"],
            site_name="測試平台", discovered_at="2026-11-25T03:00:00+00:00",
            notes="已整理的備註", fp_entries=[entry], hide_filenames=False,
        )
        first = import_complaint(self.book, read_complaint_pack(build_complaint_pack_zip_bytes(pack)))
        self.assertEqual(first, {"created": 2, "updated": 0, "skipped": 0, "invalid": 1})
        self.assertEqual(len(self.book["fingerprints"]), 1)
        case = self.book["cases"][0]
        self.assertEqual(case["discovered_at"], FIXED.isoformat())
        self.assertEqual(case["notes"], "已整理的備註")
        self.assertEqual(case["reports"], [])
        self.assertNotIn(path.name, json.dumps(self.book, ensure_ascii=False))
        pack["incident"]["notes"] = "重複匯入"
        second = import_complaint(self.book, read_complaint_pack(json.dumps(pack).encode()))
        self.assertEqual(second["skipped"], 2)
        self.assertEqual(case["notes"], "已整理的備註")

    def test_import_preserves_free_text_discovery_and_escapes_html(self):
        pack = build_complaint_pack_data(raw_urls=URL, discovered_at="約昨晚", notes="<img src='https://example.test/x'>")
        import_complaint(self.book, pack)
        record = self.book["cases"][0]
        self.assertIsNone(record["discovered_at"])
        self.assertEqual(record["discovered_at_text"], "約昨晚")
        timeline = timeline_html(self.book)
        self.assertIn("約昨晚", timeline)
        self.assertIn("&lt;img", timeline)
        self.assertNotIn("<img", timeline)
        self.assertNotIn("<script", timeline)

    def test_photo_match_and_unrelated_then_link_only_matched_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, crop, unrelated = (root / f"{name}.png" for name in ("source", "crop", "unrelated"))
            image = synthetic_photo()
            image.save(source)
            image.crop((32, 24, 608, 456)).save(crop)
            synthetic_photo(196).save(unrelated)
            pack = build_complaint_pack_data(raw_urls=URL, fp_entries=[build_fingerprint_entry(source, source.name)])
            import_complaint(self.book, pack)
            case = self.book["cases"][0]
            with self.assertRaises(TrackerError):
                match_reupload(self.book, crop, root)
            add_report(case, "other", FIXED.isoformat(), now=FIXED)
            hit = match_reupload(self.book, crop, root)["hits"][0]
            self.assertEqual(hit["case_id"], case["id"])
            self.assertEqual(match_reupload(self.book, unrelated, root)["hits"], [])
            linked = new_case(
                self.book["cases"], url="https://example.test/再次出現",
                related_case_id=hit["case_id"], fingerprint_ids=hit["fingerprint_ids"], now=FIXED,
            )
            self.assertEqual(linked["related_case_id"], case["id"])
            self.assertEqual(linked["fingerprint_ids"], hit["fingerprint_ids"])
            self.assertEqual(linked["reports"], [])
            self_test = run_self_test(source, unrelated, root)
            self.assertEqual(self_test["media_type"], "image")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "需要本機 FFmpeg 與 ffprobe")
    def test_vpdq_round_trip_and_video_match(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for frame in range(6):
                synthetic_photo(200 + frame).save(root / f"{frame}.png")
            video = root / "test.mp4"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-framerate", "1", "-i", str(root / "%d.png"),
                 "-r", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
                check=True, capture_output=True,
            )
            pack = build_complaint_pack_data(raw_urls=URL, fp_entries=[build_fingerprint_entry(video, video.name)])
            import_complaint(self.book, read_complaint_pack(build_complaint_pack_zip_bytes(pack)))
            case = self.book["cases"][0]
            add_report(case, "other", FIXED.isoformat(), now=FIXED)
            self.assertEqual(match_reupload(self.book, video, root)["hits"][0]["case_id"], case["id"])

    def test_password_and_storage_excludes_image_bytes(self):
        image_buffer = io.BytesIO()
        synthetic_photo().save(image_buffer, format="PNG")
        image_bytes = image_buffer.getvalue()
        embedded = base64.b64encode(image_bytes).decode()
        pack = build_complaint_pack_data(raw_urls=URL, notes="測試備註")
        pack["face_match"] = {"thumbnail": embedded, "face_embedding": [0.25, 0.5, 0.75]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vault" / "tracker.enc"
            store = TrackerStore(path)
            key = store.initialize("合成資料專用的錯誤密碼測試示例")
            with store.transaction(key, write=True) as book:
                import_complaint(book, pack)
                self.assertNotIn(embedded, json.dumps(book))
                self.assertNotIn("face_embedding", json.dumps(book))
            payload = path.read_bytes()
            self.assertTrue(payload.startswith(FILE_MAGIC))
            self.assertNotIn(image_bytes[16:80], payload)
            self.assertNotIn(URL.encode(), payload)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(TrackerLocked):
                TrackerStore(path).unlock("另一組錯誤的密碼用於驗證")
            reopened = TrackerStore(path).unlock("合成資料專用的錯誤密碼測試示例")
            with store.transaction(reopened) as book:
                self.assertEqual(book["cases"][0]["url"], URL)

    def test_rejects_data_urls_and_invalid_complaint_packs(self):
        with self.assertRaises(TrackerError):
            new_case([], url="data:image/png;base64,YWJj")
        with self.assertRaises(TrackerError):
            new_case([], url=URL, notes="data:image/png;base64,YWJj")
        with self.assertRaises(TrackerError):
            read_complaint_pack(b'{"schema_version":"unrelated"}')

    def test_match_temporary_file_is_removed_on_success_and_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            image = io.BytesIO()
            synthetic_photo().save(image, format="PNG")
            uploaded_bytes = image.getvalue()
            for fail in (False, True):
                upload = UploadFile(io.BytesIO(uploaded_bytes), filename="測試圖.png")
                try:
                    with _temporary_fingerprint_input(upload, path, ".png") as temporary:
                        self.assertTrue(temporary.is_file())
                        if fail:
                            raise RuntimeError("模擬指紋比對失敗")
                except RuntimeError:
                    self.assertTrue(fail)
                self.assertTrue(upload.file.closed)
                self.assertEqual(list(path.iterdir()), [])

    def test_failed_encrypted_transaction_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as folder:
            store = TrackerStore(Path(folder) / "tracker.enc")
            key = store.initialize("驗證部分失敗時不會改到上次存檔")
            original = store.path.read_bytes()
            with self.assertRaises(TrackerError):
                with store.transaction(key, write=True) as book:
                    new_case(book["cases"], url=URL)
                    new_case(book["cases"], url="data:image/png;base64,YWJj")
            self.assertEqual(store.path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
