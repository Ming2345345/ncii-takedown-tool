"""強化版 ORB 第二關（門檻 24）整合、隱私邊界、舊 JSON 相容與 API／自我測試單元測試。"""

from __future__ import annotations

import http.client
import io
import json
import re
import socket
import tempfile
import threading
import time
import unittest
import uuid
import zipfile
from pathlib import Path

import numpy as np
import uvicorn
from PIL import Image

import complaint_pack as cp
import fingerprint as fp
import fingerprint_self_test as fst
import photo_orb_features as orb2
from server import create_app
from test_tracker import synthetic_photo
import tracker as trk


def _multipart_form(
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, str, bytes]],
) -> tuple[bytes, str]:
    boundary = f"----Orb2Boundary{uuid.uuid4().hex}"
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


class Stage2OrbUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)

        cls.base_img = synthetic_photo(202604).resize((640, 480), Image.Resampling.LANCZOS)
        cls.base_path = cls.root / "base.png"
        cls.base_img.save(cls.base_path)
        cls.entry = fp.build_fingerprint_entry(cls.base_path, "base.png")

        # 第二關應該能救的變形
        cls.crop50_path = cls.root / "crop50.png"
        fst._crop(cls.base_img, 0.50).save(cls.crop50_path)

        cls.sticker_path = cls.root / "sticker30.png"
        fst._sticker_occlude(cls.base_img).save(cls.sticker_path)

        cls.recapture_path = cls.root / "recapture.jpg"
        recap_img, _ = fst._recapture_perspective(cls.base_img)
        recap_img.save(cls.recapture_path, format="JPEG", quality=85)

        cls.rot18_path = cls.root / "rot18.png"
        fst._rotate_small(cls.base_img, 18.0).save(cls.rot18_path)

        # 無關圖
        cls.unrelated_paths: list[Path] = []
        for i in range(8):
            p = cls.root / f"unrelated_{i}.png"
            synthetic_photo(91000 + i * 37).resize((640, 480), Image.Resampling.LANCZOS).save(p)
            cls.unrelated_paths.append(p)

    def test_threshold_constant_is_24_and_plain_text_matches_actual_value(self):
        self.assertEqual(orb2.MIN_INLIERS, 24)
        self.assertEqual(fp.DEFAULT_STAGE2_ORB_MIN_INLIERS, 24)
        text = orb2.format_stage2_match_plain(87, orb2.MIN_INLIERS)
        self.assertIn("第二關認得出來", text)
        self.assertIn("疑似", text)
        self.assertIn("請自己再看一眼確認", text)
        self.assertIn("87", text)
        self.assertIn("至少 24 處", text)
        # 白話主句不得出現艱深術語
        for jargon in ("漢明距離", "內點", "單應性", "RANSAC"):
            self.assertNotIn(jargon, text)

    def test_stage2_rescues_hard_transforms_only_when_stage1_misses(self):
        # 1) 原圖在第一關就命中，不得觸發第二關
        orig_res = fp.match_suspicious_file(self.base_path, "base.png", [self.entry])
        self.assertTrue(orig_res["any_match"])
        c0 = orig_res["comparisons"][0]
        self.assertEqual(c0["match_source"], "full")
        self.assertFalse(c0["stage2_orb_matched"])
        self.assertFalse(c0["orb2_checked"])

        # 2) 大幅裁切、貼圖遮擋、翻拍透視、18° 旋轉：第一關認不出，第二關應救回
        thr_pat = re.compile(r"至少 (\d+) 處才算達標")
        for label, path in (
            ("crop50", self.crop50_path),
            ("sticker30", self.sticker_path),
            ("recapture", self.recapture_path),
            ("rot18", self.rot18_path),
        ):
            with self.subTest(transform=label):
                off_res = fp.match_suspicious_file(path, path.name, [self.entry], enable_stage2_orb=False)
                self.assertFalse(off_res["any_match"], f"{label} 關閉第二關時第一關應認不出")

                on_res = fp.match_suspicious_file(path, path.name, [self.entry], enable_stage2_orb=True)
                self.assertTrue(on_res["any_match"], f"{label} 開啟第二關時應救回")
                comp = on_res["comparisons"][0]
                self.assertTrue(comp["stage2_orb_matched"])
                self.assertEqual(comp["match_source"], "stage2_orb")
                self.assertEqual(comp["orb2_threshold"], 24)
                self.assertGreaterEqual(comp["orb2_inliers"], 24)
                self.assertIn("第二關認得出來", comp["match_detail"])
                self.assertIn("疑似", comp["match_detail"])
                self.assertIn("請自己再看一眼確認", comp["match_detail"])
                m = thr_pat.search(comp["match_detail"])
                self.assertIsNotNone(m)
                self.assertEqual(int(m.group(1)), comp["orb2_threshold"])

    def test_unrelated_photos_never_false_match_with_stage2_enabled(self):
        for p in self.unrelated_paths:
            with self.subTest(file=p.name):
                res = fp.match_suspicious_file(p, p.name, [self.entry], enable_stage2_orb=True)
                self.assertFalse(res["any_match"])
                self.assertTrue(res["comparisons"][0]["orb2_checked"])
                self.assertLess(res["comparisons"][0]["orb2_score"], 24)

    def test_privacy_default_export_complaint_pack_and_tracker_exclude_photo_orb(self):
        self.assertTrue(self.entry.get("has_orb2_features"))
        self.assertTrue(self.entry.get("local_features"))

        # 1) 預設 JSON 匯出不含 local_features
        default_json = fp.export_fingerprints_json([self.entry], hide_filenames=True, include_local_features=False)
        self.assertFalse(cp._contains_local_features(default_json))
        self.assertNotIn("local_features", json.dumps(default_json, ensure_ascii=False))

        # 2) CSV 匯出不含局部特徵
        csv_text = fp.export_fingerprints_csv([self.entry], hide_filenames=True)
        self.assertNotIn("local_features", csv_text)
        self.assertNotIn("OR2", csv_text)

        # 3) 勾選本機局部特徵時才納入 JSON，且重新匯入可還原第二關能力
        local_json = fp.export_fingerprints_json([self.entry], hide_filenames=True, include_local_features=True)
        self.assertTrue(cp._contains_local_features(local_json))
        self.assertIn("可反推出大致畫面", local_json["privacy_notice"])
        reimported = fp.parse_imported_fingerprints_json(json.loads(json.dumps(local_json)))
        self.assertTrue(reimported[0]["has_orb2_features"])
        rescued = fp.match_suspicious_file(self.recapture_path, "recapture.jpg", reimported, enable_stage2_orb=True)
        self.assertTrue(rescued["any_match"])
        self.assertEqual(rescued["comparisons"][0]["match_source"], "stage2_orb")

        # 4) 竄改／不合法的照片 local_features 應被拒絕
        bad_json = json.loads(json.dumps(local_json))
        bad_json["items"][0]["local_features"] = "bm90LWEtdmFsaWQtb3JiMi1ibG9i"
        with self.assertRaises(ValueError):
            fp.parse_imported_fingerprints_json(bad_json)

        # 5) 申訴包 ZIP 絕對不得含照片 ORB 特徵（即使最近一次比對是第二關命中）
        match_res = fp.match_suspicious_file(self.recapture_path, "recapture.jpg", [self.entry], enable_stage2_orb=True)
        match_res["comparisons"][0]["entry_label"] = "匿名項目 #1"
        pack = cp.build_complaint_pack_data(
            raw_urls="https://example.invalid/post/123",
            site_name="範例網站",
            discovered_at="2026-12-03",
            content_type="ncii_adult",
            uploader_account="",
            notes="測試申訴包隱私檢查",
            hide_filenames=True,
            include_fingerprints=True,
            include_face_match=False,
            run_dns_lookup=False,
            fp_entries=[self.entry],
            last_fp_match=match_res,
            current_face_job=None,
        )
        self.assertFalse(cp._contains_local_features(pack))
        zip_bytes = cp.build_complaint_pack_zip_bytes(pack)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            for name in zf.namelist():
                content = zf.read(name).decode("utf-8", errors="ignore")
                self.assertNotIn('"local_features"', content, f"申訴包 {name} 不得含 local_features")
                self.assertNotIn("T1IyAQ", content, f"申訴包 {name} 不得含 ORB2 二進位編碼")

        # 若外部試圖偷塞照片 local_features 進申訴包，打包前須拒絕
        tampered = json.loads(json.dumps(pack))
        tampered["fingerprints"]["items"][0]["local_features"] = local_json["items"][0]["local_features"]
        with self.assertRaises(ValueError):
            cp.build_complaint_pack_zip_bytes(tampered)

        # 6) 下架追蹤簿（tracker.enc）絕對不得存入照片第二關 ORB 特徵
        tracker_path = self.root / "tracker_orb2_privacy.enc"
        store = trk.TrackerStore(tracker_path)
        key = store.initialize("StrongTestPassword!2026")
        with store.transaction(key, write=True) as book:
            trk.import_complaint(book, pack, local_entries=[self.entry])
        with store.transaction(key, write=False) as raw_book:
            self.assertGreaterEqual(len(raw_book["fingerprints"]), 1)
            for fp_item in raw_book["fingerprints"].values():
                self.assertNotIn("local_features", fp_item)
            exported_tracker = trk.export_tracker_json(raw_book)
            self.assertNotIn("local_features", json.dumps(exported_tracker, ensure_ascii=False))

    def test_legacy_json_still_works_and_shows_plain_rebuild_hint(self):
        # 舊版無 local_features 的 JSON 匯入後原圖仍可命中；若第一關認不出，白話提示需重新建立
        legacy_json = fp.export_fingerprints_json([self.entry], hide_filenames=False, include_local_features=False)
        legacy_json["schema_version"] = "local-pdq-vpdq/1.2"
        imported = fp.parse_imported_fingerprints_json(legacy_json)
        self.assertFalse(imported[0]["has_orb2_features"])

        orig_hit = fp.match_suspicious_file(self.base_path, "base.png", imported, enable_stage2_orb=True)
        self.assertTrue(orig_hit["any_match"])

        miss_res = fp.match_suspicious_file(self.crop50_path, "crop50.png", imported, enable_stage2_orb=True)
        self.assertFalse(miss_res["any_match"])
        self.assertEqual(miss_res["orb2_missing_count"], 1)
        comp = miss_res["comparisons"][0]
        self.assertTrue(comp["orb2_missing_features"])
        self.assertIn("重新加入原照片", comp["orb2_hint"])


class Stage2OrbApiTests(unittest.TestCase):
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

    def test_api_defaults_toggle_and_self_test_stage2_variants(self):
        st, listing = self._req("GET", "/api/fingerprint/list")
        self.assertEqual(st, 200)
        self.assertTrue(listing["defaults"]["enable_stage2_orb"])
        self.assertEqual(listing["defaults"]["stage2_orb_min_inliers"], 24)

        img = synthetic_photo(55123).resize((640, 480), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        body, ctype = _multipart_form([], [("files", "known.png", "image/png", buf.getvalue())])
        st, added = self._req("POST", "/api/fingerprint/add", body=body, headers={"Content-Type": ctype})
        self.assertEqual(st, 200)
        self.assertTrue(added["entries"][0]["has_orb2_features"])

        # 翻拍透視：開第二關應命中、關第二關應未命中
        recap_img, recap_bytes = fst._recapture_perspective(img)
        _ = recap_img
        b_on, ct_on = _multipart_form(
            [("enable_stage2_orb", "true")],
            [("file", "recap.jpg", "image/jpeg", recap_bytes)],
        )
        st, res_on = self._req("POST", "/api/fingerprint/match", body=b_on, headers={"Content-Type": ct_on})
        self.assertEqual(st, 200)
        self.assertTrue(res_on["any_match"])
        self.assertEqual(res_on["comparisons"][0]["match_source"], "stage2_orb")
        self.assertEqual(res_on["comparisons"][0]["orb2_threshold"], 24)

        b_off, ct_off = _multipart_form(
            [("enable_stage2_orb", "false")],
            [("file", "recap.jpg", "image/jpeg", recap_bytes)],
        )
        st, res_off = self._req("POST", "/api/fingerprint/match", body=b_off, headers={"Content-Type": ct_off})
        self.assertEqual(st, 200)
        self.assertFalse(res_off["any_match"])

        # 自我測試：確認新增第二關能救與做不到的變形皆誠實呈現
        ctrl_buf = io.BytesIO()
        synthetic_photo(88877).resize((480, 360), Image.Resampling.LANCZOS).save(ctrl_buf, format="PNG")
        st_body, st_ct = _multipart_form(
            [("enable_stage2_orb", "true")],
            [
                ("source", "source.png", "image/png", buf.getvalue()),
                ("unrelated_photo", "ctrl.png", "image/png", ctrl_buf.getvalue()),
            ],
        )
        st, st_data = self._req("POST", "/api/fingerprint/self-test", body=st_body, headers={"Content-Type": st_ct})
        self.assertEqual(st, 200)
        self.assertEqual(st_data["stage2_orb_min_inliers"], 24)
        by_key = {r["key"]: r for r in st_data["rows"]}
        for k in ("crop50", "sticker30", "recapture"):
            self.assertTrue(by_key[k]["matched"], f"{k} 應由第二關救回：{by_key[k]['plain_summary']}")
            self.assertEqual(by_key[k]["match_source"], "stage2_orb")
            self.assertIn("第二關認得出來", by_key[k]["plain_summary"])
            self.assertIn("24", by_key[k]["plain_summary"])
        self.assertFalse(by_key["combo_crop_wm_color"]["matched"])
        self.assertFalse(by_key["unrelated"]["matched"])


if __name__ == "__main__":
    unittest.main()
