"""指紋自我測試：白話文字、兩區總結、永久紀錄保留、重啟續存、刪除、0700 權限與 iCloud 警告測試。"""

from __future__ import annotations

import http.client
import io
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
import uuid
import zipfile
from pathlib import Path

import uvicorn
from PIL import Image

from fingerprint import META_DEFAULT_DISTANCE_THRESHOLD
from fingerprint_self_test import (
    DEFAULT_SELF_TEST_DIR,
    DOWNLOAD_PRIVACY_REMINDER,
    build_overall_summary,
    build_plain_explanation,
    build_self_test_zip_bytes,
    check_icloud_sync_path,
    run_self_test,
)
from server import create_app
from test_tracker import synthetic_photo


def _multipart_body(files: list[tuple[str, str, str, bytes]]) -> tuple[bytes, str]:
    boundary = f"----SelfTestBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for field, filename, content_type, data in files:
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(data)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _start_test_server(root: Path, self_test_dir: Path, config_path: Path | None = None):
    port = _free_port()
    app = create_app(
        photos_dir=root / "empty_photos",
        model_root=root / "empty_models",
        prefer_coreml=False,
        tracker_path=root / "tracker.enc",
        self_test_dir=self_test_dir,
        self_test_config_path=config_path,
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(80):
        if server.started:
            break
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("測試伺服器未能在時限內啟動")
    return port, server, thread


def _http_request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


class PlainExplanationTests(unittest.TestCase):
    def test_plain_explanation_hit(self):
        out = build_plain_explanation(
            key="jpeg70",
            label="JPEG 壓縮（品質 70）",
            media_type="image",
            matched=True,
            distance=0,
            original_distance=0,
            match_source="full",
            match_detail="原圖全圖命中（距離 0）",
            low_quality=False,
        )
        self.assertEqual(out["status_badge"], "認得出來")
        self.assertIn("✅ 認得出來", out["plain_summary"])
        self.assertIn("256 個比對點有 0 個不同", out["plain_summary"])
        self.assertIn(f"{META_DEFAULT_DISTANCE_THRESHOLD} 個以內就算同一份", out["plain_summary"])
        self.assertIn("漢明距離 0 / 256", out["technical_detail"])
        self.assertIn(f"≤{META_DEFAULT_DISTANCE_THRESHOLD}", out["technical_detail"])

    def test_plain_explanation_deborder_hit(self):
        out = build_plain_explanation(
            key="letterbox",
            label="模擬手機螢幕錄影（上下黑邊與操作條）",
            media_type="video",
            matched=True,
            distance=0,
            original_distance=34,
            match_source="deborder",
            match_detail="含去邊框影格命中（最近距離 0）",
            low_quality=False,
        )
        self.assertEqual(out["status_badge"], "認得出來")
        self.assertIn("✅ 認得出來", out["plain_summary"])
        self.assertIn("直接比差 34 點", out["plain_summary"])
        self.assertIn(f"超過 {META_DEFAULT_DISTANCE_THRESHOLD}", out["plain_summary"])
        self.assertIn("自動去掉黑邊／邊框後只差 0 點", out["plain_summary"])
        self.assertIn("原圖原方向距離 34 / 256", out["technical_detail"])

    def test_plain_explanation_miss(self):
        out = build_plain_explanation(
            key="rotate5",
            label="斜角旋轉 5°",
            media_type="image",
            matched=False,
            distance=88,
            original_distance=88,
            match_source="none",
            match_detail="未達命中條件",
            low_quality=False,
        )
        self.assertEqual(out["status_badge"], "認不出來")
        self.assertIn("❌ 認不出來", out["plain_summary"])
        self.assertIn("88 個不同", out["plain_summary"])
        self.assertIn(f"超過 {META_DEFAULT_DISTANCE_THRESHOLD}", out["plain_summary"])
        self.assertIn("斜角旋轉", out["plain_summary"])

    def test_plain_explanation_rotation_hit(self):
        out = build_plain_explanation(
            key="rotate5",
            label="斜角旋轉 5°",
            media_type="image",
            matched=True,
            distance=6,
            original_distance=50,
            match_source="rotation",
            match_detail="這張圖大約歪了 5°，轉正後差 6 點（轉正時 26 點以內才算同一張，比一般 31 點更嚴格）",
            low_quality=False,
            rotation_matched=True,
            rotation_angle=-5.0,
            estimated_tilt_deg=5.0,
            rotation_threshold=26,
        )
        self.assertEqual(out["status_badge"], "認得出來")
        self.assertIn(
            "✅ 認得出來：這張圖大約歪了 5°，轉正後差 6 點（轉正時 26 點以內才算同一張，比一般 31 點更嚴格）。",
            out["plain_summary"],
        )
        self.assertIn("自動轉正角度：約 5°", out["technical_detail"])
        self.assertIn("本次轉正門檻：≤26", out["technical_detail"])

        out_region = build_plain_explanation(
            key="rotate10",
            label="斜角旋轉 10°",
            media_type="image",
            matched=True,
            distance=24,
            original_distance=68,
            match_source="rotation",
            match_detail="這張圖大約歪了 10°，轉正後差 24 點（轉正時 28 點以內才算同一張，比一般 31 點更嚴格）",
            low_quality=False,
            rotation_matched=True,
            rotation_angle=-10.0,
            estimated_tilt_deg=10.0,
            rotation_threshold=28,
        )
        self.assertIn("轉正時 28 點以內才算同一張，比一般 31 點更嚴格", out_region["plain_summary"])
        self.assertIn("本次轉正門檻：≤28", out_region["technical_detail"])

    def test_plain_explanation_region_hit_and_low_quality_and_control(self):
        region = build_plain_explanation(
            key="crop25",
            label="裁掉 25%",
            media_type="image",
            matched=True,
            distance=16,
            original_distance=58,
            match_source="region_consensus",
            match_detail="同方向 3 區塊共識命中（距離 16）",
            low_quality=False,
        )
        self.assertIn("✅ 認得出來", region["plain_summary"])
        self.assertIn("畫面內部區塊", region["plain_summary"])

        low_q = build_plain_explanation(
            key="jpeg40",
            label="JPEG 壓縮（品質 40）",
            media_type="image",
            matched=False,
            distance=None,
            original_distance=None,
            match_source="none",
            match_detail="品質不足，無法判定",
            low_quality=True,
        )
        self.assertEqual(low_q["status_badge"], "無法判定")
        self.assertIn("無法判定", low_q["plain_summary"])

        ctrl_ok = build_plain_explanation(
            key="unrelated",
            label="無關照片（反向對照）",
            media_type="image",
            matched=False,
            distance=112,
            original_distance=112,
            match_source="none",
            match_detail="未達命中條件",
            low_quality=False,
            role="control",
        )
        self.assertEqual(ctrl_ok["status_badge"], "正常未誤認")
        self.assertIn("沒有誤認", ctrl_ok["plain_summary"])

    def test_overall_summary_and_icloud_path_warnings(self):
        rows = [{"role": "variant", "matched": True}] * 11 + [
            {"role": "variant", "matched": False},
            {"role": "control", "matched": False, "low_quality": False},
        ]
        self.assertEqual(
            build_overall_summary({"rows": rows}),
            "原檔變形 12 種中認出 11 種；無關照片沒有被誤認。",
        )
        rows_fp = rows[:-1] + [{"role": "control", "matched": True, "low_quality": False}]
        self.assertIn("無關照片被誤認為相似", build_overall_summary({"rows": rows_fp}))
        self.assertIn("未加選無關照片對照", build_overall_summary({"rows": rows[:-1]}))

        # 預設家目錄位置不應出現 iCloud 警告
        default_risk, default_msg = check_icloud_sync_path(DEFAULT_SELF_TEST_DIR)
        self.assertFalse(default_risk, default_msg)
        self.assertEqual(DEFAULT_SELF_TEST_DIR.parent, Path.home())

        # Desktop、Documents、iCloud Drive 皆應發出警告
        for risky in (
            Path.home() / "Desktop" / "selftest",
            Path.home() / "Documents" / "selftest",
            Path.home() / "Library" / "Mobile Documents" / "com~apple~CloudDocs" / "selftest",
        ):
            with self.subTest(path=str(risky)):
                is_risk, msg = check_icloud_sync_path(risky)
                self.assertTrue(is_risk)
                self.assertIn("iCloud", msg)


class SelfTestApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.records_root = cls.root / "persistent_records"
        cls.config_path = cls.root / "selftest_config.json"

        cls.photo_path = cls.root / "synthetic_source.png"
        base_img = synthetic_photo(101).resize((480, 320), Image.Resampling.LANCZOS)
        base_img.save(cls.photo_path, format="PNG")
        cls.photo_bytes = cls.photo_path.read_bytes()

        cls.control_path = cls.root / "synthetic_control.png"
        synthetic_photo(999).resize((400, 300), Image.Resampling.LANCZOS).save(cls.control_path, format="PNG")
        cls.control_bytes = cls.control_path.read_bytes()

        cls.video_path = None
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            frame_dir = cls.root / "vid_frames"
            frame_dir.mkdir()
            for i in range(4):
                synthetic_photo(300 + i).resize((320, 240), Image.Resampling.LANCZOS).save(frame_dir / f"{i}.png")
            cls.video_path = cls.root / "synthetic_video.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "error", "-framerate", "1",
                    "-i", str(frame_dir / "%d.png"), "-r", "12",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cls.video_path),
                ],
                check=True, capture_output=True,
            )

        cls.port, cls.server, cls.thread = _start_test_server(
            cls.root, cls.records_root, cls.config_path
        )

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5)

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        return _http_request(self.port, method, path, body=body, headers=headers)

    def setUp(self):
        # 確保每項測試在乾淨紀錄狀態開始
        self._request("DELETE", "/api/fingerprint/self-test/records")

    def test_photo_record_persists_files_permissions_zip_and_clear_video_keeps_record(self):
        body, ctype = _multipart_body([
            ("source", "source.png", "image/png", self.photo_bytes),
            ("unrelated_photo", "control.png", "image/png", self.control_bytes),
        ])
        status, headers, raw = self._request(
            "POST", "/api/fingerprint/self-test", body=body, headers={"Content-Type": ctype}
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="ignore"))
        self.assertEqual(headers.get("cache-control"), "no-store")
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["media_type"], "image")
        self.assertEqual(data["distance_threshold"], META_DEFAULT_DISTANCE_THRESHOLD)
        self.assertEqual(data["download_reminder"], DOWNLOAD_PRIVACY_REMINDER)
        self.assertIn("原檔變形 20 種中認出", data["overall_summary"])
        self.assertIn("無關照片沒有被誤認", data["overall_summary"])

        record_id = data["record_id"]
        record_dir = self.records_root / record_id
        self.assertTrue(record_dir.is_dir())
        # 驗證根目錄與紀錄資料夾權限都是 0700
        self.assertEqual(oct(self.records_root.stat().st_mode & 0o777), "0o700")
        self.assertEqual(oct(record_dir.stat().st_mode & 0o777), "0o700")

        # 驗證獨立資料夾包含原檔副本、無關對照副本、result.json、README.txt 與依變形命名的變形檔
        for required_name in (
            "original.png",
            "unrelated_control.png",
            "result.json",
            "README.txt",
            "jpeg_q70.jpg",
            "crop_25.png",
            "screenshot_frame.png",
            "rotate_90.png",
            "rotate_3deg.png",
            "rotate_5deg.png",
            "rotate_10deg.png",
            "rotate_15deg.png",
            "crop_50_center.png",
            "occlude_sticker_30.png",
            "recapture_perspective.jpg",
            "heavy_watermark.jpg",
            "combo_crop_wm_color.jpg",
        ):
            p = record_dir / required_name
            self.assertTrue(p.is_file(), f"缺少必要檔案：{required_name}")
            self.assertEqual(oct(p.stat().st_mode & 0o777), "0o600")
        self.assertEqual((record_dir / "original.png").read_bytes(), self.photo_bytes)
        self.assertEqual((record_dir / "unrelated_control.png").read_bytes(), self.control_bytes)

        variant_rows = [r for r in data["rows"] if r["role"] == "variant"]
        control_rows = [r for r in data["rows"] if r["role"] == "control"]
        self.assertEqual(len(variant_rows), 20)
        self.assertEqual(len(control_rows), 1)
        by_key = {r["key"]: r for r in variant_rows}
        for k in ("rotate3", "rotate5", "rotate10"):
            self.assertTrue(by_key[k]["matched"], f"預期 {k} 應命中：{by_key[k]['plain_summary']}")
            self.assertIn("轉正後差", by_key[k]["plain_summary"])
            rot_thr = by_key[k]["rotation_threshold"]
            self.assertIn(rot_thr, (22, 26, 28))
            self.assertIn(
                f"轉正時 {rot_thr} 點以內才算同一張，比一般 {META_DEFAULT_DISTANCE_THRESHOLD} 點更嚴格",
                by_key[k]["plain_summary"],
            )
        # 預設開啟第二關時，大幅裁切、貼圖遮擋、翻拍透視與 15° 皆可由第二關救回；極端組合變形誠實顯示未命中
        for k in ("crop50", "sticker30", "recapture", "rotate15"):
            self.assertTrue(by_key[k]["matched"], f"預期 {k} 應由第二關救回：{by_key[k]['plain_summary']}")
        self.assertFalse(by_key["combo_crop_wm_color"]["matched"], "極端組合變形應誠實顯示未命中")

        fetched_by_key: dict[str, bytes] = {}
        for row in variant_rows:
            self.assertTrue(row["plain_summary"])
            self.assertTrue(row["technical_detail"])
            art = row["artifact"]
            v_status, v_headers, v_bytes = self._request("GET", art["variant_url"])
            self.assertEqual(v_status, 200)
            self.assertEqual(v_headers.get("cache-control"), "no-store")
            self.assertNotEqual(v_bytes, self.photo_bytes)
            fetched_by_key[row["key"]] = v_bytes

            p_status, _, p_bytes = self._request("GET", art["preview_url"])
            self.assertEqual(p_status, 200)
            with Image.open(io.BytesIO(p_bytes)) as img:
                self.assertEqual((img.width, img.height), (art["width"], art["height"]))

            o_status, _, o_bytes = self._request("GET", art["original_preview_url"])
            self.assertEqual(o_status, 200)
            with Image.open(io.BytesIO(o_bytes)) as orig_img:
                self.assertEqual((orig_img.width, orig_img.height), (480, 320))

        # 驗證尺寸確有實際變化
        with Image.open(io.BytesIO(fetched_by_key["resize"])) as img:
            self.assertEqual((img.width, img.height), (240, 160))
        with Image.open(io.BytesIO(fetched_by_key["rotate"])) as img:
            self.assertEqual((img.width, img.height), (320, 480))
        with Image.open(io.BytesIO(fetched_by_key["screenshot"])) as img:
            self.assertGreater(img.height, 320)
        with Image.open(io.BytesIO(fetched_by_key["crop25"])) as img:
            self.assertLess(img.width, 480)
            self.assertLess(img.height, 320)

        # 下載全部 ZIP 並檢查內含 README.txt、result.json、原檔與變形檔
        z_status, z_headers, z_bytes = self._request("GET", data["download_all_url"])
        self.assertEqual(z_status, 200)
        self.assertIn("application/zip", z_headers.get("content-type", ""))
        with zipfile.ZipFile(io.BytesIO(z_bytes)) as zf:
            names = set(zf.namelist())
            self.assertIn("README.txt", names)
            self.assertIn("result.json", names)
            self.assertIn("original.png", names)
            self.assertIn("unrelated_control.png", names)
            readme_txt = zf.read("README.txt").decode("utf-8")
            self.assertIn(DOWNLOAD_PRIVACY_REMINDER, readme_txt)
            self.assertIn(str(META_DEFAULT_DISTANCE_THRESHOLD), readme_txt)
            self.assertIn("原檔的變形版本", readme_txt)
            self.assertIn("無關照片對照", readme_txt)
            for row in variant_rows:
                fname = row["artifact"]["filename"]
                self.assertIn(fname, names)
                self.assertEqual(zf.read(fname), fetched_by_key[row["key"]])
                self.assertIn(row["plain_summary"], readme_txt)

        # 呼叫「清除暫存」(/api/video/clear) 不應動到測試紀錄！
        self.assertEqual(self._request("POST", "/api/video/clear")[0], 200)
        self.assertTrue(record_dir.is_dir())
        self.assertEqual(self._request("GET", variant_rows[0]["artifact"]["variant_url"])[0], 200)

    def test_delete_single_and_delete_all_removes_folders(self):
        body1, ctype1 = _multipart_body([("source", "p1.png", "image/png", self.photo_bytes)])
        s1, _, raw1 = self._request("POST", "/api/fingerprint/self-test", body=body1, headers={"Content-Type": ctype1})
        self.assertEqual(s1, 200)
        rec1 = json.loads(raw1.decode("utf-8"))

        body2, ctype2 = _multipart_body([("source", "p2.png", "image/png", self.control_bytes)])
        s2, _, raw2 = self._request("POST", "/api/fingerprint/self-test", body=body2, headers={"Content-Type": ctype2})
        self.assertEqual(s2, 200)
        rec2 = json.loads(raw2.decode("utf-8"))

        dir1 = self.records_root / rec1["record_id"]
        dir2 = self.records_root / rec2["record_id"]
        self.assertTrue(dir1.is_dir())
        self.assertTrue(dir2.is_dir())

        # 兩筆紀錄皆保留於清單中
        l_status, _, l_raw = self._request("GET", "/api/fingerprint/self-test/records")
        self.assertEqual(l_status, 200)
        ids = {r["record_id"] for r in json.loads(l_raw.decode("utf-8"))["records"]}
        self.assertEqual(ids, {rec1["record_id"], rec2["record_id"]})

        # 刪除單筆紀錄：資料夾從磁碟消失，API 回 404，另一筆仍保留
        d1_status, _, _ = self._request("DELETE", f"/api/fingerprint/self-test/records/{rec1['record_id']}")
        self.assertEqual(d1_status, 200)
        self.assertFalse(dir1.exists())
        self.assertTrue(dir2.is_dir())
        self.assertEqual(self._request("GET", rec1["rows"][0]["artifact"]["variant_url"])[0], 404)
        self.assertEqual(self._request("GET", rec1["download_all_url"])[0], 404)
        self.assertEqual(self._request("GET", rec2["rows"][0]["artifact"]["variant_url"])[0], 200)

        # 全部刪除：剩餘資料夾也從磁碟消失
        da_status, _, da_raw = self._request("DELETE", "/api/fingerprint/self-test/records")
        self.assertEqual(da_status, 200)
        self.assertEqual(json.loads(da_raw.decode("utf-8"))["deleted_count"], 1)
        self.assertFalse(dir2.exists())
        self.assertEqual(self._request("GET", rec2["rows"][0]["artifact"]["variant_url"])[0], 404)

    def test_records_survive_server_restart(self):
        restart_dir = self.root / "restart_records"
        # 第一個伺服器執行自我測試後完全關閉
        port1, srv1, th1 = _start_test_server(self.root, restart_dir)
        try:
            body, ctype = _multipart_body([
                ("source", "source.png", "image/png", self.photo_bytes),
                ("unrelated_photo", "control.png", "image/png", self.control_bytes),
            ])
            st, _, raw = _http_request(
                port1, "POST", "/api/fingerprint/self-test", body=body, headers={"Content-Type": ctype}
            )
            self.assertEqual(st, 200)
            created = json.loads(raw.decode("utf-8"))
        finally:
            srv1.should_exit = True
            th1.join(timeout=5)

        # 第二個伺服器重啟並指向同一個紀錄資料夾，先前的紀錄與變形檔必須仍在
        port2, srv2, th2 = _start_test_server(self.root, restart_dir)
        try:
            st_list, _, raw_list = _http_request(port2, "GET", "/api/fingerprint/self-test/records")
            self.assertEqual(st_list, 200)
            listed = json.loads(raw_list.decode("utf-8"))["records"]
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["record_id"], created["record_id"])
            self.assertEqual(listed[0]["overall_summary"], created["overall_summary"])

            st_get, _, raw_get = _http_request(
                port2, "GET", f"/api/fingerprint/self-test/records/{created['record_id']}"
            )
            self.assertEqual(st_get, 200)
            loaded = json.loads(raw_get.decode("utf-8"))
            self.assertEqual(len(loaded["rows"]), len(created["rows"]))

            st_var, _, var_bytes = _http_request(port2, "GET", loaded["rows"][0]["artifact"]["variant_url"])
            self.assertEqual(st_var, 200)
            self.assertGreater(len(var_bytes), 0)

            st_zip, _, zip_bytes = _http_request(port2, "GET", loaded["download_all_url"])
            self.assertEqual(st_zip, 200)
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                self.assertIn("README.txt", zf.namelist())
        finally:
            srv2.should_exit = True
            th2.join(timeout=5)

    def test_settings_endpoint_warns_on_icloud_path(self):
        icloud_like = self.root / "Mobile Documents" / "com~apple~CloudDocs" / "selftest_warn"
        st, _, raw = self._request(
            "POST",
            "/api/fingerprint/self-test/settings",
            body=json.dumps({"records_dir": str(icloud_like), "reset_default": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            self.assertEqual(st, 200)
            payload = json.loads(raw.decode("utf-8"))
            self.assertTrue(payload["is_icloud_risk"])
            self.assertIn("iCloud", payload["icloud_warning"])
            self.assertEqual(oct(icloud_like.stat().st_mode & 0o777), "0o700")
        finally:
            # 切回隔離測試資料夾，不影響其他測試
            self._request(
                "POST",
                "/api/fingerprint/self-test/settings",
                body=json.dumps({"records_dir": str(self.records_root), "reset_default": False}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "需要本機 FFmpeg 與 ffprobe")
    def test_video_variants_side_by_side_zip_and_delete(self):
        assert self.video_path is not None
        orig_video_bytes = self.video_path.read_bytes()
        body, ctype = _multipart_body([("source", "demo.mp4", "video/mp4", orig_video_bytes)])
        status, _, raw = self._request(
            "POST", "/api/fingerprint/self-test", body=body, headers={"Content-Type": ctype}
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="ignore"))
        data = json.loads(raw.decode("utf-8"))
        self.assertEqual(data["media_type"], "video")
        record_dir = self.records_root / data["record_id"]
        self.assertEqual(oct(record_dir.stat().st_mode & 0o777), "0o700")
        self.assertTrue((record_dir / "original.mp4").is_file())
        self.assertTrue((record_dir / "transcode_crf35.mp4").is_file())
        self.assertTrue((record_dir / "screen_record_letterbox.mp4").is_file())
        self.assertTrue((record_dir / "README.txt").is_file())
        self.assertTrue((record_dir / "result.json").is_file())

        variant_rows = [r for r in data["rows"] if r["role"] == "variant"]
        self.assertEqual([r["key"] for r in variant_rows], ["crf35", "clip", "fps", "letterbox"])

        for row in variant_rows:
            art = row["artifact"]
            v_status, v_headers, v_bytes = self._request("GET", art["variant_url"])
            self.assertEqual(v_status, 200)
            self.assertIn("video/mp4", v_headers.get("content-type", ""))
            self.assertGreater(len(v_bytes), 0)
            self.assertNotEqual(v_bytes, orig_video_bytes)

            p_status, _, p_bytes = self._request("GET", art["preview_url"])
            o_status, _, o_bytes = self._request("GET", art["original_preview_url"])
            self.assertEqual(p_status, 200)
            self.assertEqual(o_status, 200)
            with Image.open(io.BytesIO(p_bytes)) as var_frame, Image.open(io.BytesIO(o_bytes)) as orig_frame:
                if row["key"] == "letterbox":
                    self.assertGreater(var_frame.height, orig_frame.height)

        z_status, _, z_bytes = self._request("GET", data["download_all_url"])
        self.assertEqual(z_status, 200)
        with zipfile.ZipFile(io.BytesIO(z_bytes)) as zf:
            names = set(zf.namelist())
            self.assertIn("README.txt", names)
            self.assertIn("result.json", names)
            self.assertIn("original.mp4", names)
            txt = zf.read("README.txt").decode("utf-8")
            self.assertIn(DOWNLOAD_PRIVACY_REMINDER, txt)
            for row in variant_rows:
                self.assertIn(row["artifact"]["filename"], names)

        # 刪除後資料夾從磁碟消失，API 回 404
        self.assertEqual(self._request("DELETE", f"/api/fingerprint/self-test/records/{data['record_id']}")[0], 200)
        self.assertFalse(record_dir.exists())
        self.assertEqual(self._request("GET", variant_rows[0]["artifact"]["variant_url"])[0], 404)

    def test_direct_run_self_test_zip_helper_and_permissions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            art_dir = root / "artifacts"
            res = run_self_test(self.photo_path, None, root, artifact_dir=art_dir)
            self.assertEqual(oct(art_dir.stat().st_mode & 0o777), "0o700")
            first_file = art_dir / res["rows"][0]["artifact"]["filename"]
            self.assertEqual(oct(first_file.stat().st_mode & 0o777), "0o600")
            zip_bytes = build_self_test_zip_bytes(res, art_dir)
            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                self.assertIn("README.txt", zf.namelist())
                self.assertGreaterEqual(len(zf.namelist()), 13)


if __name__ == "__main__":
    unittest.main()
