"""啟動時不自動載入任何照片；只用合成資料。"""

import json
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import uvicorn

import server
from test_face_export import OWNER, FakeRecognizer, picture, png_bytes
from test_fingerprint_self_test import _free_port, _http_request, _multipart_body


class NoDefaultPhotosTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "model" / "models" / "buffalo_l").mkdir(parents=True)
        patcher = mock.patch.object(server, "create_recognizer", lambda **_: FakeRecognizer(model_root=self.root))
        patcher.start()
        self.addCleanup(patcher.stop)

    @contextmanager
    def client(self, **kwargs):
        app = server.create_app(
            model_root=self.root / "model",
            prefer_coreml=False,
            tracker_path=self.root / "tracker.enc",
            self_test_dir=self.root / "records",
            self_test_config_path=self.root / "config.json",
            decision_path=self.root / "decisions.sqlite3",
            **kwargs,
        )
        port = _free_port()
        web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        thread = threading.Thread(target=web.run, daemon=True)
        thread.start()
        try:
            self.wait(lambda: web.started)
            yield port
        finally:
            web.should_exit = True
            thread.join(5)

    def wait(self, done):
        for _ in range(200):
            if done():
                return
            time.sleep(0.02)
        self.fail("等待逾時")

    def request(self, port, method, path, files=None):
        body, headers = None, {}
        if files:
            body, content_type = _multipart_body(files)
            headers["Content-Type"] = content_type
        status, _, data = _http_request(port, method, path, body, headers)
        return status, json.loads(data)

    def wait_ready(self, port):
        self.wait(lambda: self.request(port, "GET", "/api/status")[1]["init_status"] != "loading")
        status = self.request(port, "GET", "/api/status")[1]
        self.assertEqual(status["init_status"], "ready")
        return status

    def test_command_line_has_no_default_folder(self):
        with mock.patch("sys.argv", ["server.py"]):
            self.assertIsNone(server.parse_args().photos_dir)
        with mock.patch("sys.argv", ["server.py", "--photos-dir", "somewhere"]):
            self.assertEqual(server.parse_args().photos_dir, Path("somewhere"))

    def test_empty_until_upload_then_usable_and_clearable(self):
        with self.client() as port:
            status = self.wait_ready(port)
            self.assertIsNone(status["default_photos_dir"])
            self.assertFalse(status["use_default_dir"])
            template = status["template"]
            self.assertFalse(template["ready"])
            self.assertEqual((template["total_count"], template["default_count"], template["items"]), (0, 0, []))

            code, blocked = self.request(port, "POST", "/api/analyze", [("video", "clip.mp4", "video/mp4", b"synthetic")])
            self.assertEqual(code, 400)
            self.assertIn("還沒有參考照片", blocked["detail"])

            photo = [("files", "synthetic.png", "image/png", png_bytes(picture((OWNER, 100))))]
            uploaded = self.request(port, "POST", "/api/template/upload", photo)[1]["template"]
            self.assertTrue(uploaded["ready"])
            self.assertEqual((uploaded["uploaded_count"], uploaded["default_count"]), (1, 0))

            cleared = self.request(port, "POST", "/api/template/reset")[1]["template"]
            self.assertFalse(cleared["ready"])
            self.assertFalse(cleared["use_default_dir"])
            self.assertEqual(cleared["total_count"], 0)

    def test_explicit_folder_is_still_loaded(self):
        photos = self.root / "photos"
        photos.mkdir()
        (photos / "synthetic.png").write_bytes(png_bytes(picture((OWNER, 100))))
        with self.client(photos_dir=photos) as port:
            status = self.wait_ready(port)
            self.assertEqual(status["template"]["default_count"], 1)
            self.assertTrue(status["template"]["ready"])


if __name__ == "__main__":
    unittest.main()
