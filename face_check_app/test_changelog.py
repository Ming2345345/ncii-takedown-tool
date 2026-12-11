"""版本紀錄與裝置名稱；只用合成資料。"""

import json
import unittest
from unittest import mock

import recognizers
from changelog import CHANGELOG_PATH, load_changelog
from test_fingerprint_self_test import _http_request
from test_no_default_photos import NoDefaultPhotosTests


class ChangelogFileTests(unittest.TestCase):
    def test_releases_are_well_formed(self):
        data = load_changelog()
        versions = [tuple(map(int, r["version"].split("."))) for r in data["releases"]]

        self.assertEqual(data["version"], data["releases"][0]["version"])
        self.assertEqual(versions, sorted(set(versions), reverse=True))
        self.assertEqual(len(versions), CHANGELOG_PATH.read_text(encoding="utf-8").count("\n## "))
        for release in data["releases"]:
            self.assertTrue(2 <= len(release["items"]) <= 5, release["version"])

    def test_missing_file_gives_no_version(self):
        self.assertEqual(
            load_changelog(CHANGELOG_PATH.with_name("不存在.md")), {"version": None, "releases": []}
        )


class DeviceNameTests(unittest.TestCase):
    def test_labels_follow_the_running_system(self):
        for system, name in (("Windows", "Windows"), ("Darwin", "Mac")):
            with mock.patch.object(recognizers.platform, "system", return_value=system):
                self.assertEqual(recognizers.host_name(), name)
                rec = recognizers.ArcFaceBuffaloLRecognizer()
                self.assertEqual(rec.device_label, f"{name} ／ CPU")


class ChangelogPageTests(unittest.TestCase):
    # 借用既有的假模型伺服器
    setUp = NoDefaultPhotosTests.setUp
    client = NoDefaultPhotosTests.client
    wait = NoDefaultPhotosTests.wait
    request = NoDefaultPhotosTests.request

    def test_page_reads_the_same_file(self):
        with self.client() as port:
            self.assertEqual(self.request(port, "GET", "/api/changelog"), (200, load_changelog()))
            page = _http_request(port, "GET", "/")[2].decode("utf-8")
        self.assertIn('id="versionBtn"', page)
        self.assertNotIn(f"版本 {load_changelog()['version']}", page)

    def test_loading_label_has_no_mac_on_windows(self):
        import server

        state = mock.Mock(recognizers={}, active_model_id="arcface")
        with mock.patch.object(recognizers.platform, "system", return_value="Windows"):
            self.assertEqual(server.AppState.device_info(state)["device_label"], "Windows ／ 偵測中…")


if __name__ == "__main__":
    unittest.main()
