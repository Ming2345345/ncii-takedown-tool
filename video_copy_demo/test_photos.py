"""照片副本與照片搜尋影片的回歸測試；只使用合成素材。"""
import tempfile
import unittest
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from app import (analyze_photos, create_photo_variant, extract_features, extract_snapshot,
                 pairwise_similarity, read_photo, search_photo_in_video)
from generate_examples import main as prepare_examples


class PhotoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_examples()
        cls.samples = Path(__file__).resolve().parent / "examples"

    def test_compressed_copy_and_unrelated_photo(self):
        reference = str(self.samples / "reference.png")
        result, _ = analyze_photos(reference, str(self.samples / "compressed.jpg"), "pHash", 0.82)
        self.assertIn("✅", result)
        result, _ = analyze_photos(reference, str(self.samples / "unrelated.png"), "pHash", 0.82)
        self.assertIn("⚪", result)

    def test_all_photo_edits_produce_readable_images(self):
        for kind in ("JPEG 強力壓縮", "降低解析度", "裁切畫面", "水平翻轉", "加入浮水印"):
            with self.subTest(kind=kind):
                path = create_photo_variant(str(self.samples / "reference.png"), kind)
                self.assertGreater(read_photo(path).width, 0)

    def test_exif_orientation_and_alpha(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rotated.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("RGB", (30, 20), "red").save(path, exif=exif)
            self.assertEqual(read_photo(path).size, (20, 30))
            path = Path(folder) / "transparent.png"
            Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(path)
            self.assertEqual(read_photo(path).getpixel((0, 0)), (255, 255, 255))

    def test_video_photo_localization_and_negative(self):
        video = str(self.samples / "reference.mp4")
        photo = extract_snapshot(video, 3)
        result, table, gallery = search_photo_in_video(video, photo, "pHash", 0.82, 1)
        self.assertIn("✅", result)
        self.assertEqual(table[0][0], 3.0)
        self.assertAlmostEqual(table[0][1], 1.0, places=3)
        self.assertEqual(len(gallery), 6)
        result, table, _ = search_photo_in_video(video, str(self.samples / "unrelated.png"), "pHash", 0.82, 1)
        self.assertIn("⚪", result)
        self.assertTrue(all(row[2] == "否" for row in table))

    def test_missing_input_has_user_message(self):
        with self.assertRaises(gr.Error):
            analyze_photos(None, None, "pHash", 0.82)
        with self.assertRaises(gr.Error):
            search_photo_in_video(None, str(self.samples / "reference.png"), "pHash", 0.82, 1)

    def test_neural_features_if_requested(self):
        import os
        if os.environ.get("TEST_RESNET") != "1":
            self.skipTest("Set TEST_RESNET=1 to verify installed ResNet18 on the real device")
        image = read_photo(self.samples / "reference.png")
        vectors = extract_features([image, image], "ResNet18")
        self.assertEqual(vectors.shape, (2, 512))
        self.assertTrue(np.isfinite(vectors).all())
        self.assertAlmostEqual(float(pairwise_similarity(vectors[:1], vectors[1:], "ResNet18")[0, 0]), 1, places=4)
        result, table, _ = search_photo_in_video(str(self.samples / "reference.mp4"),
                                                str(self.samples / "snapshot.png"), "ResNet18", 0.90, 1)
        self.assertIn("✅", result)
        self.assertEqual(table[0][0], 3.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
