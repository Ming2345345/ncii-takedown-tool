"""驗證低畫質影片前處理（預設關閉）的影格縮放、小臉補找與座標還原。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

import cv2
import numpy as np

from engine import analyze_video, detect_video_faces, prepare_video_frame
from recognizers import DetectedFace


def _make_face(box, score=0.9, emb_val=1.0):
    emb = np.zeros(512, dtype=np.float32)
    emb[0] = emb_val
    return DetectedFace(
        box=np.asarray(box, dtype=np.float32),
        score=score,
        kps=np.zeros((5, 2), dtype=np.float32),
        emb=emb,
    )


class LowresPreprocessTests(unittest.TestCase):
    def test_prepare_video_frame_default_off_matches_resize_short_side(self):
        frame = np.zeros((480, 854, 3), dtype=np.uint8)
        det_frame, rh, rw, box_scale = prepare_video_frame(frame, short_side=720)
        self.assertEqual(det_frame.shape[:2], (720, 1281))
        self.assertEqual((rh, rw), (720, 1281))
        self.assertAlmostEqual(box_scale, 1.0)

    def test_prepare_video_frame_lowres_enhance_upscales_2x_and_maps_to_720(self):
        frame480 = np.zeros((480, 854, 3), dtype=np.uint8)
        det_frame, rh, rw, box_scale = prepare_video_frame(
            frame480, short_side=720, lowres_enhance=True
        )
        self.assertEqual(det_frame.shape[:2], (960, 1708))
        self.assertEqual((rh, rw), (720, 1281))
        self.assertAlmostEqual(box_scale, 0.75)

        frame360 = np.zeros((360, 640, 3), dtype=np.uint8)
        det_frame360, rh360, rw360, box_scale360 = prepare_video_frame(
            frame360, short_side=720, lowres_enhance=True
        )
        self.assertEqual(det_frame360.shape[:2], (720, 1280))
        self.assertEqual((rh360, rw360), (720, 1280))
        self.assertAlmostEqual(box_scale360, 1.0)

    def test_prepare_video_frame_hd_not_upscaled_2x_even_when_enabled(self):
        frame1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        det_frame, rh, rw, box_scale = prepare_video_frame(
            frame1080, short_side=720, lowres_enhance=True
        )
        self.assertEqual(det_frame.shape[:2], (720, 1280))
        self.assertEqual((rh, rw), (720, 1280))
        self.assertAlmostEqual(box_scale, 1.0)

    def test_small_face_fallback_only_runs_when_enabled_and_primary_misses(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        rec = Mock()
        small_face = _make_face([40, 40, 60, 60])
        rec.detect_and_embed.side_effect = [[], [small_face]]

        actual = detect_video_faces(
            rec, frame, det_size=640, det_thresh=0.5, small_face_fallback=True
        )
        self.assertEqual(actual, [small_face])
        self.assertEqual(
            rec.detect_and_embed.call_args_list,
            [
                call(frame, det_size=640, det_thresh=0.5),
                call(frame, det_size=1280, det_thresh=0.35),
            ],
        )

    def test_small_face_fallback_falls_through_to_closeup_when_still_empty(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        rec = Mock()
        closeup = _make_face([0, 0, 60, 60])
        rec.detect_and_embed.side_effect = [[], [], [closeup]]

        actual = detect_video_faces(
            rec, frame, det_size=640, det_thresh=0.5, small_face_fallback=True
        )
        self.assertEqual(actual, [closeup])
        self.assertEqual(
            rec.detect_and_embed.call_args_list,
            [
                call(frame, det_size=640, det_thresh=0.5),
                call(frame, det_size=1280, det_thresh=0.35),
                call(frame, det_size=320, det_thresh=0.35),
            ],
        )

    def test_analyze_video_lowres_enhance_flag_and_box_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "sample_480p.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                5.0,
                (854, 480),
            )
            for _ in range(5):
                writer.write(np.zeros((480, 854, 3), dtype=np.uint8))
            writer.release()

            tmpl = np.zeros(512, dtype=np.float32)
            tmpl[0] = 1.0

            rec = Mock()
            rec.compute_similarity.side_effect = lambda a, b: float(np.dot(a, b))

            # 480p 放大 2 倍為 1708x960；主偵測失敗後由 1280/0.35 補找到臉框 [854, 480, 1024, 672]
            seen_shapes = []

            def fake_detect(img, det_size=640, det_thresh=0.5):
                seen_shapes.append((img.shape[:2], det_size, det_thresh))
                if det_size == 1280:
                    return [_make_face([854, 480, 1024, 672], emb_val=0.35)]
                return []

            rec.detect_and_embed.side_effect = fake_detect

            res = analyze_video(
                recognizer=rec,
                template_emb=tmpl,
                video_path=video_path,
                thumb_dir=tmp_dir / "thumbs",
                fps=5.0,
                lowres_enhance=True,
            )

            self.assertTrue(res["lowres_enhance"])
            self.assertEqual(len(res["segments"]), 1)
            self.assertTrue(any(shape == (960, 1708) and ds == 1280 for shape, ds, _ in seen_shapes))
            # 臉框在 1708x960 的中心點 (0.5, 0.5) 還原後正規化座標應維持 (0.5, 0.5)
            first_box = res["frame_boxes"][0]["faces"][0]["box"]
            self.assertAlmostEqual(first_box[0], 0.5, places=2)
            self.assertAlmostEqual(first_box[1], 0.5, places=2)


if __name__ == "__main__":
    unittest.main()
