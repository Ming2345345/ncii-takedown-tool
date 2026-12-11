"""驗證影片近拍備援的啟用條件與臉框範圍。"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np

from engine import detect_video_faces


class VideoCloseupTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 100, 3), dtype=np.uint8)
        self.recognizer = Mock()

    def test_primary_detection_keeps_small_face_and_skips_fallback(self):
        small = SimpleNamespace(box=[10, 10, 20, 20])
        primary = [small]
        self.recognizer.detect_and_embed.return_value = primary

        actual = detect_video_faces(self.recognizer, self.frame, det_size=640, det_thresh=0.5)

        self.assertIs(actual, primary)
        self.recognizer.detect_and_embed.assert_called_once_with(self.frame, det_size=640, det_thresh=0.5)

    def test_fallback_keeps_only_large_faces_visible_in_frame(self):
        closeup = SimpleNamespace(box=[-10, -10, 50, 50])
        small = SimpleNamespace(box=[80, 80, 95, 95])
        mostly_outside = SimpleNamespace(box=[-100, -100, 10, 10])
        outside = SimpleNamespace(box=[-40, -40, -20, -20])
        self.recognizer.detect_and_embed.side_effect = [[], [closeup, small, mostly_outside, outside]]

        actual = detect_video_faces(self.recognizer, self.frame, det_size=960, det_thresh=0.3)

        self.assertEqual(actual, [closeup])
        self.assertEqual(
            self.recognizer.detect_and_embed.call_args_list,
            [
                call(self.frame, det_size=960, det_thresh=0.3),
                call(self.frame, det_size=320, det_thresh=0.35),
            ],
        )

    def test_two_misses_return_no_faces(self):
        self.recognizer.detect_and_embed.side_effect = [[], []]

        self.assertEqual(detect_video_faces(self.recognizer, self.frame, det_size=640, det_thresh=0.5), [])
