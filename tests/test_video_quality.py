import unittest
from unittest.mock import patch

import cv2
import numpy as np

from rallyiq.video_quality import assess_video_quality, summarize_capture_quality


class CaptureQualityTests(unittest.TestCase):
    def test_good_capture_profile_has_no_warnings(self):
        result = summarize_capture_quality(
            1920, 1080, 30.0, 20.0,
            brightness_values=[110, 115, 120],
            sharpness_values=[130, 150, 140],
            camera_motion_ratios=[0.002, 0.003],
        )
        self.assertEqual(result["profile"], "Strong capture conditions")
        self.assertEqual(result["warnings"], [])
        self.assertFalse(result["scores_are_calibrated_probabilities"] is True)

    def test_high_resolution_quality_motion_uses_reduced_size_samples(self):
        frame = np.full((1440, 2560, 3), 120, dtype=np.uint8)
        shapes = []

        class FakeCapture:
            def __init__(self):
                self.index = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    cv2.CAP_PROP_FRAME_COUNT: 5.0,
                    cv2.CAP_PROP_FRAME_WIDTH: 2560.0,
                    cv2.CAP_PROP_FRAME_HEIGHT: 1440.0,
                    cv2.CAP_PROP_FPS: 30.0,
                }.get(prop, 0.0)

            def set(self, _prop, value):
                self.index = int(value)
                return True

            def read(self):
                if self.index >= 5:
                    return False, None
                self.index += 1
                return True, frame.copy()

            def release(self):
                pass

        def check_shapes(previous, current):
            shapes.extend([previous.shape, current.shape])
            return 0.001

        with (
            patch("rallyiq.video_quality.cv2.VideoCapture", return_value=FakeCapture()),
            patch("rallyiq.video_quality._global_motion_ratio", side_effect=check_shapes),
        ):
            result = assess_video_quality("4k-synthetic.mp4", max_frames=5)

        self.assertEqual(result["resolution"], [2560, 1440])
        self.assertTrue(shapes)
        self.assertTrue(all(shape == (360, 640) for shape in shapes))

    def test_metadata_free_video_quality_uses_decoded_duration(self):
        frame = np.full((720, 1280, 3), 120, dtype=np.uint8)

        class FakeCapture:
            def __init__(self):
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    cv2.CAP_PROP_FRAME_COUNT: 0.0,
                    cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
                    cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
                    cv2.CAP_PROP_FPS: 30.0,
                }.get(prop, 0.0)

            def read(self):
                if self.index >= 12:
                    return False, None
                self.index += 1
                return True, frame.copy()

            def release(self):
                self.released = True

        capture = FakeCapture()
        with patch("rallyiq.video_quality.cv2.VideoCapture", return_value=capture):
            result = assess_video_quality("metadata-free.mp4", max_frames=4)

        self.assertEqual(result["duration_s"], 0.4)
        self.assertEqual(result["resolution"], [1280, 720])
        self.assertTrue(any("Very short clip" in warning for warning in result["warnings"]))
        self.assertTrue(capture.released)

    def test_quality_sampler_rejects_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            assess_video_quality("unused.mp4", max_frames=0)

    def test_poor_capture_profile_reports_relevant_warnings(self):
        result = summarize_capture_quality(
            640, 360, 15.0, 2.0,
            brightness_values=[25, 30, 35],
            sharpness_values=[10, 12, 14],
            camera_motion_ratios=[0.03, 0.04],
        )
        self.assertEqual(result["profile"], "Challenging capture conditions")
        self.assertGreaterEqual(len(result["warnings"]), 5)
        self.assertTrue(any("resolution" in warning.lower() for warning in result["warnings"]))


if __name__ == "__main__":
    unittest.main()