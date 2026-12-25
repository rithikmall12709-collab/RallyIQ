import unittest

from rallyiq.video_quality import summarize_capture_quality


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