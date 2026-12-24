import unittest

import pandas as pd

from evaluate_ball_tracking import evaluate_ball_tracking


class BallEvaluationTests(unittest.TestCase):
    def test_precision_recall_and_scaled_localization(self):
        tracks = pd.DataFrame(
            [
                {"timestamp_s": 0.0, "object_type": "ball", "pixel_x": 960, "pixel_y": 540},
                {"timestamp_s": 1.0, "object_type": "ball", "pixel_x": 1000, "pixel_y": 500},
                {"timestamp_s": 2.0, "object_type": "ball", "pixel_x": float("nan"), "pixel_y": float("nan")},
            ]
        )
        labels = pd.DataFrame(
            [
                {"Frame": 0, "X": 960, "Y": 540, "Visibility": 1},
                {"Frame": 30, "X": 1000, "Y": 500, "Visibility": 1},
                {"Frame": 60, "X": 900, "Y": 600, "Visibility": 1},
            ]
        )
        result = evaluate_ball_tracking(
            tracks,
            labels,
            source_fps=30,
            video_width=1920,
            video_height=1080,
            tolerance_px=20,
        )
        self.assertEqual(result["true_positives"], 2)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 0.6667)
        self.assertEqual(result["mean_localization_error_px"], 0.0)

    def test_missed_visible_ball_is_false_negative(self):
        tracks = pd.DataFrame([
            {"timestamp_s": 0.0, "object_type": "ball", "pixel_x": float("nan"), "pixel_y": float("nan")}
        ])
        labels = pd.DataFrame([{"Frame": 0, "X": 500, "Y": 500, "Visibility": 1}])
        result = evaluate_ball_tracking(tracks, labels, 30, 1920, 1080)
        self.assertEqual(result["false_negatives"], 1)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
