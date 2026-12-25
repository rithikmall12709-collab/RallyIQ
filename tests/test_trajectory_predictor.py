import unittest

from rallyiq.trajectory_predictor import prepare_ball_history


class TrajectoryPredictorInputTests(unittest.TestCase):
    def test_history_normalizes_coordinates_and_fills_short_gap(self):
        frames = []
        for index in range(20):
            ball = (index * 10.0, index * 5.0)
            if index == 10:
                ball = None
            frames.append({"timestamp_s": index / 30.0, "ball": ball})

        history = prepare_ball_history(frames, width=200, height=100)
        self.assertIsNotNone(history)
        self.assertEqual(history.shape, (20, 2))
        self.assertAlmostEqual(float(history[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(history[-1, 0]), 0.95, places=6)
        self.assertAlmostEqual(float(history[10, 0]), 0.5, places=6)

    def test_history_rejects_long_internal_gap(self):
        frames = []
        for index in range(20):
            ball = (index * 2.0, index * 2.0)
            if 7 <= index <= 10:
                ball = None
            frames.append({"timestamp_s": index / 30.0, "ball": ball})
        self.assertIsNone(prepare_ball_history(frames, width=200, height=100))

    def test_history_requires_observed_final_frame(self):
        frames = [
            {"timestamp_s": index / 30.0, "ball": (index * 2.0, index * 2.0)}
            for index in range(20)
        ]
        frames[-1]["ball"] = None
        self.assertIsNone(prepare_ball_history(frames, width=200, height=100))


if __name__ == "__main__":
    unittest.main()
