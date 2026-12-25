import unittest

from rallyiq.trajectory_predictor import (
    load_trajectory_checkpoint_safely,
    measured_observation_fps,
    prepare_ball_history,
)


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

    def test_trajectory_checkpoint_loader_uses_weights_only(self):
        class SafeTorch:
            def __init__(self):
                self.arguments = None

            def load(self, path, map_location=None, weights_only=None):
                self.arguments = (path, map_location, weights_only)
                return {"state_dict": {}}

        torch = SafeTorch()
        loaded = load_trajectory_checkpoint_safely(torch, "trajectory.pt")
        self.assertIn("state_dict", loaded)
        self.assertEqual(torch.arguments, ("trajectory.pt", "cpu", True))

    def test_trajectory_checkpoint_loader_never_retries_unrestricted(self):
        class OldTorch:
            def __init__(self):
                self.calls = 0
                self.weights_only = None

            def load(self, path, map_location=None, weights_only=None):
                self.calls += 1
                self.weights_only = weights_only
                raise TypeError("weights_only unsupported")

        torch = OldTorch()
        with self.assertRaisesRegex(RuntimeError, "safe weights-only"):
            load_trajectory_checkpoint_safely(torch, "trajectory.pt")
        self.assertEqual(torch.calls, 1)
        self.assertTrue(torch.weights_only)

    def test_measured_observation_fps_uses_actual_timestamps(self):
        frames = [
            {"timestamp_s": index / 24.0, "ball": (index * 2.0, index * 1.5)}
            for index in range(20)
        ]
        measured = measured_observation_fps(frames)
        self.assertAlmostEqual(measured, 24.0, places=6)
        self.assertAlmostEqual(5.0 / measured, 5.0 / 24.0, places=6)

    def test_measured_observation_fps_rejects_invalid_time_sequences(self):
        frames = [{"timestamp_s": 0.0}, {"timestamp_s": float("nan")}]
        self.assertIsNone(measured_observation_fps(frames))
        frames = [{"timestamp_s": 0.0}, {"timestamp_s": 0.0}]
        self.assertIsNone(measured_observation_fps(frames))

    def test_history_requires_compatible_training_fps(self):
        frames = [
            {
                "timestamp_s": index / 25.0,
                "ball": (index * 2.0, index * 1.5),
            }
            for index in range(20)
        ]
        compatible = prepare_ball_history(
            frames, width=640, height=360, training_fps=25.0
        )
        self.assertIsNotNone(compatible)
        incompatible = prepare_ball_history(
            frames,
            width=640,
            height=360,
            training_fps=12.0,
        )
        self.assertIsNone(incompatible)

    def test_history_rejects_non_monotonic_timestamps_for_fps_gate(self):
        frames = [
            {
                "timestamp_s": index / 25.0,
                "ball": (index * 2.0, index * 1.5),
            }
            for index in range(20)
        ]
        frames[-1]["timestamp_s"] = frames[-2]["timestamp_s"]
        self.assertIsNone(
            prepare_ball_history(
                frames, width=640, height=360, training_fps=25.0
            )
        )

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
