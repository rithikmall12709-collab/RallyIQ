import unittest

from rallyiq.kinematics import ball_kinematics, spin_readiness


class KinematicsTests(unittest.TestCase):
    def test_image_plane_speed_uses_real_timestamps(self):
        frames = [
            {"timestamp_s": 0.0, "ball": (0.0, 0.0)},
            {"timestamp_s": 0.1, "ball": (10.0, 0.0)},
            {"timestamp_s": 0.2, "ball": (20.0, 0.0)},
            {"timestamp_s": 0.3, "ball": (30.0, 0.0)},
        ]
        result = ball_kinematics(frames)
        self.assertEqual(len(result), 4)
        self.assertAlmostEqual(result[1]["image_speed_px_s"], 100.0, places=5)
        self.assertAlmostEqual(result[2]["image_speed_px_s"], 100.0, places=5)
        self.assertIsNone(result[1]["physical_speed_mph"])
        self.assertIsNone(result[1]["spin_rpm"])

    def test_large_observation_gap_is_not_reported_as_speed(self):
        frames = [
            {"timestamp_s": 0.0, "ball": (0.0, 0.0)},
            {"timestamp_s": 0.8, "ball": (100.0, 0.0)},
        ]
        result = ball_kinematics(frames)
        self.assertIsNone(result[0]["image_speed_px_s"])
        self.assertIsNone(result[1]["image_speed_px_s"])

    def test_spin_is_withheld_without_high_quality_capture(self):
        result = spin_readiness(30.0, 5.0, 20)
        self.assertFalse(result["estimate_available"])
        self.assertIsNone(result["rpm"])
        self.assertGreaterEqual(len(result["reasons"]), 2)


if __name__ == "__main__":
    unittest.main()
