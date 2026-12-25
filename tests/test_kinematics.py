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

    def test_four_fps_observations_still_produce_timestamp_correct_velocity(self):
        frames = [
            {
                "source_frame_index": index * 30 // 4,
                "timestamp_s": index * 0.25,
                "ball": (index * 25.0, 40.0),
            }
            for index in range(4)
        ]
        result = ball_kinematics(frames, max_gap_seconds=0.3125)
        self.assertAlmostEqual(result[2]["image_speed_px_s"], 100.0, places=4)
        self.assertFalse(any(row["interpolated"] for row in result))

    def test_missed_low_rate_observation_is_not_interpolated_over_long_elapsed_time(self):
        frames = [
            {"timestamp_s": 0.0, "ball": (0.0, 0.0)},
            {"timestamp_s": 0.25, "ball": None},
            {"timestamp_s": 0.5, "ball": (50.0, 0.0)},
        ]
        result = ball_kinematics(frames, max_gap_frames=2, max_gap_seconds=0.3125)
        self.assertFalse(result[1]["interpolated"])
        self.assertIsNone(result[0]["image_speed_px_s"])
        self.assertIsNone(result[2]["image_speed_px_s"])

    def test_missing_timestamp_on_an_occluded_sample_does_not_poison_velocity(self):
        frames = [
            {"timestamp_s": 0.0, "ball": (0.0, 0.0)},
            {"timestamp_s": float("nan"), "ball": None},
            {"timestamp_s": 2.0 / 30.0, "ball": (20.0, 0.0)},
        ]
        result = ball_kinematics(frames)
        self.assertFalse(result[1]["interpolated"])
        self.assertIsNone(result[1]["image_speed_px_s"])
        self.assertAlmostEqual(result[0]["image_speed_px_s"], 300.0, places=4)
        self.assertAlmostEqual(result[2]["image_speed_px_s"], 300.0, places=4)

    def test_large_observation_gap_is_not_reported_as_speed(self):
        frames = [
            {"timestamp_s": 0.0, "ball": (0.0, 0.0)},
            {"timestamp_s": 0.8, "ball": (100.0, 0.0)},
        ]
        result = ball_kinematics(frames)
        self.assertIsNone(result[0]["image_speed_px_s"])
        self.assertIsNone(result[1]["image_speed_px_s"])

    def test_sparse_source_frame_indices_use_real_timestamp_intervals(self):
        frames = [
            {
                "source_frame_index": index * 4,
                "timestamp_s": index * 0.16,
                "ball": (index * 16.0, 20.0),
            }
            for index in range(5)
        ]
        result = ball_kinematics(frames)
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(result[2]["image_speed_px_s"], 100.0, places=3)
        self.assertEqual(result[2]["frame_index"], 8)

    def test_spin_is_withheld_without_high_quality_capture(self):
        result = spin_readiness(30.0, 5.0, 20)
        self.assertFalse(result["estimate_available"])
        self.assertIsNone(result["rpm"])
        self.assertGreaterEqual(len(result["reasons"]), 2)


    def test_single_missing_frame_is_interpolated_and_tagged(self):
        frames = [
            {"timestamp_s": 0.0, "ball": (0.0, 0.0)},
            {"timestamp_s": 1.0 / 30.0, "ball": None},
            {"timestamp_s": 2.0 / 30.0, "ball": (20.0, 0.0)},
        ]
        result = ball_kinematics(frames, max_gap_frames=2)
        self.assertTrue(result[1]["interpolated"])
        self.assertAlmostEqual(result[1]["smoothed_x"], 10.0, places=5)
        self.assertAlmostEqual(result[1]["image_speed_px_s"], 300.0, places=4)
        self.assertFalse(result[0]["interpolated"])
        self.assertFalse(result[2]["interpolated"])

    def test_frame_index_tracks_original_video_frame_number(self):
        frames = [
            {"source_frame_index": 100, "timestamp_s": 10.0, "ball": (0.0, 0.0)},
            {"source_frame_index": 101, "timestamp_s": 10.1, "ball": (10.0, 0.0)},
        ]
        result = ball_kinematics(frames)
        self.assertEqual([row["frame_index"] for row in result], [100, 101])


if __name__ == "__main__":
    unittest.main()
