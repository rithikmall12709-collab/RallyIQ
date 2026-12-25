import unittest

import pandas as pd

from rallyiq.pose import assign_poses_to_players, box_iou, player_movement_metrics


class PoseAndMovementTests(unittest.TestCase):
    def test_box_iou(self):
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (5, 5, 15, 15)), 25 / 175)

    def test_pose_assignment_matches_player_detection(self):
        players = {1: {"bbox": (10, 10, 40, 80)}}
        poses = [
            {"bbox": (11, 12, 39, 79), "keypoints": [], "scores": []},
            {"bbox": (100, 100, 130, 180), "keypoints": [], "scores": []},
        ]
        assigned = assign_poses_to_players(players, poses)
        self.assertIn(1, assigned)
        self.assertEqual(assigned[1]["bbox"], poses[0]["bbox"])

    def test_movement_metrics_use_court_plane_and_real_timestamps(self):
        tracks = pd.DataFrame([
            {"object_type": "player", "track_id": "player_1", "timestamp_s": 0.0, "court_x": 1.0, "court_y": 2.0},
            {"object_type": "player", "track_id": "player_1", "timestamp_s": 0.5, "court_x": 2.0, "court_y": 2.0},
            {"object_type": "player", "track_id": "player_1", "timestamp_s": 1.0, "court_x": 3.0, "court_y": 2.0},
        ])
        result = player_movement_metrics(tracks)
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result.iloc[0]["distance_m"], 2.0)
        self.assertAlmostEqual(result.iloc[0]["median_speed_mps"], 2.0)

    def test_movement_metrics_report_coverage_and_half_court_occupancy(self):
        tracks = pd.DataFrame([
            {"object_type": "player", "track_id": "player_2", "timestamp_s": 0.0, "court_x": 1.0, "court_y": 2.0},
            {"object_type": "player", "track_id": "player_2", "timestamp_s": 0.3, "court_x": 3.0, "court_y": 2.0},
            {"object_type": "player", "track_id": "player_2", "timestamp_s": 0.6, "court_x": 2.0, "court_y": 4.0},
        ])
        result = player_movement_metrics(tracks).iloc[0]
        self.assertEqual(result["position_samples"], 3)
        self.assertGreater(result["coverage_area_m2"], 0.0)
        self.assertAlmostEqual(result["near_half_occupancy_pct"], 100.0)
        self.assertAlmostEqual(result["far_half_occupancy_pct"], 0.0)



    def test_distance_per_minute_excludes_long_detection_gaps(self):
        tracks = pd.DataFrame([
            {"object_type": "player", "track_id": "player_3", "timestamp_s": 0.0, "court_x": 1.0, "court_y": 2.0},
            {"object_type": "player", "track_id": "player_3", "timestamp_s": 0.5, "court_x": 2.0, "court_y": 2.0},
            # This 1.5-second interval is excluded from distance and duration.
            {"object_type": "player", "track_id": "player_3", "timestamp_s": 2.0, "court_x": 100.0, "court_y": 2.0},
            {"object_type": "player", "track_id": "player_3", "timestamp_s": 2.5, "court_x": 101.0, "court_y": 2.0},
        ])
        result = player_movement_metrics(tracks).iloc[0]
        self.assertAlmostEqual(result["tracked_duration_s"], 1.0)
        self.assertAlmostEqual(result["distance_m"], 2.0)
        self.assertAlmostEqual(result["distance_m_per_min"], 120.0)


if __name__ == "__main__":
    unittest.main()
