import unittest

from rallyiq.trajectory_events import extract_trajectory_change_candidates


class TrajectoryEventTests(unittest.TestCase):
    def _kinematics(self, velocities):
        rows = []
        for index, (vx, vy) in enumerate(velocities):
            rows.append({
                "frame_index": index,
                "timestamp_s": index / 30.0,
                "pixel_x": 300.0 + index * 4.0,
                "pixel_y": 300.0,
                "observed": True,
                "interpolated": False,
                "image_velocity_x_px_s": vx,
                "image_velocity_y_px_s": vy,
            })
        return rows

    def test_flags_large_direction_change_without_claiming_contact(self):
        velocities = [(220.0, 0.0)] * 5 + [(-220.0, 0.0)] * 5
        rows = self._kinematics(velocities)
        events = extract_trajectory_change_candidates(rows, [], 1280, 720, angle_threshold_deg=55.0)
        self.assertGreaterEqual(len(events), 1)
        self.assertIn("trajectory change", events.iloc[0]["event_label"])
        self.assertFalse(bool(events.iloc[0]["score_is_calibrated_probability"]))
        self.assertIsNone(events.iloc[0]["nearest_player_id"])

    def test_near_player_change_is_context_only(self):
        velocities = [(220.0, 0.0)] * 5 + [(-220.0, 0.0)] * 5
        rows = self._kinematics(velocities)
        frames = [{
            "timestamp_s": 4.0 / 30.0,
            "players": {
                2: {
                    "center": (316.0, 300.0),
                    "bbox": (280.0, 240.0, 352.0, 360.0),
                }
            },
        }]
        events = extract_trajectory_change_candidates(rows, frames, 1280, 720)
        self.assertGreaterEqual(len(events), 1)
        self.assertEqual(events.iloc[0]["nearest_player_id"], 2)
        self.assertEqual(events.iloc[0]["event_label"], "near-player trajectory change")

    def test_flags_direction_change_when_observations_skip_source_frames(self):
        rows = self._kinematics([(220.0, 0.0)] * 5 + [(-220.0, 0.0)] * 5)
        for row in rows:
            row["frame_index"] *= 3
            row["timestamp_s"] *= 3
        events = extract_trajectory_change_candidates(
            rows, [], 1280, 720, angle_threshold_deg=55.0
        )
        self.assertGreaterEqual(len(events), 1)
        self.assertIn("trajectory change", events.iloc[0]["event_label"])

    def test_constant_direction_does_not_create_events(self):
        rows = self._kinematics([(200.0, 10.0)] * 12)
        events = extract_trajectory_change_candidates(rows, [], 1280, 720)
        self.assertTrue(events.empty)

    def test_vertical_reversal_without_player_is_only_a_bounce_candidate(self):
        velocities = [(220.0, 220.0)] * 5 + [(220.0, -220.0)] * 5
        rows = self._kinematics(velocities)
        events = extract_trajectory_change_candidates(rows, [], 1280, 720)
        self.assertGreaterEqual(len(events), 1)
        self.assertTrue(bool(events.iloc[0]["vertical_velocity_reversal"]))
        self.assertTrue(bool(events.iloc[0]["possible_bounce_candidate"]))
        self.assertIn("possible bounce", events.iloc[0]["suggested_cause"])

if __name__ == "__main__":
    unittest.main()
