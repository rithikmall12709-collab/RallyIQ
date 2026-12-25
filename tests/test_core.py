import unittest

import pandas as pd

from rallyiq.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtMapper
from rallyiq.decision_model import baseline_decision_score
from rallyiq.events import extract_shot_events
from rallyiq.detection import BoxDetection
from rallyiq.pipeline import _filter_singles_player_detections
from rallyiq.tracking import BallTracker, PlayerTracker


class RallyIQCoreTests(unittest.TestCase):
    def test_court_corner_mapping(self):
        mapper = CourtMapper([(100, 900), (900, 900), (700, 100), (300, 100)])
        self.assertAlmostEqual(mapper.to_court((100, 900))[0], 0.0, places=2)
        self.assertAlmostEqual(mapper.to_court((100, 900))[1], 0.0, places=2)
        far_right = mapper.to_court((700, 100))
        self.assertAlmostEqual(far_right[0], COURT_WIDTH_M, places=2)
        self.assertAlmostEqual(far_right[1], COURT_LENGTH_M, places=2)

    def test_baseline_score_bounds(self):
        score = baseline_decision_score(80, 70, 60)
        self.assertGreaterEqual(score, 0)
        self.assertLessEqual(score, 100)
        self.assertAlmostEqual(score, 72.5)

    def test_event_extraction_returns_reviewable_event(self):
        mapper = CourtMapper([(100, 900), (900, 900), (700, 100), (300, 100)])
        frames = []
        # A synthetic near-player contact followed by a ball trajectory.
        for i in range(20):
            ball = (500 + i * 4, 830 - i * 22) if i < 15 else None
            players = {
                1: {"bbox": (455, 700, 545, 875), "center": (500, 787.5), "foot": (500, 875)},
                2: {"bbox": (455, 180, 545, 355), "center": (500, 267.5), "foot": (500, 355)},
            }
            frames.append({"timestamp_s": i / 8, "players": players, "ball": ball, "width": 1000, "height": 1000})
        events = extract_shot_events(frames, mapper, 8.0, "test_match")
        self.assertGreaterEqual(len(events), 1)
        self.assertIn("baseline_score", events.columns)
        self.assertIn("court_projection_available", events.columns)
        self.assertIn("projection_is_landing_point", events.columns)
        self.assertFalse(bool(events.iloc[0]["projection_is_landing_point"]))
        self.assertTrue(pd.isna(events.iloc[0]["baseline_score"]))

    def test_singles_filter_removes_people_outside_the_court(self):
        mapper = CourtMapper([(100, 900), (900, 900), (700, 100), (300, 100)])
        detections = [
            BoxDetection(455, 700, 545, 875, 0.95, 0),  # near player
            BoxDetection(455, 180, 545, 355, 0.93, 0),  # far player
            BoxDetection(0, 430, 70, 610, 0.99, 0),    # sideline official
            BoxDetection(850, 430, 930, 610, 0.99, 0), # spectator / sideline
        ]
        filtered = _filter_singles_player_detections(detections, mapper)
        self.assertEqual(len(filtered), 2)
        self.assertEqual({round(det.confidence, 2) for det in filtered}, {0.93, 0.95})

    def test_player_tracker_uses_velocity_after_a_missed_frame(self):
        tracker = PlayerTracker(max_missed=3)
        first = BoxDetection(80, 80, 120, 180, 0.9, 0)
        second = BoxDetection(100, 80, 140, 180, 0.9, 0)
        third = BoxDetection(140, 80, 180, 180, 0.9, 0)
        tracker.update([first], 500.0)
        tracker.update([second], 500.0)
        tracker.update([], 500.0)
        state = tracker.update([third], 500.0)
        self.assertEqual(list(state.keys()), [1])


    def test_ball_tracker_predicts_across_missing_source_frames(self):
        tracker = BallTracker()
        tracker.update([BoxDetection(9, 9, 11, 11, 0.9, 32)], 500.0)   # center 10
        tracker.update([BoxDetection(19, 9, 21, 11, 0.9, 32)], 500.0) # center 20
        self.assertIsNone(tracker.update([], 500.0))
        selected = tracker.update([
            BoxDetection(29, 9, 31, 11, 0.99, 32),  # decoy center 30
            BoxDetection(39, 9, 41, 11, 0.80, 32),  # expected center 40
        ], 500.0)
        self.assertAlmostEqual(selected[0], 40.0, places=5)

    def test_ball_tracker_does_not_extrapolate_indefinitely(self):
        tracker = BallTracker(max_prediction_gap=2)
        tracker.update([BoxDetection(9, 9, 11, 11, 0.9, 32)], 500.0)
        tracker.update([BoxDetection(19, 9, 21, 11, 0.9, 32)], 500.0)
        for _ in range(4):
            tracker.update([], 500.0)
        # After a long observation gap, confidence wins instead of a stale
        # constant-velocity prediction.
        selected = tracker.update([
            BoxDetection(49, 9, 51, 11, 0.4, 32),
            BoxDetection(89, 9, 91, 11, 0.95, 32),
        ], 500.0)
        self.assertAlmostEqual(selected[0], 90.0, places=5)


if __name__ == "__main__":
    unittest.main()
