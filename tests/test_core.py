import unittest

import pandas as pd
import numpy as np
from unittest.mock import patch

from rallyiq.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtMapper
from rallyiq.decision_model import apply_decision_scores, baseline_decision_score
from rallyiq.events import _target_ball, build_track_table, extract_shot_events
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

    def test_court_mapper_rejects_crossed_corner_order(self):
        with self.assertRaisesRegex(ValueError, "convex quadrilateral"):
            CourtMapper([(100, 900), (700, 100), (900, 900), (200, 200)])

    def test_court_mapper_rejects_duplicate_or_collapsed_corners(self):
        with self.assertRaisesRegex(ValueError, "area is too small|too close together|convex quadrilateral"):
            CourtMapper([(100, 900), (100, 900), (700, 100), (300, 100)])

    def test_shot_destination_uses_actual_timestamps_at_irregular_sample_rates(self):
        timestamps = [0.0, 0.12, 0.20, 0.32, 0.40, 0.52, 0.60, 0.72, 0.80, 0.92, 1.0, 1.12]
        frames = [
            {
                "timestamp_s": timestamp,
                "ball": (index * 10.0, index * 2.0),
            }
            for index, timestamp in enumerate(timestamps)
        ]
        target, elapsed = _target_ball(frames, 0, sample_fps=12.0)
        # The last three observations inside 0.30–1.10 s occur at 0.80, 0.92 and 1.00 s.
        self.assertEqual(target, (90.0, 18.0))
        self.assertAlmostEqual(elapsed, 1.0, places=6)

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

    def test_same_player_candidates_do_not_extend_merge_window_indefinitely(self):
        court = CourtMapper([(100, 900), (900, 900), (700, 100), (300, 100)])
        player = {
            "bbox": (450, 700, 550, 870),
            "center": (500, 785),
            "foot": (500, 870),
        }
        players = {1: player}
        frames = [
            {"timestamp_s": 0.0, "players": players, "ball": (650, 785), "width": 1000, "height": 1000},
            {"timestamp_s": 0.5, "players": players, "ball": (590, 785), "width": 1000, "height": 1000},
            {"timestamp_s": 1.0, "players": players, "ball": (505, 785), "width": 1000, "height": 1000},
            {"timestamp_s": 1.4, "players": {}, "ball": (510, 780), "width": 1000, "height": 1000},
            {"timestamp_s": 1.5, "players": {}, "ball": (520, 775), "width": 1000, "height": 1000},
        ]

        events = extract_shot_events(frames, court, 8.0, "same_player_hits")

        self.assertEqual(len(events), 2)
        self.assertEqual(events["hitter_id"].tolist(), [1, 1])
        self.assertEqual(events["timestamp_s"].tolist(), [0.5, 1.0])

    def test_shot_candidates_from_different_players_are_not_merged(self):
        court = CourtMapper([(100, 900), (900, 900), (700, 100), (300, 100)])
        near_player = {
            "bbox": (450, 700, 550, 870),
            "center": (500, 785),
            "foot": (500, 870),
        }
        far_player = {
            "bbox": (450, 130, 550, 300),
            "center": (500, 215),
            "foot": (500, 300),
        }
        players = {1: near_player, 2: far_player}
        frames = [
            {"timestamp_s": 0.0, "players": players, "ball": (500, 785), "width": 1000, "height": 1000},
            {"timestamp_s": 0.125, "players": players, "ball": (501, 783), "width": 1000, "height": 1000},
            {"timestamp_s": 0.5, "players": players, "ball": (500, 215), "width": 1000, "height": 1000},
            {"timestamp_s": 0.8, "players": players, "ball": (502, 218), "width": 1000, "height": 1000},
            {"timestamp_s": 0.9, "players": players, "ball": (499, 216), "width": 1000, "height": 1000},
        ]

        events = extract_shot_events(frames, court, 8.0, "two_hits")

        self.assertEqual(len(events), 2)
        self.assertEqual(events["hitter_id"].tolist(), [1, 2])
        self.assertEqual(events["point_id"].tolist(), ["P001", "P001"])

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

    def test_ball_tracker_history_is_bounded_during_long_matches(self):
        tracker = BallTracker(max_prediction_gap=8)
        for index in range(10_000):
            tracker.update([], 500.0)
        self.assertEqual(tracker.frame_index, 10_000)
        self.assertLessEqual(len(tracker.history), 10)

    def test_ball_tracker_retains_velocity_after_history_rollover(self):
        tracker = BallTracker(max_prediction_gap=8)
        for index in range(100):
            tracker.update(
                [BoxDetection(index * 10 - 1, 9, index * 10 + 1, 11, 0.9, 32)],
                500.0,
            )
        # The bounded deque has rolled over, but global frame timing and
        # the most recent two detections still yield a valid velocity prior.
        selected = tracker.update([
            BoxDetection(999, 9, 1001, 11, 0.9, 32),
            BoxDetection(1019, 9, 1021, 11, 0.99, 32),
        ], 500.0)
        self.assertAlmostEqual(selected[0], 1000.0, places=5)
        self.assertLessEqual(len(tracker.history), 10)

    def test_ball_tracker_rejects_invalid_prediction_window(self):
        for gap in (0, -1, 1.5, True):
            with self.subTest(gap=gap):
                with self.assertRaises(ValueError):
                    BallTracker(max_prediction_gap=gap)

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

    def test_unverified_airborne_event_cannot_receive_score_from_optional_model(self):
        class MustNotPredict:
            def predict(self, _matrix):
                raise AssertionError("An ineligible event reached the trained model.")

        events = pd.DataFrame([
            {
                "score_eligible": False,
                "baseline_score": np.nan,
                "open_space_score": np.nan,
                "depth_score": np.nan,
                "margin_score": np.nan,
                "contact_distance_ratio": 0.4,
                "hitter_x": 1.0, "hitter_y": 2.0,
                "opponent_x": 2.0, "opponent_y": 8.0,
            }
        ])
        fake_bundle = {"model": MustNotPredict(), "features": [
            "open_space_score", "depth_score", "margin_score",
            "contact_distance_ratio", "hitter_x", "hitter_y",
            "opponent_x", "opponent_y",
        ]}
        with patch("rallyiq.decision_model.load_trained_model", return_value=fake_bundle):
            scored = apply_decision_scores(events)
        self.assertTrue(pd.isna(scored.iloc[0]["decision_score"]))
        self.assertIn("no confirmed bounce", scored.iloc[0]["score_source"])

    def test_airborne_ball_coordinates_are_never_floor_projected(self):
        mapper = CourtMapper([(100, 900), (900, 900), (700, 100), (300, 100)])
        frames = [{
            "timestamp_s": 0.0,
            "ball": (500.0, 450.0),
            "players": {1: {"foot": (500.0, 875.0)}},
        }]
        tracks = build_track_table(frames, mapper)
        ball = tracks[tracks.object_type == "ball"].iloc[0]
        player = tracks[tracks.object_type == "player"].iloc[0]
        self.assertTrue(pd.isna(ball["court_x"]))
        self.assertTrue(pd.isna(ball["court_y"]))
        self.assertFalse(pd.isna(player["court_x"]))
        self.assertFalse(pd.isna(player["court_y"]))

if __name__ == "__main__":
    unittest.main()
