import unittest

from rallyiq.court import COURT_LENGTH_M, COURT_WIDTH_M, CourtMapper
from rallyiq.decision_model import baseline_decision_score
from rallyiq.events import extract_shot_events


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
        self.assertIn("target_estimated", events.columns)


if __name__ == "__main__":
    unittest.main()
