import sqlite3
import tempfile
import unittest
from pathlib import Path

from rallyiq.storage import (
    authenticate_user,
    create_user,
    list_event_reviews,
    list_matches,
    profile_summary,
    save_event_reviews,
    save_match,
)


class AccountStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "rallyiq.sqlite3"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_password_hash_authentication_and_username_case(self):
        account = create_user("Player.One", "strong-test-password", self.db_path)
        authenticated = authenticate_user("player.one", "strong-test-password", self.db_path)
        self.assertEqual(authenticated["user_id"], account["user_id"])
        self.assertIsNone(authenticate_user("Player.One", "wrong-password", self.db_path))

        with sqlite3.connect(self.db_path) as connection:
            row = connection.execute("SELECT password_hash, salt FROM users WHERE user_id=?", (account["user_id"],)).fetchone()
        self.assertNotEqual(row[0], b"strong-test-password")
        self.assertEqual(len(row[1]), 16)

    def test_users_cannot_read_each_others_match_history_or_reviews(self):
        first = create_user("player_alpha", "first-password-123", self.db_path)
        second = create_user("player_beta", "second-password-456", self.db_path)

        save_match(
            first["user_id"],
            "match-001",
            "../../private_match.mp4",
            {"candidate_shot_events": 2, "player_movement": [{"distance_m": 120.0, "coverage_area_m2": 20.0}]},
            [{"event_id": "S1", "decision_score": 70.0}],
            [{"track_id": "player_1", "distance_m": 120.0}],
            self.db_path,
        )
        self.assertEqual(len(list_matches(first["user_id"], db_path=self.db_path)), 1)
        self.assertEqual(list_matches(second["user_id"], db_path=self.db_path), [])
        self.assertEqual(list_matches(first["user_id"], db_path=self.db_path)[0]["video_name"], "private_match.mp4")

        save_event_reviews(first["user_id"], "match-001", [
            {
                "event_id": "S1",
                "reviewed": True,
                "contact_confirmed": True,
                "corrected_shot_type": "forehand",
                "coach_rating": 4,
                "point_winner_id": 1,
                "coach_note": "Good decision",
            }
        ], self.db_path)
        self.assertEqual(len(list_event_reviews(first["user_id"], "match-001", self.db_path)), 1)
        self.assertEqual(list_event_reviews(second["user_id"], "match-001", self.db_path), [])

    def test_profile_summary_aggregates_only_private_history(self):
        account = create_user("player_gamma", "third-password-123", self.db_path)
        save_match(
            account["user_id"], "m1", "clip.mp4",
            {"candidate_shot_events": 3, "player_movement": [
                {"distance_m": 100.0, "coverage_area_m2": 15.0},
                {"distance_m": 140.0, "coverage_area_m2": 25.0},
            ]},
            [], [], self.db_path,
        )
        save_event_reviews(account["user_id"], "m1", [
            {"event_id": "a", "reviewed": True, "coach_rating": 4},
            {"event_id": "b", "reviewed": True, "coach_rating": 3},
        ], self.db_path)
        summary = profile_summary(account["user_id"], self.db_path)
        self.assertEqual(summary["matches_saved"], 1)
        self.assertEqual(summary["candidate_events"], 3)
        self.assertEqual(summary["review_labels"], 2)
        self.assertAlmostEqual(summary["median_track_distance_m"], 120.0)
        self.assertAlmostEqual(summary["median_coverage_area_m2"], 20.0)

    def test_rejects_weak_password_and_invalid_username(self):
        with self.assertRaises(ValueError):
            create_user("ab", "password-long-enough", self.db_path)
        with self.assertRaises(ValueError):
            create_user("valid_name", "short", self.db_path)


if __name__ == "__main__":
    unittest.main()
