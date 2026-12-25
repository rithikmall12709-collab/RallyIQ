import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from rallyiq.player_feedback_model import delete_private_feedback_model, personal_model_directory, personal_model_path
from rallyiq.storage import (
    authenticate_user,
    create_user,
    delete_user,
    initialize_database,
    export_user_data,
    list_event_reviews,
    list_matches,
    get_player_track_choice,
    get_player_training_rows,
    player_feedback_summary,
    player_history,
    profile_summary,
    save_event_reviews,
    save_match,
    save_player_track,
    save_coach_plan,
    list_coach_plans,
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
                {"track_id": "player_1", "distance_m": 100.0, "distance_m_per_min": 75.0, "coverage_area_m2": 15.0},
                {"track_id": "player_2", "distance_m": 140.0, "distance_m_per_min": 105.0, "coverage_area_m2": 25.0},
            ]},
            [{"event_id": "a"}, {"event_id": "b"}], [], self.db_path,
        )
        save_event_reviews(account["user_id"], "m1", [
            {"event_id": "a", "reviewed": True, "coach_rating": 4},
            {"event_id": "b", "reviewed": True, "coach_rating": 3},
        ], self.db_path)
        # Personal baselines stay empty until the player explicitly identifies their track.
        summary = profile_summary(account["user_id"], self.db_path)
        self.assertEqual(summary["matches_saved"], 1)
        self.assertEqual(summary["candidate_events"], 3)
        self.assertEqual(summary["review_labels"], 2)
        self.assertEqual(summary["matches_with_self_track"], 0)
        self.assertIsNone(summary["median_self_distance_per_min"])
        save_player_track(account["user_id"], "m1", "player_1", self.db_path)
        summary = profile_summary(account["user_id"], self.db_path)
        self.assertEqual(summary["matches_with_self_track"], 1)
        self.assertAlmostEqual(summary["median_self_distance_m"], 100.0)
        self.assertAlmostEqual(summary["median_self_coverage_area_m2"], 15.0)
        self.assertEqual(get_player_track_choice(account["user_id"], "m1", self.db_path), "player_1")
        self.assertEqual(len(player_history(account["user_id"], self.db_path)), 1)

    def test_rejects_weak_password_and_invalid_username(self):
        with self.assertRaises(ValueError):
            create_user("ab", "password-long-enough", self.db_path)
        with self.assertRaises(ValueError):
            create_user("valid_name", "short", self.db_path)

    def test_self_track_assignment_is_private_and_requires_saved_track(self):
        first = create_user("player_delta", "fourth-password-123", self.db_path)
        second = create_user("player_epsilon", "fifth-password-123", self.db_path)
        summary = {"player_movement": [
            {"track_id": "player_1", "distance_m": 150.0, "distance_m_per_min": 100.0, "coverage_area_m2": 18.0},
            {"track_id": "player_2", "distance_m": 240.0, "distance_m_per_min": 160.0, "coverage_area_m2": 30.0},
        ]}
        save_match(first["user_id"], "private-m", "clip.mp4", summary, [], [], self.db_path)
        save_match(second["user_id"], "private-m", "clip.mp4", summary, [], [], self.db_path)
        with self.assertRaises(ValueError):
            save_player_track(first["user_id"], "private-m", "player_99", self.db_path)
        save_player_track(first["user_id"], "private-m", "player_2", self.db_path)
        self.assertEqual(get_player_track_choice(first["user_id"], "private-m", self.db_path), "player_2")
        self.assertIsNone(get_player_track_choice(second["user_id"], "private-m", self.db_path))
        self.assertAlmostEqual(player_history(first["user_id"], self.db_path)[0]["distance_m"], 240.0)
        self.assertEqual(player_history(second["user_id"], self.db_path), [])

    def test_feedback_summary_only_uses_reviewed_events_hit_by_self_track(self):
        account = create_user("player_zeta", "sixth-password-123", self.db_path)
        events = [
            {"event_id": "S1", "hitter_id": 1, "point_id": "P1"},
            {"event_id": "S2", "hitter_id": 1, "point_id": "P1"},
            {"event_id": "S3", "hitter_id": 2, "point_id": "P2"},
            {"event_id": "S4", "hitter_id": 1, "point_id": "P3"},
        ]
        save_match(
            account["user_id"], "feedback-match", "feedback.mp4",
            {"player_movement": [{"track_id": "player_1", "distance_m": 90.0}]},
            events, [], self.db_path,
        )
        save_player_track(account["user_id"], "feedback-match", "player_1", self.db_path)
        save_event_reviews(account["user_id"], "feedback-match", [
            {"event_id": "S1", "reviewed": True, "contact_confirmed": True, "corrected_shot_type": "forehand", "coach_rating": 4, "point_winner_id": 1},
            {"event_id": "S2", "reviewed": True, "contact_confirmed": True, "corrected_shot_type": "backhand", "coach_rating": 2, "point_winner_id": 2},
            {"event_id": "S3", "reviewed": True, "contact_confirmed": True, "corrected_shot_type": "serve", "coach_rating": 5, "point_winner_id": 2},
            {"event_id": "S4", "reviewed": True, "contact_confirmed": False, "corrected_shot_type": "not a contact", "coach_rating": None},
        ], self.db_path)
        feedback = player_feedback_summary(account["user_id"], self.db_path)
        self.assertEqual(feedback["reviewed_candidate_events"], 3)
        self.assertEqual(feedback["contact_confirmed_events"], 2)
        self.assertAlmostEqual(feedback["contact_confirmation_rate"], 2.0 / 3.0, places=3)
        self.assertEqual(feedback["known_points"], 1)
        self.assertEqual({row["shot_type"] for row in feedback["shot_type_summary"]}, {"forehand", "backhand"})
    def test_account_export_contains_structured_data_but_no_password_or_video(self):
        account = create_user("player_export", "export-password-123", self.db_path)
        save_match(account["user_id"], "export-match", "practice.mp4",
                   {"candidate_shot_events": 1, "player_movement": [{"track_id": "player_1", "distance_m": 12.0}]},
                   [{"event_id": "S1", "hitter_id": 1}], [], self.db_path)
        save_player_track(account["user_id"], "export-match", "player_1", self.db_path)
        exported = export_user_data(account["user_id"], self.db_path)
        self.assertEqual(exported["account"]["username"], "player_export")
        self.assertEqual(len(exported["matches"]), 1)
        self.assertEqual(exported["matches"][0]["events"][0]["event_id"], "S1")
        self.assertFalse(exported["uploaded_videos_included"])
        self.assertIsNone(exported["private_coach_rating_model"])
        self.assertNotIn("salt", exported["account"])
        self.assertNotIn("password_hash", exported["account"])
        self.assertIn("username", exported["account"])
        self.assertNotIn("password_hash", exported["account"])

    def test_account_deletion_cascades_to_match_history_reviews_and_private_model(self):
        account = create_user("player_delete", "delete-password-123", self.db_path)
        save_match(account["user_id"], "delete-match", "clip.mp4", {}, [], [], self.db_path)
        with tempfile.TemporaryDirectory() as model_root:
            with patch.dict(os.environ, {"RALLYIQ_PERSONAL_MODEL_DIR": model_root}):
                model_dir = personal_model_directory(account["user_id"])
                model_dir.mkdir(parents=True, exist_ok=True)
                artifact = personal_model_path(account["user_id"])
                artifact.write_bytes(b"private-model-test")
                self.assertTrue(artifact.exists())
                self.assertTrue(delete_user(account["user_id"], self.db_path))
                self.assertFalse(model_dir.exists())
        self.assertFalse(delete_user(account["user_id"], self.db_path))
        self.assertEqual(list_matches(account["user_id"], db_path=self.db_path), [])
        self.assertIsNone(authenticate_user("player_delete", "delete-password-123", self.db_path))
    def test_old_match_schema_migrates_without_losing_match_rows(self):
        with sqlite3.connect(self.db_path) as connection:
            connection.executescript(
                """
                CREATE TABLE users (user_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE, salt BLOB NOT NULL, password_hash BLOB NOT NULL, created_at TEXT NOT NULL);
                CREATE TABLE matches (match_pk INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, match_key TEXT NOT NULL, video_name TEXT NOT NULL, created_at TEXT NOT NULL, summary_json TEXT NOT NULL, events_json TEXT NOT NULL, movement_json TEXT NOT NULL, UNIQUE(user_id, match_key));
                CREATE TABLE event_reviews (review_pk INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL, match_key TEXT NOT NULL, event_id TEXT NOT NULL, reviewed INTEGER NOT NULL DEFAULT 0, contact_confirmed INTEGER NOT NULL DEFAULT 0, corrected_shot_type TEXT, coach_rating REAL, point_winner_id INTEGER, coach_note TEXT, updated_at TEXT NOT NULL, UNIQUE(user_id, match_key, event_id));
                INSERT INTO users VALUES ('legacy-user', 'legacy', X'010203', X'040506', '2026-01-01T00:00:00Z');
                INSERT INTO matches(user_id, match_key, video_name, created_at, summary_json, events_json, movement_json)
                VALUES ('legacy-user', 'legacy-match', 'old.mp4', '2026-01-01T00:00:00Z', '{}', '[]', '[]');
                """
            )
        initialize_database(self.db_path)
        with sqlite3.connect(self.db_path) as connection:
            columns = {row[1] for row in connection.execute('PRAGMA table_info(matches)').fetchall()}
            row = connection.execute("SELECT match_key, trajectory_events_json FROM matches WHERE user_id='legacy-user'").fetchone()
        self.assertIn('self_track_id', columns)
        self.assertIn('trajectory_events_json', columns)
        self.assertEqual(row[0], 'legacy-match')
        self.assertEqual(row[1], '[]')

    def test_trajectory_change_candidates_are_persisted_and_exported(self):
        account = create_user("player_trajectory", "trajectory-password-123", self.db_path)
        trajectory_events = [{"trajectory_event_id": "TC0001", "timestamp_s": 1.2, "event_label": "near-player trajectory change"}]
        save_match(
            account["user_id"], "trajectory-match", "clip.mp4", {}, [],
            [], self.db_path, trajectory_events=trajectory_events,
        )
        saved = list_matches(account["user_id"], db_path=self.db_path)
        self.assertEqual(saved[0]["trajectory_events"], trajectory_events)
        exported = export_user_data(account["user_id"], self.db_path)
        self.assertEqual(exported["matches"][0]["trajectory_events"], trajectory_events)

    def test_review_writes_require_valid_match_event_ids_and_rating_range(self):
        first = create_user("player_review_owner", "review-password-123", self.db_path)
        second = create_user("player_review_other", "other-password-123", self.db_path)
        save_match(first["user_id"], "owned-match", "owned.mp4", {}, [{"event_id": "S1"}], [], self.db_path)
        with self.assertRaises(ValueError):
            save_event_reviews(second["user_id"], "owned-match", [{"event_id": "S1", "reviewed": True}], self.db_path)
        with self.assertRaises(ValueError):
            save_event_reviews(first["user_id"], "owned-match", [{"event_id": "not-an-event", "reviewed": True}], self.db_path)
        with self.assertRaises(ValueError):
            save_event_reviews(first["user_id"], "owned-match", [{"event_id": "S1", "coach_rating": 7}], self.db_path)
        with self.assertRaises(ValueError):
            save_event_reviews(first["user_id"], "owned-match", [{"event_id": "S1", "point_winner_id": 0}], self.db_path)
        save_event_reviews(first["user_id"], "owned-match", [{"event_id": "S1", "coach_rating": 4, "point_winner_id": 2}], self.db_path)
        self.assertEqual(len(list_event_reviews(first["user_id"], "owned-match", self.db_path)), 1)

    def test_account_export_includes_more_than_one_hundred_matches(self):
        account = create_user("player_many_matches", "many-matches-password-123", self.db_path)
        for index in range(101):
            save_match(
                account["user_id"], f"match-{index:03d}", f"clip-{index:03d}.mp4",
                {}, [], [], self.db_path,
            )
        exported = export_user_data(account["user_id"], self.db_path)
        self.assertEqual(len(exported["matches"]), 101)


    def test_player_training_rows_only_include_self_hit_confirmed_rated_events(self):
        account = create_user("player_training_rows", "player-training-password-123", self.db_path)
        events = [
            {"event_id": "S1", "hitter_id": 1, "shot_type": "groundstroke candidate", "candidate_confidence": 0.82, "contact_distance_ratio": 0.4, "hitter_x": 2.0, "hitter_y": 3.0, "opponent_x": 5.0, "opponent_y": 18.0},
            {"event_id": "S2", "hitter_id": 2, "shot_type": "serve candidate", "candidate_confidence": 0.7},
            {"event_id": "S3", "hitter_id": 1, "shot_type": "volley candidate", "candidate_confidence": 0.6},
        ]
        save_match(
            account["user_id"], "training-match", "training.mp4",
            {"player_movement": [{"track_id": "player_1", "distance_m": 50.0}]},
            events, [], self.db_path,
        )
        save_player_track(account["user_id"], "training-match", "player_1", self.db_path)
        save_event_reviews(account["user_id"], "training-match", [
            {"event_id": "S1", "reviewed": True, "contact_confirmed": True, "corrected_shot_type": "forehand", "coach_rating": 4},
            {"event_id": "S2", "reviewed": True, "contact_confirmed": True, "corrected_shot_type": "serve", "coach_rating": 5},
            {"event_id": "S3", "reviewed": True, "contact_confirmed": False, "corrected_shot_type": "not a contact", "coach_rating": 1},
        ], self.db_path)
        rows = get_player_training_rows(account["user_id"], self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["event_id"], "S1")
        self.assertEqual(rows[0]["corrected_shot_type"], "forehand")
        self.assertEqual(rows[0]["coach_rating"], 4.0)
        self.assertEqual(rows[0]["candidate_shot_type"], "groundstroke candidate")

    def test_model_only_deletion_preserves_account_match_history_and_labels(self):
        account = create_user("player_keep_labels", "keep-labels-password-123", self.db_path)
        save_match(
            account["user_id"], "kept-match", "clip.mp4", {},
            [{"event_id": "S1", "hitter_id": 1}],
            [{"track_id": "player_1", "distance_m": 35.0}],
            self.db_path,
        )
        save_event_reviews(account["user_id"], "kept-match", [
            {"event_id": "S1", "reviewed": True, "contact_confirmed": True, "corrected_shot_type": "forehand", "coach_rating": 4}
        ], self.db_path)
        with tempfile.TemporaryDirectory() as model_root:
            model_file = personal_model_path(account["user_id"], model_root)
            model_file.parent.mkdir(parents=True, exist_ok=True)
            model_file.write_bytes(b"private-model")
            self.assertTrue(delete_private_feedback_model(account["user_id"], model_root))
            self.assertFalse(model_file.exists())
            self.assertEqual(len(list_matches(account["user_id"], db_path=self.db_path)), 1)
            self.assertEqual(len(list_event_reviews(account["user_id"], "kept-match", self.db_path)), 1)




    def test_coach_plans_are_private_and_can_be_exported(self):
        first = create_user("coach_alpha", "coach-alpha-password", self.db_path)
        second = create_user("coach_beta", "coach-beta-password", self.db_path)
        plan = {
            "focus": "Footwork and recovery",
            "sessions_per_week": 2,
            "session_minutes": 45,
            "sessions": [{"number": 1, "title": "Session 1"}],
        }
        plan_id = save_coach_plan(first["user_id"], plan, "match-coach-1", self.db_path)
        first_plans = list_coach_plans(first["user_id"], db_path=self.db_path)
        self.assertEqual(len(first_plans), 1)
        self.assertEqual(first_plans[0]["plan_id"], plan_id)
        self.assertEqual(first_plans[0]["plan"]["focus"], plan["focus"])
        self.assertEqual(list_coach_plans(second["user_id"], db_path=self.db_path), [])
        self.assertEqual(export_user_data(first["user_id"], self.db_path)["coach_training_plans"][0]["plan_id"], plan_id)

    def test_coach_plan_rejects_invalid_records_and_invalid_limits(self):
        account = create_user("coach_gamma", "coach-gamma-password", self.db_path)
        with self.assertRaises(ValueError):
            save_coach_plan(account["user_id"], {"focus": "Footwork and recovery", "sessions": []}, db_path=self.db_path)
        with self.assertRaises(ValueError):
            list_coach_plans(account["user_id"], limit=0, db_path=self.db_path)
        with self.assertRaises(ValueError):
            save_coach_plan("missing-user", {"focus": "Footwork", "sessions": [{"number": 1}]}, db_path=self.db_path)

    def test_account_deletion_cascades_saved_coach_plans(self):
        account = create_user("coach_delta", "coach-delta-password", self.db_path)
        save_coach_plan(
            account["user_id"],
            {"focus": "Serve and first ball", "sessions": [{"number": 1}]},
            db_path=self.db_path,
        )
        self.assertEqual(len(list_coach_plans(account["user_id"], db_path=self.db_path)), 1)
        self.assertTrue(delete_user(account["user_id"], self.db_path))
        self.assertEqual(list_coach_plans(account["user_id"], db_path=self.db_path), [])


if __name__ == "__main__":
    unittest.main()
