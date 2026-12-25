import os
import shutil
import tempfile
import unittest

import joblib
from pathlib import Path
from unittest.mock import patch

from rallyiq.storage import create_user, export_user_data
from rallyiq.player_feedback_model import (
    delete_private_feedback_model,
    personal_model_directory,
    personal_model_path,
    load_private_feedback_model,
    predict_private_coach_ratings,
    predict_private_self_track_coach_ratings,
    _feature_frame,
    train_private_feedback_model,
)


class PrivatePlayerFeedbackModelTests(unittest.TestCase):
    def _training_rows(self):
        rows = []
        for index in range(100):
            confidence = ((index * 37) % 100) / 100.0
            rows.append({
                "user_match_key": f"match-{index % 5}",
                "event_id": f"event-{index:03d}",
                "candidate_shot_type": "serve candidate" if index % 3 == 0 else "groundstroke candidate",
                "corrected_shot_type": "forehand",
                "candidate_confidence": confidence,
                "contact_distance_ratio": 1.0 - 0.5 * confidence,
                "hitter_x": 2.0 + confidence,
                "hitter_y": 3.0 + 2.0 * confidence,
                "opponent_x": 5.0 - confidence,
                "opponent_y": 18.0 - confidence,
                "coach_rating": 1.0 + 4.0 * confidence,
            })
        return rows

    def test_private_model_trains_only_if_it_beats_match_held_out_baseline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = train_private_feedback_model(
                "account-one", model_root=temp_dir, rows=self._training_rows(),
                min_examples=30, min_matches=3,
            )
            self.assertEqual(result["status"], "saved")
            self.assertLess(result["metrics"]["mae"], result["metrics"]["mean_baseline_mae"])
            self.assertGreaterEqual(result["metrics"]["test_matches"], 1)
            self.assertTrue(personal_model_path("account-one", temp_dir).exists())
            trained_bundle = load_private_feedback_model("account-one", temp_dir)
            self.assertEqual(trained_bundle["metadata"]["trained_examples"], 100)
            self.assertIn("match-group holdout", trained_bundle["metadata"]["evaluation_split"])
            self.assertNotEqual(
                personal_model_directory("account-one", temp_dir),
                personal_model_directory("account-two", temp_dir),
            )
            self.assertFalse(personal_model_path("account-two", temp_dir).exists())
            # Even if an artifact is accidentally copied into another account folder,
            # the embedded fingerprint must reject loading it there.
            first_path = personal_model_path("account-one", temp_dir)
            second_path = personal_model_path("account-two", temp_dir)
            second_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(first_path, second_path)
            with self.assertRaises(ValueError):
                load_private_feedback_model("account-two", temp_dir)
            prediction = predict_private_coach_ratings(
                "account-one",
                [{"shot_type": "groundstroke candidate", "candidate_confidence": 0.8}],
                model_root=temp_dir,
            )
            self.assertIsNotNone(prediction)
            self.assertEqual(len(prediction["predicted_ratings"]), 1)
            self.assertGreaterEqual(prediction["predicted_ratings"][0], 1.0)
            self.assertLessEqual(prediction["predicted_ratings"][0], 5.0)
            with self.assertRaises(ValueError):
                predict_private_coach_ratings(
                    "account-two",
                    [{"shot_type": "groundstroke candidate", "candidate_confidence": 0.8}],
                    model_root=temp_dir,
                )
            self_track_predictions = predict_private_self_track_coach_ratings(
                "account-one",
                [
                    {"event_id": "self-event", "hitter_id": 1, "shot_type": "groundstroke candidate", "candidate_confidence": 0.8},
                    {"event_id": "opponent-event", "hitter_id": 2, "shot_type": "serve candidate", "candidate_confidence": 0.9},
                ],
                "player_1",
                model_root=temp_dir,
            )
            self.assertEqual(set(self_track_predictions), {"self-event"})
            self.assertIsNone(predict_private_self_track_coach_ratings(
                "account-one", [], None, model_root=temp_dir
            ))

    def test_live_shot_type_maps_to_training_categorical_feature(self):
        features = _feature_frame([
            {"shot_type": "forehand candidate", "candidate_confidence": 0.8}
        ])
        self.assertEqual(features.iloc[0]["candidate_shot_type"], "forehand candidate")

    def test_training_requires_minimum_sample_and_match_counts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = train_private_feedback_model(
                "account-small", model_root=temp_dir, rows=self._training_rows()[:10],
                min_examples=30, min_matches=3,
            )
            self.assertEqual(result["status"], "insufficient_data")
            self.assertFalse(personal_model_path("account-small", temp_dir).exists())


    def test_private_model_can_be_deleted_without_touching_other_users(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            first = personal_model_path("account-one", temp_dir)
            second = personal_model_path("account-two", temp_dir)
            first.parent.mkdir(parents=True, exist_ok=True)
            second.parent.mkdir(parents=True, exist_ok=True)
            first.write_bytes(b"first-model")
            second.write_bytes(b"second-model")
            self.assertTrue(delete_private_feedback_model("account-one", temp_dir))
            self.assertFalse(first.exists())
            self.assertTrue(second.exists())
            self.assertFalse(delete_private_feedback_model("account-one", temp_dir))


    def test_account_json_export_includes_private_model_metrics_without_binary(self):
        from rallyiq.storage import delete_user
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {"RALLYIQ_PERSONAL_MODEL_DIR": temp_dir}):
                account = create_user("player_model_export", "model-export-password-123", Path(temp_dir) / "accounts.sqlite3")
                result = train_private_feedback_model(
                    account["user_id"],
                    model_root=temp_dir,
                    rows=self._training_rows(),
                    min_examples=30,
                    min_matches=3,
                )
                self.assertEqual(result["status"], "saved")
                exported = export_user_data(
                    account["user_id"],
                    db_path=Path(temp_dir) / "accounts.sqlite3",
                )
                model_export = exported["private_coach_rating_model"]
                self.assertIsNotNone(model_export)
                self.assertEqual(model_export["trained_examples"], 100)
                self.assertIn("mae", model_export["metrics"])
                self.assertFalse(model_export["binary_artifact_included"])
                self.assertNotIn("user_fingerprint", model_export)
                delete_user(account["user_id"], Path(temp_dir) / "accounts.sqlite3")


    def test_private_model_schema_mismatch_requires_retraining(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = train_private_feedback_model(
                "account-schema",
                model_root=temp_dir,
                rows=self._training_rows(),
                min_examples=30,
                min_matches=3,
            )
            self.assertEqual(result["status"], "saved")
            path = personal_model_path("account-schema", temp_dir)
            bundle = joblib.load(path)
            bundle["metadata"]["model_schema_version"] = "old-schema"
            joblib.dump(bundle, path)
            with self.assertRaisesRegex(ValueError, "older feature schema"):
                load_private_feedback_model("account-schema", temp_dir)


if __name__ == "__main__":
    unittest.main()