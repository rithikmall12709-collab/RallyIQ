"""Per-account coach-rating models trained only from private reviewed labels.

These models predict a player's historical coach-rating pattern (1–5). They
are not tactical quality scores and never bypass the separate landing-evidence
gate in decision_model.py. Every model artifact is stored in a user-hashed
directory and is never pooled with another account's data.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = [
    "candidate_confidence",
    "contact_distance_ratio",
    "hitter_x",
    "hitter_y",
    "opponent_x",
    "opponent_y",
]
CATEGORICAL_FEATURES = ["candidate_shot_type"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MODEL_SCHEMA_VERSION = "2026-12-25.1"


def personal_model_directory(user_id: str, model_root: str | Path | None = None) -> Path:
    """Return a private, non-identifying path for this account's model artifact."""
    root = Path(
        model_root
        or os.environ.get(
            "RALLYIQ_PERSONAL_MODEL_DIR",
            Path(__file__).resolve().parent.parent / "models" / "users",
        )
    )
    fingerprint = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:20]
    return root / fingerprint


def personal_model_path(user_id: str, model_root: str | Path | None = None) -> Path:
    return personal_model_directory(user_id, model_root) / "coach_feedback_rating.joblib"


def _feature_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if "candidate_shot_type" not in frame.columns and "shot_type" in frame.columns:
        frame["candidate_shot_type"] = frame["shot_type"]
    for column in FEATURE_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan if column in NUMERIC_FEATURES else "unknown"
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "shot_type" in frame.columns:
        frame["candidate_shot_type"] = frame["candidate_shot_type"].fillna(frame["shot_type"])
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].fillna("unknown").astype(str)
    return frame[FEATURE_COLUMNS]


def _build_model() -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    estimator = RandomForestRegressor(
        n_estimators=160,
        max_depth=5,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=42,
        n_jobs=1,
    )
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def train_private_feedback_model(
    user_id: str,
    db_path: str | Path | None = None,
    model_root: str | Path | None = None,
    rows: list[dict] | None = None,
    min_examples: int = 30,
    min_matches: int = 3,
):
    """Train one private model with entire matches held out for evaluation.

    The model is saved only if it beats a constant-mean rating baseline on the
    held-out matches. It requires explicit invocation (for example, a user
    clicking the training control); it is never updated automatically.
    """
    if rows is None:
        from .storage import get_player_training_rows
        rows = get_player_training_rows(user_id, db_path=db_path)

    if not rows:
        return {
            "status": "insufficient_data",
            "examples": 0,
            "matches": 0,
            "required_examples": int(min_examples),
            "required_matches": int(min_matches),
            "message": "No coach-rated, confirmed events were found for your selected player tracks.",
        }

    usable = [
        row for row in rows
        if row.get("coach_rating") is not None and row.get("user_match_key")
    ]
    match_ids = sorted({str(row["user_match_key"]) for row in usable})
    if len(usable) < min_examples or len(match_ids) < min_matches:
        return {
            "status": "insufficient_data",
            "examples": len(usable),
            "matches": len(match_ids),
            "required_examples": int(min_examples),
            "required_matches": int(min_matches),
            "message": (
                f"Private model training needs at least {min_examples} rated events "
                f"across {min_matches} different matches."
            ),
        }

    frame = pd.DataFrame(usable)
    X = _feature_frame(usable)
    y = pd.to_numeric(frame["coach_rating"], errors="coerce").to_numpy(dtype=float)
    groups = frame["user_match_key"].astype(str).to_numpy()
    valid = np.isfinite(y) & (y >= 1.0) & (y <= 5.0)
    X = X.loc[valid].reset_index(drop=True)
    y = y[valid]
    groups = groups[valid]
    if len(y) < min_examples or len(np.unique(groups)) < min_matches:
        return {
            "status": "insufficient_data",
            "examples": int(len(y)),
            "matches": int(len(np.unique(groups))),
            "required_examples": int(min_examples),
            "required_matches": int(min_matches),
            "message": "Insufficient valid rating labels after data checks.",
        }

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_indices, test_indices = next(splitter.split(X, y, groups=groups))
    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])
    if not train_indices.size or not test_indices.size or train_groups & test_groups:
        return {
            "status": "invalid_split",
            "examples": int(len(y)),
            "matches": int(len(np.unique(groups))),
            "message": "Could not form a match-independent train/test split.",
        }

    model = _build_model()
    model.fit(X.iloc[train_indices], y[train_indices])
    predicted = np.clip(model.predict(X.iloc[test_indices]), 1.0, 5.0)
    baseline_value = float(np.mean(y[train_indices]))
    baseline = np.full(len(test_indices), baseline_value, dtype=float)
    mae = float(np.mean(np.abs(y[test_indices] - predicted)))
    baseline_mae = float(np.mean(np.abs(y[test_indices] - baseline)))

    metrics = {
        "examples": int(len(y)),
        "matches": int(len(np.unique(groups))),
        "train_examples": int(len(train_indices)),
        "test_examples": int(len(test_indices)),
        "train_matches": int(len(train_groups)),
        "test_matches": int(len(test_groups)),
        "mae": round(mae, 4),
        "mean_baseline_mae": round(baseline_mae, 4),
        "improvement_over_mean_baseline_pct": round(
            100.0 * (baseline_mae - mae) / baseline_mae, 2
        ) if baseline_mae > 0 else None,
    }

    if mae >= baseline_mae:
        return {
            "status": "not_better_than_baseline",
            "metrics": metrics,
            "message": "The private model did not beat the held-out mean-rating baseline. No model was saved.",
        }

    # The holdout result above is final for this training run. Once the model
    # has passed the baseline gate, refit the artifact on all eligible personal
    # labels so the deployed account model benefits from the complete dataset.
    final_model = _build_model()
    final_model.fit(X, y)

    output_path = personal_model_path(user_id, model_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": final_model,
        "metadata": {
            "purpose": "predict this account's historical coach rating",
            "model_schema_version": MODEL_SCHEMA_VERSION,
            "user_fingerprint": hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:20],
            "feature_columns": FEATURE_COLUMNS,
            "metrics": metrics,
            "trained_examples": int(len(y)),
            "trained_matches": int(len(np.unique(groups))),
            "evaluation_split": "match-group holdout before final full-data refit",
            "scope": "private to one account; no cross-user data",
        },
    }
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix="rallyiq-private-model-",
            suffix=".joblib.tmp",
            dir=output_path.parent,
            delete=False,
        ) as temporary:
            temp_path = Path(temporary.name)
        joblib.dump(bundle, temp_path)
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return {
        "status": "saved",
        "path": str(output_path),
        "metrics": metrics,
        "message": "Your private coach-rating model beat its match-held-out mean baseline and was saved separately.",
    }


def load_private_feedback_model(user_id: str, model_root: str | Path | None = None):
    """Load only the current account's own locally stored model artifact."""
    path = personal_model_path(user_id, model_root)
    if not path.exists():
        return None
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle or "metadata" not in bundle:
        raise ValueError("Private player model artifact is invalid.")
    metadata = bundle["metadata"]
    if metadata.get("model_schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError(
            "Private player model uses an older feature schema. Retrain it from your saved coach labels."
        )
    if metadata.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError(
            "Private player model feature columns do not match this RallyIQ version. Retrain it from your saved coach labels."
        )
    expected = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:20]
    if bundle["metadata"].get("user_fingerprint") != expected:
        raise ValueError("Private player model belongs to a different account.")
    return bundle



def delete_private_feedback_model(
    user_id: str,
    model_root: str | Path | None = None,
) -> bool:
    """Delete this account's model artifact without deleting its labels/history."""
    path = personal_model_path(user_id, model_root)
    if not path.exists():
        return False
    path.unlink()
    # Remove the hashed account folder only if no other model-side files remain.
    try:
        path.parent.rmdir()
    except OSError:
        pass
    return True


def predict_private_self_track_coach_ratings(
    user_id: str,
    events,
    self_track_id: str | None,
    model_root: str | Path | None = None,
):
    """Predict ratings only for events attributed to the selected self-track.

    Opponent rows are never passed into the private model. Returns an
    event_id -> estimated coach-rating mapping, or None when no model/track
    is available.
    """
    if not self_track_id or not str(self_track_id).startswith("player_"):
        return None
    try:
        self_track_number = int(str(self_track_id).split("_", 1)[1])
    except (ValueError, IndexError):
        return None

    if isinstance(events, pd.DataFrame):
        own_events = events[events["hitter_id"] == self_track_number].copy()
    else:
        rows = list(events or [])
        own_events = [
            row for row in rows
            if int(row.get("hitter_id", -1)) == self_track_number
        ]
    if len(own_events) == 0:
        return {}

    prediction = predict_private_coach_ratings(user_id, own_events, model_root=model_root)
    if prediction is None:
        return None
    event_ids = (
        own_events["event_id"].tolist()
        if isinstance(own_events, pd.DataFrame)
        else [row.get("event_id") for row in own_events]
    )
    return {
        str(event_id): float(value)
        for event_id, value in zip(event_ids, prediction["predicted_ratings"])
        if event_id is not None
    }


def predict_private_coach_ratings(
    user_id: str,
    events,
    model_root: str | Path | None = None,
):
    """Return per-event coach-rating predictions from this account's own model."""
    bundle = load_private_feedback_model(user_id, model_root)
    if bundle is None or events is None or len(events) == 0:
        return None
    if isinstance(events, pd.DataFrame):
        rows = events.to_dict(orient="records")
    else:
        rows = list(events)
    features = _feature_frame(rows)
    values = np.clip(bundle["model"].predict(features), 1.0, 5.0)
    return {
        "predicted_ratings": [round(float(value), 2) for value in values],
        "metadata": bundle["metadata"],
    }
