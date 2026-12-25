"""Explainable tactical baseline and optional coach-trained regressor."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FEATURE_COLUMNS = [
    "open_space_score",
    "depth_score",
    "margin_score",
    "contact_distance_ratio",
    "hitter_x",
    "hitter_y",
    "opponent_x",
    "opponent_y",
]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "artifacts" / "decision_model.joblib"


def baseline_decision_score(open_space: float, depth: float, margin: float) -> float:
    """Return an explicitly heuristic score, not a learned probability."""
    parts = [open_space, depth, margin]
    if any(value is None or not np.isfinite(value) for value in parts):
        return float("nan")
    return float(np.clip(0.45 * open_space + 0.35 * depth + 0.20 * margin, 0, 100))


def load_trained_model(path: str | Path = DEFAULT_MODEL_PATH):
    path = Path(path)
    if not path.exists():
        return None
    try:
        import joblib

        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "model" not in bundle:
            return None
        return bundle
    except Exception:
        return None


def apply_decision_scores(events, model_path: str | Path = DEFAULT_MODEL_PATH):
    """Score only events explicitly marked eligible by validated landing evidence.

    Candidate-contact proximity or an airborne point projected onto the floor is
    not sufficient. This gate applies equally to the heuristic and learned
    model so an optional model cannot silently score incomplete evidence.
    """
    if events.empty:
        events["decision_score"] = []
        events["score_source"] = []
        return events

    eligible = (
        events["score_eligible"].fillna(False).astype(bool)
        if "score_eligible" in events.columns
        else np.zeros(len(events), dtype=bool)
    )
    events["decision_score"] = np.nan
    events["score_source"] = "unavailable: no confirmed bounce or landing evidence"
    if not bool(np.any(eligible)):
        return events

    bundle = load_trained_model(model_path)
    if bundle is not None:
        features = bundle.get("features", FEATURE_COLUMNS)
        if all(column in events.columns for column in features):
            matrix = events.loc[eligible, features].replace([np.inf, -np.inf], np.nan)
            matrix = matrix.fillna(matrix.median()).fillna(0.0)
            predicted_rating = bundle["model"].predict(matrix)
            events.loc[eligible, "decision_score"] = np.clip(predicted_rating * 20.0, 0, 100)
            events.loc[eligible, "score_source"] = "coach-trained model"
            return events

    events.loc[eligible, "decision_score"] = events.loc[eligible, "baseline_score"]
    valid = eligible & np.isfinite(events["decision_score"].to_numpy(dtype=float))
    events.loc[valid, "score_source"] = "heuristic baseline"
    events.loc[eligible & ~valid, "score_source"] = "unavailable: validated scoring features missing"
    return events
