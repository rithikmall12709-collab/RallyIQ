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
    """Add model score columns; coach-trained output is scaled from 1-5 to 0-100."""
    if events.empty:
        events["decision_score"] = []
        events["score_source"] = []
        return events

    bundle = load_trained_model(model_path)
    if bundle is not None:
        features = bundle.get("features", FEATURE_COLUMNS)
        available = [column for column in features if column in events.columns]
        if len(available) == len(features):
            matrix = events[features].replace([np.inf, -np.inf], np.nan)
            matrix = matrix.fillna(matrix.median()).fillna(0.0)
            predicted_rating = bundle["model"].predict(matrix)
            events["decision_score"] = np.clip(predicted_rating * 20.0, 0, 100)
            events["score_source"] = "coach-trained model"
            return events

    events["decision_score"] = events["baseline_score"]
    has_score = np.isfinite(events["decision_score"])
    events["score_source"] = np.where(
        has_score,
        "heuristic baseline",
        "unavailable: no confirmed bounce or landing point",
    )
    return events
