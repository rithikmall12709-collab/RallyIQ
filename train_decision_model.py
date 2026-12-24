"""Train a coach-supervised tactical score model from reviewed RallyIQ events.

Example:
  python train_decision_model.py --data labeled_events.csv

`labeled_events.csv` should contain exported event columns plus coach_rating
(1-5). Combine multiple matches into one CSV before training.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from rallyiq.decision_model import DEFAULT_MODEL_PATH, FEATURE_COLUMNS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Combined RallyIQ event CSV with coach_rating column")
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH), help="Output joblib model path")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    required = set(FEATURE_COLUMNS + ["coach_rating"])
    missing = sorted(required - set(data.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {', '.join(missing)}")

    data["coach_rating"] = pd.to_numeric(data["coach_rating"], errors="coerce")
    data = data[data.coach_rating.between(1, 5)].copy()
    data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["coach_rating"])
    if len(data) < 20:
        raise SystemExit(f"Only {len(data)} rated events found. Collect at least 20; 100+ across several matches is a better starting point.")

    x = data[FEATURE_COLUMNS].fillna(data[FEATURE_COLUMNS].median()).fillna(0.0)
    y = data.coach_rating.astype(float)
    if "match_id" in data.columns and data.match_id.nunique() >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
        train_idx, test_idx = next(splitter.split(x, y, groups=data.match_id))
        print(f"Validation split grouped by match ({data.match_id.nunique()} matches).")
    else:
        train_idx, test_idx = train_test_split(np.arange(len(data)), test_size=0.25, random_state=42)
        print("WARNING: no 3+ match IDs detected; row-wise split may overestimate generalization.")

    model = RandomForestRegressor(
        n_estimators=350,
        max_depth=6,
        min_samples_leaf=3,
        max_features=0.85,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x.iloc[train_idx], y.iloc[train_idx])
    predictions = np.clip(model.predict(x.iloc[test_idx]), 1, 5)
    print(f"Held-out MAE (coach rating 1-5): {mean_absolute_error(y.iloc[test_idx], predictions):.3f}")
    try:
        print(f"Held-out R²: {r2_score(y.iloc[test_idx], predictions):.3f}")
    except Exception:
        pass

    # Fit the final model on all labeled events after reporting held-out metrics.
    model.fit(x, y)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_COLUMNS, "rating_scale": "coach_rating_1_to_5"}, output)
    print(f"Saved coach-trained model to: {output}")
    print("The app will use this model automatically on the next analysis run.")


if __name__ == "__main__":
    main()
