"""Evaluate a trained trajectory checkpoint on the untouched RacketVision test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

# Make repository modules importable when invoked as a script.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_trajectory_predictor import BallLSTM, WindowDataset, evaluate, locate_tennis_root, load_rally_segments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/racketvision")
    parser.add_argument("--checkpoint", default="models/trajectory/ball_lstm_best.pt")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-windows", type=int, default=0, help="0 evaluates all available test windows")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    package = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    metadata = package.get("metadata", {})
    history_length = int(metadata.get("history_length", 20))
    future_length = int(metadata.get("future_length", 5))
    hidden_size = int(metadata.get("hidden_size", 128))
    layers = int(metadata.get("num_layers", 2))
    dropout = float(metadata.get("dropout", 0.1))

    data_root = locate_tennis_root(Path(args.data_dir).resolve())
    annotations = json.loads((data_root / "info" / "test.json").read_text(encoding="utf-8"))
    segments = []
    for match, rally in annotations:
        segments.extend(load_rally_segments(data_root, match, rally))

    dataset = WindowDataset(
        segments, history_length, future_length, stride=1, max_windows=args.max_windows
    )
    if not len(dataset):
        raise RuntimeError("No valid test windows found. Check the public dataset and checkpoint.")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BallLSTM(history_length, future_length, hidden_size, layers, dropout).to(device)
    model.load_state_dict(package["state_dict"], strict=True)
    metrics = evaluate(model, loader, device)

    print(f"test rallies: {len(annotations):,}")
    print(f"test windows: {len(dataset):,}")
    print(f"test ADE (px on 1920x1080): {metrics['ade_px_on_1920x1080']:.3f}")
    print(f"test FDE (px on 1920x1080): {metrics['fde_px_on_1920x1080']:.3f}")
    print(f"constant-velocity ADE: {metrics['constant_velocity_ade_px_on_1920x1080']:.3f}")
    print(f"constant-velocity FDE: {metrics['constant_velocity_fde_px_on_1920x1080']:.3f}")
    print(f"ADE improvement vs constant velocity: {metrics['ade_improvement_vs_constant_velocity_pct']}%")
    print("This is the untouched official test split; report the model checkpoint and dataset version with these metrics.")


if __name__ == "__main__":
    main()
