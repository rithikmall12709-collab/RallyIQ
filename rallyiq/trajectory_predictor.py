"""Optional short-horizon ball trajectory forecasting in image coordinates.

The predictor is a small LSTM that can be trained on the public RacketVision
tennis annotations with scripts/train_trajectory_predictor.py. It forecasts
positions in the same fixed camera image; it is not a 3-D physics simulation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def prepare_ball_history(
    frames: list[dict],
    width: int,
    height: int,
    history_length: int = 20,
    max_gap_frames: int = 2,
    minimum_observed: int = 18,
):
    """Return a normalized, gap-filled fixed-length history or None."""
    if width <= 0 or height <= 0 or len(frames) < history_length:
        return None
    selected = frames[-history_length:]
    points = np.full((history_length, 2), np.nan, dtype=np.float32)
    observed = np.zeros(history_length, dtype=bool)
    for index, frame in enumerate(selected):
        point = frame.get("ball")
        if point is None:
            continue
        points[index] = (float(point[0]), float(point[1]))
        observed[index] = True

    if int(observed.sum()) < minimum_observed:
        return None
    indices = np.flatnonzero(observed)
    for first, second in zip(indices, indices[1:]):
        gap = second - first - 1
        if gap > max_gap_frames:
            return None
        for index in range(first + 1, second):
            fraction = (index - first) / (second - first)
            points[index] = points[first] + fraction * (points[second] - points[first])
    if not observed[-1]:
        return None
    if not np.isfinite(points).all():
        return None
    points[:, 0] /= float(width)
    points[:, 1] /= float(height)
    return points


class BallTrajectoryPredictor:
    """Load a locally trained ball-only LSTM and forecast future image points."""

    def __init__(self, checkpoint: str | Path, device: str | None = None):
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for trajectory prediction.") from exc

        self.torch = torch
        device_name = "cuda:0" if device == "0" else device
        self.device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        try:
            package = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        except TypeError:
            package = torch.load(str(checkpoint), map_location="cpu")
        if not isinstance(package, dict) or "state_dict" not in package:
            raise ValueError("Trajectory checkpoint must contain state_dict and metadata.")
        metadata = package.get("metadata", {})
        self.history_length = int(metadata.get("history_length", 20))
        self.future_length = int(metadata.get("future_length", 5))
        hidden_size = int(metadata.get("hidden_size", 128))
        layers = int(metadata.get("num_layers", 2))
        dropout = float(metadata.get("dropout", 0.1))

        future_length = self.future_length

        class BallLSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=2,
                    hidden_size=hidden_size,
                    num_layers=layers,
                    batch_first=True,
                    dropout=dropout if layers > 1 else 0.0,
                )
                self.head = nn.Sequential(
                    nn.LayerNorm(hidden_size),
                    nn.Linear(hidden_size, hidden_size),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_size, future_length * 2),
                )

            def forward(self, history):
                output, _ = self.lstm(history)
                prediction = self.head(output[:, -1])
                return prediction.view(-1, self.future_length, 2)

        self.model = BallLSTM()
        self.model.load_state_dict(package["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.metadata = metadata

    def predict(self, frames: list[dict], width: int, height: int):
        history = prepare_ball_history(
            frames,
            width,
            height,
            history_length=self.history_length,
        )
        if history is None:
            return None
        tensor = self.torch.from_numpy(history[None]).float().to(self.device)
        with self.torch.inference_mode():
            predicted = self.model(tensor)[0].detach().cpu().numpy()
        predicted = np.clip(predicted, 0.0, 1.0)
        points = [
            {
                "step": index + 1,
                "pixel_x": float(point[0] * width),
                "pixel_y": float(point[1] * height),
            }
            for index, point in enumerate(predicted)
        ]
        return {
            "model": "RallyIQ ball-only LSTM",
            "history_length": self.history_length,
            "horizon_frames": self.future_length,
            "points": points,
            "coordinate_space": "normalized fixed-camera image plane",
            "interpretation": "learned short-horizon visual forecast; not a 3-D physics simulation",
        }
