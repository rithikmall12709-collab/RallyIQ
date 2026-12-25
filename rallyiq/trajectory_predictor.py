"""Optional short-horizon ball trajectory forecasting in image coordinates.

The predictor is a small LSTM that can be trained on the public RacketVision
tennis annotations with scripts/train_trajectory_predictor.py. It forecasts
positions in the same fixed camera image; it is not a 3-D physics simulation.
"""
from __future__ import annotations

from pathlib import Path
import math

import numpy as np


def load_trajectory_checkpoint_safely(torch, checkpoint: str | Path):
    """Load trajectory weights only; never retry with unrestricted pickle."""
    try:
        return torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "This PyTorch version does not support safe weights-only checkpoint loading. "
            "Upgrade PyTorch before using trajectory prediction."
        ) from exc


def measured_observation_fps(frames: list[dict]) -> float | None:
    """Measure average observation cadence from the original video timestamps."""
    if len(frames) < 2:
        return None
    try:
        timestamps = np.asarray(
            [float(frame["timestamp_s"]) for frame in frames],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        return None
    elapsed = float(timestamps[-1] - timestamps[0])
    if elapsed <= 0:
        return None
    return float((len(timestamps) - 1) / elapsed)


def prepare_ball_history(
    frames: list[dict],
    width: int,
    height: int,
    history_length: int = 20,
    max_gap_frames: int = 2,
    minimum_observed: int = 18,
    training_fps: float | None = None,
    fps_tolerance: float = 0.10,
):
    """Return a normalized, gap-filled fixed-length history or None."""
    if width <= 0 or height <= 0 or len(frames) < history_length:
        return None
    if not math.isfinite(fps_tolerance) or fps_tolerance < 0:
        raise ValueError("FPS tolerance must be finite and non-negative.")
    selected = frames[-history_length:]
    if training_fps is not None:
        if not math.isfinite(training_fps) or training_fps <= 0:
            raise ValueError("Trajectory training FPS must be finite and positive.")
        measured_fps = measured_observation_fps(selected)
        if measured_fps is None:
            return None
        relative_error = abs(measured_fps - training_fps) / training_fps
        if relative_error > fps_tolerance:
            return None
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
        package = load_trajectory_checkpoint_safely(torch, checkpoint)
        if not isinstance(package, dict) or "state_dict" not in package:
            raise ValueError("Trajectory checkpoint must contain state_dict and metadata.")
        metadata = package.get("metadata", {})
        self.history_length = int(metadata.get("history_length", 20))
        self.future_length = int(metadata.get("future_length", 5))
        self.training_fps = metadata.get("training_fps")
        if self.training_fps is None or not np.isfinite(float(self.training_fps)) or float(self.training_fps) <= 0:
            raise ValueError(
                "Trajectory checkpoint metadata must include a positive training_fps. "
                "Retrain the checkpoint with scripts/train_trajectory_predictor.py."
            )
        self.training_fps = float(self.training_fps)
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
            training_fps=self.training_fps,
        )
        if history is None:
            return None
        observation_fps = measured_observation_fps(frames[-self.history_length:])
        if observation_fps is None:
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
            "horizon_seconds": round(self.future_length / observation_fps, 3),
            "training_fps": self.training_fps,
            "observation_fps": round(observation_fps, 3),
            "points": points,
            "coordinate_space": "normalized fixed-camera image plane",
            "interpretation": "learned short-horizon visual forecast; not a 3-D physics simulation",
        }
