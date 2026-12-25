"""Train a ball-only short-horizon LSTM on public RacketVision tennis labels.

The official match-level train/validation/test splits are respected. The test
split is not touched. This model predicts future image coordinates; it is not
a physical ball-flight or spin simulator.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def interpolate_short_gaps(points: np.ndarray, max_gap: int = 2):
    output = points.copy()
    observed = np.isfinite(points).all(axis=1)
    indices = np.flatnonzero(observed)
    filled = np.zeros(len(points), dtype=bool)
    for first, second in zip(indices, indices[1:]):
        gap = second - first - 1
        if 0 < gap <= max_gap:
            for index in range(first + 1, second):
                fraction = (index - first) / (second - first)
                output[index] = points[first] + fraction * (points[second] - points[first])
                filled[index] = True
    return output, observed | filled


def contiguous_segments(valid: np.ndarray):
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    split_points = np.where(np.diff(indices) > 1)[0] + 1
    return [part for part in np.split(indices, split_points) if len(part)]


def locate_tennis_root(data_dir: Path):
    if (data_dir / "info" / "train.json").exists():
        return data_dir
    if (data_dir / "tennis" / "info" / "train.json").exists():
        return data_dir / "tennis"
    raise FileNotFoundError(
        f"Could not find tennis/info/train.json under {data_dir}. "
        "Download the RacketVision tennis subset first."
    )


def video_dimensions(root: Path, match: str, rally: str):
    frame_zero = root / "all" / match / "frame" / rally / "0000.jpg"
    image = cv2.imread(str(frame_zero))
    if image is not None:
        return image.shape[1], image.shape[0]

    video = root / "videos" / f"{match}_{rally}.mp4"
    cap = cv2.VideoCapture(str(video))
    if cap.isOpened():
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if width > 0 and height > 0:
            return width, height
    cap.release()
    raise FileNotFoundError(f"Cannot determine source dimensions for {match}/{rally}.")


def load_rally_segments(root: Path, match: str, rally: str, max_gap: int = 2):
    csv_path = root / "all" / match / "csv" / f"{rally}_ball.csv"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    required = {"Frame", "X", "Y", "Visibility"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_path} must contain {sorted(required)}")

    width, height = video_dimensions(root, match, rally)
    frame_numbers = pd.to_numeric(df["Frame"], errors="coerce").to_numpy()
    x_values = pd.to_numeric(df["X"], errors="coerce").to_numpy()
    y_values = pd.to_numeric(df["Y"], errors="coerce").to_numpy()
    visible_values = pd.to_numeric(df["Visibility"], errors="coerce").fillna(0).to_numpy(dtype=float)

    valid_frame_numbers = np.isfinite(frame_numbers)
    if not valid_frame_numbers.any():
        return []
    frame_numbers = frame_numbers[valid_frame_numbers].astype(int)
    x_values = x_values[valid_frame_numbers]
    y_values = y_values[valid_frame_numbers]
    visible_values = visible_values[valid_frame_numbers]
    last_frame = int(frame_numbers.max())
    points = np.full((last_frame + 1, 2), np.nan, dtype=np.float32)

    for frame_no, x, y, visibility in zip(frame_numbers, x_values, y_values, visible_values):
        if visibility > 0 and np.isfinite([x, y]).all() and x >= 0 and y >= 0:
            points[frame_no] = (x / width, y / height)

    points, valid = interpolate_short_gaps(points, max_gap=max_gap)
    return [points[segment].astype(np.float32) for segment in contiguous_segments(valid)]


class WindowDataset(Dataset):
    def __init__(self, segments, history_length: int, future_length: int, stride: int, max_windows: int):
        self.segments = segments
        self.history_length = history_length
        self.future_length = future_length
        self.references = []
        total = history_length + future_length
        for segment_index, segment in enumerate(segments):
            final_start = len(segment) - total
            for start in range(0, final_start + 1, stride):
                self.references.append((segment_index, start))
                if max_windows > 0 and len(self.references) >= max_windows:
                    return

    def __len__(self):
        return len(self.references)

    def __getitem__(self, index):
        segment_index, start = self.references[index]
        segment = self.segments[segment_index]
        history = segment[start:start + self.history_length]
        future = segment[start + self.history_length:start + self.history_length + self.future_length]
        return torch.from_numpy(history.copy()), torch.from_numpy(future.copy())


class BallLSTM(nn.Module):
    def __init__(self, history_length: int = 20, future_length: int = 5, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.history_length = history_length
        self.future_length = future_length
        self.lstm = nn.LSTM(
            input_size=2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size, future_length * 2),
        )

    def forward(self, history):
        output, _ = self.lstm(history)
        return self.head(output[:, -1]).view(-1, self.future_length, 2)


def evaluate(model, loader, device):
    model.eval()
    losses, ade_values, fde_values = [], [], []
    baseline_ade_values, baseline_fde_values = [], []
    with torch.inference_mode():
        for history, future in loader:
            history = history.to(device)
            future = future.to(device)
            prediction = model(history)
            loss = nn.functional.smooth_l1_loss(prediction, future)
            # Constant-velocity extrapolation is the minimum useful reference.
            last = history[:, -1:, :]
            velocity = history[:, -1:, :] - history[:, -2:-1, :]
            steps = torch.arange(1, future.shape[1] + 1, device=device, dtype=history.dtype).view(1, -1, 1)
            baseline = torch.clamp(last + velocity * steps, 0.0, 1.0)
            # Report pixel errors on a 1920x1080 reference canvas.
            delta_x = (prediction[..., 0] - future[..., 0]) * 1920.0
            delta_y = (prediction[..., 1] - future[..., 1]) * 1080.0
            distances = torch.sqrt(delta_x.square() + delta_y.square())
            baseline_dx = (baseline[..., 0] - future[..., 0]) * 1920.0
            baseline_dy = (baseline[..., 1] - future[..., 1]) * 1080.0
            baseline_distances = torch.sqrt(baseline_dx.square() + baseline_dy.square())
            losses.append(float(loss.item()))
            ade_values.extend(distances.mean(dim=1).cpu().tolist())
            fde_values.extend(distances[:, -1].cpu().tolist())
            baseline_ade_values.extend(baseline_distances.mean(dim=1).cpu().tolist())
            baseline_fde_values.extend(baseline_distances[:, -1].cpu().tolist())
    model_ade = float(np.mean(ade_values)) if ade_values else None
    baseline_ade = float(np.mean(baseline_ade_values)) if baseline_ade_values else None
    improvement = None
    if model_ade is not None and baseline_ade is not None and baseline_ade > 0:
        improvement = round(100.0 * (baseline_ade - model_ade) / baseline_ade, 2)
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "ade_px_on_1920x1080": model_ade,
        "fde_px_on_1920x1080": float(np.mean(fde_values)) if fde_values else None,
        "constant_velocity_ade_px_on_1920x1080": baseline_ade,
        "constant_velocity_fde_px_on_1920x1080": float(np.mean(baseline_fde_values)) if baseline_fde_values else None,
        "ade_improvement_vs_constant_velocity_pct": improvement,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/racketvision")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--history", type=int, default=20)
    parser.add_argument("--future", type=int, default=5)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--max-windows", type=int, default=300000)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", default="models/trajectory/ball_lstm_best.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--training-fps",
        type=float,
        default=25.0,
        help="Source-frame cadence represented by each consecutive training sample (RacketVision benchmark defaults to 25 FPS).",
    )
    args = parser.parse_args()
    if not math.isfinite(args.training_fps) or args.training_fps <= 0:
        raise ValueError("--training-fps must be finite and greater than zero.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir).resolve()
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="linfeng302/RacketVision",
            repo_type="dataset",
            local_dir=str(data_dir),
            allow_patterns=["tennis/**"],
        )
    root = locate_tennis_root(data_dir)

    split_segments = {}
    for split in ("train", "val"):
        annotations = json.loads((root / "info" / f"{split}.json").read_text(encoding="utf-8"))
        segments = []
        for match, rally in annotations:
            segments.extend(load_rally_segments(root, match, rally))
        split_segments[split] = segments
        print(f"{split}: {len(segments):,} continuous annotated rally segments")

    train_data = WindowDataset(
        split_segments["train"], args.history, args.future, args.stride, args.max_windows
    )
    val_data = WindowDataset(
        split_segments["val"], args.history, args.future, max(1, args.stride), max(1, args.max_windows // 5)
    )
    if not len(train_data) or not len(val_data):
        raise RuntimeError("No trajectory windows were built. Check the dataset paths, dimensions, and annotations.")
    print(f"train windows: {len(train_data):,} · validation windows: {len(val_data):,}")

    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=torch.cuda.is_available(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: CPU training is possible but will be slow. NVIDIA GPU is recommended.")
    model = BallLSTM(args.history, args.future, args.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    best_ade = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for history, future in train_loader:
            history = history.to(device, non_blocking=True)
            future = future.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(history)
            loss = nn.functional.smooth_l1_loss(prediction, future)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        metrics = evaluate(model, val_loader, device)
        scheduler.step(metrics["ade_px_on_1920x1080"])
        print(
            f"epoch {epoch:03d}/{args.epochs} "
            f"train_loss={np.mean(losses):.6f} "
            f"val_ade={metrics['ade_px_on_1920x1080']:.2f}px "
            f"val_fde={metrics['fde_px_on_1920x1080']:.2f}px "
            f"cv_ade={metrics['constant_velocity_ade_px_on_1920x1080']:.2f}px "
            f"improvement={metrics['ade_improvement_vs_constant_velocity_pct']}%"
        )
        if metrics["ade_px_on_1920x1080"] < best_ade:
            best_ade = metrics["ade_px_on_1920x1080"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "metadata": {
                        "dataset": "linfeng302/RacketVision",
                        "history_length": args.history,
                        "future_length": args.future,
                        "training_fps": args.training_fps,
                        "hidden_size": args.hidden_size,
                        "num_layers": 2,
                        "dropout": 0.1,
                        "validation": metrics,
                    },
                },
                output,
            )
            print(f"saved {output}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping.")
                break

    print(f"Best validation ADE: {best_ade:.2f} px on 1920x1080 reference scale.")
    print("The official RacketVision test split remains untouched; run separate held-out evaluation before claiming generalization.")


if __name__ == "__main__":
    main()
