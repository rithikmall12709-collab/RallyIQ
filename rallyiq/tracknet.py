"""Optional TrackNetV3 inference adapter for the official RacketVision checkpoint.

The checkpoint and data are not bundled. See TRAINING.md for source, license,
download, fine-tuning, and evaluation instructions.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np


def previous_frame_window(history, current_frame, sequence: int = 4):
    """Match RacketVision TrackNetV3 inference: prior frames predict current frame.

    At the beginning of a clip, repeat the first decoded frame to fill history,
    matching the upstream frame-index convention.
    """
    frames = list(history)
    if not frames:
        frames = [current_frame]
    first = frames[0]
    while len(frames) < sequence:
        frames.insert(0, first)
    return frames[-sequence:]

class TrackNetBallDetector:
    """Load an official TrackNetV3 checkpoint and predict one ball center."""

    def __init__(self, checkpoint: str | Path, device: str | None = None, threshold: float = 0.5):
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for TrackNetV3. Install the optional training/inference dependencies.") from exc

        self.torch = torch
        device_name = "cuda:0" if device == "0" else device
        self.device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.threshold = float(threshold)
        self.width, self.height, self.sequence = 512, 288, 4

        class ConvBlock(nn.Module):
            def __init__(self, in_channels, out_channels):
                super().__init__()
                self.conv = nn.Conv2d(in_channels, out_channels, 3, padding="same", bias=False)
                self.bn = nn.BatchNorm2d(out_channels)
                self.relu = nn.ReLU()

            def forward(self, x):
                return self.relu(self.bn(self.conv(x)))

        class DoubleConv(nn.Module):
            def __init__(self, in_channels, out_channels):
                super().__init__()
                self.conv_1 = ConvBlock(in_channels, out_channels)
                self.conv_2 = ConvBlock(out_channels, out_channels)

            def forward(self, x):
                return self.conv_2(self.conv_1(x))

        class TripleConv(nn.Module):
            def __init__(self, in_channels, out_channels):
                super().__init__()
                self.conv_1 = ConvBlock(in_channels, out_channels)
                self.conv_2 = ConvBlock(out_channels, out_channels)
                self.conv_3 = ConvBlock(out_channels, out_channels)

            def forward(self, x):
                return self.conv_3(self.conv_2(self.conv_1(x)))

        class TrackNet(nn.Module):
            def __init__(self):
                super().__init__()
                d = 64
                self.down_block_1 = DoubleConv(15, d)
                self.down_block_2 = DoubleConv(d, d * 2)
                self.down_block_3 = TripleConv(d * 2, d * 4)
                self.bottleneck = TripleConv(d * 4, d * 8)
                self.up_block_1 = TripleConv(d * 12, d * 4)
                self.up_block_2 = DoubleConv(d * 6, d * 2)
                self.up_block_3 = DoubleConv(d * 3, d)
                self.predictor = nn.Conv2d(d, 4, 1)

            def forward(self, x):
                x1 = self.down_block_1(x)
                x2 = self.down_block_2(F.max_pool2d(x1, 2))
                x3 = self.down_block_3(F.max_pool2d(x2, 2))
                x = self.bottleneck(F.max_pool2d(x3, 2))
                x = self.up_block_1(torch.cat([F.interpolate(x, scale_factor=2), x3], dim=1))
                x = self.up_block_2(torch.cat([F.interpolate(x, scale_factor=2), x2], dim=1))
                x = self.up_block_3(torch.cat([F.interpolate(x, scale_factor=2), x1], dim=1))
                return torch.sigmoid(self.predictor(x))[:, -1:, :, :]

        self.model = TrackNet()
        try:
            from mmengine.logging.history_buffer import HistoryBuffer
            import numpy as np
            from numpy.core.multiarray import _reconstruct, scalar
        except ImportError as exc:
            raise RuntimeError("The official RacketVision checkpoint needs MMEngine metadata support. Install mmengine>=0.10.7 to load it safely.") from exc
        # RacketVision stores a small amount of NumPy metadata alongside its
        # tensors. Allowlist only these known data containers/functions while
        # retaining PyTorch weights_only=True.
        safe_types = [
            HistoryBuffer,
            np.ndarray,
            np.dtype,
            _reconstruct,
            scalar,
            getattr,
            # NumPy 2 moved these functions to numpy._core, while this
            # checkpoint was serialized with the legacy numpy.core names.
            (_reconstruct, "numpy.core.multiarray._reconstruct"),
            (scalar, "numpy.core.multiarray.scalar"),
        ]
        for dtype_name in ("Float64DType", "Float32DType", "Int64DType", "Int32DType", "UInt8DType"):
            dtype_type = getattr(getattr(np, "dtypes", object()), dtype_name, None)
            if dtype_type is not None:
                safe_types.append(dtype_type)
        try:
            with torch.serialization.safe_globals(safe_types):
                checkpoint_data = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise RuntimeError("This PyTorch version does not support safe weights-only checkpoint loading. Upgrade PyTorch before using TrackNetV3.") from exc
        if isinstance(checkpoint_data, dict) and "state_dict" in checkpoint_data:
            checkpoint_data = checkpoint_data["state_dict"]
        if not isinstance(checkpoint_data, dict):
            raise ValueError("TrackNet checkpoint does not contain a state dictionary.")
        state = {key.removeprefix("module."): value for key, value in checkpoint_data.items() if hasattr(value, "shape")}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def predict(self, frame_window: list[np.ndarray], median_bgr: np.ndarray):
        if len(frame_window) < self.sequence:
            return None
        torch = self.torch
        seq = [
            cv2.resize(frame, (self.width, self.height)).astype(np.float32) / 255.0
            for frame in frame_window[-self.sequence:]
        ]
        median = cv2.resize(median_bgr, (self.width, self.height)).astype(np.float32) / 255.0
        channels = [np.moveaxis(median, -1, 0)] + [np.moveaxis(frame, -1, 0) for frame in seq]
        tensor = torch.from_numpy(np.concatenate(channels, axis=0)[None]).float().to(self.device)
        with torch.inference_mode():
            heatmap = self.model(tensor)[0, 0].detach().cpu().numpy()

        binary = (heatmap >= self.threshold).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            return None
        confidence = float(np.mean(heatmap[y:y + h, x:x + w]))
        frame_h, frame_w = frame_window[-1].shape[:2]
        cx = (x + w / 2) * frame_w / self.width
        cy = (y + h / 2) * frame_h / self.height
        return (float(cx), float(cy), confidence, float(w * frame_w / self.width), float(h * frame_h / self.height))


def compute_median_background(video_path: str | Path, max_samples: int = 32) -> np.ndarray:
    """Compute a deterministic median background from evenly-spaced video frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for background estimation: {video_path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if count <= 0:
        cap.release()
        raise RuntimeError("Video contains no readable frames.")
    indices = np.linspace(0, count - 1, min(max_samples, count), dtype=int)
    samples = []
    try:
        for index in np.unique(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if ok:
                samples.append(cv2.resize(frame, (512, 288)))
    finally:
        cap.release()
    if not samples:
        raise RuntimeError("Could not sample frames for the TrackNet background image.")
    return np.median(np.stack(samples), axis=0).astype(np.uint8)
