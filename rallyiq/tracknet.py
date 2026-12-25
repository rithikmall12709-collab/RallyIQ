"""Optional TrackNetV3 inference adapter for the official RacketVision checkpoint.

The checkpoint and data are not bundled. See TRAINING.md for source, license,
download, fine-tuning, and evaluation instructions.
"""
from __future__ import annotations

from collections import deque
import os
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
        self.channels_last = True
        self.mixed_precision = self.device.type == "cuda"
        self.cpu_threads = None
        if self.device.type == "cpu":
            requested_threads = os.getenv("RALLYIQ_TRACKNET_CPU_THREADS")
            try:
                thread_count = int(requested_threads) if requested_threads else min(4, os.cpu_count() or 1)
            except ValueError as exc:
                raise ValueError("RALLYIQ_TRACKNET_CPU_THREADS must be a positive integer.") from exc
            if thread_count < 1:
                raise ValueError("RALLYIQ_TRACKNET_CPU_THREADS must be a positive integer.")
            torch.set_num_threads(thread_count)
            self.cpu_threads = thread_count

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
        if self.channels_last:
            self.model.to(self.device, memory_format=torch.channels_last)
        else:
            self.model.to(self.device)
        self.model.eval()
        if self.device.type == "cuda":
            # TrackNet receives fixed-size windows, so cuDNN can benchmark
            # convolution kernels once and reuse the selected algorithms.
            torch.backends.cudnn.benchmark = True

    def _predict_resized_batch(
        self,
        frame_windows: list[list[np.ndarray]],
        median_resized: np.ndarray,
        output_width: int,
        output_height: int,
    ):
        """Run a batch of four-frame windows already resized to model input size."""
        if not frame_windows:
            return []
        median_chw = np.moveaxis(
            median_resized.astype(np.float32) / 255.0, -1, 0
        )
        batch = []
        for frame_window in frame_windows:
            if len(frame_window) < self.sequence:
                batch.append(None)
                continue
            channels = [median_chw]
            channels.extend(
                np.moveaxis(frame.astype(np.float32) / 255.0, -1, 0)
                for frame in frame_window[-self.sequence:]
            )
            batch.append(np.concatenate(channels, axis=0))

        valid_indices = [index for index, item in enumerate(batch) if item is not None]
        if not valid_indices:
            return [None] * len(frame_windows)

        tensor_array = np.stack([batch[index] for index in valid_indices]).astype(np.float32)
        tensor = self.torch.from_numpy(tensor_array).to(self.device)
        if getattr(self, "channels_last", False):
            tensor = tensor.contiguous(memory_format=self.torch.channels_last)
        with self.torch.inference_mode():
            if getattr(self, "mixed_precision", False) and self.device.type == "cuda":
                with self.torch.autocast(device_type="cuda", dtype=self.torch.float16):
                    heatmap_tensor = self.model(tensor)[:, 0]
            else:
                heatmap_tensor = self.model(tensor)[:, 0]
            heatmaps = heatmap_tensor.float().detach().cpu().numpy()

        output = [None] * len(frame_windows)
        scale_x = output_width / float(self.width)
        scale_y = output_height / float(self.height)
        for batch_index, heatmap in zip(valid_indices, heatmaps):
            binary = (heatmap >= self.threshold).astype(np.uint8)
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            confidence = float(np.mean(heatmap[y:y + h, x:x + w]))
            output[batch_index] = (
                float((x + w / 2) * scale_x),
                float((y + h / 2) * scale_y),
                confidence,
                float(w * scale_x),
                float(h * scale_y),
            )
        return output

    def predict_batch(
        self,
        frame_windows: list[list[np.ndarray]],
        median_bgr: np.ndarray,
    ):
        """Resize and infer several source-frame windows in one model forward pass."""
        if not frame_windows:
            return []
        first_frame = frame_windows[0][-1]
        output_height, output_width = first_frame.shape[:2]
        median_resized = cv2.resize(median_bgr, (self.width, self.height))
        resized_windows = [
            [
                cv2.resize(frame, (self.width, self.height))
                for frame in window[-self.sequence:]
            ]
            for window in frame_windows
        ]
        return self._predict_resized_batch(
            resized_windows,
            median_resized,
            output_width,
            output_height,
        )

    def predict(self, frame_window: list[np.ndarray], median_bgr: np.ndarray):
        """Backward-compatible single-window prediction."""
        if len(frame_window) < self.sequence:
            return None
        return self.predict_batch([frame_window], median_bgr)[0]

    def predict_video(
        self,
        video_path: str | Path,
        median_bgr: np.ndarray,
        batch_size: int = 4,
        progress_callback=None,
        target_frame_indices=None,
        target_sample_fps: float | None = None,
        source_fps: float | None = None,
    ) -> list[tuple[float, float, float, float, float] | None]:
        """Infer selected source frames in batches without changing frame indices.

        Selection can use precomputed frame indices or an elapsed-time cadence.
        The latter is used when the video container does not report a usable
        frame count. All frames are decoded to preserve four consecutive
        source-frame inputs, but model predictions are made only at selected
        output timestamps.
        """
        if batch_size < 1:
            raise ValueError("TrackNet batch size must be positive.")
        if target_frame_indices is not None and target_sample_fps is not None:
            raise ValueError("Choose frame-index selection or timestamp selection, not both.")
        if target_sample_fps is not None:
            if source_fps is None or not np.isfinite(source_fps) or source_fps <= 0:
                raise ValueError("A finite positive source_fps is required for timestamp selection.")
            if not np.isfinite(target_sample_fps) or target_sample_fps <= 0:
                raise ValueError("target_sample_fps must be finite and positive.")
            effective_sample_fps = min(float(target_sample_fps), float(source_fps))
        else:
            effective_sample_fps = None

        target_indices = (
            None if target_frame_indices is None
            else {int(index) for index in target_frame_indices if int(index) >= 0}
        )
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for TrackNet inference: {video_path}")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("Video dimensions are invalid for TrackNet inference.")

        median_resized = cv2.resize(median_bgr, (self.width, self.height))
        history: deque[np.ndarray] = deque(maxlen=self.sequence)
        pending: list[list[np.ndarray]] = []
        pending_indices: list[int] = []
        predictions: list[tuple[float, float, float, float, float] | None] = []
        processed_indices: list[int] = []
        processed_frames = 0
        decoded_frames = 0
        next_sample_time = 0.0

        def flush_pending():
            nonlocal processed_frames
            if not pending:
                return
            batch_predictions = self._predict_resized_batch(
                pending, median_resized, width, height
            )
            for target_index, prediction in zip(pending_indices, batch_predictions):
                predictions[target_index] = prediction
            processed_indices.extend(pending_indices)
            processed_frames += len(pending)
            pending.clear()
            pending_indices.clear()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                source_index = decoded_frames
                small = cv2.resize(frame, (self.width, self.height))
                predictions.append(None)

                if target_indices is not None:
                    selected = source_index in target_indices
                elif effective_sample_fps is not None:
                    timestamp = source_index / float(source_fps)
                    selected = timestamp + 1e-6 >= next_sample_time
                    if selected:
                        next_sample_time += 1.0 / effective_sample_fps
                else:
                    selected = True

                if selected:
                    pending.append(previous_frame_window(history, small, self.sequence))
                    pending_indices.append(source_index)
                history.append(small)
                decoded_frames += 1

                if len(pending) >= batch_size:
                    flush_pending()
                    if progress_callback is not None and total_frames > 0:
                        progress_callback(
                            min(0.5, 0.5 * decoded_frames / total_frames),
                            processed_frames,
                        )

            flush_pending()
            if progress_callback is not None:
                fraction = (
                    min(0.5, 0.5 * decoded_frames / total_frames)
                    if total_frames > 0 else 0.5
                )
                progress_callback(fraction, processed_frames)
        finally:
            cap.release()

        self.last_inference_frame_indices = processed_indices
        self.last_decoded_frame_count = decoded_frames
        return predictions


def _stream_sample_background(cap, max_samples: int) -> list[np.ndarray]:
    """Reservoir-sample decoded frames deterministically when seeking is unavailable."""
    rng = np.random.default_rng(42)
    samples: list[np.ndarray] = []
    seen = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        resized = cv2.resize(frame, (512, 288))
        if seen < max_samples:
            samples.append(resized)
        else:
            replacement_index = int(rng.integers(0, seen + 1))
            if replacement_index < max_samples:
                samples[replacement_index] = resized
        seen += 1
    return samples


def compute_median_background(video_path: str | Path, max_samples: int = 32) -> np.ndarray:
    """Compute a deterministic median background from sampled video frames.

    Uses evenly spaced seeking when the container reports a valid frame count.
    If frame count is unavailable or seeking fails, falls back to deterministic
    reservoir sampling over the decoded stream.
    """
    if max_samples < 1:
        raise ValueError("Background sample count must be positive.")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for background estimation: {video_path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    samples: list[np.ndarray] = []
    try:
        if count > 0:
            indices = np.linspace(0, count - 1, min(max_samples, count), dtype=int)
            for index in np.unique(indices):
                positioned = cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                if not positioned:
                    samples = []
                    break
                ok, frame = cap.read()
                if ok:
                    samples.append(cv2.resize(frame, (512, 288)))
            expected_samples = min(max_samples, count)
            if len(samples) < expected_samples:
                # Reopen rather than trusting a partially successful seek
                # position; some containers cannot rewind after random access.
                cap.release()
                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    raise RuntimeError("Could not reopen video for streaming background estimation.")
                samples = _stream_sample_background(cap, max_samples)
        else:
            samples = _stream_sample_background(cap, max_samples)
    finally:
        cap.release()
    if not samples:
        raise RuntimeError("Could not sample frames for the TrackNet background image.")
    return np.median(np.stack(samples), axis=0).astype(np.uint8)
