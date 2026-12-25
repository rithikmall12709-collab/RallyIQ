"""Timestamp-aware ball path and image-space kinematics from sampled detections.

A court homography maps the floor only. Ball coordinates are therefore kept in
image space for flight analysis; this module never reports image velocity as
physical mph or spin RPM. Sparse observations retain their actual timestamps.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def _interpolate_short_gaps(
    x: np.ndarray,
    y: np.ndarray,
    observed: np.ndarray,
    max_gap_frames: int,
    times: np.ndarray | None = None,
    max_gap_seconds: float | None = None,
):
    """Interpolate short internal misses only when their elapsed time is also short."""
    x_out = x.copy()
    y_out = y.copy()
    interpolated = np.zeros(len(x), dtype=bool)
    indices = np.flatnonzero(observed)
    for first, second in zip(indices, indices[1:]):
        gap = second - first - 1
        elapsed_ok = True
        if times is not None:
            gap_times = np.asarray(times[first:second + 1], dtype=float)
            elapsed_ok = bool(
                np.isfinite(gap_times).all()
                and np.all(np.diff(gap_times) > 0)
                and (
                    max_gap_seconds is None
                    or float(gap_times[-1] - gap_times[0]) <= max_gap_seconds
                )
            )
        if 0 < gap <= max_gap_frames and elapsed_ok:
            for index in range(first + 1, second):
                fraction = (index - first) / (second - first)
                x_out[index] = x[first] + fraction * (x[second] - x[first])
                y_out[index] = y[first] + fraction * (y[second] - y[first])
                interpolated[index] = True
    return x_out, y_out, interpolated


def _time_contiguous_segments(
    valid: np.ndarray,
    times: np.ndarray,
    max_gap_seconds: float,
):
    """Group valid samples by elapsed time rather than adjacent source indices."""
    valid = np.asarray(valid, dtype=bool) & np.isfinite(times)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return []
    elapsed = np.diff(times[indices])
    split_points = np.where((elapsed > max_gap_seconds) | (elapsed <= 0))[0] + 1
    return [part for part in np.split(indices, split_points) if len(part)]


def _smooth(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Apply short symmetric smoothing scaled to the actual sample cadence."""
    if len(values) < 3:
        return values.copy()
    intervals = np.diff(times)
    intervals = intervals[np.isfinite(intervals) & (intervals > 0)]
    if not len(intervals):
        return values.copy()
    median_interval = float(np.median(intervals))
    window_length = min(5, int(round(0.16 / median_interval)) + 1)
    if window_length % 2 == 0:
        window_length -= 1
    if window_length < 3 or len(values) < window_length:
        return values.copy()
    half_window = window_length // 2
    rising = np.arange(1, half_window + 2, dtype=float)
    kernel = np.concatenate([rising, rising[-2::-1]])
    kernel /= kernel.sum()
    # Linear extrapolation at each edge prevents edge replication from
    # flattening the derivative of an otherwise constant-velocity trajectory.
    left = values[0] - (values[1] - values[0]) * np.arange(half_window, 0, -1)
    right = values[-1] + (values[-1] - values[-2]) * np.arange(1, half_window + 1)
    padded = np.concatenate([left, values, right])
    return np.convolve(padded, kernel, mode="valid")


def ball_kinematics(
    frames: Iterable[dict],
    max_gap_frames: int = 2,
    max_gap_seconds: float = 0.18,
) -> list[dict]:
    """Estimate image-plane velocity at usable observations using real timestamps.

    Short gaps of at most max_gap_frames missing observation rows are
    interpolated and explicitly tagged. Larger index gaps can still contribute
    when original timestamps are close enough; gaps over max_gap_seconds split
    the path rather than bridging separate rallies.
    """
    observations = []
    for index, frame in enumerate(frames):
        point = frame.get("ball")
        if point is None:
            px = py = np.nan
        else:
            px, py = float(point[0]), float(point[1])
        observations.append(
            {
                "frame_index": int(frame.get("source_frame_index", index)),
                "timestamp_s": float(frame.get("timestamp_s", 0.0)),
                "pixel_x": px,
                "pixel_y": py,
                "observed": point is not None,
            }
        )

    if not observations:
        return []

    if max_gap_frames < 0:
        raise ValueError("Maximum interpolation gap cannot be negative.")
    if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
        raise ValueError("Maximum observation gap must be finite and positive.")

    times = np.asarray([row["timestamp_s"] for row in observations], dtype=float)
    x = np.asarray([row["pixel_x"] for row in observations], dtype=float)
    y = np.asarray([row["pixel_y"] for row in observations], dtype=float)
    observed = np.asarray([row["observed"] for row in observations], dtype=bool)
    observed &= np.isfinite(times) & np.isfinite(x) & np.isfinite(y)
    for index, row in enumerate(observations):
        row["observed"] = bool(observed[index])
    x_filled, y_filled, interpolated = _interpolate_short_gaps(
        x, y, observed, max_gap_frames, times=times, max_gap_seconds=max_gap_seconds
    )
    valid = observed | interpolated

    output = []
    for row in observations:
        output.append(
            {
                **row,
                "interpolated": False,
                "smoothed_x": None,
                "smoothed_y": None,
                "image_velocity_x_px_s": None,
                "image_velocity_y_px_s": None,
                "image_speed_px_s": None,
                "image_direction_deg": None,
                "image_acceleration_px_s2": None,
                "physical_speed_mph": None,
                "spin_rpm": None,
            }
        )

    for segment in _time_contiguous_segments(valid, times, max_gap_seconds):
        if len(segment) < 2:
            continue
        segment_times = times[segment]
        if np.any(np.diff(segment_times) <= 0):
            continue
        sx = _smooth(x_filled[segment], segment_times)
        sy = _smooth(y_filled[segment], segment_times)
        vx = np.gradient(sx, segment_times)
        vy = np.gradient(sy, segment_times)
        speed = np.hypot(vx, vy)
        direction = np.degrees(np.arctan2(-vy, vx))
        ax = np.gradient(vx, segment_times) if len(segment) >= 3 else np.full(len(segment), np.nan)
        ay = np.gradient(vy, segment_times) if len(segment) >= 3 else np.full(len(segment), np.nan)
        acceleration = np.hypot(ax, ay)

        for local_index, frame_index in enumerate(segment):
            row = output[int(frame_index)]
            row["interpolated"] = bool(interpolated[frame_index])
            row["smoothed_x"] = float(sx[local_index])
            row["smoothed_y"] = float(sy[local_index])
            row["image_velocity_x_px_s"] = float(vx[local_index])
            row["image_velocity_y_px_s"] = float(vy[local_index])
            row["image_speed_px_s"] = float(speed[local_index])
            row["image_direction_deg"] = float(direction[local_index])
            row["image_acceleration_px_s2"] = (
                float(acceleration[local_index]) if np.isfinite(acceleration[local_index]) else None
            )

    return output


def spin_readiness(source_fps: float, ball_diameter_px: float | None, visible_samples: int) -> dict:
    """Acquisition-quality gate; never returns a fabricated RPM value."""
    reasons = []
    if source_fps < 100:
        reasons.append("Spin texture analysis requires high-speed footage; a published controlled single-camera method used 100 FPS.")
    if ball_diameter_px is None or ball_diameter_px < 12:
        reasons.append("The ball occupies too few pixels to resolve surface-seam motion reliably.")
    if visible_samples < 12:
        reasons.append("There are too few consecutive, high-confidence ball observations.")
    return {
        "estimate_available": False,
        "rpm": None,
        "status": "insufficient_capture_quality" if reasons else "spin_model_not_enabled",
        "reasons": reasons or ["A validated surface-texture spin estimator is not enabled in this build."],
    }
