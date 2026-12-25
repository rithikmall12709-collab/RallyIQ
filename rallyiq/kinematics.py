"""Full-frame-rate ball path and image-space kinematics.

A court homography maps the floor only. Ball coordinates are therefore kept in
image space for flight analysis; this module never reports image velocity as
physical mph or spin RPM.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def _interpolate_short_gaps(x: np.ndarray, y: np.ndarray, observed: np.ndarray, max_gap_frames: int):
    """Linearly interpolate only short internal gaps; preserve long misses."""
    x_out = x.copy()
    y_out = y.copy()
    interpolated = np.zeros(len(x), dtype=bool)
    indices = np.flatnonzero(observed)
    for first, second in zip(indices, indices[1:]):
        gap = second - first - 1
        if 0 < gap <= max_gap_frames:
            for index in range(first + 1, second):
                fraction = (index - first) / (second - first)
                x_out[index] = x[first] + fraction * (x[second] - x[first])
                y_out[index] = y[first] + fraction * (y[second] - y[first])
                interpolated[index] = True
    return x_out, y_out, interpolated


def _contiguous_segments(valid: np.ndarray):
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        return []
    splits = np.where(np.diff(indices) > 1)[0] + 1
    return [part for part in np.split(indices, splits) if len(part)]


def _smooth(values: np.ndarray) -> np.ndarray:
    """Light five-frame symmetric smoothing without shifting timestamps."""
    if len(values) < 5:
        return values.copy()
    kernel = np.asarray([1.0, 2.0, 3.0, 2.0, 1.0], dtype=float)
    kernel /= kernel.sum()
    padded = np.pad(values, (2, 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def ball_kinematics(frames: Iterable[dict], max_gap_frames: int = 2) -> list[dict]:
    """Estimate smoothed image-plane velocity and acceleration at source rate.

    Short gaps of at most max_gap_frames are interpolated and explicitly
    tagged. Longer gaps split the trajectory and never receive invented values.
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

    times = np.asarray([row["timestamp_s"] for row in observations], dtype=float)
    x = np.asarray([row["pixel_x"] for row in observations], dtype=float)
    y = np.asarray([row["pixel_y"] for row in observations], dtype=float)
    observed = np.asarray([row["observed"] for row in observations], dtype=bool)
    observed &= np.isfinite(times)
    x_filled, y_filled, interpolated = _interpolate_short_gaps(x, y, observed, max_gap_frames)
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

    for contiguous in _contiguous_segments(valid):
        # A timestamp discontinuity is a real trajectory break even if no
        # explicit None row exists (for example a dropped/corrupt video segment).
        time_splits = np.where(np.diff(times[contiguous]) > 0.5)[0] + 1
        for segment in np.split(contiguous, time_splits):
            if len(segment) < 2:
                continue
            sx = _smooth(x_filled[segment])
            sy = _smooth(y_filled[segment])
            segment_times = times[segment]
            if np.any(np.diff(segment_times) <= 0):
                continue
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
