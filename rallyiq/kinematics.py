"""Uncertainty-aware ball kinematics from sampled image-space observations."""
from __future__ import annotations

import math
from typing import Iterable


def ball_kinematics(frames: Iterable[dict]) -> list[dict]:
    """Estimate apparent image-plane velocity; never label it as physical mph.

    A court homography maps the *floor*, not an airborne ball. Therefore a
    single uncalibrated broadcast camera cannot produce defensible 3-D speed
    from pixel positions alone.
    """
    observations = []
    for index, frame in enumerate(frames):
        point = frame.get("ball")
        observations.append(
            {
                "frame_index": index,
                "timestamp_s": float(frame.get("timestamp_s", 0.0)),
                "pixel_x": None if point is None else float(point[0]),
                "pixel_y": None if point is None else float(point[1]),
            }
        )

    visible = [i for i, row in enumerate(observations) if row["pixel_x"] is not None]
    result = []
    for order, index in enumerate(visible):
        prev_index = visible[order - 1] if order > 0 else None
        next_index = visible[order + 1] if order + 1 < len(visible) else None
        if prev_index is not None and next_index is not None:
            first, second = observations[prev_index], observations[next_index]
        elif next_index is not None:
            first, second = observations[index], observations[next_index]
        elif prev_index is not None:
            first, second = observations[prev_index], observations[index]
        else:
            first = second = observations[index]

        dt = second["timestamp_s"] - first["timestamp_s"]
        speed = None
        direction = None
        if 0 < dt <= 0.5:
            dx = second["pixel_x"] - first["pixel_x"]
            dy = second["pixel_y"] - first["pixel_y"]
            speed = math.hypot(dx, dy) / dt
            direction = math.degrees(math.atan2(-dy, dx))
        row = observations[index].copy()
        row["image_speed_px_s"] = speed
        row["image_direction_deg"] = direction
        row["physical_speed_mph"] = None
        row["spin_rpm"] = None
        result.append(row)
    return result


def spin_readiness(source_fps: float, ball_diameter_px: float | None, visible_samples: int) -> dict:
    """Return an acquisition-quality gate, not a fabricated spin estimate."""
    reasons = []
    if source_fps < 100:
        reasons.append("Spin texture analysis needs high-speed footage (target: at least 100 FPS).")
    if ball_diameter_px is None or ball_diameter_px < 12:
        reasons.append("The ball occupies too few pixels to resolve surface-seam motion.")
    if visible_samples < 12:
        reasons.append("There are too few consecutive, high-confidence ball observations.")
    return {
        "estimate_available": False,
        "rpm": None,
        "status": "insufficient_capture_quality" if reasons else "spin_model_not_enabled",
        "reasons": reasons or ["A validated surface-texture spin model is not enabled in this build."],
    }
