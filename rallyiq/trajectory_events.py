"""Reviewable trajectory-change candidates from timestamped ball observations."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def extract_trajectory_change_candidates(
    kinematics: list[dict],
    sampled_frames: list[dict],
    width: int,
    height: int,
    angle_threshold_deg: float = 55.0,
    minimum_speed_px_s: float | None = None,
    max_observation_gap_s: float = 0.18,
):
    """Flag abrupt changes between incoming and outgoing image-space velocity.

    This is an event proposal generator only. Direction changes can arise from
    racket contacts, bounces, occlusion, tracking switches, and detector jitter.
    It does not distinguish those causes or assert a confirmed contact.
    """
    columns = [
        "trajectory_event_id",
        "timestamp_s",
        "source_frame_index",
        "pixel_x",
        "pixel_y",
        "incoming_speed_px_s",
        "outgoing_speed_px_s",
        "direction_change_deg",
        "nearest_player_id",
        "player_proximity_ratio",
        "vertical_velocity_reversal",
        "possible_bounce_candidate",
        "suggested_cause",
        "event_label",
        "evidence_score",
        "score_is_calibrated_probability",
    ]
    if not math.isfinite(max_observation_gap_s) or max_observation_gap_s <= 0:
        raise ValueError("Maximum observation gap must be finite and positive.")
    observed_rows = [
        row for row in kinematics
        if row.get("observed") and not row.get("interpolated")
    ]
    if len(observed_rows) < 5:
        return pd.DataFrame(columns=columns)

    diagonal = max(1.0, math.hypot(width, height))
    min_speed = minimum_speed_px_s if minimum_speed_px_s is not None else diagonal * 0.06
    rows = []
    used_times = []

    for index in range(2, len(observed_rows) - 2):
        window = observed_rows[index - 2:index + 3]
        window_times = np.asarray([float(item["timestamp_s"]) for item in window], dtype=float)
        if (
            not np.isfinite(window_times).all()
            or np.any(np.diff(window_times) <= 0)
            or np.any(np.diff(window_times) > max_observation_gap_s)
        ):
            continue
        center = window[2]

        incoming_vectors = [
            (float(item["image_velocity_x_px_s"]), float(item["image_velocity_y_px_s"]))
            for item in window[:2]
            if item.get("image_velocity_x_px_s") is not None and item.get("image_velocity_y_px_s") is not None
        ]
        outgoing_vectors = [
            (float(item["image_velocity_x_px_s"]), float(item["image_velocity_y_px_s"]))
            for item in window[3:]
            if item.get("image_velocity_x_px_s") is not None and item.get("image_velocity_y_px_s") is not None
        ]
        if len(incoming_vectors) < 2 or len(outgoing_vectors) < 2:
            continue

        incoming = np.mean(np.asarray(incoming_vectors, dtype=float), axis=0)
        outgoing = np.mean(np.asarray(outgoing_vectors, dtype=float), axis=0)
        incoming_speed = float(np.linalg.norm(incoming))
        outgoing_speed = float(np.linalg.norm(outgoing))
        if min(incoming_speed, outgoing_speed) < min_speed:
            continue

        cosine = float(np.dot(incoming, outgoing) / (incoming_speed * outgoing_speed))
        angle = math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
        if angle < angle_threshold_deg:
            continue

        timestamp = float(center["timestamp_s"])
        if used_times and timestamp - used_times[-1] < 0.12:
            continue

        nearest_player_id = None
        proximity_ratio = None
        nearest_dt = float("inf")
        nearest_frame = None
        for frame in sampled_frames:
            delta = abs(float(frame.get("timestamp_s", 0.0)) - timestamp)
            if delta < nearest_dt:
                nearest_dt = delta
                nearest_frame = frame
        if nearest_frame is not None and nearest_dt <= 0.35:
            ball = (float(center["pixel_x"]), float(center["pixel_y"]))
            best = None
            for player_id, player in nearest_frame.get("players", {}).items():
                px, py = player["center"]
                _, y1, _, y2 = player["bbox"]
                body_height = max(1.0, y2 - y1)
                ratio = math.dist(ball, (px, py)) / body_height
                if best is None or ratio < best[0]:
                    best = (ratio, player_id)
            if best is not None:
                proximity_ratio = round(float(best[0]), 4)
                if best[0] <= 1.8:
                    nearest_player_id = int(best[1])

        vertical_reversal = bool(
            incoming[1] * outgoing[1] < 0
            and abs(incoming[1]) > min_speed * 0.15
            and abs(outgoing[1]) > min_speed * 0.15
        )
        possible_bounce = bool(vertical_reversal and nearest_player_id is None)
        if nearest_player_id is not None:
            label = "near-player trajectory change"
            suggested_cause = "possible racket contact; review required"
        elif possible_bounce:
            label = "unattributed vertical reversal"
            suggested_cause = "possible bounce or other vertical path change; review required"
        else:
            label = "unattributed trajectory change"
            suggested_cause = "unknown cause; review required"
        evidence = float(np.clip((angle - angle_threshold_deg) / 90.0 + 0.45, 0.0, 0.95))
        rows.append(
            {
                "trajectory_event_id": f"TC{len(rows) + 1:04d}",
                "timestamp_s": round(timestamp, 4),
                "source_frame_index": int(center["frame_index"]),
                "pixel_x": round(float(center["pixel_x"]), 2),
                "pixel_y": round(float(center["pixel_y"]), 2),
                "incoming_speed_px_s": round(incoming_speed, 2),
                "outgoing_speed_px_s": round(outgoing_speed, 2),
                "direction_change_deg": round(angle, 2),
                "nearest_player_id": nearest_player_id,
                "player_proximity_ratio": proximity_ratio,
                "vertical_velocity_reversal": vertical_reversal,
                "possible_bounce_candidate": possible_bounce,
                "suggested_cause": suggested_cause,
                "event_label": label,
                "evidence_score": round(evidence, 3),
                "score_is_calibrated_probability": False,
            }
        )
        used_times.append(timestamp)

    return pd.DataFrame(rows, columns=columns)
