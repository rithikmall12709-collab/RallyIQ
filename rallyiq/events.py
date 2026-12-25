"""Candidate shot-event extraction and tactical feature engineering.

These are estimates from sparse detections. They should be treated as reviewable
candidates, not ground-truth shot annotations.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .court import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M, CourtMapper
from .decision_model import baseline_decision_score


def _nearest_player(ball, players):
    best = None
    for player_id, player in players.items():
        cx, cy = player["center"]
        _, y1, _, y2 = player["bbox"]
        height = max(1.0, y2 - y1)
        ratio = math.dist(ball, (cx, cy)) / height
        if best is None or ratio < best[0]:
            best = (ratio, player_id, player)
    return best


def _target_ball(frames, index, sample_fps: float | None = None):
    """Find a later ball observation in a real 0.30–1.10 second time window."""
    del sample_fps  # Retained for backwards compatibility with older callers.
    if index < 0 or index >= len(frames):
        return None, None
    start_time = float(frames[index]["timestamp_s"]) + 0.30
    end_time = float(frames[index]["timestamp_s"]) + 1.10
    observations = []
    for j in range(index + 1, len(frames)):
        timestamp = float(frames[j]["timestamp_s"])
        if timestamp < start_time - 1e-6:
            continue
        if timestamp > end_time + 1e-6:
            break
        ball = frames[j]["ball"]
        if ball is not None:
            observations.append((j, timestamp, ball))
    if len(observations) < 2:
        return None, None
    # Use the median of the latter observations to reduce one-frame detector jitter.
    tail = observations[-min(3, len(observations)):]
    pixel = (
        float(np.median([item[2][0] for item in tail])),
        float(np.median([item[2][1] for item in tail])),
    )
    elapsed = max(0.05, tail[-1][1] - float(frames[index]["timestamp_s"]))
    return pixel, elapsed


def _score_components(target, hitter, opponent):
    if target is None:
        return float("nan"), float("nan"), float("nan")

    tx, ty = target
    # The open-space proxy is target-to-opponent distance. It is not a true
    # reachable-area model and does not account for player acceleration.
    if opponent is None:
        open_space = 50.0  # neutral prior when the opponent was not detected
    else:
        distance = math.dist(target, opponent)
        open_space = float(np.clip(distance / 11.9 * 100.0, 0, 100))

    if hitter is None:
        depth = 50.0
    elif hitter[1] <= NET_Y_M:
        depth = float(np.clip((ty - NET_Y_M) / NET_Y_M * 100.0, 0, 100))
    else:
        depth = float(np.clip((NET_Y_M - ty) / NET_Y_M * 100.0, 0, 100))

    edge_margin = min(tx, COURT_WIDTH_M - tx, ty, COURT_LENGTH_M - ty)
    margin = float(np.clip(edge_margin / 1.2 * 100.0, 0, 100))
    return open_space, depth, margin


def extract_shot_events(frames: list[dict], court: CourtMapper, sample_fps: float, match_id: str):
    if not frames:
        return pd.DataFrame()

    candidates = []
    frame_diagonal = max(
        1.0,
        math.hypot(frames[0].get("width", 1280), frames[0].get("height", 720)),
    )
    for index, frame in enumerate(frames):
        ball = frame["ball"]
        if ball is None or not frame["players"]:
            continue
        nearest = _nearest_player(ball, frame["players"])
        if nearest is None:
            continue
        ratio, player_id, player = nearest
        # A permissive proximity gate finds candidate contacts but will include
        # occasional false positives in crowded/low-angle footage.
        if ratio <= 0.95:
            candidates.append(
                {
                    "index": index,
                    "timestamp_s": frame["timestamp_s"],
                    "hitter_id": player_id,
                    "ratio": float(ratio),
                    "player": player,
                    "ball": ball,
                    "players": frame["players"],
                }
            )

    # Merge adjacent candidate frames into one likely contact; retain the frame
    # with the ball closest to the detected hitter's body center.
    merged = []
    cluster_start_time = None
    for candidate in candidates:
        same_hitter = bool(merged) and candidate["hitter_id"] == merged[-1]["hitter_id"]
        within_contact_window = (
            bool(merged)
            and cluster_start_time is not None
            and candidate["timestamp_s"] - cluster_start_time <= 0.75
        )
        if not merged or not same_hitter or not within_contact_window:
            merged.append(candidate)
            cluster_start_time = float(candidate["timestamp_s"])
        elif candidate["ratio"] < merged[-1]["ratio"]:
            # Keep the earliest cluster timestamp as the window anchor, even
            # when a later, closer detection becomes the representative frame.
            merged[-1] = candidate

    rows = []
    previous_time = None
    point_number = 0
    for shot_number, candidate in enumerate(merged, start=1):
        timestamp = candidate["timestamp_s"]
        is_point_start = previous_time is None or (timestamp - previous_time > 3.0)
        if is_point_start:
            point_number += 1
        previous_time = timestamp

        hitter_pixel = candidate["player"]["foot"]
        hitter_court = court.to_court(hitter_pixel)
        target_pixel, flight_window_s = _target_ball(frames, candidate["index"], sample_fps)
        target_court = court.to_court(target_pixel) if target_pixel is not None else None

        opponent_positions = []
        if hitter_court is not None:
            hitter_on_near_side = hitter_court[1] <= NET_Y_M
            for other_id, other in candidate["players"].items():
                if other_id == candidate["hitter_id"]:
                    continue
                other_court = court.to_court(other["foot"])
                if other_court is None:
                    continue
                on_opposite_side = (other_court[1] > NET_Y_M) if hitter_on_near_side else (other_court[1] <= NET_Y_M)
                if on_opposite_side:
                    opponent_positions.append(other_court)
        if opponent_positions and target_court is not None:
            opponent_court = min(opponent_positions, key=lambda p: math.dist(p, target_court))
        elif opponent_positions:
            opponent_court = opponent_positions[0]
        else:
            opponent_court = None

        # The later ball coordinate is projected through a floor-plane homography
        # only as a diagnostic. It is airborne and is NOT a verified bounce or
        # landing point, so it must not feed depth, margin, open-space, or quality scores.
        open_space = float("nan")
        depth = float("nan")
        margin = float("nan")
        baseline_score = float("nan")

        if is_point_start:
            shot_type = "serve candidate"
        elif hitter_court is not None and abs(hitter_court[1] - NET_Y_M) < 2.5:
            shot_type = "volley candidate"
        else:
            shot_type = "groundstroke candidate"

        # Confidence is deliberately conservative: it reflects proximity and
        # existence of a later ball trajectory, not calibrated model confidence.
        proximity_confidence = float(np.clip(1.0 - candidate["ratio"] / 1.4, 0, 1))
        target_confidence = 0.25 if target_court is None else 0.65
        confidence = 0.65 * proximity_confidence + 0.35 * target_confidence

        rows.append(
            {
                "event_id": f"{match_id}-S{shot_number:04d}",
                "match_id": match_id,
                "point_id": f"P{point_number:03d}",
                "timestamp_s": round(float(timestamp), 3),
                "hitter_id": int(candidate["hitter_id"]),
                "shot_type": shot_type,
                "contact_x": round(float(candidate["ball"][0]), 2),
                "contact_y": round(float(candidate["ball"][1]), 2),
                "hitter_x": round(hitter_court[0], 3) if hitter_court else np.nan,
                "hitter_y": round(hitter_court[1], 3) if hitter_court else np.nan,
                "projected_court_x": round(target_court[0], 3) if target_court else np.nan,
                "projected_court_y": round(target_court[1], 3) if target_court else np.nan,
                "opponent_x": round(opponent_court[0], 3) if opponent_court else np.nan,
                "opponent_y": round(opponent_court[1], 3) if opponent_court else np.nan,
                "open_space_score": round(open_space, 2),
                "depth_score": round(depth, 2),
                "margin_score": round(margin, 2),
                "contact_distance_ratio": round(candidate["ratio"], 4),
                "court_plane_projected_speed_mps": np.nan,
                "baseline_score": round(baseline_score, 2) if np.isfinite(baseline_score) else np.nan,
                "score_eligible": False,
                "candidate_confidence": round(confidence, 3),
                "court_projection_available": target_court is not None,
                "projection_is_landing_point": False,
            }
        )

    event_columns = [
        "event_id", "match_id", "point_id", "timestamp_s", "hitter_id", "shot_type",
        "contact_x", "contact_y", "hitter_x", "hitter_y", "projected_court_x", "projected_court_y",
        "opponent_x", "opponent_y", "open_space_score", "depth_score", "margin_score",
        "contact_distance_ratio", "court_plane_projected_speed_mps", "baseline_score", "score_eligible",
        "candidate_confidence", "court_projection_available", "projection_is_landing_point",
    ]
    return pd.DataFrame(rows, columns=event_columns)


def build_track_table(frames: list[dict], court: CourtMapper):
    rows = []
    for frame_index, frame in enumerate(frames):
        # Airborne ball positions remain in image space. A floor homography
        # cannot turn them into true court coordinates or a landing position.
        # Keep one ball row for every sampled frame, including misses. This is
        # essential for recall evaluation: absence of a row must not be
        # mistaken for a frame that was never sampled.
        rows.append(
            {
                "frame_index": frame_index,
                "source_frame_index": frame.get("source_frame_index", frame_index),
                "timestamp_s": frame["timestamp_s"],
                "object_type": "ball",
                "track_id": "ball",
                "pixel_x": frame["ball"][0] if frame["ball"] is not None else np.nan,
                "pixel_y": frame["ball"][1] if frame["ball"] is not None else np.nan,
                "court_x": np.nan,
                "court_y": np.nan,
            }
        )
        for player_id, player in frame["players"].items():
            court_point = court.to_court(player["foot"])
            rows.append(
                {
                    "frame_index": frame_index,
                    "source_frame_index": frame.get("source_frame_index", frame_index),
                    "timestamp_s": frame["timestamp_s"],
                    "object_type": "player",
                    "track_id": f"player_{player_id}",
                    "pixel_x": player["foot"][0],
                    "pixel_y": player["foot"][1],
                    "court_x": court_point[0] if court_point else np.nan,
                    "court_y": court_point[1] if court_point else np.nan,
                }
            )
    return pd.DataFrame(rows)
