"""Optional human-pose estimation for tennis movement review.

Uses Ultralytics' COCO keypoint model. This is body-pose assistance, not racket
pose or validated stroke recognition. It is opt-in because inference costs time.
"""
from __future__ import annotations

import cv2
import numpy as np

from .court import COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M


KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

SKELETON = (
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16),
)


class YoloPoseEstimator:
    """Lazy-load a pretrained COCO person-pose model."""

    def __init__(self, weights: str = "yolo11n-pose.pt", device: str | None = None):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is required for player-pose analysis.") from exc
        self.model = YOLO(weights)
        self.device = device

    def detect(self, frame, confidence: float = 0.20, image_size: int = 640):
        results = self.model.predict(
            source=frame,
            classes=[0],
            conf=confidence,
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].boxes is None or results[0].keypoints is None:
            return []

        boxes = results[0].boxes.xyxy.cpu().numpy()
        keypoints = results[0].keypoints.xy.cpu().numpy()
        scores_tensor = results[0].keypoints.conf
        if scores_tensor is None:
            scores = keypoints[:, :, 0] * 0.0
        else:
            scores = scores_tensor.cpu().numpy()

        output = []
        for bbox, points, point_scores in zip(boxes, keypoints, scores):
            if len(points) != len(KEYPOINT_NAMES):
                continue
            output.append(
                {
                    "bbox": tuple(float(value) for value in bbox),
                    "keypoints": [
                        (float(point[0]), float(point[1]))
                        for point in points
                    ],
                    "scores": [float(value) for value in point_scores],
                }
            )
        return output


def box_iou(first, second) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def assign_poses_to_players(players: dict, poses: list[dict], minimum_iou: float = 0.05) -> dict:
    """Match detected poses to tracked player boxes without reusing a pose."""
    matches = {}
    used = set()
    for player_id, player in players.items():
        ranked = [
            (box_iou(player["bbox"], pose["bbox"]), index)
            for index, pose in enumerate(poses)
            if index not in used
        ]
        if not ranked:
            continue
        score, index = max(ranked)
        if score >= minimum_iou:
            matches[player_id] = poses[index]
            used.add(index)
    return matches


def pose_rows(frames: list[dict]) -> list[dict]:
    rows = []
    for frame_index, frame in enumerate(frames):
        for player_id, pose in frame.get("poses", {}).items():
            for keypoint_index, point in enumerate(pose["keypoints"]):
                rows.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_s": frame["timestamp_s"],
                        "player_id": int(player_id),
                        "keypoint": KEYPOINT_NAMES[keypoint_index],
                        "pixel_x": point[0],
                        "pixel_y": point[1],
                        "confidence": pose["scores"][keypoint_index],
                    }
                )
    return rows


def draw_pose_overlay(frame, pose_state: dict, minimum_score: float = 0.25):
    canvas = frame
    for _player_id, pose in pose_state.items():
        points = pose["keypoints"]
        scores = pose["scores"]
        for first, second in SKELETON:
            if scores[first] >= minimum_score and scores[second] >= minimum_score:
                cv2.line(
                    canvas,
                    tuple(int(v) for v in points[first]),
                    tuple(int(v) for v in points[second]),
                    (90, 220, 170),
                    2,
                    cv2.LINE_AA,
                )
        for point, score in zip(points, scores):
            if score >= minimum_score:
                cv2.circle(canvas, tuple(int(v) for v in point), 3, (255, 210, 90), -1)
    return canvas


def player_movement_metrics(tracks):
    """Summarize observed player-foot coverage and conservative floor-plane movement.

    Track identity switches and bad court registration can distort these values;
    implausible jumps and large time gaps are excluded from distance/speed.
    """
    import pandas as pd

    columns = [
        "track_id",
        "position_samples",
        "tracked_duration_s",
        "distance_m",
        "distance_m_per_min",
        "median_speed_mps",
        "peak_speed_mps",
        "coverage_area_m2",
        "coverage_pct_of_singles_court",
        "lateral_range_m",
        "depth_range_m",
        "near_half_occupancy_pct",
        "far_half_occupancy_pct",
    ]
    if tracks.empty or "player" not in set(tracks.object_type):
        return pd.DataFrame(columns=columns)

    output = []
    players = tracks[tracks.object_type == "player"].dropna(subset=["court_x", "court_y"])
    court_area = COURT_WIDTH_M * COURT_LENGTH_M
    for track_id, group in players.groupby("track_id"):
        group = group.sort_values("timestamp_s")
        positions = group[["court_x", "court_y"]].to_numpy(dtype=float)
        rows = group[["timestamp_s", "court_x", "court_y"]].to_numpy(dtype=float)
        distances, speeds = [], []
        valid_duration_s = 0.0
        for first, second in zip(rows, rows[1:]):
            dt = second[0] - first[0]
            if dt <= 0 or dt > 0.75:
                continue
            distance = float(np.linalg.norm(second[1:3] - first[1:3]))
            speed = distance / dt
            # A larger value is more likely an ID switch or calibration jump
            # than plausible player movement in a sampled broadcast video.
            if speed <= 9.0:
                distances.append(distance)
                speeds.append(speed)
                valid_duration_s += dt

        coverage_area = 0.0
        if len(positions) >= 3:
            hull = cv2.convexHull(positions.astype(np.float32))
            coverage_area = float(cv2.contourArea(hull))

        near_fraction = float(np.mean(positions[:, 1] <= NET_Y_M)) if len(positions) else 0.0
        tracked_duration_s = float(valid_duration_s)
        distance_m = float(sum(distances))
        output.append(
            {
                "track_id": track_id,
                "position_samples": int(len(positions)),
                "tracked_duration_s": round(tracked_duration_s, 3),
                "distance_m": round(distance_m, 3),
                "distance_m_per_min": round(distance_m / (tracked_duration_s / 60.0), 3) if tracked_duration_s > 0 else None,
                "median_speed_mps": round(float(np.median(speeds)), 3) if speeds else None,
                "peak_speed_mps": round(float(np.max(speeds)), 3) if speeds else None,
                "coverage_area_m2": round(coverage_area, 3),
                "coverage_pct_of_singles_court": round(100.0 * coverage_area / court_area, 2),
                "lateral_range_m": round(float(np.ptp(positions[:, 0])), 3) if len(positions) else 0.0,
                "depth_range_m": round(float(np.ptp(positions[:, 1])), 3) if len(positions) else 0.0,
                "near_half_occupancy_pct": round(near_fraction * 100.0, 1),
                "far_half_occupancy_pct": round((1.0 - near_fraction) * 100.0, 1),
            }
        )
    return pd.DataFrame(output, columns=columns)
