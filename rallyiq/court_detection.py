"""Automatic tennis-court registration from fixed-camera video.

This is a geometry-first fallback detector, not a learned keypoint model. It
uses court-line evidence across sampled frames and returns confidence so the
caller can request manual correction rather than silently trusting a bad fit.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

from .court_keypoints import CourtKeypointDetector, court_quad_from_keypoints

import cv2
import numpy as np


@dataclass
class CourtDetection:
    points: np.ndarray  # near-left, near-right, far-right, far-left
    confidence: float
    method: str
    diagnostics: dict


def _line_model(segments: list[tuple[int, int, int, int]]) -> tuple[float, float, float] | None:
    if not segments:
        return None
    endpoints = np.asarray(
        [[x1, y1] for x1, y1, x2, y2 in segments]
        + [[x2, y2] for x1, y1, x2, y2 in segments],
        dtype=np.float32,
    )
    vx, vy, x0, y0 = [float(v) for v in cv2.fitLine(endpoints, cv2.DIST_L2, 0, 0.01, 0.01).flatten()]
    a, b = -vy, vx
    norm = math.hypot(a, b)
    if norm < 1e-8:
        return None
    a, b = a / norm, b / norm
    return a, b, -(a * x0 + b * y0)


def _intersect(first, second):
    a1, b1, c1 = first
    a2, b2, c2 = second
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-5:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - a1 * c2) / det
    return np.asarray([x, y], dtype=np.float32)


def _cluster_segments(lines: np.ndarray, width: int, height: int):
    records = []
    for row in lines.reshape(-1, 4):
        x1, y1, x2, y2 = [int(v) for v in row]
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 0.075 * min(width, height):
            continue
        angle = math.atan2(y2 - y1, x2 - x1) % math.pi
        records.append((angle, length, (x1, y1, x2, y2)))
    if len(records) < 4:
        return None

    features = np.asarray(
        [[math.cos(2 * item[0]), math.sin(2 * item[0])] for item in records],
        dtype=np.float32,
    )
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    _compactness, labels, centers = cv2.kmeans(
        features, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS
    )
    direction_a = math.atan2(float(centers[0, 1]), float(centers[0, 0])) / 2 % math.pi
    direction_b = math.atan2(float(centers[1, 1]), float(centers[1, 0])) / 2 % math.pi
    delta = abs(direction_a - direction_b)
    delta = min(delta, math.pi - delta)
    if math.degrees(delta) < 28:
        return None

    families = [[], []]
    for item, label in zip(records, labels.flatten()):
        families[int(label)].append(item[2])

    # Group fragments lying on the same infinite line. The rho bin is wide
    # enough to merge broken paint markings but narrow enough to keep service
    # lines distinct from sidelines.
    grouped = []
    for family in families:
        bins: dict[int, list[tuple[int, int, int, int]]] = {}
        for segment in family:
            x1, y1, x2, y2 = segment
            vx, vy = x2 - x1, y2 - y1
            norm = max(1.0, math.hypot(vx, vy))
            nx, ny = -vy / norm, vx / norm
            rho = (nx * (x1 + x2) + ny * (y1 + y2)) / 2
            key = int(round(rho / max(8.0, 0.012 * min(width, height))))
            bins.setdefault(key, []).append(segment)
        groups = []
        for segments in bins.values():
            support = sum(math.hypot(s[2] - s[0], s[3] - s[1]) for s in segments)
            model = _line_model(segments)
            if model is not None:
                groups.append({"segments": segments, "support": support, "line": model})
        groups.sort(key=lambda x: x["support"], reverse=True)
        grouped.append(groups)

    return grouped


def _baseline_geometry_metrics(outer: np.ndarray, width: int, height: int) -> dict:
    """Measure whether a quadrilateral is plausible for a full baseline view."""
    points = np.asarray(outer, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        return {"plausible": False, "reason": "invalid corner coordinates"}

    near_width = float(np.linalg.norm(points[1] - points[0]))
    far_width = float(np.linalg.norm(points[2] - points[3]))
    left_length = float(np.linalg.norm(points[3] - points[0]))
    right_length = float(np.linalg.norm(points[2] - points[1]))
    mean_baseline_width = max(1.0, (near_width + far_width) / 2.0)
    mean_sideline_length = (left_length + right_length) / 2.0
    side_to_baseline_ratio = mean_sideline_length / mean_baseline_width
    baseline_width_ratio = max(near_width, far_width) / max(1.0, min(near_width, far_width))
    inside_margin = (
        bool(np.all(points[:, 0] >= -0.05 * width))
        and bool(np.all(points[:, 0] <= 1.05 * width))
        and bool(np.all(points[:, 1] >= -0.05 * height))
        and bool(np.all(points[:, 1] <= 1.05 * height))
    )
    valid_axis_ratio = 0.10 <= side_to_baseline_ratio <= 2.50
    valid_baseline_ratio = baseline_width_ratio <= 3.5
    plausible = valid_axis_ratio and valid_baseline_ratio and inside_margin
    reasons = []
    if not valid_axis_ratio:
        reasons.append("long-axis to baseline-width ratio is implausible")
    if not valid_baseline_ratio:
        reasons.append("near/far baseline width ratio is implausible")
    if not inside_margin:
        reasons.append("one or more court corners lie outside the visible frame")
    return {
        "plausible": bool(plausible),
        "side_to_baseline_ratio": float(side_to_baseline_ratio),
        "baseline_width_ratio": float(baseline_width_ratio),
        "inside_frame_margin": inside_margin,
        "reason": "; ".join(reasons) if reasons else None,
    }


def detect_court_in_frame(frame: np.ndarray) -> CourtDetection | None:
    """Return an automatic singles-court quadrilateral when line evidence is adequate."""
    if frame is None or frame.size == 0:
        return None
    original_h, original_w = frame.shape[:2]
    scale = min(1.0, 1280.0 / max(original_w, original_h))
    image = cv2.resize(frame, (int(original_w * scale), int(original_h * scale))) if scale < 1 else frame.copy()
    height, width = image.shape[:2]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    # White/light court paint; Canny is retained for worn lines and non-white
    # painted courts. This mask is evidence, not a hard court-color assumption.
    light_lines = cv2.inRange(hsv, np.asarray([0, 0, 150]), np.asarray([180, 115, 255]))
    edges = cv2.Canny(gray, 45, 135)
    evidence = cv2.bitwise_or(edges, light_lines)
    evidence = cv2.morphologyEx(
        evidence, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1
    )
    lines = cv2.HoughLinesP(
        evidence, 1, np.pi / 180, threshold=max(45, int(min(width, height) * 0.07)),
        minLineLength=max(55, int(min(width, height) * 0.12)),
        maxLineGap=max(12, int(min(width, height) * 0.035)),
    )
    if lines is None:
        return None
    families = _cluster_segments(lines, width, height)
    if families is None:
        return None

    # For a baseline camera, sidelines are the more vertical family and
    # baselines/service lines are the more horizontal family. Do not infer this
    # from the number of fragments: service-line paint often creates more
    # horizontal groups than there are sidelines.
    def family_verticality(group):
        angles = []
        for item in group:
            for x1, y1, x2, y2 in item["segments"]:
                angles.append(math.atan2(y2 - y1, x2 - x1) % math.pi)
        if not angles:
            return 0.0
        mean_angle = 0.5 * math.atan2(
            sum(math.sin(2 * a) for a in angles),
            sum(math.cos(2 * a) for a in angles),
        )
        return abs(math.sin(mean_angle))

    families.sort(key=family_verticality, reverse=True)
    side_groups, base_groups = families[0], families[1]
    original_side_group_count = len(side_groups)
    if len(side_groups) < 2 or len(base_groups) < 2:
        return None

    def offset(group):
        a, b, c = group["line"]
        return -c

    side_groups = sorted(side_groups, key=offset)
    base_groups = sorted(base_groups, key=offset)
    if len(side_groups) >= 4:
        # Exclude the outer doubles alleys. For 5+ groups this also leaves out
        # the short center-service line because it is generally less supported.
        long_groups = [g for g in side_groups if g["support"] >= 0.42 * max(x["support"] for x in side_groups)]
        if len(long_groups) >= 4:
            side_groups = sorted(long_groups, key=offset)[1:3]
        else:
            side_groups = side_groups[1:-1][:2]
    else:
        side_groups = [side_groups[0], side_groups[-1]]

    base_groups = [base_groups[0], base_groups[-1]]
    lines_selected = [side_groups[0]["line"], side_groups[1]["line"], base_groups[0]["line"], base_groups[1]["line"]]
    corners = [
        _intersect(lines_selected[0], lines_selected[2]),
        _intersect(lines_selected[1], lines_selected[2]),
        _intersect(lines_selected[1], lines_selected[3]),
        _intersect(lines_selected[0], lines_selected[3]),
    ]
    if any(point is None for point in corners):
        return None
    polygon = np.asarray(corners, dtype=np.float32)
    if not cv2.isContourConvex(polygon.astype(np.int32).reshape(-1, 1, 2)):
        return None
    area_ratio = abs(cv2.contourArea(polygon)) / float(width * height)
    if area_ratio < 0.045 or area_ratio > 0.93:
        return None
    if np.any(polygon[:, 0] < -0.15 * width) or np.any(polygon[:, 0] > 1.15 * width):
        return None
    if np.any(polygon[:, 1] < -0.15 * height) or np.any(polygon[:, 1] > 1.15 * height):
        return None

    # Reorder by vertical position. This assumes the camera is looking toward
    # the far baseline; unsupported rotated/side-on views should be corrected.
    by_y = np.argsort(polygon[:, 1])
    far = polygon[by_y[:2]][np.argsort(polygon[by_y[:2], 0])]
    near = polygon[by_y[2:]][np.argsort(polygon[by_y[2:], 0])]
    outer = np.asarray([near[0], near[1], far[1], far[0]], dtype=np.float32)

    # When four parallel sidelines are visible, the selected middle pair is
    # the singles court. When only two are visible, court type is ambiguous and
    # the UI explicitly asks the player to verify rather than shrinking blindly.
    # Reject high-support fits that do not resemble a visible baseline-camera court.
    geometry = _baseline_geometry_metrics(outer, width, height)
    if not geometry["plausible"]:
        return None
    side_to_baseline_ratio = geometry["side_to_baseline_ratio"]
    baseline_width_ratio = geometry["baseline_width_ratio"]

    singles = outer.copy()

    singles /= scale
    support = sum(g["support"] for g in side_groups + base_groups)
    evidence_score = min(1.0, support / (2.4 * (width + height)))
    area_score = min(1.0, area_ratio / 0.28)
    # Geometry plausibility contributes to the evidence score, but the score
    # remains uncalibrated and must be manually verified by the user.
    ratio_score = float(np.exp(-abs(np.log(max(1e-6, side_to_baseline_ratio) / 0.70))))
    confidence = float(np.clip(
        0.14 + 0.34 * evidence_score + 0.24 * area_score + 0.18 * ratio_score,
        0.0,
        0.86,
    ))
    return CourtDetection(
        points=singles,
        confidence=confidence,
        method="OpenCV line-family geometry",
        diagnostics={
            "line_segments": int(len(lines)),
            "line_families": [len(families[0]), len(families[1])],
            "court_area_ratio": round(float(area_ratio), 4),
            "side_to_baseline_ratio": round(float(side_to_baseline_ratio), 4),
            "baseline_width_ratio": round(float(baseline_width_ratio), 4),
            "geometry_plausible": bool(geometry["plausible"]),
            "visible_parallel_sidelines": int(original_side_group_count),
            "singles_lines_explicitly_observed": bool(original_side_group_count >= 4),
        },
    )


def detect_court_in_video(video_path: str | Path, max_frames: int = 9, keypoint_checkpoint: str | Path | None = None) -> CourtDetection | None:
    """Sample a fixed-camera clip and select a temporally consistent court fit."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for court detection: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return None
    indices = np.linspace(0, max(0, total - 1), min(max_frames, total), dtype=int)
    candidates = []
    checkpoint = Path(keypoint_checkpoint) if keypoint_checkpoint else Path(__file__).resolve().parent.parent / "models" / "court_keypoints" / "court_keypoints_best.pt"
    keypoint_detector = None
    keypoint_model_error = None
    if checkpoint.exists():
        try:
            keypoint_detector = CourtKeypointDetector(checkpoint)
        except Exception as exc:
            keypoint_model_error = str(exc)
    learned_candidates = []
    try:
        for index in np.unique(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                continue
            if keypoint_detector is not None:
                try:
                    keypoints, keypoint_scores = keypoint_detector.predict(frame)
                    quad = court_quad_from_keypoints(keypoints, frame.shape[1], frame.shape[0])
                    corner_confidence = float(np.mean(keypoint_scores[[4, 5, 6, 7]]))
                    if quad is not None and corner_confidence >= 0.15:
                        learned_candidates.append(
                            CourtDetection(
                                points=quad,
                                confidence=float(np.clip(corner_confidence, 0.0, 0.99)),
                                method="ResNet-18 14-point court keypoints",
                                diagnostics={
                                    "keypoints_detected": 14,
                                    "corner_keypoint_score": round(corner_confidence, 4),
                                    "score_is_calibrated_probability": False,
                                },
                            )
                        )
                except Exception as exc:
                    keypoint_model_error = str(exc)
                    keypoint_detector = None

            result = detect_court_in_frame(frame)
            if result is not None:
                candidates.append(result)
    finally:
        cap.release()

    # Prefer the learned landmark detector only when several sampled frames
    # agree geometrically, or a single frame has unusually strong keypoint
    # scores. Otherwise keep the independent classical line detector.
    if learned_candidates:
        learned_stack = np.stack([item.points for item in learned_candidates])
        learned_median = np.median(learned_stack, axis=0)
        learned_spread = float(
            np.median(np.linalg.norm(learned_stack - learned_median[None, :, :], axis=2))
        )
        court_scale = max(
            1.0,
            float(np.ptp(learned_median[:, 0])),
            float(np.ptp(learned_median[:, 1])),
        )
        stable_learned = (
            len(learned_candidates) >= 3
            and learned_spread < 0.06 * court_scale
        )
        strong_single = (
            len(learned_candidates) == 1
            and learned_candidates[0].confidence >= 0.70
        )
        if stable_learned or strong_single:
            candidates = learned_candidates
    if not candidates:
        return None

    best = max(candidates, key=lambda item: item.confidence)
    # Median across successful frames is more stable than relying on one frame.
    aligned = [item.points for item in candidates if item.points.shape == (4, 2)]
    if len(aligned) >= 3:
        median_points = np.median(np.stack(aligned), axis=0).astype(np.float32)
        spread = float(np.median(np.linalg.norm(np.stack(aligned) - median_points[None, :, :], axis=2)))
        if spread < 0.06 * max(1, np.ptp(median_points[:, 0]), np.ptp(median_points[:, 1])):
            best.points = median_points
            best.confidence = min(0.95, best.confidence + 0.04)
            best.diagnostics["temporal_frames_averaged"] = len(aligned)
            best.diagnostics["median_corner_spread_px"] = round(spread, 2)
    best.diagnostics["frames_with_detection"] = len(candidates)
    best.diagnostics["learned_keypoint_model"] = best.method.startswith("ResNet-18")
    if keypoint_model_error:
        best.diagnostics["keypoint_model_error"] = keypoint_model_error
    return best
