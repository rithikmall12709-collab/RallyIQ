"""Video capture-quality diagnostics for tennis analysis."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def summarize_capture_quality(
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    brightness_values: list[float],
    sharpness_values: list[float],
    camera_motion_ratios: list[float],
):
    """Turn sampled visual signals into explicit, non-probabilistic warnings."""
    warnings = []
    brightness = float(np.median(brightness_values)) if brightness_values else None
    sharpness = float(np.median(sharpness_values)) if sharpness_values else None
    camera_motion = float(np.median(camera_motion_ratios)) if camera_motion_ratios else None

    if width < 960 or height < 540:
        warnings.append("Low resolution: the ball may occupy too few pixels for reliable tracking.")
    if fps < 20:
        warnings.append("Low frame rate: contact timing and fast-ball trajectory detail may be missed.")
    if duration_s < 3:
        warnings.append("Very short clip: there may not be enough context to identify a rally.")
    if brightness is not None and brightness < 55:
        warnings.append("Dark footage: ball and court-line contrast may be weak.")
    if brightness is not None and brightness > 215:
        warnings.append("Bright or overexposed footage: painted lines and ball texture may be washed out.")
    if sharpness is not None and sharpness < 45:
        warnings.append("Soft or motion-blurred footage: ball localization may be unreliable.")
    if camera_motion is not None and camera_motion > 0.015:
        warnings.append("The background appears to move between sampled frames. A fixed camera is strongly preferred.")

    if len(warnings) == 0:
        profile = "Strong capture conditions"
    elif len(warnings) <= 2:
        profile = "Usable with caveats"
    else:
        profile = "Challenging capture conditions"
    return {
        "profile": profile,
        "resolution": [int(width), int(height)],
        "fps": round(float(fps), 3),
        "duration_s": round(float(duration_s), 3),
        "median_brightness_0_255": round(brightness, 2) if brightness is not None else None,
        "median_laplacian_variance": round(sharpness, 2) if sharpness is not None else None,
        "median_global_camera_motion_ratio": round(camera_motion, 5) if camera_motion is not None else None,
        "warnings": warnings,
        "scores_are_calibrated_probabilities": False,
    }


def _global_motion_ratio(previous_gray, current_gray) -> float | None:
    previous = cv2.resize(previous_gray, (640, 360))
    current = cv2.resize(current_gray, (640, 360))
    points = cv2.goodFeaturesToTrack(previous, maxCorners=250, qualityLevel=0.01, minDistance=8)
    if points is None or len(points) < 12:
        return None
    next_points, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if next_points is None or status is None:
        return None
    valid = status.reshape(-1).astype(bool)
    first = points.reshape(-1, 2)[valid]
    second = next_points.reshape(-1, 2)[valid]
    if len(first) < 12:
        return None
    affine, inliers = cv2.estimateAffinePartial2D(first, second, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if affine is None or inliers is None or int(inliers.sum()) < 8:
        return None
    dx, dy = float(affine[0, 2]), float(affine[1, 2])
    return float(np.hypot(dx, dy) / np.hypot(640, 360))


def assess_video_quality(video_path: str | Path, max_frames: int = 9):
    """Sample frames and estimate resolution, light, blur, and camera stability."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for quality assessment: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0.0
    if frame_count <= 0 or width <= 0 or height <= 0 or fps <= 0:
        cap.release()
        raise RuntimeError("Video metadata is incomplete or invalid.")

    indices = np.linspace(0, frame_count - 1, min(max_frames, frame_count), dtype=int)
    brightness_values = []
    sharpness_values = []
    grays = []
    try:
        for index in np.unique(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness_values.append(float(np.mean(gray)))
            sharpness_values.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            grays.append(gray)
    finally:
        cap.release()
    motion = []
    for previous, current in zip(grays, grays[1:]):
        value = _global_motion_ratio(previous, current)
        if value is not None:
            motion.append(value)
    return summarize_capture_quality(
        width, height, fps, duration, brightness_values, sharpness_values, motion
    )