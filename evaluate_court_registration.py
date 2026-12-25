"""Compare RallyIQ automatic court registration with a manually estimated reference."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from rallyiq.court_detection import detect_court_in_video


def best_corner_alignment(predicted: np.ndarray, reference: np.ndarray):
    """Allow cyclic order and orientation reversal, preserving quadrilateral topology."""
    candidates = []
    for ordered in (reference, reference[::-1]):
        for shift in range(4):
            candidates.append(np.roll(ordered, shift, axis=0))
    errors = [np.linalg.norm(predicted - candidate, axis=1) for candidate in candidates]
    index = int(np.argmin([float(np.mean(error)) for error in errors]))
    return candidates[index], errors[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--reference", required=True, help="JSON with four pixel corners or normalized fractions")
    parser.add_argument("--output", default="court_registration_metrics.json")
    args = parser.parse_args()

    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width <= 0 or height <= 0:
        raise SystemExit("Video dimensions are invalid.")

    payload = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    points = np.asarray(payload["corners"], dtype=float)
    if points.shape != (4, 2):
        raise SystemExit("Reference file must contain exactly four 2D corners.")
    if payload.get("normalized", False):
        points[:, 0] *= width
        points[:, 1] *= height

    detection = detect_court_in_video(video)
    result = {
        "video": video.name,
        "dimensions": [width, height],
        "reference_description": payload.get("description", "Manually estimated court corners"),
        "reference_is_official_ground_truth": False,
        "detected": detection is not None,
    }
    if detection is not None:
        aligned, errors = best_corner_alignment(detection.points, points)
        diagonal = float(np.hypot(width, height))
        result.update(
            {
                "method": detection.method,
                "line_evidence_score_uncalibrated": round(float(detection.confidence), 4),
                "frames_with_detection": detection.diagnostics.get("frames_with_detection"),
                "mean_corner_error_px": round(float(np.mean(errors)), 2),
                "median_corner_error_px": round(float(np.median(errors)), 2),
                "max_corner_error_px": round(float(np.max(errors)), 2),
                "mean_corner_error_percent_of_image_diagonal": round(float(np.mean(errors) / diagonal * 100), 3),
                "predicted_corners": detection.points.tolist(),
                "aligned_reference_corners": aligned.tolist(),
                "per_corner_error_px": errors.tolist(),
                "diagnostics": detection.diagnostics,
            }
        )
    else:
        result["failure_reason"] = "No reliable quadrilateral was returned by the geometry fallback."

    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
