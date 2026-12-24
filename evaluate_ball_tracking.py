"""Evaluate RallyIQ sampled ball detections against frame-level CSV labels.

Expected label columns (case-insensitive): Frame, X, Y, Visibility.
The coordinate system used by the labels is scaled to the supplied video's
resolution before comparing with RallyIQ's pixel_x/pixel_y outputs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def _find_column(data: pd.DataFrame, choices: tuple[str, ...]) -> str:
    lookup = {str(column).strip().lower(): column for column in data.columns}
    for choice in choices:
        if choice in lookup:
            return lookup[choice]
    raise ValueError(f"Could not find any of these columns in labels CSV: {', '.join(choices)}")


def evaluate_ball_tracking(
    tracks: pd.DataFrame,
    labels: pd.DataFrame,
    source_fps: float,
    video_width: int,
    video_height: int,
    annotation_width: int = 1920,
    annotation_height: int = 1080,
    tolerance_px: float = 30.0,
    max_label_gap_frames: int = 1,
) -> dict:
    """Compare sampled RallyIQ ball detections with visible/invisible labels."""
    if source_fps <= 0 or video_width <= 0 or video_height <= 0:
        raise ValueError("Video FPS and dimensions must be positive.")
    if annotation_width <= 0 or annotation_height <= 0 or tolerance_px <= 0:
        raise ValueError("Annotation dimensions and tolerance must be positive.")
    if "object_type" not in tracks or "timestamp_s" not in tracks:
        raise ValueError("Tracks CSV must contain object_type and timestamp_s columns.")

    required_track_columns = {"pixel_x", "pixel_y"}
    missing_tracks = sorted(required_track_columns - set(tracks.columns))
    if missing_tracks:
        raise ValueError(f"Tracks CSV is missing columns: {', '.join(missing_tracks)}")

    frame_col = _find_column(labels, ("frame", "frame_index", "frame_id"))
    x_col = _find_column(labels, ("x", "center_x", "ball_x"))
    y_col = _find_column(labels, ("y", "center_y", "ball_y"))
    visibility_col = _find_column(labels, ("visibility", "visible", "is_visible"))

    ground_truth = labels[[frame_col, x_col, y_col, visibility_col]].copy()
    ground_truth.columns = ["frame", "x", "y", "visibility"]
    for column in ["frame", "x", "y", "visibility"]:
        ground_truth[column] = pd.to_numeric(ground_truth[column], errors="coerce")
    ground_truth = ground_truth.dropna(subset=["frame", "visibility"]).copy()
    ground_truth["frame"] = ground_truth["frame"].astype(int)
    ground_truth["visible"] = ground_truth["visibility"].astype(float) > 0
    ground_truth = ground_truth.sort_values("frame").drop_duplicates("frame", keep="last")
    if ground_truth.empty:
        raise ValueError("The labels CSV contains no usable frame annotations.")

    ball_tracks = tracks[tracks.object_type.astype(str).str.lower() == "ball"].copy()
    ball_tracks["timestamp_s"] = pd.to_numeric(ball_tracks.timestamp_s, errors="coerce")
    ball_tracks["pixel_x"] = pd.to_numeric(ball_tracks.pixel_x, errors="coerce")
    ball_tracks["pixel_y"] = pd.to_numeric(ball_tracks.pixel_y, errors="coerce")
    sampled_frames = sorted(
        set(int(round(float(t) * source_fps)) for t in ball_tracks.timestamp_s.dropna())
    )
    detected_ball_rows = ball_tracks.dropna(subset=["timestamp_s", "pixel_x", "pixel_y"])
    detections_by_frame = {
        int(round(row.timestamp_s * source_fps)): (float(row.pixel_x), float(row.pixel_y))
        for row in detected_ball_rows.itertuples(index=False)
    }
    label_frames = ground_truth["frame"].to_numpy(dtype=int)
    label_by_frame = {int(row.frame): row for row in ground_truth.itertuples(index=False)}

    scale_x = video_width / annotation_width
    scale_y = video_height / annotation_height
    tp = fp = fn = evaluated = skipped = 0
    localization_errors: list[float] = []

    # Evaluate every sampled ball row, including rows with NaN coordinates
    # where the detector missed the ball.
    for frame_number in sampled_frames:
        if frame_number in label_by_frame:
            label_frame = frame_number
        else:
            nearest_index = int(np.argmin(np.abs(label_frames - frame_number)))
            label_frame = int(label_frames[nearest_index])
            if abs(label_frame - frame_number) > max_label_gap_frames:
                skipped += 1
                continue

        label = label_by_frame[label_frame]
        is_visible = bool(label.visible)
        detection = detections_by_frame.get(frame_number)
        evaluated += 1

        if is_visible:
            if detection is None or pd.isna(label.x) or pd.isna(label.y):
                fn += 1
                continue
            gt_x = float(label.x) * scale_x
            gt_y = float(label.y) * scale_y
            error = float(np.hypot(detection[0] - gt_x, detection[1] - gt_y))
            if error <= tolerance_px:
                tp += 1
                localization_errors.append(error)
            else:
                fp += 1
                fn += 1
        elif detection is not None:
            fp += 1

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else None

    return {
        "evaluated_sample_frames": evaluated,
        "skipped_unlabeled_frames": skipped,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "localization_matches": len(localization_errors),
        "mean_localization_error_px": round(float(np.mean(localization_errors)), 3) if localization_errors else None,
        "median_localization_error_px": round(float(np.median(localization_errors)), 3) if localization_errors else None,
        "tolerance_px": float(tolerance_px),
        "video_dimensions": [int(video_width), int(video_height)],
        "annotation_dimensions": [int(annotation_width), int(annotation_height)],
        "note": "Metrics are computed only at sampled frames with an aligned label. A detection outside the pixel tolerance counts as both FP and FN.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Original video used for RallyIQ analysis")
    parser.add_argument("--tracks", required=True, help="Downloaded RallyIQ tracks CSV")
    parser.add_argument("--labels", required=True, help="Ground-truth ball annotation CSV")
    parser.add_argument("--annotation-width", type=int, default=1920)
    parser.add_argument("--annotation-height", type=int, default=1080)
    parser.add_argument("--tolerance-px", type=float, default=30.0)
    parser.add_argument("--max-label-gap-frames", type=int, default=1)
    args = parser.parse_args()

    video = cv2.VideoCapture(args.video)
    if not video.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")
    fps = float(video.get(cv2.CAP_PROP_FPS) or 0)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video.release()

    result = evaluate_ball_tracking(
        pd.read_csv(args.tracks),
        pd.read_csv(args.labels),
        source_fps=fps,
        video_width=width,
        video_height=height,
        annotation_width=args.annotation_width,
        annotation_height=args.annotation_height,
        tolerance_px=args.tolerance_px,
        max_label_gap_frames=args.max_label_gap_frames,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
