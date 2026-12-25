"""End-to-end video analysis pipeline."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .court import COURT_LENGTH_M, COURT_WIDTH_M, CourtMapper
from .court_detection import detect_court_in_video
from .kinematics import ball_kinematics, spin_readiness
from .decision_model import apply_decision_scores
from .detection import YoloDetector
from .events import build_track_table, extract_shot_events
from .tracking import BallTracker, PlayerTracker, max_update_gap_for_seconds
from .tracknet import TrackNetBallDetector, compute_median_background
from .pose import YoloPoseEstimator, assign_poses_to_players, draw_pose_overlay, player_movement_metrics, pose_rows
from .trajectory_predictor import BallTrajectoryPredictor
from .trajectory_events import extract_trajectory_change_candidates


def sampled_source_frame_indices(
    total_frames: int,
    source_fps: float,
    sample_fps: float,
) -> list[int]:
    """Return the exact frame indices selected by the pipeline's time sampler."""
    if total_frames < 0:
        raise ValueError("Total frame count cannot be negative.")
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Source FPS must be finite and positive.")
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Sample FPS must be finite and positive.")

    sample_rate = min(float(sample_fps), float(source_fps))
    next_sample_time = 0.0
    selected = []
    for frame_index in range(int(total_frames)):
        timestamp = frame_index / float(source_fps)
        if timestamp + 1e-6 >= next_sample_time:
            selected.append(frame_index)
            next_sample_time += 1.0 / sample_rate
    return selected


def sampled_ball_prediction_gap(source_fps: float, sample_fps: float) -> int:
    """Allow one selected-observation interval before resetting ball association."""
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("Source FPS must be finite and positive.")
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Sample FPS must be finite and positive.")
    interval_frames = int(math.ceil(source_fps / min(source_fps, sample_fps)))
    return max(8, interval_frames + 1)


def _draw_overlay(frame, players, ball, court_points, trails, poses=None):
    canvas = frame.copy()
    if court_points is not None:
        points = court_points.astype("int32").reshape((-1, 1, 2))
        cv2.polylines(canvas, [points], isClosed=True, color=(60, 220, 80), thickness=2)
    for player_id, player in players.items():
        x1, y1, x2, y2 = (int(value) for value in player["bbox"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 170, 30), 2)
        cv2.putText(
            canvas,
            f"Player {player_id}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 170, 30),
            2,
            cv2.LINE_AA,
        )
    for point in trails[-14:]:
        if point is not None:
            cv2.circle(canvas, (int(point[0]), int(point[1])), 3, (0, 210, 255), -1)
    if poses:
        draw_pose_overlay(canvas, poses)
    if ball is not None:
        cv2.circle(canvas, (int(ball[0]), int(ball[1])), 7, (0, 0, 255), -1)
        cv2.circle(canvas, (int(ball[0]), int(ball[1])), 11, (255, 255, 255), 1)
    return canvas



def _filter_singles_player_detections(
    detections,
    court: CourtMapper,
    max_players: int = 2,
    sideline_margin_m: float = 0.8,
    baseline_margin_m: float = 2.0,
):
    """Keep the largest person detections whose feet project near the singles court.

    COCO person detection also finds ball kids, officials, and spectators. Filtering
    in calibrated court coordinates removes most off-court people before tracking.
    The baseline margin allows players to stand just behind the baseline at serve.
    This is for singles-court analysis; doubles requires a different player model.
    """
    candidates = []
    for detection in detections:
        mapped = court.to_court(detection.foot)
        if mapped is None:
            continue
        x, y = mapped
        if not (
            -sideline_margin_m <= x <= COURT_WIDTH_M + sideline_margin_m
            and -baseline_margin_m <= y <= COURT_LENGTH_M + baseline_margin_m
        ):
            continue
        area = max(1.0, detection.x2 - detection.x1) * max(1.0, detection.y2 - detection.y1)
        candidates.append((area, detection))

    # A singles point has two active players. Keeping at most two on-court people
    # prevents sideline personnel from creating spurious player identities.
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [detection for _, detection in candidates[:max_players]]


def run_analysis(
    video_path: str | Path,
    court_points=None,
    output_dir: str | Path = "outputs",
    sample_fps: float = 8.0,
    weights: str = "yolo11n.pt",
    confidence: float = 0.12,
    device: str | None = None,
    progress_callback=None,
    tracknet_checkpoint: str | Path | None = None,
    court_detection=None,
    pose_enabled: bool = False,
    pose_weights: str = "yolo11n-pose.pt",
    capture_quality: dict | None = None,
):
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    match_id = video_path.stem.replace(" ", "_")[:40]
    if court_points is None:
        court_detection = detect_court_in_video(video_path)
        if court_detection is None:
            raise RuntimeError(
                "Automatic court detection could not find a reliable court quadrilateral. "
                "Use the manual correction controls and retry."
            )
        court_points = court_detection.points
    court = CourtMapper(court_points)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(source_fps) or source_fps <= 0:
        cap.release()
        raise RuntimeError(
            "The source video does not report a valid frame rate. Re-export it as an MP4 "
            "with a constant, valid FPS value before analysis."
        )
    requested_sample_fps = float(sample_fps)
    if not math.isfinite(requested_sample_fps) or requested_sample_fps <= 0:
        cap.release()
        raise ValueError("Analysis frame rate must be a finite number greater than zero.")
    sample_fps = min(requested_sample_fps, source_fps)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_width <= 0 or frame_height <= 0:
        cap.release()
        raise RuntimeError("The video has invalid dimensions or an unsupported codec.")

    try:
        detector = YoloDetector(weights=weights, confidence=confidence, image_size=960, device=device)
        checkpoint = Path(tracknet_checkpoint) if tracknet_checkpoint else Path(__file__).resolve().parent.parent / "models" / "racketvision" / "balltrack_best.pth"
        tracknet = None
        median_background = None
        if checkpoint.exists():
            median_background = compute_median_background(video_path)
            tracknet = TrackNetBallDetector(checkpoint, device=device)

        # Run TrackNet only at the exact timestamps the analysis pass will use.
        # Each selected prediction still receives four consecutive source frames.
        tracknet_target_frames = (
            sampled_source_frame_indices(total_frames, source_fps, sample_fps)
            if total_frames > 0 else None
        )
        tracknet_inference_seconds = 0.0
        if tracknet is not None:
            tracknet_started = time.perf_counter()
            tracknet_predictions = tracknet.predict_video(
                video_path,
                median_background,
                batch_size=4,
                progress_callback=progress_callback,
                target_frame_indices=tracknet_target_frames,
                target_sample_fps=sample_fps if tracknet_target_frames is None else None,
                source_fps=source_fps if tracknet_target_frames is None else None,
            )
            tracknet_inference_seconds = time.perf_counter() - tracknet_started
            if total_frames <= 0:
                total_frames = int(getattr(tracknet, "last_decoded_frame_count", 0))
        else:
            tracknet_predictions = []
        pose_estimator = YoloPoseEstimator(weights=pose_weights, device=device) if pose_enabled else None
    except Exception:
        cap.release()
        raise

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    annotated_path = output_dir / f"{match_id}_annotated.mp4"
    writer = cv2.VideoWriter(str(annotated_path), fourcc, sample_fps, (frame_width, frame_height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create annotated MP4. Check local video codec support.")

    # Trackers advance at different cadences in the two detector modes:
    # TrackNet receives updates for every decoded source frame; YOLO updates
    # only at sampled analysis frames. Keep timeout durations consistent in
    # wall-clock time rather than counting the same number of updates everywhere.
    player_tracker = PlayerTracker(
        max_missed=max_update_gap_for_seconds(sample_fps, grace_seconds=0.8)
    )
    ball_tracker = BallTracker(
        max_prediction_gap=(
            sampled_ball_prediction_gap(source_fps, sample_fps)
            if tracknet is not None
            else max_update_gap_for_seconds(sample_fps, grace_seconds=0.267)
        )
    )
    diagonal = math.hypot(frame_width, frame_height)
    frames = []
    full_ball_frames = []
    trail = []
    frame_index = 0
    next_sample_time = 0.0
    analyzed = 0
    raw_person_detections = 0
    retained_person_detections = 0
    court_pixels = court.image_points

    latest_ball_state = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            source_frame_index = frame_index
            timestamp = frame_index / source_fps
            frame_index += 1

            is_analysis_frame = timestamp + 1e-6 >= next_sample_time
            if tracknet is not None:
                if not is_analysis_frame:
                    # Keep BallTracker's time base in source frames without
                    # storing an unnecessary kinematics row for this frame.
                    ball_tracker.update([], diagonal)
                    continue

                # These indices are generated by the same sampler used by
                # sampled_source_frame_indices(), so the prediction and player
                # observation always refer to this exact decoded frame.
                prediction = (
                    tracknet_predictions[source_frame_index]
                    if source_frame_index < len(tracknet_predictions)
                    else None
                )
                if prediction is None:
                    latest_ball_state = ball_tracker.update([], diagonal)
                else:
                    cx, cy, ball_confidence, box_width, box_height = prediction
                    from .detection import BoxDetection
                    ball_detection = BoxDetection(
                        cx - box_width / 2, cy - box_height / 2,
                        cx + box_width / 2, cy + box_height / 2,
                        ball_confidence, 32,
                    )
                    latest_ball_state = ball_tracker.update([ball_detection], diagonal)
            else:
                latest_ball_state = None

            if not is_analysis_frame:
                continue
            next_sample_time += 1.0 / sample_fps

            people, yolo_balls = detector.detect(frame, include_ball=tracknet is None)
            raw_person_detections += len(people)
            people = _filter_singles_player_detections(people, court)
            retained_person_detections += len(people)
            player_state = player_tracker.update(people, diagonal)
            pose_state = {}
            if pose_estimator is not None and player_state:
                pose_state = assign_poses_to_players(player_state, pose_estimator.detect(frame))
            if tracknet is None:
                latest_ball_state = ball_tracker.update(yolo_balls, diagonal)

            # Keep the kinematics sequence on the actual observation cadence.
            # Source-frame IDs/timestamps remain original; unsampled frames are
            # not inserted as missing detections or mistaken for detector misses.
            full_ball_frames.append({
                "source_frame_index": source_frame_index,
                "timestamp_s": timestamp,
                "ball": latest_ball_state,
            })

            record = {
                "timestamp_s": timestamp,
                "source_frame_index": source_frame_index,
                "players": player_state,
                "poses": pose_state,
                "ball": latest_ball_state,
                "width": frame_width,
                "height": frame_height,
            }
            frames.append(record)
            trail.append(latest_ball_state)
            writer.write(_draw_overlay(frame, player_state, latest_ball_state, court_pixels, trail, pose_state))
            analyzed += 1
            if progress_callback is not None and analyzed % 3 == 0:
                if total_frames > 0:
                    source_fraction = min(1.0, frame_index / total_frames)
                else:
                    # The public app caps clips at 45 seconds. Use that known
                    # ceiling as a monotonic progress estimate when containers
                    # omit frame-count metadata; the final callback still emits 1.0.
                    source_fraction = min(0.95, frame_index / max(1.0, source_fps * 45.0))
                fraction = 0.5 + 0.5 * source_fraction if tracknet is not None else source_fraction
                progress_callback(fraction, analyzed)
    finally:
        cap.release()
        writer.release()

    # With no TrackNet pre-pass, the main decode loop is the source of truth
    # for clips whose container did not report CAP_PROP_FRAME_COUNT.
    if total_frames <= 0:
        total_frames = frame_index

    if not frames:
        raise RuntimeError("No frames were analyzed. Check the source video and frame rate.")

    events = extract_shot_events(frames, court, sample_fps, match_id)
    events = apply_decision_scores(events)
    tracks = build_track_table(frames, court)
    # Allow consecutive selected observations at the user's cadence, but do
    # not bridge a missed selected sample or a longer pause.
    max_observation_gap_seconds = max(0.18, 1.25 / sample_fps)
    kinematics = ball_kinematics(
        full_ball_frames,
        max_gap_seconds=max_observation_gap_seconds,
    )
    kinematics_dataframe = pd.DataFrame(kinematics)
    trajectory_events = extract_trajectory_change_candidates(
        kinematics,
        frames,
        frame_width,
        frame_height,
        max_observation_gap_s=max_observation_gap_seconds,
    )
    pose_dataframe = pd.DataFrame(
        pose_rows(frames),
        columns=["frame_index", "timestamp_s", "player_id", "keypoint", "pixel_x", "pixel_y", "confidence"],
    )
    movement_dataframe = player_movement_metrics(tracks)
    if kinematics:
        kin_by_frame = {row["frame_index"]: row for row in kinematics}
        ball_mask = tracks["object_type"] == "ball"
        tracks.loc[ball_mask, "image_speed_px_s"] = tracks.loc[ball_mask, "source_frame_index"].map(
            lambda index: kin_by_frame.get(int(index), {}).get("image_speed_px_s")
        )
        tracks.loc[ball_mask, "image_direction_deg"] = tracks.loc[ball_mask, "source_frame_index"].map(
            lambda index: kin_by_frame.get(int(index), {}).get("image_direction_deg")
        )
        tracks.loc[ball_mask, "image_acceleration_px_s2"] = tracks.loc[ball_mask, "source_frame_index"].map(
            lambda index: kin_by_frame.get(int(index), {}).get("image_acceleration_px_s2")
        )
    speed_values = [
        row["image_speed_px_s"] for row in kinematics
        if row["observed"] and row["image_speed_px_s"] is not None
    ]

    trajectory_checkpoint = Path(__file__).resolve().parent.parent / "models" / "trajectory" / "ball_lstm_best.pt"
    trajectory_forecast = None
    trajectory_model_error = None
    if trajectory_checkpoint.exists():
        try:
            trajectory_model = BallTrajectoryPredictor(trajectory_checkpoint, device=device)
            trajectory_forecast = trajectory_model.predict(full_ball_frames, frame_width, frame_height)
        except Exception as exc:
            trajectory_model_error = str(exc)

    tracknet_processed_indices = (
        list(getattr(tracknet, "last_inference_frame_indices", []))
        if tracknet is not None else []
    )
    tracknet_processed_count = len(tracknet_processed_indices)
    player_ids = {
        player_id
        for frame in frames
        for player_id in frame["players"].keys()
    }
    ball_frames = sum(frame["ball"] is not None for frame in frames)
    valid_scores = events["decision_score"].dropna() if not events.empty else pd.Series(dtype=float)
    summary = {
        "match_id": match_id,
        "source_video": video_path.name,
        "capture_quality": capture_quality or {},
        "source_fps": round(float(source_fps), 3),
        "analysis_fps": float(sample_fps),
        "source_frames": int(total_frames),
        "analyzed_frames": len(frames),
        "players_tracked": len(player_ids),
        "max_simultaneous_player_tracks": max((len(frame["players"]) for frame in frames), default=0),
        "raw_person_detections": int(raw_person_detections),
        "retained_person_detections": int(retained_person_detections),
        "ball_observation_frames": int(ball_frames),
        "ball_observation_availability": round(ball_frames / len(frames), 4),
        # Backwards-compatible alias; this is availability, not precision/recall.
        "ball_detection_rate": round(ball_frames / len(frames), 4),
        "candidate_shot_events": int(len(events)),
        "trajectory_change_candidates": int(len(trajectory_events)),
        "mean_decision_score": round(float(valid_scores.mean()), 2) if len(valid_scores) else None,
        "score_source": str(events["score_source"].iloc[0]) if not events.empty else "not available",
        "ball_model": "RacketVision TrackNetV3" if tracknet is not None else "YOLO COCO sports-ball fallback",
        "tracknet_inference": {
            "enabled": tracknet is not None,
            "source_frames_processed": tracknet_processed_count,
            "source_frames_total": len(tracknet_predictions) if tracknet is not None else frame_index,
            "inference_sampling_fps": sample_fps if tracknet is not None else None,
            "frame_selection_mode": (
                "precomputed_indices" if tracknet is not None and tracknet_target_frames is not None
                else ("timestamp_stream" if tracknet is not None else None)
            ),
            "source_frame_coverage_pct": (
                round(100.0 * tracknet_processed_count / max(1, len(tracknet_predictions)), 1)
                if tracknet is not None and tracknet_predictions else 0.0
            ),
            "elapsed_seconds": round(float(tracknet_inference_seconds), 3),
            "throughput_fps": (
                round(
                    tracknet_processed_count / tracknet_inference_seconds,
                    2,
                )
                if tracknet is not None and tracknet_inference_seconds > 0 else None
            ),
            "batch_size": 4 if tracknet is not None else None,
            "device": str(tracknet.device) if tracknet is not None else None,
            "memory_format": (
                "channels_last" if getattr(tracknet, "channels_last", False) else "contiguous"
            ) if tracknet is not None else None,
            "cpu_threads": getattr(tracknet, "cpu_threads", None) if tracknet is not None else None,
            "mixed_precision": bool(getattr(tracknet, "mixed_precision", False)) if tracknet is not None else False,
        },
        "pose_analysis": {
            "enabled": pose_estimator is not None,
            "pose_observations": int(len(pose_dataframe)),
            "model": pose_weights if pose_estimator is not None else None,
        },
        "player_movement": movement_dataframe.replace({np.nan: None}).to_dict("records"),
        "court_detection": {
            "method": court_detection.method if court_detection else "manual calibration",
            "confidence": round(float(court_detection.confidence), 3) if court_detection else None,
            "diagnostics": court_detection.diagnostics if court_detection else {},
        },
        "median_image_speed_px_s": round(float(np.median(speed_values)), 2) if speed_values else None,
        "maximum_image_speed_px_s": round(float(np.max(speed_values)), 2) if speed_values else None,
        "trajectory_forecast": trajectory_forecast,
        "trajectory_forecast_status": "available" if trajectory_forecast is not None else "unavailable",
        "trajectory_model_error": trajectory_model_error,
        "ball_kinematics_observations": int(sum(row["observed"] for row in kinematics)),
        "ball_kinematics_interpolated": int(sum(row["interpolated"] for row in kinematics)),
        # Ball observations are now made at the selected analysis cadence for
        # both TrackNet and YOLO. The video capture FPS is not the observation FPS.
        "ball_kinematics_fps": round(float(sample_fps), 3),
        "speed_measurement": "image-plane pixels/second only; not physical mph",
        "spin_readiness": spin_readiness(float(sample_fps), None, int(ball_frames)),
        "ball_sampling_warning": (
            "Ball trajectory is sparsely sampled; use a higher analysis FPS for better temporal detail."
            if sample_fps < min(source_fps, 24.0) else None
        ),
        "important_caveat": "Shot events, ball destinations, and tactical scores are estimates; review before drawing conclusions.",
    }

    events_path = output_dir / "events.csv"
    tracks_path = output_dir / "tracks.csv"
    summary_path = output_dir / "summary.json"
    pose_path = output_dir / "poses.csv"
    movement_path = output_dir / "player_movement.csv"
    kinematics_path = output_dir / "ball_kinematics.csv"
    trajectory_events_path = output_dir / "trajectory_change_events.csv"
    events.to_csv(events_path, index=False)
    tracks.to_csv(tracks_path, index=False)
    pose_dataframe.to_csv(pose_path, index=False)
    movement_dataframe.to_csv(movement_path, index=False)
    kinematics_dataframe.to_csv(kinematics_path, index=False)
    trajectory_events.to_csv(trajectory_events_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if progress_callback is not None:
        progress_callback(1.0, analyzed)

    return {
        "summary": summary,
        "events": events,
        "tracks": tracks,
        "annotated_video": annotated_path,
        "events_csv": events_path,
        "tracks_csv": tracks_path,
        "poses_csv": pose_path,
        "player_movement_csv": movement_path,
        "ball_kinematics_csv": kinematics_path,
        "trajectory_events": trajectory_events,
        "trajectory_events_csv": trajectory_events_path,
        "ball_kinematics": kinematics_dataframe,
        "trajectory_forecast": trajectory_forecast,
        "summary_json": summary_path,
    }
