"""Local live-camera monitor for RallyIQ.

Run from the project root:
    python scripts/live_camera.py --camera 0

This is an OpenCV desktop window, not a Streamlit-hosted webcam. Apparent
velocity is measured in image pixels/second; it is not physical mph. Spin is
not estimated.
"""
from __future__ import annotations

import argparse
import math
import time
from collections import deque
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rallyiq.court import CourtMapper
from rallyiq.court_detection import detect_court_in_frame
from rallyiq.detection import BoxDetection, YoloDetector
from rallyiq.pipeline import _draw_overlay, _filter_singles_player_detections
from rallyiq.tracknet import TrackNetBallDetector, previous_frame_window
from rallyiq.tracking import BallTracker, PlayerTracker, max_update_gap_for_seconds


def estimate_image_velocity(history: deque):
    """Fit linear x(t), y(t) over recent observed detections."""
    if len(history) < 3:
        return None, None, None
    times = np.asarray([row[0] for row in history], dtype=float)
    xs = np.asarray([row[1] for row in history], dtype=float)
    ys = np.asarray([row[2] for row in history], dtype=float)
    times -= times[0]
    if np.ptp(times) < 0.05:
        return None, None, None
    vx = float(np.polyfit(times, xs, 1)[0])
    vy = float(np.polyfit(times, ys, 1)[0])
    speed = float(math.hypot(vx, vy))
    direction = float(math.degrees(math.atan2(-vy, vx)))
    return speed, direction, (vx, vy)


def draw_hud(frame, fps, speed, direction, ball_confidence, model_name, court_status, camera_warning):
    font = cv2.FONT_HERSHEY_SIMPLEX
    panel = frame.copy()
    cv2.rectangle(panel, (12, 12), (520, 196), (7, 25, 22), -1)
    cv2.addWeighted(panel, 0.80, frame, 0.20, 0, frame)
    cv2.putText(frame, "RALLYIQ  /  LIVE COURT", (28, 40), font, 0.72, (140, 235, 185), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Processing: {fps:4.1f} FPS", (28, 70), font, 0.58, (240, 245, 242), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Ball model: {model_name}", (28, 96), font, 0.47, (215, 230, 223), 1, cv2.LINE_AA)
    court_text = f"Court: {court_status}"
    cv2.putText(frame, court_text[:78], (28, 120), font, 0.43, (150, 215, 180), 1, cv2.LINE_AA)
    if speed is None:
        velocity_text = "Apparent velocity: waiting for stable detections"
    else:
        velocity_text = f"Apparent velocity: {speed:,.0f} px/s  |  direction {direction:5.1f} deg"
    cv2.putText(frame, velocity_text, (28, 147), font, 0.45, (125, 205, 255), 1, cv2.LINE_AA)
    spin_text = "Physical mph: unavailable  |  Spin RPM: unavailable"
    cv2.putText(frame, spin_text, (28, 173), font, 0.42, (190, 195, 190), 1, cv2.LINE_AA)
    if camera_warning:
        cv2.putText(frame, camera_warning[:80], (20, frame.shape[0] - 38), font, 0.52, (0, 180, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Press Q or ESC to quit", (20, frame.shape[0] - 14), font, 0.45, (225, 235, 230), 1, cv2.LINE_AA)
    return frame


def parse_args():
    parser = argparse.ArgumentParser(description="RallyIQ local live-camera monitor")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--warmup-frames", type=int, default=45, help="Collect empty-court background before TrackNet inference")
    parser.add_argument("--confidence", type=float, default=0.12)
    parser.add_argument("--no-tracknet", action="store_true", help="Force the general-purpose YOLO ball fallback")
    parser.add_argument("--skip-players", action="store_true", help="Disable player detection to increase ball-processing FPS")
    return parser.parse_args()


def main():
    args = parse_args()
    device = None if args.device == "auto" else ("cpu" if args.device == "cpu" else "0")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera index {args.camera}. Try --camera 1 or check Windows camera permissions."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    fps_source = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps_source) or fps_source <= 0:
        fps_source = 30.0
        print("Camera did not report a valid FPS; using a 30 FPS tracker-timebase fallback.")
    checkpoint = ROOT / "models" / "racketvision" / "balltrack_best.pth"
    tracknet = None
    model_name = "YOLO COCO fallback"
    if checkpoint.exists() and not args.no_tracknet:
        tracknet = TrackNetBallDetector(checkpoint, device=device)
        model_name = "RacketVision TrackNetV3"
    elif args.no_tracknet:
        model_name = "YOLO COCO (forced fallback)"

    # Keep YOLO available whenever it is needed for either players or the
    # sports-ball fallback. --skip-players must not disable ball detection.
    needs_yolo = (not args.skip_players) or (tracknet is None)
    detector = YoloDetector(
        weights="yolo11n.pt", confidence=args.confidence, image_size=640, device=device
    ) if needs_yolo else None

    player_tracker = PlayerTracker(
        max_missed=max_update_gap_for_seconds(fps_source, grace_seconds=0.8)
    )
    ball_tracker = BallTracker(
        max_prediction_gap=max_update_gap_for_seconds(fps_source, grace_seconds=0.267)
    )
    history_frames = deque(maxlen=4)
    ball_history = deque(maxlen=12)
    position_trail = deque(maxlen=35)
    warmup_frames = []
    court_mapper = None
    court_status = "court not registered"
    processing_times = deque(maxlen=30)
    frame_index = 0
    median_background = None
    camera_warning = None

    cv2.namedWindow("RallyIQ Live", cv2.WINDOW_NORMAL)
    print(f"Opened camera {args.camera} · source reports {fps_source:.1f} FPS")
    if tracknet is not None:
        print(
            f"Collecting {args.warmup_frames} background frames. "
            "Keep the court static and empty during warm-up."
        )

    try:
        while True:
            start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                camera_warning = "Camera frame read failed"
                break

            frame_index += 1
            timestamp = time.perf_counter()
            height, width = frame.shape[:2]
            if frame_index == 1:
                court_detection = detect_court_in_frame(frame)
                if court_detection is not None and court_detection.confidence >= 0.38:
                    try:
                        court_mapper = CourtMapper(court_detection.points)
                        court_status = f"court registration evidence {court_detection.confidence:.0%}"
                    except Exception:
                        court_mapper = None
                if court_mapper is None:
                    court_status = "court boundaries not registered; player filter disabled"

            if tracknet is not None and median_background is None:
                warmup_frames.append(cv2.resize(frame, (512, 288)))
                warmup_display = frame.copy()
                remaining = max(0, args.warmup_frames - len(warmup_frames))
                cv2.putText(
                    warmup_display,
                    f"Collecting background: {remaining} frames remaining",
                    (24, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (100, 240, 170),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    warmup_display,
                    "Keep the camera still and the court empty",
                    (24, 78),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (235, 235, 235),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow("RallyIQ Live", warmup_display)
                if len(warmup_frames) >= max(4, args.warmup_frames):
                    median_background = np.median(
                        np.stack(warmup_frames, axis=0),
                        axis=0,
                    ).astype(np.uint8)
                    print("Background ready. Live inference started.")
                    warmup_frames.clear()
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue

            if tracknet is not None:
                model_window = previous_frame_window(history_frames, frame)
                prediction = tracknet.predict(model_window, median_background)
                history_frames.append(frame.copy())
                if prediction is None:
                    ball_point = ball_tracker.update([], math.hypot(width, height))
                else:
                    cx, cy, confidence, box_width, box_height = prediction
                    ball_detection = BoxDetection(
                        cx - box_width / 2,
                        cy - box_height / 2,
                        cx + box_width / 2,
                        cy + box_height / 2,
                        confidence,
                        32,
                    )
                    ball_point = ball_tracker.update([ball_detection], math.hypot(width, height))
                    ball_history.append((timestamp, float(ball_point[0]), float(ball_point[1])))
                    position_trail.append(ball_point)
            else:
                ball_point = None

            # One YOLO forward pass per frame serves both player tracking and
            # the sports-ball fallback. TrackNet already owns ball inference.
            people, yolo_balls = ([], [])
            if detector is not None:
                people, yolo_balls = detector.detect(
                    frame,
                    include_ball=(tracknet is None),
                    include_players=(not args.skip_players),
                )

            if tracknet is None:
                if yolo_balls:
                    ball_point = ball_tracker.update(yolo_balls, math.hypot(width, height))
                    if ball_point is not None:
                        ball_history.append((timestamp, float(ball_point[0]), float(ball_point[1])))
                        position_trail.append(ball_point)
                else:
                    ball_point = ball_tracker.update([], math.hypot(width, height))

            players = {}
            if not args.skip_players:
                if court_mapper is not None:
                    people = _filter_singles_player_detections(people, court_mapper)
                players = player_tracker.update(people, math.hypot(width, height))

            overlay = _draw_overlay(
                frame,
                players,
                ball_point,
                court_mapper.image_points if court_mapper is not None else None,
                list(position_trail),
            )
            speed, direction, _velocity = estimate_image_velocity(ball_history)
            processing_times.append(time.perf_counter() - start)
            effective_fps = 1.0 / float(np.mean(processing_times)) if processing_times else 0.0
            if ball_point is None:
                camera_warning = "Ball not detected in current frame"
            else:
                camera_warning = None
            overlay = draw_hud(
                overlay,
                effective_fps,
                speed,
                direction,
                None,
                model_name,
                court_status,
                camera_warning,
            )
            cv2.imshow("RallyIQ Live", overlay)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("RallyIQ live monitor closed.")


if __name__ == "__main__":
    main()
