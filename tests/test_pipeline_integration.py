"""Smoke-test the full video pipeline with deterministic fake detections.

This validates video decoding, frame sampling, trackers, event export, and
annotated-video writing without downloading model weights. It does NOT measure
real YOLO accuracy; use TEST_DATA.md for that evaluation.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from rallyiq.detection import BoxDetection
from rallyiq.pipeline import run_analysis, sampled_source_frame_indices, sampled_ball_prediction_gap


class SampledSourceFrameIndexTests(unittest.TestCase):
    def test_quarter_rate_sampling_selects_exact_four_frame_intervals(self):
        self.assertEqual(
            sampled_source_frame_indices(20, source_fps=25.0, sample_fps=6.25),
            [0, 4, 8, 12, 16],
        )

    def test_non_integer_rate_uses_same_time_schedule_as_pipeline(self):
        selected = sampled_source_frame_indices(12, source_fps=25.0, sample_fps=12.0)
        self.assertEqual(selected, [0, 3, 5, 7, 9, 11])

    def test_sampling_rate_is_capped_at_source_rate(self):
        self.assertEqual(
            sampled_source_frame_indices(6, source_fps=25.0, sample_fps=30.0),
            [0, 1, 2, 3, 4, 5],
        )

    def test_ball_tracker_gap_scales_to_selected_observation_interval(self):
        self.assertEqual(sampled_ball_prediction_gap(25.0, 4.0), 8)
        self.assertEqual(sampled_ball_prediction_gap(120.0, 4.0), 31)
        self.assertEqual(sampled_ball_prediction_gap(120.0, 24.0), 8)

    def test_invalid_sampling_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            sampled_source_frame_indices(10, source_fps=0.0, sample_fps=5.0)
        with self.assertRaises(ValueError):
            sampled_source_frame_indices(10, source_fps=25.0, sample_fps=float("nan"))


class FakeDetector:
    """Deterministic detector used only by the integration smoke test."""

    def __init__(self, **_kwargs):
        self.frame_number = 0

    def detect(self, _frame, include_ball=True):
        index = self.frame_number
        self.frame_number += 1

        people = [
            BoxDetection(132, 154, 168, 226, 0.99, 0),
            BoxDetection(132, 14, 168, 88, 0.99, 0),
        ]

        # The ball moves between the near and far halves. The deterministic
        # positions are deliberately simple and are not intended to model the
        # real kinematics of a tennis shot.
        phase = index % 20
        if phase < 5:
            ball_xy = (150 + 2 * phase, 208 - 2 * phase)
        elif phase < 10:
            ball_xy = (160 + 3 * (phase - 5), 188 - 12 * (phase - 5))
        elif phase < 15:
            ball_xy = (175 - 3 * (phase - 10), 128 - 12 * (phase - 10))
        else:
            ball_xy = (160 - 2 * (phase - 15), 68 + 2 * (phase - 15))
        if index % 6 == 5:
            ball = []  # Deliberate missed detections for export/recall coverage.
        else:
            ball = [BoxDetection(ball_xy[0] - 3, ball_xy[1] - 3, ball_xy[0] + 3, ball_xy[1] + 3, 0.90, 32)]
        return people, ball


class PipelineIntegrationTests(unittest.TestCase):
    def test_pipeline_rejects_missing_source_fps_metadata(self):
        fake_capture = Mock()
        fake_capture.isOpened.return_value = True
        fake_capture.get.return_value = 0.0
        with patch("rallyiq.pipeline.cv2.VideoCapture", return_value=fake_capture):
            with tempfile.TemporaryDirectory() as temp_dir:
                with self.assertRaisesRegex(RuntimeError, "valid frame rate"):
                    run_analysis(
                        video_path=Path(temp_dir) / "metadata_missing.mp4",
                        court_points=[(40, 220), (280, 220), (240, 20), (80, 20)],
                        output_dir=Path(temp_dir) / "results",
                        sample_fps=8.0,
                        device="cpu",
                    )
        fake_capture.release.assert_called_once()

    def test_metadata_free_yolo_pipeline_reports_decoded_source_frame_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "metadata_free_match.mp4"
            output_dir = root / "results"
            width, height, source_fps, seconds = 320, 240, 30, 5

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (width, height),
            )
            self.assertTrue(writer.isOpened())
            for frame_index in range(source_fps * seconds):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                cv2.rectangle(frame, (40, 20), (280, 220), (40, 120, 40), 2)
                cv2.line(frame, (160, 20), (160, 220), (220, 220, 220), 1)
                cv2.putText(
                    frame, str(frame_index), (8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                )
                writer.write(frame)
            writer.release()

            real_video_capture = cv2.VideoCapture

            class CaptureWithoutFrameCount:
                def __init__(self, path):
                    self.capture = real_video_capture(path)

                def isOpened(self):
                    return self.capture.isOpened()

                def get(self, prop):
                    if prop == cv2.CAP_PROP_FRAME_COUNT:
                        return 0.0
                    return self.capture.get(prop)

                def read(self):
                    return self.capture.read()

                def release(self):
                    return self.capture.release()

            progress = []
            court_points = [(40, 220), (280, 220), (240, 20), (80, 20)]
            with (
                patch("rallyiq.pipeline.cv2.VideoCapture", CaptureWithoutFrameCount),
                patch("rallyiq.pipeline.YoloDetector", FakeDetector),
            ):
                result = run_analysis(
                    video_path=video_path,
                    court_points=court_points,
                    output_dir=output_dir,
                    sample_fps=4.0,
                    confidence=0.12,
                    device="cpu",
                    progress_callback=lambda fraction, count: progress.append((fraction, count)),
                )

            self.assertEqual(result["summary"]["source_frames"], source_fps * seconds)
            self.assertEqual(result["summary"]["analyzed_frames"], 20)
            self.assertFalse(result["summary"]["tracknet_inference"]["enabled"])
            self.assertGreater(progress[-1][1], 0)
            self.assertEqual(progress[-1][0], 1.0)
            self.assertTrue(all(0.0 <= fraction <= 1.0 for fraction, _ in progress))

    def test_pipeline_writes_video_and_structured_exports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            video_path = root / "synthetic_match.mp4"
            output_dir = root / "results"

            width, height, source_fps, seconds = 320, 240, 30, 5
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (width, height),
            )
            self.assertTrue(writer.isOpened(), "OpenCV MP4 writer is unavailable in this environment")
            for frame_index in range(source_fps * seconds):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                cv2.rectangle(frame, (40, 20), (280, 220), (40, 120, 40), 2)
                cv2.line(frame, (160, 20), (160, 220), (220, 220, 220), 1)
                cv2.putText(frame, str(frame_index), (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                writer.write(frame)
            writer.release()

            court_points = [(40, 220), (280, 220), (240, 20), (80, 20)]
            with patch("rallyiq.pipeline.YoloDetector", FakeDetector):
                result = run_analysis(
                    video_path=video_path,
                    court_points=court_points,
                    output_dir=output_dir,
                    sample_fps=4.0,
                    confidence=0.12,
                    device="cpu",
                )

            self.assertEqual(result["summary"]["analyzed_frames"], 20)
            self.assertGreater(result["summary"]["ball_detection_rate"], 0.0)
            self.assertGreaterEqual(result["summary"]["ball_observation_frames"], 0)
            self.assertLessEqual(
                result["summary"]["ball_observation_frames"],
                result["summary"]["analyzed_frames"],
            )
            self.assertEqual(
                result["summary"]["ball_observation_availability"],
                result["summary"]["ball_detection_rate"],
            )
            self.assertFalse(result["summary"]["tracknet_inference"]["enabled"])
            self.assertEqual(result["summary"]["tracknet_inference"]["source_frames_processed"], 0)
            self.assertIsNone(result["summary"]["tracknet_inference"]["throughput_fps"])
            self.assertIsNone(result["summary"]["tracknet_inference"]["device"])
            self.assertIsNone(result["summary"]["tracknet_inference"]["memory_format"])
            self.assertIsNone(result["summary"]["tracknet_inference"]["cpu_threads"])
            self.assertFalse(result["summary"]["tracknet_inference"]["mixed_precision"])
            self.assertLess(result["summary"]["ball_detection_rate"], 1.0)
            self.assertGreater(result["summary"]["players_tracked"], 0)
            self.assertEqual(result["summary"]["ball_kinematics_fps"], 4.0)
            self.assertEqual(
                result["summary"]["spin_readiness"]["status"],
                "insufficient_capture_quality",
            )

            self.assertGreater(result["summary"]["candidate_shot_events"], 0)
            self.assertTrue(result["annotated_video"].exists())
            self.assertTrue(result["events_csv"].exists())
            self.assertTrue(result["tracks_csv"].exists())
            self.assertTrue(result["summary_json"].exists())
            self.assertGreater(len(result["tracks"]), 0)
            ball_rows = result["tracks"][result["tracks"].object_type == "ball"]
            self.assertEqual(len(ball_rows), result["summary"]["analyzed_frames"])
            self.assertTrue(ball_rows.pixel_x.isna().any(), "Missed detections should be explicit NaN rows")
            self.assertEqual(len(result["ball_kinematics"]), result["summary"]["analyzed_frames"])
            self.assertTrue(
                result["ball_kinematics"]["image_speed_px_s"].notna().any(),
                "Sparse observations should still yield timestamp-correct image-space velocity",
            )
            self.assertTrue(
                result["ball_kinematics"]["frame_index"].diff().dropna().gt(1).any(),
                "Ball kinematics should preserve original sparse source-frame indices",
            )
            self.assertIn("decision_score", result["events"].columns)

            annotated = cv2.VideoCapture(str(result["annotated_video"]))
            ok, frame = annotated.read()
            annotated.release()
            self.assertTrue(ok, "Annotated output video could not be decoded")
            self.assertEqual(frame.shape[:2], (height, width))


if __name__ == "__main__":
    unittest.main()
