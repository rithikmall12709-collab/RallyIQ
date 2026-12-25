import unittest
from unittest.mock import patch

import cv2
import numpy as np

from rallyiq.court_detection import CourtDetection, _baseline_geometry_metrics, _intersect, _line_model, detect_court_in_frame, detect_court_in_video
from rallyiq.court_keypoints import court_quad_from_keypoints, load_court_checkpoint_safely


class CourtDetectionTests(unittest.TestCase):
    def test_line_intersection(self):
        # x = 10 and y = 20
        point = _intersect((1.0, 0.0, -10.0), (0.0, 1.0, -20.0))
        self.assertIsNotNone(point)
        self.assertAlmostEqual(float(point[0]), 10.0, places=5)
        self.assertAlmostEqual(float(point[1]), 20.0, places=5)

    def test_parallel_lines_have_no_intersection(self):
        self.assertIsNone(_intersect((1.0, 0.0, -10.0), (1.0, 0.0, -20.0)))

    def test_blank_frame_is_not_mistaken_for_a_court(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.assertIsNone(detect_court_in_frame(frame))

    def test_synthetic_baseline_court_can_be_registered(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        points = [(210, 650), (1070, 650), (790, 90), (490, 90)]
        # Draw a perspective singles court with visible sidelines and baselines.
        cv2.line(frame, points[0], points[3], (255, 255, 255), 5)
        cv2.line(frame, points[1], points[2], (255, 255, 255), 5)
        cv2.line(frame, points[3], points[2], (255, 255, 255), 5)
        cv2.line(frame, points[0], points[1], (255, 255, 255), 5)
        # Service lines and net provide additional parallel court-line evidence.
        for fraction in (0.36, 0.50, 0.64):
            left = (
                int(points[0][0] * (1 - fraction) + points[3][0] * fraction),
                int(points[0][1] * (1 - fraction) + points[3][1] * fraction),
            )
            right = (
                int(points[1][0] * (1 - fraction) + points[2][0] * fraction),
                int(points[1][1] * (1 - fraction) + points[2][1] * fraction),
            )
            cv2.line(frame, left, right, (255, 255, 255), 3)

        detected = detect_court_in_frame(frame)
        self.assertIsNotNone(detected)
        self.assertEqual(detected.points.shape, (4, 2))
        self.assertGreater(detected.confidence, 0.1)
        # Near corners should be lower in the image than far corners.
        self.assertGreater(float(np.mean(detected.points[:2, 1])), float(np.mean(detected.points[2:, 1])))


    def test_14_landmarks_map_to_near_far_singles_corners(self):
        points = np.zeros((14, 2), dtype=np.float32)
        points[4] = (200, 100)
        points[5] = (200, 620)
        points[6] = (1080, 100)
        points[7] = (1080, 620)
        quad = court_quad_from_keypoints(points, 1280, 720)
        self.assertIsNotNone(quad)
        np.testing.assert_allclose(quad, np.asarray([[200, 620], [1080, 620], [1080, 100], [200, 100]], dtype=np.float32))

    def test_14_landmark_orientation_reverses_for_opposite_baseline(self):
        points = np.zeros((14, 2), dtype=np.float32)
        points[4] = (200, 620)
        points[5] = (200, 100)
        points[6] = (1080, 620)
        points[7] = (1080, 100)
        quad = court_quad_from_keypoints(points, 1280, 720)
        self.assertIsNotNone(quad)
        np.testing.assert_allclose(quad, np.asarray([[200, 620], [1080, 620], [1080, 100], [200, 100]], dtype=np.float32))

    def test_baseline_geometry_accepts_plausible_perspective_court(self):
        court = np.asarray([
            [210, 650],
            [1070, 650],
            [790, 90],
            [490, 90],
        ], dtype=np.float32)
        metrics = _baseline_geometry_metrics(court, 1280, 720)
        self.assertTrue(metrics["plausible"])
        self.assertGreater(metrics["side_to_baseline_ratio"], 0.1)
        self.assertLess(metrics["side_to_baseline_ratio"], 2.5)

    def test_baseline_geometry_rejects_tall_narrow_arena_line_fit(self):
        false_positive = np.asarray([
            [1664, 1179],
            [1705, 896],
            [1156, 24],
            [1036, -54],
        ], dtype=np.float32)
        metrics = _baseline_geometry_metrics(false_positive, 1920, 1080)
        self.assertFalse(metrics["plausible"])
        self.assertTrue(
            "long-axis to baseline-width ratio is implausible" in metrics["reason"]
            or "one or more court corners lie outside the visible frame" in metrics["reason"]
            or "too far from the image center" in metrics["reason"]
        )

    def test_baseline_geometry_rejects_corners_outside_frame(self):
        false_positive = np.asarray([
            [-180, 650],
            [1250, 650],
            [1100, -120],
            [80, -150],
        ], dtype=np.float32)
        metrics = _baseline_geometry_metrics(false_positive, 1280, 720)
        self.assertFalse(metrics["plausible"])
        self.assertFalse(metrics["inside_frame_margin"])


    def test_line_model_is_independent_of_hough_segment_endpoint_order(self):
        forward = _line_model([(100, 20, 100, 300), (102, 30, 102, 280)])
        reversed_segments = _line_model([(100, 300, 100, 20), (102, 280, 102, 30)])
        self.assertIsNotNone(forward)
        self.assertIsNotNone(reversed_segments)
        np.testing.assert_allclose(forward, reversed_segments, atol=1e-4)


    def test_baseline_geometry_rejects_extreme_off_center_candidate(self):
        off_center = np.asarray([
            [10, 650],
            [900, 650],
            [700, 100],
            [10, 100],
        ], dtype=np.float32)
        metrics = _baseline_geometry_metrics(off_center, 1280, 720)
        self.assertFalse(metrics["plausible"])
        self.assertFalse(metrics["centered_enough"])
        self.assertGreater(metrics["center_offset_ratio"], 0.18)


    def test_high_resolution_court_samples_are_downscaled_and_rescaled(self):
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        resized_quad = np.asarray(
            [[100, 500], [1180, 500], [1000, 80], [300, 80]],
            dtype=np.float32,
        )
        observed_shapes = []

        class FakeCapture:
            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    cv2.CAP_PROP_FRAME_COUNT: 1.0,
                    cv2.CAP_PROP_FRAME_WIDTH: 2560.0,
                    cv2.CAP_PROP_FRAME_HEIGHT: 1440.0,
                    cv2.CAP_PROP_FPS: 30.0,
                }.get(prop, 0.0)

            def set(self, _prop, _value):
                return True

            def read(self):
                return True, frame.copy()

            def release(self):
                pass

        def detect_sample(sample):
            observed_shapes.append(sample.shape[:2])
            return CourtDetection(
                points=resized_quad.copy(),
                confidence=0.7,
                method="test downscaled geometry",
                diagnostics={},
            )

        with (
            patch("rallyiq.court_detection.cv2.VideoCapture", return_value=FakeCapture()),
            patch("rallyiq.court_detection.detect_court_in_frame", side_effect=detect_sample),
        ):
            result = detect_court_in_video("4k-synthetic.mp4", max_frames=1)

        self.assertIsNotNone(result)
        self.assertEqual(observed_shapes, [(720, 1280)])
        np.testing.assert_allclose(
            result.points,
            resized_quad * np.asarray([2.0, 2.0], dtype=np.float32),
            atol=1e-5,
        )
        self.assertEqual(result.diagnostics["sampled_max_dimension_px"], 1280)

    def test_metadata_free_video_uses_deterministic_stream_sampling(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        points = np.asarray(
            [[210, 650], [1070, 650], [790, 90], [490, 90]],
            dtype=np.float32,
        )

        class FakeCapture:
            def __init__(self):
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                return {
                    cv2.CAP_PROP_FRAME_COUNT: 0.0,
                    cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
                    cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
                    cv2.CAP_PROP_FPS: 30.0,
                }.get(prop, 0.0)

            def read(self):
                if self.index >= 12:
                    return False, None
                self.index += 1
                return True, frame.copy()

            def release(self):
                self.released = True

        capture = FakeCapture()
        with (
            patch("rallyiq.court_detection.cv2.VideoCapture", return_value=capture),
            patch(
                "rallyiq.court_detection.detect_court_in_frame",
                side_effect=lambda _frame: CourtDetection(
                    points=points.copy(),
                    confidence=0.65,
                    method="test geometry",
                    diagnostics={},
                ),
            ),
        ):
            result = detect_court_in_video("metadata-free.mp4", max_frames=4)

        self.assertIsNotNone(result)
        self.assertEqual(result.diagnostics["sampling_mode"], "deterministic_stream_reservoir")
        self.assertEqual(result.diagnostics["decoded_frame_count"], 12)
        self.assertEqual(result.diagnostics["sampled_frame_count"], 4)
        self.assertTrue(capture.released)

    def test_court_detection_rejects_invalid_sample_count(self):
        with self.assertRaises(ValueError):
            detect_court_in_video("unused.mp4", max_frames=0)

    def test_court_checkpoint_loader_uses_weights_only(self):
        class SafeTorch:
            def __init__(self):
                self.calls = []

            def load(self, path, map_location=None, weights_only=None):
                self.calls.append((path, map_location, weights_only))
                return {"state_dict": {"weight": np.zeros((1,), dtype=np.float32)}}

        torch = SafeTorch()
        result = load_court_checkpoint_safely(torch, "court.pt")
        self.assertIn("state_dict", result)
        self.assertEqual(torch.calls, [("court.pt", "cpu", True)])

    def test_court_checkpoint_loader_never_retries_unrestricted(self):
        class OldTorch:
            def __init__(self):
                self.calls = 0

            def load(self, path, map_location=None, weights_only=None):
                self.calls += 1
                self.asserted_weights_only = weights_only
                raise TypeError("weights_only is unsupported")

        torch = OldTorch()
        with self.assertRaisesRegex(RuntimeError, "safe weights-only"):
            load_court_checkpoint_safely(torch, "court.pt")
        self.assertEqual(torch.calls, 1)
        self.assertTrue(torch.asserted_weights_only)



if __name__ == "__main__":
    unittest.main()
