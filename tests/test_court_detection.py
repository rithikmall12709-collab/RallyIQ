import unittest

import cv2
import numpy as np

from rallyiq.court_detection import _intersect, detect_court_in_frame
from rallyiq.court_keypoints import court_quad_from_keypoints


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

if __name__ == "__main__":
    unittest.main()
