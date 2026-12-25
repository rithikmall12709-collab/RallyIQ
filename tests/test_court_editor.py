"""Tests for the draggable court-calibration editor."""
import unittest

import numpy as np

from rallyiq.court_editor import (
    COURT_CORNER_COLORS,
    build_court_editor_drawing,
    extract_court_editor_points,
)


class CourtEditorTests(unittest.TestCase):
    def setUp(self):
        self.points = np.asarray(
            [(100.0, 900.0), (900.0, 900.0), (700.0, 100.0), (300.0, 100.0)],
            dtype=np.float32,
        )

    def test_builds_four_distinct_draggable_locked_size_handles(self):
        drawing = build_court_editor_drawing(
            self.points,
            image_width=1000,
            image_height=1000,
            canvas_width=800,
            canvas_height=800,
        )
        self.assertEqual(drawing["version"], "7.4.0")
        self.assertEqual(len(drawing["objects"]), 4)
        self.assertEqual(
            [obj["fill"] for obj in drawing["objects"]],
            list(COURT_CORNER_COLORS),
        )
        for obj in drawing["objects"]:
            self.assertEqual(obj["type"], "Circle")
            self.assertTrue(obj["selectable"])
            self.assertTrue(obj["lockScalingX"])
            self.assertTrue(obj["lockScalingY"])
            self.assertTrue(obj["lockRotation"])

    def test_extracts_dragged_points_and_scales_to_source_frame(self):
        drawing = build_court_editor_drawing(
            self.points,
            image_width=1920,
            image_height=1080,
            canvas_width=1280,
            canvas_height=720,
        )
        drawing["objects"][1]["left"] = 610.0
        drawing["objects"][1]["top"] = 580.0
        result = extract_court_editor_points(
            drawing,
            image_width=1920,
            image_height=1080,
            canvas_width=1280,
            canvas_height=720,
        )
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[1, 0], (610.0 + 16.0) * 1.5, places=4)
        self.assertAlmostEqual(result[1, 1], (580.0 + 16.0) * 1.5, places=4)

    def test_ignores_extra_click_points_that_are_not_corner_colours(self):
        drawing = build_court_editor_drawing(
            self.points,
            image_width=1000,
            image_height=1000,
            canvas_width=1000,
            canvas_height=1000,
        )
        extra = dict(drawing["objects"][0])
        extra["fill"] = "#ffffff"
        drawing["objects"].append(extra)
        result = extract_court_editor_points(
            drawing,
            image_width=1000,
            image_height=1000,
            canvas_width=1000,
            canvas_height=1000,
        )
        np.testing.assert_allclose(result, self.points, atol=1e-5)

    def test_missing_or_duplicated_corner_handle_is_rejected(self):
        drawing = build_court_editor_drawing(
            self.points,
            image_width=1000,
            image_height=1000,
            canvas_width=1000,
            canvas_height=1000,
        )
        drawing["objects"].pop(2)
        self.assertIsNone(
            extract_court_editor_points(
                drawing,
                image_width=1000,
                image_height=1000,
                canvas_width=1000,
                canvas_height=1000,
            )
        )

        drawing = build_court_editor_drawing(
            self.points,
            image_width=1000,
            image_height=1000,
            canvas_width=1000,
            canvas_height=1000,
        )
        drawing["objects"].append(dict(drawing["objects"][0]))
        self.assertIsNone(
            extract_court_editor_points(
                drawing,
                image_width=1000,
                image_height=1000,
                canvas_width=1000,
                canvas_height=1000,
            )
        )

    def test_rejects_bad_dimensions_and_corner_arrays(self):
        with self.assertRaises(ValueError):
            build_court_editor_drawing(
                self.points,
                image_width=0,
                image_height=1000,
                canvas_width=1000,
                canvas_height=1000,
            )
        with self.assertRaises(ValueError):
            build_court_editor_drawing(
                [(1, 2), (3, 4), (5, 6)],
                image_width=1000,
                image_height=1000,
                canvas_width=1000,
                canvas_height=1000,
            )


if __name__ == "__main__":
    unittest.main()
