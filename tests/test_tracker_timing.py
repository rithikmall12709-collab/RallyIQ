import unittest

from rallyiq.tracking import max_update_gap_for_seconds


class TrackerTimingTests(unittest.TestCase):
    def test_grace_period_converts_to_sample_update_steps(self):
        self.assertEqual(max_update_gap_for_seconds(4.0, 0.8), 3)
        self.assertEqual(max_update_gap_for_seconds(12.0, 0.8), 10)
        self.assertEqual(max_update_gap_for_seconds(24.0, 0.8), 19)

    def test_minimum_update_floor_is_respected(self):
        self.assertEqual(max_update_gap_for_seconds(4.0, 0.1, minimum_updates=3), 3)

    def test_invalid_fps_and_grace_period_are_rejected(self):
        for fps in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(fps=fps):
                with self.assertRaises(ValueError):
                    max_update_gap_for_seconds(fps, 0.8)
        for grace in (0.0, -0.1, float("nan"), float("inf")):
            with self.subTest(grace=grace):
                with self.assertRaises(ValueError):
                    max_update_gap_for_seconds(12.0, grace)

    def test_minimum_updates_must_be_positive(self):
        with self.assertRaises(ValueError):
            max_update_gap_for_seconds(12.0, 0.8, minimum_updates=0)


if __name__ == "__main__":
    unittest.main()
