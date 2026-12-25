import unittest

from scripts.live_camera import estimate_image_velocity


class LiveCameraTests(unittest.TestCase):
    def test_estimates_apparent_velocity_from_timestamps(self):
        history = [
            (0.0, 0.0, 100.0),
            (0.1, 10.0, 100.0),
            (0.2, 20.0, 100.0),
            (0.3, 30.0, 100.0),
        ]
        speed, direction, velocity = estimate_image_velocity(__import__('collections').deque(history, maxlen=12))
        self.assertAlmostEqual(speed, 100.0, places=5)
        self.assertAlmostEqual(direction, 0.0, places=5)
        self.assertAlmostEqual(velocity[0], 100.0, places=5)
        self.assertAlmostEqual(velocity[1], 0.0, places=5)

    def test_waits_for_sufficient_history(self):
        from collections import deque
        self.assertEqual(estimate_image_velocity(deque([(0.0, 1.0, 1.0), (0.1, 2.0, 2.0)])), (None, None, None))


if __name__ == '__main__':
    unittest.main()