import unittest
import numpy as np

from rallyiq.tracknet import previous_frame_window


class TrackNetWindowTests(unittest.TestCase):
    def test_first_frame_is_repeated_to_fill_history(self):
        first = np.full((2, 2, 3), 1, dtype=np.uint8)
        window = previous_frame_window([], first, sequence=4)
        self.assertEqual(len(window), 4)
        self.assertTrue(all(frame is first for frame in window))

    def test_current_frame_is_not_included_in_its_own_history(self):
        first = np.full((2, 2, 3), 1, dtype=np.uint8)
        current = np.full((2, 2, 3), 2, dtype=np.uint8)
        window = previous_frame_window([first], current, sequence=4)
        self.assertEqual(len(window), 4)
        self.assertTrue(all(frame is not current for frame in window))
        self.assertTrue(all(frame is first for frame in window))

    def test_full_history_preserves_four_preceding_frames_in_order(self):
        history = [np.full((1,), value, dtype=np.uint8) for value in range(4)]
        current = np.full((1,), 4, dtype=np.uint8)
        window = previous_frame_window(history, current, sequence=4)
        self.assertEqual([int(frame[0]) for frame in window], [0, 1, 2, 3])
        self.assertFalse(any(frame is current for frame in window))


if __name__ == "__main__":
    unittest.main()