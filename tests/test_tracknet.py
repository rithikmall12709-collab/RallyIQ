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


    def test_resized_batch_maps_heatmaps_to_original_video_coordinates(self):
        from contextlib import nullcontext

        class FakeTensor:
            def __init__(self, array):
                self.array = np.asarray(array)

            def to(self, _device):
                return self

            def contiguous(self, memory_format=None):
                self.memory_format = memory_format
                return self

            def __getitem__(self, item):
                return FakeTensor(self.array[item])

            def float(self):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.array

        class FakeTorch:
            channels_last = "channels_last"

            @staticmethod
            def from_numpy(array):
                return FakeTensor(array)

            @staticmethod
            def inference_mode():
                return nullcontext()

        class FakeModel:
            def __call__(self, tensor):
                self.last_input_memory_format = getattr(tensor, "memory_format", None)
                batch = tensor.array.shape[0]
                heatmaps = np.zeros((batch, 1, 288, 512), dtype=np.float32)
                for index in range(batch):
                    x = 40 + index * 30
                    heatmaps[index, 0, 80:90, x:x + 10] = 0.9
                return FakeTensor(heatmaps)

        from rallyiq.tracknet import TrackNetBallDetector

        detector = TrackNetBallDetector.__new__(TrackNetBallDetector)
        detector.torch = FakeTorch
        detector.device = "cpu"
        detector.model = FakeModel()
        detector.width = 512
        detector.height = 288
        detector.sequence = 4
        detector.threshold = 0.5
        detector.channels_last = True

        frame = np.zeros((288, 512, 3), dtype=np.uint8)
        windows = [[frame, frame, frame, frame] for _ in range(3)]
        predictions = detector._predict_resized_batch(
            windows,
            np.zeros((288, 512, 3), dtype=np.uint8),
            output_width=1920,
            output_height=1080,
        )
        self.assertEqual(len(predictions), 3)
        self.assertEqual(detector.model.last_input_memory_format, "channels_last")
        self.assertAlmostEqual(predictions[0][0], 45 * 3.75, places=4)
        self.assertAlmostEqual(predictions[1][0], 75 * 3.75, places=4)
        self.assertAlmostEqual(predictions[2][0], 105 * 3.75, places=4)
        self.assertAlmostEqual(predictions[0][1], 85 * 3.75, places=4)
        self.assertAlmostEqual(predictions[0][2], 0.9, places=5)
        self.assertAlmostEqual(predictions[0][3], 10 * 3.75, places=4)

    def test_predict_video_runs_only_selected_frames_and_keeps_original_indices(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        import cv2

        class FakeTensor:
            def __init__(self, array):
                self.array = np.asarray(array)

            def to(self, _device):
                return self

            def __getitem__(self, item):
                return FakeTensor(self.array[item])

            def float(self):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.array

        class FakeTorch:
            @staticmethod
            def from_numpy(array):
                return FakeTensor(array)

            @staticmethod
            def inference_mode():
                return nullcontext()

        class FakeModel:
            def __call__(self, tensor):
                batch = tensor.array.shape[0]
                heatmaps = np.zeros((batch, 1, 288, 512), dtype=np.float32)
                heatmaps[:, 0, 80:90, 240:250] = 0.9
                return FakeTensor(heatmaps)

        frames = [
            np.full((32, 64, 3), value, dtype=np.uint8)
            for value in range(9)
        ]

        class FakeCapture:
            def __init__(self):
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 64
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 32
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return len(frames)
                return 25.0

            def read(self):
                if self.index >= len(frames):
                    return False, None
                frame = frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                self.released = True

        from rallyiq.tracknet import TrackNetBallDetector

        detector = TrackNetBallDetector.__new__(TrackNetBallDetector)
        detector.torch = FakeTorch
        detector.device = "cpu"
        detector.model = FakeModel()
        detector.width = 512
        detector.height = 288
        detector.sequence = 4
        detector.threshold = 0.5
        capture = FakeCapture()
        progress = []

        with patch("rallyiq.tracknet.cv2.VideoCapture", return_value=capture):
            predictions = detector.predict_video(
                "synthetic.mp4",
                np.zeros((32, 64, 3), dtype=np.uint8),
                batch_size=2,
                target_frame_indices={0, 4, 8},
                progress_callback=lambda fraction, count: progress.append((fraction, count)),
            )

        self.assertEqual(len(predictions), 9)
        self.assertTrue(all(predictions[index] is not None for index in (0, 4, 8)))
        self.assertTrue(all(predictions[index] is None for index in (1, 2, 3, 5, 6, 7)))
        self.assertTrue(capture.released)
        self.assertEqual([count for _, count in progress], [2, 3])
        fractions = [fraction for fraction, _ in progress]
        self.assertEqual(fractions, sorted(fractions))
        self.assertAlmostEqual(fractions[-1], 0.5, places=6)


    def test_predict_video_uses_timestamp_selection_without_frame_count_metadata(self):
        from contextlib import nullcontext
        from unittest.mock import patch
        import cv2

        class FakeTensor:
            def __init__(self, array):
                self.array = np.asarray(array)

            def to(self, _device):
                return self

            def __getitem__(self, item):
                return FakeTensor(self.array[item])

            def float(self):
                return self

            def detach(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.array

        class FakeTorch:
            @staticmethod
            def from_numpy(array):
                return FakeTensor(array)

            @staticmethod
            def inference_mode():
                return nullcontext()

        class FakeModel:
            def __call__(self, tensor):
                batch = tensor.array.shape[0]
                heatmaps = np.zeros((batch, 1, 288, 512), dtype=np.float32)
                heatmaps[:, 0, 80:90, 240:250] = 0.9
                return FakeTensor(heatmaps)

        frames = [np.full((32, 64, 3), value, dtype=np.uint8) for value in range(9)]

        class FakeCapture:
            def __init__(self):
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 64
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 32
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return 0
                return 0

            def read(self):
                if self.index >= len(frames):
                    return False, None
                frame = frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                self.released = True

        from rallyiq.tracknet import TrackNetBallDetector

        detector = TrackNetBallDetector.__new__(TrackNetBallDetector)
        detector.torch = FakeTorch
        detector.device = "cpu"
        detector.model = FakeModel()
        detector.width = 512
        detector.height = 288
        detector.sequence = 4
        detector.threshold = 0.5
        capture = FakeCapture()
        progress = []

        with patch("rallyiq.tracknet.cv2.VideoCapture", return_value=capture):
            predictions = detector.predict_video(
                "synthetic-no-frame-count.mp4",
                np.zeros((32, 64, 3), dtype=np.uint8),
                batch_size=2,
                target_sample_fps=2.0,
                source_fps=4.0,
                progress_callback=lambda fraction, count: progress.append((fraction, count)),
            )

        self.assertEqual(len(predictions), 9)
        selected = [0, 2, 4, 6, 8]
        self.assertEqual(detector.last_inference_frame_indices, selected)
        self.assertTrue(all(predictions[index] is not None for index in selected))
        self.assertTrue(all(predictions[index] is None for index in set(range(9)) - set(selected)))
        self.assertEqual(detector.last_decoded_frame_count, 9)
        self.assertEqual(progress[-1], (0.5, 5))
        self.assertTrue(capture.released)

    def test_median_background_reopens_video_when_random_seeking_fails(self):
        from unittest.mock import patch
        import cv2
        from rallyiq.tracknet import compute_median_background

        frames = [
            np.full((32, 64, 3), value, dtype=np.uint8)
            for value in (10, 20, 30, 40)
        ]

        class FakeCapture:
            def __init__(self, seek_supported):
                self.seek_supported = seek_supported
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return len(frames)
                return 0

            def set(self, prop, value):
                return self.seek_supported

            def read(self):
                if self.index >= len(frames):
                    return False, None
                frame = frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                self.released = True

        first = FakeCapture(seek_supported=False)
        reopened = FakeCapture(seek_supported=True)
        with patch(
            "rallyiq.tracknet.cv2.VideoCapture",
            side_effect=[first, reopened],
        ):
            background = compute_median_background("no-seek.mp4", max_samples=4)

        self.assertEqual(tuple(background[100, 100]), (25, 25, 25))
        self.assertTrue(first.released)
        self.assertTrue(reopened.released)

    def test_median_background_streams_when_frame_count_is_unavailable(self):
        from unittest.mock import patch
        import cv2
        from rallyiq.tracknet import compute_median_background

        frames = [
            np.full((32, 64, 3), value, dtype=np.uint8)
            for value in (10, 20, 30, 40)
        ]

        class FakeCapture:
            def __init__(self):
                self.index = 0
                self.released = False

            def isOpened(self):
                return True

            def get(self, prop):
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return 0
                return 0

            def read(self):
                if self.index >= len(frames):
                    return False, None
                frame = frames[self.index]
                self.index += 1
                return True, frame

            def release(self):
                self.released = True

        capture = FakeCapture()
        with patch("rallyiq.tracknet.cv2.VideoCapture", return_value=capture):
            background = compute_median_background("unknown-count.mp4", max_samples=4)

        self.assertEqual(background.shape, (288, 512, 3))
        self.assertEqual(tuple(background[100, 100]), (25, 25, 25))
        self.assertTrue(capture.released)



if __name__ == "__main__":
    unittest.main()