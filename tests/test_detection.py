import unittest

import numpy as np

from rallyiq.detection import YoloDetector


class _Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _Boxes:
    def __init__(self, requested_classes=None):
        xyxy = np.asarray([[10, 10, 30, 50], [100, 100, 110, 110]])
        conf = np.asarray([0.9, 0.8])
        cls = np.asarray([0, 32])
        if requested_classes is not None:
            mask = np.isin(cls, requested_classes)
            xyxy, conf, cls = xyxy[mask], conf[mask], cls[mask]
        self.xyxy = _Tensor(xyxy)
        self.conf = _Tensor(conf)
        self.cls = _Tensor(cls)


class _Result:
    def __init__(self, requested_classes=None):
        self.boxes = _Boxes(requested_classes)


class _FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [_Result(kwargs.get("classes"))]


class DetectionSelectionTests(unittest.TestCase):
    def setUp(self):
        self.detector = YoloDetector.__new__(YoloDetector)
        self.detector.model = _FakeModel()
        self.detector.confidence = 0.1
        self.detector.image_size = 640
        self.detector.device = "cpu"

    def test_default_detects_people_and_ball_in_one_call(self):
        people, balls = self.detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))
        self.assertEqual(len(people), 1)
        self.assertEqual(len(balls), 1)
        self.assertEqual(self.detector.model.calls[0]["classes"], [0, 32])

    def test_skip_players_keeps_ball_fallback_enabled(self):
        people, balls = self.detector.detect(
            np.zeros((20, 20, 3), dtype=np.uint8),
            include_ball=True,
            include_players=False,
        )
        self.assertEqual(people, [])
        self.assertEqual(len(balls), 1)
        self.assertEqual(self.detector.model.calls[0]["classes"], [32])

    def test_tracknet_player_only_pass_excludes_coco_ball(self):
        people, balls = self.detector.detect(
            np.zeros((20, 20, 3), dtype=np.uint8),
            include_ball=False,
            include_players=True,
        )
        self.assertEqual(len(people), 1)
        self.assertEqual(balls, [])
        self.assertEqual(self.detector.model.calls[0]["classes"], [0])

    def test_no_requested_classes_skips_model_forward(self):
        people, balls = self.detector.detect(
            np.zeros((20, 20, 3), dtype=np.uint8),
            include_ball=False,
            include_players=False,
        )
        self.assertEqual(people, [])
        self.assertEqual(balls, [])
        self.assertEqual(self.detector.model.calls, [])


if __name__ == "__main__":
    unittest.main()
