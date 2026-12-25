"""YOLO-based person and tennis-ball detection."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BoxDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def foot(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, self.y2)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)


class YoloDetector:
    """Detect people and COCO's `sports ball` class (class id 32).

    The first run downloads the selected Ultralytics checkpoint if it is not
    already cached. General-purpose COCO weights are a useful bootstrap, not a
    tennis-trained ball detector; ball recall will vary substantially by video.
    """

    PERSON_CLASS = 0
    SPORTS_BALL_CLASS = 32

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        confidence: float = 0.12,
        image_size: int = 960,
        device: str | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on installed extras
            raise RuntimeError(
                "Ultralytics is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        self.model = YOLO(weights)
        self.confidence = confidence
        self.image_size = image_size
        self.device = device

    def detect(self, frame, include_ball: bool = True, include_players: bool = True):
        classes = []
        if include_players:
            classes.append(self.PERSON_CLASS)
        if include_ball:
            classes.append(self.SPORTS_BALL_CLASS)
        if not classes:
            return [], []
        results = self.model.predict(
            source=frame,
            classes=classes,
            conf=self.confidence,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        people: list[BoxDetection] = []
        balls: list[BoxDetection] = []
        if not results:
            return people, balls

        boxes = results[0].boxes
        if boxes is None:
            return people, balls

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        for coords, confidence, class_id in zip(xyxy, confs, classes):
            x1, y1, x2, y2 = (float(value) for value in coords)
            det = BoxDetection(x1, y1, x2, y2, float(confidence), int(class_id))
            if class_id == self.PERSON_CLASS:
                people.append(det)
            elif class_id == self.SPORTS_BALL_CLASS:
                balls.append(det)
        return people, balls
