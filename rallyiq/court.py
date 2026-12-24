"""Court calibration and pixel-to-court coordinate mapping."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np


COURT_WIDTH_M = 8.23       # singles court width
COURT_LENGTH_M = 23.77
NET_Y_M = COURT_LENGTH_M / 2.0


@dataclass
class CourtMapper:
    """Perspective transform from image pixels to a singles-court plane.

    `image_points` must be ordered as viewed by the camera:
      1. near-left baseline/sideline intersection
      2. near-right baseline/sideline intersection
      3. far-right baseline/sideline intersection
      4. far-left baseline/sideline intersection

    The four points should mark the *singles* court corners.
    """

    image_points: Iterable[Iterable[float]]

    def __post_init__(self) -> None:
        points = np.asarray(list(self.image_points), dtype=np.float32)
        if points.shape != (4, 2):
            raise ValueError("Court calibration requires exactly four (x, y) points.")
        if not np.isfinite(points).all():
            raise ValueError("Court calibration points must be finite numbers.")
        if abs(cv2.contourArea(points.reshape(-1, 1, 2))) < 100:
            raise ValueError("Court calibration points form an area that is too small.")

        destination = np.asarray(
            [
                [0.0, 0.0],
                [COURT_WIDTH_M, 0.0],
                [COURT_WIDTH_M, COURT_LENGTH_M],
                [0.0, COURT_LENGTH_M],
            ],
            dtype=np.float32,
        )
        self.image_points = points
        self.matrix = cv2.getPerspectiveTransform(points, destination)

    def to_court(self, point: tuple[float, float] | None) -> tuple[float, float] | None:
        if point is None:
            return None
        src = np.asarray([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(src, self.matrix)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def to_image(self, point: tuple[float, float]) -> tuple[float, float]:
        inverse = np.linalg.inv(self.matrix)
        src = np.asarray([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(src, inverse)[0, 0]
        return float(mapped[0]), float(mapped[1])

    @staticmethod
    def is_inside_singles_court(point: tuple[float, float] | None) -> bool:
        if point is None:
            return False
        x, y = point
        return 0.0 <= x <= COURT_WIDTH_M and 0.0 <= y <= COURT_LENGTH_M
