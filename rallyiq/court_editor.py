"""Geometry helpers for RallyIQ's draggable four-corner court editor."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np


# The fill colours identify each handle when Fabric.js sends its scene back.
# Additional points created accidentally by the drawing tool are ignored.
COURT_CORNER_NAMES = (
    "Near-left",
    "Near-right",
    "Far-right",
    "Far-left",
)
COURT_CORNER_COLORS = (
    "#f59e0b",
    "#38bdf8",
    "#f472b6",
    "#a78bfa",
)
FABRIC_VERSION = "7.4.0"


def _validated_dimensions(image_width: int, image_height: int, canvas_width: int, canvas_height: int) -> None:
    dimensions = (image_width, image_height, canvas_width, canvas_height)
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in dimensions):
        raise ValueError("Image and canvas dimensions must be positive integers.")


def build_court_editor_drawing(
    image_points: Iterable[Iterable[float]],
    *,
    image_width: int,
    image_height: int,
    canvas_width: int,
    canvas_height: int,
    radius: float = 16.0,
) -> dict[str, Any]:
    """Create four locked-size, draggable Fabric.js circle handles."""
    _validated_dimensions(image_width, image_height, canvas_width, canvas_height)
    points = np.asarray(list(image_points), dtype=np.float64)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("The court editor requires four finite (x, y) points.")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Handle radius must be positive and finite.")

    scale_x = canvas_width / float(image_width)
    scale_y = canvas_height / float(image_height)
    objects = []
    for (x, y), color in zip(points, COURT_CORNER_COLORS):
        center_x = float(x) * scale_x
        center_y = float(y) * scale_y
        objects.append(
            {
                "type": "Circle",
                "version": FABRIC_VERSION,
                "originX": "left",
                "originY": "top",
                "left": center_x - radius,
                "top": center_y - radius,
                "width": radius * 2.0,
                "height": radius * 2.0,
                "radius": float(radius),
                "startAngle": 0.0,
                "endAngle": 6.283185307179586,
                "fill": color,
                "stroke": "#FFFFFF",
                "strokeWidth": 3.0,
                "strokeUniform": True,
                "scaleX": 1.0,
                "scaleY": 1.0,
                "angle": 0.0,
                "opacity": 0.98,
                "selectable": True,
                "evented": True,
                "hasControls": False,
                "lockScalingX": True,
                "lockScalingY": True,
                "lockRotation": True,
                "lockSkewingX": True,
                "lockSkewingY": True,
            }
        )
    return {"version": FABRIC_VERSION, "objects": objects}


def extract_court_editor_points(
    drawing: dict[str, Any] | None,
    *,
    image_width: int,
    image_height: int,
    canvas_width: int,
    canvas_height: int,
) -> np.ndarray | None:
    """Read the four colour-tagged circle centres and map them to source pixels.

    Returns None if any original handle is missing or ambiguous. Extra circles
    added by a click in point mode do not affect the four calibration corners.
    """
    _validated_dimensions(image_width, image_height, canvas_width, canvas_height)
    if not isinstance(drawing, dict):
        return None
    objects = drawing.get("objects")
    if not isinstance(objects, list):
        return None

    circle_objects = [
        obj for obj in objects
        if isinstance(obj, dict) and str(obj.get("type", "")).lower() == "circle"
    ]
    points = []
    for color in COURT_CORNER_COLORS:
        matches = [obj for obj in circle_objects if str(obj.get("fill", "")).lower() == color]
        if len(matches) != 1:
            return None
        obj = matches[0]
        try:
            left = float(obj["left"])
            top = float(obj["top"])
            radius = float(obj["radius"])
            scale_x = float(obj.get("scaleX", 1.0))
            scale_y = float(obj.get("scaleY", 1.0))
            origin_x = str(obj.get("originX", "left")).lower()
            origin_y = str(obj.get("originY", "top")).lower()
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isfinite([left, top, radius, scale_x, scale_y]).all() or radius <= 0:
            return None

        if origin_x == "center":
            center_x = left
        elif origin_x == "right":
            center_x = left - radius * scale_x
        else:
            center_x = left + radius * scale_x
        if origin_y == "center":
            center_y = top
        elif origin_y == "bottom":
            center_y = top - radius * scale_y
        else:
            center_y = top + radius * scale_y

        image_x = center_x * image_width / float(canvas_width)
        image_y = center_y * image_height / float(canvas_height)
        points.append(
            [
                float(np.clip(image_x, 0.0, image_width - 1.0)),
                float(np.clip(image_y, 0.0, image_height - 1.0)),
            ]
        )
    return np.asarray(points, dtype=np.float32)
