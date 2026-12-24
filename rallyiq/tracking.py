"""Lightweight detection association for MVP player and ball tracks."""
from __future__ import annotations

import math

from .detection import BoxDetection


class PlayerTracker:
    """Greedy distance-based tracking; IDs are local to one video."""

    def __init__(self, max_missed: int = 24) -> None:
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: dict[int, dict] = {}

    def update(self, detections: list[BoxDetection], frame_diagonal: float) -> dict[int, dict]:
        gate = max(90.0, frame_diagonal * 0.10)
        pairs: list[tuple[float, int, int]] = []
        active_ids = list(self.tracks)
        for track_id in active_ids:
            track = self.tracks[track_id]
            old = track["center"]
            velocity = track.get("velocity", (0.0, 0.0))
            elapsed = track.get("missed", 0) + 1
            predicted = (old[0] + velocity[0] * elapsed, old[1] + velocity[1] * elapsed)
            for det_index, det in enumerate(detections):
                new = det.center
                distance = math.dist(predicted, new)
                if distance <= gate:
                    pairs.append((distance, track_id, det_index))

        pairs.sort(key=lambda item: item[0])
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, track_id, det_index in pairs:
            if track_id in matched_tracks or det_index in matched_detections:
                continue
            self._set_track(track_id, detections[det_index])
            matched_tracks.add(track_id)
            matched_detections.add(det_index)

        for track_id in list(self.tracks):
            if track_id not in matched_tracks:
                self.tracks[track_id]["missed"] += 1
                if self.tracks[track_id]["missed"] > self.max_missed:
                    del self.tracks[track_id]

        for det_index, det in enumerate(detections):
            if det_index not in matched_detections:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = {}
                self._set_track(track_id, det)

        return {
            track_id: {
                "bbox": tuple(track["bbox"]),
                "center": tuple(track["center"]),
                "foot": tuple(track["foot"]),
            }
            for track_id, track in self.tracks.items()
            if track["missed"] == 0
        }

    def _set_track(self, track_id: int, detection: BoxDetection) -> None:
        previous = self.tracks.get(track_id)
        center = detection.center
        if previous is None or "center" not in previous:
            velocity = (0.0, 0.0)
        else:
            elapsed = previous.get("missed", 0) + 1
            measured = (
                (center[0] - previous["center"][0]) / elapsed,
                (center[1] - previous["center"][1]) / elapsed,
            )
            old_velocity = previous.get("velocity", (0.0, 0.0))
            velocity = (
                0.5 * old_velocity[0] + 0.5 * measured[0],
                0.5 * old_velocity[1] + 0.5 * measured[1],
            )
        self.tracks[track_id] = {
            "bbox": (detection.x1, detection.y1, detection.x2, detection.y2),
            "center": center,
            "foot": detection.foot,
            "velocity": velocity,
            "missed": 0,
        }


class BallTracker:
    """Associate ball detections to a single trajectory using a velocity prior."""

    def __init__(self) -> None:
        self.history: list[tuple[float, float] | None] = []

    def update(self, detections: list[BoxDetection], frame_diagonal: float):
        if not detections:
            self.history.append(None)
            return None

        candidates = [(det.center, det.confidence) for det in detections]
        previous = next((point for point in reversed(self.history) if point is not None), None)
        if previous is None:
            selected = max(candidates, key=lambda item: item[1])[0]
        else:
            earlier = next(
                (point for point in reversed(self.history[:-1]) if point is not None), None
            ) if len(self.history) > 1 else None
            if earlier is None:
                predicted = previous
            else:
                predicted = (
                    previous[0] + (previous[0] - earlier[0]),
                    previous[1] + (previous[1] - earlier[1]),
                )
            gate = max(150.0, frame_diagonal * 0.15)
            ranked = sorted(
                candidates,
                key=lambda item: math.dist(item[0], predicted) - 35.0 * item[1],
            )
            selected = ranked[0][0]
            if math.dist(selected, predicted) > gate:
                selected = max(candidates, key=lambda item: item[1])[0]

        self.history.append(selected)
        return selected
