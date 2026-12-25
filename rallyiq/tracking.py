"""Lightweight detection association for MVP player and ball tracks."""
from __future__ import annotations

import math
from collections import deque

from .detection import BoxDetection


def max_update_gap_for_seconds(
    sample_fps: float,
    grace_seconds: float,
    minimum_updates: int = 1,
) -> int:
    """Convert a wall-clock grace interval into allowed missed updates.

    Trackers expire on the first update where missed > max_missed. Flooring
    the interval makes expiry occur on the first sampled update after the
    requested grace period, rather than rounding the grace upward.
    """
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Sample FPS must be finite and positive.")
    if not math.isfinite(grace_seconds) or grace_seconds <= 0:
        raise ValueError("Grace interval must be finite and positive.")
    if minimum_updates < 1:
        raise ValueError("Minimum tracker updates must be at least one.")
    return max(int(minimum_updates), int(math.floor(sample_fps * grace_seconds)))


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
    """Associate ball detections using a gap-aware constant-velocity prior.

    Each call advances the tracker's time base by one update step. Callers may
    update at source-frame rate or at a selected analysis cadence; choose
    max_prediction_gap in that same update-step time base. Missing observations
    are retained as None, and stale constant-velocity priors are discarded.
    """

    def __init__(self, max_prediction_gap: int = 8) -> None:
        if isinstance(max_prediction_gap, bool) or not isinstance(max_prediction_gap, int) or max_prediction_gap < 1:
            raise ValueError("Maximum ball-prediction gap must be a positive integer.")
        self.max_prediction_gap = max_prediction_gap
        # Retain only the recent prediction window plus two observations for
        # velocity estimation. Global frame indices preserve elapsed timing,
        # while memory and per-update work remain bounded for long matches.
        self.history: deque[tuple[int, tuple[float, float] | None]] = deque(
            maxlen=self.max_prediction_gap + 2
        )
        self.frame_index = 0

    def update(self, detections: list[BoxDetection], frame_diagonal: float):
        current_frame = self.frame_index
        self.frame_index += 1

        if not detections:
            self.history.append((current_frame, None))
            return None

        observations = [item for item in self.history if item[1] is not None]
        candidates = [(det.center, det.confidence) for det in detections]
        if not observations:
            selected = max(candidates, key=lambda item: item[1])[0]
            self.history.append((current_frame, selected))
            return selected

        previous_index, previous = observations[-1]
        elapsed = max(1, current_frame - previous_index)
        earlier = observations[-2] if len(observations) >= 2 else None

        if elapsed > self.max_prediction_gap:
            # The old path is too stale to be a meaningful prior. Reset
            # association to the strongest current detector observation.
            selected = max(candidates, key=lambda item: item[1])[0]
            self.history.append((current_frame, selected))
            return selected

        if earlier is None:
            velocity = (0.0, 0.0)
        else:
            earlier_index, earlier_point = earlier
            elapsed_between_observations = max(1, previous_index - earlier_index)
            velocity = (
                (previous[0] - earlier_point[0]) / elapsed_between_observations,
                (previous[1] - earlier_point[1]) / elapsed_between_observations,
            )

        predicted = (
            previous[0] + velocity[0] * elapsed,
            previous[1] + velocity[1] * elapsed,
        )

        base_gate = max(150.0, frame_diagonal * 0.15)
        gate = base_gate * min(1.8, 1.0 + 0.12 * max(0, elapsed - 1))
        ranked = sorted(
            candidates,
            key=lambda item: math.dist(item[0], predicted) - 35.0 * item[1],
        )
        selected = ranked[0][0]
        if math.dist(selected, predicted) > gate:
            selected = max(candidates, key=lambda item: item[1])[0]

        self.history.append((current_frame, selected))
        return selected
