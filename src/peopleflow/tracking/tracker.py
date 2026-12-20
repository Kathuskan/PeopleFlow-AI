"""Multi-object person tracking module using Ultralytics native ByteTrack (Phase 2)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers import BYTETracker
from ultralytics.utils import YAML, IterableSimpleNamespace
from ultralytics.utils.checks import check_yaml

from peopleflow.detection.detector import (
    PERSON_CLASS_ID,
    PERSON_CLASS_NAME,
    PersonDetection,
)

DEFAULT_TRACKER_CONFIG: str = "bytetrack.yaml"
DEFAULT_FRAME_SHAPE: tuple[int, int] = (1080, 1920)


class TrackerError(RuntimeError):
    """Base exception for person tracking errors."""


class TrackerConfigError(TrackerError):
    """Raised when ByteTrack configuration cannot be loaded or validated."""


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Configuration for Ultralytics' native ByteTrack tracker.

    By default, loads Ultralytics' built-in `bytetrack.yaml` without modifying its tuned
    parameters. Optional attributes allow explicit overrides when backed by test evidence.

    Attributes:
        config_path: Tracker YAML filename or filesystem path (default: `"bytetrack.yaml"`).
        track_high_thresh: Optional override for first-stage high-confidence match threshold.
        track_low_thresh: Optional override for second-stage low-confidence match threshold.
        new_track_thresh: Optional override for minimum score required to initialize a new track.
        track_buffer: Optional override for number of lost frames to retain a track before removal.
        match_thresh: Optional override for IoU/association cost threshold.
        fuse_score: Optional override for fusing detection confidence with IoU similarity.
    """

    config_path: Path | str = DEFAULT_TRACKER_CONFIG
    track_high_thresh: float | None = None
    track_low_thresh: float | None = None
    new_track_thresh: float | None = None
    track_buffer: int | None = None
    match_thresh: float | None = None
    fuse_score: bool | None = None

    def __post_init__(self) -> None:
        if not str(self.config_path).strip():
            raise ValueError("config_path must not be empty.")

        if self.track_high_thresh is not None and not (0.0 < self.track_high_thresh <= 1.0):
            raise ValueError(
                f"track_high_thresh must be in (0.0, 1.0], got {self.track_high_thresh}."
            )
        if self.track_low_thresh is not None and not (0.0 <= self.track_low_thresh <= 1.0):
            raise ValueError(
                f"track_low_thresh must be in [0.0, 1.0], got {self.track_low_thresh}."
            )
        if self.new_track_thresh is not None and not (0.0 < self.new_track_thresh <= 1.0):
            raise ValueError(
                f"new_track_thresh must be in (0.0, 1.0], got {self.new_track_thresh}."
            )
        if self.track_buffer is not None and self.track_buffer < 1:
            raise ValueError(f"track_buffer must be >= 1, got {self.track_buffer}.")
        if self.match_thresh is not None and not (0.0 < self.match_thresh <= 1.0):
            raise ValueError(f"match_thresh must be in (0.0, 1.0], got {self.match_thresh}.")

        if (
            self.track_low_thresh is not None
            and self.track_high_thresh is not None
            and self.track_low_thresh > self.track_high_thresh
        ):
            raise ValueError(
                f"track_low_thresh ({self.track_low_thresh}) must not exceed "
                f"track_high_thresh ({self.track_high_thresh})."
            )

    def load_ultralytics_args(self) -> IterableSimpleNamespace:
        """Load the ByteTrack YAML configuration and apply any explicit overrides.

        Returns:
            `IterableSimpleNamespace` compatible with `ultralytics.trackers.BYTETracker`.

        Raises:
            TrackerConfigError: If the YAML file cannot be resolved, parsed, or specifies
                a non-ByteTrack tracker backend.
        """
        try:
            resolved_yaml = check_yaml(str(self.config_path))
            raw_cfg = YAML.load(resolved_yaml)
        except Exception as exc:
            raise TrackerConfigError(
                f"Failed to load ByteTrack config '{self.config_path}': {exc}"
            ) from exc

        if not isinstance(raw_cfg, dict):
            raise TrackerConfigError(
                f"Invalid ByteTrack YAML content in '{self.config_path}': expected mapping."
            )

        overrides: dict[str, Any] = {
            "track_high_thresh": self.track_high_thresh,
            "track_low_thresh": self.track_low_thresh,
            "new_track_thresh": self.new_track_thresh,
            "track_buffer": self.track_buffer,
            "match_thresh": self.match_thresh,
            "fuse_score": self.fuse_score,
        }
        merged = dict(raw_cfg)
        for key, value in overrides.items():
            if value is not None:
                merged[key] = value

        tracker_type = merged.get("tracker_type")
        if tracker_type != "bytetrack":
            raise TrackerConfigError(
                f"Unsupported tracker_type '{tracker_type}'; expected 'bytetrack'."
            )

        low_thresh = float(merged["track_low_thresh"])
        high_thresh = float(merged["track_high_thresh"])
        if low_thresh > high_thresh:
            raise TrackerConfigError(
                f"track_low_thresh ({low_thresh}) cannot exceed track_high_thresh ({high_thresh})."
            )

        return IterableSimpleNamespace(**merged)


@dataclass(frozen=True, slots=True)
class TrackedPerson:
    """Single tracked person observation associated across video frames.

    Attributes:
        track_id: Persistent positive integer ID assigned by ByteTrack.
        bbox: Bounding box coordinates `(x1, y1, x2, y2)` in pixel space.
        confidence: Associated detection/tracking confidence score in `[0.0, 1.0]`.
        class_id: Detected class identifier (always 0 for person).
        class_name: Human-readable class label (always `"person"`).
    """

    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int = PERSON_CLASS_ID
    class_name: str = PERSON_CLASS_NAME

    def __post_init__(self) -> None:
        if self.track_id < 1:
            raise ValueError(f"track_id must be a positive integer >= 1, got {self.track_id}.")
        if len(self.bbox) != 4:
            raise ValueError("bbox must contain exactly four coordinates (x1, y1, x2, y2).")
        x1, y1, x2, y2 = self.bbox
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bounding box ordering: {self.bbox}.")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {self.confidence}.")
        if self.class_id != PERSON_CLASS_ID:
            raise ValueError(
                f"TrackedPerson only supports person class_id={PERSON_CLASS_ID}, "
                f"got {self.class_id}."
            )

    @property
    def int_bbox(self) -> tuple[int, int, int, int]:
        """Return rounded integer pixel coordinates `(x1, y1, x2, y2)` for drawing."""
        x1, y1, x2, y2 = self.bbox
        return (round(x1), round(y1), round(x2), round(y2))


class PersonTracker:
    """Stateful per-video person tracker backed by Ultralytics native `BYTETracker`."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        tracker_backend: Any | None = None,
    ) -> None:
        """Initialize a fresh ByteTrack person tracker.

        Args:
            config: Optional `TrackerConfig`. Defaults to Ultralytics' `bytetrack.yaml`.
            tracker_backend: Optional custom or mocked backend instance for isolated unit tests.

        Raises:
            TrackerConfigError: If loading or validating the ByteTrack configuration fails.
            TrackerError: If initializing the underlying `BYTETracker` fails.
        """
        self.config: TrackerConfig = config or TrackerConfig()
        self._args: IterableSimpleNamespace = self.config.load_ultralytics_args()
        self._custom_backend: bool = tracker_backend is not None

        if tracker_backend is not None:
            self._tracker = tracker_backend
        else:
            try:
                self._tracker = BYTETracker(self._args)
            except Exception as exc:
                raise TrackerError(f"Failed to initialize BYTETracker: {exc}") from exc

        self._observed_track_ids: set[int] = set()
        self._created_track_ids: set[int] = set()
        self._frames_updated: int = 0

    @property
    def observed_track_ids(self) -> tuple[int, ...]:
        """Return sorted distinct confirmed track IDs emitted so far in the current job."""
        return tuple(sorted(self._observed_track_ids))

    @property
    def unique_tracks_observed(self) -> int:
        """Return count of distinct confirmed track IDs emitted in the current job."""
        return len(self._observed_track_ids)

    @property
    def total_tracks_created(self) -> int:
        """Return total tracks allocated by ByteTrack (including unconfirmed tentative tracks)."""
        return len(self._created_track_ids)

    @property
    def frames_updated(self) -> int:
        """Return number of frames processed since initialization or last `reset()`."""
        return self._frames_updated

    def reset(self) -> None:
        """Reset all ByteTrack state and per-video statistics for a fresh video job."""
        self._observed_track_ids.clear()
        self._created_track_ids.clear()
        self._frames_updated = 0

        try:
            if self._custom_backend:
                self._tracker.reset()
            else:
                # Re-instantiate and reset so no track buffers, Kalman priors, or ID counters leak.
                self._tracker = BYTETracker(self._args)
        except Exception as exc:
            raise TrackerError(f"Failed to reset BYTETracker state: {exc}") from exc

    def update(
        self,
        detections: Sequence[PersonDetection],
        frame: np.ndarray | None = None,
        *,
        frame_shape: tuple[int, int] | None = None,
    ) -> list[TrackedPerson]:
        """Update ByteTrack with current-frame person detections and return active tracks.

        Even when `detections` is empty, ByteTrack's internal frame clock and Kalman filter
        predictions are stepped forward so lost tracks age and expire accurately.

        Args:
            detections: Current-frame detections (non-person items are ignored defensively).
            frame: Optional current BGR video frame `(height, width, 3)`.
            frame_shape: Optional explicit `(height, width)` when `frame` is omitted.

        Returns:
            List of active confirmed `TrackedPerson` instances for the current frame.

        Raises:
            ValueError: If `frame` or `frame_shape` has invalid dimensions.
            TrackerError: If the underlying ByteTrack update fails.
        """
        resolved_shape, clip_bounds = self._resolve_frame_shape(frame, frame_shape)

        eligible_detections = [
            det
            for det in detections
            if det.class_id == PERSON_CLASS_ID and det.class_name == PERSON_CLASS_NAME
        ]

        boxes_input = self._build_boxes(eligible_detections, resolved_shape)

        try:
            raw_tracks = self._tracker.update(boxes_input, img=frame)
        except Exception as exc:
            raise TrackerError(f"ByteTrack frame update failed: {exc}") from exc

        self._frames_updated += 1

        tracked_people: list[TrackedPerson] = []
        if raw_tracks is not None and len(raw_tracks) > 0:
            for row in raw_tracks:
                class_id = int(round(float(row[6])))
                if class_id != PERSON_CLASS_ID:
                    continue

                track_id = int(round(float(row[4])))
                if track_id < 1:
                    continue

                x1, y1, x2, y2 = (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                )
                if clip_bounds is not None:
                    frame_height, frame_width = clip_bounds
                    max_x = float(frame_width)
                    max_y = float(frame_height)
                    x1 = min(max(0.0, x1), max_x)
                    y1 = min(max(0.0, y1), max_y)
                    x2 = min(max(x1, x2), max_x)
                    y2 = min(max(y1, y2), max_y)
                else:
                    x2 = max(x1, x2)
                    y2 = max(y1, y2)

                confidence = min(1.0, max(0.0, float(row[5])))

                tracked_people.append(
                    TrackedPerson(
                        track_id=track_id,
                        bbox=(x1, y1, x2, y2),
                        confidence=confidence,
                        class_id=PERSON_CLASS_ID,
                        class_name=PERSON_CLASS_NAME,
                    )
                )
                self._observed_track_ids.add(track_id)
                self._created_track_ids.add(track_id)

        self._record_internal_track_ids()
        return tracked_people

    def _record_internal_track_ids(self) -> None:
        """Record any track IDs allocated inside ByteTrack pools (including unconfirmed tracks)."""
        for pool_name in ("tracked_stracks", "lost_stracks", "removed_stracks"):
            pool = getattr(self._tracker, pool_name, None)
            if not pool:
                continue
            for strack in pool:
                tid = int(getattr(strack, "track_id", 0))
                if tid >= 1:
                    self._created_track_ids.add(tid)

    @staticmethod
    def _resolve_frame_shape(
        frame: np.ndarray | None,
        frame_shape: tuple[int, int] | None,
    ) -> tuple[tuple[int, int], tuple[int, int] | None]:
        """Determine `(height, width)` for Ultralytics `Boxes` and optional clipping bounds."""
        if frame is not None:
            if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError("frame must be a numpy.ndarray of shape (height, width, 3).")
            if frame.size == 0:
                raise ValueError("frame must not be empty.")
            dims = (int(frame.shape[0]), int(frame.shape[1]))
            return dims, dims

        if frame_shape is not None:
            if len(frame_shape) != 2 or frame_shape[0] <= 0 or frame_shape[1] <= 0:
                raise ValueError(
                    f"frame_shape must be positive (height, width), got {frame_shape}."
                )
            dims = (int(frame_shape[0]), int(frame_shape[1]))
            return dims, dims

        return DEFAULT_FRAME_SHAPE, None

    @staticmethod
    def _build_boxes(
        detections: Sequence[PersonDetection],
        orig_shape: tuple[int, int],
    ) -> Boxes:
        """Convert filtered `PersonDetection` objects into an Ultralytics `Boxes` container."""
        if not detections:
            empty_array = np.empty((0, 6), dtype=np.float32)
            return Boxes(empty_array, orig_shape)

        rows = np.array(
            [
                [
                    det.bbox[0],
                    det.bbox[1],
                    det.bbox[2],
                    det.bbox[3],
                    det.confidence,
                    float(PERSON_CLASS_ID),
                ]
                for det in detections
            ],
            dtype=np.float32,
        )
        return Boxes(rows, orig_shape)
