"""Bidirectional line-crossing counting engine for tracked people (Phase 3).

Direction & Geometric Convention
--------------------------------
Given an oriented counting line segment from normalized endpoint `start = (x1, y1)` to
`end = (x2, y2)` in image coordinates (`x` increases left-to-right, `y` increases top-to-bottom),
the signed perpendicular distance from a normalized reference point `P = (px, py)` to the
oriented line is:

    signed_distance(P) = ((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) / length

- `LineSide.POSITIVE`: `signed_distance(P) > +deadband`
- `LineSide.NEGATIVE`: `signed_distance(P) < -deadband`
- `LineSide.ON_LINE`:  `|signed_distance(P)| <= deadband` (hysteresis / crossing zone)

For example, on the default horizontal line `(0.0, 0.5) -> (1.0, 0.5)`:
- Points below the line (`y > 0.5`) have positive signed distance (`LineSide.POSITIVE`).
- Points above the line (`y < 0.5`) have negative signed distance (`LineSide.NEGATIVE`).
- Moving from `POSITIVE` to `NEGATIVE` (bottom-to-top) maps to `CrossingDirection.IN` by default.
- Moving from `NEGATIVE` to `POSITIVE` (top-to-bottom) maps to `CrossingDirection.OUT` by default.

Direction mapping is configurable via `CountingConfig.positive_to_negative_direction`.
Each person's reference point is strictly the bottom-centre `((bx1 + bx2) / 2, by2)` of their
tracked bounding box.

Supported Camera Assumptions & Occlusion Guards
-----------------------------------------------
Reliable line-crossing counting assumes:
1. A fixed camera with a stable ground-plane projection (no camera panning/walking ego-motion).
2. An elevated or angled viewpoint where each pedestrian's lower-body reference point remains
   reasonably visible on both sides of the counting line.

To prevent false or duplicate events when another pedestrian or obstacle temporarily occludes a
tracked person's legs (shifting `y2` upward to waist height and later snapping `y2` back down),
`BidirectionalCounter` enforces:
- Full state invalidation (`stable_side = None`) after tracking gaps exceeding `max_gap_frames`.
- Quarantine on abrupt frame-to-frame bounding-box height changes (`max_height_change_ratio`),
  sustained lower-body bounding-box truncation (`min_height_ratio`), or unphysical single-step
  footpoint teleports (`max_foot_displacement`), requiring `reanchor_stable_frames` geometrically
  consistent observations before re-anchoring a track's starting side.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from peopleflow.tracking.tracker import TrackedPerson

_MIN_LINE_LENGTH: float = 1e-6
_GEOMETRY_EPSILON: float = 1e-9
_HEIGHT_BASELINE_EMA_ALPHA: float = 0.25


class CrossingDirection(StrEnum):
    """Canonical movement direction for a confirmed line-crossing event."""

    IN = "IN"
    OUT = "OUT"

    @property
    def opposite(self) -> CrossingDirection:
        """Return the complementary crossing direction."""
        if self is CrossingDirection.IN:
            return CrossingDirection.OUT
        return CrossingDirection.IN


class LineSide(StrEnum):
    """Position of a reference point relative to the oriented counting line and deadband."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    ON_LINE = "on_line"


def compute_bottom_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    """Compute the bottom-centre reference point `((x1 + x2) / 2.0, y2)` of a bounding box."""
    x1, _y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, float(y2))


def segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Return True if finite 2D line segment `a1 -> a2` intersects finite segment `b1 -> b2`."""
    rx = a2[0] - a1[0]
    ry = a2[1] - a1[1]
    sx = b2[0] - b1[0]
    sy = b2[1] - b1[1]

    denom = (rx * sy) - (ry * sx)
    qpx = b1[0] - a1[0]
    qpy = b1[1] - a1[1]

    if abs(denom) > 1e-12:
        t = ((qpx * sy) - (qpy * sx)) / denom
        u = ((qpx * ry) - (qpy * rx)) / denom
        return (
            -_GEOMETRY_EPSILON <= t <= 1.0 + _GEOMETRY_EPSILON
            and -_GEOMETRY_EPSILON <= u <= 1.0 + _GEOMETRY_EPSILON
        )

    # Collinear / parallel segments: check collinearity and 1D bounding projection overlap.
    cross_qp_r = (qpx * ry) - (qpy * rx)
    if abs(cross_qp_r) > _GEOMETRY_EPSILON:
        return False

    min_ax, max_ax = min(a1[0], a2[0]), max(a1[0], a2[0])
    min_ay, max_ay = min(a1[1], a2[1]), max(a1[1], a2[1])
    min_bx, max_bx = min(b1[0], b2[0]), max(b1[0], b2[0])
    min_by, max_by = min(b1[1], b2[1]), max(b1[1], b2[1])

    overlap_x = max(min_ax, min_bx) <= min(max_ax, max_bx) + _GEOMETRY_EPSILON
    overlap_y = max(min_ay, min_by) <= min(max_ay, max_by) + _GEOMETRY_EPSILON
    return overlap_x and overlap_y


@dataclass(frozen=True, slots=True)
class CountingLine:
    """Oriented finite counting line defined in normalized `[0.0, 1.0]` frame coordinates.

    Attributes:
        start: Normalized `(x1, y1)` start point, each coordinate in `[0.0, 1.0]`.
        end: Normalized `(x2, y2)` end point, each coordinate in `[0.0, 1.0]`.
    """

    start: tuple[float, float] = (0.0, 0.5)
    end: tuple[float, float] = (1.0, 0.5)

    def __post_init__(self) -> None:
        if len(self.start) != 2 or len(self.end) != 2:
            raise ValueError("CountingLine start and end must each be (x, y) pairs.")

        coords = (self.start[0], self.start[1], self.end[0], self.end[1])
        if not all(math.isfinite(c) for c in coords):
            raise ValueError(f"CountingLine coordinates must be finite, got {coords}.")

        if not all(0.0 <= c <= 1.0 for c in coords):
            raise ValueError(f"CountingLine coordinates must be within [0.0, 1.0], got {coords}.")

        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        if math.hypot(dx, dy) <= _MIN_LINE_LENGTH:
            raise ValueError(
                f"CountingLine endpoints must be distinct, got start={self.start}, end={self.end}."
            )

    @classmethod
    def from_coords(cls, x1: float, y1: float, x2: float, y2: float) -> CountingLine:
        """Construct a `CountingLine` from four normalized scalar coordinates."""
        return cls(start=(float(x1), float(y1)), end=(float(x2), float(y2)))

    @property
    def x1(self) -> float:
        return self.start[0]

    @property
    def y1(self) -> float:
        return self.start[1]

    @property
    def x2(self) -> float:
        return self.end[0]

    @property
    def y2(self) -> float:
        return self.end[1]

    @property
    def length(self) -> float:
        """Euclidean length of the normalized line segment."""
        return math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    def signed_distance(self, point: tuple[float, float]) -> float:
        """Compute signed perpendicular distance from a normalized `(x, y)` point to this line."""
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        line_len = math.hypot(dx, dy)
        cross = (dx * (point[1] - self.start[1])) - (dy * (point[0] - self.start[0]))
        return cross / line_len

    def is_within_segment_span(self, point: tuple[float, float], margin: float = 0.0) -> bool:
        """Return True if orthogonal projection of `point` falls within the finite segment span."""
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        len_sq = (dx * dx) + (dy * dy)
        proj = (((point[0] - self.start[0]) * dx) + ((point[1] - self.start[1]) * dy)) / len_sq
        pad = margin / math.sqrt(len_sq) if margin > 0.0 else 0.0
        return (-pad - _GEOMETRY_EPSILON) <= proj <= (1.0 + pad + _GEOMETRY_EPSILON)

    def to_pixel_endpoints(
        self,
        frame_width: int,
        frame_height: int,
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Convert normalized endpoints to clamped integer pixel coordinates for drawing."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(
                f"Frame dimensions must be positive, got {frame_width}x{frame_height}."
            )
        max_x = frame_width - 1
        max_y = frame_height - 1
        px1 = max(0, min(round(self.start[0] * max_x), max_x))
        py1 = max(0, min(round(self.start[1] * max_y), max_y))
        px2 = max(0, min(round(self.end[0] * max_x), max_x))
        py2 = max(0, min(round(self.end[1] * max_y), max_y))
        return ((px1, py1), (px2, py2))


@dataclass(frozen=True, slots=True)
class CountingConfig:
    """Configuration parameters for bidirectional line-crossing validation.

    Attributes:
        line: Oriented normalized `CountingLine` defining the crossing boundary.
        deadband: Normalized perpendicular half-width `[0.0, 0.25]` around `line` acting as
            a hysteresis buffer against bounding-box jitter (default: `0.015`).
        min_track_observations: Minimum observations required for a track to be considered
            mature before any crossing can be confirmed (default: `3`, must be `>= 2`).
        min_stable_frames: Consecutive observations outside the deadband required to establish
            stable residency on both the starting side and the opposite side (default: `2`).
        max_gap_frames: Maximum missed frames permitted across a brief tracking occlusion
            while preserving pending crossing continuity (default: `15`). Gaps larger than
            this invalidate prior side state and trigger post-gap re-anchoring quarantine.
        positive_to_negative_direction: Direction assigned when moving from `LineSide.POSITIVE`
            to `LineSide.NEGATIVE` (`CrossingDirection.IN` by default).
        max_height_change_ratio: Maximum relative step-to-step bounding-box height change
            `|h_curr - h_prev| / max(h_curr, h_prev)` treated as geometrically consistent
            body motion (default: `0.20`). Larger sudden expansions or contractions indicate
            lower-body occlusion onset or leg re-appearance rather than ground-plane walking.
        min_height_ratio: Minimum ratio `h_curr / h_baseline` relative to the track's rolling
            full-body height baseline required to trust `y2` as an unoccluded footpoint
            (default: `0.72`). Observations below this ratio are quarantined as waist/knee
            truncated boxes.
        max_foot_displacement: Maximum normalized Euclidean footpoint jump `(0.0, 1.0]`
            allowed in a single observation step before quarantining the transition as an
            unphysical jump cut or tracker association teleport (default: `0.45`).
        reanchor_stable_frames: Number of consecutive geometrically consistent observations
            outside the deadband required to re-anchor `stable_side` after a long tracking gap
            or bounding-box occlusion anomaly (default: `3`, more than two observations).
    """

    line: CountingLine = CountingLine()
    deadband: float = 0.015
    min_track_observations: int = 3
    min_stable_frames: int = 2
    max_gap_frames: int = 15
    positive_to_negative_direction: CrossingDirection = CrossingDirection.IN
    max_height_change_ratio: float = 0.20
    min_height_ratio: float = 0.72
    max_foot_displacement: float = 0.45
    reanchor_stable_frames: int = 3

    def __post_init__(self) -> None:
        if not math.isfinite(self.deadband) or not (0.0 <= self.deadband <= 0.25):
            raise ValueError(f"deadband must be finite and in [0.0, 0.25], got {self.deadband}.")
        if self.min_track_observations < 2:
            raise ValueError(
                f"min_track_observations must be >= 2, got {self.min_track_observations}."
            )
        if self.min_stable_frames < 1:
            raise ValueError(f"min_stable_frames must be >= 1, got {self.min_stable_frames}.")
        if self.max_gap_frames < 0:
            raise ValueError(f"max_gap_frames must be >= 0, got {self.max_gap_frames}.")
        if not isinstance(self.positive_to_negative_direction, CrossingDirection):
            raise ValueError(
                "positive_to_negative_direction must be a CrossingDirection enum member."
            )
        if not math.isfinite(self.max_height_change_ratio) or not (
            0.0 < self.max_height_change_ratio <= 1.0
        ):
            raise ValueError(
                "max_height_change_ratio must be finite and in (0.0, 1.0], "
                f"got {self.max_height_change_ratio}."
            )
        if not math.isfinite(self.min_height_ratio) or not (0.0 < self.min_height_ratio <= 1.0):
            raise ValueError(
                f"min_height_ratio must be finite and in (0.0, 1.0], got {self.min_height_ratio}."
            )
        if not math.isfinite(self.max_foot_displacement) or not (
            0.0 < self.max_foot_displacement <= 1.5
        ):
            raise ValueError(
                "max_foot_displacement must be finite and in (0.0, 1.5], "
                f"got {self.max_foot_displacement}."
            )
        if self.reanchor_stable_frames < self.min_stable_frames:
            raise ValueError(
                f"reanchor_stable_frames ({self.reanchor_stable_frames}) must be >= "
                f"min_stable_frames ({self.min_stable_frames})."
            )

    @property
    def negative_to_positive_direction(self) -> CrossingDirection:
        """Direction assigned when moving from `LineSide.NEGATIVE` to `LineSide.POSITIVE`."""
        return self.positive_to_negative_direction.opposite


@dataclass(frozen=True, slots=True)
class CrossingEvent:
    """Immutable record of a single confirmed person crossing event."""

    track_id: int
    direction: CrossingDirection
    frame_index: int
    reference_point_px: tuple[float, float]
    reference_point_norm: tuple[float, float]
    from_side: LineSide
    to_side: LineSide


@dataclass(frozen=True, slots=True)
class CountingSummary:
    """Aggregated bidirectional crossing counts and event log for a processed video."""

    in_count: int
    out_count: int
    total_crossings: int
    events: tuple[CrossingEvent, ...]
    config: CountingConfig


@dataclass(slots=True)
class _TrackCrossingState:
    """Isolated per-track crossing state machine variables."""

    observations: int = 0
    stable_side: LineSide | None = None
    current_side: LineSide = LineSide.ON_LINE
    candidate_side: LineSide | None = None
    candidate_streak: int = 0
    entered_crossing_region: bool = False
    crossed_segment: bool = False
    needs_extended_reanchor: bool = False
    last_point_norm: tuple[float, float] | None = None
    last_distance: float | None = None
    last_box_height_norm: float | None = None
    baseline_box_height_norm: float | None = None
    last_seen_frame: int | None = None
    last_confirmed_direction: CrossingDirection | None = None
    last_confirmed_frame: int | None = None


class BidirectionalCounter:
    """Stateful per-video bidirectional line-crossing counter for tracked people."""

    def __init__(self, config: CountingConfig | None = None) -> None:
        """Initialize the bidirectional counter with validated configuration."""
        self.config: CountingConfig = config or CountingConfig()
        self._in_count: int = 0
        self._out_count: int = 0
        self._events: list[CrossingEvent] = []
        self._track_states: dict[int, _TrackCrossingState] = {}
        self._frame_index: int = 0

    @property
    def in_count(self) -> int:
        """Total confirmed `IN` crossings in the current video job."""
        return self._in_count

    @property
    def out_count(self) -> int:
        """Total confirmed `OUT` crossings in the current video job."""
        return self._out_count

    @property
    def total_crossings(self) -> int:
        """Total confirmed crossings (`in_count + out_count`) in the current video job."""
        return self._in_count + self._out_count

    @property
    def events(self) -> tuple[CrossingEvent, ...]:
        """Chronological tuple of all confirmed `CrossingEvent` instances."""
        return tuple(self._events)

    def summary(self) -> CountingSummary:
        """Build an immutable `CountingSummary` snapshot of current counts and events."""
        return CountingSummary(
            in_count=self._in_count,
            out_count=self._out_count,
            total_crossings=self.total_crossings,
            events=tuple(self._events),
            config=self.config,
        )

    def reset(self) -> None:
        """Clear all counts, events, and per-track states for a new video job."""
        self._in_count = 0
        self._out_count = 0
        self._events.clear()
        self._track_states.clear()
        self._frame_index = 0

    def update(
        self,
        tracks: Sequence[TrackedPerson],
        *,
        frame_width: int,
        frame_height: int,
        frame_index: int | None = None,
    ) -> list[CrossingEvent]:
        """Process active tracked people for one video frame and emit newly confirmed crossings.

        Args:
            tracks: Active `TrackedPerson` observations for the current frame.
            frame_width: Frame width in pixels (`> 0`).
            frame_height: Frame height in pixels (`> 0`).
            frame_index: Optional explicit non-decreasing 0-based frame index. If omitted,
                uses an internal sequential counter incremented on each `update()` call.

        Returns:
            List of `CrossingEvent` instances confirmed on this frame.
        """
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(
                f"frame_width and frame_height must be positive, got {frame_width}x{frame_height}."
            )

        if frame_index is not None:
            if frame_index < 0:
                raise ValueError(f"frame_index must be non-negative, got {frame_index}.")
            current_frame = frame_index
            self._frame_index = max(self._frame_index, frame_index + 1)
        else:
            current_frame = self._frame_index
            self._frame_index += 1

        frame_events: list[CrossingEvent] = []
        seen_in_frame: set[int] = set()

        for track in tracks:
            if track.track_id in seen_in_frame:
                continue
            seen_in_frame.add(track.track_id)

            event = self._update_single_track(
                track=track,
                frame_width=frame_width,
                frame_height=frame_height,
                frame_index=current_frame,
            )
            if event is not None:
                if event.direction is CrossingDirection.IN:
                    self._in_count += 1
                else:
                    self._out_count += 1
                self._events.append(event)
                frame_events.append(event)

        return frame_events

    def _classify_side(self, distance: float) -> LineSide:
        """Classify a signed perpendicular distance using the configured deadband."""
        threshold = max(self.config.deadband, _GEOMETRY_EPSILON)
        if distance > threshold:
            return LineSide.POSITIVE
        if distance < -threshold:
            return LineSide.NEGATIVE
        return LineSide.ON_LINE

    def _resolve_direction(self, from_side: LineSide, to_side: LineSide) -> CrossingDirection:
        """Map an oriented side transition to `CrossingDirection.IN` or `OUT`."""
        if from_side is LineSide.POSITIVE and to_side is LineSide.NEGATIVE:
            return self.config.positive_to_negative_direction
        return self.config.negative_to_positive_direction

    @staticmethod
    def _quarantine_state(state: _TrackCrossingState) -> None:
        """Invalidate uncertain side/crossing progress and require extended re-anchoring."""
        state.stable_side = None
        state.crossed_segment = False
        state.entered_crossing_region = False
        state.candidate_side = None
        state.candidate_streak = 0
        state.needs_extended_reanchor = True

    def _update_single_track(
        self,
        *,
        track: TrackedPerson,
        frame_width: int,
        frame_height: int,
        frame_index: int,
    ) -> CrossingEvent | None:
        """Update isolated crossing state for one `track_id` and return an event if confirmed."""
        state = self._track_states.get(track.track_id)
        if state is None:
            state = _TrackCrossingState()
            self._track_states[track.track_id] = state

        ref_px = compute_bottom_center(track.bbox)
        ref_norm = (ref_px[0] / float(frame_width), ref_px[1] / float(frame_height))
        box_height_norm = max(0.0, float(track.bbox[3] - track.bbox[1]) / float(frame_height))
        distance = self.config.line.signed_distance(ref_norm)
        side = self._classify_side(distance)

        # 1. Long tracking gap (> max_gap_frames): fully invalidate stale pre-gap side & progress.
        if state.last_seen_frame is not None:
            missed_frames = max(0, frame_index - state.last_seen_frame - 1)
            if missed_frames > self.config.max_gap_frames:
                self._quarantine_state(state)
                state.last_point_norm = None
                state.last_distance = None
                state.last_box_height_norm = None
                state.baseline_box_height_norm = None

        state.observations += 1
        state.current_side = side

        # 2. Geometric consistency check: detect lower-body bbox truncation, abrupt height
        #    snaps (occlusion onset or leg re-appearance), or unphysical footpoint teleports.
        abrupt_height_change = False
        if (
            state.last_box_height_norm is not None
            and max(box_height_norm, state.last_box_height_norm) > _GEOMETRY_EPSILON
        ):
            rel_height_diff = abs(box_height_norm - state.last_box_height_norm) / max(
                box_height_norm, state.last_box_height_norm
            )
            if rel_height_diff > self.config.max_height_change_ratio:
                abrupt_height_change = True

        lower_body_truncated = (
            state.baseline_box_height_norm is not None
            and state.baseline_box_height_norm > _GEOMETRY_EPSILON
            and box_height_norm < (self.config.min_height_ratio * state.baseline_box_height_norm)
        )

        excessive_displacement = False
        if state.last_point_norm is not None:
            step_dist = math.hypot(
                ref_norm[0] - state.last_point_norm[0],
                ref_norm[1] - state.last_point_norm[1],
            )
            if step_dist > self.config.max_foot_displacement:
                excessive_displacement = True

        state.last_seen_frame = frame_index

        if abrupt_height_change or lower_body_truncated or excessive_displacement:
            self._quarantine_state(state)
            state.last_point_norm = ref_norm
            state.last_distance = distance
            state.last_box_height_norm = box_height_norm
            # When legs reappear (box expands above prior partial baseline), adopt the fuller
            # height immediately; when truncated (box shrank), preserve the full-body baseline.
            if not lower_body_truncated and (
                state.baseline_box_height_norm is None
                or box_height_norm > state.baseline_box_height_norm
            ):
                state.baseline_box_height_norm = box_height_norm
            return None

        # Geometrically consistent observation: smoothly update rolling full-body height baseline.
        if state.baseline_box_height_norm is None:
            state.baseline_box_height_norm = box_height_norm
        else:
            alpha = _HEIGHT_BASELINE_EMA_ALPHA
            state.baseline_box_height_norm = ((1.0 - alpha) * state.baseline_box_height_norm) + (
                alpha * box_height_norm
            )

        # 3. Evaluate finite segment intersection when a previous continuous point exists.
        if (
            state.stable_side is not None
            and state.last_point_norm is not None
            and state.last_distance is not None
            and segments_intersect(
                state.last_point_norm,
                ref_norm,
                self.config.line.start,
                self.config.line.end,
            )
        ):
            prev_d = state.last_distance
            if state.stable_side is LineSide.POSITIVE:
                if (
                    prev_d >= -_GEOMETRY_EPSILON
                    and distance <= _GEOMETRY_EPSILON
                    and distance < prev_d
                ):
                    state.crossed_segment = True
                    state.entered_crossing_region = True
                elif prev_d <= _GEOMETRY_EPSILON and distance > _GEOMETRY_EPSILON:
                    state.crossed_segment = False
            elif state.stable_side is LineSide.NEGATIVE:
                if (
                    prev_d <= _GEOMETRY_EPSILON
                    and distance >= -_GEOMETRY_EPSILON
                    and distance > prev_d
                ):
                    state.crossed_segment = True
                    state.entered_crossing_region = True
                elif prev_d >= -_GEOMETRY_EPSILON and distance < -_GEOMETRY_EPSILON:
                    state.crossed_segment = False

        state.last_point_norm = ref_norm
        state.last_distance = distance
        state.last_box_height_norm = box_height_norm

        if side is LineSide.ON_LINE:
            if state.stable_side is not None and self.config.line.is_within_segment_span(
                ref_norm, margin=self.config.deadband
            ):
                state.entered_crossing_region = True
            state.candidate_side = None
            state.candidate_streak = 0
            return None

        # Outside deadband: update consecutive stable-side observation streak.
        if state.candidate_side is side:
            state.candidate_streak += 1
        else:
            state.candidate_side = side
            state.candidate_streak = 1

        # 4. Establish initial (or post-quarantine re-anchored) stable starting side.
        if state.stable_side is None:
            required_frames = (
                self.config.reanchor_stable_frames
                if state.needs_extended_reanchor
                else self.config.min_stable_frames
            )
            if state.candidate_streak >= required_frames:
                state.stable_side = side
                state.crossed_segment = False
                state.entered_crossing_region = False
                state.needs_extended_reanchor = False
            return None

        # 5. Person remained on or turned back to their starting stable side -> cancel progress.
        if side is state.stable_side:
            state.crossed_segment = False
            state.entered_crossing_region = False
            return None

        # 6. Person is on the opposite side from `state.stable_side`: check stable residency.
        if state.candidate_streak < self.config.min_stable_frames:
            return None

        # Opposite side is observed, but finite segment was NOT crossed (walked around segment).
        # Require `reanchor_stable_frames` consistent observations before re-anchoring silently.
        if not (state.crossed_segment and state.entered_crossing_region):
            if state.candidate_streak >= self.config.reanchor_stable_frames:
                state.stable_side = side
                state.crossed_segment = False
                state.entered_crossing_region = False
            return None

        # Wait for track maturity before confirming.
        if state.observations < self.config.min_track_observations:
            return None

        from_side = state.stable_side
        direction = self._resolve_direction(from_side, side)

        # Advance state to new side and clear crossing latches to prevent duplicates.
        state.stable_side = side
        state.crossed_segment = False
        state.entered_crossing_region = False
        state.last_confirmed_direction = direction
        state.last_confirmed_frame = frame_index

        return CrossingEvent(
            track_id=track.track_id,
            direction=direction,
            frame_index=frame_index,
            reference_point_px=ref_px,
            reference_point_norm=ref_norm,
            from_side=from_side,
            to_side=side,
        )
