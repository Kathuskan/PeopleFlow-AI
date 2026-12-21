"""Comprehensive unit tests for the Phase 3 bidirectional line-crossing counting engine."""

from __future__ import annotations

import math

import pytest

from peopleflow.counting.counter import (
    BidirectionalCounter,
    CountingConfig,
    CountingLine,
    CrossingDirection,
    LineSide,
    compute_bottom_center,
)
from peopleflow.tracking.tracker import TrackedPerson

FRAME_W: int = 1000
FRAME_H: int = 1000


def _person_at_foot(
    track_id: int,
    foot_x: float,
    foot_y: float,
    *,
    box_w: float = 60.0,
    box_h: float = 160.0,
    confidence: float = 0.90,
) -> TrackedPerson:
    """Create a `TrackedPerson` whose bottom-centre is exactly `(foot_x, foot_y)`."""
    half_w = box_w / 2.0
    x1 = max(0.0, foot_x - half_w)
    x2 = foot_x + half_w
    # Ensure exact midpoint (x1 + x2) / 2 == foot_x when x1 is not clamped
    if foot_x >= half_w:
        x1 = foot_x - half_w
        x2 = foot_x + half_w
    y1 = max(0.0, foot_y - box_h)
    y2 = foot_y
    return TrackedPerson(
        track_id=track_id,
        bbox=(x1, y1, x2, y2),
        confidence=confidence,
    )


class TestConfigurationAndGeometryValidation:
    """Test #16 & reference-point rules: configuration validation and bottom-centre anchor."""

    @pytest.mark.parametrize(
        ("start", "end"),
        [
            ((math.nan, 0.5), (1.0, 0.5)),
            ((0.0, math.inf), (1.0, 0.5)),
            ((-0.01, 0.5), (1.0, 0.5)),
            ((0.0, 0.5), (1.05, 0.5)),
            ((0.5, 0.5), (0.5, 0.5)),
            ((0.4, 0.4), (0.4 + 1e-9, 0.4)),
        ],
    )
    def test_invalid_counting_line_raises_value_error(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
    ) -> None:
        with pytest.raises(ValueError):
            CountingLine(start=start, end=end)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"deadband": -0.01},
            {"deadband": 0.30},
            {"deadband": math.nan},
            {"min_track_observations": 1},
            {"min_stable_frames": 0},
            {"max_gap_frames": -1},
            {"max_height_change_ratio": 0.0},
            {"max_height_change_ratio": 1.2},
            {"min_height_ratio": 0.0},
            {"min_height_ratio": 1.1},
            {"max_foot_displacement": 0.0},
            {"max_foot_displacement": 2.0},
            {"min_stable_frames": 3, "reanchor_stable_frames": 2},
        ],
    )
    def test_invalid_counting_config_raises_value_error(
        self,
        kwargs: dict[str, object],
    ) -> None:
        with pytest.raises(ValueError):
            CountingConfig(**kwargs)  # type: ignore[arg-type]

    def test_invalid_frame_dimensions_or_frame_index_raise(self) -> None:
        counter = BidirectionalCounter()
        with pytest.raises(ValueError, match="frame_width"):
            counter.update([], frame_width=0, frame_height=480)
        with pytest.raises(ValueError, match="frame_index"):
            counter.update([], frame_width=640, frame_height=480, frame_index=-1)

    def test_uses_bottom_center_not_bbox_center(self) -> None:
        # Line at y = 0.50 (500 px). Tall bbox height = 300 px.
        # When foot_y moves from 620 -> 540, bbox centre ((y1+y2)/2) moves from 470 -> 390
        # (already above 500!), or from 560 -> 440 (centre crosses 500 while foot stays > 530!).
        counter = BidirectionalCounter()
        for foot_y in (720.0, 680.0, 610.0, 560.0, 540.0):
            track = _person_at_foot(1, 500.0, foot_y, box_h=300.0)
            center_y = (track.bbox[1] + track.bbox[3]) / 2.0
            assert compute_bottom_center(track.bbox) == pytest.approx((500.0, foot_y))
            counter.update([track], frame_width=FRAME_W, frame_height=FRAME_H)
            # Even though center_y crossed from 570 (<600) down to 390 (<500), foot_y > 515!
            assert center_y < 600.0

        assert counter.total_crossings == 0

        # Now move foot_y itself across y = 500 onto the negative side (< 485)
        for foot_y in (460.0, 420.0):
            counter.update(
                [_person_at_foot(1, 500.0, foot_y, box_h=300.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.in_count == 1
        assert counter.out_count == 0


class TestBidirectionalCrossingScenarios:
    """Tests #1-#15, #17-#18 covering directional crossings, hysteresis, and edge cases."""

    def test_positive_to_negative_crossing_counts_in_by_default(self) -> None:
        counter = BidirectionalCounter()
        # Horizontal line (0, 0.5) -> (1, 0.5): y > 515 is POSITIVE, y < 485 is NEGATIVE
        ys = [650.0, 580.0, 500.0, 440.0, 380.0]
        emitted = []
        for idx, y in enumerate(ys):
            events = counter.update(
                [_person_at_foot(1, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
                frame_index=idx,
            )
            emitted.extend(events)

        assert len(emitted) == 1
        assert emitted[0].track_id == 1
        assert emitted[0].direction is CrossingDirection.IN
        assert emitted[0].from_side is LineSide.POSITIVE
        assert emitted[0].to_side is LineSide.NEGATIVE
        assert counter.in_count == 1
        assert counter.out_count == 0
        assert counter.total_crossings == 1

    def test_negative_to_positive_crossing_counts_out_and_supports_direction_override(
        self,
    ) -> None:
        default_counter = BidirectionalCounter()
        inverted_counter = BidirectionalCounter(
            CountingConfig(positive_to_negative_direction=CrossingDirection.OUT)
        )

        ys = [350.0, 420.0, 500.0, 560.0, 630.0]
        for y in ys:
            track = _person_at_foot(7, 450.0, y)
            default_counter.update([track], frame_width=FRAME_W, frame_height=FRAME_H)
            inverted_counter.update([track], frame_width=FRAME_W, frame_height=FRAME_H)

        assert default_counter.in_count == 0
        assert default_counter.out_count == 1
        assert default_counter.events[0].direction is CrossingDirection.OUT

        assert inverted_counter.in_count == 1
        assert inverted_counter.out_count == 0
        assert inverted_counter.events[0].direction is CrossingDirection.IN

    def test_multiple_people_crossing_simultaneously_same_and_opposite_directions(
        self,
    ) -> None:
        # Covers Test #3 (multiple people simultaneously) and Test #18 (simultaneous IN and OUT)
        counter = BidirectionalCounter()
        # Track 1 & Track 2 move POSITIVE -> NEGATIVE (IN); Track 3 moves NEGATIVE -> POSITIVE (OUT)
        trajectories = [
            (620.0, 640.0, 360.0),
            (560.0, 570.0, 430.0),
            (440.0, 450.0, 560.0),
            (380.0, 390.0, 620.0),
        ]
        last_frame_events = []
        for y1, y2, y3 in trajectories:
            last_frame_events = counter.update(
                [
                    _person_at_foot(1, 250.0, y1),
                    _person_at_foot(2, 500.0, y2),
                    _person_at_foot(3, 750.0, y3),
                ],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )

        assert len(last_frame_events) == 3
        assert counter.in_count == 2
        assert counter.out_count == 1
        assert counter.total_crossings == 3
        by_id = {e.track_id: e.direction for e in counter.events}
        assert by_id == {
            1: CrossingDirection.IN,
            2: CrossingDirection.IN,
            3: CrossingDirection.OUT,
        }

    def test_person_approaches_line_and_turns_back(self) -> None:
        counter = BidirectionalCounter()
        # Approaches into deadband (500, 490) and even 1 single unstable frame at 470, then retreats
        ys = [640.0, 570.0, 505.0, 492.0, 470.0, 550.0, 620.0, 680.0]
        for y in ys:
            counter.update(
                [_person_at_foot(1, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )

        assert counter.total_crossings == 0

    def test_person_remains_on_one_side(self) -> None:
        counter = BidirectionalCounter()
        for x, y in [(200, 700), (350, 620), (500, 550), (650, 640), (800, 750)]:
            counter.update(
                [_person_at_foot(1, float(x), float(y))],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )

        assert counter.total_crossings == 0

    def test_person_moves_parallel_to_line(self) -> None:
        counter = BidirectionalCounter()
        # Track 1 walks parallel outside deadband; Track 2 walks parallel right along y=500
        for step in range(8):
            x = 150.0 + (step * 90.0)
            counter.update(
                [
                    _person_at_foot(1, x, 560.0),
                    _person_at_foot(2, x, 500.0),
                ],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )

        assert counter.total_crossings == 0

    def test_person_touches_line_but_does_not_cross(self) -> None:
        counter = BidirectionalCounter()
        # Approaches from POSITIVE, touches exact line y=500 for 3 frames, returns to POSITIVE
        ys = [620.0, 560.0, 500.0, 500.0, 500.0, 555.0, 610.0]
        for y in ys:
            counter.update(
                [_person_at_foot(1, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )

        assert counter.total_crossings == 0

    def test_bounding_box_jitter_around_line_produces_no_false_or_duplicate_counts(
        self,
    ) -> None:
        # deadband = 0.02 -> [480, 520] px is the hysteresis deadband around y = 500
        counter = BidirectionalCounter(CountingConfig(deadband=0.02))

        # 1. Track 1 stands on line jittering inside [483, 517] -> 0 crossings
        for y in [502.0, 496.0, 514.0, 486.0, 510.0, 489.0, 505.0, 492.0]:
            counter.update(
                [_person_at_foot(1, 300.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.total_crossings == 0

        # 2. Track 2 completes 1 clean IN crossing, then jitters near the deadband -> still only 1
        for y in [620.0, 560.0, 450.0, 430.0, 488.0, 512.0, 492.0, 440.0, 435.0]:
            counter.update(
                [_person_at_foot(2, 650.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.in_count == 1
        assert counter.out_count == 0
        assert counter.total_crossings == 1

    def test_single_crossing_no_duplicates_and_later_reverse_crossing_counted(self) -> None:
        # Covers Test #9 (no duplicate events) and Test #10 (later reverse crossing counted)
        counter = BidirectionalCounter()

        # Cross IN and continue walking for 10 frames on NEGATIVE side
        in_path = [650.0, 580.0] + [440.0 - (i * 15.0) for i in range(10)]
        for y in in_path:
            counter.update(
                [_person_at_foot(1, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.in_count == 1
        assert counter.out_count == 0
        assert len(counter.events) == 1

        # Later walk back across the line in the opposite direction (OUT)
        out_path = [380.0, 450.0, 550.0, 610.0, 670.0]
        for y in out_path:
            counter.update(
                [_person_at_foot(1, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.in_count == 1
        assert counter.out_count == 1
        assert counter.total_crossings == 2
        assert [e.direction for e in counter.events] == [
            CrossingDirection.IN,
            CrossingDirection.OUT,
        ]

    def test_track_maturity_requirement(self) -> None:
        config = CountingConfig(min_track_observations=5, min_stable_frames=2)
        counter = BidirectionalCounter(config)

        # Track 1 crosses in 4 frames (< 5 required observations) and vanishes -> NOT counted
        for y in [600.0, 560.0, 440.0, 400.0]:
            counter.update(
                [_person_at_foot(1, 300.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.total_crossings == 0

        # Track 2 crosses and continues to observation #5 and #6 -> confirmed once at obs #5
        for idx, y in enumerate([600.0, 560.0, 440.0, 400.0, 360.0, 320.0]):
            events = counter.update(
                [_person_at_foot(2, 700.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
            if idx == 4:
                assert len(events) == 1
            else:
                assert events == []

        assert counter.in_count == 1
        assert counter.total_crossings == 1

    def test_crossing_outside_finite_line_segment_is_ignored(self) -> None:
        # Doorway spans x in [0.30, 0.70] at y = 0.50 -> [300, 700] px at y = 500 px
        doorway = CountingLine.from_coords(0.30, 0.50, 0.70, 0.50)
        counter = BidirectionalCounter(CountingConfig(line=doorway))

        # Track 1 crosses y=500 far to the left at x=100 (outside [300, 700]) -> 0 crossings
        for y in [650.0, 580.0, 440.0, 370.0]:
            counter.update(
                [_person_at_foot(1, 100.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.total_crossings == 0

        # Track 2 starts below doorway (500, 620), walks left around doorway at x=100 to (500, 380)
        around_path = [
            (500.0, 620.0),
            (300.0, 620.0),
            (100.0, 620.0),
            (100.0, 380.0),
            (300.0, 380.0),
            (500.0, 380.0),
        ]
        for x, y in around_path:
            counter.update(
                [_person_at_foot(2, x, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.total_crossings == 0

        # Now Track 2 walks straight down THROUGH the doorway (500, 380) -> (500, 620) -> 1 OUT!
        for y in [560.0, 620.0]:
            counter.update(
                [_person_at_foot(2, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.out_count == 1
        assert counter.in_count == 0

    def test_independent_per_track_state(self) -> None:
        counter = BidirectionalCounter()
        # Track 10 jitters and aborts while Track 20 cleanly crosses IN
        steps = [
            (600.0, 620.0),
            (550.0, 560.0),
            (498.0, 440.0),
            (560.0, 390.0),
            (610.0, 350.0),
        ]
        for idx, (y_abort, y_cross) in enumerate(steps):
            counter.update(
                [
                    _person_at_foot(10, 300.0, y_abort),
                    _person_at_foot(20, 700.0, y_cross),
                ],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
                frame_index=idx,
            )

        assert counter.total_crossings == 1
        assert counter.events[0].track_id == 20
        assert counter.events[0].direction is CrossingDirection.IN

    def test_missing_observations_brief_occlusion_vs_incomplete_or_long_gap(self) -> None:
        config = CountingConfig(max_gap_frames=4)
        counter = BidirectionalCounter(config)

        # Track 1: brief 2-frame occlusion right across the line (frames 0, 1, [miss 2, 3], 4, 5)
        counter.update(
            [_person_at_foot(1, 300.0, 620.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=0,
        )
        counter.update(
            [_person_at_foot(1, 300.0, 560.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=1,
        )
        counter.update([], frame_width=FRAME_W, frame_height=FRAME_H, frame_index=2)
        counter.update([], frame_width=FRAME_W, frame_height=FRAME_H, frame_index=3)
        counter.update(
            [_person_at_foot(1, 300.0, 440.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=4,
        )
        counter.update(
            [_person_at_foot(1, 300.0, 390.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=5,
        )
        assert counter.in_count == 1

        # Track 2: disappears permanently during incomplete crossing -> NOT counted
        counter.update(
            [_person_at_foot(2, 500.0, 620.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=6,
        )
        counter.update(
            [_person_at_foot(2, 500.0, 560.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=7,
        )
        counter.update(
            [_person_at_foot(2, 500.0, 498.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=8,
        )
        assert counter.in_count == 1

        # Track 3: disappears for 10 frames (> max_gap_frames=4) and reappears on other side
        counter.update(
            [_person_at_foot(3, 700.0, 620.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=9,
        )
        counter.update(
            [_person_at_foot(3, 700.0, 560.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=10,
        )
        counter.update(
            [_person_at_foot(3, 700.0, 420.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=21,
        )
        counter.update(
            [_person_at_foot(3, 700.0, 380.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
            frame_index=22,
        )
        assert counter.total_crossings == 1

    def test_counter_reset_clears_counts_events_and_track_state(self) -> None:
        counter = BidirectionalCounter()
        for y in [640.0, 570.0, 430.0, 370.0]:
            counter.update(
                [_person_at_foot(1, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.in_count == 1
        assert len(counter.events) == 1

        counter.reset()
        assert counter.in_count == 0
        assert counter.out_count == 0
        assert counter.total_crossings == 0
        assert counter.events == ()

        # Same track_id=1 on a new video staying on NEGATIVE side inherits no prior POSITIVE state
        for y in [420.0, 390.0, 360.0]:
            counter.update(
                [_person_at_foot(1, 500.0, y)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.total_crossings == 0

    def test_vertical_and_diagonal_counting_lines_and_fast_crossings(self) -> None:
        # 1. Vertical line (0.5, 0.1) -> (0.5, 0.9): left is POSITIVE, right is NEGATIVE
        v_counter = BidirectionalCounter(
            CountingConfig(line=CountingLine.from_coords(0.5, 0.1, 0.5, 0.9))
        )
        # Fast movement jumping directly from x=300 to x=700 in a single step
        for x in [220.0, 300.0, 700.0, 780.0]:
            v_counter.update(
                [_person_at_foot(1, x, 500.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert v_counter.in_count == 1
        assert v_counter.out_count == 0

        # 2. Diagonal line (0.2, 0.2) -> (0.8, 0.8):
        # Lower-left (300, 700) has positive cross product; upper-right (700, 300) is negative.
        d_counter = BidirectionalCounter(
            CountingConfig(line=CountingLine.from_coords(0.2, 0.2, 0.8, 0.8))
        )
        # Track 1 crosses lower-left -> upper-right (IN); Track 2 crosses opposite way (OUT)
        diag_steps = [
            ((300.0, 700.0), (700.0, 300.0)),
            ((380.0, 620.0), (620.0, 380.0)),
            ((620.0, 380.0), (380.0, 620.0)),
            ((700.0, 300.0), (300.0, 700.0)),
        ]
        for (x1, y1), (x2, y2) in diag_steps:
            d_counter.update(
                [
                    _person_at_foot(1, x1, y1),
                    _person_at_foot(2, x2, y2),
                ],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )

        assert d_counter.in_count == 1
        assert d_counter.out_count == 1
        assert d_counter.total_crossings == 2


class TestPhase3OcclusionAndReliabilityRegressions:
    """Phase 3 correction round regressions: Track ID 8, lower-body occlusion, height snaps."""

    def test_exact_video3_track_id_8_post_occlusion_duplicate_prevented(self) -> None:
        # Exact coordinates from Video 3 Scene 1 Track ID 8 on 1280x720 frame with y_line = 0.74
        w, h = 1280, 720
        line = CountingLine.from_coords(0.08, 0.74, 0.92, 0.74)
        counter = BidirectionalCounter(CountingConfig(line=line))

        def make_track8(nx: float, ny1: float, ny2: float) -> TrackedPerson:
            cx = nx * w
            bw = 90.0
            return TrackedPerson(
                track_id=8,
                bbox=(cx - bw / 2.0, ny1 * h, cx + bw / 2.0, ny2 * h),
                confidence=0.76,
            )

        # 1. Genuine continuous approach and OUT crossing (f=48..104, exact real frames)
        pre_occlusion = [
            (48, 0.401, 0.391, 0.719),
            (49, 0.402, 0.391, 0.720),
            (50, 0.403, 0.390, 0.722),
            (60, 0.410, 0.382, 0.735),
            (70, 0.416, 0.376, 0.740),
            (80, 0.431, 0.370, 0.746),
            (84, 0.436, 0.368, 0.751),
            (85, 0.437, 0.368, 0.753),
            (86, 0.438, 0.368, 0.756),
            (87, 0.438, 0.388, 0.758),
            (88, 0.439, 0.392, 0.761),
            (100, 0.457, 0.363, 0.768),
            (103, 0.457, 0.360, 0.771),
            (104, 0.457, 0.358, 0.773),
        ]
        for f_idx, nx, ny1, ny2 in pre_occlusion:
            counter.update(
                [make_track8(nx, ny1, ny2)],
                frame_width=w,
                frame_height=h,
                frame_index=f_idx,
            )
        assert counter.out_count == 1
        assert counter.in_count == 0

        # 2. Occluded for 29 frames (f=105..133), then 2 partial upper-body frames (f=134..135)
        #    above y=0.74 followed by leg re-appearance snapping y2 down to 0.802..0.873
        post_occlusion = [
            (134, 0.477, 0.286, 0.688),
            (135, 0.478, 0.284, 0.690),
            (136, 0.476, 0.284, 0.802),
            (137, 0.479, 0.285, 0.837),
            (138, 0.481, 0.288, 0.840),
            (139, 0.483, 0.284, 0.853),
            (140, 0.485, 0.282, 0.861),
            (141, 0.487, 0.283, 0.870),
        ]
        for f_idx, nx, ny1, ny2 in post_occlusion:
            counter.update(
                [make_track8(nx, ny1, ny2)],
                frame_width=w,
                frame_height=h,
                frame_index=f_idx,
            )

        # Must preserve ONLY the single genuine OUT crossing (no duplicate at f=137)
        assert counter.out_count == 1
        assert counter.in_count == 0
        assert len(counter.events) == 1

    def test_genuine_crossing_followed_by_temporary_lower_body_occlusion(self) -> None:
        counter = BidirectionalCounter()

        # Genuine OUT crossing (y2: 380 -> 420 -> 550 -> 590, full body height = 220 px)
        for y2 in [380.0, 420.0, 550.0, 590.0]:
            counter.update(
                [_person_at_foot(1, 500.0, y2, box_h=220.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.out_count == 1
        assert counter.in_count == 0

        # Zero missed frames: foreground occluder hides legs for 4 frames!
        # Head y1 stays ~380 while truncated y2 jumps up to 470 (< 500 line, box_h drops to 90 px)
        for truncated_y2 in [470.0, 468.0, 472.0, 469.0]:
            counter.update(
                [_person_at_foot(1, 505.0, truncated_y2, box_h=90.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        # Must NOT emit a false reverse IN crossing
        assert counter.in_count == 0
        assert counter.out_count == 1

        # Legs reappear (box_h restores to 225 px, y2 snaps back below line to 615..660)
        for y2 in [615.0, 630.0, 645.0, 660.0]:
            counter.update(
                [_person_at_foot(1, 510.0, y2, box_h=225.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        # Must NOT emit a false duplicate OUT crossing
        assert counter.out_count == 1
        assert counter.in_count == 0

    def test_legitimate_fast_crossing_with_consistent_box_height_still_counts(self) -> None:
        counter = BidirectionalCounter()
        # Rapid 1-frame sprint across y=500 (640 -> 360) with consistent 180 px body height
        for y2 in [720.0, 640.0, 360.0, 280.0]:
            counter.update(
                [_person_at_foot(3, 500.0, y2, box_h=180.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
            )
        assert counter.in_count == 1
        assert counter.out_count == 0

    def test_genuine_second_crossing_after_long_absence_is_counted(self) -> None:
        config = CountingConfig(max_gap_frames=10)
        counter = BidirectionalCounter(config)

        # 1. Initial IN crossing on frames 0..3
        for idx, y2 in enumerate([640.0, 580.0, 430.0, 370.0]):
            counter.update(
                [_person_at_foot(5, 500.0, y2, box_h=180.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
                frame_index=idx,
            )
        assert counter.in_count == 1
        assert counter.out_count == 0

        # 2. Absent for 25 frames (> max_gap_frames=10), then reappears stably on NEGATIVE
        #    for 3 consistent full-body frames (350, 390, 430) and genuinely crosses OUT (560, 620)
        return_seq = [
            (30, 350.0),
            (31, 390.0),
            (32, 430.0),
            (33, 560.0),
            (34, 620.0),
        ]
        for f_idx, y2 in return_seq:
            counter.update(
                [_person_at_foot(5, 500.0, y2, box_h=180.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
                frame_index=f_idx,
            )
        assert counter.in_count == 1
        assert counter.out_count == 1
        assert counter.total_crossings == 2

    def test_track_disappearing_during_incomplete_crossing_is_not_counted(self) -> None:
        counter = BidirectionalCounter()
        # Approaches from POSITIVE, enters deadband + 1 single unstable frame on NEGATIVE, vanishes
        for idx, y2 in enumerate([630.0, 570.0, 502.0, 470.0]):
            counter.update(
                [_person_at_foot(9, 450.0, y2, box_h=170.0)],
                frame_width=FRAME_W,
                frame_height=FRAME_H,
                frame_index=idx,
            )
        for empty_idx in range(4, 25):
            counter.update([], frame_width=FRAME_W, frame_height=FRAME_H, frame_index=empty_idx)

        assert counter.total_crossings == 0

    def test_abrupt_bbox_height_changes_and_teleport_jumps_do_not_invent_crossings(self) -> None:
        counter = BidirectionalCounter()

        # 1. Stationary person above line whose bbox abruptly stretches downward across y=500
        #    (e.g., YOLO merges foreground shadow/person: box_h jumps 150 -> 340 in 1 frame)
        counter.update(
            [_person_at_foot(11, 400.0, 430.0, box_h=150.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        counter.update(
            [_person_at_foot(11, 400.0, 435.0, box_h=152.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        counter.update(
            [_person_at_foot(11, 400.0, 625.0, box_h=340.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        counter.update(
            [_person_at_foot(11, 400.0, 630.0, box_h=342.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        assert counter.total_crossings == 0

        # 2. Unphysical single-frame teleport (> max_foot_displacement=0.45, e.g., DVR jump cut)
        counter.update(
            [_person_at_foot(12, 600.0, 820.0, box_h=160.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        counter.update(
            [_person_at_foot(12, 600.0, 800.0, box_h=160.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        counter.update(
            [_person_at_foot(12, 600.0, 220.0, box_h=160.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        counter.update(
            [_person_at_foot(12, 600.0, 200.0, box_h=160.0)],
            frame_width=FRAME_W,
            frame_height=FRAME_H,
        )
        assert counter.total_crossings == 0
