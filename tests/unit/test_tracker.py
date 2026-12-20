"""Unit tests for the Phase 2 ByteTrack person tracker module."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from peopleflow.detection.detector import (
    PERSON_CLASS_ID,
    PERSON_CLASS_NAME,
    PersonDetection,
)
from peopleflow.tracking.tracker import (
    DEFAULT_TRACKER_CONFIG,
    PersonTracker,
    TrackedPerson,
    TrackerConfig,
    TrackerConfigError,
    TrackerError,
)


def _blank_frame(height: int = 480, width: int = 640) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


class TestTrackerConfigAndStructures:
    """Tests for `TrackerConfig` validation, native YAML loading, and `TrackedPerson`."""

    def test_default_tracker_config_loads_native_bytetrack_yaml(self) -> None:
        config = TrackerConfig()
        assert config.config_path == DEFAULT_TRACKER_CONFIG
        args = config.load_ultralytics_args()
        assert args.tracker_type == "bytetrack"
        assert args.track_high_thresh == pytest.approx(0.25)
        assert args.track_low_thresh == pytest.approx(0.1)
        assert args.new_track_thresh == pytest.approx(0.25)
        assert args.track_buffer == 30
        assert args.match_thresh == pytest.approx(0.8)
        assert args.fuse_score is True

    def test_tracker_config_overrides_apply_cleanly(self) -> None:
        config = TrackerConfig(track_buffer=45, match_thresh=0.75, fuse_score=False)
        args = config.load_ultralytics_args()
        assert args.track_buffer == 45
        assert args.match_thresh == pytest.approx(0.75)
        assert args.fuse_score is False
        assert args.track_high_thresh == pytest.approx(0.25)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"config_path": "   "},
            {"track_high_thresh": 0.0},
            {"track_high_thresh": 1.2},
            {"track_low_thresh": -0.1},
            {"new_track_thresh": 0.0},
            {"track_buffer": 0},
            {"match_thresh": 1.5},
            {"track_low_thresh": 0.6, "track_high_thresh": 0.4},
        ],
    )
    def test_invalid_tracker_config_parameters_raise_value_error(
        self, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            TrackerConfig(**kwargs)  # type: ignore[arg-type]

    def test_non_bytetrack_yaml_raises_tracker_config_error(self, tmp_path: Path) -> None:
        bad_yaml = tmp_path / "wrong_tracker.yaml"
        bad_yaml.write_text(
            "tracker_type: botsort\ntrack_high_thresh: 0.5\ntrack_low_thresh: 0.1\n",
            encoding="utf-8",
        )
        config = TrackerConfig(config_path=bad_yaml)
        with pytest.raises(TrackerConfigError, match="expected 'bytetrack'"):
            config.load_ultralytics_args()

    def test_tracked_person_structure_and_validation(self) -> None:
        tracked = TrackedPerson(
            track_id=4,
            bbox=(12.4, 25.6, 110.2, 280.9),
            confidence=0.91,
        )
        assert tracked.track_id == 4
        assert tracked.bbox == (12.4, 25.6, 110.2, 280.9)
        assert tracked.int_bbox == (12, 26, 110, 281)
        assert tracked.confidence == pytest.approx(0.91)
        assert tracked.class_id == PERSON_CLASS_ID
        assert tracked.class_name == PERSON_CLASS_NAME

        with pytest.raises(ValueError, match="track_id"):
            TrackedPerson(track_id=0, bbox=(10.0, 10.0, 50.0, 50.0), confidence=0.8)

        with pytest.raises(ValueError, match="Invalid bounding box"):
            TrackedPerson(track_id=1, bbox=(80.0, 10.0, 20.0, 50.0), confidence=0.8)

        with pytest.raises(ValueError, match="person class_id"):
            TrackedPerson(track_id=1, bbox=(10.0, 10.0, 50.0, 50.0), confidence=0.8, class_id=2)


class TestPersonTrackerMockedIsolation:
    """Isolated unit tests for `PersonTracker` input filtering, error handling, and lifecycle."""

    def test_tracker_initialization_failure_raises_tracker_error(self) -> None:
        with (
            patch(
                "peopleflow.tracking.tracker.BYTETracker",
                side_effect=RuntimeError("kalman init error"),
            ),
            pytest.raises(TrackerError, match="Failed to initialize BYTETracker"),
        ):
            PersonTracker()

    def test_person_only_filtering_before_and_after_backend(self) -> None:
        mock_backend = MagicMock()
        # Return one valid person row (cls=0) and one non-person row (cls=5)
        mock_backend.update.return_value = np.array(
            [
                [10.0, 20.0, 100.0, 220.0, 1.0, 0.89, 0.0, 0.0],
                [200.0, 50.0, 350.0, 240.0, 2.0, 0.95, 5.0, 1.0],
            ],
            dtype=np.float32,
        )

        tracker = PersonTracker(tracker_backend=mock_backend)
        mixed_inputs = [
            PersonDetection(bbox=(10.0, 20.0, 100.0, 220.0), confidence=0.89),
            PersonDetection(
                bbox=(200.0, 50.0, 350.0, 240.0),
                confidence=0.95,
                class_id=5,
                class_name="bus",
            ),
        ]

        tracks = tracker.update(mixed_inputs, frame_shape=(480, 640))

        # Confirm only the single person detection was passed to BYTETracker
        passed_boxes = mock_backend.update.call_args.args[0]
        assert len(passed_boxes) == 1
        assert int(passed_boxes.cls[0]) == PERSON_CLASS_ID

        # Confirm non-person backend rows are also excluded from output
        assert len(tracks) == 1
        assert tracks[0].track_id == 1
        assert tracks[0].class_id == PERSON_CLASS_ID
        assert tracks[0].class_name == PERSON_CLASS_NAME

    def test_backend_update_failure_raises_tracker_error(self) -> None:
        mock_backend = MagicMock()
        mock_backend.update.side_effect = RuntimeError("lap solver failure")
        tracker = PersonTracker(tracker_backend=mock_backend)

        with pytest.raises(TrackerError, match="ByteTrack frame update failed"):
            tracker.update([], frame=_blank_frame())


class TestPersonTrackerNativeByteTrackBehavior:
    """Behavioral tests using Ultralytics' native `BYTETracker` engine."""

    def test_empty_detection_frames(self) -> None:
        tracker = PersonTracker()
        frame = _blank_frame()

        assert tracker.update([], frame=frame) == []
        assert tracker.update([], frame=frame) == []
        assert tracker.frames_updated == 2
        assert tracker.unique_tracks_observed == 0
        assert tracker.total_tracks_created == 0
        assert tracker.observed_track_ids == ()

    def test_persistent_id_across_consecutive_frames(self) -> None:
        tracker = PersonTracker()
        observed_ids_per_frame: list[int] = []

        for step in range(10):
            x1 = 50.0 + (step * 6.0)
            det = PersonDetection(bbox=(x1, 80.0, x1 + 70.0, 280.0), confidence=0.90)
            tracks = tracker.update([det], frame_shape=(480, 640))
            assert len(tracks) == 1
            observed_ids_per_frame.append(tracks[0].track_id)

        assert observed_ids_per_frame == [1] * 10
        assert tracker.observed_track_ids == (1,)
        assert tracker.unique_tracks_observed == 1
        assert tracker.total_tracks_created == 1

    def test_multiple_simultaneous_people_preserve_distinct_ids(self) -> None:
        tracker = PersonTracker()

        initial_tracks = tracker.update(
            [
                PersonDetection(bbox=(40.0, 80.0, 110.0, 260.0), confidence=0.92),
                PersonDetection(bbox=(240.0, 90.0, 310.0, 270.0), confidence=0.88),
                PersonDetection(bbox=(450.0, 75.0, 520.0, 265.0), confidence=0.85),
            ],
            frame_shape=(480, 640),
        )
        assert len(initial_tracks) == 3
        sorted_initial = sorted(initial_tracks, key=lambda t: t.bbox[0])
        left_id, mid_id, right_id = (t.track_id for t in sorted_initial)
        assert len({left_id, mid_id, right_id}) == 3

        for step in range(1, 8):
            shift = step * 4.0
            tracks = tracker.update(
                [
                    PersonDetection(
                        bbox=(40.0 + shift, 80.0, 110.0 + shift, 260.0), confidence=0.91
                    ),
                    PersonDetection(
                        bbox=(240.0 + shift, 90.0, 310.0 + shift, 270.0), confidence=0.89
                    ),
                    PersonDetection(
                        bbox=(450.0 - shift, 75.0, 520.0 - shift, 265.0), confidence=0.86
                    ),
                ],
                frame_shape=(480, 640),
            )
            assert len(tracks) == 3
            by_x = sorted(tracks, key=lambda t: t.bbox[0])
            assert (by_x[0].track_id, by_x[1].track_id, by_x[2].track_id) == (
                left_id,
                mid_id,
                right_id,
            )

        assert tracker.unique_tracks_observed == 3

    def test_new_person_entering_scene_and_track_disappearance(self) -> None:
        config = TrackerConfig(track_buffer=3)
        tracker = PersonTracker(config=config)

        # Frames 1-2: Only Person A is in the scene -> gets ID 1
        for step in range(2):
            tracks = tracker.update(
                [
                    PersonDetection(
                        bbox=(50.0 + step * 3, 90.0, 120.0 + step * 3, 290.0), confidence=0.9
                    )
                ],
                frame_shape=(480, 640),
            )
            assert [t.track_id for t in tracks] == [1]

        # Frames 3-5: Person B enters on the right -> Person A keeps ID 1, Person B gets ID 2
        latest_tracks: list[TrackedPerson] = []
        for step in range(2, 5):
            latest_tracks = tracker.update(
                [
                    PersonDetection(
                        bbox=(50.0 + step * 3, 90.0, 120.0 + step * 3, 290.0),
                        confidence=0.9,
                    ),
                    PersonDetection(
                        bbox=(420.0 + step * 3, 100.0, 490.0 + step * 3, 300.0),
                        confidence=0.93,
                    ),
                ],
                frame_shape=(480, 640),
            )
        assert sorted(t.track_id for t in latest_tracks) == [1, 2]

        # Frames 6-10: Person B leaves the scene completely (exceeding track_buffer=3)
        for step in range(5, 10):
            tracks = tracker.update(
                [
                    PersonDetection(
                        bbox=(50.0 + step * 3, 90.0, 120.0 + step * 3, 290.0),
                        confidence=0.9,
                    )
                ],
                frame_shape=(480, 640),
            )
            assert [t.track_id for t in tracks] == [1]

        assert tracker.observed_track_ids == (1, 2)
        assert tracker.unique_tracks_observed == 2

    def test_tracker_reset_prevents_id_leakage_across_jobs(self) -> None:
        tracker = PersonTracker()

        # Job 1: Two people tracked (IDs 1 and 2)
        for step in range(3):
            tracker.update(
                [
                    PersonDetection(
                        bbox=(30.0 + step * 2, 50.0, 100.0 + step * 2, 220.0), confidence=0.9
                    ),
                    PersonDetection(
                        bbox=(300.0 + step * 2, 60.0, 370.0 + step * 2, 230.0), confidence=0.88
                    ),
                ],
                frame_shape=(480, 640),
            )
        assert tracker.observed_track_ids == (1, 2)
        assert tracker.frames_updated == 3

        # Reset before Job 2
        tracker.reset()
        assert tracker.observed_track_ids == ()
        assert tracker.unique_tracks_observed == 0
        assert tracker.total_tracks_created == 0
        assert tracker.frames_updated == 0

        # Job 2: Single person at a completely different position starts fresh at ID 1
        job2_tracks = tracker.update(
            [PersonDetection(bbox=(500.0, 120.0, 580.0, 340.0), confidence=0.91)],
            frame_shape=(480, 640),
        )
        assert len(job2_tracks) == 1
        assert job2_tracks[0].track_id == 1
        assert tracker.observed_track_ids == (1,)
        assert tracker.total_tracks_created == 1
