"""Unit tests for detection-only and tracked-person frame annotation."""

from __future__ import annotations

import numpy as np
import pytest

from peopleflow.counting.counter import CountingLine
from peopleflow.detection.detector import PersonDetection
from peopleflow.tracking.tracker import TrackedPerson
from peopleflow.video.annotator import AnnotationStyle, FrameAnnotator


class TestFrameAnnotator:
    """Tests for bounding box drawing, detection/tracking labels, dimensions, and copy control."""

    def test_annotated_frame_preserves_dimensions_and_does_not_mutate_by_default(self) -> None:
        original = np.zeros((360, 640, 3), dtype=np.uint8)
        detections = [
            PersonDetection(bbox=(40.0, 50.0, 180.0, 320.0), confidence=0.88),
            PersonDetection(bbox=(260.0, 70.0, 380.0, 310.0), confidence=0.53),
        ]

        annotator = FrameAnnotator()
        annotated = annotator.annotate(original, detections)

        assert annotated.shape == original.shape
        assert annotated.dtype == original.dtype
        # Input frame remains untouched when copy=True (default).
        assert int(original.sum()) == 0
        # Annotated frame contains drawn box and confidence label pixels.
        assert int(annotated.sum()) > 0

    def test_annotate_in_place_avoids_extra_copy(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        detections = [PersonDetection(bbox=(20.0, 30.0, 100.0, 200.0), confidence=0.75)]

        annotator = FrameAnnotator()
        returned = annotator.annotate(frame, detections, copy=False)

        assert returned is frame
        assert returned.shape == (240, 320, 3)
        assert int(frame.sum()) > 0

    def test_empty_detections_leaves_pixels_unchanged(self) -> None:
        original = np.full((200, 300, 3), fill_value=42, dtype=np.uint8)
        annotator = FrameAnnotator()

        annotated = annotator.annotate(original, [])
        assert annotated.shape == original.shape
        assert np.array_equal(annotated, original)

    def test_edge_bounding_boxes_clamp_safely_within_frame(self) -> None:
        frame = np.zeros((180, 240, 3), dtype=np.uint8)
        # Box right against top-left and extending slightly past bottom-right
        edge_detection = PersonDetection(bbox=(0.0, 0.0, 260.0, 200.0), confidence=0.95)

        annotator = FrameAnnotator(style=AnnotationStyle(box_thickness=2))
        annotated = annotator.annotate(frame, [edge_detection])

        assert annotated.shape == (180, 240, 3)
        assert int(annotated.sum()) > 0

    def test_label_format_contains_class_and_confidence_without_track_id(self) -> None:
        det = PersonDetection(bbox=(10.0, 10.0, 50.0, 100.0), confidence=0.826)
        label = FrameAnnotator.format_label(det)
        assert label == "person 0.83"
        assert "id" not in label.lower()

    def test_tracking_label_format_and_annotate_tracks(self) -> None:
        track = TrackedPerson(track_id=4, bbox=(30.0, 40.0, 140.0, 260.0), confidence=0.914)
        assert FrameAnnotator.format_track_label(track) == "Person ID: 4 | 0.91"

        original = np.zeros((320, 480, 3), dtype=np.uint8)
        annotator = FrameAnnotator()
        annotated = annotator.annotate_tracks(original, [track])

        assert annotated.shape == original.shape
        assert int(original.sum()) == 0
        assert int(annotated.sum()) > 0

        # Empty track list preserves frame pixels identically
        blank_copy = annotator.annotate_tracks(original, [])
        assert np.array_equal(blank_copy, original)

    def test_counting_annotation_renders_line_hud_and_tracks_within_bounds(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        tracks = [TrackedPerson(track_id=2, bbox=(60.0, 50.0, 130.0, 210.0), confidence=0.93)]
        line = CountingLine.from_coords(0.0, 0.5, 1.0, 0.5)

        annotator = FrameAnnotator()
        assert FrameAnnotator.format_counts_label(3, 5) == "IN: 3 | OUT: 5"

        annotated = annotator.annotate_counting(
            frame,
            tracks,
            counting_line=line,
            in_count=3,
            out_count=5,
        )
        assert annotated.shape == frame.shape
        assert int(frame.sum()) == 0
        assert int(annotated.sum()) > 0

        # Tiny frame and corner-to-corner line still clamp cleanly inside bounds
        tiny = np.zeros((40, 60, 3), dtype=np.uint8)
        tiny_annotated = annotator.annotate_counting(
            tiny,
            [],
            counting_line=CountingLine.from_coords(0.0, 0.0, 1.0, 1.0),
            in_count=12,
            out_count=9,
        )
        assert tiny_annotated.shape == (40, 60, 3)

        with pytest.raises(ValueError, match="non-negative"):
            annotator.annotate_counting(
                frame,
                tracks,
                counting_line=line,
                in_count=-1,
                out_count=0,
            )

    def test_invalid_frame_raises_value_error(self) -> None:
        annotator = FrameAnnotator()
        with pytest.raises(ValueError, match="shape"):
            annotator.annotate(np.zeros((100, 100), dtype=np.uint8), [])
