"""Unit tests for the OpenCV video processing pipeline (detection-only & ByteTrack tracking)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from peopleflow.counting.counter import BidirectionalCounter
from peopleflow.detection.detector import PersonDetection, PersonDetector
from peopleflow.tracking.tracker import PersonTracker
from peopleflow.video.annotator import FrameAnnotator
from peopleflow.video.processor import (
    VideoProcessingError,
    VideoProcessor,
    read_video_metadata,
)


def _create_synthetic_mp4(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: float = 15.0,
    num_frames: int = 5,
) -> Path:
    """Write a small valid MP4 video file for deterministic video I/O testing."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to create synthetic test MP4 with OpenCV."
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(idx * 25) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _make_stub_detector(
    per_frame_detections: list[list[PersonDetection]],
    *,
    model_name: str = "yolo11n.pt",
    device: str = "cpu",
) -> MagicMock:
    """Create a mocked `PersonDetector` returning predetermined detections per frame."""
    detector = MagicMock(spec=PersonDetector)
    detector.model_name = model_name
    detector.device = device
    detector.detect.side_effect = per_frame_detections
    return detector


class TestVideoMetadataAndDetectionOnlyRegression:
    """Phase 1 regression tests: metadata reading, detection-only pipeline, cleanup, errors."""

    def test_read_video_metadata(self, tmp_path: Path) -> None:
        video_path = _create_synthetic_mp4(
            tmp_path / "sample.mp4",
            width=320,
            height=240,
            fps=15.0,
            num_frames=6,
        )

        metadata = read_video_metadata(video_path)
        assert metadata.path == video_path
        assert metadata.width == 320
        assert metadata.height == 240
        assert metadata.fps == pytest.approx(15.0, rel=1e-2)
        assert metadata.total_frames == 6

    def test_phase1_detection_only_regression_and_statistics(self, tmp_path: Path) -> None:
        input_video = _create_synthetic_mp4(
            tmp_path / "input.mp4",
            width=400,
            height=300,
            fps=20.0,
            num_frames=4,
        )
        output_video = tmp_path / "outputs" / "annotated.mp4"

        # 4 frames: 2 detections, 0 detections, 1 detection, 0 detections -> 3 total observations
        detections_by_frame = [
            [
                PersonDetection(bbox=(20.0, 30.0, 100.0, 220.0), confidence=0.90),
                PersonDetection(bbox=(150.0, 40.0, 240.0, 230.0), confidence=0.76),
            ],
            [],
            [PersonDetection(bbox=(80.0, 50.0, 170.0, 250.0), confidence=0.84)],
            [],
        ]
        detector = _make_stub_detector(detections_by_frame, model_name="yolo11n.pt", device="mps")
        processor = VideoProcessor(detector=detector, annotator=FrameAnnotator())

        summary = processor.process_video(input_video, output_video)

        assert detector.detect.call_count == 4
        assert summary.video_metadata.width == 400
        assert summary.video_metadata.height == 300
        assert summary.output_path == output_video
        assert summary.total_frames_processed == 4
        assert summary.frames_with_detections == 2
        assert summary.total_person_observations == 3
        assert summary.processing_duration_seconds > 0.0
        assert summary.average_processing_fps > 0.0
        assert summary.model_name == "yolo11n.pt"
        assert summary.inference_device == "mps"

        # Tracking fields remain disabled/zero in Phase 1 detection-only mode
        assert summary.tracking_enabled is False
        assert summary.frames_with_tracked_people == 0
        assert summary.total_tracked_observations == 0
        assert summary.unique_track_ids_observed == 0
        assert summary.observed_track_ids == ()
        assert summary.total_tracks_created == 0

        assert output_video.exists()
        out_meta = read_video_metadata(output_video)
        assert out_meta.width == 400
        assert out_meta.height == 300
        assert out_meta.total_frames == 4

    def test_resource_cleanup_on_detector_error(self, tmp_path: Path) -> None:
        input_video = tmp_path / "dummy.mp4"
        input_video.write_bytes(b"placeholder")
        output_video = tmp_path / "out.mp4"

        fake_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 320.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
            cv2.CAP_PROP_FPS: 25.0,
            cv2.CAP_PROP_FRAME_COUNT: 2.0,
        }[prop]
        mock_capture.read.side_effect = [(True, fake_frame), (False, None)]

        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        failing_detector = MagicMock(spec=PersonDetector)
        failing_detector.detect.side_effect = RuntimeError("mid-stream failure")

        processor = VideoProcessor(detector=failing_detector)

        with (
            patch("peopleflow.video.processor.cv2.VideoCapture", return_value=mock_capture),
            patch("peopleflow.video.processor.cv2.VideoWriter", return_value=mock_writer),
            pytest.raises(RuntimeError, match="mid-stream failure"),
        ):
            processor.process_video(input_video, output_video)

        mock_capture.release.assert_called_once()
        mock_writer.release.assert_called_once()

    def test_missing_video_raises_file_not_found(self, tmp_path: Path) -> None:
        detector = _make_stub_detector([])
        processor = VideoProcessor(detector=detector)
        with pytest.raises(FileNotFoundError):
            processor.process_video(tmp_path / "missing.mp4")

    def test_directory_input_raises_video_processing_error(self, tmp_path: Path) -> None:
        detector = _make_stub_detector([])
        processor = VideoProcessor(detector=detector)
        with pytest.raises(VideoProcessingError, match="not a regular file"):
            processor.process_video(tmp_path)

    def test_corrupt_non_video_file_raises_video_processing_error(self, tmp_path: Path) -> None:
        corrupt_file = tmp_path / "corrupt.mp4"
        corrupt_file.write_text("this is not a valid mp4 binary container", encoding="utf-8")

        detector = _make_stub_detector([])
        processor = VideoProcessor(detector=detector)
        with pytest.raises(VideoProcessingError):
            processor.process_video(corrupt_file)

    def test_zero_readable_frames_raises_video_processing_error(self, tmp_path: Path) -> None:
        empty_video = tmp_path / "empty_stream.mp4"
        empty_video.write_bytes(b"placeholder")

        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 320.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
            cv2.CAP_PROP_FPS: 30.0,
            cv2.CAP_PROP_FRAME_COUNT: 0.0,
        }[prop]
        mock_capture.read.return_value = (False, None)

        detector = _make_stub_detector([])
        processor = VideoProcessor(detector=detector)

        with (
            patch("peopleflow.video.processor.cv2.VideoCapture", return_value=mock_capture),
            pytest.raises(VideoProcessingError, match="No readable video frames"),
        ):
            processor.process_video(empty_video)

        mock_capture.release.assert_called_once()


class TestVideoProcessorTrackingIntegration:
    """Phase 2 tests: ByteTrack integration, statistics, job isolation, and error cleanup."""

    def test_tracking_pipeline_statistics_and_unconfirmed_vs_observed_tracks(
        self, tmp_path: Path
    ) -> None:
        input_video = _create_synthetic_mp4(
            tmp_path / "track_in.mp4",
            width=640,
            height=480,
            fps=25.0,
            num_frames=5,
        )
        output_video = tmp_path / "track_out.mp4"

        # Person 1 persists across frames 1, 2, 3, 4; frame 2 also has a 1-frame noise box
        # (creates an unconfirmed track ID 2 that is never confirmed); frame 5 is empty.
        detections_by_frame = [
            [PersonDetection(bbox=(60.0, 80.0, 140.0, 280.0), confidence=0.92)],
            [
                PersonDetection(bbox=(64.0, 80.0, 144.0, 280.0), confidence=0.91),
                PersonDetection(bbox=(480.0, 100.0, 550.0, 290.0), confidence=0.85),
            ],
            [PersonDetection(bbox=(68.0, 80.0, 148.0, 280.0), confidence=0.90)],
            [PersonDetection(bbox=(72.0, 80.0, 152.0, 280.0), confidence=0.89)],
            [],
        ]
        detector = _make_stub_detector(detections_by_frame)
        tracker = PersonTracker()
        processor = VideoProcessor(detector=detector, tracker=tracker)

        summary = processor.process_video(input_video, output_video)

        assert summary.tracking_enabled is True
        assert summary.total_frames_processed == 5
        assert summary.frames_with_detections == 4
        assert summary.total_person_observations == 5
        assert summary.frames_with_tracked_people == 4
        assert summary.total_tracked_observations == 4
        assert summary.unique_track_ids_observed == 1
        assert summary.observed_track_ids == (1,)
        assert summary.total_tracks_created == 2

        out_meta = read_video_metadata(output_video)
        assert out_meta.width == 640
        assert out_meta.height == 480
        assert out_meta.fps == pytest.approx(25.0, rel=1e-2)
        assert out_meta.total_frames == 5

    def test_no_id_or_state_leakage_across_sequential_video_jobs(self, tmp_path: Path) -> None:
        video_a = _create_synthetic_mp4(tmp_path / "a.mp4", width=640, height=480, num_frames=3)
        video_b = _create_synthetic_mp4(tmp_path / "b.mp4", width=640, height=480, num_frames=3)

        # Video A has 2 people (IDs 1 and 2). Video B has 1 person in a new region -> must get ID 1.
        detections_seq = [
            # Video A (3 frames)
            [
                PersonDetection(bbox=(40.0, 60.0, 110.0, 240.0), confidence=0.91),
                PersonDetection(bbox=(260.0, 70.0, 330.0, 250.0), confidence=0.88),
            ],
            [
                PersonDetection(bbox=(44.0, 60.0, 114.0, 240.0), confidence=0.90),
                PersonDetection(bbox=(264.0, 70.0, 334.0, 250.0), confidence=0.89),
            ],
            [
                PersonDetection(bbox=(48.0, 60.0, 118.0, 240.0), confidence=0.92),
                PersonDetection(bbox=(268.0, 70.0, 338.0, 250.0), confidence=0.87),
            ],
            # Video B (3 frames)
            [PersonDetection(bbox=(500.0, 120.0, 580.0, 320.0), confidence=0.93)],
            [PersonDetection(bbox=(504.0, 120.0, 584.0, 320.0), confidence=0.92)],
            [PersonDetection(bbox=(508.0, 120.0, 588.0, 320.0), confidence=0.91)],
        ]
        detector = _make_stub_detector(detections_seq)
        shared_tracker = PersonTracker()
        processor = VideoProcessor(detector=detector, tracker=shared_tracker)

        summary_a = processor.process_video(video_a)
        summary_b = processor.process_video(video_b)

        assert summary_a.observed_track_ids == (1, 2)
        assert summary_a.unique_track_ids_observed == 2

        assert summary_b.observed_track_ids == (1,)
        assert summary_b.unique_track_ids_observed == 1
        assert summary_b.total_tracks_created == 1
        assert summary_b.total_tracked_observations == 3

    def test_resource_cleanup_on_tracker_error(self, tmp_path: Path) -> None:
        input_video = tmp_path / "dummy_track.mp4"
        input_video.write_bytes(b"placeholder")
        output_video = tmp_path / "out_track.mp4"

        fake_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 320.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
            cv2.CAP_PROP_FPS: 25.0,
            cv2.CAP_PROP_FRAME_COUNT: 2.0,
        }[prop]
        mock_capture.read.side_effect = [(True, fake_frame), (False, None)]

        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        detector = _make_stub_detector(
            [[PersonDetection(bbox=(20.0, 30.0, 90.0, 180.0), confidence=0.9)]]
        )
        failing_tracker = MagicMock(spec=PersonTracker)
        failing_tracker.update.side_effect = RuntimeError("tracker crash mid-video")

        processor = VideoProcessor(detector=detector, tracker=failing_tracker)

        with (
            patch("peopleflow.video.processor.cv2.VideoCapture", return_value=mock_capture),
            patch("peopleflow.video.processor.cv2.VideoWriter", return_value=mock_writer),
            pytest.raises(RuntimeError, match="tracker crash mid-video"),
        ):
            processor.process_video(input_video, output_video)

        mock_capture.release.assert_called_once()
        mock_writer.release.assert_called_once()

    def test_resource_cleanup_on_counter_error(self, tmp_path: Path) -> None:
        input_video = tmp_path / "dummy_count.mp4"
        input_video.write_bytes(b"placeholder")
        output_video = tmp_path / "out_count.mp4"

        fake_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        mock_capture = MagicMock()
        mock_capture.isOpened.return_value = True
        mock_capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_WIDTH: 320.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 240.0,
            cv2.CAP_PROP_FPS: 25.0,
            cv2.CAP_PROP_FRAME_COUNT: 2.0,
        }[prop]
        mock_capture.read.side_effect = [(True, fake_frame), (False, None)]

        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = True

        detector = _make_stub_detector(
            [[PersonDetection(bbox=(20.0, 30.0, 90.0, 180.0), confidence=0.9)]]
        )
        failing_counter = MagicMock(spec=BidirectionalCounter)
        failing_counter.update.side_effect = RuntimeError("counter failure mid-video")

        processor = VideoProcessor(
            detector=detector,
            tracker=PersonTracker(),
            counter=failing_counter,
        )

        with (
            patch("peopleflow.video.processor.cv2.VideoCapture", return_value=mock_capture),
            patch("peopleflow.video.processor.cv2.VideoWriter", return_value=mock_writer),
            pytest.raises(RuntimeError, match="counter failure mid-video"),
        ):
            processor.process_video(input_video, output_video)

        mock_capture.release.assert_called_once()
        mock_writer.release.assert_called_once()
