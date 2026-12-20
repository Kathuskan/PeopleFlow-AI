"""Real YOLO11n + native ByteTrack multi-frame video integration tests (Phase 2)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import ultralytics

from peopleflow.detection.detector import DetectionConfig, PersonDetector
from peopleflow.tracking.tracker import PersonTracker
from peopleflow.video.processor import VideoProcessor, read_video_metadata


def _get_bundled_bus_image() -> Path:
    """Locate `bus.jpg` shipped locally inside the installed `ultralytics` package."""
    asset_path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    if not asset_path.exists():
        pytest.skip("Ultralytics bundled asset bus.jpg is not available in this installation.")
    return asset_path


def test_real_yolo11n_and_bytetrack_panning_street_video(tmp_path: Path) -> None:
    """Run real YOLO11n + native ByteTrack over a smoothly panning multi-person street MP4."""
    street_img = cv2.imread(str(_get_bundled_bus_image()))
    assert street_img is not None
    height, width = street_img.shape[:2]

    input_mp4 = tmp_path / "panning_street.mp4"
    output_mp4 = tmp_path / "panning_street_tracked.mp4"

    # Create a 10-frame MP4 where pedestrians translate smoothly 4px/frame + 2 trailing blank frames
    writer = cv2.VideoWriter(
        str(input_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for step in range(8):
            matrix = np.float32([[1.0, 0.0, float(step * 4)], [0.0, 1.0, 0.0]])
            shifted = cv2.warpAffine(street_img, matrix, (width, height))
            writer.write(shifted)
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        writer.write(blank)
        writer.write(blank)
    finally:
        writer.release()

    detector = PersonDetector(config=DetectionConfig())
    tracker = PersonTracker()
    processor = VideoProcessor(detector=detector, tracker=tracker)

    summary = processor.process_video(input_mp4, output_mp4)

    assert summary.tracking_enabled is True
    assert summary.total_frames_processed == 10
    assert summary.frames_with_detections == 8
    assert summary.frames_with_tracked_people == 8
    # Multiple simultaneous pedestrians tracked across 8 moving frames with stable persistent IDs
    assert summary.unique_track_ids_observed >= 3
    assert summary.total_tracked_observations >= 24
    # Persistent tracking means observed IDs are far fewer than total per-frame observations
    assert summary.unique_track_ids_observed < summary.total_tracked_observations
    assert summary.total_tracks_created >= summary.unique_track_ids_observed

    assert output_mp4.exists()
    out_meta = read_video_metadata(output_mp4)
    assert out_meta.width == width
    assert out_meta.height == height
    assert out_meta.total_frames == 10


def test_real_pedestrian_footage_tracking_when_available(tmp_path: Path) -> None:
    """Run real YOLO11n + ByteTrack on real pedestrian video in `data/uploads/` if available."""
    real_video = Path("data/uploads/Pedestrian flow_ bottlenecks.mp4")
    if not real_video.exists():
        pytest.skip("Real pedestrian sample video is not present in data/uploads/.")

    output_mp4 = tmp_path / "pedestrian_flow_tracked.mp4"
    detector = PersonDetector(config=DetectionConfig())
    tracker = PersonTracker()
    processor = VideoProcessor(detector=detector, tracker=tracker)

    summary = processor.process_video(real_video, output_mp4)

    assert summary.tracking_enabled is True
    assert summary.total_frames_processed > 100
    assert summary.frames_with_tracked_people > 50
    assert summary.unique_track_ids_observed >= 2
    assert summary.unique_track_ids_observed < summary.total_tracked_observations
    assert summary.total_tracks_created >= summary.unique_track_ids_observed

    assert output_mp4.exists()
    out_meta = read_video_metadata(output_mp4)
    assert out_meta.width == summary.video_metadata.width
    assert out_meta.height == summary.video_metadata.height
