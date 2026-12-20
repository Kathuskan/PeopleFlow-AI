"""Real YOLO11n inference smoke test using Ultralytics' locally bundled street scene."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import ultralytics

from peopleflow.detection.detector import (
    PERSON_CLASS_ID,
    PERSON_CLASS_NAME,
    DetectionConfig,
    PersonDetector,
)
from peopleflow.video.processor import VideoProcessor, read_video_metadata


def _get_bundled_bus_image() -> Path:
    """Locate `bus.jpg` shipped locally inside the installed `ultralytics` package."""
    asset_path = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    if not asset_path.exists():
        pytest.skip("Ultralytics bundled asset bus.jpg is not available in this installation.")
    return asset_path


def test_real_yolo11n_video_detection_pipeline_smoke(tmp_path: Path) -> None:
    """Run real YOLO11n MP4 detection across street frames and blank frames."""
    bus_img_path = _get_bundled_bus_image()
    street_frame = cv2.imread(str(bus_img_path))
    assert street_frame is not None, "Failed to read bundled bus.jpg image."

    height, width = street_frame.shape[:2]
    blank_frame = np.zeros((height, width, 3), dtype=np.uint8)

    input_mp4 = tmp_path / "smoke_input.mp4"
    output_mp4 = tmp_path / "smoke_annotated.mp4"

    # Build a 6-frame MP4: 4 street frames (people + bus) and 2 blank frames (no people).
    writer = cv2.VideoWriter(
        str(input_mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    try:
        writer.write(street_frame)
        writer.write(street_frame)
        writer.write(blank_frame)
        writer.write(street_frame)
        writer.write(blank_frame)
        writer.write(street_frame)
    finally:
        writer.release()

    detector = PersonDetector(config=DetectionConfig())
    # Verify single-frame detection directly filters out the bus (class 5) and keeps only person (0)
    frame_detections = detector.detect(street_frame)
    assert len(frame_detections) >= 3
    assert all(d.class_id == PERSON_CLASS_ID for d in frame_detections)
    assert all(d.class_name == PERSON_CLASS_NAME for d in frame_detections)
    assert all(0.25 <= d.confidence <= 1.0 for d in frame_detections)

    processor = VideoProcessor(detector=detector)
    summary = processor.process_video(input_mp4, output_mp4)

    assert summary.total_frames_processed == 6
    assert summary.frames_with_detections == 4
    assert summary.total_person_observations >= 12
    assert summary.model_name == "yolo11n.pt"
    assert summary.inference_device in {"mps", "cuda", "cpu"}
    assert summary.processing_duration_seconds > 0.0
    assert summary.average_processing_fps > 0.0

    assert output_mp4.exists()
    out_meta = read_video_metadata(output_mp4)
    assert out_meta.width == width
    assert out_meta.height == height
    assert out_meta.total_frames == 6
