"""Integration tests for VideoProcessor + PersonTracker + BidirectionalCounter."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from peopleflow.counting.counter import (
    BidirectionalCounter,
    CountingConfig,
    CountingLine,
    CrossingDirection,
)
from peopleflow.detection.detector import PersonDetection, PersonDetector
from peopleflow.tracking.tracker import PersonTracker
from peopleflow.video.processor import VideoProcessor, read_video_metadata


def _write_blank_mp4(path: Path, *, width: int, height: int, num_frames: int) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(i * 15) % 200, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _det_at_foot(
    foot_x: float, foot_y: float, *, w: float = 60.0, h: float = 150.0
) -> PersonDetection:
    return PersonDetection(
        bbox=(foot_x - (w / 2.0), foot_y - h, foot_x + (w / 2.0), foot_y),
        confidence=0.92,
    )


def test_processor_rejects_counter_without_tracker() -> None:
    detector = MagicMock(spec=PersonDetector)
    with pytest.raises(ValueError, match="requires a PersonTracker"):
        VideoProcessor(detector=detector, tracker=None, counter=BidirectionalCounter())


def test_end_to_end_processor_tracking_and_bidirectional_counting_with_reset(
    tmp_path: Path,
) -> None:
    """Verify full detection -> ByteTrack -> BidirectionalCounter -> MP4 pipeline & job reset."""
    width, height = 800, 600
    # Horizontal doorway line spanning x in [0.20, 0.80] at y = 0.50 (y = 300 px)
    doorway_cfg = CountingConfig(
        line=CountingLine.from_coords(0.20, 0.50, 0.80, 0.50),
        deadband=0.02,
    )

    # Video 1 (8 frames):
    # - Person A (x=280): crosses bottom -> top (y: 420 -> 200) => 1 IN
    # - Person B (x=500): crosses top -> bottom (y: 200 -> 420) => 1 OUT
    # - Person C (x=680): approaches doorway (y: 420 -> 302) and turns back => 0
    # - Person D (x=60): crosses y=300 outside doorway segment (x=60 < 160) => 0
    a_ys = [440, 400, 350, 300, 260, 220, 190, 180]
    b_ys = [180, 210, 250, 300, 345, 385, 420, 440]
    c_ys = [430, 390, 340, 303, 335, 380, 420, 445]
    d_ys = [430, 390, 340, 295, 250, 210, 185, 175]

    video1_detections = [
        [
            _det_at_foot(280.0, float(a_ys[i])),
            _det_at_foot(500.0, float(b_ys[i])),
            _det_at_foot(680.0, float(c_ys[i])),
            _det_at_foot(60.0, float(d_ys[i])),
        ]
        for i in range(8)
    ]

    # Video 2 (6 frames): 1 person crosses bottom -> top (y: 420 -> 200) => must report 1 IN, 0 OUT
    e_ys = [430, 380, 330, 260, 220, 190]
    video2_detections = [[_det_at_foot(400.0, float(e_ys[i]))] for i in range(6)]

    detector = MagicMock(spec=PersonDetector)
    detector.model_name = "yolo11n.pt"
    detector.device = "cpu"
    detector.detect.side_effect = video1_detections + video2_detections

    video1_in = _write_blank_mp4(tmp_path / "v1_in.mp4", width=width, height=height, num_frames=8)
    video1_out = tmp_path / "v1_counted.mp4"
    video2_in = _write_blank_mp4(tmp_path / "v2_in.mp4", width=width, height=height, num_frames=6)
    video2_out = tmp_path / "v2_counted.mp4"

    processor = VideoProcessor(
        detector=detector,
        tracker=PersonTracker(),
        counter=BidirectionalCounter(doorway_cfg),
    )

    summary1 = processor.process_video(video1_in, video1_out)
    assert summary1.tracking_enabled is True
    assert summary1.counting_enabled is True
    assert summary1.in_count == 1
    assert summary1.out_count == 1
    assert summary1.total_crossings == 2
    assert summary1.counting_config == doorway_cfg
    assert {e.direction for e in summary1.crossing_events} == {
        CrossingDirection.IN,
        CrossingDirection.OUT,
    }

    assert video1_out.exists()
    out1_meta = read_video_metadata(video1_out)
    assert (out1_meta.width, out1_meta.height, out1_meta.total_frames) == (width, height, 8)

    # Sequential job on the exact same processor must reset both tracker and counter
    summary2 = processor.process_video(video2_in, video2_out)
    assert summary2.counting_enabled is True
    assert summary2.in_count == 1
    assert summary2.out_count == 0
    assert summary2.total_crossings == 1
    assert len(summary2.crossing_events) == 1
    assert summary2.crossing_events[0].track_id == 1
    assert summary2.crossing_events[0].direction is CrossingDirection.IN
