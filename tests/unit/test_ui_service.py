"""Unit tests for the Phase 4 UI validation, line-preview, codec, and job-runner service."""

from __future__ import annotations

import io
import struct
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from peopleflow.counting.counter import (
    CountingConfig,
    CountingLine,
    CrossingDirection,
)
from peopleflow.detection.detector import PersonDetection, PersonDetector
from peopleflow.ui.service import (
    BYTES_PER_MB,
    UploadConstraints,
    describe_crossing_directions,
    extract_preview_frame,
    format_metadata_rows,
    render_counting_line_preview,
    run_counting_job,
    select_browser_fourcc,
    stage_and_validate_upload,
)
from peopleflow.video.processor import read_video_metadata


def _make_mp4_bytes(
    tmp_path: Path,
    *,
    width: int = 640,
    height: int = 360,
    fps: float = 10.0,
    num_frames: int = 20,
) -> bytes:
    """Create a valid in-memory MP4 byte payload."""
    video_file = tmp_path / f"gen_{width}x{height}_{num_frames}.mp4"
    writer = cv2.VideoWriter(
        str(video_file),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(idx * 10) % 240, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return video_file.read_bytes()


class TestUploadValidation:
    """Tests enforcing MP4 format, <= 15s duration, <= 720p resolution, and <= 25 MB size."""

    def test_valid_720p_short_mp4_passes_validation(self, tmp_path: Path) -> None:
        payload = _make_mp4_bytes(tmp_path, width=1280, height=720, fps=10.0, num_frames=30)
        staging = tmp_path / "staging"

        outcome = stage_and_validate_upload(
            io.BytesIO(payload),
            filename="walkway_clip.mp4",
            staging_dir=staging,
        )

        assert outcome.is_valid is True
        assert outcome.errors == ()
        assert outcome.upload is not None
        assert outcome.upload.original_filename == "walkway_clip.mp4"
        assert outcome.upload.width == 1280
        assert outcome.upload.height == 720
        assert outcome.upload.duration_seconds == pytest.approx(3.0, rel=0.05)
        assert outcome.upload.staged_path.exists()

        meta = read_video_metadata(outcome.upload.staged_path)
        rows = dict(format_metadata_rows(meta, outcome.upload))
        assert rows["Filename"] == "walkway_clip.mp4"
        assert rows["Resolution"] == "1280 × 720"

    def test_non_mp4_extension_rejected_and_cleaned_up(self, tmp_path: Path) -> None:
        staging = tmp_path / "staging"
        outcome = stage_and_validate_upload(
            io.BytesIO(b"fake data"),
            filename="footage.avi",
            staging_dir=staging,
        )
        assert outcome.is_valid is False
        assert outcome.upload is None
        assert any("Unsupported file format" in err for err in outcome.errors)
        assert not staging.exists() or list(staging.iterdir()) == []

    def test_empty_file_rejected_and_cleaned_up(self, tmp_path: Path) -> None:
        staging = tmp_path / "staging"
        outcome = stage_and_validate_upload(
            io.BytesIO(b""),
            filename="empty.mp4",
            staging_dir=staging,
        )
        assert outcome.is_valid is False
        assert any("empty" in err.lower() for err in outcome.errors)
        assert list(staging.iterdir()) == []

    def test_corrupt_mp4_rejected_and_cleaned_up(self, tmp_path: Path) -> None:
        staging = tmp_path / "staging"
        outcome = stage_and_validate_upload(
            io.BytesIO(b"not a valid mp4 container header"),
            filename="broken.mp4",
            staging_dir=staging,
        )
        assert outcome.is_valid is False
        assert outcome.upload is None
        assert len(outcome.errors) == 1
        assert list(staging.iterdir()) == []

    def test_oversized_file_exceeding_25mb_rejected_without_keeping_temp_file(
        self, tmp_path: Path
    ) -> None:
        staging = tmp_path / "staging"
        # Use a custom 1 MB limit to keep the test fast while exercising identical logic,
        # plus test default 25 MB threshold calculation.
        default_rules = UploadConstraints()
        assert default_rules.max_file_size_bytes == 25 * BYTES_PER_MB

        small_limit = UploadConstraints(max_file_size_mb=1.0)
        two_mb_stream = io.BytesIO(b"\x00" * (2 * BYTES_PER_MB))
        outcome = stage_and_validate_upload(
            two_mb_stream,
            filename="huge.mp4",
            staging_dir=staging,
            constraints=small_limit,
        )
        assert outcome.is_valid is False
        assert any("exceeds the 1 MB maximum limit" in err for err in outcome.errors)
        assert list(staging.iterdir()) == []

    def test_resolution_above_720p_rejected(self, tmp_path: Path) -> None:
        payload = _make_mp4_bytes(tmp_path, width=1920, height=1080, fps=10.0, num_frames=10)
        staging = tmp_path / "staging"

        outcome = stage_and_validate_upload(
            io.BytesIO(payload),
            filename="full_hd.mp4",
            staging_dir=staging,
        )
        assert outcome.is_valid is False
        assert any("1920×1080" in err and "720p" in err for err in outcome.errors)
        assert list(staging.iterdir()) == []

    def test_duration_above_15_seconds_rejected(self, tmp_path: Path) -> None:
        payload = _make_mp4_bytes(tmp_path, width=640, height=360, fps=5.0, num_frames=85)
        staging = tmp_path / "staging"

        outcome = stage_and_validate_upload(
            io.BytesIO(payload),
            filename="too_long.mp4",
            staging_dir=staging,
        )
        assert outcome.is_valid is False
        assert any("15-second maximum limit" in err for err in outcome.errors)
        assert list(staging.iterdir()) == []

    def test_exact_15_second_and_720p_boundaries(self, tmp_path: Path) -> None:
        staging = tmp_path / "staging"

        # Exactly 15.0s (150 frames @ 10.0 FPS) at exact 1280x720 -> ACCEPTED
        exact_15s = _make_mp4_bytes(tmp_path, width=1280, height=720, fps=10.0, num_frames=150)
        ok_outcome = stage_and_validate_upload(
            io.BytesIO(exact_15s),
            filename="exact_15s_720p.mp4",
            staging_dir=staging,
        )
        assert ok_outcome.is_valid is True
        assert ok_outcome.upload is not None
        assert ok_outcome.upload.duration_seconds == pytest.approx(15.0, abs=1e-3)
        assert (ok_outcome.upload.width, ok_outcome.upload.height) == (1280, 720)
        ok_outcome.upload.staged_path.unlink(missing_ok=True)

        # 15.1s (151 frames @ 10.0 FPS) -> REJECTED
        over_15s = _make_mp4_bytes(tmp_path, width=640, height=360, fps=10.0, num_frames=151)
        bad_dur = stage_and_validate_upload(
            io.BytesIO(over_15s),
            filename="over_15s.mp4",
            staging_dir=staging,
        )
        assert bad_dur.is_valid is False
        assert any("15-second" in err for err in bad_dur.errors)

        # Slightly over 720p width (1282x720) and height (1280x722) -> REJECTED
        over_w = _make_mp4_bytes(tmp_path, width=1282, height=720, fps=10.0, num_frames=10)
        over_h = _make_mp4_bytes(tmp_path, width=1280, height=722, fps=10.0, num_frames=10)
        assert (
            stage_and_validate_upload(
                io.BytesIO(over_w), filename="w.mp4", staging_dir=staging
            ).is_valid
            is False
        )
        assert (
            stage_and_validate_upload(
                io.BytesIO(over_h), filename="h.mp4", staging_dir=staging
            ).is_valid
            is False
        )

    def test_exact_25mb_accepted_and_25mb_plus_one_byte_rejected(self, tmp_path: Path) -> None:
        staging = tmp_path / "staging"
        base_mp4 = _make_mp4_bytes(tmp_path, width=320, height=240, fps=10.0, num_frames=5)
        exact_target = 25 * BYTES_PER_MB
        pad_needed = exact_target - len(base_mp4)
        assert pad_needed >= 8

        # Append a standards-compliant ISO-BMFF `free` box to reach exact 26,214,400 bytes (25 MB)
        free_box = struct.pack(">I4s", pad_needed, b"free") + (b"\x00" * (pad_needed - 8))
        exact_25mb_payload = base_mp4 + free_box
        assert len(exact_25mb_payload) == exact_target

        ok_25mb = stage_and_validate_upload(
            io.BytesIO(exact_25mb_payload),
            filename="exact_25mb.mp4",
            staging_dir=staging,
        )
        assert ok_25mb.is_valid is True
        assert ok_25mb.upload is not None
        assert ok_25mb.upload.file_size_bytes == exact_target
        ok_25mb.upload.staged_path.unlink(missing_ok=True)

        # 25 MB + 1 byte -> REJECTED
        over_25mb = exact_25mb_payload + b"\x00"
        bad_25mb = stage_and_validate_upload(
            io.BytesIO(over_25mb),
            filename="over_25mb.mp4",
            staging_dir=staging,
        )
        assert bad_25mb.is_valid is False
        assert any("25 MB maximum limit" in err for err in bad_25mb.errors)
        assert list(staging.iterdir()) == []


class TestPreviewAndJobExecution:
    """Tests for preview frame rendering, direction phrasing, codec probe, and job isolation."""

    def test_preview_rendering_and_direction_descriptions(self, tmp_path: Path) -> None:
        payload = _make_mp4_bytes(tmp_path, width=640, height=360, fps=10.0, num_frames=8)
        mp4_path = tmp_path / "preview.mp4"
        mp4_path.write_bytes(payload)

        frame = extract_preview_frame(mp4_path, frame_index=99)
        assert frame.shape == (360, 640, 3)

        horiz_cfg = CountingConfig(line=CountingLine.from_coords(0.1, 0.5, 0.9, 0.5))
        preview_rgb = render_counting_line_preview(frame, horiz_cfg)
        assert preview_rgb.shape == (360, 640, 3)
        assert not np.array_equal(preview_rgb, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        default_desc = describe_crossing_directions(horiz_cfg)
        assert "bottom-to-top" in default_desc
        assert "top-to-bottom" in default_desc

        reversed_cfg = CountingConfig(
            line=CountingLine.from_coords(0.1, 0.5, 0.9, 0.5),
            positive_to_negative_direction=CrossingDirection.OUT,
        )
        rev_desc = describe_crossing_directions(reversed_cfg)
        assert "from top-to-bottom** across the yellow segment counts as **IN**" in rev_desc

        vert_cfg = CountingConfig(line=CountingLine.from_coords(0.5, 0.1, 0.5, 0.9))
        assert "left-to-right" in describe_crossing_directions(vert_cfg)

    def test_run_counting_job_progress_browser_codec_and_second_video_isolation(
        self, tmp_path: Path
    ) -> None:
        fourcc = select_browser_fourcc(tmp_path)
        assert fourcc in {"avc1", "mp4v"}

        payload1 = _make_mp4_bytes(tmp_path, width=640, height=480, fps=15.0, num_frames=6)
        payload2 = _make_mp4_bytes(tmp_path, width=640, height=480, fps=15.0, num_frames=6)

        staging = tmp_path / "uploads"
        out_dir = tmp_path / "outputs"
        up1 = stage_and_validate_upload(
            io.BytesIO(payload1), filename="v1.mp4", staging_dir=staging
        ).upload
        up2 = stage_and_validate_upload(
            io.BytesIO(payload2), filename="v2.mp4", staging_dir=staging
        ).upload
        assert up1 is not None and up2 is not None

        def _det(x: float, foot_y: float) -> PersonDetection:
            return PersonDetection(
                bbox=(x - 30.0, foot_y - 140.0, x + 30.0, foot_y), confidence=0.9
            )

        # Video 1: two people cross IN (360 -> 140). Video 2: one crosses OUT (140 -> 360).
        v1_ys = [370.0, 330.0, 280.0, 210.0, 170.0, 140.0]
        v2_ys = [140.0, 175.0, 220.0, 280.0, 330.0, 370.0]
        v1_frames = [[_det(200.0, y), _det(420.0, y)] for y in v1_ys]
        v2_frames = [[_det(320.0, y)] for y in v2_ys]

        stub_detector = MagicMock(spec=PersonDetector)
        stub_detector.model_name = "yolo11n.pt"
        stub_detector.device = "cpu"
        stub_detector.detect.side_effect = v1_frames + v2_frames

        cfg = CountingConfig(line=CountingLine.from_coords(0.05, 0.50, 0.95, 0.50))
        progress_log: list[tuple[int, int, int, int]] = []

        res1 = run_counting_job(
            upload=up1,
            detector=stub_detector,
            counting_config=cfg,
            output_dir=out_dir,
            progress_callback=lambda d, t, i, o: progress_log.append((d, t, i, o)),
        )
        assert res1.summary.in_count == 2
        assert res1.summary.out_count == 0
        assert len(progress_log) == 6
        assert progress_log[-1] == (6, 6, 2, 0)
        assert res1.output_video_path.exists()

        # Run a second video with the same cached detector -> zero leaked IDs or counts
        res2 = run_counting_job(
            upload=up2,
            detector=stub_detector,
            counting_config=cfg,
            output_dir=out_dir,
        )
        assert res2.summary.in_count == 0
        assert res2.summary.out_count == 1
        assert res2.summary.total_crossings == 1
        assert res2.summary.crossing_events[0].track_id == 1

    def test_select_browser_fourcc_falls_back_to_mp4v_when_avc1_unavailable(
        self, tmp_path: Path
    ) -> None:
        mock_writer = MagicMock()
        mock_writer.isOpened.return_value = False
        with patch("peopleflow.ui.service.cv2.VideoWriter", return_value=mock_writer):
            assert select_browser_fourcc(tmp_path) == "mp4v"
