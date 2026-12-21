"""End-to-end Streamlit UI integration tests using `streamlit.testing.v1.AppTest`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import ultralytics
from streamlit.testing.v1 import AppTest

from peopleflow.detection.detector import DetectorError
from peopleflow.video.processor import read_video_metadata

APP_ENTRYPOINT = Path(__file__).resolve().parents[2] / "app.py"


def _build_mp4_bytes(
    tmp_path: Path,
    name: str,
    *,
    width: int = 640,
    height: int = 360,
    fps: float = 10.0,
    num_frames: int = 12,
) -> bytes:
    out_file = tmp_path / name
    writer = cv2.VideoWriter(
        str(out_file),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), fill_value=(idx * 15) % 220, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return out_file.read_bytes()


def _build_real_person_crossing_mp4(tmp_path: Path, name: str) -> bytes:
    """Create a 720p-compliant MP4 with a real person image translating upward across y=0.65."""
    asset_path = Path(ultralytics.__file__).parent / "assets" / "zidane.jpg"
    if not asset_path.exists():
        pytest.skip("Bundled zidane.jpg asset not present.")

    src = cv2.imread(str(asset_path))
    assert src is not None
    person_crop = cv2.resize(src, (320, 220))

    width, height = 640, 480
    mp4_path = tmp_path / name
    writer = cv2.VideoWriter(
        str(mp4_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (width, height),
    )
    assert writer.isOpened()
    try:
        # Translate the real person crop smoothly upward so bottom edge crosses y = 0.65 (312 px)
        for step in range(12):
            canvas = np.full((height, width, 3), 30, dtype=np.uint8)
            top_y = max(10, 210 - (step * 18))
            bot_y = top_y + 220
            canvas[top_y:bot_y, 160:480] = person_crop
            writer.write(canvas)
    finally:
        writer.release()
    return mp4_path.read_bytes()


class TestStreamlitUIWorkflow:
    """Integration tests covering upload validation, line config, inference, errors, and reset."""

    def test_upload_validation_errors_and_no_auto_processing(self, tmp_path: Path) -> None:
        at = AppTest.from_file(APP_ENTRYPOINT).run(timeout=20)
        assert len(at.exception) == 0
        assert at.title[0].value == "PeopleFlow AI"
        assert len(at.button) == 0

        with patch("peopleflow.ui.app.create_detector") as mock_create_det:
            # 1. Upload 1080p (> 720p) video -> friendly error, no Start Processing, no inference
            hd_bytes = _build_mp4_bytes(tmp_path, "hd.mp4", width=1920, height=1080, num_frames=10)
            at.file_uploader[0].upload("hd.mp4", hd_bytes, "video/mp4")
            at.run(timeout=20)
            assert len(at.exception) == 0
            assert any("720p" in e.value for e in at.error)
            assert len(at.button) == 0

            # 1b. Upload corrupted MP4 -> friendly error, no inference triggered
            at.file_uploader[0].upload("corrupt.mp4", b"not-an-mp4-stream", "video/mp4")
            at.run(timeout=20)
            assert len(at.exception) == 0
            assert len(at.error) >= 1
            assert len(at.button) == 0
            mock_create_det.assert_not_called()

        # 2. Upload valid 720p video -> shows metadata & line controls, does NOT auto-run inference
        valid_bytes = _build_mp4_bytes(
            tmp_path, "valid.mp4", width=640, height=360, fps=10.0, num_frames=20
        )
        at.file_uploader[0].upload("valid.mp4", valid_bytes, "video/mp4")
        at.run(timeout=20)
        assert len(at.exception) == 0
        assert len(at.error) == 0
        assert at.session_state["job_result"] is None
        assert at.button(key="start_processing_btn").disabled is False

        # 3. Invalid identical endpoints disable Start Processing gracefully
        at.slider(key="line_x1").set_value(0.50)
        at.slider(key="line_y1").set_value(0.50)
        at.slider(key="line_x2").set_value(0.50)
        at.slider(key="line_y2").set_value(0.50)
        at.run(timeout=20)
        assert len(at.exception) == 0
        assert any("Invalid counting line" in w.value for w in at.warning)
        assert at.button(key="start_processing_btn").disabled is True

    def test_processing_failure_displays_error_without_crashing_ui(self, tmp_path: Path) -> None:
        valid_bytes = _build_mp4_bytes(tmp_path, "ok.mp4", width=640, height=360, num_frames=10)
        at = AppTest.from_file(APP_ENTRYPOINT).run(timeout=20)
        at.file_uploader[0].upload("ok.mp4", valid_bytes, "video/mp4")
        at.run(timeout=20)

        with patch(
            "peopleflow.ui.app.create_detector",
            side_effect=DetectorError("Simulated YOLO failure"),
        ):
            at.button(key="start_processing_btn").click()
            at.run(timeout=20)

        assert len(at.exception) == 0
        assert at.session_state["job_result"] is None
        assert any(
            "Processing Failed" in e.value and "Simulated YOLO failure" in e.value for e in at.error
        )

    def test_real_end_to_end_ui_inference_and_second_video_isolation(self, tmp_path: Path) -> None:
        at = AppTest.from_file(APP_ENTRYPOINT).run(timeout=30)

        # Prefer the real supported pedestrian video if available locally, otherwise synthetic crop
        real_clip_path = Path("data/uploads/Pedestrian flow_ bottlenecks.mp4")
        if real_clip_path.exists():
            vid1_name = real_clip_path.name
            vid1_bytes = real_clip_path.read_bytes()
            x1, y1, x2, y2 = 0.48, 0.68, 0.98, 0.68
            expected_in, expected_out = 4, 0
        else:
            vid1_name = "real_crop_crossing.mp4"
            vid1_bytes = _build_real_person_crossing_mp4(tmp_path, vid1_name)
            x1, y1, x2, y2 = 0.05, 0.65, 0.95, 0.65
            expected_in, expected_out = 1, 0

        # 1. Upload Video 1 -> verify inference has NOT run yet
        at.file_uploader[0].upload(vid1_name, vid1_bytes, "video/mp4")
        at.run(timeout=30)
        assert len(at.exception) == 0
        assert at.session_state["job_result"] is None

        # 2. Configure counting line via UI sliders and click Start Processing
        at.slider(key="line_x1").set_value(x1)
        at.slider(key="line_y1").set_value(y1)
        at.slider(key="line_x2").set_value(x2)
        at.slider(key="line_y2").set_value(y2)
        at.run(timeout=30)

        at.button(key="start_processing_btn").click()
        at.run(timeout=90)

        assert len(at.exception) == 0
        assert any("Processing Completed" in s.value for s in at.success)

        metrics_by_label = {m.label: m.value for m in at.metric}
        assert metrics_by_label["IN Count"] == str(expected_in)
        assert metrics_by_label["OUT Count"] == str(expected_out)
        assert metrics_by_label["Total Crossings"] == str(expected_in + expected_out)
        assert "Processing Time" in metrics_by_label
        assert "Processing Speed" in metrics_by_label
        assert len(at.get("video")) == 1
        assert len(at.download_button) == 1

        res1 = at.session_state["job_result"]
        assert res1 is not None
        assert res1.output_video_path.exists()
        assert res1.output_video_path.stat().st_size > 0
        out1_meta = read_video_metadata(res1.output_video_path)
        assert out1_meta.total_frames == res1.summary.total_frames_processed
        assert out1_meta.width == res1.upload.width
        assert out1_meta.height == res1.upload.height

        # 3. Upload a second distinct video in the SAME UI session:
        #    - Previous results must immediately clear without auto-starting inference
        #    - Clicking Start Processing runs cleanly with zero leaked counts or track IDs
        vid2_bytes = _build_real_person_crossing_mp4(tmp_path, "second_video.mp4")
        at.file_uploader[0].upload("second_video.mp4", vid2_bytes, "video/mp4")
        at.run(timeout=30)
        assert len(at.exception) == 0
        assert at.session_state["job_result"] is None
        assert len(at.success) == 0

        at.slider(key="line_x1").set_value(0.05)
        at.slider(key="line_y1").set_value(0.65)
        at.slider(key="line_x2").set_value(0.95)
        at.slider(key="line_y2").set_value(0.65)
        at.run(timeout=30)

        at.button(key="start_processing_btn").click()
        at.run(timeout=60)

        assert len(at.exception) == 0
        assert any("Processing Completed" in s.value for s in at.success)
        res2 = at.session_state["job_result"]
        assert res2 is not None
        assert res2.summary.in_count >= 1
        assert res2.summary.out_count == 0
        # Fresh tracker reset guarantees Track IDs start at 1 on the second video
        assert res2.summary.observed_track_ids[0] == 1

    def test_h264_unavailable_fallback_communicates_limitation_and_keeps_download(
        self, tmp_path: Path
    ) -> None:
        valid_bytes = _build_mp4_bytes(tmp_path, "short.mp4", width=640, height=360, num_frames=6)
        at = AppTest.from_file(APP_ENTRYPOINT).run(timeout=20)
        at.file_uploader[0].upload("short.mp4", valid_bytes, "video/mp4")
        at.run(timeout=20)

        with patch("peopleflow.ui.service.select_browser_fourcc", return_value="mp4v"):
            at.button(key="start_processing_btn").click()
            at.run(timeout=45)

        assert len(at.exception) == 0
        assert any("Processing Completed" in s.value for s in at.success)
        # Does NOT falsely render inline HTML5 <video> for non-H.264 mp4v output
        assert len(at.get("video")) == 0
        # Clearly communicates the H.264 / mp4v fallback limitation
        assert any("H.264" in w.value and "mp4v" in w.value for w in at.warning)
        # Annotated MP4 remains downloadable
        assert len(at.download_button) == 1
