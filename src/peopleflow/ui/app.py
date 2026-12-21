"""Streamlit web application for PeopleFlow AI (Phase 4)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from peopleflow.counting.counter import (
    CountingConfig,
    CountingLine,
    CrossingDirection,
)
from peopleflow.detection.detector import (
    DetectionConfig,
    DetectorError,
    PersonDetector,
)
from peopleflow.tracking.tracker import TrackerError
from peopleflow.ui.service import (
    LINE_PRESETS,
    MAX_ASSESSMENT_DURATION_SECONDS,
    MAX_ASSESSMENT_FILE_SIZE_MB,
    MAX_ASSESSMENT_HEIGHT,
    MAX_ASSESSMENT_WIDTH,
    UIJobResult,
    UploadValidationOutcome,
    ValidatedUpload,
    describe_crossing_directions,
    extract_preview_frame,
    render_counting_line_preview,
    run_counting_job,
    stage_and_validate_upload,
)
from peopleflow.video.processor import VideoProcessingError

_PRESET_MAP = {preset.name: preset for preset in LINE_PRESETS}
_DIRECTION_DEFAULT_LABEL = "Default (Positive → Negative side = IN)"
_DIRECTION_REVERSED_LABEL = "Reversed (Negative → Positive side = IN)"


def create_detector() -> PersonDetector:
    """Instantiate an isolated per-job `PersonDetector` instance.

    Ultralytics `YOLO` predictors mutate internal model/predictor attributes during setup and
    inference, so creating a fresh detector per processing job (~65 ms from local weights)
    avoids cross-session concurrency hazards across simultaneous Streamlit users.
    """
    return PersonDetector(config=DetectionConfig())


def _ensure_session_defaults() -> Path:
    """Initialize required `st.session_state` keys and per-session temporary directory."""
    if "session_temp_dir" not in st.session_state:
        st.session_state["session_temp_dir"] = tempfile.TemporaryDirectory(prefix="peopleflow_ui_")

    defaults: dict[str, Any] = {
        "upload_token": None,
        "validation_outcome": None,
        "job_result": None,
        "job_error": None,
        "line_preset": LINE_PRESETS[0].name,
        "line_x1": LINE_PRESETS[0].x1,
        "line_y1": LINE_PRESETS[0].y1,
        "line_x2": LINE_PRESETS[0].x2,
        "line_y2": LINE_PRESETS[0].y2,
        "direction_choice": _DIRECTION_DEFAULT_LABEL,
        "preview_frame_idx": 0,
    }
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val

    temp_dir_obj: tempfile.TemporaryDirectory[str] = st.session_state["session_temp_dir"]
    return Path(temp_dir_obj.name)


def _apply_selected_preset() -> None:
    """Sync coordinate sliders when the user picks a named counting-line preset."""
    selected_name = str(st.session_state.get("line_preset", LINE_PRESETS[0].name))
    preset = _PRESET_MAP.get(selected_name)
    if preset is not None and selected_name != "Custom Endpoints":
        st.session_state["line_x1"] = preset.x1
        st.session_state["line_y1"] = preset.y1
        st.session_state["line_x2"] = preset.x2
        st.session_state["line_y2"] = preset.y2


def _clear_previous_job_files() -> None:
    """Remove any previous temporary annotated output file before starting or switching jobs."""
    prev_result: UIJobResult | None = st.session_state.get("job_result")
    if prev_result is not None:
        prev_result.output_video_path.unlink(missing_ok=True)
    st.session_state["job_result"] = None
    st.session_state["job_error"] = None


def _handle_video_upload(uploaded_file: Any, session_dir: Path) -> UploadValidationOutcome | None:
    """Stage and validate a newly uploaded file without triggering inference."""
    if uploaded_file is None:
        if st.session_state.get("upload_token") is not None:
            _clear_previous_job_files()
            prev_outcome: UploadValidationOutcome | None = st.session_state.get(
                "validation_outcome"
            )
            if prev_outcome is not None and prev_outcome.upload is not None:
                prev_outcome.upload.staged_path.unlink(missing_ok=True)
            st.session_state["upload_token"] = None
            st.session_state["validation_outcome"] = None
        return None

    file_size = getattr(uploaded_file, "size", None)
    token = (str(uploaded_file.name), int(file_size) if file_size is not None else -1)

    if st.session_state.get("upload_token") != token:
        _clear_previous_job_files()
        old_outcome: UploadValidationOutcome | None = st.session_state.get("validation_outcome")
        if old_outcome is not None and old_outcome.upload is not None:
            old_outcome.upload.staged_path.unlink(missing_ok=True)

        outcome = stage_and_validate_upload(
            uploaded_file,
            filename=str(uploaded_file.name),
            staging_dir=session_dir / "uploads",
        )
        st.session_state["upload_token"] = token
        st.session_state["validation_outcome"] = outcome
        if outcome.is_valid and outcome.upload is not None:
            # Default preview frame to ~10% into the clip so fade-ins show visible scene context
            st.session_state["preview_frame_idx"] = min(
                max(0, outcome.upload.total_frames // 10),
                max(0, outcome.upload.total_frames - 1),
            )

    cached: UploadValidationOutcome | None = st.session_state.get("validation_outcome")
    return cached


def _render_upload_metadata(upload: ValidatedUpload) -> None:
    """Display concise metadata metrics for the validated input video."""
    st.subheader("Uploaded Video Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Resolution", f"{upload.width} × {upload.height}")
    col2.metric("Duration", f"{upload.duration_seconds:.2f} s")
    col3.metric("Frame Rate", f"{upload.fps:.2f} FPS")
    col4.metric("File Size", f"{upload.file_size_mb:.2f} MB")


def _render_line_configuration(upload: ValidatedUpload) -> CountingConfig | None:
    """Render counting-line controls and visual directional preview on a video frame."""
    st.subheader("2. Configure Counting Line & Direction")
    ctrl_col, preview_col = st.columns([1, 1.35], gap="large")

    with ctrl_col:
        st.selectbox(
            "Line Preset",
            options=[p.name for p in LINE_PRESETS],
            key="line_preset",
            on_change=_apply_selected_preset,
            help="Choose a quick preset or fine-tune normalized endpoint coordinates below.",
        )

        c1, c2 = st.columns(2)
        x1 = c1.slider("Start X (x1)", 0.0, 1.0, step=0.01, key="line_x1")
        y1 = c2.slider("Start Y (y1)", 0.0, 1.0, step=0.01, key="line_y1")

        c3, c4 = st.columns(2)
        x2 = c3.slider("End X (x2)", 0.0, 1.0, step=0.01, key="line_x2")
        y2 = c4.slider("End Y (y2)", 0.0, 1.0, step=0.01, key="line_y2")

        direction_choice = st.radio(
            "Crossing Direction Mapping",
            options=[_DIRECTION_DEFAULT_LABEL, _DIRECTION_REVERSED_LABEL],
            key="direction_choice",
            help="Flip this if IN and OUT arrows on the preview point opposite your doorway.",
        )

        max_frame_idx = max(0, upload.total_frames - 1)
        if max_frame_idx > 0:
            preview_idx = st.slider(
                "Preview Frame",
                min_value=0,
                max_value=max_frame_idx,
                key="preview_frame_idx",
                help="Scrub to a frame with visible pedestrians to align the counting line.",
            )
        else:
            preview_idx = 0

    pos_to_neg = (
        CrossingDirection.IN
        if direction_choice == _DIRECTION_DEFAULT_LABEL
        else CrossingDirection.OUT
    )

    try:
        line = CountingLine.from_coords(x1, y1, x2, y2)
        config = CountingConfig(
            line=line,
            positive_to_negative_direction=pos_to_neg,
        )
    except ValueError as exc:
        with preview_col:
            st.warning(
                f"Invalid counting line: {exc} Adjust the endpoints so Start and End differ."
            )
        return None

    with preview_col:
        try:
            raw_frame = extract_preview_frame(upload.staged_path, frame_index=preview_idx)
            preview_rgb = render_counting_line_preview(raw_frame, config)
            st.image(
                preview_rgb,
                caption=(
                    f"Preview frame {preview_idx} / {max_frame_idx} — "
                    f"Line ({x1:.2f}, {y1:.2f}) → ({x2:.2f}, {y2:.2f})"
                ),
                width="stretch",
            )
            st.info(describe_crossing_directions(config))
        except Exception as exc:
            st.warning(f"Could not render preview frame: {exc}")

    return config


def _execute_processing_with_progress(
    *,
    upload: ValidatedUpload,
    config: CountingConfig,
    session_dir: Path,
) -> None:
    """Run YOLO11n + ByteTrack + BidirectionalCounter while updating UI progress widgets."""
    _clear_previous_job_files()

    status_box = st.empty()
    progress_bar = st.progress(0.0, text="Initializing YOLO11n detector and ByteTrack...")

    def _on_frame_progress(
        frames_done: int,
        total_frames: int,
        cur_in: int,
        cur_out: int,
    ) -> None:
        denom = max(total_frames, frames_done, 1)
        fraction = min(1.0, max(0.0, frames_done / float(denom)))
        if frames_done == 1 or frames_done % 5 == 0 or frames_done >= total_frames:
            progress_bar.progress(
                fraction,
                text=(
                    f"Processed {frames_done} / {denom} frames ({fraction * 100:.0f}%) — "
                    f"Live counts: IN {cur_in} | OUT {cur_out}"
                ),
            )

    try:
        status_box.info(
            "Running person detection, tracking, and bidirectional crossing analysis..."
        )
        detector = create_detector()
        result = run_counting_job(
            upload=upload,
            detector=detector,
            counting_config=config,
            output_dir=session_dir / "outputs",
            progress_callback=_on_frame_progress,
        )
        progress_bar.progress(1.0, text="Video processing finished.")
        status_box.empty()
        progress_bar.empty()
        st.session_state["job_result"] = result
        st.session_state["job_error"] = None
    except (DetectorError, TrackerError, VideoProcessingError, ValueError) as exc:
        status_box.empty()
        progress_bar.empty()
        st.session_state["job_result"] = None
        st.session_state["job_error"] = str(exc)
    except Exception as exc:
        status_box.empty()
        progress_bar.empty()
        st.session_state["job_result"] = None
        st.session_state["job_error"] = f"Unexpected error during video processing: {exc}"


def _render_results_section() -> None:
    """Display processing failure messages or completed counts and annotated output video."""
    job_error: str | None = st.session_state.get("job_error")
    job_result: UIJobResult | None = st.session_state.get("job_result")

    if job_error is not None:
        st.subheader("4. Processing Status")
        st.error(f"**Processing Failed** — {job_error}")
        return

    if job_result is None:
        return

    summary = job_result.summary
    upload = job_result.upload
    meta = summary.video_metadata

    st.subheader("4. Processing Results")
    st.success(
        f"**Processing Completed** — Analyzed {summary.total_frames_processed} frames from "
        f"`{upload.original_filename}`."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("IN Count", summary.in_count)
    m2.metric("OUT Count", summary.out_count)
    m3.metric("Total Crossings", summary.total_crossings)
    m4.metric("Processing Time", f"{summary.processing_duration_seconds:.2f} s")
    m5.metric("Processing Speed", f"{summary.average_processing_fps:.1f} FPS")

    vid_col, info_col = st.columns([1.45, 1], gap="large")

    with vid_col:
        st.markdown("#### Annotated Output Video")
        if job_result.output_video_path.exists():
            if job_result.is_browser_playable:
                st.video(str(job_result.output_video_path))
            else:
                st.warning(
                    "Inline browser video playback is unavailable because an H.264 (`avc1`) "
                    f"encoder was not available in this environment (output encoded with "
                    f"`{job_result.output_fourcc}` fallback). Download the annotated MP4 "
                    "below to view it in a desktop media player."
                )
            out_stem = Path(upload.original_filename).stem
            with job_result.output_video_path.open("rb") as video_stream:
                st.download_button(
                    label="Download Annotated MP4",
                    data=video_stream,
                    file_name=f"{out_stem}_peopleflow_counted.mp4",
                    mime="video/mp4",
                    on_click="ignore",
                )
        else:
            st.error("Annotated output video file could not be found on disk.")

    with info_col:
        st.markdown("#### Video & Pipeline Details")
        line = (
            summary.counting_config.line if summary.counting_config is not None else CountingLine()
        )
        details = [
            f"- **Source File**: `{upload.original_filename}` ({upload.file_size_mb:.2f} MB)",
            f"- **Dimensions**: `{meta.width} × {meta.height}` px",
            (
                f"- **Source FPS & Duration**: `{meta.fps:.2f} FPS` "
                f"(`{upload.duration_seconds:.2f} s`)"
            ),
            f"- **Frames Processed**: `{summary.total_frames_processed}`",
            f"- **Detection Model**: `{summary.model_name}` on `{summary.inference_device}`",
            f"- **Confirmed Track IDs Observed**: `{summary.unique_track_ids_observed}`",
            (
                f"- **Counting Line**: `({line.x1:.2f}, {line.y1:.2f})` → "
                f"`({line.x2:.2f}, {line.y2:.2f})`"
            ),
        ]
        st.markdown("\n".join(details))

        if summary.crossing_events:
            with st.expander(f"Confirmed Crossing Events ({len(summary.crossing_events)})"):
                event_rows = [
                    {
                        "Frame": ev.frame_index,
                        "Time (s)": round(ev.frame_index / meta.fps, 2) if meta.fps > 0 else 0.0,
                        "Track ID": ev.track_id,
                        "Direction": ev.direction.value,
                    }
                    for ev in summary.crossing_events
                ]
                st.dataframe(event_rows, hide_index=True, width="stretch")


def _render_limitations_section() -> None:
    """Render concise guidance on supported camera assumptions and known limitations."""
    with st.expander("Camera Assumptions & Accuracy Limitations", expanded=True):
        st.markdown(
            "\n".join(
                [
                    "**Reliable bidirectional counting assumes:**",
                    (
                        "- **Stationary camera**: Fixed camera mounting without panning, "
                        "tilting, or walking camera motion."
                    ),
                    (
                        "- **Stable ground-plane projection**: Elevated or angled viewpoint "
                        "where image coordinates map consistently to floor positions."
                    ),
                    (
                        "- **Visible lower-body reference points**: Each pedestrian's "
                        "bounding-box bottom-centre (feet) remains visible and unoccluded."
                    ),
                    (
                        "- **Two-sided line placement**: Counting line positioned with clear "
                        "floor margin so people are observed on both sides."
                    ),
                    "",
                    "**Factors that can reduce accuracy:**",
                    (
                        "- **Detection merging & heavy occlusion**: Closely overlapping people "
                        "(e.g., pairs under one umbrella or dense queues) may merge into one "
                        "YOLO detection or hide lower-body reference points."
                    ),
                    (
                        "- **Tracker ID switches**: Native ByteTrack uses motion and box "
                        "overlap without appearance re-identification; crossovers directly on "
                        "the counting line can switch track IDs."
                    ),
                    (
                        "- **Moving cameras**: Handheld or gimbal camera motion sweeps fixed "
                        "screen lines across stationary pedestrians."
                    ),
                ]
            )
        )


def main() -> None:
    """Render and coordinate the PeopleFlow AI Streamlit web interface."""
    st.set_page_config(
        page_title="PeopleFlow AI — Bidirectional People Counter",
        layout="wide",
    )

    session_dir = _ensure_session_defaults()

    st.title("PeopleFlow AI")
    st.caption(
        "Detect pedestrians with YOLO11n, track movements with ByteTrack, and count "
        "completed crossings in both directions."
    )

    st.subheader("1. Upload Video")
    st.markdown(
        f"Supported format: **MP4** — Maximum **{MAX_ASSESSMENT_DURATION_SECONDS:.0f} seconds**, "
        f"**{MAX_ASSESSMENT_WIDTH}×{MAX_ASSESSMENT_HEIGHT} (720p)**, and "
        f"**{MAX_ASSESSMENT_FILE_SIZE_MB:.0f} MB**."
    )

    uploaded_file = st.file_uploader(
        "Choose an MP4 video file",
        type=["mp4"],
        max_upload_size=int(MAX_ASSESSMENT_FILE_SIZE_MB),
        key="mp4_uploader",
    )

    outcome = _handle_video_upload(uploaded_file, session_dir)

    if outcome is not None:
        if not outcome.is_valid or outcome.upload is None:
            for err_msg in outcome.errors:
                st.error(err_msg)
        else:
            upload = outcome.upload
            _render_upload_metadata(upload)
            st.divider()

            counting_config = _render_line_configuration(upload)
            st.divider()

            st.subheader("3. Run Processing")
            st.write(
                "Review the counting line and direction preview above, then click "
                "**Start Processing** to run YOLO11n detection, ByteTrack tracking, and counting."
            )
            start_clicked = st.button(
                "Start Processing",
                type="primary",
                disabled=counting_config is None,
                key="start_processing_btn",
            )
            if start_clicked and counting_config is not None:
                _execute_processing_with_progress(
                    upload=upload,
                    config=counting_config,
                    session_dir=session_dir,
                )

            _render_results_section()

    st.divider()
    _render_limitations_section()


if __name__ == "__main__":
    main()
