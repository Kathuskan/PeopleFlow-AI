"""UI support services: upload validation, temp file staging, line preview, and job runner.

Kept strictly independent of Streamlit widget state so all validation, preview rendering,
codec selection, and backend pipeline execution can be unit-tested deterministically.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np

from peopleflow.counting.counter import (
    BidirectionalCounter,
    CountingConfig,
    CrossingDirection,
)
from peopleflow.detection.detector import PersonDetector
from peopleflow.tracking.tracker import PersonTracker
from peopleflow.video.annotator import FrameAnnotator
from peopleflow.video.processor import (
    DEFAULT_FOURCC,
    ProcessingSummary,
    ProgressCallback,
    VideoMetadata,
    VideoProcessor,
)

BYTES_PER_MB: int = 1024 * 1024
STREAM_CHUNK_SIZE: int = 1024 * 1024

MAX_ASSESSMENT_DURATION_SECONDS: float = 15.0
MAX_ASSESSMENT_WIDTH: int = 1280
MAX_ASSESSMENT_HEIGHT: int = 720
MAX_ASSESSMENT_FILE_SIZE_MB: float = 25.0


@dataclass(frozen=True, slots=True)
class UploadConstraints:
    """Assessment limits enforced on uploaded MP4 videos."""

    max_duration_seconds: float = MAX_ASSESSMENT_DURATION_SECONDS
    max_width: int = MAX_ASSESSMENT_WIDTH
    max_height: int = MAX_ASSESSMENT_HEIGHT
    max_file_size_mb: float = MAX_ASSESSMENT_FILE_SIZE_MB
    allowed_extensions: tuple[str, ...] = (".mp4",)

    @property
    def max_file_size_bytes(self) -> int:
        """Maximum permitted upload size in bytes."""
        return int(round(self.max_file_size_mb * BYTES_PER_MB))


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    """Validated uploaded MP4 staged on disk and ready for preview and processing."""

    original_filename: str
    staged_path: Path
    file_size_bytes: int
    content_fingerprint: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float

    @property
    def file_size_mb(self) -> float:
        """File size in megabytes (MiB)."""
        return self.file_size_bytes / float(BYTES_PER_MB)


@dataclass(frozen=True, slots=True)
class UploadValidationOutcome:
    """Outcome of staging and validating an uploaded video stream."""

    is_valid: bool
    upload: ValidatedUpload | None
    errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LinePreset:
    """Named preset for common counting-line geometries."""

    name: str
    x1: float
    y1: float
    x2: float
    y2: float


LINE_PRESETS: tuple[LinePreset, ...] = (
    LinePreset("Horizontal — Centre", 0.10, 0.55, 0.90, 0.55),
    LinePreset("Horizontal — Lower Foreground", 0.10, 0.70, 0.90, 0.70),
    LinePreset("Horizontal — Full Width Midline", 0.02, 0.50, 0.98, 0.50),
    LinePreset("Vertical — Centre", 0.50, 0.12, 0.50, 0.88),
    LinePreset("Custom Endpoints", 0.10, 0.60, 0.90, 0.60),
)


@dataclass(frozen=True, slots=True)
class UIJobResult:
    """Completed end-to-end processing output for display in the Streamlit UI."""

    upload: ValidatedUpload
    summary: ProcessingSummary
    output_video_path: Path
    output_fourcc: str = "avc1"

    @property
    def is_browser_playable(self) -> bool:
        """Return True when encoded with HTML5-compatible H.264 (`avc1`)."""
        return self.output_fourcc == "avc1"


def stage_and_validate_upload(
    stream: BinaryIO,
    *,
    filename: str,
    staging_dir: Path,
    constraints: UploadConstraints | None = None,
) -> UploadValidationOutcome:
    """Copy an uploaded binary stream to `staging_dir` and validate assessment constraints.

    Note on memory lifecycle:
        Streamlit's web server buffers uploaded files in memory (`UploadedFile` / `BytesIO`)
        up to `max_upload_size` before invoking application code. From that stream, this
        helper copies data to a temporary disk file in 1 MiB chunks (halting immediately if
        `max_file_size_bytes` is exceeded) so OpenCV can read from disk without allocating a
        duplicate full-file byte buffer in Python. Invalid files are deleted immediately.

    Args:
        stream: Binary file-like stream from the file uploader.
        filename: Original user-supplied filename.
        staging_dir: Temporary directory outside Git tracking where valid uploads are staged.
        constraints: Optional override for `UploadConstraints`.

    Returns:
        `UploadValidationOutcome` with either a populated `ValidatedUpload` or clear user-facing
        validation error messages.
    """
    rules = constraints or UploadConstraints()
    clean_name = Path(filename).name.strip() if filename else ""
    if not clean_name:
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=("Uploaded file is missing a valid filename.",),
        )

    suffix = Path(clean_name).suffix.lower()
    if suffix not in rules.allowed_extensions:
        allowed_str = ", ".join(rules.allowed_extensions)
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=(
                f"Unsupported file format '{suffix or 'unknown'}'. "
                f"Please upload an MP4 ({allowed_str}) file.",
            ),
        )

    staging_dir.mkdir(parents=True, exist_ok=True)
    fd_handle, raw_temp_path = tempfile.mkstemp(
        prefix="upload_",
        suffix=".mp4",
        dir=str(staging_dir),
    )
    staged_path = Path(raw_temp_path)

    total_bytes = 0
    digest = hashlib.sha256()
    max_bytes = rules.max_file_size_bytes
    exceeded_size = False

    try:
        stream.seek(0)
        with open(fd_handle, "wb") as out_file:
            while True:
                chunk = stream.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    exceeded_size = True
                    break
                digest.update(chunk)
                out_file.write(chunk)
    except Exception as exc:
        staged_path.unlink(missing_ok=True)
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=(f"Could not read uploaded video stream: {exc}",),
        )

    if exceeded_size:
        # Finish counting size smoothly if stream supports seek/tell for an informative message
        try:
            stream.seek(0, 2)
            reported_bytes = stream.tell()
            total_bytes = max(total_bytes, reported_bytes)
        except Exception:
            pass
        staged_path.unlink(missing_ok=True)
        actual_mb = total_bytes / float(BYTES_PER_MB)
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=(
                f"File size ({actual_mb:.1f} MB) exceeds the "
                f"{rules.max_file_size_mb:.0f} MB maximum limit.",
            ),
        )

    if total_bytes == 0:
        staged_path.unlink(missing_ok=True)
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=("Uploaded MP4 file is empty (0 bytes).",),
        )

    outcome = validate_staged_mp4(
        staged_path,
        original_filename=clean_name,
        file_size_bytes=total_bytes,
        content_fingerprint=digest.hexdigest()[:16],
        constraints=rules,
    )
    if not outcome.is_valid:
        staged_path.unlink(missing_ok=True)
    return outcome


def validate_staged_mp4(
    staged_path: Path,
    *,
    original_filename: str,
    file_size_bytes: int | None = None,
    content_fingerprint: str = "",
    constraints: UploadConstraints | None = None,
) -> UploadValidationOutcome:
    """Validate container readability, resolution (`<= 720p`), and duration (`<= 15s`)."""
    rules = constraints or UploadConstraints()
    if not staged_path.exists() or not staged_path.is_file():
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=("Uploaded video file could not be located on disk.",),
        )

    actual_bytes = file_size_bytes if file_size_bytes is not None else staged_path.stat().st_size
    errors: list[str] = []

    if actual_bytes <= 0:
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=("Uploaded MP4 file is empty (0 bytes).",),
        )

    if actual_bytes > rules.max_file_size_bytes:
        actual_mb = actual_bytes / float(BYTES_PER_MB)
        errors.append(
            f"File size ({actual_mb:.1f} MB) exceeds the "
            f"{rules.max_file_size_mb:.0f} MB maximum limit."
        )

    capture = cv2.VideoCapture(str(staged_path))
    try:
        if not capture.isOpened():
            return UploadValidationOutcome(
                is_valid=False,
                upload=None,
                errors=("The uploaded file could not be opened as a valid MP4 video.",),
            )

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
        raw_frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        read_ok, first_frame = capture.read()
        if not read_ok or first_frame is None or width <= 0 or height <= 0:
            return UploadValidationOutcome(
                is_valid=False,
                upload=None,
                errors=("The uploaded MP4 contains no decodable video frames or is corrupted.",),
            )

        if not math.isfinite(raw_fps) or raw_fps <= 0.0:
            return UploadValidationOutcome(
                is_valid=False,
                upload=None,
                errors=("The uploaded MP4 has missing or invalid frame-rate (FPS) metadata.",),
            )

        total_frames = int(raw_frames) if (math.isfinite(raw_frames) and raw_frames > 0) else 0
        if total_frames <= 0:
            # Fallback: count sequential headers if container omitted CAP_PROP_FRAME_COUNT
            counted = 1
            while capture.grab():
                counted += 1
            total_frames = counted

        duration_seconds = total_frames / raw_fps
    finally:
        capture.release()

    if width > rules.max_width or height > rules.max_height:
        errors.append(
            f"Video resolution ({width}×{height}) exceeds the 720p "
            f"({rules.max_width}×{rules.max_height}) maximum limit."
        )

    if duration_seconds > rules.max_duration_seconds:
        errors.append(
            f"Video duration ({duration_seconds:.1f}s) exceeds the "
            f"{rules.max_duration_seconds:.0f}-second maximum limit."
        )

    if errors:
        return UploadValidationOutcome(
            is_valid=False,
            upload=None,
            errors=tuple(errors),
        )

    fingerprint = content_fingerprint or f"{original_filename}:{actual_bytes}"
    return UploadValidationOutcome(
        is_valid=True,
        upload=ValidatedUpload(
            original_filename=original_filename,
            staged_path=staged_path,
            file_size_bytes=actual_bytes,
            content_fingerprint=fingerprint,
            width=width,
            height=height,
            fps=raw_fps,
            total_frames=total_frames,
            duration_seconds=duration_seconds,
        ),
        errors=(),
    )


def extract_preview_frame(video_path: Path | str, frame_index: int = 0) -> np.ndarray:
    """Decode a single BGR frame at `frame_index` for interactive line previewing."""
    resolved = Path(video_path)
    capture = cv2.VideoCapture(str(resolved))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video for preview: {resolved}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        clamped_idx = max(0, min(frame_index, max(0, total - 1)))
        if clamped_idx > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, float(clamped_idx))
        read_ok, frame = capture.read()
        if not read_ok or frame is None:
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            read_ok, frame = capture.read()
        if not read_ok or frame is None:
            raise ValueError(f"Could not decode preview frame from: {resolved}")
        return frame
    finally:
        capture.release()


def describe_crossing_directions(config: CountingConfig) -> str:
    """Return a plain-English explanation of which visual motion corresponds to IN vs OUT."""
    line = config.line
    dx = line.end[0] - line.start[0]
    dy = line.end[1] - line.start[1]
    length = line.length

    # Unit normal pointing toward the NEGATIVE signed-distance side:
    # signed_distance(P) = (dx*(py - y1) - dy*(px - x1)) / L, so gradient is (-dy/L, dx/L)
    # pointing toward POSITIVE; therefore NEGATIVE direction vector is (+dy/L, -dx/L).
    neg_vx = dy / length
    neg_vy = -dx / length

    if config.positive_to_negative_direction is CrossingDirection.IN:
        in_vx, in_vy = neg_vx, neg_vy
    else:
        in_vx, in_vy = -neg_vx, -neg_vy

    in_compass = _vector_to_screen_phrase(in_vx, in_vy)
    out_compass = _vector_to_screen_phrase(-in_vx, -in_vy)
    return (
        f"Movement **{in_compass}** across the yellow segment counts as **IN**; "
        f"movement **{out_compass}** counts as **OUT**."
    )


def _vector_to_screen_phrase(vx: float, vy: float) -> str:
    """Describe a 2D image-space unit vector (`x` right, `y` down) in simple screen terms."""
    horiz = ""
    vert = ""
    if abs(vx) >= 0.38:
        horiz = "left-to-right" if vx > 0 else "right-to-left"
    if abs(vy) >= 0.38:
        vert = "top-to-bottom" if vy > 0 else "bottom-to-top"

    if vert and horiz:
        vert_word = "downward" if vy > 0 else "upward"
        horiz_word = "right" if vx > 0 else "left"
        return f"diagonally {vert_word}-{horiz_word}"
    if vert:
        return f"from {vert}"
    return f"from {horiz}"


def render_counting_line_preview(
    frame_bgr: np.ndarray,
    config: CountingConfig,
) -> np.ndarray:
    """Render the counting line, deadband, and labeled IN / OUT direction arrows as an RGB image.

    Returns an RGB `np.ndarray` suitable for direct display in `st.image(...)`.
    """
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must be a 3-channel BGR image array.")

    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    p1, p2 = config.line.to_pixel_endpoints(width, height)

    # Compute unit direction along segment and unit normal toward NEGATIVE side in pixel space
    seg_dx = float(p2[0] - p1[0])
    seg_dy = float(p2[1] - p1[1])
    seg_len = math.hypot(seg_dx, seg_dy)

    if seg_len > 1.0:
        # Check signed distance of a test point offset along (seg_dy, -seg_dx) to align normal
        mid_px = ((p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0)
        nx = seg_dy / seg_len
        ny = -seg_dx / seg_len
        probe_norm = (
            min(1.0, max(0.0, (mid_px[0] + nx * 12.0) / float(width))),
            min(1.0, max(0.0, (mid_px[1] + ny * 12.0) / float(height))),
        )
        if config.line.signed_distance(probe_norm) > 0:
            nx, ny = -nx, -ny

        if config.positive_to_negative_direction is CrossingDirection.IN:
            in_nx, in_ny = nx, ny
        else:
            in_nx, in_ny = -nx, -ny

        # Subtle deadband parallel boundary lines
        db_px = max(4.0, config.deadband * float(min(width, height)))
        for sign in (-1.0, 1.0):
            ox = round(in_nx * db_px * sign)
            oy = round(in_ny * db_px * sign)
            q1 = (_clamp(p1[0] + ox, width), _clamp(p1[1] + oy, height))
            q2 = (_clamp(p2[0] + ox, width), _clamp(p2[1] + oy, height))
            cv2.line(canvas, q1, q2, (160, 210, 210), 1, cv2.LINE_AA)

        # Draw main counting line and endpoints
        cv2.line(canvas, p1, p2, (0, 215, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, p1, 6, (0, 215, 255), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(canvas, p2, 6, (0, 215, 255), cv2.FILLED, cv2.LINE_AA)

        # Draw perpendicular IN (green) and OUT (orange) directional arrows from midpoint
        arrow_len = max(32.0, min(68.0, float(min(width, height)) * 0.09))
        mid_int = (_clamp(round(mid_px[0]), width), _clamp(round(mid_px[1]), height))
        in_tip = (
            _clamp(round(mid_px[0] + in_nx * arrow_len), width),
            _clamp(round(mid_px[1] + in_ny * arrow_len), height),
        )
        out_tip = (
            _clamp(round(mid_px[0] - in_nx * arrow_len), width),
            _clamp(round(mid_px[1] - in_ny * arrow_len), height),
        )

        cv2.arrowedLine(canvas, mid_int, in_tip, (50, 205, 50), 3, cv2.LINE_AA, tipLength=0.28)
        cv2.arrowedLine(canvas, mid_int, out_tip, (30, 140, 255), 3, cv2.LINE_AA, tipLength=0.28)

        _draw_pill(canvas, "IN", in_tip, bg_color=(35, 155, 35))
        _draw_pill(canvas, "OUT", out_tip, bg_color=(20, 105, 215))

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _clamp(val: int, limit: int) -> int:
    return max(0, min(val, limit - 1))


def _draw_pill(
    canvas: np.ndarray,
    text: str,
    anchor: tuple[int, int],
    *,
    bg_color: tuple[int, int, int],
) -> None:
    """Draw a small high-contrast text badge clamped inside `canvas`."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, 0.58, 2)
    pad = 5
    bw = tw + (2 * pad)
    bh = th + baseline + (2 * pad)
    left = max(0, min(anchor[0] - (bw // 2), max(0, w - bw)))
    top = max(0, min(anchor[1] - (bh // 2), max(0, h - bh)))
    right = min(w - 1, left + bw)
    bottom = min(h - 1, top + bh)
    cv2.rectangle(canvas, (left, top), (right, bottom), bg_color, cv2.FILLED)
    tx = min(w - 1, left + pad)
    ty = min(h - 1, max(th, top + pad + th))
    cv2.putText(canvas, text, (tx, ty), font, 0.58, (255, 255, 255), 2, cv2.LINE_AA)


def select_browser_fourcc(probe_dir: Path | None = None) -> str:
    """Select an H.264 (`avc1`) FourCC when supported for HTML5 `<video>`, else `mp4v`."""
    with tempfile.TemporaryDirectory(dir=str(probe_dir) if probe_dir else None) as tmp:
        probe_file = Path(tmp) / "codec_probe.mp4"
        writer = cv2.VideoWriter(
            str(probe_file),
            cv2.VideoWriter_fourcc(*"avc1"),
            15.0,
            (64, 64),
        )
        try:
            if writer.isOpened():
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
                writer.release()
                if probe_file.exists() and probe_file.stat().st_size > 0:
                    return "avc1"
        finally:
            writer.release()
    return DEFAULT_FOURCC


def run_counting_job(
    *,
    upload: ValidatedUpload,
    detector: PersonDetector,
    counting_config: CountingConfig,
    output_dir: Path,
    progress_callback: ProgressCallback | None = None,
) -> UIJobResult:
    """Execute a fresh, isolated detection + ByteTrack + counting job for the UI.

    Always instantiates a brand-new `PersonTracker` and `BidirectionalCounter` so tracking
    IDs and directional counts never leak across consecutive video runs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fd_handle, raw_out_path = tempfile.mkstemp(
        prefix="annotated_",
        suffix=".mp4",
        dir=str(output_dir),
    )
    # Close OS file descriptor immediately so OpenCV VideoWriter can open the path cleanly.
    import os

    os.close(fd_handle)
    output_path = Path(raw_out_path)

    fourcc = select_browser_fourcc(output_dir)
    processor = VideoProcessor(
        detector=detector,
        annotator=FrameAnnotator(),
        fourcc=fourcc,
        tracker=PersonTracker(),
        counter=BidirectionalCounter(counting_config),
    )

    try:
        summary = processor.process_video(
            upload.staged_path,
            output_path,
            progress_callback=progress_callback,
        )
    except Exception:
        output_path.unlink(missing_ok=True)
        raise

    return UIJobResult(
        upload=upload,
        summary=summary,
        output_video_path=output_path,
        output_fourcc=fourcc,
    )


def format_metadata_rows(metadata: VideoMetadata, upload: ValidatedUpload) -> list[tuple[str, str]]:
    """Format human-readable video metadata key-value rows for UI display."""
    return [
        ("Filename", upload.original_filename),
        ("Resolution", f"{metadata.width} × {metadata.height}"),
        ("Duration", f"{upload.duration_seconds:.2f} s"),
        ("Frame Rate", f"{metadata.fps:.2f} FPS"),
        ("File Size", f"{upload.file_size_mb:.2f} MB"),
    ]
