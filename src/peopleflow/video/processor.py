"""Sequential OpenCV video processing pipeline supporting detection and ByteTrack tracking."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from peopleflow.detection.detector import PersonDetector
from peopleflow.tracking.tracker import PersonTracker
from peopleflow.video.annotator import FrameAnnotator

DEFAULT_FALLBACK_FPS: float = 30.0
DEFAULT_FOURCC: str = "mp4v"


class VideoProcessingError(RuntimeError):
    """Raised when an input video cannot be opened, decoded, or written."""


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Metadata read from an input video container.

    Attributes:
        path: Filesystem path to the source video.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Frames per second reported by the container (or safe fallback if invalid).
        total_frames: Estimated total frame count reported by the container.
    """

    path: Path
    width: int
    height: int
    fps: float
    total_frames: int


@dataclass(frozen=True, slots=True)
class ProcessingSummary:
    """Structured detection and tracking statistics produced after processing a video.

    Important Notes:
        1. `total_person_observations` and `total_tracked_observations` sum per-frame
           observations across all processed frames (not counts of distinct people).
        2. `unique_track_ids_observed` counts distinct confirmed tracker IDs emitted
           during the video, whereas `total_tracks_created` counts all tracks allocated
           by ByteTrack (including short-lived tentative tracks that were never confirmed).
        3. `unique_track_ids_observed` is NOT guaranteed to equal the true number of
           unique humans in the scene: prolonged occlusions exceeding `track_buffer`,
           people exiting and re-entering the frame, or association breaks can cause
           ByteTrack to assign a new track ID to the same real-world person.
    """

    video_metadata: VideoMetadata
    output_path: Path | None
    total_frames_processed: int
    frames_with_detections: int
    total_person_observations: int
    processing_duration_seconds: float
    average_processing_fps: float
    model_name: str
    inference_device: str
    tracking_enabled: bool = False
    frames_with_tracked_people: int = 0
    total_tracked_observations: int = 0
    unique_track_ids_observed: int = 0
    observed_track_ids: tuple[int, ...] = ()
    total_tracks_created: int = 0


def read_video_metadata(video_path: Path | str) -> VideoMetadata:
    """Inspect and return metadata for a video file without decoding all frames.

    Args:
        video_path: Path to the input video file.

    Returns:
        Populated `VideoMetadata` instance.

    Raises:
        FileNotFoundError: If `video_path` does not exist.
        VideoProcessingError: If `video_path` is not a readable video file.
    """
    resolved_path = Path(video_path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Input video file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise VideoProcessingError(f"Input video path is not a regular file: {resolved_path}")

    capture = cv2.VideoCapture(str(resolved_path))
    try:
        if not capture.isOpened():
            raise VideoProcessingError(f"OpenCV could not open video file: {resolved_path}")
        return _extract_metadata(capture, resolved_path)
    finally:
        capture.release()


def _extract_metadata(capture: cv2.VideoCapture, video_path: Path) -> VideoMetadata:
    """Read width, height, FPS, and frame count from an open `cv2.VideoCapture`."""
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        raise VideoProcessingError(
            f"Invalid frame dimensions ({width}x{height}) in video: {video_path}"
        )

    raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else DEFAULT_FALLBACK_FPS

    raw_frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = (
        max(0, int(raw_frame_count))
        if (math.isfinite(raw_frame_count) and raw_frame_count > 0)
        else 0
    )

    return VideoMetadata(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
    )


class VideoProcessor:
    """Coordinates sequential video reading, person detection, optional tracking, and annotation."""

    def __init__(
        self,
        detector: PersonDetector,
        annotator: FrameAnnotator | None = None,
        fourcc: str = DEFAULT_FOURCC,
        tracker: PersonTracker | None = None,
    ) -> None:
        """Initialize the video processor.

        Args:
            detector: Configured `PersonDetector` instance (stateless per-frame YOLO inference).
            annotator: Optional `FrameAnnotator` instance (uses default styling if omitted).
            fourcc: Four-character video codec code for MP4 output (default: `"mp4v"`).
            tracker: Optional `PersonTracker` instance. When provided, enables ByteTrack
                person tracking and resets tracker state automatically at the start of
                every `process_video` job so state never leaks between videos. When None,
                preserves Phase 1 detection-only behavior.
        """
        if len(fourcc) != 4:
            raise ValueError(f"fourcc must be a 4-character codec string, got '{fourcc}'.")
        self.detector: PersonDetector = detector
        self.annotator: FrameAnnotator = annotator or FrameAnnotator()
        self.fourcc: str = fourcc
        self.tracker: PersonTracker | None = tracker

    def process_video(
        self,
        input_path: Path | str,
        output_path: Path | str | None = None,
    ) -> ProcessingSummary:
        """Process an input video frame-by-frame, optionally writing annotated video output.

        Frames are streamed one at a time so memory usage stays constant regardless of video
        duration. Original frame dimensions `(width, height)` and FPS are preserved. When
        `self.tracker` is configured, its state is explicitly reset before frame 0 so every
        video starts with an isolated, fresh tracker.

        Args:
            input_path: Path to the source MP4/video file.
            output_path: Optional destination path for the annotated output MP4 file.

        Returns:
            `ProcessingSummary` containing video metadata, detection and tracking statistics,
            elapsed duration, average FPS, model name, and inference device.

        Raises:
            FileNotFoundError: If `input_path` does not exist.
            VideoProcessingError: If the video cannot be opened, contains zero readable frames,
                or the output writer cannot be initialized.
        """
        source_path = Path(input_path)
        if not source_path.exists():
            raise FileNotFoundError(f"Input video file not found: {source_path}")
        if not source_path.is_file():
            raise VideoProcessingError(f"Input video path is not a regular file: {source_path}")

        target_path = Path(output_path) if output_path is not None else None
        capture = cv2.VideoCapture(str(source_path))
        writer: cv2.VideoWriter | None = None

        try:
            if not capture.isOpened():
                raise VideoProcessingError(f"OpenCV could not open video file: {source_path}")

            metadata = _extract_metadata(capture, source_path)

            if target_path is not None:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                codec = cv2.VideoWriter_fourcc(*self.fourcc)
                writer = cv2.VideoWriter(
                    str(target_path),
                    codec,
                    metadata.fps,
                    (metadata.width, metadata.height),
                )
                if not writer.isOpened():
                    raise VideoProcessingError(
                        f"Failed to initialize VideoWriter for output path: {target_path}"
                    )

            if self.tracker is not None:
                self.tracker.reset()

            frames_processed = 0
            frames_with_detections = 0
            total_person_observations = 0
            frames_with_tracked_people = 0
            total_tracked_observations = 0

            start_time = time.perf_counter()

            while True:
                read_ok, frame = capture.read()
                if not read_ok or frame is None:
                    break

                if frame.shape[1] != metadata.width or frame.shape[0] != metadata.height:
                    expected_dims = f"{metadata.width}x{metadata.height}"
                    actual_dims = f"{frame.shape[1]}x{frame.shape[0]}"
                    raise VideoProcessingError(
                        f"Unexpected frame dimensions {actual_dims} "
                        f"(expected {expected_dims}) at frame {frames_processed}."
                    )

                detections = self.detector.detect(frame)
                frames_processed += 1

                detection_count = len(detections)
                if detection_count > 0:
                    frames_with_detections += 1
                    total_person_observations += detection_count

                if self.tracker is not None:
                    tracked_people = self.tracker.update(detections, frame=frame)
                    tracked_count = len(tracked_people)
                    if tracked_count > 0:
                        frames_with_tracked_people += 1
                        total_tracked_observations += tracked_count
                    annotated_frame = self.annotator.annotate_tracks(
                        frame,
                        tracked_people,
                        copy=False,
                    )
                else:
                    annotated_frame = self.annotator.annotate(frame, detections, copy=False)

                if writer is not None:
                    writer.write(annotated_frame)

            elapsed_seconds = time.perf_counter() - start_time

            if frames_processed == 0:
                raise VideoProcessingError(
                    f"No readable video frames could be decoded from: {source_path}"
                )

            average_fps = frames_processed / elapsed_seconds if elapsed_seconds > 0.0 else 0.0

            if self.tracker is not None:
                observed_ids = self.tracker.observed_track_ids
                unique_ids_count = self.tracker.unique_tracks_observed
                tracks_created = self.tracker.total_tracks_created
                tracking_enabled = True
            else:
                observed_ids = ()
                unique_ids_count = 0
                tracks_created = 0
                tracking_enabled = False

            return ProcessingSummary(
                video_metadata=metadata,
                output_path=target_path,
                total_frames_processed=frames_processed,
                frames_with_detections=frames_with_detections,
                total_person_observations=total_person_observations,
                processing_duration_seconds=elapsed_seconds,
                average_processing_fps=average_fps,
                model_name=self.detector.model_name,
                inference_device=self.detector.device,
                tracking_enabled=tracking_enabled,
                frames_with_tracked_people=frames_with_tracked_people,
                total_tracked_observations=total_tracked_observations,
                unique_track_ids_observed=unique_ids_count,
                observed_track_ids=observed_ids,
                total_tracks_created=tracks_created,
            )
        finally:
            capture.release()
            if writer is not None:
                writer.release()
