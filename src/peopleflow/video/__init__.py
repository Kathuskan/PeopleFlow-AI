"""Video ingestion, annotation, and sequential processing package exports."""

from peopleflow.video.annotator import AnnotationStyle, FrameAnnotator
from peopleflow.video.processor import (
    DEFAULT_FALLBACK_FPS,
    DEFAULT_FOURCC,
    ProcessingSummary,
    ProgressCallback,
    VideoMetadata,
    VideoProcessingError,
    VideoProcessor,
    read_video_metadata,
)

__all__ = [
    "AnnotationStyle",
    "DEFAULT_FALLBACK_FPS",
    "DEFAULT_FOURCC",
    "FrameAnnotator",
    "ProcessingSummary",
    "ProgressCallback",
    "VideoMetadata",
    "VideoProcessingError",
    "VideoProcessor",
    "read_video_metadata",
]
