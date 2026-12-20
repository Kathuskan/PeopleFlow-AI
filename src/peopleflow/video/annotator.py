"""Frame annotation utilities for drawing person detections and tracked person IDs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import cv2
import numpy as np

from peopleflow.detection.detector import PersonDetection
from peopleflow.tracking.tracker import TrackedPerson

_BoxItem = TypeVar("_BoxItem", PersonDetection, TrackedPerson)


@dataclass(frozen=True, slots=True)
class AnnotationStyle:
    """Visual styling settings for bounding-box, tracking ID, and confidence overlays.

    Colors use OpenCV's BGR `(blue, green, red)` channel ordering.
    """

    box_color: tuple[int, int, int] = (60, 185, 40)
    label_bg_color: tuple[int, int, int] = (45, 145, 30)
    text_color: tuple[int, int, int] = (255, 255, 255)
    box_thickness: int = 2
    font_scale: float = 0.55
    font_thickness: int = 1
    label_padding: int = 4


class FrameAnnotator:
    """Renders person bounding boxes, optional tracking IDs, and confidence labels onto frames."""

    def __init__(self, style: AnnotationStyle | None = None) -> None:
        """Initialize the annotator with consistent visual styling."""
        self.style: AnnotationStyle = style or AnnotationStyle()
        self._font: int = cv2.FONT_HERSHEY_SIMPLEX

    def annotate(
        self,
        frame: np.ndarray,
        detections: Sequence[PersonDetection | TrackedPerson],
        *,
        copy: bool = True,
    ) -> np.ndarray:
        """Draw bounding boxes and labels for detections (or tracked people).

        Preserves Phase 1 detection-only label formatting (`person 0.88`) for
        `PersonDetection` inputs while formatting `TrackedPerson` items with their
        persistent track ID (`Person ID: 4 | 0.91`).

        Args:
            frame: Input BGR image array of shape `(height, width, 3)`.
            detections: Sequence of `PersonDetection` or `TrackedPerson` objects.
            copy: When True (default), draws on a copy of `frame`. Set to False in
                streaming loops where `frame` is owned exclusively by the caller.

        Returns:
            Annotated BGR image array with identical dimensions and dtype as `frame`.
        """
        return self._render_overlays(
            frame,
            detections,
            label_fn=self._format_any_label,
            copy=copy,
        )

    def annotate_tracks(
        self,
        frame: np.ndarray,
        tracks: Sequence[TrackedPerson],
        *,
        copy: bool = True,
    ) -> np.ndarray:
        """Draw bounding boxes, persistent tracking IDs, and confidence scores.

        Args:
            frame: Input BGR image array of shape `(height, width, 3)`.
            tracks: Sequence of `TrackedPerson` instances for the current frame.
            copy: When True (default), draws on a copy of `frame`; when False, draws in place.

        Returns:
            Annotated BGR image array with identical dimensions and dtype as `frame`.
        """
        return self._render_overlays(
            frame,
            tracks,
            label_fn=self.format_track_label,
            copy=copy,
        )

    @staticmethod
    def format_label(detection: PersonDetection) -> str:
        """Format detection-only display label showing class name and confidence score."""
        return f"{detection.class_name} {detection.confidence:.2f}"

    @staticmethod
    def format_track_label(track: TrackedPerson) -> str:
        """Format tracking display label showing persistent track ID and confidence score."""
        return f"Person ID: {track.track_id} | {track.confidence:.2f}"

    @classmethod
    def _format_any_label(cls, item: PersonDetection | TrackedPerson) -> str:
        """Select tracking or detection-only label format based on item type."""
        if isinstance(item, TrackedPerson):
            return cls.format_track_label(item)
        return cls.format_label(item)

    def _render_overlays(
        self,
        frame: np.ndarray,
        items: Sequence[_BoxItem],
        *,
        label_fn: Callable[[_BoxItem], str],
        copy: bool,
    ) -> np.ndarray:
        """Validate frame and render bounding boxes and badges for all items."""
        if not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a numpy.ndarray.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"frame must have shape (height, width, 3), got {frame.shape}.")
        if frame.size == 0:
            raise ValueError("frame must not be empty.")

        canvas = frame.copy() if copy else frame
        if not items:
            return canvas

        frame_height, frame_width = canvas.shape[:2]

        for item in items:
            raw_x1, raw_y1, raw_x2, raw_y2 = item.int_bbox
            x1 = max(0, min(raw_x1, frame_width - 1))
            y1 = max(0, min(raw_y1, frame_height - 1))
            x2 = max(0, min(raw_x2, frame_width - 1))
            y2 = max(0, min(raw_y2, frame_height - 1))

            cv2.rectangle(
                canvas,
                (x1, y1),
                (x2, y2),
                self.style.box_color,
                self.style.box_thickness,
            )

            label = label_fn(item)
            self._draw_label_badge(canvas, label=label, x1=x1, y1=y1)

        return canvas

    def _draw_label_badge(
        self,
        canvas: np.ndarray,
        *,
        label: str,
        x1: int,
        y1: int,
    ) -> None:
        """Draw a filled label background and crisp label text near `(x1, y1)`."""
        frame_height, frame_width = canvas.shape[:2]
        pad = self.style.label_padding

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            self._font,
            self.style.font_scale,
            self.style.font_thickness,
        )
        badge_height = text_height + baseline + (2 * pad)
        badge_width = text_width + (2 * pad)

        # Place badge above the top edge of the box when space allows, otherwise inside it.
        if y1 - badge_height >= 0:
            badge_top = y1 - badge_height
            badge_bottom = y1
        else:
            badge_top = y1
            badge_bottom = min(frame_height - 1, y1 + badge_height)

        badge_left = max(0, min(x1, max(0, frame_width - badge_width)))
        badge_right = min(frame_width - 1, badge_left + badge_width)

        cv2.rectangle(
            canvas,
            (badge_left, badge_top),
            (badge_right, badge_bottom),
            self.style.label_bg_color,
            cv2.FILLED,
        )

        text_x = badge_left + pad
        text_y = max(text_height, badge_bottom - baseline - pad)
        cv2.putText(
            canvas,
            label,
            (text_x, text_y),
            self._font,
            self.style.font_scale,
            self.style.text_color,
            self.style.font_thickness,
            cv2.LINE_AA,
        )
