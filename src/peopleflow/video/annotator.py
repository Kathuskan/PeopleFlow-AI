"""Frame annotation utilities for person detections, track IDs, and bidirectional counts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import cv2
import numpy as np

from peopleflow.counting.counter import CountingLine
from peopleflow.detection.detector import PersonDetection
from peopleflow.tracking.tracker import TrackedPerson

_BoxItem = TypeVar("_BoxItem", PersonDetection, TrackedPerson)


@dataclass(frozen=True, slots=True)
class AnnotationStyle:
    """Visual styling settings for bounding boxes, track IDs, counting line, and HUD totals.

    Colors use OpenCV's BGR `(blue, green, red)` channel ordering.
    """

    box_color: tuple[int, int, int] = (60, 185, 40)
    label_bg_color: tuple[int, int, int] = (45, 145, 30)
    text_color: tuple[int, int, int] = (255, 255, 255)
    box_thickness: int = 2
    font_scale: float = 0.55
    font_thickness: int = 1
    label_padding: int = 4
    line_color: tuple[int, int, int] = (0, 215, 255)
    line_thickness: int = 2
    endpoint_radius: int = 4
    hud_bg_color: tuple[int, int, int] = (28, 28, 28)
    hud_text_color: tuple[int, int, int] = (255, 255, 255)
    hud_font_scale: float = 0.65
    hud_font_thickness: int = 2
    hud_margin: int = 10
    hud_padding: int = 7


class FrameAnnotator:
    """Renders person bounding boxes, track IDs, counting lines, and directional totals."""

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
        """Draw bounding boxes, persistent tracking IDs, and confidence scores."""
        return self._render_overlays(
            frame,
            tracks,
            label_fn=self.format_track_label,
            copy=copy,
        )

    def annotate_counting(
        self,
        frame: np.ndarray,
        tracks: Sequence[TrackedPerson],
        *,
        counting_line: CountingLine,
        in_count: int,
        out_count: int,
        copy: bool = True,
    ) -> np.ndarray:
        """Draw the counting line, tracked person IDs, and IN/OUT totals within frame bounds.

        Args:
            frame: Input BGR image array of shape `(height, width, 3)`.
            tracks: Active `TrackedPerson` instances for the current frame.
            counting_line: Normalized `CountingLine` to render across the frame.
            in_count: Cumulative confirmed `IN` crossings (`>= 0`).
            out_count: Cumulative confirmed `OUT` crossings (`>= 0`).
            copy: When True (default), draws on a copy of `frame`; when False, draws in place.

        Returns:
            Annotated BGR image array with identical dimensions and dtype as `frame`.
        """
        if in_count < 0 or out_count < 0:
            raise ValueError(
                f"in_count and out_count must be non-negative, got in={in_count}, out={out_count}."
            )

        canvas = self._render_overlays(
            frame,
            tracks,
            label_fn=self.format_track_label,
            copy=copy,
        )
        self._draw_counting_line(canvas, counting_line)
        self._draw_counts_hud(canvas, in_count=in_count, out_count=out_count)
        return canvas

    @staticmethod
    def format_label(detection: PersonDetection) -> str:
        """Format detection-only display label showing class name and confidence score."""
        return f"{detection.class_name} {detection.confidence:.2f}"

    @staticmethod
    def format_track_label(track: TrackedPerson) -> str:
        """Format tracking display label showing persistent track ID and confidence score."""
        return f"Person ID: {track.track_id} | {track.confidence:.2f}"

    @staticmethod
    def format_counts_label(in_count: int, out_count: int) -> str:
        """Format the compact directional counts HUD text."""
        return f"IN: {in_count} | OUT: {out_count}"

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

    def _draw_counting_line(self, canvas: np.ndarray, counting_line: CountingLine) -> None:
        """Draw the finite counting line segment and endpoint markers inside frame bounds."""
        frame_height, frame_width = canvas.shape[:2]
        p1, p2 = counting_line.to_pixel_endpoints(frame_width, frame_height)
        cv2.line(
            canvas,
            p1,
            p2,
            self.style.line_color,
            self.style.line_thickness,
            cv2.LINE_AA,
        )
        radius = min(self.style.endpoint_radius, max(1, min(frame_width, frame_height) // 10))
        cv2.circle(canvas, p1, radius, self.style.line_color, cv2.FILLED, cv2.LINE_AA)
        cv2.circle(canvas, p2, radius, self.style.line_color, cv2.FILLED, cv2.LINE_AA)

    def _draw_counts_hud(self, canvas: np.ndarray, *, in_count: int, out_count: int) -> None:
        """Draw a compact top-left IN/OUT counts banner clamped inside the frame."""
        frame_height, frame_width = canvas.shape[:2]
        text = self.format_counts_label(in_count, out_count)
        pad = self.style.hud_padding
        margin = min(self.style.hud_margin, max(0, (min(frame_width, frame_height) // 6)))

        (text_w, text_h), baseline = cv2.getTextSize(
            text,
            self._font,
            self.style.hud_font_scale,
            self.style.hud_font_thickness,
        )

        left = min(margin, max(0, frame_width - 1))
        top = min(margin, max(0, frame_height - 1))
        right = min(frame_width - 1, left + text_w + (2 * pad))
        bottom = min(frame_height - 1, top + text_h + baseline + (2 * pad))

        cv2.rectangle(canvas, (left, top), (right, bottom), self.style.hud_bg_color, cv2.FILLED)

        text_x = min(max(0, left + pad), max(0, frame_width - 1))
        text_y = min(max(text_h, top + pad + text_h), max(0, frame_height - 1))
        cv2.putText(
            canvas,
            text,
            (text_x, text_y),
            self._font,
            self.style.hud_font_scale,
            self.style.hud_text_color,
            self.style.hud_font_thickness,
            cv2.LINE_AA,
        )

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
