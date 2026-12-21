"""Pretrained YOLO person detection module for PeopleFlow AI (Phase 1)."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

PERSON_CLASS_ID: int = 0
PERSON_CLASS_NAME: str = "person"
DEFAULT_MODEL_PATH: Path = Path("models") / "yolo11n.pt"


class DetectorError(RuntimeError):
    """Base exception for person detection errors."""


class ModelLoadError(DetectorError):
    """Raised when the YOLO model weights cannot be loaded."""


class InferenceError(DetectorError):
    """Raised when YOLO frame inference fails."""


def select_inference_device(requested_device: str | None = None) -> str:
    """Select the best available inference device, falling back safely to CPU.

    Args:
        requested_device: Optional explicit device string (e.g., "cpu", "mps", "cuda").
            When None or "auto", automatically probes CUDA, then Apple MPS, then CPU.

    Returns:
        Resolved device string understood by PyTorch and Ultralytics.
    """
    if requested_device is not None and requested_device.strip().lower() != "auto":
        cleaned = requested_device.strip()
        if not cleaned:
            raise ValueError("requested_device must not be an empty string.")
        return cleaned

    try:
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass

    try:
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Configuration parameters for YOLO person detection.

    Attributes:
        model_path: Path or identifier of the pretrained Ultralytics YOLO weights.
        confidence_threshold: Minimum confidence score in (0.0, 1.0] to keep a detection.
        image_size: Inference input image resolution passed to YOLO (`imgsz`).
        person_class_id: COCO class ID for person detections (default: 0).
        device: Target inference device ("cuda", "mps", "cpu", or None/"auto").
    """

    model_path: Path | str = DEFAULT_MODEL_PATH
    confidence_threshold: float = 0.25
    image_size: int = 640
    person_class_id: int = PERSON_CLASS_ID
    device: str | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.confidence_threshold <= 1.0):
            raise ValueError(
                f"confidence_threshold must be in (0.0, 1.0], got {self.confidence_threshold}."
            )
        if self.image_size <= 0:
            raise ValueError(f"image_size must be positive, got {self.image_size}.")
        if self.person_class_id < 0:
            raise ValueError(f"person_class_id must be non-negative, got {self.person_class_id}.")
        model_str = str(self.model_path).strip()
        if not model_str:
            raise ValueError("model_path must not be empty.")

    @property
    def model_name(self) -> str:
        """Return the short filename of the configured YOLO model."""
        return Path(self.model_path).name


@dataclass(frozen=True, slots=True)
class PersonDetection:
    """Single detected person observation within a video frame.

    Attributes:
        bbox: Bounding box coordinates `(x1, y1, x2, y2)` in pixel space.
        confidence: Detection confidence score between 0.0 and 1.0.
        class_id: Detected class identifier (always 0 for person).
        class_name: Human-readable class label (always "person").
    """

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int = PERSON_CLASS_ID
    class_name: str = PERSON_CLASS_NAME

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError("bbox must contain exactly four coordinates (x1, y1, x2, y2).")
        x1, y1, x2, y2 = self.bbox
        if x2 < x1 or y2 < y1:
            raise ValueError(f"Invalid bounding box ordering: {self.bbox}.")
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {self.confidence}.")

    @property
    def int_bbox(self) -> tuple[int, int, int, int]:
        """Return rounded integer pixel coordinates `(x1, y1, x2, y2)` for drawing."""
        x1, y1, x2, y2 = self.bbox
        return (round(x1), round(y1), round(x2), round(y2))


class PersonDetector:
    """Wrapper around Ultralytics YOLO for single-frame person detection."""

    def __init__(
        self,
        config: DetectionConfig | None = None,
        model: Any | None = None,
    ) -> None:
        """Initialize the person detector and load pretrained YOLO weights.

        Args:
            config: Optional detection configuration. Uses defaults if omitted.
            model: Optional pre-loaded or mocked YOLO model instance for testing.

        Raises:
            ModelLoadError: If loading the pretrained YOLO model fails.
        """
        self.config: DetectionConfig = config or DetectionConfig()
        self.device: str = select_inference_device(self.config.device)
        self._predict_lock: threading.Lock = threading.Lock()

        if model is not None:
            self._model = model
        else:
            model_target = Path(self.config.model_path)
            if model_target.parent != Path("."):
                model_target.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._model = YOLO(str(model_target))
            except Exception as exc:
                raise ModelLoadError(
                    f"Failed to load YOLO model from '{model_target}': {exc}"
                ) from exc

    @property
    def model_name(self) -> str:
        """Return the active model's short name."""
        return self.config.model_name

    def detect(self, frame: np.ndarray) -> list[PersonDetection]:
        """Run YOLO inference on a single BGR video frame and return person detections.

        Args:
            frame: OpenCV BGR image array with shape `(height, width, channels)`.

        Returns:
            List of `PersonDetection` instances detected in the frame.

        Raises:
            ValueError: If `frame` is not a valid non-empty 3D image array.
            InferenceError: If the underlying YOLO model raises an error during prediction.
        """
        self._validate_frame(frame)

        try:
            with self._predict_lock:
                results = self._model.predict(
                    source=frame,
                    conf=self.config.confidence_threshold,
                    imgsz=self.config.image_size,
                    classes=[self.config.person_class_id],
                    device=self.device,
                    verbose=False,
                )
        except Exception as exc:
            raise InferenceError(f"YOLO inference failed on device '{self.device}': {exc}") from exc

        if not results:
            return []

        detections: list[PersonDetection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue

            xyxy_list = self._to_nested_list(boxes.xyxy)
            conf_list = self._to_flat_list(boxes.conf)
            cls_list = self._to_flat_list(boxes.cls)

            for coords, raw_conf, raw_cls in zip(xyxy_list, conf_list, cls_list, strict=True):
                class_id = int(round(raw_cls))
                confidence = float(raw_conf)

                if class_id != self.config.person_class_id:
                    continue
                if confidence < self.config.confidence_threshold:
                    continue

                x1, y1, x2, y2 = (
                    float(coords[0]),
                    float(coords[1]),
                    float(coords[2]),
                    float(coords[3]),
                )
                detections.append(
                    PersonDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=confidence,
                        class_id=PERSON_CLASS_ID,
                        class_name=PERSON_CLASS_NAME,
                    )
                )

        return detections

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        """Ensure the input frame is a valid 3-channel numpy image array."""
        if not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a numpy.ndarray.")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"frame must have shape (height, width, 3), got {frame.shape}.")
        if frame.size == 0:
            raise ValueError("frame must not be empty.")

    @staticmethod
    def _to_nested_list(tensor_or_array: Any) -> list[list[float]]:
        """Convert a PyTorch tensor, numpy array, or sequence of boxes to nested Python lists."""
        if hasattr(tensor_or_array, "detach"):
            tensor_or_array = tensor_or_array.detach().cpu().numpy()
        if hasattr(tensor_or_array, "tolist"):
            return tensor_or_array.tolist()
        return [list(item) for item in tensor_or_array]

    @staticmethod
    def _to_flat_list(tensor_or_array: Any) -> list[float]:
        """Convert a 1D PyTorch tensor, numpy array, or sequence to a flat Python list."""
        if hasattr(tensor_or_array, "detach"):
            tensor_or_array = tensor_or_array.detach().cpu().numpy()
        if hasattr(tensor_or_array, "tolist"):
            return [float(x) for x in tensor_or_array.tolist()]
        return [float(x) for x in tensor_or_array]
