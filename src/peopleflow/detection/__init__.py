"""Person detection package exports."""

from peopleflow.detection.detector import (
    DEFAULT_MODEL_PATH,
    PERSON_CLASS_ID,
    PERSON_CLASS_NAME,
    DetectionConfig,
    DetectorError,
    InferenceError,
    ModelLoadError,
    PersonDetection,
    PersonDetector,
    select_inference_device,
)

__all__ = [
    "DEFAULT_MODEL_PATH",
    "PERSON_CLASS_ID",
    "PERSON_CLASS_NAME",
    "DetectionConfig",
    "DetectorError",
    "InferenceError",
    "ModelLoadError",
    "PersonDetection",
    "PersonDetector",
    "select_inference_device",
]
