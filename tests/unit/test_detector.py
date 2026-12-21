"""Unit tests for the Phase 1 YOLO person detector module."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from peopleflow.detection.detector import (
    PERSON_CLASS_ID,
    PERSON_CLASS_NAME,
    DetectionConfig,
    InferenceError,
    ModelLoadError,
    PersonDetection,
    PersonDetector,
    select_inference_device,
)


class FakeBoxes:
    """Lightweight stand-in for Ultralytics `Boxes` results."""

    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[float],
    ) -> None:
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.conf.shape[0])


class FakeResult:
    """Lightweight stand-in for a single Ultralytics `Results` item."""

    def __init__(self, boxes: FakeBoxes | None) -> None:
        self.boxes = boxes


def _blank_frame(height: int = 480, width: int = 640) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


class TestDetectionConfigAndStructures:
    """Tests for configuration validation, device selection, and result structures."""

    def test_default_config_values(self) -> None:
        config = DetectionConfig()
        assert config.model_name == "yolo11n.pt"
        assert config.confidence_threshold == 0.25
        assert config.image_size == 640
        assert config.person_class_id == PERSON_CLASS_ID

    @pytest.mark.parametrize("bad_conf", [0.0, -0.1, 1.01])
    def test_invalid_confidence_threshold_raises(self, bad_conf: float) -> None:
        with pytest.raises(ValueError, match="confidence_threshold"):
            DetectionConfig(confidence_threshold=bad_conf)

    def test_invalid_image_size_raises(self) -> None:
        with pytest.raises(ValueError, match="image_size"):
            DetectionConfig(image_size=0)

    def test_select_inference_device_explicit_and_fallback(self) -> None:
        assert select_inference_device("cpu") == "cpu"
        with (
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.backends.mps.is_available", return_value=False),
        ):
            assert select_inference_device(None) == "cpu"
            assert select_inference_device("auto") == "cpu"

    def test_person_detection_result_structure(self) -> None:
        det = PersonDetection(bbox=(10.2, 20.7, 100.4, 240.9), confidence=0.875)
        assert det.bbox == (10.2, 20.7, 100.4, 240.9)
        assert det.int_bbox == (10, 21, 100, 241)
        assert det.confidence == pytest.approx(0.875)
        assert det.class_id == PERSON_CLASS_ID
        assert det.class_name == PERSON_CLASS_NAME

    def test_person_detection_rejects_inverted_bbox(self) -> None:
        with pytest.raises(ValueError, match="Invalid bounding box"):
            PersonDetection(bbox=(100.0, 50.0, 20.0, 80.0), confidence=0.9)


class TestPersonDetector:
    """Tests for model initialization, person-only filtering, empty results, and errors."""

    def test_model_initialization_via_ultralytics_api(self, tmp_path: Path) -> None:
        weights_path = tmp_path / "models" / "yolo11n.pt"
        config = DetectionConfig(model_path=weights_path, device="cpu")

        with patch("peopleflow.detection.detector.YOLO") as mock_yolo_cls:
            mock_instance = MagicMock()
            mock_yolo_cls.return_value = mock_instance

            detector = PersonDetector(config=config)

            mock_yolo_cls.assert_called_once_with(str(weights_path))
            assert detector.model_name == "yolo11n.pt"
            assert detector.device == "cpu"
            assert weights_path.parent.exists()

    def test_model_initialization_failure_raises_model_load_error(self) -> None:
        config = DetectionConfig(model_path="nonexistent_broken.pt", device="cpu")
        with (
            patch(
                "peopleflow.detection.detector.YOLO",
                side_effect=RuntimeError("corrupt weights"),
            ),
            pytest.raises(ModelLoadError, match="Failed to load YOLO model"),
        ):
            PersonDetector(config=config)

    def test_person_class_and_confidence_filtering(self) -> None:
        mock_model = MagicMock()
        # Simulate mixed classes: person (0), car (2), bus (5), plus low-conf person (0)
        fake_boxes = FakeBoxes(
            xyxy=[
                [15.0, 30.0, 120.0, 310.0],  # person, valid
                [200.0, 80.0, 450.0, 290.0],  # bus (class 5), must be filtered out
                [50.0, 60.0, 90.0, 150.0],  # person, below threshold (0.18 < 0.25)
                [310.5, 42.2, 410.8, 305.6],  # person, valid
                [400.0, 100.0, 500.0, 200.0],  # car (class 2), must be filtered out
            ],
            conf=[0.91, 0.96, 0.18, 0.64, 0.88],
            cls=[0.0, 5.0, 0.0, 0.0, 2.0],
        )
        mock_model.predict.return_value = [FakeResult(fake_boxes)]

        config = DetectionConfig(confidence_threshold=0.25, image_size=640, device="cpu")
        detector = PersonDetector(config=config, model=mock_model)

        frame = _blank_frame()
        detections = detector.detect(frame)

        mock_model.predict.assert_called_once_with(
            source=frame,
            conf=0.25,
            imgsz=640,
            classes=[PERSON_CLASS_ID],
            device="cpu",
            verbose=False,
        )

        assert len(detections) == 2
        assert all(d.class_id == PERSON_CLASS_ID for d in detections)
        assert all(d.class_name == PERSON_CLASS_NAME for d in detections)
        assert detections[0].bbox == pytest.approx((15.0, 30.0, 120.0, 310.0))
        assert detections[0].confidence == pytest.approx(0.91, rel=1e-5)
        assert detections[1].bbox == pytest.approx((310.5, 42.2, 410.8, 305.6))
        assert detections[1].confidence == pytest.approx(0.64, rel=1e-5)

    @pytest.mark.parametrize(
        "empty_prediction",
        [
            [],
            [FakeResult(None)],
            [FakeResult(FakeBoxes(xyxy=[], conf=[], cls=[]))],
        ],
    )
    def test_empty_detection_results(self, empty_prediction: list[FakeResult]) -> None:
        mock_model = MagicMock()
        mock_model.predict.return_value = empty_prediction

        detector = PersonDetector(config=DetectionConfig(device="cpu"), model=mock_model)
        detections = detector.detect(_blank_frame())
        assert detections == []

    def test_invalid_frame_raises_value_error(self) -> None:
        detector = PersonDetector(config=DetectionConfig(device="cpu"), model=MagicMock())
        with pytest.raises(ValueError, match="shape"):
            detector.detect(np.zeros((480, 640), dtype=np.uint8))

    def test_predict_failure_raises_inference_error(self) -> None:
        mock_model = MagicMock()
        mock_model.predict.side_effect = RuntimeError("backend execution failure")
        detector = PersonDetector(config=DetectionConfig(device="cpu"), model=mock_model)

        with pytest.raises(InferenceError, match="YOLO inference failed"):
            detector.detect(_blank_frame())

    def test_concurrent_detect_calls_are_serialized_by_lock(self) -> None:
        active_calls = 0
        max_concurrent = 0
        counter_guard = threading.Lock()

        def slow_predict(**_kwargs: object) -> list[FakeResult]:
            nonlocal active_calls, max_concurrent
            with counter_guard:
                active_calls += 1
                max_concurrent = max(max_concurrent, active_calls)
            time.sleep(0.03)
            with counter_guard:
                active_calls -= 1
            return []

        mock_model = MagicMock()
        mock_model.predict.side_effect = slow_predict
        detector = PersonDetector(config=DetectionConfig(device="cpu"), model=mock_model)

        errors: list[Exception] = []

        def worker() -> None:
            try:
                for _ in range(3):
                    detector.detect(_blank_frame())
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert mock_model.predict.call_count == 9
        assert max_concurrent == 1
