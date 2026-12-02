"""Vehicle detection using a pretrained YOLOv8 model.

Works with both standard models (e.g. yolov8n.pt, trained on COCO) and
oriented-box models (e.g. yolov8n-obb.pt, trained on aerial imagery from DOTA).
For top-down parking footage the OBB model is recommended, because COCO
contains almost no vehicles seen from above.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO

# Class names treated as vehicles, covering both COCO and DOTA models.
VEHICLE_CLASS_NAMES = {
    "car",
    "motorcycle",
    "bus",
    "truck",
    "small vehicle",
    "large vehicle",
}
DEFAULT_CONFIDENCE = 0.25


@dataclass(frozen=True)
class Detection:
    """A single detected vehicle.

    Attributes:
        box: Axis-aligned bounding box as (x1, y1, x2, y2) in pixels, where
            (x1, y1) is the top-left corner and (x2, y2) the bottom-right corner.
        confidence: Detection confidence between 0 and 1.
        label: Class name reported by the model, e.g. "small vehicle".
    """

    box: tuple[int, int, int, int]
    confidence: float
    label: str


class VehicleDetector:
    """Detects vehicles in video frames with YOLOv8."""

    def __init__(self, model_path: Path, confidence: float = DEFAULT_CONFIDENCE) -> None:
        """Load the YOLO model and find which of its classes are vehicles.

        Args:
            model_path: Path to the YOLOv8 weights file (.pt).
            confidence: Minimum confidence required to keep a detection.

        Raises:
            ValueError: If the model has no vehicle classes.
        """
        self.model = YOLO(str(model_path))
        self.confidence = confidence

        # Look up class IDs by name, because each model numbers its classes differently.
        self.vehicle_class_ids = [
            class_id
            for class_id, name in self.model.names.items()
            if name in VEHICLE_CLASS_NAMES
        ]
        if not self.vehicle_class_ids:
            raise ValueError(f"Model {model_path.name} has no vehicle classes.")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect vehicles in a single frame.

        Args:
            frame: BGR image as returned by OpenCV.

        Returns:
            Detected vehicles in this frame.
        """
        result = self.model.predict(
            frame,
            conf=self.confidence,
            classes=self.vehicle_class_ids,
            verbose=False,
        )[0]

        # OBB models store detections in .obb; standard models use .boxes.
        boxes = result.obb if result.obb is not None else result.boxes

        detections = []
        for xyxy, class_id, confidence in zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()
        ):
            x1, y1, x2, y2 = (int(value) for value in xyxy)
            detections.append(
                Detection(
                    box=(x1, y1, x2, y2),
                    confidence=confidence,
                    label=self.model.names[int(class_id)],
                )
            )
        return detections