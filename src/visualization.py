"""Drawing helpers for annotating video frames."""

import cv2
import numpy as np

from detection import Detection

# Colors are in BGR order, as used by OpenCV.
DETECTION_COLOR = (255, 200, 0)  # light blue
TEXT_COLOR = (255, 255, 255)  # white
PANEL_COLOR = (0, 0, 0)  # black
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    """Draw a bounding box and a label for each detected vehicle.

    Args:
        frame: Image to draw on. It is modified in place.
        detections: Vehicles returned by the detector.
    """
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), DETECTION_COLOR, thickness=2)

        label = f"{detection.label} {detection.confidence:.2f}"
        # Keep the label inside the image when the box touches the top edge.
        label_y = max(y1 - 5, 12)
        cv2.putText(frame, label, (x1, label_y), FONT, 0.4, DETECTION_COLOR, 1)


def draw_info_panel(frame: np.ndarray, lines: list[str]) -> None:
    """Draw lines of text on a dark panel in the top-left corner.

    Args:
        frame: Image to draw on. It is modified in place.
        lines: Text lines to display, from top to bottom.
    """
    padding = 10
    line_height = 28
    panel_width = 300
    panel_height = padding * 2 + line_height * len(lines)

    # thickness=-1 fills the rectangle instead of drawing its outline.
    cv2.rectangle(frame, (0, 0), (panel_width, panel_height), PANEL_COLOR, thickness=-1)

    for index, line in enumerate(lines):
        y = padding + line_height * (index + 1) - 8
        cv2.putText(frame, line, (padding, y), FONT, 0.7, TEXT_COLOR, 2)