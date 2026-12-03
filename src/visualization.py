"""Drawing helpers for annotating video frames."""

import cv2
import numpy as np

from detection import Detection
from parking_space import ParkingSpace

# Colors are in BGR order, as used by OpenCV.
DETECTION_COLOR = (255, 200, 0)  # light blue
SPACE_COLOR = (0, 255, 255)  # yellow
TEXT_COLOR = (255, 255, 255)  # white
PANEL_COLOR = (0, 0, 0)  # black

FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_FONT_SCALE = 0.45
PANEL_THICKNESS = 1
PANEL_PADDING = 6
PANEL_LINE_HEIGHT = 18


def draw_parking_spaces(frame: np.ndarray, spaces: list[ParkingSpace]) -> None:
    """Draw the outline and number of each parking space.

    Args:
        frame: Image to draw on. It is modified in place.
        spaces: Parking spaces to draw.
    """
    for space in spaces:
        x1, y1, x2, y2 = space.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), SPACE_COLOR, thickness=2)
        cv2.putText(frame, str(space.space_id), (x1 + 4, y1 + 16), FONT, 0.45, SPACE_COLOR, 1)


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
    """Draw lines of text on a dark panel in the top-right corner.

    The panel width adapts to the longest line.

    Args:
        frame: Image to draw on. It is modified in place.
        lines: Text lines to display, from top to bottom.
    """
    text_widths = [
        cv2.getTextSize(line, FONT, PANEL_FONT_SCALE, PANEL_THICKNESS)[0][0]
        for line in lines
    ]
    panel_width = max(text_widths, default=0) + PANEL_PADDING * 2
    panel_height = PANEL_PADDING * 2 + PANEL_LINE_HEIGHT * len(lines)

    # Anchor the panel to the right edge of the frame.
    frame_width = frame.shape[1]
    panel_x1 = frame_width - panel_width

    # thickness=-1 fills the rectangle instead of drawing its outline.
    cv2.rectangle(frame, (panel_x1, 0), (frame_width, panel_height), PANEL_COLOR, thickness=-1)

    for index, line in enumerate(lines):
        y = PANEL_PADDING + PANEL_LINE_HEIGHT * (index + 1) - 5
        cv2.putText(
            frame,
            line,
            (panel_x1 + PANEL_PADDING, y),
            FONT,
            PANEL_FONT_SCALE,
            TEXT_COLOR,
            PANEL_THICKNESS,
        )