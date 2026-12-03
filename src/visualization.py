"""Drawing helpers for annotating video frames."""

import cv2
import numpy as np

from detection import Detection
from occupancy import status_label
from parking_space import ParkingSpace

# Colors are in BGR order, as used by OpenCV.
DETECTION_COLOR = (255, 200, 0)  # light blue
SPACE_COLOR = (0, 255, 255)  # yellow, for spaces without a known status
FREE_COLOR = (0, 200, 0)  # green
OCCUPIED_COLOR = (0, 0, 255)  # red
TEXT_COLOR = (255, 255, 255)  # white
PANEL_COLOR = (0, 0, 0)  # black

FILL_OPACITY = 0.25  # Opacity of the colored fill inside each space (0 = none, 1 = solid)

FONT = cv2.FONT_HERSHEY_SIMPLEX
SPACE_FONT_SCALE = 0.4
PANEL_FONT_SCALE = 0.45
PANEL_THICKNESS = 1
PANEL_PADDING = 6
PANEL_LINE_HEIGHT = 18


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as MM:SS, e.g. 75.4 -> "01:15"."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes:02d}:{secs:02d}"


def draw_parking_spaces(
    frame: np.ndarray,
    spaces: list[ParkingSpace],
    statuses: dict[int, bool] | None = None,
    durations: dict[int, float] | None = None,
) -> None:
    """Draw each parking space, colored by its status when one is given.

    Free spaces are green and occupied spaces red, both with a translucent fill
    and a label such as "12 FREE". Without statuses, spaces are drawn in yellow
    with their number only. When durations are given, occupied spaces also show
    a timer in their bottom-left corner.

    Args:
        frame: Image to draw on. It is modified in place.
        spaces: Parking spaces to draw.
        statuses: Optional mapping from space ID to True if occupied, False if free.
        durations: Optional mapping from space ID to occupied time in seconds.
    """
    if statuses is not None:
        # Draw the fills on a copy and blend it with the frame to make them translucent.
        overlay = frame.copy()
        for space in spaces:
            x1, y1, x2, y2 = space.box
            color = OCCUPIED_COLOR if statuses.get(space.space_id, False) else FREE_COLOR
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness=-1)
        cv2.addWeighted(overlay, FILL_OPACITY, frame, 1 - FILL_OPACITY, 0, dst=frame)

    for space in spaces:
        x1, y1, x2, y2 = space.box
        if statuses is None:
            color = SPACE_COLOR
            label = str(space.space_id)
        else:
            occupied = statuses.get(space.space_id, False)
            color = OCCUPIED_COLOR if occupied else FREE_COLOR
            label = f"{space.space_id} {status_label(occupied)}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)
        cv2.putText(frame, label, (x1 + 4, y1 + 14), FONT, SPACE_FONT_SCALE, TEXT_COLOR, 1)

        if durations is not None and space.space_id in durations:
            timer = format_duration(durations[space.space_id])
            cv2.putText(frame, timer, (x1 + 4, y2 - 5), FONT, SPACE_FONT_SCALE, TEXT_COLOR, 1)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    """Draw a thin bounding box for each detected vehicle.

    Args:
        frame: Image to draw on. It is modified in place.
        detections: Vehicles returned by the detector.
    """
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), DETECTION_COLOR, thickness=1)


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