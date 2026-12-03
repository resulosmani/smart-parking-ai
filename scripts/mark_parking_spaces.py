"""Interactive editor for marking parking spaces on the first frame of a video.

The editor has two modes:
    SELECT (default)  click a space to select it, drag it to move it,
                      drag its edges or corners to resize it
    DRAW              drag to draw one new space; the editor then returns to
                      SELECT mode with the new space selected

Spaces are saved to a JSON file used by the main application. If the output
file already exists, its spaces are loaded so they can be edited.

Usage:
    python scripts/mark_parking_spaces.py --video videos/parking.mp4 --output data/parking_spaces.json

Controls (letters work in upper or lower case):
    P              enter DRAW mode (press again to leave it)
    Left-click     select a space (SELECT mode)
    Left-drag      move the selected space, or resize it from an edge or corner
    Right-click    delete the space under the cursor
    C / Ctrl+C     copy the size of the selected space
    V / Ctrl+V     paste a space of the copied size, centered on the cursor
    U              undo the last added space
    ESC            leave DRAW mode and clear the selection
    S              save to the output file
    Q              quit (unsaved changes are lost)
"""

import argparse
import ctypes
import sys
from ctypes import wintypes
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

# Make modules in src/ importable when this script is run directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from parking_space import ParkingSpace, load_parking_spaces, save_parking_spaces  # noqa: E402
from visualization import draw_info_panel, draw_parking_spaces  # noqa: E402

WINDOW_NAME = "Mark Parking Spaces"
HIGHLIGHT_COLOR = (255, 0, 255)  # magenta, for the selected space and edits in progress
HANDLE_SIZE = 4  # Half the side length of the corner handles, in pixels
EDGE_TOLERANCE = 8  # How close (in pixels) the cursor must be to an edge to grab it
MIN_SPACE_SIZE = 10  # Rectangles smaller than this (in pixels) are treated as accidental clicks

MODE_SELECT = "select"
MODE_DRAW = "draw"

# Ctrl+letter combinations arrive as ASCII control codes (Ctrl+C = 3, Ctrl+V = 22).
COPY_KEYS = (3, ord("c"))
PASTE_KEYS = (22, ord("v"))
DRAW_KEY = ord("p")
UNDO_KEY = ord("u")
SAVE_KEY = ord("s")
QUIT_KEY = ord("q")
CANCEL_KEY = 27  # ESC
NO_KEY = 255  # waitKey(...) & 0xFF when no key was pressed

Box = tuple[int, int, int, int]


# ----- Mouse cursor (Windows only) -------------------------------------------
# OpenCV has no API for changing the cursor, so on Windows the system cursor is
# set directly through the Win32 API. On other systems set_cursor does nothing.

CURSOR_ARROW = "arrow"
CURSOR_CROSS = "cross"
CURSOR_MOVE = "move"
CURSOR_RESIZE_WE = "resize_we"  # left-right arrow
CURSOR_RESIZE_NS = "resize_ns"  # up-down arrow
CURSOR_RESIZE_NWSE = "resize_nwse"  # diagonal: top-left to bottom-right
CURSOR_RESIZE_NESW = "resize_nesw"  # diagonal: top-right to bottom-left

# Standard Windows cursor IDs (IDC_* constants in the Win32 API).
_WINDOWS_CURSOR_IDS = {
    CURSOR_ARROW: 32512,
    CURSOR_CROSS: 32515,
    CURSOR_RESIZE_NWSE: 32642,
    CURSOR_RESIZE_NESW: 32643,
    CURSOR_RESIZE_WE: 32644,
    CURSOR_RESIZE_NS: 32645,
    CURSOR_MOVE: 32646,
}

if sys.platform == "win32":
    _user32 = ctypes.windll.user32
    _user32.LoadCursorW.argtypes = [wintypes.HINSTANCE, wintypes.LPVOID]
    _user32.LoadCursorW.restype = wintypes.HANDLE
    _user32.SetCursor.argtypes = [wintypes.HANDLE]
    _user32.SetCursor.restype = wintypes.HANDLE
    _CURSOR_HANDLES = {
        name: _user32.LoadCursorW(None, cursor_id) for name, cursor_id in _WINDOWS_CURSOR_IDS.items()
    }

    def set_cursor(name: str) -> None:
        """Show the given system cursor over the editor window."""
        _user32.SetCursor(_CURSOR_HANDLES[name])

else:

    def set_cursor(name: str) -> None:
        """Do nothing: changing the cursor is only supported on Windows."""


def cursor_for_edges(edges: set[str]) -> str:
    """Return the resize cursor that matches the grabbed edges."""
    if edges in ({"left", "top"}, {"right", "bottom"}):
        return CURSOR_RESIZE_NWSE
    if edges in ({"right", "top"}, {"left", "bottom"}):
        return CURSOR_RESIZE_NESW
    if edges & {"left", "right"}:
        return CURSOR_RESIZE_WE
    return CURSOR_RESIZE_NS


# ----- Editor ----------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Mark parking spaces on the first frame of a video.")
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="path to the input video, e.g. videos/parking.mp4",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="JSON file to save the spaces to, e.g. data/parking_spaces.json",
    )
    return parser.parse_args()


def read_first_frame(video_path: Path) -> np.ndarray | None:
    """Return the first frame of the video, or None if it cannot be read."""
    cap = cv2.VideoCapture(str(video_path))
    success, frame = cap.read()
    cap.release()
    return frame if success else None


def normalize_box(box: Box) -> Box:
    """Return the box with (x1, y1) as the top-left and (x2, y2) as the bottom-right corner."""
    x1, y1, x2, y2 = box
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return x1, y1, x2, y2


class SpaceMarker:
    """Editor state: the parking spaces, the current mode and the edit in progress."""

    def __init__(self, spaces: list[ParkingSpace], frame_width: int, frame_height: int) -> None:
        self.spaces = list(spaces)
        self.frame_width = frame_width
        self.frame_height = frame_height

        self.mode = MODE_SELECT
        self.mouse_pos: tuple[int, int] | None = None
        self.selected_index: int | None = None
        self.hover_index: int | None = None  # space whose edge is under the cursor
        self.copied_size: tuple[int, int] | None = None

        # Edit in progress. At most one of these is active at a time.
        self.drag_start: tuple[int, int] | None = None  # drawing a new space
        self.drag_end: tuple[int, int] | None = None
        self.resize_edges: set[str] = set()  # resizing the selected space
        self.move_offset: tuple[int, int] | None = None  # moving the selected space

    @property
    def is_busy(self) -> bool:
        """True while a space is being drawn, resized or moved."""
        return self.drag_start is not None or bool(self.resize_edges) or self.move_offset is not None

    # ----- Keyboard actions ---------------------------------------------------

    def toggle_draw_mode(self) -> None:
        """Switch between DRAW and SELECT mode."""
        self.mode = MODE_DRAW if self.mode == MODE_SELECT else MODE_SELECT
        self.drag_start = self.drag_end = None
        self.hover_index = None

    def cancel(self) -> None:
        """Leave DRAW mode and clear the selection."""
        self.mode = MODE_SELECT
        self.drag_start = self.drag_end = None
        self.selected_index = None

    def undo(self) -> None:
        """Remove the most recently added space."""
        if self.spaces:
            self.spaces.pop()
            self.selected_index = None
            self.hover_index = None

    def copy_selected(self) -> bool:
        """Copy the size of the selected space. Return False if nothing is selected."""
        if self.selected_index is None:
            return False
        x1, y1, x2, y2 = self.spaces[self.selected_index].box
        self.copied_size = (x2 - x1, y2 - y1)
        return True

    def paste_at_cursor(self) -> bool:
        """Add a space of the copied size centered on the cursor and select it.

        Returns:
            False if nothing has been copied yet or the cursor is outside the window.
        """
        box = self.paste_preview()
        if box is None:
            return False
        self.spaces.append(ParkingSpace(space_id=len(self.spaces) + 1, box=box))
        self.selected_index = len(self.spaces) - 1
        return True

    def paste_preview(self) -> Box | None:
        """Return the box a paste would create at the cursor, or None if pasting is not possible."""
        if self.copied_size is None or self.mouse_pos is None:
            return None
        if self.mode != MODE_SELECT or self.is_busy:
            return None
        width, height = self.copied_size
        x, y = self.mouse_pos
        x1, y1 = self._clamp_top_left(x - width // 2, y - height // 2, width, height)
        return x1, y1, x1 + width, y1 + height

    # ----- Mouse handling -----------------------------------------------------

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        """Handle mouse events from OpenCV (registered with setMouseCallback)."""
        self.mouse_pos = (x, y)

        if event == cv2.EVENT_RBUTTONDOWN:
            self._delete_space_at(x, y)
        elif self.mode == MODE_DRAW:
            self._handle_draw_mode(event, x, y)
        else:
            self._handle_select_mode(event, x, y)

        set_cursor(self.cursor_at(x, y))

    def cursor_at(self, x: int, y: int) -> str:
        """Return the cursor that describes what a click at (x, y) would do."""
        if self.mode == MODE_DRAW:
            return CURSOR_CROSS
        if self.resize_edges:
            return cursor_for_edges(self.resize_edges)
        if self.move_offset is not None:
            return CURSOR_MOVE

        _, edges = self._find_edges_at(x, y)
        if edges:
            return cursor_for_edges(edges)
        if self._find_space_at(x, y) is not None:
            return CURSOR_MOVE
        return CURSOR_ARROW

    def _handle_draw_mode(self, event: int, x: int, y: int) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = self.drag_end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            added = self._add_space(normalize_box((*self.drag_start, x, y)))
            self.drag_start = self.drag_end = None
            if added:
                # Return to SELECT mode with the new space selected, ready to adjust.
                self.mode = MODE_SELECT
                self.selected_index = len(self.spaces) - 1

    def _handle_select_mode(self, event: int, x: int, y: int) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            # Edges take priority, so a space can be resized from its border.
            index, edges = self._find_edges_at(x, y)
            if edges:
                self.selected_index = index
                self.resize_edges = edges
                return
            self.selected_index = self._find_space_at(x, y)
            if self.selected_index is not None:
                x1, y1, _, _ = self.spaces[self.selected_index].box
                self.move_offset = (x - x1, y - y1)

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.resize_edges:
                self._resize(x, y)
            elif self.move_offset is not None:
                self._move(x, y)
            else:
                self.hover_index, _ = self._find_edges_at(x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            if self.resize_edges:
                self._finish_resize()
            self.move_offset = None

    # ----- Geometry helpers ---------------------------------------------------

    def _find_space_at(self, x: int, y: int) -> int | None:
        """Return the index of the topmost space containing (x, y), or None."""
        for index in reversed(range(len(self.spaces))):
            if self.spaces[index].contains(x, y):
                return index
        return None

    def _find_edges_at(self, x: int, y: int) -> tuple[int | None, set[str]]:
        """Return the index of the space with an edge near (x, y) and which edges are near.

        A corner returns two edges, e.g. {"left", "top"}. Spaces drawn later are
        checked first, because they are drawn on top.
        """
        tolerance = EDGE_TOLERANCE
        for index in reversed(range(len(self.spaces))):
            x1, y1, x2, y2 = self.spaces[index].box
            inside_grab_area = (
                x1 - tolerance <= x <= x2 + tolerance and y1 - tolerance <= y <= y2 + tolerance
            )
            if not inside_grab_area:
                continue

            edges = set()
            if abs(x - x1) <= tolerance:
                edges.add("left")
            elif abs(x - x2) <= tolerance:
                edges.add("right")
            if abs(y - y1) <= tolerance:
                edges.add("top")
            elif abs(y - y2) <= tolerance:
                edges.add("bottom")

            if edges:
                return index, edges
        return None, set()

    def _clamp_top_left(self, x1: int, y1: int, width: int, height: int) -> tuple[int, int]:
        """Return a top-left corner that keeps a box of the given size inside the frame."""
        x1 = min(max(0, x1), self.frame_width - width)
        y1 = min(max(0, y1), self.frame_height - height)
        return x1, y1

    # ----- Edits --------------------------------------------------------------

    def _add_space(self, box: Box) -> bool:
        """Append a new space numbered after the existing ones. Return False if it is too small."""
        x1, y1, x2, y2 = box
        if x2 - x1 < MIN_SPACE_SIZE or y2 - y1 < MIN_SPACE_SIZE:
            return False
        self.spaces.append(ParkingSpace(space_id=len(self.spaces) + 1, box=box))
        return True

    def _move(self, x: int, y: int) -> None:
        space = self.spaces[self.selected_index]
        x1, y1, x2, y2 = space.box
        width, height = x2 - x1, y2 - y1
        offset_x, offset_y = self.move_offset
        new_x1, new_y1 = self._clamp_top_left(x - offset_x, y - offset_y, width, height)
        self.spaces[self.selected_index] = replace(
            space, box=(new_x1, new_y1, new_x1 + width, new_y1 + height)
        )

    def _resize(self, x: int, y: int) -> None:
        space = self.spaces[self.selected_index]
        x1, y1, x2, y2 = space.box
        if "left" in self.resize_edges:
            x1 = x
        if "right" in self.resize_edges:
            x2 = x
        if "top" in self.resize_edges:
            y1 = y
        if "bottom" in self.resize_edges:
            y2 = y
        # The box may be temporarily inverted while dragging; it is fixed in _finish_resize.
        self.spaces[self.selected_index] = replace(space, box=(x1, y1, x2, y2))

    def _finish_resize(self) -> None:
        space = self.spaces[self.selected_index]
        self.spaces[self.selected_index] = replace(space, box=normalize_box(space.box))
        self.resize_edges = set()

    def _delete_space_at(self, x: int, y: int) -> None:
        remaining = [space for space in self.spaces if not space.contains(x, y)]
        # Renumber so the IDs stay consecutive after a deletion.
        self.spaces = [
            ParkingSpace(space_id=number, box=space.box)
            for number, space in enumerate(remaining, start=1)
        ]
        self.selected_index = None
        self.hover_index = None


def draw_highlight(frame: np.ndarray, box: Box) -> None:
    """Draw a highlighted outline with square handles on each corner."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), HIGHLIGHT_COLOR, thickness=2)
    for corner_x, corner_y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
        cv2.rectangle(
            frame,
            (corner_x - HANDLE_SIZE, corner_y - HANDLE_SIZE),
            (corner_x + HANDLE_SIZE, corner_y + HANDLE_SIZE),
            HIGHLIGHT_COLOR,
            thickness=-1,
        )


def render(frame: np.ndarray, marker: SpaceMarker) -> np.ndarray:
    """Return a copy of the frame with the spaces, the current edit and help text."""
    canvas = frame.copy()
    draw_parking_spaces(canvas, marker.spaces)

    # Thin outline on a hovered space shows that its edge can be grabbed.
    if marker.hover_index is not None and marker.hover_index != marker.selected_index:
        x1, y1, x2, y2 = marker.spaces[marker.hover_index].box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), HIGHLIGHT_COLOR, thickness=1)

    if marker.selected_index is not None:
        draw_highlight(canvas, marker.spaces[marker.selected_index].box)

    if marker.drag_start is not None and marker.drag_end is not None:
        cv2.rectangle(canvas, marker.drag_start, marker.drag_end, HIGHLIGHT_COLOR, thickness=2)

    preview = marker.paste_preview()
    if preview is not None:
        x1, y1, x2, y2 = preview
        cv2.rectangle(canvas, (x1, y1), (x2, y2), HIGHLIGHT_COLOR, thickness=1)

    copied = "none" if marker.copied_size is None else "{}x{}".format(*marker.copied_size)
    draw_info_panel(
        canvas,
        [
            f"Mode: {marker.mode.upper()} | Spaces: {len(marker.spaces)}",
            f"Copied: {copied}",
            "P: draw | Click: select | Drag: move",
            "Drag edge: resize | C: copy | V: paste",
            "Right-click: delete | U: undo",
            "ESC: cancel | S: save | Q: quit",
        ],
    )
    return canvas


def normalize_key(key: int) -> int:
    """Map upper-case letters to lower case, so shortcuts work with Caps Lock on."""
    if ord("A") <= key <= ord("Z"):
        return key + (ord("a") - ord("A"))
    return key


def handle_key(key: int, marker: SpaceMarker, output_path: Path) -> bool:
    """Apply a keyboard action. Return False when the editor should quit."""
    key = normalize_key(key)

    if key == QUIT_KEY:
        return False
    if key == DRAW_KEY:
        marker.toggle_draw_mode()
    elif key == CANCEL_KEY:
        marker.cancel()
    elif key == UNDO_KEY:
        marker.undo()
    elif key == SAVE_KEY:
        save_parking_spaces(output_path, marker.spaces)
        print(f"Saved {len(marker.spaces)} spaces to {output_path}")
    elif key in COPY_KEYS:
        if marker.copy_selected():
            print("Copied space size {}x{}".format(*marker.copied_size))
        else:
            print("Nothing to copy: click a space to select it first.")
    elif key in PASTE_KEYS:
        if marker.paste_at_cursor():
            print(f"Pasted space {len(marker.spaces)}")
        else:
            print("Nothing to paste: select a space and copy it first (C).")
    elif key != NO_KEY:
        # Helps diagnose keyboards or layouts that send unexpected codes.
        print(f"Key code {key} has no action.")
    return True


def main() -> None:
    """Run the interactive editor window."""
    args = parse_args()

    if not args.video.exists():
        print(f"Error: video not found: {args.video}")
        return
    frame = read_first_frame(args.video)
    if frame is None:
        print(f"Error: could not read a frame from {args.video}")
        return

    spaces = load_parking_spaces(args.output) if args.output.exists() else []
    if spaces:
        print(f"Loaded {len(spaces)} existing spaces from {args.output}")

    frame_height, frame_width = frame.shape[:2]
    marker = SpaceMarker(spaces, frame_width, frame_height)
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, marker.on_mouse)

    while True:
        cv2.imshow(WINDOW_NAME, render(frame, marker))
        key = cv2.waitKey(20) & 0xFF
        if not handle_key(key, marker, args.output):
            break
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()