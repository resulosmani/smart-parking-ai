"""Parking space definitions and their storage in a JSON file."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ParkingSpace:
    """A parking space defined as a rectangle in pixel coordinates.

    Attributes:
        space_id: Number shown on screen, starting at 1.
        box: Rectangle as (x1, y1, x2, y2), where (x1, y1) is the top-left
            corner and (x2, y2) the bottom-right corner.
    """

    space_id: int
    box: tuple[int, int, int, int]

    def contains(self, x: int, y: int) -> bool:
        """Return True if the point (x, y) lies inside this space."""
        x1, y1, x2, y2 = self.box
        return x1 <= x <= x2 and y1 <= y <= y2


def save_parking_spaces(path: Path, spaces: list[ParkingSpace]) -> None:
    """Save parking spaces to a JSON file, creating parent folders if needed.

    Args:
        path: Destination JSON file.
        spaces: Parking spaces to save.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"spaces": [{"id": space.space_id, "box": list(space.box)} for space in spaces]}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_parking_spaces(path: Path) -> list[ParkingSpace]:
    """Load parking spaces from a JSON file created by save_parking_spaces.

    Args:
        path: JSON file to read.

    Returns:
        Parking spaces in the order they were saved.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        ParkingSpace(space_id=item["id"], box=tuple(item["box"]))
        for item in data["spaces"]
    ]