"""Parking space occupancy: decide which spaces are occupied by detected vehicles.

A space counts as occupied when a vehicle box covers enough of it. Detections can
disappear or appear for a single frame, which would make the status flicker, so
the decision is smoothed over time: a space only changes status after the new
status has been observed for several consecutive frames.

The tracker also records when each status started, so it can report how long
each space has been occupied. Durations are measured in video time (frames
divided by FPS), so they do not depend on how fast the video is processed.
"""

from dataclasses import dataclass

from detection import Detection
from parking_space import ParkingSpace

Box = tuple[int, int, int, int]

# A vehicle must cover at least this fraction of the smaller of the two boxes.
DEFAULT_OVERLAP_THRESHOLD = 0.4
# Consecutive frames a new status must persist before it is accepted.
DEFAULT_SWITCH_FRAMES = 12  # about half a second at 24 FPS


def box_area(box: Box) -> int:
    """Return the area of a box in square pixels (0 for an empty or inverted box)."""
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(a: Box, b: Box) -> int:
    """Return the area shared by two boxes, or 0 if they do not overlap."""
    overlap = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return box_area(overlap)


def overlap_ratio(space_box: Box, vehicle_box: Box) -> float:
    """Return the shared area divided by the area of the smaller box.

    Dividing by the smaller box gives a value close to 1 both when a car fills a
    space and when a small vehicle, such as a motorcycle, sits inside it.
    """
    smaller_area = min(box_area(space_box), box_area(vehicle_box))
    if smaller_area == 0:
        return 0.0
    return intersection_area(space_box, vehicle_box) / smaller_area


def is_space_occupied(space: ParkingSpace, detections: list[Detection], threshold: float) -> bool:
    """Return True if any detected vehicle overlaps the space by at least the threshold."""
    return any(overlap_ratio(space.box, detection.box) >= threshold for detection in detections)


def status_label(occupied: bool) -> str:
    """Return the display label for a space status."""
    return "OCCUPIED" if occupied else "FREE"


@dataclass
class _SpaceState:
    """Smoothed status of one parking space."""

    occupied: bool
    since_frame: int  # Frame number at which the current status started
    pending_frames: int = 0  # Consecutive frames whose observation disagreed with `occupied`


class OccupancyTracker:
    """Tracks the occupancy status of every parking space across video frames."""

    def __init__(
        self,
        spaces: list[ParkingSpace],
        overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
        switch_frames: int = DEFAULT_SWITCH_FRAMES,
    ) -> None:
        """Create a tracker for the given spaces.

        Args:
            spaces: Parking spaces to track.
            overlap_threshold: Minimum overlap ratio for a vehicle to occupy a space.
            switch_frames: Consecutive frames a new status must persist before it is accepted.
        """
        self.spaces = spaces
        self.overlap_threshold = overlap_threshold
        self.switch_frames = switch_frames
        self._states: dict[int, _SpaceState] = {}
        self._frame_number = 0

    def update(self, detections: list[Detection]) -> dict[int, bool]:
        """Update every space with the detections of a new frame.

        Args:
            detections: Vehicles detected in the current frame.

        Returns:
            Mapping from space ID to True if the space is occupied, False if free.
        """
        self._frame_number += 1

        for space in self.spaces:
            observed = is_space_occupied(space, detections, self.overlap_threshold)
            state = self._states.get(space.space_id)

            if state is None:
                # First frame: there is no history to smooth yet.
                self._states[space.space_id] = _SpaceState(
                    occupied=observed, since_frame=self._frame_number
                )
            elif observed == state.occupied:
                state.pending_frames = 0
            else:
                state.pending_frames += 1
                if state.pending_frames >= self.switch_frames:
                    state.occupied = observed
                    # The new status began when it was first observed, not when it was accepted.
                    state.since_frame = self._frame_number - self.switch_frames + 1
                    state.pending_frames = 0

        return {space_id: state.occupied for space_id, state in self._states.items()}

    def occupied_durations(self, fps: float) -> dict[int, float]:
        """Return how long each occupied space has been occupied, in seconds of video time.

        Spaces that were occupied from the first frame are timed from the start of
        the video, because the true arrival time is unknown.

        Args:
            fps: Frames per second of the video.

        Returns:
            Mapping from space ID to occupied duration in seconds, for occupied spaces only.
        """
        if fps <= 0:
            return {}
        return {
            space_id: (self._frame_number - state.since_frame + 1) / fps
            for space_id, state in self._states.items()
            if state.occupied
        }