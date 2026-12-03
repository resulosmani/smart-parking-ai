"""Smart Parking AI - application entry point.

Reads a recorded parking lot video frame by frame, detects vehicles with
YOLOv8 and draws the predefined parking spaces. Occupancy analysis is added
in later steps.

Usage:
    python src/main.py --video videos/parking.mp4 --model models/yolov8n-obb.pt --spaces data/parking_spaces.json

Controls:
    SPACE  pause / resume
    Q      quit
"""

import argparse
import time
from pathlib import Path

import cv2

from detection import VehicleDetector
from parking_space import load_parking_spaces
from visualization import draw_detections, draw_info_panel, draw_parking_spaces

WINDOW_NAME = "Smart Parking AI"
QUIT_KEY = ord("q")
PAUSE_KEY = ord(" ")
DEFAULT_DELAY_MS = 30  # Fallback when the video reports no FPS


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments with ``video``, ``model`` and ``spaces`` paths.
    """
    parser = argparse.ArgumentParser(
        description="Detect free and occupied parking spaces in a recorded video."
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="path to the input video, e.g. videos/parking.mp4",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="path to the YOLOv8 weights, e.g. models/yolov8n-obb.pt",
    )
    parser.add_argument(
        "--spaces",
        type=Path,
        required=True,
        help="JSON file with parking spaces, e.g. data/parking_spaces.json",
    )
    return parser.parse_args()


def get_frame_delay(fps: float) -> int:
    """Return the delay in milliseconds needed to play the video at its native speed.

    Args:
        fps: Frames per second reported by the video.

    Returns:
        Delay between frames in milliseconds (at least 1).
    """
    if fps <= 0:
        return DEFAULT_DELAY_MS
    return max(1, int(1000 / fps))


def main() -> None:
    """Run vehicle detection on each video frame and display the result."""
    args = parse_args()
    video_path: Path = args.video
    model_path: Path = args.model
    spaces_path: Path = args.spaces

    for path, description in ((video_path, "video"), (model_path, "model"), (spaces_path, "spaces file")):
        if not path.exists():
            print(f"Error: {description} not found: {path}")
            return

    spaces = load_parking_spaces(spaces_path)
    print(f"Loaded {len(spaces)} parking spaces from {spaces_path.name}")

    print(f"Loading model: {model_path.name}")
    detector = VehicleDetector(model_path)

    cap = cv2.VideoCapture(str(video_path))
    # OpenCV does not raise on failure, so the result must be checked explicitly.
    if not cap.isOpened():
        print(f"Error: could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {video_path.name} | {width}x{height}, {fps:.1f} FPS, {total_frames} frames")

    delay_ms = get_frame_delay(fps)
    frame_number = 0

    while True:
        success, frame = cap.read()
        if not success:
            print("End of video.")
            break

        frame_number += 1

        start = time.perf_counter()
        detections = detector.detect(frame)
        inference_ms = (time.perf_counter() - start) * 1000

        draw_parking_spaces(frame, spaces)
        draw_detections(frame, detections)
        draw_info_panel(
            frame,
            [
                f"Frame: {frame_number}/{total_frames}",
                f"Spaces: {len(spaces)}",
                f"Vehicles: {len(detections)}",
                f"Inference: {inference_ms:.0f} ms",
            ],
        )
        cv2.imshow(WINDOW_NAME, frame)

        # Detection already takes time, so only wait for what is left of the frame delay.
        # waitKey is also required for the window to refresh.
        wait_ms = max(1, delay_ms - int(inference_ms))
        key = cv2.waitKey(wait_ms) & 0xFF
        if key == QUIT_KEY:
            print("Stopped by user.")
            break
        if key == PAUSE_KEY:
            cv2.waitKey(0)

        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            print("Window closed.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()