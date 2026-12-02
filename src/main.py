"""Smart Parking AI - application entry point.

Reads a recorded parking lot video frame by frame and displays it.
Vehicle detection and occupancy analysis are added in later steps.

Usage:
    python src/main.py --video videos/parking.mp4

Controls:
    SPACE  pause / resume
    Q      quit
"""

import argparse
from pathlib import Path

import cv2

WINDOW_NAME = "Smart Parking AI"
QUIT_KEY = ord("q")
PAUSE_KEY = ord(" ")
DEFAULT_DELAY_MS = 30  # Fallback when the video reports no FPS


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments with a ``video`` attribute holding the input video path.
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
    """Open the video, display each frame, and handle user input."""
    args = parse_args()
    video_path: Path = args.video

    if not video_path.exists():
        print(f"Error: video not found: {video_path}")
        return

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
        if frame_number == 1:
            print(f"Frame shape (height, width, channels): {frame.shape}")

        cv2.putText(
            frame,
            f"Frame: {frame_number}/{total_frames}",
            org=(20, 40),
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=1,
            color=(255, 255, 255),  # OpenCV uses BGR order
            thickness=2,
        )
        cv2.imshow(WINDOW_NAME, frame)

        # waitKey is also required for the window to refresh.
        key = cv2.waitKey(delay_ms) & 0xFF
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