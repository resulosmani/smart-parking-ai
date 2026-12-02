"""Diagnostic tool: show everything a YOLO model detects in the first video frame.

Ignores class filters and uses a very low confidence threshold, so it reveals
whether vehicles are missed, detected with low confidence, or mistaken for
other classes.

Usage:
    python scripts/diagnose_detection.py --video videos/parking.mp4 --model models/yolov8n.pt
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

LOW_CONFIDENCE = 0.05


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Inspect raw YOLO detections on one frame.")
    parser.add_argument("--video", type=Path, required=True, help="path to the input video")
    parser.add_argument("--model", type=Path, required=True, help="path to the YOLO weights")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="inference image size in pixels (default: 640)",
    )
    return parser.parse_args()


def main() -> None:
    """Run the model on the first frame and print a summary per class."""
    args = parse_args()

    cap = cv2.VideoCapture(str(args.video))
    success, frame = cap.read()
    cap.release()
    if not success:
        print(f"Error: could not read a frame from {args.video}")
        return

    model = YOLO(str(args.model))
    result = model.predict(frame, conf=LOW_CONFIDENCE, imgsz=args.imgsz, verbose=False)[0]

    # Oriented-box models (OBB) store their detections in .obb instead of .boxes.
    boxes = result.obb if result.obb is not None else result.boxes

    counts = Counter()
    best_confidence = {}
    for class_id, confidence in zip(boxes.cls.tolist(), boxes.conf.tolist()):
        name = result.names[int(class_id)]
        counts[name] += 1
        best_confidence[name] = max(best_confidence.get(name, 0.0), confidence)

    print(f"Model: {args.model.name} | imgsz: {args.imgsz} | conf >= {LOW_CONFIDENCE}")
    print(f"Total detections: {len(boxes)}")
    for name, count in counts.most_common():
        print(f"  {name:<20} count: {count:<4} best confidence: {best_confidence[name]:.2f}")


if __name__ == "__main__":
    main()