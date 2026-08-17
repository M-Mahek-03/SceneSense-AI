#!/usr/bin/env python3
"""
Quick smoke-test for the FramePipeline.
Runs analysis on a synthetic test image and prints results.

Usage:
    python scripts/test_pipeline.py [--image path/to/image.jpg]
"""
import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

import cv2
import numpy as np


def make_test_frame() -> np.ndarray:
    """Generate a synthetic 640×480 test frame (blue sky + green ground)."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Sky: blue gradient
    for y in range(168):
        frame[y, :] = [200 - y, 150 - y // 2, 50 + y]
    # Ground: green
    frame[168:, :] = [34, 100, 34]
    # Road: gray strip
    frame[320:, 200:440] = [80, 80, 80]
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="Path to test image")
    args = parser.parse_args()

    from app.processors.frame_pipeline import FramePipeline

    pipeline = FramePipeline()
    print("Loading models (first run may take a minute)...")
    pipeline.load_models()
    print("Models loaded.\n")

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Could not read image: {args.image}")
            sys.exit(1)
    else:
        print("No image provided — using synthetic test frame.")
        frame = make_test_frame()

    print("Processing frame...")
    result = pipeline.process(frame)

    # Print a clean summary (without the base64 image)
    summary = {k: v for k, v in result.items() if k != "rendered_frame_b64"}
    print(json.dumps(summary, indent=2, default=str))
    print(f"\n✅ Pipeline test complete. Processing time: {result['processing_ms']} ms")


if __name__ == "__main__":
    main()
