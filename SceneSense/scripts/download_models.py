#!/usr/bin/env python3
"""
SceneSense AI — Model download script.
Downloads and caches all required model weights.

Usage:
    python scripts/download_models.py [--model yolov8n|yolov8s|yolov8m]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def download_yolo(variant: str = "yolov8n"):
    """Download YOLOv8 via ultralytics (auto-cached in ~/.ultralytics)."""
    print(f"Downloading YOLO: {variant}...")
    try:
        from ultralytics import YOLO
        model = YOLO(f"{variant}.pt")
        print(f"  ✓ {variant} ready at {model.ckpt_path}")
    except ImportError:
        print("  ✗ ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)


def download_clip():
    """Download CLIP ViT-B/32 weights."""
    print("Downloading CLIP ViT-B/32...")
    try:
        import clip
        model, _ = clip.load("ViT-B/32")
        print("  ✓ CLIP ViT-B/32 ready")
    except ImportError:
        print("  ✗ CLIP not installed.")
        print("  Run: pip install git+https://github.com/openai/CLIP.git")
        sys.exit(1)


def check_torch():
    print("Checking PyTorch...")
    try:
        import torch
        device = "N/A"
        if torch.cuda.is_available():
            device = f"CUDA ({torch.cuda.get_device_name(0)})"
        elif torch.backends.mps.is_available():
            device = "Apple MPS"
        else:
            device = "CPU"
        print(f"  ✓ PyTorch {torch.__version__} | Accelerator: {device}")
    except ImportError:
        print("  ✗ PyTorch not installed. See https://pytorch.org/get-started/locally/")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download SceneSense AI model weights")
    parser.add_argument("--model", default="yolov8n",
                        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l"],
                        help="YOLO variant (n=nano, s=small, m=medium, l=large)")
    args = parser.parse_args()

    print("\n=== SceneSense AI — Model Setup ===\n")
    check_torch()
    download_yolo(args.model)
    download_clip()
    print("\n✅ All models ready. You can now start the backend.\n")
