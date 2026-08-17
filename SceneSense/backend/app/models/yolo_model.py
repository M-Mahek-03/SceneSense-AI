"""
YOLOv8/v11 object detection wrapper.
Handles detection of objects, people, vehicles, animals, etc.
"""
import logging
from pathlib import Path
from typing import Optional
import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# Full label map covering all SceneSense categories
CATEGORY_MAP = {
    # Living beings
    "person":       "people",
    "bird":         "animals",
    "cat":          "animals",
    "dog":          "animals",
    "horse":        "animals",
    "cow":          "animals",
    "sheep":        "animals",
    "elephant":     "animals",
    "bear":         "animals",
    "zebra":        "animals",
    "giraffe":      "animals",
    # Transportation
    "car":          "vehicles",
    "motorcycle":   "vehicles",
    "bicycle":      "vehicles",
    "truck":        "vehicles",
    "bus":          "vehicles",
    "train":        "vehicles",
    "boat":         "vehicles",
    "airplane":     "vehicles",
    # Urban infrastructure
    "traffic light": "infrastructure",
    "stop sign":     "infrastructure",
    "bench":         "furniture",
    "fire hydrant":  "infrastructure",
    # SpatialLM furniture — bedroom
    "bed":          "furniture",
    "pillow":       "furniture",
    # SpatialLM furniture — living room
    "couch":        "furniture",
    "chair":        "furniture",
    "dining table": "furniture",
    "tv":           "electronics",
    "remote":       "electronics",
    "clock":        "decor",
    "vase":         "decor",
    "potted plant": "decor",
    # SpatialLM furniture — office / desk
    "laptop":       "electronics",
    "keyboard":     "electronics",
    "mouse":        "electronics",
    "book":         "objects",
    "scissors":     "objects",
    "backpack":     "objects",
    "suitcase":     "objects",
    "cell phone":   "electronics",
    # SpatialLM furniture — kitchen / bathroom
    "refrigerator": "appliances",
    "microwave":    "appliances",
    "oven":         "appliances",
    "toaster":      "appliances",
    "sink":         "appliances",
    "toilet":       "appliances",
    "hair drier":   "objects",
    "toothbrush":   "objects",
    # Kitchen tableware
    "bottle":       "objects",
    "cup":          "objects",
    "bowl":         "objects",
    "wine glass":   "objects",
    "fork":         "objects",
    "knife":        "objects",
    "spoon":        "objects",
    # Decor / misc
    "teddy bear":   "objects",
    "umbrella":     "objects",
    "handbag":      "objects",
    "tie":          "clothing",
}

CONFIDENCE_THRESHOLD = 0.45   # slightly lower for seg model (masks are more precise)

# How many polygon points to use for contour — fewer = smoother, more = tighter fit
CONTOUR_POINTS = 24

# Objects that require outdoor suppression — only skip if confidence is low
# AND scene is likely outdoor. The pipeline handles scene-gating.
INDOOR_ONLY_LABELS = {
    "toothbrush", "hair drier", "toilet", "sink", "refrigerator",
    "microwave", "oven", "toaster", "bathtub",
}

# Labels that need higher confidence to be trusted (prone to false positives)
HIGH_CONFIDENCE_LABELS = {
    "bowl", "vase", "cup", "wine glass", "fork", "knife", "spoon",
    "cell phone", "scissors", "teddy bear", "hair drier",
}
HIGH_CONFIDENCE_THRESHOLD = 0.65


class YOLOModel:
    """Wraps Ultralytics YOLO for object detection."""

    def __init__(self, model_path: Optional[str] = None, device: str = "auto"):
        self.device = self._resolve_device(device)
        self.model_path = model_path or "yolov8n-seg.pt"
        self.model = None
        self._is_seg = False

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device

    def load(self):
        """Lazy-load the model and warm up with a dummy inference pass."""
        try:
            from ultralytics import YOLO
            # Prefer seg model; fall back gracefully to detection-only
            seg_path = self.model_path.replace(".pt", "-seg.pt") if not self.model_path.endswith("-seg.pt") else self.model_path
            import os
            if os.path.exists(seg_path):
                load_path = seg_path
            else:
                # Let ultralytics auto-download the seg variant
                base = os.path.splitext(os.path.basename(self.model_path))[0]  # e.g. yolov8n
                load_path = f"{base}-seg.pt"
            self._is_seg = True
            self.model = YOLO(load_path)
            self.model.to(self.device)
            logger.info(f"YOLO-seg loaded on {self.device} from {load_path}")
            import numpy as np
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            self.model(dummy, conf=0.5, verbose=False)
            logger.info("YOLO warm-up complete.")
        except ImportError:
            raise ImportError("ultralytics not installed. Run: pip install ultralytics")

    def detect(self, frame: np.ndarray) -> dict:
        """
        Run detection on a single BGR frame.
        Returns bbox + contour polygon for each detection.
        Contour is a flat list [x0,y0, x1,y1, ...] in 640×480 space.
        """
        if self.model is None:
            self.load()

        TARGET_W, TARGET_H = 640, 480
        orig_h, orig_w = frame.shape[:2]
        if orig_w != TARGET_W or orig_h != TARGET_H:
            frame_resized = cv2.resize(frame, (TARGET_W, TARGET_H))
        else:
            frame_resized = frame

        results = self.model(frame_resized, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
        detections = []
        category_counts: dict[str, int] = {}

        has_masks = results.masks is not None

        for idx, box in enumerate(results.boxes):
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id].lower()
            confidence = float(box.conf[0])

            if label in INDOOR_ONLY_LABELS and confidence < 0.70:
                continue
            if label in HIGH_CONFIDENCE_LABELS and confidence < HIGH_CONFIDENCE_THRESHOLD:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            category = CATEGORY_MAP.get(label, "other")
            category_counts[label] = category_counts.get(label, 0) + 1

            # Extract segmentation contour if available
            contour = None
            if has_masks and idx < len(results.masks.xy):
                pts = results.masks.xy[idx]  # ndarray shape (N,2) in pixel coords
                if pts is not None and len(pts) >= 3:
                    # Reduce to CONTOUR_POINTS evenly-spaced vertices
                    step = max(1, len(pts) // CONTOUR_POINTS)
                    sampled = pts[::step]
                    contour = sampled.flatten().tolist()  # [x0,y0,x1,y1,...]

            detections.append({
                "label": label,
                "category": category,
                "confidence": round(confidence, 3),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "contour": contour,
            })

        return {
            "detections": detections,
            "counts": category_counts,
            "total": len(detections),
            "frame_w": TARGET_W,
            "frame_h": TARGET_H,
        }
