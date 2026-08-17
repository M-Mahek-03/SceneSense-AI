# Model registry — lazy-loaded on first use
from .yolo_model import YOLOModel
from .clip_model import CLIPModel
from .scene_classifier import SceneClassifier

__all__ = ["YOLOModel", "CLIPModel", "SceneClassifier"]
