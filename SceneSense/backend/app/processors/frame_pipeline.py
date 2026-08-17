"""
Main frame processing pipeline.
Orchestrates YOLO → CLIP → SceneClassifier → EnvironmentAnalyzer → Description.
Supports temporal smoothing for stable, persistent detections.
"""
import time
import logging
import threading
from collections import deque
from typing import Optional
import numpy as np

from ..models.yolo_model import YOLOModel
from ..models.clip_model import CLIPModel
from ..models.scene_classifier import SceneClassifier
from ..analyzers.environment_analyzer import EnvironmentAnalyzer
from ..analyzers.description_generator import DescriptionGenerator
from ..analyzers.spatial_analyzer import SpatialAnalyzer
from ..analyzers.llm_describer import generate_description as llm_describe

logger = logging.getLogger(__name__)

CLIP_EVERY_N_FRAMES  = 8     # ViT-L/14 is heavy; cache more aggressively
DESCRIPTION_INTERVAL_SEC = 4.0

# Detection persistence — keep a detection alive for this many frames
# after it was last seen. TTL=2 means a box survives at most 1 missed frame
# before disappearing — tight enough to not show ghosts, loose enough to
# prevent single-frame flicker on a moving subject.
DETECTION_TTL_FRAMES = 1
# IOU threshold to consider two boxes the same object
IOU_MATCH_THRESHOLD = 0.45
# Minimum box area as fraction of frame — filters tiny ghost detections
MIN_BOX_AREA_FRAC = 0.003   # 0.3% of 640×480 = ~920 px²


def _iou(a: list, b: list) -> float:
    """Intersection-over-union for two [x1,y1,x2,y2] boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return inter / (area_a + area_b - inter)


class FramePipeline:
    """
    Thread-safe frame analysis pipeline.
    Models are loaded once and reused per pipeline instance.
    """

    def __init__(self, device: str = "auto", yolo_model_path: Optional[str] = None):
        self.device = device
        self.yolo             = YOLOModel(model_path=yolo_model_path, device=device)
        self.clip             = CLIPModel(device=device)
        self.scene_classifier = SceneClassifier(device=device)
        self.env_analyzer     = EnvironmentAnalyzer()
        self.desc_generator   = DescriptionGenerator()
        self.spatial_analyzer = SpatialAnalyzer()

        self._frame_count          = 0
        self._last_clip_result:  Optional[dict] = None
        self._last_scene_result: Optional[dict] = None
        self._last_description:  str   = "Analyzing scene..."
        self._last_description_time: float = 0.0
        self._lock = threading.Lock()

        # Smoothing buffers
        self._count_buffer: deque = deque(maxlen=5)

        # Persistent detection tracker: list of {det, ttl}
        self._tracked: list[dict] = []

    def load_models(self):
        logger.info("Loading YOLO...")
        self.yolo.load()
        logger.info("Loading CLIP...")
        self.clip.load()
        logger.info("Loading SceneClassifier...")
        self.scene_classifier.load()
        logger.info("All models loaded.")

    def process(self, frame: np.ndarray, force_clip: bool = False) -> dict:
        """
        Analyze a single BGR frame.

        Args:
            frame: BGR image as numpy array
            force_clip: if True, always run CLIP regardless of frame cache.
                        Set to True for single image/video requests.
                        Leave False for webcam streaming (uses cache every N frames).
        """
        t_start = time.perf_counter()

        with self._lock:
            self._frame_count += 1
            fc = self._frame_count

        # ── YOLO ────────────────────────────────────────────────────
        yolo_result = self.yolo.detect(frame)
        self._count_buffer.append(yolo_result["counts"])

        # Filter tiny ghost boxes before tracking
        yolo_result["detections"] = [
            d for d in yolo_result["detections"]
            if ((d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
               / (640 * 480) >= MIN_BOX_AREA_FRAC
        ]

        # Persist detections across frames so boxes don't flicker
        stable_detections = self._update_tracked(yolo_result["detections"])
        yolo_result["detections"] = stable_detections

        # Recount from stable set
        stable_counts: dict[str, int] = {}
        for d in stable_detections:
            stable_counts[d["label"]] = stable_counts.get(d["label"], 0) + 1
        yolo_result["counts"] = stable_counts
        yolo_result["total"]  = len(stable_detections)

        # ── CLIP (forced for single images; cached every N frames for streaming)
        run_clip = force_clip or (self._last_clip_result is None) or (fc % CLIP_EVERY_N_FRAMES == 0)
        if run_clip:
            clip_result  = self.clip.analyze(frame)
            scene_result = self.scene_classifier.analyze(frame)
            with self._lock:
                self._last_clip_result  = clip_result
                self._last_scene_result = scene_result
        else:
            clip_result  = self._last_clip_result
            scene_result = self._last_scene_result

        # ── Environment ──────────────────────────────────────────────
        # Pass raw CLIP pixel hints + scene label + indoor probe to env analyzer
        clip_hints = clip_result.get("_hints", {})
        clip_hints["clip_scene_label"] = (clip_result.get("scene_type") or {}).get("label", "")
        clip_hints["clip_is_indoor"]   = clip_result.get("_is_indoor_clip", None)
        clip_hints["clip_indoor_conf"] = clip_result.get("_indoor_conf", 0.0)
        env_stats = self.env_analyzer.analyze(frame, yolo_result, clip_hints)

        # ── Spatial analysis ─────────────────────────────────────────────────
        spatial_stats = self.spatial_analyzer.analyze(
            frame, yolo_result, env_stats.scene_context
        )

        # ── Filter CLIP: only expose a label if it beats the confidence bar ──
        CLIP_MIN = 0.30
        def _clip_entry(raw) -> dict | None:
            if raw is None:
                return None
            if raw.get("confidence", 0) >= CLIP_MIN:
                return raw
            return None

        clip_filtered = {
            "scene_type":  _clip_entry(clip_result.get("scene_type")),
            "weather":     _clip_entry(clip_result.get("weather")),   # already None if indoor
            "time_of_day": _clip_entry(clip_result.get("time_of_day")),
            "lighting":    _clip_entry(clip_result.get("lighting")),
        }

        # ── Filter scene classifier: only include if the positive label wins ─
        SCENE_MIN = 0.50
        NO_LABELS = {"no religious structure visible", "no building visible",
                     "no prominent natural feature", "no road visible",
                     "clear sky with no special phenomenon"}

        def _scene_top(items: list[dict]) -> dict | None:
            if not items:
                return None
            top = items[0]
            if top["label"] in NO_LABELS:
                return None
            if top["confidence"] < SCENE_MIN:
                return None
            return top

        scene_filtered = {
            "religious_structures": _scene_top(scene_result.get("religious_structures", [])),
            "building_type":        _scene_top(scene_result.get("building_type", [])),
            "natural_features":     _scene_top(scene_result.get("natural_features", [])),
            "road_condition":       _scene_top(scene_result.get("road_condition", [])),
            "celestial":            _scene_top(scene_result.get("celestial", [])),
        }

        analysis = {
            "yolo": yolo_result,
            "clip": clip_filtered,
            "scene": scene_filtered,
            "environment": {
                # Core
                "scene_context":         env_stats.scene_context,
                "brightness":            round(env_stats.brightness, 1),
                "visibility":            env_stats.visibility,
                "dominant_colors":       env_stats.dominant_colors,
                # Sky / atmosphere
                "sky_color":             env_stats.sky_color,
                "sky_pct":               env_stats.sky_pct,
                "cloud_coverage_pct":    env_stats.cloud_coverage_pct,
                "rain_likelihood":       env_stats.rain_likelihood,
                "fog_density":           env_stats.fog_density,
                "snow_coverage_pct":     env_stats.snow_coverage_pct,
                # Celestial
                "sun_visible":           env_stats.sun_visible,
                "moon_visible":          env_stats.moon_visible,
                # Ground cover
                "greenery_pct":          env_stats.greenery_pct,
                "water_body_pct":        env_stats.water_body_pct,
                "sand_rock_pct":         env_stats.sand_rock_pct,
                # Built / density
                "urban_density":         env_stats.urban_density,
                "crowd_density":         env_stats.crowd_density,
                "traffic_density":       env_stats.traffic_density,
                "road_condition":        env_stats.road_condition,
                "construction_detected": env_stats.construction_detected,
                "cleanliness_score":     env_stats.cleanliness_score,
            },
            "spatial": {
                "room_type":             spatial_stats.room_type,
                "room_type_confidence":  spatial_stats.room_type_confidence,
                "estimated_width_m":     spatial_stats.estimated_width_m,
                "estimated_depth_m":     spatial_stats.estimated_depth_m,
                "estimated_height_m":    spatial_stats.estimated_height_m,
                "floor_pct":             spatial_stats.floor_pct,
                "wall_pct":              spatial_stats.wall_pct,
                "ceiling_pct":           spatial_stats.ceiling_pct,
                "horizon_y":             spatial_stats.horizon_y,
                "perspective_lines":     spatial_stats.perspective_lines,
                "furniture":             spatial_stats.furniture,
                "spatial_summary":       spatial_stats.spatial_summary,
                "dominant_surface":      spatial_stats.dominant_surface,
            },
        }

        # ── Description: LLM first, fallback to template ─────────────────────
        now = time.time()
        if force_clip or (now - self._last_description_time > DESCRIPTION_INTERVAL_SEC):
            # Try LLM first (like SpatialLM uses Llama/Qwen for structured→text)
            description = llm_describe(analysis)
            if not description:
                # Fallback to template generator
                description = self.desc_generator.generate(analysis)
            with self._lock:
                self._last_description      = description
                self._last_description_time = now
        else:
            description = self._last_description

        analysis["description"]    = description
        analysis["processing_ms"]  = round((time.perf_counter() - t_start) * 1000, 1)
        analysis["frame_number"]   = fc
        return analysis

    # ------------------------------------------------------------------
    # Detection persistence tracker
    # ------------------------------------------------------------------

    def _update_tracked(self, new_dets: list[dict]) -> list[dict]:
        """
        Merge new detections with the current tracked set.
        - Each tracked item has a TTL that resets when matched.
        - Unmatched tracked items count down; they're removed at TTL=0.
        - This prevents boxes from disappearing when YOLO misses a frame.
        """
        matched_new = set()

        # Try to match each tracked box to a new detection
        for tracked in self._tracked:
            best_iou   = 0.0
            best_idx   = -1
            t_box      = tracked["det"]["bbox"]
            t_label    = tracked["det"]["label"]

            for i, nd in enumerate(new_dets):
                if i in matched_new:
                    continue
                if nd["label"] != t_label:
                    continue
                score = _iou(t_box, nd["bbox"])
                if score > best_iou:
                    best_iou = score
                    best_idx = i

            if best_iou >= IOU_MATCH_THRESHOLD and best_idx >= 0:
                # Update box position and confidence with the new detection
                tracked["det"] = new_dets[best_idx]
                tracked["ttl"] = DETECTION_TTL_FRAMES
                matched_new.add(best_idx)
            else:
                tracked["ttl"] -= 1

        # Add unmatched new detections as fresh tracked entries
        for i, nd in enumerate(new_dets):
            if i not in matched_new:
                self._tracked.append({"det": nd, "ttl": DETECTION_TTL_FRAMES})

        # Remove expired tracks
        self._tracked = [t for t in self._tracked if t["ttl"] > 0]

        return [t["det"] for t in self._tracked]
