"""
SpatialAnalyzer — single-frame 2D spatial reasoning inspired by SpatialLM.

SpatialLM works on full 3D point clouds from SLAM.
We approximate its outputs from a single RGB frame using:
  - Perspective geometry (vanishing lines, horizon estimation)
  - Object bounding box sizes / positions (relative depth cues)
  - YOLO detections mapped to SpatialLM furniture categories
  - Floor/wall/ceiling region segmentation via pixel statistics
  - Room type classification from furniture co-occurrence

Outputs:
  room_type        — bedroom / living room / office / kitchen / bathroom / unknown
  room_dimensions  — estimated W × D × H in metres (rough, monocular)
  layout_zones     — {floor_pct, wall_pct, ceiling_pct} of frame
  furniture        — list of {label, position, relative_size, zone}
  spatial_summary  — human-readable structured description
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── SpatialLM furniture categories → YOLO80 mapping ─────────────────────────
# Maps SpatialLM's 59 furniture categories to YOLO COCO labels where possible
SPATIALLM_TO_YOLO: dict[str, list[str]] = {
    "bed":             ["bed"],
    "sofa":            ["couch"],
    "chair":           ["chair"],
    "dining table":    ["dining table"],
    "desk":            ["laptop", "keyboard", "mouse"],   # proxy: desk has these
    "tv":              ["tv"],
    "refrigerator":    ["refrigerator"],
    "sink":            ["sink"],
    "toilet":          ["toilet"],
    "microwave":       ["microwave"],
    "oven":            ["oven"],
    "laptop":          ["laptop"],
    "keyboard":        ["keyboard"],
    "mouse":           ["mouse"],
    "book":            ["book"],
    "bottle":          ["bottle"],
    "cup":             ["cup"],
    "vase":            ["vase"],
    "potted plant":    ["potted plant"],
    "clock":           ["clock"],
    "backpack":        ["backpack"],
    "suitcase":        ["suitcase"],
    "cell phone":      ["cell phone"],
    "remote":          ["remote"],
    "scissors":        ["scissors"],
    "teddy bear":      ["teddy bear"],
}

# Reverse map: yolo label → SpatialLM category
YOLO_TO_SPATIALLM: dict[str, str] = {}
for sp, yolo_list in SPATIALLM_TO_YOLO.items():
    for y in yolo_list:
        YOLO_TO_SPATIALLM[y] = sp

# ── Room type inference rules ─────────────────────────────────────────────────
# Each room type has (required_any, boosting) furniture sets + weight
ROOM_RULES: list[dict] = [
    {
        "type": "bedroom",
        "required": {"bed"},
        "boosters": {"nightstand", "wardrobe", "pillow", "curtain"},
        "weight": 10,
    },
    {
        "type": "living room",
        "required": set(),
        "boosters": {"couch", "tv", "coffee table", "remote", "vase", "clock"},
        "weight": 3,
    },
    {
        "type": "office / study",
        "required": set(),
        "boosters": {"laptop", "keyboard", "mouse", "book", "chair", "desk"},
        "weight": 3,
    },
    {
        "type": "kitchen",
        "required": set(),
        "boosters": {"refrigerator", "microwave", "oven", "sink",
                     "bottle", "cup", "bowl", "knife", "fork"},
        "weight": 4,
    },
    {
        "type": "bathroom",
        "required": {"toilet"},
        "boosters": {"sink", "toothbrush"},
        "weight": 10,
    },
    {
        "type": "dining room",
        "required": {"dining table"},
        "boosters": {"chair", "cup", "bottle", "fork", "knife"},
        "weight": 5,
    },
]

# Typical real-world object sizes (metres) for monocular depth estimation
# (height, width) at standard distance ~2m
OBJECT_REAL_HEIGHT_M: dict[str, float] = {
    "person":       1.70,
    "bed":          0.55,   # mattress height
    "couch":        0.85,
    "chair":        0.90,
    "dining table": 0.75,
    "tv":           0.60,
    "refrigerator": 1.70,
    "door":         2.10,
    "laptop":       0.30,
    "bottle":       0.25,
    "cup":          0.12,
    "book":         0.25,
    "clock":        0.30,
    "vase":         0.35,
    "potted plant": 0.40,
    "sink":         0.20,
    "toilet":       0.40,
    "microwave":    0.30,
    "keyboard":     0.04,
    "mouse":        0.04,
    "cell phone":   0.15,
}

# Focal length estimate for typical webcam (pixels, for 640px wide image)
FOCAL_LENGTH_PX = 600.0
FRAME_W = 640
FRAME_H = 480


@dataclass
class SpatialStats:
    room_type: str = "unknown"
    room_type_confidence: float = 0.0
    estimated_width_m: float = 0.0
    estimated_depth_m: float = 0.0
    estimated_height_m: float = 0.0
    floor_pct: float = 0.0
    wall_pct: float = 0.0
    ceiling_pct: float = 0.0
    horizon_y: float = 0.5          # normalized 0-1, from top
    furniture: list = field(default_factory=list)
    spatial_summary: str = ""
    dominant_surface: str = "unknown"   # floor / wall / mixed
    perspective_lines: int = 0          # number of strong vanishing lines found


class SpatialAnalyzer:

    def analyze(self, frame: np.ndarray, detections: dict,
                scene_context: str = "unknown") -> SpatialStats:
        stats = SpatialStats()

        is_indoor = "indoor" in scene_context
        counts = detections.get("counts", {})
        det_list = detections.get("detections", [])

        # ── Layout zones (floor / wall / ceiling split) ──────────────────────
        stats.floor_pct, stats.wall_pct, stats.ceiling_pct = \
            self._layout_zones(frame)

        # ── Horizon line estimate ─────────────────────────────────────────────
        stats.horizon_y = self._estimate_horizon(frame)

        # ── Perspective lines (vanishing point cues) ──────────────────────────
        stats.perspective_lines = self._count_vanishing_lines(frame)

        # ── Furniture list with spatial position ─────────────────────────────
        stats.furniture = self._extract_furniture(det_list)

        # ── Room type ────────────────────────────────────────────────────────
        if is_indoor:
            stats.room_type, stats.room_type_confidence = \
                self._infer_room_type(counts, stats.furniture)

        # ── Estimated room dimensions ─────────────────────────────────────────
        if is_indoor:
            w, d, h = self._estimate_dimensions(det_list, frame, stats.horizon_y)
            stats.estimated_width_m  = w
            stats.estimated_depth_m  = d
            stats.estimated_height_m = h

        # ── Dominant surface color ───────────────────────────────────────────
        stats.dominant_surface = self._dominant_surface(frame, stats.floor_pct,
                                                         stats.ceiling_pct)

        # ── Spatial summary ───────────────────────────────────────────────────
        stats.spatial_summary = self._build_summary(stats, is_indoor)

        return stats

    # ── Layout zones ─────────────────────────────────────────────────────────

    def _layout_zones(self, frame: np.ndarray) -> tuple[float, float, float]:
        """
        Estimate floor/wall/ceiling proportions from color + edge density.
        Floor: bottom third — typically warm/dark, high texture
        Ceiling: top quarter — bright, low texture, uniform
        Wall: middle — medium brightness, vertical edges
        """
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        top_band    = gray[:int(h * 0.25), :]
        mid_band    = gray[int(h * 0.25):int(h * 0.70), :]
        bottom_band = gray[int(h * 0.70):, :]

        # Ceiling: bright + uniform (low std)
        ceil_br  = float(np.mean(top_band))
        ceil_std = float(np.std(top_band))
        ceil_score = min(ceil_br / 255, 1.0) * max(0, 1 - ceil_std / 80)

        # Floor: higher edge density (texture) + darker
        floor_lap = float(cv2.Laplacian(bottom_band, cv2.CV_64F).var())
        floor_score = min(floor_lap / 800, 1.0)

        # Wall: between — vertical edges
        edges = cv2.Canny(mid_band.astype(np.uint8), 50, 150)
        wall_score = float(np.mean(edges > 0))

        total = ceil_score + wall_score + floor_score + 1e-6
        return (
            round(floor_score / total * 100, 1),
            round(wall_score  / total * 100, 1),
            round(ceil_score  / total * 100, 1),
        )

    # ── Horizon estimation ────────────────────────────────────────────────────

    def _estimate_horizon(self, frame: np.ndarray) -> float:
        """
        Estimate the horizon / eye-level as a fraction from top (0=top, 1=bottom).
        Uses Hough lines to find dominant horizontal vanishing.
        Falls back to 0.45 (slightly above centre — typical seated indoor eye level).
        """
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                                minLineLength=60, maxLineGap=20)
        if lines is None:
            return 0.45

        h = frame.shape[0]
        # Collect y-midpoints of nearly-horizontal lines (angle < 15°)
        ys = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1 + 1e-6)))
            if angle < 15:
                ys.append((y1 + y2) / 2)

        if not ys:
            return 0.45
        return round(float(np.median(ys)) / h, 3)

    # ── Perspective / vanishing lines ────────────────────────────────────────

    def _count_vanishing_lines(self, frame: np.ndarray) -> int:
        """Count strong perspective lines — indicates structured indoor space."""
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                                minLineLength=80, maxLineGap=15)
        return len(lines) if lines is not None else 0

    # ── Furniture spatial extraction ──────────────────────────────────────────

    def _extract_furniture(self, det_list: list[dict]) -> list[dict]:
        """
        Map YOLO detections to SpatialLM-style furniture entries with:
        - canonical name
        - horizontal position (left / center / right)
        - vertical zone (floor-level / mid / high)
        - relative size (small / medium / large)
        """
        furniture = []
        for det in det_list:
            label = det["label"]
            sp_label = YOLO_TO_SPATIALLM.get(label, label)
            x1, y1, x2, y2 = det["bbox"]
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            box_w = x2 - x1
            box_h = y2 - y1
            area_pct = round(box_w * box_h / (FRAME_W * FRAME_H) * 100, 1)

            h_pos = "left" if cx < FRAME_W * 0.35 else \
                    "right" if cx > FRAME_W * 0.65 else "center"
            v_zone = "floor-level" if cy > FRAME_H * 0.65 else \
                     "high"        if cy < FRAME_H * 0.35 else "mid-height"
            size = "large" if area_pct > 15 else \
                   "small" if area_pct < 3  else "medium"

            furniture.append({
                "label":        sp_label,
                "original":     label,
                "position":     h_pos,
                "zone":         v_zone,
                "size":         size,
                "area_pct":     area_pct,
                "confidence":   det["confidence"],
            })

        # Sort largest first — most prominent items first
        furniture.sort(key=lambda x: x["area_pct"], reverse=True)
        return furniture

    # ── Room type inference ───────────────────────────────────────────────────

    def _infer_room_type(self, counts: dict,
                          furniture: list[dict]) -> tuple[str, float]:
        detected = {f["original"] for f in furniture}
        detected |= set(counts.keys())

        scores: dict[str, float] = {}
        for rule in ROOM_RULES:
            # Required labels — if any required set, all must be present
            if rule["required"] and not rule["required"].intersection(detected):
                continue
            score = len(rule["boosters"].intersection(detected)) * rule["weight"]
            if rule["required"].intersection(detected):
                score += rule["weight"] * 2   # bonus for matching required
            if score > 0:
                scores[rule["type"]] = score

        if not scores:
            return "unknown", 0.0

        total = sum(scores.values())
        best  = max(scores, key=lambda k: scores[k])
        conf  = round(scores[best] / total, 2) if total > 0 else 0.0
        return best, conf

    # ── Monocular room dimension estimate ────────────────────────────────────

    def _estimate_dimensions(self, det_list: list[dict], frame: np.ndarray,
                              horizon_y: float) -> tuple[float, float, float]:
        """
        Rough metric room size estimate using:
        - Known object heights + apparent pixel height → depth via pinhole model
        - Horizon line → camera height → ceiling height estimate
        - Frame width at estimated depth → room width
        Returns (width_m, depth_m, height_m) — all rounded to 0.1m.
        """
        depths = []
        for det in det_list:
            label = det["label"]
            if label not in OBJECT_REAL_HEIGHT_M:
                continue
            real_h = OBJECT_REAL_HEIGHT_M[label]
            x1, y1, x2, y2 = det["bbox"]
            pix_h = max(y2 - y1, 1)
            # Z = f * H_real / H_pixels
            z = FOCAL_LENGTH_PX * real_h / pix_h
            depths.append(z)

        depth_m = round(float(np.median(depths)), 1) if depths else 3.5

        # Camera height from horizon (eye level when standing ≈ 1.6m)
        # horizon_y fraction from top → camera is at horizon_y * room_height
        # Assume typical room height 2.4–3.0m
        cam_height = 1.2   # seated webcam ~1.2m
        room_h = round(cam_height / max(horizon_y, 0.1), 1)
        room_h = max(2.0, min(room_h, 4.0))   # clamp to sensible range

        # Room width: FOV estimate at depth
        fov_rad = 2 * np.arctan(FRAME_W / (2 * FOCAL_LENGTH_PX))
        room_w  = round(2 * depth_m * np.tan(fov_rad / 2), 1)
        room_w  = max(2.0, min(room_w, 12.0))

        depth_m = max(2.0, min(depth_m, 12.0))

        return room_w, depth_m, room_h

    # ── Dominant surface ──────────────────────────────────────────────────────

    def _dominant_surface(self, frame: np.ndarray,
                           floor_pct: float, ceiling_pct: float) -> str:
        if floor_pct > 40:   return "floor-dominant"
        if ceiling_pct > 35: return "ceiling-dominant"
        return "wall-dominant"

    # ── Spatial summary ────────────────────────────────────────────────────────

    def _build_summary(self, s: SpatialStats, is_indoor: bool) -> str:
        if not is_indoor:
            lines = []
            if s.perspective_lines > 20:
                lines.append(f"Strong perspective geometry detected "
                             f"({s.perspective_lines} vanishing lines).")
            if s.horizon_y > 0:
                horizon_pos = "low" if s.horizon_y > 0.6 else \
                              "high" if s.horizon_y < 0.35 else "mid"
                lines.append(f"Horizon at {horizon_pos} position "
                             f"({s.horizon_y * 100:.0f}% from top).")
            return " ".join(lines) if lines else ""

        parts = []

        # Room type
        if s.room_type != "unknown":
            conf_str = f" ({s.room_type_confidence * 100:.0f}% confidence)" \
                       if s.room_type_confidence > 0 else ""
            parts.append(f"Estimated room type: {s.room_type}{conf_str}.")

        # Dimensions
        if s.estimated_width_m > 0:
            parts.append(
                f"Approximate room dimensions: "
                f"{s.estimated_width_m:.1f}m wide × "
                f"{s.estimated_depth_m:.1f}m deep × "
                f"{s.estimated_height_m:.1f}m high."
            )

        # Furniture layout
        if s.furniture:
            # Only top 4 most prominent items
            items = s.furniture[:4]
            furniture_str = ", ".join(
                f"{f['label']} ({f['position']})" for f in items
            )
            parts.append(f"Detected furniture: {furniture_str}.")

        # Spatial structure
        if s.perspective_lines > 15:
            parts.append(
                f"Clear room structure with {s.perspective_lines} "
                f"geometric lines detected."
            )

        return " ".join(parts)
