"""
EnvironmentAnalyzer — comprehensive pixel-based environmental measurements.

Covers the full target list:
  Nature      — sky, clouds, sun/moon, rain, fog, snow, water bodies, greenery, sand/rocks
  Built       — urban density, road conditions, construction, cleanliness
  Atmosphere  — visibility, brightness, rain likelihood, fog density, snow coverage
  Density     — crowd, traffic, urban

Indoor scenes skip all outdoor-only metrics.
"""
import cv2
import numpy as np
from dataclasses import dataclass, field


@dataclass
class EnvironmentStats:
    # ── Core context ────────────────────────────────
    scene_context: str = "unknown"
    brightness: float = 0.0
    visibility: str = "good"
    dominant_colors: list = field(default_factory=list)

    # ── Sky / atmosphere (outdoor only) ─────────────
    sky_color: str = "unknown"
    sky_pct: float = 0.0
    cloud_coverage_pct: float = 0.0
    rain_likelihood: str = "low"
    fog_density: str = "none"          # none / light / moderate / dense
    snow_coverage_pct: float = 0.0

    # ── Celestial (outdoor only) ─────────────────────
    sun_visible: bool = False
    moon_visible: bool = False

    # ── Ground cover (outdoor only) ──────────────────
    greenery_pct: float = 0.0
    water_body_pct: float = 0.0        # river/lake/ocean pixel %
    sand_rock_pct: float = 0.0        # sand/bare earth/rock %

    # ── Built environment ────────────────────────────
    urban_density: str = "low"
    crowd_density: str = "none"
    traffic_density: str = "none"
    road_condition: str = "unknown"    # dry / wet / flooded / unknown
    construction_detected: bool = False
    cleanliness_score: float = 1.0    # 0 (dirty) → 1 (clean), pixel estimate


class EnvironmentAnalyzer:

    def analyze(self, frame: np.ndarray, detections: dict,
                clip_hints: dict | None = None) -> EnvironmentStats:
        stats = EnvironmentStats()
        hints = clip_hints or {}

        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ── Step 1: scene context (everything else depends on it) ────────────
        stats.scene_context = self._scene_context(frame, hsv, gray, hints)
        is_indoor = stats.scene_context == "indoor"

        # ── Always valid ─────────────────────────────────────────────────────
        stats.brightness     = round(float(np.mean(gray)), 1)
        stats.visibility     = self._visibility(gray)
        stats.dominant_colors = self._dominant_colors(frame)

        # ── Outdoor-only metrics ──────────────────────────────────────────────
        if not is_indoor:
            h = frame.shape[0]
            sky_h    = int(h * 0.35)
            sky_bgr  = frame[:sky_h, :]
            sky_hsv  = hsv[:sky_h, :]

            stats.sky_color          = self._sky_color(sky_bgr, sky_hsv)
            stats.cloud_coverage_pct = self._cloud_coverage(sky_hsv, stats.sky_color)
            stats.sky_pct            = round(
                self._sky_pixel_pct(sky_hsv) * (sky_h / h) * 100, 1)

            stats.greenery_pct    = self._greenery(hsv)
            stats.water_body_pct  = self._water_body(frame, hsv)
            stats.sand_rock_pct   = self._sand_rock(hsv)
            stats.snow_coverage_pct = self._snow_coverage(frame, hsv)
            stats.fog_density     = self._fog_density(gray, stats.visibility,
                                                       stats.cloud_coverage_pct)

            stats.rain_likelihood = self._rain_likelihood(
                stats.cloud_coverage_pct, stats.sky_color,
                stats.visibility, gray, stats.fog_density
            )

            stats.sun_visible  = self._sun_visible(sky_bgr, sky_hsv)
            stats.moon_visible = self._moon_visible(sky_bgr, gray,
                                                     stats.sky_color)

            stats.road_condition = self._road_condition_pixels(frame, hsv, gray)
            stats.cleanliness_score = self._cleanliness(frame, hsv)
        # Indoor: all outdoor metrics remain at defaults (0, "none", False, "unknown")

        # ── Density from detections (always valid) ────────────────────────────
        counts = detections.get("counts", {})
        person_count  = counts.get("person", 0)
        vehicle_count = sum(counts.get(v, 0) for v in
                            ["car", "truck", "bus", "motorcycle", "bicycle"])

        stats.crowd_density  = self._density_label(person_count,  [0, 2, 7, 20])
        stats.traffic_density = self._density_label(vehicle_count, [0, 2, 7, 15])
        stats.urban_density  = self._urban_density(counts)
        stats.construction_detected = self._construction(counts)

        return stats

    # ── Scene context ─────────────────────────────────────────────────────────

    def _scene_context(self, frame: np.ndarray, hsv: np.ndarray,
                        gray: np.ndarray, hints: dict) -> str:
        h, w   = frame.shape[:2]
        mean_br = float(np.mean(gray))
        std_br  = float(np.std(gray))

        blue_sky_pct = hints.get("blue_sky_pct", 0.0)
        grey_sky_pct = hints.get("grey_sky_pct", 0.0)
        clip_is_indoor   = hints.get("clip_is_indoor", None)
        clip_indoor_conf = hints.get("clip_indoor_conf", 0.0)

        # ── CLIP indoor probe — highest priority signal ───────────────────────
        # Trust CLIP at ANY confidence if pixel sky is also absent
        if clip_is_indoor is True and clip_indoor_conf > 0.50:
            return "indoor"

        # ── Very strong sky pixel signal → outdoor ────────────────────────────
        # Only override CLIP if there is unambiguous sky (blue pixels, not white walls)
        if blue_sky_pct > 0.15:
            green_pct  = self._greenery(hsv)
            clip_scene = hints.get("clip_scene_label", "").lower()
            nature_kw  = ("mountain", "forest", "beach", "desert", "countryside",
                          "park", "river", "lake", "nature", "landscape", "rural",
                          "ocean", "field", "hill", "snow", "grass")
            if any(k in clip_scene for k in nature_kw) or green_pct > 20:
                return "outdoor-natural"
            return "outdoor-urban"

        # Grey/white sky only counts if CLIP also says outdoor
        if grey_sky_pct > 0.25 and clip_is_indoor is False:
            return "outdoor-urban"

        # ── Very dark + high variance → outdoor night ─────────────────────────
        if mean_br < 50 and std_br > 40 and not (clip_is_indoor and clip_indoor_conf > 0.45):
            return "outdoor-night"

        # ── Pixel fallback for indoor (no CLIP signal) ────────────────────────
        # No real blue sky + even moderate brightness + low-medium variance
        sky_hsv   = hsv[:int(h * 0.35), :]
        sky_blue  = float(np.mean((sky_hsv[:,:,0] > 88) & (sky_hsv[:,:,0] < 135) &
                                  (sky_hsv[:,:,1] > 50) & (sky_hsv[:,:,2] > 100)))
        has_real_sky = sky_blue > 0.10   # strict — only definite blue sky counts

        if not has_real_sky:
            # Even brightness, no sky → almost certainly indoor
            if 35 < mean_br < 235 and std_br < 75:
                return "indoor"
            if mean_br < 35:
                return "indoor" if std_br < 35 else "outdoor-night"

        # Medium CLIP indoor hint + no sky
        if clip_is_indoor is True and not has_real_sky:
            return "indoor"

        green_pct = self._greenery(hsv)
        if green_pct > 15:
            return "outdoor-natural"
        return "outdoor-urban"

    # ── Sky color ─────────────────────────────────────────────────────────────

    def _sky_color(self, sky_bgr: np.ndarray, sky_hsv: np.ndarray) -> str:
        if sky_bgr.size == 0:
            return "unknown"
        b, g, r = cv2.mean(sky_bgr)[:3]
        h_mean  = float(np.mean(sky_hsv[:, :, 0]))
        s_mean  = float(np.mean(sky_hsv[:, :, 1]))
        v_mean  = float(np.mean(sky_hsv[:, :, 2]))

        if v_mean < 50:
            return "dark/night sky"
        if r > 200 and g > 130 and b < 100:
            return "orange-red (sunset/sunrise)"
        if r > 170 and g > 100 and b < 80:
            return "warm orange"
        if 90 <= h_mean <= 130 and s_mean > 50 and v_mean > 100:
            return "clear blue"
        if 100 <= h_mean <= 120 and s_mean > 20:
            return "light blue"
        if s_mean < 30 and v_mean > 150:
            return "white overcast"
        if s_mean < 40 and 80 < v_mean <= 150:
            return "gray overcast"
        return "mixed"

    def _sky_pixel_pct(self, sky_hsv: np.ndarray) -> float:
        h, s, v    = sky_hsv[:,:,0], sky_hsv[:,:,1], sky_hsv[:,:,2]
        blue_sky   = (h >= 88) & (h <= 135) & (s > 40) & (v > 80)
        white_sky  = (s < 40) & (v > 120)
        orange_sky = (h < 20) & (s > 60) & (v > 120)
        return float(np.mean(blue_sky | white_sky | orange_sky))

    # ── Cloud coverage ────────────────────────────────────────────────────────

    def _cloud_coverage(self, sky_hsv: np.ndarray, sky_color: str) -> float:
        if sky_color in ("unknown", "dark/night sky"):
            return 0.0
        s, v       = sky_hsv[:,:,1], sky_hsv[:,:,2]
        cloud_mask = (s < 35) & (v > 140)
        sky_mask   = v > 80
        sky_px     = int(np.sum(sky_mask))
        if sky_px == 0:
            return 0.0
        return round(min(int(np.sum(cloud_mask)) / sky_px * 100.0, 100.0), 1)

    # ── Sun / Moon detection ──────────────────────────────────────────────────

    def _sun_visible(self, sky_bgr: np.ndarray, sky_hsv: np.ndarray) -> bool:
        """Detect a bright disc (sun) in the sky region."""
        if sky_bgr.size == 0:
            return False
        # Sun: very bright, nearly white-yellow, small disc
        # Look for pixels with V > 240 (near-saturating)
        v = sky_hsv[:, :, 2]
        s = sky_hsv[:, :, 1]
        bright_mask = (v > 240) & (s < 80)   # very bright + low saturation = sun disc
        bright_pct  = float(np.mean(bright_mask))
        # 0.1% to 8% of sky area = plausible sun disc size
        return 0.001 < bright_pct < 0.08

    def _moon_visible(self, sky_bgr: np.ndarray, gray: np.ndarray,
                       sky_color: str) -> bool:
        """Detect moon: circular bright spot in dark sky."""
        if "night" not in sky_color and "dark" not in sky_color:
            return False
        if sky_bgr.size == 0:
            return False
        # Threshold sky region for bright spots against dark background
        sky_gray  = gray[:sky_bgr.shape[0], :]
        mean_dark = float(np.mean(sky_gray))
        if mean_dark > 80:   # not dark enough to be night sky
            return False
        _, thresh = cv2.threshold(sky_gray, 180, 255, cv2.THRESH_BINARY)
        # Find circular blobs
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 50:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri == 0:
                continue
            circularity = 4 * np.pi * area / (peri * peri)
            if circularity > 0.6 and 50 < area < 8000:   # moon-sized blob
                return True
        return False

    # ── Fog density ───────────────────────────────────────────────────────────

    def _fog_density(self, gray: np.ndarray, visibility: str,
                      cloud_pct: float) -> str:
        """Estimate fog/mist density from image statistics."""
        mean_br  = float(np.mean(gray))
        contrast = float(np.std(gray))
        lap_var  = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Dense fog: very low contrast, high brightness, very blurry
        if lap_var < 30 and mean_br > 155 and contrast < 22:
            return "dense"
        # Moderate fog / mist
        if lap_var < 80 and mean_br > 130 and contrast < 35:
            return "moderate"
        # Light mist: slightly soft image, whitish
        if lap_var < 150 and mean_br > 140 and contrast < 45:
            return "light"
        return "none"

    # ── Snow coverage ─────────────────────────────────────────────────────────

    def _snow_coverage(self, frame: np.ndarray, hsv: np.ndarray) -> float:
        """Estimate percentage of frame covered by snow (white, low-sat ground)."""
        h_img = frame.shape[0]
        # Only look at lower 65% (ground, not sky)
        ground_hsv = hsv[int(h_img * 0.35):, :]
        s = ground_hsv[:, :, 1]
        v = ground_hsv[:, :, 2]
        # Snow: very low saturation + very high value
        snow_mask = (s < 25) & (v > 195)
        return round(float(np.mean(snow_mask)) * 100.0, 1)

    # ── Greenery ──────────────────────────────────────────────────────────────

    def _greenery(self, hsv: np.ndarray) -> float:
        h, s, v    = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
        green_mask = (h >= 35) & (h <= 85) & (s >= 40) & (v >= 30)
        return round(float(np.mean(green_mask)) * 100.0, 1)

    # ── Water body detection ──────────────────────────────────────────────────

    def _water_body(self, frame: np.ndarray, hsv: np.ndarray) -> float:
        """
        Detect rivers, lakes, ocean using HSV + reflection heuristics.
        Water: blue-teal hues, moderate-high value, low-medium saturation.
        """
        h_img = frame.shape[0]
        # Skip sky region — focus on lower 65% (ground)
        ground_hsv = hsv[int(h_img * 0.25):, :]
        h, s, v    = ground_hsv[:,:,0], ground_hsv[:,:,1], ground_hsv[:,:,2]

        # Deep water: blue-teal, moderate brightness
        deep_water  = (h >= 88) & (h <= 130) & (s >= 30) & (v >= 40) & (v <= 200)
        # Shallow/bright water (reflections): high value, low saturation, slight blue tint
        bright_water = (h >= 85) & (h <= 140) & (s < 50) & (v > 160)

        water_mask = deep_water | bright_water
        pct = float(np.mean(water_mask)) * 100.0
        # Only report if meaningful — small patches are likely noise
        return round(pct, 1) if pct > 2.0 else 0.0

    # ── Sand / rock / bare earth ──────────────────────────────────────────────

    def _sand_rock(self, hsv: np.ndarray) -> float:
        """Detect sand, bare earth, rock — earthy tones, low saturation."""
        h, s, v   = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
        # Sandy: warm hue (10-30), medium-low saturation, medium-high value
        sand_mask  = (h >= 8) & (h <= 30) & (s >= 15) & (s <= 100) & (v >= 80) & (v <= 220)
        # Rocky/earthy: low saturation grey-brown
        rock_mask  = (s < 40) & (v >= 40) & (v <= 170)
        combined   = sand_mask | rock_mask
        # Remove sky (top 30%)
        h_img = hsv.shape[0]
        combined[:int(h_img * 0.30), :] = False
        return round(float(np.mean(combined)) * 100.0, 1)

    # ── Visibility ────────────────────────────────────────────────────────────

    def _visibility(self, gray: np.ndarray) -> str:
        lap_var  = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        contrast = float(np.std(gray))
        mean_br  = float(np.mean(gray))

        if lap_var < 30 and mean_br > 155 and contrast < 22:
            return "poor (dense fog)"
        if lap_var < 50 and mean_br > 140 and contrast < 30:
            return "poor (fog/haze)"
        if lap_var < 80 or contrast < 20:
            return "moderate"
        if lap_var > 500 and contrast > 55:
            return "excellent"
        return "good"

    # ── Rain likelihood ───────────────────────────────────────────────────────

    def _rain_likelihood(self, cloud_pct: float, sky_color: str,
                          visibility: str, gray: np.ndarray,
                          fog_density: str = "none") -> str:
        score = 0
        if cloud_pct > 85:   score += 3
        elif cloud_pct > 65: score += 2
        elif cloud_pct > 40: score += 1
        if "gray" in sky_color or "dark" in sky_color: score += 2
        if "overcast" in sky_color: score += 1
        if "fog" in visibility or "haze" in visibility: score += 1
        if fog_density in ("moderate", "dense"): score += 1
        if float(np.mean(gray)) < 90: score += 1
        if score >= 5: return "high"
        if score >= 3: return "medium"
        return "low"

    # ── Road condition (pixel-based) ──────────────────────────────────────────

    def _road_condition_pixels(self, frame: np.ndarray, hsv: np.ndarray,
                                gray: np.ndarray) -> str:
        """
        Estimate road surface condition from the lower-centre frame region.
        Wet roads: reflective, darker, higher contrast streaks.
        Flooded: large water-colored region on road plane.
        """
        h, w = frame.shape[:2]
        # Road zone: bottom-centre strip
        road_y1, road_y2 = int(h * 0.55), h
        road_x1, road_x2 = int(w * 0.15), int(w * 0.85)
        road_gray  = gray[road_y1:road_y2, road_x1:road_x2]
        road_hsv   = hsv[road_y1:road_y2, road_x1:road_x2]

        if road_gray.size == 0:
            return "unknown"

        mean_br  = float(np.mean(road_gray))
        contrast = float(np.std(road_gray))
        lap_var  = float(cv2.Laplacian(road_gray, cv2.CV_64F).var())

        # Flooded: blue-teal pixels in road zone
        rh, rs, rv = road_hsv[:,:,0], road_hsv[:,:,1], road_hsv[:,:,2]
        flood_pct  = float(np.mean((rh >= 85) & (rh <= 135) & (rs >= 25) & (rv >= 50)))
        if flood_pct > 0.15:
            return "flooded"

        # Wet road: high reflectivity (bright streaks) + low overall brightness
        # Wet asphalt reflects light as bright horizontal streaks
        if contrast > 40 and lap_var > 200 and mean_br < 100:
            return "wet"

        return "dry"

    # ── Environmental cleanliness ─────────────────────────────────────────────

    def _cleanliness(self, frame: np.ndarray, hsv: np.ndarray) -> float:
        """
        Pixel-based cleanliness estimate using:
        - Colour uniformity (dirty areas have heterogeneous earthy stains)
        - Ground region darkness/brownish tones (litter, mud, stains)
        - High colour variance in ground zone = more clutter/dirt

        Returns 0.0 (very dirty) to 1.0 (very clean).
        """
        h_img = frame.shape[0]
        # Ground strip: lower-middle region
        ground = frame[int(h_img * 0.60):, :]
        if ground.size == 0:
            return 1.0

        ground_hsv = hsv[int(h_img * 0.60):, :]
        s_vals = ground_hsv[:, :, 1].astype(float)
        v_vals = ground_hsv[:, :, 2].astype(float)

        # Litter / dirt signature: varied low-medium saturation, brownish
        # Mud/rubbish: S 20-80, V 30-120, earthy warm hues
        litter_mask = (ground_hsv[:,:,0] >= 5) & (ground_hsv[:,:,0] <= 35) & \
                      (s_vals >= 20) & (s_vals <= 90) & \
                      (v_vals >= 30) & (v_vals <= 130)
        litter_pct = float(np.mean(litter_mask))

        # Colour variance in ground (high variance = cluttered/dirty)
        gray_ground = cv2.cvtColor(ground, cv2.COLOR_BGR2GRAY)
        variance    = float(np.std(gray_ground)) / 128.0   # normalize to 0-1ish

        # Score: start clean, penalise for litter and variance
        score = 1.0 - (litter_pct * 2.5) - (variance * 0.3)
        return round(max(0.0, min(1.0, score)), 2)

    # ── Dominant colors ───────────────────────────────────────────────────────

    def _dominant_colors(self, frame: np.ndarray, n: int = 5) -> list[str]:
        small    = cv2.resize(frame, (80, 60))
        data     = small.reshape(-1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        try:
            _, _, centers = cv2.kmeans(data, n, None, criteria, 5,
                                       cv2.KMEANS_RANDOM_CENTERS)
            return [self._bgr_name(int(b), int(g), int(r)) for b, g, r in centers]
        except Exception:
            return []

    def _bgr_name(self, b: int, g: int, r: int) -> str:
        mx = max(r, g, b);  mn = min(r, g, b)
        if mx < 45:              return "black"
        if mn > 200:             return "white"
        if r > g + 50 and r > b + 50: return "red"
        if g > r + 40 and g > b + 25: return "green"
        if b > r + 45 and b > g + 25: return "blue"
        if r > 170 and g > 120 and b < 70:  return "orange"
        if r > 170 and g > 160 and b < 60:  return "yellow"
        if r > 130 and b > 130 and g < r - 40: return "purple"
        if mx - mn < 35:         return "gray"
        return "mixed"

    # ── Density helpers ───────────────────────────────────────────────────────

    def _density_label(self, count: int, thresholds: list[int]) -> str:
        labels = ["none", "sparse", "moderate", "dense"]
        for i, t in enumerate(thresholds[1:], 1):
            if count < t:
                return labels[i - 1]
        return labels[-1]

    def _urban_density(self, counts: dict) -> str:
        urban = {"car", "truck", "bus", "motorcycle", "bicycle",
                 "traffic light", "stop sign", "person"}
        total = sum(v for k, v in counts.items() if k in urban)
        if total >= 12: return "high"
        if total >= 4:  return "medium"
        return "low"

    def _construction(self, counts: dict) -> bool:
        markers = {"crane", "excavator", "forklift", "hard hat",
                   "bulldozer", "construction vehicle"}
        return any(k in markers for k in counts)
