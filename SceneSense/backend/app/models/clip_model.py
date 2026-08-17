"""
CLIP-based scene and environment classifier.
Uses ViT-L/14 (falls back to ViT-B/32) for real-world accuracy.

All prompts use "a photo of ..." framing which CLIP was trained on —
this dramatically improves zero-shot accuracy on real images.
Pixel heuristics validate CLIP output to prevent hallucination.
"""
import logging
from typing import Optional
import cv2
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# ── Prompts: "a photo of ..." framing → much better CLIP accuracy ─────────────

SCENE_TYPE_PROMPTS = [
    # Indoor
    "a photo taken inside a room, bedroom, or home interior",
    "a photo taken inside an office, workplace, or building interior",
    # Outdoor urban / built
    "a photo of a city street with buildings, roads and cars",
    "a photo of a residential neighbourhood with houses and gardens",
    "a photo of tall skyscrapers and a modern city skyline",
    "a photo of an industrial area with factories or warehouses",
    "a photo of a highway or motorway with vehicles",
    "a photo of a bridge over water or a valley",
    "a photo of an airport or railway station",
    # Outdoor natural
    "a photo of mountains and rocky peaks in nature",
    "a photo of a dense forest with many trees",
    "a photo of rural farmland or countryside fields",
    "a photo of a sandy beach or ocean coastline",
    "a photo of a river, lake or calm water body",
    "a photo of a dry desert landscape with sand dunes",
    "a photo of open grassland or a green meadow",
    "a photo of a park or garden with flowers and trees",
    "a photo of snow covered landscape or mountains",
]

# NOTE: Weather prompts are only surfaced when scene is outdoor.
# Indoor frames skip this category entirely.
WEATHER_PROMPTS = [
    "a photo taken on a bright clear sunny day with blue sky",
    "a photo taken on a day with some clouds in the sky",
    "a photo taken on a heavily overcast grey cloudy day",
    "a photo taken in heavy rain with wet ground",
    "a photo taken in thick fog or mist reducing visibility",
    "a photo taken in snow with white ground",
    "a photo taken at night with artificial outdoor lighting",
    "a photo taken at sunset or sunrise with orange or pink sky",
    "a photo taken in hazy or dusty outdoor conditions",
]

TIME_OF_DAY_PROMPTS = [
    "a photo taken during the day with bright natural sunlight",
    "a photo taken during golden hour just before sunset",
    "a photo taken just after sunrise in early morning light",
    "a photo taken at night in complete darkness with lights",
    "a photo taken at dusk when sky turns dark blue",
    "a photo taken on a grey overcast day",
]

LIGHTING_PROMPTS = [
    "a photo with harsh bright direct sunlight and shadows",
    "a photo with soft even natural daylight",
    "a photo in low light or dim conditions",
    "a photo lit by artificial indoor lights",
    "a photo lit by street lights or neon signs at night",
    "a photo with strong backlighting from the sky",
]

# Dedicated two-way indoor/outdoor probe — much stronger signal than the
# multi-class scene_type softmax for determining context.
INDOOR_OUTDOOR_PROMPTS = [
    "a photo taken indoors inside a building, room, or enclosed space",
    "a photo taken outdoors outside under the open sky",
]


class CLIPModel:
    """Zero-shot scene classifier using CLIP ViT-L/14 (falls back to ViT-B/32)."""

    # Try large model first — much better real-world accuracy
    MODEL_PREFERENCE = ["ViT-L/14", "ViT-B/32"]

    def __init__(self, model_name: str = "auto", device: str = "auto"):
        self.model_name = model_name  # "auto" picks best available
        self.device = self._resolve_device(device)
        self.model = None
        self.preprocess = None
        self._loaded_model_name: Optional[str] = None
        self._text_features: dict[str, torch.Tensor] = {}

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():   return "cuda"
            if torch.backends.mps.is_available(): return "mps"
            return "cpu"
        return device

    def load(self):
        self._patch_ssl()
        try:
            import clip as openai_clip
        except ImportError:
            raise ImportError("openai-clip not installed. Run: pip install git+https://github.com/openai/CLIP.git")

        # Try ViT-L/14 first, fall back to ViT-B/32
        names = self.MODEL_PREFERENCE if self.model_name == "auto" else [self.model_name]
        for name in names:
            try:
                self.model, self.preprocess = openai_clip.load(name, device=self.device)
                self._loaded_model_name = name
                self.model.eval()
                logger.info(f"CLIP ({name}) loaded on {self.device}")
                break
            except Exception as e:
                logger.warning(f"CLIP {name} failed: {e}, trying next...")

        if self.model is None:
            raise RuntimeError("Could not load any CLIP model.")

        self._encode_text_prompts()

    def _patch_ssl(self):
        try:
            import ssl, certifi
            ssl._create_default_https_context = lambda: ssl.create_default_context(
                cafile=certifi.where()
            )
        except Exception:
            pass

    def _encode_text_prompts(self):
        import clip as openai_clip
        groups = [
            ("scene_type",      SCENE_TYPE_PROMPTS),
            ("weather",         WEATHER_PROMPTS),
            ("time_of_day",     TIME_OF_DAY_PROMPTS),
            ("lighting",        LIGHTING_PROMPTS),
            ("indoor_outdoor",  INDOOR_OUTDOOR_PROMPTS),
        ]
        for name, prompts in groups:
            tokens = openai_clip.tokenize(prompts).to(self.device)
            with torch.no_grad():
                feats = self.model.encode_text(tokens)
                feats /= feats.norm(dim=-1, keepdim=True)
                self._text_features[name] = feats

    # ── Internal classify ────────────────────────────────────────────────────

    def _classify(self, image_features: torch.Tensor, category: str) -> tuple[str, float]:
        prompts = {
            "scene_type":      SCENE_TYPE_PROMPTS,
            "weather":         WEATHER_PROMPTS,
            "time_of_day":     TIME_OF_DAY_PROMPTS,
            "lighting":        LIGHTING_PROMPTS,
            "indoor_outdoor":  INDOOR_OUTDOOR_PROMPTS,
        }[category]
        sims = (100.0 * image_features @ self._text_features[category].T).softmax(dim=-1)
        probs = sims[0].cpu().numpy()
        best = int(np.argmax(probs))
        return prompts[best], float(probs[best])

    def _is_indoor_clip(self, image_features: torch.Tensor) -> tuple[bool, float]:
        """Two-way indoor/outdoor probe — more reliable than multi-class softmax."""
        label, conf = self._classify(image_features, "indoor_outdoor")
        is_indoor = "indoors" in label
        return is_indoor, conf

    # ── Pixel-based heuristics to validate / override CLIP ──────────────────

    @staticmethod
    def _pixel_hints(frame: np.ndarray) -> dict:
        """Return fast pixel-derived hints to sanity-check CLIP predictions."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        # Sky region = top 30%
        sky_hsv = hsv[:int(h * 0.3), :]
        sat = sky_hsv[:, :, 1]
        val = sky_hsv[:, :, 2]

        # Blue sky: hue 90-130, high saturation
        blue_sky_pct = float(np.mean((sky_hsv[:,:,0] > 90) & (sky_hsv[:,:,0] < 130) & (sat > 50) & (val > 100)))
        # White/grey sky: low saturation, moderate-high value
        grey_sky_pct = float(np.mean((sat < 40) & (val > 100)))
        # Dark/night: overall low brightness
        mean_brightness = float(gray.mean())
        # Green: vegetation detection
        green_mask = (hsv[:,:,0] >= 35) & (hsv[:,:,0] <= 85) & (hsv[:,:,1] >= 50)
        green_pct = float(np.mean(green_mask))
        # Contrast (blurry/foggy if low)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        return {
            "blue_sky_pct":   round(blue_sky_pct, 3),
            "grey_sky_pct":   round(grey_sky_pct, 3),
            "green_pct":      round(green_pct, 3),
            "mean_brightness": round(mean_brightness, 1),
            "lap_var":        round(lap_var, 1),
            "has_sky":        blue_sky_pct > 0.15 or grey_sky_pct > 0.2,
        }

    def _override_with_pixels(self, clip_result: dict, hints: dict) -> dict:
        """
        Only override CLIP when pixel evidence is overwhelming and unambiguous.
        Do NOT override with guesses — silent errors are worse than showing nothing.
        """
        result = dict(clip_result)

        mean_br      = hints.get("mean_brightness", 128)
        blue_sky_pct = hints.get("blue_sky_pct", 0.0)
        lap_var      = hints.get("lap_var", 200.0)

        # Night: only override if the frame is genuinely very dark
        # Threshold is strict — 45 mean brightness leaves no room for lit indoor rooms
        if mean_br < 45:
            result["time_of_day"] = {
                "label": "a photo taken at night in complete darkness with lights",
                "confidence": 0.92,
                "corrected": True,
            }

        # Fog: only override if extremely low contrast AND bright (outdoor fog signature)
        # lap_var < 25 is very blurry; requires also bright to exclude dark rooms
        if lap_var < 25 and mean_br > 170:
            result["weather"] = {
                "label": "a photo taken in thick fog or mist reducing visibility",
                "confidence": 0.85,
                "corrected": True,
            }

        # DO NOT override weather with "sunny" based on blue_sky_pct —
        # indoor walls, lights, and reflections all trigger false positives.
        # DO NOT override scene_type — CLIP is more reliable than HSV for that.

        return result

    # ── Public API ───────────────────────────────────────────────────────────

    def analyze(self, frame: np.ndarray) -> dict:
        """Classify scene context from a BGR frame."""
        if self.model is None:
            self.load()

        # Higher resolution crop helps CLIP on small/webcam frames
        h, w = frame.shape[:2]
        if max(h, w) < 448:
            scale = 448 / max(h, w)
            frame_up = cv2.resize(frame, (int(w * scale), int(h * scale)))
        else:
            frame_up = frame

        pil_image = Image.fromarray(frame_up[:, :, ::-1])
        image_input = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

        # ── Step 1: two-way indoor/outdoor probe first ───────────────────────
        hints = self._pixel_hints(frame)
        clip_indoor, clip_indoor_conf = self._is_indoor_clip(image_features)

        # Combine CLIP and pixel signals for indoor decision.
        # CLIP wins if confident (>0.60). Pixels can push it to indoor if
        # no sky is visible and the room is evenly lit.
        pixel_indoor = (
            not hints["has_sky"]
            and hints["mean_brightness"] > 50
            and hints["mean_brightness"] < 230
        )
        is_indoor = (clip_indoor and clip_indoor_conf > 0.55) or \
                    (clip_indoor and pixel_indoor) or \
                    (pixel_indoor and not hints["has_sky"] and hints["blue_sky_pct"] < 0.05)

        # ── Step 2: classify remaining categories ────────────────────────────
        scene_type, scene_conf = self._classify(image_features, "scene_type")
        time_of_day, tod_conf  = self._classify(image_features, "time_of_day")
        lighting,   l_conf     = self._classify(image_features, "lighting")

        # Weather is meaningless indoors — suppress it entirely
        if is_indoor:
            weather    = None
            w_conf     = 0.0
        else:
            weather, w_conf = self._classify(image_features, "weather")

        clip_result = {
            "scene_type":  {"label": scene_type,   "confidence": round(scene_conf, 3)},
            "weather":     {"label": weather,       "confidence": round(w_conf,     3)} if weather else None,
            "time_of_day": {"label": time_of_day,   "confidence": round(tod_conf,   3)},
            "lighting":    {"label": lighting,      "confidence": round(l_conf,     3)},
            # Expose the indoor verdict downstream so env_analyzer can use it
            "_is_indoor_clip": is_indoor,
            "_indoor_conf":    round(clip_indoor_conf, 3),
        }

        # Validate with pixel heuristics (only for outdoor overrides)
        if not is_indoor:
            clip_result = self._override_with_pixels(clip_result, hints)
        clip_result["_hints"] = hints   # pass hints downstream for env analyzer

        return clip_result
