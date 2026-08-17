"""
Scene-level CLIP classifier.
Covers all target categories:
  - Religious architecture (mosque, temple, church, gurudwara, pagoda, shrine)
  - Building types (house, apartment, skyscraper, school, hospital, airport,
                    railway station, bridge, factory, construction site)
  - Natural features (mountains, hills, forest, river, lake, ocean, beach,
                      flowers, grass, sand, rocks, snow terrain)
  - Road conditions
  - Celestial / atmospheric (sun, moon, rainbow, fog, mist)
"""
import logging
import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)

# ── Religious architecture ────────────────────────────────────────────────────
RELIGIOUS_PROMPTS = [
    "a mosque with dome and minarets",
    "a Hindu temple with carved tower",
    "a Christian church with cross or steeple",
    "a Sikh Gurudwara with golden dome",
    "a Buddhist pagoda or stupa",
    "a religious shrine or altar with offerings",
    "no religious structure visible",
]

# ── Building / infrastructure types ──────────────────────────────────────────
BUILDING_TYPE_PROMPTS = [
    "residential houses or apartments in a neighbourhood",
    "tall skyscrapers and modern glass office towers",
    "a school or university campus building",
    "a hospital or medical centre building",
    "an airport terminal with aircraft",
    "a railway or train station platform",
    "a bridge over water or valley",
    "an industrial factory or warehouse complex",
    "a construction site with cranes and scaffolding",
    "a shopping mall or commercial retail area",
    "no building visible",
]

# ── Natural features ──────────────────────────────────────────────────────────
NATURAL_FEATURE_PROMPTS = [
    "mountains or rocky hills in background",
    "a river or flowing stream",
    "a lake or calm still water body",
    "a sea or ocean with waves",
    "a sandy beach or coastline",
    "dense trees and forest",
    "open grassland or meadow with grass",
    "colourful flowers in bloom",
    "desert sand dunes landscape",
    "snow covered ground or mountains",
    "rocks and boulders on the ground",
    "no prominent natural feature",
]

# ── Road conditions ───────────────────────────────────────────────────────────
ROAD_CONDITION_PROMPTS = [
    "dry clean road surface",
    "wet road surface after rain",
    "flooded road with standing water",
    "road under construction or damaged",
    "no road visible",
]

# ── Celestial & atmospheric phenomena ────────────────────────────────────────
CELESTIAL_PROMPTS = [
    "a bright sun visible in the sky",
    "a moon visible in the night sky",
    "a rainbow arc visible in the sky",
    "thick fog or mist in the scene",
    "heavy rain falling visibly",
    "snow falling from the sky",
    "clear sky with no special phenomenon",
]


class SceneClassifier:
    """Specialized CLIP classifier for scene-specific attributes."""

    def __init__(self, device: str = "auto"):
        self.device = self._resolve_device(device)
        self.model = None
        self.preprocess = None
        self._text_features: dict[str, torch.Tensor] = {}

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():   return "cuda"
            if torch.backends.mps.is_available(): return "mps"
            return "cpu"
        return device

    def load(self):
        try:
            import ssl, certifi
            ssl._create_default_https_context = lambda: ssl.create_default_context(
                cafile=certifi.where())
        except Exception:
            pass
        try:
            import clip
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            self.model.eval()
            self._encode_all()
            logger.info("SceneClassifier loaded")
        except ImportError:
            raise ImportError("openai-clip not installed.")

    def _encode_all(self):
        import clip
        groups = {
            "religious":    RELIGIOUS_PROMPTS,
            "building_type": BUILDING_TYPE_PROMPTS,
            "natural_feature": NATURAL_FEATURE_PROMPTS,
            "road_condition": ROAD_CONDITION_PROMPTS,
            "celestial":    CELESTIAL_PROMPTS,
        }
        for key, prompts in groups.items():
            tokens = clip.tokenize(prompts).to(self.device)
            with torch.no_grad():
                feats = self.model.encode_text(tokens)
                feats /= feats.norm(dim=-1, keepdim=True)
                self._text_features[key] = feats

    def _top_k(self, image_features: torch.Tensor, category: str,
                prompts: list[str], k: int = 2) -> list[dict]:
        text_feats = self._text_features[category]
        sims  = (100.0 * image_features @ text_feats.T).softmax(dim=-1)
        probs = sims[0].cpu().numpy()
        top   = np.argsort(probs)[::-1][:k]
        return [{"label": prompts[i], "confidence": round(float(probs[i]), 3)}
                for i in top]

    def analyze(self, frame: np.ndarray) -> dict:
        if self.model is None:
            self.load()

        pil_image   = Image.fromarray(frame[:, :, ::-1])
        image_input = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

        return {
            "religious_structures": self._top_k(image_features, "religious",    RELIGIOUS_PROMPTS),
            "building_type":        self._top_k(image_features, "building_type", BUILDING_TYPE_PROMPTS),
            "natural_features":     self._top_k(image_features, "natural_feature", NATURAL_FEATURE_PROMPTS),
            "road_condition":       self._top_k(image_features, "road_condition", ROAD_CONDITION_PROMPTS, k=1),
            "celestial":            self._top_k(image_features, "celestial",    CELESTIAL_PROMPTS, k=2),
        }
