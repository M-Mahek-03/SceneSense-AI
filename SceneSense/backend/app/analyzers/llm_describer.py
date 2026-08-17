"""
LLM-powered scene description using mlx_lm (Apple Silicon / MLX).

Inspired by SpatialLM's approach: structured scene data → LLM → natural language.
SpatialLM feeds point cloud features into Llama token embeddings.
We feed structured JSON scene data as a prompt to a local Qwen/Llama model.

Model: mlx-community/Qwen2.5-0.5B-Instruct-4bit  (~300MB, runs fast on MPS)
"""
import json
import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# Compact, fast model — similar scale to SpatialLM's Qwen-0.5B
_DEFAULT_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
_FALLBACK_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

_model = None
_tokenizer = None
_lock = threading.Lock()
_available = False


def _load():
    """Lazy-load the MLX model once."""
    global _model, _tokenizer, _available
    try:
        from mlx_lm import load
        logger.info(f"Loading LLM ({_DEFAULT_MODEL})...")
        _tokenizer, _model = load(_DEFAULT_MODEL)
        _available = True
        logger.info("LLM loaded successfully.")
    except Exception as e:
        logger.warning(f"LLM load failed ({e}). Using template descriptions.")
        _available = False


def ensure_loaded():
    global _model, _tokenizer
    with _lock:
        if _model is None:
            _load()


def generate_description(analysis: dict) -> Optional[str]:
    """
    Generate a natural language description using the local LLM.
    Returns None if LLM is not available (fallback to template generator).
    """
    ensure_loaded()
    if not _available:
        return None

    try:
        from mlx_lm import generate
        prompt = _build_prompt(analysis)

        # mlx_lm API varies by version — handle both old and new signatures
        try:
            response = generate(
                _model, _tokenizer,
                prompt=prompt,
                max_tokens=100,
                temp=0.3,
                verbose=False,
            )
        except TypeError:
            # older mlx_lm uses positional args
            response = generate(_model, _tokenizer, prompt, max_tokens=100)

        if isinstance(response, dict):
            response = response.get("text", "") or response.get("output", "")
        return _clean_response(str(response))
    except Exception as e:
        logger.warning(f"LLM generation failed: {e}")
        return None


def _build_prompt(analysis: dict) -> str:
    """
    Build a structured prompt from scene analysis data.
    Mimics how SpatialLM encodes scene structure as language input.
    """
    env     = analysis.get("environment", {})
    yolo    = analysis.get("yolo", {})
    spatial = analysis.get("spatial", {})
    scene   = analysis.get("scene", {})
    clip    = analysis.get("clip", {})

    scene_ctx = env.get("scene_context", "unknown")
    is_indoor = "indoor" in scene_ctx

    # Build compact scene facts (structured data, like SpatialLM's code template)
    facts = {}

    # Location
    if is_indoor:
        room = spatial.get("room_type", "unknown")
        facts["location"] = f"indoor {room}" if room != "unknown" else "indoor"
    else:
        facts["location"] = scene_ctx.replace("outdoor-", "outdoor ")

    # Time / light
    tod = (clip.get("time_of_day") or {}).get("label", "")
    if tod:
        facts["time"] = _strip_prefix(tod)

    # Weather (outdoor only)
    if not is_indoor:
        wx = (clip.get("weather") or {}).get("label", "")
        if wx:
            facts["weather"] = _strip_prefix(wx)
        sky = env.get("sky_color", "")
        if sky and sky not in ("unknown", "dark/night sky"):
            facts["sky"] = sky
        cloud = env.get("cloud_coverage_pct", 0)
        if cloud > 15:
            facts["clouds"] = f"{cloud:.0f}%"
        if env.get("sun_visible"):
            facts["sun"] = "visible"
        if env.get("moon_visible"):
            facts["moon"] = "visible"
        snow = env.get("snow_coverage_pct", 0)
        if snow > 10:
            facts["snow_on_ground"] = f"{snow:.0f}%"
        rain = env.get("rain_likelihood", "low")
        if rain != "low":
            facts["rain_risk"] = rain

    # People & objects
    counts = yolo.get("counts", {})
    people = counts.get("person", 0)
    if people > 0:
        facts["people"] = people

    vehicles = {k: v for k, v in counts.items()
                if k in ["car", "truck", "bus", "motorcycle", "bicycle", "train", "boat"] and v > 0}
    if vehicles:
        facts["vehicles"] = vehicles

    animals = {k: v for k, v in counts.items()
               if k in ["cat", "dog", "bird", "horse", "cow", "sheep", "elephant"] and v > 0}
    if animals:
        facts["animals"] = animals

    # Indoor furniture
    furniture = spatial.get("furniture", [])
    if furniture and is_indoor:
        facts["furniture"] = [f["label"] for f in furniture[:4]]

    # Natural features
    nat = scene.get("natural_features")
    if nat and nat.get("confidence", 0) > 0.55:
        facts["natural_feature"] = nat["label"]

    # Building
    bld = scene.get("building_type")
    if bld and bld.get("confidence", 0) > 0.55:
        facts["building"] = bld["label"]

    # Greenery / water
    if not is_indoor:
        green = env.get("greenery_pct", 0)
        if green > 15:
            facts["vegetation"] = f"{green:.0f}%"
        water = env.get("water_body_pct", 0)
        if water > 5:
            facts["water"] = f"{water:.0f}%"

    # Room dimensions
    w = spatial.get("estimated_width_m", 0)
    if is_indoor and w > 0:
        facts["room_size"] = f"{w:.1f}x{spatial.get('estimated_depth_m',0):.1f}m"

    facts_str = json.dumps(facts, indent=None, separators=(", ", ": "))

    system = (
        "You are a computer vision system describing what you observe in a scene. "
        "Write 1-2 natural sentences. Be specific and factual. "
        "Do NOT mention 'JSON', 'data', 'facts', or your own reasoning. "
        "Just describe what is visible as if you are looking at it."
    )

    user = f"Scene data: {facts_str}\n\nDescribe this scene in 1-2 natural sentences:"

    # Format as Qwen chat (same style as SpatialLM's Qwen variant)
    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return prompt


def _strip_prefix(label: str) -> str:
    for p in ["a photo taken ", "a photo of ", "a photo ", "taken "]:
        if label.lower().startswith(p):
            return label[len(p):].strip()
    return label.strip()


def _clean_response(text: str) -> str:
    # Strip any assistant token leftovers
    text = text.replace("<|im_end|>", "").replace("<|im_start|>", "").strip()
    # Remove leading newlines
    text = text.lstrip("\n").strip()
    # Truncate at 2 sentences max
    sentences = text.split(".")
    result = ". ".join(s.strip() for s in sentences[:3] if s.strip())
    if result and not result.endswith("."):
        result += "."
    return result
