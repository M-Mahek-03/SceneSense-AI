"""
OverlayRenderer — backend now returns the clean frame untouched.
All visual rendering is done client-side for a cinematic, animated overlay.
"""
import numpy as np


class OverlayRenderer:
    """Pass-through renderer — no drawing burned into the JPEG."""

    def render(self, frame: np.ndarray, analysis: dict) -> np.ndarray:
        return frame
