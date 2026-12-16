"""Anamorphic streaks on exposed scene-linear light.

The luminance above ``streak_threshold_ev`` (EV over mid grey) is spread along each row by a
two-sided exponential a^|d| with unit sum, a = exp(-1 / L) and L = ``streak_length`` times the
long side in pixels, then added back ``streak_amount`` times. The colour has Oklab hue
``streak_hue`` (degrees) and is mixed from white by ``streak_color``, at the same luminance. A cylindrical lens element smears bright points
this way; here it is drawn from the image, so only lights inside the frame streak.
"""

import numpy as np

from ..color.spaces import OKLAB_M2, OUTPUT_SPACES, oklab_matrices

SCENE_GREY = 0.18
CHROMA = 0.21


def active(params) -> bool:
    return params.streak_amount > 0.0


def tint(hue: float, strength: float, y_row: np.ndarray) -> np.ndarray:
    """White mixed by `strength` towards Oklab hue `hue` at chroma CHROMA, luminance 1, ACEScg."""
    to_lms, _ = oklab_matrices("srgb")
    m = to_lms @ OUTPUT_SPACES["srgb"]
    h = np.radians(hue)
    q = np.linalg.inv(OKLAB_M2) @ np.array([1.0, CHROMA * np.cos(h), CHROMA * np.sin(h)])
    ws = np.maximum(np.linalg.inv(m) @ q**3, 0.0)
    ws = ws / (ws @ y_row)
    return (1.0 + strength * (ws - 1.0)).astype(np.float32)


def spread_rows(src: np.ndarray, a: float) -> np.ndarray:
    """Spreads each row of a 2-D array by a^|d| with unit sum."""
    a = np.float32(a)
    h, w = src.shape
    fwd = np.empty_like(src)
    acc = np.zeros(h, np.float32)
    for i in range(w):
        acc = src[:, i] + a * acc
        fwd[:, i] = acc
    out = np.empty_like(src)
    acc = np.zeros(h, np.float32)
    for i in range(w - 1, -1, -1):
        acc = src[:, i] + a * acc
        out[:, i] = fwd[:, i] + acc - src[:, i]
    return out * np.float32((1.0 - a) / (1.0 + a))


def streak_field(ws: np.ndarray, y_row: np.ndarray, params) -> np.ndarray:
    threshold = np.float32(SCENE_GREY * 2.0**params.streak_threshold_ev)
    y = np.maximum(ws, 0.0) @ y_row.astype(np.float32)
    excess = np.maximum(y - threshold, 0.0).astype(np.float32)
    length = max(params.streak_length * max(ws.shape[:2]), 1.0)
    return spread_rows(excess, np.exp(-1.0 / length))


def apply_streaks(ws: np.ndarray, y_row: np.ndarray, params, field=None) -> np.ndarray:
    if not active(params):
        return ws
    f = streak_field(ws, y_row, params) if field is None else field
    t = tint(params.streak_hue, params.streak_color, y_row) * np.float32(params.streak_amount)
    return (ws + f[..., None] * t).astype(np.float32)
