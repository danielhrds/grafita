"""Film-like grain, added to the display-encoded image.

The grain is a field of filtered noise: a fine and a coarser layer (twice the size), mixed and
brought back to unit standard deviation. Its size is given in pixels of a 4000 px long side and
scaled with the frame, so a 12, 24 or 50 MP render of the same photo gets the same grain. The
noise is drawn at the grain's own resolution and scaled up, so larger grain costs less.

Its strength follows the tone of each pixel, as grain on a print does: full in the midtones,
``grain_shadows`` of it at black and ``grain_highlights`` of it at white. By default the grain
is the same in the three channels (luminance only); ``grain_colour`` adds independent noise per
channel. The seed comes from the image itself: every photo gets its own pattern, and the same
photo always gets the same one.
"""

import hashlib

import numpy as np
from PIL import Image

from .params import format_scale

REFERENCE_SIDE = 4000.0
_COARSE_SHARE = 0.3
_LEVELS = 1024


def _seed(img: np.ndarray) -> int:
    step = max(1, img.shape[0] // 64)
    sample = np.ascontiguousarray(img[::step, ::step]).tobytes()
    return int.from_bytes(hashlib.blake2b(sample, digest_size=8).digest(), "little")


def _layer(rng: np.random.Generator, h: int, w: int, scale: float) -> np.ndarray:
    """Unit-variance noise of the given grain size (pixels), at (h, w)."""
    if scale <= 1.0:
        return rng.standard_normal((h, w), dtype=np.float32)
    sh, sw = max(2, round(h / scale)), max(2, round(w / scale))
    small = rng.standard_normal((sh, sw), dtype=np.float32)
    big = np.asarray(Image.fromarray(small, "F").resize((w, h), Image.BICUBIC))
    step = max(1, int(np.sqrt(big.size / 250_000)))
    return big / np.float32(max(float(big[::step, ::step].std()), 1e-6))


def grain_field(rng: np.random.Generator, h: int, w: int, scale: float) -> np.ndarray:
    fine = _layer(rng, h, w, scale)
    coarse = _layer(rng, h, w, 2.0 * scale)
    a, b = np.sqrt(1.0 - _COARSE_SHARE), np.sqrt(_COARSE_SHARE)
    return (np.float32(a) * fine + np.float32(b) * coarse).astype(np.float32)


def grain_response(level: np.ndarray, shadows: float, highlights: float) -> np.ndarray:
    """Grain strength (0..1) for a display-encoded level: 1 at 0.5, `shadows` at 0, `highlights`
    at 1, smooth in between."""
    t = np.clip(level, 0.0, 1.0)
    lo = np.clip(2.0 * t, 0.0, 1.0)
    hi = np.clip(2.0 * t - 1.0, 0.0, 1.0)
    lo = lo * lo * (3.0 - 2.0 * lo)
    hi = hi * hi * (3.0 - 2.0 * hi)
    return np.where(t < 0.5, shadows + (1.0 - shadows) * lo, 1.0 + (highlights - 1.0) * hi)


def add_grain(img: np.ndarray, params) -> np.ndarray:
    """`img` is display-encoded RGB in [0, 1] (H, W, 3)."""
    amount = params.grain_amount * format_scale(params)
    if amount <= 0.0:
        return img
    h, w = img.shape[:2]
    scale = params.grain_size * format_scale(params) * max(h, w) / REFERENCE_SIDE
    rng = np.random.default_rng(_seed(img))
    level = img @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    # strength per level from a table: the smooth response is costly per pixel on 24 MP
    table = np.float32(amount) * grain_response(
        np.linspace(0.0, 1.0, _LEVELS), params.grain_shadows, params.grain_highlights
    ).astype(np.float32)
    idx = np.clip(level, 0.0, 1.0, out=level)
    idx *= _LEVELS - 1
    k = table[idx.astype(np.int32)]
    n = grain_field(rng, h, w, scale)
    n *= k
    out = img + n[..., None]
    if params.grain_colour > 0.0:
        c = np.float32(params.grain_colour)
        for ch in range(3):
            out[..., ch] += c * k * grain_field(rng, h, w, scale)
    return np.clip(out, 0.0, 1.0, out=out)
