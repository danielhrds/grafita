"""Halation: light that crosses the film, reflects off its back and exposes the emulsion again
around bright points, mostly in the red-sensitive layer (the deepest), less in the green, not in
the blue.

It acts on exposure, before any tone curve, so it shows where light is strong next to darkness
(a lamp against the night sky, a window edge) and disappears on flat areas. Each channel gets a
blurred copy of itself added, scaled by its strength, and the sum is divided by one plus the
strength, as in spektrafilm's model: a uniform area keeps its exact value and colour, and only
contrast edges change.

The blur is a sum of ``BOUNCES`` Gaussians, one per reflection, of widths ``halation_radius``
times sqrt(k) of the long side and weights falling by ``DECAY`` per reflection. The default
radius is spektrafilm's 65 um on a 35 mm frame. Film-look renders compared with the phone's own
render of the same shot agree: the warm excess next to lamps falls by half within 0.2-0.3 % of
the long side and is gone by 0.45 %.

``halation_amount`` is the red strength; green gets ``halation_tint`` times that (spektrafilm:
0.05 red, 0.015 green, so 0.3) and blue none. Large blurs run on a reduced copy of the frame;
the halo is smooth, so the loss of detail does not show.
"""

import numpy as np
from PIL import Image

from .glow import gaussian_blur
from .params import format_scale

BOUNCES = 3
DECAY = 0.5
_MIN_SIGMA = 2.0


def halation_kernel_sigmas(radius_px: float) -> list[tuple[float, float]]:
    """(weight, sigma in pixels) of each reflection; weights add to one."""
    w = np.array([DECAY**k for k in range(BOUNCES)])
    w /= w.sum()
    return [(float(w[k]), radius_px * float(np.sqrt(k + 1))) for k in range(BOUNCES)]


def _spread(rgb: np.ndarray, radius_px: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    f = max(1, int(radius_px // _MIN_SIGMA))
    if f == 1:
        src = np.ascontiguousarray(rgb, np.float32)
    else:
        planes = [
            Image.fromarray(np.ascontiguousarray(rgb[..., c], np.float32), "F") for c in range(3)
        ]
        src = np.stack([np.asarray(p.reduce(f)) for p in planes], axis=-1)
    field = sum(k * gaussian_blur(src, s / f) for k, s in halation_kernel_sigmas(radius_px))
    if f == 1:
        return field
    out = np.empty((h, w, 3), np.float32)
    box = (0.0, 0.0, w / f, h / f)  # reduce() keeps a partial last block
    for c in range(3):
        big = Image.fromarray(np.ascontiguousarray(field[..., c]), "F")
        out[..., c] = np.asarray(big.resize((w, h), Image.BILINEAR, box=box))
    return out


def apply_halation(ws: np.ndarray, params) -> np.ndarray:
    """`ws` is exposed scene-linear RGB (H, W, 3); red first."""
    amount = params.halation_amount
    if amount <= 0.0:
        return ws
    radius_px = params.halation_radius * format_scale(params) * max(ws.shape[:2])
    a = np.array([amount, amount * params.halation_tint, 0.0], np.float32)
    field = _spread(np.maximum(ws, 0.0), radius_px)
    return ((ws + a * field) / (1.0 + a)).astype(np.float32)
