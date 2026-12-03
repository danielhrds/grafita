"""Colour of saturated lights through a 3D look table.

A film table bends the hue of very saturated colours as they get brighter (a red LED strip
drifts to orange and its core to yellow, a blue one towards cyan) and takes away much of their
chroma: on LED-lit rooms the film table gives 33-62 % of the camera's chroma and turns blue 20-25
degrees. Ordinary surfaces never get that saturated: across the day photos the 99th percentile of
Oklab saturation (C / L) of the scene stays below 0.18, while LED-lit walls sit at 0.3-0.6. So
the correction is weighted by the scene's own saturation, from nothing at 0.18 to full at 0.40,
and the film keeps its character everywhere else. Near black C / L is no measure of colour (the
sensor floor reads as saturated green or magenta at scene L 0.09-0.12), so the weight also rises
with scene lightness, from nothing at L 0.15 to full at 0.25; lit LED walls sit at L 0.26-0.77.

Where it applies, ``light_hue_keep`` turns the output hue back towards the scene hue, and
``light_chroma`` scales the output chroma. The table also prints saturated light darker than a
grey of the same luminance; ``light_lift`` moves lightness up towards that grey, read from the
table's neutral axis.

The scene hue of a red LED or tail light is itself 2-10 degrees more orange (Oklab hue 18-22)
than the phone shows it (11-16, pinker); ``light_red_hue`` turns the target hue of reds by that
many degrees (negative towards magenta), fully within 5 degrees of Oklab hue 20 and fading out by
20. Red on a screen (hue 26-34) is shown red-orange by the phone, so the window is kept narrow
and only partly reaches it; blue, green and purple lights keep their scene hue.

The scene is read in Oklab of the output space without clipping negative channels (colours
outside the output gamut still have a hue there), and blurred a little (``SMOOTH`` of the long
side) before weight and target hue are taken from it: on a rough wall lit by a tail light the
per-pixel saturation crosses the threshold in specks, which would come out as blotches.
"""

import numpy as np

from ..color.spaces import (
    OKLAB_M2,
    OUTPUT_SPACES,
    linear_to_oklab,
    oklab_matrices,
    oklab_to_linear,
    srgb_eotf,
    srgb_oetf,
)
from .glow import gaussian_blur

SATURATION_LO, SATURATION_HI = 0.18, 0.40
LIGHTNESS_LO, LIGHTNESS_HI = 0.15, 0.25
SMOOTH = 0.004
RED_HUE, RED_FULL, RED_ZERO = np.radians(20.0), np.radians(5.0), np.radians(20.0)


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def scene_oklab(ws: np.ndarray, output_space: str) -> np.ndarray:
    """Oklab of scene-linear ACEScg in the output space's primaries, negatives kept."""
    to_lms, _ = oklab_matrices(output_space)
    m = (to_lms @ OUTPUT_SPACES[output_space]).astype(np.float32)
    return np.cbrt(ws @ m.T) @ OKLAB_M2.T.astype(np.float32)


def light_weight(scene_lab: np.ndarray) -> np.ndarray:
    sat = np.hypot(scene_lab[..., 1], scene_lab[..., 2]) / np.maximum(scene_lab[..., 0], 0.02)
    lit = _smoothstep(LIGHTNESS_LO, LIGHTNESS_HI, scene_lab[..., 0])
    return _smoothstep(SATURATION_LO, SATURATION_HI, sat) * lit


def grey_lightness(lut, y: np.ndarray, output_space: str) -> np.ndarray:
    """Oklab L the table gives a neutral of scene luminance `y`."""
    n = lut.size
    diag = lut.table[np.arange(n), np.arange(n), np.arange(n)]
    grey_l = linear_to_oklab(srgb_eotf(np.clip(diag, 0.0, 1.0)), output_space)[:, 0]
    x = np.log2(np.maximum(y, lut.grey * 2.0**lut.ev_min) / lut.grey)
    return np.interp(x, np.linspace(lut.ev_min, lut.ev_max, n), grey_l).astype(np.float32)


def restore_light_colour(out: np.ndarray, ws: np.ndarray, params, lut, y_row) -> np.ndarray:
    """`out` is the table's display-encoded output, `ws` its scene-linear ACEScg input."""
    if params.light_hue_keep <= 0.0 and params.light_chroma == 1.0 and params.light_lift <= 0.0:
        return out
    src = scene_oklab(ws, params.output_space)
    sigma = SMOOTH * max(ws.shape[:2])
    if sigma >= 0.5:
        src = gaussian_blur(np.ascontiguousarray(src, np.float32), sigma)
    w = light_weight(src)
    if not w.any():
        return out
    lab = linear_to_oklab(srgb_eotf(out).astype(np.float32), params.output_space)
    c = np.hypot(lab[..., 1], lab[..., 2])
    h = np.arctan2(lab[..., 2], lab[..., 1])
    target = np.arctan2(src[..., 2], src[..., 1])
    if params.light_red_hue != 0.0:
        off = np.abs(np.angle(np.exp(1j * (target - RED_HUE))))
        red = 1.0 - _smoothstep(RED_FULL, RED_ZERO, off)
        target = target + np.float32(np.radians(params.light_red_hue)) * red
    turn = np.angle(np.exp(1j * (target - h))).astype(np.float32)  # shortest way round
    h = h + np.float32(params.light_hue_keep) * w * turn
    c = c * (1.0 + w * np.float32(params.light_chroma - 1.0))
    lab[..., 1], lab[..., 2] = c * np.cos(h), c * np.sin(h)
    if params.light_lift > 0.0:
        grey = grey_lightness(lut, ws @ np.asarray(y_row, np.float32), params.output_space)
        lab[..., 0] += np.float32(params.light_lift) * w * np.maximum(grey - lab[..., 0], 0.0)
    lin = oklab_to_linear(lab, params.output_space)
    return srgb_oetf(np.clip(lin, 0.0, 1.0)).astype(np.float32)
