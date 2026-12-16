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

Close to a strip the red channel nears clipping and green rises (0.1-0.2 against 0.02 on the
wall around it, in blocks the camera's own raw processing left), so the scene hue itself turns
orange there and the film shows a salmon band. ``light_hue_area`` takes the target hue instead,
by that share, from the light's colour over the area around the pixel: scene a and b weighted by
the light weight and blurred over ``AREA`` of the long side, on a reduced copy of the frame.

The film also takes most of the chroma out of light that bright: right under the strip it prints
pale yellow-white (Oklab C 0.05) next to blocks of crimson (C 0.16), where the phone keeps both
pink (C 0.16-0.26), and those blocks read as marks on the wall. ``light_floor`` keeps the output
saturation (C / L) at least that share of the scene's. Colours pushed outside the output gamut
are brought back along the line towards a grey of L 0.5 at constant hue, not by clipping
channels, which would turn a bright pink towards orange; lowering only chroma would leave it
nearly white, since a pink at L 0.85 has little room for chroma. On the strip the phone makes the
same trade (L 0.74, C 0.16).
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
from .highlights import _resize

SATURATION_LO, SATURATION_HI = 0.18, 0.40
LIGHTNESS_LO, LIGHTNESS_HI = 0.15, 0.25
SMOOTH = 0.004
AREA = 0.03
_AREA_SIDE = 512
_GAMUT_L = 0.5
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


def area_hue(src: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Hue of the light weighted mean of scene (a, b) over AREA of the long side."""
    h, wd = w.shape
    f = max(1, round(max(h, wd) / _AREA_SIDE))
    sh, sw = max(1, h // f), max(1, wd // f)
    planes = [w * src[..., 1], w * src[..., 2]]
    small = np.stack([_resize(x, sw, sh) for x in planes], axis=-1)
    small = gaussian_blur(small, AREA * max(sh, sw))
    a, b = (_resize(small[..., i], wd, h) for i in range(2))
    return np.arctan2(b, a)


def _fit_gamut(lab: np.ndarray, output_space: str, steps: int = 10) -> np.ndarray:
    """Move colours outside the output gamut towards grey L 0.5 until they fit; hue kept."""
    lin = oklab_to_linear(lab, output_space)
    out = (lin < -1e-4).any(-1) | (lin > 1.0 + 1e-4).any(-1)
    if not out.any():
        return lin
    sub = lab[out]
    lo, hi = np.zeros(len(sub), np.float32), np.ones(len(sub), np.float32)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        t = sub * mid[:, None]
        t[:, 0] += _GAMUT_L * (1.0 - mid)
        x = oklab_to_linear(t, output_space)
        ok = (x >= -1e-4).all(-1) & (x <= 1.0 + 1e-4).all(-1)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    sub = sub * lo[:, None]
    sub[:, 0] += _GAMUT_L * (1.0 - lo)
    lin[out] = oklab_to_linear(sub, output_space)
    return lin


def restore_light_colour(out: np.ndarray, ws: np.ndarray, params, lut, y_row) -> np.ndarray:
    """`out` is the table's display-encoded output, `ws` its scene-linear ACEScg input."""
    if (
        params.light_hue_keep <= 0.0
        and params.light_chroma == 1.0
        and params.light_lift <= 0.0
        and params.light_floor <= 0.0
    ):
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
    if params.light_hue_area > 0.0:
        toward = np.angle(np.exp(1j * (area_hue(src, w) - target)))
        target = target + np.float32(params.light_hue_area) * toward
    if params.light_red_hue != 0.0:
        off = np.abs(np.angle(np.exp(1j * (target - RED_HUE))))
        red = 1.0 - _smoothstep(RED_FULL, RED_ZERO, off)
        target = target + np.float32(np.radians(params.light_red_hue)) * red
    turn = np.angle(np.exp(1j * (target - h))).astype(np.float32)  # shortest way round
    h = h + np.float32(params.light_hue_keep) * w * turn
    c = c * (1.0 + w * np.float32(params.light_chroma - 1.0))
    if params.light_lift > 0.0:
        grey = grey_lightness(lut, ws @ np.asarray(y_row, np.float32), params.output_space)
        lab[..., 0] += np.float32(params.light_lift) * w * np.maximum(grey - lab[..., 0], 0.0)
    if params.light_floor > 0.0:
        sat = np.hypot(src[..., 1], src[..., 2]) / np.maximum(src[..., 0], 0.02)
        floor = np.float32(params.light_floor) * sat * np.clip(lab[..., 0], 0.0, 1.0)
        c = c + w * np.maximum(floor - c, 0.0)
    lab[..., 1], lab[..., 2] = c * np.cos(h), c * np.sin(h)
    lin = _fit_gamut(lab, params.output_space)
    return srgb_oetf(np.clip(lin, 0.0, 1.0)).astype(np.float32)
