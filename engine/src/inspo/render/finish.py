"""Finishing adjustments on the display-encoded image, after the display transform and before
grain. All work in Oklab of the output space and are off at their defaults.

- ``finish_mid_darken``: lowers lightness by this much at its peak (L 0.59), less towards
  black and white: L' = L - d * B(L), B(L) = L^2.6 (1 - L)^1.8 scaled to peak at 1. The
  shape is fitted to the tone transfer (quantile matched) between 18 pairs of the same scene
  rendered by a phone and by a film-look app: L 0.3 falls about 0.07, L 0.6 about 0.16, L 0.9
  about 0.04. Chroma (a, b) is kept, so darker colours read denser.
- ``finish_contrast`` and ``finish_pivot``: an S curve on lightness that holds black, white and
  the pivot where they are and changes everything else. Below the pivot p,
  L' = p (L / p)^k; above it, L' = 1 - (1 - p) ((1 - L) / (1 - p))^k, with k = 2^(contrast / 2)
  the slope at the pivot on both sides. Positive contrast steepens the mid tones and pushes the
  ends apart; negative flattens them (shadows rise, highlights fall). Moving the pivot moves the
  level the curve turns around: a high pivot darkens more of the frame as contrast rises.
  Applied after ``finish_mid_darken``; chroma is kept.
- ``finish_highlight_warmth``: adds this much Oklab b above L 0.55, fully from L 0.85.
- ``finish_shadow_warmth`` and ``finish_shadow_tint``: add this much Oklab b and a below L
  ``finish_shadow_reach``, fully below 0.4 under it (a colour balance of the blacks; a reach of
  0.8 takes it into the midtones). ``finish_shadow_protect`` spares strong colours (Oklab chroma
  0.06 to 0.14) from it, so a tail light keeps its hue under a green or blue cast.
- ``finish_shadows``: adds s * S(L) to lightness, S(L) = L (1 - L)^3.5 scaled to peak at 1
  (L 0.22): shadows open (s > 0) or close (s < 0) while black and white stay. Applied after
  ``finish_mid_darken`` and before the contrast curve.
- ``finish_blacks`` and ``finish_whites``: levels on lightness, L + b (1 - L)^3 + w L^2 clipped to
  0..1, after ``finish_shadows``. Negative blacks crush the darkest tones to black (their chroma
  falls with L); positive whites clip the brightest to white.
- ``finish_hue``: turns Oklab (a, b) by this many degrees; neutrals stay.
- ``finish_saturation``: scales Oklab (a, b).
- ``finish_soften``: takes away this share of the detail finer than ``finish_soften_radius``
  (a blur sigma in pixels of a 4000 px long side, scaled with the frame).
"""

import numpy as np

from ..color.spaces import linear_to_oklab, oklab_to_linear, srgb_eotf, srgb_oetf
from .glow import gaussian_blur

REFERENCE_SIDE = 4000.0
# Oklab chroma from which finish_shadow_protect starts sparing a colour, and where it spares it
# fully: a grey with a tint stays under the first, a tail light or a sign is past the second
_PROTECT = (0.06, 0.14)
_MID_C, _MID_B = 2.6, 1.8
_MID_PEAK = _MID_C / (_MID_C + _MID_B)
_MID_NORM = 1.0 / (_MID_PEAK**_MID_C * (1.0 - _MID_PEAK) ** _MID_B)


_SH_B = 3.5
_SH_PEAK = 1.0 / (1.0 + _SH_B)
_SH_NORM = 1.0 / (_SH_PEAK * (1.0 - _SH_PEAK) ** _SH_B)


def mid_darken_shape(lum: np.ndarray) -> np.ndarray:
    t = np.clip(lum, 0.0, 1.0)
    return _MID_NORM * t**_MID_C * (1.0 - t) ** _MID_B


def shadows_shape(lum: np.ndarray) -> np.ndarray:
    t = np.clip(lum, 0.0, 1.0)
    return (_SH_NORM * t * (1.0 - t) ** _SH_B).astype(np.float32)


def levels(lum: np.ndarray, blacks: float, whites: float) -> np.ndarray:
    t = np.clip(lum, 0.0, 1.0)
    out = t + np.float32(blacks) * (1.0 - t) ** 3 + np.float32(whites) * t * t
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _tone_active(params) -> bool:
    return (
        params.finish_mid_darken > 0.0
        or params.finish_contrast != 0.0
        or params.finish_highlight_warmth != 0.0
        or params.finish_shadow_warmth != 0.0
        or params.finish_shadow_tint != 0.0
        or params.finish_shadows != 0.0
        or params.finish_blacks != 0.0
        or params.finish_whites != 0.0
        or params.finish_hue != 0.0
        or params.finish_saturation != 1.0
    )


def s_curve(lum: np.ndarray, contrast: float, pivot: float) -> np.ndarray:
    k = np.float32(2.0 ** (contrast / 2.0))
    p = np.float32(pivot)
    t = np.clip(lum, 0.0, 1.0)
    lo = p * (np.minimum(t, p) / p) ** k
    hi = 1.0 - (1.0 - p) * ((1.0 - np.maximum(t, p)) / (1.0 - p)) ** k
    return np.where(t < p, lo, hi).astype(np.float32)


def finish_active(params) -> bool:
    return _tone_active(params) or params.finish_soften > 0.0


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def finish(img: np.ndarray, params) -> np.ndarray:
    """`img` is display-encoded RGB in [0, 1] (H, W, 3) in params.output_space."""
    if not finish_active(params):
        return img
    out = img
    if params.finish_soften > 0.0:
        sigma = params.finish_soften_radius * max(img.shape[:2]) / REFERENCE_SIDE
        if sigma >= 0.3:
            blur = gaussian_blur(np.ascontiguousarray(img, np.float32), sigma)
            out = img + np.float32(params.finish_soften) * (blur - img)
    if _tone_active(params):
        lab = linear_to_oklab(
            srgb_eotf(np.clip(out, 0.0, 1.0)).astype(np.float32), params.output_space
        )
        lum = lab[..., 0].copy()
        if params.finish_saturation != 1.0:
            lab[..., 1:] *= np.float32(params.finish_saturation)
        if params.finish_hue != 0.0:
            t = np.deg2rad(params.finish_hue)
            c, s = np.float32(np.cos(t)), np.float32(np.sin(t))
            a, b = lab[..., 1].copy(), lab[..., 2].copy()
            lab[..., 1] = a * c - b * s
            lab[..., 2] = a * s + b * c
        if params.finish_highlight_warmth != 0.0:
            lab[..., 2] += np.float32(params.finish_highlight_warmth) * _smoothstep(0.55, 0.85, lum)
        if params.finish_shadow_warmth != 0.0 or params.finish_shadow_tint != 0.0:
            reach = params.finish_shadow_reach
            w = 1.0 - _smoothstep(0.1 + (reach - 0.5), reach, lum)
            if params.finish_shadow_protect > 0.0:
                c = np.hypot(lab[..., 1], lab[..., 2])
                w = w * (1.0 - np.float32(params.finish_shadow_protect) * _smoothstep(*_PROTECT, c))
            lab[..., 1] += np.float32(params.finish_shadow_tint) * w
            lab[..., 2] += np.float32(params.finish_shadow_warmth) * w
        if params.finish_mid_darken > 0.0:
            lab[..., 0] = lum - np.float32(params.finish_mid_darken) * mid_darken_shape(lum)
        if params.finish_shadows != 0.0:
            lab[..., 0] += np.float32(params.finish_shadows) * shadows_shape(lab[..., 0])
        if params.finish_blacks != 0.0 or params.finish_whites != 0.0:
            before = lab[..., 0].copy()
            after = levels(before, params.finish_blacks, params.finish_whites)
            fall = (after < before) & (before > 0.0)
            scale = np.where(fall, after / np.maximum(before, 1e-9), 1.0).astype(np.float32)
            lab[..., 1:] *= scale[..., None]
            lab[..., 0] = after
        if params.finish_contrast != 0.0:
            lab[..., 0] = s_curve(lab[..., 0], params.finish_contrast, params.finish_pivot)
        lin = oklab_to_linear(lab, params.output_space)
        out = srgb_oetf(np.clip(lin, 0.0, 1.0)).astype(np.float32)
    return np.clip(out, 0.0, 1.0)
