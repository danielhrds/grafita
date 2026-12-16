"""Light spill: the colour of bright lights carried onto the surfaces around them.

Pixels brighter than ``glow_threshold_ev`` above mid grey are treated as light sources. Their
light is spread with a wide, long-tailed blur (three Gaussians, radius, 2x and 4x), computed on
a reduced copy of the frame and scaled back up. The spread field is used two ways:

- tint: every pixel is multiplied by the colour of the light field around it, relative to the
  colour of the whole scene, raised to a power that grows with the local field (half at
  ``glow_reach_ev`` below the frame's brightest field) and kept at the same luminance. Black
  stays black and the overall light colour is not pushed further; only light of a different
  colour (a red tail light on the road, an orange lamp on a white wall) tints its surroundings.
  Lights themselves are left untinted.
- bloom: the field is added as light, a glare around bright sources.
"""

import numpy as np
from PIL import Image

from .tone import SCENE_GREY

_WORK_SIDE = 512


def _box_blur(img: np.ndarray, r: int, axis: int) -> np.ndarray:
    if r < 1:
        return img
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(img, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = img.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Three box passes per axis, close to a Gaussian of the given sigma (pixels)."""
    r = int(round((np.sqrt(4.0 * sigma**2 + 1.0) - 1.0) / 2.0))
    for axis in (0, 1):
        for _ in range(3):
            img = _box_blur(img, r, axis)
    return img


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def clipped_mask(ratio: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Pixels where every channel clipped. Highlight reconstruction gives them all the same
    colour (the camera white after white balance), so among bright pixels they show up as one
    exact colour repeated many times; real lights vary from pixel to pixel."""
    sel = ratio[candidates]
    if sel.shape[0] < 50:
        return np.zeros(ratio.shape[:-1], bool)
    step = max(1, sel.shape[0] // 200_000)
    keys, counts = np.unique(np.round(sel[::step], 3), axis=0, return_counts=True)
    k = int(np.argmax(counts))
    if counts[k] * step < max(50, 0.02 * sel.shape[0]):
        return np.zeros(ratio.shape[:-1], bool)
    return candidates & (np.max(np.abs(ratio - keys[k]), axis=-1) < 0.005)


def source_weight(
    rgb: np.ndarray, lum: np.ndarray, threshold_ev: float
) -> tuple[np.ndarray, np.ndarray]:
    """0..1 weight of a pixel as a light source, fading in over two stops above threshold, and
    the same weight before clipped pixels are removed. Clipped pixels say nothing about the
    colour of the light, so they are not sources, but they are lights and must not be tinted."""
    ev = np.log2(np.maximum(lum, 1e-10) / SCENE_GREY)
    w = _smoothstep(threshold_ev, threshold_ev + 2.0, ev).astype(np.float32)
    ratio = rgb / np.maximum(lum, 1e-10)[..., None]
    clipped = clipped_mask(ratio, w > 0.0)
    return np.where(clipped, 0.0, w).astype(np.float32), w


def light_field(rgb: np.ndarray, weight: np.ndarray, radius: float) -> np.ndarray:
    """Light of the sources spread over the frame, same shape as rgb. radius is a fraction of
    the frame diagonal."""
    h, w = rgb.shape[:2]
    f = max(1, int(np.ceil(max(h, w) / _WORK_SIDE)))
    hh, ww = h // f * f, w // f * f
    src = (np.maximum(rgb, 0.0) * weight[..., None])[:hh, :ww]
    small = src.reshape(hh // f, f, ww // f, f, 3).mean(axis=(1, 3))
    sigma = radius * float(np.hypot(*small.shape[:2]))
    scales = ((0.5, sigma), (0.3, 2 * sigma), (0.2, 4 * sigma))
    field = sum(k * gaussian_blur(small, s) for k, s in scales)
    out = np.empty((h, w, 3), np.float32)
    for c in range(3):
        out[..., c] = np.asarray(Image.fromarray(field[..., c], "F").resize((w, h), Image.BILINEAR))
    return out


def scene_colour(rgb: np.ndarray, lum_row: np.ndarray) -> np.ndarray:
    """Median colour of the frame at unit luminance."""
    step = max(1, int(np.sqrt(rgb[..., 0].size / 250_000)))
    px = np.maximum(rgb[::step, ::step].reshape(-1, 3), 0.0)
    lum = px @ lum_row
    ok = lum > 1e-6
    c = np.median(px[ok] / lum[ok, None], axis=0) if ok.any() else np.ones(3)
    c = np.maximum(c, 1e-3)
    return (c / (c @ lum_row)).astype(np.float32)


def surface_colour(rgb: np.ndarray, lum_row: np.ndarray, threshold_ev: float) -> np.ndarray:
    """Median colour, at unit luminance, of the lit surfaces of the frame: pixels between the
    darkest quarter (noise, black) and the light sources."""
    step = max(1, int(np.sqrt(rgb[..., 0].size / 250_000)))
    px = np.maximum(rgb[::step, ::step].reshape(-1, 3), 0.0)
    lum = px @ lum_row
    top = SCENE_GREY * 2.0**threshold_ev
    ok = (lum > np.percentile(lum, 25)) & (lum < top) & (lum > 1e-6)
    if ok.sum() < 100:
        return np.ones(3, np.float32)
    c = np.maximum(np.median(px[ok] / lum[ok, None], axis=0), 1e-3)
    return (c / (c @ lum_row)).astype(np.float32)


def _reach(fl: np.ndarray, reach_ev: float) -> float:
    step = max(1, int(np.sqrt(fl.size / 250_000)))
    return float(np.percentile(fl[::step, ::step], 99)) * 2.0**reach_ev


def light_spill(rgb: np.ndarray, lum_row: np.ndarray, params) -> np.ndarray:
    tint, bloom, neutral = params.glow_tint, params.glow_bloom, params.scene_neutralize
    if tint <= 0.0 and bloom <= 0.0 and neutral <= 0.0:
        return rgb
    lum_row = lum_row.astype(np.float32)
    pos = np.maximum(rgb, 0.0)
    weight, light = source_weight(pos, pos @ lum_row, params.glow_threshold_ev)
    out = rgb
    if neutral > 0.0:
        # the colour covering the frame is removed away from the lights and kept near them,
        # so a lamp colours the ground under it and not the whole street
        energy = np.maximum(light_field(rgb, light, params.glow_radius) @ lum_row, 1e-10)
        near = energy / (energy + _reach(energy, params.glow_reach_ev))
        k = (np.float32(neutral) * (1.0 - near) * (1.0 - light))[..., None]
        cast = surface_colour(rgb, lum_row, params.glow_threshold_ev) ** k
        out = out / (cast / np.maximum(cast @ lum_row, 1e-6)[..., None])
    if tint > 0.0 or bloom > 0.0:
        field = light_field(out, weight, params.glow_radius)
    if tint > 0.0:
        fl = np.maximum(field @ lum_row, 1e-10)
        rel = np.maximum(field / fl[..., None] / scene_colour(out, lum_row), 1e-3)
        # sources keep their own colour; the tint is for what they light
        amount = np.float32(tint) * (fl / (fl + _reach(fl, params.glow_reach_ev))) * (1.0 - light)
        tt = rel ** amount[..., None]
        out = out * (tt / np.maximum(tt @ lum_row, 1e-6)[..., None])
    if bloom > 0.0:
        out = out + np.float32(bloom) * field
    return out.astype(np.float32)
