"""Local compression of bright regions, on exposed scene-linear light before the display transform.

A window in a lit room sits 6-8 EV above mid grey, past the point where a display curve has gone
flat, so the view through it turns into one white patch. Lowering the whole image would darken
the room. Instead the image is split, in log2 luminance, into a large-scale base and the detail
on top of it; only the base is compressed, and only above ``highlight_compress_ev``:

    e = base - T                      (excess over the threshold, EV)
    e' = H * tanh(e / H)              (never more than H = highlight_headroom_ev above T)
    base' = T + e + s * (e' - e)      (s = highlight_compress)

The detail is kept, so the view through the window keeps its own contrast. Light scattered in
the lens veils that view, so ``highlight_detail`` can raise its contrast where the base was
compressed: detail' = detail * (1 + k * w), w growing to 1 at 2 EV of compression.

Where the sensor clipped, a display curve would have turned the pixel white anyway; once brought
down, a pixel with two channels clipped and the third just short shows as a yellow or cyan patch.
Pixels whose second largest channel, relative to that channel's maximum in the frame, is above
75 % are moved towards neutral (fully from 95 %), in proportion to how much their region is
compressed, so frames that did not clip keep the colour of their brightest surfaces. The second
channel, not the largest, because a coloured light clips in one channel only (a red LED strip:
red at 94 % of its maximum, green and blue at 35 %) and has to keep its colour.

The base comes from a guided filter (the image guides itself), which follows strong edges such
as a window frame instead of blurring across them; a plain blur would leave a dark band inside
the frame and a bright band outside. The filter runs on a reduced copy of the frame
(``_WORK_SIDE``) and its linear coefficients are scaled back up and applied to full-resolution
luminance, so the base keeps the full-resolution edges.
"""

import numpy as np
from PIL import Image

from .tone import SCENE_GREY

_WORK_SIDE = 512
_FLOOR = 1e-6


def _box(img: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window, edges extended."""
    if r < 1:
        return img
    out = img
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis, dtype=np.float64)
        n = out.shape[axis]
        hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
        lo = np.take(c, np.arange(0, n), axis=axis)
        out = ((hi - lo) / (2 * r + 1)).astype(np.float32)
    return out


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(np.ascontiguousarray(img, np.float32), "F").resize((w, h), Image.BILINEAR)
    )


def guided_base(log_y: np.ndarray, radius: float, eps: float) -> np.ndarray:
    """Large-scale part of `log_y` (H, W): self-guided filter of `radius` (fraction of the long
    side) and edge threshold `eps` (variance, in EV^2), computed at about _WORK_SIDE pixels."""
    h, w = log_y.shape
    f = max(1, round(max(h, w) / _WORK_SIDE))
    sh, sw = max(1, h // f), max(1, w // f)
    small = _resize(log_y, sw, sh)
    r = max(1, round(radius * max(sh, sw)))
    mean = _box(small, r)
    var = np.maximum(_box(small * small, r) - mean * mean, 0.0)
    a = var / (var + np.float32(eps))
    b = mean - a * mean
    a, b = _box(a, r), _box(b, r)
    return _resize(a, w, h) * log_y + _resize(b, w, h)


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compression_ev(base: np.ndarray, params) -> np.ndarray:
    """Change of the base (EV, <= 0) for a base given in EV above mid grey."""
    t, hr, s = params.highlight_compress_ev, params.highlight_headroom_ev, params.highlight_compress
    e = np.maximum(base - np.float32(t), 0.0)
    return np.float32(s) * (np.float32(hr) * np.tanh(e / np.float32(hr)) - e)


def compress_highlights(ws: np.ndarray, y_row: np.ndarray, params) -> np.ndarray:
    """`ws` is exposed scene-linear RGB (H, W, 3); `y_row` gives its luminance."""
    if params.highlight_compress <= 0.0:
        return ws
    y = ws @ np.asarray(y_row, np.float32)
    log_y = np.log2(np.maximum(y, _FLOOR) / np.float32(SCENE_GREY))
    if log_y.max() <= params.highlight_compress_ev:
        return ws
    base = guided_base(log_y, params.highlight_compress_radius, params.highlight_compress_edge**2)
    delta = compression_ev(base, params)
    squeezed = np.clip(delta * np.float32(-0.5), 0.0, 1.0)  # 1 from 2 EV of compression
    top = ws.reshape(-1, 3).max(axis=0)
    near = np.sort(ws / np.maximum(top, _FLOOR).astype(np.float32), axis=-1)[..., 1]
    clip_w = (_smoothstep(0.75, 0.95, near) * squeezed)[..., None]
    ws = ws + clip_w * (y[..., None] - ws)
    if params.highlight_detail > 0.0:
        delta += np.float32(params.highlight_detail) * squeezed * (log_y - base)
    return ws * np.exp2(delta)[..., None]
