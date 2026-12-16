"""DIR couplers: the spatial part of development inhibition.

Where a film layer develops, it releases inhibitors that slow development in itself and in
the other layers. The film table already holds the per-pixel version of this: each pixel is
inhibited by its own density. In film the inhibitors diffuse some tens of microns first, so a
pixel is inhibited by the density around it instead. On flat areas the two agree; across an
edge, the bright side is held back less and the dark side more, which raises fine contrast and
separates neighbouring colours.

This step works on the exposure the table receives. It estimates the density each layer would
form, spreads the inhibition it causes, and shifts the exposure so that the table's own
per-pixel inhibition plus the shift add up to the spread one.

The film description (`load_couplers`) comes from the simulation the table was baked from:
  A        3x3, layer exposure = A @ scene-linear RGB
  logE     log10 exposure grid; curves (n, 3): layer density along it, minimum subtracted
  M        3x3 inhibition, row = layer that releases, column = layer that is held back
  positive 1 for slide film (inhibition follows silver, which is the inverse of dye density)
  sigma_um, tail_um, tail_w  diffusion: a Gaussian plus a weighted exponential tail
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
from PIL import Image

from .glow import gaussian_blur
from .params import format_scale

# 2D exponential exp(-r/l) as two Gaussians: (weight, sigma / l)
_EXP_AS_GAUSSIANS = ((0.6235, 0.9401), (0.3765, 2.5177))
_MIN_SIGMA = 2.0  # the tail is blurred on a copy reduced so its narrowest Gaussian is this wide
_NEWTON_STEPS = 1  # a second step changes the effect by under 0.0002 (Oklab p99)


@dataclass(frozen=True)
class Couplers:
    A: np.ndarray
    A_inv: np.ndarray
    logE: np.ndarray
    curves: np.ndarray
    slopes: np.ndarray  # d curves / d logE
    M: np.ndarray
    positive: bool
    tail_ratio: float  # exponential tail length / Gaussian sigma
    tail_w: float


@cache
def load_couplers(path: str) -> Couplers:
    z = np.load(path)
    A = np.asarray(z["A"], np.float64)
    log_e, curves = np.asarray(z["logE"], np.float64), np.asarray(z["curves"], np.float64)
    return Couplers(
        A=A,
        A_inv=np.linalg.inv(A),
        logE=log_e,
        curves=curves,
        slopes=np.gradient(curves, log_e, axis=0),
        M=np.asarray(z["M"], np.float64),
        positive=bool(z["positive"]),
        tail_ratio=float(z["tail_um"]) / float(z["sigma_um"]),
        tail_w=float(z["tail_w"]),
    )


def gaussian_weights(sigma: float) -> np.ndarray:
    """The Gaussian sampled out to 3 sigma (at least one tap each side), normalised. Not a
    three-tap kernel of the same variance below a pixel: that one has a negative response at
    the pixel frequency, and here, subtracted from the frame, it would sharpen single pixels."""
    r = max(1, int(np.ceil(3.0 * sigma)))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2.0 * sigma * sigma))
    return k / k.sum()


def gaussian_blur_exact(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian of any width, edges extended; rows first, then columns."""
    k = gaussian_weights(sigma)
    r = len(k) // 2
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        out = sum(w * np.take(p, np.arange(i, i + n), axis=axis) for i, w in enumerate(k))
    return out


def tail_reduction(long_side: int, sigma: float, tail_ratio: float) -> int:
    return max(1, int(_EXP_AS_GAUSSIANS[0][1] * tail_ratio * sigma // _MIN_SIGMA))


def tail_rows(h: int, f: int) -> np.ndarray:
    """The one row of each block of `f` rows the tail is taken from: the block's middle row."""
    return np.minimum(np.arange(-(-h // f)) * f + f // 2, h - 1)


def reduce_tail(c: np.ndarray, f: int) -> np.ndarray:
    """Inhibition `c` of the rows from `tail_rows`, averaged over runs of `f` pixels (the last
    run partial), in float64 as the core sums."""
    w = c.shape[1]
    starts = np.arange(0, w, f)
    sums = np.add.reduceat(c.astype(np.float64), starts, axis=1)
    counts = np.minimum(starts + f, w) - starts
    return (sums / counts[None, :, None]).astype(np.float32)


def tail(c: np.ndarray, sigma: float, tail_ratio: float, tail_w: float) -> np.ndarray:
    """w times the exponential tail of the diffusion, blurred on a reduced copy (as halation).
    The tail is smooth over many blocks, so each block is represented by its middle row only:
    a renderer working in bands of rows computes 1 row in `f` for it instead of all."""
    h, w = c.shape[:2]
    lam = tail_ratio * sigma
    f = tail_reduction(max(h, w), sigma, tail_ratio)
    src = reduce_tail(c[tail_rows(h, f)], f) if f > 1 else c.astype(np.float32)
    field = sum(a * gaussian_blur(src, s * lam / f) for a, s in _EXP_AS_GAUSSIANS)
    if f > 1:
        box = (0.0, 0.0, w / f, h / f)
        field = np.stack(
            [
                np.asarray(
                    Image.fromarray(np.ascontiguousarray(field[..., k]), "F").resize(
                        (w, h), Image.BILINEAR, box=box
                    )
                )
                for k in range(3)
            ],
            -1,
        )
    return tail_w * field


def spread(c: np.ndarray, sigma: float, tail_ratio: float, tail_w: float) -> np.ndarray:
    """The inhibitor diffusion: (1 - w) Gaussian(sigma) + w exponential(tail_ratio * sigma)."""
    out = (1.0 - tail_w) * gaussian_blur_exact(c, sigma)
    if tail_w > 0.0:
        out = out + tail(c, sigma, tail_ratio, tail_w)
    return out


def _layers(table: np.ndarray, cp: Couplers, log_e: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(log_e[..., k], cp.logE, table[:, k]) for k in range(3)], axis=-1)


def _inhibitor(cp: Couplers, log_e: np.ndarray) -> np.ndarray:
    """Per-pixel inhibition each layer receives, in log10 exposure."""
    d = _layers(cp.curves, cp, log_e)
    if cp.positive:
        d = cp.curves.max(axis=0) - d
    return d @ cp.M


def apply_couplers(ws: np.ndarray, params) -> np.ndarray:
    """`ws`: exposed scene-linear RGB (H, W, 3), as the film table receives it."""
    amount = params.couplers_amount
    if amount <= 0.0 or not params.couplers_file:
        return ws
    cp = load_couplers(params.couplers_file)
    sigma = params.couplers_radius * format_scale(params) * max(ws.shape[:2])
    layer = np.maximum(ws.astype(np.float64) @ cp.A.T, 1e-10)
    log_e = np.log10(layer)
    c = _inhibitor(cp, log_e)
    want = amount * (c - spread(c, sigma, cp.tail_ratio, cp.tail_w))
    # The table inhibits by the density of the exposure it is given, so a shift also moves its
    # own inhibition: solve shift - (inhibitor(log_e + shift) - inhibitor(log_e)) = want per
    # pixel by Newton. Real inhibition matrices are strong enough (rows near 1) that simple
    # substitution converges slowly.
    shift = want
    eye = np.eye(3)
    sign = -1.0 if cp.positive else 1.0
    for _ in range(_NEWTON_STEPS):
        l1 = log_e + shift
        residual = want + _inhibitor(cp, l1) - c - shift
        slope = sign * _layers(cp.slopes, cp, l1)
        # d inhibitor_m / d shift_k = slope_k M[k, m]
        jac = eye - np.einsum("...k,km->...mk", slope, cp.M)
        shift = shift + np.linalg.solve(jac, residual[..., None])[..., 0]
    return (ws + (layer * (10.0**shift - 1.0)) @ cp.A_inv.T).astype(np.float32)
