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

from .glow import gaussian_blur

# 2D exponential exp(-r/l) as two Gaussians: (weight, sigma / l)
_EXP_AS_GAUSSIANS = ((0.6235, 0.9401), (0.3765, 2.5177))
_FIR_MAX_SIGMA = 3.0  # below this the box-pass blur is too coarse
_NEWTON_STEPS = 2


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


def _fir_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(np.ceil(3.0 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = img
    for axis in (0, 1):
        pad = [(0, 0)] * img.ndim
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="reflect")
        n = out.shape[axis]
        out = sum(
            w * np.take(p, np.arange(i, i + n), axis=axis) for i, w in enumerate(k)
        )
    return out


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.0:
        return img
    if sigma < _FIR_MAX_SIGMA:
        return _fir_blur(img, sigma)
    return gaussian_blur(img, sigma)


def spread(c: np.ndarray, sigma: float, tail_ratio: float, tail_w: float) -> np.ndarray:
    """The inhibitor diffusion: (1 - w) Gaussian(sigma) + w exponential(tail_ratio * sigma)."""
    out = (1.0 - tail_w) * _blur(c, sigma)
    if tail_w > 0.0:
        lam = tail_ratio * sigma
        for a, s in _EXP_AS_GAUSSIANS:
            out += tail_w * a * _blur(c, s * lam)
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
    sigma = params.couplers_radius * max(ws.shape[:2])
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
