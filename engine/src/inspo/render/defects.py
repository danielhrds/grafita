"""Hot pixel removal on normalized camera RGB.

LinearRaw files are already demosaiced and sharpened, so a hot photosite arrives as a compact
spot of 2-3 pixels with a dark ring around it, not as a single pixel. A spot is a local maximum
of green (5x5) that is far above both the local background (median of 8 samples at radius 4) and
the image noise, with every ring sample below half of its peak. It is replaced, together with its
ring, by the local background.

Detection works in two passes so the full-resolution work is a single comparison: block minima
of a 4x binned image give a cheap, conservative background for picking candidates, and the
exact tests run only on those candidates.
"""

import numpy as np

BLOCK = 4
RING = 4  # radius of the background samples
PATCH = 2  # radius of the replaced patch
ISOLATION = 0.5
MAX_PASSES = 4
_RING_OFFSETS = [(dy, dx) for dy in (-RING, 0, RING) for dx in (-RING, 0, RING) if dy or dx]


def noise_sigma(g: np.ndarray, row_step: int = 16) -> float:
    """Robust per-pixel noise of a plane, from horizontal second differences of sampled rows."""
    rows = g[::row_step]
    d = rows[:, 1:-1] - 0.5 * (rows[:, :-2] + rows[:, 2:])
    mad = float(np.median(np.abs(d - np.median(d))))
    return 1.4826 * mad / np.sqrt(1.5)


def _block_background(g: np.ndarray) -> np.ndarray:
    h, w = g.shape[0] // BLOCK, g.shape[1] // BLOCK
    blocks = g[: h * BLOCK, : w * BLOCK].reshape(h, BLOCK, w, BLOCK).mean(axis=(1, 3))
    p = np.pad(blocks, 1, mode="edge")
    out = blocks.copy()
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            np.minimum(out, p[dy : dy + h, dx : dx + w], out=out)
    return out


def find_hot_pixels(lin: np.ndarray, sigma: float, ratio: float) -> np.ndarray:
    """(n, 2) array of spot centres (row, col)."""
    g = lin[..., 1]
    h, w = g.shape
    noise = max(noise_sigma(g), 1e-6)
    bg = _block_background(g)
    hb, wb = bg.shape
    view = g[: hb * BLOCK, : wb * BLOCK].reshape(hb, BLOCK, wb, BLOCK)
    floor = np.maximum(bg, noise)[:, None, :, None]
    cand = (view > ratio * floor) & (view - bg[:, None, :, None] > sigma * noise)
    by, iy, bx, ix = np.nonzero(cand)
    ys, xs = by * BLOCK + iy, bx * BLOCK + ix
    keep = (ys >= RING) & (ys < h - RING) & (xs >= RING) & (xs < w - RING)
    ys, xs = ys[keep], xs[keep]
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.int64)

    v = g[ys, xs]
    samples = np.stack([g[ys + dy, xs + dx] for dy, dx in _RING_OFFSETS])
    ring = np.median(samples, axis=0)
    ok = (v - ring > sigma * noise) & (v > ratio * np.maximum(ring, noise))
    # every ring sample must be dark: rejects corners and edges of larger bright objects
    ok &= samples.max(axis=0) < ISOLATION * v
    for dy in range(-PATCH, PATCH + 1):
        for dx in range(-PATCH, PATCH + 1):
            if dy or dx:
                ok &= v >= g[ys + dy, xs + dx]
    return np.stack([ys[ok], xs[ok]], axis=1)


def remove_hot_pixels(lin: np.ndarray, sigma: float, ratio: float) -> int:
    """Repairs `lin` in place and returns the number of spots found.

    Two hot photosites closer than the ring radius hide each other from the isolation test, so
    detection repeats until a pass finds nothing (the 4 s Expert RAW files need three).
    """
    total = 0
    for _ in range(MAX_PASSES):
        spots = find_hot_pixels(lin, sigma, ratio)
        if len(spots) == 0:
            break
        ys, xs = spots[:, 0], spots[:, 1]
        ring = np.median(np.stack([lin[ys + dy, xs + dx] for dy, dx in _RING_OFFSETS]), axis=0)
        for dy in range(-PATCH, PATCH + 1):
            for dx in range(-PATCH, PATCH + 1):
                lin[ys + dy, xs + dx] = ring
        total += len(spots)
    return total
