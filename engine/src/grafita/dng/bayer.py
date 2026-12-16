"""Bayer mosaics: the GainMap opcode (lens shading per CFA site) and demosaicing by Malvar, He
and Cutler's gradient-corrected linear interpolation (ICASSP 2004). Mirrors core/src/bayer.rs.
"""

import numpy as np

from .opcodes import GainMap


def _grid(n_px: int, origin: float, spacing: float, points: int, idx: np.ndarray):
    g = ((idx + 0.5) / n_px - origin) / spacing
    g = np.clip(g, 0.0, points - 1)
    i0 = np.minimum(g.astype(np.int64), max(points - 2, 0))
    i1 = np.minimum(i0 + 1, points - 1)
    return i0, i1, (g - i0).astype(np.float32)


def apply_gain_map(img: np.ndarray, gm: GainMap) -> None:
    """Multiplies, in place, the pixels of a single-channel image that the map covers."""
    if gm.plane != 0 or gm.planes != 1 or gm.gains.shape[2] != 1:
        raise ValueError("GainMap over several planes not supported")
    h, w = img.shape
    nv, nh = gm.gains.shape[:2]
    g = gm.gains[:, :, 0]
    rows = np.arange(gm.top, min(gm.bottom, h), max(gm.row_pitch, 1))
    cols = np.arange(gm.left, min(gm.right, w), max(gm.col_pitch, 1))
    r0, r1, fy = _grid(h, gm.origin_v, gm.spacing_v, nv, rows)
    c0, c1, fx = _grid(w, gm.origin_h, gm.spacing_h, nh, cols)
    fx = fx[None, :]
    a = g[r0][:, c0] + (g[r0][:, c1] - g[r0][:, c0]) * fx
    b = g[r1][:, c0] + (g[r1][:, c1] - g[r1][:, c0]) * fx
    img[np.ix_(rows, cols)] *= a + (b - a) * fy[:, None]


def demosaic(m: np.ndarray, cfa: tuple[int, int, int, int]) -> np.ndarray:
    """RGB (H, W, 3) from a 2 x 2 Bayer mosaic whose colours (0 R, 1 G, 2 B) are `cfa`, row by row."""
    h, w = m.shape
    p = np.pad(m, 2, mode="reflect")

    def px(dy: int, dx: int) -> np.ndarray:
        return p[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]

    c = m
    diag = px(-1, -1) + px(-1, 1) + px(1, -1) + px(1, 1)
    row_est = (5 * c + 4 * (px(0, -1) + px(0, 1)) - (px(0, -2) + px(0, 2)) - diag + 0.5 * (px(-2, 0) + px(2, 0))) / 8
    col_est = (5 * c + 4 * (px(-1, 0) + px(1, 0)) - (px(-2, 0) + px(2, 0)) - diag + 0.5 * (px(0, -2) + px(0, 2))) / 8
    ring2 = px(-2, 0) + px(2, 0) + px(0, -2) + px(0, 2)
    green = (4 * c + 2 * (px(-1, 0) + px(1, 0) + px(0, -1) + px(0, 1)) - ring2) / 8
    other = (6 * c + 2 * diag - 1.5 * ring2) / 8

    out = np.empty((h, w, 3), dtype=m.dtype)
    for sy in range(2):
        for sx in range(2):
            s = (slice(sy, None, 2), slice(sx, None, 2))
            colour = cfa[sy * 2 + sx]
            if colour == 1:
                along_row = cfa[sy * 2 + (sx + 1) % 2]
                r, b = (row_est, col_est) if along_row == 0 else (col_est, row_est)
                out[s + (0,)], out[s + (1,)], out[s + (2,)] = r[s], c[s], b[s]
            else:
                out[s + (colour,)] = c[s]
                out[s + (1,)] = green[s]
                out[s + (2 - colour,)] = other[s]
    return out
