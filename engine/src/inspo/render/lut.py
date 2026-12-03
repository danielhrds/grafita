"""3D lookup tables from exposed scene-linear ACEScg to display-encoded RGB.

A table file (.npz) holds ``lut`` (N, N, N, 3, indexed [r, g, b]) and its input encoding: each
channel is taken as log2(x / grey) and mapped linearly from [ev_min, ev_max] onto the grid.
Values below the range clamp to its bottom; values above clamp to its top. Lookups use
tetrahedral interpolation, which keeps neutral input on the neutral diagonal of the table.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

_ROWS = 256  # rows per chunk, bounds the temporary arrays on large frames


@dataclass(frozen=True)
class Lut3D:
    table: np.ndarray  # (N, N, N, 3) float32
    ev_min: float
    ev_max: float
    grey: float

    @property
    def size(self) -> int:
        return self.table.shape[0]


@cache
def load_lut(path: str) -> Lut3D:
    with np.load(Path(path)) as f:
        table = np.ascontiguousarray(f["lut"], dtype=np.float32)
        return Lut3D(table, float(f["ev_min"]), float(f["ev_max"]), float(f["grey"]))


def _coords(rgb: np.ndarray, lut: Lut3D) -> np.ndarray:
    lo = lut.grey * 2.0**lut.ev_min
    x = np.log2(np.maximum(rgb, lo) / lut.grey)
    x = (x - lut.ev_min) * ((lut.size - 1) / (lut.ev_max - lut.ev_min))
    return np.clip(x, 0.0, lut.size - 1, out=x)


def _tetrahedral(c: np.ndarray, table: np.ndarray) -> np.ndarray:
    """c: (M, 3) grid coordinates. Each cube is split into six tetrahedra along its main
    diagonal; the order of the fractional parts picks the tetrahedron, whose four corners are
    the cube's origin, one face corner, one edge corner and the far corner."""
    n = table.shape[0]
    flat = table.reshape(-1, 3)
    i = np.minimum(c.astype(np.int32), n - 2)
    f = c - i
    base = (i[:, 0] * n + i[:, 1]) * n + i[:, 2]
    stride = np.array([n * n, n, 1], np.int32)
    order = np.argsort(-f, axis=1, kind="stable")  # largest fraction first
    hi, mid = order[:, 0], order[:, 1]
    o1 = stride[hi]
    o2 = o1 + stride[mid]
    fs = np.take_along_axis(f, order, axis=1)
    a, b, d = fs[:, 0:1], fs[:, 1:2], fs[:, 2:3]
    out = (1.0 - a) * flat[base]
    out += (a - b) * flat[base + o1]
    out += (b - d) * flat[base + o2]
    out += d * flat[base + (n * n + n + 1)]
    return out


def apply_lut(rgb: np.ndarray, lut: Lut3D) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = np.empty((h, w, 3), np.float32)
    for y in range(0, h, _ROWS):
        c = _coords(rgb[y : y + _ROWS].reshape(-1, 3).astype(np.float32), lut)
        out[y : y + _ROWS] = _tetrahedral(c, lut.table).reshape(-1, w, 3)
    return out
