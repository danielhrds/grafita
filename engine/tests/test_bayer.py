import struct

import numpy as np

from grafita.dng.bayer import apply_gain_map, demosaic
from grafita.dng.opcodes import Opcode, parse_gain_map

GRBG = (1, 0, 2, 1)


def _mosaic(rgb: np.ndarray) -> np.ndarray:
    h, w, _ = rgb.shape
    y, x = np.mgrid[0:h, 0:w]
    site = np.array(GRBG)[(y % 2) * 2 + x % 2]
    return np.take_along_axis(rgb, site[..., None], axis=2)[..., 0]


def test_flat_colour_comes_back_exactly():
    rgb = np.broadcast_to(np.float32([0.3, 0.5, 0.2]), (7, 9, 3))
    np.testing.assert_allclose(demosaic(_mosaic(rgb), GRBG), rgb, atol=1e-6)


def test_linear_ramps_come_back_exactly_inside():
    y, x = np.mgrid[0:12, 0:16].astype(np.float32)
    rgb = np.stack([0.1 + 0.01 * x, 0.2 + 0.02 * y, 0.3 + 0.005 * (x + y)], axis=-1)
    out = demosaic(_mosaic(rgb), GRBG)
    np.testing.assert_allclose(out[2:-2, 2:-2], rgb[2:-2, 2:-2], atol=1e-5)


def test_gain_map_scales_only_its_site():
    d = struct.pack(">10I", 1, 0, 4, 6, 0, 1, 2, 2, 2, 2) + struct.pack(">4d", 1.0, 1.0, 0.0, 0.0)
    d += struct.pack(">I", 1) + struct.pack(">4f", 2.0, 4.0, 2.0, 4.0)
    img = np.ones((4, 6), np.float32)
    apply_gain_map(img, parse_gain_map(Opcode(9, 0x01030000, 1, d)))
    want = np.ones((4, 6), np.float32)
    want[1::2, 0::2] = 2.0 + 2.0 * (np.arange(0, 6, 2) + 0.5) / 6
    np.testing.assert_allclose(img, want, atol=1e-6)
