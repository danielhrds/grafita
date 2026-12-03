"""Colour space matrices, derived once from colour-science definitions.

The DNG profile connection space is CIE XYZ with a D50 white. Our working space is ACEScg
(AP1 primaries, ~D60 white). Output spaces are display-referred with a D65 white. All
white-point changes use the Bradford transform, as the DNG spec does.
"""

from functools import cache

import colour
import numpy as np

_CCS = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]
D50_XY = np.asarray(_CCS["D50"], dtype=np.float64)
D65_XY = np.asarray(_CCS["D65"], dtype=np.float64)


def xy_to_XYZ(xy: np.ndarray) -> np.ndarray:
    """Chromaticity to XYZ with Y = 1."""
    x, y = xy
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


def XYZ_to_xy(XYZ: np.ndarray) -> np.ndarray:
    return XYZ[:2] / XYZ.sum()


def bradford(src_xy: np.ndarray, dst_xy: np.ndarray) -> np.ndarray:
    return colour.adaptation.matrix_chromatic_adaptation_VonKries(
        xy_to_XYZ(src_xy), xy_to_XYZ(dst_xy), transform="Bradford"
    )


def _xyz_d50_to_rgb(name: str) -> np.ndarray:
    space = colour.RGB_COLOURSPACES[name]
    return space.matrix_XYZ_to_RGB @ bradford(D50_XY, np.asarray(space.whitepoint))


def _rgb_to_rgb(src: str, dst: str) -> np.ndarray:
    return colour.matrix_RGB_to_RGB(
        colour.RGB_COLOURSPACES[src], colour.RGB_COLOURSPACES[dst], "Bradford"
    )


XYZ_D50_TO_ACESCG = _xyz_d50_to_rgb("ACEScg")
ACESCG_TO_XYZ_D50 = np.linalg.inv(XYZ_D50_TO_ACESCG)

OUTPUT_SPACES = {
    "srgb": _rgb_to_rgb("ACEScg", "sRGB"),
    "display-p3": _rgb_to_rgb("ACEScg", "Display P3"),
}
OUTPUT_SPACE_NAMES = {"srgb": "sRGB", "display-p3": "Display P3"}

OKLAB_M1 = np.array(
    [
        [0.8189330101, 0.3618667424, -0.1288597137],
        [0.0329845436, 0.9293118715, 0.0361456387],
        [0.0482003018, 0.2643662691, 0.6338517070],
    ]
)
OKLAB_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)


@cache
def oklab_matrices(output_space: str) -> tuple[np.ndarray, np.ndarray]:
    """Display-linear RGB of an output space to Oklab LMS (before the cube root), and back."""
    space = colour.RGB_COLOURSPACES[OUTPUT_SPACE_NAMES[output_space]]
    to_lms = OKLAB_M1 @ space.matrix_RGB_to_XYZ
    return to_lms.astype(np.float32), np.linalg.inv(to_lms).astype(np.float32)


def linear_to_oklab(lin: np.ndarray, output_space: str) -> np.ndarray:
    to_lms, _ = oklab_matrices(output_space)
    return np.cbrt(np.maximum(lin, 0.0) @ to_lms.T) @ OKLAB_M2.T.astype(np.float32)


def oklab_to_linear(lab: np.ndarray, output_space: str) -> np.ndarray:
    _, from_lms = oklab_matrices(output_space)
    lms = (lab @ np.linalg.inv(OKLAB_M2).T.astype(np.float32)) ** 3
    return lms @ from_lms.T


def srgb_oetf(x: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 encoding; also used by Display P3. Input must be in [0, 1]."""
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def srgb_eotf(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, np.power((v + 0.055) / 1.055, 2.4))
