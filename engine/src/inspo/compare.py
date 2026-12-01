"""Distance between our render and the Samsung rendering embedded in the DNG.

The embedded JPEG is 8-bit Display P3 with Samsung's own tone curve, local tone mapping and
sharpening already applied. It is a comparison target, not ground truth, so exposure/tone (L*)
and chromaticity (a*b*) are reported separately.
"""

import colour
import numpy as np

from .color.spaces import srgb_eotf, srgb_oetf
from .render.reference import bin_pixels

SAMSUNG_SPACE = "Display P3"
_SPACE_NAMES = {"srgb": "sRGB", "display-p3": "Display P3"}
_D65 = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]["D65"]


def encoded_to_linear(img: np.ndarray) -> np.ndarray:
    x = img.astype(np.float32) / 255.0 if img.dtype == np.uint8 else img.astype(np.float32)
    return srgb_eotf(np.clip(x, 0.0, 1.0)).astype(np.float32)


def linear_to_lab(lin: np.ndarray, space: str) -> np.ndarray:
    cs = colour.RGB_COLOURSPACES[space]
    XYZ = lin @ cs.matrix_RGB_to_XYZ.T.astype(np.float32)
    return colour.XYZ_to_Lab(XYZ, _D65).astype(np.float32)


def samsung_thumbnail(img: np.ndarray, factor: int) -> np.ndarray:
    """Samsung P3 JPEG -> binned (in linear light) sRGB-encoded float, out of gamut clipped."""
    m = colour.matrix_RGB_to_RGB(
        colour.RGB_COLOURSPACES[SAMSUNG_SPACE], colour.RGB_COLOURSPACES["sRGB"]
    ).astype(np.float32)
    lin = bin_pixels(encoded_to_linear(img), factor) @ m.T
    return srgb_oetf(np.clip(lin, 0.0, 1.0)).astype(np.float32)


def match_size(samsung_lin: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    factor = samsung_lin.shape[0] // shape[0]
    out = bin_pixels(samsung_lin, factor)
    return out[: shape[0], : shape[1]]


def samsung_linear(samsung_jpeg: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Samsung JPEG as linear P3, binned (in linear light) to the size of our render."""
    return match_size(encoded_to_linear(samsung_jpeg), shape)


def compare(ours_encoded: np.ndarray, ours_space: str, samsung: np.ndarray) -> dict:
    """Both images in sensor orientation. Ours may be binned.

    `samsung` is either the 8-bit JPEG (binned here to match) or the output of samsung_linear.
    """
    ours_lin = encoded_to_linear(ours_encoded)
    if samsung.dtype == np.uint8:
        samsung = samsung_linear(samsung, ours_lin.shape[:2])
    sam_lin = samsung
    ours_lin = ours_lin[: sam_lin.shape[0], : sam_lin.shape[1]]

    lab_o = linear_to_lab(ours_lin, _SPACE_NAMES[ours_space])
    lab_s = linear_to_lab(sam_lin, SAMSUNG_SPACE)

    y_o = np.median(lab_o[..., 0])
    y_s = np.median(lab_s[..., 0])
    lum_o = float(np.median(colour.Lab_to_XYZ(lab_o, _D65)[..., 1]))
    lum_s = float(np.median(colour.Lab_to_XYZ(lab_s, _D65)[..., 1]))

    d_ab = np.hypot(lab_o[..., 1] - lab_s[..., 1], lab_o[..., 2] - lab_s[..., 2])
    de2000 = colour.delta_E(lab_o, lab_s, "CIE 2000")

    # Pixels Samsung rendered as near-neutral mid-tones: how neutral are they in ours?
    chroma_s = np.hypot(lab_s[..., 1], lab_s[..., 2])
    neutral = (chroma_s < 4.0) & (lab_s[..., 0] > 20.0) & (lab_s[..., 0] < 92.0)
    stats = {
        "median_L_ours": float(y_o),
        "median_L_samsung": float(y_s),
        "exposure_diff_ev": float(np.log2(max(lum_o, 1e-6) / max(lum_s, 1e-6))),
        "mean_dab": float(d_ab.mean()),
        "median_de2000": float(np.median(de2000)),
        "neutral_pct": 100.0 * float(neutral.mean()),
    }
    if neutral.any():
        stats["neutral_ab_ours"] = (
            float(lab_o[..., 1][neutral].mean()),
            float(lab_o[..., 2][neutral].mean()),
        )
        stats["neutral_ab_samsung"] = (
            float(lab_s[..., 1][neutral].mean()),
            float(lab_s[..., 2][neutral].mean()),
        )
    return stats
