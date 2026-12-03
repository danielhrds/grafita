"""Camera RGB to XYZ (D50) as defined by the DNG specification (1.7, chapter 6).

With two calibration illuminants, the matrices are interpolated linearly in inverse correlated
colour temperature. The white balance (AsShotNeutral) is given in camera space, so the scene
white chromaticity, and therefore the interpolation weight, has to be found iteratively.
"""

from dataclasses import dataclass

import colour
import numpy as np

from .spaces import D50_XY, XYZ_to_xy, bradford, xy_to_XYZ

# EXIF LightSource codes used by CalibrationIlluminant, mapped to CCT in kelvin.
ILLUMINANT_CCT = {
    17: 2856.0,  # Standard light A
    18: 4874.0,  # Standard light B
    19: 6774.0,  # Standard light C
    20: 5503.0,  # D55
    21: 6504.0,  # D65
    22: 7504.0,  # D75
    23: 5003.0,  # D50
    24: 3200.0,  # ISO studio tungsten
}


def xy_to_cct(xy: np.ndarray) -> tuple[float, float]:
    """Correlated colour temperature and Duv (Robertson 1968, same method as the DNG SDK)."""
    cct, duv = colour.temperature.uv_to_CCT(colour.xy_to_UCS_uv(xy), "Robertson 1968")
    return float(cct), float(duv)


@dataclass(frozen=True)
class CameraToXYZ:
    matrix: np.ndarray  # camera RGB (white-balanced to the neutral) -> XYZ D50, applied to raw
    white_xy: np.ndarray  # scene white chromaticity implied by AsShotNeutral
    cct: float
    duv: float
    weight: float  # weight of calibration illuminant 1 in the interpolation
    iterations: int


def _interp_weight(cct: float, cct1: float, cct2: float | None) -> float:
    if cct2 is None:
        return 1.0
    lo, hi = sorted((cct1, cct2))
    t = min(max(cct, lo), hi)
    w_hi = (1.0 / t - 1.0 / lo) / (1.0 / hi - 1.0 / lo)
    return w_hi if cct1 == hi else 1.0 - w_hi


def _lerp(m1: np.ndarray | None, m2: np.ndarray | None, w: float) -> np.ndarray | None:
    if m1 is None:
        return None
    if m2 is None:
        return m1
    return w * m1 + (1.0 - w) * m2


def camera_to_xyz(md, neutral: np.ndarray | None = None, max_iter: int = 50) -> CameraToXYZ:
    """Solve the DNG colour model for one image.

    `neutral` defaults to AsShotNeutral. The returned matrix maps the neutral camera value to the
    D50 white, i.e. it includes white balance.
    """
    neutral = np.asarray(md.as_shot_neutral if neutral is None else neutral, dtype=np.float64)
    ab = np.diag(md.analog_balance)
    cm1, cm2 = md.color_matrix
    fm1, fm2 = md.forward_matrix
    cc1, cc2 = md.camera_calibration
    ill1, ill2 = md.calibration_illuminant
    cct1 = ILLUMINANT_CCT[ill1]
    cct2 = ILLUMINANT_CCT[ill2] if (ill2 is not None and cm2 is not None) else None
    eye = np.eye(3)

    def xyz_to_camera(w: float) -> np.ndarray:
        cc = _lerp(cc1 if cc1 is not None else eye, cc2 if cc2 is not None else eye, w)
        return ab @ cc @ _lerp(cm1, cm2, w)

    xy = D50_XY.copy()
    w = 1.0
    iterations = 0
    for iterations in range(1, max_iter + 1):  # noqa: B007 (value kept after the loop)
        cct, _ = xy_to_cct(xy)
        w = _interp_weight(cct, cct1, cct2)
        XYZ = np.linalg.solve(xyz_to_camera(w), neutral)
        new_xy = XYZ_to_xy(XYZ)
        if np.max(np.abs(new_xy - xy)) < 1e-7:
            xy = new_xy
            break
        xy = new_xy
    cct, duv = xy_to_cct(xy)
    w = _interp_weight(cct, cct1, cct2)

    cc = _lerp(cc1 if cc1 is not None else eye, cc2 if cc2 is not None else eye, w)
    fm = _lerp(fm1, fm2, w)
    if fm is not None:
        abcc_inv = np.linalg.inv(ab @ cc)
        reference_neutral = abcc_inv @ neutral
        d = np.diag(1.0 / reference_neutral)
        matrix = fm @ d @ abcc_inv
    else:
        # ColorMatrix-only path: invert, then adapt the scene white to D50.
        matrix = bradford(xy, D50_XY) @ np.linalg.inv(xyz_to_camera(w))
        matrix = matrix / (matrix @ neutral)[1]
    return CameraToXYZ(matrix, xy, cct, duv, w, iterations)


TEMPERATURE_MIRED = 100.0  # wb_temperature = 1 shifts the rendered white by this many mired
TINT_DUV = 0.02  # wb_tint = 1 shifts the rendered white by this much Duv


def shift_white(xy: np.ndarray, temperature: float, tint: float) -> np.ndarray:
    """Moves a white chromaticity along the Planckian locus (temperature > 0: warmer, by
    TEMPERATURE_MIRED per unit) and across it (tint > 0: magenta, < 0: green, by TINT_DUV)."""
    if temperature == 0.0 and tint == 0.0:
        return np.asarray(xy, dtype=np.float64)
    cct, duv = xy_to_cct(np.asarray(xy, dtype=np.float64))
    cct = 1e6 / (1e6 / cct + TEMPERATURE_MIRED * temperature)
    uv = colour.temperature.CCT_to_uv(np.array([cct, duv - TINT_DUV * tint]), "Robertson 1968")
    return colour.UCS_uv_to_xy(uv)


def cct_to_xy(cct: float, duv: float = 0.0) -> np.ndarray:
    """Chromaticity of a white given by correlated colour temperature and Duv (Robertson 1968)."""
    uv = colour.temperature.CCT_to_uv(np.array([cct, duv]), "Robertson 1968")
    return np.asarray(colour.UCS_uv_to_xy(uv), dtype=np.float64)


def partial_adaptation(
    white_xy: np.ndarray,
    amount: float,
    temperature: float = 0.0,
    tint: float = 0.0,
    reference_xy: np.ndarray | None = None,
) -> np.ndarray:
    """XYZ D50 -> XYZ D50 matrix that brings back (1 - amount) of the scene illuminant colour,
    then shifts the rendered white by `temperature` and `tint` (see shift_white).

    amount = 1 keeps the full white balance (neutral surfaces render neutral); amount = 0 renders
    the light as the camera recorded it. Interpolation happens in xy between D50 and the scene
    white, then a Bradford transform moves D50 to that intermediate white.

    With `reference_xy`, the white balance neutralizes that fixed white instead of the camera's
    estimate: light of that colour renders neutral and every other light keeps its colour
    relative to it, whatever the camera picked for the frame. amount then blends between the
    fixed white (1) and the light as recorded (0).
    """
    if reference_xy is not None:
        ref = D50_XY + amount * (np.asarray(reference_xy) - D50_XY)
        m = bradford(ref, D50_XY) @ bradford(D50_XY, np.asarray(white_xy))
        m = bradford(D50_XY, shift_white(D50_XY, temperature, tint)) @ m
        return m / (m @ xy_to_XYZ(D50_XY))[1]
    if amount >= 1.0 and temperature == 0.0 and tint == 0.0:
        return np.eye(3)
    target = D50_XY + (1.0 - amount) * (np.asarray(white_xy) - D50_XY)
    target = shift_white(target, temperature, tint)
    m = bradford(D50_XY, target)
    # keep luminance of the white unchanged
    return m / (m @ xy_to_XYZ(D50_XY))[1]
