"""Automatic scene exposure.

The anchor is a blend, in log2, of the 99th percentile and the log-average of scene luminance:

    anchor = (1 - w) * log2(mean(log Y)) + w * log2(p99(Y))

and the exposure moves the anchor to `auto_key`. Anchoring mostly on the highlights keeps bright
scenes from clipping and lifts flat, dark-looking files; the log-average term stops a few small
light sources from dictating the whole exposure. The correction is limited to
[-auto_max_cut_ev, +auto_max_boost_ev] so that scenes that are really dark stay dark.
"""

from dataclasses import dataclass

import numpy as np

from .pixels import bin_pixels

STAT_WIDTH = 1000  # luminance statistics are taken on an image about this wide
HIGH_PERCENTILE = 99.0


@dataclass(frozen=True)
class AutoExposure:
    ev: float  # correction applied on top of BaselineExposure (already scaled by strength)
    raw_ev: float  # unclamped correction before strength
    anchor: float  # anchor luminance before the correction


def luminance(lin: np.ndarray, y_row: np.ndarray) -> np.ndarray:
    """Relative luminance (CIE Y) of camera RGB, given the Y row of the camera-to-XYZ matrix."""
    return lin.reshape(-1, 3) @ np.asarray(y_row, dtype=np.float32)


def anchor_luminance(y: np.ndarray, highlight_weight: float) -> float:
    y = np.maximum(y, 1e-7)
    log_avg = float(np.mean(np.log2(y)))
    high = float(np.log2(np.percentile(y, HIGH_PERCENTILE)))
    return 2.0 ** ((1.0 - highlight_weight) * log_avg + highlight_weight * high)


def auto_exposure(
    lin: np.ndarray, y_row: np.ndarray, baseline_scale: float, params
) -> AutoExposure:
    """`lin` is normalized camera RGB at any size; `baseline_scale` is 2**BaselineExposure."""
    if params.auto_exposure == 0.0:
        return AutoExposure(0.0, 0.0, float("nan"))
    small = bin_pixels(lin, max(1, lin.shape[1] // STAT_WIDTH))
    anchor = anchor_luminance(
        luminance(small, y_row) * baseline_scale, params.auto_highlight_weight
    )
    raw_ev = float(np.log2(params.auto_key / anchor))
    ev = float(np.clip(raw_ev, -params.auto_max_cut_ev, params.auto_max_boost_ev))
    return AutoExposure(ev * params.auto_exposure, raw_ev, anchor)
