"""Reference render: WB -> interpolated ForwardMatrix -> ACEScg -> neutral curve -> display.

This is the correctness baseline the look will be built on and compared against, not the look.
The tone curve is applied per channel in the output primaries, so it can never push a channel
above display white; colours outside the output gamut are clipped at zero and counted.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from ..color.dng_matrix import CameraToXYZ, camera_to_xyz, partial_adaptation
from ..color.spaces import OUTPUT_SPACES, XYZ_D50_TO_ACESCG, srgb_oetf
from ..dng.reader import DngImage
from .params import RenderParams
from .tone import ToneCurve


@dataclass
class RenderResult:
    image: np.ndarray  # display-encoded RGB in [0, 1], float32, sensor orientation
    camera: CameraToXYZ
    exposure_scale: float
    stats: dict[str, float] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def bin_pixels(x: np.ndarray, factor: int) -> np.ndarray:
    """Box average over factor x factor blocks. Valid on linear data only."""
    if factor <= 1:
        return x
    h, w, c = x.shape
    h2, w2 = h // factor, w // factor
    x = x[: h2 * factor, : w2 * factor]
    return x.reshape(h2, factor, w2, factor, c).mean(axis=(1, 3), dtype=np.float32)


def apply_matrix(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    h, w, _ = x.shape
    return (x.reshape(-1, 3) @ m.T.astype(np.float32)).reshape(h, w, 3)


def camera_to_acescg(img: DngImage, params: RenderParams) -> tuple[np.ndarray, CameraToXYZ]:
    cam = camera_to_xyz(img.metadata)
    m = XYZ_D50_TO_ACESCG @ partial_adaptation(cam.white_xy, params.wb_adaptation) @ cam.matrix
    return m, cam


def scene_linear(img: DngImage, params: RenderParams, bin_factor: int = 1) -> np.ndarray:
    """Scene-referred ACEScg, exposure applied (BaselineExposure + exposure_ev)."""
    m, _ = camera_to_acescg(img, params)
    scale = 2.0 ** (img.metadata.baseline_exposure + params.exposure_ev)
    return apply_matrix(bin_pixels(img.linear(), bin_factor), m * scale)


def render(img: DngImage, params: RenderParams, bin_factor: int = 1) -> RenderResult:
    timings = {}
    t0 = time.perf_counter()
    md = img.metadata

    clipped = (img.raw >= md.white_level.astype(img.raw.dtype)).any(axis=-1)
    raw_clipped_pct = 100.0 * float(clipped.mean())

    lin = bin_pixels(img.linear(), bin_factor)
    timings["normalize"] = time.perf_counter() - t0

    t = time.perf_counter()
    to_ws, cam = camera_to_acescg(img, params)
    scale = 2.0 ** (md.baseline_exposure + params.exposure_ev)
    # camera -> ACEScg -> output primaries folded into one matrix: all steps are linear.
    m = OUTPUT_SPACES[params.output_space] @ to_ws * scale
    rgb = apply_matrix(lin, m)
    del lin
    timings["color"] = time.perf_counter() - t

    t = time.perf_counter()
    oog = (rgb < 0.0).any(axis=-1)
    oog_pct = 100.0 * float(oog.mean())
    curve = ToneCurve(params.contrast, params.toe, params.mid_grey_out, params.white_ev)
    rgb = curve(rgb)
    timings["tone"] = time.perf_counter() - t

    t = time.perf_counter()
    out = srgb_oetf(rgb).astype(np.float32)
    timings["encode"] = time.perf_counter() - t
    timings["total"] = time.perf_counter() - t0

    stats = {
        "raw_clipped_pct": raw_clipped_pct,
        "out_of_gamut_pct": oog_pct,
        "display_white_pct": 100.0 * float((out >= 254.5 / 255.0).any(axis=-1).mean()),
        "scene_max": float(img.raw.max() / md.white_level.max() * scale),
        "white_scene": curve.white_scene,
    }
    return RenderResult(out, cam, scale, stats, timings)
