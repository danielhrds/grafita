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
from .defects import remove_hot_pixels
from .exposure import AutoExposure, auto_exposure
from .params import RenderParams
from .pixels import apply_matrix, bin_pixels
from .tone import ToneCurve


@dataclass
class RenderResult:
    image: np.ndarray  # display-encoded RGB in [0, 1], float32, sensor orientation
    camera: CameraToXYZ
    exposure_scale: float
    stats: dict[str, float] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)


def camera_to_acescg(img: DngImage, params: RenderParams) -> tuple[np.ndarray, CameraToXYZ]:
    cam = camera_to_xyz(img.metadata)
    m = XYZ_D50_TO_ACESCG @ partial_adaptation(cam.white_xy, params.wb_adaptation) @ cam.matrix
    return m, cam


def camera_linear(
    img: DngImage, params: RenderParams, bin_factor: int = 1
) -> tuple[np.ndarray, int]:
    """Normalized camera RGB with hot pixels repaired (long exposures only), then binned."""
    lin = img.linear()
    hot = 0
    if (
        params.hot_pixel_sigma > 0
        and (img.metadata.exposure_time or 0.0) >= params.hot_pixel_min_exposure_s
    ):
        hot = remove_hot_pixels(lin, params.hot_pixel_sigma, params.hot_pixel_ratio)
    return bin_pixels(lin, bin_factor), hot


def exposure(
    lin: np.ndarray, img: DngImage, cam: CameraToXYZ, params: RenderParams
) -> tuple[float, AutoExposure]:
    """Linear gain from camera RGB to scene-referred values: BaselineExposure, auto exposure
    and the manual compensation."""
    baseline = 2.0**img.metadata.baseline_exposure
    auto = auto_exposure(lin, cam.matrix[1], baseline, params)
    return baseline * 2.0 ** (auto.ev + params.exposure_ev), auto


def scene_linear(img: DngImage, params: RenderParams, bin_factor: int = 1) -> np.ndarray:
    """Scene-referred ACEScg with exposure applied."""
    m, cam = camera_to_acescg(img, params)
    lin, _ = camera_linear(img, params, bin_factor)
    scale, _ = exposure(lin, img, cam, params)
    return apply_matrix(lin, m * scale)


def render(img: DngImage, params: RenderParams, bin_factor: int = 1) -> RenderResult:
    timings = {}
    t0 = time.perf_counter()
    md = img.metadata

    clipped = (img.raw >= md.white_level.astype(img.raw.dtype)).any(axis=-1)
    raw_clipped_pct = 100.0 * float(clipped.mean())

    lin, hot = camera_linear(img, params, bin_factor)
    timings["normalize"] = time.perf_counter() - t0

    t = time.perf_counter()
    to_ws, cam = camera_to_acescg(img, params)
    scale, auto = exposure(lin, img, cam, params)
    timings["exposure"] = time.perf_counter() - t

    t = time.perf_counter()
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
        "auto_ev": auto.ev,
        "auto_raw_ev": auto.raw_ev,
        "hot_pixels": float(hot),
    }
    return RenderResult(out, cam, scale, stats, timings)
