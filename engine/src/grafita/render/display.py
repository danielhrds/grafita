"""Display transforms: scene-referred ACEScg to display-encoded RGB in the output space.

Each transform is one way of mapping unbounded scene light into a display cube:

- ``reference``: the neutral hyperbolic curve applied per channel in the output primaries.
  Saturated highlights shift hue and lose purity on their own (channels clip one by one).
- ``chroma``: the same curve applied to a norm of the pixel, with the pixel's RGB ratios kept;
  purity is rolled off towards white as brightness approaches display white, and colours
  outside the output gamut are desaturated towards neutral smoothly. Hue stays put. Optional
  global purity, per-hue purity, tone and hue rotation at six anchors, a paper white below
  display white and colour offsets for shadows and highlights (split toning).
- ``agx``: per-channel sigmoid in log2 space between two primaries matrices. The first mixes
  the channels (desaturates) so that bright saturated colours travel towards white instead of
  skewing; the second restores part of the purity afterwards.
- ``aces2``: the ACES 2 output transform through OpenColorIO (optional dependency), as an
  external reference.
- ``lut``: a 3D table from exposed scene-linear ACEScg to sRGB-encoded output (``lut_file``,
  see ``lut``), for looks measured from another renderer. Light spill, when enabled, runs
  before the table; the hue and chroma of very saturated lights can be restored after it
  (``lights``).

All take the same exposed scene-linear input, so differences come from the transform alone.
Halation (``halation``) acts on that input first, as light on film does, before anything
compresses it. Local highlight compression (``highlights``) runs on that input when enabled;
the finishing adjustments (``finish``) and grain run on the output of any of them.
"""

from functools import cache

import colour
import numpy as np

from ..color.spaces import (
    OUTPUT_SPACE_NAMES,
    OUTPUT_SPACES,
    linear_to_oklab,
    oklab_to_linear,
    srgb_oetf,
)
from .couplers import apply_couplers
from .finish import finish
from .glow import light_spill
from .grain import add_grain
from .halation import apply_halation
from .streaks import active as streaks_active
from .streaks import apply_streaks, streak_field
from .highlights import compress_highlights
from .lights import restore_light_colour
from .lut import apply_lut, load_lut
from .params import HUES
from .pixels import apply_matrix
from .tone import SCENE_GREY, ToneCurve


def display_transform(ws: np.ndarray, params) -> tuple[np.ndarray, dict[str, float]]:
    """`ws` is exposed scene-linear ACEScg (H, W, 3). Returns encoded RGB in [0, 1] and stats."""
    fn = {"reference": _reference, "chroma": _chroma, "agx": _agx, "aces2": _aces2, "lut": _lut}
    # streaks are drawn from the light before halation and added after it
    field = streak_field(ws, _ACESCG_Y, params) if streaks_active(params) else None
    ws = apply_streaks(apply_halation(ws, params), _ACESCG_Y, params, field)
    ws = compress_highlights(ws, _ACESCG_Y, params)
    out, stats = fn[params.display_transform](ws, params)
    return add_grain(finish(out, params), params), stats


def _curve(params) -> ToneCurve:
    return ToneCurve(params.contrast, params.toe, params.mid_grey_out, params.white_ev)


def _oog_pct(rgb: np.ndarray) -> float:
    return 100.0 * float((rgb < 0.0).any(axis=-1).mean())


def _reference(ws, params):
    rgb = apply_matrix(ws, OUTPUT_SPACES[params.output_space])
    oog = _oog_pct(rgb)
    rgb = _curve(params)(rgb)
    return srgb_oetf(rgb).astype(np.float32), {"out_of_gamut_pct": oog}


def _compress_low(r: np.ndarray, threshold: float) -> np.ndarray:
    """Ratios below `threshold` approach 0 asymptotically instead of going negative."""
    if threshold <= 0.0:
        return np.maximum(r, 0.0)
    d = np.maximum(threshold - r, 0.0)
    return np.where(r < threshold, threshold - d / (1.0 + d / threshold), r)


def hue_weights(ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel weights of the six hue anchors (red, yellow, green, cyan, blue, magenta at
    0, 60, ..., 300 degrees of an RGB opponent hue) and a 0..1 saturation weight. Weights are
    raised cosines 120 degrees wide, so they sum to 1 and vary smoothly with hue."""
    r, g, b = ratio[..., 0], ratio[..., 1], ratio[..., 2]
    a = r - 0.5 * (g + b)
    c = np.float32(np.sqrt(3.0) / 2.0) * (g - b)
    # only the two anchors either side of the hue are non-zero: cos^2 and sin^2 of the
    # position between them
    u = np.mod(np.arctan2(c, a) * np.float32(3.0 / np.pi), np.float32(6.0))
    i = np.floor(u)
    near = np.cos((u - i) * np.float32(np.pi / 2.0)) ** 2
    i = i.astype(np.intp) % 6
    w = np.zeros(ratio.shape[:-1] + (6,), np.float32)
    np.put_along_axis(w, i[..., None], near[..., None], axis=-1)
    np.put_along_axis(w, ((i + 1) % 6)[..., None], (1.0 - near)[..., None], axis=-1)
    sat = np.hypot(a, c) / np.maximum(ratio.mean(axis=-1), 1e-6)
    return w, np.clip(sat, 0.0, 1.0).astype(np.float32)


def _hue_params(params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sat = np.array([getattr(params, f"hue_sat_{h}") for h in HUES], np.float32)
    light = np.array([getattr(params, f"hue_light_{h}") for h in HUES], np.float32)
    shift = np.array([getattr(params, f"hue_shift_{h}") for h in HUES], np.float32)
    return sat, light, np.radians(shift)


def rotate_hue(ratio: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotates RGB about the neutral axis by `angle` radians (per pixel). Positive angles move
    red towards yellow, yellow towards green and so on. Neutral and the RMS of the channels are
    unchanged, so only the hue moves."""
    r, g, b = ratio[..., 0], ratio[..., 1], ratio[..., 2]
    cos, sin = np.cos(angle), np.sin(angle)
    k = 1.0 / np.sqrt(3.0)
    along = (r + g + b) / 3.0 * (1.0 - cos)
    return np.stack(
        [
            r * cos + k * (b - g) * sin + along,
            g * cos + k * (r - b) * sin + along,
            b * cos + k * (g - r) * sin + along,
        ],
        axis=-1,
    )


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    s = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def split_tone(
    lin: np.ndarray, output_space: str, shadow, highlight, amount: np.ndarray | None = None
) -> np.ndarray:
    """Adds fixed Oklab (a, b) offsets to shadows and highlights of display-linear RGB.
    Shadows are L 0.05..0.6 (fading in from black, out by mid tones), highlights L 0.55..0.85
    and above. Offsets are in Oklab units x100. amount (0..1 per pixel) scales both."""
    lab = linear_to_oklab(lin, output_space)
    lum = lab[..., 0]
    w_sh = _smoothstep(0.05, 0.2, lum) * (1.0 - _smoothstep(0.35, 0.6, lum))
    w_hi = _smoothstep(0.55, 0.85, lum)
    if amount is not None:
        w_sh, w_hi = w_sh * amount, w_hi * amount
    for i in (0, 1):
        lab[..., 1 + i] += (shadow[i] * w_sh + highlight[i] * w_hi) / 100.0
    return oklab_to_linear(lab, output_space)


def _desaturate_into_gamut(ratio: np.ndarray, threshold: float) -> np.ndarray:
    """Moves ratios (neutral = 1) straight towards neutral until the smallest channel is the
    smoothly compressed version of itself. All channels move together, so the hue is kept;
    lifting only the negative channel would bend it (a deep red turns orange)."""
    m = ratio.min(axis=-1, keepdims=True)
    target = _compress_low(m, threshold)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(m < target, (1.0 - target) / (1.0 - m), 1.0)
    return 1.0 + (ratio - 1.0) * np.nan_to_num(s, nan=1.0)


def _fit_highlights(
    out: np.ndarray, output_space: str, white: float, white_range: float = 0.0
) -> np.ndarray:
    """Colours with a channel above 1 are either scaled down whole (hue and purity kept, but
    darker) or pulled towards the grey of equal luminance (brightness kept, purity lost, so
    the brightest part of a coloured light reads as a white core). `white` blends the two;
    with `white_range` > 0 the blend grows with the excess, reaching `white` when the largest
    channel is 1 + `white_range`, so colours just past the display edge stay coloured."""
    hi = np.maximum(out.max(axis=-1, keepdims=True), 1.0)
    dark = out / hi
    if white <= 0.0:
        return dark
    y_row = colour.RGB_COLOURSPACES[_OUT_NAMES[output_space]].matrix_RGB_to_XYZ[1]
    lum = np.minimum(out @ y_row.astype(np.float32), 1.0)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(hi > 1.0, (1.0 - lum) / (hi - lum), 1.0)
    bright = lum + (out - lum) * np.nan_to_num(np.clip(s, 0.0, 1.0))
    if white_range > 0.0:
        white = white * np.clip((hi - 1.0) / white_range, 0.0, 1.0)
    return dark + (bright - dark) * white


def shadow_lift(norm: np.ndarray, curve: ToneCurve, params) -> np.ndarray:
    """Per-pixel tone gain that raises the darkest tenth of the image to `shadow_floor_l`
    (display Oklab L of a neutral) when it falls below it. The gain is 2^(lift / (1 + (x/p)^2))
    with p at `shadow_lift_pivot_ev`: full in deep shadows, half at the pivot, gone a couple of
    stops above it. x * gain stays increasing for lifts below 2 / ln 2 ~ 2.9 EV. Images whose
    shadows are already above the floor are left alone."""
    step = max(1, int(np.sqrt(norm.size / 250_000)))
    x10 = float(np.percentile(norm[::step, ::step], 10))
    target = params.shadow_floor_l**3 / params.display_white
    if x10 <= 0.0 or float(curve(np.array([x10]))[0]) >= target:
        return np.float32(1.0)
    lo, hi = np.log2(x10), np.log2(curve.white_scene)
    for _ in range(40):  # invert the curve at the target
        mid = 0.5 * (lo + hi)
        if float(curve(np.array([2.0**mid]))[0]) < target:
            lo = mid
        else:
            hi = mid
    pivot = SCENE_GREY * 2.0**params.shadow_lift_pivot_ev
    lift = (0.5 * (lo + hi) - np.log2(x10)) * (1.0 + (x10 / pivot) ** 2)
    lift = params.shadow_lift_auto * min(lift, params.shadow_lift_max_ev)
    return np.exp2(lift / (1.0 + (norm / pivot) ** 2)).astype(np.float32)


def scene_cast(ratio: np.ndarray) -> np.ndarray:
    """Median colour ratio of the frame, scaled to unit RMS: the colour of the light that
    covers the whole scene."""
    step = max(1, int(np.sqrt(ratio[..., 0].size / 250_000)))
    cast = np.median(ratio[::step, ::step].reshape(-1, 3), axis=0)
    cast = np.maximum(cast, 1e-3)
    return (cast / np.sqrt(np.mean(cast**2))).astype(np.float32)


def vibrance(ratio: np.ndarray, amount: float, cast_weight: float = 0.0) -> np.ndarray:
    """Purity gain 1 + amount * (1 - s)^2 for saturation weight s: faint colour casts gain
    the most, saturated colours almost nothing. The new purity s * gain keeps increasing with
    s for amounts below 3, so the order of saturations is kept.

    With cast_weight 1 purity is measured from the scene cast instead of from neutral: a
    surface the colour of the overall light stays as it is, and only colours that differ
    from it (a lamp tinting a wall under a different light) are pushed."""
    cast = scene_cast(ratio) ** np.float32(cast_weight) if cast_weight > 0.0 else None
    rel = ratio / cast if cast is not None else ratio
    _, sat = hue_weights(rel)
    gain = 1.0 + np.float32(amount) * (1.0 - sat) ** 2
    rel = 1.0 + (rel - 1.0) * gain[..., None]
    return rel * cast if cast is not None else rel


def film_vibrance(rgb: np.ndarray, amount: float, cast_weight: float) -> np.ndarray:
    """[`vibrance`] on scene-linear RGB before the film table: colour ratios to the RMS of the
    channels get the purity gain, and the RMS (the brightness) is kept."""
    norm = np.sqrt(np.mean(np.maximum(rgb, 0.0) ** 2, axis=-1, keepdims=True))
    norm = np.maximum(norm, np.float32(1e-10))
    return (vibrance(rgb / norm, amount, cast_weight) * norm).astype(np.float32)


def _chroma(ws, params):
    rgb = apply_matrix(ws, OUTPUT_SPACES[params.output_space])
    oog = _oog_pct(rgb)
    if params.glow_tint > 0.0 or params.glow_bloom > 0.0 or params.scene_neutralize > 0.0:
        y_row = colour.RGB_COLOURSPACES[_OUT_NAMES[params.output_space]].matrix_RGB_to_XYZ[1]
        rgb = light_spill(rgb, y_row, params)
    pos = np.maximum(rgb, 0.0)
    norm = np.maximum(np.sqrt(np.mean(pos**2, axis=-1, keepdims=True)), 1e-10)
    ratio = _desaturate_into_gamut(rgb / norm, params.gamut_threshold)
    w = params.chroma_norm_luminance
    if w > 0.0:
        # same pixel, measured by luminance instead: ratios rescaled so neutral stays at 1
        y_row = colour.RGB_COLOURSPACES[_OUT_NAMES[params.output_space]].matrix_RGB_to_XYZ[1]
        lum = np.maximum(pos @ y_row.astype(np.float32), 1e-10)[..., None]
        scale = (lum / norm) ** w
        norm = norm * scale
        ratio = ratio / scale
    if params.chroma_saturation != 1.0:
        ratio = 1.0 + (ratio - 1.0) * params.chroma_saturation
        ratio = _desaturate_into_gamut(ratio, params.gamut_threshold)
    if params.chroma_vibrance > 0.0:
        ratio = vibrance(ratio, params.chroma_vibrance, params.chroma_vibrance_cast)
        ratio = _desaturate_into_gamut(ratio, params.gamut_threshold)
    sat_gain, light_ev, shift = _hue_params(params)
    if np.any(sat_gain != 1.0) or np.any(light_ev != 0.0) or np.any(shift != 0.0):
        w, sat = hue_weights(ratio)
        if np.any(shift != 0.0):
            ratio = rotate_hue(ratio, w @ shift)
        ratio = 1.0 + (ratio - 1.0) * (w @ sat_gain)[..., None]
        ratio = _desaturate_into_gamut(ratio, params.gamut_threshold)
        norm = norm * np.exp2((w @ light_ev) * sat)[..., None]
    shadow = (params.shadow_tint_a, params.shadow_tint_b)
    highlight = (params.highlight_tint_a, params.highlight_tint_b)
    tone_amount = None
    if (any(shadow) or any(highlight)) and params.split_tone_protect > 0.0:
        # a coloured light whitened by the curve would take the tint as its own hue (a red
        # tail light turning orange under warm highlights): tint by how neutral the scene is
        _, scene_sat = hue_weights(ratio)
        tone_amount = 1.0 - np.float32(params.split_tone_protect) * scene_sat
    curve = _curve(params)
    if params.shadow_lift_auto > 0.0:
        norm = norm * shadow_lift(norm, curve, params)
    t = curve(norm)
    # purity falls towards white as the tone approaches display white
    keep = 1.0 - params.chroma_path_strength * t**params.chroma_path_power
    ratio = 1.0 + (ratio - 1.0) * keep
    out = t * ratio
    out = _fit_highlights(
        out, params.output_space, params.chroma_highlight_white, params.chroma_highlight_range
    )
    out = out * params.display_white
    if any(shadow) or any(highlight):
        out = split_tone(out, params.output_space, shadow, highlight, tone_amount)
    return srgb_oetf(np.clip(out, 0.0, 1.0)).astype(np.float32), {"out_of_gamut_pct": oog}


_REC2020 = colour.RGB_COLOURSPACES["ITU-R BT.2020"]


def _scaled_primaries_matrix(amount: float) -> np.ndarray:
    """Rec.2020 RGB -> RGB on primaries pushed away from (amount > 0) the white point by
    `amount` (relative distance in xy). Expressing colours on wider primaries mixes the
    channels, i.e. desaturates them."""
    w = np.asarray(_REC2020.whitepoint)
    prim = w + (np.asarray(_REC2020.primaries) - w) * (1.0 + amount)
    wide = colour.RGB_Colourspace("wide", prim, w, use_derived_matrix_RGB_to_XYZ=True)
    return wide.matrix_XYZ_to_RGB @ _REC2020.matrix_RGB_to_XYZ


@cache
def _agx_matrices(inset: float, outset: float, output_space: str):
    acescg_to_2020 = colour.matrix_RGB_to_RGB(
        colour.RGB_COLOURSPACES["ACEScg"], _REC2020, "Bradford"
    )
    to_inset = _scaled_primaries_matrix(inset) @ acescg_to_2020
    from_inset = np.linalg.inv(_scaled_primaries_matrix(outset))
    out_name = _OUT_NAMES[output_space]
    to_out = colour.matrix_RGB_to_RGB(_REC2020, colour.RGB_COLOURSPACES[out_name], "Bradford")
    return to_inset, to_out @ from_inset


DISPLAY_GAMMA = 2.4
_OUT_NAMES = OUTPUT_SPACE_NAMES


def fit_to_gamut(lin: np.ndarray, output_space: str, threshold: float) -> np.ndarray:
    """Brings colours into [0, 1] without hard edges. Channels are taken as ratios to the
    pixel's luminance; ratios below `threshold` are compressed so they approach 0 smoothly
    (a hard clip leaves a visible kink where a channel crosses zero). What still exceeds 1 is
    pulled towards the grey of equal luminance. Hue and luminance are kept."""
    y_row = colour.RGB_COLOURSPACES[_OUT_NAMES[output_space]].matrix_RGB_to_XYZ[1]
    lum = np.maximum(lin @ y_row.astype(np.float32), 1e-10)[..., None]
    lin = _compress_low(lin / lum, threshold) * lum
    lum = np.minimum(lum, 1.0)
    hi = lin.max(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(hi > 1.0, (1.0 - lum) / (hi - lum), 1.0)
    s = np.nan_to_num(np.clip(s, 0.0, 1.0))
    return np.clip(lum + (lin - lum) * s, 0.0, 1.0)


def agx_sigmoid(x, x0, y0, slope, toe_power, shoulder_power):
    """Sigmoid through (x0, y0) with the given slope, approaching 0 and 1 asymptotically.
    Toe and shoulder powers control how quickly each end bends."""
    d = (x - x0) * slope
    above = d > 0.0
    limit = np.where(above, 1.0 - y0, y0)
    p = np.where(above, shoulder_power, toe_power)
    return y0 + d / (1.0 + np.abs(d / limit) ** p) ** (1.0 / p)


@cache
def agx_curve_coeffs(x0, target, slope, toe_power, shoulder_power) -> tuple[float, float, float]:
    """(y0, y_at_0, y_at_1) such that the sigmoid rescaled to span [0, 1] over x in [0, 1]
    passes through (x0, target). Rescaling moves the mid point, so y0 is found iteratively."""
    y0 = target
    for _ in range(50):
        lo, hi = (float(agx_sigmoid(v, x0, y0, slope, toe_power, shoulder_power)) for v in (0, 1))
        y0 = float(np.clip(y0 + target - (y0 - lo) / (hi - lo), 1e-4, 1 - 1e-4))
    lo, hi = (float(agx_sigmoid(v, x0, y0, slope, toe_power, shoulder_power)) for v in (0, 1))
    return y0, lo, hi


def _agx(ws, params):
    to_inset, from_inset = _agx_matrices(params.agx_inset, params.agx_outset, params.output_space)
    rgb = apply_matrix(ws, to_inset)
    oog = _oog_pct(rgb)
    lo, hi = params.agx_min_ev, params.white_ev
    x = (np.log2(np.maximum(rgb, 1e-10) / SCENE_GREY) - lo) / (hi - lo)
    x = np.clip(x, 0.0, 1.0)
    x0 = -lo / (hi - lo)
    shape = (params.agx_slope, params.agx_toe_power, params.agx_shoulder_power)
    y0, y_lo, y_hi = agx_curve_coeffs(x0, params.mid_grey_out ** (1.0 / DISPLAY_GAMMA), *shape)
    y = (agx_sigmoid(x, x0, y0, *shape) - y_lo) / (y_hi - y_lo)
    lin = fit_to_gamut(
        apply_matrix(y.astype(np.float32) ** DISPLAY_GAMMA, from_inset),
        params.output_space,
        params.gamut_threshold,
    )
    return srgb_oetf(np.clip(lin, 0.0, 1.0)).astype(np.float32), {"out_of_gamut_pct": oog}


ACES_VIEWS = {
    "srgb": ("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)"),
    "display-p3": ("Display P3 - Display", "ACES 2.0 - SDR 100 nits (P3 D65)"),
}


@cache
def _aces_processor(output_space: str):
    try:
        import PyOpenColorIO as ocio
    except ImportError as e:
        raise RuntimeError("aces2 needs OpenColorIO: uv sync --extra study") from e
    cfg = ocio.Config.CreateFromBuiltinConfig("ocio://studio-config-latest")
    display, view = ACES_VIEWS[output_space]
    proc = cfg.getProcessor("ACEScg", display, view, ocio.TRANSFORM_DIR_FORWARD)
    return proc.getDefaultCPUProcessor()


def _aces2(ws, params):
    out = np.ascontiguousarray(ws, dtype=np.float32).copy()
    _aces_processor(params.output_space).applyRGB(out)
    return np.clip(out, 0.0, 1.0), {"out_of_gamut_pct": float("nan")}


_ACESCG_Y = colour.RGB_COLOURSPACES["ACEScg"].matrix_RGB_to_XYZ[1].astype(np.float32)


def _lut(ws, params):
    if params.output_space != "srgb":
        raise ValueError('display_transform "lut" tables are encoded for sRGB output')
    rgb = ws
    if params.glow_tint > 0.0 or params.glow_bloom > 0.0 or params.scene_neutralize > 0.0:
        rgb = light_spill(rgb, _ACESCG_Y, params)
    if params.chroma_vibrance > 0.0:
        rgb = film_vibrance(rgb, params.chroma_vibrance, params.chroma_vibrance_cast)
    rgb = apply_couplers(rgb, params)
    lut = load_lut(params.lut_file)
    out = apply_lut(rgb, lut)
    out = restore_light_colour(np.clip(out, 0.0, 1.0), rgb, params, lut, _ACESCG_Y)
    return np.clip(out, 0.0, 1.0, out=out), {"out_of_gamut_pct": float("nan")}
