from dataclasses import replace

import colour
import numpy as np
import pytest

from grafita.color.spaces import srgb_eotf
from grafita.render.display import display_transform
from grafita.render.params import RenderParams

try:
    import PyOpenColorIO  # noqa: F401

    HAS_OCIO = True
except ImportError:
    HAS_OCIO = False

OWN = ["reference", "chroma", "agx"]
ALL = OWN + [pytest.param("aces2", marks=pytest.mark.skipif(not HAS_OCIO, reason="no OCIO"))]

EV = np.arange(-12.0, 10.5, 0.5)
GREY = (0.18 * 2.0**EV)[None, :, None] * np.ones(3, dtype=np.float32)


def _run(name, x, **kw):
    out, stats = display_transform(
        x.astype(np.float32), replace(RenderParams(), display_transform=name, **kw)
    )
    return out, stats


@pytest.mark.parametrize("name", ALL)
def test_grey_ramp_is_neutral_monotonic_and_bounded(name):
    out, _ = _run(name, GREY)
    assert np.ptp(out, axis=-1).max() < 1e-3
    g = out[0, :, 1]
    assert np.all(np.diff(g) >= -1e-6)
    assert g.min() >= 0.0 and g.max() <= 1.0


@pytest.mark.parametrize("name", OWN)
def test_own_transforms_share_mid_grey_and_white(name):
    p = RenderParams()
    x = np.array([[[0.18] * 3, [0.18 * 2.0**p.white_ev] * 3]])
    out, _ = _run(name, x)
    assert srgb_eotf(out[0, 0, 1]) == pytest.approx(p.mid_grey_out, abs=2e-3)
    assert out[0, 1, 1] == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("name", ALL)
def test_saturated_colours_stay_in_range(name):
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, (32, 32, 3)) ** 4 * 0.18 * 2.0 ** rng.uniform(-6, 9, (32, 32, 1))
    out, _ = _run(name, x)
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0


def _oklab_hue(encoded):
    xyz = colour.RGB_to_XYZ(srgb_eotf(encoded), colour.RGB_COLOURSPACES["sRGB"])
    lab = colour.XYZ_to_Oklab(xyz)
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))


def test_chroma_skews_hue_less_than_per_channel_curve():
    """Per-channel curves turn a bright orange yellow; the chroma transform desaturates it
    towards white but keeps its hue angle (Oklab) close to the mid-grey-level one."""
    orange = np.array([1.0, 0.45, 0.05])
    x = np.stack([orange * 0.18, orange * 0.18 * 16])[None]

    def skew(name):
        h = _oklab_hue(_run(name, x)[0][0])
        return abs(h[1] - h[0])

    assert skew("reference") > 8.0
    assert skew("chroma") < 0.5 * skew("reference")


def test_rejects_unknown_transform():
    with pytest.raises(ValueError):
        RenderParams(display_transform="filmic")


def test_hue_weights_partition_and_anchor():
    from grafita.render.display import hue_weights

    rng = np.random.default_rng(1)
    ratio = rng.uniform(0.0, 2.0, (64, 3)).astype(np.float32)
    w, sat = hue_weights(ratio)
    assert np.allclose(w.sum(-1), 1.0, atol=1e-5)
    assert ((sat >= 0) & (sat <= 1)).all()
    w, _ = hue_weights(np.array([[1.8, 0.6, 0.6]], np.float32))
    assert w[0, 0] == pytest.approx(1.0)


def test_hue_adjustments_leave_neutrals_alone():
    kw = {"hue_sat_red": 1.5, "hue_light_green": 0.5, "hue_sat_blue": 0.5}
    a, _ = _run("chroma", GREY)
    b, _ = _run("chroma", GREY, **kw)
    assert np.abs(a - b).max() < 1e-5


def test_hue_saturation_gain_raises_purity_of_its_hue_only():
    red = np.array([[[0.3, 0.12, 0.1], [0.12, 0.1, 0.3]]]) * 0.6
    base, _ = _run("chroma", red)
    more, _ = _run("chroma", red, hue_sat_red=1.5)
    assert np.ptp(more[0, 0]) > np.ptp(base[0, 0]) + 0.02
    assert np.abs(more[0, 1] - base[0, 1]).max() < 1e-4


def test_out_of_gamut_red_keeps_its_hue():
    """A red beyond the output gamut (negative green and blue) is desaturated towards neutral,
    not bent towards orange by lifting the negative channel alone."""
    deep = np.array([2.0, -0.3, 0.0]) * 0.18
    inside = 0.4 * deep + 0.6 * deep.mean()  # mixed with grey: same hue line, in gamut
    out, _ = _run("chroma", np.stack([deep, inside])[None], chroma_path_strength=0.0)
    h = _oklab_hue(out[0])
    assert abs(h[0] - h[1]) < 2.0


def test_bright_saturated_light_gets_a_white_core():
    """A strong blue light far beyond display range turns near white when brightness is kept,
    and stays blue (but darker) when colour is kept."""
    blue = np.array([[[0.2, 0.2, 3.8]]]) * 0.18 * 2.0**4.8 / 0.95
    keep_colour, _ = _run("chroma", blue, chroma_norm_luminance=1.0)
    white_core, _ = _run("chroma", blue, chroma_norm_luminance=1.0, chroma_highlight_white=1.0)
    assert np.ptp(white_core[0, 0]) < 0.5 * np.ptp(keep_colour[0, 0])
    assert white_core[0, 0].min() > keep_colour[0, 0].min() + 0.2


def test_highlight_range_keeps_slight_excess_coloured():
    red = np.array([[[1.9, 0.6, 0.6]]]) * 0.18 * 4.0
    kw = {"chroma_norm_luminance": 1.0, "chroma_highlight_white": 1.0}
    full, _ = _run("chroma", red, **kw)
    ranged, _ = _run("chroma", red, chroma_highlight_range=4.0, **kw)
    assert np.ptp(ranged[0, 0]) > np.ptp(full[0, 0])


@pytest.mark.parametrize(
    "kw",
    [
        {"chroma_norm_luminance": 1.0},
        {"chroma_highlight_white": 1.0, "chroma_highlight_range": 2.0},
        {"chroma_norm_luminance": 1.0, "chroma_highlight_white": 1.0},
    ],
)
def test_highlight_options_keep_neutrals_and_range(kw):
    a, _ = _run("chroma", GREY)
    b, _ = _run("chroma", GREY, **kw)
    assert np.abs(a - b).max() < 1e-5
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 1.0, (32, 32, 3)) ** 4 * 0.18 * 2.0 ** rng.uniform(-6, 9, (32, 32, 1))
    out, _ = _run("chroma", x, **kw)
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0


def test_rotate_hue_moves_red_towards_yellow_and_keeps_neutral_and_rms():
    from grafita.render.display import hue_weights, rotate_hue

    x = np.array([[1.4, 0.8, 0.8], [1.0, 1.0, 1.0]], np.float32)
    out = rotate_hue(x, np.full(2, np.radians(60.0), np.float32))
    np.testing.assert_allclose(out[1], 1.0, atol=1e-6)
    np.testing.assert_allclose(np.sqrt((out**2).mean(-1)), np.sqrt((x**2).mean(-1)), atol=1e-6)
    w, _ = hue_weights(out[:1])
    assert w[0, 1] == pytest.approx(1.0, abs=1e-5)  # sits on the yellow anchor


def test_hue_shift_moves_only_its_own_hue():
    red, blue = np.array([1.0, 0.3, 0.3]), np.array([0.3, 0.3, 1.0])
    x = np.stack([red * 0.18, blue * 0.18])[None]
    h0 = _oklab_hue(_run("chroma", x)[0][0])
    h1 = _oklab_hue(_run("chroma", x, hue_shift_red=20.0)[0][0])
    assert abs(h1[0] - h0[0]) > 10.0
    assert abs(h1[1] - h0[1]) < 0.5


def test_saturation_zero_gives_neutral():
    rng = np.random.default_rng(5)
    x = rng.uniform(0.0, 1.0, (8, 8, 3)) * 0.5
    out, _ = _run("chroma", x, chroma_saturation=0.0)
    assert np.ptp(out, axis=-1).max() < 2e-3


def test_display_white_caps_the_brightest_white():
    out, _ = _run("chroma", GREY, display_white=0.72)
    assert srgb_eotf(out[0, -1, 1]) == pytest.approx(0.72, abs=2e-3)


def test_split_tone_matches_oklab_and_tints_only_where_asked():
    from grafita.render.display import split_tone

    lin = (np.linspace(0.0, 0.9, 400)[:, None] * np.ones(3)).astype(np.float32)
    same = split_tone(lin, "srgb", (0.0, 0.0), (0.0, 0.0))
    np.testing.assert_allclose(same, lin, atol=1e-5)
    toned = split_tone(lin, "srgb", (-2.0, 0.0), (0.0, 3.0))
    lab = colour.XYZ_to_Oklab(colour.RGB_to_XYZ(toned, colour.RGB_COLOURSPACES["sRGB"]))
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    shadows, highs = (L > 0.2) & (L < 0.35), L > 0.85
    assert np.all(a[shadows] < -0.015) and np.all(np.abs(b[shadows]) < 1e-3)
    assert np.all(b[highs] > 0.025) and np.all(np.abs(a[highs]) < 1e-3)
    assert np.abs(lab[L < 0.03, 1:]).max() < 1e-3  # black stays neutral


def _oklab_l(encoded):
    xyz = colour.RGB_to_XYZ(srgb_eotf(encoded), colour.RGB_COLOURSPACES["sRGB"])
    return colour.XYZ_to_Oklab(xyz)[..., 0]


def test_shadow_lift_raises_dark_scene_to_floor_and_keeps_order():
    rng = np.random.default_rng(7)
    dark = (0.18 * 2.0 ** rng.uniform(-6.5, -1, (64, 64, 1)) * np.ones(3)).astype(np.float32)
    off, _ = _run("chroma", dark)
    on, _ = _run("chroma", dark, shadow_lift_auto=1.0, shadow_lift_max_ev=2.8)
    l_off, l_on = _oklab_l(off[..., 1:2].repeat(3, -1)), _oklab_l(on[..., 1:2].repeat(3, -1))
    assert np.percentile(l_off, 10) < 0.08
    assert np.percentile(l_on, 10) == pytest.approx(0.115, abs=0.01)
    order = np.argsort(dark[..., 1].ravel())
    assert np.all(np.diff(on[..., 1].ravel()[order]) >= -1e-6)


def test_shadow_lift_leaves_bright_scene_alone():
    rng = np.random.default_rng(8)
    bright = (0.18 * 2.0 ** rng.uniform(-1, 3, (32, 32, 1)) * np.ones(3)).astype(np.float32)
    off, _ = _run("chroma", bright)
    on, _ = _run("chroma", bright, shadow_lift_auto=1.0)
    np.testing.assert_array_equal(on, off)


def test_shadow_lift_ramp_stays_monotonic_at_max_lift():
    ramp = np.concatenate([GREY, GREY * 1e-3], axis=1).astype(np.float32)
    out, _ = _run("chroma", ramp, shadow_lift_auto=1.0, shadow_lift_max_ev=2.8)
    g = np.sort(ramp[0, :, 1])
    vals = out[0, np.argsort(ramp[0, :, 1]), 1]
    assert np.all(np.diff(vals) >= -1e-6) and g.size == vals.size


def test_vibrance_lifts_faint_colours_more_than_saturated_ones():
    from grafita.render.display import hue_weights, vibrance

    ratio = np.array([[[1.06, 1.0, 0.94], [2.2, 0.5, 0.3]]], np.float32)
    ratio = ratio / np.sqrt(np.mean(ratio**2, axis=-1, keepdims=True))
    _, before = hue_weights(ratio)
    _, after = hue_weights(vibrance(ratio, 1.0))
    gain = after / before
    assert gain[0, 0] > 1.6
    assert gain[0, 1] < 1.1


def test_vibrance_keeps_neutral_and_saturation_order():
    from grafita.render.display import hue_weights, vibrance

    s = np.linspace(0.0, 0.6, 50, dtype=np.float32)
    ratio = np.stack([1.0 + s, 1.0 - 0.5 * s, 1.0 - 0.5 * s], -1)[None]
    _, after = hue_weights(vibrance(ratio, 2.0))
    assert np.all(np.diff(after[0]) > 0)
    np.testing.assert_allclose(vibrance(np.ones((1, 1, 3), np.float32), 2.0), 1.0)


def test_vibrance_zero_is_identity():
    rng = np.random.default_rng(9)
    ws = (0.18 * 2.0 ** rng.uniform(-3, 2, (16, 16, 3))).astype(np.float32)
    a, _ = _run("chroma", ws)
    b, _ = _run("chroma", ws, chroma_vibrance=0.0)
    np.testing.assert_array_equal(a, b)


def test_vibrance_relative_to_cast_keeps_cast_coloured_surfaces():
    from grafita.render.display import hue_weights, vibrance

    rng = np.random.default_rng(10)
    warm = np.array([1.15, 1.0, 0.8], np.float32)
    ratio = np.broadcast_to(warm, (32, 32, 3)).copy()
    ratio[:4, :4] = [0.9, 1.0, 1.12]
    ratio *= rng.uniform(0.999, 1.001, ratio.shape).astype(np.float32)
    ratio /= np.sqrt(np.mean(ratio**2, axis=-1, keepdims=True))
    out = vibrance(ratio, 1.0, cast_weight=1.0)
    np.testing.assert_allclose(out[10:, 10:], ratio[10:, 10:], atol=2e-3)
    _, s_in = hue_weights(ratio[:4, :4] / ratio[20, 20])
    _, s_out = hue_weights(out[:4, :4] / out[20, 20])
    assert np.median(s_out / s_in) > 1.15


def test_split_tone_spares_saturated_lights():
    red = np.zeros((4, 4, 3), np.float32)
    red[...] = np.array([60.0, 1.0, 0.6], np.float32)
    warm = {"highlight_tint_b": 4.0, "chroma_highlight_white": 1.0}
    plain, _ = _run("chroma", red, chroma_highlight_white=1.0)
    spared, _ = _run("chroma", red, **warm)
    tinted, _ = _run("chroma", red, split_tone_protect=0.0, **warm)
    assert np.abs(spared - plain).max() < np.abs(tinted - plain).max()


def test_a_larger_negative_halves_halation_and_grain():
    ws = np.random.default_rng(5).uniform(0.01, 8.0, (40, 64, 3)).astype(np.float32)
    p = RenderParams(halation_amount=0.3, halation_radius=0.008, grain_amount=0.03, grain_size=3.0)
    large = display_transform(ws, replace(p, film_format=72.0))[0]
    halved = replace(p, halation_radius=0.004, grain_amount=0.015, grain_size=1.5)
    np.testing.assert_array_equal(large, display_transform(ws, halved)[0])
    assert not np.array_equal(large, display_transform(ws, p)[0])
