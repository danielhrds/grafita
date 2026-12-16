from dataclasses import replace

import numpy as np

from grafita.color.spaces import linear_to_oklab, srgb_eotf, srgb_oetf
from grafita.render.exposure import median_lightness, phone_exposure_ev
from grafita.render.finish import finish, levels, mid_darken_shape, s_curve
from grafita.render.params import SPECS, RenderParams


def _lab(img):
    return linear_to_oklab(srgb_eotf(img).astype(np.float32), "srgb")


def _grey(lum, shape=(8, 8)):
    """Encoded sRGB grey with the given Oklab L (neutral: Y = L^3)."""
    return np.full((*shape, 3), srgb_oetf(np.float32(lum) ** 3), np.float32)


def test_defaults_leave_image_untouched():
    img = np.random.default_rng(0).random((16, 16, 3), dtype=np.float32)
    assert finish(img, RenderParams()) is img


def test_mid_darken_shape_peaks_in_the_mids_and_is_monotonic():
    t = np.linspace(0.0, 1.0, 2001)
    b = mid_darken_shape(t)
    assert b[0] == 0.0 and b[-1] == 0.0
    assert abs(b.max() - 1.0) < 1e-3
    assert 0.55 < t[np.argmax(b)] < 0.6
    d = SPECS["finish_mid_darken"].hi
    assert np.all(np.diff(t - d * b) > 0.0)  # tone order is kept at the strongest setting


def test_mid_darken_moves_mids_more_than_ends():
    p = RenderParams(finish_mid_darken=0.15)
    drop = {L: L - _lab(finish(_grey(L), p))[0, 0, 0] for L in (0.13, 0.57, 0.9)}
    assert abs(drop[0.57] - 0.15) < 0.005
    assert drop[0.13] < 0.05 and drop[0.9] < 0.07


def test_highlight_warmth_only_in_highlights():
    p = RenderParams(finish_highlight_warmth=0.03)
    dark, bright = _lab(finish(_grey(0.3), p)), _lab(finish(_grey(0.92), p))
    assert abs(dark[0, 0, 2]) < 1e-3
    assert abs(bright[0, 0, 2] - 0.03) < 0.003


def test_saturation_zero_is_neutral():
    img = np.random.default_rng(1).random((16, 16, 3), dtype=np.float32) * 0.8 + 0.1
    lab = _lab(finish(img, RenderParams(finish_saturation=0.0)))
    assert np.abs(lab[..., 1:]).max() < 3e-3


def test_soften_removes_fine_detail():
    rng = np.random.default_rng(2)
    img = np.clip(0.5 + 0.1 * rng.standard_normal((400, 400, 1)), 0, 1).repeat(3, -1)
    img = img.astype(np.float32)
    out = finish(img, RenderParams(finish_soften=0.5, finish_soften_radius=12.0))
    assert out.std() < 0.7 * img.std()
    assert abs(out.mean() - img.mean()) < 2e-3


def test_phone_exposure_matches_preview_median():
    # neutral response of a display transform that is plain Oklab: L = cbrt(Y)
    def respond(levels):
        return np.cbrt(levels)

    lin = np.full((20, 30, 3), 0.02, np.float32)
    preview = np.full((40, 60, 3), 128, np.uint8)
    target = median_lightness(preview.astype(np.float32) / 255.0, "display-p3")
    ev = phone_exposure_ev(lin, np.array([0.0, 1.0, 0.0]), 2.0, preview, respond)
    assert abs(np.cbrt(0.02 * 2.0 * 2.0**ev) - target) < 2e-3


def test_follow_phone_is_off_by_default():
    assert RenderParams().auto_follow_phone == 0.0
    replace(RenderParams(), auto_follow_phone=1.0)


def test_s_curve_holds_black_white_and_pivot():
    lum = np.array([0.0, 0.35, 1.0], np.float32)
    for c in (-3.0, -1.0, 1.0, 3.0):
        np.testing.assert_allclose(s_curve(lum, c, 0.35), lum, atol=1e-6)
    np.testing.assert_allclose(s_curve(np.array([0.6], np.float32), 2.0, 0.6), [0.6], atol=1e-6)


def test_s_curve_is_monotonic_and_smooth_at_the_pivot():
    lum = np.linspace(0.0, 1.0, 2001, dtype=np.float32)
    for c in (-3.0, 2.36):
        out = s_curve(lum, c, 0.35)
        assert (np.diff(out) >= 0).all()
        i = 700  # L 0.35
        left, right = out[i] - out[i - 1], out[i + 1] - out[i]
        assert abs(left - right) < 0.02 * max(left, right)


def test_positive_contrast_spreads_mids_and_negative_fades():
    lum = np.array([0.15, 0.6], np.float32)
    up, down = s_curve(lum, 2.0, 0.35), s_curve(lum, -2.0, 0.35)
    assert up[0] < 0.15 < down[0]
    assert up[1] > 0.6 > down[1]


def test_contrast_in_finish_keeps_pivot_grey_and_chroma():
    img = np.concatenate([_grey(0.35), _grey(0.15), _grey(0.7)], axis=1)
    out = finish(img, RenderParams(finish_contrast=2.0))
    lab0, lab1 = _lab(img), _lab(out)
    np.testing.assert_allclose(lab1[:, :8, 0], lab0[:, :8, 0], atol=2e-3)
    assert lab1[:, 8:16, 0].mean() < lab0[:, 8:16, 0].mean() - 0.02
    assert lab1[:, 16:, 0].mean() > lab0[:, 16:, 0].mean() + 0.02
    np.testing.assert_allclose(lab1[..., 1:], lab0[..., 1:], atol=3e-3)


def test_levels_crush_and_lift_the_ends():
    assert levels(np.float32(0.15), -0.4, 0.0) == 0.0
    assert abs(levels(np.float32(0.0), 0.4, 0.0) - 0.4) < 1e-6
    assert abs(levels(np.float32(1.0), -0.4, 0.0) - 1.0) < 1e-6
    assert levels(np.float32(0.9), 0.0, 0.3) == 1.0
    assert abs(levels(np.float32(1.0), 0.0, -0.3) - 0.7) < 1e-6


def test_crushed_blacks_lose_their_colour():
    img = np.full((4, 4, 3), [0.08, 0.03, 0.02], np.float32)
    out = finish(img, replace(RenderParams(), finish_blacks=-0.4))
    assert out.max() < 1e-3


def _red(lum):
    """Encoded sRGB of a saturated red (Oklab C about 0.15) at about the given L."""
    lin = np.array([1.0, 0.06, 0.04], np.float32) * np.float32(lum) ** 3 / 0.29
    return np.broadcast_to(srgb_oetf(np.clip(lin, 0, 1)), (8, 8, 3)).astype(np.float32)


def test_shadow_reach_takes_the_colour_into_the_midtones():
    p = RenderParams(finish_shadow_tint=-0.04, finish_shadow_warmth=0.03)
    mid = _grey(0.45)
    near = _lab(finish(mid, p))[0, 0]
    far = _lab(finish(mid, replace(p, finish_shadow_reach=0.8)))[0, 0]
    assert abs(near[1]) < 0.002
    assert far[1] < -0.035 and far[2] > 0.025
    white = _lab(finish(_grey(0.85), replace(p, finish_shadow_reach=0.8)))[0, 0]
    assert np.hypot(white[1], white[2]) < 0.002


def test_shadow_protect_keeps_a_red_light_red():
    p = RenderParams(finish_shadow_tint=-0.05, finish_shadow_warmth=0.04, finish_shadow_reach=0.8)
    red = _red(0.45)
    before = _lab(red)[0, 0]
    hue = lambda lab: np.degrees(np.arctan2(lab[2], lab[1]))  # noqa: E731
    tinted = _lab(finish(red, p))[0, 0]
    kept = _lab(finish(red, replace(p, finish_shadow_protect=1.0)))[0, 0]
    assert hue(tinted) - hue(before) > 8
    assert abs(hue(kept) - hue(before)) < 0.5
    grey = _lab(finish(_grey(0.45), replace(p, finish_shadow_protect=1.0)))[0, 0]
    assert grey[1] < -0.04
