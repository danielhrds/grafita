from dataclasses import replace

import numpy as np
import pytest

from grafita.render.grain import add_grain, grain_field, grain_response
from grafita.render.params import RenderParams


def _flat(level, h=600, w=800):
    return np.full((h, w, 3), level, np.float32)


def test_off_by_default():
    img = _flat(0.5)
    assert add_grain(img, RenderParams()) is img


def test_field_has_unit_variance_and_scales_with_size():
    rng = np.random.default_rng(0)
    for scale in (1.0, 3.0, 6.0):
        n = grain_field(rng, 1200, 1600, scale)
        assert n.std() == pytest.approx(1.0, rel=0.05)
        assert abs(n.mean()) < 0.05
    # larger grain: neighbouring pixels more alike
    fine, big = grain_field(rng, 800, 800, 1.0), grain_field(rng, 800, 800, 6.0)
    corr = [np.corrcoef(f[:, :-2].ravel(), f[:, 2:].ravel())[0, 1] for f in (fine, big)]
    assert corr[1] > corr[0] + 0.3


def test_response_peaks_in_midtones():
    r = grain_response(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), 0.4, 0.2)
    np.testing.assert_allclose(r[[0, 2, 4]], [0.4, 1.0, 0.2])
    assert r[0] < r[1] < r[2] and r[2] > r[3] > r[4]


def test_strength_and_mono():
    p = replace(RenderParams(), grain_amount=0.02)
    out = add_grain(_flat(0.5), p)
    d = out - 0.5
    assert d.std() == pytest.approx(0.02, rel=0.1)
    np.testing.assert_allclose(d[..., 0], d[..., 2], atol=1e-6)
    assert abs(d.mean()) < 0.002
    dark = add_grain(_flat(0.1), p) - 0.1
    assert dark.std() < 0.8 * d.std()


def test_colour_grain_differs_per_channel():
    p = replace(RenderParams(), grain_amount=0.02, grain_colour=0.5)
    d = add_grain(_flat(0.5), p) - 0.5
    assert np.abs(d[..., 0] - d[..., 2]).mean() > 0.005


def test_same_image_same_grain_other_image_other_grain():
    p = replace(RenderParams(), grain_amount=0.02)
    rng = np.random.default_rng(1)
    a = rng.uniform(0.3, 0.7, (300, 400, 3)).astype(np.float32)
    b = np.roll(a, 7, axis=0)
    b[0, 0, 0] += 0.01
    np.testing.assert_array_equal(add_grain(a, p), add_grain(a.copy(), p))
    ga, gb = add_grain(a, p) - a, add_grain(b, p) - b
    assert abs(np.corrcoef(ga.ravel(), gb.ravel())[0, 1]) < 0.1


def test_grain_matches_across_resolutions():
    """Same grain size relative to the frame at 2000 and 4000 px."""
    p = replace(RenderParams(), grain_amount=0.02, grain_size=3.0)

    def corr_at(frac, side):
        d = add_grain(_flat(0.5, side * 3 // 4, side), p)[..., 0] - 0.5
        s = max(1, round(frac * side))
        return np.corrcoef(d[:, :-s].ravel(), d[:, s:].ravel())[0, 1]

    assert corr_at(1 / 2000, 2000) == pytest.approx(corr_at(1 / 2000, 4000), abs=0.12)
