from dataclasses import replace

import numpy as np
import pytest

from grafita.render.couplers import _inhibitor, apply_couplers, load_couplers, spread
from grafita.render.params import RenderParams


@pytest.fixture
def film(tmp_path):
    """A negative with straight-line layers (gamma 0.6 over 4 decades) and mild inhibition."""
    log_e = np.linspace(-4.0, 1.0, 101)
    curves = np.clip(0.6 * (log_e + 3.0), 0.0, 2.4)[:, None].repeat(3, axis=1)
    m = np.full((3, 3), 0.1) + np.diag([0.25, 0.25, 0.2])
    path = tmp_path / "film.npz"
    np.savez(path, A=np.eye(3) * 0.5, logE=log_e, curves=curves, M=m, positive=0,
             sigma_um=20.0, tail_um=200.0, tail_w=0.06)
    load_couplers.cache_clear()
    return str(path)


def on(film, **kw):
    return RenderParams(couplers_amount=1.0, couplers_radius=0.002, couplers_file=film, **kw)


def test_off_by_default(film):
    ws = np.random.default_rng(1).uniform(0.01, 2.0, (40, 30, 3)).astype(np.float32)
    assert apply_couplers(ws, RenderParams(couplers_file=film)) is ws


def test_flat_area_keeps_its_value(film):
    ws = np.full((120, 90, 3), [0.3, 0.2, 0.1], np.float32)
    np.testing.assert_allclose(apply_couplers(ws, on(film)), ws, rtol=1e-5)


def test_edge_gets_more_contrast_on_both_sides(film):
    ws = np.full((40, 1000, 3), 0.05, np.float32)
    ws[:, 500:] = 1.0
    out = apply_couplers(ws, on(film))
    assert out[20, 501, 1] > ws[20, 501, 1] * 1.02   # bright side, next to the edge
    assert out[20, 498, 1] < ws[20, 498, 1] * 0.98   # dark side
    np.testing.assert_allclose(out[20, 20], ws[20, 20], rtol=1e-4)   # far from it


def test_a_colour_edge_separates_the_colours(film):
    ws = np.full((40, 1000, 3), [0.6, 0.15, 0.1], np.float32)   # red | green
    ws[:, 500:] = [0.1, 0.5, 0.12]
    out = apply_couplers(ws, on(film))
    # next to a green neighbour the red side loses less red to inhibition from green density
    assert out[20, 498, 0] / out[20, 498, 1] > ws[20, 498, 0] / ws[20, 498, 1]
    assert out[20, 501, 1] / out[20, 501, 0] > ws[20, 501, 1] / ws[20, 501, 0]


def test_the_shift_solves_for_the_tables_own_inhibition(film):
    """The table, given the shifted exposure, must end up inhibiting by the spread density:
    shift - (c(l + shift) - c(l)) = c - spread(c)."""
    cp = load_couplers(film)
    rng = np.random.default_rng(3)
    ws = rng.uniform(0.02, 3.0, (200, 200, 3)).astype(np.float32)
    p = on(film)
    out = apply_couplers(ws, p)
    l0 = np.log10(ws.astype(np.float64) @ cp.A.T)
    l1 = np.log10(out.astype(np.float64) @ cp.A.T)
    c = _inhibitor(cp, l0)
    want = c - spread(c, p.couplers_radius * 200, cp.tail_ratio, cp.tail_w)
    got = (l1 - l0) - (_inhibitor(cp, l1) - c)
    np.testing.assert_allclose(got, want, atol=2e-4)


def test_a_larger_negative_narrows_the_spread(film):
    ws = np.random.default_rng(3).uniform(0.01, 2.0, (40, 64, 3)).astype(np.float32)
    large = apply_couplers(ws, on(film, film_format=72.0))
    halved = apply_couplers(ws, replace(on(film), couplers_radius=0.001))
    np.testing.assert_array_equal(large, halved)
