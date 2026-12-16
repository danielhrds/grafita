from dataclasses import replace

import numpy as np
import pytest

from grafita.render.display import display_transform
from grafita.render.lut import apply_lut, load_lut
from grafita.render.params import RenderParams

EV_MIN, EV_MAX, GREY, N = -8.0, 8.0, 0.18, 17


def _write(tmp_path, fn):
    t = np.linspace(0.0, 1.0, N, dtype=np.float32)
    r, g, b = np.meshgrid(t, t, t, indexing="ij")
    table = fn(np.stack([r, g, b], -1)).astype(np.float32)
    path = tmp_path / "t.npz"
    np.savez(path, lut=table, ev_min=EV_MIN, ev_max=EV_MAX, grey=GREY)
    load_lut.cache_clear()
    return str(path)


def _lin(code):
    """Scene-linear value at a table coordinate in [0, 1]."""
    return GREY * 2.0 ** (EV_MIN + np.asarray(code) * (EV_MAX - EV_MIN))


def test_grid_points_are_exact_and_linear_tables_are_reproduced(tmp_path):
    # a table linear in the coordinates is reproduced exactly between grid points too
    path = _write(
        tmp_path, lambda c: c @ np.array([[0.5, 0.2, 0.1], [0.3, 0.6, 0.1], [0.2, 0.2, 0.8]])
    )
    lut = load_lut(path)
    rng = np.random.default_rng(0)
    code = rng.uniform(0, 1, (64, 64, 3))
    out = apply_lut(_lin(code).astype(np.float32), lut)
    want = code @ np.array([[0.5, 0.2, 0.1], [0.3, 0.6, 0.1], [0.2, 0.2, 0.8]])
    np.testing.assert_allclose(out, want, atol=1e-5)


def test_neutral_stays_neutral_and_out_of_range_clamps(tmp_path):
    path = _write(tmp_path, lambda c: np.sqrt(c))
    lut = load_lut(path)
    grey = _lin(np.linspace(0, 1, 50))[:, None].repeat(3, 1)[None].astype(np.float32)
    out = apply_lut(grey, lut)[0]
    np.testing.assert_allclose(out[:, 0], out[:, 1], atol=1e-6)
    np.testing.assert_allclose(out[:, 0], out[:, 2], atol=1e-6)
    assert np.all(np.diff(out[:, 0]) > 0)
    extreme = np.array([[[0.0, -1.0, 1e-9], [1e6, 1e6, 1e6]]], np.float32)
    np.testing.assert_allclose(apply_lut(extreme, lut)[0], [[0, 0, 0], [1, 1, 1]], atol=1e-6)


def test_display_transform_lut(tmp_path):
    path = _write(tmp_path, lambda c: c)
    p = replace(RenderParams(), display_transform="lut", lut_file=path)
    ws = _lin(np.full((8, 8, 3), 0.5)).astype(np.float32)
    out, _ = display_transform(ws, p)
    np.testing.assert_allclose(out, 0.5, atol=1e-6)


def test_lut_needs_a_file():
    with pytest.raises(ValueError):
        RenderParams(display_transform="lut")
