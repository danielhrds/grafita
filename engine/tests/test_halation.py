import numpy as np

from grafita.render.halation import apply_halation, halation_kernel_sigmas
from grafita.render.params import RenderParams

ON = RenderParams(halation_amount=0.2, halation_radius=0.01)  # 4 px on 400


def _lamp(n=400, level=50.0, sky=0.01):
    ws = np.full((n, n, 3), sky, np.float32)
    ws[n // 2 - 3 : n // 2 + 3, n // 2 - 3 : n // 2 + 3] = level
    return ws


def test_off_by_default():
    ws = _lamp()
    assert apply_halation(ws, RenderParams()) is ws


def test_flat_area_keeps_its_value():
    ws = np.full((128, 96, 3), [0.3, 0.2, 0.1], np.float32)
    np.testing.assert_allclose(apply_halation(ws, ON), ws, rtol=1e-5)


def test_lamp_gets_a_red_halo_and_blue_stays():
    ws = _lamp()
    out = apply_halation(ws, ON)
    ring = out[200, 200 + 3 + 4]  # a few pixels outside the lamp
    assert ring[0] > 5 * ws[200, 210, 0]
    assert ring[0] > ring[1] > ring[2]
    np.testing.assert_allclose(out[..., 2], ws[..., 2])


def test_halo_fades_with_distance():
    out = apply_halation(_lamp(), ON)[200, 200:]
    near, mid, far = out[8, 0], out[20, 0], out[150, 0]
    assert near > mid > far
    assert far < 0.0105


def test_energy_of_each_channel_is_kept():
    ws = _lamp()
    out = apply_halation(ws, ON)
    np.testing.assert_allclose(out.sum((0, 1)), ws.sum((0, 1)), rtol=2e-3)


def test_reduced_copy_matches_full_resolution():
    ws = _lamp(n=1200)
    sig = halation_kernel_sigmas(12.0)
    assert len(sig) == 3 and abs(sum(w for w, _ in sig) - 1.0) < 1e-6
    full = RenderParams(halation_amount=0.2, halation_radius=0.0024)  # 2.9 px: full size
    small = RenderParams(halation_amount=0.2, halation_radius=0.01)  # 12 px: quarter size
    a, b = apply_halation(ws, full), apply_halation(ws, small)
    assert b.shape == ws.shape and np.isfinite(b).all()
    row = b[600, 600:]
    assert row[10, 0] > row[30, 0] > row[50, 0] > 0.0101
    np.testing.assert_allclose(b.sum((0, 1)), ws.sum((0, 1)), rtol=5e-3)
    assert b[600, 640, 0] > a[600, 640, 0]  # wider reach
