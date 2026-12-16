import numpy as np

from grafita.render.highlights import compress_highlights
from grafita.render.params import RenderParams

Y_ROW = np.array([0.2722287, 0.6740818, 0.0536895], np.float32)  # ACEScg luminance
P = RenderParams(
    highlight_compress=1.0,
    highlight_compress_ev=2.0,
    highlight_headroom_ev=0.5,
)


def _scene(window_ev=7.0, texture=0.0):
    """Grey room at mid grey with a bright window (a square) in the middle."""
    rng = np.random.default_rng(0)
    ev = np.zeros((400, 600), np.float32)
    ev[150:250, 250:350] = window_ev
    ev[150:250, 250:350] += texture * rng.standard_normal((100, 100)).astype(np.float32)
    return np.repeat((0.18 * 2.0**ev)[..., None], 3, axis=-1).astype(np.float32)


def _ev(ws):
    return np.log2(ws @ Y_ROW / 0.18)


def test_off_by_default():
    ws = _scene()
    assert compress_highlights(ws, Y_ROW, RenderParams()) is ws


def test_window_brought_down_room_untouched():
    out = _ev(compress_highlights(_scene(), Y_ROW, P))
    assert out[200, 300] <= 2.0 + 0.5 + 0.05
    assert abs(out[20, 20]) < 1e-3  # far from the window
    assert abs(out[200, 230]) < 0.05  # 20 px outside the frame: no halo
    assert abs(out[200, 600 - 20]) < 1e-3


def test_scene_below_threshold_is_unchanged():
    ws = _scene(window_ev=1.5)
    np.testing.assert_allclose(compress_highlights(ws, Y_ROW, P), ws, rtol=1e-5)


def test_detail_inside_window_is_kept_and_can_be_raised():
    ws = _scene(texture=0.3)
    inner = (slice(170, 230), slice(270, 330))
    before = _ev(ws)[inner].std()
    kept = _ev(compress_highlights(ws, Y_ROW, P))[inner].std()
    raised = _ev(
        compress_highlights(ws, Y_ROW, RenderParams(**{**P.__dict__, "highlight_detail": 1.0}))
    )
    # part of fine texture follows the base and is flattened with it; the boost gives it back
    assert kept > 0.5 * before
    assert raised[inner].std() > before


def test_clipped_colour_turns_neutral_when_compressed():
    ws = _scene()
    ws[150:250, 250:350] *= np.array([1.0, 1.0, 0.85], np.float32)  # blue just short of clipping
    out = compress_highlights(ws, Y_ROW, P)[200, 300]
    assert abs(out[2] / out[1] - 1.0) < 0.02


def test_light_clipped_in_one_channel_keeps_its_colour():
    ws = _scene()
    ws[150:250, 250:350] *= np.array([1.0, 0.1, 0.1], np.float32)  # red light, red channel only
    ws[20:60, 20:60] = 0.18 * 2.0**7.0  # a white light elsewhere sets each channel's maximum
    out = compress_highlights(ws, Y_ROW, P)[200, 300]
    assert out[1] / out[0] < 0.15
