import numpy as np

from grafita.color.spaces import OUTPUT_SPACES, linear_to_oklab, srgb_eotf, srgb_oetf
from grafita.render.lights import light_weight, restore_light_colour, scene_oklab
from grafita.render.lut import Lut3D
from grafita.render.params import RenderParams

Y_ROW = np.array([0.2722287, 0.6740818, 0.0536895], np.float32)  # ACEScg luminance
ON = RenderParams(light_hue_keep=1.0, light_chroma=1.5)


def _lut(n=17):
    """Per-channel curve with a neutral axis that reaches L 0.6 at mid grey."""
    ev = np.linspace(-8.0, 6.0, n, dtype=np.float32)
    v = srgb_oetf(np.clip(0.216 * 2.0 ** (ev * 0.6), 0.0, 1.0))
    table = np.stack(np.meshgrid(v, v, v, indexing="ij"), axis=-1).astype(np.float32)
    return Lut3D(table, -8.0, 6.0, 0.18)


def _scene(srgb_lin):
    """ACEScg pixel (1, 1, 3) that is `srgb_lin` in linear sRGB."""
    m = np.linalg.inv(OUTPUT_SPACES["srgb"])
    return (np.asarray(srgb_lin, np.float32) @ m.T).reshape(1, 1, 3).astype(np.float32)


def _hue_chroma(img):
    lab = linear_to_oklab(srgb_eotf(img).astype(np.float32), "srgb")[0, 0]
    return np.degrees(np.arctan2(lab[2], lab[1])), np.hypot(lab[1], lab[2]), lab[0]


def _run(ws, out, params):
    return restore_light_colour(out, ws, params, _lut(), Y_ROW)


def test_off_by_default():
    out = np.full((4, 4, 3), 0.5, np.float32)
    assert _run(np.full((4, 4, 3), 0.18, np.float32), out, RenderParams()) is out


def test_ordinary_colours_are_left_alone():
    ws = _scene([0.30, 0.22, 0.15])  # skin-like, well below the saturation threshold
    out = np.array([[[0.62, 0.50, 0.40]]], np.float32)
    assert light_weight(scene_oklab(ws, "srgb"))[0, 0] == 0.0
    np.testing.assert_allclose(_run(ws, out, ON), out, atol=1e-5)


def test_blue_light_gets_its_hue_and_chroma_back():
    ws = _scene([0.02, 0.08, 0.60])
    scene_hue = np.degrees(np.arctan2(*scene_oklab(ws, "srgb")[0, 0, [2, 1]]))
    out = np.array([[[0.20, 0.45, 0.55]]], np.float32)  # what a film table makes of it: cyan
    h0, c0, _ = _hue_chroma(out)
    h1, c1, _ = _hue_chroma(_run(ws, out, ON))
    assert abs(h0 - scene_hue) > 15.0
    assert abs(h1 - scene_hue) < 2.0
    assert c1 > 1.3 * c0


def test_dark_noise_is_not_coloured():
    ws = _scene([0.0, 0.0012, 0.0])  # saturated green, but at the sensor floor
    out = np.array([[[0.04, 0.05, 0.04]]], np.float32)
    np.testing.assert_allclose(_run(ws, out, ON), out, atol=1e-5)


def test_red_turn_reaches_red_only():
    p = RenderParams(light_hue_keep=1.0, light_red_hue=-15.0)
    red, blue = _scene([0.50, 0.03, 0.04]), _scene([0.02, 0.08, 0.60])
    out_red = np.array([[[0.70, 0.25, 0.15]]], np.float32)
    out_blue = np.array([[[0.20, 0.45, 0.55]]], np.float32)
    h_keep = _hue_chroma(_run(red, out_red, ON))[0]
    h_turn = _hue_chroma(_run(red, out_red, p))[0]
    assert -16.0 < h_turn - h_keep < -10.0
    b_keep = _hue_chroma(_run(blue, out_blue, ON))[0]
    b_turn = _hue_chroma(_run(blue, out_blue, p))[0]
    assert abs(b_turn - b_keep) < 0.1


def test_lift_raises_lightness_towards_grey():
    ws = _scene([0.02, 0.08, 0.60])
    out = np.array([[[0.05, 0.10, 0.30]]], np.float32)
    before = _hue_chroma(_run(ws, out, ON))[2]
    after = _hue_chroma(_run(ws, out, RenderParams(**{**ON.__dict__, "light_lift": 1.0})))[2]
    assert after > before + 0.05


def test_floor_gives_washed_out_light_its_colour_back_in_gamut():
    ws = _scene([0.90, 0.05, 0.10])
    out = np.array([[[0.95, 0.90, 0.88]]], np.float32)  # film shoulder: almost white
    res = _run(ws, out, RenderParams(light_hue_keep=1.0, light_floor=0.8))
    h0, c0, _ = _hue_chroma(out)
    h1, c1, _ = _hue_chroma(res)
    scene_hue = np.degrees(np.arctan2(*scene_oklab(ws, "srgb")[0, 0, [2, 1]]))
    assert c1 > 3.0 * c0
    assert abs(h1 - scene_hue) < 0.5 * abs(h0 - scene_hue)
    assert res.min() >= 0.0 and res.max() <= 1.0


def test_area_hue_follows_the_light_around():
    ws = np.repeat(np.repeat(_scene([0.60, 0.02, 0.04]), 256, 0), 256, 1)
    ws[30:34, 30:34] = _scene([0.60, 0.12, 0.04])[0, 0]  # orange speck inside red light
    out = np.full_like(ws, 0.5)
    out[..., 0] = 0.8
    p = RenderParams(light_hue_keep=1.0)
    speck = _hue_chroma(_run(ws, out, p)[32:33, 32:33])[0]
    wall = _hue_chroma(_run(ws, out, p)[200:201, 200:201])[0]
    area = _hue_chroma(
        _run(ws, out, RenderParams(light_hue_keep=1.0, light_hue_area=1.0))[32:33, 32:33]
    )[0]
    assert abs(area - wall) < 0.5 * abs(speck - wall)
