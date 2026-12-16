from dataclasses import replace

import colour
import numpy as np

from grafita.render.glow import gaussian_blur, light_spill
from grafita.render.params import RenderParams

Y = colour.RGB_COLOURSPACES["sRGB"].matrix_RGB_to_XYZ[1].astype(np.float32)


def _scene(light_rgb, size=200):
    """Grey wall at mid grey with a small bright light near the left edge. Real lights vary
    from pixel to pixel; only clipped pixels share one exact colour."""
    rng = np.random.default_rng(0)
    img = np.full((size, size, 3), 0.18, np.float32)
    light = np.asarray(light_rgb, np.float32) * rng.uniform(0.9, 1.1, (10, 10, 3))
    img[95:105, 10:20] = light.astype(np.float32)
    return img


def _p(**kw):
    return replace(RenderParams(), display_transform="chroma", **kw)


def test_gaussian_blur_keeps_the_mean():
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 1, (64, 80, 3)).astype(np.float32)
    out = gaussian_blur(img, 5.0)
    assert out.shape == img.shape
    np.testing.assert_allclose(out.mean(), img.mean(), rtol=2e-3)
    assert out.std() < img.std()


def test_light_spill_off_is_identity():
    img = _scene([40.0, 4.0, 4.0])
    assert light_spill(img, Y, _p()) is img


def test_red_light_tints_nearby_wall_more_than_far_wall_at_same_luminance():
    img = _scene([40.0, 4.0, 4.0])
    out = light_spill(img, Y, _p(glow_tint=1.0))
    near, far = out[100, 30], out[100, 190]
    assert near[0] / near[1] > far[0] / far[1] > 0.99
    assert near[0] / near[1] > 1.1
    wall = np.ones(img.shape[:2], bool)
    wall[90:110, 5:25] = False
    np.testing.assert_allclose((out @ Y)[wall], (img @ Y)[wall], rtol=1e-4)


def test_black_stays_black():
    img = _scene([40.0, 4.0, 4.0])
    img[150:, :] = 0.0
    out = light_spill(img, Y, _p(glow_tint=2.0))
    assert np.all(out[150:] == 0.0)


def test_clipped_neutral_light_gives_no_tint():
    img = _scene([1.0, 0.95, 0.8])  # warm wall colour for the scene
    img[...] = np.array([0.2, 0.18, 0.13], np.float32)
    img[95:105, 10:20] = np.array([48.8, 51.0, 43.2], np.float32)  # clipped: one exact colour
    out = light_spill(img, Y, _p(glow_tint=2.0))
    np.testing.assert_allclose(out[100, 30:], img[100, 30:], rtol=1e-5)


def test_bloom_adds_light_around_sources():
    img = _scene([40.0, 4.0, 4.0])
    out = light_spill(img, Y, _p(glow_bloom=0.2))
    assert (out @ Y)[100, 30] > (img @ Y)[100, 30]


def test_neutralize_clears_the_cast_away_from_lights_and_keeps_it_near():
    rng = np.random.default_rng(3)
    size = 240
    img = np.empty((size, size, 3), np.float32)
    img[...] = np.array([0.22, 0.18, 0.11], np.float32)  # warm light everywhere
    img *= rng.uniform(0.98, 1.02, img.shape).astype(np.float32)
    lamp = np.array([30.0, 22.0, 9.0], np.float32)
    img[110:120, 10:20] = lamp * rng.uniform(0.9, 1.1, (10, 10, 3))
    out = light_spill(img, Y, _p(scene_neutralize=1.0))
    near, far = out[115, 26], out[115, 230]
    assert far[0] / far[2] < 1.15  # far: close to neutral
    assert near[0] / near[2] > 1.5  # near the lamp: its warm colour stays
    np.testing.assert_allclose(out @ Y, img @ Y, rtol=1e-2)
