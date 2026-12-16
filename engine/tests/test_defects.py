import numpy as np

from grafita.render.defects import find_hot_pixels, remove_hot_pixels


def _noisy(shape=(200, 240), level=0.02, sigma=0.001, seed=1):
    rng = np.random.default_rng(seed)
    return (level + rng.normal(0.0, sigma, (*shape, 3))).astype(np.float32)


def _spot(img, y, x, peak):
    """A demosaiced, sharpened hot photosite: bright 3x3 core with a dark ring."""
    img[y - 2 : y + 3, x - 2 : x + 3] *= 0.6
    img[y - 1 : y + 2, x - 1 : x + 2] = peak * 0.5
    img[y, x] = peak


def test_finds_and_repairs_spots():
    img = _noisy()
    centres = [(50, 60), (120, 33), (170, 200)]
    for y, x in centres:
        _spot(img, y, x, 1.0)
    found = {tuple(map(int, c)) for c in find_hot_pixels(img, sigma=40, ratio=8)}
    assert found == set(centres)
    assert remove_hot_pixels(img, sigma=40, ratio=8) == 3
    for y, x in centres:
        assert abs(float(img[y, x, 1]) - 0.02) < 0.005
        assert img[y - 2 : y + 3, x - 2 : x + 3].max() < 0.03


def test_neighbouring_spots_are_found_in_later_passes():
    img = _noisy()
    _spot(img, 100, 100, 1.0)
    _spot(img, 100, 103, 0.9)  # dimmer neighbour, hidden by the first spot until it is repaired
    assert len(find_hot_pixels(img, sigma=40, ratio=8)) == 1
    assert remove_hot_pixels(img, sigma=40, ratio=8) == 2
    assert img[96:105, 96:108].max() < 0.03


def test_leaves_clean_noise_and_large_highlights_alone():
    img = _noisy()
    img[80:120, 100:140] = 0.9  # a lamp much larger than a spot
    before = img.copy()
    assert remove_hot_pixels(img, sigma=40, ratio=8) == 0
    np.testing.assert_array_equal(img, before)


def test_ignores_spots_that_are_not_far_above_background():
    img = _noisy()
    _spot(img, 100, 100, 0.08)  # 4x the background: below ratio 8
    assert len(find_hot_pixels(img, sigma=40, ratio=8)) == 0
