from dataclasses import replace

import numpy as np

from inspo.render.params import RenderParams
from inspo.render.streaks import SCENE_GREY, apply_streaks, streak_field, tint

Y = np.array([0.2722287, 0.6740818, 0.0536895], np.float32)


def test_tint_keeps_luminance_and_turns_blue():
    for b in (0.0, 0.5, 1.0):
        assert abs(float(tint(b, Y) @ Y) - 1.0) < 1e-5
    t = tint(1.0, Y)
    assert t[2] > t[0]


def test_a_point_streaks_along_its_row_only():
    img = np.full((5, 401, 3), 0.01, np.float32)
    img[2, 200] = 20.0
    p = replace(RenderParams(), streak_amount=1.0, streak_length=0.025, streak_threshold_ev=2.0)
    f = streak_field(img, Y, p)
    excess = 20.0 * float(Y.sum()) - SCENE_GREY * 4.0
    assert abs(f[2].sum() - excess) / excess < 1e-3
    assert f[2, 190] > 0 and abs(f[2, 190] - f[2, 210]) < 1e-5
    assert not f[[0, 1, 3, 4]].any()


def test_off_by_default():
    img = np.random.default_rng(0).random((8, 8, 3)).astype(np.float32) * 10
    assert apply_streaks(img, Y, RenderParams()) is img
