import numpy as np
import pytest

from grafita.render.tone import SCENE_GREY, ToneCurve

CURVES = [
    ToneCurve(1.2, 0.01, 0.18, 6.5),
    ToneCurve(1.6, 0.05, 0.25, 4.0),
    ToneCurve(0.9, 0.0, 0.12, 10.0),
]


@pytest.mark.parametrize("curve", CURVES)
def test_anchors(curve):
    y = curve(np.array([0.0, SCENE_GREY, curve.white_scene]))
    assert y[0] == 0.0
    assert y[1] == pytest.approx(curve.mid_grey_out, rel=1e-6)
    assert y[2] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("curve", CURVES)
def test_strictly_increasing_and_no_clip_below_white(curve):
    x = np.geomspace(1e-6, curve.white_scene * 0.999, 20000)
    y = curve(x)
    assert np.all(np.diff(y) > 0)
    assert y.max() < 1.0


def test_negative_input_maps_to_black():
    assert np.all(CURVES[0](np.array([-1.0, -1e-3])) == 0.0)


def test_rejects_impossible_white_point():
    with pytest.raises(ValueError):
        ToneCurve(0.8, 0.0, 0.4, 0.1)
