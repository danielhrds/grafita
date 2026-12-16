import numpy as np
import pytest

from grafita.render.exposure import anchor_luminance, auto_exposure
from grafita.render.params import RenderParams

Y_ROW = np.array([0.0, 1.0, 0.0])  # luminance = green, to keep the arithmetic visible


def _flat(value, shape=(40, 60)):
    return np.full((*shape, 3), value, dtype=np.float32)


def test_anchor_of_flat_image_is_its_value():
    assert anchor_luminance(np.full(100, 0.25), 0.7) == pytest.approx(0.25)


def test_anchor_blends_log_average_and_high_percentile():
    y = np.concatenate([np.full(980, 0.01), np.full(20, 1.0)])
    # log-average 2**(0.02 * log2(1) + 0.98 * log2(0.01)); p99 lands on the bright pixels
    log_avg = 2 ** (0.98 * np.log2(0.01))
    assert anchor_luminance(y, 0.0) == pytest.approx(log_avg, rel=1e-6)
    assert anchor_luminance(y, 1.0) == pytest.approx(1.0)
    assert anchor_luminance(y, 0.5) == pytest.approx(np.sqrt(log_avg), rel=1e-6)


def test_moves_anchor_to_key():
    p = RenderParams()
    ae = auto_exposure(_flat(p.auto_key / 4), Y_ROW, 1.0, p)
    assert ae.ev == pytest.approx(2.0, abs=1e-5)


def test_baseline_scale_is_taken_into_account():
    p = RenderParams()
    ae = auto_exposure(_flat(p.auto_key / 4), Y_ROW, 4.0, p)
    assert ae.ev == pytest.approx(0.0, abs=1e-5)


def test_limits_and_strength():
    p = RenderParams(auto_max_boost_ev=1.5, auto_max_cut_ev=0.5)
    dark = auto_exposure(_flat(p.auto_key / 64), Y_ROW, 1.0, p)
    assert dark.raw_ev == pytest.approx(6.0, abs=1e-4)
    assert dark.ev == pytest.approx(1.5)
    bright = auto_exposure(_flat(p.auto_key * 8), Y_ROW, 1.0, p)
    assert bright.ev == pytest.approx(-0.5)
    half = auto_exposure(_flat(p.auto_key / 2), Y_ROW, 1.0, RenderParams(auto_exposure=0.5))
    assert half.ev == pytest.approx(0.5, abs=1e-5)
    off = auto_exposure(_flat(p.auto_key / 2), Y_ROW, 1.0, RenderParams(auto_exposure=0.0))
    assert off.ev == 0.0
