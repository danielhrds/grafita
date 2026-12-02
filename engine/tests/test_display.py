from dataclasses import replace

import colour
import numpy as np
import pytest

from inspo.color.spaces import srgb_eotf
from inspo.render.display import display_transform
from inspo.render.params import RenderParams

try:
    import PyOpenColorIO  # noqa: F401

    HAS_OCIO = True
except ImportError:
    HAS_OCIO = False

OWN = ["reference", "chroma", "agx"]
ALL = OWN + [pytest.param("aces2", marks=pytest.mark.skipif(not HAS_OCIO, reason="no OCIO"))]

EV = np.arange(-12.0, 10.5, 0.5)
GREY = (0.18 * 2.0**EV)[None, :, None] * np.ones(3, dtype=np.float32)


def _run(name, x, **kw):
    out, stats = display_transform(
        x.astype(np.float32), replace(RenderParams(), display_transform=name, **kw)
    )
    return out, stats


@pytest.mark.parametrize("name", ALL)
def test_grey_ramp_is_neutral_monotonic_and_bounded(name):
    out, _ = _run(name, GREY)
    assert np.ptp(out, axis=-1).max() < 1e-3
    g = out[0, :, 1]
    assert np.all(np.diff(g) >= -1e-6)
    assert g.min() >= 0.0 and g.max() <= 1.0


@pytest.mark.parametrize("name", OWN)
def test_own_transforms_share_mid_grey_and_white(name):
    p = RenderParams()
    x = np.array([[[0.18] * 3, [0.18 * 2.0**p.white_ev] * 3]])
    out, _ = _run(name, x)
    assert srgb_eotf(out[0, 0, 1]) == pytest.approx(p.mid_grey_out, abs=2e-3)
    assert out[0, 1, 1] == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("name", ALL)
def test_saturated_colours_stay_in_range(name):
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 1.0, (32, 32, 3)) ** 4 * 0.18 * 2.0 ** rng.uniform(-6, 9, (32, 32, 1))
    out, _ = _run(name, x)
    assert np.isfinite(out).all() and out.min() >= 0.0 and out.max() <= 1.0


def _oklab_hue(encoded):
    xyz = colour.RGB_to_XYZ(srgb_eotf(encoded), colour.RGB_COLOURSPACES["sRGB"])
    lab = colour.XYZ_to_Oklab(xyz)
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))


def test_chroma_skews_hue_less_than_per_channel_curve():
    """Per-channel curves turn a bright orange yellow; the chroma transform desaturates it
    towards white but keeps its hue angle (Oklab) close to the mid-grey-level one."""
    orange = np.array([1.0, 0.45, 0.05])
    x = np.stack([orange * 0.18, orange * 0.18 * 16])[None]

    def skew(name):
        h = _oklab_hue(_run(name, x)[0][0])
        return abs(h[1] - h[0])

    assert skew("reference") > 8.0
    assert skew("chroma") < 0.5 * skew("reference")


def test_rejects_unknown_transform():
    with pytest.raises(ValueError):
        RenderParams(display_transform="filmic")
