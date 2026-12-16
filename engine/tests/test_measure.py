import numpy as np
import pytest

from grafita.color.spaces import D65_XY, xy_to_XYZ
from grafita.dng.reader import read_dng
from grafita.measure import Region, load_regions_file, measure_regions
from tests.conftest import CC, CM1, write_linear_dng

AS_SHOT = np.array([497 / 1024, 1.0, 552 / 1024])


def _image(tmp_path, patch_rgb, background=AS_SHOT):
    """Sensor 8x12 (displayed 12x8 after orientation 6). The patch occupies sensor rows 4..7,
    cols 0..3, which is the top-left 4x4 block of the displayed image."""
    data = np.empty((8, 12, 3))
    data[:] = background * 0.3
    data[4:8, 0:4] = patch_rgb * 0.3
    raw = (data * 65535).round().astype(np.uint16)
    return read_dng(write_linear_dng(tmp_path / "m.dng", raw, white=65535))


TOP_LEFT = Region("patch", (0.0, 0.0, 0.5, 4 / 12))


def test_region_follows_orientation(tmp_path):
    patch = np.array([0.9, 1.0, 0.2])
    m = measure_regions(_image(tmp_path, patch), [TOP_LEFT])[0]
    assert m.pixels == 16
    np.testing.assert_allclose(m.camera_rgb / m.camera_rgb[1], patch, atol=1e-4)


def test_patch_equal_to_as_shot_neutral_has_no_residual(tmp_path):
    m = measure_regions(_image(tmp_path, AS_SHOT), [TOP_LEFT])[0]
    assert m.delta_uv < 1e-4
    assert abs(m.implied_cct - m.samsung_cct) < 2
    # not exactly 0: the ForwardMatrix is stored in 1/1024 steps, so neutral lands near D50
    assert np.hypot(*m.residual_ab) < 0.2


def test_implied_illuminant_of_d65_neutral(tmp_path):
    d65_cam = CC @ CM1 @ xy_to_XYZ(D65_XY)
    m = measure_regions(_image(tmp_path, d65_cam / d65_cam[1]), [TOP_LEFT])[0]
    assert m.implied_cct == pytest.approx(6504, abs=10)
    np.testing.assert_allclose(m.implied_xy, D65_XY, atol=2e-4)
    # Samsung balanced for a warmer light, so a D65-neutral surface renders bluish
    assert m.residual_ab[1] < -5


def test_rejects_region_outside_image():
    with pytest.raises(ValueError):
        Region("bad", (0.8, 0.0, 0.5, 0.1))


def test_regions_file(tmp_path):
    (tmp_path / "r.toml").write_text(
        '[[file]]\npath = "a.dng"\n[[file.region]]\nlabel = "paper"\nrect = [0.1, 0.2, 0.3, 0.4]\n',
        encoding="utf-8",
    )
    [(path, regions)] = load_regions_file(tmp_path / "r.toml")
    assert path == tmp_path / "a.dng"
    assert regions == [Region("paper", (0.1, 0.2, 0.3, 0.4))]
