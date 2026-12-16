import numpy as np
import pytest

from grafita.color.dng_matrix import camera_to_xyz, partial_adaptation, xy_to_cct
from grafita.color.spaces import (
    ACESCG_TO_XYZ_D50,
    D50_XY,
    D65_XY,
    OUTPUT_SPACES,
    XYZ_D50_TO_ACESCG,
    XYZ_to_xy,
    srgb_eotf,
    srgb_oetf,
    xy_to_XYZ,
)
from tests.conftest import CC, CM1, CM2

STD_A_XY = np.array([0.44757, 0.40745])


def test_cct_of_standard_illuminants():
    assert xy_to_cct(D65_XY)[0] == pytest.approx(6504, abs=5)
    assert xy_to_cct(STD_A_XY)[0] == pytest.approx(2856, abs=2)


def test_neutral_maps_to_d50_white(s25_metadata):
    cam = camera_to_xyz(s25_metadata)
    XYZ = cam.matrix @ s25_metadata.as_shot_neutral
    np.testing.assert_allclose(XYZ, xy_to_XYZ(D50_XY), atol=2e-3)


@pytest.mark.parametrize(
    ("white_xy", "cm", "expected_cct", "expected_weight"),
    [(D65_XY, CM1, 6504, 1.0), (STD_A_XY, CM2, 2856, 0.0)],
)
def test_neutral_at_calibration_illuminant(
    s25_metadata, white_xy, cm, expected_cct, expected_weight
):
    neutral = CC @ cm @ xy_to_XYZ(white_xy)
    cam = camera_to_xyz(s25_metadata, neutral=neutral / neutral[1])
    assert cam.cct == pytest.approx(expected_cct, abs=10)
    assert cam.weight == pytest.approx(expected_weight, abs=2e-3)
    np.testing.assert_allclose(cam.white_xy, white_xy, atol=1e-4)


def test_solver_converges_on_real_neutral(s25_metadata):
    cam = camera_to_xyz(s25_metadata)
    assert cam.iterations < 20
    assert 2856 < cam.cct < 6504
    assert 0.0 < cam.weight < 1.0


def test_partial_adaptation():
    white = STD_A_XY
    np.testing.assert_allclose(partial_adaptation(white, 1.0), np.eye(3))
    full = partial_adaptation(white, 0.0) @ xy_to_XYZ(D50_XY)
    np.testing.assert_allclose(XYZ_to_xy(full), white, atol=1e-6)
    assert full[1] == pytest.approx(1.0)
    half = XYZ_to_xy(partial_adaptation(white, 0.5) @ xy_to_XYZ(D50_XY))
    np.testing.assert_allclose(half, (white + D50_XY) / 2, atol=1e-6)


@pytest.mark.parametrize("temperature, tint", [(0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)])
def test_temperature_and_tint_shift_the_rendered_white(temperature, tint):
    from grafita.color.dng_matrix import TEMPERATURE_MIRED, TINT_DUV

    m = partial_adaptation(D50_XY, 1.0, temperature, tint)
    white = m @ xy_to_XYZ(D50_XY)
    assert white[1] == pytest.approx(1.0)
    cct0, duv0 = xy_to_cct(D50_XY)
    cct, duv = xy_to_cct(XYZ_to_xy(white))
    assert 1e6 / cct - 1e6 / cct0 == pytest.approx(TEMPERATURE_MIRED * temperature, abs=0.5)
    assert duv - duv0 == pytest.approx(-TINT_DUV * tint, abs=2e-4)


def test_fixed_white_renders_that_light_neutral():
    from grafita.color.dng_matrix import cct_to_xy

    ref = cct_to_xy(4000.0)
    m = partial_adaptation(STD_A_XY, 1.0, reference_xy=ref)
    # camera matrices map the camera white to D50, so XYZ of a 4000 K light is its
    # chromaticity adapted from the camera white to D50
    from grafita.color.spaces import bradford

    light = bradford(STD_A_XY, D50_XY) @ xy_to_XYZ(ref)
    np.testing.assert_allclose(XYZ_to_xy(m @ light), D50_XY, atol=1e-6)
    assert (m @ xy_to_XYZ(D50_XY))[1] == pytest.approx(1.0)
    # amount 0 is the light as recorded, the same as without a fixed white
    np.testing.assert_allclose(
        partial_adaptation(STD_A_XY, 0.0, reference_xy=ref), partial_adaptation(STD_A_XY, 0.0)
    )
    # fixing the white at the camera's own estimate changes nothing
    np.testing.assert_allclose(
        partial_adaptation(STD_A_XY, 1.0, reference_xy=STD_A_XY), np.eye(3), atol=1e-9
    )


def test_temperature_and_tint_add_to_partial_adaptation():
    """With no shift the matrix is the plain partial adaptation."""
    np.testing.assert_allclose(
        partial_adaptation(STD_A_XY, 0.3, 0.0, 0.0), partial_adaptation(STD_A_XY, 0.3)
    )


def test_working_space_round_trip_and_white():
    np.testing.assert_allclose(ACESCG_TO_XYZ_D50 @ XYZ_D50_TO_ACESCG, np.eye(3), atol=1e-12)
    d50_in_acescg = XYZ_D50_TO_ACESCG @ xy_to_XYZ(D50_XY)
    np.testing.assert_allclose(d50_in_acescg, np.ones(3), atol=1e-3)
    for m in OUTPUT_SPACES.values():
        np.testing.assert_allclose(m @ np.ones(3), np.ones(3), atol=1e-3)


def test_transfer_functions_invert():
    x = np.linspace(0, 1, 1001)
    np.testing.assert_allclose(srgb_eotf(srgb_oetf(x)), x, atol=1e-7)
