import struct

import numpy as np
import pytest

from grafita.dng.reader import UnsupportedDngError, read_dng, read_preview
from grafita.output import orient
from grafita.render.params import RenderParams
from grafita.render.reference import render
from tests.conftest import DATASET, write_linear_dng


def _gain_map_opcode(gain: float) -> bytes:
    params = struct.pack(">10I", 0, 0, 8, 8, 0, 3, 1, 1, 1, 1)
    params += struct.pack(">4d", 1.0, 1.0, 0.0, 0.0) + struct.pack(">I", 1)
    params += struct.pack(">f", gain)
    return struct.pack(">I", 1) + struct.pack(">IIII", 9, 0x01030000, 0, len(params)) + params


@pytest.fixture
def ramp():
    rng = np.random.default_rng(0)
    return rng.integers(64, 4096, size=(8, 12, 3), dtype=np.uint16)


def test_reads_metadata_and_pixels(tmp_path, ramp):
    img = read_dng(write_linear_dng(tmp_path / "a.dng", ramp))
    md = img.metadata
    assert (md.width, md.height) == (12, 8)
    assert md.baseline_exposure == 3.0
    assert md.orientation == 6
    assert md.calibration_illuminant == (21, 17)
    np.testing.assert_allclose(md.as_shot_neutral, [497 / 1024, 1.0, 552 / 1024])
    np.testing.assert_array_equal(img.raw, ramp)
    np.testing.assert_allclose(img.linear(), ramp / 4095.0, rtol=1e-6)


def test_black_level_and_default_crop(tmp_path, ramp):
    path = write_linear_dng(tmp_path / "b.dng", ramp, black=64, crop=(2, 1, 8, 6))
    img = read_dng(path)
    assert img.raw.shape == (6, 8, 3)
    np.testing.assert_array_equal(img.raw, ramp[1:7, 2:10])
    np.testing.assert_allclose(img.linear(), (ramp[1:7, 2:10] - 64) / (4095 - 64), rtol=1e-6)


def test_identity_gain_map_is_accepted(tmp_path, ramp):
    extra = [(51009, 7, 0, _gain_map_opcode(1.0), True)]
    img = read_dng(write_linear_dng(tmp_path / "c.dng", ramp, extra=extra))
    assert [op.name for op in img.metadata.opcodes["OpcodeList2"]] == ["GainMap"]


def test_non_identity_gain_map_is_rejected(tmp_path, ramp):
    extra = [(51009, 7, 0, _gain_map_opcode(1.5), True)]
    with pytest.raises(UnsupportedDngError, match="GainMap"):
        read_dng(write_linear_dng(tmp_path / "d.dng", ramp, extra=extra))


def test_orientation_6_rotates_clockwise():
    a = np.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(orient(a, 6), [[3, 0], [4, 1], [5, 2]])


def test_render_synthetic_grey_is_neutral(tmp_path):
    neutral = np.array([497 / 1024, 1.0, 552 / 1024])
    grey = np.broadcast_to(neutral * 0.18 / 8 * 65535, (4, 4, 3)).round().astype(np.uint16)
    img = read_dng(write_linear_dng(tmp_path / "g.dng", grey, white=65535))
    res = render(img, RenderParams(auto_exposure=0.0))
    px = res.image[0, 0]
    assert np.ptp(px) < 2e-3  # neutral camera value renders as display grey
    assert px[1] == pytest.approx(0.4614, abs=5e-3)  # 0.18 display-linear in sRGB encoding


DNGS = sorted(DATASET.rglob("*.dng")) if DATASET.is_dir() else []


@pytest.mark.skipif(not DNGS, reason="dataset not available (set GRAFITA_DATASET)")
@pytest.mark.parametrize("path", DNGS, ids=lambda p: p.name)
def test_dataset_file(path):
    img = read_dng(path)
    md = img.metadata
    assert img.raw.shape == (md.default_crop[3], md.default_crop[2], 3)
    if md.cfa is not None:
        # Camera2 mosaics: uncompressed, lens shading lifts the corners above white
        assert md.compression == 1
        assert img.raw.max() < 65535
    else:
        assert md.compression in (7, 52546)
        # 14-bit Expert RAW files (50 and 200 MP) store a few values slightly above WhiteLevel
        assert np.all(img.raw.max(axis=(0, 1)) <= md.white_level * 1.03)
        preview = read_preview(path)
        assert preview is not None and preview.shape[:2] == img.raw.shape[:2]
    ref = render(img, RenderParams(auto_exposure=0.0), bin_factor=8)
    assert np.isfinite(ref.image).all()
    assert ref.image.min() >= 0.0 and ref.image.max() <= 1.0
    # at BaselineExposure nothing reaches display white unless the DNG itself is clipped there
    if ref.stats["raw_clipped_pct"] == 0:
        assert ref.stats["display_white_pct"] < 0.01
    # auto exposure may push small light sources to white, never a visible part of the frame
    res = render(img, RenderParams(), bin_factor=8)
    assert res.stats["display_white_pct"] < 0.5
