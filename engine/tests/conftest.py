import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

DATASET = Path(os.environ.get("GRAFITA_DATASET", Path(__file__).resolve().parents[3] / "dataset"))


def _m(values):
    return np.array(values, dtype=np.float64).reshape(3, 3) / 1024.0


# Galaxy S25 Ultra profile (identical in Pro and Expert RAW files).
CM1 = _m([811, -182, -131, -341, 1330, 17, -109, 352, 431])  # D65
CM2 = _m([1765, -1056, -223, 21, 1065, -178, 86, 155, 434])  # Standard light A
FM1 = _m([633, 133, 221, 170, 822, 32, 16, -474, 1303])
FM2 = _m([371, 238, 379, -80, 899, 206, -168, -1059, 2072])
CC = np.diag([1002, 1024, 1020]) / 1024.0


@pytest.fixture
def s25_metadata():
    return SimpleNamespace(
        as_shot_neutral=np.array([497 / 1024, 1.0, 69 / 128]),
        analog_balance=np.ones(3),
        color_matrix=(CM1, CM2),
        forward_matrix=(FM1, FM2),
        camera_calibration=(CC, CC),
        calibration_illuminant=(21, 17),
    )


def _srational(m):
    out = []
    for v in np.ravel(m):
        out += [round(v * 1024), 1024]
    return out


def write_linear_dng(path, data, *, black=0, white=4095, extra=None, crop=None):
    """Minimal uncompressed LinearRaw DNG with the S25 colour profile."""
    h, w, _ = data.shape
    cx, cy, cw, ch = crop or (0, 0, w, h)
    tags = [
        (50706, 1, 4, (1, 7, 0, 0), True),  # DNGVersion
        (50708, 2, 0, "Test Camera", True),  # UniqueCameraModel
        (50714, 3, 3, (black,) * 3, True),  # BlackLevel
        (50717, 3, 3, (white,) * 3, True),  # WhiteLevel
        (50719, 4, 2, (cx, cy), True),  # DefaultCropOrigin
        (50720, 4, 2, (cw, ch), True),  # DefaultCropSize
        (50721, 10, 9, _srational(CM1), True),
        (50722, 10, 9, _srational(CM2), True),
        (50723, 10, 9, _srational(CC), True),  # CameraCalibration1
        (50724, 10, 9, _srational(CC), True),  # CameraCalibration2
        (50728, 5, 3, (497, 1024, 1024, 1024, 552, 1024), True),  # AsShotNeutral
        (50730, 10, 1, (3, 1), True),  # BaselineExposure
        (50778, 3, 1, 21, True),
        (50779, 3, 1, 17, True),
        (50964, 10, 9, _srational(FM1), True),
        (50965, 10, 9, _srational(FM2), True),
        (274, 3, 1, 6, True),  # Orientation
    ]
    tags += extra or []
    tifffile.imwrite(path, data, photometric=34892, planarconfig="contig", extratags=tags)
    return path
