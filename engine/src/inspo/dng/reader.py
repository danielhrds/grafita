"""Reader for LinearRaw DNG files (demosaiced RGB, as written by Samsung Expert RAW / Pro mode).

Decoding of the compressed payload (JPEG XL, compression 52546, or lossless JPEG, compression 7)
is delegated to tifffile + imagecodecs. This module turns the TIFF structure into normalized
scene-referred camera RGB plus the metadata needed for colour processing.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
import tifffile

from .opcodes import Opcode, parse_gain_map, parse_opcode_list

PHOTOMETRIC_LINEAR_RAW = 34892


class UnsupportedDngError(ValueError):
    pass


def _rationals(value) -> np.ndarray:
    """tifffile returns (S)RATIONAL arrays flattened as numerator, denominator pairs."""
    v = np.asarray(value, dtype=np.float64).reshape(-1, 2)
    return v[:, 0] / v[:, 1]


def _matrix(tags, name: str) -> np.ndarray | None:
    if name not in tags:
        return None
    return _rationals(tags[name].value).reshape(3, 3)


def _vector(tags, name: str) -> np.ndarray | None:
    if name not in tags:
        return None
    return _rationals(tags[name].value)


def _scalar(tags, name: str, default: float) -> float:
    if name not in tags:
        return default
    v = tags[name].value
    if isinstance(v, tuple) and len(v) == 2:
        return float(Fraction(int(v[0]), int(v[1])))
    return float(np.ravel(v)[0])


@dataclass(frozen=True)
class DngMetadata:
    path: Path
    make: str
    model: str
    unique_camera_model: str
    dng_version: tuple[int, ...]
    width: int
    height: int
    bits_per_sample: int
    compression: int
    orientation: int
    black_level: np.ndarray  # (rows, cols, samples) repeat pattern
    white_level: np.ndarray  # (samples,)
    as_shot_neutral: np.ndarray  # camera RGB of the scene white
    baseline_exposure: float
    color_matrix: tuple[np.ndarray, np.ndarray | None]
    forward_matrix: tuple[np.ndarray | None, np.ndarray | None]
    camera_calibration: tuple[np.ndarray | None, np.ndarray | None]
    calibration_illuminant: tuple[int, int | None]
    analog_balance: np.ndarray
    noise_profile: np.ndarray | None  # (samples, 2): scale, offset per plane
    active_area: tuple[int, int, int, int]  # top, left, bottom, right
    default_crop: tuple[int, int, int, int]  # origin x, origin y, width, height
    opcodes: dict[str, list[Opcode]]
    has_profile_gain_table_map: bool
    iso: int | None
    exposure_time: float | None
    f_number: float | None
    has_preview: bool
    exif: dict = field(repr=False, default_factory=dict)


@dataclass
class DngImage:
    metadata: DngMetadata
    raw: np.ndarray  # integer samples, cropped to ActiveArea + DefaultCrop, (H, W, 3)

    def linear(self, dtype=np.float32) -> np.ndarray:
        """Camera RGB normalized so that black is 0 and WhiteLevel is 1. Not clipped."""
        return normalize(self.raw, self.metadata, dtype)


def _black_pattern(tags, samples: int) -> np.ndarray:
    rows, cols = tags["BlackLevelRepeatDim"].value if "BlackLevelRepeatDim" in tags else (1, 1)
    if "BlackLevel" not in tags:
        return np.zeros((rows, cols, samples))
    value = tags["BlackLevel"].value
    if tags["BlackLevel"].dtype in (5, 10):  # RATIONAL / SRATIONAL
        values = _rationals(value)
    else:
        values = np.asarray(value, dtype=np.float64).ravel()
    if values.size == 1:
        values = np.repeat(values, rows * cols * samples)
    return values.reshape(rows, cols, samples)


def read_metadata(tif: tifffile.TiffFile, path: Path) -> DngMetadata:
    page = tif.pages[0]
    tags = page.tags
    if "DNGVersion" not in tags:
        raise UnsupportedDngError(f"{path}: not a DNG (no DNGVersion tag)")
    if int(page.photometric) != PHOTOMETRIC_LINEAR_RAW:
        raise UnsupportedDngError(
            f"{path}: photometric {int(page.photometric)} not supported, only LinearRaw"
        )
    if "LinearizationTable" in tags:
        raise UnsupportedDngError(f"{path}: LinearizationTable not supported yet")
    if "BlackLevelDeltaH" in tags or "BlackLevelDeltaV" in tags:
        raise UnsupportedDngError(f"{path}: BlackLevelDelta tags not supported yet")

    samples = int(page.samplesperpixel)
    height, width = page.shape[:2]
    exif = dict(tags["ExifTag"].value) if "ExifTag" in tags else {}

    opcodes = {
        name: parse_opcode_list(tags[name].value)
        for name in ("OpcodeList1", "OpcodeList2", "OpcodeList3")
        if name in tags
    }

    active = (
        tuple(int(v) for v in tags["ActiveArea"].value)
        if "ActiveArea" in tags
        else (0, 0, height, width)
    )
    if "DefaultCropOrigin" in tags:
        ox, oy = _rationals_or_ints(tags["DefaultCropOrigin"].value)
        cw, ch = _rationals_or_ints(tags["DefaultCropSize"].value)
        crop = (int(ox), int(oy), int(cw), int(ch))
    else:
        crop = (0, 0, active[3] - active[1], active[2] - active[0])

    noise = None
    if "NoiseProfile" in tags:
        noise = np.asarray(tags["NoiseProfile"].value, dtype=np.float64).reshape(-1, 2)

    exposure_time = exif.get("ExposureTime")
    f_number = exif.get("FNumber")
    iso = exif.get("ISOSpeedRatings")

    ab = _vector(tags, "AnalogBalance")
    return DngMetadata(
        path=path,
        make=str(tags["Make"].value) if "Make" in tags else "",
        model=str(tags["Model"].value) if "Model" in tags else "",
        unique_camera_model=str(tags["UniqueCameraModel"].value),
        dng_version=tuple(bytes(tags["DNGVersion"].value)),
        width=width,
        height=height,
        bits_per_sample=int(np.ravel(tags["BitsPerSample"].value)[0]),
        compression=int(page.compression),
        orientation=int(tags["Orientation"].value) if "Orientation" in tags else 1,
        black_level=_black_pattern(tags, samples),
        white_level=np.broadcast_to(
            np.asarray(tags["WhiteLevel"].value, dtype=np.float64), (samples,)
        ).copy(),
        as_shot_neutral=_vector(tags, "AsShotNeutral"),
        baseline_exposure=_scalar(tags, "BaselineExposure", 0.0),
        color_matrix=(_matrix(tags, "ColorMatrix1"), _matrix(tags, "ColorMatrix2")),
        forward_matrix=(_matrix(tags, "ForwardMatrix1"), _matrix(tags, "ForwardMatrix2")),
        camera_calibration=(
            _matrix(tags, "CameraCalibration1"),
            _matrix(tags, "CameraCalibration2"),
        ),
        calibration_illuminant=(
            int(tags["CalibrationIlluminant1"].value) if "CalibrationIlluminant1" in tags else 0,
            int(tags["CalibrationIlluminant2"].value) if "CalibrationIlluminant2" in tags else None,
        ),
        analog_balance=ab if ab is not None else np.ones(samples),
        noise_profile=noise,
        active_area=active,
        default_crop=crop,
        opcodes=opcodes,
        has_profile_gain_table_map="ProfileGainTableMap" in tags,
        iso=int(iso) if iso is not None else None,
        exposure_time=_ratio(exposure_time),
        f_number=_ratio(f_number),
        has_preview=bool(page.pages),
        exif=exif,
    )


def _ratio(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, tuple):
        return v[0] / v[1]
    return float(v)


def _rationals_or_ints(value) -> np.ndarray:
    v = np.asarray(value, dtype=np.float64).ravel()
    return v.reshape(-1, 2)[:, 0] / v.reshape(-1, 2)[:, 1] if v.size == 4 else v


def _check_opcodes(md: DngMetadata) -> None:
    """Fail loudly on opcodes that would change the image and that we do not implement."""
    for list_name, ops in md.opcodes.items():
        for op in ops:
            if op.opcode_id == 9 and parse_gain_map(op).is_identity:
                continue
            if op.optional:
                continue
            raise UnsupportedDngError(
                f"{md.path}: {list_name} contains non-optional {op.name}, not implemented"
            )


def normalize(raw: np.ndarray, md: DngMetadata, dtype=np.float32) -> np.ndarray:
    h, w = raw.shape[:2]
    black = md.black_level
    out = raw.astype(dtype)
    if np.any(black):
        rows, cols, _ = black.shape
        tiled = np.tile(black, (-(-h // rows), -(-w // cols), 1))[:h, :w]
        out -= tiled.astype(dtype)
        scale = (md.white_level - black.mean(axis=(0, 1))).astype(dtype)
    else:
        scale = md.white_level.astype(dtype)
    out /= scale
    return out


def read_dng(path: str | Path) -> DngImage:
    path = Path(path)
    with tifffile.TiffFile(path) as tif:
        md = read_metadata(tif, path)
        _check_opcodes(md)
        raw = tif.pages[0].asarray()
    top, left, bottom, right = md.active_area
    raw = raw[top:bottom, left:right]
    ox, oy, cw, ch = md.default_crop
    raw = raw[oy : oy + ch, ox : ox + cw]
    return DngImage(md, raw)


def read_preview(path: str | Path) -> np.ndarray | None:
    """Largest embedded preview (Samsung stores its own full-size rendering), as 8-bit RGB."""
    with tifffile.TiffFile(Path(path)) as tif:
        subs = tif.pages[0].pages
        if not subs:
            return None
        best = max(subs, key=lambda p: p.shape[0] * p.shape[1])
        return best.asarray()
