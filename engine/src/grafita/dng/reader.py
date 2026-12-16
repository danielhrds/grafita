"""Reader for DNG files: LinearRaw (demosaiced RGB, as written by Samsung Expert RAW / Pro mode)
and uncompressed 2 x 2 Bayer mosaics (as written by Camera2 apps).

Decoding of the compressed payload (JPEG XL, compression 52546, or lossless JPEG, compression 7)
is delegated to tifffile + imagecodecs. This module turns the TIFF structure into normalized
scene-referred camera RGB plus the metadata needed for colour processing.
"""

from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import tifffile

from .bayer import apply_gain_map, demosaic
from .opcodes import Opcode, parse_gain_map, parse_opcode_list

PHOTOMETRIC_LINEAR_RAW = 34892
PHOTOMETRIC_CFA = 32803
# Levels of a demosaiced mosaic as stored (see core/src/dng.rs): the offset keeps noise below
# black, the range leaves room for lens-shading gains above white.
MOSAIC_BLACK = 512.0
MOSAIC_RANGE = 8191.0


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
    # colours of a 2 x 2 Bayer pattern (0 R, 1 G, 2 B) from ActiveArea's top left; None for LinearRaw
    cfa: tuple[int, int, int, int] | None = None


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
    cfa = None
    if int(page.photometric) == PHOTOMETRIC_CFA:
        if tuple(tags["CFARepeatPatternDim"].value) != (2, 2):
            raise UnsupportedDngError(f"{path}: only 2 x 2 CFA patterns are supported")
        if "CFAPlaneColor" in tags and tuple(tags["CFAPlaneColor"].value) != (0, 1, 2):
            raise UnsupportedDngError(f"{path}: CFAPlaneColor other than red, green, blue")
        if (int(tags["CFALayout"].value) if "CFALayout" in tags else 1) != 1:
            raise UnsupportedDngError(f"{path}: CFALayout other than rectangular")
        cfa = tuple(int(v) for v in tags["CFAPattern"].value)
        if sorted(cfa) != [0, 1, 1, 2]:
            raise UnsupportedDngError(f"{path}: CFA pattern is not Bayer")
    elif int(page.photometric) != PHOTOMETRIC_LINEAR_RAW:
        raise UnsupportedDngError(
            f"{path}: photometric {int(page.photometric)} not supported, only LinearRaw and CFA"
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
        analog_balance=ab if ab is not None else np.ones(3),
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
        cfa=cfa,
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
            if md.cfa is not None and list_name == "OpcodeList2" and op.opcode_id == 9:
                continue  # applied by _read_mosaic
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
    if md.cfa is not None:
        return _read_mosaic(raw, md)
    top, left, bottom, right = md.active_area
    raw = raw[top:bottom, left:right]
    ox, oy, cw, ch = md.default_crop
    raw = raw[oy : oy + ch, ox : ox + cw]
    return DngImage(md, raw)


def _read_mosaic(raw: np.ndarray, md: DngMetadata) -> DngImage:
    """Black subtracted and scaled to 0..1 at white, OpcodeList2 GainMaps applied, demosaiced and
    stored as integers on a finer scale whose levels replace the file's."""
    if md.compression != 1 or raw.dtype != np.uint16:
        raise UnsupportedDngError(f"{md.path}: only uncompressed 16-bit mosaics are supported")
    top, left, bottom, right = md.active_area
    m = raw[top:bottom, left:right].astype(np.float32)
    h, w = m.shape
    black = md.black_level[:, :, 0].astype(np.float32)
    rows, cols = black.shape
    m -= np.tile(black, (-(-h // rows), -(-w // cols)))[:h, :w]
    m *= np.float32(1.0) / (np.float32(md.white_level[0]) - black.mean(dtype=np.float32))
    for op in md.opcodes.get("OpcodeList2", []):
        if op.opcode_id == 9:
            apply_gain_map(m, parse_gain_map(op))
    rgb = demosaic(m, md.cfa)
    ox, oy, cw, ch = md.default_crop
    rgb = rgb[oy : oy + ch, ox : ox + cw]
    out = np.clip(np.round(rgb * np.float32(MOSAIC_RANGE) + np.float32(MOSAIC_BLACK)), 0, 65535)
    md = replace(
        md,
        black_level=np.full((1, 1, 3), MOSAIC_BLACK),
        white_level=np.full(3, MOSAIC_BLACK + MOSAIC_RANGE),
    )
    return DngImage(md, out.astype(np.uint16))


def read_preview(path: str | Path) -> np.ndarray | None:
    """Largest embedded preview (Samsung stores its own full-size rendering), as 8-bit RGB."""
    with tifffile.TiffFile(Path(path)) as tif:
        subs = tif.pages[0].pages
        if not subs:
            return None
        best = max(subs, key=lambda p: p.shape[0] * p.shape[1])
        return best.asarray()
