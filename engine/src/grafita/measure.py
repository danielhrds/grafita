"""Measurements on regions of a DNG: illuminant implied by a neutral surface, and residual colour.

Regions are rectangles in fractions of the *displayed* image (after Orientation), so they can be
read off any oriented preview. For a region the photographer believes to be neutral:

- implied illuminant: the region's camera RGB used as the white balance neutral, solved with the
  DNG colour model (CCT, Duv, xy);
- Samsung illuminant: the same for AsShotNeutral;
- residual: the region after Samsung's white balance, in our pipeline (XYZ D50) and in the
  Samsung JPEG (Display P3, D65), both expressed as CIELAB a*b* of the region
  scaled to Y = 0.8 (L* ~ 92, a light grey), so the numbers do not depend on exposure or tone
  curve.
"""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import colour
import numpy as np

from .color.dng_matrix import camera_to_xyz
from .color.spaces import D50_XY, D65_XY
from .compare import SAMSUNG_SPACE, encoded_to_linear
from .dng.reader import DngImage
from .output import orient

TRIM_PERCENTILES = (5.0, 95.0)
REFERENCE_Y = 0.8  # residual reported as if the region were a light grey (L* ~ 92)


@dataclass(frozen=True)
class Region:
    label: str
    rect: tuple[float, float, float, float]  # x, y, w, h in fractions of the displayed image

    def __post_init__(self):
        x, y, w, h = self.rect
        if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x + 1e-9 and 0 < h <= 1 - y + 1e-9):
            raise ValueError(f"region {self.label!r}: rect {self.rect} outside the image")

    def slices(self, shape: tuple[int, int]) -> tuple[slice, slice]:
        hgt, wid = shape
        x, y, w, h = self.rect
        x0, y0 = round(x * wid), round(y * hgt)
        x1, y1 = max(x0 + 1, round((x + w) * wid)), max(y0 + 1, round((y + h) * hgt))
        return slice(y0, y1), slice(x0, x1)


@dataclass(frozen=True)
class RegionMeasurement:
    label: str
    pixels: int
    clipped_pct: float
    camera_rgb: np.ndarray  # trimmed mean, normalized camera RGB
    implied_cct: float
    implied_duv: float
    implied_xy: np.ndarray
    samsung_cct: float
    samsung_duv: float
    delta_uv: float  # CIE 1960 uv distance between implied and Samsung white
    residual_ab: tuple[float, float]  # ours, after Samsung WB, at L* ~ 92 (D50)
    uv_spread: float  # pixel-to-pixel chromaticity spread in the region (CIE 1960 uv, std)
    samsung_jpeg_ab: tuple[float, float] | None  # Samsung JPEG, at L* ~ 92 (D65)


def _uv(xy: np.ndarray) -> np.ndarray:
    return colour.xy_to_UCS_uv(np.asarray(xy))


def _trimmed_mean(pixels: np.ndarray) -> np.ndarray:
    """Mean over pixels whose brightness lies within the trim percentiles (rejects specks)."""
    lum = pixels.sum(axis=-1)
    lo, hi = np.percentile(lum, TRIM_PERCENTILES)
    keep = (lum >= lo) & (lum <= hi)
    return pixels[keep].mean(axis=0) if keep.any() else pixels.mean(axis=0)


def _ab_at_white(XYZ: np.ndarray, white_xy: np.ndarray) -> tuple[float, float]:
    lab = colour.XYZ_to_Lab(XYZ / XYZ[1] * REFERENCE_Y, white_xy)
    return float(lab[1]), float(lab[2])


def measure_regions(
    img: DngImage, regions: list[Region], samsung_jpeg: np.ndarray | None = None
) -> list[RegionMeasurement]:
    md = img.metadata
    lin = orient(img.linear(), md.orientation)
    clipped = orient((img.raw >= md.white_level.astype(img.raw.dtype)).any(axis=-1), md.orientation)
    sam = orient(samsung_jpeg, md.orientation) if samsung_jpeg is not None else None
    samsung_white = camera_to_xyz(md)
    p3_to_xyz = colour.RGB_COLOURSPACES[SAMSUNG_SPACE].matrix_RGB_to_XYZ

    results = []
    for region in regions:
        rows, cols = region.slices(lin.shape[:2])
        patch = lin[rows, cols].reshape(-1, 3).astype(np.float64)
        clip = clipped[rows, cols]
        valid = patch[~clip.ravel()]
        if valid.shape[0] == 0:
            raise ValueError(f"region {region.label!r} is entirely clipped")
        rgb = _trimmed_mean(valid)

        implied = camera_to_xyz(md, neutral=rgb / rgb[1])
        delta_uv = float(np.linalg.norm(_uv(implied.white_xy) - _uv(samsung_white.white_xy)))

        XYZ = samsung_white.matrix @ rgb
        residual = _ab_at_white(XYZ, D50_XY)

        per_px = valid @ samsung_white.matrix.T
        per_px = per_px[per_px.sum(axis=-1) > 0]
        uv = colour.xy_to_UCS_uv(per_px[:, :2] / per_px.sum(axis=-1, keepdims=True))
        spread = float(np.sqrt(uv.var(axis=0).sum()))

        sam_ab = None
        if sam is not None:
            s_patch = encoded_to_linear(sam[rows, cols]).reshape(-1, 3).astype(np.float64)
            s_xyz = p3_to_xyz @ _trimmed_mean(s_patch)
            sam_ab = _ab_at_white(s_xyz, D65_XY)

        results.append(
            RegionMeasurement(
                label=region.label,
                pixels=int(patch.shape[0]),
                clipped_pct=100.0 * float(clip.mean()),
                camera_rgb=rgb,
                implied_cct=implied.cct,
                implied_duv=implied.duv,
                implied_xy=implied.white_xy,
                samsung_cct=samsung_white.cct,
                samsung_duv=samsung_white.duv,
                delta_uv=delta_uv,
                residual_ab=residual,
                uv_spread=spread,
                samsung_jpeg_ab=sam_ab,
            )
        )
    return results


def load_regions_file(path: str | Path) -> list[tuple[Path, list[Region]]]:
    """TOML with [[file]] entries: path (relative to the TOML) and [[file.region]] label/rect."""
    path = Path(path)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    out = []
    for entry in data.get("file", []):
        regions = [Region(r["label"], tuple(r["rect"])) for r in entry.get("region", [])]
        out.append((path.parent / entry["path"], regions))
    return out
