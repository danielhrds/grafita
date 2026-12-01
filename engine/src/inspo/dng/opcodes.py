"""Parsing of DNG opcode lists (DNG 1.7 spec, chapter 7)."""

import struct
from dataclasses import dataclass

import numpy as np

OPCODE_NAMES = {
    1: "WarpRectilinear",
    2: "WarpFisheye",
    3: "FixVignetteRadial",
    4: "FixBadPixelsConstant",
    5: "FixBadPixelsList",
    6: "TrimBounds",
    7: "MapTable",
    8: "MapPolynomial",
    9: "GainMap",
    10: "DeltaPerRow",
    11: "DeltaPerColumn",
    12: "ScalePerRow",
    13: "ScalePerColumn",
    14: "WarpRectilinear2",
}

FLAG_OPTIONAL = 1
FLAG_PREVIEW_SKIP = 2


@dataclass(frozen=True)
class Opcode:
    opcode_id: int
    version: int
    flags: int
    data: bytes

    @property
    def name(self) -> str:
        return OPCODE_NAMES.get(self.opcode_id, f"Unknown({self.opcode_id})")

    @property
    def optional(self) -> bool:
        return bool(self.flags & FLAG_OPTIONAL)


@dataclass(frozen=True)
class GainMap:
    top: int
    left: int
    bottom: int
    right: int
    plane: int
    planes: int
    row_pitch: int
    col_pitch: int
    spacing_v: float
    spacing_h: float
    origin_v: float
    origin_h: float
    gains: np.ndarray  # (points_v, points_h, map_planes)

    @property
    def is_identity(self) -> bool:
        return bool(np.all(self.gains == 1.0))


def parse_opcode_list(blob: bytes) -> list[Opcode]:
    """Opcode lists are always big-endian, regardless of the TIFF byte order."""
    (count,) = struct.unpack_from(">I", blob, 0)
    offset = 4
    ops = []
    for _ in range(count):
        opcode_id, version, flags, size = struct.unpack_from(">IIII", blob, offset)
        offset += 16
        ops.append(Opcode(opcode_id, version, flags, bytes(blob[offset : offset + size])))
        offset += size
    return ops


def parse_gain_map(op: Opcode) -> GainMap:
    if op.opcode_id != 9:
        raise ValueError(f"not a GainMap opcode: {op.name}")
    d = op.data
    top, left, bottom, right, plane, planes, row_pitch, col_pitch, nv, nh = struct.unpack_from(
        ">10I", d, 0
    )
    spacing_v, spacing_h, origin_v, origin_h = struct.unpack_from(">4d", d, 40)
    (map_planes,) = struct.unpack_from(">I", d, 72)
    gains = np.frombuffer(d, dtype=">f4", count=nv * nh * map_planes, offset=76)
    return GainMap(
        top,
        left,
        bottom,
        right,
        plane,
        planes,
        row_pitch,
        col_pitch,
        spacing_v,
        spacing_h,
        origin_v,
        origin_h,
        gains.astype(np.float32).reshape(nv, nh, map_planes),
    )
