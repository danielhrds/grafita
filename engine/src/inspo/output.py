"""Writing rendered images: quantization, orientation and file formats."""

from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

# TIFF/EXIF orientation -> (rotations by 90 deg counter-clockwise, flip left-right first)
_ORIENT = {
    1: (0, False),
    2: (0, True),
    3: (2, False),
    4: (2, True),
    5: (1, True),
    6: (3, False),
    7: (3, True),
    8: (1, False),
}


def orient(img: np.ndarray, orientation: int) -> np.ndarray:
    k, flip = _ORIENT.get(orientation, (0, False))
    if flip:
        img = img[:, ::-1]
    return np.rot90(img, k)


def to_uint8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def to_uint16(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)


def save(img: np.ndarray, path: str | Path, quality: int = 92) -> Path:
    """Save display-encoded float RGB. Format from the extension: .jpg, .png or .tif (16 bit)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in (".tif", ".tiff"):
        tifffile.imwrite(path, to_uint16(img), photometric="rgb", compression="zlib")
    elif ext in (".jpg", ".jpeg"):
        Image.fromarray(to_uint8(img)).save(path, quality=quality, subsampling=0)
    elif ext == ".png":
        Image.fromarray(to_uint8(img)).save(path)
    else:
        raise ValueError(f"unsupported output format: {ext}")
    return path
