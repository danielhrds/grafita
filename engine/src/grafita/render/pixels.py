"""Small array helpers shared by the render stages."""

import numpy as np


def bin_pixels(x: np.ndarray, factor: int) -> np.ndarray:
    """Box average over factor x factor blocks. Valid on linear data only."""
    if factor <= 1:
        return x
    h, w, c = x.shape
    h2, w2 = h // factor, w // factor
    x = x[: h2 * factor, : w2 * factor]
    return x.reshape(h2, factor, w2, factor, c).mean(axis=(1, 3), dtype=np.float32)


def apply_matrix(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    h, w, _ = x.shape
    return (x.reshape(-1, 3) @ m.T.astype(np.float32)).reshape(h, w, 3)
