"""Neutral reference tone curve.

    y = s1 * (x / (x + s0)) ** p          (hyperbolic shoulder, asymptote s1)
    out = (1 + t) * y**2 / (y + t)        (toe)

s0 and s1 are solved so that scene mid grey 0.18 maps to `mid_grey_out` and scene
0.18 * 2**white_ev maps exactly to 1. The curve is strictly increasing, 0 at 0, and only reaches
1 at the white point, so scene values below it never clip.
"""

from dataclasses import dataclass

import numpy as np

SCENE_GREY = 0.18


@dataclass(frozen=True)
class ToneCurve:
    contrast: float
    toe: float
    mid_grey_out: float
    white_ev: float

    def __post_init__(self):
        object.__setattr__(self, "_coeffs", self._solve())

    @property
    def white_scene(self) -> float:
        return SCENE_GREY * 2.0**self.white_ev

    def _solve(self) -> tuple[float, float]:
        p, t, m, w = self.contrast, self.toe, self.mid_grey_out, self.white_scene
        # value before the toe that lands on m after it: (1+t) y^2 - m y - m t = 0
        y_grey = (m + np.sqrt(m * m + 4.0 * (1.0 + t) * m * t)) / (2.0 * (1.0 + t))
        r = y_grey ** (1.0 / p)  # y_grey relative to white (y_white = 1)
        if r * w <= SCENE_GREY:
            raise ValueError("white point too close to mid grey for this contrast")
        s0 = SCENE_GREY * w * (1.0 - r) / (r * w - SCENE_GREY)
        s1 = 1.0 / (w / (w + s0)) ** p
        return float(s0), float(s1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        s0, s1 = self._coeffs
        p, t = self.contrast, self.toe
        x = np.maximum(x, 0.0)
        y = x / (x + s0)
        np.power(y, p, out=y)
        y *= s1
        if t > 0.0:
            out = y * y
            out /= y + t
            out *= 1.0 + t
        else:
            out = y
        np.minimum(out, 1.0, out=out)
        return out
