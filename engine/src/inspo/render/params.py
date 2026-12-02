"""Named, range-checked rendering parameters, loadable from TOML presets."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Spec:
    default: float
    lo: float
    hi: float
    doc: str


SPECS: dict[str, Spec] = {
    "exposure_ev": Spec(
        0.0, -6.0, 6.0, "exposure compensation on top of BaselineExposure and auto exposure"
    ),
    "auto_exposure": Spec(
        1.0, 0.0, 1.0, "strength of the automatic exposure (0 = BaselineExposure only)"
    ),
    "auto_key": Spec(
        0.59, 0.05, 2.0, "scene-linear value the auto exposure moves the anchor luminance to"
    ),
    "auto_highlight_weight": Spec(
        0.7, 0.0, 1.0, "anchor weight of the 99th percentile against the log-average luminance"
    ),
    "auto_max_boost_ev": Spec(3.0, 0.0, 8.0, "largest brightening the auto exposure may apply"),
    "auto_max_cut_ev": Spec(3.0, 0.0, 8.0, "largest darkening the auto exposure may apply"),
    "hot_pixel_sigma": Spec(
        40.0, 0.0, 200.0, "hot pixel threshold above the background, in noise units (0 = off)"
    ),
    "hot_pixel_ratio": Spec(8.0, 2.0, 50.0, "hot pixel threshold as a multiple of the background"),
    "hot_pixel_min_exposure_s": Spec(
        1.0, 0.0, 30.0, "hot pixel removal runs only at this exposure time or longer"
    ),
    "wb_adaptation": Spec(
        1.0, 0.0, 1.0, "how much the white balance neutralizes the scene light (1 = fully)"
    ),
    "contrast": Spec(1.2, 0.8, 2.0, "power of the tone curve; slope around mid grey"),
    "toe": Spec(0.01, 0.0, 0.1, "shadow compression; larger values deepen the toe"),
    "mid_grey_out": Spec(0.18, 0.05, 0.4, "display-linear value for scene mid grey (0.18)"),
    "white_ev": Spec(
        6.5, 2.0, 12.0, "stops above scene mid grey where the curve reaches display white"
    ),
}

OUTPUT_SPACES = ("srgb", "display-p3")


@dataclass(frozen=True)
class RenderParams:
    exposure_ev: float = SPECS["exposure_ev"].default
    auto_exposure: float = SPECS["auto_exposure"].default
    auto_key: float = SPECS["auto_key"].default
    auto_highlight_weight: float = SPECS["auto_highlight_weight"].default
    auto_max_boost_ev: float = SPECS["auto_max_boost_ev"].default
    auto_max_cut_ev: float = SPECS["auto_max_cut_ev"].default
    hot_pixel_sigma: float = SPECS["hot_pixel_sigma"].default
    hot_pixel_ratio: float = SPECS["hot_pixel_ratio"].default
    hot_pixel_min_exposure_s: float = SPECS["hot_pixel_min_exposure_s"].default
    wb_adaptation: float = SPECS["wb_adaptation"].default
    contrast: float = SPECS["contrast"].default
    toe: float = SPECS["toe"].default
    mid_grey_out: float = SPECS["mid_grey_out"].default
    white_ev: float = SPECS["white_ev"].default
    output_space: str = "srgb"

    def __post_init__(self):
        for f in fields(self):
            if f.name in SPECS:
                v, s = getattr(self, f.name), SPECS[f.name]
                if not s.lo <= v <= s.hi:
                    raise ValueError(f"{f.name}={v} outside [{s.lo}, {s.hi}]")
        if self.output_space not in OUTPUT_SPACES:
            raise ValueError(f"output_space must be one of {OUTPUT_SPACES}")

    @classmethod
    def from_toml(cls, path: str | Path) -> "RenderParams":
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        flat = {}
        for value in data.values():
            if isinstance(value, dict):
                flat.update(value)
        flat.update({k: v for k, v in data.items() if not isinstance(v, dict)})
        known = {f.name for f in fields(cls)}
        unknown = set(flat) - known
        if unknown:
            raise ValueError(f"unknown parameters in {path}: {sorted(unknown)}")
        return cls(**flat)
