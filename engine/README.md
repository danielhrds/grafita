# engine

Desktop reference of the rendering engine, in Python. It reads Galaxy S25 Ultra DNGs (LinearRaw
from Expert RAW and Pro mode, plus uncompressed Bayer mosaics from Camera2 apps) and renders them
through the pipeline below. The Rust core in `../core` is ported from it and checked against it.

```
DNG (JPEG XL or lossless JPEG)
  -> normalize (black/white level, ActiveArea, DefaultCrop), demosaic Bayer files
  -> hot pixel repair (long exposures)
  -> camera RGB to XYZ D50 (AsShotNeutral, ForwardMatrix interpolated by CCT), white balance
  -> ACEScg, BaselineExposure + auto exposure + exposure_ev
  -> streaks, halation, highlight compression        (exposed scene-linear light)
  -> display transform into sRGB or Display P3
  -> finish, grain, sRGB transfer function
```

Samsung's tone mapping (the ProfileGainTableMap in Expert RAW files) is ignored on purpose, so
exposure is set by the engine. GainMap opcodes on LinearRaw files are accepted only when they
are identity; anything else raises instead of rendering silently wrong.

## Modules

Each module's docstring describes its model and the reasoning behind it.

| module | what it does |
|---|---|
| `dng/reader`, `dng/opcodes`, `dng/bayer` | TIFF structure, colour tags, opcodes, Malvar-He-Cutler demosaic |
| `color/` | DNG colour model, colour spaces, Oklab |
| `render/exposure` | auto exposure from a blend of highlights and log-average, or following the camera's own preview |
| `render/defects` | hot pixels on long exposures |
| `render/tone` | neutral hyperbolic tone curve with toe (ACES 2 SDR ramp within one code value with the right settings) |
| `render/display` | display transforms: `reference`, `chroma`, `agx`, `aces2`, `lut`; per-hue controls, split toning, shadow lift |
| `render/lut` | 3D film table from scene-linear ACEScg, log2 input, tetrahedral |
| `render/couplers` | spatial development inhibition (DIR couplers) ahead of the film table |
| `render/lights` | hue and chroma of saturated lights the film table washes out |
| `render/glow` | light spill: coloured light carried onto nearby surfaces, bloom |
| `render/highlights` | local compression of very bright regions, edge-aware |
| `render/halation` | red halo around bright points, three reflections off the film base |
| `render/streaks` | anamorphic streaks from lights in the frame |
| `render/finish` | Oklab finish: mid darken, S curve, highlight warmth, saturation, soften |
| `render/grain` | luminance grain, size scaled to the frame, seeded from the image |
| `render/params` | every parameter with its default, range and meaning |

## Setup and usage

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync                                               # uv sync --extra study for aces2
uv run grafita info photo.dng
uv run grafita render photo.dng -o photo.jpg            # .jpg, .png or .tif (16 bit)
uv run grafita render photo.dng -o photo.jpg --preset presets/neutral.toml
uv run grafita batch [folder] -o out/batch              # renders, report.csv, contact-sheet.jpg
```

`batch` defaults to `$GRAFITA_DATASET`, or `../../dataset` relative to this folder. It compares each
render with the Samsung JPEG embedded in the DNG, with exposure and colour distances reported
separately (`matched_*` columns: a second render in Display P3 with the median luminance matched).

Presets are TOML files of parameters; names, defaults and ranges are in `src/grafita/render/params.py`.

## Measuring neutral surfaces

```
uv run grafita measure photo.dng --region paper:0.35,0.58,0.20,0.10
uv run grafita measure --regions path/to/session/regions.toml --csv out/session.csv
uv run grafita measure photo.dng --annotate out/preview --grid     # preview with a 10 % grid
```

Regions are `x, y, w, h` in fractions of the displayed image. For each region it reports the
illuminant the region implies if neutral (CCT, Duv) next to AsShotNeutral's and their distance in
CIE 1960 uv, the region's CIELAB a\*b\* after white balance in our render and in the Samsung JPEG
(scaled to L\* ≈ 92, so exposure and tone do not count), and the chromaticity spread inside it. A
regions file lists `[[file]]` entries with a `path` and `[[file.region]]` entries with `label` and
`rect`.

## Tests

```
uv run pytest
```

Tests with real files run when the dataset folder exists and are skipped otherwise.
