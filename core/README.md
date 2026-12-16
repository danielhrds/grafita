# grafita-core

Production render core in Rust, for the phone. The Python engine in `engine/` stays the
reference: each stage here is ported from it and checked against it on real frames before it is
used (largest difference in float and in 8-bit output).

## Stages

| stage | module | status |
|---|---|---|
| halation | `halation` | identical to the reference (float difference 0) |
| local highlight compression | `highlights` | float difference under 2e-5, 8-bit identical |
| 3D film table (tetrahedral, log2 input) | `lut` | float difference 1.2e-7; 8-bit 1 level in under 0.001 % of pixels |
| colour of saturated lights | `lights` | float difference under 8e-4; 8-bit 1 level in under 0.01 % |
| finish (soften, saturation, warmth, mid darken, S curve) | `finish` | float difference under 2e-6; 8-bit 1 level in under 0.01 % |
| grain | `grain` | own random numbers; same standard deviation per tone band as the reference |
| whole film render | `pipeline` | 8-bit 1 level in under 0.01 % of pixels without grain |

Input comes straight from the DNG: `dng` reads the TIFF structure and the colour, crop and
opcode tags of LinearRaw files and decodes their image data, JPEG XL (Expert RAW) or lossless
JPEG (Pro mode, `ljpeg`), pixel-identical to the reference reader on lossless files; `scene` turns the samples into upright, exposed ACEScg with
the DNG colour model (interpolated ForwardMatrix, AsShotNeutral white), the white balance
controls, automatic exposure and hot pixel repair on long exposures (relative difference to the
reference under 4e-4, same exposure and same hot pixels). The grain of a photo opened from its file is seeded
from the file's bytes (`dng::seed`), so the same photo gets the same grain on every device.

`pipeline::Preview` is the interactive render: the frame is reduced once (sizes in the
parameters are fractions of the long side, so a reduced frame renders as a reduced copy of the
full render) and every step keeps its result, so moving a slider re-runs only the steps that
read that parameter or depend on one that ran. Grain on the preview is seeded from the scene, so
it holds still while sliders move, and drawn weaker so it looks as the full render's grain does
when shown at the preview's size.

Shared pieces: `resample` (box and near-Gaussian blurs with float64 sums, Pillow's bilinear and
bicubic resize and block reduce), `color` (matrices and Oklab), `params` (names and defaults of
the reference's render parameters).

## Files

- `.ilut`: 3D table. Magic `ILUT`, version u32 (1), size u32, ev_min f32, ev_max f32, grey f32,
  then size^3 * 3 f32 indexed [r][g][b][channel], little endian.
- `.npy`: scene-linear frames as written by the reference engine (C-ordered `<f4`, (H, W, 3)).

## Build

```
cargo test --release
cargo build --release --target aarch64-linux-android   # needs the Android NDK linker
```

- `grafita-dng IN.dng OUT.npy [PARAMS] [lut=TABLE.ilut] [key=value ...]` writes the scene-linear
  frame of a DNG (or its cropped integer samples when OUT ends in `.raw.npy`), or with a table
  the film render, and prints the times.
- `grafita-render IN.npy TABLE.ilut OUT.npy [PARAMS] [key=value ...]` renders an exposed
  scene-linear frame and prints the time of each stage. PARAMS is a file of `key = value` lines.
- `grafita-preview IN.npy TABLE.ilut PARAMS [LONG_SIDE] [OUT.npy]` reduces a frame, renders it
  and times re-renders as one parameter per step moves back and forth.
- `grafita-stage STAGE IN.npy OUT.npy [lut=TABLE.ilut] [key=value ...]` runs one stage
  (`halation`, `highlights`, `film`, `finish`), for comparison with the reference.
- `grafita-lut IN.npy TABLE.ilut OUT.npy` applies a table to a frame.
- `grafita-jpeg IN.npy OUT.jpg [QUALITY] [dither]` writes a display-encoded frame as a JPEG with
  full-resolution colour (`jpeg`), optionally dithered first.

One dependency, `jxl-oxide`, for JPEG XL; everything else, lossless JPEG included, is the
standard library.
