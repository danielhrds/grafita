<p align="center"><img src="docs/logo.svg" width="110" alt="grafita"></p>

# grafita

Android app that develops the DNGs of the Galaxy S25 Ultra as film. The light recorded in the raw file exposes a simulated colour negative, which is then printed on paper or, for slide film, scanned directly. Halation, grain and the edge effects between the negative's layers are added at the scale of the chosen film format. Exposure, white balance and the finish work as controls around that process, and presets and sets keep a look to reuse on other photos.

## Features

### Film

- **Film tables:** the negative and its print are a 3D table (`.ilut`) from scene light to the printed result. Tables are not included. The app lists every table copied to its folder and switches between them without reopening the photo.
- **Negative format:** half frame, 35 mm, 645, 6×7 or 6×9. The format sets the size of the grain, the halation and the edge effects relative to the frame, so a larger negative gives finer grain.
- **Film edges:** development inhibitors (DIR couplers) spread from each layer into its neighbours, which adds saturation and contrast along edges. Strength and reach are adjustable.
- **Halation:** the red-orange halo that bright points get from light reflected off the film base. Amount, radius and how orange it is.
- **Grain:** amount, size, and how much of it goes to shadows and highlights, in luminance or in colour. It is seeded from the file's bytes, so a photo gets the same grain on every device.
- **Anamorphic streaks:** horizontal streaks from the lights in the frame, with length, the brightness at which a light starts to streak, and colour picked on a hue wheel.

### Light and colour

- **Exposure:** automatic, from a blend of the highlights and the average brightness, with a target brightness and limits for how far it can brighten or darken. A slider adds to it. Samsung's tone mapping in the file is ignored.
- **White balance:** temperature and tint on a pad, a fixed white in kelvin, or the camera's white. Below full neutralization, the whole photo keeps some of the colour of the scene's main light.
- **Tones:** shadows, blacks, whites, midtones, and contrast with a movable centre.
- **Highlights:** very bright regions are compressed before the film, keeping edges, with a control for detail in bright areas.
- **Colour of lights:** keeps the hue and saturation of coloured lights (LEDs, neon, tail lights) that the film table would wash out, without touching the rest of the photo. Another control evens out each light's colour with the light around it.
- **Colour:** vibrance, saturation and hue; warmth in the highlights; a colour for the shadows set on a pad, with how far it reaches and protection for strongly coloured areas; softening.
- **Long exposures:** hot pixels are found and repaired.

### Editing

- **Controls:** grouped in Light, Colour and Film, plus a tab with every parameter of the engine by stage. Tapping a control explains what it does, what raising or lowering it shows, and where its current value comes from.
- **Live preview:** moving a slider re-renders only the steps that depend on it. Hold the photo to see the original. Zooming in renders the visible part at full resolution, and keeps it there while a slider moves.
- **Presets:** factory presets and your own, which can be renamed, duplicated and deleted. Saving turns the current preset, active sets and manual changes into one new preset. Switching presets warns about manual changes that would be lost.
- **Sets:** groups of changes layered on any preset, each with its own intensity. A set is made from the current photo's changes or from scratch.
- **Compare:** switch between the original, the film alone, the preset and the edited version of the same photo.
- **Crop:** free, the photo's own shape, or a fixed ratio from 1:1 to 2.39:1, in portrait or landscape.

### Files

- **Input:** DNGs from Expert RAW (JPEG XL), Pro mode (lossless JPEG) and Camera2 apps (uncompressed Bayer). Photos open from the app's gallery, the file picker, or Open with and Share from other apps.
- **Gallery:** DNGs and exports in separate tabs, with a light and a dark theme.
- **Export:** full-resolution JPEG with 4:4:4 colour from the core's own encoder, or PNG, saved to `Pictures/grafita`. Capture data from the DNG is copied to the export, except the location.
- **Edit again:** the export keeps the preset, sets, manual changes, crop and film table it was made with. Opening it offers to edit again from its DNG or to save those settings as a preset.

## How it works

The repository has three parts:

| folder | language | role |
| --- | --- | --- |
| `engine/` | Python | reference engine and CLI; every stage is written and tuned here first |
| `core/` | Rust | production render core used by the app; each stage is compared with the reference before use |
| `android/` | Kotlin | Compose app; calls the core through a small JNI library |

The pipeline, in order: decode the DNG and normalize it (black and white levels, crop, demosaic for Bayer files), repair hot pixels on long exposures, convert to ACEScg through the DNG colour model and expose, add streaks, halation and highlight compression in scene-linear light, apply the film edges and the film table, then the colour of lights, the finish, grain and the sRGB transfer function.

The film table covers what happens to each pixel on its own. What depends on neighbouring pixels or on the size of the negative (couplers, halation, grain) runs as separate stages in the core.

Without grain, the full core render differs from the Python reference by at most one 8-bit level, in under 0.01% of pixels; halation is identical. The numbers for each stage are in [`core/README.md`](core/README.md).

The desktop engine also renders single files or folders, compares each render with the Samsung JPEG embedded in the DNG, and measures the colour of neutral regions ([`engine/README.md`](engine/README.md)).

## Limitations

- Only tested with the Galaxy S25 Ultra. Other cameras' DNGs may open, but colour and exposure are tuned for this phone.
- The app needs Android 12 or newer on an arm64 phone. Its interface is in Brazilian Portuguese.
- Film tables are not in the repository or the APK. The app needs at least one copied to its folder on the phone before it can open a photo (see [`android/README.md`](android/README.md)).
- Exports are rendered in bands of rows. When the full frame still does not fit in the phone's free memory, as can happen with 200 MP photos, the export comes out at the largest size that fits.
- PNG export takes several seconds at full resolution, because Android's PNG encoder runs on one core.

## Building

Each part has its own README with the full steps.

Engine, with [uv](https://docs.astral.sh/uv/):

```
cd engine
uv sync
uv run grafita render photo.dng -o photo.jpg
uv run pytest
```

Core, with Rust:

```
cd core
cargo test --release
```

App, with JDK 17+, the Android SDK and NDK set in `android/local.properties`, and the `aarch64-linux-android` Rust target:

```
cd android
./gradlew assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

Photos used by the engine's batch mode and tests are read from `$GRAFITA_DATASET` (default `../../dataset` from `engine/`). Tests that need real files are skipped when the folder is missing.

## License

Licensed under the [GNU General Public License v3.0](LICENSE).

Third-party components:

- core: [jxl-oxide](https://github.com/tirr-c/jxl-oxide) and its dependencies, including rayon and brotli-decompressor (MIT, Apache-2.0, BSD-3-Clause or Zlib);
- app: Jetpack Compose and AndroidX (Apache-2.0) and the [Inter](https://github.com/rsms/inter) font (SIL OFL 1.1, text in `android/app/src/main/assets/licenses/`);
- engine: NumPy, tifffile, imagecodecs, colour-science and Pillow (BSD and MIT-style licenses).