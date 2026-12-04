# engine

Desktop prototype of the rendering engine: reads LinearRaw DNG files (Galaxy S25 Ultra Pro mode
and Expert RAW) and renders them through a reference pipeline.

```
DNG (JPEG XL or lossless JPEG)
  -> normalize (black/white level, ActiveArea, DefaultCrop)
  -> hot pixel repair (exposures of 1 s or longer)
  -> camera RGB to XYZ D50 (AsShotNeutral, ForwardMatrix interpolated by CCT, DNG spec)
  -> optional partial or fixed white balance (wb_adaptation, wb_fixed_kelvin) and white shift
     (wb_temperature, wb_tint)
  -> ACEScg working space, BaselineExposure + auto exposure + exposure_ev
  -> optional local compression of very bright regions (windows)
  -> display transform (reference, chroma, agx, aces2 or lut) into sRGB or Display P3
  -> finish (mid tones, highlight warmth, saturation, softening)
  -> grain
  -> sRGB transfer function
```

The ProfileGainTableMap in Expert RAW files (Samsung's tone mapping) is ignored on purpose.
Exposure is therefore set by the engine: the anchor luminance, a log2 blend of the 99th
percentile and the log-average of scene luminance, is moved to `auto_key`, within
`auto_max_boost_ev` / `auto_max_cut_ev`. The defaults were fitted to the exposure of the
embedded Samsung JPEGs over the test set (residual spread about 0.6 EV, very dark scenes
excluded); the limits keep those scenes dark instead of lifting them to daylight.

No single statistic separates a bright window in a lit room from a lamp in a dark one: on the
2026-12-03 set the auto exposure is up to 3.4 EV away from the phone's own rendering (spread
1.35 EV), and the best fixed anchor still leaves 0.95 EV. `auto_follow_phone` uses the decision
the camera already made instead: the exposure moves towards the one that gives our rendering
the median Oklab lightness of the embedded preview. A neutral ramp through the display transform
in use (without finish, grain or image-dependent stages) maps the target lightness back to a
scene level, so the photo is not rendered twice. Medians land within 0.005 L of the preview; the
step costs 0.3-0.6 s, almost all of it decoding the preview.

Long exposures can show hot photosites. Because LinearRaw data is already demosaiced and
sharpened, each one is a 2-3 pixel spot with a dark ring; spots far above both the local
background and the noise, and isolated from anything bright around them, are replaced by the
local background. Below `hot_pixel_min_exposure_s` the step is skipped: in short exposures the
same test only finds real point lights and highlights.

GainMap opcodes are accepted only when they are identity, which is the case for every file
tested so far; anything else raises instead of rendering silently wrong.

## Display transforms

`display_transform` selects how scene light is mapped into the display cube. All of them take
the same exposed scene-linear ACEScg, so differences come from the transform alone.

| Name | What it does |
|---|---|
| `reference` | neutral hyperbolic curve per channel in the output primaries; bright saturated colours skew in hue (orange turns yellow, green turns cyan) |
| `chroma` | the same curve on a norm of the pixel with RGB ratios kept; purity rolls off towards white near display white; hue is kept |
| `agx` | per-channel sigmoid in log2 between a desaturating and a resaturating primaries matrix |
| `aces2` | ACES 2 output transform through OpenColorIO (`uv sync --extra study`), as an external reference |

`chroma` and `agx` bring out-of-gamut colours in smoothly: channel ratios below
`gamut_threshold` approach zero asymptotically instead of clipping, which would leave a visible
edge where a channel crosses zero. `chroma` does it by moving all three channels towards neutral
together, which keeps the hue (lifting only the negative channel turns a deep red orange).

`chroma` also has per-hue adjustments at six anchors (red, yellow, green, cyan, blue, magenta):
`hue_sat_*` scales purity, `hue_light_*` shifts the tone of saturated colours in EV and
`hue_shift_*` rotates the hue about the neutral axis. Anchor weights are raised cosines on an
RGB opponent hue, so the adjustment varies smoothly between anchors and leaves neutrals
untouched. `chroma_saturation` scales the purity of every colour before the curve.
`chroma_vibrance` scales it by 1 + v(1 - s)^2 for saturation weight s, so faint casts (a
lamp tinting a wall, headlights on the road) gain the most and saturated lights almost nothing.
With `chroma_vibrance_cast` 1 (default) purity is measured from the median colour of the frame
instead of from neutral, so the light that covers the whole scene is not pushed further and only
colours that differ from it are.

Print-like controls: `display_white` puts the brightest white below display white, as the
paper white of a print does, and the `shadow_tint_*` / `highlight_tint_*` pairs add a fixed
Oklab (a, b) offset to shadows and highlights (split toning). Shadows fade in from black and
out by the mid tones; highlights start above mid grey. Black stays neutral.
`split_tone_protect` scales both tints by how neutral the pixel is in the scene, so a saturated
light that the curve whitens (a red tail light) keeps its hue instead of taking the tint.

3D tables (`lut.py`, `display_transform = "lut"`, `lut_file`): a table from exposed scene-linear
ACEScg to sRGB-encoded output, for looks measured from another renderer. Each channel is looked
up as log2(x / grey) over the table's [ev_min, ev_max] range, with tetrahedral interpolation (exact
on the grid, neutral input stays neutral). The file is an .npz with `lut` (N, N, N, 3, indexed
[r, g, b]), `ev_min`, `ev_max` and `grey`. White balance and exposure act before the table, light
spill (when enabled) runs on its input and grain on its output. About 4.5 s for 24 MP in NumPy.

Grain (`grain.py`), added to the display-encoded output of any transform: a fine and a coarser
noise layer drawn at the grain's own resolution and scaled up. `grain_size` is in pixels of a
4000 px long side and scales with the frame, so 12, 24 and 50 MP renders get the same grain.
`grain_amount` is the standard deviation at mid tone; `grain_shadows` and `grain_highlights` set
the strength at black and white relative to it. The grain is luminance only unless
`grain_colour` adds independent noise per channel. The seed is taken from the image, so each
photo has its own pattern and renders are repeatable. About 0.8 s for 24 MP.

Halation (`halation.py`), the first step on the exposed scene-linear input of any display
transform, off by default. Each channel gets a blurred copy of itself added, `halation_amount`
for red, `halation_tint` times that for green and nothing for blue, and the sum is divided by one
plus the strength (spektrafilm's model), so flat areas keep their exact value and only bright
light next to darkness gets a halo. The blur is three Gaussians, one per reflection off the film
base, `halation_radius` times sqrt(k) of the long side wide, weights halving each time; the
default radius is 65 um on a 35 mm frame. Wide blurs run on a reduced copy. About 2 s for 24 MP.

Highlight compression (`highlights.py`), on the exposed scene-linear input of the display
transform, off by default: log2 luminance is split into a large-scale base and detail with a
self-guided filter (computed at about 512 px, coefficients scaled back up, so the base follows
edges such as a window frame and leaves no halo). Only the base is compressed, above
`highlight_compress_ev` (EV above mid grey) and to at most `highlight_headroom_ev` above it
(tanh); `highlight_detail` raises the contrast of detail where the base was squeezed, to see
through the veil that lens flare lays over a window view. Pixels near the frame's per-channel
maximum (the second largest channel, so a coloured light clipped in one channel keeps its colour)
are moved towards neutral where compressed, so two clipped channels and a third just short do
not come out as a yellow patch. The 3D film table reaches its paper white about 3-4 EV
above mid grey, which bounds what can be shown: a window has to stay at least as bright as sunlit
surfaces in the same frame (the compression is monotonic in the base), so its view sits in the
shoulder of the curve and depends on the detail term.

Saturated lights (`lights.py`), right after the 3D table, off by default. The film table turns a
blue LED towards cyan and a red one towards orange, and keeps 33-62 % of the camera's chroma on
LED-lit rooms. The correction is weighted by the scene's Oklab saturation (C / L, from nothing at
0.18 to full at 0.40; day scenes stay below 0.18) and by scene lightness (from L 0.15 to 0.25,
so the sensor floor near black is left alone). `light_hue_keep` turns the output hue back towards
the scene hue, `light_chroma` scales chroma, `light_lift` raises lightness towards the table's
grey of the same luminance, and `light_red_hue` turns the target hue of reds (Oklab hue near 20)
towards magenta, as the phone shows a red LED strip. `light_hue_area` takes the target hue from
the light's colour around the pixel instead of the pixel's own (near a strip the scene turns
orange in blocks), and `light_floor` keeps at least that share of the scene's saturation where
the film's shoulder washes bright light out to white. Colours pushed out of gamut are moved
towards a grey of L 0.5 at constant hue.

Finish (`finish.py`), on the display-encoded output before grain, all in Oklab and off by
default: `finish_mid_darken` lowers lightness most at L 0.59 and less towards black and white
(L - d L^2.6 (1 - L)^1.8, scaled to peak at d), keeping a/b so darker colours read denser;
`finish_contrast` is an S curve on lightness that holds black, white and `finish_pivot` in place
(power curves on each side of the pivot, slope 2^(contrast / 2) at the pivot, negative values
flatten; the default pivot 0.35 sits near the median lightness of day scenes);
`finish_highlight_warmth` adds Oklab b from L 0.55, fully from L 0.85; `finish_saturation`
scales a/b; `finish_soften` removes a share of the detail below `finish_soften_radius` (pixels
of a 4000 px side). The curve shape was fitted to the quantile-matched tone transfer between 18
pairs of the same scene rendered by a phone and by a film-look camera app.

Light spill (`glow.py`): pixels more than `glow_threshold_ev` above mid grey act as light
sources; clipped pixels, which highlight reconstruction leaves all one exact colour, are left out
because they carry no colour. Their light is spread with a long-tailed blur of radius
`glow_radius` (fraction of the diagonal) on a reduced copy of the frame. `glow_tint` multiplies
each pixel by the colour of that field relative to the frame's median colour, raised to a power
that reaches half at `glow_reach_ev` below the frame's brightest field, at constant luminance:
black stays black, lights are not tinted and only light of a different colour than the scene
tints what is around it. `glow_bloom` adds the field as light (glare).
`scene_neutralize` divides out the median colour of the lit surfaces away from the lights and
keeps it near them (the same field, clipped lights included, against `glow_reach_ev`): a street
lamp colours the ground under it instead of the whole street.

Low-key scenes: auto exposure protects the highlights, so a dark room or a night scene can
leave most of the frame near black. `shadow_lift_auto` measures the 10th percentile of the tone
norm and, when it would land below Oklab L `shadow_floor_l`, raises the shadows by up to
`shadow_lift_max_ev`. The gain fades out quadratically around `shadow_lift_pivot_ev`, so mid
tones and highlights barely move and the ramp stays monotonic. Bright scenes are left untouched.

Bright saturated light: `chroma_norm_luminance` drives the tone by luminance instead of the
RMS of the channels, so a coloured light is as bright as white light of the same luminance.
Colours that then exceed the display either keep their colour and get darker or, with
`chroma_highlight_white`, keep their brightness and turn white, which gives coloured lights a
white core. `chroma_highlight_range` makes that depend on how far the colour overshoots: slight
excess stays coloured, strong excess turns white.

The engine tone curve has the same form as the ACES 2 tonescale; `contrast` 1.152, `toe` 0.038,
`mid_grey_out` 0.1 and `white_ev` 9.48 reproduce the ACES 2 SDR neutral ramp to within one
8-bit code value.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
```

## Usage

```
uv run inspo info photo.dng
uv run inspo render photo.dng -o photo.jpg           # .jpg, .png or .tif (16 bit)
uv run inspo render photo.dng -o photo.jpg --preset presets/neutral.toml
uv run inspo batch [folder] -o out/batch              # renders, report.csv, contact-sheet.jpg
```

`batch` defaults to `$INSPO_DATASET`, or `../../dataset` relative to this folder. For each file
it also compares the render with the full-size Samsung JPEG embedded in the DNG (Display P3,
with Samsung's tone curve and sharpening), reporting exposure and colour distances separately.
`matched_*` columns come from a second render in Display P3 with exposure adjusted until the
median luminance matches, which isolates colour from tone and gamut differences.

## Measuring neutral surfaces

```
uv run inspo measure photo.dng --region paper:0.35,0.58,0.20,0.10
uv run inspo measure --regions ../../dataset/2026-12-01-c1b/regions.toml --csv out/c1b.csv
uv run inspo measure photo.dng --annotate out/preview --grid     # preview with a 10 % grid
```

Regions are `x, y, w, h` in fractions of the displayed (rotated) image. For each region the
command reports:

- the illuminant the region implies if it is neutral (CCT, Duv), next to the one implied by
  AsShotNeutral;
- their distance in CIE 1960 uv;
- the region's colour after the camera white balance, in our pipeline and in the embedded Samsung
  JPEG, as CIELAB a\*b\* with the region scaled to L\* ≈ 92, so exposure and tone curve do not
  affect the numbers;
- the pixel-to-pixel chromaticity spread inside the region (low means a uniform surface).

A regions file lists `[[file]]` entries with a `path` relative to the file and
`[[file.region]]` entries with `label` and `rect`.

## Parameters

Defined with ranges and defaults in `src/inspo/render/params.py`; presets are TOML files.

| Parameter | Default | Range | Meaning |
|---|---|---|---|
| `exposure_ev` | 0 | -6..6 | exposure compensation on top of BaselineExposure and auto exposure |
| `auto_exposure` | 1 | 0..1 | strength of the automatic exposure (0 = BaselineExposure only) |
| `auto_key` | 0.59 | 0.05..2 | scene-linear value the anchor luminance is moved to |
| `auto_highlight_weight` | 0.7 | 0..1 | weight of the 99th percentile against the log-average |
| `auto_max_boost_ev` | 3 | 0..8 | largest brightening applied by auto exposure |
| `auto_max_cut_ev` | 3 | 0..8 | largest darkening applied by auto exposure |
| `auto_follow_phone` | 0 | 0..1 | how far the exposure follows the median lightness of the embedded camera preview |
| `hot_pixel_sigma` | 40 | 0..200 | hot pixel threshold above background, in noise units (0 = off) |
| `hot_pixel_ratio` | 8 | 2..50 | hot pixel threshold as a multiple of the background |
| `hot_pixel_min_exposure_s` | 1 | 0..30 | shortest exposure where hot pixels are repaired |
| `wb_adaptation` | 1 | 0..1 | 1 neutralizes the scene light, 0 keeps it as recorded |
| `wb_temperature` | 0 | -1..1 | rendered white shifted warmer (+) or cooler (-) along the Planckian locus; 1 = 100 mired |
| `wb_tint` | 0 | -1..1 | rendered white shifted magenta (+) or green (-); 1 = 0.02 Duv |
| `wb_fixed_kelvin` | 0 | 0, 2000..12000 | neutralize light of this colour temperature instead of the camera's white balance (0 = camera white balance) |
| `wb_fixed_duv` | 0 | -0.03..0.03 | Duv of the fixed white (+ green, - magenta) |
| `contrast` | 1.2 | 0.8..2 | tone curve power |
| `toe` | 0.01 | 0..0.1 | shadow compression |
| `mid_grey_out` | 0.18 | 0.05..0.4 | display-linear value of scene mid grey |
| `white_ev` | 6.5 | 2..12 | stops above mid grey that reach display white |
| `display_transform` | reference | reference, chroma, agx, aces2 | display transform |
| `gamut_threshold` | 0.2 | 0..0.5 | channel ratio below which chroma and agx compress colours into gamut |
| `chroma_path_strength` | 1 | 0..1 | chroma: purity removed at display white |
| `chroma_path_power` | 3 | 1..8 | chroma: how late the roll-off to white starts |
| `chroma_norm_luminance` | 0 | 0..1 | chroma: tone driven by luminance (1) or by the RMS of the channels (0) |
| `chroma_highlight_white` | 0 | 0..1 | chroma: colours beyond the display turn white (1) or get darker (0) |
| `chroma_highlight_range` | 0 | 0..8 | chroma: overshoot at which colours turn fully white (0 = any) |
| `hue_sat_<hue>` | 1 | 0..2 | chroma: purity gain around red, yellow, green, cyan, blue or magenta |
| `hue_light_<hue>` | 0 | -1..1 | chroma: tone shift in EV for saturated colours of that hue |
| `hue_shift_<hue>` | 0 | -30..30 | chroma: hue rotation in degrees around that hue (+ towards the next hue: red to yellow, ...) |
| `chroma_saturation` | 1 | 0..2 | chroma: purity gain for all colours |
| `chroma_vibrance` | 0 | 0..2 | chroma: purity gain for faint colours, fading to none for saturated ones |
| `chroma_vibrance_cast` | 1 | 0..1 | chroma: vibrance measured from the scene cast (1) or from neutral (0) |
| `display_white` | 1 | 0.5..1 | chroma: display-linear level of the brightest white (paper white) |
| `shadow_tint_a`, `shadow_tint_b` | 0 | -5..5 | chroma: Oklab a/b x100 added to shadows (a: + magenta, - green; b: + yellow, - blue) |
| `highlight_tint_a`, `highlight_tint_b` | 0 | -5..5 | chroma: Oklab a/b x100 added to highlights |
| `split_tone_protect` | 1 | 0..1 | chroma: how much saturated colours are spared the tints |
| `highlight_compress` | 0 | 0..1 | strength of the local compression of bright regions |
| `highlight_compress_ev` | 2 | 0..6 | level (EV above mid grey) where it starts |
| `highlight_headroom_ev` | 1.5 | 0.25..4 | how far above the start bright regions may stay |
| `highlight_detail` | 0 | 0..2 | extra contrast of detail inside compressed regions |
| `light_hue_keep` | 0 | 0..1 | lut: saturated lights keep the scene hue (1) or the table's (0) |
| `light_chroma` | 1 | 0.5..3 | lut: chroma scale of saturated lights |
| `light_hue_area` | 0 | 0..1 | lut: saturated lights take the hue of the light around them (1) or their own |
| `light_floor` | 0 | 0..1 | lut: saturated lights keep at least this share of the scene's saturation |
| `light_red_hue` | 0 | -20..20 | lut: turn of saturated reds' target hue, degrees (- towards magenta) |
| `light_lift` | 0 | 0..1 | lut: lightness of saturated lights raised towards a grey's |
| `highlight_compress_radius` | 0.03 | 0.005..0.2 | region size, fraction of the long side |
| `highlight_compress_edge` | 0.5 | 0.05..3 | step (EV) treated as an edge rather than detail |
| `finish_mid_darken` | 0 | 0..0.3 | Oklab L taken from the mid tones at the peak (L 0.59) |
| `finish_highlight_warmth` | 0 | -0.06..0.06 | Oklab b added to highlights (L 0.55 to 0.85 and above) |
| `finish_contrast` | 0 | -4..4 | S-curve contrast on lightness; black, white and pivot stay |
| `finish_pivot` | 0.35 | 0.05..0.95 | Oklab L the contrast curve turns around |
| `finish_saturation` | 1 | 0..2 | scale of Oklab chroma |
| `finish_soften` | 0 | 0..1 | share of fine detail taken away |
| `finish_soften_radius` | 3 | 0.5..12 | size of the softened detail, pixels of a 4000 px long side |
| `halation_amount` | 0 | 0..0.5 | share of red light spread back around bright points |
| `halation_radius` | 0.0019 | 0.0005..0.01 | width of the first reflection, fraction of the long side |
| `halation_tint` | 0.3 | 0..1 | green strength relative to red (0 = pure red halo) |
| `grain_amount` | 0 | 0..0.1 | grain standard deviation at mid tone, display-encoded units |
| `grain_size` | 1.5 | 0.5..8 | grain size in pixels of a 4000 px long side |
| `grain_shadows` | 0.4 | 0..1.5 | grain strength at black, relative to the midtones |
| `grain_highlights` | 0.4 | 0..1.5 | grain strength at white, relative to the midtones |
| `grain_colour` | 0 | 0..1 | independent grain per channel (0 = luminance only) |
| `scene_neutralize` | 0 | 0..1 | chroma: colour of the frame removed away from the lights |
| `glow_tint` | 0 | 0..2 | chroma: light colour carried onto surfaces near bright lights |
| `glow_bloom` | 0 | 0..0.5 | chroma: light of bright sources added around them (glare) |
| `glow_radius` | 0.04 | 0.005..0.2 | chroma: spread of the spill, fraction of the frame diagonal |
| `glow_threshold_ev` | 2 | -2..8 | chroma: level (EV above mid grey) where pixels act as lights |
| `glow_reach_ev` | -3 | -8..0 | chroma: field level, EV below the brightest, for half the tint |
| `shadow_lift_auto` | 0 | 0..1 | chroma: strength of the automatic shadow lift for low-key scenes |
| `shadow_floor_l` | 0.115 | 0.03..0.3 | chroma: Oklab L the 10th percentile is raised to |
| `shadow_lift_pivot_ev` | -2.5 | -6..0 | chroma: scene level (EV from mid grey) where the lift halves |
| `shadow_lift_max_ev` | 2.5 | 0..2.8 | chroma: largest lift in stops |
| `agx_inset` | 0.2 | 0..0.6 | agx: channel mixing before the curve |
| `agx_outset` | 0.15 | 0..0.6 | agx: purity restored after the curve |
| `agx_min_ev` | -10 | -16..-4 | agx: stops below mid grey mapped to black (white is `white_ev`) |
| `agx_slope` | 2.3 | 1..4 | agx: sigmoid slope at mid grey |
| `agx_toe_power`, `agx_shoulder_power` | 1.5 | 0.5..4 | agx: toe and shoulder sharpness |
| `output_space` | srgb | srgb, display-p3 | output primaries (P3 files are written untagged for now) |

## Tests

```
uv run pytest
```

Tests with real files run when the dataset folder exists and are skipped otherwise.
