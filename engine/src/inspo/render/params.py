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
    "auto_follow_phone": Spec(
        0.0,
        0.0,
        1.0,
        "how far the exposure follows the camera's own rendering (median lightness of the "
        "embedded preview) instead of the automatic exposure",
    ),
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
    "wb_temperature": Spec(
        0.0, -1.0, 1.0, "rendered white shifted warmer (+) or cooler (-); 1 = 100 mired"
    ),
    "wb_tint": Spec(
        0.0, -1.0, 1.0, "rendered white shifted magenta (+) or green (-); 1 = 0.02 Duv"
    ),
    "wb_fixed_kelvin": Spec(
        0.0,
        0.0,
        12000.0,
        "neutralize light of this colour temperature instead of the camera's white balance"
        " (0 = camera white balance; 2000 and up otherwise)",
    ),
    "wb_fixed_duv": Spec(
        0.0, -0.03, 0.03, "Duv of the fixed white (+ green, - magenta); used with wb_fixed_kelvin"
    ),
    "contrast": Spec(1.2, 0.8, 2.0, "power of the tone curve; slope around mid grey"),
    "toe": Spec(0.01, 0.0, 0.1, "shadow compression; larger values deepen the toe"),
    "mid_grey_out": Spec(0.18, 0.05, 0.4, "display-linear value for scene mid grey (0.18)"),
    "white_ev": Spec(
        6.5, 2.0, 12.0, "stops above scene mid grey where the curve reaches display white"
    ),
    "chroma_path_strength": Spec(
        1.0, 0.0, 1.0, "chroma: how much purity is removed at display white"
    ),
    "chroma_path_power": Spec(
        3.0, 1.0, 8.0, "chroma: how late the roll-off to white starts (higher = later)"
    ),
    "hue_sat_red": Spec(1.0, 0.0, 2.0, "chroma: purity gain around red (1 = unchanged)"),
    "hue_sat_yellow": Spec(1.0, 0.0, 2.0, "chroma: purity gain around yellow (1 = unchanged)"),
    "hue_sat_green": Spec(1.0, 0.0, 2.0, "chroma: purity gain around green (1 = unchanged)"),
    "hue_sat_cyan": Spec(1.0, 0.0, 2.0, "chroma: purity gain around cyan (1 = unchanged)"),
    "hue_sat_blue": Spec(1.0, 0.0, 2.0, "chroma: purity gain around blue (1 = unchanged)"),
    "hue_sat_magenta": Spec(1.0, 0.0, 2.0, "chroma: purity gain around magenta (1 = unchanged)"),
    "hue_light_red": Spec(
        0.0, -1.0, 1.0, "chroma: tone shift in EV for saturated reds (0 = unchanged)"
    ),
    "hue_light_yellow": Spec(
        0.0, -1.0, 1.0, "chroma: tone shift in EV for saturated yellows (0 = unchanged)"
    ),
    "hue_light_green": Spec(
        0.0, -1.0, 1.0, "chroma: tone shift in EV for saturated greens (0 = unchanged)"
    ),
    "hue_light_cyan": Spec(
        0.0, -1.0, 1.0, "chroma: tone shift in EV for saturated cyans (0 = unchanged)"
    ),
    "hue_light_blue": Spec(
        0.0, -1.0, 1.0, "chroma: tone shift in EV for saturated blues (0 = unchanged)"
    ),
    "hue_light_magenta": Spec(
        0.0, -1.0, 1.0, "chroma: tone shift in EV for saturated magentas (0 = unchanged)"
    ),
    "chroma_norm_luminance": Spec(
        0.0,
        0.0,
        1.0,
        "chroma: tone driven by luminance (1; saturated lights as bright as "
        "white of equal luminance) or by the RMS of the channels (0)",
    ),
    "chroma_highlight_white": Spec(
        0.0,
        0.0,
        1.0,
        "chroma: colours too bright for the display keep their brightness and "
        "turn white (1) or keep their colour and get darker (0)",
    ),
    "chroma_highlight_range": Spec(
        0.0,
        0.0,
        8.0,
        "chroma: how far beyond display range (as a multiple) a colour must be "
        "to turn fully white; slight excess only darkens (0 = any excess turns white)",
    ),
    "chroma_saturation": Spec(
        1.0, 0.0, 2.0, "chroma: purity gain for all colours before the curve (1 = unchanged)"
    ),
    "chroma_vibrance": Spec(
        0.0, 0.0, 2.0, "chroma, lut: extra purity for faint colours, little for saturated ones"
    ),
    "chroma_vibrance_cast": Spec(
        1.0, 0.0, 1.0, "chroma, lut: vibrance measured from the scene cast (1) or from neutral (0)"
    ),
    "scene_neutralize": Spec(
        0.0,
        0.0,
        1.0,
        "chroma: share of the colour covering the frame removed away from the lights "
        "(1 = neutral far from lights; near them the light colour stays)",
    ),
    "glow_tint": Spec(
        0.0,
        0.0,
        2.0,
        "chroma: colour of bright lights carried onto the surfaces around them "
        "(1 = their colour relative to the scene, 2 = that difference doubled)",
    ),
    "glow_bloom": Spec(0.0, 0.0, 0.5, "chroma: light of bright sources added around them (glare)"),
    "glow_radius": Spec(
        0.04, 0.005, 0.2, "chroma: spread of the light spill, fraction of the frame diagonal"
    ),
    "glow_threshold_ev": Spec(
        2.0, -2.0, 8.0, "chroma: level (EV above mid grey) where pixels start to act as lights"
    ),
    "glow_reach_ev": Spec(
        -3.0,
        -8.0,
        0.0,
        "chroma: spilled light level, EV below the frame's brightest, for half the tint",
    ),
    "hue_shift_red": Spec(
        0.0, -30.0, 30.0, "chroma: hue rotation in degrees around red (+ towards the next hue)"
    ),
    "hue_shift_yellow": Spec(
        0.0, -30.0, 30.0, "chroma: hue rotation in degrees around yellow (+ towards the next hue)"
    ),
    "hue_shift_green": Spec(
        0.0, -30.0, 30.0, "chroma: hue rotation in degrees around green (+ towards the next hue)"
    ),
    "hue_shift_cyan": Spec(
        0.0, -30.0, 30.0, "chroma: hue rotation in degrees around cyan (+ towards the next hue)"
    ),
    "hue_shift_blue": Spec(
        0.0, -30.0, 30.0, "chroma: hue rotation in degrees around blue (+ towards the next hue)"
    ),
    "hue_shift_magenta": Spec(
        0.0, -30.0, 30.0, "chroma: hue rotation in degrees around magenta (+ towards the next hue)"
    ),
    "shadow_tint_a": Spec(
        0.0, -5.0, 5.0, "chroma: colour added to shadows, Oklab a x100 (+ magenta, - green)"
    ),
    "shadow_tint_b": Spec(
        0.0, -5.0, 5.0, "chroma: colour added to shadows, Oklab b x100 (+ yellow, - blue)"
    ),
    "highlight_tint_a": Spec(
        0.0, -5.0, 5.0, "chroma: colour added to highlights, Oklab a x100 (+ magenta, - green)"
    ),
    "highlight_tint_b": Spec(
        0.0, -5.0, 5.0, "chroma: colour added to highlights, Oklab b x100 (+ yellow, - blue)"
    ),
    "split_tone_protect": Spec(
        1.0,
        0.0,
        1.0,
        "chroma: how much saturated colours are spared the shadow/highlight tints "
        "(1 = a fully saturated light gets none)",
    ),
    "film_format": Spec(
        36.0,
        18.0,
        90.0,
        "negative format: its long side in mm (24 half frame, 36 35 mm, 56 645, 70 6x7, 84 6x9); "
        "grain, halation and coupler diffusion shrink on the frame by 36 / this",
    ),
    "couplers_amount": Spec(
        0.0,
        0.0,
        2.0,
        "DIR couplers: development inhibition spread to the neighbourhood (1 = the film's own; "
        "raises fine contrast and separates neighbouring colours, flat areas unchanged)",
    ),
    "couplers_radius": Spec(
        0.00057, 0.0002, 0.002, "DIR couplers: inhibitor diffusion sigma, fraction of the long side"
    ),
    "halation_amount": Spec(
        0.0, 0.0, 0.5, "halation: share of red light spread back around bright points"
    ),
    "halation_radius": Spec(
        0.0019, 0.0005, 0.01, "halation: width of the first reflection, fraction of the long side"
    ),
    "halation_tint": Spec(
        0.3, 0.0, 1.0, "halation: green strength relative to red (0 = pure red halo)"
    ),
    "streak_amount": Spec(
        0.0, 0.0, 4.0, "streaks: share of the light above the threshold spread along the rows"
    ),
    "streak_length": Spec(
        0.15, 0.02, 0.5, "streaks: length of the exponential falloff, fraction of the long side"
    ),
    "streak_threshold_ev": Spec(
        4.0, 1.0, 8.0, "streaks: luminance that starts to streak, in EV over mid grey"
    ),
    "streak_hue": Spec(245.0, 0.0, 360.0, "streaks: Oklab hue of the colour, in degrees"),
    "streak_color": Spec(
        0.8, 0.0, 1.0, "streaks: colour strength from white (0) to full (1), same luminance"
    ),
    "grain_amount": Spec(
        0.0, 0.0, 0.1, "grain strength: standard deviation in display-encoded units at mid tone"
    ),
    "grain_size": Spec(
        1.5, 0.5, 8.0, "grain size in pixels of a 4000 px long side (scaled with the frame)"
    ),
    "grain_shadows": Spec(0.4, 0.0, 1.5, "grain strength at black, relative to the midtones"),
    "grain_highlights": Spec(0.4, 0.0, 1.5, "grain strength at white, relative to the midtones"),
    "grain_colour": Spec(
        0.0, 0.0, 1.0, "independent grain per channel on top of the luminance grain (0 = mono)"
    ),
    "highlight_compress": Spec(
        0.0, 0.0, 1.0, "local compression of bright regions before the display transform"
    ),
    "highlight_compress_ev": Spec(
        2.0, 0.0, 6.0, "highlight compression: level (EV above mid grey) where it starts"
    ),
    "highlight_headroom_ev": Spec(
        1.5, 0.25, 4.0, "highlight compression: how far above the start bright regions may stay"
    ),
    "highlight_compress_radius": Spec(
        0.03, 0.005, 0.2, "highlight compression: size of a region, fraction of the long side"
    ),
    "highlight_compress_edge": Spec(
        0.5, 0.05, 3.0, "highlight compression: step (EV) treated as an edge rather than detail"
    ),
    "highlight_detail": Spec(
        0.0, 0.0, 2.0, "highlight compression: extra contrast of detail inside compressed regions"
    ),
    "light_hue_keep": Spec(
        0.0, 0.0, 1.0, "lut: hue of very saturated lights turned back to the scene's"
    ),
    "light_chroma": Spec(1.0, 0.5, 3.0, "lut: chroma scale of very saturated lights"),
    "light_hue_area": Spec(
        0.0,
        0.0,
        1.0,
        "lut: saturated lights take the hue of the light around them (1) or their own",
    ),
    "light_red_hue": Spec(
        0.0, -20.0, 20.0, "lut: turn of saturated reds' target hue, degrees (- towards magenta)"
    ),
    "light_floor": Spec(
        0.0, 0.0, 1.0, "lut: saturated lights keep at least this share of the scene's saturation"
    ),
    "light_lift": Spec(
        0.0, 0.0, 1.0, "lut: lightness of very saturated lights raised towards a grey's"
    ),
    "finish_mid_darken": Spec(
        0.0, 0.0, 0.3, "finish: Oklab L taken from the mid tones at the peak (L 0.59)"
    ),
    "finish_highlight_warmth": Spec(
        0.0, -0.06, 0.06, "finish: Oklab b added to highlights (L 0.55 to 0.85 and above)"
    ),
    "finish_shadow_warmth": Spec(
        0.0,
        -0.06,
        0.06,
        "finish: Oklab b added to shadows (full until 0.4 under finish_shadow_reach, none from it)",
    ),
    "finish_shadow_tint": Spec(
        0.0,
        -0.06,
        0.06,
        "finish: Oklab a added to shadows (full until 0.4 under finish_shadow_reach, none from it)",
    ),
    "finish_shadow_reach": Spec(
        0.5, 0.4, 0.9, "finish: Oklab L where the shadow colour ends (full until 0.4 below it)"
    ),
    "finish_shadow_protect": Spec(
        0.0, 0.0, 1.0, "finish: how much strong colours (Oklab chroma 0.06 to 0.14) are spared"
    ),
    "finish_shadows": Spec(
        0.0, -0.2, 0.2, "finish: Oklab L added at the shadow peak (L 0.22); black and white stay"
    ),
    "finish_blacks": Spec(
        0.0,
        -0.4,
        0.4,
        "finish: Oklab L added as b (1 - L)^3; negative crushes the darkest to black",
    ),
    "finish_whites": Spec(
        0.0, -0.3, 0.3, "finish: Oklab L added as w L^2, clipped at 1; positive clips the brightest"
    ),
    "finish_hue": Spec(0.0, -60.0, 60.0, "finish: rotation of Oklab (a, b), in degrees"),
    "finish_saturation": Spec(1.0, 0.0, 2.0, "finish: scale of Oklab chroma"),
    "finish_contrast": Spec(
        0.0, -4.0, 4.0, "finish: S-curve contrast on lightness; black, white and pivot stay"
    ),
    "finish_pivot": Spec(0.35, 0.05, 0.95, "finish: lightness the contrast curve turns around"),
    "finish_soften": Spec(0.0, 0.0, 1.0, "finish: share of fine detail taken away"),
    "finish_soften_radius": Spec(
        3.0, 0.5, 12.0, "finish: size of the detail softened, in pixels of a 4000 px side"
    ),
    "display_white": Spec(
        1.0, 0.5, 1.0, "chroma: display-linear level of the brightest white (paper white)"
    ),
    "shadow_lift_auto": Spec(
        0.0, 0.0, 1.0, "chroma: strength of the automatic lift of the darkest tenth to the floor"
    ),
    "shadow_floor_l": Spec(
        0.115, 0.03, 0.3, "chroma: display Oklab L the darkest tenth of the image is lifted to"
    ),
    "shadow_lift_pivot_ev": Spec(
        -2.5, -6.0, 0.0, "chroma: scene level (EV from mid grey) where the shadow lift halves"
    ),
    "shadow_lift_max_ev": Spec(2.5, 0.0, 2.8, "chroma: largest shadow lift, in EV"),
    "gamut_threshold": Spec(
        0.2, 0.0, 0.5, "chroma, agx: channel ratio below which colours are compressed into gamut"
    ),
    "agx_inset": Spec(0.2, 0.0, 0.6, "agx: channel mixing before the curve (desaturation)"),
    "agx_outset": Spec(0.15, 0.0, 0.6, "agx: purity restored after the curve"),
    "agx_min_ev": Spec(-10.0, -16.0, -4.0, "agx: stops below mid grey mapped to black"),
    "agx_slope": Spec(2.3, 1.0, 4.0, "agx: sigmoid slope at mid grey, in log-encoded units"),
    "agx_toe_power": Spec(1.5, 0.5, 4.0, "agx: toe sharpness"),
    "agx_shoulder_power": Spec(1.5, 0.5, 4.0, "agx: shoulder sharpness"),
}


def format_scale(params) -> float:
    """How much the film's own sizes (grain, halation, coupler diffusion, fixed in micrometres on
    the emulsion) shrink on the frame for a negative of long side `film_format` mm, against 35 mm
    film's 36 mm. Grain strength falls by the same factor: a pixel covers more emulsion on a
    larger negative and averages more grains (Selwyn's law)."""
    return 36.0 / max(params.film_format, 1.0)


HUES = ("red", "yellow", "green", "cyan", "blue", "magenta")
DISPLAY_TRANSFORMS = ("reference", "chroma", "agx", "aces2", "lut")

OUTPUT_SPACES = ("srgb", "display-p3")


@dataclass(frozen=True)
class RenderParams:
    exposure_ev: float = SPECS["exposure_ev"].default
    auto_exposure: float = SPECS["auto_exposure"].default
    auto_key: float = SPECS["auto_key"].default
    auto_highlight_weight: float = SPECS["auto_highlight_weight"].default
    auto_max_boost_ev: float = SPECS["auto_max_boost_ev"].default
    auto_max_cut_ev: float = SPECS["auto_max_cut_ev"].default
    auto_follow_phone: float = SPECS["auto_follow_phone"].default
    hot_pixel_sigma: float = SPECS["hot_pixel_sigma"].default
    hot_pixel_ratio: float = SPECS["hot_pixel_ratio"].default
    hot_pixel_min_exposure_s: float = SPECS["hot_pixel_min_exposure_s"].default
    wb_adaptation: float = SPECS["wb_adaptation"].default
    wb_temperature: float = SPECS["wb_temperature"].default
    wb_tint: float = SPECS["wb_tint"].default
    wb_fixed_kelvin: float = SPECS["wb_fixed_kelvin"].default
    wb_fixed_duv: float = SPECS["wb_fixed_duv"].default
    contrast: float = SPECS["contrast"].default
    toe: float = SPECS["toe"].default
    mid_grey_out: float = SPECS["mid_grey_out"].default
    white_ev: float = SPECS["white_ev"].default
    chroma_path_strength: float = SPECS["chroma_path_strength"].default
    chroma_path_power: float = SPECS["chroma_path_power"].default
    chroma_norm_luminance: float = SPECS["chroma_norm_luminance"].default
    chroma_highlight_white: float = SPECS["chroma_highlight_white"].default
    chroma_highlight_range: float = SPECS["chroma_highlight_range"].default
    shadow_lift_auto: float = SPECS["shadow_lift_auto"].default
    shadow_floor_l: float = SPECS["shadow_floor_l"].default
    shadow_lift_pivot_ev: float = SPECS["shadow_lift_pivot_ev"].default
    shadow_lift_max_ev: float = SPECS["shadow_lift_max_ev"].default
    gamut_threshold: float = SPECS["gamut_threshold"].default
    hue_sat_red: float = SPECS["hue_sat_red"].default
    hue_sat_yellow: float = SPECS["hue_sat_yellow"].default
    hue_sat_green: float = SPECS["hue_sat_green"].default
    hue_sat_cyan: float = SPECS["hue_sat_cyan"].default
    hue_sat_blue: float = SPECS["hue_sat_blue"].default
    hue_sat_magenta: float = SPECS["hue_sat_magenta"].default
    hue_light_red: float = SPECS["hue_light_red"].default
    hue_light_yellow: float = SPECS["hue_light_yellow"].default
    hue_light_green: float = SPECS["hue_light_green"].default
    hue_light_cyan: float = SPECS["hue_light_cyan"].default
    hue_light_blue: float = SPECS["hue_light_blue"].default
    hue_light_magenta: float = SPECS["hue_light_magenta"].default
    chroma_saturation: float = SPECS["chroma_saturation"].default
    chroma_vibrance: float = SPECS["chroma_vibrance"].default
    chroma_vibrance_cast: float = SPECS["chroma_vibrance_cast"].default
    scene_neutralize: float = SPECS["scene_neutralize"].default
    glow_tint: float = SPECS["glow_tint"].default
    glow_bloom: float = SPECS["glow_bloom"].default
    glow_radius: float = SPECS["glow_radius"].default
    glow_threshold_ev: float = SPECS["glow_threshold_ev"].default
    glow_reach_ev: float = SPECS["glow_reach_ev"].default
    hue_shift_red: float = SPECS["hue_shift_red"].default
    hue_shift_yellow: float = SPECS["hue_shift_yellow"].default
    hue_shift_green: float = SPECS["hue_shift_green"].default
    hue_shift_cyan: float = SPECS["hue_shift_cyan"].default
    hue_shift_blue: float = SPECS["hue_shift_blue"].default
    hue_shift_magenta: float = SPECS["hue_shift_magenta"].default
    shadow_tint_a: float = SPECS["shadow_tint_a"].default
    shadow_tint_b: float = SPECS["shadow_tint_b"].default
    highlight_tint_a: float = SPECS["highlight_tint_a"].default
    highlight_tint_b: float = SPECS["highlight_tint_b"].default
    split_tone_protect: float = SPECS["split_tone_protect"].default
    film_format: float = SPECS["film_format"].default
    couplers_amount: float = SPECS["couplers_amount"].default
    couplers_radius: float = SPECS["couplers_radius"].default
    halation_amount: float = SPECS["halation_amount"].default
    halation_radius: float = SPECS["halation_radius"].default
    halation_tint: float = SPECS["halation_tint"].default
    streak_amount: float = SPECS["streak_amount"].default
    streak_length: float = SPECS["streak_length"].default
    streak_threshold_ev: float = SPECS["streak_threshold_ev"].default
    streak_hue: float = SPECS["streak_hue"].default
    streak_color: float = SPECS["streak_color"].default
    grain_amount: float = SPECS["grain_amount"].default
    grain_size: float = SPECS["grain_size"].default
    grain_shadows: float = SPECS["grain_shadows"].default
    grain_highlights: float = SPECS["grain_highlights"].default
    grain_colour: float = SPECS["grain_colour"].default
    highlight_compress: float = SPECS["highlight_compress"].default
    highlight_compress_ev: float = SPECS["highlight_compress_ev"].default
    highlight_headroom_ev: float = SPECS["highlight_headroom_ev"].default
    highlight_compress_radius: float = SPECS["highlight_compress_radius"].default
    highlight_compress_edge: float = SPECS["highlight_compress_edge"].default
    highlight_detail: float = SPECS["highlight_detail"].default
    light_hue_keep: float = SPECS["light_hue_keep"].default
    light_chroma: float = SPECS["light_chroma"].default
    light_hue_area: float = SPECS["light_hue_area"].default
    light_red_hue: float = SPECS["light_red_hue"].default
    light_lift: float = SPECS["light_lift"].default
    light_floor: float = SPECS["light_floor"].default
    finish_mid_darken: float = SPECS["finish_mid_darken"].default
    finish_highlight_warmth: float = SPECS["finish_highlight_warmth"].default
    finish_shadow_warmth: float = SPECS["finish_shadow_warmth"].default
    finish_shadow_tint: float = SPECS["finish_shadow_tint"].default
    finish_shadow_reach: float = SPECS["finish_shadow_reach"].default
    finish_shadow_protect: float = SPECS["finish_shadow_protect"].default
    finish_shadows: float = SPECS["finish_shadows"].default
    finish_hue: float = SPECS["finish_hue"].default
    finish_blacks: float = SPECS["finish_blacks"].default
    finish_whites: float = SPECS["finish_whites"].default
    finish_saturation: float = SPECS["finish_saturation"].default
    finish_contrast: float = SPECS["finish_contrast"].default
    finish_pivot: float = SPECS["finish_pivot"].default
    finish_soften: float = SPECS["finish_soften"].default
    finish_soften_radius: float = SPECS["finish_soften_radius"].default
    display_white: float = SPECS["display_white"].default
    agx_inset: float = SPECS["agx_inset"].default
    agx_outset: float = SPECS["agx_outset"].default
    agx_min_ev: float = SPECS["agx_min_ev"].default
    agx_slope: float = SPECS["agx_slope"].default
    agx_toe_power: float = SPECS["agx_toe_power"].default
    agx_shoulder_power: float = SPECS["agx_shoulder_power"].default
    display_transform: str = "reference"
    output_space: str = "srgb"
    lut_file: str = ""  # 3D table for display_transform "lut" (see lut.py)
    couplers_file: str = ""  # film description for the DIR couplers step (see couplers.py)

    def __post_init__(self):
        for f in fields(self):
            if f.name in SPECS:
                v, s = getattr(self, f.name), SPECS[f.name]
                if not s.lo <= v <= s.hi:
                    raise ValueError(f"{f.name}={v} outside [{s.lo}, {s.hi}]")
        if self.display_transform not in DISPLAY_TRANSFORMS:
            raise ValueError(f"display_transform must be one of {DISPLAY_TRANSFORMS}")
        if self.output_space not in OUTPUT_SPACES:
            raise ValueError(f"output_space must be one of {OUTPUT_SPACES}")
        if self.display_transform == "lut" and not self.lut_file:
            raise ValueError('display_transform "lut" needs lut_file')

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
