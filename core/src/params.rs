//! Scene and render parameters used by the core, with the reference engine's names and defaults. Read
//! from `key = value` lines (a subset of TOML: numbers only, `#` comments).

use std::io;

/// Engine step a parameter belongs to, in render order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Light,
    WhiteBalance,
    Format,
    Halation,
    Highlights,
    Couplers,
    Lights,
    Finish,
    Grain,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Stage::Light => "light",
            Stage::WhiteBalance => "white_balance",
            Stage::Format => "format",
            Stage::Halation => "halation",
            Stage::Highlights => "highlights",
            Stage::Couplers => "couplers",
            Stage::Lights => "lights",
            Stage::Finish => "finish",
            Stage::Grain => "grain",
        }
    }
}

/// What a parameter is, for tools that edit it: its range, default, unit and step. `at_open`
/// marks parameters read only when a photo is opened (hot pixel repair).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    pub key: &'static str,
    pub stage: Stage,
    pub min: f32,
    pub max: f32,
    pub default: f32,
    pub unit: &'static str,
    pub at_open: bool,
}

macro_rules! params {
    ($($name:ident: $default:expr, $min:expr, $max:expr, $unit:literal, $stage:ident $(, $open:ident)?;)*) => {
        #[derive(Clone, Debug, PartialEq)]
        pub struct Params {
            $(pub $name: f32,)*
        }

        impl Default for Params {
            fn default() -> Self {
                Self { $($name: $default,)* }
            }
        }

        /// Every parameter, in render order.
        pub const SPECS: &[Spec] = &[$(Spec {
            key: stringify!($name),
            stage: Stage::$stage,
            min: $min,
            max: $max,
            default: $default,
            unit: $unit,
            at_open: params!(@open $($open)?),
        },)*];

        impl Params {
            fn slot(&mut self, key: &str) -> Option<&mut f32> {
                Some(match key {
                    $(stringify!($name) => &mut self.$name,)*
                    _ => return None,
                })
            }
        }
    };
    (@open open) => { true };
    (@open) => { false };
}

// Units: ev (stops), x (factor), s (seconds), k (kelvin; 0 = off), duv, deg (degrees),
// side (fraction of the long side), px4k (pixels on a 4000 px long side), mm (millimetres),
// "" (plain number).
params! {
    exposure_ev: 0.0, -3.0, 3.0, "ev", Light;
    auto_exposure: 1.0, 0.0, 1.0, "", Light;
    auto_key: 0.59, 0.2, 1.2, "", Light;
    auto_highlight_weight: 0.7, 0.0, 1.0, "", Light;
    auto_max_boost_ev: 3.0, 0.0, 6.0, "ev", Light;
    auto_max_cut_ev: 3.0, 0.0, 6.0, "ev", Light;
    hot_pixel_sigma: 40.0, 0.0, 100.0, "", Light, open;
    hot_pixel_ratio: 8.0, 2.0, 20.0, "x", Light, open;
    hot_pixel_min_exposure_s: 1.0, 0.0, 30.0, "s", Light, open;
    wb_adaptation: 1.0, 0.0, 1.0, "", WhiteBalance;
    wb_temperature: 0.0, -1.0, 1.0, "", WhiteBalance;
    wb_tint: 0.0, -1.0, 1.0, "", WhiteBalance;
    wb_fixed_kelvin: 0.0, 0.0, 10000.0, "k", WhiteBalance;
    wb_fixed_duv: 0.0, -0.02, 0.02, "duv", WhiteBalance;
    film_format: 36.0, 18.0, 90.0, "mm", Format;
    halation_amount: 0.0, 0.0, 0.5, "", Halation;
    halation_radius: 0.0019, 0.0005, 0.006, "side", Halation;
    halation_tint: 0.3, 0.0, 1.0, "", Halation;
    streak_amount: 0.0, 0.0, 4.0, "", Halation;
    streak_length: 0.15, 0.02, 0.5, "side", Halation;
    streak_threshold_ev: 4.0, 1.0, 8.0, "ev", Halation;
    streak_hue: 245.0, 0.0, 360.0, "deg", Halation;
    streak_color: 0.8, 0.0, 1.0, "", Halation;
    highlight_compress: 0.0, 0.0, 1.0, "", Highlights;
    highlight_compress_ev: 2.0, 0.0, 4.0, "ev", Highlights;
    highlight_headroom_ev: 1.5, 0.1, 3.0, "ev", Highlights;
    highlight_compress_radius: 0.03, 0.005, 0.1, "side", Highlights;
    highlight_compress_edge: 0.5, 0.1, 2.0, "", Highlights;
    highlight_detail: 0.0, 0.0, 4.0, "x", Highlights;
    light_hue_keep: 0.0, 0.0, 1.0, "", Lights;
    light_chroma: 1.0, 0.0, 2.5, "x", Lights;
    light_hue_area: 0.0, 0.0, 1.0, "", Lights;
    light_lift: 0.0, 0.0, 1.0, "", Lights;
    light_red_hue: 0.0, -20.0, 20.0, "deg", Lights;
    light_floor: 0.0, 0.0, 1.0, "", Lights;
    chroma_vibrance: 0.0, 0.0, 2.0, "", Lights;
    chroma_vibrance_cast: 1.0, 0.0, 1.0, "", Lights;
    couplers_amount: 0.0, 0.0, 2.0, "", Couplers;
    couplers_radius: 0.00057, 0.0002, 0.002, "side", Couplers;
    finish_mid_darken: 0.0, 0.0, 0.5, "", Finish;
    finish_contrast: 0.0, -2.0, 2.0, "", Finish;
    finish_pivot: 0.35, 0.1, 0.7, "", Finish;
    finish_highlight_warmth: 0.0, -0.05, 0.05, "", Finish;
    finish_shadow_warmth: 0.0, -0.05, 0.05, "", Finish;
    finish_shadow_tint: 0.0, -0.05, 0.05, "", Finish;
    finish_shadow_reach: 0.5, 0.4, 0.9, "", Finish;
    finish_shadow_protect: 0.0, 0.0, 1.0, "", Finish;
    finish_shadows: 0.0, -0.2, 0.2, "", Finish;
    finish_blacks: 0.0, -0.4, 0.4, "", Finish;
    finish_whites: 0.0, -0.3, 0.3, "", Finish;
    finish_hue: 0.0, -60.0, 60.0, "deg", Finish;
    finish_saturation: 1.0, 0.0, 1.5, "x", Finish;
    finish_soften: 0.0, 0.0, 1.0, "", Finish;
    finish_soften_radius: 3.0, 0.5, 10.0, "px4k", Finish;
    grain_amount: 0.0, 0.0, 0.05, "", Grain;
    grain_size: 1.5, 0.5, 4.0, "px4k", Grain;
    grain_shadows: 0.4, 0.0, 1.0, "", Grain;
    grain_highlights: 0.4, 0.0, 1.0, "", Grain;
    grain_colour: 0.0, 0.0, 1.0, "", Grain;
}

/// [`SPECS`] as text, one parameter per line: key, stage, min, max, default, unit (`-` when
/// none) and `open` or `live`.
pub fn specs_text() -> String {
    SPECS
        .iter()
        .map(|s| {
            format!(
                "{} {} {} {} {} {} {}
",
                s.key,
                s.stage.name(),
                s.min,
                s.max,
                s.default,
                if s.unit.is_empty() { "-" } else { s.unit },
                if s.at_open { "open" } else { "live" },
            )
        })
        .collect()
}

impl Params {
    /// How much the film's own sizes (grain, halation, coupler diffusion, fixed in micrometres
    /// on the emulsion) shrink on the frame for a negative whose long side is `film_format` mm,
    /// against 35 mm film's 36 mm.
    pub fn format_scale(&self) -> f32 {
        36.0 / self.film_format.max(1.0)
    }

    /// `halation_radius` on this negative.
    pub fn halation_width(&self) -> f32 {
        self.halation_radius * self.format_scale()
    }

    /// `couplers_radius` on this negative.
    pub fn couplers_width(&self) -> f32 {
        self.couplers_radius * self.format_scale()
    }

    /// `grain_size` on this negative.
    pub fn grain_px4k(&self) -> f32 {
        self.grain_size * self.format_scale()
    }

    /// `grain_amount` on this negative. A pixel covers more emulsion on a larger negative and
    /// averages more grains: the granularity of a fixed share of the frame falls with the
    /// negative's side (Selwyn's law).
    pub fn grain_strength(&self) -> f32 {
        self.grain_amount * self.format_scale()
    }

    /// Sets one parameter by name; unknown names are an error.
    pub fn set(&mut self, key: &str, v: f32) -> io::Result<()> {
        *self.slot(key).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown parameter {key}"),
            )
        })? = v;
        Ok(())
    }

    /// The value of one parameter by name.
    pub fn get(&self, key: &str) -> Option<f32> {
        self.clone().slot(key).map(|v| *v)
    }

    pub fn parse(text: &str) -> io::Result<Self> {
        let mut p = Self::default();
        p.apply(text)?;
        Ok(p)
    }

    /// Sets the parameters named in `key = value` lines, keeping the others.
    pub fn apply(&mut self, text: &str) -> io::Result<()> {
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("expected key = value: {line}"),
                )
            })?;
            let v: f32 = v.trim().parse().map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, format!("not a number: {line}"))
            })?;
            self.set(k.trim(), v)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sets_known_and_rejects_unknown() {
        let p = Params::parse("halation_amount = 0.15 # preset\n\nfinish_soften=0.3").unwrap();
        assert_eq!(p.halation_amount, 0.15);
        assert_eq!(p.finish_soften, 0.3);
        assert_eq!(p.grain_size, 1.5);
        assert!(Params::parse("nope = 1").is_err());
        assert_eq!(p.get("finish_soften"), Some(0.3));
        assert_eq!(p.get("nope"), None);
    }

    #[test]
    fn specs_cover_every_parameter_with_defaults_in_range() {
        let mut p = Params::default();
        for s in SPECS {
            assert!(s.min < s.max, "{}", s.key);
            assert!((s.min..=s.max).contains(&s.default), "{}", s.key);
            assert_eq!(p.get(s.key), Some(s.default), "{}", s.key);
            p.set(s.key, s.default + 1.0).unwrap();
        }
        let keys: std::collections::HashSet<_> = SPECS.iter().map(|s| s.key).collect();
        assert_eq!(keys.len(), SPECS.len());
        assert_eq!(specs_text().lines().count(), SPECS.len());
        assert!(specs_text().starts_with(
            "exposure_ev light -3 3 0 ev live
"
        ));
    }
}
