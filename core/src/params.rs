//! Scene and render parameters used by the core, with the reference engine's names and defaults. Read
//! from `key = value` lines (a subset of TOML: numbers only, `#` comments).

use std::io;

#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub exposure_ev: f32,
    pub auto_exposure: f32,
    pub auto_key: f32,
    pub auto_highlight_weight: f32,
    pub auto_max_boost_ev: f32,
    pub auto_max_cut_ev: f32,
    pub hot_pixel_sigma: f32,
    pub hot_pixel_ratio: f32,
    pub hot_pixel_min_exposure_s: f32,
    pub wb_adaptation: f32,
    pub wb_temperature: f32,
    pub wb_tint: f32,
    pub wb_fixed_kelvin: f32,
    pub wb_fixed_duv: f32,
    pub halation_amount: f32,
    pub halation_radius: f32,
    pub halation_tint: f32,
    pub highlight_compress: f32,
    pub highlight_compress_ev: f32,
    pub highlight_headroom_ev: f32,
    pub highlight_compress_radius: f32,
    pub highlight_compress_edge: f32,
    pub highlight_detail: f32,
    pub light_hue_keep: f32,
    pub light_chroma: f32,
    pub light_hue_area: f32,
    pub light_lift: f32,
    pub light_red_hue: f32,
    pub light_floor: f32,
    pub finish_mid_darken: f32,
    pub finish_contrast: f32,
    pub finish_pivot: f32,
    pub finish_highlight_warmth: f32,
    pub finish_saturation: f32,
    pub finish_soften: f32,
    pub finish_soften_radius: f32,
    pub grain_amount: f32,
    pub grain_size: f32,
    pub grain_shadows: f32,
    pub grain_highlights: f32,
    pub grain_colour: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            exposure_ev: 0.0,
            auto_exposure: 1.0,
            auto_key: 0.59,
            auto_highlight_weight: 0.7,
            auto_max_boost_ev: 3.0,
            auto_max_cut_ev: 3.0,
            hot_pixel_sigma: 40.0,
            hot_pixel_ratio: 8.0,
            hot_pixel_min_exposure_s: 1.0,
            wb_adaptation: 1.0,
            wb_temperature: 0.0,
            wb_tint: 0.0,
            wb_fixed_kelvin: 0.0,
            wb_fixed_duv: 0.0,
            halation_amount: 0.0,
            halation_radius: 0.0019,
            halation_tint: 0.3,
            highlight_compress: 0.0,
            highlight_compress_ev: 2.0,
            highlight_headroom_ev: 1.5,
            highlight_compress_radius: 0.03,
            highlight_compress_edge: 0.5,
            highlight_detail: 0.0,
            light_hue_keep: 0.0,
            light_chroma: 1.0,
            light_hue_area: 0.0,
            light_lift: 0.0,
            light_red_hue: 0.0,
            light_floor: 0.0,
            finish_mid_darken: 0.0,
            finish_contrast: 0.0,
            finish_pivot: 0.35,
            finish_highlight_warmth: 0.0,
            finish_saturation: 1.0,
            finish_soften: 0.0,
            finish_soften_radius: 3.0,
            grain_amount: 0.0,
            grain_size: 1.5,
            grain_shadows: 0.4,
            grain_highlights: 0.4,
            grain_colour: 0.0,
        }
    }
}

impl Params {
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

    fn slot(&mut self, key: &str) -> Option<&mut f32> {
        Some(match key {
            "exposure_ev" => &mut self.exposure_ev,
            "auto_exposure" => &mut self.auto_exposure,
            "auto_key" => &mut self.auto_key,
            "auto_highlight_weight" => &mut self.auto_highlight_weight,
            "auto_max_boost_ev" => &mut self.auto_max_boost_ev,
            "auto_max_cut_ev" => &mut self.auto_max_cut_ev,
            "hot_pixel_sigma" => &mut self.hot_pixel_sigma,
            "hot_pixel_ratio" => &mut self.hot_pixel_ratio,
            "hot_pixel_min_exposure_s" => &mut self.hot_pixel_min_exposure_s,
            "wb_adaptation" => &mut self.wb_adaptation,
            "wb_temperature" => &mut self.wb_temperature,
            "wb_tint" => &mut self.wb_tint,
            "wb_fixed_kelvin" => &mut self.wb_fixed_kelvin,
            "wb_fixed_duv" => &mut self.wb_fixed_duv,
            "halation_amount" => &mut self.halation_amount,
            "halation_radius" => &mut self.halation_radius,
            "halation_tint" => &mut self.halation_tint,
            "highlight_compress" => &mut self.highlight_compress,
            "highlight_compress_ev" => &mut self.highlight_compress_ev,
            "highlight_headroom_ev" => &mut self.highlight_headroom_ev,
            "highlight_compress_radius" => &mut self.highlight_compress_radius,
            "highlight_compress_edge" => &mut self.highlight_compress_edge,
            "highlight_detail" => &mut self.highlight_detail,
            "light_hue_keep" => &mut self.light_hue_keep,
            "light_chroma" => &mut self.light_chroma,
            "light_hue_area" => &mut self.light_hue_area,
            "light_lift" => &mut self.light_lift,
            "light_red_hue" => &mut self.light_red_hue,
            "light_floor" => &mut self.light_floor,
            "finish_mid_darken" => &mut self.finish_mid_darken,
            "finish_contrast" => &mut self.finish_contrast,
            "finish_pivot" => &mut self.finish_pivot,
            "finish_highlight_warmth" => &mut self.finish_highlight_warmth,
            "finish_saturation" => &mut self.finish_saturation,
            "finish_soften" => &mut self.finish_soften,
            "finish_soften_radius" => &mut self.finish_soften_radius,
            "grain_amount" => &mut self.grain_amount,
            "grain_size" => &mut self.grain_size,
            "grain_shadows" => &mut self.grain_shadows,
            "grain_highlights" => &mut self.grain_highlights,
            "grain_colour" => &mut self.grain_colour,
            _ => return None,
        })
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
}
