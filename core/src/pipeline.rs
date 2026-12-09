//! Exposed scene-linear ACEScg to display-encoded sRGB through a film table, in the reference
//! engine's order: halation, highlight compression, table, light colour, finish, grain.

use std::time::{Duration, Instant};

use crate::image::Image;
use crate::lut::Lut3D;
use crate::parallel::for_chunks;
use crate::params::Params;
use crate::resample::{Filter, resize_ch_mapped};
use crate::{finish, grain, halation, highlights, lights, streaks, vibrance};

fn clip(img: &mut Image) {
    img.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
}

/// Renders `ws`; `timings` receives (stage, elapsed) in order.
/// Renders a scene-linear frame. The grain pattern comes from `seed`, or from the image itself
/// when there is none.
pub fn render_timed(
    ws: &Image,
    p: &Params,
    lut: &Lut3D,
    seed: Option<u64>,
    timings: &mut Vec<(&'static str, Duration)>,
) -> Image {
    let mut t = Instant::now();
    let mut lap = |name: &'static str, timings: &mut Vec<_>| {
        timings.push((name, t.elapsed()));
        t = Instant::now();
    };
    let ws = if streaks::active(p) {
        let f = streaks::field(ws, p, 1.0);
        let mut out = halation::apply(ws, p);
        streaks::add(&mut out, &f, p);
        crate::buf::give(f);
        out
    } else {
        halation::apply(ws, p)
    };
    lap("halation", timings);
    let ws = highlights::compress(&ws, p);
    lap("highlights", timings);
    let ws = if vibrance::active(p) {
        vibrance::apply(&ws, p)
    } else {
        ws
    };
    lap("vibrance", timings);
    let mut out = lut.apply(&ws);
    clip(&mut out);
    lap("table", timings);
    let mut out = lights::restore(&out, &ws, p, lut);
    clip(&mut out);
    lap("lights", timings);
    let out = finish::apply(&out, p);
    lap("finish", timings);
    let out = match seed {
        Some(s) if p.grain_amount > 0.0 => {
            grain::add(&out, &grain::fields(s, out.width, out.height, p), p)
        }
        _ => grain::apply(&out, p),
    };
    lap("grain", timings);
    out
}

pub fn render(ws: &Image, p: &Params, lut: &Lut3D) -> Image {
    render_timed(ws, p, lut, None, &mut Vec::new())
}

/// Renders with the grain pattern drawn from `seed` (see `dng::seed`).
pub fn render_seeded(ws: &Image, p: &Params, lut: &Lut3D, seed: u64) -> Image {
    render_timed(ws, p, lut, Some(seed), &mut Vec::new())
}

/// Size of a `width` x `height` frame after [`downscale`] to `long_side`.
pub fn downscaled_size(width: usize, height: usize, long_side: usize) -> (usize, usize) {
    let long = width.max(height);
    if long <= long_side {
        return (width, height);
    }
    let s = long_side as f64 / long as f64;
    (
        ((width as f64 * s).round() as usize).max(1),
        ((height as f64 * s).round() as usize).max(1),
    )
}

/// The frame reduced so its long side is at most `long_side`, with Pillow's antialiased bilinear
/// filter. Sizes in the render parameters are fractions of the long side, so a reduced frame
/// renders as a reduced copy of the full render.
///
/// The mean is taken over square roots of the values (sign kept), not over linear light: the
/// render curves are closer to a power than to a line, so a reduced frame averaged this way
/// renders much closer to the full render reduced afterwards, mostly on bright edges.
pub fn downscale(img: &Image, long_side: usize) -> Image {
    let long = img.width.max(img.height);
    if long <= long_side {
        return img.clone();
    }
    let (w, h) = downscaled_size(img.width, img.height, long_side);
    let sqrt = |v: f32| v.abs().sqrt().copysign(v);
    let mut data = resize_ch_mapped(
        Filter::Bilinear,
        &img.data,
        img.width,
        img.height,
        3,
        w,
        h,
        None,
        sqrt,
    );
    for_chunks(&mut data, 1 << 16, |_, c| {
        c.iter_mut().for_each(|v| *v *= v.abs())
    });
    Image::from_vec(w, h, data)
}

/// Steps of the interactive render, in order. Each keeps its result and re-runs only when the
/// parameters it reads change or an earlier step re-ran.
pub const STEPS: [&str; 9] = [
    "halation field",
    "halation",
    "highlights",
    "vibrance, table and scene analysis",
    "lights",
    "soften blur",
    "finish",
    "grain field",
    "grain",
];

/// The steps whose results each step reads (the reduced frame aside).
const STEP_INPUTS: [&[usize]; 9] = [&[], &[0], &[1], &[2], &[2, 3], &[4], &[4, 5], &[], &[6, 7]];

fn step_key(p: &Params, step: usize) -> Vec<f32> {
    let on = |b: bool| if b { 1.0 } else { 0.0 };
    match step {
        0 => vec![on(p.halation_amount > 0.0), p.halation_radius, on(streaks::active(p)), p.streak_length, p.streak_threshold_ev],
        1 => vec![p.halation_amount, p.halation_tint, p.streak_amount, p.streak_hue, p.streak_color],
        2 => vec![
            p.highlight_compress,
            p.highlight_compress_ev,
            p.highlight_headroom_ev,
            p.highlight_compress_radius,
            p.highlight_compress_edge,
            p.highlight_detail,
        ],
        3 => vec![
            on(lights::active(p)),
            p.chroma_vibrance,
            p.chroma_vibrance_cast,
        ],
        4 => vec![
            p.light_hue_keep,
            p.light_chroma,
            p.light_hue_area,
            p.light_red_hue,
            p.light_floor,
            p.light_lift,
        ],
        5 => vec![on(p.finish_soften > 0.0), p.finish_soften_radius],
        6 => vec![
            p.finish_mid_darken,
            p.finish_contrast,
            p.finish_pivot,
            p.finish_highlight_warmth,
            p.finish_shadow_warmth,
            p.finish_shadow_tint,
            p.finish_shadows,
            p.finish_blacks,
            p.finish_whites,
            p.finish_hue,
            p.finish_saturation,
            p.finish_soften,
        ],
        7 => vec![
            on(p.grain_amount > 0.0),
            p.grain_size,
            on(p.grain_colour > 0.0),
        ],
        _ => vec![
            p.grain_amount,
            p.grain_shadows,
            p.grain_highlights,
            p.grain_colour,
        ],
    }
}

/// Interactive render of a reduced frame (see [`STEPS`]).
pub struct Preview {
    ws: Image,
    full_long: usize,
    seed: u64,
    /// exposure gain applied on top of `ws`
    exposure: f32,
    /// counts frame replacements, to know when a kept highlight base is stale
    frame_id: u32,
    /// highlight base, the key it was made for, and the exposure it was made at
    highlight_base: Option<(Vec<f32>, Vec<f32>, f32)>,
    grain_gain: Option<(f32, f32)>,
    lut: Lut3D,
    keys: [Option<Vec<f32>>; 9],
    grain_fields: Option<grain::Fields>,
    halation_field: Option<Vec<f32>>,
    /// streak light of the frame at the exposure it was drawn for (not linear in it: thresholded)
    streak_field: Option<Vec<f32>>,
    halation: Option<Image>,
    highlights: Option<Image>,
    /// the highlights result with vibrance, when vibrance is on
    vibrant: Option<Image>,
    table: Option<(Image, Option<lights::Analysis>)>,
    lights: Option<Image>,
    soften: Option<Option<Vec<f32>>>,
    finish: Option<Image>,
    grain: Option<Image>,
}

impl Preview {
    pub fn new(full: &Image, long_side: usize, lut: Lut3D) -> Self {
        Self::from_frame(downscale(full, long_side), full.width.max(full.height), lut)
    }

    /// A preview of an already reduced frame; `full_long` is the long side of the full frame.
    pub fn from_frame(ws: Image, full_long: usize, lut: Lut3D) -> Self {
        Self {
            seed: grain::seed(&ws),
            ws,
            full_long,
            exposure: 1.0,
            frame_id: 0,
            highlight_base: None,
            grain_gain: None,
            lut,
            keys: Default::default(),
            grain_fields: None,
            halation_field: None,
            streak_field: None,
            halation: None,
            highlights: None,
            vibrant: None,
            table: None,
            lights: None,
            soften: None,
            finish: None,
            grain: None,
        }
    }

    pub fn frame(&self) -> &Image {
        &self.ws
    }

    /// Draws the grain pattern from `seed` instead of the frame (see `dng::seed`).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self.keys = Default::default();
        self
    }

    /// Scales the frame by `gain` for the next renders. Cheaper than `set_frame` with a scaled
    /// copy: the halation field is reused, since it scales with the frame.
    pub fn set_exposure(&mut self, gain: f32) {
        self.exposure = gain;
    }

    fn key(&self, p: &Params, step: usize) -> Vec<f32> {
        let mut k = step_key(p, step);
        if step == 1 {
            k.push(self.exposure);
        }
        if step == 0 && streaks::active(p) {
            k.push(self.exposure);
        }
        k
    }

    /// Replaces the reduced frame (same size, new exposure or white balance): every step runs
    /// again on the next render, with the grain pattern kept.
    pub fn set_frame(&mut self, ws: Image) {
        assert_eq!((ws.width, ws.height), (self.ws.width, self.ws.height));
        self.ws = ws;
        self.keys = Default::default();
        self.frame_id += 1;
    }

    /// Grain on the reduced frame is drawn weaker by this factor, so it looks as the full
    /// render's grain does when that render is shown at the preview's size.
    fn grain_gain(&mut self, size: f32) -> f32 {
        match self.grain_gain {
            Some((s, g)) if s == size => g,
            _ => {
                let long = self.ws.width.max(self.ws.height);
                let g = grain::view_gain(self.full_long, long, size);
                self.grain_gain = Some((size, g));
                g
            }
        }
    }

    /// Renders with `p`; returns the image and the first step that had to run (`STEPS.len()`
    /// when nothing changed). A step runs when the parameters it reads changed or a step it
    /// takes its input from ran.
    pub fn render(&mut self, p: &Params) -> (&Image, usize) {
        let mut ran = [false; STEPS.len()];
        for s in 0..STEPS.len() {
            ran[s] = self.keys[s].as_deref() != Some(&self.key(p, s)[..])
                || STEP_INPUTS[s].iter().any(|&d| ran[d]);
        }
        let first = ran.iter().position(|&r| r).unwrap_or(STEPS.len());
        let gain = self.grain_gain(p.grain_size);
        for step in (0..STEPS.len()).filter(|&s| ran[s]) {
            match step {
                0 => {
                    if let Some(f) = self.halation_field.take() {
                        crate::buf::give(f);
                    }
                    self.halation_field = (p.halation_amount > 0.0)
                        .then(|| halation::field(&self.ws, p.halation_radius));
                    if let Some(f) = self.streak_field.take() {
                        crate::buf::give(f);
                    }
                    self.streak_field = streaks::active(p).then(|| streaks::field(&self.ws, p, self.exposure));
                }
                1 => {
                    let g = self.exposure;
                    self.halation = Some(match &self.halation_field {
                        Some(f) => halation::combine_scaled(&self.ws, f, p, g),
                        None => {
                            let mut out = self.ws.clone();
                            if g != 1.0 {
                                crate::parallel::update_px::<3, _>(&mut out.data, |_, px| {
                                    px.iter_mut().for_each(|v| *v *= g)
                                });
                            }
                            out
                        }
                    });
                    if let (Some(img), Some(f)) = (self.halation.as_mut(), &self.streak_field) {
                        streaks::add(img, f, p);
                    }
                }
                2 => {
                    let input = self.halation.as_ref().unwrap();
                    // the base depends on the halation result up to its exposure gain
                    let mut key = step_key(p, 0);
                    key.extend(step_key(p, 1));
                    if streaks::active(p) {
                        // streaks do not scale with exposure, so the base follows it too
                        key.push(self.exposure);
                    }
                    key.extend([
                        p.highlight_compress_radius,
                        p.highlight_compress_edge,
                        self.frame_id as f32,
                    ]);
                    let fresh = matches!(&self.highlight_base, Some((_, k, _)) if *k == key);
                    if p.highlight_compress > 0.0 && !fresh {
                        if let Some((b, _, _)) = self.highlight_base.take() {
                            crate::buf::give(b);
                        }
                        let b = highlights::base(input, p);
                        self.highlight_base = Some((b, key, self.exposure));
                    }
                    let kept = self
                        .highlight_base
                        .as_ref()
                        .filter(|_| p.highlight_compress > 0.0)
                        .map(|(b, _, g0)| (&b[..], (self.exposure / g0).log2()));
                    self.highlights = Some(highlights::compress_with(input, p, kept));
                }
                3 => {
                    self.vibrant = vibrance::active(p)
                        .then(|| vibrance::apply(self.highlights.as_ref().unwrap(), p));
                    let input = self.vibrant.as_ref().or(self.highlights.as_ref()).unwrap();
                    let mut out = self.lut.apply(input);
                    clip(&mut out);
                    let an = lights::active(p).then(|| lights::Analysis::new(input));
                    self.table = Some((out, an));
                }
                4 => {
                    let (out, an) = self.table.as_ref().unwrap();
                    let ws = self.vibrant.as_ref().or(self.highlights.as_ref()).unwrap();
                    self.lights = Some(match an {
                        Some(an) => {
                            let mut res = lights::restore_with(out, ws, an, p, &self.lut);
                            clip(&mut res);
                            res
                        }
                        None => out.clone(),
                    });
                }
                5 => {
                    if let Some(Some(b)) = self.soften.take() {
                        crate::buf::give(b);
                    }
                    self.soften = Some(finish::soften_blur_reduced(
                        self.lights.as_ref().unwrap(),
                        p,
                        self.full_long,
                    ));
                }
                6 => {
                    let input = self.lights.as_ref().unwrap();
                    let blur = self.soften.as_ref().unwrap().as_deref();
                    self.finish = Some(finish::apply_with(input, blur, p));
                }
                7 => {
                    // the seed is fixed per frame, so the pattern holds still while sliders move
                    let (w, h) = (self.ws.width, self.ws.height);
                    self.grain_fields =
                        (p.grain_amount > 0.0).then(|| grain::fields(self.seed, w, h, p));
                }
                _ => {
                    let input = self.finish.as_ref().unwrap();
                    self.grain = Some(match &self.grain_fields {
                        Some(f) => {
                            let q = Params {
                                grain_amount: p.grain_amount * gain,
                                ..p.clone()
                            };
                            grain::add(input, f, &q)
                        }
                        None => input.clone(),
                    });
                }
            }
            self.keys[step] = Some(self.key(p, step));
        }
        (self.grain.as_ref().unwrap(), first)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The preview's caching (kept steps, exposure as a gain, kept highlight base) must give
    /// the full render of the equivalent frame after any sequence of changes.
    #[test]
    fn unreduced_preview_follows_the_full_render_through_any_changes() {
        let (w, h) = (48, 36);
        let frame = |k: f32| {
            let data: Vec<f32> = (0..w * h * 3)
                .map(|i| k * (0.02 + ((i * 7919) % 211) as f32 / 60.0))
                .collect();
            Image::from_vec(w, h, data)
        };
        let table: Vec<f32> = (0..27)
            .flat_map(|i| [i as f32 / 26.0, 0.5, 1.0 - i as f32 / 26.0])
            .collect();
        let lut = Lut3D::new(3, -8.0, 8.0, 0.18, table);
        let seed = 12345;
        let mut p = Params {
            halation_amount: 0.15,
            highlight_compress: 1.0,
            highlight_headroom_ev: 0.5,
            highlight_detail: 2.0,
            light_chroma: 1.3,
            light_lift: 0.5,
            finish_saturation: 0.74,
            finish_mid_darken: 0.16,
            finish_soften: 0.3,
            grain_amount: 0.015,
            ..Params::default()
        };
        let mut pv = Preview::from_frame(frame(1.0), w.max(h), lut.clone()).with_seed(seed);
        let mut base = 1.0f32;
        let check = |pv: &mut Preview, p: &Params, base: f32, gain: f32| {
            let mut scaled = frame(base);
            scaled.data.iter_mut().for_each(|v| *v *= gain);
            let want = render_seeded(&scaled, p, &lut, seed);
            let got = pv.render(p).0;
            for (a, b) in got.data.iter().zip(&want.data) {
                assert!((a - b).abs() <= 2e-4, "{a} {b}");
            }
        };
        check(&mut pv, &p, base, 1.0);
        for (step, gain) in [
            (0, 1.6f32),
            (1, 1.6),
            (2, 0.7),
            (3, 0.7),
            (4, 2.0),
            (5, 2.0),
            (6, 1.2),
            (7, 0.9),
            (8, 0.9),
            (9, 1.1),
            (10, 1.1),
            (11, 1.5),
        ] {
            match step {
                0 => {}
                1 => p.highlight_detail = 1.0,
                2 => p.halation_amount = 0.3,
                3 => {
                    base = 1.3;
                    pv.set_frame(frame(base));
                }
                4 => p.light_chroma = 1.0,
                5 => p.highlight_compress_radius = 0.05,
                6 => p.chroma_vibrance = 1.5,
                7 => p.chroma_vibrance_cast = 0.5,
                8 => {
                    p.finish_shadows = 0.15;
                    p.finish_hue = 20.0;
                }
                9 => {
                    p.finish_shadow_warmth = 0.03;
                    p.finish_shadow_tint = -0.02;
                }
                10 => {
                    p.streak_amount = 1.0;
                    p.streak_threshold_ev = 1.0;
                }
                _ => {}
            }
            pv.set_exposure(gain);
            check(&mut pv, &p, base, gain);
        }
    }

    #[test]
    fn preview_reruns_only_what_changed_and_matches_a_full_render() {
        let (w, h) = (40, 30);
        let data: Vec<f32> = (0..w * h * 3).map(|i| (i % 97) as f32 / 40.0).collect();
        let img = Image::from_vec(w, h, data);
        let lut = Lut3D::new(2, -8.0, 8.0, 0.18, [0.0f32, 1.0].repeat(12));
        let mut p = Params {
            halation_amount: 0.15,
            finish_saturation: 0.8,
            ..Params::default()
        };
        let mut pv = Preview::new(&img, 100, lut.clone());
        let (out, first) = pv.render(&p);
        assert_eq!(first, 0);
        assert_eq!(*out, render(&img, &p, &lut));
        assert_eq!(pv.render(&p).1, STEPS.len());
        p.finish_saturation = 0.9;
        let (out, first) = pv.render(&p);
        assert_eq!(first, 6);
        assert_eq!(*out, render(&img, &p, &lut));
        p.halation_amount = 0.3;
        p.light_chroma = 1.3;
        let (out, first) = pv.render(&p);
        assert_eq!(first, 1);
        assert_eq!(*out, render(&img, &p, &lut));
    }

    #[test]
    fn downscale_keeps_the_aspect_and_the_mean() {
        let img = Image::from_vec(400, 300, vec![0.25; 400 * 300 * 3]);
        let small = downscale(&img, 100);
        assert_eq!((small.width, small.height), (100, 75));
        assert!(small.data.iter().all(|v| (v - 0.25).abs() < 1e-6));
    }

    #[test]
    fn downscale_averages_square_roots() {
        // columns alternate 0 and 1: away from the borders the reduced value is ((0 + 1) / 2)^2, not 1 / 2
        let data = (0..40 * 40 * 3).map(|i| ((i / 3) % 2) as f32).collect();
        let small = downscale(&Image::from_vec(40, 40, data), 10);
        let inner = small.data.chunks(30).flat_map(|row| &row[3..27]);
        assert!(inner.into_iter().all(|v| (v - 0.25).abs() < 1e-3));
    }
}
