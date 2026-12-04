//! Colour of very saturated lights after the film table (see the reference engine's
//! `render/lights.py`): where the scene itself is saturated and lit, the output hue is turned
//! back towards the scene's, chroma scaled, lightness raised towards a grey's, and colours
//! pushed out of gamut brought back towards grey L 0.5 at constant hue.

use crate::color::{
    ACESCG_Y, dot, eotf, linear_to_oklab, oetf, oklab_to_linear, scene_oklab, smoothstep,
    srgb_eotf, wrap,
};
use std::sync::OnceLock;

use crate::image::Image;
use crate::lut::Lut3D;
use crate::parallel::{map_px, update_px};
use crate::params::Params;
use crate::resample::{gaussian_blur, resize};

const SATURATION_LO: f32 = 0.18;
const SATURATION_HI: f32 = 0.40;
const LIGHTNESS_LO: f32 = 0.15;
const LIGHTNESS_HI: f32 = 0.25;
const SMOOTH: f64 = 0.004;
const AREA: f64 = 0.03;
const AREA_SIDE: f64 = 512.0;
const GAMUT_L: f32 = 0.5;
const GAMUT_STEPS: usize = 10;
const RED_HUE: f32 = 20.0 * std::f32::consts::PI / 180.0;
const RED_FULL: f32 = 5.0 * std::f32::consts::PI / 180.0;
const RED_ZERO: f32 = 20.0 * std::f32::consts::PI / 180.0;

#[inline(always)]
fn saturation(lab: [f32; 3]) -> f32 {
    lab[1].hypot(lab[2]) / lab[0].max(0.02)
}

#[inline(always)]
fn light_weight(lab: [f32; 3]) -> f32 {
    smoothstep(SATURATION_LO, SATURATION_HI, saturation(lab))
        * smoothstep(LIGHTNESS_LO, LIGHTNESS_HI, lab[0])
}

/// Oklab L of the table's neutral axis, sampled at its grid points.
struct GreyAxis {
    l: Vec<f32>,
    ev_min: f64,
    ev_max: f64,
    floor: f32,
    grey: f32,
}

impl GreyAxis {
    fn new(lut: &Lut3D) -> Self {
        let n = lut.size;
        let l = (0..n)
            .map(|i| {
                let o = ((i * n + i) * n + i) * 3;
                let d = [0, 1, 2].map(|c| srgb_eotf(lut.table[o + c].clamp(0.0, 1.0)));
                linear_to_oklab(d)[0]
            })
            .collect();
        Self {
            l,
            ev_min: lut.ev_min as f64,
            ev_max: lut.ev_max as f64,
            floor: lut.grey * 2f32.powf(lut.ev_min),
            grey: lut.grey,
        }
    }

    /// L the table gives a neutral of scene luminance `y` (linear between grid points).
    fn at(&self, y: f32) -> f32 {
        let x = (y.max(self.floor) / self.grey).log2() as f64;
        let n = self.l.len();
        let pos = (x - self.ev_min) / (self.ev_max - self.ev_min) * (n - 1) as f64;
        if pos <= 0.0 {
            return self.l[0];
        }
        if pos >= (n - 1) as f64 {
            return self.l[n - 1];
        }
        let i = pos.floor() as usize;
        let t = pos - i as f64;
        (self.l[i] as f64 + t * (self.l[i + 1] as f64 - self.l[i] as f64)) as f32
    }
}

/// Hue of the light-weighted mean of scene (a, b) over AREA of the long side.
fn area_hue(src: &[f32], w: &[f32], width: usize, height: usize) -> Vec<f32> {
    let f = ((width.max(height) as f64 / AREA_SIDE).round_ties_even() as usize).max(1);
    let (sh, sw) = ((height / f).max(1), (width / f).max(1));
    let a: Vec<f32> = w
        .iter()
        .enumerate()
        .map(|(i, k)| k * src[i * 3 + 1])
        .collect();
    let b: Vec<f32> = w
        .iter()
        .enumerate()
        .map(|(i, k)| k * src[i * 3 + 2])
        .collect();
    let (sa, sb) = (
        resize(&a, width, height, sw, sh, None),
        resize(&b, width, height, sw, sh, None),
    );
    let small: Vec<f32> = sa.iter().zip(&sb).flat_map(|(x, y)| [*x, *y]).collect();
    let small = gaussian_blur(&small, sw, 2, AREA * sw.max(sh) as f64);
    let ua: Vec<f32> = small.iter().step_by(2).copied().collect();
    let ub: Vec<f32> = small.iter().skip(1).step_by(2).copied().collect();
    let (ba, bb) = (
        resize(&ua, sw, sh, width, height, None),
        resize(&ub, sw, sh, width, height, None),
    );
    ba.iter().zip(&bb).map(|(x, y)| y.atan2(*x)).collect()
}

#[inline(always)]
fn in_gamut(lin: [f32; 3]) -> bool {
    lin.iter().all(|&v| (-1e-4..=1.0 + 1e-4).contains(&v))
}

/// Linear RGB of `lab`, moved towards grey L 0.5 by bisection if outside the gamut.
#[inline(always)]
fn fit_gamut(lab: [f32; 3]) -> [f32; 3] {
    let lin = oklab_to_linear(lab);
    if in_gamut(lin) {
        return lin;
    }
    let toward = |m: f32| [lab[0] * m + GAMUT_L * (1.0 - m), lab[1] * m, lab[2] * m];
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..GAMUT_STEPS {
        let mid = 0.5 * (lo + hi);
        if in_gamut(oklab_to_linear(toward(mid))) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    oklab_to_linear(toward(lo))
}

pub fn active(p: &Params) -> bool {
    p.light_hue_keep > 0.0 || p.light_chroma != 1.0 || p.light_lift > 0.0 || p.light_floor > 0.0
}

/// What the light colour pass reads from the scene alone: its smoothed Oklab, the light
/// weight of each pixel and, when asked for, the hue of the light around it.
pub struct Analysis {
    src: Vec<f32>,
    w: Vec<f32>,
    any: bool,
    area: OnceLock<Vec<f32>>,
    width: usize,
    height: usize,
}

impl Analysis {
    pub fn new(ws: &Image) -> Self {
        let (width, height) = (ws.width, ws.height);
        let mut src = map_px::<3, 3, _>(&ws.data, |_, v| scene_oklab(v));
        let sigma = SMOOTH * width.max(height) as f64;
        if sigma >= 0.5 {
            let b = gaussian_blur(&src, width, 3, sigma);
            crate::buf::give(std::mem::replace(&mut src, b));
        }
        let w = map_px::<3, 1, _>(&src, |_, v| [light_weight(v)]);
        let any = w.iter().any(|&v| v != 0.0);
        Self {
            src,
            w,
            any,
            area: OnceLock::new(),
            width,
            height,
        }
    }

    fn area(&self) -> &[f32] {
        self.area
            .get_or_init(|| area_hue(&self.src, &self.w, self.width, self.height))
    }
}

impl Drop for Analysis {
    fn drop(&mut self) {
        crate::buf::give(std::mem::take(&mut self.src));
        crate::buf::give(std::mem::take(&mut self.w));
    }
}

/// `out` is the table's display-encoded output (clipped), `ws` its scene-linear ACEScg input.
pub fn restore(out: &Image, ws: &Image, p: &Params, lut: &Lut3D) -> Image {
    if !active(p) {
        return out.clone();
    }
    restore_with(out, ws, &Analysis::new(ws), p, lut)
}

/// [`restore`] with the scene analysis already made.
pub fn restore_with(out: &Image, ws: &Image, an: &Analysis, p: &Params, lut: &Lut3D) -> Image {
    if !active(p) || !an.any {
        return out.clone();
    }
    let (src3, w) = (an.src.as_chunks::<3>().0, &an.w);
    let area = (p.light_hue_area > 0.0).then(|| an.area());
    let grey = (p.light_lift > 0.0).then(|| GreyAxis::new(lut));
    let red_turn = p.light_red_hue.to_radians();
    let ws3 = ws.data.as_chunks::<3>().0;
    let mut res = out.clone();
    // Pixels of no weight come back unchanged (the reference converts them to Oklab and back).
    update_px::<3, _>(&mut res.data, |i, px| {
        let wi = w[i];
        if wi == 0.0 {
            return;
        }
        let s = src3[i];
        let mut lab = linear_to_oklab(px.map(eotf));
        let mut c = lab[1].hypot(lab[2]);
        let mut h = lab[2].atan2(lab[1]);
        let mut target = s[2].atan2(s[1]);
        if let Some(area) = &area {
            target += p.light_hue_area * wrap(area[i] - target);
        }
        if p.light_red_hue != 0.0 {
            let off = wrap(target - RED_HUE).abs();
            target += red_turn * (1.0 - smoothstep(RED_FULL, RED_ZERO, off));
        }
        h += p.light_hue_keep * wi * wrap(target - h);
        c *= 1.0 + wi * (p.light_chroma - 1.0);
        if let Some(g) = &grey {
            lab[0] += p.light_lift * wi * (g.at(dot(ws3[i], ACESCG_Y)) - lab[0]).max(0.0);
        }
        if p.light_floor > 0.0 {
            let floor = p.light_floor * saturation(s) * lab[0].clamp(0.0, 1.0);
            c += wi * (floor - c).max(0.0);
        }
        lab[1] = c * h.cos();
        lab[2] = c * h.sin();
        *px = fit_gamut(lab).map(oetf);
    });
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_gamut_returns_colours_inside() {
        for lab in [[0.85f32, 0.3, 0.05], [0.4, -0.2, -0.3], [0.6, 0.0, 0.0]] {
            let lin = fit_gamut(lab);
            assert!(in_gamut(lin), "{lab:?} -> {lin:?}");
        }
        let grey = fit_gamut([0.6, 0.0, 0.0]);
        assert_eq!(grey, oklab_to_linear([0.6, 0.0, 0.0]));
    }

    #[test]
    fn unsaturated_scene_is_untouched() {
        let ws = Image::from_vec(8, 8, [0.2f32, 0.18, 0.16].repeat(64));
        let out = Image::from_vec(8, 8, [0.5f32, 0.45, 0.4].repeat(64));
        let lut = Lut3D::new(2, -8.0, 8.0, 0.18, vec![0.0; 24]);
        let p = Params {
            light_hue_keep: 1.0,
            light_chroma: 1.3,
            ..Params::default()
        };
        assert_eq!(restore(&out, &ws, &p, &lut), out);
    }
}
