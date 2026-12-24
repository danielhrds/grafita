//! Colour of very saturated lights after the film table (see the reference engine's
//! `render/lights.py`): where the scene itself is saturated and lit, the output hue is turned
//! back towards the scene's, chroma scaled, lightness raised towards a grey's, and colours
//! pushed out of gamut brought back towards grey L 0.5 at constant hue.

use crate::color::{
    ACESCG_Y, dot, eotf, linear_to_oklab, oetf, oklab_to_linear, scene_oklab, smoothstep,
    srgb_eotf, wrap,
};
use std::sync::OnceLock;

use crate::image::{Image, Part};
use crate::lut::Lut3D;
use crate::parallel::{map_px, update_px};
use crate::params::Params;
use crate::resample::{Filter, Resizer, box_radius, gaussian_blur, gaussian_blur_in_place};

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

/// Size of the reduced copy the area hue is measured on, for a `w` x `h` frame.
fn area_size(width: usize, height: usize) -> (usize, usize) {
    let f = ((width.max(height) as f64 / AREA_SIDE).round_ties_even() as usize).max(1);
    ((width / f).max(1), (height / f).max(1))
}

/// The light-weighted scene (a, b) planes of any run of pixels.
fn weighted_ab(src: &[f32], w: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let a = w
        .iter()
        .enumerate()
        .map(|(i, k)| k * src[i * 3 + 1])
        .collect();
    let b = w
        .iter()
        .enumerate()
        .map(|(i, k)| k * src[i * 3 + 2])
        .collect();
    (a, b)
}

/// Hue of the light-weighted mean of scene (a, b) over AREA of the long side, gathered from
/// bands of rows given top to bottom and then brought to full size a band at a time.
pub struct AreaGather {
    down: Resizer,
    ta: Vec<f32>,
    tb: Vec<f32>,
}

impl AreaGather {
    pub fn new(width: usize, height: usize) -> Self {
        let (sw, sh) = area_size(width, height);
        Self {
            down: Resizer::new(Filter::Bilinear, width, height, 1, sw, sh, None),
            ta: Vec::with_capacity(sw * height),
            tb: Vec::with_capacity(sw * height),
        }
    }

    /// `src` and `w` of whole rows, as [`analyse_rows`] gives them.
    pub fn add(&mut self, src: &[f32], w: &[f32]) {
        let (a, b) = weighted_ab(src, w);
        self.ta.extend(self.down.horizontal(&a));
        self.tb.extend(self.down.horizontal(&b));
    }

    pub fn finish(self) -> Area {
        let (sw, sh) = (self.down.out_w, self.down.out_h);
        let sa = self.down.vertical(&self.ta, 0, 0, sh);
        let sb = self.down.vertical(&self.tb, 0, 0, sh);
        let small: Vec<f32> = sa.iter().zip(&sb).flat_map(|(x, y)| [*x, *y]).collect();
        let small = gaussian_blur(&small, sw, 2, AREA * sw.max(sh) as f64);
        Area {
            ua: small.iter().step_by(2).copied().collect(),
            ub: small.iter().skip(1).step_by(2).copied().collect(),
            up: Resizer::new(Filter::Bilinear, sw, sh, 1, self.down.w, self.down.h, None),
        }
    }
}

/// The smoothed hue of the light over a frame, at its reduced size.
pub struct Area {
    ua: Vec<f32>,
    ub: Vec<f32>,
    up: Resizer,
}

impl Area {
    /// The hue around each pixel of rows `y0..y1`.
    pub fn rows(&self, y0: usize, y1: usize) -> Vec<f32> {
        let (ba, bb) = (
            self.up.rows(&self.ua, y0, y1),
            self.up.rows(&self.ub, y0, y1),
        );
        hues(ba, bb)
    }

    /// The hue around each pixel of `part` of the same frame at another size.
    pub fn part(&self, part: &Part) -> Vec<f32> {
        let ((sw, sh), (w, h)) = ((self.up.w, self.up.h), part.frame);
        let up = Resizer::new(Filter::Bilinear, sw, sh, 1, w, h, None)
            .part(part.x.clone(), part.y.clone());
        let n = part.y.len();
        hues(up.rows(&self.ua, 0, n), up.rows(&self.ub, 0, n))
    }
}

fn hues(a: Vec<f32>, b: Vec<f32>) -> Vec<f32> {
    let out = map_px::<1, 1, _>(&a, |i, [x]| [b[i].atan2(x)]);
    crate::buf::give(a);
    crate::buf::give(b);
    out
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
    around: OnceLock<Area>,
    area: OnceLock<Vec<f32>>,
    width: usize,
    height: usize,
}

impl Analysis {
    pub fn new(ws: &Image) -> Self {
        Self::of_frame(ws, ws.width.max(ws.height))
    }

    /// The analysis of a part of a frame of long side `long`. Pixels within [`margin`] of the
    /// part's edges are only right where that is the frame's edge too.
    pub fn of_frame(ws: &Image, long: usize) -> Self {
        let (width, height) = (ws.width, ws.height);
        let src = smoothed(&ws.data, width, long);
        let w = map_px::<3, 1, _>(&src, |_, v| [light_weight(v)]);
        let any = w.iter().any(|&v| v != 0.0);
        Self {
            src,
            w,
            any,
            around: OnceLock::new(),
            area: OnceLock::new(),
            width,
            height,
        }
    }

    /// The hue of the light over the frame.
    pub fn around(&self) -> &Area {
        self.around.get_or_init(|| {
            let mut g = AreaGather::new(self.width, self.height);
            g.add(&self.src, &self.w);
            g.finish()
        })
    }

    /// Takes the hue around the pixels of `part` from the analysis `whole` of its frame.
    pub fn take_area(&self, part: &Part, whole: &Analysis) {
        self.area.get_or_init(|| whole.around().part(part));
    }

    fn area(&self) -> &[f32] {
        self.area.get_or_init(|| self.around().rows(0, self.height))
    }
}

impl Drop for Analysis {
    fn drop(&mut self) {
        crate::buf::give(std::mem::take(&mut self.src));
        crate::buf::give(std::mem::take(&mut self.w));
    }
}

/// Scene Oklab of a `width` pixels wide run of rows, smoothed as for a frame of long side
/// `long`.
fn smoothed(rows: &[f32], width: usize, long: usize) -> Vec<f32> {
    let mut src = map_px::<3, 3, _>(rows, |_, v| scene_oklab(v));
    let sigma = SMOOTH * long as f64;
    if sigma >= 0.5 {
        gaussian_blur_in_place(&mut src, width, 3, sigma);
    }
    src
}

/// Rows above and below a band that its smoothed scene reads, for a frame of long side `long`.
pub fn margin(long: usize) -> usize {
    let sigma = SMOOTH * long as f64;
    if sigma >= 0.5 {
        3 * box_radius(sigma)
    } else {
        0
    }
}

/// The smoothed scene Oklab and light weight of rows `core` of `rows`, scene-linear rows of a
/// frame of long side `long`. Rows within [`margin`] of either end of `rows` read past it, so
/// `core` must keep that far from the ends, except where they are the frame's own edges.
pub fn analyse_rows(
    rows: &[f32],
    width: usize,
    long: usize,
    core: std::ops::Range<usize>,
) -> (Vec<f32>, Vec<f32>) {
    let all = smoothed(rows, width, long);
    let src = crate::buf::copy(&all[core.start * width * 3..core.end * width * 3]);
    crate::buf::give(all);
    let w = map_px::<3, 1, _>(&src, |_, v| [light_weight(v)]);
    (src, w)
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
    let mut res = out.clone();
    if active(p) && an.any {
        let area = (p.light_hue_area > 0.0).then(|| an.area());
        restore_rows(&mut res.data, &ws.data, &an.src, &an.w, area, p, lut);
    }
    res
}

/// [`restore`] written over `out`.
pub fn restore_in_place(out: &mut Image, ws: &Image, p: &Params, lut: &Lut3D) {
    if !active(p) {
        return;
    }
    let an = Analysis::new(ws);
    if an.any {
        let area = (p.light_hue_area > 0.0).then(|| an.area());
        restore_rows(&mut out.data, &ws.data, &an.src, &an.w, area, p, lut);
    }
}

/// The light colour pass on any run of pixels: `out` the table's output, `ws` its input, `src`
/// and `w` from [`analyse_rows`] and, when `light_hue_area` is on, the hue around each pixel.
#[allow(clippy::too_many_arguments)]
pub fn restore_rows(
    out: &mut [f32],
    ws: &[f32],
    src: &[f32],
    w: &[f32],
    area: Option<&[f32]>,
    p: &Params,
    lut: &Lut3D,
) {
    if !active(p) {
        return;
    }
    let src3 = src.as_chunks::<3>().0;
    let grey = (p.light_lift > 0.0).then(|| GreyAxis::new(lut));
    let red_turn = p.light_red_hue.to_radians();
    let ws3 = ws.as_chunks::<3>().0;
    // Pixels of no weight come back unchanged (the reference converts them to Oklab and back).
    update_px::<3, _>(out, |i, px| {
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
