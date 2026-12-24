//! Colour of very saturated lights after the film table (see the reference engine's
//! `render/lights.py`): where the scene itself is saturated and lit, the output hue is turned
//! back towards the scene's, chroma scaled, lightness raised towards a grey's, and colours
//! pushed out of gamut brought back towards grey L 0.5 at constant hue.

use crate::color::{
    ACESCG_Y, dot4, eotf4, linear_to_oklab, linear_to_oklab4, oetf4, oklab_to_linear4,
    scene_oklab4, smoothstep4, srgb_eotf,
};
use std::sync::OnceLock;

use crate::image::{Image, Part};
use crate::lut::Lut3D;
use crate::parallel::{map_plane, map_px, map_rgb, update_rgb};
use crate::params::Params;
use crate::resample::{Filter, Resizer, box_radius, gaussian_blur, gaussian_blur_in_place};
use crate::simd::{F4, Mask};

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
fn saturation(lab: [F4; 3]) -> F4 {
    (lab[1] * lab[1] + lab[2] * lab[2]).sqrt() / lab[0].max(0.02)
}

#[inline(always)]
fn light_weight(lab: [F4; 3]) -> F4 {
    smoothstep4(SATURATION_LO, SATURATION_HI, saturation(lab))
        * smoothstep4(LIGHTNESS_LO, LIGHTNESS_HI, lab[0])
}

/// Oklab L of the table's neutral axis, sampled at its grid points.
struct GreyAxis {
    l: Vec<f32>,
    ev_min: f32,
    per_ev: f32,
    floor: f32,
    grey: f32,
}

impl GreyAxis {
    fn new(lut: &Lut3D) -> Self {
        let n = lut.size;
        let l: Vec<f32> = (0..n)
            .map(|i| {
                let o = ((i * n + i) * n + i) * 3;
                let d = [0, 1, 2].map(|c| srgb_eotf(lut.table[o + c].clamp(0.0, 1.0)));
                linear_to_oklab(d)[0]
            })
            .collect();
        Self {
            l,
            ev_min: lut.ev_min,
            per_ev: (n - 1) as f32 / (lut.ev_max - lut.ev_min),
            floor: lut.grey * 2f32.powf(lut.ev_min),
            grey: lut.grey,
        }
    }

    /// L the table gives a neutral of scene luminance `y` (linear between grid points).
    #[inline(always)]
    fn at(&self, y: F4) -> F4 {
        let x = (y.max(self.floor) * (1.0 / self.grey)).log2();
        let top = self.l.len() - 1;
        let pos = ((x - self.ev_min) * self.per_ev).clamp(0.0, top as f32);
        let (i, whole) = pos.min(top as f32 - 0.5).floor_index();
        let (mut a, mut b) = ([0f32; 4], [0f32; 4]);
        for k in 0..4 {
            (a[k], b[k]) = (self.l[i[k] as usize], self.l[i[k] as usize + 1]);
        }
        let (a, b) = (F4::load(&a), F4::load(&b));
        a + (pos - whole) * (b - a)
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
fn out_of_gamut(lin: [F4; 3]) -> Mask {
    let least = lin[0].min(lin[1]).min(lin[2]);
    let most = lin[0].max(lin[1]).max(lin[2]);
    // how far past either end of the range
    F4::from(1e-4).lt((-least).max(most - 1.0))
}

/// Linear RGB of `lab`, moved towards grey L 0.5 by bisection where outside the gamut and
/// `on`.
#[inline(always)]
fn fit_gamut(lab: [F4; 3], on: Mask) -> [F4; 3] {
    let lin = oklab_to_linear4(lab);
    let out = out_of_gamut(lin);
    if !on.and(out).any() {
        return lin;
    }
    let toward = |m: F4| [lab[0] * m + GAMUT_L * (1.0 - m), lab[1] * m, lab[2] * m];
    let (mut lo, mut hi) = (F4::from(0.0), F4::from(1.0));
    for _ in 0..GAMUT_STEPS {
        let mid = 0.5 * (lo + hi);
        let past = out_of_gamut(oklab_to_linear4(toward(mid)));
        (lo, hi) = (past.select(lo, mid), past.select(mid, hi));
    }
    let fit = oklab_to_linear4(toward(lo));
    [
        out.select(fit[0], lin[0]),
        out.select(fit[1], lin[1]),
        out.select(fit[2], lin[2]),
    ]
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
        let w = map_plane(&src, |_, v| light_weight(v));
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
    let mut src = map_rgb(rows, |_, v| scene_oklab4(v));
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
    let w = map_plane(&src, |_, v| light_weight(v));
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
    let grey = (p.light_lift > 0.0).then(|| GreyAxis::new(lut));
    let red_turn = p.light_red_hue.to_radians();
    // Pixels of no weight come back unchanged (the reference converts them to Oklab and back).
    update_rgb(out, |i, px| {
        let wi = F4::at(w, i);
        let lit = F4::from(0.0).lt(wi);
        if !lit.any() {
            return px;
        }
        let s = F4::px_at(src, i);
        let mut lab = linear_to_oklab4([eotf4(px[0]), eotf4(px[1]), eotf4(px[2])]);
        let mut c = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
        let mut h = lab[2].atan2(lab[1]);
        let mut target = s[2].atan2(s[1]);
        if let Some(area) = area {
            target = target + p.light_hue_area * (F4::at(area, i) - target).wrap_angle();
        }
        if p.light_red_hue != 0.0 {
            let off = (target - RED_HUE).wrap_angle().abs();
            target = target + red_turn * (1.0 - smoothstep4(RED_FULL, RED_ZERO, off));
        }
        h = h + p.light_hue_keep * wi * (target - h).wrap_angle();
        c = c * (1.0 + wi * (p.light_chroma - 1.0));
        if let Some(g) = &grey {
            let y = dot4(F4::px_at(ws, i), ACESCG_Y);
            lab[0] = lab[0] + p.light_lift * wi * (g.at(y) - lab[0]).max(0.0);
        }
        if p.light_floor > 0.0 {
            let floor = p.light_floor * saturation(s) * lab[0].clamp(0.0, 1.0);
            c = c + wi * (floor - c).max(0.0);
        }
        let (sin, cos) = h.sin_cos();
        let v = fit_gamut([lab[0], c * cos, c * sin], lit);
        let done = |c: usize| lit.select(oetf4(v[c]), px[c]);
        [done(0), done(1), done(2)]
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_gamut_returns_colours_inside() {
        let all = F4::from(0.0).le(0.0);
        let fit = |lab: [f32; 3]| fit_gamut(lab.map(F4::from), all).map(|v| v.array()[0]);
        for lab in [[0.85f32, 0.3, 0.05], [0.4, -0.2, -0.3], [0.6, 0.0, 0.0]] {
            let lin = fit(lab);
            assert!(
                lin.iter().all(|v| (-2e-4..=1.0 + 2e-4).contains(v)),
                "{lab:?} -> {lin:?}"
            );
        }
        let grey = oklab_to_linear4([0.6, 0.0, 0.0].map(F4::from));
        assert_eq!(fit([0.6, 0.0, 0.0]), grey.map(|v| v.array()[0]));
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
