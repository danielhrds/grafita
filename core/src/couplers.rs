//! DIR couplers: the spatial part of development inhibition (see the reference engine's
//! `render/couplers.py`).
//!
//! Where a film layer develops it releases inhibitors that slow development in itself and in the
//! other layers. The film table already holds the per-pixel version: each pixel is inhibited by
//! its own density. In film the inhibitors diffuse first, so a pixel is inhibited by the density
//! around it. On flat areas the two agree; across an edge the bright side is held back less and
//! the dark side more, which raises fine contrast and separates neighbouring colours.
//!
//! The step shifts the exposure the table receives so that the table's own per-pixel inhibition
//! plus the shift add up to the spread inhibition. The spread is a Gaussian of
//! `couplers_radius` plus an exponential tail, which is blurred on a reduced copy.
//!
//! The film is described by a `DIRC` block after the table in the `.ilut` file (little endian):
//! magic `DIRC`, version u32 (1), points u32 n, log10 exposure of the first and last point f32,
//! A 3x3 f32 (layer exposure = A @ scene-linear RGB, row major), M 3x3 f32 (inhibition, row =
//! the layer that releases, column = the layer held back), positive u32 (slide film: inhibition
//! follows silver, the inverse of dye density), Gaussian sigma f32 (microns), exponential tail
//! length f32 (microns), tail weight f32, then n x 3 f32 layer densities along the exposure grid.

use std::io;
use std::ops::Range;

use crate::buf;
use crate::image::{Image, Part};
use crate::parallel::{for_chunks, map_px};
use crate::params::Params;
use crate::resample::{
    Filter, Resizer, blur_with, gaussian_blur, reduce_ch, sampled_gaussian_weights,
};

/// 2D exponential exp(-r/l) as two Gaussians: (weight, sigma / l).
const EXP_AS_GAUSSIANS: [(f32, f64); 2] = [(0.6235, 0.9401), (0.3765, 2.5177)];
/// The tail is blurred on a copy reduced so its narrowest Gaussian is this wide.
const MIN_SIGMA: f64 = 2.0;
/// A second step changes the effect by under 0.0002 (Oklab p99 on real photos).
const NEWTON_STEPS: usize = 1;

type M3 = [[f32; 3]; 3];

const LOG2_10: f32 = std::f32::consts::LOG2_10;

#[inline(always)]
fn log10(v: f32) -> f32 {
    v.log2() * std::f32::consts::LOG10_2
}

#[derive(Clone, Debug, PartialEq)]
pub struct Couplers {
    a: M3,
    a_inv: M3,
    m: M3,
    positive: bool,
    tail_ratio: f64,
    tail_w: f32,
    log_e0: f32,
    per_step: f32,
    curves: Vec<[f32; 3]>,
    slopes: Vec<[f32; 3]>,
    dmax: [f32; 3],
}

fn mul(m: &M3, v: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

fn det(m: &M3) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn inverse(m: &M3) -> Option<M3> {
    let d = det(m);
    if d.abs() < 1e-12 {
        return None;
    }
    let c =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    Some([
        [c(1, 2, 1, 2) / d, -c(0, 2, 1, 2) / d, c(0, 1, 1, 2) / d],
        [-c(1, 2, 0, 2) / d, c(0, 2, 0, 2) / d, -c(0, 1, 0, 2) / d],
        [c(1, 2, 0, 1) / d, -c(0, 2, 0, 1) / d, c(0, 1, 0, 1) / d],
    ])
}

/// `x` with `m x = b`, by Cramer's rule.
#[inline(always)]
fn solve(m: &M3, b: [f32; 3]) -> Option<[f32; 3]> {
    let d = det(m);
    if d.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / d;
    let col = |c: usize| {
        let mut n = *m;
        for r in 0..3 {
            n[r][c] = b[r];
        }
        det(&n) * inv
    };
    Some([col(0), col(1), col(2)])
}

impl Couplers {
    /// A `DIRC` block, exactly `b`.
    pub fn from_bytes(b: &[u8]) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if b.len() < 16 || &b[..4] != b"DIRC" {
            return Err(bad("not a DIRC block"));
        }
        let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let f = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        if u(4) != 1 {
            return Err(bad("unsupported DIRC version"));
        }
        let n = u(8) as usize;
        let head = 12 + 4 * (2 + 9 + 9 + 1 + 3);
        if n < 2 || b.len() != head + 4 * 3 * n {
            return Err(bad("DIRC size does not match its data"));
        }
        let (e0, e1) = (f(12), f(16));
        let mat =
            |at: usize| -> M3 { [0, 1, 2].map(|r| [0, 1, 2].map(|c| f(at + 4 * (3 * r + c)))) };
        let a = mat(20);
        let m = mat(56);
        let positive = u(92) != 0;
        let (sigma_um, tail_um, tail_w) = (f(96), f(100), f(104));
        let curves: Vec<[f32; 3]> = (0..n)
            .map(|i| [0, 1, 2].map(|c| f(head + 4 * (3 * i + c))))
            .collect();
        // written so that NaN fails too
        let sane = e1 > e0 && sigma_um > 0.0 && tail_um >= 0.0 && (0.0..1.0).contains(&tail_w);
        if !sane {
            return Err(bad("DIRC values out of range"));
        }
        let a_inv = inverse(&a).ok_or_else(|| bad("DIRC exposure matrix is singular"))?;
        let step = (e1 - e0) / (n - 1) as f32;
        // np.gradient: one-sided at the ends, central inside
        let slopes = (0..n)
            .map(|i| {
                let (lo, hi) = (i.saturating_sub(1), (i + 1).min(n - 1));
                [0, 1, 2].map(|c| (curves[hi][c] - curves[lo][c]) / (step * (hi - lo) as f32))
            })
            .collect();
        let dmax = [0, 1, 2].map(|c| curves.iter().map(|v| v[c]).fold(f32::MIN, f32::max));
        Ok(Self {
            a,
            a_inv,
            m,
            positive,
            tail_ratio: (tail_um / sigma_um) as f64,
            tail_w,
            log_e0: e0,
            per_step: 1.0 / step,
            curves,
            slopes,
            dmax,
        })
    }

    /// Grid point below and fraction past it of each layer's log exposure, clamped to the ends.
    #[inline(always)]
    fn grid(&self, l: [f32; 3]) -> [(usize, f32); 3] {
        let n = self.curves.len();
        let top = (n - 1) as f32;
        l.map(|v| {
            let t = ((v - self.log_e0) * self.per_step).clamp(0.0, top);
            let i = (t as usize).min(n - 2);
            (i, t - i as f32)
        })
    }

    #[inline(always)]
    fn at(table: &[[f32; 3]], g: [(usize, f32); 3]) -> [f32; 3] {
        [0, 1, 2].map(|c| {
            let (i, fr) = g[c];
            table[i][c] + fr * (table[i + 1][c] - table[i][c])
        })
    }

    #[inline(always)]
    fn layers(&self, px: [f32; 3]) -> [f32; 3] {
        mul(&self.a, px).map(|v| v.max(1e-10))
    }

    /// Per-pixel inhibition each layer receives, in log10 exposure.
    #[inline(always)]
    fn inhibitor_log(&self, l: [f32; 3]) -> [f32; 3] {
        self.inhibitor_at(self.grid(l))
    }

    #[inline(always)]
    fn inhibitor_at(&self, g: [(usize, f32); 3]) -> [f32; 3] {
        let mut d = Self::at(&self.curves, g);
        if self.positive {
            d = [0, 1, 2].map(|c| self.dmax[c] - d[c]);
        }
        [0, 1, 2].map(|m| d[0] * self.m[0][m] + d[1] * self.m[1][m] + d[2] * self.m[2][m])
    }

    /// The pixel `px`, whose own inhibition is `c`, with its inhibition spread as `spread`
    /// (same units as [`inhibitor_rows`]).
    #[inline(always)]
    fn shift(&self, px: [f32; 3], c: [f32; 3], spread: [f32; 3], amount: f32) -> [f32; 3] {
        let layer = self.layers(px);
        let l = layer.map(log10);
        let want = [0, 1, 2].map(|k| amount * (c[k] - spread[k]));
        // the table inhibits by the density of the exposure it is given, so a shift also moves
        // its own inhibition: solve shift - (c(l + shift) - c(l)) = want by Newton
        let sign = if self.positive { -1.0 } else { 1.0 };
        let mut s = want;
        for _ in 0..NEWTON_STEPS {
            let g = self.grid([0, 1, 2].map(|k| l[k] + s[k]));
            let c1 = self.inhibitor_at(g);
            let r = [0, 1, 2].map(|k| want[k] + c1[k] - c[k] - s[k]);
            let slope = Self::at(&self.slopes, g).map(|v| sign * v);
            // d c_m / d s_k = slope_k M[k][m]
            let jac: M3 = [0, 1, 2]
                .map(|m| [0, 1, 2].map(|k| (m == k) as i32 as f32 - slope[k] * self.m[k][m]));
            let Some(d) = solve(&jac, r) else { break };
            s = [0, 1, 2].map(|k| s[k] + d[k]);
        }
        let delta = [0, 1, 2].map(|k| layer[k] * ((s[k] * LOG2_10).exp2() - 1.0));
        let back = mul(&self.a_inv, delta);
        [0, 1, 2].map(|k| px[k] + back[k])
    }
}

/// Whether the step runs: an amount above zero and a film that describes its couplers.
pub fn active<'a>(p: &Params, film: Option<&'a Couplers>) -> Option<&'a Couplers> {
    film.filter(|_| p.couplers_amount > 0.0)
}

/// Gaussian sigma in pixels for a frame of long side `long`.
pub fn sigma_px(p: &Params, long: usize) -> f64 {
    p.couplers_width() as f64 * long as f64
}

/// Rows above and below a band that its Gaussian reads.
pub fn margin(p: &Params, long: usize) -> usize {
    sampled_gaussian_weights(sigma_px(p, long)).len() / 2
}

/// Per-pixel inhibition of scene-linear rows, three values a pixel.
pub fn inhibitor_rows(cp: &Couplers, rows: &[f32]) -> Vec<f32> {
    map_px::<3, 3, _>(rows, |_, px| cp.inhibitor_log(cp.layers(px).map(log10)))
}

/// Size of the blocks the inhibition is averaged over for the tail (1: none).
pub fn tail_reduction(cp: &Couplers, p: &Params, long: usize) -> usize {
    let narrowest = EXP_AS_GAUSSIANS[0].1 * cp.tail_ratio * sigma_px(p, long);
    ((narrowest / MIN_SIGMA).floor() as usize).max(1)
}

/// The row of block row `by` (blocks of `f` rows) the tail is taken from: the block's middle
/// row. The tail is smooth over many blocks, so one row stands for each block, and a frame
/// rendered in bands computes 1 row in `f` for it instead of all.
pub fn tail_row(by: usize, f: usize, h: usize) -> usize {
    (by * f + f / 2).min(h - 1)
}

/// [`inhibitor_rows`] of the scene-linear row from [`tail_row`], averaged over runs of `f`
/// pixels: one row of the reduced inhibition.
pub fn reduce_inhibitor(cp: &Couplers, row: &[f32], f: usize) -> Vec<f32> {
    let c = inhibitor_rows(cp, row);
    let r = reduce_row(&c, f);
    buf::give(c);
    r
}

fn reduce_row(c: &[f32], f: usize) -> Vec<f32> {
    if f == 1 {
        return buf::copy(c);
    }
    reduce_ch(c, c.len() / 3, 1, 3, f).0
}

/// The reduced inhibition of a `w` x `h` frame from its inhibition `c`.
fn reduce_frame(c: &[f32], w: usize, h: usize, f: usize) -> Vec<f32> {
    let row = 3 * w;
    let mut out = Vec::with_capacity(w.div_ceil(f) * h.div_ceil(f) * 3);
    for by in 0..h.div_ceil(f) {
        let y = tail_row(by, f, h);
        let r = reduce_row(&c[y * row..(y + 1) * row], f);
        out.extend_from_slice(&r);
        buf::give(r);
    }
    out
}

/// The tail of the spread, times its weight, kept at the reduced size it is blurred at and
/// brought to full size a band of rows at a time.
pub struct Tail {
    small: Vec<f32>,
    up: Option<Resizer>,
    w: usize,
    f: usize,
}

impl Tail {
    /// The tail of a `w` x `h` frame from [`reduce_inhibitor`] of each of its [`tail_row`]s.
    pub fn new(cp: &Couplers, reduced: Vec<f32>, w: usize, h: usize, p: &Params) -> Self {
        let long = w.max(h);
        let f = tail_reduction(cp, p, long);
        let (sw, sh) = (w.div_ceil(f), h.div_ceil(f));
        let lam = cp.tail_ratio * sigma_px(p, long);
        let mut small = buf::zeros(reduced.len());
        for (a, s) in EXP_AS_GAUSSIANS {
            let b = gaussian_blur(&reduced, sw, 3, s * lam / f as f64);
            let k = cp.tail_w * a;
            for_chunks(&mut small, 3 * 4096, |start, part| {
                for (o, v) in part.iter_mut().zip(&b[start..]) {
                    *o += k * v;
                }
            });
            buf::give(b);
        }
        buf::give(reduced);
        let bbox = Some((0.0, 0.0, w as f64 / f as f64, h as f64 / f as f64));
        let up = (f > 1).then(|| Resizer::new(Filter::Bilinear, sw, sh, 3, w, h, bbox));
        Self { small, up, w, f }
    }

    pub fn rows(&self, y0: usize, y1: usize) -> Vec<f32> {
        match &self.up {
            Some(r) => r.rows(&self.small, y0, y1),
            None => buf::copy(&self.small[y0 * self.w * 3..y1 * self.w * 3]),
        }
    }

    /// The tail over `part` of the same frame at another size.
    pub fn part(&self, part: &Part) -> Vec<f32> {
        let (w, h) = part.frame;
        // the frame's extent in blocks, the last ones cut short
        let (sw, sh, bbox) = match &self.up {
            Some(r) => {
                let f = self.f as f64;
                (
                    r.w,
                    r.h,
                    Some((0.0, 0.0, r.out_w as f64 / f, r.out_h as f64 / f)),
                )
            }
            None => (self.w, self.small.len() / (3 * self.w), None),
        };
        Resizer::new(Filter::Bilinear, sw, sh, 3, w, h, bbox)
            .part(part.x.clone(), part.y.clone())
            .rows(&self.small, 0, part.y.len())
    }
}

impl Drop for Tail {
    fn drop(&mut self) {
        buf::give(std::mem::take(&mut self.small));
    }
}

/// The step over scene-linear `rows` of a frame of long side `long`, `w` pixels wide; returns
/// rows `core` of them (indices into `rows`) with the step applied. `rows` must reach
/// [`margin`] rows past `core` on each side, or the frame's edge. `tail` holds the core rows of
/// the frame's [`Tail`].
pub fn apply_rows(
    cp: &Couplers,
    rows: &[f32],
    w: usize,
    long: usize,
    core: Range<usize>,
    tail: &[f32],
    p: &Params,
) -> Vec<f32> {
    let c = inhibitor_rows(cp, rows);
    let out = apply_with(cp, rows, &c, w, long, core, tail, p);
    buf::give(c);
    out
}

/// [`apply_rows`] with the rows' inhibition `c` from [`inhibitor_rows`].
#[allow(clippy::too_many_arguments)]
fn apply_with(
    cp: &Couplers,
    rows: &[f32],
    c: &[f32],
    w: usize,
    long: usize,
    core: Range<usize>,
    tail: &[f32],
    p: &Params,
) -> Vec<f32> {
    let row = 3 * w;
    let blurred = blur_with(c, w, 3, &sampled_gaussian_weights(sigma_px(p, long)));
    let near = 1.0 - cp.tail_w;
    let start = core.start * row;
    let src = &rows[start..core.end * row];
    let b = &blurred[start..core.end * row];
    let own = &c[start..core.end * row];
    let out = map_px::<3, 3, _>(src, |i, px| {
        let at = |v: &[f32]| [v[3 * i], v[3 * i + 1], v[3 * i + 2]];
        let spread = [0, 1, 2].map(|k| near * b[3 * i + k] + tail[3 * i + k]);
        cp.shift(px, at(own), spread, p.couplers_amount)
    });
    buf::give(blurred);
    out
}

/// The step over a whole frame.
pub fn apply(ws: &Image, p: &Params, cp: &Couplers) -> Image {
    apply_keeping(ws, p, cp).0
}

/// [`apply`], and the frame's tail.
pub fn apply_keeping(ws: &Image, p: &Params, cp: &Couplers) -> (Image, Tail) {
    let (w, h) = (ws.width, ws.height);
    let (out, tail) = frame_with_tail(cp, &ws.data, w, h, p);
    (Image::from_vec(w, h, out), tail)
}

/// [`apply`] over the pixels `ws` of `part`, with the [`Tail`] of the frame. Pixels within
/// [`margin`] of the part's edges are only right where that is the frame's edge too.
pub fn apply_part(ws: &Image, part: &Part, p: &Params, cp: &Couplers, tail: &Tail) -> Image {
    let t = tail.part(part);
    let (w, h) = (ws.width, ws.height);
    let out = apply_rows(cp, &ws.data, w, part.long(), 0..h, &t, p);
    buf::give(t);
    Image::from_vec(w, h, out)
}

/// [`apply`] of the `w` x `h` frame in `rows`, with the inhibition computed once for the tail
/// and the near spread.
pub fn apply_frame(cp: &Couplers, rows: &[f32], w: usize, h: usize, p: &Params) -> Vec<f32> {
    frame_with_tail(cp, rows, w, h, p).0
}

fn frame_with_tail(
    cp: &Couplers,
    rows: &[f32],
    w: usize,
    h: usize,
    p: &Params,
) -> (Vec<f32>, Tail) {
    let long = w.max(h);
    let f = tail_reduction(cp, p, long);
    let c = inhibitor_rows(cp, rows);
    let tail = Tail::new(cp, reduce_frame(&c, w, h, f), w, h, p);
    let t = tail.rows(0, h);
    let out = apply_with(cp, rows, &c, w, long, 0..h, &t, p);
    buf::give(c);
    buf::give(t);
    (out, tail)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A negative with straight-line layers (gamma 0.6 over 4 decades) and mild inhibition, as
    /// the reference engine's tests.
    pub(crate) fn film_bytes() -> Vec<u8> {
        let n = 101;
        let mut out = Vec::new();
        out.extend_from_slice(b"DIRC");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        let mut f = |v: f32| out.extend_from_slice(&v.to_le_bytes());
        f(-4.0);
        f(1.0);
        for r in 0..3 {
            for c in 0..3 {
                f(if r == c { 0.5 } else { 0.0 });
            }
        }
        for r in 0..3 {
            for c in 0..3 {
                f(0.1 + if r == c { [0.25, 0.25, 0.2][r] } else { 0.0 });
            }
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        let mut f = |v: f32| out.extend_from_slice(&v.to_le_bytes());
        f(20.0);
        f(200.0);
        f(0.06);
        for i in 0..n {
            let l = -4.0 + 5.0 * i as f32 / (n - 1) as f32;
            let d = (0.6 * (l + 3.0)).clamp(0.0, 2.4);
            f(d);
            f(d);
            f(d);
        }
        out
    }

    fn film() -> Couplers {
        Couplers::from_bytes(&film_bytes()).unwrap()
    }

    fn on() -> Params {
        Params {
            couplers_amount: 1.0,
            couplers_radius: 0.002,
            ..Params::default()
        }
    }

    #[test]
    fn flat_area_keeps_its_value() {
        let ws = Image::from_vec(120, 90, [0.3f32, 0.2, 0.1].repeat(120 * 90));
        let out = apply(&ws, &on(), &film());
        for (a, b) in out.data.iter().zip(&ws.data) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1e-3), "{a} {b}");
        }
    }

    #[test]
    fn edge_gets_more_contrast_on_both_sides() {
        let (w, h) = (1000, 40);
        let mut data = vec![0.05f32; w * h * 3];
        for y in 0..h {
            for x in 500..w {
                data[(y * w + x) * 3..(y * w + x) * 3 + 3].fill(1.0);
            }
        }
        let ws = Image::from_vec(w, h, data);
        let out = apply(&ws, &on(), &film());
        let g = |img: &Image, x: usize| img.data[(20 * w + x) * 3 + 1];
        assert!(g(&out, 501) > g(&ws, 501) * 1.02);
        assert!(g(&out, 498) < g(&ws, 498) * 0.98);
        assert!((g(&out, 20) - g(&ws, 20)).abs() < 1e-4 * g(&ws, 20));
    }

    #[test]
    fn bands_with_margins_match_the_whole_frame() {
        let (w, h) = (300, 230);
        let data: Vec<f32> = (0..w * h * 3)
            .map(|i| 0.02 + ((i * 7919) % 211) as f32 / 60.0)
            .collect();
        let ws = Image::from_vec(w, h, data);
        let (p, cp) = (on(), film());
        let whole = apply(&ws, &p, &cp);
        let long = w.max(h);
        let f = tail_reduction(&cp, &p, long);
        let mut reduced = Vec::new();
        for by in 0..h.div_ceil(f) {
            let y = tail_row(by, f, h);
            reduced.extend(reduce_inhibitor(
                &cp,
                &ws.data[y * w * 3..(y + 1) * w * 3],
                f,
            ));
        }
        let tail = Tail::new(&cp, reduced, w, h, &p);
        let m = margin(&p, long);
        for y0 in (0..h).step_by(37) {
            let y1 = (y0 + 37).min(h);
            let (lo, hi) = (y0.saturating_sub(m), (y1 + m).min(h));
            let t = tail.rows(y0, y1);
            let got = apply_rows(
                &cp,
                &ws.data[lo * w * 3..hi * w * 3],
                w,
                long,
                y0 - lo..y1 - lo,
                &t,
                &p,
            );
            for (a, b) in got.iter().zip(&whole.data[y0 * w * 3..y1 * w * 3]) {
                assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} {b}");
            }
        }
    }

    #[test]
    fn rejects_a_truncated_block() {
        let b = film_bytes();
        assert!(Couplers::from_bytes(&b[..b.len() - 4]).is_err());
    }
}
