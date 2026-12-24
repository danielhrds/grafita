//! Local compression of bright regions on exposed scene-linear light (see the reference engine's
//! `render/highlights.py`): the log2 luminance is split by a self-guided filter into a base and
//! detail, only the base is compressed above a threshold, and clipped near-white pixels in
//! compressed regions are moved towards neutral.

use crate::buf;
use crate::color::{ACESCG_Y, SCENE_GREY, dot, smoothstep};
use crate::image::{Image, Part};
use std::sync::Mutex;

use crate::parallel::{map_px, run, threads, update_px};
use crate::params::Params;
use crate::resample::{Filter, Resizer, box_2d, resize, resize_ch};

const WORK_SIDE: f64 = 512.0;
const FLOOR: f32 = 1e-6;

/// Size of the reduced copy the guided filter runs on, for a `w` x `h` frame.
fn work_size(w: usize, h: usize) -> (usize, usize) {
    let f = ((w.max(h) as f64 / WORK_SIDE).round_ties_even() as usize).max(1);
    ((w / f).max(1), (h / f).max(1))
}

/// Linear coefficients (a, b interleaved) of the self-guided filter on the reduced `small`.
fn guided_coeffs(small: &[f32], sw: usize, sh: usize, radius: f32, eps: f32) -> Vec<f32> {
    let r = ((radius as f64 * sw.max(sh) as f64).round_ties_even() as usize).max(1);
    let mean = box_2d(small, sw, r);
    let sq: Vec<f32> = small.iter().map(|v| v * v).collect();
    let mean_sq = box_2d(&sq, sw, r);
    let (mut a, mut b) = (vec![0.0f32; small.len()], vec![0.0f32; small.len()]);
    for i in 0..small.len() {
        let var = (mean_sq[i] - mean[i] * mean[i]).max(0.0);
        a[i] = var / (var + eps);
        b[i] = mean[i] - a[i] * mean[i];
    }
    let (a, b) = (box_2d(&a, sw, r), box_2d(&b, sw, r));
    a.iter().zip(&b).flat_map(|(a, b)| [*a, *b]).collect()
}

/// The guided filter's half that sees the whole frame: its coefficients at the reduced size.
pub struct Guide {
    ab: Vec<f32>,
    size: (usize, usize),
}

impl Guide {
    fn of(log_y: &[f32], w: usize, h: usize, p: &Params) -> Self {
        let (sw, sh) = work_size(w, h);
        let small = resize(log_y, w, h, sw, sh, None);
        let edge = p.highlight_compress_edge;
        let ab = guided_coeffs(&small, sw, sh, p.highlight_compress_radius, edge * edge);
        let size = (sw, sh);
        Self { ab, size }
    }

    pub fn new(ws: &Image, p: &Params) -> Self {
        let (y, log_y) = luminance(&ws.data);
        let g = Self::of(&log_y, ws.width, ws.height, p);
        buf::give(log_y);
        buf::give(y);
        g
    }

    /// The [`base`] of the pixels `ws` of `part`, whose frame is the guide's `ev` stops brighter.
    pub fn base(&self, ws: &Image, part: &Part, ev: f32) -> Vec<f32> {
        let ((sw, sh), (w, h)) = (self.size, part.frame);
        let ab = Resizer::new(Filter::Bilinear, sw, sh, 2, w, h, None)
            .part(part.x.clone(), part.y.clone())
            .rows(&self.ab, 0, part.y.len());
        let (y, log_y) = luminance(&ws.data);
        let out = map_px::<2, 1, _>(&ab, |i, [a, b]| [a * (log_y[i] - ev) + b + ev]);
        for v in [ab, y, log_y] {
            buf::give(v);
        }
        out
    }
}

/// The base from coefficients brought to full size for the same pixels as `log_y`.
fn apply_coeffs(ab: &[f32], log_y: &[f32]) -> Vec<f32> {
    map_px::<2, 1, _>(ab, |i, [a, b]| [a * log_y[i] + b])
}

/// Large-scale part of `log_y`: self-guided filter computed on a reduced copy, its linear
/// coefficients scaled back up and applied at full resolution.
pub fn guided_base(log_y: &[f32], w: usize, h: usize, radius: f32, eps: f32) -> Vec<f32> {
    let (sw, sh) = work_size(w, h);
    let small = resize(log_y, w, h, sw, sh, None);
    let ab = guided_coeffs(&small, sw, sh, radius, eps);
    let ab = resize_ch(Filter::Bilinear, &ab, sw, sh, 2, w, h, None);
    let out = apply_coeffs(&ab, log_y);
    buf::give(ab);
    out
}

/// Change of the base (EV, <= 0) for a base in EV above mid grey.
#[inline(always)]
pub fn compression_ev(base: f32, p: &Params) -> f32 {
    let hr = p.highlight_headroom_ev;
    let e = (base - p.highlight_compress_ev).max(0.0);
    p.highlight_compress * (hr * (e / hr).tanh() - e)
}

/// Largest value of each channel over the frame.
fn channel_max(rgb: &[f32]) -> [f32; 3] {
    let n = threads();
    let per = (rgb.len() / 3).div_ceil(n).max(1) * 3;
    let parts: Vec<Mutex<[f32; 3]>> = (0..rgb.len().div_ceil(per))
        .map(|_| Mutex::new([f32::NEG_INFINITY; 3]))
        .collect();
    run(parts.len(), &|k| {
        let mut m = [f32::NEG_INFINITY; 3];
        for v in rgb[k * per..((k + 1) * per).min(rgb.len())]
            .as_chunks::<3>()
            .0
        {
            for c in 0..3 {
                m[c] = m[c].max(v[c]);
            }
        }
        *parts[k].lock().unwrap() = m;
    });
    parts
        .iter()
        .map(|m| *m.lock().unwrap())
        .fold([f32::NEG_INFINITY; 3], |a, b| {
            [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
        })
}

#[inline(always)]
fn middle(v: [f32; 3]) -> f32 {
    v[0].min(v[1]).max(v[0].max(v[1]).min(v[2]))
}

fn luminance(rgb: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let y = map_px::<3, 1, _>(rgb, |_, v| [dot(v, ACESCG_Y)]);
    let log_y = map_px::<1, 1, _>(&y, |_, [v]| [(v.max(FLOOR) / SCENE_GREY).log2()]);
    (y, log_y)
}

fn base_of(log_y: &[f32], w: usize, h: usize, p: &Params) -> Vec<f32> {
    let edge = p.highlight_compress_edge;
    guided_base(log_y, w, h, p.highlight_compress_radius, edge * edge)
}

/// The brightest log luminance and channel values of a frame.
#[derive(Clone, Copy, Debug)]
pub struct Peak {
    log: f32,
    top: [f32; 3],
}

impl Peak {
    fn of(rgb: &[f32], log_y: &[f32]) -> Self {
        Self {
            log: log_y.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)),
            top: channel_max(rgb),
        }
    }
}

/// The smooth base (log2 luminance over mid grey) that `compress` works on. It reads only the
/// frame, `highlight_compress_radius` and `highlight_compress_edge`. Scaling the frame by g
/// shifts it by log2(g): the guided filter keeps a constant offset (the mean moves with it,
/// the variance does not), so the base can be kept while exposure changes.
pub fn base(ws: &Image, p: &Params) -> Vec<f32> {
    let (y, log_y) = luminance(&ws.data);
    let b = base_of(&log_y, ws.width, ws.height, p);
    buf::give(log_y);
    buf::give(y);
    b
}

pub fn compress(ws: &Image, p: &Params) -> Image {
    let mut out = ws.clone();
    compress_in_place(&mut out, p);
    out
}

/// [`compress`] from the frame's base made at an exposure `shift` stops lower, and its [`Peak`].
/// For a part of a frame, `peak` is that of the whole.
pub fn compress_from(
    ws: &Image,
    p: &Params,
    base: &[f32],
    shift: f32,
    peak: Option<Peak>,
) -> (Image, Peak) {
    let mut out = ws.clone();
    let (y, log_y) = luminance(&ws.data);
    let peak = peak.unwrap_or_else(|| Peak::of(&ws.data, &log_y));
    if peak.log > p.highlight_compress_ev {
        squeeze(&mut out.data, &y, &log_y, base, shift, peak.top, p);
    }
    buf::give(log_y);
    buf::give(y);
    (out, peak)
}

/// [`compress`] written over `ws`.
pub fn compress_in_place(ws: &mut Image, p: &Params) {
    if p.highlight_compress <= 0.0 {
        return;
    }
    let (y, log_y) = luminance(&ws.data);
    let peak = Peak::of(&ws.data, &log_y);
    if peak.log > p.highlight_compress_ev {
        let base = base_of(&log_y, ws.width, ws.height, p);
        squeeze(&mut ws.data, &y, &log_y, &base, 0.0, peak.top, p);
        buf::give(base);
    }
    buf::give(log_y);
    buf::give(y);
}

/// The compression itself, on any run of pixels with their luminance, its log and the base.
fn squeeze(
    px: &mut [f32],
    y: &[f32],
    log_y: &[f32],
    base: &[f32],
    shift: f32,
    top: [f32; 3],
    p: &Params,
) {
    let inv = top.map(|t| 1.0 / t.max(FLOOR));
    update_px::<3, _>(px, |i, o| {
        let base_i = base[i] + shift;
        let mut delta = compression_ev(base_i, p);
        let squeezed = (delta * -0.5).clamp(0.0, 1.0);
        let near = middle([o[0] * inv[0], o[1] * inv[1], o[2] * inv[2]]);
        let cw = smoothstep(0.75, 0.95, near) * squeezed;
        if p.highlight_detail > 0.0 {
            delta += p.highlight_detail * squeezed * (log_y[i] - base_i);
        }
        let gain = delta.exp2();
        *o = o.map(|v| (v + cw * (y[i] - v)) * gain);
    });
}

/// What [`compress`] needs from the whole frame (its brightest log luminance and channel
/// values, and the reduced log luminance the base is filtered on), gathered from bands of
/// rows given top to bottom.
pub struct Gather {
    down: Resizer,
    tmp: Vec<f32>,
    max_log: f32,
    top: [f32; 3],
}

impl Gather {
    pub fn new(w: usize, h: usize) -> Self {
        let (sw, sh) = work_size(w, h);
        Self {
            down: Resizer::new(Filter::Bilinear, w, h, 1, sw, sh, None),
            tmp: Vec::with_capacity(sw * h),
            max_log: f32::NEG_INFINITY,
            top: [f32::NEG_INFINITY; 3],
        }
    }

    pub fn add(&mut self, rows: &[f32]) {
        let (y, log_y) = luminance(rows);
        self.max_log = log_y.iter().fold(self.max_log, |m, &v| m.max(v));
        let t = channel_max(rows);
        self.top = [0, 1, 2].map(|c| self.top[c].max(t[c]));
        let part = self.down.horizontal(&log_y);
        self.tmp.extend_from_slice(&part);
        buf::give(part);
        buf::give(log_y);
        buf::give(y);
    }

    pub fn finish(self, p: &Params) -> Banded {
        let (sw, sh) = (self.down.out_w, self.down.out_h);
        let skip = self.max_log <= p.highlight_compress_ev;
        let small = self.down.vertical(&self.tmp, 0, 0, sh);
        let edge = p.highlight_compress_edge;
        let ab = guided_coeffs(&small, sw, sh, p.highlight_compress_radius, edge * edge);
        Banded {
            skip,
            top: self.top,
            ab,
            up: Resizer::new(Filter::Bilinear, sw, sh, 2, self.down.w, self.down.h, None),
        }
    }
}

/// [`compress`] of a frame a band of rows at a time, from what [`Gather`] collected.
pub struct Banded {
    skip: bool,
    top: [f32; 3],
    ab: Vec<f32>,
    up: Resizer,
}

impl Banded {
    /// Compresses `rows`, whole rows of the frame from row `y0` on.
    pub fn compress(&self, rows: &mut [f32], y0: usize, p: &Params) {
        if self.skip {
            return;
        }
        let y1 = y0 + rows.len() / (3 * self.up.out_w);
        let (y, log_y) = luminance(rows);
        let ab = self.up.rows(&self.ab, y0, y1);
        let base = apply_coeffs(&ab, &log_y);
        squeeze(rows, &y, &log_y, &base, 0.0, self.top, p);
        for v in [ab, base, log_y, y] {
            buf::give(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_base_follows_exposure() {
        let p = Params {
            highlight_compress: 1.0,
            highlight_headroom_ev: 0.5,
            highlight_detail: 2.0,
            ..Params::default()
        };
        let data: Vec<f32> = (0..64 * 48 * 3)
            .map(|i| 0.05 + ((i * 7919) % 1000) as f32 / 40.0)
            .collect();
        let img = Image::from_vec(64, 48, data);
        let kept = base(&img, &p);
        let mut brighter = img.clone();
        brighter.data.iter_mut().for_each(|v| *v *= 1.7);
        let direct = compress(&brighter, &p);
        let reused = compress_from(&brighter, &p, &kept, 1.7f32.log2(), None).0;
        for (a, b) in direct.data.iter().zip(&reused.data) {
            assert!((a - b).abs() <= 1e-4 * a.abs().max(1.0), "{a} {b}");
        }
    }

    #[test]
    fn dark_frame_is_untouched_and_bright_region_comes_down() {
        let p = Params {
            highlight_compress: 1.0,
            highlight_headroom_ev: 0.5,
            ..Params::default()
        };
        let dark = Image::from_vec(32, 32, [0.1f32, 0.1, 0.1].repeat(1024));
        assert_eq!(compress(&dark, &p), dark);
        let mut img = dark.clone();
        for y in 8..24 {
            for x in 8..24 {
                let o = (y * 32 + x) * 3;
                img.data[o..o + 3].copy_from_slice(&[20.0, 20.0, 20.0]);
            }
        }
        let out = compress(&img, &p);
        let o = (16 * 32 + 16) * 3;
        assert!(out.data[o] < 10.0, "{}", out.data[o]);
        assert!((out.data[0] - 0.1).abs() < 1e-3);
    }

    #[test]
    fn middle_is_the_second_largest() {
        assert_eq!(middle([3.0, 1.0, 2.0]), 2.0);
        assert_eq!(middle([1.0, 2.0, 3.0]), 2.0);
        assert_eq!(middle([2.0, 3.0, 1.0]), 2.0);
    }
}
