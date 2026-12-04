//! Local compression of bright regions on exposed scene-linear light (see the reference engine's
//! `render/highlights.py`): the log2 luminance is split by a self-guided filter into a base and
//! detail, only the base is compressed above a threshold, and clipped near-white pixels in
//! compressed regions are moved towards neutral.

use crate::buf;
use crate::color::{ACESCG_Y, SCENE_GREY, dot, smoothstep};
use crate::image::Image;
use std::sync::Mutex;

use crate::parallel::{map_px, run, threads, update_px};
use crate::params::Params;
use crate::resample::{Filter, box_2d, resize, resize_ch};

const WORK_SIDE: f64 = 512.0;
const FLOOR: f32 = 1e-6;

/// Large-scale part of `log_y`: self-guided filter computed on a reduced copy, its linear
/// coefficients scaled back up and applied at full resolution.
pub fn guided_base(log_y: &[f32], w: usize, h: usize, radius: f32, eps: f32) -> Vec<f32> {
    let f = ((w.max(h) as f64 / WORK_SIDE).round_ties_even() as usize).max(1);
    let (sh, sw) = ((h / f).max(1), (w / f).max(1));
    let small = resize(log_y, w, h, sw, sh, None);
    let r = ((radius as f64 * sw.max(sh) as f64).round_ties_even() as usize).max(1);
    let mean = box_2d(&small, sw, r);
    let sq: Vec<f32> = small.iter().map(|v| v * v).collect();
    let mean_sq = box_2d(&sq, sw, r);
    let (mut a, mut b) = (vec![0.0f32; small.len()], vec![0.0f32; small.len()]);
    for i in 0..small.len() {
        let var = (mean_sq[i] - mean[i] * mean[i]).max(0.0);
        a[i] = var / (var + eps);
        b[i] = mean[i] - a[i] * mean[i];
    }
    let (a, b) = (box_2d(&a, sw, r), box_2d(&b, sw, r));
    let ab: Vec<f32> = a.iter().zip(&b).flat_map(|(a, b)| [*a, *b]).collect();
    let ab = resize_ch(Filter::Bilinear, &ab, sw, sh, 2, w, h, None);
    map_px::<2, 1, _>(&ab, |i, [a, b]| [a * log_y[i] + b])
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

fn luminance(ws: &Image) -> (Vec<f32>, Vec<f32>) {
    let y = map_px::<3, 1, _>(&ws.data, |_, v| [dot(v, ACESCG_Y)]);
    let log_y = map_px::<1, 1, _>(&y, |_, [v]| [(v.max(FLOOR) / SCENE_GREY).log2()]);
    (y, log_y)
}

fn base_of(log_y: &[f32], w: usize, h: usize, p: &Params) -> Vec<f32> {
    let edge = p.highlight_compress_edge;
    guided_base(log_y, w, h, p.highlight_compress_radius, edge * edge)
}

/// The smooth base (log2 luminance over mid grey) that `compress` works on. It reads only the
/// frame, `highlight_compress_radius` and `highlight_compress_edge`. Scaling the frame by g
/// shifts it by log2(g): the guided filter keeps a constant offset (the mean moves with it,
/// the variance does not), so the base can be kept while exposure changes.
pub fn base(ws: &Image, p: &Params) -> Vec<f32> {
    let (y, log_y) = luminance(ws);
    let b = base_of(&log_y, ws.width, ws.height, p);
    buf::give(log_y);
    buf::give(y);
    b
}

pub fn compress(ws: &Image, p: &Params) -> Image {
    compress_with(ws, p, None)
}

/// [`compress`] with a kept [`base`] of this frame at another exposure and the EV from that
/// exposure to this one.
pub fn compress_with(ws: &Image, p: &Params, kept: Option<(&[f32], f32)>) -> Image {
    if p.highlight_compress <= 0.0 {
        return ws.clone();
    }
    let (y, log_y) = luminance(ws);
    if log_y.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) <= p.highlight_compress_ev {
        buf::give(log_y);
        buf::give(y);
        return ws.clone();
    }
    let own = kept
        .is_none()
        .then(|| base_of(&log_y, ws.width, ws.height, p));
    let (base, shift) = kept.unwrap_or_else(|| (own.as_deref().unwrap(), 0.0));
    let top = channel_max(&ws.data);
    let inv = top.map(|t| 1.0 / t.max(FLOOR));
    let mut out = ws.clone();
    update_px::<3, _>(&mut out.data, |i, o| {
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
    if let Some(b) = own {
        buf::give(b);
    }
    buf::give(log_y);
    buf::give(y);
    out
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
        let reused = compress_with(&brighter, &p, Some((&kept, 1.7f32.log2())));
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
