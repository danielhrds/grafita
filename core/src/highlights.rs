//! Local compression of bright regions on exposed scene-linear light (see the reference engine's
//! `render/highlights.py`): the log2 luminance is split by a self-guided filter into a base and
//! detail, only the base is compressed above a threshold, and clipped near-white pixels in
//! compressed regions are moved towards neutral.

use crate::color::{ACESCG_Y, SCENE_GREY, dot, smoothstep};
use crate::image::Image;
use crate::parallel::for_chunks;
use crate::params::Params;
use crate::resample::{box_2d, resize};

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
    let (a, b) = (
        resize(&a, sw, sh, w, h, None),
        resize(&b, sw, sh, w, h, None),
    );
    log_y
        .iter()
        .zip(a.iter().zip(&b))
        .map(|(l, (a, b))| a * l + b)
        .collect()
}

/// Change of the base (EV, <= 0) for a base in EV above mid grey.
#[inline(always)]
pub fn compression_ev(base: f32, p: &Params) -> f32 {
    let hr = p.highlight_headroom_ev;
    let e = (base - p.highlight_compress_ev).max(0.0);
    p.highlight_compress * (hr * (e / hr).tanh() - e)
}

#[inline(always)]
fn middle(v: [f32; 3]) -> f32 {
    v[0].min(v[1]).max(v[0].max(v[1]).min(v[2]))
}

pub fn compress(ws: &Image, p: &Params) -> Image {
    if p.highlight_compress <= 0.0 {
        return ws.clone();
    }
    let px = ws.data.as_chunks::<3>().0;
    let y: Vec<f32> = px.iter().map(|&v| dot(v, ACESCG_Y)).collect();
    let log_y: Vec<f32> = y
        .iter()
        .map(|&v| (v.max(FLOOR) / SCENE_GREY).log2())
        .collect();
    if log_y.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)) <= p.highlight_compress_ev {
        return ws.clone();
    }
    let edge = p.highlight_compress_edge;
    let base = guided_base(
        &log_y,
        ws.width,
        ws.height,
        p.highlight_compress_radius,
        edge * edge,
    );
    let mut top = [f32::NEG_INFINITY; 3];
    for v in px {
        for c in 0..3 {
            top[c] = top[c].max(v[c]);
        }
    }
    let inv = top.map(|t| 1.0 / t.max(FLOOR));
    let mut out = ws.clone();
    for_chunks(&mut out.data, ws.width * 3, |start, line| {
        let first = start / 3;
        for (j, o) in line.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let i = first + j;
            let mut delta = compression_ev(base[i], p);
            let squeezed = (delta * -0.5).clamp(0.0, 1.0);
            let near = middle([o[0] * inv[0], o[1] * inv[1], o[2] * inv[2]]);
            let cw = smoothstep(0.75, 0.95, near) * squeezed;
            if p.highlight_detail > 0.0 {
                delta += p.highlight_detail * squeezed * (log_y[i] - base[i]);
            }
            let gain = delta.exp2();
            *o = o.map(|v| (v + cw * (y[i] - v)) * gain);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
