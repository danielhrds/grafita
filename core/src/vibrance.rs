//! Vibrance on scene-linear ACEScg before the film table (see the reference engine's
//! `display.film_vibrance`): faint colours gain purity, saturated ones almost none. Purity is
//! measured from the colour of the light over the whole scene, so a surface the colour of the
//! overall light stays as it is and only colours that differ from it are pushed. The RMS of the
//! channels (the brightness) is kept.

use std::sync::Mutex;

use crate::image::Image;
use crate::parallel::{run, update_rgb};
use crate::params::Params;
use crate::simd::F4;

pub fn active(p: &Params) -> bool {
    p.chroma_vibrance > 0.0
}

/// 0..1 saturation weight of a colour ratio (an RGB opponent chroma over the mean).
#[inline(always)]
fn saturation(r: [F4; 3]) -> F4 {
    let a = r[0] - 0.5 * (r[1] + r[2]);
    let c = (3f64.sqrt() / 2.0) as f32 * (r[1] - r[2]);
    let mean = (r[0] + r[1] + r[2]) * (1.0 / 3.0);
    ((a * a + c * c).sqrt() / mean.max(1e-6)).clamp(0.0, 1.0)
}

#[inline]
fn rms(px: [f32; 3]) -> f32 {
    let p = px.map(|v| v.max(0.0));
    ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) / 3.0)
        .sqrt()
        .max(1e-10)
}

/// Median of `v` (mean of the two middle values when even), as numpy's.
fn median(v: &mut [f32]) -> f32 {
    let n = v.len();
    let (_, &mut hi, _) = v.select_nth_unstable_by(n / 2, f32::total_cmp);
    if n % 2 == 1 {
        return hi;
    }
    let lo = v[..n / 2].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (lo + hi) / 2.0
}

/// Spacing in rows and columns of the pixels the scene's colour is measured on.
pub fn cast_step(w: usize, h: usize) -> usize {
    (((w * h) as f64 / 250_000.0).sqrt() as usize).max(1)
}

/// Adds the colour ratios of every `step`-th pixel of `row`, one row of the frame.
pub fn collect(row: &[f32], step: usize, samples: &mut [Vec<f32>; 3]) {
    for px in row.as_chunks::<3>().0.iter().step_by(step) {
        let n = rms(*px);
        for c in 0..3 {
            samples[c].push(px[c] / n);
        }
    }
}

/// The colour of the light over the scene from the samples of [`collect`] on every
/// [`cast_step`]-th row, raised to `chroma_vibrance_cast` ([1, 1, 1] when that is 0).
pub fn cast(samples: [Vec<f32>; 3], p: &Params) -> [f32; 3] {
    if p.chroma_vibrance_cast <= 0.0 {
        return [1.0; 3];
    }
    let medians = samples.map(|v| Mutex::new((v, 0.0)));
    run(3, &|c| {
        let (v, m) = &mut *medians[c].lock().unwrap();
        *m = median(v).max(1e-3);
    });
    let cast = medians.map(|m| m.into_inner().unwrap().1);
    let norm = ((cast[0] * cast[0] + cast[1] * cast[1] + cast[2] * cast[2]) / 3.0).sqrt();
    cast.map(|v| (v / norm).powf(p.chroma_vibrance_cast))
}

/// [`cast`] of a whole frame.
pub fn scene_cast(img: &Image, p: &Params) -> [f32; 3] {
    let mut samples: [Vec<f32>; 3] = Default::default();
    if p.chroma_vibrance_cast > 0.0 {
        let step = cast_step(img.width, img.height);
        let n = img.width.div_ceil(step) * img.height.div_ceil(step);
        samples.iter_mut().for_each(|v| v.reserve_exact(n));
        for row in img.data.chunks(img.width * 3).step_by(step) {
            collect(row, step, &mut samples);
        }
    }
    cast(samples, p)
}

pub fn apply(ws: &Image, p: &Params) -> Image {
    apply_with(ws, scene_cast(ws, p), p)
}

/// [`apply`] with the scene's colour from [`scene_cast`].
pub fn apply_with(ws: &Image, cast: [f32; 3], p: &Params) -> Image {
    let mut out = ws.clone();
    apply_in_place(&mut out.data, cast, p);
    out
}

/// Vibrance on any run of pixels, with the scene's colour from [`cast`].
pub fn apply_in_place(px: &mut [f32], cast: [f32; 3], p: &Params) {
    let amount = p.chroma_vibrance;
    update_rgb(px, |_, v| {
        let q = [v[0].max(0.0), v[1].max(0.0), v[2].max(0.0)];
        let mean = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) * (1.0 / 3.0);
        let n = mean.sqrt().max(1e-10);
        let rel = |c: usize| v[c] / (n * cast[c]);
        let rel = [rel(0), rel(1), rel(2)];
        let s = 1.0 - saturation(rel);
        let gain = 1.0 + amount * s * s;
        let out = |c: usize| (1.0 + (rel[c] - 1.0) * gain) * (n * cast[c]);
        [out(0), out(1), out(2)]
    });
}
