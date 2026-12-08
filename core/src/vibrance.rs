//! Vibrance on scene-linear ACEScg before the film table (see the reference engine's
//! `display.film_vibrance`): faint colours gain purity, saturated ones almost none. Purity is
//! measured from the colour of the light over the whole scene, so a surface the colour of the
//! overall light stays as it is and only colours that differ from it are pushed. The RMS of the
//! channels (the brightness) is kept.

use crate::image::Image;
use crate::parallel::map_px;
use crate::params::Params;

pub fn active(p: &Params) -> bool {
    p.chroma_vibrance > 0.0
}

/// 0..1 saturation weight of a colour ratio (an RGB opponent chroma over the mean).
#[inline]
fn saturation(r: [f32; 3]) -> f32 {
    let a = r[0] - 0.5 * (r[1] + r[2]);
    let c = (3f64.sqrt() / 2.0) as f32 * (r[1] - r[2]);
    let mean = (r[0] + r[1] + r[2]) / 3.0;
    (a.hypot(c) / mean.max(1e-6)).clamp(0.0, 1.0)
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

/// Median colour ratio over about 250 000 pixels, scaled to unit RMS.
fn scene_cast(img: &Image) -> [f32; 3] {
    let (w, h) = (img.width, img.height);
    let step = (((w * h) as f64 / 250_000.0).sqrt() as usize).max(1);
    let mut ch: [Vec<f32>; 3] = Default::default();
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let px: [f32; 3] = img.data[(y * w + x) * 3..][..3].try_into().unwrap();
            let n = rms(px);
            for c in 0..3 {
                ch[c].push(px[c] / n);
            }
        }
    }
    let cast = ch.map(|mut v| median(&mut v).max(1e-3));
    let norm = ((cast[0] * cast[0] + cast[1] * cast[1] + cast[2] * cast[2]) / 3.0).sqrt();
    cast.map(|v| v / norm)
}

pub fn apply(ws: &Image, p: &Params) -> Image {
    let amount = p.chroma_vibrance;
    let cast = if p.chroma_vibrance_cast > 0.0 {
        scene_cast(ws).map(|v| v.powf(p.chroma_vibrance_cast))
    } else {
        [1.0; 3]
    };
    let data = map_px::<3, 3, _>(&ws.data, |_, px| {
        let n = rms(px);
        let rel = [0, 1, 2].map(|c| px[c] / n / cast[c]);
        let s = 1.0 - saturation(rel);
        let gain = 1.0 + amount * s * s;
        [0, 1, 2].map(|c| (1.0 + (rel[c] - 1.0) * gain) * cast[c] * n)
    });
    Image::from_vec(ws.width, ws.height, data)
}
