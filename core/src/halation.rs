//! Halation on exposed scene-linear light (see the reference engine's `render/halation.py`):
//! each channel gets a blurred copy of itself added, red `halation_amount`, green
//! `halation_tint` times that, blue none, divided by one plus the strength. The blur is three
//! Gaussians of widths radius * sqrt(k), weights halving; wide ones run on a reduced copy.

use crate::buf;
use crate::image::Image;
use crate::parallel::{for_chunks, map_px, update_px};
use crate::params::Params;
use crate::resample::{Filter, gaussian_blur, reduce_ch, resize_ch};

const BOUNCES: usize = 3;
const DECAY: f64 = 0.5;
const MIN_SIGMA: f64 = 2.0;

pub fn kernel(radius_px: f64) -> Vec<(f32, f64)> {
    let w: Vec<f64> = (0..BOUNCES).map(|k| DECAY.powi(k as i32)).collect();
    let total: f64 = w.iter().sum();
    (0..BOUNCES)
        .map(|k| ((w[k] / total) as f32, radius_px * ((k + 1) as f64).sqrt()))
        .collect()
}

fn spread(rgb: &[f32], w: usize, h: usize, radius_px: f64) -> Vec<f32> {
    let f = ((radius_px / MIN_SIGMA).floor() as usize).max(1);
    let (reduced, sw, sh) = if f == 1 {
        (None, w, h)
    } else {
        let (r, sw, sh) = reduce_ch(rgb, w, h, 3, f);
        (Some(r), sw, sh)
    };
    let src = reduced.as_deref().unwrap_or(rgb);
    let mut field = buf::zeros(src.len());
    for (k, s) in kernel(radius_px) {
        let b = gaussian_blur(src, sw, 3, s / f as f64);
        for_chunks(&mut field, 3 * 4096, |start, part| {
            for (o, v) in part.iter_mut().zip(&b[start..]) {
                *o += k * v;
            }
        });
        buf::give(b);
    }
    if f == 1 {
        return field;
    }
    if let Some(r) = reduced {
        buf::give(r);
    }
    let bbox = Some((0.0, 0.0, w as f64 / f as f64, h as f64 / f as f64));
    let out = resize_ch(Filter::Bilinear, &field, sw, sh, 3, w, h, bbox);
    buf::give(field);
    out
}

/// The blurred light the halo is made of, for `halation_radius` (a fraction of the long side).
pub fn field(ws: &Image, radius: f32) -> Vec<f32> {
    let radius_px = radius as f64 * ws.width.max(ws.height) as f64;
    let pos = map_px::<3, 3, _>(&ws.data, |_, v| v.map(|x| x.max(0.0)));
    let field = spread(&pos, ws.width, ws.height, radius_px);
    buf::give(pos);
    field
}

/// Adds a `field` from [`field`] to `ws` with the strengths in `p`.
pub fn combine(ws: &Image, field: &[f32], p: &Params) -> Image {
    combine_scaled(ws, field, p, 1.0)
}

/// [`combine`] for the frame scaled by `gain`. The field is linear in the frame (a blur of its
/// positive part), so a frame that only changed exposure reuses the field of the original.
pub fn combine_scaled(ws: &Image, field: &[f32], p: &Params, gain: f32) -> Image {
    let a = [p.halation_amount, p.halation_amount * p.halation_tint, 0.0];
    let mut out = ws.clone();
    update_px::<3, _>(&mut out.data, |i, px| {
        for c in 0..3 {
            let v = (px[c] + a[c] * field[i * 3 + c]) / (1.0 + a[c]);
            px[c] = if gain == 1.0 { v } else { gain * v };
        }
    });
    out
}

pub fn apply(ws: &Image, p: &Params) -> Image {
    if p.halation_amount <= 0.0 {
        return ws.clone();
    }
    let f = field(ws, p.halation_radius);
    let out = combine(ws, &f, p);
    buf::give(f);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_area_keeps_its_value_and_blue_is_untouched() {
        let mut img = Image::from_vec(64, 48, [0.3f32, 0.2, 0.1].repeat(64 * 48));
        let p = Params {
            halation_amount: 0.2,
            halation_radius: 0.05,
            ..Params::default()
        };
        let out = apply(&img, &p);
        assert!(
            out.data
                .iter()
                .zip(&img.data)
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
        img.data[(24 * 64 + 32) * 3] = 50.0;
        let out = apply(&img, &p);
        let near = out.data[(24 * 64 + 36) * 3];
        assert!(near > 0.31, "{near}");
        assert!(
            out.data
                .iter()
                .skip(2)
                .step_by(3)
                .all(|&b| (b - 0.1).abs() < 1e-6)
        );
    }
}
