//! Halation on exposed scene-linear light (see the reference engine's `render/halation.py`):
//! each channel gets a blurred copy of itself added, red `halation_amount`, green
//! `halation_tint` times that, blue none, divided by one plus the strength. The blur is three
//! Gaussians of widths radius * sqrt(k), weights halving; wide ones run on a reduced copy.

use crate::image::Image;
use crate::params::Params;
use crate::resample::{gaussian_blur, interleave, planes, reduce, resize};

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
    let (src, sw) = if f == 1 {
        (rgb.to_vec(), w)
    } else {
        let p = planes(rgb);
        let r: Vec<_> = p.iter().map(|c| reduce(c, w, h, f)).collect();
        let sw = r[0].1;
        (
            interleave(&[r[0].0.clone(), r[1].0.clone(), r[2].0.clone()]),
            sw,
        )
    };
    let mut field = vec![0.0f32; src.len()];
    for (k, s) in kernel(radius_px) {
        let b = gaussian_blur(&src, sw, 3, s / f as f64);
        for (o, v) in field.iter_mut().zip(b) {
            *o += k * v;
        }
    }
    if f == 1 {
        return field;
    }
    let sh = src.len() / (3 * sw);
    let bbox = Some((0.0, 0.0, w as f64 / f as f64, h as f64 / f as f64));
    let p = planes(&field);
    let up = [
        resize(&p[0], sw, sh, w, h, bbox),
        resize(&p[1], sw, sh, w, h, bbox),
        resize(&p[2], sw, sh, w, h, bbox),
    ];
    interleave(&up)
}

pub fn apply(ws: &Image, p: &Params) -> Image {
    if p.halation_amount <= 0.0 {
        return ws.clone();
    }
    let radius_px = p.halation_radius as f64 * ws.width.max(ws.height) as f64;
    let a = [p.halation_amount, p.halation_amount * p.halation_tint, 0.0];
    let pos: Vec<f32> = ws.data.iter().map(|v| v.max(0.0)).collect();
    let field = spread(&pos, ws.width, ws.height, radius_px);
    let mut out = ws.clone();
    for (i, (o, f)) in out.data.iter_mut().zip(field).enumerate() {
        let k = a[i % 3];
        *o = (*o + k * f) / (1.0 + k);
    }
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
