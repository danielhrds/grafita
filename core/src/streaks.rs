//! Anamorphic streaks on exposed scene-linear light (see the reference engine's
//! `render/streaks.py`): the luminance above `streak_threshold_ev` (EV over mid grey) is
//! spread along each row by a two-sided exponential of length `streak_length` (a fraction of
//! the long side) with unit sum, and added back `streak_amount` times in a colour of Oklab hue
//! `streak_hue`, mixed from white by `streak_color`, at the same luminance. A cylindrical lens element smears bright points this
//! way; here it is drawn from the image, so only lights inside the frame streak.

use crate::color::{ACESCG_TO_LMS_SRGB, ACESCG_Y, M3, OKLAB_M2_INV, SCENE_GREY, mul};
use crate::image::{Image, Part};
use crate::parallel::{for_chunks, map_px, update_px};
use crate::params::Params;
use crate::resample::{Filter, Resizer};

/// Oklab chroma of the streak colour at full `streak_color`.
const CHROMA: f32 = 0.21;

pub fn active(p: &Params) -> bool {
    p.streak_amount > 0.0
}

fn inverse(m: &M3) -> M3 {
    let c = |r: usize, k: usize| {
        let (r1, r2, k1, k2) = ((r + 1) % 3, (r + 2) % 3, (k + 1) % 3, (k + 2) % 3);
        m[r1][k1] * m[r2][k2] - m[r1][k2] * m[r2][k1]
    };
    let det: f32 = (0..3).map(|k| m[0][k] * c(0, k)).sum();
    // the inverse is the transposed cofactor matrix over the determinant
    [0, 1, 2].map(|r| [0, 1, 2].map(|k| c(k, r) / det))
}

/// The colour added per unit of field, luminance 1: white mixed by `strength` towards the
/// colour of Oklab hue `hue` (degrees) and chroma [`CHROMA`], in ACEScg.
pub fn tint(hue: f32, strength: f32) -> [f32; 3] {
    let (s, c) = hue.to_radians().sin_cos();
    let q = mul(&OKLAB_M2_INV, [1.0, CHROMA * c, CHROMA * s]);
    let ws = mul(&inverse(&ACESCG_TO_LMS_SRGB), q.map(|v| v * v * v)).map(|v| v.max(0.0));
    let y: f32 = (0..3).map(|i| ws[i] * ACESCG_Y[i]).sum();
    [0, 1, 2].map(|i| 1.0 + strength * (ws[i] / y - 1.0))
}

/// Spreads each row of `src` (one channel) by a two-sided exponential a^|d| with unit sum.
fn spread_rows(src: &mut [f32], w: usize, a: f32) {
    let norm = (1.0 - a) / (1.0 + a);
    for_chunks(src, w, |_, row| {
        let mut fwd = vec![0f32; w];
        let mut acc = 0f32;
        for (i, v) in row.iter().enumerate() {
            acc = v + a * acc;
            fwd[i] = acc;
        }
        acc = 0.0;
        for i in (0..w).rev() {
            let x = row[i];
            acc = x + a * acc;
            row[i] = (fwd[i] + acc - x) * norm;
        }
    });
}

/// The streak light (one channel) of `ws` scaled by `gain`.
pub fn field(ws: &Image, p: &Params, gain: f32) -> Vec<f32> {
    field_rows(&ws.data, ws.width, ws.width.max(ws.height), p, gain)
}

/// [`field`] of whole rows of a `w` pixels wide frame whose long side is `long`. Streaks run
/// along rows only, so each row's field needs nothing but the row.
pub fn field_rows(rows: &[f32], w: usize, long: usize, p: &Params, gain: f32) -> Vec<f32> {
    let threshold = SCENE_GREY * 2f32.powf(p.streak_threshold_ev);
    let mut f = map_px::<3, 1, _>(rows, |_, v| {
        let y: f32 = (0..3).map(|i| v[i].max(0.0) * ACESCG_Y[i]).sum();
        [(gain * y - threshold).max(0.0)]
    });
    let length = (p.streak_length * long as f32).max(1.0);
    spread_rows(&mut f, w, (-1.0 / length).exp());
    f
}

/// The [`field`] of a frame `w` pixels wide brought to `part` of the same frame at another size.
pub fn part(field: &[f32], w: usize, part: &Part) -> Vec<f32> {
    let (fw, fh) = part.frame;
    Resizer::new(Filter::Bilinear, w, field.len() / w, 1, fw, fh, None)
        .part(part.x.clone(), part.y.clone())
        .rows(field, 0, part.y.len())
}

/// Adds a [`field`] to `img`.
pub fn add(img: &mut Image, field: &[f32], p: &Params) {
    add_rows(&mut img.data, field, p);
}

/// [`add`] on any run of pixels with the field of the same pixels.
pub fn add_rows(px: &mut [f32], field: &[f32], p: &Params) {
    let t = tint(p.streak_hue, p.streak_color).map(|v| v * p.streak_amount);
    update_px::<3, _>(px, |i, px| {
        for c in 0..3 {
            px[c] += t[c] * field[i];
        }
    });
}

pub fn apply(ws: &Image, p: &Params) -> Image {
    let mut out = ws.clone();
    if active(p) {
        let f = field(ws, p, 1.0);
        add(&mut out, &f, p);
        crate::buf::give(f);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tint_keeps_luminance() {
        for (h, s) in [(245.0, 0.0), (245.0, 0.8), (70.0, 1.0), (300.0, 1.0)] {
            let t = tint(h, s);
            let y: f32 = (0..3).map(|i| t[i] * ACESCG_Y[i]).sum();
            assert!((y - 1.0).abs() < 1e-5);
        }
        assert!(tint(245.0, 1.0)[2] > tint(245.0, 1.0)[0], "blue");
        assert!(tint(70.0, 1.0)[0] > tint(70.0, 1.0)[2], "amber");
        assert_eq!(tint(70.0, 0.0), [1.0; 3]);
    }

    #[test]
    fn a_point_streaks_along_its_row_only() {
        let (w, h) = (401, 5);
        let mut data = vec![0.01f32; w * h * 3];
        let c = (2 * w + 200) * 3;
        data[c..c + 3].copy_from_slice(&[20.0, 20.0, 20.0]);
        let img = Image::from_vec(w, h, data);
        let p = Params {
            streak_amount: 1.0,
            streak_length: 0.025,
            streak_threshold_ev: 2.0,
            streak_color: 0.0,
            ..Params::default()
        };
        let f = field(&img, &p, 1.0);
        let excess = 20.0 - SCENE_GREY * 4.0;
        let row: f32 = f[2 * w..3 * w].iter().sum();
        assert!((row - excess).abs() / excess < 1e-3, "energy kept: {row}");
        assert!(
            f[2 * w + 190] > 0.0 && (f[2 * w + 190] - f[2 * w + 210]).abs() < 1e-5,
            "symmetric"
        );
        assert!(
            f[..2 * w].iter().chain(&f[3 * w..]).all(|&v| v == 0.0),
            "other rows untouched"
        );
        assert_eq!(apply(&img, &Params::default()), img);
    }
}
