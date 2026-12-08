//! Anamorphic streaks on exposed scene-linear light (see the reference engine's
//! `render/streaks.py`): the luminance above `streak_threshold_ev` (EV over mid grey) is
//! spread along each row by a two-sided exponential of length `streak_length` (a fraction of
//! the long side) with unit sum, and added back `streak_amount` times, tinted towards blue by
//! `streak_blue` at the same luminance. A cylindrical lens element smears bright points this
//! way; here it is drawn from the image, so only lights inside the frame streak.

use crate::color::{ACESCG_Y, SCENE_GREY};
use crate::image::Image;
use crate::parallel::{for_chunks, map_px, update_px};
use crate::params::Params;

/// The streak colour at full `streak_blue`, in ACEScg, before its luminance is set to 1.
const BLUE: [f32; 3] = [0.25, 0.45, 1.0];

pub fn active(p: &Params) -> bool {
    p.streak_amount > 0.0
}

/// The colour added per unit of field: white mixed towards [`BLUE`], luminance 1.
pub fn tint(blue: f32) -> [f32; 3] {
    let c = [0, 1, 2].map(|i| 1.0 + blue * (BLUE[i] - 1.0));
    let y: f32 = (0..3).map(|i| c[i] * ACESCG_Y[i]).sum();
    c.map(|v| v / y)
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
    let threshold = SCENE_GREY * 2f32.powf(p.streak_threshold_ev);
    let mut f = map_px::<3, 1, _>(&ws.data, |_, v| {
        let y: f32 = (0..3).map(|i| v[i].max(0.0) * ACESCG_Y[i]).sum();
        [(gain * y - threshold).max(0.0)]
    });
    let length = (p.streak_length * ws.width.max(ws.height) as f32).max(1.0);
    spread_rows(&mut f, ws.width, (-1.0 / length).exp());
    f
}

/// Adds a [`field`] to `img`.
pub fn add(img: &mut Image, field: &[f32], p: &Params) {
    let t = tint(p.streak_blue).map(|v| v * p.streak_amount);
    update_px::<3, _>(&mut img.data, |i, px| {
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
        for b in [0.0, 0.5, 1.0] {
            let t = tint(b);
            let y: f32 = (0..3).map(|i| t[i] * ACESCG_Y[i]).sum();
            assert!((y - 1.0).abs() < 1e-5);
        }
        assert!(tint(1.0)[2] > tint(1.0)[0]);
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
            streak_blue: 0.0,
            ..Params::default()
        };
        let f = field(&img, &p, 1.0);
        let excess = 20.0 - SCENE_GREY * 4.0;
        let row: f32 = f[2 * w..3 * w].iter().sum();
        assert!((row - excess).abs() / excess < 1e-3, "energy kept: {row}");
        assert!(f[2 * w + 190] > 0.0 && (f[2 * w + 190] - f[2 * w + 210]).abs() < 1e-5, "symmetric");
        assert!(f[..2 * w].iter().chain(&f[3 * w..]).all(|&v| v == 0.0), "other rows untouched");
        assert_eq!(apply(&img, &Params::default()), img);
    }
}
