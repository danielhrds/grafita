//! Halation on exposed scene-linear light (see the reference engine's `render/halation.py`):
//! each channel gets a blurred copy of itself added, red `halation_amount`, green
//! `halation_tint` times that, blue none, divided by one plus the strength. The blur is three
//! Gaussians of widths radius * sqrt(k), weights halving; wide ones run on a reduced copy.

use crate::buf;
use crate::image::{Image, Part};
use crate::parallel::{for_chunks, map_px, update_px};
use crate::params::Params;
use crate::resample::{Filter, Resizer, box_radius, gaussian_blur, reduce_ch};

/// The halo is red and green; blue gets none.
const CHANNELS: usize = 2;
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

/// Size of the blocks the frame is averaged over before the blur (1: none).
pub fn reduction(w: usize, h: usize, radius: f32) -> usize {
    let radius_px = radius as f64 * w.max(h) as f64;
    ((radius_px / MIN_SIGMA).floor() as usize).max(1)
}

/// Pixels around a part of a `w` x `h` frame that its field reads.
pub fn margin(w: usize, h: usize, radius: f32) -> usize {
    let f = reduction(w, h, radius);
    let widest = kernel(radius as f64 * w.max(h) as f64)[BOUNCES - 1].1 / f as f64;
    (3 * box_radius(widest) + 2) * f
}

/// The positive red and green of rows of a `w` pixels wide frame, averaged over `f` x `f`
/// blocks. Rows taken in runs that start at multiples of `f` give, put together, the reduction
/// of the frame.
pub fn reduce_rows(rows: &[f32], w: usize, f: usize) -> Vec<f32> {
    let pos = map_px::<3, CHANNELS, _>(rows, |_, [r, g, _]| [r.max(0.0), g.max(0.0)]);
    if f == 1 {
        return pos;
    }
    let (r, _, _) = reduce_ch(&pos, w, rows.len() / (3 * w), CHANNELS, f);
    buf::give(pos);
    r
}

/// The sum of the three Gaussians for a radius of `radius_px` pixels of `img`, `w` wide.
fn blur(img: Vec<f32>, w: usize, radius_px: f64) -> Vec<f32> {
    let mut out = buf::zeros(img.len());
    for (k, s) in kernel(radius_px) {
        let b = gaussian_blur(&img, w, CHANNELS, s);
        for_chunks(&mut out, 8192, |start, part| {
            for (o, v) in part.iter_mut().zip(&b[start..]) {
                *o += k * v;
            }
        });
        buf::give(b);
    }
    buf::give(img);
    out
}

/// The halation field of a frame, kept at the reduced size it is blurred at and brought to
/// full size a band of rows at a time.
pub struct Field {
    small: Vec<f32>,
    up: Option<Resizer>,
    w: usize,
}

impl Field {
    /// The field of a `w` x `h` frame from [`reduce_rows`] of all of it.
    pub fn new(reduced: Vec<f32>, w: usize, h: usize, radius: f32) -> Self {
        let f = reduction(w, h, radius);
        let (sw, sh) = (w.div_ceil(f), h.div_ceil(f));
        let small = blur(reduced, sw, radius as f64 * w.max(h) as f64 / f as f64);
        let bbox = Some((0.0, 0.0, w as f64 / f as f64, h as f64 / f as f64));
        let up = (f > 1).then(|| Resizer::new(Filter::Bilinear, sw, sh, CHANNELS, w, h, bbox));
        Self { small, up, w }
    }

    /// Rows `y0..y1` of the field.
    pub fn rows(&self, y0: usize, y1: usize) -> Vec<f32> {
        match &self.up {
            Some(r) => r.rows(&self.small, y0, y1),
            None => buf::copy(&self.small[y0 * self.w * CHANNELS..y1 * self.w * CHANNELS]),
        }
    }
}

impl Drop for Field {
    fn drop(&mut self) {
        buf::give(std::mem::take(&mut self.small));
    }
}

/// The blurred light the halo is made of, for `halation_radius` (a fraction of the long side).
pub fn field(ws: &Image, radius: f32) -> Vec<f32> {
    let f = reduction(ws.width, ws.height, radius);
    let reduced = reduce_rows(&ws.data, ws.width, f);
    Field::new(reduced, ws.width, ws.height, radius).rows(0, ws.height)
}

/// [`field`] of the frame `part` lies in, over that part. `ws` holds the pixels of `around`,
/// which reaches [`margin`] pixels past `part` or to the frame's edge.
pub fn field_part(ws: &Image, around: &Part, part: &Part, radius: f32) -> Vec<f32> {
    let (w, h) = part.frame;
    let f = reduction(w, h, radius);
    // whole blocks of the frame's own grid
    let snap = |r: &std::ops::Range<usize>, n: usize| {
        r.start.div_ceil(f)..if r.end == n { n.div_ceil(f) } else { r.end / f }
    };
    let (bx, by) = (snap(&around.x, w), snap(&around.y, h));
    let blocks = Part {
        frame: part.frame,
        x: bx.start * f..(bx.end * f).min(w),
        y: by.start * f..(by.end * f).min(h),
    };
    let (cx, cy) = blocks.within(around);
    let src = ws.part(cx, cy);
    let small = reduce_rows(&src.data, src.width, f);
    let small = blur(
        small,
        bx.len(),
        radius as f64 * part.long() as f64 / f as f64,
    );
    let bbox = Some((0.0, 0.0, w as f64 / f as f64, h as f64 / f as f64));
    let (sw, sh) = (w.div_ceil(f), h.div_ceil(f));
    let mut up = Resizer::new(Filter::Bilinear, sw, sh, CHANNELS, w, h, bbox)
        .part(part.x.clone(), part.y.clone());
    up.source_part(bx, by);
    let out = up.rows(&small, 0, part.y.len());
    buf::give(small);
    out
}

/// Adds a `field` from [`field`] to `ws` with the strengths in `p`.
pub fn combine(ws: &Image, field: &[f32], p: &Params) -> Image {
    combine_scaled(ws, field, p, 1.0)
}

/// [`combine`] for the frame scaled by `gain`. The field is linear in the frame (a blur of its
/// positive part), so a frame that only changed exposure reuses the field of the original.
pub fn combine_scaled(ws: &Image, field: &[f32], p: &Params, gain: f32) -> Image {
    let mut out = ws.clone();
    combine_in_place(&mut out.data, field, p, gain);
    out
}

/// [`combine_scaled`] written over `px`, any run of pixels with the field of the same pixels.
pub fn combine_in_place(px: &mut [f32], field: &[f32], p: &Params, gain: f32) {
    let a = [p.halation_amount, p.halation_amount * p.halation_tint];
    let k = a.map(|a| gain / (1.0 + a));
    let field = field.as_chunks::<CHANNELS>().0;
    update_px::<3, _>(px, |i, px| {
        for c in 0..CHANNELS {
            px[c] = (px[c] + a[c] * field[i][c]) * k[c];
        }
        px[2] *= gain;
    });
}

pub fn apply(ws: &Image, p: &Params) -> Image {
    if p.halation_amount <= 0.0 {
        return ws.clone();
    }
    let f = field(ws, p.halation_width());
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
