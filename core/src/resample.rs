//! Blurs and resizing on interleaved f32 buffers (`ch` channels), matching the reference engine:
//! box means with edges extended (float64 sums), a near-Gaussian as three box passes per axis,
//! and Pillow's bilinear resize and block reduce for float images.

use std::thread;

use crate::parallel::{for_chunks, threads};

struct Ptr(*mut f32);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

/// Mean over 2r + 1 samples along x, edges extended.
pub fn box_x(src: &[f32], w: usize, ch: usize, r: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    if r == 0 {
        out.copy_from_slice(src);
        return out;
    }
    let norm = 1.0 / (2 * r + 1) as f64;
    let row = w * ch;
    for_chunks(&mut out, row, |start, dst| {
        let s = &src[start..start + row];
        for c in 0..ch {
            let at = |x: isize| s[(x.clamp(0, w as isize - 1) as usize) * ch + c] as f64;
            let mut sum: f64 = (-(r as isize)..=r as isize).map(at).sum();
            for x in 0..w {
                dst[x * ch + c] = (sum * norm) as f32;
                sum += at(x as isize + r as isize + 1) - at(x as isize - r as isize);
            }
        }
    });
    out
}

/// Mean over 2r + 1 rows along y, edges extended; columns split between threads.
pub fn box_y(src: &[f32], w: usize, ch: usize, r: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; src.len()];
    if r == 0 {
        out.copy_from_slice(src);
        return out;
    }
    let h = src.len() / (w * ch);
    let row = w * ch;
    let norm = 1.0 / (2 * r + 1) as f64;
    let n = threads().min(row);
    let per = row.div_ceil(n);
    let dst = Ptr(out.as_mut_ptr());
    thread::scope(|s| {
        for t in 0..n {
            let (a, b) = (t * per, ((t + 1) * per).min(row));
            if a >= b {
                continue;
            }
            let dst = &dst;
            s.spawn(move || {
                let line = |y: isize| {
                    let y = y.clamp(0, h as isize - 1) as usize;
                    &src[y * row + a..y * row + b]
                };
                let mut sum = vec![0.0f64; b - a];
                for y in -(r as isize)..=r as isize {
                    for (acc, v) in sum.iter_mut().zip(line(y)) {
                        *acc += *v as f64;
                    }
                }
                for y in 0..h {
                    // SAFETY: each thread writes its own column range [a, b) of every row.
                    let o =
                        unsafe { std::slice::from_raw_parts_mut(dst.0.add(y * row + a), b - a) };
                    let (add, sub) = (
                        line(y as isize + r as isize + 1),
                        line(y as isize - r as isize),
                    );
                    for i in 0..b - a {
                        o[i] = (sum[i] * norm) as f32;
                        sum[i] += add[i] as f64 - sub[i] as f64;
                    }
                }
            });
        }
    });
    out
}

/// Box radius of three passes close to a Gaussian of `sigma` pixels (ties to even, as the
/// reference rounds).
pub fn box_radius(sigma: f64) -> usize {
    (((4.0 * sigma * sigma + 1.0).sqrt() - 1.0) / 2.0).round_ties_even() as usize
}

/// Three box passes per axis, y first, as the reference.
pub fn gaussian_blur(src: &[f32], w: usize, ch: usize, sigma: f64) -> Vec<f32> {
    let r = box_radius(sigma);
    let mut img = src.to_vec();
    for _ in 0..3 {
        img = box_y(&img, w, ch, r);
    }
    for _ in 0..3 {
        img = box_x(&img, w, ch, r);
    }
    img
}

/// 2D box mean of one plane: y first, then x, as the reference's `_box`.
pub fn box_2d(src: &[f32], w: usize, r: usize) -> Vec<f32> {
    if r < 1 {
        return src.to_vec();
    }
    box_x(&box_y(src, w, 1, r), w, 1, r)
}

struct Coeffs {
    first: Vec<usize>,
    weights: Vec<Vec<f64>>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Filter {
    Bilinear,
    Bicubic,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
        }
    }

    /// Pillow's kernels: triangle, and cubic convolution with a = -0.5.
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        match self {
            Filter::Bilinear => (1.0 - x).max(0.0),
            Filter::Bicubic => {
                const A: f64 = -0.5;
                if x < 1.0 {
                    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
                } else if x < 2.0 {
                    (((x - 5.0) * x + 8.0) * x - 4.0) * A
                } else {
                    0.0
                }
            }
        }
    }
}

/// Pillow's filter coefficients for one axis, antialiased when reducing.
fn coeffs(filter: Filter, in_size: usize, in0: f64, in1: f64, out_size: usize) -> Coeffs {
    let scale = (in1 - in0) / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let ss = 1.0 / filterscale;
    let mut first = Vec::with_capacity(out_size);
    let mut weights = Vec::with_capacity(out_size);
    for xx in 0..out_size {
        let center = in0 + (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = (((center + support + 0.5) as i64).min(in_size as i64) as usize).max(xmin);
        let mut k: Vec<f64> = (xmin..xmax)
            .map(|x| filter.weight((x as f64 - center + 0.5) * ss))
            .collect();
        let total: f64 = k.iter().sum();
        if total != 0.0 {
            k.iter_mut().for_each(|v| *v /= total);
        }
        first.push(xmin);
        weights.push(k);
    }
    Coeffs { first, weights }
}

/// Pillow `Image.resize((w, h), BILINEAR, box)` of one float plane; horizontal pass first.
pub fn resize(
    src: &[f32],
    w: usize,
    h: usize,
    out_w: usize,
    out_h: usize,
    bbox: Option<(f64, f64, f64, f64)>,
) -> Vec<f32> {
    resize_with(Filter::Bilinear, src, w, h, out_w, out_h, bbox)
}

/// Pillow `Image.resize((w, h), filter, box)` of one float plane; horizontal pass first.
pub fn resize_with(
    filter: Filter,
    src: &[f32],
    w: usize,
    h: usize,
    out_w: usize,
    out_h: usize,
    bbox: Option<(f64, f64, f64, f64)>,
) -> Vec<f32> {
    let (x0, y0, x1, y1) = bbox.unwrap_or((0.0, 0.0, w as f64, h as f64));
    let cx = coeffs(filter, w, x0, x1, out_w);
    let cy = coeffs(filter, h, y0, y1, out_h);
    let mut tmp = vec![0.0f32; out_w * h];
    for_chunks(&mut tmp, out_w, |start, dst| {
        let y = start / out_w;
        let line = &src[y * w..(y + 1) * w];
        for (xx, d) in dst.iter_mut().enumerate() {
            let k = &cx.weights[xx];
            let base = cx.first[xx];
            *d = k
                .iter()
                .enumerate()
                .map(|(i, &c)| c * line[base + i] as f64)
                .sum::<f64>() as f32;
        }
    });
    let mut out = vec![0.0f32; out_w * out_h];
    for_chunks(&mut out, out_w, |start, dst| {
        let yy = start / out_w;
        let k = &cy.weights[yy];
        let base = cy.first[yy];
        for (x, d) in dst.iter_mut().enumerate() {
            *d = k
                .iter()
                .enumerate()
                .map(|(i, &c)| c * tmp[(base + i) * out_w + x] as f64)
                .sum::<f64>() as f32;
        }
    });
    out
}

/// Pillow `Image.reduce(f)` of one float plane: mean of each f x f block, partial blocks at the
/// right and bottom edges averaged over the pixels they have.
pub fn reduce(src: &[f32], w: usize, h: usize, f: usize) -> (Vec<f32>, usize, usize) {
    let (ow, oh) = (w.div_ceil(f), h.div_ceil(f));
    let mut out = vec![0.0f32; ow * oh];
    for_chunks(&mut out, ow, |start, dst| {
        let oy = start / ow;
        let (ya, yb) = (oy * f, ((oy + 1) * f).min(h));
        for (ox, d) in dst.iter_mut().enumerate() {
            let (xa, xb) = (ox * f, ((ox + 1) * f).min(w));
            let mut s = 0.0f64;
            for y in ya..yb {
                s += src[y * w + xa..y * w + xb]
                    .iter()
                    .map(|&v| v as f64)
                    .sum::<f64>();
            }
            *d = (s / ((yb - ya) * (xb - xa)) as f64) as f32;
        }
    });
    (out, ow, oh)
}

/// Splits an interleaved RGB buffer into three planes.
pub fn planes(rgb: &[f32]) -> [Vec<f32>; 3] {
    let n = rgb.len() / 3;
    let mut p = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            p[c][i] = px[c];
        }
    }
    p
}

pub fn interleave(p: &[Vec<f32>; 3]) -> Vec<f32> {
    let mut out = vec![0.0f32; p[0].len() * 3];
    for (i, px) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        *px = [p[0][i], p[1][i], p[2][i]];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_keeps_constants_and_mean() {
        let w = 9;
        let src: Vec<f32> = (0..w * 7).map(|i| (i % 5) as f32).collect();
        let flat = vec![2.5f32; w * 7];
        assert!(box_2d(&flat, w, 3).iter().all(|&v| (v - 2.5).abs() < 1e-6));
        let b = box_x(&src, w, 1, 1);
        assert!((b[w + 4] - (src[w + 3] + src[w + 4] + src[w + 5]) / 3.0).abs() < 1e-6);
        assert!((b[0] - (2.0 * src[0] + src[1]) / 3.0).abs() < 1e-6);
    }

    #[test]
    fn resize_identity_and_reduce_mean() {
        let src: Vec<f32> = (0..20).map(|i| i as f32).collect();
        assert_eq!(resize(&src, 5, 4, 5, 4, None), src);
        let (r, ow, oh) = reduce(&src, 5, 4, 2);
        assert_eq!((ow, oh), (3, 2));
        assert!((r[0] - (0.0 + 1.0 + 5.0 + 6.0) / 4.0).abs() < 1e-6);
        assert!((r[2] - (4.0 + 9.0) / 2.0).abs() < 1e-6);
    }

    #[test]
    fn radius_rounds_ties_to_even() {
        // the sigma whose exact radius is 2.5
        assert_eq!(
            box_radius(((2.5f64 * 2.0 + 1.0).powi(2) - 1.0).sqrt() / 2.0),
            2
        );
    }
}
