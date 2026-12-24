//! Blurs and resizing on interleaved f32 buffers (`ch` channels), matching the reference engine:
//! box means with edges extended (float64 sums), a near-Gaussian as three box passes per axis,
//! and Pillow's bilinear resize and block reduce for float images.

use std::ops::Range;

use crate::buf;
use crate::parallel::{for_chunks, for_parts};

/// Mean over 2r + 1 samples of one row (`C` channels interleaved), edges extended. The float64
/// running sums of float32 samples are exact, so the order of additions does not matter.
#[inline(always)]
fn box_row<const C: usize>(src: &[f32], dst: &mut [f32], r: usize) {
    let (src, dst) = (src.as_chunks::<C>().0, dst.as_chunks_mut::<C>().0);
    let w = src.len();
    let norm = 1.0 / (2 * r + 1) as f64;
    let last = w - 1;
    let mut sum = [0.0f64; C];
    for k in 0..=2 * r {
        let v = &src[k.saturating_sub(r).min(last)];
        for c in 0..C {
            sum[c] += v[c] as f64;
        }
    }
    let mut step = |o: &mut [f32; C], add: &[f32; C], sub: &[f32; C]| {
        for c in 0..C {
            o[c] = (sum[c] * norm) as f32;
        }
        for c in 0..C {
            sum[c] += add[c] as f64 - sub[c] as f64;
        }
    };
    // interior: no clamping
    let lo = r.min(w);
    let hi = w.saturating_sub(r + 1).max(lo);
    for x in 0..lo {
        step(&mut dst[x], &src[(x + r + 1).min(last)], &src[0]);
    }
    if lo < hi {
        for ((o, a), b) in dst[lo..hi].iter_mut().zip(&src[lo + r + 1..]).zip(src) {
            step(o, a, b);
        }
    }
    for x in hi..w {
        step(
            &mut dst[x],
            &src[(x + r + 1).min(last)],
            &src[x.saturating_sub(r)],
        );
    }
}

fn box_x_with<const C: usize>(src: &[f32], dst: &mut [f32], w: usize, r: usize, passes: usize) {
    let row = w * C;
    for_parts(dst, row, |start, part| {
        let (mut a, mut b) = (vec![0.0f32; row], vec![0.0f32; row]);
        for (j, d) in part.chunks_mut(row).enumerate() {
            let s = &src[start + j * row..start + (j + 1) * row];
            match passes {
                1 => box_row::<C>(s, d, r),
                _ => {
                    box_row::<C>(s, &mut a, r);
                    for _ in 1..passes - 1 {
                        box_row::<C>(&a, &mut b, r);
                        std::mem::swap(&mut a, &mut b);
                    }
                    box_row::<C>(&a, d, r);
                }
            }
        }
    });
}

/// `passes` box means along x, each over 2r + 1 samples with edges extended, done row by row.
fn box_x_into(src: &[f32], dst: &mut [f32], w: usize, ch: usize, r: usize, passes: usize) {
    if r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    match ch {
        1 => box_x_with::<1>(src, dst, w, r, passes),
        2 => box_x_with::<2>(src, dst, w, r, passes),
        3 => box_x_with::<3>(src, dst, w, r, passes),
        4 => box_x_with::<4>(src, dst, w, r, passes),
        _ => unimplemented!("{ch} channels"),
    }
}

/// Mean over 2r + 1 samples along x, edges extended.
pub fn box_x(src: &[f32], w: usize, ch: usize, r: usize) -> Vec<f32> {
    let mut out = buf::take(src.len());
    box_x_into(src, &mut out, w, ch, r, 1);
    out
}

/// Mean over 2r + 1 rows along y, edges extended; each thread takes a band of rows.
fn box_y_into(src: &[f32], dst: &mut [f32], w: usize, ch: usize, r: usize) {
    if r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let row = w * ch;
    let h = src.len() / row;
    let norm = 1.0 / (2 * r + 1) as f64;
    let line = |y: isize| {
        let y = y.clamp(0, h as isize - 1) as usize;
        &src[y * row..(y + 1) * row]
    };
    for_parts(dst, row, |start, part| {
        let y0 = start / row;
        let mut sum = vec![0.0f64; row];
        for k in -(r as isize)..=r as isize {
            for (acc, v) in sum.iter_mut().zip(line(y0 as isize + k)) {
                *acc += *v as f64;
            }
        }
        for (j, o) in part.chunks_mut(row).enumerate() {
            let y = (y0 + j) as isize;
            let (add, sub) = (line(y + r as isize + 1), line(y - r as isize));
            for (((o, s), a), b) in o.iter_mut().zip(sum.iter_mut()).zip(add).zip(sub) {
                *o = (*s * norm) as f32;
                *s += *a as f64 - *b as f64;
            }
        }
    });
}

/// Mean over 2r + 1 rows along y, edges extended.
pub fn box_y(src: &[f32], w: usize, ch: usize, r: usize) -> Vec<f32> {
    let mut out = buf::take(src.len());
    box_y_into(src, &mut out, w, ch, r);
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
    let mut a = buf::take(src.len());
    let mut b = buf::take(src.len());
    box_y_into(src, &mut a, w, ch, r);
    box_y_into(&a, &mut b, w, ch, r);
    box_y_into(&b, &mut a, w, ch, r);
    box_x_into(&a, &mut b, w, ch, r, 3);
    buf::give(a);
    b
}

/// [`gaussian_blur`] written over `data`, with one buffer of scratch instead of two.
pub fn gaussian_blur_in_place(data: &mut [f32], w: usize, ch: usize, sigma: f64) {
    let r = box_radius(sigma);
    let mut a = buf::take(data.len());
    box_y_into(data, &mut a, w, ch, r);
    box_y_into(&a, data, w, ch, r);
    box_y_into(data, &mut a, w, ch, r);
    box_x_into(&a, data, w, ch, r, 3);
    buf::give(a);
}

/// Weights of a Gaussian of `sigma` pixels for a reduced image, where the blur it stands for is
/// often below a pixel: up to 1 pixel a three-tap kernel of the same variance, above that the
/// sampled Gaussian out to 3 sigma.
fn gaussian_weights(sigma: f64) -> Vec<f32> {
    if sigma <= 1.0 {
        let a = sigma * sigma / 2.0;
        return [a, 1.0 - 2.0 * a, a].map(|v| v as f32).to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let w: Vec<f64> = (-r..=r)
        .map(|k| (-(k * k) as f64 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = w.iter().sum();
    w.iter().map(|v| (v / sum) as f32).collect()
}

/// Gaussian blur of `sigma` pixels (any size, not rounded to box passes), edges extended.
pub fn gaussian_blur_exact(src: &[f32], w: usize, ch: usize, sigma: f64) -> Vec<f32> {
    blur_with(src, w, ch, &gaussian_weights(sigma))
}

/// The Gaussian of `sigma` pixels sampled out to 3 sigma (at least one tap each side),
/// normalised. Unlike [`gaussian_weights`] it has no three-tap stand-in below a pixel, whose
/// response turns negative at the pixel frequency.
pub fn sampled_gaussian_weights(sigma: f64) -> Vec<f32> {
    let r = ((3.0 * sigma).ceil() as isize).max(1);
    let w: Vec<f64> = (-r..=r)
        .map(|k| (-(k * k) as f64 / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = w.iter().sum();
    w.iter().map(|v| (v / sum) as f32).collect()
}

/// Separable blur with the symmetric kernel `k` along y, then x, edges extended.
pub fn blur_with(src: &[f32], w: usize, ch: usize, k: &[f32]) -> Vec<f32> {
    let r = k.len() / 2;
    let row = w * ch;
    let h = src.len() / row;
    let mut tmp = buf::take(src.len());
    for_parts(&mut tmp, row, |start, part| {
        for (j, o) in part.chunks_mut(row).enumerate() {
            let y = (start / row + j) as isize;
            o.fill(0.0);
            for (t, &wt) in k.iter().enumerate() {
                let sy = (y + t as isize - r as isize).clamp(0, h as isize - 1) as usize;
                for (o, s) in o.iter_mut().zip(&src[sy * row..(sy + 1) * row]) {
                    *o += wt * s;
                }
            }
        }
    });
    let mut out = buf::take(src.len());
    for_parts(&mut out, row, |start, part| {
        // the row with its edge pixels repeated r times each side, so every tap is one run
        let mut pad = vec![0.0f32; row + 2 * r * ch];
        for (j, o) in part.chunks_mut(row).enumerate() {
            let s = &tmp[start + j * row..start + (j + 1) * row];
            for e in 0..r {
                pad[e * ch..(e + 1) * ch].copy_from_slice(&s[..ch]);
                let at = (r + w + e) * ch;
                pad[at..at + ch].copy_from_slice(&s[row - ch..]);
            }
            pad[r * ch..r * ch + row].copy_from_slice(s);
            o.fill(0.0);
            for (t, &wt) in k.iter().enumerate() {
                for (o, v) in o.iter_mut().zip(&pad[t * ch..t * ch + row]) {
                    *o += wt * v;
                }
            }
        }
    });
    buf::give(tmp);
    out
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

impl Coeffs {
    fn keep(&mut self, r: &Range<usize>) {
        self.first.truncate(r.end);
        self.first.drain(..r.start);
        self.weights.truncate(r.end);
        self.weights.drain(..r.start);
    }

    /// The source positions the kept outputs read.
    fn source(&self) -> Range<usize> {
        let first = self.first.iter().min().copied().unwrap_or(0);
        let ends = self.first.iter().zip(&self.weights);
        first..ends.map(|(f, w)| f + w.len()).max().unwrap_or(first)
    }

    fn rebase(&mut self, by: usize) {
        self.first.iter_mut().for_each(|f| *f -= by);
    }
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
    resize_ch(filter, src, w, h, 1, out_w, out_h, bbox)
}

/// [`resize_with`] of each channel of an interleaved buffer of `ch` channels.
#[allow(clippy::too_many_arguments)]
pub fn resize_ch(
    filter: Filter,
    src: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    out_w: usize,
    out_h: usize,
    bbox: Option<(f64, f64, f64, f64)>,
) -> Vec<f32> {
    resize_ch_mapped(filter, src, w, h, ch, out_w, out_h, bbox, |v| v)
}

/// [`resize_ch`] of `map` applied to every source sample, without a mapped copy of the source.
#[allow(clippy::too_many_arguments)]
pub fn resize_ch_mapped<F: Fn(f32) -> f32 + Sync>(
    filter: Filter,
    src: &[f32],
    w: usize,
    h: usize,
    ch: usize,
    out_w: usize,
    out_h: usize,
    bbox: Option<(f64, f64, f64, f64)>,
    map: F,
) -> Vec<f32> {
    let r = Resizer::new(filter, w, h, ch, out_w, out_h, bbox);
    let tmp = r.horizontal_mapped(src, map);
    let out = r.vertical(&tmp, 0, 0, out_h);
    buf::give(tmp);
    out
}

/// A resize split into its two passes, so it can run on bands of rows: the horizontal pass
/// works row by row on any run of source rows, and the vertical pass makes any run of output
/// rows from the horizontally resized source rows it reads. Every output value is computed
/// with the same operations as a whole resize, so bands put together give the same image.
pub struct Resizer {
    cx: Coeffs,
    cy: Coeffs,
    pub w: usize,
    pub h: usize,
    pub ch: usize,
    pub out_w: usize,
    pub out_h: usize,
}

impl Resizer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        filter: Filter,
        w: usize,
        h: usize,
        ch: usize,
        out_w: usize,
        out_h: usize,
        bbox: Option<(f64, f64, f64, f64)>,
    ) -> Self {
        let (x0, y0, x1, y1) = bbox.unwrap_or((0.0, 0.0, w as f64, h as f64));
        Self {
            cx: coeffs(filter, w, x0, x1, out_w),
            cy: coeffs(filter, h, y0, y1, out_h),
            w,
            h,
            ch,
            out_w,
            out_h,
        }
    }

    /// This resize cut to output columns `x` and rows `y`, with the values the whole one has
    /// there.
    pub fn part(mut self, x: Range<usize>, y: Range<usize>) -> Self {
        self.cx.keep(&x);
        self.cy.keep(&y);
        (self.out_w, self.out_h) = (x.len(), y.len());
        self
    }

    /// Makes the resize read a source cut to columns `x` and rows `y`, which hold all its output
    /// needs.
    pub fn source_part(&mut self, x: Range<usize>, y: Range<usize>) {
        let (nx, ny) = (self.cx.source(), self.cy.source());
        assert!(x.start <= nx.start && nx.end <= x.end && y.start <= ny.start && ny.end <= y.end);
        self.cx.rebase(x.start);
        self.cy.rebase(y.start);
        (self.w, self.h) = (x.len(), y.len());
    }

    /// Makes the resize read a source cut to the columns and rows its output needs, which it
    /// returns.
    pub fn trim_source(&mut self) -> (Range<usize>, Range<usize>) {
        let (x, y) = (self.cx.source(), self.cy.source());
        self.source_part(x.clone(), y.clone());
        (x, y)
    }

    /// The source rows that output rows `y0..y1` read.
    pub fn source_rows(&self, y0: usize, y1: usize) -> std::ops::Range<usize> {
        let first = (y0..y1).map(|y| self.cy.first[y]).min().unwrap_or(0);
        let end = (y0..y1)
            .map(|y| self.cy.first[y] + self.cy.weights[y].len())
            .max()
            .unwrap_or(first);
        first..end.max(first)
    }

    /// Horizontal pass of whole source rows, `map` applied to every sample.
    pub fn horizontal_mapped<F: Fn(f32) -> f32 + Sync>(&self, src: &[f32], map: F) -> Vec<f32> {
        let (row_in, row_out) = (self.w * self.ch, self.out_w * self.ch);
        let rows = src.len() / row_in;
        let mut tmp = buf::take(row_out * rows);
        let (cx, ch) = (&self.cx, self.ch);
        for_chunks(&mut tmp, row_out, |start, dst| {
            let y = start / row_out;
            let line = &src[y * row_in..(y + 1) * row_in];
            for xx in 0..self.out_w {
                let (k, base) = (&cx.weights[xx], cx.first[xx]);
                for c in 0..ch {
                    let mut acc = 0.0f64;
                    for (i, &kv) in k.iter().enumerate() {
                        acc += kv * map(line[(base + i) * ch + c]) as f64;
                    }
                    dst[xx * ch + c] = acc as f32;
                }
            }
        });
        tmp
    }

    pub fn horizontal(&self, src: &[f32]) -> Vec<f32> {
        self.horizontal_mapped(src, |v| v)
    }

    /// Output rows `y0..y1` from `tmp`, the horizontal pass of source rows from `first` on.
    pub fn vertical(&self, tmp: &[f32], first: usize, y0: usize, y1: usize) -> Vec<f32> {
        let row_out = self.out_w * self.ch;
        let cy = &self.cy;
        let mut out = buf::take(row_out * (y1 - y0));
        for_parts(&mut out, row_out, |start, part| {
            let mut acc = vec![0.0f64; row_out];
            for (j, dst) in part.chunks_mut(row_out).enumerate() {
                let yy = y0 + start / row_out + j;
                acc.iter_mut().for_each(|a| *a = 0.0);
                for (i, &kv) in cy.weights[yy].iter().enumerate() {
                    let line = &tmp[(cy.first[yy] + i - first) * row_out..][..row_out];
                    for (a, &v) in acc.iter_mut().zip(line) {
                        *a += kv * v as f64;
                    }
                }
                for (d, a) in dst.iter_mut().zip(&acc) {
                    *d = *a as f32;
                }
            }
        });
        out
    }

    /// Output rows `y0..y1` of the resize of `src`, a whole source image.
    pub fn rows(&self, src: &[f32], y0: usize, y1: usize) -> Vec<f32> {
        let r = self.source_rows(y0, y1);
        let row_in = self.w * self.ch;
        let tmp = self.horizontal(&src[r.start * row_in..r.end * row_in]);
        let out = self.vertical(&tmp, r.start, y0, y1);
        buf::give(tmp);
        out
    }

    /// One output value (channel `c` at `x`, `y`) of the resize of `src`, a whole source image.
    pub fn sample(&self, src: &[f32], x: usize, y: usize, c: usize) -> f32 {
        let (kx, bx) = (&self.cx.weights[x], self.cx.first[x]);
        let mut acc = 0.0f64;
        for (i, &kv) in self.cy.weights[y].iter().enumerate() {
            let line = &src[(self.cy.first[y] + i) * self.w * self.ch..];
            let mut h = 0.0f64;
            for (j, &kh) in kx.iter().enumerate() {
                h += kh * line[(bx + j) * self.ch + c] as f64;
            }
            acc += kv * (h as f32) as f64;
        }
        acc as f32
    }
}

/// Pillow `Image.reduce(f)` of one float plane: mean of each f x f block, partial blocks at the
/// right and bottom edges averaged over the pixels they have.
pub fn reduce(src: &[f32], w: usize, h: usize, f: usize) -> (Vec<f32>, usize, usize) {
    reduce_ch(src, w, h, 1, f)
}

/// [`reduce`] of each channel of an interleaved buffer of `ch` channels.
pub fn reduce_ch(src: &[f32], w: usize, h: usize, ch: usize, f: usize) -> (Vec<f32>, usize, usize) {
    let (ow, oh) = (w.div_ceil(f), h.div_ceil(f));
    let mut out = buf::take(ow * oh * ch);
    for_chunks(&mut out, ow * ch, |start, dst| {
        let oy = start / (ow * ch);
        let (ya, yb) = (oy * f, ((oy + 1) * f).min(h));
        for ox in 0..ow {
            let (xa, xb) = (ox * f, ((ox + 1) * f).min(w));
            let n = ((yb - ya) * (xb - xa)) as f64;
            for c in 0..ch {
                let mut s = 0.0f64;
                for y in ya..yb {
                    let line = &src[(y * w + xa) * ch..(y * w + xb) * ch];
                    s += line
                        .iter()
                        .skip(c)
                        .step_by(ch)
                        .map(|&v| v as f64)
                        .sum::<f64>();
                }
                dst[ox * ch + c] = (s / n) as f32;
            }
        }
    });
    (out, ow, oh)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The padded-row pass must give exactly the per-pixel clamped sum, taps in the same order.
    #[test]
    fn blur_with_matches_the_clamped_sum_exactly() {
        for (w, h, ch, sigma) in [(37, 11, 3, 3.3), (5, 4, 1, 2.0), (64, 9, 3, 0.4)] {
            let src: Vec<f32> = (0..w * h * ch)
                .map(|i| ((i * 7919) % 211) as f32 / 37.0)
                .collect();
            let k = sampled_gaussian_weights(sigma);
            let r = k.len() / 2;
            let row = w * ch;
            let mut tmp = vec![0.0f32; src.len()];
            for y in 0..h {
                for (t, &wt) in k.iter().enumerate() {
                    let sy = (y + t).saturating_sub(r).min(h - 1);
                    for i in 0..row {
                        tmp[y * row + i] += wt * src[sy * row + i];
                    }
                }
            }
            let mut want = vec![0.0f32; src.len()];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..ch {
                        let mut acc = 0.0f32;
                        for (t, &wt) in k.iter().enumerate() {
                            let sx = (x + t).saturating_sub(r).min(w - 1);
                            acc += wt * tmp[y * row + sx * ch + c];
                        }
                        want[y * row + x * ch + c] = acc;
                    }
                }
            }
            assert_eq!(
                blur_with(&src, w, ch, &k),
                want,
                "{w}x{h}x{ch} sigma {sigma}"
            );
        }
    }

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
    fn box_x_matches_a_direct_mean_at_every_radius() {
        let w = 23;
        let src: Vec<f32> = (0..w * 4 * 3).map(|i| ((i * 37) % 11) as f32).collect();
        for r in [1, 2, 5, 11, 22, 40] {
            let got = box_x(&src, w, 3, r);
            for y in 0..4 {
                for x in 0..w {
                    for c in 0..3 {
                        let s: f64 = (x as isize - r as isize..=x as isize + r as isize)
                            .map(|k| {
                                src[(y * w + k.clamp(0, w as isize - 1) as usize) * 3 + c] as f64
                            })
                            .sum();
                        let want = (s / (2 * r + 1) as f64) as f32;
                        assert_eq!(got[(y * w + x) * 3 + c], want, "r {r} x {x}");
                    }
                }
            }
        }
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
