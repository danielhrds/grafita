//! Film-like grain on the display-encoded image (see the reference engine's `render/grain.py`):
//! a fine and a twice-as-coarse layer of filtered noise, mixed at unit standard deviation, its
//! strength following the tone of each pixel. Noise is drawn at the grain's own resolution and
//! scaled up with a bicubic filter. The pattern is seeded from the image, so the same photo
//! always gets the same grain; it is statistically, not numerically, the reference's.

use crate::image::{Image, Part};
use crate::parallel::{for_chunks, map_px, update_px};
use crate::params::Params;
use crate::resample::{Filter, Resizer, resize_with};

const REFERENCE_SIDE: f64 = 4000.0;
const COARSE_SHARE: f32 = 0.3;
const LEVELS: usize = 1024;
const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

#[inline(always)]
fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// xoshiro256+ with Box-Muller normals.
struct Rng([u64; 4]);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut s = seed;
        Self([
            splitmix(&mut s),
            splitmix(&mut s),
            splitmix(&mut s),
            splitmix(&mut s),
        ])
    }

    #[inline(always)]
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }

    /// Uniform in (0, 1].
    #[inline(always)]
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 1.0) * (1.0 / (1u64 << 24) as f32)
    }

    #[inline(always)]
    fn normal_pair(&mut self) -> (f32, f32) {
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let (s, c) = (std::f32::consts::TAU * self.uniform()).sin_cos();
        (r * c, r * s)
    }
}

/// Seed from a sparse sample of the image (64-bit FNV-1a of its bytes).
pub fn seed(img: &Image) -> u64 {
    let step = (img.height / 64).max(1);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for y in (0..img.height).step_by(step) {
        for x in (0..img.width).step_by(step) {
            let o = (y * img.width + x) * 3;
            for v in &img.data[o..o + 3] {
                for b in v.to_le_bytes() {
                    h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
    }
    h
}

/// Standard normal noise (h, w); rows get their own streams, so the result does not depend on
/// how the work is split between threads.
fn noise(seed: u64, w: usize, h: usize) -> Vec<f32> {
    noise_rows(seed, w, 0, h)
}

/// Rows `y0..y1` of [`noise`].
fn noise_rows(seed: u64, w: usize, y0: usize, y1: usize) -> Vec<f32> {
    let mut out = crate::buf::take(w * (y1 - y0));
    for_chunks(&mut out, w, |start, row| {
        let y = y0 + start / w;
        let mut rng = Rng::new(seed ^ (y as u64).wrapping_mul(0xd6e8_feb8_6659_fd93));
        for pair in row.chunks_mut(2) {
            let (a, b) = rng.normal_pair();
            pair[0] = a;
            if pair.len() > 1 {
                pair[1] = b;
            }
        }
    });
    out
}

/// Noise of one grain size over a `w` x `h` frame: drawn at full size, or at the grain's size
/// and scaled up with a bicubic filter.
enum Layer {
    Full { seed: u64 },
    Scaled { small: Vec<f32>, up: Resizer },
}

impl Layer {
    fn rows(&self, w: usize, y0: usize, y1: usize) -> Vec<f32> {
        match self {
            Layer::Full { seed } => noise_rows(*seed, w, y0, y1),
            Layer::Scaled { small, up } => up.rows(small, y0, y1),
        }
    }

    fn part(&self, part: &Part) -> Vec<f32> {
        let (w, h) = part.frame;
        match self {
            Layer::Full { seed } => {
                let rows = noise_rows(*seed, w, part.y.start, part.y.end);
                let mut out = crate::buf::take(part.x.len() * part.y.len());
                for (d, s) in out.chunks_mut(part.x.len()).zip(rows.chunks(w)) {
                    d.copy_from_slice(&s[part.x.clone()]);
                }
                crate::buf::give(rows);
                out
            }
            Layer::Scaled { small, up } => Resizer::new(Filter::Bicubic, up.w, up.h, 1, w, h, None)
                .part(part.x.clone(), part.y.clone())
                .rows(small, 0, part.y.len()),
        }
    }
}

impl Drop for Layer {
    fn drop(&mut self) {
        if let Layer::Scaled { small, .. } = self {
            crate::buf::give(std::mem::take(small));
        }
    }
}

/// Noise of the given grain size (pixels) at (h, w), and the factor that brings it to unit
/// standard deviation (measured on a sparse sample, as the reference does).
fn layer(seed: u64, w: usize, h: usize, scale: f64) -> (Layer, f32) {
    if scale <= 1.0 {
        return (Layer::Full { seed }, 1.0);
    }
    let sh = ((h as f64 / scale).round_ties_even() as usize).max(2);
    let sw = ((w as f64 / scale).round_ties_even() as usize).max(2);
    let small = noise(seed, sw, sh);
    let up = Resizer::new(Filter::Bicubic, sw, sh, 1, w, h, None);
    // the sample is read straight from the small noise, so the full-size noise is never needed
    let step = (((w * h) as f64 / 250_000.0).sqrt() as usize).max(1);
    let rows: Vec<usize> = (0..h).step_by(step).collect();
    let mut values = vec![Vec::new(); rows.len()];
    for_chunks(&mut values, 1, |k, v| {
        v[0] = (0..w)
            .step_by(step)
            .map(|x| up.sample(&small, x, rows[k], 0))
            .collect();
    });
    let (mut n, mut s, mut s2) = (0usize, 0f64, 0f64);
    for v in values.iter().flatten() {
        let v = *v as f64;
        n += 1;
        s += v;
        s2 += v * v;
    }
    let mean = s / n as f64;
    let std = (s2 / n as f64 - mean * mean).max(0.0).sqrt().max(1e-6);
    (Layer::Scaled { small, up }, (1.0 / std) as f32)
}

/// A fine and a coarse layer, mixed at unit standard deviation.
struct Mix {
    fine: Layer,
    coarse: Layer,
    a: f32,
    b: f32,
}

impl Mix {
    fn new(seed: u64, w: usize, h: usize, scale: f64) -> Self {
        let mut s = seed;
        let (fine, kf) = layer(splitmix(&mut s), w, h, scale);
        let (coarse, kc) = layer(splitmix(&mut s), w, h, 2.0 * scale);
        let (a, b) = ((1.0 - COARSE_SHARE).sqrt() * kf, COARSE_SHARE.sqrt() * kc);
        Self { fine, coarse, a, b }
    }

    fn rows(&self, w: usize, y0: usize, y1: usize) -> Vec<f32> {
        self.blend(self.fine.rows(w, y0, y1), self.coarse.rows(w, y0, y1))
    }

    fn part(&self, part: &Part) -> Vec<f32> {
        self.blend(self.fine.part(part), self.coarse.part(part))
    }

    fn blend(&self, fine: Vec<f32>, coarse: Vec<f32>) -> Vec<f32> {
        let (a, b) = (self.a, self.b);
        let out = map_px::<1, 1, _>(&fine, |i, [f]| [a * f + b * coarse[i]]);
        crate::buf::give(fine);
        crate::buf::give(coarse);
        out
    }
}

pub fn field(seed: u64, w: usize, h: usize, scale: f64) -> Vec<f32> {
    Mix::new(seed, w, h, scale).rows(w, 0, h)
}

fn std_dev(v: &[f32]) -> f64 {
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    (v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt()
}

/// Strength of grain drawn on a frame reduced from `full_long` to `view_long` pixels, relative
/// to the grain of the full frame reduced to that size (which averages neighbouring grains).
/// Measured on a patch: grain at full size reduced with the preview's filter, against grain
/// drawn at the reduced size.
pub fn view_gain(full_long: usize, view_long: usize, grain_size: f32) -> f32 {
    if view_long >= full_long {
        return 1.0;
    }
    const PATCH: usize = 256;
    let s = view_long as f64 / full_long as f64;
    let big = (PATCH as f64 / s).round() as usize;
    let size = grain_size as f64 / REFERENCE_SIDE;
    let full = field(1, big, big, size * full_long as f64);
    let reduced = resize_with(Filter::Bilinear, &full, big, big, PATCH, PATCH, None);
    let view = field(2, PATCH, PATCH, size * view_long as f64);
    (std_dev(&reduced) / std_dev(&view)) as f32
}

/// Strength (0..1) for a display-encoded level: 1 at 0.5, `shadows` at 0, `highlights` at 1.
pub fn response(level: f64, shadows: f64, highlights: f64) -> f64 {
    let t = level.clamp(0.0, 1.0);
    let lo = (2.0 * t).clamp(0.0, 1.0);
    let hi = (2.0 * t - 1.0).clamp(0.0, 1.0);
    let (lo, hi) = (lo * lo * (3.0 - 2.0 * lo), hi * hi * (3.0 - 2.0 * hi));
    if t < 0.5 {
        shadows + (1.0 - shadows) * lo
    } else {
        1.0 + (highlights - 1.0) * hi
    }
}

/// The noise of one frame: a luminance field and, with `grain_colour`, one per channel.
pub struct Fields {
    mono: Vec<f32>,
    colour: Vec<Vec<f32>>,
}

impl Drop for Fields {
    fn drop(&mut self) {
        crate::buf::give(std::mem::take(&mut self.mono));
        for c in self.colour.drain(..) {
            crate::buf::give(c);
        }
    }
}

/// Fields of a `w` x `h` frame for `grain_size` and `grain_colour`, drawn from `seed`.
pub fn fields(seed: u64, w: usize, h: usize, p: &Params) -> Fields {
    Banded::new(seed, w, h, p).fields(0, h)
}

/// The [`fields`] of a frame, made a band of rows at a time.
pub struct Banded {
    w: usize,
    mono: Mix,
    colour: Vec<Mix>,
}

impl Banded {
    pub fn new(seed: u64, w: usize, h: usize, p: &Params) -> Self {
        let scale = p.grain_px4k() as f64 * w.max(h) as f64 / REFERENCE_SIDE;
        let mut s = seed;
        let mono = Mix::new(splitmix(&mut s), w, h, scale);
        let colour = if p.grain_colour > 0.0 {
            (0..3)
                .map(|_| Mix::new(splitmix(&mut s), w, h, scale))
                .collect()
        } else {
            Vec::new()
        };
        Self { w, mono, colour }
    }

    /// The fields of rows `y0..y1`.
    pub fn fields(&self, y0: usize, y1: usize) -> Fields {
        Fields {
            mono: self.mono.rows(self.w, y0, y1),
            colour: self.colour.iter().map(|m| m.rows(self.w, y0, y1)).collect(),
        }
    }

    /// The fields of `part` of the frame.
    pub fn part(&self, part: &Part) -> Fields {
        Fields {
            mono: self.mono.part(part),
            colour: self.colour.iter().map(|m| m.part(part)).collect(),
        }
    }
}

pub fn apply(img: &Image, p: &Params) -> Image {
    if p.grain_amount <= 0.0 {
        return img.clone();
    }
    add(img, &fields(seed(img), img.width, img.height, p), p)
}

/// Adds grain from `f` with the strength and tone response in `p`.
pub fn add(img: &Image, f: &Fields, p: &Params) -> Image {
    let mut out = img.clone();
    add_in_place(&mut out.data, f, p);
    out
}

/// [`add`] on any run of pixels, with the fields of the same pixels.
pub fn add_in_place(px: &mut [f32], f: &Fields, p: &Params) {
    if p.grain_amount <= 0.0 {
        return;
    }
    let table: Vec<f32> = (0..LEVELS)
        .map(|i| {
            let r = response(
                i as f64 / (LEVELS - 1) as f64,
                p.grain_shadows as f64,
                p.grain_highlights as f64,
            );
            p.grain_strength() * r as f32
        })
        .collect();
    update_px::<3, _>(px, |i, px| {
        let level = (px[0] * LUMA[0] + px[1] * LUMA[1] + px[2] * LUMA[2]).clamp(0.0, 1.0);
        let k = table[(level * (LEVELS - 1) as f32) as usize];
        let g = f.mono[i] * k;
        for (c, v) in px.iter_mut().enumerate() {
            let extra = f.colour.get(c).map_or(0.0, |n| p.grain_colour * k * n[i]);
            *v = (*v + g + extra).clamp(0.0, 1.0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_is_standard_normal() {
        let n = noise(7, 500, 400);
        let mean = n.iter().map(|&v| v as f64).sum::<f64>() / n.len() as f64;
        let var = n.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n.len() as f64;
        assert!(
            mean.abs() < 0.01 && (var - 1.0).abs() < 0.01,
            "{mean} {var}"
        );
    }

    #[test]
    fn field_has_unit_std_and_is_repeatable() {
        let f = field(3, 400, 300, 2.5);
        let var = f.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / f.len() as f64;
        assert!((var - 1.0).abs() < 0.05, "{var}");
        assert_eq!(f, field(3, 400, 300, 2.5));
    }

    #[test]
    fn view_gain_is_below_one_and_falls_with_the_view() {
        let a = view_gain(4000, 1920, 1.5);
        let b = view_gain(4000, 1080, 1.5);
        assert!(b < a && a < 1.0 && b > 0.2, "{a} {b}");
        assert_eq!(view_gain(2000, 2000, 1.5), 1.0);
    }

    #[test]
    fn response_hits_its_anchors() {
        assert_eq!(response(0.0, 0.4, 0.6), 0.4);
        assert_eq!(response(0.5, 0.4, 0.6), 1.0);
        assert_eq!(response(1.0, 0.4, 0.6), 0.6);
    }
}
