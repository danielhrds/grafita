//! 3D lookup tables from exposed scene-linear ACEScg to display-encoded RGB.
//!
//! Each channel is taken as log2(x / grey) and mapped linearly from [ev_min, ev_max] onto the
//! grid, clamping outside it. Lookups use tetrahedral interpolation: each cube is split into
//! six tetrahedra along its main diagonal and the order of the fractional parts picks one, so
//! neutral input stays on the neutral diagonal of the table.
//!
//! File format (`.ilut`, little endian): magic `ILUT`, version u32 (1), size u32, ev_min f32,
//! ev_max f32, grey f32, then size^3 * 3 f32 indexed [r][g][b][channel]. A film's DIR couplers
//! may follow as a `DIRC` block (see `couplers`).

use std::io::{self, Read};
use std::path::Path;
use std::sync::Arc;

use crate::couplers::Couplers;
use crate::image::Image;
use crate::parallel::for_chunks;
use crate::simd::{F4, LANES};

#[derive(Clone, Debug)]
pub struct Lut3D {
    pub size: usize,
    pub ev_min: f32,
    pub ev_max: f32,
    pub grey: f32,
    pub table: Vec<f32>,
    /// the film's DIR couplers, when the file describes them
    pub couplers: Option<Arc<Couplers>>,
}

impl Lut3D {
    pub fn new(size: usize, ev_min: f32, ev_max: f32, grey: f32, table: Vec<f32>) -> Self {
        assert!(size >= 2, "a table needs at least two points per axis");
        assert_eq!(table.len(), size * size * size * 3);
        assert!(ev_max > ev_min && grey > 0.0);
        Self {
            size,
            ev_min,
            ev_max,
            grey,
            table,
            couplers: None,
        }
    }

    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut bytes)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(b: &[u8]) -> io::Result<Self> {
        let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
        if b.len() < 24 || &b[..4] != b"ILUT" {
            return Err(bad("not an ILUT file"));
        }
        let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let f = |i: usize| f32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        if u(4) != 1 {
            return Err(bad("unsupported ILUT version"));
        }
        let size = u(8) as usize;
        let count = size * size * size * 3;
        let end = 24 + 4 * count;
        if size < 2
            || b.len() < end
            || (b.len() > end && &b[end..(end + 4).min(b.len())] != b"DIRC")
        {
            return Err(bad("ILUT size does not match its data"));
        }
        let table = b[24..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c));
        let mut lut = Self::new(size, f(12), f(16), f(20), table.collect());
        if b.len() > end {
            lut.couplers = Some(Arc::new(Couplers::from_bytes(&b[end..])?));
        }
        Ok(lut)
    }

    /// Grid point below and fraction past it of four values of a channel.
    #[inline(always)]
    fn coord(&self, v: F4) -> ([i32; 4], [f32; 4]) {
        let lo = self.grey * self.ev_min.exp2();
        let x = (v.max(lo) * (1.0 / self.grey)).log2();
        let top = (self.size - 1) as f32;
        let t = ((x - self.ev_min) * (top / (self.ev_max - self.ev_min))).clamp(0.0, top);
        let (i, whole) = t.min(top - 0.5).floor_index();
        (i, (t - whole).array())
    }

    /// Table output for four scene-linear pixels, each as its RGB and one value to ignore.
    #[inline(always)]
    fn lookup(&self, rgb: [F4; 3]) -> [F4; 4] {
        let ((i, fr), (j, fg), (k, fb)) =
            (self.coord(rgb[0]), self.coord(rgb[1]), self.coord(rgb[2]));
        let one = |p: usize| {
            self.interpolate(
                [i[p] as usize, j[p] as usize, k[p] as usize],
                [fr[p], fg[p], fb[p]],
            )
        };
        [one(0), one(1), one(2), one(3)]
    }

    #[inline(always)]
    fn interpolate(&self, [i, j, k]: [usize; 3], [fr, fg, fb]: [f32; 3]) -> F4 {
        let n = self.size;
        let base = (i * n + j) * n + k;
        let (sr, sg, sb) = (n * n, n, 1);
        // largest fraction first; ties keep r before g before b
        let (a, b, d, o1, o2) = if fr >= fg {
            if fg >= fb {
                (fr, fg, fb, sr, sr + sg)
            } else if fr >= fb {
                (fr, fb, fg, sr, sr + sb)
            } else {
                (fb, fr, fg, sb, sb + sr)
            }
        } else if fr >= fb {
            (fg, fr, fb, sg, sg + sr)
        } else if fg >= fb {
            (fg, fb, fr, sg, sg + sb)
        } else {
            (fb, fg, fr, sb, sb + sg)
        };
        let at = |off: usize| F4::at(&self.table, 3 * (base + off));
        let near = at(o1).mul_add(a - b, at(0) * (1.0 - a));
        at(sr + sg + sb).mul_add(d, at(o2).mul_add(b - d, near))
    }

    pub fn apply(&self, img: &Image) -> Image {
        Image::from_vec(img.width, img.height, self.apply_rows(&img.data, img.width))
    }

    /// The table on rows of a `width` pixels wide frame.
    pub fn apply_rows(&self, src: &[f32], width: usize) -> Vec<f32> {
        let mut out = crate::buf::take(src.len());
        let row = width * 3;
        for_chunks(&mut out, row, |start, dst| {
            let src = &src[start..start + dst.len()];
            for i in (0..src.len() / 3).step_by(LANES) {
                for (p, v) in self.lookup(F4::px_at(src, i)).into_iter().enumerate() {
                    // the value past the pixel is written over by the next one
                    let at = (3 * (i + p)).min(dst.len());
                    match dst[at..].first_chunk_mut::<4>() {
                        Some(d) => v.put(d),
                        None => {
                            let d = &mut dst[at..];
                            d.copy_from_slice(&v.array()[..d.len()]);
                        }
                    }
                }
            }
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Table whose output is the normalized grid coordinate of each channel.
    fn ramp(n: usize) -> Lut3D {
        let mut t = Vec::with_capacity(n * n * n * 3);
        let s = (n - 1) as f32;
        for r in 0..n {
            for g in 0..n {
                for b in 0..n {
                    t.extend([r as f32 / s, g as f32 / s, b as f32 / s]);
                }
            }
        }
        Lut3D::new(n, -8.0, 8.0, 0.18, t)
    }

    fn one(lut: &Lut3D, rgb: [f32; 3]) -> Vec<f32> {
        lut.apply_rows(&rgb, 1)
    }

    #[test]
    fn separable_table_is_reproduced_exactly() {
        let lut = ramp(17);
        for &v in &[0.18f32, 0.05, 1.7, 10.0] {
            let want = ((v / 0.18).log2() + 8.0) / 16.0;
            for out in one(&lut, [v, v * 0.5, v * 2.0])
                .iter()
                .zip([1.0f32, 0.5, 2.0])
            {
                let expect = ((v * out.1 / 0.18).log2() + 8.0) / 16.0;
                assert!((out.0 - expect).abs() < 1e-5, "{} vs {}", out.0, expect);
            }
            assert!((one(&lut, [v; 3])[0] - want).abs() < 1e-5);
        }
    }

    #[test]
    fn out_of_range_clamps() {
        let lut = ramp(9);
        assert_eq!(one(&lut, [0.0; 3]), [0.0; 3]);
        assert_eq!(one(&lut, [1e9; 3]), [1.0; 3]);
    }

    #[test]
    fn file_round_trip() {
        let lut = ramp(5);
        let mut b = b"ILUT".to_vec();
        b.extend(1u32.to_le_bytes());
        b.extend(5u32.to_le_bytes());
        for v in [lut.ev_min, lut.ev_max, lut.grey] {
            b.extend(v.to_le_bytes());
        }
        for v in &lut.table {
            b.extend(v.to_le_bytes());
        }
        let back = Lut3D::from_bytes(&b).unwrap();
        assert_eq!(back.table, lut.table);
        assert!(Lut3D::from_bytes(&b[..b.len() - 4]).is_err());
    }

    #[test]
    fn a_pixel_does_not_depend_on_its_place() {
        let lut = ramp(9);
        let data: Vec<f32> = (0..7 * 5 * 3).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let img = Image::from_vec(7, 5, data);
        let out = lut.apply(&img);
        for p in 0..img.pixels() {
            let s = &img.data[3 * p..3 * p + 3];
            assert_eq!(out.data[3 * p..3 * p + 3], one(&lut, [s[0], s[1], s[2]]));
        }
    }
}
