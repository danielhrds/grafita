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

    #[inline(always)]
    fn coord(&self, v: f32) -> (usize, f32) {
        let lo = self.grey * self.ev_min.exp2();
        let x = (v.max(lo) / self.grey).log2();
        let top = (self.size - 1) as f32;
        let t = ((x - self.ev_min) * (top / (self.ev_max - self.ev_min))).clamp(0.0, top);
        let i = (t as usize).min(self.size - 2);
        (i, t - i as f32)
    }

    /// Table output for one scene-linear pixel.
    #[inline(always)]
    pub fn lookup(&self, rgb: [f32; 3]) -> [f32; 3] {
        let n = self.size;
        let (i, fr) = self.coord(rgb[0]);
        let (j, fg) = self.coord(rgb[1]);
        let (k, fb) = self.coord(rgb[2]);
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
        let far = sr + sg + sb;
        let t = &self.table;
        let at = |off: usize, c: usize| {
            // SAFETY: base indexes a cube whose far corner (base + far) is inside the table,
            // since every axis index is at most size - 2.
            unsafe { *t.get_unchecked(3 * (base + off) + c) }
        };
        let mut out = [0.0f32; 3];
        for (c, o) in out.iter_mut().enumerate() {
            *o = (1.0 - a) * at(0, c) + (a - b) * at(o1, c) + (b - d) * at(o2, c) + d * at(far, c);
        }
        out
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
            for (s, d) in src
                .as_chunks::<3>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<3>().0)
            {
                *d = self.lookup(*s);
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

    #[test]
    fn separable_table_is_reproduced_exactly() {
        let lut = ramp(17);
        for &v in &[0.18f32, 0.05, 1.7, 10.0] {
            let want = ((v / 0.18).log2() + 8.0) / 16.0;
            for out in lut
                .lookup([v, v * 0.5, v * 2.0])
                .iter()
                .zip([1.0f32, 0.5, 2.0])
            {
                let expect = ((v * out.1 / 0.18).log2() + 8.0) / 16.0;
                assert!((out.0 - expect).abs() < 1e-5, "{} vs {}", out.0, expect);
            }
            assert!((lut.lookup([v; 3])[0] - want).abs() < 1e-5);
        }
    }

    #[test]
    fn out_of_range_clamps() {
        let lut = ramp(9);
        assert_eq!(lut.lookup([0.0; 3]), [0.0; 3]);
        assert_eq!(lut.lookup([1e9; 3]), [1.0; 3]);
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
    fn apply_matches_lookup_on_every_pixel() {
        let lut = ramp(9);
        let data: Vec<f32> = (0..7 * 5 * 3).map(|i| 0.01 * (i as f32 + 1.0)).collect();
        let img = Image::from_vec(7, 5, data);
        let out = lut.apply(&img);
        for p in 0..img.pixels() {
            let s = &img.data[3 * p..3 * p + 3];
            assert_eq!(&out.data[3 * p..3 * p + 3], &lut.lookup([s[0], s[1], s[2]]));
        }
    }
}
