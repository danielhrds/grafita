//! Bayer mosaics: the DNG GainMap opcode (lens shading, given per CFA site) and demosaicing by
//! Malvar, He and Cutler's gradient-corrected linear interpolation (ICASSP 2004), which keeps
//! more detail than bilinear at about the same cost.

use std::io;

use crate::{dng::Opcode, parallel};

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// One GainMap opcode: a grid of gains over the image, applied to every `pitch`-th pixel of a
/// rectangle (so one map per Bayer site).
pub struct GainMap {
    /// top, left, bottom, right
    area: [usize; 4],
    pitch: (usize, usize),
    points: (usize, usize),
    /// spacing and origin of the grid, as fractions of the image height and width
    spacing: (f64, f64),
    origin: (f64, f64),
    gains: Vec<f32>,
}

impl GainMap {
    pub fn parse(op: &Opcode) -> io::Result<GainMap> {
        let d = &op.data;
        let u = |at: usize| -> io::Result<usize> {
            Ok(u32::from_be_bytes(
                d.get(at..at + 4)
                    .ok_or_else(|| bad("short GainMap"))?
                    .try_into()
                    .unwrap(),
            ) as usize)
        };
        let f = |at: usize| -> io::Result<f64> {
            Ok(f64::from_be_bytes(
                d.get(at..at + 8)
                    .ok_or_else(|| bad("short GainMap"))?
                    .try_into()
                    .unwrap(),
            ))
        };
        let (plane, planes, map_planes) = (u(16)?, u(20)?, u(72)?);
        if plane != 0 || planes != 1 || map_planes != 1 {
            return Err(bad("GainMap over several planes not supported"));
        }
        let points = (u(32)?, u(36)?);
        let n = points.0 * points.1;
        let gains = (0..n)
            .map(|i| u(76 + 4 * i).map(|b| f32::from_bits(b as u32)))
            .collect::<io::Result<Vec<f32>>>()?;
        if n == 0 {
            return Err(bad("empty GainMap"));
        }
        Ok(GainMap {
            area: [u(0)?, u(4)?, u(8)?, u(12)?],
            pitch: (u(24)?.max(1), u(28)?.max(1)),
            points,
            spacing: (f(40)?, f(48)?),
            origin: (f(56)?, f(64)?),
            gains,
        })
    }

    /// Multiplies the pixels it covers in a `w` × `h` single-channel image.
    pub fn apply(&self, img: &mut [f32], w: usize, h: usize) {
        let [top, left, bottom, right] = self.area;
        let (bottom, right) = (bottom.min(h), right.min(w));
        let (nv, nh) = self.points;
        // position on the grid of a pixel centre, clamped to the grid
        let at = |i: usize, size: usize, origin: f64, spacing: f64, n: usize| {
            let g = ((i as f64 + 0.5) / size as f64 - origin) / spacing;
            let g = g.clamp(0.0, (n - 1) as f64);
            let i0 = (g as usize).min(n.saturating_sub(2));
            (i0, (i0 + 1).min(n - 1), (g - i0 as f64) as f32)
        };
        let cols: Vec<(usize, usize, f32)> = (left..right)
            .step_by(self.pitch.1)
            .map(|x| at(x, w, self.origin.1, self.spacing.1, nh))
            .collect();
        let g = &self.gains;
        parallel::for_chunks(img, w, |start, row: &mut [f32]| {
            let y = start / w;
            if y < top || y >= bottom || (y - top) % self.pitch.0 != 0 {
                return;
            }
            let (r0, r1, fy) = at(y, h, self.origin.0, self.spacing.0, nv);
            for (k, x) in (left..right).step_by(self.pitch.1).enumerate() {
                let (c0, c1, fx) = cols[k];
                let a = g[r0 * nh + c0] + (g[r0 * nh + c1] - g[r0 * nh + c0]) * fx;
                let b = g[r1 * nh + c0] + (g[r1 * nh + c1] - g[r1 * nh + c0]) * fx;
                row[x] *= a + (b - a) * fy;
            }
        });
    }
}

/// Demosaics a 2 × 2 Bayer mosaic whose colours (0 red, 1 green, 2 blue) are `cfa`, row by
/// row, starting at the image's top left. Returns RGB, 3 values per pixel.
pub fn demosaic(m: &[f32], w: usize, h: usize, cfa: [u8; 4]) -> Vec<f32> {
    // Reflection about the edge pixel keeps each pixel's position in the 2 × 2 pattern.
    let reflect = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let i = if i < 0 { -i } else { i };
        (if i >= n { 2 * (n - 1) - i } else { i }).clamp(0, n - 1) as usize
    };
    let mut out = vec![0f32; w * h * 3];
    parallel::for_chunks(&mut out, w * 3, |start, row: &mut [f32]| {
        let y = start / (w * 3);
        let rows: [&[f32]; 5] = std::array::from_fn(|k| {
            let r = reflect(y as isize + k as isize - 2, h);
            &m[r * w..(r + 1) * w]
        });
        for x in 0..w {
            let px = |dy: isize, dx: isize| rows[(dy + 2) as usize][reflect(x as isize + dx, w)];
            let c = px(0, 0);
            let colour = cfa[(y % 2) * 2 + x % 2];
            let rgb = if colour == 1 {
                // green site: the other two colours lie along the row and along the column
                let along_row = cfa[(y % 2) * 2 + (x + 1) % 2];
                let row_est = (5.0 * c + 4.0 * (px(0, -1) + px(0, 1))
                    - (px(0, -2) + px(0, 2))
                    - (px(-1, -1) + px(-1, 1) + px(1, -1) + px(1, 1))
                    + 0.5 * (px(-2, 0) + px(2, 0)))
                    / 8.0;
                let col_est = (5.0 * c + 4.0 * (px(-1, 0) + px(1, 0))
                    - (px(-2, 0) + px(2, 0))
                    - (px(-1, -1) + px(-1, 1) + px(1, -1) + px(1, 1))
                    + 0.5 * (px(0, -2) + px(0, 2)))
                    / 8.0;
                if along_row == 0 {
                    [row_est, c, col_est]
                } else {
                    [col_est, c, row_est]
                }
            } else {
                let ring2 = px(-2, 0) + px(2, 0) + px(0, -2) + px(0, 2);
                let green =
                    (4.0 * c + 2.0 * (px(-1, 0) + px(1, 0) + px(0, -1) + px(0, 1)) - ring2) / 8.0;
                let other = (6.0 * c + 2.0 * (px(-1, -1) + px(-1, 1) + px(1, -1) + px(1, 1))
                    - 1.5 * ring2)
                    / 8.0;
                if colour == 0 {
                    [c, green, other]
                } else {
                    [other, green, c]
                }
            };
            row[x * 3..x * 3 + 3].copy_from_slice(&rgb);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRBG: [u8; 4] = [1, 0, 2, 1];

    fn mosaic(w: usize, h: usize, f: impl Fn(usize, usize) -> [f32; 3]) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                f(x, y)[GRBG[(y % 2) * 2 + x % 2] as usize]
            })
            .collect()
    }

    #[test]
    fn flat_colour_comes_back_exactly() {
        let (w, h) = (9, 7);
        let rgb = demosaic(&mosaic(w, h, |_, _| [0.3, 0.5, 0.2]), w, h, GRBG);
        for p in rgb.chunks(3) {
            for (a, b) in p.iter().zip([0.3, 0.5, 0.2]) {
                assert!((a - b).abs() < 1e-6, "{p:?}");
            }
        }
    }

    #[test]
    fn linear_ramps_come_back_exactly_inside() {
        // the kernels are exact on linear gradients, away from the reflected border
        let (w, h) = (16, 12);
        let f = |x: usize, y: usize| {
            let (x, y) = (x as f32, y as f32);
            [0.1 + 0.01 * x, 0.2 + 0.02 * y, 0.3 + 0.005 * (x + y)]
        };
        let rgb = demosaic(&mosaic(w, h, f), w, h, GRBG);
        for y in 2..h - 2 {
            for x in 2..w - 2 {
                let want = f(x, y);
                for c in 0..3 {
                    assert!(
                        (rgb[(y * w + x) * 3 + c] - want[c]).abs() < 1e-5,
                        "{x},{y},{c}"
                    );
                }
            }
        }
    }

    #[test]
    fn gain_map_scales_only_its_site() {
        let mut d = Vec::new();
        for v in [1u32, 0, 4, 6, 0, 1, 2, 2, 2, 2] {
            d.extend(v.to_be_bytes());
        }
        for v in [1.0f64, 1.0, 0.0, 0.0] {
            d.extend(v.to_be_bytes());
        }
        d.extend(1u32.to_be_bytes());
        for g in [2.0f32, 4.0, 2.0, 4.0] {
            d.extend(g.to_bits().to_be_bytes());
        }
        let map = GainMap::parse(&Opcode {
            id: 9,
            flags: 1,
            data: d,
        })
        .unwrap();
        let (w, h) = (6, 4);
        let mut img = vec![1f32; w * h];
        map.apply(&mut img, w, h);
        for y in 0..h {
            for x in 0..w {
                let v = img[y * w + x];
                if y % 2 == 1 && x % 2 == 0 {
                    // grows from 2 to 4 left to right
                    let want = 2.0 + 2.0 * ((x as f32 + 0.5) / w as f32);
                    assert!((v - want).abs() < 1e-5, "{x},{y}: {v}");
                } else {
                    assert_eq!(v, 1.0);
                }
            }
        }
    }
}
