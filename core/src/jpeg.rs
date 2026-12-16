//! Baseline JPEG encoder (ITU T.81) with full-resolution colour.
//!
//! The usual encoders keep colour at half resolution (4:2:0). On smooth, dark gradients such as
//! a night sky that drops colour detail the image needs to hide its 8-bit steps, and the steps
//! show as bands of colour; every component here is kept at full resolution (4:4:4). Tables are
//! the standard ones of Annex K, with the quantization tables scaled by quality as libjpeg does,
//! so a given quality compares with other encoders. Each band of 8 rows is entropy coded on its
//! own, between restart markers, so bands are coded in parallel.

use std::io::{self, Write};
use std::sync::Mutex;

use crate::parallel;

/// Annex K.1 quantization tables, natural (row-major) order.
const LUMA_Q: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA_Q: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Natural index of each zigzag position.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Annex K.3 Huffman tables: code counts per length 1..16, then the symbols.
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// Code and length of every symbol of a table.
struct Huffman {
    code: [u16; 256],
    len: [u8; 256],
}

impl Huffman {
    fn new(bits: &[u8; 16], vals: &[u8]) -> Self {
        let mut h = Huffman { code: [0; 256], len: [0; 256] };
        let (mut code, mut k) = (0u16, 0);
        for (l, &n) in bits.iter().enumerate() {
            for _ in 0..n {
                h.code[vals[k] as usize] = code;
                h.len[vals[k] as usize] = l as u8 + 1;
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        h
    }
}

/// Quantization table for `quality` (1..100), natural order, as libjpeg scales it.
fn scaled(base: &[u16; 64], quality: u8) -> [u16; 64] {
    let q = quality.clamp(1, 100) as u32;
    let s = if q < 50 { 5000 / q } else { 200 - 2 * q };
    base.map(|b| ((b as u32 * s + 50) / 100).clamp(1, 255) as u16)
}

/// Bits written MSB first, with a 0 byte stuffed after every 0xFF.
struct Bits {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl Bits {
    fn put(&mut self, v: u32, len: u32) {
        if len == 0 {
            return;
        }
        self.acc = (self.acc << len) | (v & ((1 << len) - 1));
        self.n += len;
        while self.n >= 8 {
            let b = (self.acc >> (self.n - 8)) as u8;
            self.out.push(b);
            if b == 0xff {
                self.out.push(0);
            }
            self.n -= 8;
        }
    }

    /// Pads the last byte with 1 bits.
    fn flush(&mut self) {
        if self.n > 0 {
            let pad = 8 - self.n;
            self.put((1 << pad) - 1, pad);
        }
    }
}

/// Bit length of |v| (the coefficient's category) and its bits as written.
fn category(v: i32) -> (u32, u32) {
    let a = v.unsigned_abs();
    let n = 32 - a.leading_zeros();
    (n, if v < 0 { (v - 1) as u32 } else { v as u32 })
}

/// Forward DCT basis with the scale of T.81 A.3.3: m[u][x] = C(u)/2 cos((2x + 1) u pi / 16).
fn basis() -> [[f32; 8]; 8] {
    let mut m = [[0.0; 8]; 8];
    for (u, row) in m.iter_mut().enumerate() {
        let c = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
        for (x, v) in row.iter_mut().enumerate() {
            *v = 0.5 * c * ((2 * x + 1) as f32 * u as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }
    m
}

struct Tables {
    dct: [[f32; 8]; 8],
    /// 1 / quantizer per natural index, luma then chroma
    inv: [[f32; 64]; 2],
    dc: [Huffman; 2],
    ac: [Huffman; 2],
}

/// Codes one 8 x 8 block (level-shifted samples, natural order) and updates the DC predictor.
fn block(t: &Tables, kind: usize, s: &[f32; 64], pred: &mut i32, bits: &mut Bits) {
    let m = &t.dct;
    let mut tmp = [0f32; 64];
    for y in 0..8 {
        for u in 0..8 {
            tmp[y * 8 + u] = (0..8).map(|x| m[u][x] * s[y * 8 + x]).sum();
        }
    }
    let mut q = [0i32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let f: f32 = (0..8).map(|y| m[v][y] * tmp[y * 8 + u]).sum();
            // baseline codes AC values below 2^10 and DC differences below 2^11
            q[v * 8 + u] = ((f * t.inv[kind][v * 8 + u]).round() as i32).clamp(-1023, 1023);
        }
    }
    let (dc, ac) = (&t.dc[kind], &t.ac[kind]);
    let (n, v) = category(q[0] - *pred);
    *pred = q[0];
    bits.put(dc.code[n as usize] as u32, dc.len[n as usize] as u32);
    bits.put(v, n);
    let mut run = 0;
    for &z in &ZIGZAG[1..] {
        let c = q[z];
        if c == 0 {
            run += 1;
            continue;
        }
        while run > 15 {
            bits.put(ac.code[0xf0] as u32, ac.len[0xf0] as u32);
            run -= 16;
        }
        let (n, v) = category(c);
        let sym = (run << 4 | n) as usize;
        bits.put(ac.code[sym] as u32, ac.len[sym] as u32);
        bits.put(v, n);
        run = 0;
    }
    if run > 0 {
        bits.put(ac.code[0] as u32, ac.len[0] as u32);
    }
}

/// Entropy-coded data of the band of rows `8 * band .. 8 * band + 8`.
fn band(t: &Tables, px: &[u8], w: usize, h: usize, stride: usize, bpp: usize, band: usize) -> Vec<u8> {
    let mut bits = Bits { out: Vec::with_capacity(w * 4), acc: 0, n: 0 };
    let mut pred = [0i32; 3];
    let mut ycc = [[0f32; 64]; 3];
    for bx in 0..w.div_ceil(8) {
        for j in 0..8 {
            let y = (band * 8 + j).min(h - 1);
            let row = &px[y * stride..];
            for i in 0..8 {
                let x = (bx * 8 + i).min(w - 1) * bpp;
                let (r, g, b) = (row[x] as f32, row[x + 1] as f32, row[x + 2] as f32);
                let k = j * 8 + i;
                ycc[0][k] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                ycc[1][k] = -0.168_735_9 * r - 0.331_264_1 * g + 0.5 * b;
                ycc[2][k] = 0.5 * r - 0.418_687_6 * g - 0.081_312_4 * b;
            }
        }
        for c in 0..3 {
            block(t, (c > 0) as usize, &ycc[c], &mut pred[c], &mut bits);
        }
    }
    bits.flush();
    bits.out
}

/// 8-bit value of a display-encoded sample in 0..1, with triangular dither of up to
/// `DITHER` levels drawn independently for every pixel `k` and channel `c`.
///
/// Before JPEG compression: a smooth dark gradient rounded to 8 bits is a staircase of flat
/// steps, and the encoder, which keeps flat areas flat, turns them into visible bands, of colour
/// where the channels step at different places. Noise well below the film grain breaks the steps
/// up so that the encoder keeps the gradient instead; the mean of any area is unchanged.
pub fn dithered(v: f32, k: u32, c: u32) -> u8 {
    let h = hash(k.wrapping_mul(3).wrapping_add(c));
    let d = ((h & 0xffff) as f32 + (h >> 16) as f32) / 65535.0 - 1.0;
    (v.clamp(0.0, 1.0) * 255.0 + 0.5 + DITHER * d).clamp(0.0, 255.0) as u8
}

/// Largest dither offset, in 8-bit levels.
pub const DITHER: f32 = 3.0;

/// Integer hash with well mixed bits (lowbias32).
fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Writes `px` (rows of `stride` bytes, `bpp` 3 for RGB or 4 for RGBA, sRGB) as a JPEG of
/// `quality` (1..100) with full-resolution colour.
pub fn encode(
    out: &mut impl Write,
    px: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    bpp: usize,
    quality: u8,
) -> io::Result<()> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidInput, m.to_string());
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return Err(bad("image size out of range"));
    }
    if !(3..=4).contains(&bpp) || stride < width * bpp || px.len() < (height - 1) * stride + width * bpp {
        return Err(bad("pixel buffer too small"));
    }
    let mcus = width.div_ceil(8);
    if mcus > 65535 {
        return Err(bad("image too wide"));
    }
    let q = [scaled(&LUMA_Q, quality), scaled(&CHROMA_Q, quality)];
    let t = Tables {
        dct: basis(),
        inv: q.map(|q| q.map(|v| 1.0 / v as f32)),
        dc: [Huffman::new(&DC_LUMA_BITS, &DC_VALS), Huffman::new(&DC_CHROMA_BITS, &DC_VALS)],
        ac: [
            Huffman::new(&AC_LUMA_BITS, &AC_LUMA_VALS),
            Huffman::new(&AC_CHROMA_BITS, &AC_CHROMA_VALS),
        ],
    };

    let mut head = vec![0xff, 0xd8];
    let mut seg = |marker: u8, body: &[u8]| {
        head.extend([0xff, marker]);
        head.extend(((body.len() + 2) as u16).to_be_bytes());
        head.extend(body);
    };
    seg(0xe0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    let mut dqt = Vec::with_capacity(130);
    for (id, table) in q.iter().enumerate() {
        dqt.push(id as u8);
        dqt.extend(ZIGZAG.map(|z| table[z] as u8));
    }
    seg(0xdb, &dqt);
    let mut sof = vec![8];
    sof.extend((height as u16).to_be_bytes());
    sof.extend((width as u16).to_be_bytes());
    sof.extend([3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1]);
    seg(0xc0, &sof);
    let mut dht = Vec::new();
    for (class_id, bits, vals) in [
        (0x00, &DC_LUMA_BITS, &DC_VALS[..]),
        (0x01, &DC_CHROMA_BITS, &DC_VALS[..]),
        (0x10, &AC_LUMA_BITS, &AC_LUMA_VALS[..]),
        (0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS[..]),
    ] {
        dht.push(class_id);
        dht.extend(bits);
        dht.extend(vals);
    }
    seg(0xc4, &dht);
    seg(0xdd, &(mcus as u16).to_be_bytes());
    seg(0xda, &[3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0]);
    out.write_all(&head)?;

    let bands = height.div_ceil(8);
    let coded: Vec<Mutex<Vec<u8>>> = (0..bands).map(|_| Mutex::new(Vec::new())).collect();
    parallel::run(bands, &|k| {
        *coded[k].lock().unwrap() = band(&t, px, width, height, stride, bpp, k);
    });
    for (k, b) in coded.into_iter().enumerate() {
        if k > 0 {
            out.write_all(&[0xff, 0xd0 + ((k - 1) % 8) as u8])?;
        }
        out.write_all(&b.into_inner().unwrap())?;
    }
    out.write_all(&[0xff, 0xd9])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huffman_codes_are_prefix_free_and_complete_per_length() {
        let h = Huffman::new(&AC_LUMA_BITS, &AC_LUMA_VALS);
        // EOB (0x00) is 1010 and ZRL (0xF0) 11111111001 in Annex K.5
        assert_eq!((h.code[0x00], h.len[0x00]), (0b1010, 4));
        assert_eq!((h.code[0xf0], h.len[0xf0]), (0b111_1111_1001, 11));
        let d = Huffman::new(&DC_LUMA_BITS, &DC_VALS);
        assert_eq!((d.code[0], d.len[0]), (0b00, 2));
        assert_eq!((d.code[11], d.len[11]), (0b1_1111_1110, 9));
    }

    #[test]
    fn quality_scales_like_libjpeg() {
        assert_eq!(scaled(&LUMA_Q, 50), LUMA_Q);
        assert_eq!(scaled(&LUMA_Q, 100), [1; 64]);
        assert_eq!(scaled(&LUMA_Q, 95)[0], 2);
    }

    #[test]
    fn categories_and_bits() {
        // negative values are written as the low `n` bits of v - 1
        let written = |v: i32| {
            let (n, b) = category(v);
            (n, b & ((1 << n) - 1))
        };
        assert_eq!(written(0), (0, 0));
        assert_eq!(written(1), (1, 1));
        assert_eq!(written(-1), (1, 0));
        assert_eq!(written(-3), (2, 0));
        assert_eq!(written(-2), (2, 1));
        assert_eq!(written(5), (3, 5));
    }

    #[test]
    fn writes_markers_and_restarts() {
        let (w, h) = (20, 19);
        let px: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 256) as u8).collect();
        let mut out = Vec::new();
        encode(&mut out, &px, w, h, w * 3, 3, 90).unwrap();
        assert_eq!(&out[..2], &[0xff, 0xd8]);
        assert_eq!(&out[out.len() - 2..], &[0xff, 0xd9]);
        // 3 bands of 8 rows: two restart markers between them
        let rst = out.windows(2).filter(|p| p[0] == 0xff && (0xd0..=0xd7).contains(&p[1])).count();
        assert_eq!(rst, 2);
    }
}
