//! Lossless JPEG (ITU-T T.81 process 14, SOF3), as DNG compression 7 stores image data.
//! Restart intervals are decoded in parallel when each covers whole lines.

use std::io;
use std::sync::Mutex;

use crate::parallel;

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("lossless JPEG: {}", msg.into()),
    )
}

const FAST_BITS: u32 = 9;

/// Canonical Huffman table for difference categories.
#[derive(Clone)]
struct Huffman {
    /// (category, code length) for every FAST_BITS-bit prefix; length 0 = longer code
    fast: Vec<(u8, u8)>,
    /// per code length 1..=16: first code, number of codes, index of its first symbol
    first: [u32; 17],
    count: [u32; 17],
    index: [u32; 17],
    symbols: Vec<u8>,
}

impl Huffman {
    fn new(counts: &[u8; 16], symbols: &[u8]) -> io::Result<Self> {
        let mut h = Huffman {
            fast: vec![(0, 0); 1 << FAST_BITS],
            first: [0; 17],
            count: [0; 17],
            index: [0; 17],
            symbols: symbols.to_vec(),
        };
        let (mut code, mut k) = (0u32, 0u32);
        for len in 1..=16 {
            let n = counts[len - 1] as u32;
            h.first[len] = code;
            h.count[len] = n;
            h.index[len] = k;
            for i in 0..n {
                let sym = *symbols
                    .get((k + i) as usize)
                    .ok_or_else(|| bad("short table"))?;
                if len as u32 <= FAST_BITS {
                    let shift = FAST_BITS - len as u32;
                    let base = ((code + i) << shift) as usize;
                    for e in &mut h.fast[base..base + (1 << shift)] {
                        *e = (sym, len as u8);
                    }
                }
            }
            code = (code + n) << 1;
            k += n;
        }
        Ok(h)
    }
}

/// Bits of one restart interval's entropy-coded data, with stuffed zero bytes removed.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Bits {
            data,
            pos: 0,
            acc: 0,
            n: 0,
        }
    }

    #[inline(always)]
    fn fill(&mut self) {
        while self.n <= 56 {
            let mut b = 0u8;
            if self.pos < self.data.len() {
                b = self.data[self.pos];
                self.pos += 1;
                if b == 0xff {
                    // 0xFF 0x00 is a literal 0xFF; the interval ends before any marker
                    self.pos += 1;
                }
            }
            self.acc |= (b as u64) << (56 - self.n);
            self.n += 8;
        }
    }

    #[inline(always)]
    fn peek(&mut self, k: u32) -> u32 {
        if self.n < k {
            self.fill();
        }
        (self.acc >> (64 - k)) as u32
    }

    #[inline(always)]
    fn skip(&mut self, k: u32) {
        self.acc <<= k;
        self.n -= k;
    }

    #[inline(always)]
    fn category(&mut self, h: &Huffman) -> io::Result<u32> {
        let (sym, len) = h.fast[self.peek(FAST_BITS) as usize];
        if len > 0 {
            self.skip(len as u32);
            return Ok(sym as u32);
        }
        let bits = self.peek(16);
        for len in FAST_BITS as usize + 1..=16 {
            let code = bits >> (16 - len);
            let off = code.wrapping_sub(h.first[len]);
            if off < h.count[len] {
                self.skip(len as u32);
                return Ok(h.symbols[(h.index[len] + off) as usize] as u32);
            }
        }
        Err(bad("invalid Huffman code"))
    }

    #[inline(always)]
    fn diff(&mut self, h: &Huffman) -> io::Result<i32> {
        let s = self.category(h)?;
        Ok(match s {
            0 => 0,
            16 => 32768,
            s if s < 16 => {
                let v = self.peek(s) as i32;
                self.skip(s);
                if v < 1 << (s - 1) {
                    v - (1 << s) + 1
                } else {
                    v
                }
            }
            _ => return Err(bad("difference category above 16")),
        })
    }
}

pub struct Frame {
    pub width: usize,
    pub height: usize,
    pub components: usize,
    /// samples, `components` per pixel, row-major
    pub data: Vec<u16>,
}

fn u16_at(d: &[u8], i: usize) -> io::Result<usize> {
    d.get(i..i + 2)
        .map(|b| u16::from_be_bytes([b[0], b[1]]) as usize)
        .ok_or_else(|| bad("truncated"))
}

/// Decodes a lossless JPEG stream.
pub fn decode(d: &[u8]) -> io::Result<Frame> {
    if d.get(..2) != Some(&[0xff, 0xd8]) {
        return Err(bad("no start of image"));
    }
    let mut tables: [Option<Huffman>; 4] = Default::default();
    let (mut precision, mut width, mut height) = (0u32, 0usize, 0usize);
    let mut ids = Vec::new();
    let mut restart = 0usize;
    let mut p = 2;
    let (scan, predictor, point, start) = loop {
        if d.get(p) != Some(&0xff) {
            return Err(bad("marker expected"));
        }
        let m = *d.get(p + 1).ok_or_else(|| bad("truncated"))?;
        if m == 0xff {
            p += 1;
            continue;
        }
        let len = u16_at(d, p + 2)?;
        let seg = d
            .get(p + 4..p + 2 + len)
            .ok_or_else(|| bad("truncated segment"))?;
        match m {
            0xc3 => {
                precision = seg[0] as u32;
                height = u16_at(seg, 1)?;
                width = u16_at(seg, 3)?;
                let n = seg[5] as usize;
                ids = (0..n).map(|i| seg[6 + 3 * i]).collect();
            }
            0xc0..=0xcf if m != 0xc4 && m != 0xc8 && m != 0xcc => {
                return Err(bad(format!("frame type {m:#x} is not lossless")));
            }
            0xc4 => {
                let mut q = 0;
                while q < seg.len() {
                    let id = (seg[q] & 0x0f) as usize;
                    let counts: [u8; 16] = seg
                        .get(q + 1..q + 17)
                        .ok_or_else(|| bad("truncated table"))?
                        .try_into()
                        .unwrap();
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    let syms = seg
                        .get(q + 17..q + 17 + total)
                        .ok_or_else(|| bad("truncated table"))?;
                    *tables.get_mut(id).ok_or_else(|| bad("table id"))? =
                        Some(Huffman::new(&counts, syms)?);
                    q += 17 + total;
                }
            }
            0xdd => restart = u16_at(seg, 0)?,
            0xda => {
                let n = seg[0] as usize;
                let mut scan = Vec::with_capacity(n);
                for i in 0..n {
                    let (c, t) = (seg[1 + 2 * i], (seg[2 + 2 * i] >> 4) as usize);
                    let comp = ids
                        .iter()
                        .position(|&x| x == c)
                        .ok_or_else(|| bad("scan component"))?;
                    let table = tables
                        .get(t)
                        .cloned()
                        .flatten()
                        .ok_or_else(|| bad("missing table"))?;
                    scan.push((comp, table));
                }
                break (
                    scan,
                    seg[1 + 2 * n] as u32,
                    (seg[3 + 2 * n] & 0x0f) as u32,
                    p + 2 + len,
                );
            }
            _ => {}
        }
        p += 2 + len;
    };
    let nc = ids.len();
    if width == 0 || height == 0 || nc == 0 || scan.len() != nc {
        return Err(bad("unsupported frame (one interleaved scan expected)"));
    }
    if !(1..=7).contains(&predictor) || !(2..=16).contains(&precision) || point >= precision {
        return Err(bad("unsupported predictor or precision"));
    }
    if scan.iter().enumerate().any(|(i, (c, _))| *c != i) {
        return Err(bad("components out of order"));
    }
    // Restart intervals of whole lines decode independently.
    let rows_per = if restart == 0 {
        height
    } else if restart.is_multiple_of(width) {
        restart / width
    } else {
        return Err(bad("restart interval is not whole lines"));
    };
    let mut segments = Vec::new();
    let mut s = start;
    let mut i = start;
    let mut ended = false;
    while i + 1 < d.len() {
        if d[i] == 0xff {
            let m = d[i + 1];
            if (0xd0..=0xd7).contains(&m) || m == 0xd9 {
                segments.push(s..i);
                s = i + 2;
                if m == 0xd9 {
                    ended = true;
                    break;
                }
            }
            i += if m == 0 || m == 0xff { 1 } else { 2 };
            continue;
        }
        i += 1;
    }
    if !ended {
        segments.push(s..d.len());
    }
    let intervals = height.div_ceil(rows_per);
    if segments.len() < intervals {
        return Err(bad("fewer restart intervals than lines need"));
    }

    let line = width * nc;
    let mut data = vec![0u16; line * height];
    let failed = Mutex::new(None);
    let initial = 1i32 << (precision - point - 1);
    parallel::for_chunks(&mut data, line * rows_per, |off, out| {
        let k = off / (line * rows_per);
        let mut bits = Bits::new(&d[segments[k].clone()]);
        let rows = out.len() / line;
        let mut run = || -> io::Result<()> {
            for y in 0..rows {
                let (done, row) = out.split_at_mut(y * line);
                let above = (y > 0).then(|| &done[(y - 1) * line..]);
                for x in 0..width {
                    for (c, (_, table)) in scan.iter().enumerate() {
                        let i = x * nc + c;
                        let ra = || row[i - nc] as i32;
                        let pred = match (above, x) {
                            (None, 0) => initial,
                            (None, _) => ra(),
                            (Some(a), 0) => a[i] as i32,
                            (Some(a), _) => {
                                let (rb, rc) = (a[i] as i32, a[i - nc] as i32);
                                match predictor {
                                    1 => ra(),
                                    2 => rb,
                                    3 => rc,
                                    4 => ra() + rb - rc,
                                    5 => ra() + ((rb - rc) >> 1),
                                    6 => rb + ((ra() - rc) >> 1),
                                    _ => (ra() + rb) >> 1,
                                }
                            }
                        };
                        row[i] = (pred + bits.diff(table)?) as u16;
                    }
                }
            }
            Ok(())
        };
        if let Err(e) = run() {
            failed.lock().unwrap().get_or_insert(e);
        }
    });
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    if point > 0 {
        parallel::for_chunks(&mut data, line, |_, r| {
            r.iter_mut().for_each(|v| *v <<= point)
        });
    }
    Ok(Frame {
        width,
        height,
        components: nc,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal encoder: one table with a 5-bit code per category, restarts every `rows` lines.
    fn encode(px: &[u16], w: usize, h: usize, nc: usize, pred: u8, rows: usize) -> Vec<u8> {
        let mut out = vec![0xff, 0xd8];
        let mut seg = |m: u8, body: &[u8]| {
            out.extend([0xff, m]);
            out.extend(((body.len() + 2) as u16).to_be_bytes());
            out.extend(body);
        };
        let mut sof = vec![12];
        sof.extend((h as u16).to_be_bytes());
        sof.extend((w as u16).to_be_bytes());
        sof.push(nc as u8);
        (0..nc).for_each(|c| sof.extend([c as u8, 0x11, 0]));
        seg(0xc3, &sof);
        let mut dht = vec![0u8; 17];
        dht[5] = 17;
        dht.extend(0..17u8);
        seg(0xc4, &dht);
        seg(0xdd, &((rows * w) as u16).to_be_bytes());
        let mut sos = vec![nc as u8];
        (0..nc).for_each(|c| sos.extend([c as u8, 0]));
        sos.extend([pred, 0, 0]);
        seg(0xda, &sos);
        let line = w * nc;
        for (k, start) in (0..h).step_by(rows).enumerate() {
            if k > 0 {
                out.extend([0xff, 0xd0 + (k as u8 - 1) % 8]);
            }
            let mut bw = (0u64, 0u32);
            fn put(bw: &mut (u64, u32), v: u32, bits: u32, out: &mut Vec<u8>) {
                bw.0 = (bw.0 << bits) | v as u64;
                bw.1 += bits;
                while bw.1 >= 8 {
                    let b = (bw.0 >> (bw.1 - 8)) as u8;
                    out.push(b);
                    if b == 0xff {
                        out.push(0);
                    }
                    bw.1 -= 8;
                }
            }
            for y in start..(start + rows).min(h) {
                for x in 0..w {
                    for c in 0..nc {
                        let i = y * line + x * nc + c;
                        let v = |j: usize| px[j] as i32;
                        let p = match (y == start, x) {
                            (true, 0) => 1 << 11,
                            (true, _) => v(i - nc),
                            (false, 0) => v(i - line),
                            _ => {
                                let (a, b, cc) = (v(i - nc), v(i - line), v(i - line - nc));
                                [
                                    a,
                                    b,
                                    cc,
                                    a + b - cc,
                                    a + ((b - cc) >> 1),
                                    b + ((a - cc) >> 1),
                                    (a + b) >> 1,
                                ][pred as usize - 1]
                            }
                        };
                        let d = (px[i] as i32 - p) as i16 as i32;
                        let s = if d == 0 {
                            0
                        } else {
                            32 - d.unsigned_abs().leading_zeros()
                        };
                        put(&mut bw, s, 5, &mut out);
                        if (1..16).contains(&s) {
                            let e = if d < 0 { d + (1 << s) - 1 } else { d };
                            put(&mut bw, e as u32, s, &mut out);
                        }
                    }
                }
            }
            if bw.1 > 0 {
                let n = bw.1;
                put(&mut bw, (1 << (8 - n)) - 1, 8 - n, &mut out);
            }
        }
        out.extend([0xff, 0xd9]);
        out
    }

    #[test]
    fn decodes_every_predictor_with_restarts() {
        let (w, h, nc) = (37, 23, 3);
        let mut s = 1u32;
        let px: Vec<u16> = (0..w * h * nc)
            .map(|i| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                // smooth ramps with noise and a few full-range jumps
                ((i % 97) as u32 * 40 + (s >> 22) + if s.is_multiple_of(53) { 3000 } else { 0 })
                    .min(4095) as u16
            })
            .collect();
        for pred in 1..=7 {
            for rows in [4, h] {
                let f = decode(&encode(&px, w, h, nc, pred, rows)).unwrap();
                assert_eq!((f.width, f.height, f.components), (w, h, nc));
                assert!(f.data == px, "predictor {pred}, {rows} rows per interval");
            }
        }
    }
}
