//! From decoded DNG samples to the scene-referred ACEScg frame the film render starts from:
//! the DNG colour model (camera RGB to XYZ D50, DNG 1.7 chapter 6), white balance, automatic
//! exposure, hot pixel repair for long exposures, and orientation.

#![allow(clippy::needless_range_loop)]

use std::ops::Range;

use crate::{
    dng::{M64, Metadata, Raw},
    image::Image,
    parallel,
    params::Params,
};

const D50_XY: [f64; 2] = [0.3457, 0.3585];

const XYZ_D50_TO_ACESCG: M64 = [
    [
        1.592_616_037_540_229_6,
        -0.351_851_232_229_123_8,
        -0.222_882_682_297_216_06,
    ],
    [
        -0.675_958_396_892_255_9,
        1.639_356_501_502_256_6,
        0.015_109_912_160_560_71,
    ],
    [
        0.019_953_524_116_932_48,
        -0.022_547_150_819_848_98,
        1.215_974_375_529_724_3,
    ],
];

const BRADFORD: M64 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

fn mul(a: &M64, b: &M64) -> M64 {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

fn mulv(a: &M64, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2])
}

fn scale(a: &M64, s: f64) -> M64 {
    a.map(|r| r.map(|v| v * s))
}

fn diag(v: [f64; 3]) -> M64 {
    [[v[0], 0.0, 0.0], [0.0, v[1], 0.0], [0.0, 0.0, v[2]]]
}

const EYE: M64 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn inv(m: &M64) -> M64 {
    let c = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (x, y) = ((j + 1) % 3, (j + 2) % 3);
        m[a][x] * m[b][y] - m[a][y] * m[b][x]
    };
    let det = (0..3).map(|j| m[0][j] * c(0, j)).sum::<f64>();
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[j][i] = c(i, j) / det;
        }
    }
    o
}

fn xy_to_xyz(xy: [f64; 2]) -> [f64; 3] {
    [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]]
}

fn xyz_to_xy(v: [f64; 3]) -> [f64; 2] {
    let s = v[0] + v[1] + v[2];
    [v[0] / s, v[1] / s]
}

fn xy_to_uv(xy: [f64; 2]) -> [f64; 2] {
    let d = -2.0 * xy[0] + 12.0 * xy[1] + 3.0;
    [4.0 * xy[0] / d, 6.0 * xy[1] / d]
}

fn uv_to_xy(uv: [f64; 2]) -> [f64; 2] {
    let d = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
    [3.0 * uv[0] / d, 2.0 * uv[1] / d]
}

/// Bradford chromatic adaptation from one white to another.
fn bradford(src: [f64; 2], dst: [f64; 2]) -> M64 {
    let (s, d) = (
        mulv(&BRADFORD, xy_to_xyz(src)),
        mulv(&BRADFORD, xy_to_xyz(dst)),
    );
    mul(
        &inv(&BRADFORD),
        &mul(&diag([0, 1, 2].map(|i| d[i] / s[i])), &BRADFORD),
    )
}

/// Robertson (1968) isotemperature lines: mired, u, v, slope.
const ROBERTSON: [[f64; 4]; 31] = [
    [0.0, 0.18006, 0.26352, -0.24341],
    [10.0, 0.18066, 0.26589, -0.25479],
    [20.0, 0.18133, 0.26846, -0.26876],
    [30.0, 0.18208, 0.27119, -0.28539],
    [40.0, 0.18293, 0.27407, -0.30470],
    [50.0, 0.18388, 0.27709, -0.32675],
    [60.0, 0.18494, 0.28021, -0.35156],
    [70.0, 0.18611, 0.28342, -0.37915],
    [80.0, 0.18740, 0.28668, -0.40955],
    [90.0, 0.18880, 0.28997, -0.44278],
    [100.0, 0.19032, 0.29326, -0.47888],
    [125.0, 0.19462, 0.30141, -0.58204],
    [150.0, 0.19962, 0.30921, -0.70471],
    [175.0, 0.20525, 0.31647, -0.84901],
    [200.0, 0.21142, 0.32312, -1.0182],
    [225.0, 0.21807, 0.32909, -1.2168],
    [250.0, 0.22511, 0.33439, -1.4512],
    [275.0, 0.23247, 0.33904, -1.7298],
    [300.0, 0.24010, 0.34308, -2.0637],
    [325.0, 0.24792, 0.34655, -2.4681],
    [350.0, 0.25591, 0.34951, -2.9641],
    [375.0, 0.26400, 0.35200, -3.5814],
    [400.0, 0.27218, 0.35407, -4.3633],
    [425.0, 0.28039, 0.35577, -5.3762],
    [450.0, 0.28863, 0.35714, -6.7262],
    [475.0, 0.29685, 0.35823, -8.5955],
    [500.0, 0.30505, 0.35907, -11.324],
    [525.0, 0.31320, 0.35968, -15.628],
    [550.0, 0.32129, 0.36011, -23.325],
    [575.0, 0.32931, 0.36038, -40.770],
    [600.0, 0.33724, 0.36051, -116.45],
];

fn direction(i: usize) -> (f64, f64) {
    let t = ROBERTSON[i][3];
    let len = 1.0f64.hypot(t);
    (1.0 / len, t / len)
}

/// Correlated colour temperature and Duv of a chromaticity (Robertson 1968).
pub fn xy_to_cct(xy: [f64; 2]) -> (f64, f64) {
    let [u, v] = xy_to_uv(xy);
    let dt = |i: usize| {
        let (du, dv) = direction(i);
        -(u - ROBERTSON[i][1]) * dv + (v - ROBERTSON[i][2]) * du
    };
    let i = (1..31).find(|&i| dt(i) <= 0.0).unwrap_or(30);
    let f = if i == 1 {
        0.0
    } else {
        let cur = -dt(i).min(0.0);
        cur / (dt(i - 1) + cur)
    };
    let lerp = |a: f64, b: f64| a * f + b * (1.0 - f);
    let t = 1e6 / lerp(ROBERTSON[i - 1][0], ROBERTSON[i][0]);
    let (ui, vi) = (
        lerp(ROBERTSON[i - 1][1], ROBERTSON[i][1]),
        lerp(ROBERTSON[i - 1][2], ROBERTSON[i][2]),
    );
    let ((du0, dv0), (du1, dv1)) = (direction(i - 1), direction(i));
    let (du, dv) = (lerp(du0, du1), lerp(dv0, dv1));
    let len = du.hypot(dv);
    let duv = (u - ui) * du / len + (v - vi) * dv / len;
    (t, -duv)
}

/// Chromaticity of a white given by correlated colour temperature and Duv (Robertson 1968).
pub fn cct_to_xy(cct: f64, duv: f64) -> [f64; 2] {
    let r = 1e6 / cct;
    let i = (0..30).find(|&i| r < ROBERTSON[i + 1][0]).unwrap_or(29);
    let f = (ROBERTSON[i + 1][0] - r) / (ROBERTSON[i + 1][0] - ROBERTSON[i][0]);
    let lerp = |a: f64, b: f64| a * f + b * (1.0 - f);
    let ((du0, dv0), (du1, dv1)) = (direction(i), direction(i + 1));
    let (du, dv) = (lerp(du0, du1), lerp(dv0, dv1));
    let len = du.hypot(dv);
    uv_to_xy([
        lerp(ROBERTSON[i][1], ROBERTSON[i + 1][1]) - du / len * duv,
        lerp(ROBERTSON[i][2], ROBERTSON[i + 1][2]) - dv / len * duv,
    ])
}

fn illuminant_cct(code: u32) -> Option<f64> {
    Some(match code {
        17 => 2856.0,
        18 => 4874.0,
        19 => 6774.0,
        20 => 5503.0,
        21 => 6504.0,
        22 => 7504.0,
        23 => 5003.0,
        24 => 3200.0,
        _ => return None,
    })
}

/// Camera RGB to XYZ D50 for one image, white-balanced to AsShotNeutral.
#[derive(Clone, Debug)]
pub struct Camera {
    pub matrix: M64,
    pub white_xy: [f64; 2],
    pub cct: f64,
    pub duv: f64,
}

pub fn camera_to_xyz(md: &Metadata) -> Camera {
    let neutral = md.as_shot_neutral;
    let ab = diag(md.analog_balance);
    let [cm1, cm2] = md.color_matrix;
    let cm1 = cm1.expect("ColorMatrix1 is checked when reading");
    let [fm1, fm2] = md.forward_matrix;
    let [cc1, cc2] = md.camera_calibration;
    let cct1 = illuminant_cct(md.calibration_illuminant[0]).unwrap_or(6504.0);
    let cct2 = cm2.and(illuminant_cct(md.calibration_illuminant[1]));

    let weight = |cct: f64| match cct2 {
        None => 1.0,
        Some(c2) => {
            let (lo, hi) = (cct1.min(c2), cct1.max(c2));
            let t = cct.clamp(lo, hi);
            let w_hi = (1.0 / t - 1.0 / lo) / (1.0 / hi - 1.0 / lo);
            if cct1 == hi { w_hi } else { 1.0 - w_hi }
        }
    };
    let lerp = |a: &M64, b: Option<&M64>, w: f64| match b {
        None => *a,
        Some(b) => {
            let mut o = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    o[i][j] = w * a[i][j] + (1.0 - w) * b[i][j];
                }
            }
            o
        }
    };
    let cc = |w: f64| lerp(&cc1.unwrap_or(EYE), Some(&cc2.unwrap_or(EYE)), w);
    let xyz_to_camera = |w: f64| mul(&ab, &mul(&cc(w), &lerp(&cm1, cm2.as_ref(), w)));

    let mut xy = D50_XY;
    for _ in 0..50 {
        let w = weight(xy_to_cct(xy).0);
        let new = xyz_to_xy(mulv(&inv(&xyz_to_camera(w)), neutral));
        let done = (new[0] - xy[0]).abs().max((new[1] - xy[1]).abs()) < 1e-7;
        xy = new;
        if done {
            break;
        }
    }
    let (cct, duv) = xy_to_cct(xy);
    let w = weight(cct);
    let matrix = match fm1 {
        Some(fm1) => {
            let fm = lerp(&fm1, fm2.as_ref(), w);
            let abcc_inv = inv(&mul(&ab, &cc(w)));
            let r = mulv(&abcc_inv, neutral);
            mul(&fm, &mul(&diag(r.map(|v| 1.0 / v)), &abcc_inv))
        }
        None => {
            let m = mul(&bradford(xy, D50_XY), &inv(&xyz_to_camera(w)));
            let y = mulv(&m, neutral)[1];
            scale(&m, 1.0 / y)
        }
    };
    Camera {
        matrix,
        white_xy: xy,
        cct,
        duv,
    }
}

const TEMPERATURE_MIRED: f64 = 100.0;
const TINT_DUV: f64 = 0.02;

/// Moves a white along the Planckian locus (temperature > 0: warmer) and across it
/// (tint > 0: magenta).
fn shift_white(xy: [f64; 2], temperature: f64, tint: f64) -> [f64; 2] {
    if temperature == 0.0 && tint == 0.0 {
        return xy;
    }
    let (cct, duv) = xy_to_cct(xy);
    let cct = 1e6 / (1e6 / cct + TEMPERATURE_MIRED * temperature);
    cct_to_xy(cct, duv - TINT_DUV * tint)
}

/// XYZ D50 -> XYZ D50 white balance: `amount` of the scene light neutralized, then the
/// rendered white shifted by temperature and tint. With `reference`, light of that colour is
/// neutralized instead of the camera's estimate.
fn partial_adaptation(
    white: [f64; 2],
    amount: f64,
    temperature: f64,
    tint: f64,
    reference: Option<[f64; 2]>,
) -> M64 {
    let lerp =
        |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
    let m = match reference {
        Some(r) => {
            let r = lerp(D50_XY, r, amount);
            let m = mul(&bradford(r, D50_XY), &bradford(D50_XY, white));
            mul(
                &bradford(D50_XY, shift_white(D50_XY, temperature, tint)),
                &m,
            )
        }
        None => {
            if amount >= 1.0 && temperature == 0.0 && tint == 0.0 {
                return EYE;
            }
            let target = shift_white(lerp(D50_XY, white, 1.0 - amount), temperature, tint);
            bradford(D50_XY, target)
        }
    };
    let y = mulv(&m, xy_to_xyz(D50_XY))[1];
    scale(&m, 1.0 / y)
}

/// Camera RGB to ACEScg (without exposure).
pub fn camera_to_acescg(md: &Metadata, p: &Params) -> (M64, Camera) {
    let cam = camera_to_xyz(md);
    let reference = (p.wb_fixed_kelvin > 0.0).then(|| {
        cct_to_xy(
            (p.wb_fixed_kelvin as f64).max(2000.0),
            p.wb_fixed_duv as f64,
        )
    });
    let wb = partial_adaptation(
        cam.white_xy,
        p.wb_adaptation as f64,
        p.wb_temperature as f64,
        p.wb_tint as f64,
        reference,
    );
    (mul(&XYZ_D50_TO_ACESCG, &mul(&wb, &cam.matrix)), cam)
}

/// Box average over factor x factor blocks of a 3-channel image.
pub fn bin_pixels(img: &Image, factor: usize) -> Image {
    if factor <= 1 {
        return img.clone();
    }
    let data = bin_rows(&img.data, img.width, img.height, factor);
    Image::from_vec(img.width / factor, img.height / factor, data)
}

/// [`bin_pixels`] of the `sw` x `sh` frame `src`.
fn bin_rows(src: &[f32], sw: usize, sh: usize, factor: usize) -> Vec<f32> {
    if factor <= 1 {
        return src.to_vec();
    }
    let (w, h) = (sw / factor, sh / factor);
    let mut out = vec![0f32; w * h * 3];
    let n = (factor * factor) as f64;
    parallel::for_chunks(&mut out, w * 3, |start, row: &mut [f32]| {
        let y = start / (w * 3);
        for (x, o) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let mut s = [0f64; 3];
            for dy in 0..factor {
                let r = ((y * factor + dy) * sw + x * factor) * 3;
                for px in src[r..r + factor * 3].as_chunks::<3>().0 {
                    for c in 0..3 {
                        s[c] += px[c] as f64;
                    }
                }
            }
            for c in 0..3 {
                o[c] = (s[c] / n) as f32;
            }
        }
    });
    out
}

const STAT_WIDTH: usize = 1000;

fn percentile(sorted: &[f32], q: f64) -> f64 {
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let (i, f) = (pos.floor() as usize, pos.fract());
    let a = sorted[i] as f64;
    let b = sorted[(i + 1).min(sorted.len() - 1)] as f64;
    a + (b - a) * f
}

/// The brightness of a frame that the automatic exposure aims from: mean log2 luminance and
/// log2 of the 99th percentile. No parameter changes them, so they are measured once per photo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExposureStats {
    pub log_avg: f64,
    pub high: f64,
}

impl ExposureStats {
    /// Exposure correction in EV on top of BaselineExposure.
    /// The correction the scene asks for, before the `auto_max_*` limits and the strength.
    pub fn auto_wanted(&self, p: &Params) -> f64 {
        let hw = p.auto_highlight_weight as f64;
        let anchor = 2f64.powf((1.0 - hw) * self.log_avg + hw * self.high);
        (p.auto_key as f64 / anchor).log2()
    }

    /// Whether [`auto_ev`](Self::auto_ev) is held back by `auto_max_boost_ev` or `auto_max_cut_ev`.
    pub fn auto_limited(&self, p: &Params) -> bool {
        let raw = self.auto_wanted(p);
        p.auto_exposure > 0.0
            && (raw > p.auto_max_boost_ev as f64 || raw < -(p.auto_max_cut_ev as f64))
    }

    pub fn auto_ev(&self, p: &Params) -> f64 {
        if p.auto_exposure == 0.0 {
            return 0.0;
        }
        let raw = self.auto_wanted(p);
        raw.clamp(-(p.auto_max_cut_ev as f64), p.auto_max_boost_ev as f64) * p.auto_exposure as f64
    }
}

/// Exposure correction in EV on top of BaselineExposure (already scaled by its strength).
pub fn auto_exposure(lin: &Image, y_row: [f64; 3], baseline: f64, p: &Params) -> f64 {
    if p.auto_exposure == 0.0 {
        return 0.0;
    }
    exposure_stats(lin, y_row, baseline).auto_ev(p)
}

pub fn exposure_stats(lin: &Image, y_row: [f64; 3], baseline: f64) -> ExposureStats {
    let small = bin_pixels(lin, (lin.width / STAT_WIDTH).max(1));
    stats_of_small(&small, y_row, baseline)
}

/// [`exposure_stats`] of a `w` x `h` frame read a band of rows at a time from `rows`.
fn exposure_stats_rows(
    w: usize,
    h: usize,
    rows: &dyn Fn(usize, usize) -> Vec<f32>,
    y_row: [f64; 3],
    baseline: f64,
) -> ExposureStats {
    let mut g = ExposureGather::new(w, h);
    let band = g.band();
    for y0 in (0..h).step_by(band) {
        let part = rows(y0, (y0 + band).min(h));
        g.add(&part);
        crate::buf::give(part);
    }
    g.finish(y_row, baseline)
}

/// [`exposure_stats`] fed the frame's rows in order, in bands of a multiple of
/// [`band`](Self::band) rows (the last one may be shorter).
pub struct ExposureGather {
    w: usize,
    h: usize,
    factor: usize,
    seen: usize,
    small: Vec<f32>,
}

impl ExposureGather {
    pub fn new(w: usize, h: usize) -> Self {
        let factor = (w / STAT_WIDTH).max(1);
        ExposureGather {
            w,
            h,
            factor,
            seen: 0,
            small: Vec::with_capacity(w / factor * (h / factor) * 3),
        }
    }

    /// Bands of a multiple of this many rows keep the bins whole.
    pub fn band(&self) -> usize {
        self.factor * (256 / self.factor).max(1)
    }

    pub fn add(&mut self, rows: &[f32]) {
        let n = rows.len() / (self.w * 3);
        let y0 = self.seen;
        self.seen += n;
        // bins never straddle bands, so the bands give the frame's bins
        let used = (self.h / self.factor * self.factor).min(y0 + n);
        if used <= y0 {
            return;
        }
        let part = &rows[..(used - y0) * self.w * 3];
        self.small
            .extend_from_slice(&bin_rows(part, self.w, used - y0, self.factor));
    }

    pub fn finish(self, y_row: [f64; 3], baseline: f64) -> ExposureStats {
        let (sw, sh) = (self.w / self.factor, self.h / self.factor);
        stats_of_small(&Image::from_vec(sw, sh, self.small), y_row, baseline)
    }
}

fn stats_of_small(small: &Image, y_row: [f64; 3], baseline: f64) -> ExposureStats {
    let yr = y_row.map(|v| v as f32);
    let b = baseline as f32;
    let mut y: Vec<f32> = small
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| ((c[0] * yr[0] + c[1] * yr[1] + c[2] * yr[2]) * b).max(1e-7))
        .collect();
    let log_avg = y.iter().map(|&v| v.log2() as f64).sum::<f64>() / y.len() as f64;
    y.sort_unstable_by(f32::total_cmp);
    let high = percentile(&y, 99.0).log2();
    ExposureStats { log_avg, high }
}

fn median(v: &mut [f32]) -> f32 {
    let n = v.len();
    let (_, &mut hi, _) = v.select_nth_unstable_by(n / 2, f32::total_cmp);
    if n % 2 == 1 {
        return hi;
    }
    let lo = v[..n / 2].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (lo + hi) / 2.0
}

mod hot {
    use super::*;

    const BLOCK: usize = 4;
    const RING: isize = 4;
    const PATCH: isize = 2;
    const ISOLATION: f32 = 0.5;
    pub const MAX_PASSES: usize = 4;
    const RING_OFFSETS: [(isize, isize); 8] = [
        (-RING, -RING),
        (-RING, 0),
        (-RING, RING),
        (0, -RING),
        (0, RING),
        (RING, -RING),
        (RING, 0),
        (RING, RING),
    ];

    /// Robust per-pixel noise of the green plane, from horizontal second differences.
    fn noise_sigma(img: &Image) -> f64 {
        let w = img.width;
        let g = |y: usize, x: usize| img.data[(y * w + x) * 3 + 1];
        let mut d = Vec::new();
        for y in (0..img.height).step_by(16) {
            for x in 1..w - 1 {
                d.push(g(y, x) - 0.5 * (g(y, x - 1) + g(y, x + 1)));
            }
        }
        let m = median(&mut d.clone());
        let mut a: Vec<f32> = d.iter().map(|v| (v - m).abs()).collect();
        1.4826 * median(&mut a) as f64 / 1.5f64.sqrt()
    }

    fn block_background(img: &Image) -> (usize, usize, Vec<f32>) {
        let (hb, wb) = (img.height / BLOCK, img.width / BLOCK);
        let w = img.width;
        let mut blocks = vec![0f32; hb * wb];
        for by in 0..hb {
            for bx in 0..wb {
                let mut s = 0f32;
                for dy in 0..BLOCK {
                    for dx in 0..BLOCK {
                        s += img.data[((by * BLOCK + dy) * w + bx * BLOCK + dx) * 3 + 1];
                    }
                }
                blocks[by * wb + bx] = s / (BLOCK * BLOCK) as f32;
            }
        }
        let mut out = blocks.clone();
        for by in 0..hb {
            for bx in 0..wb {
                let mut m = out[by * wb + bx];
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let y = (by as isize + dy).clamp(0, hb as isize - 1) as usize;
                        let x = (bx as isize + dx).clamp(0, wb as isize - 1) as usize;
                        m = m.min(blocks[y * wb + x]);
                    }
                }
                out[by * wb + bx] = m;
            }
        }
        (hb, wb, out)
    }

    /// Spot centres (row, column), row-major.
    fn find(img: &Image, sigma: f32, ratio: f32) -> Vec<(usize, usize)> {
        let (w, h) = (img.width, img.height);
        let g = |y: usize, x: usize| img.data[(y * w + x) * 3 + 1];
        let noise = noise_sigma(img).max(1e-6);
        let sn = (sigma as f64 * noise) as f32;
        let noise32 = noise as f32;
        let (hb, wb, bg) = block_background(img);
        let mut out = Vec::new();
        for y in 0..hb * BLOCK {
            for x in 0..wb * BLOCK {
                let b = bg[(y / BLOCK) * wb + x / BLOCK];
                let v = g(y, x);
                if !(v > ratio * b.max(noise32) && v - b > sn) {
                    continue;
                }
                let r = RING as usize;
                if y < r || y >= h - r || x < r || x >= w - r {
                    continue;
                }
                let at = |dy: isize, dx: isize| {
                    g((y as isize + dy) as usize, (x as isize + dx) as usize)
                };
                let mut s = RING_OFFSETS.map(|(dy, dx)| at(dy, dx));
                let smax = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ring = median(&mut s);
                let mut ok = v - ring > sn && v > ratio * ring.max(noise32) && smax < ISOLATION * v;
                for dy in -PATCH..=PATCH {
                    for dx in -PATCH..=PATCH {
                        ok &= v >= at(dy, dx);
                    }
                }
                if ok {
                    out.push((y, x));
                }
            }
        }
        out
    }

    /// Repairs `img` in place; returns the number of spots replaced.
    pub fn remove(img: &mut Image, sigma: f32, ratio: f32) -> usize {
        let w = img.width;
        let mut total = 0;
        for _ in 0..MAX_PASSES {
            let spots = find(img, sigma, ratio);
            if spots.is_empty() {
                break;
            }
            let rings: Vec<[f32; 3]> = spots
                .iter()
                .map(|&(y, x)| {
                    [0, 1, 2].map(|c| {
                        let mut s = RING_OFFSETS.map(|(dy, dx)| {
                            let (yy, xx) = ((y as isize + dy) as usize, (x as isize + dx) as usize);
                            img.data[(yy * w + xx) * 3 + c]
                        });
                        median(&mut s)
                    })
                })
                .collect();
            for dy in -PATCH..=PATCH {
                for dx in -PATCH..=PATCH {
                    for (&(y, x), ring) in spots.iter().zip(&rings) {
                        let (yy, xx) = ((y as isize + dy) as usize, (x as isize + dx) as usize);
                        img.data[(yy * w + xx) * 3..][..3].copy_from_slice(ring);
                    }
                }
            }
            total += spots.len();
        }
        total
    }
}

/// Orientation tag to (quarter turns counter-clockwise, mirror first).
fn orientation_steps(o: u32) -> (usize, bool) {
    match o {
        2 => (0, true),
        3 => (2, false),
        4 => (2, true),
        5 => (1, true),
        6 => (3, false),
        7 => (3, true),
        8 => (1, false),
        _ => (0, false),
    }
}

/// Where the pixel (`x`, `y`) of the upright frame lies in the `w` x `h` source, for the steps
/// of [`orientation_steps`].
#[inline(always)]
fn source_pixel(
    (k, flip): (usize, bool),
    w: usize,
    h: usize,
    x: usize,
    y: usize,
) -> (usize, usize) {
    let (sy, sx) = match k {
        1 => (x, w - 1 - y),
        2 => (h - 1 - y, w - 1 - x),
        3 => (h - 1 - x, y),
        _ => (y, x),
    };
    (if flip { w - 1 - sx } else { sx }, sy)
}

/// The columns and rows of a `w` x `h` source that hold columns `x` and rows `y` of the frame
/// once turned upright.
pub fn source_part(
    orientation: u32,
    (w, h): (usize, usize),
    x: Range<usize>,
    y: Range<usize>,
) -> (Range<usize>, Range<usize>) {
    let steps = orientation_steps(orientation);
    let a = source_pixel(steps, w, h, x.start, y.start);
    let b = source_pixel(steps, w, h, x.end - 1, y.end - 1);
    (
        a.0.min(b.0)..a.0.max(b.0) + 1,
        a.1.min(b.1)..a.1.max(b.1) + 1,
    )
}

/// Applies `m` to every pixel and turns the frame upright in the same pass.
pub fn apply_matrix_oriented(img: &Image, m: &M64, orientation: u32) -> Image {
    let (ow, oh) = oriented_size(img, orientation);
    Image::from_vec(
        ow,
        oh,
        apply_matrix_oriented_rows(img, m, orientation, 0, oh),
    )
}

/// Width and height of `img` once turned upright.
pub fn oriented_size(img: &Image, orientation: u32) -> (usize, usize) {
    let (k, _) = orientation_steps(orientation);
    if k % 2 == 1 {
        (img.height, img.width)
    } else {
        (img.width, img.height)
    }
}

/// Rows `y0..y1` of [`apply_matrix_oriented`], without the rest of the frame.
pub fn apply_matrix_oriented_rows(
    img: &Image,
    m: &M64,
    orientation: u32,
    y0: usize,
    y1: usize,
) -> Vec<f32> {
    let (w, src) = (img.width, &img.data);
    oriented_rows_with(img.width, img.height, m, orientation, y0, y1, |sx, sy| {
        src[(sy * w + sx) * 3..][..3].try_into().unwrap()
    })
}

/// Upright rows `y0..y1` of a `w` x `h` frame whose pixel at (x, y) is `px(x, y)`, through `m`.
fn oriented_rows_with<F: Fn(usize, usize) -> [f32; 3] + Sync>(
    w: usize,
    h: usize,
    m: &M64,
    orientation: u32,
    y0: usize,
    y1: usize,
    px: F,
) -> Vec<f32> {
    let steps = orientation_steps(orientation);
    let ow = if steps.0 % 2 == 1 { h } else { w };
    let m32 = m.map(|r| r.map(|v| v as f32));
    let mut out = crate::buf::take(ow * (y1 - y0) * 3);
    parallel::for_chunks(&mut out, ow * 3, |start, row: &mut [f32]| {
        let y = y0 + start / (ow * 3);
        for (x, o) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let (sx, sy) = source_pixel(steps, w, h, x, y);
            let p = px(sx, sy);
            for c in 0..3 {
                o[c] = p[0] * m32[c][0] + p[1] * m32[c][1] + p[2] * m32[c][2];
            }
        }
    });
    out
}

/// What went into a scene frame, for display and debugging.
#[derive(Clone, Debug)]
pub struct Info {
    pub camera: Camera,
    pub auto_ev: f64,
    pub exposure_scale: f64,
    pub hot_pixels: usize,
}

fn repairs_hot_pixels(raw: &Raw, p: &Params) -> bool {
    p.hot_pixel_sigma > 0.0
        && raw.md.exposure_time.unwrap_or(0.0) >= p.hot_pixel_min_exposure_s as f64
}

/// Camera RGB normalized, with hot pixels repaired on long exposures.
pub fn camera_linear(raw: &Raw, p: &Params) -> (Image, usize) {
    let mut lin = raw.linear();
    let mut hot = 0;
    if repairs_hot_pixels(raw, p) {
        hot = hot::remove(&mut lin, p.hot_pixel_sigma, p.hot_pixel_ratio);
    }
    (lin, hot)
}

/// [`camera_linear`] held as the decoded integers, half the size of the float frame, and made
/// float a band of rows at a time when read; or as the float frame itself when hot pixels were
/// looked for in it. Both read back the values of [`camera_linear`].
pub enum Linear {
    Raw(Raw),
    Image(Image),
}

impl Linear {
    pub fn new(raw: Raw, p: &Params) -> (Self, usize) {
        if repairs_hot_pixels(&raw, p) {
            let (lin, hot) = camera_linear(&raw, p);
            (Linear::Image(lin), hot)
        } else {
            (Linear::Raw(raw), 0)
        }
    }

    pub fn width(&self) -> usize {
        match self {
            Linear::Raw(r) => r.width,
            Linear::Image(i) => i.width,
        }
    }

    pub fn height(&self) -> usize {
        match self {
            Linear::Raw(r) => r.height,
            Linear::Image(i) => i.height,
        }
    }

    /// Rows `y0..y1`.
    pub fn rows(&self, y0: usize, y1: usize) -> Vec<f32> {
        match self {
            Linear::Raw(r) => r.linear_rows(y0, y1),
            Linear::Image(i) => crate::buf::copy(&i.data[y0 * i.width * 3..y1 * i.width * 3]),
        }
    }

    /// Columns `x` and rows `y`.
    pub fn part(&self, x: Range<usize>, y: Range<usize>) -> Vec<f32> {
        match self {
            Linear::Raw(r) => r.linear_part(x, y),
            Linear::Image(i) => std::mem::take(&mut i.part(x, y).data),
        }
    }

    /// Width and height once turned upright.
    pub fn oriented_size(&self, orientation: u32) -> (usize, usize) {
        let (k, _) = orientation_steps(orientation);
        let (w, h) = (self.width(), self.height());
        if k % 2 == 1 { (h, w) } else { (w, h) }
    }

    /// Rows `y0..y1` of [`apply_matrix_oriented`] of this frame.
    pub fn oriented_rows(&self, m: &M64, orientation: u32, y0: usize, y1: usize) -> Vec<f32> {
        match self {
            Linear::Image(img) => apply_matrix_oriented_rows(img, m, orientation, y0, y1),
            Linear::Raw(r) => {
                let (levels, w, data) = (r.levels(), r.width, &r.data);
                oriented_rows_with(w, r.height, m, orientation, y0, y1, |sx, sy| {
                    levels.pixel(&data[(sy * w + sx) * 3..][..3], sx, sy)
                })
            }
        }
    }
}

/// [`measure_exposure_rows`] and [`pipeline::downscale`](crate::pipeline::downscale) of `lin`
/// to each long side in `sizes`, reading the frame once.
pub fn measure_and_downscale(
    lin: &Linear,
    md: &Metadata,
    sizes: &[usize],
) -> (ExposureStats, Vec<Image>) {
    let (w, h) = (lin.width(), lin.height());
    let mut g = ExposureGather::new(w, h);
    let mut views: Vec<_> = sizes
        .iter()
        .map(|&s| crate::pipeline::Downscaler::new(w, h, s))
        .collect();
    let band = g.band();
    for y0 in (0..h).step_by(band) {
        let rows = lin.rows(y0, (y0 + band).min(h));
        g.add(&rows);
        for d in views.iter_mut().flatten() {
            d.add(&rows);
        }
        crate::buf::give(rows);
    }
    let camera = camera_to_xyz(md);
    let stats = g.finish(camera.matrix[1], 2f64.powf(md.baseline_exposure));
    let images = views
        .into_iter()
        .map(|d| match d {
            Some(d) => d.finish(),
            None => Image::from_vec(w, h, lin.rows(0, h)),
        })
        .collect();
    (stats, images)
}

/// Columns `x` and rows `y` of `lin` reduced to `size` (see
/// [`pipeline::downscale`](crate::pipeline::downscale)), from only the pixels they are made of.
pub fn reduced_part(lin: &Linear, size: (usize, usize), x: Range<usize>, y: Range<usize>) -> Image {
    let (w, h) = (lin.width(), lin.height());
    if size == (w, h) {
        return Image::from_vec(x.len(), y.len(), lin.part(x, y));
    }
    let (mut d, sx, sy) = crate::pipeline::Downscaler::part((w, h), size, x, y);
    for y0 in sy.clone().step_by(256) {
        let rows = lin.part(sx.clone(), y0..(y0 + 256).min(sy.end));
        d.add(&rows);
        crate::buf::give(rows);
    }
    d.finish()
}

/// [`measure_exposure`] of a [`Linear`] frame.
pub fn measure_exposure_rows(lin: &Linear, md: &Metadata) -> ExposureStats {
    let camera = camera_to_xyz(md);
    exposure_stats_rows(
        lin.width(),
        lin.height(),
        &|y0, y1| lin.rows(y0, y1),
        camera.matrix[1],
        2f64.powf(md.baseline_exposure),
    )
}

/// Scene-referred ACEScg with exposure applied, upright.
pub fn scene_linear(raw: &Raw, p: &Params) -> (Image, Info) {
    let (lin, hot_pixels) = camera_linear(raw, p);
    from_linear(&lin, &raw.md, p, hot_pixels)
}

/// Automatic exposure of a normalized frame, in EV. Depends only on the frame and the
/// `auto_*` parameters, so it can be kept while white balance and exposure sliders move.
pub fn auto_ev(lin: &Image, md: &Metadata, p: &Params) -> f64 {
    let camera = camera_to_xyz(md);
    auto_exposure(lin, camera.matrix[1], 2f64.powf(md.baseline_exposure), p)
}

/// What [`auto_ev`] measures in the frame, for computing it again as `auto_*` parameters move.
pub fn measure_exposure(lin: &Image, md: &Metadata) -> ExposureStats {
    let camera = camera_to_xyz(md);
    exposure_stats(lin, camera.matrix[1], 2f64.powf(md.baseline_exposure))
}

/// Camera RGB to exposed ACEScg, given the automatic exposure; also returns the gain.
pub fn scene_matrix(md: &Metadata, p: &Params, auto_ev: f64) -> (M64, Camera, f64) {
    let (m, camera) = camera_to_acescg(md, p);
    let gain = 2f64.powf(md.baseline_exposure) * 2f64.powf(auto_ev + p.exposure_ev as f64);
    (scale(&m, gain), camera, gain)
}

/// The colour and exposure part of `scene_linear`, for a frame already normalized.
pub fn from_linear(lin: &Image, md: &Metadata, p: &Params, hot_pixels: usize) -> (Image, Info) {
    let auto_ev = auto_ev(lin, md, p);
    let (m, camera, exposure_scale) = scene_matrix(md, p, auto_ev);
    let ws = apply_matrix_oriented(lin, &m, md.orientation);
    (
        ws,
        Info {
            camera,
            auto_ev,
            exposure_scale,
            hot_pixels,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn test_raw(w: usize, h: usize) -> Raw {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let data = (0..w * h * 3)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 17_000) as u16
            })
            .collect();
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        Raw {
            md: Metadata {
                make: String::new(),
                model: String::new(),
                unique_camera_model: String::new(),
                width: w,
                height: h,
                bits_per_sample: 16,
                compression: 1,
                orientation: 1,
                black_dim: (2, 2),
                black: (0..12).map(|i| 500.0 + 7.0 * i as f64).collect(),
                white: [16_000.0, 16_100.0, 15_900.0],
                as_shot_neutral: [0.5, 1.0, 0.6],
                baseline_exposure: 0.3,
                color_matrix: [Some(id), None],
                forward_matrix: [None, None],
                camera_calibration: [None, None],
                calibration_illuminant: [21, 0],
                analog_balance: [1.0; 3],
                active_area: [0, 0, h, w],
                default_crop: [0, 0, w, h],
                opcodes: Vec::new(),
                iso: None,
                exposure_time: None,
                f_number: None,
                cfa: None,
            },
            width: w,
            height: h,
            data,
        }
    }

    #[test]
    fn integer_frame_reads_as_the_float_frame() {
        let raw = test_raw(2100, 45);
        let p = Params::default();
        let (want, _) = camera_linear(&raw, &p);
        let md = raw.md.clone();
        let (lin, _) = Linear::new(raw, &p);
        assert!(matches!(lin, Linear::Raw(_)));
        assert!(bits(&lin.rows(0, 45), &want.data));
        assert!(bits(
            &lin.rows(17, 30),
            &want.data[17 * 2100 * 3..30 * 2100 * 3]
        ));
        let m = [[0.9, 0.2, -0.1], [0.05, 1.1, -0.15], [0.0, -0.3, 1.3]];
        for o in 1..=8 {
            let (_, oh) = lin.oriented_size(o);
            assert_eq!(lin.oriented_size(o), oriented_size(&want, o));
            assert!(bits(
                &lin.oriented_rows(&m, o, 3, oh - 2),
                &apply_matrix_oriented_rows(&want, &m, o, 3, oh - 2)
            ));
        }
        // a part cut from the frame, reduced or not, is that part of the whole
        for side in [700, 3000] {
            let whole = crate::pipeline::downscale(&want, side);
            let (w, h) = (whole.width, whole.height);
            for (x, y) in [(3..w - 5, 2..h - 1), (0..40, 0..h), (w - 9..w, 4..5)] {
                let got = reduced_part(&lin, (w, h), x.clone(), y.clone());
                assert!(bits(&got.data, &whole.part(x, y).data));
            }
            for o in 1..=8 {
                let up = apply_matrix_oriented(&whole, &m, o);
                let (x, y) = (1..up.width - 2, 3..up.height - 4);
                let (sx, sy) = source_part(o, (w, h), x.clone(), y.clone());
                let got = apply_matrix_oriented(&whole.part(sx, sy), &m, o);
                assert!(bits(&got.data, &up.part(x, y).data));
            }
        }
        let (stats, views) = measure_and_downscale(&lin, &md, &[700, 3000]);
        let ex = measure_exposure(&want, &md);
        assert_eq!(stats.log_avg.to_bits(), ex.log_avg.to_bits());
        assert_eq!(stats.high.to_bits(), ex.high.to_bits());
        for (v, side) in views.iter().zip([700, 3000]) {
            let d = crate::pipeline::downscale(&want, side);
            assert_eq!((v.width, v.height), (d.width, d.height));
            assert!(bits(&v.data, &d.data));
        }
    }

    #[test]
    fn robertson_matches_reference_values() {
        // colour-science doctest values
        let (t, duv) = xy_to_cct(uv_to_xy([0.193741375998230, 0.315221043940594]));
        assert!((t - 6500.0162).abs() < 1e-3 && (duv - 0.0083333289).abs() < 1e-8);
        let uv = xy_to_uv(cct_to_xy(6_500.008_137_819_906, 0.008333331244225));
        assert!((uv[0] - 0.1937413).abs() < 1e-7 && (uv[1] - 0.3152210).abs() < 1e-7);
    }

    #[test]
    fn inverse_and_bradford_identity() {
        let m = [[2.0, 1.0, 0.5], [0.1, 3.0, 0.2], [0.3, 0.4, 1.5]];
        let p = mul(&m, &inv(&m));
        for i in 0..3 {
            for j in 0..3 {
                assert!((p[i][j] - EYE[i][j]).abs() < 1e-12);
            }
        }
        let b = bradford(D50_XY, D50_XY);
        assert!((b[0][0] - 1.0).abs() < 1e-12 && b[0][1].abs() < 1e-12);
    }

    #[test]
    fn measured_exposure_gives_the_same_correction_for_any_auto_parameters() {
        let (w, h) = (300, 200);
        let data = (0..w * h * 3)
            .map(|i| ((i * 7919 % 1000) as f32 / 1000.0).powi(3))
            .collect();
        let lin = Image::from_vec(w, h, data);
        let (y_row, baseline) = ([0.3, 0.6, 0.1], 1.4);
        let stats = exposure_stats(&lin, y_row, baseline);
        let mut p = Params::default();
        for (key, v) in [
            ("auto_key", 0.9),
            ("auto_highlight_weight", 0.2),
            ("auto_max_boost_ev", 0.5),
            ("auto_max_cut_ev", 0.1),
            ("auto_exposure", 0.5),
            ("auto_exposure", 0.0),
        ] {
            p.apply(&format!("{key} = {v}")).unwrap();
            assert_eq!(
                stats.auto_ev(&p),
                auto_exposure(&lin, y_row, baseline, &p),
                "{key}"
            );
        }
    }

    #[test]
    fn orientation_6_turns_clockwise() {
        // 2 x 1 frame: pixel 0 then pixel 1 on one row; after a clockwise turn, column of 2.
        let img = Image::from_vec(2, 1, vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
        let out = apply_matrix_oriented(&img, &EYE, 6);
        assert_eq!((out.width, out.height), (1, 2));
        assert_eq!((out.data[0], out.data[3]), (1.0, 2.0));
    }
}
