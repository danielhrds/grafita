//! Colour constants and per-pixel conversions. Matrices are the float32 values the reference
//! engine derives from colour-science (Bradford adaptation), so both engines round alike; they are
//! written with the digits Python prints for them.
#![allow(clippy::excessive_precision)]

pub type M3 = [[f32; 3]; 3];

pub const SCENE_GREY: f32 = 0.18;

/// ACEScg luminance row.
pub const ACESCG_Y: [f32; 3] = [0.272_228_72, 0.674_081_74, 0.053_689_517];

pub const ACESCG_TO_SRGB: M3 = [
    [1.704_858_7, -0.621_716_02, -0.083_299_37],
    [-0.130_076_83, 1.140_735_7, -0.010_559_802],
    [-0.023_964_074, -0.128_975_51, 1.153_014_1],
];
/// Linear sRGB to Oklab LMS (before the cube root), and back.
pub const SRGB_TO_LMS: M3 = [
    [0.412_173_84, 0.536_297_44, 0.051_463_03],
    [0.211_872_15, 0.680_747_7, 0.107_406_46],
    [0.088_315_41, 0.281_866_3, 0.630_263_45],
];
pub const LMS_TO_SRGB: M3 = [
    [4.076_758_4, -3.307_228, 0.230_721_46],
    [-1.268_181_1, 2.609_293_2, -0.341_112_1],
    [-0.004_098_408, -0.703_503_67, 1.706_860_4],
];
pub const OKLAB_M2: M3 = [
    [0.210_454_26, 0.793_617_8, -0.004_072_047],
    [1.977_998_5, -2.428_592_2, 0.450_593_7],
    [0.025_904_037, 0.782_771_77, -0.808_675_77],
];
pub const OKLAB_M2_INV: M3 = [
    [1.0, 0.396_337_78, 0.215_803_76],
    [1.0, -0.105_561_35, -0.063_854_173],
    [1.0, -0.089_484_185, -1.291_485_5],
];
/// ACEScg straight to Oklab LMS of the sRGB output (scene colour, negatives kept).
pub const ACESCG_TO_LMS_SRGB: M3 = [
    [0.631_704_96, 0.348_881_13, 0.019_340_578],
    [0.270_088_67, 0.630_976_14, 0.099_003_78],
    [0.098_797_34, 0.185_339_33, 0.716_369_5],
];

#[inline(always)]
pub fn mul(m: &M3, v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline(always)]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// IEC 61966-2-1 decoding.
#[inline(always)]
pub fn srgb_eotf(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// IEC 61966-2-1 encoding; input in [0, 1].
#[inline(always)]
pub fn srgb_oetf(x: f32) -> f32 {
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Display-linear sRGB to Oklab; negative channels count as zero.
#[inline(always)]
pub fn linear_to_oklab(lin: [f32; 3]) -> [f32; 3] {
    let l = mul(
        &SRGB_TO_LMS,
        [lin[0].max(0.0), lin[1].max(0.0), lin[2].max(0.0)],
    );
    mul(&OKLAB_M2, [l[0].cbrt(), l[1].cbrt(), l[2].cbrt()])
}

#[inline(always)]
pub fn oklab_to_linear(lab: [f32; 3]) -> [f32; 3] {
    let q = mul(&OKLAB_M2_INV, lab);
    mul(
        &LMS_TO_SRGB,
        [q[0] * q[0] * q[0], q[1] * q[1] * q[1], q[2] * q[2] * q[2]],
    )
}

/// Oklab of scene-linear ACEScg in sRGB primaries, negatives kept (they still have a hue).
#[inline(always)]
pub fn scene_oklab(ws: [f32; 3]) -> [f32; 3] {
    let l = mul(&ACESCG_TO_LMS_SRGB, ws);
    mul(&OKLAB_M2, [l[0].cbrt(), l[1].cbrt(), l[2].cbrt()])
}

#[inline(always)]
pub fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Angle wrapped to (-pi, pi].
#[inline(always)]
pub fn wrap(a: f32) -> f32 {
    let (s, c) = a.sin_cos();
    s.atan2(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_round_trip_and_white() {
        let w = linear_to_oklab([1.0, 1.0, 1.0]);
        assert!((w[0] - 1.0).abs() < 1e-3 && w[1].abs() < 1e-3 && w[2].abs() < 1e-3);
        for v in [[0.2f32, 0.5, 0.9], [0.9, 0.1, 0.05], [0.01, 0.02, 0.5]] {
            let back = oklab_to_linear(linear_to_oklab(v));
            for c in 0..3 {
                assert!((back[c] - v[c]).abs() < 2e-4, "{back:?} vs {v:?}");
            }
        }
    }

    #[test]
    fn transfer_round_trip() {
        for i in 0..=100 {
            let v = i as f32 / 100.0;
            assert!((srgb_oetf(srgb_eotf(v)) - v).abs() < 1e-5);
        }
    }
}
