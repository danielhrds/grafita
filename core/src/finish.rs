//! Finishing adjustments on the display-encoded sRGB image, in Oklab (see the reference
//! engine's `render/finish.py`): soften, saturation, hue, highlight and shadow colour, mid-tone
//! darkening, shadow opening and an S curve on lightness around a pivot.

use crate::color::{eotf4, linear_to_oklab4, oetf4, oklab_to_linear4, smoothstep4};
use crate::image::Image;
use crate::parallel::update_rgb;
use crate::params::Params;
use crate::resample::{box_radius, gaussian_blur, gaussian_blur_exact};
use crate::simd::F4;

/// Oklab chroma from which `finish_shadow_protect` starts sparing a colour, and where it spares
/// it fully: a grey with a tint stays under the first, a tail light or a sign is past the second.
const PROTECT_FROM: f32 = 0.06;
const PROTECT_TO: f32 = 0.14;

pub const REFERENCE_SIDE: f64 = 4000.0;
const MID_C: f32 = 2.6;
const MID_B: f32 = 1.8;
/// [`shadows_shape`] spells this power out as a cube and a square root.
const SH_B: f32 = 3.5;

/// Smallest base given to a power, so that 0 comes out as 0 to any precision that shows.
const TINY: f32 = 1e-20;

/// Mid-tone darkening shape over lightness, peaking at 1 with `norm` from [`mid_norm`].
#[inline(always)]
fn mid_shape(l: F4, norm: f32) -> F4 {
    let t = l.clamp(0.0, 1.0);
    let (lo, hi) = (t.max(TINY).log2(), (1.0 - t).max(TINY).log2());
    norm * (lo * MID_C + hi * MID_B).exp2()
}

/// Shadow opening shape over lightness, L (1 - L)^3.5 scaled to peak at 1 (L 0.22) with `norm`
/// from [`shadows_norm`].
#[inline(always)]
fn shadows_shape(l: F4, norm: f32) -> F4 {
    let t = l.clamp(0.0, 1.0);
    let r = 1.0 - t;
    norm * t * (r * r * r * r.sqrt())
}

fn shadows_norm() -> f32 {
    let peak = 1.0 / (1.0 + SH_B);
    1.0 / (peak * (1.0 - peak).powf(SH_B))
}

/// Black and white levels on lightness: blacks add b (1 - L)^3, whites add w L^2; the
/// result is clipped to 0..1, so negative blacks crush the darkest tones to black and positive
/// whites clip the brightest to white.
#[inline(always)]
fn levels(l: F4, blacks: f32, whites: f32) -> F4 {
    let t = l.clamp(0.0, 1.0);
    let r = 1.0 - t;
    (t + blacks * (r * r * r) + whites * (t * t)).clamp(0.0, 1.0)
}

fn mid_norm() -> f32 {
    let peak = MID_C as f64 / (MID_C as f64 + MID_B as f64);
    (1.0 / (peak.powf(MID_C as f64) * (1.0 - peak).powf(MID_B as f64))) as f32
}

/// Holds 0, 1 and the pivot; slope k = 2^(contrast / 2) at the pivot.
#[inline(always)]
fn s_curve(l: F4, k: f32, p: f32) -> F4 {
    let t = l.clamp(0.0, 1.0);
    let low = t.lt(p);
    // the upper part is the lower one turned about the centre
    let (d, side) = (low.select(t, 1.0 - t), low.select(p, 1.0 - p));
    let v = d.le(TINY).select(0.0, side * (d.max(TINY) / side).powf(k));
    low.select(v, 1.0 - v)
}

fn tone_active(p: &Params) -> bool {
    p.finish_mid_darken > 0.0
        || p.finish_contrast != 0.0
        || p.finish_highlight_warmth != 0.0
        || p.finish_shadow_warmth != 0.0
        || p.finish_shadow_tint != 0.0
        || p.finish_shadows != 0.0
        || p.finish_blacks != 0.0
        || p.finish_whites != 0.0
        || p.finish_hue != 0.0
        || p.finish_saturation != 1.0
}

pub fn active(p: &Params) -> bool {
    tone_active(p) || p.finish_soften > 0.0
}

/// Width (pixels) of the soften blur on a frame of long side `long`, or None when soften is
/// off or the blur too small.
pub fn soften_sigma(p: &Params, long: usize) -> Option<f64> {
    let sigma = p.finish_soften_radius as f64 * long as f64 / REFERENCE_SIDE;
    (p.finish_soften > 0.0 && sigma >= 0.3).then_some(sigma)
}

/// Rows above and below a band that its soften blur reads, on a frame of long side `long`.
pub fn soften_margin(p: &Params, long: usize) -> usize {
    soften_sigma(p, long).map_or(0, |s| 3 * box_radius(s))
}

/// The blur `finish_soften` mixes in, or None when soften is off or the blur too small.
pub fn soften_blur(img: &Image, p: &Params) -> Option<Vec<f32>> {
    soften_sigma(p, img.width.max(img.height)).map(|s| gaussian_blur(&img.data, img.width, 3, s))
}

/// [`soften_blur`] of an image reduced from one whose long side is `full_long`: the blur the
/// full image gets, three box passes of a whole radius, scaled down to this size. The rounding
/// of the radius would otherwise differ between sizes (it reaches 0 on a small preview).
pub fn soften_blur_reduced(img: &Image, p: &Params, full_long: usize) -> Option<Vec<f32>> {
    soften_blur_part(img, p, img.width.max(img.height), full_long)
}

/// [`soften_blur_reduced`] of a part of a frame of long side `long`.
pub fn soften_blur_part(
    img: &Image,
    p: &Params,
    long: usize,
    full_long: usize,
) -> Option<Vec<f32>> {
    if long >= full_long {
        return soften_sigma(p, long).map(|s| gaussian_blur(&img.data, img.width, 3, s));
    }
    let full_sigma = p.finish_soften_radius as f64 * full_long as f64 / REFERENCE_SIDE;
    if p.finish_soften <= 0.0 || full_sigma < 0.3 {
        return None;
    }
    let r = box_radius(full_sigma) as f64;
    let sigma = (r * (r + 1.0)).sqrt() * long as f64 / full_long as f64;
    Some(gaussian_blur_exact(&img.data, img.width, 3, sigma))
}

pub fn apply(img: &Image, p: &Params) -> Image {
    if !active(p) {
        return img.clone();
    }
    let blur = soften_blur(img, p);
    let out = apply_with(img, blur.as_deref(), p);
    if let Some(b) = blur {
        crate::buf::give(b);
    }
    out
}

/// [`apply`] with the soften blur already computed.
pub fn apply_with(img: &Image, blur: Option<&[f32]>, p: &Params) -> Image {
    let mut out = img.clone();
    apply_in_place(&mut out.data, blur, p);
    out
}

/// [`apply_with`] on any run of pixels, with the blur of the same pixels.
pub fn apply_in_place(px: &mut [f32], blur: Option<&[f32]>, p: &Params) {
    if !active(p) {
        return;
    }
    let soft = |i: usize, v: [F4; 3]| match blur {
        Some(blur) => {
            let (b, s) = (F4::px_at(blur, i), p.finish_soften);
            [
                v[0] + s * (b[0] - v[0]),
                v[1] + s * (b[1] - v[1]),
                v[2] + s * (b[2] - v[2]),
            ]
        }
        None => v,
    };
    if tone_active(p) {
        let (hs, hc) = (p.finish_hue as f64).to_radians().sin_cos();
        let (hs, hc) = (hs as f32, hc as f32);
        let k = 2f64.powf(p.finish_contrast as f64 / 2.0) as f32;
        let (mid, open) = (mid_norm(), shadows_norm());
        update_rgb(px, |i, v| {
            let v = soft(i, v);
            let mut lab = linear_to_oklab4([eotf4(v[0]), eotf4(v[1]), eotf4(v[2])]);
            let l = lab[0];
            lab[1] = lab[1] * p.finish_saturation;
            lab[2] = lab[2] * p.finish_saturation;
            if p.finish_hue != 0.0 {
                let (a, b) = (lab[1], lab[2]);
                lab[1] = a * hc - b * hs;
                lab[2] = a * hs + b * hc;
            }
            if p.finish_highlight_warmth != 0.0 {
                lab[2] = lab[2] + p.finish_highlight_warmth * smoothstep4(0.55, 0.85, l);
            }
            if p.finish_shadow_warmth != 0.0 || p.finish_shadow_tint != 0.0 {
                let reach = p.finish_shadow_reach;
                let mut w = 1.0 - smoothstep4(0.1 + (reach - 0.5), reach, l);
                if p.finish_shadow_protect > 0.0 {
                    let c = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
                    let spared = smoothstep4(PROTECT_FROM, PROTECT_TO, c);
                    w = w * (1.0 - p.finish_shadow_protect * spared);
                }
                lab[1] = lab[1] + p.finish_shadow_tint * w;
                lab[2] = lab[2] + p.finish_shadow_warmth * w;
            }
            if p.finish_mid_darken > 0.0 {
                lab[0] = l - p.finish_mid_darken * mid_shape(l, mid);
            }
            if p.finish_shadows != 0.0 {
                lab[0] = lab[0] + p.finish_shadows * shadows_shape(lab[0], open);
            }
            if p.finish_blacks != 0.0 || p.finish_whites != 0.0 {
                let before = lab[0];
                let after = levels(before, p.finish_blacks, p.finish_whites);
                let kept = after.lt(before).select(after / before.max(TINY), 1.0);
                let kept = before.le(0.0).select(1.0, kept);
                lab = [after, lab[1] * kept, lab[2] * kept];
            }
            if p.finish_contrast != 0.0 {
                lab[0] = s_curve(lab[0], k, p.finish_pivot);
            }
            let out = oklab_to_linear4(lab);
            [oetf4(out[0]), oetf4(out[1]), oetf4(out[2])]
        });
    } else {
        update_rgb(px, |i, v| {
            let v = soft(i, v);
            [
                v[0].clamp(0.0, 1.0),
                v[1].clamp(0.0, 1.0),
                v[2].clamp(0.0, 1.0),
            ]
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::{linear_to_oklab, srgb_eotf};

    fn one(f: impl Fn(F4) -> F4, v: f32) -> f32 {
        f(v.into()).array()[0]
    }

    /// Reach takes the shadow colour into the midtones, white stays; protection keeps a red
    /// light's hue while a grey still takes the colour.
    #[test]
    fn shadow_reach_and_protection() {
        let lab = |px: &[f32]| linear_to_oklab([px[0], px[1], px[2]].map(srgb_eotf));
        let hue = |l: [f32; 3]| l[2].atan2(l[1]).to_degrees();
        // a mid grey (L about 0.45), a white (L about 0.86), a red light (C about 0.2)
        let img = Image::from_vec(
            3,
            1,
            vec![0.38, 0.38, 0.38, 0.85, 0.85, 0.85, 0.75, 0.2, 0.15],
        );
        let p = Params {
            finish_shadow_tint: -0.05,
            finish_shadow_warmth: 0.04,
            ..Params::default()
        };
        let near = apply(&img, &p);
        assert!(lab(&near.data[0..3])[1].abs() < 0.002);
        let reach = Params {
            finish_shadow_reach: 0.8,
            ..p.clone()
        };
        let far = apply(&img, &reach);
        assert!(lab(&far.data[0..3])[1] < -0.04);
        let w = lab(&far.data[3..6]);
        assert!(w[1].hypot(w[2]) < 0.002);
        let red = hue(lab(&img.data[6..9]));
        assert!(hue(lab(&far.data[6..9])) - red > 8.0);
        let kept = apply(
            &img,
            &Params {
                finish_shadow_protect: 1.0,
                ..reach
            },
        );
        assert!((hue(lab(&kept.data[6..9])) - red).abs() < 0.5);
        assert!(lab(&kept.data[0..3])[1] < -0.04);
    }

    #[test]
    fn s_curve_holds_ends_and_pivot() {
        let k = 2f32.powf(1.0);
        let at = |v: f32| one(|v| s_curve(v, k, 0.35), v);
        for v in [0.0, 0.35, 1.0] {
            assert!((at(v) - v).abs() < 1e-6);
        }
        assert!(at(0.2) < 0.2 && at(0.6) > 0.6);
    }

    #[test]
    fn mid_darken_peaks_at_one() {
        let n = mid_norm();
        let peak = MID_C / (MID_C + MID_B);
        assert!((one(|v| mid_shape(v, n), peak) - 1.0).abs() < 1e-5);
        assert!(one(|v| mid_shape(v, n), 0.0) < 1e-5 && one(|v| mid_shape(v, n), 1.0) < 1e-5);
    }

    #[test]
    fn shadows_shape_holds_ends_and_peaks_at_one() {
        let at = |v: f32| one(|v| shadows_shape(v, shadows_norm()), v);
        assert_eq!(at(0.0), 0.0);
        assert_eq!(at(1.0), 0.0);
        assert!((at(1.0 / 4.5) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn hue_and_shadows_keep_neutrals_neutral() {
        let img = Image::from_vec(3, 1, vec![0.05, 0.05, 0.05, 0.3, 0.3, 0.3, 0.8, 0.8, 0.8]);
        let mut p = Params::default();
        p.finish_hue = 40.0;
        p.finish_shadows = 0.2;
        let out = apply(&img, &p);
        for px in out.data.chunks(3) {
            assert!(
                (px[0] - px[1]).abs() < 1e-3 && (px[1] - px[2]).abs() < 1e-3,
                "{px:?}"
            );
        }
        assert!(out.data[0] > 0.05, "shadows open");
    }

    #[test]
    fn levels_crush_and_lift_the_ends() {
        let at = |v: f32, blacks: f32, whites: f32| one(|v| levels(v, blacks, whites), v);
        assert_eq!(at(0.15, -0.4, 0.0), 0.0);
        assert!((at(0.0, 0.4, 0.0) - 0.4).abs() < 1e-6);
        assert!((at(1.0, -0.4, 0.0) - 1.0).abs() < 1e-6);
        assert_eq!(at(0.9, 0.0, 0.3), 1.0);
        assert!((at(0.0, 0.0, 0.3)).abs() < 1e-6);
        assert!((at(1.0, 0.0, -0.3) - 0.7).abs() < 1e-6);
    }

    #[test]
    fn crushed_blacks_lose_their_colour() {
        let img = Image::from_vec(1, 1, vec![0.08, 0.03, 0.02]);
        let mut p = Params::default();
        p.finish_blacks = -0.4;
        let out = apply(&img, &p);
        assert!(out.data.iter().all(|v| *v < 1e-3), "{:?}", out.data);
    }

    #[test]
    fn neutral_params_return_input() {
        let img = Image::from_vec(4, 3, (0..36).map(|i| i as f32 / 36.0).collect());
        assert_eq!(apply(&img, &Params::default()), img);
    }
}
