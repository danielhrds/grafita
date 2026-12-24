//! Finishing adjustments on the display-encoded sRGB image, in Oklab (see the reference
//! engine's `render/finish.py`): soften, saturation, hue, highlight and shadow colour, mid-tone
//! darkening, shadow opening and an S curve on lightness around a pivot.

use std::sync::LazyLock;

use crate::color::{Curve, eotf, linear_to_oklab, oetf, oklab_to_linear, smoothstep};
use crate::image::Image;
use crate::parallel::update_px;
use crate::params::Params;
use crate::resample::{box_radius, gaussian_blur, gaussian_blur_exact};

/// Oklab chroma from which `finish_shadow_protect` starts sparing a colour, and where it spares
/// it fully: a grey with a tint stays under the first, a tail light or a sign is past the second.
const PROTECT_FROM: f32 = 0.06;
const PROTECT_TO: f32 = 0.14;

pub const REFERENCE_SIDE: f64 = 4000.0;
const MID_C: f32 = 2.6;
const MID_B: f32 = 1.8;
const SH_B: f32 = 3.5;

/// Mid-tone darkening shape over lightness, peaking at 1.
static MID_SHAPE: LazyLock<Curve> = LazyLock::new(|| {
    let norm = mid_norm() as f64;
    Curve::new(|t| norm * t.powf(MID_C as f64) * (1.0 - t).powf(MID_B as f64))
});

/// Shadow opening shape over lightness, L (1 - L)^3.5 scaled to peak at 1 (L 0.22).
#[inline(always)]
fn shadows_shape(l: f32) -> f32 {
    let peak = 1.0 / (1.0 + SH_B);
    let norm = 1.0 / (peak * (1.0 - peak).powf(SH_B));
    let t = l.clamp(0.0, 1.0);
    norm * t * (1.0 - t).powf(SH_B)
}

/// Black and white levels on lightness: blacks add b (1 - L)^3, whites add w L^2; the
/// result is clipped to 0..1, so negative blacks crush the darkest tones to black and positive
/// whites clip the brightest to white.
#[inline(always)]
pub fn levels(l: f32, blacks: f32, whites: f32) -> f32 {
    let t = l.clamp(0.0, 1.0);
    (t + blacks * (1.0 - t).powi(3) + whites * t * t).clamp(0.0, 1.0)
}

fn mid_norm() -> f32 {
    let peak = MID_C as f64 / (MID_C as f64 + MID_B as f64);
    (1.0 / (peak.powf(MID_C as f64) * (1.0 - peak).powf(MID_B as f64))) as f32
}

/// Holds 0, 1 and the pivot; slope k = 2^(contrast / 2) at the pivot.
#[inline(always)]
pub fn s_curve(l: f32, k: f32, p: f32) -> f32 {
    let t = l.clamp(0.0, 1.0);
    if t < p {
        p * (t / p).powf(k)
    } else {
        1.0 - (1.0 - p) * ((1.0 - t) / (1.0 - p)).powf(k)
    }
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
    if let Some(blur) = blur {
        let s = p.finish_soften;
        update_px::<3, _>(px, |i, px| {
            for c in 0..3 {
                px[c] += s * (blur[i * 3 + c] - px[c]);
            }
        });
    }
    if tone_active(p) {
        let (hs, hc) = (p.finish_hue as f64).to_radians().sin_cos();
        let (hs, hc) = (hs as f32, hc as f32);
        let k = 2f64.powf(p.finish_contrast as f64 / 2.0) as f32;
        let mid = (p.finish_mid_darken > 0.0).then(|| &*MID_SHAPE);
        update_px::<3, _>(px, |_, px| {
            let mut lab = linear_to_oklab(px.map(eotf));
            let l = lab[0];
            if p.finish_saturation != 1.0 {
                lab[1] *= p.finish_saturation;
                lab[2] *= p.finish_saturation;
            }
            if p.finish_hue != 0.0 {
                let (a, b) = (lab[1], lab[2]);
                lab[1] = a * hc - b * hs;
                lab[2] = a * hs + b * hc;
            }
            if p.finish_highlight_warmth != 0.0 {
                lab[2] += p.finish_highlight_warmth * smoothstep(0.55, 0.85, l);
            }
            if p.finish_shadow_warmth != 0.0 || p.finish_shadow_tint != 0.0 {
                let reach = p.finish_shadow_reach;
                let mut w = 1.0 - smoothstep(0.1 + (reach - 0.5), reach, l);
                if p.finish_shadow_protect > 0.0 {
                    let c = lab[1].hypot(lab[2]);
                    w *= 1.0 - p.finish_shadow_protect * smoothstep(PROTECT_FROM, PROTECT_TO, c);
                }
                lab[1] += p.finish_shadow_tint * w;
                lab[2] += p.finish_shadow_warmth * w;
            }
            if let Some(mid) = &mid {
                lab[0] = l - p.finish_mid_darken * mid.at(l);
            }
            if p.finish_shadows != 0.0 {
                lab[0] += p.finish_shadows * shadows_shape(lab[0]);
            }
            if p.finish_blacks != 0.0 || p.finish_whites != 0.0 {
                let before = lab[0];
                let after = levels(before, p.finish_blacks, p.finish_whites);
                if after < before && before > 0.0 {
                    lab[1] *= after / before;
                    lab[2] *= after / before;
                }
                lab[0] = after;
            }
            if p.finish_contrast != 0.0 {
                lab[0] = s_curve(lab[0], k, p.finish_pivot);
            }
            *px = oklab_to_linear(lab).map(oetf);
        });
    } else {
        px.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reach takes the shadow colour into the midtones, white stays; protection keeps a red
    /// light's hue while a grey still takes the colour.
    #[test]
    fn shadow_reach_and_protection() {
        let lab = |px: &[f32]| linear_to_oklab([px[0], px[1], px[2]].map(eotf));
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
        for v in [0.0, 0.35, 1.0] {
            assert!((s_curve(v, k, 0.35) - v).abs() < 1e-6);
        }
        assert!(s_curve(0.2, k, 0.35) < 0.2 && s_curve(0.6, k, 0.35) > 0.6);
    }

    #[test]
    fn mid_darken_peaks_at_one() {
        let n = mid_norm();
        let peak = MID_C / (MID_C + MID_B);
        let shape = n * peak.powf(MID_C) * (1.0 - peak).powf(MID_B);
        assert!((shape - 1.0).abs() < 1e-5);
    }

    #[test]
    fn shadows_shape_holds_ends_and_peaks_at_one() {
        assert_eq!(shadows_shape(0.0), 0.0);
        assert_eq!(shadows_shape(1.0), 0.0);
        assert!((shadows_shape(1.0 / 4.5) - 1.0).abs() < 1e-5);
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
        assert_eq!(levels(0.15, -0.4, 0.0), 0.0);
        assert!((levels(0.0, 0.4, 0.0) - 0.4).abs() < 1e-6);
        assert!((levels(1.0, -0.4, 0.0) - 1.0).abs() < 1e-6);
        assert_eq!(levels(0.9, 0.0, 0.3), 1.0);
        assert!((levels(0.0, 0.0, 0.3)).abs() < 1e-6);
        assert!((levels(1.0, 0.0, -0.3) - 0.7).abs() < 1e-6);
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
