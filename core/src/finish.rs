//! Finishing adjustments on the display-encoded sRGB image, in Oklab (see the reference
//! engine's `render/finish.py`): soften, saturation, highlight warmth, mid-tone darkening and
//! an S curve on lightness around a pivot.

use crate::color::{linear_to_oklab, oklab_to_linear, smoothstep, srgb_eotf, srgb_oetf};
use crate::image::Image;
use crate::parallel::for_chunks;
use crate::params::Params;
use crate::resample::gaussian_blur;

const REFERENCE_SIDE: f64 = 4000.0;
const MID_C: f32 = 2.6;
const MID_B: f32 = 1.8;

fn mid_norm() -> f32 {
    let peak = MID_C as f64 / (MID_C as f64 + MID_B as f64);
    (1.0 / (peak.powf(MID_C as f64) * (1.0 - peak).powf(MID_B as f64))) as f32
}

#[inline(always)]
fn mid_darken_shape(l: f32, norm: f32) -> f32 {
    let t = l.clamp(0.0, 1.0);
    norm * t.powf(MID_C) * (1.0 - t).powf(MID_B)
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

pub fn active(p: &Params) -> bool {
    p.finish_mid_darken > 0.0
        || p.finish_contrast != 0.0
        || p.finish_highlight_warmth != 0.0
        || p.finish_saturation != 1.0
        || p.finish_soften > 0.0
}

pub fn apply(img: &Image, p: &Params) -> Image {
    if !active(p) {
        return img.clone();
    }
    let mut out = img.clone();
    if p.finish_soften > 0.0 {
        let sigma =
            p.finish_soften_radius as f64 * img.width.max(img.height) as f64 / REFERENCE_SIDE;
        if sigma >= 0.3 {
            let blur = gaussian_blur(&img.data, img.width, 3, sigma);
            let s = p.finish_soften;
            for (o, b) in out.data.iter_mut().zip(blur) {
                *o += s * (b - *o);
            }
        }
    }
    let tone = p.finish_mid_darken > 0.0
        || p.finish_contrast != 0.0
        || p.finish_highlight_warmth != 0.0
        || p.finish_saturation != 1.0;
    let norm = mid_norm();
    let k = 2f64.powf(p.finish_contrast as f64 / 2.0) as f32;
    let row = img.width * 3;
    for_chunks(&mut out.data, row, |_, line| {
        for px in line.as_chunks_mut::<3>().0 {
            if tone {
                let lin = px.map(|v| srgb_eotf(v.clamp(0.0, 1.0)));
                let mut lab = linear_to_oklab(lin);
                let l = lab[0];
                if p.finish_saturation != 1.0 {
                    lab[1] *= p.finish_saturation;
                    lab[2] *= p.finish_saturation;
                }
                if p.finish_highlight_warmth != 0.0 {
                    lab[2] += p.finish_highlight_warmth * smoothstep(0.55, 0.85, l);
                }
                if p.finish_mid_darken > 0.0 {
                    lab[0] = l - p.finish_mid_darken * mid_darken_shape(l, norm);
                }
                if p.finish_contrast != 0.0 {
                    lab[0] = s_curve(lab[0], k, p.finish_pivot);
                }
                *px = oklab_to_linear(lab).map(|v| srgb_oetf(v.clamp(0.0, 1.0)));
            }
            *px = px.map(|v| v.clamp(0.0, 1.0));
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!((mid_darken_shape(peak, n) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn neutral_params_return_input() {
        let img = Image::from_vec(4, 3, (0..36).map(|i| i as f32 / 36.0).collect());
        assert_eq!(apply(&img, &Params::default()), img);
    }
}
