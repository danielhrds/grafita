//! Exposed scene-linear ACEScg to display-encoded sRGB through a film table, in the reference
//! engine's order: halation, highlight compression, table, light colour, finish, grain.

use std::time::{Duration, Instant};

use crate::image::Image;
use crate::lut::Lut3D;
use crate::params::Params;
use crate::{finish, grain, halation, highlights, lights};

fn clip(img: &mut Image) {
    img.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
}

/// Renders `ws`; `timings` receives (stage, elapsed) in order.
pub fn render_timed(
    ws: &Image,
    p: &Params,
    lut: &Lut3D,
    timings: &mut Vec<(&'static str, Duration)>,
) -> Image {
    let mut t = Instant::now();
    let mut lap = |name: &'static str, timings: &mut Vec<_>| {
        timings.push((name, t.elapsed()));
        t = Instant::now();
    };
    let ws = halation::apply(ws, p);
    lap("halation", timings);
    let ws = highlights::compress(&ws, p);
    lap("highlights", timings);
    let mut out = lut.apply(&ws);
    clip(&mut out);
    lap("table", timings);
    let mut out = lights::restore(&out, &ws, p, lut);
    clip(&mut out);
    lap("lights", timings);
    let out = finish::apply(&out, p);
    lap("finish", timings);
    let out = grain::apply(&out, p);
    lap("grain", timings);
    out
}

pub fn render(ws: &Image, p: &Params, lut: &Lut3D) -> Image {
    render_timed(ws, p, lut, &mut Vec::new())
}
