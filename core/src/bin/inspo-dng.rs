//! Decodes a DNG into the scene-referred frame the film render starts from:
//! inspo-dng IN.dng OUT.npy [PARAMS] [key=value ...]
//! OUT.npy is upright ACEScg with exposure applied; with OUT.npy ending in .raw.npy it holds
//! the cropped integer samples instead.
use std::time::Instant;

use inspo_core::{dng, image::Image, npy, params::Params, scene};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: inspo-dng IN.dng OUT.npy [PARAMS] [key=value ...]");
        std::process::exit(2);
    }
    let mut p = Params::default();
    for a in &args[3..] {
        match a.split_once('=') {
            Some((k, v)) => p.set(k, v.parse().map_err(std::io::Error::other)?)?,
            None => p = Params::parse(&std::fs::read_to_string(a)?)?,
        }
    }
    let t = Instant::now();
    let bytes = std::fs::read(&args[1])?;
    let t_read = ms(t);
    let t = Instant::now();
    let raw = dng::read(&bytes)?;
    let t_decode = ms(t);
    if args[2].ends_with(".raw.npy") {
        let data = raw.data.iter().map(|&v| v as f32).collect();
        return npy::write(&args[2], &Image::from_vec(raw.width, raw.height, data));
    }
    let t = Instant::now();
    let (lin, hot) = scene::camera_linear(&raw, &p);
    let t_lin = ms(t);
    let t = Instant::now();
    let (ws, info) = scene::from_linear(&lin, &raw.md, &p, hot);
    let t_scene = ms(t);
    eprintln!(
        "{}x{}  read {t_read:.0} ms  decode {t_decode:.0} ms  linear {t_lin:.0} ms  colour {t_scene:.0} ms",
        ws.width, ws.height
    );
    eprintln!(
        "cct {:.0} K  duv {:.4}  auto {:+.3} EV  scale {:.4}  hot pixels {}",
        info.camera.cct, info.camera.duv, info.auto_ev, info.exposure_scale, info.hot_pixels
    );
    npy::write(&args[2], &ws)
}
