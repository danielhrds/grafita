//! Renders an exposed scene-linear frame: grafita-render IN.npy TABLE.ilut OUT.npy [PARAMS] [key=value ...]
//! PARAMS is a file of `key = value` lines; later key=value arguments override it.
use std::time::Instant;

use grafita_core::{lut::Lut3D, npy, params::Params, pipeline};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: grafita-render IN.npy TABLE.ilut OUT.npy [PARAMS] [key=value ...]");
        std::process::exit(2);
    }
    let mut text = String::new();
    for a in &args[4..] {
        if a.contains('=') {
            text.push_str(a);
        } else {
            text.push_str(&std::fs::read_to_string(a)?);
        }
        text.push('\n');
    }
    let p = Params::parse(&text)?;
    let img = npy::read(&args[1])?;
    let lut = Lut3D::load(&args[2])?;
    let t = Instant::now();
    let mut timings = Vec::new();
    let out = pipeline::render_timed(&img, &p, &lut, None, &mut timings);
    let total = t.elapsed();
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let stages: Vec<String> = timings
        .iter()
        .map(|(n, d)| format!("{n} {:.1}", ms(*d)))
        .collect();
    eprintln!(
        "{}x{}: {:.1} ms ({})",
        img.width,
        img.height,
        ms(total),
        stages.join(", ")
    );
    npy::write(&args[3], &out)
}
