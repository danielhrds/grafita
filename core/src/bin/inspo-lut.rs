//! Applies a 3D table to a scene-linear frame: inspo-lut IN.npy TABLE.ilut OUT.npy
use std::time::Instant;

use inspo_core::{lut::Lut3D, npy};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: inspo-lut IN.npy TABLE.ilut OUT.npy");
        std::process::exit(2);
    }
    let img = npy::read(&args[1])?;
    let lut = Lut3D::load(&args[2])?;
    let t = Instant::now();
    let out = lut.apply(&img);
    eprintln!(
        "{}x{}: {:.1} ms",
        img.width,
        img.height,
        t.elapsed().as_secs_f64() * 1e3
    );
    npy::write(&args[3], &out)
}
