//! Runs one render stage on a frame, for checking against the reference engine:
//! grafita-stage STAGE IN.npy OUT.npy [lut=TABLE.ilut] [key=value ...]
//! Stages: halation, highlights (scene-linear in and out), film (table, then light colour;
//! scene-linear in, display-encoded out), finish (display-encoded in and out).
use std::time::Instant;

use grafita_core::{finish, halation, highlights, lights, lut::Lut3D, npy, params::Params, streaks};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: grafita-stage STAGE IN.npy OUT.npy [lut=TABLE.ilut] [key=value ...]");
        std::process::exit(2);
    }
    let (lut, kv): (Vec<&String>, Vec<&String>) =
        args[4..].iter().partition(|a| a.starts_with("lut="));
    let p = Params::parse(&kv.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n"))?;
    let lut = lut.first().map(|a| Lut3D::load(&a[4..])).transpose()?;
    let img = npy::read(&args[2])?;
    let t = Instant::now();
    let out = match args[1].as_str() {
        "halation" => halation::apply(&img, &p),
        "streaks" => streaks::apply(&img, &p),
        "highlights" => highlights::compress(&img, &p),
        "film" => {
            let lut = lut.expect("film needs lut=TABLE.ilut");
            let mut out = lut.apply(&img);
            out.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            let mut out = lights::restore(&out, &img, &p, &lut);
            out.data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            out
        }
        "finish" => finish::apply(&img, &p),
        s => {
            eprintln!("unknown stage {s}");
            std::process::exit(2);
        }
    };
    eprintln!(
        "{}x{}: {:.1} ms",
        img.width,
        img.height,
        t.elapsed().as_secs_f64() * 1e3
    );
    npy::write(&args[3], &out)
}
