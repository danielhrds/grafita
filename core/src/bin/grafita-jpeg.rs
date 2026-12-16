//! Writes a display-encoded frame as a JPEG with full-resolution colour:
//! grafita-jpeg IN.npy OUT.jpg [QUALITY] [dither]
use std::time::Instant;

use grafita_core::{jpeg, npy};

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if !(3..=5).contains(&args.len()) {
        eprintln!("usage: grafita-jpeg IN.npy OUT.jpg [QUALITY] [dither]");
        std::process::exit(2);
    }
    let img = npy::read(&args[1])?;
    let quality = args.get(3).map_or(95, |q| q.parse().expect("quality 1..100"));
    let dither = args.get(4).is_some_and(|a| a == "dither");
    let (w, h) = (img.width, img.height);
    let px: Vec<u8> = img
        .data
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if dither {
                jpeg::dithered(v, (i / 3) as u32, (i % 3) as u32)
            } else {
                (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
            }
        })
        .collect();
    let mut out = Vec::new();
    let t = Instant::now();
    jpeg::encode(&mut out, &px, w, h, w * 3, 3, quality)?;
    eprintln!(
        "{w}x{h} q{quality}{}: {:.0} ms, {:.1} MB",
        if dither { " dither" } else { "" },
        t.elapsed().as_secs_f64() * 1e3,
        out.len() as f64 / 1e6
    );
    std::fs::write(&args[2], out)
}
