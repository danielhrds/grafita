//! Times the interactive preview: grafita-preview IN.npy TABLE.ilut PARAMS [LONG_SIDE] [OUT.npy]
//! Reduces the frame, renders it once, then moves one parameter of each stage back and forth
//! (as a slider would) and prints the time of each re-render. OUT.npy receives the first render.
use std::time::Instant;

use grafita_core::{
    lut::Lut3D,
    npy,
    params::Params,
    pipeline::{Preview, STEPS},
};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: grafita-preview IN.npy TABLE.ilut PARAMS [LONG_SIDE] [OUT.npy]");
        std::process::exit(2);
    }
    let base = Params::parse(&std::fs::read_to_string(&args[3])?)?;
    let long: usize = args.get(4).map_or(Ok(1920), |s| s.parse()).unwrap_or(1920);
    let img = npy::read(&args[1])?;
    let lut = Lut3D::load(&args[2])?;
    let lut2 = lut.clone();
    let full_long = img.width.max(img.height);
    let base_params = base.clone();

    let t = Instant::now();
    let mut pv = Preview::new(&img, long, lut);
    let (w, h) = (pv.frame().width, pv.frame().height);
    println!(
        "{}x{} -> {w}x{h}: reduce {:.1} ms",
        img.width,
        img.height,
        ms(t)
    );
    let t = Instant::now();
    let first = pv.render(&base).0.clone();
    println!("first render {:.1} ms", ms(t));
    if let Some(out) = args.get(5) {
        npy::write(out, &first)?;
    }

    let moves: [(&str, f32, f32); 5] = [
        (
            "halation_amount",
            base.halation_amount,
            base.halation_amount + 0.05,
        ),
        (
            "highlight_detail",
            base.highlight_detail,
            base.highlight_detail * 0.5,
        ),
        ("light_chroma", base.light_chroma, base.light_chroma + 0.2),
        (
            "finish_saturation",
            base.finish_saturation,
            base.finish_saturation + 0.1,
        ),
        ("grain_amount", base.grain_amount, base.grain_amount * 2.0),
    ];
    for (key, a, b) in moves {
        let mut p = base.clone();
        let mut times = Vec::new();
        let mut stage = 0;
        for i in 0..6 {
            p.set(key, if i % 2 == 0 { b } else { a })?;
            let t = Instant::now();
            stage = pv.render(&p).1;
            times.push(ms(t));
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{key:<18} from {:<25} median {:.1} ms (min {:.1}, max {:.1})",
            STEPS.get(stage).copied().unwrap_or("-"),
            times[3],
            times[0],
            times[5]
        );
    }

    // Exposure: a new scaled frame (every step runs) against the gain on the kept frame.
    let base = pv.frame().clone();
    let mut p = Params::default();
    p.clone_from(&base_params);
    let (mut t_frame, mut t_gain, mut diff) = (Vec::new(), Vec::new(), 0f32);
    for i in 0..6 {
        let g = if i % 2 == 0 { 1.5f32 } else { 1.0 };
        let mut scaled = base.clone();
        scaled.data.iter_mut().for_each(|v| *v *= g);
        let mut other = Preview::from_frame(base.clone(), full_long, lut2.clone());
        other.render(&p);
        let t = Instant::now();
        other.set_frame(scaled);
        let a = other.render(&p).0.clone();
        t_frame.push(ms(t));
        let t = Instant::now();
        pv.set_exposure(g);
        let b = pv.render(&p).0;
        t_gain.push(ms(t));
        diff = a
            .data
            .iter()
            .zip(&b.data)
            .fold(diff, |m, (x, y)| m.max((x - y).abs()));
    }
    t_frame.sort_by(f64::total_cmp);
    t_gain.sort_by(f64::total_cmp);
    println!(
        "exposure: new frame median {:.1} ms, gain on kept frame {:.1} ms, max difference {diff:.2e}",
        t_frame[3], t_gain[3]
    );
    Ok(())
}
