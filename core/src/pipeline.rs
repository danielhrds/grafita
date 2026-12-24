//! Exposed scene-linear ACEScg to display-encoded sRGB through a film table, in the reference
//! engine's order: halation, highlight compression, vibrance, DIR couplers, table, light colour,
//! finish, grain.

use std::ops::Range;
use std::time::{Duration, Instant};

use crate::image::{Image, Part};
use crate::lut::Lut3D;
use crate::parallel::for_chunks;
use crate::params::Params;
use crate::resample::{Filter, Resizer, gaussian_blur};
use crate::{couplers, finish, grain, halation, highlights, lights, streaks, vibrance};

fn clip(img: &mut Image) {
    clip_px(&mut img.data);
}

fn clip_px(px: &mut [f32]) {
    for_chunks(px, 1 << 16, |_, c| {
        c.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0))
    });
}

/// Renders `ws`; `timings` receives (stage, elapsed) in order.
/// Renders a scene-linear frame. The grain pattern comes from `seed`, or from the image itself
/// when there is none. Each stage works over the previous one's frame, so at most two frames
/// are held at once.
pub fn render_timed(
    ws: &Image,
    p: &Params,
    lut: &Lut3D,
    seed: Option<u64>,
    timings: &mut Vec<(&'static str, Duration)>,
) -> Image {
    let mut t = Instant::now();
    let mut lap = |name: &'static str, timings: &mut Vec<_>| {
        timings.push((name, t.elapsed()));
        t = Instant::now();
    };
    let streak = streaks::active(p).then(|| streaks::field(ws, p, 1.0));
    let mut ws = halation::apply(ws, p);
    if let Some(f) = streak {
        streaks::add(&mut ws, &f, p);
        crate::buf::give(f);
    }
    lap("halation", timings);
    highlights::compress_in_place(&mut ws, p);
    lap("highlights", timings);
    if vibrance::active(p) {
        let out = vibrance::apply(&ws, p);
        ws = out;
    }
    lap("vibrance", timings);
    if let Some(cp) = couplers::active(p, lut.couplers.as_deref()) {
        ws = couplers::apply(&ws, p, cp);
    }
    lap("couplers", timings);
    let mut out = lut.apply(&ws);
    clip(&mut out);
    lap("table", timings);
    lights::restore_in_place(&mut out, &ws, p, lut);
    clip(&mut out);
    drop(ws);
    lap("lights", timings);
    if finish::active(p) {
        let blur = finish::soften_blur(&out, p);
        finish::apply_in_place(&mut out.data, blur.as_deref(), p);
        if let Some(b) = blur {
            crate::buf::give(b);
        }
    }
    lap("finish", timings);
    if p.grain_amount > 0.0 {
        let f = match seed {
            Some(s) => grain::fields(s, out.width, out.height, p),
            None => grain::fields(grain::seed(&out), out.width, out.height, p),
        };
        grain::add_in_place(&mut out.data, &f, p);
    }
    lap("grain", timings);
    out
}

pub fn render(ws: &Image, p: &Params, lut: &Lut3D) -> Image {
    render_timed(ws, p, lut, None, &mut Vec::new())
}

/// Renders with the grain pattern drawn from `seed` (see `dng::seed`).
pub fn render_seeded(ws: &Image, p: &Params, lut: &Lut3D, seed: u64) -> Image {
    render_timed(ws, p, lut, Some(seed), &mut Vec::new())
}

/// [`render_seeded`] of a `w` x `h` frame a band of `band` rows at a time, for frames whose
/// full render does not fit in memory. `source(y0, y1)` gives scene-linear rows `y0..y1` of
/// the frame, and `sink(y0, rows)` receives the rendered rows from `y0` on, top to bottom,
/// for the bands that reach into `want` (rows of the frame).
///
/// What reaches across the frame is gathered first, at the reduced size it is computed at:
/// the halation field, the highlight base and maxima, the scene's colour for vibrance, the tail
/// of the DIR coupler spread, the area hue of the lights and the grain noise. Then each band is
/// rendered with enough rows around it for the blurs that read past it (the coupler spread, the
/// smoothed scene of the light colour pass and the soften blur). Rows come from `source` several
/// times; earlier stages are recomputed for each pass rather than kept.
#[allow(clippy::too_many_arguments)]
pub fn render_bands(
    w: usize,
    h: usize,
    source: &(dyn Fn(usize, usize) -> Vec<f32> + Sync),
    p: &Params,
    lut: &Lut3D,
    seed: u64,
    band: usize,
    want: Range<usize>,
    sink: &mut dyn FnMut(usize, &[f32]),
) {
    let long = w.max(h);
    let band = band.max(1);
    let bands = |step: usize| (0..h).step_by(step).map(move |y0| (y0, (y0 + step).min(h)));
    let halo = (p.halation_amount > 0.0).then(|| {
        let f = halation::reduction(w, h, p.halation_width());
        let mut reduced = Vec::with_capacity(w.div_ceil(f) * h.div_ceil(f) * 3);
        for (y0, y1) in bands(band.div_ceil(f) * f) {
            let rows = source(y0, y1);
            let r = halation::reduce_rows(&rows, w, f);
            reduced.extend_from_slice(&r);
            crate::buf::give(r);
            crate::buf::give(rows);
        }
        halation::Field::new(reduced, w, h, p.halation_width())
    });
    let early = |y0: usize, y1: usize| {
        let mut rows = source(y0, y1);
        let streak = streaks::active(p).then(|| streaks::field_rows(&rows, w, long, p, 1.0));
        if let Some(f) = &halo {
            let fr = f.rows(y0, y1);
            halation::combine_in_place(&mut rows, &fr, p, 1.0);
            crate::buf::give(fr);
        }
        if let Some(s) = streak {
            streaks::add_rows(&mut rows, &s, p);
            crate::buf::give(s);
        }
        rows
    };
    let base = (p.highlight_compress > 0.0).then(|| {
        let mut g = highlights::Gather::new(w, h);
        for (y0, y1) in bands(band) {
            let rows = early(y0, y1);
            g.add(&rows);
            crate::buf::give(rows);
        }
        g.finish(p)
    });
    let compressed = |y0: usize, y1: usize| {
        let mut rows = early(y0, y1);
        if let Some(b) = &base {
            b.compress(&mut rows, y0, p);
        }
        rows
    };
    let cast = vibrance::active(p).then(|| {
        let mut samples: [Vec<f32>; 3] = Default::default();
        if p.chroma_vibrance_cast > 0.0 {
            let step = vibrance::cast_step(w, h);
            for y in (0..h).step_by(step) {
                let row = compressed(y, y + 1);
                vibrance::collect(&row, step, &mut samples);
                crate::buf::give(row);
            }
        }
        vibrance::cast(samples, p)
    });
    let scene = |y0: usize, y1: usize| {
        let mut rows = compressed(y0, y1);
        if let Some(c) = cast {
            vibrance::apply_in_place(&mut rows, c, p);
        }
        rows
    };
    let film = couplers::active(p, lut.couplers.as_deref());
    let cm = film.map_or(0, |_| couplers::margin(p, long));
    // gathered in a pass of its own only when a band is asked for: the whole frame takes its
    // tail from the inhibition it computes anyway
    let tail = std::cell::OnceCell::new();
    let gather_tail = |cp: &couplers::Couplers| {
        let f = couplers::tail_reduction(cp, p, long);
        let mut reduced = Vec::with_capacity(w.div_ceil(f) * h.div_ceil(f) * 3);
        for by in 0..h.div_ceil(f) {
            let y = couplers::tail_row(by, f, h);
            let row = scene(y, y + 1);
            let r = couplers::reduce_inhibitor(cp, &row, f);
            reduced.extend_from_slice(&r);
            crate::buf::give(r);
            crate::buf::give(row);
        }
        couplers::Tail::new(cp, reduced, w, h, p)
    };
    let developed = |y0: usize, y1: usize| match film {
        Some(cp) if y0 == 0 && y1 == h => {
            let rows = scene(0, h);
            let out = couplers::apply_frame(cp, &rows, w, h, p);
            crate::buf::give(rows);
            out
        }
        Some(cp) => {
            let t = tail.get_or_init(|| gather_tail(cp));
            let (lo, hi) = (y0.saturating_sub(cm), (y1 + cm).min(h));
            let rows = scene(lo, hi);
            let tr = t.rows(y0, y1);
            let out = couplers::apply_rows(cp, &rows, w, long, y0 - lo..y1 - lo, &tr, p);
            crate::buf::give(rows);
            crate::buf::give(tr);
            out
        }
        None => scene(y0, y1),
    };
    let lit = lights::active(p);
    let lm = if lit { lights::margin(long) } else { 0 };
    let area = (lit && p.light_hue_area > 0.0).then(|| {
        let mut g = lights::AreaGather::new(w, h);
        for (y0, y1) in bands(band) {
            let (lo, hi) = (y0.saturating_sub(lm), (y1 + lm).min(h));
            let rows = developed(lo, hi);
            let (src, wt) = lights::analyse_rows(&rows, w, long, y0 - lo..y1 - lo);
            g.add(&src, &wt);
            for v in [rows, src, wt] {
                crate::buf::give(v);
            }
        }
        g.finish()
    });
    let grain = (p.grain_amount > 0.0).then(|| grain::Banded::new(seed, w, h, p));
    let soften = finish::soften_sigma(p, long).filter(|_| finish::active(p));
    let sm = if soften.is_some() {
        finish::soften_margin(p, long)
    } else {
        0
    };
    let row = w * 3;
    for (y0, y1) in bands(band).filter(|&(y0, y1)| y1 > want.start && y0 < want.end) {
        // rows the soften blur reads, then rows the light colour pass reads for those
        let (lo, hi) = (y0.saturating_sub(sm), (y1 + sm).min(h));
        let (elo, ehi) = (lo.saturating_sub(lm), (hi + lm).min(h));
        let ws = developed(elo, ehi);
        let mid = &ws[(lo - elo) * row..(hi - elo) * row];
        let mut out = lut.apply_rows(mid, w);
        clip_px(&mut out);
        if lit {
            let (src, wt) = lights::analyse_rows(&ws, w, long, lo - elo..hi - elo);
            let hue = area.as_ref().map(|a| a.rows(lo, hi));
            lights::restore_rows(&mut out, mid, &src, &wt, hue.as_deref(), p, lut);
            clip_px(&mut out);
            for v in [src, wt].into_iter().chain(hue) {
                crate::buf::give(v);
            }
        }
        crate::buf::give(ws);
        let blur = soften.map(|s| gaussian_blur(&out, w, 3, s));
        let core = &mut out[(y0 - lo) * row..(y1 - lo) * row];
        let core_blur = blur
            .as_deref()
            .map(|b| &b[(y0 - lo) * row..(y1 - lo) * row]);
        finish::apply_in_place(core, core_blur, p);
        if let Some(b) = blur {
            crate::buf::give(b);
        }
        if let Some(g) = &grain {
            let f = g.fields(y0, y1);
            grain::add_in_place(core, &f, p);
        }
        sink(y0, core);
        crate::buf::give(out);
    }
}

/// Rows above and below each band that [`render_bands`] renders with it, for a `w` x `h` frame.
pub fn band_margin(w: usize, h: usize, p: &Params) -> usize {
    let long = w.max(h);
    let lights = if lights::active(p) {
        lights::margin(long)
    } else {
        0
    };
    let soften = if finish::active(p) {
        finish::soften_margin(p, long)
    } else {
        0
    };
    // counted whenever the amount is on: the film may not describe its couplers
    let film = if p.couplers_amount > 0.0 {
        couplers::margin(p, long)
    } else {
        0
    };
    lights + soften + film
}

/// Peak memory of [`render_bands`] per pixel of a band and its margins (measured 81 to 110
/// bytes, the reused buffers kept by `buf` included).
pub const BAND_BYTES_PER_PIXEL: usize = 110;

/// The band height for [`render_bands`] of a `w` x `h` frame that peaks near `budget` bytes,
/// and at least 16 rows.
pub fn band_rows(w: usize, h: usize, p: &Params, budget: usize) -> usize {
    let read = budget / (BAND_BYTES_PER_PIXEL * w.max(1));
    read.saturating_sub(2 * band_margin(w, h, p)).max(16)
}

/// Size of a `width` x `height` frame after [`downscale`] to `long_side`.
pub fn downscaled_size(width: usize, height: usize, long_side: usize) -> (usize, usize) {
    let long = width.max(height);
    if long <= long_side {
        return (width, height);
    }
    let s = long_side as f64 / long as f64;
    (
        ((width as f64 * s).round() as usize).max(1),
        ((height as f64 * s).round() as usize).max(1),
    )
}

/// The frame reduced so its long side is at most `long_side`, with Pillow's antialiased bilinear
/// filter. Sizes in the render parameters are fractions of the long side, so a reduced frame
/// renders as a reduced copy of the full render.
///
/// The mean is taken over square roots of the values (sign kept), not over linear light: the
/// render curves are closer to a power than to a line, so a reduced frame averaged this way
/// renders much closer to the full render reduced afterwards, mostly on bright edges.
pub fn downscale(img: &Image, long_side: usize) -> Image {
    let w = img.width;
    let rows = |y0: usize, y1: usize| crate::buf::copy(&img.data[y0 * w * 3..y1 * w * 3]);
    downscale_rows(w, img.height, &rows, long_side)
}

/// [`downscale`] of a `w` x `h` frame read a band of rows at a time from `rows`, so the frame
/// never has to be held whole in floats.
pub fn downscale_rows(
    w: usize,
    h: usize,
    rows: &(dyn Fn(usize, usize) -> Vec<f32> + Sync),
    long_side: usize,
) -> Image {
    let Some(mut d) = Downscaler::new(w, h, long_side) else {
        return Image::from_vec(w, h, rows(0, h));
    };
    for y0 in (0..h).step_by(256) {
        let band = rows(y0, (y0 + 256).min(h));
        d.add(&band);
        crate::buf::give(band);
    }
    d.finish()
}

/// [`downscale`] fed the frame's rows in order, any number at a time.
pub struct Downscaler {
    r: Resizer,
    tmp: Vec<f32>,
}

impl Downscaler {
    /// `None` when the frame is no larger than `long_side` and is kept as it is.
    pub fn new(w: usize, h: usize, long_side: usize) -> Option<Self> {
        if w.max(h) <= long_side {
            return None;
        }
        let (ow, oh) = downscaled_size(w, h, long_side);
        Some(Downscaler {
            r: Resizer::new(Filter::Bilinear, w, h, 3, ow, oh, None),
            tmp: Vec::with_capacity(ow * 3 * h),
        })
    }

    /// The reduction of a `w` x `h` frame to `size` cut to columns `x` and rows `y`, fed only
    /// the source columns and rows it returns.
    pub fn part(
        (w, h): (usize, usize),
        size: (usize, usize),
        x: Range<usize>,
        y: Range<usize>,
    ) -> (Self, Range<usize>, Range<usize>) {
        let mut r = Resizer::new(Filter::Bilinear, w, h, 3, size.0, size.1, None).part(x, y);
        let (sx, sy) = r.trim_source();
        let tmp = Vec::with_capacity(r.out_w * 3 * sy.len());
        (Downscaler { r, tmp }, sx, sy)
    }

    pub fn add(&mut self, rows: &[f32]) {
        let part = self
            .r
            .horizontal_mapped(rows, |v: f32| v.abs().sqrt().copysign(v));
        self.tmp.extend_from_slice(&part);
        crate::buf::give(part);
    }

    pub fn finish(self) -> Image {
        let (ow, oh) = (self.r.out_w, self.r.out_h);
        let mut data = self.r.vertical(&self.tmp, 0, 0, oh);
        for_chunks(&mut data, 1 << 16, |_, c| {
            c.iter_mut().for_each(|v| *v *= v.abs())
        });
        Image::from_vec(ow, oh, data)
    }
}

/// Steps of the interactive render, in order. Each keeps its result and re-runs only when the
/// parameters it reads change or an earlier step re-ran.
pub const STEPS: [&str; 9] = [
    "halation field",
    "halation",
    "highlights",
    "vibrance, couplers, table and scene analysis",
    "lights",
    "soften blur",
    "finish",
    "grain field",
    "grain",
];

/// The first steps, those that work on the scene: what comes after them reads the frame only
/// around each pixel.
const SCENE_STEPS: usize = 4;

/// The steps whose results each step reads (the reduced frame aside).
const STEP_INPUTS: [&[usize]; 9] = [&[], &[0], &[1], &[2], &[2, 3], &[4], &[4, 5], &[], &[6, 7]];

fn step_key(p: &Params, step: usize) -> Vec<f32> {
    let on = |b: bool| if b { 1.0 } else { 0.0 };
    match step {
        0 => vec![
            on(p.halation_amount > 0.0),
            p.halation_width(),
            on(streaks::active(p)),
            p.streak_length,
            p.streak_threshold_ev,
        ],
        1 => vec![
            p.halation_amount,
            p.halation_tint,
            p.streak_amount,
            p.streak_hue,
            p.streak_color,
        ],
        2 => vec![
            p.highlight_compress,
            p.highlight_compress_ev,
            p.highlight_headroom_ev,
            p.highlight_compress_radius,
            p.highlight_compress_edge,
            p.highlight_detail,
        ],
        3 => vec![
            on(lights::active(p)),
            p.chroma_vibrance,
            p.chroma_vibrance_cast,
            p.couplers_amount,
            p.couplers_width(),
        ],
        4 => vec![
            p.light_hue_keep,
            p.light_chroma,
            p.light_hue_area,
            p.light_red_hue,
            p.light_floor,
            p.light_lift,
        ],
        5 => vec![on(p.finish_soften > 0.0), p.finish_soften_radius],
        6 => vec![
            p.finish_mid_darken,
            p.finish_contrast,
            p.finish_pivot,
            p.finish_highlight_warmth,
            p.finish_shadow_warmth,
            p.finish_shadow_tint,
            p.finish_shadow_reach,
            p.finish_shadow_protect,
            p.finish_shadows,
            p.finish_blacks,
            p.finish_whites,
            p.finish_hue,
            p.finish_saturation,
            p.finish_soften,
        ],
        7 => vec![
            on(p.grain_amount > 0.0),
            p.grain_px4k(),
            on(p.grain_colour > 0.0),
        ],
        _ => vec![
            p.grain_strength(),
            p.grain_shadows,
            p.grain_highlights,
            p.grain_colour,
        ],
    }
}

/// The part of a frame a [`Preview`] renders by itself: the pixels its frame holds (`around`,
/// what the halation of `inner` reads) and those the steps run on (`inner`).
struct Cut {
    around: Part,
    inner: Part,
}

/// The grain of a whole frame, kept from the preview of one part of it to the next.
pub struct FrameGrain {
    id: ((usize, usize), usize, u64),
    gain: Option<(f32, f32)>,
    made: (Vec<f32>, grain::Banded),
}

/// Interactive render of a reduced frame (see [`STEPS`]), or of a part of one.
pub struct Preview {
    ws: Image,
    cut: Option<Cut>,
    full_long: usize,
    seed: u64,
    /// exposure gain applied on top of `ws`
    exposure: f32,
    /// counts frame replacements, to know when a kept highlight base is stale
    frame_id: u32,
    /// highlight base, the key it was made for, and the exposure it was made at
    highlight_base: Option<(Vec<f32>, Vec<f32>, f32)>,
    /// what a part of the frame reads from the whole of it: the coefficients behind the kept
    /// base, the brightest values, the scene's colour and the tail of the DIR couplers
    guide: Option<highlights::Guide>,
    peak: Option<highlights::Peak>,
    cast: [f32; 3],
    tail: Option<couplers::Tail>,
    grain_gain: Option<(f32, f32)>,
    /// for a part of a frame, the grain of all of it and the key it was made for
    grain_frame: Option<(Vec<f32>, grain::Banded)>,
    lut: Lut3D,
    keys: [Option<Vec<f32>>; 9],
    grain_fields: Option<grain::Fields>,
    halation_field: Option<Vec<f32>>,
    /// streak light of the frame at the exposure it was drawn for (not linear in it: thresholded)
    streak_field: Option<Vec<f32>>,
    halation: Option<Image>,
    highlights: Option<Image>,
    /// the highlights result with vibrance and the DIR couplers, when either is on
    vibrant: Option<Image>,
    table: Option<(Image, Option<lights::Analysis>)>,
    lights: Option<Image>,
    soften: Option<Option<Vec<f32>>>,
    finish: Option<Image>,
    grain: Option<Image>,
}

impl Preview {
    pub fn new(full: &Image, long_side: usize, lut: Lut3D) -> Self {
        Self::from_frame(downscale(full, long_side), full.width.max(full.height), lut)
    }

    /// A preview of an already reduced frame; `full_long` is the long side of the full frame.
    pub fn from_frame(ws: Image, full_long: usize, lut: Lut3D) -> Self {
        Self {
            seed: grain::seed(&ws),
            ws,
            cut: None,
            full_long,
            exposure: 1.0,
            frame_id: 0,
            highlight_base: None,
            guide: None,
            peak: None,
            cast: [1.0; 3],
            tail: None,
            grain_gain: None,
            grain_frame: None,
            lut,
            keys: Default::default(),
            grain_fields: None,
            halation_field: None,
            streak_field: None,
            halation: None,
            highlights: None,
            vibrant: None,
            table: None,
            lights: None,
            soften: None,
            finish: None,
            grain: None,
        }
    }

    /// A preview of `core`, a part of a frame reduced from one of long side `full_long`. `ws`
    /// holds the pixels of [`zoom_reach`] around it.
    pub fn from_part(ws: Image, core: &Part, p: &Params, full_long: usize, lut: Lut3D) -> Self {
        let (around, inner) = zoom_reach(core, p);
        assert_eq!((ws.width, ws.height), (around.x.len(), around.y.len()));
        let mut pv = Self::from_frame(ws, full_long, lut);
        pv.cut = Some(Cut { around, inner });
        pv
    }

    /// What identifies the grain of the frame this is a part of, its parameters aside.
    fn grain_id(&self) -> Option<((usize, usize), usize, u64)> {
        let c = self.cut.as_ref()?;
        Some((c.inner.frame, self.full_long, self.seed))
    }

    /// Leaves only the grain drawn for the frame this is a part of.
    pub fn into_grain(self) -> Option<FrameGrain> {
        Some(FrameGrain {
            id: self.grain_id()?,
            gain: self.grain_gain,
            made: self.grain_frame?,
        })
    }

    /// Starts with the grain of the preview of another part, if it is of the same frame.
    pub fn with_grain(mut self, g: Option<FrameGrain>) -> Self {
        if let Some(g) = g.filter(|g| Some(g.id) == self.grain_id()) {
            self.grain_gain = g.gain;
            self.grain_frame = Some(g.made);
        }
        self
    }

    /// Whether this part's preview holds all that `core` needs to be rendered with `p`.
    pub fn covers(&self, core: &Part, p: &Params) -> bool {
        let (around, inner) = zoom_reach(core, p);
        let holds = |a: &Part, b: &Part| {
            a.x.start <= b.x.start
                && b.x.end <= a.x.end
                && a.y.start <= b.y.start
                && b.y.end <= a.y.end
        };
        self.cut.as_ref().is_some_and(|c| {
            c.inner.frame == core.frame && holds(&c.around, &around) && holds(&c.inner, &inner)
        })
    }

    pub fn frame(&self) -> &Image {
        &self.ws
    }

    /// Draws the grain pattern from `seed` instead of the frame (see `dng::seed`).
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self.keys = Default::default();
        self
    }

    /// Scales the frame by `gain` for the next renders. Cheaper than `set_frame` with a scaled
    /// copy: the halation field is reused, since it scales with the frame.
    pub fn set_exposure(&mut self, gain: f32) {
        self.exposure = gain;
    }

    fn key(&self, p: &Params, step: usize) -> Vec<f32> {
        let mut k = step_key(p, step);
        if step == 1 {
            k.push(self.exposure);
        }
        if step == 0 && streaks::active(p) {
            k.push(self.exposure);
        }
        k
    }

    /// Replaces the film table: the table step and every step after it run again on the next
    /// render; the steps before it (halation, highlights) are kept.
    pub fn set_lut(&mut self, lut: Lut3D) {
        self.lut = lut;
        self.keys[3] = None;
    }

    /// Replaces the reduced frame (same size, new exposure or white balance): every step runs
    /// again on the next render, with the grain pattern kept.
    pub fn set_frame(&mut self, ws: Image) {
        assert_eq!((ws.width, ws.height), (self.ws.width, self.ws.height));
        self.ws = ws;
        self.keys = Default::default();
        self.frame_id += 1;
    }

    /// Long side of the frame, or of the one this is a part of.
    fn long(&self) -> usize {
        match &self.cut {
            Some(c) => c.inner.long(),
            None => self.ws.width.max(self.ws.height),
        }
    }

    /// Grain on the reduced frame is drawn weaker by this factor, so it looks as the full
    /// render's grain does when that render is shown at the preview's size.
    fn grain_gain(&mut self, size: f32) -> f32 {
        match self.grain_gain {
            Some((s, g)) if s == size => g,
            _ => {
                let long = self.long();
                let g = grain::view_gain(self.full_long, long, size);
                self.grain_gain = Some((size, g));
                g
            }
        }
    }

    /// Renders with `p`; returns the image and the first step that had to run (`STEPS.len()`
    /// when nothing changed). A step runs when the parameters it reads changed or a step it
    /// takes its input from ran.
    pub fn render(&mut self, p: &Params) -> (&Image, usize) {
        let first = self.run(p, None, STEPS.len());
        (self.grain.as_ref().unwrap(), first)
    }

    /// Brings up to date with `p` what [`render_part`](Self::render_part) reads from the whole
    /// frame, without finishing the image.
    pub fn render_scene(&mut self, p: &Params) {
        self.run(p, None, SCENE_STEPS);
    }

    /// [`render`](Self::render) of a preview made by [`from_part`](Self::from_part). `whole` is a
    /// preview of the whole frame at any size, at the same white balance and exposure and with
    /// [`render_scene`](Self::render_scene) or [`render`](Self::render) run for `p`: it gives
    /// what reaches across the frame. Also returns the columns and rows of the image `core`
    /// takes; the rest of it is margin, not rendered right.
    pub fn render_part(
        &mut self,
        p: &Params,
        whole: &Preview,
        core: &Part,
    ) -> (&Image, Range<usize>, Range<usize>, usize) {
        let first = self.run(p, Some(whole), STEPS.len());
        let (x, y) = core.within(&self.cut.as_ref().unwrap().inner);
        (self.grain.as_ref().unwrap(), x, y, first)
    }

    /// Runs the steps before `end` that `p` calls for; returns the first of all that it does.
    fn run(&mut self, p: &Params, whole: Option<&Preview>, end: usize) -> usize {
        assert_eq!(whole.is_some(), self.cut.is_some());
        let mut ran = [false; STEPS.len()];
        for s in 0..STEPS.len() {
            ran[s] = self.keys[s].as_deref() != Some(&self.key(p, s)[..])
                || STEP_INPUTS[s].iter().any(|&d| ran[d]);
        }
        let first = ran.iter().position(|&r| r).unwrap_or(STEPS.len());
        let gain = self.grain_gain(p.grain_px4k());
        for step in (0..STEPS.len()).filter(|&s| ran[s]) {
            if step >= end {
                // its input changed: run it when it is next asked for
                self.keys[step] = None;
                continue;
            }
            match step {
                0 => {
                    if let Some(f) = self.halation_field.take() {
                        crate::buf::give(f);
                    }
                    let radius = p.halation_width();
                    self.halation_field = (p.halation_amount > 0.0).then(|| match &self.cut {
                        Some(c) => halation::field_part(&self.ws, &c.around, &c.inner, radius),
                        None => halation::field(&self.ws, radius),
                    });
                    if let Some(f) = self.streak_field.take() {
                        crate::buf::give(f);
                    }
                    self.streak_field = streaks::active(p).then(|| match (&self.cut, whole) {
                        (Some(c), Some(w)) => {
                            streaks::part(w.streak_field.as_ref().unwrap(), w.ws.width, &c.inner)
                        }
                        _ => streaks::field(&self.ws, p, self.exposure),
                    });
                }
                1 => {
                    let g = self.exposure;
                    let mut out = match &self.cut {
                        Some(c) => {
                            let (x, y) = c.inner.within(&c.around);
                            self.ws.part(x, y)
                        }
                        None => self.ws.clone(),
                    };
                    match &self.halation_field {
                        Some(f) => halation::combine_in_place(&mut out.data, f, p, g),
                        None if g != 1.0 => {
                            crate::parallel::update_px::<3, _>(&mut out.data, |_, px| {
                                px.iter_mut().for_each(|v| *v *= g)
                            })
                        }
                        None => {}
                    }
                    self.halation = Some(out);
                    if let (Some(img), Some(f)) = (self.halation.as_mut(), &self.streak_field) {
                        streaks::add(img, f, p);
                    }
                }
                2 => {
                    let input = self.halation.as_ref().unwrap();
                    // the base depends on the halation result up to its exposure gain
                    let mut key = step_key(p, 0);
                    key.extend(step_key(p, 1));
                    if streaks::active(p) {
                        // streaks do not scale with exposure, so the base follows it too
                        key.push(self.exposure);
                    }
                    key.extend([
                        p.highlight_compress_radius,
                        p.highlight_compress_edge,
                        self.frame_id as f32,
                    ]);
                    let fresh = matches!(&self.highlight_base, Some((_, k, _)) if *k == key);
                    if p.highlight_compress > 0.0 && !fresh {
                        if let Some((b, _, _)) = self.highlight_base.take() {
                            crate::buf::give(b);
                        }
                        let b = match (&self.cut, whole) {
                            (Some(c), Some(w)) => {
                                let made_at = w.highlight_base.as_ref().unwrap().2;
                                let ev = (self.exposure / made_at).log2();
                                w.guide.as_ref().unwrap().base(input, &c.inner, ev)
                            }
                            _ => {
                                let g = highlights::Guide::new(input, p);
                                let b = g.base(input, &whole_of(input), 0.0);
                                self.guide = Some(g);
                                b
                            }
                        };
                        self.highlight_base = Some((b, key, self.exposure));
                    }
                    let kept = self
                        .highlight_base
                        .as_ref()
                        .filter(|_| p.highlight_compress > 0.0)
                        .map(|(b, _, g0)| (&b[..], (self.exposure / g0).log2()));
                    self.highlights = Some(match kept {
                        Some((base, shift)) => {
                            let peak = whole.map(|w| w.peak.unwrap());
                            let (out, peak) =
                                highlights::compress_from(input, p, base, shift, peak);
                            self.peak = Some(peak);
                            out
                        }
                        None => input.clone(),
                    });
                }
                3 => {
                    let input = self.highlights.as_ref().unwrap();
                    let vib = vibrance::active(p).then(|| {
                        self.cast = match whole {
                            Some(w) => w.cast,
                            None => vibrance::scene_cast(input, p),
                        };
                        vibrance::apply_with(input, self.cast, p)
                    });
                    let film = couplers::active(p, self.lut.couplers.as_deref());
                    let dev = film.map(|cp| {
                        let input = vib.as_ref().unwrap_or(input);
                        match (&self.cut, whole) {
                            (Some(c), Some(w)) => couplers::apply_part(
                                input,
                                &c.inner,
                                p,
                                cp,
                                w.tail.as_ref().unwrap(),
                            ),
                            _ => {
                                let (out, tail) = couplers::apply_keeping(input, p, cp);
                                self.tail = Some(tail);
                                out
                            }
                        }
                    });
                    self.vibrant = dev.or(vib);
                    let input = self.vibrant.as_ref().or(self.highlights.as_ref()).unwrap();
                    let mut out = self.lut.apply(input);
                    clip(&mut out);
                    let an =
                        lights::active(p).then(|| lights::Analysis::of_frame(input, self.long()));
                    self.table = Some((out, an));
                }
                4 => {
                    let (out, an) = self.table.as_ref().unwrap();
                    let ws = self.vibrant.as_ref().or(self.highlights.as_ref()).unwrap();
                    self.lights = Some(match an {
                        Some(an) => {
                            if let (Some(c), Some(w)) = (&self.cut, whole)
                                && p.light_hue_area > 0.0
                            {
                                let all = w.table.as_ref().and_then(|t| t.1.as_ref());
                                an.take_area(&c.inner, all.unwrap());
                            }
                            let mut res = lights::restore_with(out, ws, an, p, &self.lut);
                            clip(&mut res);
                            res
                        }
                        None => out.clone(),
                    });
                }
                5 => {
                    if let Some(Some(b)) = self.soften.take() {
                        crate::buf::give(b);
                    }
                    self.soften = Some(finish::soften_blur_part(
                        self.lights.as_ref().unwrap(),
                        p,
                        self.long(),
                        self.full_long,
                    ));
                }
                6 => {
                    let input = self.lights.as_ref().unwrap();
                    let blur = self.soften.as_ref().unwrap().as_deref();
                    self.finish = Some(finish::apply_with(input, blur, p));
                }
                7 => {
                    // the seed is fixed per frame, so the pattern holds still while sliders move
                    let key = self.key(p, step);
                    self.grain_fields = (p.grain_amount > 0.0).then(|| match &self.cut {
                        Some(c) => {
                            let (w, h) = c.inner.frame;
                            let kept = self.grain_frame.take().filter(|(k, _)| *k == key);
                            let draw = || (key, grain::Banded::new(self.seed, w, h, p));
                            let (_, all) = self.grain_frame.insert(kept.unwrap_or_else(draw));
                            all.part(&c.inner)
                        }
                        None => grain::fields(self.seed, self.ws.width, self.ws.height, p),
                    });
                }
                _ => {
                    let input = self.finish.as_ref().unwrap();
                    self.grain = Some(match &self.grain_fields {
                        Some(f) => {
                            let q = Params {
                                grain_amount: p.grain_amount * gain,
                                ..p.clone()
                            };
                            grain::add(input, f, &q)
                        }
                        None => input.clone(),
                    });
                }
            }
            self.keys[step] = Some(self.key(p, step));
        }
        first
    }
}

/// The whole of `img` as a part of itself.
fn whole_of(img: &Image) -> Part {
    Part {
        frame: (img.width, img.height),
        x: 0..img.width,
        y: 0..img.height,
    }
}

/// What a [`Preview`] of `core`, a part of a frame, takes from the frame to render it with `p`:
/// the pixels it holds and, inside them, those its steps run on. Every step counts, on or off,
/// so that turning one on needs no new pixels.
pub fn zoom_reach(core: &Part, p: &Params) -> (Part, Part) {
    let (long, (w, h)) = (core.long(), core.frame);
    let soften = 3 * crate::resample::box_radius(
        p.finish_soften_radius as f64 * long as f64 / finish::REFERENCE_SIDE,
    );
    let inner = core.grown(soften + lights::margin(long) + couplers::margin(p, long));
    let around = inner.grown(halation::margin(w, h, p.halation_width()));
    (around, inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A negative twice as long is 35 mm film with the film's own sizes and the grain strength
    /// halved, exactly.
    #[test]
    fn a_larger_negative_scales_the_film_sizes() {
        let (w, h) = (64, 40);
        let data: Vec<f32> = (0..w * h * 3)
            .map(|i| 0.02 + ((i * 7919) % 211) as f32 / 30.0)
            .collect();
        let ws = Image::from_vec(w, h, data);
        let table: Vec<f32> = (0..27)
            .flat_map(|i| [i as f32 / 26.0, 0.5, 1.0 - i as f32 / 26.0])
            .collect();
        let mut lut = Lut3D::new(3, -8.0, 8.0, 0.18, table);
        lut.couplers = Some(std::sync::Arc::new(
            couplers::Couplers::from_bytes(&couplers::tests::film_bytes()).unwrap(),
        ));
        let p = Params {
            halation_amount: 0.3,
            halation_radius: 0.02,
            couplers_amount: 1.0,
            couplers_radius: 0.002,
            grain_amount: 0.03,
            grain_size: 3.0,
            ..Params::default()
        };
        let large = Params {
            film_format: 72.0,
            ..p.clone()
        };
        let halved = Params {
            halation_radius: 0.01,
            couplers_radius: 0.001,
            grain_amount: 0.015,
            grain_size: 1.5,
            ..p.clone()
        };
        let got = render_seeded(&ws, &large, &lut, 7);
        assert_eq!(got.data, render_seeded(&ws, &halved, &lut, 7).data);
        assert_ne!(got.data, render_seeded(&ws, &p, &lut, 7).data);
    }

    /// The preview's caching (kept steps, exposure as a gain, kept highlight base) must give
    /// the full render of the equivalent frame after any sequence of changes.
    #[test]
    fn unreduced_preview_follows_the_full_render_through_any_changes() {
        let (w, h) = (48, 36);
        let frame = |k: f32| {
            let data: Vec<f32> = (0..w * h * 3)
                .map(|i| k * (0.02 + ((i * 7919) % 211) as f32 / 60.0))
                .collect();
            Image::from_vec(w, h, data)
        };
        let table: Vec<f32> = (0..27)
            .flat_map(|i| [i as f32 / 26.0, 0.5, 1.0 - i as f32 / 26.0])
            .collect();
        let mut lut = Lut3D::new(3, -8.0, 8.0, 0.18, table);
        lut.couplers = Some(std::sync::Arc::new(
            couplers::Couplers::from_bytes(&couplers::tests::film_bytes()).unwrap(),
        ));
        let seed = 12345;
        let mut p = Params {
            halation_amount: 0.15,
            highlight_compress: 1.0,
            highlight_headroom_ev: 0.5,
            highlight_detail: 2.0,
            light_chroma: 1.3,
            light_lift: 0.5,
            finish_saturation: 0.74,
            finish_mid_darken: 0.16,
            finish_soften: 0.3,
            grain_amount: 0.015,
            ..Params::default()
        };
        let mut pv = Preview::from_frame(frame(1.0), w.max(h), lut.clone()).with_seed(seed);
        let mut base = 1.0f32;
        let check = |pv: &mut Preview, p: &Params, base: f32, gain: f32| {
            let mut scaled = frame(base);
            scaled.data.iter_mut().for_each(|v| *v *= gain);
            let want = render_seeded(&scaled, p, &lut, seed);
            let got = pv.render(p).0;
            for (a, b) in got.data.iter().zip(&want.data) {
                assert!((a - b).abs() <= 2e-4, "{a} {b}");
            }
        };
        check(&mut pv, &p, base, 1.0);
        for (step, gain) in [
            (0, 1.6f32),
            (1, 1.6),
            (2, 0.7),
            (3, 0.7),
            (4, 2.0),
            (5, 2.0),
            (6, 1.2),
            (7, 0.9),
            (8, 0.9),
            (9, 1.1),
            (10, 1.1),
            (11, 1.5),
            (12, 1.5),
            (13, 0.8),
            (14, 0.8),
        ] {
            match step {
                0 => {}
                1 => p.highlight_detail = 1.0,
                2 => p.halation_amount = 0.3,
                3 => {
                    base = 1.3;
                    pv.set_frame(frame(base));
                }
                4 => p.light_chroma = 1.0,
                5 => p.highlight_compress_radius = 0.05,
                6 => p.chroma_vibrance = 1.5,
                7 => p.chroma_vibrance_cast = 0.5,
                8 => {
                    p.finish_shadows = 0.15;
                    p.finish_hue = 20.0;
                }
                9 => {
                    p.finish_shadow_warmth = 0.03;
                    p.finish_shadow_tint = -0.02;
                    p.finish_shadow_reach = 0.8;
                    p.finish_shadow_protect = 0.7;
                }
                10 => {
                    p.streak_amount = 1.0;
                    p.streak_threshold_ev = 1.0;
                }
                12 => {
                    p.couplers_amount = 1.0;
                    p.couplers_radius = 0.002;
                }
                13 => p.couplers_amount = 0.6,
                14 => p.film_format = 70.0,
                _ => {}
            }
            pv.set_exposure(gain);
            check(&mut pv, &p, base, gain);
        }
    }

    /// A part rendered by itself is that part of the whole render, through changes that reach
    /// every step, and whatever kept steps it starts from.
    #[test]
    fn a_part_follows_the_whole_render() {
        let (w, h) = (700, 460);
        let frame = |k: f32| {
            let data = (0..w * h * 3)
                .map(|i| {
                    let (px, c) = (i / 3, i % 3);
                    let (x, y) = ((px % w) as f32, (px / w) as f32);
                    let wave = 0.5 + 0.5 * (x * 0.013 + y * 0.021 + c as f32).sin();
                    let spot = (x - 300.0).hypot(y - 200.0) < 14.0;
                    let light = if spot { 40.0 * [1.0, 0.3, 0.1][c] } else { 0.0 };
                    k * (0.02 + 1.5 * wave * wave + light + ((i * 7919) % 97) as f32 / 400.0)
                })
                .collect();
            Image::from_vec(w, h, data)
        };
        let table: Vec<f32> = (0..27)
            .flat_map(|i| [i as f32 / 26.0, 0.5, 1.0 - i as f32 / 26.0])
            .collect();
        let mut lut = Lut3D::new(3, -8.0, 8.0, 0.18, table);
        lut.couplers = Some(std::sync::Arc::new(
            couplers::Couplers::from_bytes(&couplers::tests::film_bytes()).unwrap(),
        ));
        let mut p = Params {
            halation_amount: 0.15,
            halation_radius: 0.006,
            highlight_compress: 1.0,
            highlight_headroom_ev: 0.5,
            highlight_detail: 2.0,
            light_hue_keep: 1.0,
            light_chroma: 1.3,
            finish_mid_darken: 0.16,
            finish_soften: 0.3,
            finish_soften_radius: 9.0,
            grain_amount: 0.015,
            grain_size: 8.0,
            ..Params::default()
        };
        let cut = |x: Range<usize>, y: Range<usize>| Part {
            frame: (w, h),
            x,
            y,
        };
        for core in [
            cut(260..390, 150..300),
            cut(0..120, 330..460),
            cut(0..w, 0..h),
        ] {
            let make = |base: &Image, p: &Params| {
                let (around, _) = zoom_reach(&core, p);
                let ws = base.part(around.x, around.y);
                Preview::from_part(ws, &core, p, w, lut.clone()).with_seed(5)
            };
            let mut base = frame(1.0);
            let mut gain = 1.0f32;
            let mut whole = Preview::from_frame(base.clone(), w, lut.clone()).with_seed(5);
            let mut part = make(&base, &p);
            for step in 0..9 {
                match step {
                    1 => gain = 1.7,
                    2 => p.finish_saturation = 0.7,
                    3 => {
                        base = frame(1.2);
                        whole.set_frame(base.clone());
                        let (around, _) = zoom_reach(&core, &p);
                        part.set_frame(base.part(around.x, around.y));
                    }
                    4 => (p.couplers_amount, p.chroma_vibrance) = (1.0, 0.8),
                    5 => (p.light_hue_area, p.streak_amount) = (0.6, 0.5),
                    6 => (p.halation_radius, p.couplers_radius) = (0.012, 0.002),
                    7 => gain = 0.6,
                    8 => (p.grain_size, p.grain_colour) = (3.0, 0.4),
                    _ => {}
                }
                if !part.covers(&core, &p) {
                    assert_eq!(step, 6);
                    let grain = part.into_grain();
                    assert!(grain.is_some());
                    part = make(&base, &p).with_grain(grain);
                }
                whole.set_exposure(gain);
                part.set_exposure(gain);
                whole.render_scene(&p);
                let (img, x, y, _) = part.render_part(&p, &whole, &core);
                let got = img.part(x, y);
                let want = whole.render(&p).0.part(core.x.clone(), core.y.clone());
                let worst = got
                    .data
                    .iter()
                    .zip(&want.data)
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(worst <= 2e-4, "step {step} of {core:?}: {worst}");
            }
            p = Params {
                couplers_amount: 0.0,
                chroma_vibrance: 0.0,
                light_hue_area: 0.0,
                streak_amount: 0.0,
                halation_radius: 0.006,
                couplers_radius: 0.0005,
                grain_size: 8.0,
                grain_colour: 0.0,
                ..p
            };
        }
    }

    #[test]
    fn preview_reruns_only_what_changed_and_matches_a_full_render() {
        let (w, h) = (40, 30);
        let data: Vec<f32> = (0..w * h * 3).map(|i| (i % 97) as f32 / 40.0).collect();
        let img = Image::from_vec(w, h, data);
        let lut = Lut3D::new(2, -8.0, 8.0, 0.18, [0.0f32, 1.0].repeat(12));
        let mut p = Params {
            halation_amount: 0.15,
            finish_saturation: 0.8,
            ..Params::default()
        };
        let mut pv = Preview::new(&img, 100, lut.clone());
        let (out, first) = pv.render(&p);
        assert_eq!(first, 0);
        assert_eq!(*out, render(&img, &p, &lut));
        assert_eq!(pv.render(&p).1, STEPS.len());
        p.finish_saturation = 0.9;
        let (out, first) = pv.render(&p);
        assert_eq!(first, 6);
        assert_eq!(*out, render(&img, &p, &lut));
        p.halation_amount = 0.3;
        p.light_chroma = 1.3;
        let (out, first) = pv.render(&p);
        assert_eq!(first, 1);
        assert_eq!(*out, render(&img, &p, &lut));
    }

    /// Bands put together must give the whole-frame render, with every stage that reaches
    /// across the frame switched on and bands that cut through its reductions and blurs.
    #[test]
    fn bands_give_the_whole_frame_render() {
        let (w, h) = (1100, 700);
        let data: Vec<f32> = (0..w * h * 3)
            .map(|i| {
                let (px, c) = (i / 3, i % 3);
                let (x, y) = ((px % w) as f32, (px / w) as f32);
                let wave = 0.5 + 0.5 * (x * 0.013 + y * 0.021 + c as f32).sin();
                let spot = if (x - 700.0).hypot(y - 300.0) < 25.0 {
                    40.0
                } else {
                    0.0
                };
                0.02 + 1.5 * wave * wave
                    + spot * [1.0, 0.3, 0.1][c]
                    + ((i * 7919) % 97) as f32 / 400.0
            })
            .collect();
        let img = Image::from_vec(w, h, data);
        let table: Vec<f32> = (0..27)
            .flat_map(|i| [i as f32 / 26.0, 0.5, 1.0 - i as f32 / 26.0])
            .collect();
        let mut lut = Lut3D::new(3, -8.0, 8.0, 0.18, table);
        lut.couplers = Some(std::sync::Arc::new(
            couplers::Couplers::from_bytes(&couplers::tests::film_bytes()).unwrap(),
        ));
        let p = Params {
            halation_amount: 0.15,
            halation_radius: 0.02,
            couplers_amount: 1.0,
            couplers_radius: 0.002,
            streak_amount: 0.3,
            highlight_compress: 1.0,
            highlight_headroom_ev: 0.5,
            highlight_detail: 2.0,
            chroma_vibrance: 0.5,
            chroma_vibrance_cast: 1.0,
            light_hue_keep: 1.0,
            light_chroma: 1.3,
            light_hue_area: 0.5,
            light_lift: 0.5,
            light_red_hue: -6.0,
            finish_saturation: 0.74,
            finish_mid_darken: 0.16,
            finish_soften: 0.3,
            finish_soften_radius: 20.0,
            grain_amount: 0.015,
            grain_size: 8.0,
            grain_colour: 0.5,
            ..Params::default()
        };
        let seed = 99;
        let want = render_seeded(&img, &p, &lut, seed);
        let source = |y0: usize, y1: usize| crate::buf::copy(&img.data[y0 * w * 3..y1 * w * 3]);
        for band in [37, 256, h] {
            let mut got = vec![f32::NAN; w * h * 3];
            let mut next = 0;
            render_bands(
                w,
                h,
                &source,
                &p,
                &lut,
                seed,
                band,
                0..h,
                &mut |y0, rows| {
                    assert_eq!(y0, next);
                    got[y0 * w * 3..][..rows.len()].copy_from_slice(rows);
                    next = y0 + rows.len() / (w * 3);
                },
            );
            assert_eq!(next, h);
            let worst = got
                .iter()
                .zip(&want.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert_eq!(worst, 0.0, "band {band}");
        }
    }

    #[test]
    fn downscale_keeps_the_aspect_and_the_mean() {
        let img = Image::from_vec(400, 300, vec![0.25; 400 * 300 * 3]);
        let small = downscale(&img, 100);
        assert_eq!((small.width, small.height), (100, 75));
        assert!(small.data.iter().all(|v| (v - 0.25).abs() < 1e-6));
    }

    #[test]
    fn downscale_averages_square_roots() {
        // columns alternate 0 and 1: away from the borders the reduced value is ((0 + 1) / 2)^2, not 1 / 2
        let data = (0..40 * 40 * 3).map(|i| ((i / 3) % 2) as f32).collect();
        let small = downscale(&Image::from_vec(40, 40, data), 10);
        let inner = small.data.chunks(30).flat_map(|row| &row[3..27]);
        assert!(inner.into_iter().all(|v| (v - 0.25).abs() < 1e-3));
    }

    #[test]
    fn swapping_the_table_matches_a_fresh_preview() {
        let (w, h) = (37, 23);
        let data: Vec<f32> = (0..w * h * 3)
            .map(|i| 0.02 + ((i * 7919) % 211) as f32 / 60.0)
            .collect();
        let ws = Image::from_vec(w, h, data);
        let table = |k: f32| -> Lut3D {
            let t = (0..27)
                .flat_map(|i| [i as f32 / 26.0 * k, 0.5, 1.0 - i as f32 / 26.0])
                .collect();
            Lut3D::new(3, -8.0, 8.0, 0.18, t)
        };
        let p = Params {
            halation_amount: 0.15,
            light_chroma: 1.3,
            finish_mid_darken: 0.16,
            grain_amount: 0.015,
            ..Params::default()
        };
        let mut pv = Preview::from_frame(ws.clone(), w.max(h), table(1.0)).with_seed(7);
        pv.render(&p);
        pv.set_lut(table(0.6));
        let (got, first) = pv.render(&p);
        assert_eq!(first, 3, "only the table and the steps after it run again");
        let want = render_seeded(&ws, &p, &table(0.6), 7);
        for (a, b) in got.data.iter().zip(&want.data) {
            assert!((a - b).abs() <= 2e-4, "{a} {b}");
        }
    }
}
