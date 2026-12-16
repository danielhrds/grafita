//! JNI entry points for `io.github.danielhrds.grafita.Native`. Data crosses the boundary only
//! through direct ByteBuffers (file contents, parameter text, RGBA pixels) and primitive values,
//! so the bridge needs just two JNI functions and no binding crate. Every entry point is called
//! by the JVM with a valid JNIEnv; handles come from `open` and stay valid until `close`.
#![allow(clippy::missing_safety_doc)]

use std::{
    ffi::c_void,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Mutex,
    time::Instant,
};

use grafita_core::{
    dng::{self, Metadata},
    image::Image,
    jpeg,
    lut::Lut3D,
    params::Params,
    pipeline::{self, Preview},
    scene::{self, Linear},
};

type Env = *mut *const *const c_void;
type Obj = *mut c_void;

/// Positions in the JNI function table (jni.h, JNINativeInterface).
const GET_DIRECT_BUFFER_ADDRESS: usize = 230;
const GET_DIRECT_BUFFER_CAPACITY: usize = 231;

/// The bytes of a direct ByteBuffer.
unsafe fn direct<'a>(env: Env, buf: Obj) -> Result<&'a mut [u8], String> {
    unsafe {
        let table = *env;
        let address: extern "system" fn(Env, Obj) -> *mut u8 =
            std::mem::transmute(*table.add(GET_DIRECT_BUFFER_ADDRESS));
        let capacity: extern "system" fn(Env, Obj) -> i64 =
            std::mem::transmute(*table.add(GET_DIRECT_BUFFER_CAPACITY));
        let (p, n) = (address(env, buf), capacity(env, buf));
        if p.is_null() || n < 0 {
            return Err("not a direct buffer".into());
        }
        Ok(std::slice::from_raw_parts_mut(p, n as usize))
    }
}

static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

/// Runs `f`, turning errors and panics into `fail` plus a message for `lastError`.
fn guard<T>(fail: T, f: impl FnOnce() -> Result<T, String>) -> T {
    let r = catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|e| {
        Err(e
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "internal error".into()))
    });
    r.unwrap_or_else(|e| {
        *LAST_ERROR.lock().unwrap() = e;
        fail
    })
}

fn text(b: &[u8], len: i32) -> Result<&str, String> {
    std::str::from_utf8(&b[..(len.max(0) as usize).min(b.len())]).map_err(|e| e.to_string())
}

/// White balance parameters: a change re-colours the reduced frame before the film steps.
/// Exposure is not among them: the preview applies it as a gain on the kept frame.
fn scene_key(p: &Params) -> [f32; 5] {
    [
        p.wb_adaptation,
        p.wb_temperature,
        p.wb_tint,
        p.wb_fixed_kelvin,
        p.wb_fixed_duv,
    ]
}

/// One preview size: the reduced camera RGB, its preview and the white balance it was coloured
/// with. Each size keeps its own step caches, so switching between them costs nothing.
struct View {
    lin: Image,
    preview: Preview,
    scene_key: [f32; 5],
}

struct Session {
    md: Metadata,
    /// normalized camera RGB at full resolution
    lin: Linear,
    exposure: scene::ExposureStats,
    look: Params,
    lut: Lut3D,
    /// 0: the preview shown at rest; 1: a smaller one shown while a slider moves
    views: Vec<View>,
    /// upright size of the full image
    full: (usize, usize),
    /// opened from the file's reduced image, for the preview only: `lin` is not the full image
    reduced: bool,
    /// grain seed, from the file's bytes
    seed: u64,
    info: String,
    /// time of each part of the last preview render
    timings: String,
    /// automatic exposure of the last preview render: EV, and whether a limit held it back
    auto: String,
}

fn params(s: &Session, overrides: &str) -> Result<Params, String> {
    let mut p = s.look.clone();
    p.apply(overrides).map_err(|e| e.to_string())?;
    Ok(p)
}

/// The parameters with the manual exposure taken out (the preview adds it as a gain).
fn without_exposure(p: &Params) -> Params {
    Params {
        exposure_ev: 0.0,
        ..p.clone()
    }
}

/// The preview's exposure gain: the automatic correction and the manual exposure, both of
/// which the preview applies on a frame coloured without them.
fn exposure_gain(s: &scene::ExposureStats, p: &Params) -> f32 {
    (s.auto_ev(p) + p.exposure_ev as f64).exp2() as f32
}

fn scene_frame(md: &Metadata, auto_ev: f64, lin: &Image, p: &Params) -> Image {
    let (m, _, _) = scene::scene_matrix(md, p, auto_ev);
    scene::apply_matrix_oriented(lin, &m, md.orientation)
}

fn to_rgba(img: &Image, out: &mut [u8]) -> Result<(), String> {
    let n = img.width * img.height;
    if out.len() < n * 4 {
        return Err(format!(
            "output buffer holds {} bytes, needs {}",
            out.len(),
            n * 4
        ));
    }
    grafita_core::parallel::for_chunks(&mut out[..n * 4], img.width * 4, |start, o: &mut [u8]| {
        let src = &img.data[start / 4 * 3..];
        for (px, s) in o
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<3>().0)
        {
            for c in 0..3 {
                px[c] = (s[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
            px[3] = 255;
        }
    });
    Ok(())
}

/// Writes `bitmap` (RGBA 8888) as a JPEG of `quality` with full-resolution colour to the open
/// file `fd`, which stays open. Returns microseconds, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_encodeJpeg(
    env: Env,
    _: Obj,
    bitmap: Obj,
    quality: i32,
    fd: i32,
) -> i64 {
    use std::{fs::File, io::Write, mem::ManuallyDrop, os::fd::FromRawFd};
    guard(-1, || {
        let t = Instant::now();
        let bmp = unsafe { Locked::new(env, bitmap)? };
        let (w, h, stride) = (bmp.width, bmp.height, bmp.stride);
        let px = unsafe { std::slice::from_raw_parts(bmp.pixels, (h - 1) * stride + w * 4) };
        // the caller owns the descriptor and closes it
        let file = ManuallyDrop::new(unsafe { File::from_raw_fd(fd) });
        let mut out = std::io::BufWriter::with_capacity(1 << 20, &*file);
        jpeg::encode(&mut out, px, w, h, stride, 4, quality.clamp(1, 100) as u8)
            .and_then(|()| out.flush())
            .map_err(|e| format!("JPEG: {e}"))?;
        Ok(t.elapsed().as_micros() as i64)
    })
}

fn session<'a>(h: i64) -> Result<&'a mut Session, String> {
    if h == 0 {
        return Err("no photo open".into());
    }
    Ok(unsafe { &mut *(h as *mut Session) })
}

/// Opens a DNG: decodes it, repairs hot pixels, measures the automatic exposure and prepares
/// the preview. Returns a handle, or 0 on failure. With `reduced`, only the file's reduced image
/// is decoded (see `dng::read_reduced`), with no hot pixel repair, for a first preview while the
/// full image is opened; such a session cannot export, and fails to open (0) where the file has
/// no reduced image.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_open(
    env: Env,
    _: Obj,
    dng_buf: Obj,
    dng_len: i32,
    lut_buf: Obj,
    lut_len: i32,
    look_buf: Obj,
    look_len: i32,
    long_side: i32,
    drag_side: i32,
    reduced: u8,
) -> i64 {
    let reduced = reduced != 0;
    guard(0, || {
        let (dng_bytes, lut_bytes, look_bytes) = unsafe {
            (
                direct(env, dng_buf)?,
                direct(env, lut_buf)?,
                direct(env, look_buf)?,
            )
        };
        let look = Params::parse(text(look_bytes, look_len)?).map_err(|e| e.to_string())?;
        let lut = Lut3D::from_bytes(&lut_bytes[..(lut_len.max(0) as usize).min(lut_bytes.len())])
            .map_err(|e| format!("film table: {e}"))?;
        let t = Instant::now();
        let seed = dng::seed(&dng_bytes[..(dng_len.max(0) as usize).min(dng_bytes.len())]);
        let bytes = &dng_bytes[..(dng_len.max(0) as usize).min(dng_bytes.len())];
        let raw = if reduced {
            dng::read_reduced(bytes)
                .map_err(|e| format!("DNG: {e}"))?
                .ok_or("no reduced image")?
        } else {
            dng::read(bytes).map_err(|e| format!("DNG: {e}"))?
        };
        let t_decode = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let md = raw.md.clone();
        let size = if reduced {
            (md.default_crop[2], md.default_crop[3])
        } else {
            (raw.width, raw.height)
        };
        let (lin, hot) = if reduced {
            (Linear::Raw(raw), 0)
        } else {
            Linear::new(raw, &look)
        };
        let sides = [long_side, drag_side].map(|side| side.max(64) as usize);
        let (exposure, smalls) = scene::measure_and_downscale(&lin, &md, &sides);
        let auto_ev = exposure.auto_ev(&look);
        let views = smalls
            .into_iter()
            .map(|small| {
                let frame = scene_frame(&md, 0.0, &small, &without_exposure(&look));
                let mut preview =
                    Preview::from_frame(frame, size.0.max(size.1), lut.clone()).with_seed(seed);
                preview.set_exposure(exposure_gain(&exposure, &look));
                View {
                    lin: small,
                    preview,
                    scene_key: scene_key(&look),
                }
            })
            .collect();
        let full = if (5..=8).contains(&md.orientation) {
            (size.1, size.0)
        } else {
            size
        };
        let info = format!(
            "{} x {}  {:.0} K  auto {:+.2} EV  hot pixels {hot}  decode {:.2} s  prepare {:.2} s",
            full.0,
            full.1,
            scene::camera_to_xyz(&md).cct,
            auto_ev,
            t_decode,
            t.elapsed().as_secs_f64()
        );
        let s = Session {
            md,
            lin,
            exposure,
            look,
            lut,
            views,
            full,
            reduced,
            seed,
            info,
            timings: String::new(),
            auto: String::new(),
        };
        Ok(Box::into_raw(Box::new(s)) as i64)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_close(_: Env, _: Obj, h: i64) {
    if h != 0 {
        drop(unsafe { Box::from_raw(h as *mut Session) });
    }
}

/// Width (`which` 0) or height (1) of the preview, of the full image (2, 3), or of the preview
/// shown while a slider moves (4, 5), upright.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_size(
    _: Env,
    _: Obj,
    h: i64,
    which: i32,
) -> i32 {
    guard(0, || {
        let s = session(h)?;
        let (rest, drag) = (s.views[0].preview.frame(), s.views[1].preview.frame());
        Ok(match which {
            0 => rest.width,
            1 => rest.height,
            2 => s.full.0,
            3 => s.full.1,
            4 => drag.width,
            _ => drag.height,
        } as i32)
    })
}

/// Renders preview `view` (0 at rest, 1 while dragging) with the look plus `key = value`
/// overrides into RGBA pixels. Returns the time taken in microseconds, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_render(
    env: Env,
    _: Obj,
    h: i64,
    params_buf: Obj,
    params_len: i32,
    out_buf: Obj,
    view: i32,
) -> i64 {
    guard(-1, || {
        let t = Instant::now();
        let s = session(h)?;
        let (pb, out) = unsafe { (direct(env, params_buf)?, direct(env, out_buf)?) };
        let p = params(s, text(pb, params_len)?)?;
        let t_params = t.elapsed();
        let (md, exposure) = (&s.md, s.exposure);
        let v = s
            .views
            .get_mut(view.clamp(0, 1) as usize)
            .ok_or("no such view")?;
        if scene_key(&p) != v.scene_key {
            let frame = scene_frame(md, 0.0, &v.lin, &without_exposure(&p));
            v.preview.set_frame(frame);
            v.scene_key = scene_key(&p);
        }
        let t_frame = t.elapsed();
        v.preview.set_exposure(exposure_gain(&exposure, &p));
        let auto = format!(
            "{} {}",
            exposure.auto_ev(&p),
            exposure.auto_limited(&p) as u8
        );
        let (img, first) = v.preview.render(&p);
        let t_render = t.elapsed();
        to_rgba(img, out)?;
        let t_rgba = t.elapsed();
        let ms = |a: std::time::Duration, b: std::time::Duration| (b - a).as_secs_f64() * 1e3;
        s.auto = auto;
        s.timings = format!(
            "view {view}  threads {}  params {:.1}  frame {:.1}  render from {} {:.1}  rgba {:.1} ms",
            grafita_core::parallel::threads(),
            t_params.as_secs_f64() * 1e3,
            ms(t_params, t_frame),
            pipeline::STEPS.get(first).copied().unwrap_or("-"),
            ms(t_frame, t_render),
            ms(t_render, t_rgba)
        );
        Ok(t_rgba.as_micros() as i64)
    })
}

/// Upright size of an export whose long side is at most `long_side` (0: full size), packed as
/// width << 32 | height.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_exportSize(
    _: Env,
    _: Obj,
    h: i64,
    long_side: i32,
) -> i64 {
    guard(0, || {
        let s = session(h)?;
        if s.reduced {
            return Err("the photo is still opening".into());
        }
        let (w, ht) = (s.lin.width(), s.lin.height());
        let (w, ht) = match long_side {
            n if n > 0 => pipeline::downscaled_size(w, ht, n as usize),
            _ => (w, ht),
        };
        let (w, ht) = if (5..=8).contains(&s.md.orientation) {
            (ht, w)
        } else {
            (w, ht)
        };
        Ok(((w as i64) << 32) | ht as i64)
    })
}

#[repr(C)]
struct BitmapInfo {
    width: u32,
    height: u32,
    stride: u32,
    format: i32,
    flags: u32,
}

const BITMAP_RGBA_8888: i32 = 1;

#[link(name = "jnigraphics")]
unsafe extern "C" {
    fn AndroidBitmap_getInfo(env: Env, bitmap: Obj, info: *mut BitmapInfo) -> i32;
    fn AndroidBitmap_lockPixels(env: Env, bitmap: Obj, pixels: *mut *mut c_void) -> i32;
    fn AndroidBitmap_unlockPixels(env: Env, bitmap: Obj) -> i32;
}

/// The pixels of an RGBA_8888 Bitmap, locked until dropped.
struct Locked {
    env: Env,
    bitmap: Obj,
    pixels: *mut u8,
    width: usize,
    height: usize,
    stride: usize,
}

impl Locked {
    unsafe fn new(env: Env, bitmap: Obj) -> Result<Self, String> {
        let mut info = BitmapInfo {
            width: 0,
            height: 0,
            stride: 0,
            format: 0,
            flags: 0,
        };
        if unsafe { AndroidBitmap_getInfo(env, bitmap, &mut info) } != 0 {
            return Err("not a bitmap".into());
        }
        if info.format != BITMAP_RGBA_8888 {
            return Err(format!("bitmap format {} is not RGBA 8888", info.format));
        }
        let mut pixels = std::ptr::null_mut();
        if unsafe { AndroidBitmap_lockPixels(env, bitmap, &mut pixels) } != 0 || pixels.is_null() {
            return Err("bitmap pixels could not be locked".into());
        }
        Ok(Self {
            env,
            bitmap,
            pixels: pixels as *mut u8,
            width: info.width as usize,
            height: info.height as usize,
            stride: info.stride as usize,
        })
    }

    /// Row `y` of the bitmap.
    fn row(&mut self, y: usize) -> &mut [u8] {
        assert!(y < self.height);
        unsafe { std::slice::from_raw_parts_mut(self.pixels.add(y * self.stride), self.width * 4) }
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        unsafe { AndroidBitmap_unlockPixels(self.env, self.bitmap) };
    }
}

/// Renders the image, at full resolution or reduced so its long side is at most `long_side`
/// (when above 0), a band of rows at a time, and writes the part of it that starts at
/// (`x`, `y`) and is as large as `bitmap` into `bitmap`. Each band peaks near `budget` bytes.
/// Returns microseconds, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_export(
    env: Env,
    _: Obj,
    h: i64,
    params_buf: Obj,
    params_len: i32,
    bitmap: Obj,
    long_side: i32,
    x: i32,
    y: i32,
    budget: i64,
    dither: u8,
) -> i64 {
    guard(-1, || {
        let t = Instant::now();
        let s = session(h)?;
        if s.reduced {
            return Err("the photo is still opening".into());
        }
        let pb = unsafe { direct(env, params_buf)? };
        let p = params(s, text(pb, params_len)?)?;
        let mut out = unsafe { Locked::new(env, bitmap)? };
        let long = long_side as usize;
        let (fw, fh) = (s.lin.width(), s.lin.height());
        let small = (long_side > 0 && long < fw.max(fh)).then(|| {
            let rows = |y0: usize, y1: usize| s.lin.rows(y0, y1);
            Linear::Image(pipeline::downscale_rows(fw, fh, &rows, long))
        });
        let lin = small.as_ref().unwrap_or(&s.lin);
        let (m, _, _) = scene::scene_matrix(&s.md, &p, s.exposure.auto_ev(&p));
        let orientation = s.md.orientation;
        let (w, ht) = lin.oriented_size(orientation);
        let (x, y) = (x.max(0) as usize, y.max(0) as usize);
        if x + out.width > w || y + out.height > ht {
            return Err(format!(
                "a {} x {} bitmap at ({x}, {y}) does not fit in {w} x {ht}",
                out.width, out.height
            ));
        }
        let source = |y0: usize, y1: usize| lin.oriented_rows(&m, orientation, y0, y1);
        let band = pipeline::band_rows(w, ht, &p, budget.max(0) as usize);
        let (cw, ch) = (out.width, out.height);
        pipeline::render_bands(
            w,
            ht,
            &source,
            &p,
            &s.lut,
            s.seed,
            band,
            y..y + ch,
            &mut |y0, rows| {
                let n = rows.len() / (3 * w);
                let first = y0.max(y);
                let last = (y0 + n).min(y + ch);
                for r in first..last {
                    let src = &rows[((r - y0) * w + x) * 3..][..cw * 3];
                    for (i, (px, s)) in out
                        .row(r - y)
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(src.as_chunks::<3>().0)
                        .enumerate()
                    {
                        let k = (r * w + x + i) as u32;
                        for c in 0..3 {
                            px[c] = if dither != 0 {
                                jpeg::dithered(s[c], k, c as u32)
                            } else {
                                (s[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                            };
                        }
                        px[3] = 255;
                    }
                }
            },
        );
        drop(out);
        drop(small);
        grafita_core::buf::trim();
        Ok(t.elapsed().as_micros() as i64)
    })
}

/// Writes UTF-8 text into `out` and returns its length: the photo summary (`what` 0), the last
/// error message (1), the time of each part of the last preview render (2), the parameter
/// table (3, needs no photo; see `params::specs_text`) or the white the camera estimated, as
/// `cct duv` (4).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_text(
    env: Env,
    _: Obj,
    h: i64,
    what: i32,
    out_buf: Obj,
) -> i32 {
    guard(0, || {
        let out = unsafe { direct(env, out_buf)? };
        let t = match what {
            0 => session(h)?.info.clone(),
            2 => session(h)?.timings.clone(),
            3 => grafita_core::params::specs_text(),
            4 => {
                let c = scene::camera_to_xyz(&session(h)?.md);
                format!("{} {}", c.cct, c.duv)
            }
            5 => session(h)?.auto.clone(),
            _ => LAST_ERROR.lock().unwrap().clone(),
        };
        let n = t.len().min(out.len());
        out[..n].copy_from_slice(&t.as_bytes()[..n]);
        Ok(n as i32)
    })
}

/// The look's value of a parameter named in `key_buf`, or NaN when unknown.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_get(
    env: Env,
    _: Obj,
    h: i64,
    key_buf: Obj,
    key_len: i32,
) -> f32 {
    guard(f32::NAN, || {
        let kb = unsafe { direct(env, key_buf)? };
        Ok(session(h)?.look.get(text(kb, key_len)?).unwrap_or(f32::NAN))
    })
}

/// Replaces the film table of the open photo; the next renders use it. Returns 0, or -1 on error.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_io_github_danielhrds_grafita_Native_setLut(
    env: Env,
    _: Obj,
    h: i64,
    lut_buf: Obj,
    lut_len: i32,
) -> i32 {
    guard(-1, || {
        let s = session(h)?;
        let b = unsafe { direct(env, lut_buf)? };
        let lut = Lut3D::from_bytes(&b[..(lut_len.max(0) as usize).min(b.len())])
            .map_err(|e| e.to_string())?;
        for v in &mut s.views {
            v.preview.set_lut(lut.clone());
        }
        s.lut = lut;
        Ok(0)
    })
}
