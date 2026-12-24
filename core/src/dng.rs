//! Reader for DNG files: LinearRaw (demosaiced RGB, as written by Samsung Expert RAW, in JPEG
//! XL or lossless JPEG) and uncompressed 2 × 2 Bayer mosaics (as written by Camera2 apps). TIFF
//! structure, the DNG colour and crop tags, and decoding of the image data. Produces camera RGB
//! normalized so that black is 0 and WhiteLevel is 1, cropped to ActiveArea and then
//! DefaultCrop, in sensor orientation.

use std::io;
use std::ops::Range;

use crate::{image::Image, parallel};

pub const PHOTOMETRIC_LINEAR_RAW: u32 = 34892;
pub const PHOTOMETRIC_CFA: u32 = 32803;
pub const COMPRESSION_NONE: u32 = 1;
pub const COMPRESSION_JPEG_XL: u32 = 52546;
pub const COMPRESSION_LOSSLESS_JPEG: u32 = 7;

pub type M64 = [[f64; 3]; 3];

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

#[derive(Clone, Copy)]
struct Tiff<'a> {
    b: &'a [u8],
    le: bool,
}

impl<'a> Tiff<'a> {
    fn bytes(&self, at: usize, n: usize) -> io::Result<&'a [u8]> {
        self.b
            .get(at..at.checked_add(n).ok_or_else(|| bad("offset overflow"))?)
            .ok_or_else(|| bad("truncated file"))
    }

    fn u16(&self, at: usize) -> io::Result<u16> {
        let s: [u8; 2] = self.bytes(at, 2)?.try_into().unwrap();
        Ok(if self.le {
            u16::from_le_bytes(s)
        } else {
            u16::from_be_bytes(s)
        })
    }

    fn u32(&self, at: usize) -> io::Result<u32> {
        let s: [u8; 4] = self.bytes(at, 4)?.try_into().unwrap();
        Ok(if self.le {
            u32::from_le_bytes(s)
        } else {
            u32::from_be_bytes(s)
        })
    }

    fn u64(&self, at: usize) -> io::Result<u64> {
        let s: [u8; 8] = self.bytes(at, 8)?.try_into().unwrap();
        Ok(if self.le {
            u64::from_le_bytes(s)
        } else {
            u64::from_be_bytes(s)
        })
    }

    fn ifd(&self, at: usize) -> io::Result<Vec<Entry<'a>>> {
        let n = self.u16(at)? as usize;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let e = at + 2 + 12 * i;
            let (tag, typ, count) = (self.u16(e)?, self.u16(e + 2)?, self.u32(e + 4)? as usize);
            let size = match typ {
                1 | 2 | 6 | 7 => 1,
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 => 8,
                _ => continue,
            };
            let len = size * count;
            let data = if len <= 4 {
                self.bytes(e + 8, len)?
            } else {
                self.bytes(self.u32(e + 8)? as usize, len)?
            };
            out.push(Entry {
                tiff: *self,
                tag,
                typ,
                count,
                data,
            });
        }
        Ok(out)
    }
}

struct Entry<'a> {
    tiff: Tiff<'a>,
    tag: u16,
    typ: u16,
    count: usize,
    data: &'a [u8],
}

impl Entry<'_> {
    /// Numeric values; rationals as numerator / denominator.
    fn nums(&self) -> io::Result<Vec<f64>> {
        let t = Tiff {
            b: self.data,
            le: self.tiff.le,
        };
        (0..self.count)
            .map(|i| {
                Ok(match self.typ {
                    1 | 7 => self.data[i] as f64,
                    6 => self.data[i] as i8 as f64,
                    3 => t.u16(2 * i)? as f64,
                    8 => t.u16(2 * i)? as i16 as f64,
                    4 | 13 => t.u32(4 * i)? as f64,
                    9 => t.u32(4 * i)? as i32 as f64,
                    5 => t.u32(8 * i)? as f64 / t.u32(8 * i + 4)? as f64,
                    10 => t.u32(8 * i)? as i32 as f64 / t.u32(8 * i + 4)? as i32 as f64,
                    11 => f32::from_bits(t.u32(4 * i)?) as f64,
                    12 => f64::from_bits(t.u64(8 * i)?),
                    _ => return Err(bad("not a numeric tag")),
                })
            })
            .collect()
    }

    fn num(&self) -> io::Result<f64> {
        self.nums()?
            .first()
            .copied()
            .ok_or_else(|| bad("empty tag"))
    }

    fn text(&self) -> String {
        let s = self.data.split(|&c| c == 0).next().unwrap_or(&[]);
        String::from_utf8_lossy(s).trim().to_string()
    }
}

fn find<'a, 'b>(ifd: &'b [Entry<'a>], tag: u16) -> Option<&'b Entry<'a>> {
    ifd.iter().find(|e| e.tag == tag)
}

/// One opcode of an OpcodeList tag (always big-endian).
#[derive(Clone, Debug)]
pub struct Opcode {
    pub id: u32,
    pub flags: u32,
    pub data: Vec<u8>,
}

impl Opcode {
    pub fn optional(&self) -> bool {
        self.flags & 1 != 0
    }

    /// A GainMap whose gains are all 1 changes nothing.
    pub fn is_identity_gain_map(&self) -> bool {
        let d = &self.data;
        let be = |at: usize| {
            d.get(at..at + 4)
                .map(|s| u32::from_be_bytes(s.try_into().unwrap()))
        };
        let (Some(nv), Some(nh), Some(planes)) = (be(32), be(36), be(72)) else {
            return false;
        };
        let n = nv as usize * nh as usize * planes as usize;
        self.id == 9 && (0..n).all(|i| be(76 + 4 * i).is_some_and(|g| f32::from_bits(g) == 1.0))
    }
}

fn opcode_list(blob: &[u8]) -> io::Result<Vec<Opcode>> {
    let t = Tiff { b: blob, le: false };
    let count = t.u32(0)? as usize;
    let mut at = 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let (id, flags, size) = (t.u32(at)?, t.u32(at + 8)?, t.u32(at + 12)? as usize);
        out.push(Opcode {
            id,
            flags,
            data: t.bytes(at + 16, size)?.to_vec(),
        });
        at += 16 + size;
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct Metadata {
    pub make: String,
    pub model: String,
    pub unique_camera_model: String,
    pub width: usize,
    pub height: usize,
    pub bits_per_sample: u32,
    pub compression: u32,
    pub orientation: u32,
    /// BlackLevel repeat pattern: rows, columns, then rows * columns * 3 values.
    pub black_dim: (usize, usize),
    pub black: Vec<f64>,
    pub white: [f64; 3],
    pub as_shot_neutral: [f64; 3],
    pub baseline_exposure: f64,
    pub color_matrix: [Option<M64>; 2],
    pub forward_matrix: [Option<M64>; 2],
    pub camera_calibration: [Option<M64>; 2],
    pub calibration_illuminant: [u32; 2],
    pub analog_balance: [f64; 3],
    /// top, left, bottom, right
    pub active_area: [usize; 4],
    /// origin x, origin y, width, height
    pub default_crop: [usize; 4],
    pub opcodes: Vec<(String, Vec<Opcode>)>,
    pub iso: Option<u32>,
    pub exposure_time: Option<f64>,
    pub f_number: Option<f64>,
    /// Colours of a 2 × 2 Bayer pattern (0 red, 1 green, 2 blue) from the top left of
    /// ActiveArea, row by row; None for LinearRaw.
    pub cfa: Option<[u8; 4]>,
}

fn matrix(ifd: &[Entry], tag: u16) -> io::Result<Option<M64>> {
    let Some(e) = find(ifd, tag) else {
        return Ok(None);
    };
    let v = e.nums()?;
    if v.len() != 9 {
        return Err(bad(format!("tag {tag}: expected a 3x3 matrix")));
    }
    Ok(Some([
        [v[0], v[1], v[2]],
        [v[3], v[4], v[5]],
        [v[6], v[7], v[8]],
    ]))
}

fn vec3(ifd: &[Entry], tag: u16) -> io::Result<Option<[f64; 3]>> {
    let Some(e) = find(ifd, tag) else {
        return Ok(None);
    };
    let v = e.nums()?;
    match v.len() {
        1 => Ok(Some([v[0]; 3])),
        3 => Ok(Some([v[0], v[1], v[2]])),
        _ => Err(bad(format!("tag {tag}: expected 3 values"))),
    }
}

struct Layout {
    /// (offset, byte count, x, y, width, height) of each strip or tile
    segments: Vec<(usize, usize, usize, usize, usize, usize)>,
}

/// Reads the main image IFD of a DNG file: metadata, plus where the image data is.
fn parse(b: &[u8]) -> io::Result<(Metadata, Layout)> {
    let le = match b.get(..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        _ => return Err(bad("not a TIFF file")),
    };
    let t = Tiff { b, le };
    if t.u16(2)? != 42 {
        return Err(bad("not a TIFF file"));
    }
    let ifd0 = t.ifd(t.u32(4)? as usize)?;
    if find(&ifd0, 50706).is_none() {
        return Err(bad("not a DNG (no DNGVersion tag)"));
    }
    // The raw image is IFD 0 or one of its SubIFDs: the one with NewSubFileType 0.
    let mut main = None;
    let full_res = |ifd: &[Entry]| {
        find(ifd, 254)
            .map_or(Ok(0.0), |e| e.num())
            .map(|v| v == 0.0)
    };
    if full_res(&ifd0)? {
        main = Some(t.ifd(t.u32(4)? as usize)?);
    } else if let Some(subs) = find(&ifd0, 330) {
        for off in subs.nums()? {
            let ifd = t.ifd(off as usize)?;
            if full_res(&ifd)? {
                main = Some(ifd);
                break;
            }
        }
    }
    let img = main.ok_or_else(|| bad("no full-resolution image"))?;
    let num = |tag: u16| find(&img, tag).map(|e| e.num()).transpose();
    let need = |tag: u16| num(tag)?.ok_or_else(|| bad(format!("missing tag {tag}")));

    let photometric = need(262)? as u32;
    let cfa = match photometric {
        PHOTOMETRIC_LINEAR_RAW => None,
        PHOTOMETRIC_CFA => {
            let dim = find(&img, 33421)
                .ok_or_else(|| bad("missing CFARepeatPatternDim"))?
                .nums()?;
            let pattern = find(&img, 33422)
                .ok_or_else(|| bad("missing CFAPattern"))?
                .nums()?;
            if dim != [2.0, 2.0] || pattern.len() != 4 {
                return Err(bad("only 2 x 2 CFA patterns are supported"));
            }
            if let Some(e) = find(&img, 50710) {
                if e.nums()? != [0.0, 1.0, 2.0] {
                    return Err(bad("CFAPlaneColor other than red, green, blue"));
                }
            }
            if find(&img, 50711).map_or(Ok(1.0), |e| e.num())? != 1.0 {
                return Err(bad("CFALayout other than rectangular"));
            }
            let p: Vec<u8> = pattern.iter().map(|&v| v as u8).collect();
            let mut sites = p.clone();
            sites.sort();
            if sites != [0, 1, 1, 2] {
                return Err(bad("CFA pattern is not Bayer"));
            }
            Some([p[0], p[1], p[2], p[3]])
        }
        _ => {
            return Err(bad(format!(
                "photometric {photometric} not supported, only LinearRaw and CFA"
            )));
        }
    };
    for (tag, name) in [
        (50712, "LinearizationTable"),
        (50715, "BlackLevelDeltaH"),
        (50716, "BlackLevelDeltaV"),
    ] {
        if find(&img, tag).is_some() {
            return Err(bad(format!("{name} not supported yet")));
        }
    }
    let samples = num(277)?.unwrap_or(1.0) as usize;
    let want = if cfa.is_some() { 1 } else { 3 };
    if samples != want {
        return Err(bad(format!("{samples} samples per pixel, expected {want}")));
    }
    if num(284)?.unwrap_or(1.0) != 1.0 {
        return Err(bad("planar layout not supported"));
    }
    let (width, height) = (need(256)? as usize, need(257)? as usize);

    let mut segments = Vec::new();
    if let (Some(offs), Some(counts)) = (find(&img, 324), find(&img, 325)) {
        let (tw, th) = (need(322)? as usize, need(323)? as usize);
        let across = width.div_ceil(tw);
        for (i, (o, n)) in offs.nums()?.into_iter().zip(counts.nums()?).enumerate() {
            let (x, y) = ((i % across) * tw, (i / across) * th);
            segments.push((o as usize, n as usize, x, y, tw, th));
        }
    } else {
        let offs = find(&img, 273)
            .ok_or_else(|| bad("no image data"))?
            .nums()?;
        let counts = find(&img, 279)
            .ok_or_else(|| bad("no strip sizes"))?
            .nums()?;
        let rows = num(278)?.map_or(height, |r| (r as usize).min(height));
        for (i, (o, n)) in offs.into_iter().zip(counts).enumerate() {
            segments.push((o as usize, n as usize, 0, i * rows, width, rows));
        }
    }

    let (br, bc) = match find(&img, 50713) {
        Some(e) => {
            let v = e.nums()?;
            (v[0] as usize, v[1] as usize)
        }
        None => (1, 1),
    };
    let black = match find(&img, 50714) {
        None => vec![0.0; br * bc * 3],
        Some(e) => {
            let v = e.nums()?;
            if v.len() == 1 {
                vec![v[0]; br * bc * 3]
            } else if v.len() == br * bc * 3 {
                v
            } else if v.len() == br * bc {
                v.iter().flat_map(|&x| [x; 3]).collect()
            } else {
                return Err(bad("BlackLevel size does not match BlackLevelRepeatDim"));
            }
        }
    };
    let active = match find(&img, 50829) {
        Some(e) => {
            let v = e.nums()?;
            [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize]
        }
        None => [0, 0, height, width],
    };
    let crop = match (find(&img, 50719), find(&img, 50720)) {
        (Some(o), Some(s)) => {
            let (o, s) = (o.nums()?, s.nums()?);
            [o[0] as usize, o[1] as usize, s[0] as usize, s[1] as usize]
        }
        _ => [0, 0, active[3] - active[1], active[2] - active[0]],
    };

    // Colour tags live in IFD 0 even when the raw image is a SubIFD.
    let mut opcodes = Vec::new();
    for (tag, name) in [
        (51008, "OpcodeList1"),
        (51009, "OpcodeList2"),
        (51022, "OpcodeList3"),
    ] {
        if let Some(e) = find(&img, tag) {
            opcodes.push((name.to_string(), opcode_list(e.data)?));
        }
    }
    let exif = match find(&ifd0, 34665) {
        Some(e) => t.ifd(e.num()? as usize)?,
        None => Vec::new(),
    };
    let exif_num = |tag: u16| find(&exif, tag).map(|e| e.num()).transpose();
    let text = |tag: u16| find(&ifd0, tag).map(|e| e.text()).unwrap_or_default();
    let ill = |tag: u16| {
        find(&ifd0, tag)
            .map_or(Ok(0.0), |e| e.num())
            .map(|v| v as u32)
    };

    let md = Metadata {
        make: text(271),
        model: text(272),
        unique_camera_model: text(50708),
        width,
        height,
        bits_per_sample: need(258)? as u32,
        compression: num(259)?.unwrap_or(1.0) as u32,
        orientation: find(&ifd0, 274).map_or(Ok(1.0), |e| e.num())? as u32,
        black_dim: (br, bc),
        black,
        white: vec3(&img, 50717)?.ok_or_else(|| bad("missing WhiteLevel"))?,
        as_shot_neutral: vec3(&ifd0, 50728)?.ok_or_else(|| bad("missing AsShotNeutral"))?,
        baseline_exposure: find(&ifd0, 50730).map_or(Ok(0.0), |e| e.num())?,
        color_matrix: [matrix(&ifd0, 50721)?, matrix(&ifd0, 50722)?],
        forward_matrix: [matrix(&ifd0, 50964)?, matrix(&ifd0, 50965)?],
        camera_calibration: [matrix(&ifd0, 50723)?, matrix(&ifd0, 50724)?],
        calibration_illuminant: [ill(50778)?, ill(50779)?],
        analog_balance: vec3(&ifd0, 50727)?.unwrap_or([1.0; 3]),
        active_area: active,
        default_crop: crop,
        opcodes,
        iso: exif_num(34855)?.map(|v| v as u32),
        exposure_time: exif_num(33434)?,
        f_number: exif_num(33437)?,
        cfa,
    };
    if md.color_matrix[0].is_none() {
        return Err(bad("missing ColorMatrix1"));
    }
    Ok((md, Layout { segments }))
}

/// Fails on opcodes that would change the image and are not implemented. Mosaics apply the
/// GainMap opcodes of OpcodeList2.
fn check_opcodes(md: &Metadata) -> io::Result<()> {
    for (list, ops) in &md.opcodes {
        for op in ops {
            let applied = md.cfa.is_some() && list == "OpcodeList2" && op.id == 9;
            if !(applied || op.optional() || op.is_identity_gain_map()) {
                return Err(bad(format!(
                    "{list} contains non-optional opcode {}, not implemented",
                    op.id
                )));
            }
        }
    }
    Ok(())
}

/// Decodes one JPEG XL codestream into integer samples (3 per pixel, row-major).
/// Rows of a lossy (VarDCT) JPEG XL image rendered at a time: the decoder's buffers then cover
/// one strip instead of the whole frame (about 4.8 GB of them for a 200 MP photo). A multiple
/// of the 256-pixel group size. Lossless (Modular) images are rendered whole, which is faster
/// and lighter for them.
const JXL_STRIP_ROWS: usize = 2048;

fn decode_jxl(data: &[u8]) -> io::Result<(usize, usize, Vec<u16>)> {
    let mut image = jxl_oxide::JxlImage::builder()
        .read(data)
        .map_err(|e| bad(format!("JPEG XL: {e}")))?;
    let (w, h) = (image.width() as usize, image.height() as usize);
    // The codestream's own depth, which can differ from the TIFF BitsPerSample.
    let bits = image.image_header().metadata.bit_depth.bits_per_sample();
    let vardct = image
        .frame_header(0)
        .is_some_and(|f| f.encoding == jxl_oxide::frame::Encoding::VarDct);
    let strip = if vardct { JXL_STRIP_ROWS } else { h };
    let mut out = Vec::new();
    for y0 in (0..h).step_by(strip) {
        let rows = strip.min(h - y0);
        if rows < h {
            image.set_image_region(jxl_oxide::CropInfo {
                width: w as u32,
                height: rows as u32,
                left: 0,
                top: y0 as u32,
            });
        }
        let render = image
            .render_frame_cropped(0)
            .map_err(|e| bad(format!("JPEG XL: {e}")))?;
        let mut stream = render.stream_no_alpha();
        if stream.channels() != 3 {
            return Err(bad(format!(
                "JPEG XL tile has {} channels",
                stream.channels()
            )));
        }
        if (stream.width() as usize, stream.height() as usize) != (w, rows) {
            return Err(bad("JPEG XL region of an unexpected size"));
        }
        // allocated once the decoder has let go of its working buffers
        if out.is_empty() {
            out = vec![0u16; w * h * 3];
        }
        stream.write_to_buffer(&mut out[y0 * w * 3..(y0 + rows) * w * 3]);
    }
    // Samples come back rescaled from the codestream's bit depth to 16 bits. Rounding the
    // inverse scaling recovers them exactly: the 16-bit rounding error is at most half a step
    // there, which shrinks below a quarter of a step at the lower depth.
    if bits < 16 {
        let k = ((1u32 << bits) - 1) as f32 / 65535.0;
        parallel::for_chunks(&mut out, w * 3, |_, o: &mut [u16]| {
            for v in o {
                *v = (*v as f32 * k).round() as u16;
            }
        });
    }
    Ok((w, h, out))
}

/// The 1:8 image of a lossy (VarDCT) JPEG XL codestream, from its LF coefficients alone: the
/// mean of each 8 x 8 block, in the same samples [`decode_jxl`] gives, without decoding the
/// rest. None for other codestreams. The adaptive smoothing of the LF image is left out; on a
/// 200 MP photo the result is within 1.1 % (RMS) of 8 x 8 means of the full decode.
fn decode_jxl_lf(data: &[u8]) -> io::Result<Option<(usize, usize, Vec<u16>)>> {
    use jxl_color::{
        ColorEncodingWithProfile, ColorTransform, EnumColourEncoding, RenderingIntent,
    };
    use jxl_image::color::ColourEncoding;
    let err = |e: &dyn std::fmt::Display| bad(format!("JPEG XL: {e}"));
    let image = jxl_oxide::JxlImage::builder()
        .read(data)
        .map_err(|e| err(&e))?;
    let header = image.image_header();
    let Some(frame) = image.frame(0) else {
        return Ok(None);
    };
    let fh = frame.header();
    let target = match &header.metadata.colour_encoding {
        ColourEncoding::Enum(e) => e.clone(),
        ColourEncoding::IccProfile(_) => return Ok(None),
    };
    if fh.encoding != jxl_oxide::frame::Encoding::VarDct
        || !header.metadata.xyb_encoded
        || fh.flags.use_lf_frame()
        || fh.jpeg_upsampling.iter().any(|&u| u != 0)
        || image.num_loaded_keyframes() != 1
    {
        return Ok(None);
    }
    let lf_global = frame
        .try_parse_lf_global::<i32>()
        .ok_or_else(|| bad("JPEG XL: LF global missing"))?
        .map_err(|e| err(&e))?;
    let Some(vardct) = lf_global.vardct.as_ref() else {
        return Ok(None);
    };
    let w = (fh.color_sample_width() as usize).div_ceil(8);
    let h = (fh.color_sample_height() as usize).div_ceil(8);
    let n = fh.num_lf_groups() as usize;
    let groups: Vec<std::sync::Mutex<Option<io::Result<_>>>> =
        (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    parallel::run(n, &|i| {
        let g = frame
            .try_parse_lf_group::<i32>(Some(vardct), lf_global.gmodular.ma_config(), None, i as u32)
            .ok_or_else(|| bad("JPEG XL: LF group missing"))
            .and_then(|r| r.map_err(|e| err(&e)));
        *groups[i].lock().unwrap() = Some(g);
    });
    // dequantized X, Y, B planes; the codestream stores them in the order Y, X, B
    let mut planes = [vec![0f32; w * h], vec![0f32; w * h], vec![0f32; w * h]];
    let q = &vardct.quantizer;
    let scale_inv = q.global_scale as f64 * q.quant_lf as f64;
    let dq = &lf_global.lf_dequant;
    let m = [dq.m_x_lf, dq.m_y_lf, dq.m_b_lf];
    let (per_row, dim) = (fh.lf_groups_per_row() as usize, fh.group_dim() as usize);
    for (i, g) in groups.into_iter().enumerate() {
        let g = g.into_inner().unwrap().unwrap()?;
        let coeff = g
            .lf_coeff
            .as_ref()
            .ok_or_else(|| bad("JPEG XL: LF coefficients missing"))?;
        let channels = coeff
            .lf_quant
            .image()
            .ok_or_else(|| bad("JPEG XL: LF coefficients missing"))?
            .image_channels();
        let precision = (1u32 << (9 - coeff.extra_precision)) as f64;
        let (x0, y0) = ((i % per_row) * dim, (i / per_row) * dim);
        for (plane, src) in [(0, 1), (1, 0), (2, 2)] {
            let k = (m[plane] as f64 * precision / scale_inv) as f32;
            let grid = &channels[src];
            let gw = grid.width();
            for y in 0..grid.height().min(h.saturating_sub(y0)) {
                let row = &grid.buf()[y * gw..][..gw.min(w - x0)];
                let out = &mut planes[plane][(y0 + y) * w + x0..][..row.len()];
                for (o, &v) in out.iter_mut().zip(row) {
                    *o = v as f32 * k;
                }
            }
        }
    }
    let cc = &vardct.lf_chan_corr;
    let kx = cc.base_correlation_x + (cc.x_factor_lf as i32 - 128) as f32 / cc.colour_factor as f32;
    let kb = cc.base_correlation_b + (cc.b_factor_lf as i32 - 128) as f32 / cc.colour_factor as f32;
    let [px, py, pb] = &mut planes;
    for ((x, &y), b) in px.iter_mut().zip(py.iter()).zip(pb.iter_mut()) {
        *x += kx * y;
        *b += kb * y;
    }
    let transform = ColorTransform::builder()
        .build(
            &ColorEncodingWithProfile::new(EnumColourEncoding::xyb(RenderingIntent::Perceptual)),
            &ColorEncodingWithProfile::new(target),
            &header.metadata.opsin_inverse_matrix,
            &header.metadata.tone_mapping,
            &jxl_color::NullCms,
        )
        .map_err(|e| err(&e))?;
    transform
        .run(&mut [&mut px[..], &mut py[..], &mut pb[..]])
        .map_err(|e| err(&e))?;
    // the samples decode_jxl gives: 16 bits, then back to the codestream's own depth
    let bits = header.metadata.bit_depth.bits_per_sample();
    let max = ((1u32 << bits.min(16)) - 1) as f32;
    let mut out = vec![0u16; w * h * 3];
    for (i, o) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        for (c, p) in [&*px, &*py, &*pb].iter().enumerate() {
            let v16 = (p[i].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
            o[c] = if bits < 16 {
                (v16 as f32 * max / 65535.0).round() as u16
            } else {
                v16
            };
        }
    }
    Ok(Some((w, h, out)))
}

/// Decodes one lossless JPEG stream into samples, 3 per pixel. Encoders may split a line of
/// RGB pixels into a different number of components per JPEG sample; only the order counts.
fn decode_ljpeg(data: &[u8]) -> io::Result<(usize, usize, Vec<u16>)> {
    let f = crate::ljpeg::decode(data)?;
    let line = f.width * f.components;
    if !line.is_multiple_of(3) {
        return Err(bad("lossless JPEG lines are not whole RGB pixels"));
    }
    Ok((line / 3, f.height, f.data))
}

#[derive(Clone)]
pub struct Raw {
    pub md: Metadata,
    pub width: usize,
    pub height: usize,
    /// Integer samples cropped to ActiveArea, then DefaultCrop; 3 per pixel.
    pub data: Vec<u16>,
}

/// Decodes the image data of a DNG file held in memory.
pub fn read(b: &[u8]) -> io::Result<Raw> {
    let (md, layout) = parse(b)?;
    check_opcodes(&md)?;
    if md.cfa.is_some() {
        return read_mosaic(b, md, &layout);
    }
    if md.compression != COMPRESSION_JPEG_XL && md.compression != COMPRESSION_LOSSLESS_JPEG {
        return Err(bad(format!(
            "compression {} not supported, only JPEG XL and lossless JPEG",
            md.compression
        )));
    }
    let (w, h) = (md.width, md.height);
    let mut full = Vec::new();
    for &(off, n, x0, y0, sw, sh) in &layout.segments {
        let data = b
            .get(off..off + n)
            .ok_or_else(|| bad("image data outside the file"))?;
        let (tw, th, px) = match md.compression {
            COMPRESSION_JPEG_XL => decode_jxl(data)?,
            _ => decode_ljpeg(data)?,
        };
        if tw < sw.min(w - x0) || th < sh.min(h - y0) {
            return Err(bad("compressed tile smaller than its TIFF tile"));
        }
        if layout.segments.len() == 1 && (tw, th) == (w, h) {
            full = px;
            break;
        }
        if full.is_empty() {
            full = vec![0u16; w * h * 3];
        }
        for y in 0..sh.min(h - y0) {
            let cols = sw.min(w - x0) * 3;
            let src = &px[y * tw * 3..][..cols];
            full[((y0 + y) * w + x0) * 3..][..cols].copy_from_slice(src);
        }
    }

    let [top, left, bottom, right] = md.active_area;
    let [ox, oy, cw, ch] = md.default_crop;
    if bottom > h || right > w || ox + cw > right - left || oy + ch > bottom - top {
        return Err(bad("crop outside the image"));
    }
    // Crop in place: every kept row moves to an earlier or equal position.
    for y in 0..ch {
        let row = (top + oy + y) * w + left + ox;
        full.copy_within(row * 3..(row + cw) * 3, y * cw * 3);
    }
    full.truncate(cw * ch * 3);
    full.shrink_to_fit();
    let data = full;
    Ok(Raw {
        md,
        width: cw,
        height: ch,
        data,
    })
}

/// A reduced image of a DNG held in memory, cheap to decode, for showing the photo before
/// [`read`] has decoded all of it: the 1:8 LF image of a single lossy JPEG XL tile, cropped like
/// [`read`]. The metadata is the file's, so `md.default_crop` still gives the full size. None
/// where the file has no such image (other compressions, several tiles, lossless JPEG XL).
pub fn read_reduced(b: &[u8]) -> io::Result<Option<Raw>> {
    let (md, layout) = parse(b)?;
    check_opcodes(&md)?;
    if md.cfa.is_some() || md.compression != COMPRESSION_JPEG_XL || layout.segments.len() != 1 {
        return Ok(None);
    }
    let (off, n, ..) = layout.segments[0];
    let data = b
        .get(off..off + n)
        .ok_or_else(|| bad("image data outside the file"))?;
    let Some((tw, th, px)) = decode_jxl_lf(data)? else {
        return Ok(None);
    };
    let [top, left, ..] = md.active_area;
    let [ox, oy, cw, ch] = md.default_crop;
    let (x0, y0) = ((left + ox) / 8, (top + oy) / 8);
    let (w, h) = (
        cw.div_ceil(8).min(tw - x0.min(tw)),
        ch.div_ceil(8).min(th - y0.min(th)),
    );
    if w == 0 || h == 0 {
        return Ok(None);
    }
    let mut data = Vec::with_capacity(w * h * 3);
    for y in y0..y0 + h {
        data.extend_from_slice(&px[(y * tw + x0) * 3..(y * tw + x0 + w) * 3]);
    }
    Ok(Some(Raw {
        md,
        width: w,
        height: h,
        data,
    }))
}

/// Black and white levels of a demosaiced mosaic as [`read_mosaic`] stores it: the offset keeps
/// noise below black, and the range leaves room for lens-shading gains and interpolation
/// overshoot above white (65535 is 7.9 times white).
const MOSAIC_BLACK: f64 = 512.0;
const MOSAIC_RANGE: f64 = 8191.0;

/// Reads an uncompressed Bayer mosaic: black subtracted and scaled to 0..1 at white, the
/// GainMap opcodes of OpcodeList2 (lens shading) applied, demosaiced, then stored as integers
/// on a finer scale whose levels replace the file's, so the result reads like LinearRaw.
fn read_mosaic(b: &[u8], mut md: Metadata, layout: &Layout) -> io::Result<Raw> {
    if md.compression != COMPRESSION_NONE || md.bits_per_sample != 16 {
        return Err(bad(format!(
            "mosaic with compression {} and {} bits not supported, only uncompressed 16-bit",
            md.compression, md.bits_per_sample
        )));
    }
    let (w, h) = (md.width, md.height);
    let mut raw = vec![0u16; w * h];
    let le = b.get(..2) == Some(b"II");
    for &(off, n, x0, y0, sw, sh) in &layout.segments {
        let (cols, rows) = (sw.min(w.saturating_sub(x0)), sh.min(h.saturating_sub(y0)));
        let data = b
            .get(off..off + n)
            .ok_or_else(|| bad("image data outside the file"))?;
        if data.len() < sw * rows * 2 {
            return Err(bad("strip shorter than its rows"));
        }
        for y in 0..rows {
            let src = &data[y * sw * 2..][..cols * 2];
            let dst = &mut raw[(y0 + y) * w + x0..][..cols];
            for (d, s) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = if le {
                    u16::from_le_bytes([s[0], s[1]])
                } else {
                    u16::from_be_bytes([s[0], s[1]])
                };
            }
        }
    }

    let [top, left, bottom, right] = md.active_area;
    let [ox, oy, cw, ch] = md.default_crop;
    if bottom > h || right > w || ox + cw > right - left || oy + ch > bottom - top {
        return Err(bad("crop outside the image"));
    }
    let (aw, ah) = (right - left, bottom - top);
    let (br, bc) = md.black_dim;
    let black: Vec<f32> = (0..br * bc).map(|i| md.black[i * 3] as f32).collect();
    let mean_black = black.iter().sum::<f32>() / black.len() as f32;
    let scale = 1.0 / (md.white[0] as f32 - mean_black);
    let mut m = vec![0f32; aw * ah];
    parallel::for_chunks(&mut m, aw, |start, row: &mut [f32]| {
        let y = start / aw;
        let src = &raw[(top + y) * w + left..][..aw];
        for (x, (o, &v)) in row.iter_mut().zip(src).enumerate() {
            *o = (v as f32 - black[(y % br) * bc + x % bc]) * scale;
        }
    });
    drop(raw);
    for (list, ops) in &md.opcodes {
        for op in ops.iter().filter(|op| list == "OpcodeList2" && op.id == 9) {
            crate::bayer::GainMap::parse(op)?.apply(&mut m, aw, ah);
        }
    }
    let rgb = crate::bayer::demosaic(&m, aw, ah, md.cfa.unwrap());
    drop(m);
    let mut data = vec![0u16; cw * ch * 3];
    let (k, off) = (MOSAIC_RANGE as f32, MOSAIC_BLACK as f32);
    parallel::for_chunks(&mut data, cw * 3, |start, row: &mut [u16]| {
        let y = start / (cw * 3);
        let src = &rgb[((oy + y) * aw + ox) * 3..][..cw * 3];
        for (o, &v) in row.iter_mut().zip(src) {
            *o = (v * k + off).round().clamp(0.0, 65535.0) as u16;
        }
    });
    md.black_dim = (1, 1);
    md.black = vec![MOSAIC_BLACK; 3];
    md.white = [MOSAIC_BLACK + MOSAIC_RANGE; 3];
    Ok(Raw {
        md,
        width: cw,
        height: ch,
        data,
    })
}

/// A seed for random patterns (grain) that depends only on the file's bytes, so the same photo
/// gets the same pattern on every device: 64-bit FNV-1a of the length and about 64 KiB of bytes
/// spread over the file.
pub fn seed(b: &[u8]) -> u64 {
    let step = (b.len() / 65536).max(1);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in (b.len() as u64)
        .to_le_bytes()
        .into_iter()
        .chain(b.iter().step_by(step).copied())
    {
        h = (h ^ byte as u64).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Reads only the metadata of a DNG file held in memory.
pub fn metadata(b: &[u8]) -> io::Result<Metadata> {
    Ok(parse(b)?.0)
}

/// What [`Raw::linear`] subtracts and divides by: the black level at each position of the
/// BlackLevel pattern for each channel, and each channel's range from mean black to white.
pub struct Levels {
    black: Vec<f32>,
    br: usize,
    bc: usize,
    scale: [f32; 3],
}

impl Levels {
    /// The linear values of `src`, samples of row `y` from pixel `x0` on.
    pub fn row(&self, src: &[u16], x0: usize, y: usize, out: &mut [f32]) {
        let pattern = &self.black[(y % self.br) * self.bc * 3..][..self.bc * 3];
        if self.bc == 1 {
            let (b, s) = (&pattern[..3], &self.scale);
            for (o, v) in out
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<3>().0)
            {
                for c in 0..3 {
                    o[c] = (v[c] as f32 - b[c]) / s[c];
                }
            }
        } else {
            for (x, (o, v)) in out
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<3>().0)
                .enumerate()
            {
                let b = &pattern[((x0 + x) % self.bc) * 3..][..3];
                for c in 0..3 {
                    o[c] = (v[c] as f32 - b[c]) / self.scale[c];
                }
            }
        }
    }

    /// The linear values of the samples `v` of the pixel at (`x`, `y`).
    #[inline(always)]
    pub fn pixel(&self, v: &[u16], x: usize, y: usize) -> [f32; 3] {
        let i = if self.br == 1 && self.bc == 1 {
            0
        } else {
            ((y % self.br) * self.bc + x % self.bc) * 3
        };
        let b = &self.black[i..i + 3];
        [0, 1, 2].map(|c| (v[c] as f32 - b[c]) / self.scale[c])
    }
}

impl Raw {
    pub fn levels(&self) -> Levels {
        let md = &self.md;
        let (br, bc) = md.black_dim;
        let any_black = md.black.iter().any(|&v| v != 0.0);
        let mut scale = [0f32; 3];
        for (c, s) in scale.iter_mut().enumerate() {
            let mean = if any_black {
                (0..br * bc).map(|i| md.black[i * 3 + c]).sum::<f64>() / (br * bc) as f64
            } else {
                0.0
            };
            *s = (md.white[c] - mean) as f32;
        }
        let black: Vec<f32> = md.black.iter().map(|&v| v as f32).collect();
        // a pattern of one level per channel reads as a single position
        if black.chunks(3).all(|b| b == &black[..3]) {
            return Levels {
                black: black[..3].to_vec(),
                br: 1,
                bc: 1,
                scale,
            };
        }
        Levels {
            black,
            br,
            bc,
            scale,
        }
    }

    /// Camera RGB with black at 0 and WhiteLevel at 1, not clipped.
    pub fn linear(&self) -> Image {
        Image::from_vec(self.width, self.height, self.linear_rows(0, self.height))
    }

    /// Rows `y0..y1` of [`linear`](Self::linear).
    pub fn linear_rows(&self, y0: usize, y1: usize) -> Vec<f32> {
        self.linear_part(0..self.width, y0..y1)
    }

    /// Columns `x` and rows `y` of [`linear`](Self::linear).
    pub fn linear_part(&self, x: Range<usize>, y: Range<usize>) -> Vec<f32> {
        let levels = self.levels();
        let row = x.len() * 3;
        let mut out = crate::buf::take(row * y.len());
        parallel::for_chunks(&mut out, row, |start, out: &mut [f32]| {
            let y = y.start + start / row;
            let at = (y * self.width + x.start) * 3;
            levels.row(&self.data[at..at + row], x.start, y, out);
        });
        out
    }
}
