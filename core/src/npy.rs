//! Minimal reader and writer for NumPy `.npy` files of little-endian f32 (H, W, 3), the format
//! the reference engine stores scene-linear frames in.

use std::io::{self, Read, Write};
use std::path::Path;

use crate::image::Image;

fn bad(m: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.to_string())
}

pub fn read(path: impl AsRef<Path>) -> io::Result<Image> {
    let mut b = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut b)?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(bad("not a .npy file"));
    }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize,
            12,
        ),
        _ => return Err(bad("unsupported .npy version")),
    };
    let header = std::str::from_utf8(&b[start..start + hlen]).map_err(|_| bad("bad header"))?;
    if !header.contains("'descr': '<f4'") || header.contains("'fortran_order': True") {
        return Err(bad("only C-ordered little-endian f32 is supported"));
    }
    let shape = header
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| bad("no shape"))?;
    let dims: Vec<usize> = shape
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().parse().map_err(|_| bad("bad shape")))
        .collect::<io::Result<_>>()?;
    if dims.len() != 3 || dims[2] != 3 {
        return Err(bad("expected shape (H, W, 3)"));
    }
    let body = &b[start + hlen..];
    if body.len() != dims[0] * dims[1] * 12 {
        return Err(bad("data length does not match shape"));
    }
    let data = body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    Ok(Image::from_vec(dims[1], dims[0], data))
}

pub fn write(path: impl AsRef<Path>, img: &Image) -> io::Result<()> {
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}, 3), }}",
        img.height, img.width
    );
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut f = io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    for v in &img.data {
        f.write_all(&v.to_le_bytes())?;
    }
    f.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let img = Image::from_vec(3, 2, (0..18).map(|i| i as f32 * 0.5).collect());
        let p = std::env::temp_dir().join("grafita-core-npy-test.npy");
        write(&p, &img).unwrap();
        assert_eq!(read(&p).unwrap(), img);
        std::fs::remove_file(p).unwrap();
    }
}
