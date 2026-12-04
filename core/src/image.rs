use crate::buf;

/// Interleaved RGB f32 frame, row-major.
#[derive(Debug, PartialEq)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Image {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: buf::zeros(width * height * 3),
        }
    }

    pub fn from_vec(width: usize, height: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            data.len(),
            width * height * 3,
            "data length must be width * height * 3"
        );
        Self {
            width,
            height,
            data,
        }
    }

    /// A frame whose values are unspecified, for outputs written in full.
    pub fn uninit(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: buf::take(width * height * 3),
        }
    }

    pub fn pixels(&self) -> usize {
        self.width * self.height
    }
}

impl Clone for Image {
    fn clone(&self) -> Self {
        Self {
            width: self.width,
            height: self.height,
            data: buf::copy(&self.data),
        }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        buf::give(std::mem::take(&mut self.data));
    }
}
