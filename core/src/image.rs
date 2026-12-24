use std::ops::Range;

use crate::buf;
use crate::parallel::for_chunks;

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

    /// Columns `x` and rows `y` of the frame.
    pub fn part(&self, x: Range<usize>, y: Range<usize>) -> Self {
        let mut out = Self::uninit(x.len(), y.len());
        let row = x.len() * 3;
        for_chunks(&mut out.data, row, |start, dst| {
            let at = ((y.start + start / row) * self.width + x.start) * 3;
            dst.copy_from_slice(&self.data[at..at + row]);
        });
        out
    }
}

/// A run of columns and rows of a larger frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    /// width and height of the frame
    pub frame: (usize, usize),
    pub x: Range<usize>,
    pub y: Range<usize>,
}

impl Part {
    pub fn long(&self) -> usize {
        self.frame.0.max(self.frame.1)
    }

    /// The part with `by` more pixels on each side, as far as the frame goes.
    pub fn grown(&self, by: usize) -> Self {
        let grow = |r: &Range<usize>, n: usize| r.start.saturating_sub(by)..(r.end + by).min(n);
        Self {
            frame: self.frame,
            x: grow(&self.x, self.frame.0),
            y: grow(&self.y, self.frame.1),
        }
    }

    /// Columns and rows of this part inside `outer`, a part of the same frame that holds it.
    pub fn within(&self, outer: &Part) -> (Range<usize>, Range<usize>) {
        let sub = |r: &Range<usize>, o: &Range<usize>| r.start - o.start..r.end - o.start;
        (sub(&self.x, &outer.x), sub(&self.y, &outer.y))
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
