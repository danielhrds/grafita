//! Production render core. Mirrors the reference engine in `engine/` (Python), stage by stage;
//! each stage is checked against it on real frames before it is used.

pub mod bayer;
pub mod buf;
pub mod color;
pub mod couplers;
pub mod dng;
pub mod finish;
pub mod grain;
pub mod halation;
pub mod highlights;
pub mod image;
pub mod jpeg;
pub mod lights;
pub mod ljpeg;
pub mod lut;
pub mod npy;
pub mod parallel;
pub mod params;
pub mod pipeline;
pub mod resample;
pub mod scene;
pub mod simd;
pub mod streaks;
pub mod vibrance;
