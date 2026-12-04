//! Production render core. Mirrors the reference engine in `engine/` (Python), stage by stage;
//! each stage is checked against it on real frames before it is used.

pub mod image;
pub mod lut;
pub mod npy;
pub mod parallel;
