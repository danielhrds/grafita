# inspo-core

Production render core in Rust, for the phone. The Python engine in `engine/` stays the
reference: each stage here is ported from it and checked against it on real frames before it is
used (largest difference in float and in 8-bit output).

## Stages

| stage | module | status |
|---|---|---|
| 3D film table (tetrahedral, log2 input) | `lut` | ported; matches the reference to 1.2e-7, 8-bit output identical but for rounding (under 0.001 % of pixels, 1 level) |

## Files

- `.ilut`: 3D table. Magic `ILUT`, version u32 (1), size u32, ev_min f32, ev_max f32, grey f32,
  then size^3 * 3 f32 indexed [r][g][b][channel], little endian.
- `.npy`: scene-linear frames as written by the reference engine (C-ordered `<f4`, (H, W, 3)).

## Build

```
cargo test --release
cargo build --release --target aarch64-linux-android   # needs the Android NDK linker
```

`inspo-lut IN.npy TABLE.ilut OUT.npy` applies a table to a frame and prints the time.
No dependencies outside the standard library; threads come from `std::thread::scope`.
