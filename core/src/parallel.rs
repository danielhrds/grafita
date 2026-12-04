use std::thread;

/// Number of worker threads: all available cores.
pub fn threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Runs `f` on disjoint chunks of `out`, each `chunk` elements long (the last may be shorter),
/// passing the index of the chunk's first element.
pub fn for_chunks<T: Send, F>(out: &mut [T], chunk: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let n = threads();
    let per = out.len().div_ceil(chunk).div_ceil(n) * chunk;
    if per == 0 {
        return;
    }
    thread::scope(|s| {
        for (k, part) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, c) in part.chunks_mut(chunk).enumerate() {
                    f(k * per + j * chunk, c);
                }
            });
        }
    });
}

/// Maps every pixel of `src` (`I` channels) to `O` channels in parallel; `f` gets the pixel index.
pub fn map_px<const I: usize, const O: usize, F>(src: &[f32], f: F) -> Vec<f32>
where
    F: Fn(usize, [f32; I]) -> [f32; O] + Sync,
{
    let n = src.len() / I;
    let mut out = vec![0.0f32; n * O];
    for_chunks(&mut out, O * 4096, |start, dst| {
        let first = start / O;
        let s = &src[first * I..];
        for (j, (o, px)) in dst
            .as_chunks_mut::<O>()
            .0
            .iter_mut()
            .zip(s.as_chunks::<I>().0)
            .enumerate()
        {
            *o = f(first + j, *px);
        }
    });
    out
}

/// Applies `f` to every pixel of `img` (`C` channels) in place, in parallel, with its index.
pub fn update_px<const C: usize, F>(img: &mut [f32], f: F)
where
    F: Fn(usize, &mut [f32; C]) + Sync,
{
    for_chunks(img, C * 4096, |start, dst| {
        let first = start / C;
        for (j, px) in dst.as_chunks_mut::<C>().0.iter_mut().enumerate() {
            f(first + j, px);
        }
    });
}

/// Splits `out` into one part per thread, each a whole number of `chunk`-element pieces, and
/// runs `f` once per part with the index of its first element.
pub fn for_parts<T: Send, F>(out: &mut [T], chunk: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let n = threads();
    let per = out.len().div_ceil(chunk).div_ceil(n) * chunk;
    if per == 0 {
        return;
    }
    thread::scope(|s| {
        for (k, part) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || f(k * per, part));
        }
    });
}
