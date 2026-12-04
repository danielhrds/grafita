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
