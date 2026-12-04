//! Reuse of large f32 buffers. A new buffer costs little to allocate but a page fault on every
//! page the first time it is written (about 4 ms for a 1920 px RGB frame), as much as a whole
//! blur pass; frames and planes that go out of use come back here and are handed out again.

use std::sync::Mutex;

/// Buffers shorter than this are left to the allocator.
const MIN_LEN: usize = 1 << 16;
/// Most memory kept for reuse.
const MAX_KEPT_BYTES: usize = 1 << 30;

static POOL: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

/// A buffer of `len` values whose contents are unspecified.
pub fn take(len: usize) -> Vec<f32> {
    if len >= MIN_LEN {
        let mut pool = POOL.lock().unwrap();
        let best = (0..pool.len())
            .filter(|&i| pool[i].len() >= len)
            .min_by_key(|&i| pool[i].len());
        if let Some(i) = best {
            let mut v = pool.swap_remove(i);
            v.truncate(len);
            return v;
        }
    }
    vec![0.0; len]
}

/// A buffer of `len` zeros.
pub fn zeros(len: usize) -> Vec<f32> {
    let mut v = take(len);
    v.fill(0.0);
    v
}

/// A copy of `src` in a reused buffer.
pub fn copy(src: &[f32]) -> Vec<f32> {
    let mut v = take(src.len());
    v.copy_from_slice(src);
    v
}

/// Hands `v` back for reuse.
pub fn give(mut v: Vec<f32>) {
    if v.len() < MIN_LEN {
        return;
    }
    // the whole capacity was written once, so it can be handed out at full length
    let cap = v.capacity();
    if v.len() < cap {
        v.resize(cap, 0.0);
    }
    let mut pool = POOL.lock().unwrap();
    let kept: usize = pool.iter().map(|b| b.len() * 4).sum();
    if kept + cap * 4 <= MAX_KEPT_BYTES {
        pool.push(v);
    }
}

/// Releases every kept buffer (after a full-size render, for example).
pub fn trim() {
    POOL.lock().unwrap().clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_come_back_with_the_asked_length() {
        let v = take(MIN_LEN * 2);
        give(v);
        let w = take(MIN_LEN + 5);
        assert_eq!(w.len(), MIN_LEN + 5);
        assert!(zeros(MIN_LEN * 2).iter().all(|&x| x == 0.0));
    }
}
