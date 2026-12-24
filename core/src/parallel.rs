//! Work split between threads. A pool of worker threads lives for the whole process (one per
//! core, the calling thread included), so the many short passes of a render do not each pay
//! for starting threads; jobs too small to be worth splitting run on the calling thread.

use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

use crate::simd::{F4, LANES};

/// Elements below which a pass runs on the calling thread.
const MIN_PART: usize = 16 * 1024;

/// Number of worker threads: all cores of the device.
///
/// The pool is sized once, so it cannot follow `available_parallelism`, which reads the
/// calling thread's current CPU affinity: Android keeps an app that is still starting in a
/// group of a few small cores and moves it to all cores once it is in front, and a pool sized
/// in the first moment would stay at half the cores for the life of the process.
pub fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let affinity = thread::available_parallelism().map_or(1, |n| n.get());
        affinity.max(possible_cpus().unwrap_or(0))
    })
}

/// Cores the kernel can bring online (`/sys/devices/system/cpu/possible`, e.g. "0-7").
fn possible_cpus() -> Option<usize> {
    if !cfg!(any(target_os = "android", target_os = "linux")) {
        return None;
    }
    let text = std::fs::read_to_string("/sys/devices/system/cpu/possible").ok()?;
    parse_cpu_list(&text)
}

fn parse_cpu_list(text: &str) -> Option<usize> {
    let mut n = 0;
    for part in text.trim().split(',') {
        n += match part.split_once('-') {
            Some((a, b)) => b.trim().parse::<usize>().ok()? + 1 - a.trim().parse::<usize>().ok()?,
            None => {
                part.trim().parse::<usize>().ok()?;
                1
            }
        };
    }
    (n > 0).then_some(n)
}

type Task = *const (dyn Fn(usize) + Sync);

struct Job {
    task: Task,
    n: usize,
    next: usize,
    left: usize,
    panicked: bool,
}

struct Pool {
    job: Mutex<Option<Job>>,
    work: Condvar,
    done: Condvar,
    submit: Mutex<()>,
}

// SAFETY: the task pointer is only used while `run` waits for the job to finish.
unsafe impl Send for Job {}

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let p: &'static Pool = Box::leak(Box::new(Pool {
            job: Mutex::new(None),
            work: Condvar::new(),
            done: Condvar::new(),
            submit: Mutex::new(()),
        }));
        for _ in 1..threads() {
            thread::spawn(move || {
                IN_POOL.set(true);
                loop {
                    work(p, false);
                }
            });
        }
        p
    })
}

/// Takes tasks of the current job until none is left. Workers then wait for the next job;
/// the caller (`caller`) returns once the job is finished.
fn work(p: &Pool, caller: bool) {
    let mut g = p.job.lock().unwrap();
    loop {
        let task = g.as_mut().and_then(|j| {
            (j.next < j.n).then(|| {
                j.next += 1;
                (j.next - 1, j.task)
            })
        });
        if let Some((i, task)) = task {
            drop(g);
            // SAFETY: `run` keeps the closure alive until `left` reaches zero.
            let ok = catch_unwind(AssertUnwindSafe(|| unsafe { (*task)(i) })).is_ok();
            g = p.job.lock().unwrap();
            let j = g.as_mut().unwrap();
            j.panicked |= !ok;
            j.left -= 1;
            if j.left == 0 {
                p.done.notify_all();
            }
        } else if caller {
            while g.as_ref().is_some_and(|j| j.left > 0) {
                g = p.done.wait(g).unwrap();
            }
            return;
        } else {
            g = p.work.wait(g).unwrap();
        }
    }
}

/// Runs `f(0) .. f(n - 1)` on the pool and returns when all have finished.
pub fn run(n: usize, f: &(dyn Fn(usize) + Sync)) {
    if n <= 1 || threads() == 1 || IN_POOL.get() {
        (0..n).for_each(f);
        return;
    }
    let p = pool();
    let _one_job_at_a_time = p.submit.lock().unwrap();
    // SAFETY: only the lifetime is erased; the job is removed before this function returns.
    let task: Task = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), Task>(f) };
    *p.job.lock().unwrap() = Some(Job {
        task,
        n,
        next: 0,
        left: n,
        panicked: false,
    });
    p.work.notify_all();
    IN_POOL.set(true);
    work(p, true);
    IN_POOL.set(false);
    let job = p.job.lock().unwrap().take().unwrap();
    if job.panicked {
        panic!("a parallel task panicked");
    }
}

struct SendPtr<T>(*mut T);
unsafe impl<T: Send> Send for SendPtr<T> {}
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Splits `out` into `parts` runs of whole `chunk`-element pieces and calls `f` once per run.
fn split<T: Send, F>(out: &mut [T], chunk: usize, parts: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    let len = out.len();
    let per = len.div_ceil(chunk).div_ceil(parts.max(1)) * chunk;
    if per == 0 {
        return;
    }
    let base = SendPtr(out.as_mut_ptr());
    run(len.div_ceil(per), &|k| {
        let start = k * per;
        let end = (start + per).min(len);
        // SAFETY: the runs [start, end) are disjoint and inside `out`, borrowed for this call.
        let part = unsafe { std::slice::from_raw_parts_mut(base.get().add(start), end - start) };
        f(start, part);
    });
}

fn parts_for(len: usize, per_thread: usize) -> usize {
    (threads() * per_thread).min(len / MIN_PART).max(1)
}

/// Runs `f` on disjoint chunks of `out`, each `chunk` elements long (the last may be shorter),
/// passing the index of the chunk's first element.
pub fn for_chunks<T: Send, F>(out: &mut [T], chunk: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    split(out, chunk, parts_for(out.len(), 4), |start, part| {
        for (j, c) in part.chunks_mut(chunk).enumerate() {
            f(start + j * chunk, c);
        }
    });
}

/// Splits `out` into about one part per thread, each a whole number of `chunk`-element pieces,
/// and runs `f` once per part with the index of its first element.
pub fn for_parts<T: Send, F>(out: &mut [T], chunk: usize, f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    split(out, chunk, parts_for(out.len(), 1), f);
}

/// Maps every pixel of `src` (`I` channels) to `O` channels in parallel; `f` gets the pixel index.
pub fn map_px<const I: usize, const O: usize, F>(src: &[f32], f: F) -> Vec<f32>
where
    F: Fn(usize, [f32; I]) -> [f32; O] + Sync,
{
    let n = src.len() / I;
    let mut out = crate::buf::take(n * O);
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

/// Applies `f` to the RGB pixels of `img` in place, in parallel and four at a time, with the
/// index of the first of the four. The last ones are filled up with copies of the last pixel.
pub fn update_rgb<F>(img: &mut [f32], f: F)
where
    F: Fn(usize, [F4; 3]) -> [F4; 3] + Sync,
{
    for_chunks(img, 3 * 4096, |start, dst| {
        let first = start / 3;
        let (fours, rest) = dst.as_chunks_mut::<12>();
        let n = fours.len() * LANES;
        for (j, px) in fours.iter_mut().enumerate() {
            F4::put_px(f(first + j * LANES, F4::px(px)), px);
        }
        if !rest.is_empty() {
            let mut out = [0f32; 12];
            F4::put_px(f(first + n, F4::px_at(rest, 0)), &mut out);
            rest.copy_from_slice(&out[..rest.len()]);
        }
    });
}

/// [`update_rgb`] from `src` to a new buffer.
pub fn map_rgb<F>(src: &[f32], f: F) -> Vec<f32>
where
    F: Fn(usize, [F4; 3]) -> [F4; 3] + Sync,
{
    let mut out = crate::buf::take(src.len());
    for_chunks(&mut out, 3 * 4096, |start, dst| {
        let src = &src[start..start + dst.len()];
        for (j, d) in dst.chunks_mut(12).enumerate() {
            let v = f(start / 3 + j * LANES, F4::px_at(src, j * LANES));
            match d.as_mut_array::<12>() {
                Some(d) => F4::put_px(v, d),
                None => {
                    let mut last = [0f32; 12];
                    F4::put_px(v, &mut last);
                    d.copy_from_slice(&last[..d.len()]);
                }
            }
        }
    });
    out
}

/// One value for each RGB pixel of `src`, computed as in [`update_rgb`].
pub fn map_plane<F>(src: &[f32], f: F) -> Vec<f32>
where
    F: Fn(usize, [F4; 3]) -> F4 + Sync,
{
    let mut out = crate::buf::take(src.len() / 3);
    for_chunks(&mut out, 4096, |start, dst| {
        for (j, d) in dst.chunks_mut(LANES).enumerate() {
            let i = start + j * LANES;
            let v = f(i, F4::px_at(src, i)).array();
            d.copy_from_slice(&v[..d.len()]);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_lists_are_counted() {
        assert_eq!(
            parse_cpu_list(
                "0-7
"
            ),
            Some(8)
        );
        assert_eq!(parse_cpu_list("0-3,6,8-9"), Some(7));
        assert_eq!(parse_cpu_list(""), None);
    }

    #[test]
    fn chunks_cover_everything_once_and_nesting_works() {
        let mut v = vec![0u32; 1_000_003];
        for_chunks(&mut v, 1000, |start, c| {
            for (j, x) in c.iter_mut().enumerate() {
                let mut inner = vec![0u32; 4];
                for_chunks(&mut inner, 1, |_, y| y[0] = 1);
                *x += (start + j) as u32 + inner.iter().sum::<u32>() - 4;
            }
        });
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as u32));
    }
}
