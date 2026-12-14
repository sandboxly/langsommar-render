//! Langsommar's profiler.
//!
//! One global, always compiled in, cheap enough to leave on. What it records:
//!
//! * **CPU scopes** — `let _s = ls_prof::scope("cull");` on any thread, nested. Two clock reads
//!   and a push into the thread's own buffer.
//! * **GPU scopes** — the renderer times every pass with timestamp queries and hands the spans
//!   in with [`gpu_spans`] a few frames later; they are attached to the frame they belong to.
//! * **Counters** — [`count`] sums over a frame (draws, triangles), [`gauge`] keeps the last
//!   value (visible instances, VRAM).
//! * **Allocations** — with [`TrackingAlloc`] installed as the global allocator, every scope and
//!   every frame knows how many allocations and bytes happened inside it.
//! * **Frames** — [`frame_mark`] closes a frame. The last [`HISTORY`] frames are kept whole
//!   (every span); the worst are kept as hitches after they scroll out.
//!
//! What it gives back: [`report`] (percentiles per scope, as a table or JSON),
//! [`write_chrome_trace`] (open in ui.perfetto.dev), and [`http::serve`], a live dashboard.
//!
//! No dependencies, on purpose: anything in the tree may link it.

pub mod alloc;
pub mod http;
pub mod json;
pub mod report;
pub mod tail;
pub mod trace;

pub use alloc::TrackingAlloc;
pub use report::{Report, ScopeStat};
pub use tail::Tail;

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Frames kept whole. Ten seconds at 60 fps.
pub const HISTORY: usize = 600;
/// Hitches kept after they leave the history.
pub const HITCHES: usize = 24;

/// One finished CPU scope.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub name: &'static str,
    /// Nanoseconds since the profiler's epoch.
    pub start: u64,
    pub end: u64,
    pub depth: u16,
    /// Index into [`thread_names`].
    pub thread: u16,
    /// Allocations made on this thread while the scope was open (0 without [`TrackingAlloc`]).
    pub allocs: u32,
    pub bytes: u64,
}

/// One timed GPU pass. Times are nanoseconds on the GPU's clock, relative to the frame's first
/// timestamp — the GPU clock and the CPU clock are not comparable, only durations are.
#[derive(Clone, Copy, Debug)]
pub struct GpuSpan {
    pub name: &'static str,
    pub start: u64,
    pub end: u64,
    pub depth: u16,
}

/// A whole frame, as kept in the history.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub index: u64,
    pub start: u64,
    pub end: u64,
    pub spans: Vec<Span>,
    /// Empty until the renderer's queries come back (a few frames later), and forever on a
    /// device without timestamp queries.
    pub gpu: Vec<GpuSpan>,
    pub counters: Vec<(&'static str, f64)>,
    pub allocs: u64,
    pub bytes: u64,
}

impl Frame {
    pub fn ms(&self) -> f64 {
        (self.end - self.start) as f64 * 1e-6
    }
    /// The GPU's busy time: the UNION of the depth-0 passes' intervals, not their sum. On a
    /// tile-based GPU (Apple's) passes overlap — one pass's fragment work runs while the next
    /// pass's vertex work has begun — so the sum can exceed the frame; measured 2026-11-16,
    /// passes summing to 6.85 ms inside a 5.43 ms frame.
    pub fn gpu_ms(&self) -> f64 {
        let mut spans: Vec<(u64, u64)> = self.gpu.iter().filter(|s| s.depth == 0).map(|s| (s.start, s.end)).collect();
        spans.sort_unstable();
        let (mut total, mut reach) = (0u64, 0u64);
        for (start, end) in spans {
            if end > reach {
                total += end - start.max(reach);
                reach = end;
            }
        }
        total as f64 * 1e-6
    }
    pub fn counter(&self, name: &str) -> Option<f64> {
        self.counters.iter().find(|c| c.0 == name).map(|c| c.1)
    }
}

struct ThreadBuf {
    name: Mutex<String>,
    spans: Mutex<Vec<Span>>,
}

struct State {
    history: VecDeque<Frame>,
    hitches: Vec<Frame>,
    frame_index: u64,
    frame_start: u64,
    counters: Vec<(&'static str, f64, bool)>,
    /// A frame slower than this many times the recent median is a hitch.
    hitch_factor: f64,
    hitch_floor_ms: f64,
    allocs_at_start: (u64, u64),
}

struct Profiler {
    epoch: Instant,
    enabled: AtomicBool,
    threads: Mutex<Vec<Arc<ThreadBuf>>>,
    /// Slots of threads that have exited: a short-lived worker reuses one instead of growing the list.
    free: Mutex<Vec<u16>>,
    state: Mutex<State>,
    frame: AtomicU64,
}

static PROF: OnceLock<Profiler> = OnceLock::new();

fn prof() -> &'static Profiler {
    PROF.get_or_init(|| Profiler {
        epoch: Instant::now(),
        enabled: AtomicBool::new(true),
        threads: Mutex::new(Vec::new()),
        free: Mutex::new(Vec::new()),
        state: Mutex::new(State {
            history: VecDeque::with_capacity(HISTORY),
            hitches: Vec::new(),
            frame_index: 0,
            frame_start: 0,
            counters: Vec::new(),
            hitch_factor: 2.0,
            hitch_floor_ms: 4.0,
            allocs_at_start: (0, 0),
        }),
        frame: AtomicU64::new(0),
    })
}

struct Local {
    buf: Arc<ThreadBuf>,
    id: u16,
    depth: Cell<u16>,
}

thread_local! {
    static LOCAL: Local = {
        let p = prof();
        let name = std::thread::current().name().map(str::to_owned);
        let mut threads = p.threads.lock().unwrap();
        if let Some(id) = p.free.lock().unwrap().pop() {
            let buf = threads[id as usize].clone();
            *buf.name.lock().unwrap() = name.unwrap_or_else(|| format!("thread {id}"));
            Local { buf, id, depth: Cell::new(0) }
        } else {
            let id = threads.len() as u16;
            let name = name.unwrap_or_else(|| format!("thread {id}"));
            let buf = Arc::new(ThreadBuf { name: Mutex::new(name), spans: Mutex::new(Vec::with_capacity(256)) });
            threads.push(buf.clone());
            Local { buf, id, depth: Cell::new(0) }
        }
    };
}

impl Drop for Local {
    fn drop(&mut self) {
        // The spans already recorded stay in the buffer until the next frame_mark collects them.
        if let Some(p) = PROF.get() {
            p.free.lock().unwrap().push(self.id);
        }
    }
}

/// Nanoseconds since the profiler started.
#[inline]
pub fn now_ns() -> u64 {
    prof().epoch.elapsed().as_nanos() as u64
}

/// Recording on or off. Off, a scope costs one atomic load.
pub fn set_enabled(on: bool) {
    prof().enabled.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    prof().enabled.load(Ordering::Relaxed)
}

/// The names of every thread that has opened a scope, by [`Span::thread`].
pub fn thread_names() -> Vec<String> {
    prof().threads.lock().unwrap().iter().map(|t| t.name.lock().unwrap().clone()).collect()
}

/// An open scope. Records itself when dropped.
#[must_use = "a scope measures until it is dropped; bind it: `let _s = scope(..)`"]
pub struct Scope {
    name: &'static str,
    start: u64,
    allocs: u64,
    bytes: u64,
    live: bool,
}

/// Open a scope on this thread.
#[inline]
pub fn scope(name: &'static str) -> Scope {
    let p = prof();
    if !p.enabled.load(Ordering::Relaxed) {
        return Scope { name, start: 0, allocs: 0, bytes: 0, live: false };
    }
    LOCAL.with(|l| l.depth.set(l.depth.get() + 1));
    let (allocs, bytes) = alloc::thread_totals();
    Scope { name, start: p.epoch.elapsed().as_nanos() as u64, allocs, bytes, live: true }
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if !self.live {
            return;
        }
        let end = now_ns();
        let (allocs, bytes) = alloc::thread_totals();
        LOCAL.with(|l| {
            let depth = l.depth.get() - 1;
            l.depth.set(depth);
            l.buf.spans.lock().unwrap().push(Span {
                name: self.name,
                start: self.start,
                end,
                depth,
                thread: l.id,
                allocs: (allocs - self.allocs).min(u32::MAX as u64) as u32,
                bytes: bytes - self.bytes,
            });
        });
    }
}

/// `scope!("name");` — a scope for the rest of the enclosing block.
#[macro_export]
macro_rules! scope {
    ($name:expr) => {
        let _ls_prof_scope = $crate::scope($name);
    };
}

/// Record a span measured by hand (a job timed on another clock, a load that already finished).
pub fn span_at(name: &'static str, start: u64, end: u64) {
    if !enabled() {
        return;
    }
    LOCAL.with(|l| {
        l.buf.spans.lock().unwrap().push(Span { name, start, end, depth: l.depth.get(), thread: l.id, allocs: 0, bytes: 0 });
    });
}

fn bump(name: &'static str, v: f64, gauge: bool) {
    let mut st = prof().state.lock().unwrap();
    // Pointer equality first: the same literal is the same pointer nearly always.
    if let Some(c) = st.counters.iter_mut().find(|c| std::ptr::eq(c.0, name) || c.0 == name) {
        c.1 = if gauge { v } else { c.1 + v };
        return;
    }
    st.counters.push((name, v, gauge));
}

/// Add to a per-frame counter. Reset to zero at every [`frame_mark`].
pub fn count(name: &'static str, v: f64) {
    bump(name, v, false);
}

/// Set a value that holds until set again.
pub fn gauge(name: &'static str, v: f64) {
    bump(name, v, true);
}

/// The index of the frame now being recorded.
pub fn frame_index() -> u64 {
    prof().frame.load(Ordering::Relaxed)
}

/// Close the current frame and open the next. Call once per frame, at the same point of the
/// loop. Returns the closed frame's index and its duration in milliseconds.
pub fn frame_mark() -> (u64, f64) {
    let p = prof();
    let now = now_ns();
    let mut spans = Vec::new();
    for t in p.threads.lock().unwrap().iter() {
        spans.append(&mut t.spans.lock().unwrap());
    }
    let totals = alloc::process_totals();
    let mut st = p.state.lock().unwrap();
    let index = st.frame_index;
    let frame = Frame {
        index,
        start: st.frame_start,
        end: now,
        spans,
        gpu: Vec::new(),
        counters: st.counters.iter().map(|c| (c.0, c.1)).collect(),
        allocs: totals.0 - st.allocs_at_start.0,
        bytes: totals.1 - st.allocs_at_start.1,
    };
    let ms = frame.ms();
    for c in st.counters.iter_mut() {
        if !c.2 {
            c.1 = 0.0;
        }
    }
    if st.history.len() == HISTORY {
        let old = st.history.pop_front().unwrap();
        keep_if_hitch(&mut st, old);
    }
    st.history.push_back(frame);
    st.frame_index += 1;
    st.frame_start = now;
    st.allocs_at_start = totals;
    p.frame.store(st.frame_index, Ordering::Relaxed);
    (index, ms)
}

/// A frame leaving the history is kept if it stood out from its neighbours.
fn keep_if_hitch(st: &mut State, f: Frame) {
    let ms = f.ms();
    if ms < st.hitch_floor_ms || f.index < 3 {
        return;
    }
    let mut recent: Vec<f64> = st.history.iter().take(120).map(Frame::ms).collect();
    if recent.is_empty() {
        return;
    }
    recent.sort_by(|a, b| a.total_cmp(b));
    let median = recent[recent.len() / 2];
    if ms < median * st.hitch_factor {
        return;
    }
    st.hitches.push(f);
    if st.hitches.len() > HITCHES {
        // Drop the mildest.
        let (i, _) = st.hitches.iter().enumerate().min_by(|a, b| a.1.ms().total_cmp(&b.1.ms())).unwrap();
        st.hitches.swap_remove(i);
    }
}

/// What counts as a hitch: slower than `factor` times the recent median AND than `floor_ms`.
pub fn set_hitch_threshold(factor: f64, floor_ms: f64) {
    let mut st = prof().state.lock().unwrap();
    st.hitch_factor = factor;
    st.hitch_floor_ms = floor_ms;
}

/// Attach a frame's GPU pass timings. Arrives late; silently dropped if the frame has left the
/// history (a readback that took ten seconds has nothing to say).
pub fn gpu_spans(frame: u64, spans: Vec<GpuSpan>) {
    let mut st = prof().state.lock().unwrap();
    if let Some(f) = st.history.iter_mut().find(|f| f.index == frame) {
        f.gpu = spans;
    }
}

/// Read the history, oldest first. Keep it short: the frame loop takes the same lock.
pub fn with_history<R>(f: impl FnOnce(&VecDeque<Frame>) -> R) -> R {
    f(&prof().state.lock().unwrap().history)
}

/// The kept hitches, worst first, including any still in the history.
pub fn hitches() -> Vec<Frame> {
    let st = prof().state.lock().unwrap();
    let mut out = st.hitches.clone();
    let mut recent: Vec<f64> = st.history.iter().map(Frame::ms).collect();
    if !recent.is_empty() {
        recent.sort_by(|a, b| a.total_cmp(b));
        let median = recent[recent.len() / 2];
        for f in st.history.iter() {
            if f.index >= 3 && f.ms() >= st.hitch_floor_ms && f.ms() >= median * st.hitch_factor {
                out.push(f.clone());
            }
        }
    }
    out.sort_by(|a, b| b.ms().total_cmp(&a.ms()));
    out.truncate(HITCHES);
    out
}

/// Forget everything recorded so far (after loading, before a measured window).
pub fn clear() {
    let mut st = prof().state.lock().unwrap();
    st.history.clear();
    st.hitches.clear();
}

/// Statistics over the last `frames` frames of the history (0: all of it).
pub fn report(frames: usize) -> Report {
    with_history(|h| {
        let n = if frames == 0 { h.len() } else { frames.min(h.len()) };
        Report::build(h.iter().skip(h.len() - n))
    })
}

/// Write the last `frames` frames as a Chrome/Perfetto trace.
pub fn write_chrome_trace(path: &std::path::Path, frames: usize) -> std::io::Result<()> {
    let text = with_history(|h| {
        let n = if frames == 0 { h.len() } else { frames.min(h.len()) };
        trace::chrome_trace(h.iter().skip(h.len() - n), &thread_names())
    });
    std::fs::write(path, text)
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test: the profiler is a process global and the test harness runs tests in parallel.
    #[test]
    fn records_frames_scopes_counters_and_gpu() {
        clear();
        for i in 0..10u64 {
            {
                scope!("update");
                {
                    scope!("physics");
                    std::thread::sleep(std::time::Duration::from_micros(300));
                }
                count("draws", 3.0);
                count("draws", 4.0);
                gauge("visible", 100.0 + i as f64);
            }
            let h = std::thread::Builder::new().name("worker".into()).spawn(|| {
                scope!("job");
                std::thread::sleep(std::time::Duration::from_micros(100));
            });
            h.unwrap().join().unwrap();
            let (index, ms) = frame_mark();
            assert!(ms > 0.3, "frame {index} measured {ms} ms");
            gpu_spans(index, vec![
                GpuSpan { name: "opaque", start: 0, end: 2_000_000, depth: 0 },
                GpuSpan { name: "post", start: 2_000_000, end: 2_500_000, depth: 0 },
            ]);
        }
        with_history(|h| {
            assert_eq!(h.len(), 10);
            let f = h.back().unwrap();
            assert_eq!(f.counter("draws"), Some(7.0), "a counter sums within a frame and resets");
            assert_eq!(f.counter("visible"), Some(109.0), "a gauge holds its last value");
            let update = f.spans.iter().find(|s| s.name == "update").unwrap();
            let physics = f.spans.iter().find(|s| s.name == "physics").unwrap();
            assert_eq!((update.depth, physics.depth), (0, 1));
            assert!(physics.start >= update.start && physics.end <= update.end, "nesting is by time");
            let job = f.spans.iter().find(|s| s.name == "job").unwrap();
            assert_ne!(job.thread, update.thread);
            assert!((f.gpu_ms() - 2.5).abs() < 1e-9);
            let mut overlapped = f.clone();
            overlapped.gpu[1].start = 1_000_000;
            overlapped.gpu[1].end = 2_500_000;
            assert!((overlapped.gpu_ms() - 2.5).abs() < 1e-9, "overlapping passes are counted once");
        });
        assert!(thread_names().iter().any(|n| n == "worker"));

        let r = report(0);
        assert_eq!(r.frames, 10);
        let physics = r.cpu.iter().find(|s| s.name == "physics").unwrap();
        assert!(physics.median_ms >= 0.3 && physics.median_ms < 5.0, "{}", physics.median_ms);
        assert_eq!(physics.calls_per_frame, 1.0);
        let opaque = r.gpu.iter().find(|s| s.name == "opaque").unwrap();
        assert!((opaque.median_ms - 2.0).abs() < 1e-9);
        assert!(r.table().contains("physics"));
        let j = r.to_json();
        assert!(j.starts_with('{') && j.ends_with('}') && j.contains("\"opaque\""));

        let t = with_history(|h| trace::chrome_trace(h.iter(), &thread_names()));
        assert!(t.contains("\"traceEvents\"") && t.contains("\"physics\"") && t.contains("GPU"));
        // Balanced braces and brackets is a cheap proof the writer did not truncate.
        assert_eq!(t.matches('{').count(), t.matches('}').count());
        assert_eq!(t.matches('[').count(), t.matches(']').count());

        // A disabled profiler records nothing.
        set_enabled(false);
        {
            scope!("ghost");
        }
        set_enabled(true);
        frame_mark();
        with_history(|h| assert!(h.back().unwrap().spans.iter().all(|s| s.name != "ghost")));

        // A hitch: one frame far over the median is reported.
        set_hitch_threshold(2.0, 1.0);
        std::thread::sleep(std::time::Duration::from_millis(12));
        let (slow, _) = frame_mark();
        assert_eq!(hitches().first().map(|f| f.index), Some(slow));
    }
}
