//! Allocation tracking: a `GlobalAlloc` that counts.
//!
//! Install it in the binary: `#[global_allocator] static A: ls_prof::TrackingAlloc = ls_prof::TrackingAlloc;`
//! Then every scope and every frame carries how many allocations, and how many bytes, happened
//! inside it. The cost is two thread-local adds and three relaxed atomics per allocation.
//!
//! The thread-locals are `const`-initialised `Cell`s with no destructor, which is what makes them
//! legal to touch from inside an allocator (no lazy init, no allocation, no TLS dtor).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};

thread_local! {
    static T_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static T_BYTES: Cell<u64> = const { Cell::new(0) };
}

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicU64 = AtomicU64::new(0);

pub struct TrackingAlloc;

#[inline]
fn note(size: usize) {
    let _ = T_ALLOCS.try_with(|c| c.set(c.get() + 1));
    let _ = T_BYTES.try_with(|c| c.set(c.get() + size as u64));
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(size as u64, Ordering::Relaxed);
    let live = LIVE.fetch_add(size as u64, Ordering::Relaxed) + size as u64;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

unsafe impl GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_sub(layout.size() as u64, Ordering::Relaxed);
        note(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// (allocations, bytes) made by this thread since it started.
#[inline]
pub fn thread_totals() -> (u64, u64) {
    (T_ALLOCS.try_with(Cell::get).unwrap_or(0), T_BYTES.try_with(Cell::get).unwrap_or(0))
}

/// (allocations, bytes) made by the whole process.
pub fn process_totals() -> (u64, u64) {
    (ALLOCS.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed))
}

/// Bytes allocated and not yet freed, and the most that ever was.
pub fn live_bytes() -> (u64, u64) {
    (LIVE.load(Ordering::Relaxed), PEAK.load(Ordering::Relaxed))
}
