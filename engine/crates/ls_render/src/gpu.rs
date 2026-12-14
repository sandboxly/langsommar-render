//! The device, and the GPU pass timer.
//!
//! All GPU access in this engine goes through wgpu: Vulkan on Linux, the Deck and Windows,
//! Metal on the Mac (docs/rust-engine.md, assumption A1).

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Cloned for the loading screen, which draws with the device while a worker builds the world
/// on it (main.rs `App`; wgpu's handles are shared references).
#[derive(Clone)]
pub struct Gpu {
    /// Held, not read: the adapter and the window's surface were made from it.
    #[allow(dead_code)]
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub features: wgpu::Features,
    /// What this machine can trace, resolved once here (rt/caps.rs).
    pub rt: crate::rt::RtCaps,
}

impl Gpu {
    /// `window`: a window to be compatible with (its surface is made and returned), or None for
    /// an offscreen device (the shots, Material Studio's preview).
    pub fn new(window: Option<wgpu::SurfaceTarget<'static>>) -> (Gpu, Option<wgpu::Surface<'static>>) {
        ls_prof::scope!("gpu init");
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        // Backend validation layers only when asked (LS_GPU_VALIDATE=1). The indirect-call
        // validation is off: the cull pass is the only writer of indirect arguments and it
        // cannot write a count past a bucket's capacity, and the check costs a compute pass.
        desc.flags = if std::env::var("LS_GPU_VALIDATE").is_ok() { wgpu::InstanceFlags::debugging() } else { wgpu::InstanceFlags::empty() };
        desc.flags.remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
        let instance = wgpu::Instance::new(desc);
        let surface = window.map(|w| instance.create_surface(w).expect("create surface"));
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface.as_ref(),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("no GPU adapter");
        let info = adapter.get_info();
        // Ask for what the engine can use, and only what the adapter has: every one of these
        // has a fallback path or is a profiling extra.
        let wanted = wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::INDIRECT_FIRST_INSTANCE
            | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
            | wgpu::Features::TEXTURE_COMPRESSION_BC
            | wgpu::Features::TEXTURE_COMPRESSION_ASTC
            | wgpu::Features::DEPTH_CLIP_CONTROL;
        let raster = wanted & adapter.features();
        // Ray tracing (phase 70, rt/caps.rs): ray query and the bindless textures, only where
        // the adapter has them and the machine will be offered tracing (not the Deck; not under
        // `--nort`). `required_limits: adapter.limits()` is load-bearing for it: wgpu's default
        // limits leave every acceleration-structure limit at 0.
        let machine = crate::rt::caps::Machine::detect();
        // `--nort` (the game's flag, read here because the device is made here).
        let asked_off = std::env::args().skip(1).any(|a| a == "--nort");
        let rt = crate::rt::RtCaps::wanted(adapter.features(), machine, asked_off);
        let request = |features: wgpu::Features| {
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("langsommar"),
                required_features: features,
                required_limits: adapter.limits(),
                // wgpu 30 refuses an EXPERIMENTAL_* feature without this. Only then: a device
                // without ray tracing is created exactly as before phase 70.
                // SAFETY: the experimental API is used only by rt/ and pinned to wgpu =30.0.2
                // (engine/crates/langsommar/Cargo.toml). Its known gaps (no BLAS refit or
                // compaction, a TLAS rebuilt after any BLAS rebuild, no RT pipelines, CPU-bound
                // TLAS builds) are recorded in docs/rust-engine.md, "Phase 70", and re-measured
                // by examples/rq_probe.rs.
                experimental_features: if features.contains(crate::rt::caps::RAY_QUERY) { unsafe { wgpu::ExperimentalFeatures::enabled() } } else { wgpu::ExperimentalFeatures::disabled() },
                ..Default::default()
            }))
        };
        // NEVER FAIL FOR TRACING: a device that refuses the ray-tracing features is asked again
        // without them, and the machine is simply not offered tracing.
        let (device, queue, features) = match request(raster | rt) {
            Ok((d, q)) => (d, q, raster | rt),
            Err(e) if !rt.is_empty() => {
                eprintln!("RT DEVICE REFUSED ({e}): asking again without ray tracing");
                let (d, q) = request(raster).expect("no GPU device");
                (d, q, raster)
            }
            Err(e) => panic!("no GPU device: {e}"),
        };
        let rt = crate::rt::RtCaps::resolve(features, &device.limits(), machine, asked_off);
        // A validation error is a bug in the engine. Say so loudly and keep the count, so a
        // probe can refuse a run that had one (a failed pipeline still draws: CLAUDE.md).
        device.on_uncaptured_error(Arc::new(|e| {
            GPU_ERRORS.fetch_add(1, Ordering::Relaxed);
            eprintln!("GPU ERROR: {e}");
            if let Ok(mut l) = GPU_ERROR_LINES.lock() {
                if l.len() < 16 {
                    l.push(e.to_string());
                }
            }
        }));
        println!("rt: {}", rt.describe());
        (Gpu { instance, adapter, device, queue, info, features, rt }, surface)
    }

    pub fn describe(&self) -> String {
        format!("{} ({:?}, {:?})", self.info.name, self.info.backend, self.info.device_type)
    }
}

/// A target's format as raw bytes: the interface draws into it so it blends in display space as
/// Godot's canvas does (the game's ui_gpu.rs; the frame's `ui_output`).
pub fn raw_format(f: wgpu::TextureFormat) -> wgpu::TextureFormat {
    f.remove_srgb_suffix()
}

/// A target's raw view: the interface's (its texture lists `raw_format` in `view_formats`).
pub fn raw_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor { format: Some(raw_format(t.format())), ..Default::default() })
}

pub static GPU_ERRORS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn gpu_errors() -> u32 {
    GPU_ERRORS.load(Ordering::Relaxed)
}

/// The first lines of the errors since the last take (the probe server's reply says them).
static GPU_ERROR_LINES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub fn take_gpu_error_lines() -> Vec<String> {
    GPU_ERROR_LINES.lock().map(|mut l| std::mem::take(&mut *l)).unwrap_or_default()
}

// ---------------------------------------------------------------------------------------------
// The pass timer
// ---------------------------------------------------------------------------------------------

/// Most timed passes in one frame.
const MAX_PASSES: u32 = 48;

const FREE: u8 = 0;
const PENDING: u8 = 1;
const READY: u8 = 2;

struct Readback {
    buf: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame: u64,
    names: Vec<(&'static str, u16)>,
}

/// Times every pass of a frame with a timestamp pair and hands the result to `ls_prof`.
///
/// Nothing waits: the frame's timestamps are resolved into a buffer, copied into a readback
/// buffer and mapped; a few frames later the map completes and the spans are attached to the
/// frame they were measured in. On a device without timestamp queries every call is a no-op and
/// the profiler simply has no GPU rows.
pub struct GpuTimer {
    set: Option<wgpu::QuerySet>,
    resolve: Option<wgpu::Buffer>,
    period: f32,
    pool: Vec<Readback>,
    cur: Vec<(&'static str, u16)>,
    /// Readback copied this frame, waiting for the submit before it can be mapped.
    armed: Option<usize>,
}

impl GpuTimer {
    pub fn new(gpu: &Gpu) -> GpuTimer {
        let on = gpu.features.contains(wgpu::Features::TIMESTAMP_QUERY);
        GpuTimer {
            set: on.then(|| {
                gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("pass timer"),
                    ty: wgpu::QueryType::Timestamp,
                    count: MAX_PASSES * 2,
                })
            }),
            resolve: on.then(|| {
                gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("pass timer resolve"),
                    size: MAX_PASSES as u64 * 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            }),
            period: gpu.queue.get_timestamp_period(),
            pool: Vec::new(),
            cur: Vec::new(),
            armed: None,
        }
    }

    pub fn available(&self) -> bool {
        self.set.is_some()
    }

    /// Reserve a timestamp pair for a pass. Passes are reported in the order they are reserved.
    pub fn alloc(&mut self, name: &'static str) -> Option<u32> {
        self.set.as_ref()?;
        if self.cur.len() as u32 >= MAX_PASSES {
            return None;
        }
        self.cur.push((name, 0));
        Some(self.cur.len() as u32 - 1)
    }

    pub fn render_writes(&self, slot: Option<u32>) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        Some(wgpu::RenderPassTimestampWrites {
            query_set: self.set.as_ref()?,
            beginning_of_pass_write_index: Some(slot? * 2),
            end_of_pass_write_index: Some(slot? * 2 + 1),
        })
    }

    pub fn compute_writes(&self, slot: Option<u32>) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        Some(wgpu::ComputePassTimestampWrites {
            query_set: self.set.as_ref()?,
            beginning_of_pass_write_index: Some(slot? * 2),
            end_of_pass_write_index: Some(slot? * 2 + 1),
        })
    }

    /// A slot's query set and its two indices, for a scope that spans several passes (the
    /// first one's begin, the last one's end).
    pub fn span(&self, slot: Option<u32>) -> Option<(&wgpu::QuerySet, u32, u32)> {
        Some((self.set.as_ref()?, slot? * 2, slot? * 2 + 1))
    }

    /// After the frame's last pass, before `encoder.finish()`.
    pub fn resolve(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, frame: u64) {
        let (Some(set), Some(resolve)) = (&self.set, &self.resolve) else { return };
        if self.cur.is_empty() {
            return;
        }
        let n = self.cur.len() as u32;
        encoder.resolve_query_set(set, 0..n * 2, resolve, 0);
        let i = match self.pool.iter().position(|r| r.state.load(Ordering::Acquire) == FREE) {
            Some(i) => i,
            None => {
                self.pool.push(Readback {
                    buf: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("pass timer readback"),
                        size: MAX_PASSES as u64 * 16,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    state: Arc::new(AtomicU8::new(FREE)),
                    frame: 0,
                    names: Vec::new(),
                });
                self.pool.len() - 1
            }
        };
        encoder.copy_buffer_to_buffer(resolve, 0, &self.pool[i].buf, 0, n as u64 * 16);
        let r = &mut self.pool[i];
        r.frame = frame;
        r.names.clear();
        r.names.extend_from_slice(&self.cur);
        self.cur.clear();
        self.armed = Some(i);
    }

    /// After `queue.submit`: map this frame's readback, and collect any that have arrived.
    pub fn after_submit(&mut self) {
        if let Some(i) = self.armed.take() {
            let r = &self.pool[i];
            r.state.store(PENDING, Ordering::Release);
            let state = r.state.clone();
            r.buf.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                state.store(if res.is_ok() { READY } else { FREE }, Ordering::Release);
            });
        }
        for r in self.pool.iter_mut() {
            if r.state.load(Ordering::Acquire) != READY {
                continue;
            }
            {
                let data = r.buf.slice(..).get_mapped_range().expect("mapped");
                let t: &[u64] = bytemuck::cast_slice(&data[..r.names.len() * 16]);
                let t0 = t.iter().copied().filter(|v| *v != 0).min().unwrap_or(0);
                let ns = |v: u64| ((v - t0) as f64 * self.period as f64) as u64;
                let spans = r
                    .names
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| t[i * 2] != 0 && t[i * 2 + 1] >= t[i * 2])
                    .map(|(i, (name, depth))| ls_prof::GpuSpan { name, start: ns(t[i * 2]), end: ns(t[i * 2 + 1]), depth: *depth })
                    .collect();
                ls_prof::gpu_spans(r.frame, spans);
            }
            r.buf.unmap();
            r.state.store(FREE, Ordering::Release);
        }
    }
}
