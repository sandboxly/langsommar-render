//! The hybrid mode's traced sun shadow (phase 75): `shaders/pt_shadow.wgsl` after the depth
//! prepass, into one of two textures at the render size times the machine's scale (ls_rt
//! shadow.rs), the other being last frame's, which the kernel blends with. Every lit shader reads
//! this frame's texture through the globals' binding 11 (common.wgsl `traced_shadow`), so the
//! renderer keeps two globals bind groups, one naming each texture: the scene binds the one that
//! names the texture written this frame, the kernel the one naming last frame's (a texture may
//! not be both a storage target and a sampled binding in one dispatch).
//!
//! TWO DISPATCHES since 2026-12-10 (pt_shadow.wgsl's header has why): `main` traces into a third
//! texture, the RAW answers, and `resolve` blends them with the history into this frame's
//! texture, reading the raw texture's neighbourhood (which one dispatch cannot: its neighbours'
//! answers are not written yet). FOUR since later that day (RENDERING.CLAUDE.md, the traced
//! shadow's four motions): `resolve` writes an unfiltered HISTORY pair, and `filter_1` /
//! `filter_2` (a-trous, through a fourth texture) write what the lit shaders read, so the
//! filter's blur never feeds back into the mean. All run inside the pass's one timer span
//! ("rt shadow", which the governor reads).
//!
//! THE HARD EXPERIMENT (`--rthard=`, ls_rt frame.rs `Hard`, 2026-12-11): `main` alone, writing
//! straight into what the lit shaders read; no resolve, no filter, no history.
//!
//! THE SPLIT (`--rtsplit=`, ls_rt frame.rs `Split`, 2026-12-11): the hard trace of the solids
//! alone, `main` alone as above, or (`filtered`) `main` into the raw texture and `penumbra` from it
//! into what the lit shaders read: a blocker-distance filter, no history.

use super::scene::Scene;
use crate::gpu::Gpu;

pub struct TracedShadow {
    /// The fraction of the render size per axis (ls_rt shadow.rs).
    pub scale: f32,
    /// `--rthard=`: the trace alone, its raw answer what the lit shaders read (`filtered`: then
    /// the two filter passes, no resolve).
    hard: ls_rt::frame::Hard,
    /// `--rtsplit=`: the solids traced hard (`filtered`: then the penumbra pass).
    split: ls_rt::frame::Split,
    /// The trace's, the resolve's, the two filter passes' and the penumbra's pipelines, for a
    /// texture capacity.
    pipeline: Option<(usize, [wgpu::ComputePipeline; 5])>,
    out_layout: wgpu::BindGroupLayout,
    /// The filter passes' groups 0-2: empty. They read only group 3, and binding the scene's
    /// groups (every BLAS and texture of the island) again for each of them cost the CPU 1.8 ms
    /// a pass in wgpu's usage tracking (2026-12-10, measured: submit 6.8 -> 10.5 ms).
    empty: (wgpu::BindGroupLayout, wgpu::BindGroup),
    /// The two textures (this frame's and last frame's swap every frame) and their size.
    targets: Option<Targets>,
    /// Which of the two this frame writes.
    pub write: usize,
    /// Whether this frame blends with the last (ls_rt shadow.rs `History`: only right after a
    /// traced frame).
    history: ls_rt::shadow::History,
}

struct Targets {
    render: (u32, u32),
    size: (u32, u32),
    /// What the lit shaders read: this frame's resolved answers, filtered (`filter_2` writes).
    views: [wgpu::TextureView; 2],
    /// The histories the resolve blends with and writes, unfiltered (the filter's blur must not
    /// feed back into the mean).
    hist: [wgpu::TextureView; 2],
    /// This frame's raw answers (`main` writes, `resolve` reads).
    raw: wgpu::TextureView,
    /// Between the two filter passes.
    mid: wgpu::TextureView,
}

/// The kernel's source, as the debug kernel's (rt/debug.rs `kernel`).
pub fn kernel(textures: usize) -> String {
    super::debug::kernel("pt_shadow.wgsl", textures)
}

impl TracedShadow {
    pub fn new(gpu: &Gpu, scale: f32, hard: ls_rt::frame::Hard, split: ls_rt::frame::Split) -> TracedShadow {
        let out_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt shadow out"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: FORMAT, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let empty_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rt shadow empty"), entries: &[] });
        let empty_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt shadow empty"), layout: &empty_layout, entries: &[] });
        TracedShadow { scale, hard, split, pipeline: None, out_layout, empty: (empty_layout, empty_group), targets: None, write: 0, history: Default::default() }
    }

    /// The same pass at another scale (the governor's rung, shadow_budget.rs, phase 79b): new
    /// textures at the next `ensure` and no history, the kernel KEPT (it does not depend on the
    /// scale). Made with `new` as before, every rung change compiled pt_shadow again on the
    /// frame that changed it (jupiter 6-10 ms from the driver's warm cache; the Mac 0.5 s cold).
    pub fn rescaled(self, scale: f32) -> TracedShadow {
        TracedShadow { scale, targets: None, history: Default::default(), ..self }
    }

    /// The two textures for this render size; true when they were (re)made, so the globals that
    /// name them must be made again.
    pub fn ensure(&mut self, gpu: &Gpu, render: (u32, u32)) -> bool {
        if self.targets.as_ref().is_some_and(|t| t.render == render) {
            return false;
        }
        let size = ls_rt::shadow::target_size(render, self.scale);
        let make = |label: &'static str| {
            gpu.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let views = [make("rt shadow a"), make("rt shadow b")];
        let hist = [make("rt shadow history a"), make("rt shadow history b")];
        self.targets = Some(Targets { render, size, views, hist, raw: make("rt shadow raw"), mid: make("rt shadow filter") });
        self.history.forget();
        true
    }

    /// Texture `i` (for the globals' binding 11).
    pub fn view(&self, i: usize) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.views[i])
    }

    pub fn size(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| t.size)
    }

    /// The next frame: `traced`, it writes the other texture and says whether it has a history
    /// to blend with; untraced, the history is forgotten (the textures stay as they are).
    pub fn next_frame(&mut self, traced: bool) -> bool {
        if traced {
            self.write ^= 1;
        }
        self.history.step(traced)
    }

    fn pipelines(&mut self, gpu: &Gpu, scene: &Scene, globals: &wgpu::BindGroupLayout) -> [wgpu::ComputePipeline; 5] {
        let n = scene.texture_capacity();
        if self.pipeline.as_ref().is_none_or(|p| p.0 != n) {
            ls_prof::scope!("rt shadow kernel");
            ls_prof::count("event rt kernel", 1.0);
            let t0 = std::time::Instant::now();
            let src = kernel(n);
            let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pt_shadow.wgsl"), source: wgpu::ShaderSource::Wgsl(src.into()) });
            let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rt shadow"),
                bind_group_layouts: &[Some(globals), Some(&scene.layout), Some(&scene.tex_layout), Some(&self.out_layout)],
                immediate_size: 0,
            });
            let e = &self.empty.0;
            let filter_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rt shadow filter"),
                bind_group_layouts: &[Some(e), Some(e), Some(e), Some(&self.out_layout)],
                immediate_size: 0,
            });
            let entry = |e: &str, layout: &wgpu::PipelineLayout| gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("rt shadow"), layout: Some(layout), module: &module, entry_point: Some(e), compilation_options: Default::default(), cache: None });
            let passes = [entry("main", &layout), entry("resolve", &layout), entry("filter_1", &filter_layout), entry("filter_2", &filter_layout), entry("penumbra", &filter_layout)];
            println!("RT KERNEL pt_shadow textures={n} compiled in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            self.pipeline = Some((n, passes));
        }
        self.pipeline.as_ref().unwrap().1.clone()
    }

    /// Trace this frame's texture. `globals`: the globals bind group that names LAST frame's
    /// texture at binding 11 (never this frame's: it is the storage target here).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, scene: &Scene, globals_layout: &wgpu::BindGroupLayout, globals: &wgpu::BindGroup, depth: &wgpu::TextureView, writes: Option<wgpu::ComputePassTimestampWrites>) -> bool {
        let (Some(bind), Some(tex_bind)) = (scene.bind.clone(), scene.tex_bind.clone()) else { return false };
        let Some(t) = &self.targets else { return false };
        let (size, w) = (t.size, self.write);
        // The trace writes the raw texture (binding 3 then names last frame's, unread); the
        // resolve reads it and last frame's history and writes this frame's history; the two
        // filter passes read that (binding 3) and write, through `mid`, what the lit shaders read.
        let out_bind = |out: &wgpu::TextureView, raw: &wgpu::TextureView| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt shadow out"),
                layout: &self.out_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(out) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&t.hist[w ^ 1]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(raw) },
                ],
            })
        };
        // Hard: the trace writes what the lit shaders read, and nothing else runs.
        // (pass index, its bind group): the four passes, or the hard experiment's.
        // The split: the trace alone, or the trace into the raw texture and the penumbra from it.
        let binds: Vec<(usize, wgpu::BindGroup)> = match self.hard {
            _ if self.split.on && self.split.filtered => vec![(0, out_bind(&t.raw, &t.views[w ^ 1])), (4, out_bind(&t.views[w], &t.raw))],
            _ if self.split.on => vec![(0, out_bind(&t.views[w], &t.raw))],
            ls_rt::frame::Hard::Off => vec![(0, out_bind(&t.raw, &t.views[w ^ 1])), (1, out_bind(&t.hist[w], &t.raw)), (2, out_bind(&t.mid, &t.hist[w])), (3, out_bind(&t.views[w], &t.mid))],
            ls_rt::frame::Hard::Filtered => vec![(0, out_bind(&t.raw, &t.views[w ^ 1])), (2, out_bind(&t.mid, &t.raw)), (3, out_bind(&t.views[w], &t.mid))],
            ls_rt::frame::Hard::Filtered2 => vec![(0, out_bind(&t.raw, &t.views[w ^ 1])), (2, out_bind(&t.mid, &t.raw)), (3, out_bind(&t.raw, &t.mid)), (2, out_bind(&t.mid, &t.raw)), (3, out_bind(&t.views[w], &t.mid))],
            _ => vec![(0, out_bind(&t.views[w], &t.raw))],
        };
        let passes = self.pipelines(gpu, scene, globals_layout);
        // One timer span over the passes run: the first writes its start, the last its end.
        let (first, second) = match writes {
            Some(ws) => (
                Some(wgpu::ComputePassTimestampWrites { query_set: ws.query_set, beginning_of_pass_write_index: ws.beginning_of_pass_write_index, end_of_pass_write_index: None }),
                Some(wgpu::ComputePassTimestampWrites { query_set: ws.query_set, beginning_of_pass_write_index: None, end_of_pass_write_index: ws.end_of_pass_write_index }),
            ),
            None => (None, None),
        };
        let groups = (size.0.div_ceil(8), size.1.div_ceil(8));
        let n = binds.len();
        let mut writes = [first, None, None, None, None];
        if n == 1 {
            writes[0] = writes[0].take().map(|f| wgpu::ComputePassTimestampWrites { end_of_pass_write_index: second.as_ref().and_then(|s| s.end_of_pass_write_index), ..f });
        } else {
            writes[n - 1] = second;
        }
        const LABELS: [&str; 5] = ["rt shadow", "rt shadow resolve", "rt shadow filter 1", "rt shadow filter 2", "rt shadow penumbra"];
        for (k, (i, out)) in binds.iter().enumerate() {
            let (i, label, pipeline) = (*i, LABELS[*i], &passes[*i]);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: writes[k].take() });
            pass.set_pipeline(pipeline);
            if i < 2 {
                pass.set_bind_group(0, globals, &[]);
                pass.set_bind_group(1, &bind, &[]);
                pass.set_bind_group(2, &tex_bind, &[]);
            } else {
                for g in 0..3 {
                    pass.set_bind_group(g, &self.empty.1, &[]);
                }
            }
            pass.set_bind_group(3, out, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        true
    }
}

/// The texture's format: visibility and the point's distance, half floats (a storage format
/// every backend writes without a feature; two of its four channels would do).
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
