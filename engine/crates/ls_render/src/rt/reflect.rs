//! The hybrid mode's traced reflections (phase 76): `shaders/pt_reflect.wgsl` after the opaque
//! scene and the copy the transparents read, before the water's pass, into one of two textures
//! at the render size times the machine's scale (ls_rt reflect.rs), the other being last
//! frame's, which the kernel blends with below the full scale. The lake (water.wgsl) and the
//! window glass (building.wgsl) read this frame's texture through the globals' binding 12
//! (common.wgsl `traced_reflection`) in their traced builds, in place of the raster's mirror.
//!
//! The renderer keeps the globals per pair of the shadow's and the reflections' textures: the
//! frame binds the pair it writes, this kernel one naming the blank at 12 (it reads its history
//! through its own group, and a texture may not be a storage target and a sampled binding in one
//! dispatch).

use super::scene::Scene;
use crate::gpu::Gpu;

pub struct TracedReflection {
    /// The fraction of the render size per axis (ls_rt reflect.rs).
    pub scale: f32,
    pipeline: Option<(usize, wgpu::ComputePipeline)>,
    out_layout: wgpu::BindGroupLayout,
    targets: Option<Targets>,
    /// Which of the two this frame writes.
    pub write: usize,
    /// Whether this frame blends with the last (ls_rt shadow.rs `History`, the shadow's rule:
    /// only right after a traced frame).
    history: ls_rt::shadow::History,
}

struct Targets {
    render: (u32, u32),
    size: (u32, u32),
    views: [wgpu::TextureView; 2],
}

/// The kernel's source, as the debug kernel's (rt/debug.rs `kernel`).
pub fn kernel(textures: usize) -> String {
    super::debug::kernel("pt_reflect.wgsl", textures)
}

/// A texel: the radiance and the kind's signed distance and the pane's sun, as halves in four
/// words (ls_rt reflect.rs). A storage format every backend writes without a feature.
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;

impl TracedReflection {
    pub fn new(gpu: &Gpu, scale: f32) -> TracedReflection {
        let tex = |binding, sample_type| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let out_layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt reflect out"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: FORMAT, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
                tex(1, wgpu::TextureSampleType::Uint),
                tex(2, wgpu::TextureSampleType::Depth),
                tex(3, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });
        TracedReflection { scale, pipeline: None, out_layout, targets: None, write: 0, history: Default::default() }
    }

    /// The two textures for this render size; true when they were (re)made, so the globals that
    /// name them must be made again.
    pub fn ensure(&mut self, gpu: &Gpu, render: (u32, u32)) -> bool {
        if self.targets.as_ref().is_some_and(|t| t.render == render) {
            return false;
        }
        let size = ls_rt::shadow::target_size(render, self.scale);
        let views = std::array::from_fn(|i| {
            gpu.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(["rt reflect a", "rt reflect b"][i]),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        });
        self.targets = Some(Targets { render, size, views });
        self.history.forget();
        true
    }

    /// Texture `i` (for the globals' binding 12).
    pub fn view(&self, i: usize) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.views[i])
    }

    pub fn size(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| t.size)
    }

    /// The next frame: `traced`, it writes the other texture and says whether it blends with a
    /// history (below the full scale only); untraced, the history is forgotten.
    pub fn next_frame(&mut self, traced: bool) -> bool {
        if traced {
            self.write ^= 1;
        }
        self.history.step(traced) && ls_rt::reflect::temporal(self.scale)
    }

    fn pipeline(&mut self, gpu: &Gpu, scene: &Scene, globals: &wgpu::BindGroupLayout) -> wgpu::ComputePipeline {
        let n = scene.texture_capacity();
        if self.pipeline.as_ref().is_none_or(|p| p.0 != n) {
            ls_prof::scope!("rt reflect kernel");
            let t0 = std::time::Instant::now();
            let src = kernel(n);
            let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pt_reflect.wgsl"), source: wgpu::ShaderSource::Wgsl(src.into()) });
            let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rt reflect"),
                bind_group_layouts: &[Some(globals), Some(&scene.layout), Some(&scene.tex_layout), Some(&self.out_layout)],
                immediate_size: 0,
            });
            ls_prof::count("event rt kernel", 1.0);
            let p = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("rt reflect"), layout: Some(&layout), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
            println!("RT KERNEL pt_reflect textures={n} compiled in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            self.pipeline = Some((n, p));
        }
        self.pipeline.as_ref().unwrap().1.clone()
    }

    /// Trace this frame's texture. `globals`: a globals bind group that does NOT name this
    /// frame's texture at binding 12; `frame`: the frame before the transparents (the sky a pane
    /// mirrors where it is on screen).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, scene: &Scene, globals_layout: &wgpu::BindGroupLayout, globals: &wgpu::BindGroup, depth: &wgpu::TextureView, frame: &wgpu::TextureView, writes: Option<wgpu::ComputePassTimestampWrites>) -> bool {
        let (Some(bind), Some(tex_bind)) = (scene.bind.clone(), scene.tex_bind.clone()) else { return false };
        let Some(t) = &self.targets else { return false };
        let (size, w) = (t.size, self.write);
        let out = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt reflect out"),
            layout: &self.out_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&t.views[w]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&t.views[w ^ 1]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(frame) },
            ],
        });
        let pipeline = self.pipeline(gpu, scene, globals_layout);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt reflect"), timestamp_writes: writes });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, globals, &[]);
        pass.set_bind_group(1, &bind, &[]);
        pass.set_bind_group(2, &tex_bind, &[]);
        pass.set_bind_group(3, &out, &[]);
        pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
        true
    }
}
