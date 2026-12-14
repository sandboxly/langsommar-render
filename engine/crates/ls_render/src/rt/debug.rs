//! The debug views' pass (phase 72): pt_debug.wgsl traces every pixel's primary ray through the
//! scene and writes its hit, painted as one view, into a target of its own, which is then copied
//! over the frame's HDR target after the water pass. So a view replaces the raster's scene and
//! still passes through the antialiasing and the grade (a still `--shot` converges the jitter,
//! as the raster's does).
//!
//! Every pixel also classifies its traced distance against the raster's depth (ls_rt agree.rs)
//! into six counters, which a `--shot` reads back and prints as `RT AGREE`: the number that says
//! the structures stand where the raster draws, measured instead of eyeballed.

use super::scene::{wgsl_bindings, Scene};
use crate::gpu::Gpu;
use ls_rt::agree::{Counts, CLASSES};
use ls_rt::DebugView;

pub struct Debug {
    pub view: DebugView,
    /// The kernel, for the bindless table's size it was compiled for.
    pipeline: Option<(usize, wgpu::ComputePipeline)>,
    out_layout: wgpu::BindGroupLayout,
    target: Option<((u32, u32), wgpu::Texture, wgpu::TextureView)>,
    counts: wgpu::Buffer,
    readback: wgpu::Buffer,
}

const COUNTS_BYTES: u64 = (CLASSES.len() * 4) as u64;

/// The kernel's source: the enables first (WGSL wants them before anything), ls_rt's prelude,
/// the scene's bindings, then pt_debug.wgsl (which includes common.wgsl and pt_scene.wgsl).
pub fn kernel(name: &str, textures: usize) -> String {
    format!("enable wgpu_ray_query;\nenable wgpu_binding_array;\n{}\n{}\n{}", ls_rt::wgsl::prelude(), wgsl_bindings(textures), crate::shaders::source(name))
}

impl Debug {
    pub fn new(gpu: &Gpu, view: DebugView) -> Debug {
        let d = &gpu.device;
        let out_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt debug out"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: crate::renderer::HDR, view_dimension: wgpu::TextureViewDimension::D2 },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let counts = d.create_buffer(&wgpu::BufferDescriptor { label: Some("rt agree"), size: COUNTS_BYTES, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = d.create_buffer(&wgpu::BufferDescriptor { label: Some("rt agree readback"), size: COUNTS_BYTES, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Debug { view, pipeline: None, out_layout, target: None, counts, readback }
    }

    fn pipeline(&mut self, gpu: &Gpu, scene: &Scene, globals: &wgpu::BindGroupLayout) -> &wgpu::ComputePipeline {
        let n = scene.texture_capacity();
        if self.pipeline.as_ref().is_none_or(|p| p.0 != n) {
            ls_prof::scope!("rt debug kernel");
            let t0 = std::time::Instant::now();
            let src = kernel("pt_debug.wgsl", n);
            // `LS_RT_DUMP=<file>`: the assembled kernel as the device gets it (prelude, bindings
            // and includes spliced in), for naga's own tools.
            if let Ok(path) = std::env::var("LS_RT_DUMP") {
                let _ = std::fs::write(path, &src);
            }
            let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("pt_debug.wgsl"), source: wgpu::ShaderSource::Wgsl(src.into()) });
            let layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rt debug"),
                bind_group_layouts: &[Some(globals), Some(&scene.layout), Some(&scene.tex_layout), Some(&self.out_layout)],
                immediate_size: 0,
            });
            let p = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("rt debug"), layout: Some(&layout), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
            println!("RT KERNEL pt_debug textures={n} compiled in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
            self.pipeline = Some((n, p));
        }
        &self.pipeline.as_ref().unwrap().1
    }

    /// Trace the frame's pixels and lay the view over `hdr` (which must take COPY_DST).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, scene: &Scene, globals_layout: &wgpu::BindGroupLayout, globals: &wgpu::BindGroup, hdr: &wgpu::Texture, depth: &wgpu::TextureView, size: (u32, u32), writes: Option<wgpu::ComputePassTimestampWrites>) {
        let (Some(bind), Some(tex_bind)) = (scene.bind.clone(), scene.tex_bind.clone()) else { return };
        if self.target.as_ref().is_none_or(|t| t.0 != size) {
            let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("rt debug"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::renderer::HDR,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let view = tex.create_view(&Default::default());
            self.target = Some((size, tex, view));
        }
        let out = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt debug out"),
            layout: &self.out_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&self.target.as_ref().unwrap().2) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) },
                wgpu::BindGroupEntry { binding: 2, resource: self.counts.as_entire_binding() },
            ],
        });
        enc.clear_buffer(&self.counts, 0, None);
        let pipeline = self.pipeline(gpu, scene, globals_layout).clone();
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rt debug"), timestamp_writes: writes });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, globals, &[]);
            pass.set_bind_group(1, &bind, &[]);
            pass.set_bind_group(2, &tex_bind, &[]);
            pass.set_bind_group(3, &out, &[]);
            pass.dispatch_workgroups(size.0.div_ceil(8), size.1.div_ceil(8), 1);
        }
        let t = &self.target.as_ref().unwrap().1;
        enc.copy_texture_to_texture(t.as_image_copy(), hdr.as_image_copy(), wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 });
        enc.copy_buffer_to_buffer(&self.counts, 0, &self.readback, 0, COUNTS_BYTES);
    }

    /// The last submitted frame's agreement counts (waits for the GPU: a probe's, at a shot).
    pub fn agreement(&self, gpu: &Gpu) -> Option<Counts> {
        self.target.as_ref()?;
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).ok();
        let c: [u32; 6] = {
            let data = slice.get_mapped_range().expect("mapped");
            let words: &[u32] = bytemuck::cast_slice(&data);
            std::array::from_fn(|i| words[i])
        };
        self.readback.unmap();
        Some(Counts(c))
    }
}
