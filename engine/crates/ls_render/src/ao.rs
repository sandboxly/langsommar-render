//! Ambient occlusion: GTAO, as the Godot game's `ls_ao.gd` runs it. Two full-screen passes
//! after the depth prepass (the horizon search, then a depth-aware denoise), into a one-byte
//! texture every opaque material reads at its own pixel and applies to the AMBIENT light in
//! full and to the direct light by `LIGHT_AFFECT`: that is what ambient occlusion is, and a
//! pass multiplying the finished frame would darken the sun.
//!
//! "It is integral to the look of the game. Make sure to use GTAO and not SSAO" (2026-11-17).

use crate::gpu::{Gpu, GpuTimer};
use crate::shaders;
use glam::Mat4;

/// ls_ao.gd: what counts as near enough to hide sky (m), the share of that over which a far
/// occluder fades, the final power (1.6 read "a tad too strong"), the depths past which far
/// terrain is the sky's, the longest screen step at 1080 lines, the denoise's tolerance.
pub const RADIUS: f32 = 0.6;
pub const FALLOFF: f32 = 0.615;
pub const POWER: f32 = 1.25;
/// How much of the occlusion is laid on: the shade is `1 - STRENGTH * (1 - ao^POWER)`. Halved
/// (the user, 2026-12-02: "can we reduce the strength of AO overall by like 50%. It's too
/// much"): the power stays (it sets how hard a crease reads against its surroundings), the
/// depth of every shade is half.
pub const STRENGTH: f32 = 0.5;
pub const FADE_START: f32 = 60.0;
pub const FADE_END: f32 = 90.0;
pub const MAX_RADIUS_PX: f32 = 260.0;
pub const DENOISE_TOLERANCE: f32 = 0.06;

/// What the player chooses in the options.
///
/// - `High` is the Godot game's: the horizon pass on every pixel, three slices of eight steps.
/// - `Medium` runs the same search on every second pixel each way (the default; on the lit
///   frame it differs from High by 1.8/255 a channel where either differs from none by 9).
/// - `Low` is Medium with two slices of four steps: a quarter of the depth reads.
/// - `Off` draws no occlusion and skips the depth prepass it needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Off,
    Low,
    Medium,
    High,
}

impl Quality {
    pub const ALL: [Quality; 4] = [Quality::Off, Quality::Low, Quality::Medium, Quality::High];

    /// (the horizon pass's pixel in the frame's, slices, steps a side)
    fn params(self) -> (u32, u32, u32) {
        match self {
            Quality::Off | Quality::Medium => (2, 3, 8),
            Quality::Low => (2, 2, 4),
            Quality::High => (1, 3, 8),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Quality::Off => "off",
            Quality::Low => "low",
            Quality::Medium => "medium",
            Quality::High => "high",
        }
    }

    pub fn from_name(s: &str) -> Option<Quality> {
        Quality::ALL.into_iter().find(|q| q.name() == s)
    }
}

const RAW: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
pub const OUT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;

struct Sized {
    raw: wgpu::TextureView,
    out: wgpu::TextureView,
    gtao_bind: wgpu::BindGroup,
    denoise_bind: wgpu::BindGroup,
    size: (u32, u32),
}

pub struct Ao {
    gtao: wgpu::RenderPipeline,
    denoise: wgpu::RenderPipeline,
    gtao_layout: wgpu::BindGroupLayout,
    denoise_layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    sized: Option<Sized>,
    /// The player's setting. Change it through `Renderer::set_ao`.
    pub quality: Quality,
    /// What the materials read when there is no AO: one white texel (its size never matches
    /// the viewport's, and `ls_ao` answers 1 for a size that does not match).
    pub blank: wgpu::TextureView,
}

impl Ao {
    pub fn new(gpu: &Gpu) -> Ao {
        let d = &gpu.device;
        let fr = wgpu::ShaderStages::FRAGMENT;
        let uniform = wgpu::BindGroupLayoutEntry { binding: 0, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let tex = |sample_type| wgpu::BindGroupLayoutEntry { binding: 1, visibility: fr, ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let gtao_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gtao"), entries: &[uniform, tex(wgpu::TextureSampleType::Depth)] });
        let depth2 = wgpu::BindGroupLayoutEntry { binding: 2, ..tex(wgpu::TextureSampleType::Depth) };
        let denoise_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gtao denoise"), entries: &[uniform, tex(wgpu::TextureSampleType::Float { filterable: false }), depth2] });
        let pipeline = |label, file, layout: &wgpu::BindGroupLayout, format: wgpu::TextureFormat| {
            let shader = shaders::module(d, file);
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: &[Some(layout)], immediate_size: 0 });
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let gtao = pipeline("gtao", "gtao.wgsl", &gtao_layout, RAW);
        let denoise = pipeline("gtao denoise", "gtao_denoise.wgsl", &denoise_layout, OUT);
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("gtao"), size: 144, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let blank_tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("no ao"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: OUT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(blank_tex.as_image_copy(), &[255], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1), rows_per_image: None }, wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
        Ao { gtao, denoise, gtao_layout, denoise_layout, params, sized: None, quality: Quality::Medium, blank: blank_tex.create_view(&Default::default()) }
    }

    fn scale(&self) -> u32 {
        self.quality.params().0
    }

    /// The textures for this frame size, over this depth buffer. Returns what the materials read.
    pub fn resize(&mut self, gpu: &Gpu, size: (u32, u32), depth: &wgpu::TextureView) -> wgpu::TextureView {
        let d = &gpu.device;
        let make = |label, format, size: (u32, u32)| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default())
        };
        let k = self.scale();
        let raw = make("gtao raw", RAW, (size.0.div_ceil(k), size.1.div_ceil(k)));
        let out = make("ao", OUT, size);
        let bind = |label, layout, view: &wgpu::TextureView| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) }],
            })
        };
        let gtao_bind = bind("gtao", &self.gtao_layout, depth);
        let denoise_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gtao denoise"),
            layout: &self.denoise_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&raw) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
            ],
        });
        self.sized = Some(Sized { raw, out: out.clone(), gtao_bind, denoise_bind, size });
        out
    }

    /// The two passes. After the depth prepass, before anything is shaded.
    pub fn run(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, proj: Mat4, near: f32) {
        let Some(s) = &self.sized else { return };
        let (w, h) = (s.size.0 as f32, s.size.1 as f32);
        let mut p = [0f32; 36];
        p[..16].copy_from_slice(&proj.inverse().to_cols_array());
        p[16..20].copy_from_slice(&[RADIUS, FALLOFF, proj.y_axis.y.abs() * 0.5 * h, MAX_RADIUS_PX * h / 1080.0]);
        p[20..24].copy_from_slice(&[w, h, FADE_START, FADE_END]);
        p[24..28].copy_from_slice(&[POWER, DENOISE_TOLERANCE, 1.0 / proj.x_axis.x, 1.0 / proj.y_axis.y]);
        p[28] = near;
        p[29] = self.scale() as f32;
        p[30] = self.quality.params().1 as f32;
        p[31] = self.quality.params().2 as f32;
        p[32] = STRENGTH;
        gpu.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&p));
        for (label, pipeline, bind, target) in [("gtao", &self.gtao, &s.gtao_bind, &s.raw), ("gtao denoise", &self.denoise, &s.denoise_bind, &s.out)] {
            let slot = timer.alloc(label);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::WHITE), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(slot),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.draw(0..3, 0..1);
        }
        ls_prof::count("draws", 2.0);
    }
}
