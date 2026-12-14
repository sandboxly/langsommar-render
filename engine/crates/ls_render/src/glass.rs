//! The design system's FROSTED GLASS on the GPU (2026-11-29; docs/claude/UI.CLAUDE.md "Glass"):
//! a blurred, downsampled copy of the finished frame that the interface's glass chips sample
//! behind their tint (ui.wgsl's glass mode; the painter's `Glass::Blur`).
//!
//! THE CHAIN, and why it is cheap: the grade (post.wgsl) is run a second time straight into a
//! HALF-size image (its bilinear read at each half-size pixel's centre is the 2x2 average of the
//! frame: a box filter for free, and the backdrop is the GRADED frame the player sees, not the
//! scene before it), read down to a QUARTER (another 2x2 box), and blurred there with a
//! separable Gaussian of the design's `--blur-hud` (10 reference px, so 10 output px at 1440p;
//! 2.5 quarter-size texels). Four small full-screen passes, run only on a frame whose interface
//! drew glass (`UiGpu::wants_glass`).
//!
//! The images are 8-bit display-space bytes (the half's sRGB view is written by the grade,
//! its raw view read after), which is the space CSS blurs in and the interface blends in.

use crate::gpu::{Gpu, GpuTimer};

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const RAW: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

struct Targets {
    out_size: (u32, u32),
    /// The grade's half-size image: its sRGB view (written) and raw view (read).
    half_srgb: wgpu::TextureView,
    /// The quarter and its pair: half -> b (the box), b -> a (across), a -> b (down); `b` holds
    /// the result.
    quarter_a: wgpu::TextureView,
    quarter_b: wgpu::TextureView,
    box_bind: wgpu::BindGroup,
    x_bind: wgpu::BindGroup,
    y_bind: wgpu::BindGroup,
}

pub struct Glass {
    layout: wgpu::BindGroupLayout,
    down: wgpu::RenderPipeline,
    blur: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    across: wgpu::Buffer,
    downward: wgpu::Buffer,
    targets: Option<Targets>,
}

impl Glass {
    pub fn new(gpu: &Gpu) -> Glass {
        let d = &gpu.device;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("glass"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            ],
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("glass"), source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/glass.wgsl").into()) });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("glass"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipe = |entry: &str| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("glass"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(RAW.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor { label: Some("glass"), mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, address_mode_u: wgpu::AddressMode::ClampToEdge, address_mode_v: wgpu::AddressMode::ClampToEdge, ..Default::default() });
        let buf = |label| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Glass { down: pipe("fs_down"), blur: pipe("fs_blur"), layout, sampler, across: buf("glass across"), downward: buf("glass down"), targets: None }
    }

    /// The blurred image the interface samples (None until the first `ensure`).
    pub fn view(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.quarter_b)
    }

    /// The images for an output of `out` pixels. True when they were made anew (the interface's
    /// bind group must follow).
    pub fn ensure(&mut self, gpu: &Gpu, out: (u32, u32)) -> bool {
        if self.targets.as_ref().is_some_and(|t| t.out_size == out) {
            return false;
        }
        let d = &gpu.device;
        let tex = |label, w: u32, h: u32, format: wgpu::TextureFormat, views: &[wgpu::TextureFormat]| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: views,
            })
        };
        let half = tex("glass half", out.0.div_ceil(2), out.1.div_ceil(2), FORMAT, &[RAW]);
        let qa = tex("glass quarter", out.0.div_ceil(4), out.1.div_ceil(4), RAW, &[]);
        let qb = tex("glass blurred", out.0.div_ceil(4), out.1.div_ceil(4), RAW, &[]);
        let half_raw = half.create_view(&wgpu::TextureViewDescriptor { format: Some(RAW), ..Default::default() });
        let half_srgb = half.create_view(&Default::default());
        let quarter_a = qa.create_view(&Default::default());
        let quarter_b = qb.create_view(&Default::default());
        let bind = |view: &wgpu::TextureView, buf: &wgpu::Buffer| {
            d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glass"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: buf.as_entire_binding() },
                ],
            })
        };
        let box_bind = bind(&half_raw, &self.across);
        let x_bind = bind(&quarter_b, &self.across);
        let y_bind = bind(&quarter_a, &self.downward);
        self.targets = Some(Targets { out_size: out, half_srgb, quarter_a, quarter_b, box_bind, x_bind, y_bind });
        true
    }

    /// The half-size sRGB view the grade writes into.
    pub fn half_target(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.half_srgb)
    }

    /// After the grade wrote the half: down to the quarter, blurred across and down. `sigma` is
    /// the blur in OUTPUT pixels.
    pub fn run(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, sigma: f32) {
        let Some(t) = &self.targets else { return };
        let q = sigma / 4.0;
        gpu.queue.write_buffer(&self.across, 0, bytemuck::cast_slice(&[1.0f32, 0.0, q, 0.0]));
        gpu.queue.write_buffer(&self.downward, 0, bytemuck::cast_slice(&[0.0f32, 1.0, q, 0.0]));
        let passes: [(&wgpu::RenderPipeline, &wgpu::BindGroup, &wgpu::TextureView, &'static str); 3] = [
            (&self.down, &t.box_bind, &t.quarter_b, "glass down"),
            (&self.blur, &t.x_bind, &t.quarter_a, "glass blur x"),
            (&self.blur, &t.y_bind, &t.quarter_b, "glass blur y"),
        ];
        for (pipe, bind, target, name) in passes {
            let slot = timer.alloc(name);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(name),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(slot),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bind, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
