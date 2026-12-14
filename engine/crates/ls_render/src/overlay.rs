//! Screen-space text and rectangles, and the profiler's in-game overlay drawn with them.
//!
//! One vertex buffer, one draw. The font is `font8x8`'s 8x8 bitmap set baked into a 128x64
//! atlas at start; glyph 0 is made solid so a rectangle is "a glyph" too and nothing needs a
//! second pipeline.

use crate::gpu::Gpu;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Vert {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [u8; 4],
}

pub const WHITE: [u8; 4] = [236, 232, 222, 255];
pub const MUTE: [u8; 4] = [160, 156, 146, 255];
pub const CPU: [u8; 4] = [111, 179, 210, 255];
pub const GPU: [u8; 4] = [232, 144, 92, 255];
pub const GOOD: [u8; 4] = [127, 196, 122, 255];
pub const BAD: [u8; 4] = [239, 107, 96, 255];
pub const PANEL: [u8; 4] = [16, 18, 20, 200];

pub struct Overlay {
    verts: Vec<Vert>,
    vbuf: wgpu::Buffer,
    vcap: usize,
    screen_buf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    /// Pixels per font pixel.
    pub scale: f32,
    pub visible: bool,
    report: ls_prof::Report,
    report_age: u32,
}

impl Overlay {
    pub fn new(gpu: &Gpu) -> Overlay {
        let d = &gpu.device;
        // The atlas: 16 x 8 glyphs of 8 x 8.
        let mut pixels = vec![0u8; 128 * 64];
        for (code, glyph) in font8x8::legacy::BASIC_LEGACY.iter().enumerate() {
            let (gx, gy) = (code % 16 * 8, code / 16 * 8);
            for (y, row) in glyph.iter().enumerate() {
                for x in 0..8 {
                    if code == 0 || row & (1 << x) != 0 {
                        pixels[(gy + y) * 128 + gx + x] = 255;
                    }
                }
            }
        }
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("font"),
            size: wgpu::Extent3d { width: 128, height: 64, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            tex.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(128), rows_per_image: None },
            wgpu::Extent3d { width: 128, height: 64, depth_or_array_layers: 1 },
        );
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("overlay"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let screen_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay screen"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor { label: Some("nearest"), ..Default::default() });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("overlay"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: screen_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&tex.create_view(&Default::default())) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("overlay"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/overlay.wgsl").into()),
        });
        let vcap = 16384;
        Overlay {
            verts: Vec::with_capacity(vcap),
            vbuf: Self::make_vbuf(d, vcap),
            vcap,
            screen_buf,
            bind,
            layout,
            shader,
            pipelines: Vec::new(),
            scale: 2.0,
            visible: true,
            report: ls_prof::Report::default(),
            report_age: u32::MAX,
        }
    }

    fn make_vbuf(d: &wgpu::Device, cap: usize) -> wgpu::Buffer {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("overlay verts"),
            size: (cap * std::mem::size_of::<Vert>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn pipeline(&mut self, gpu: &Gpu, format: wgpu::TextureFormat) -> usize {
        if let Some(i) = self.pipelines.iter().position(|p| p.0 == format) {
            return i;
        }
        let d = &gpu.device;
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("overlay"),
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let p = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vert>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x2, 2 => Unorm8x4],
                })],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                // A raw (non-sRGB) target gets the encoding the hardware would have done.
                entry_point: Some(if format.is_srgb() { "fs" } else { "fs_encode" }),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.push((format, p));
        self.pipelines.len() - 1
    }

    // ---- drawing --------------------------------------------------------------------------

    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: [u8; 4]) {
        // Glyph 0 is solid; sample its middle.
        self.quad(x, y, w, h, [4.0 / 128.0, 4.0 / 64.0], [4.0 / 128.0, 4.0 / 64.0], color);
    }

    fn quad(&mut self, x: f32, y: f32, w: f32, h: f32, uv0: [f32; 2], uv1: [f32; 2], color: [u8; 4]) {
        let v = |px, py, u, t| Vert { pos: [px, py], uv: [u, t], color };
        let (a, b, c, d) = (v(x, y, uv0[0], uv0[1]), v(x + w, y, uv1[0], uv0[1]), v(x + w, y + h, uv1[0], uv1[1]), v(x, y + h, uv0[0], uv1[1]));
        self.verts.extend_from_slice(&[a, b, c, a, c, d]);
    }

    /// Draw text; returns the x after the last glyph.
    pub fn text(&mut self, x: f32, y: f32, s: &str, color: [u8; 4]) -> f32 {
        let g = 8.0 * self.scale;
        let mut cx = x;
        for ch in s.chars() {
            let code = if (ch as u32) < 128 { ch as usize } else { '?' as usize };
            if code != ' ' as usize {
                let (u, t) = ((code % 16) as f32 * 8.0 / 128.0, (code / 16) as f32 * 8.0 / 64.0);
                self.quad(cx, y, g, g, [u, t], [u + 8.0 / 128.0, t + 8.0 / 64.0], color);
            }
            cx += g;
        }
        cx
    }

    pub fn line_height(&self) -> f32 {
        10.0 * self.scale
    }

    // ---- the profiler's overlay ---------------------------------------------------------------

    /// Build the profiler HUD for this frame. `budget_ms` draws the green line.
    pub fn profiler(&mut self, size: (u32, u32), budget_ms: f32, header: &str) {
        if !self.visible {
            return;
        }
        ls_prof::scope!("overlay build");
        // The report walks 120 frames of spans: refresh it a few times a second, not per frame.
        self.report_age = self.report_age.wrapping_add(1);
        if self.report_age >= 12 {
            self.report = ls_prof::report(120);
            self.report_age = 0;
        }
        let mut r = self.report.clone();
        // Scopes that did not run in this window (boot, a resize) are not rows.
        r.cpu.retain(|s| s.calls_per_frame >= 0.5 || s.median_ms > 0.0);
        let lh = self.line_height();
        let ch = 8.0 * self.scale;
        let pad = 6.0 * self.scale;
        let w = (62.0 * ch).min(size.0 as f32 - 2.0 * pad);
        let rows = 4 + r.gpu.len().min(16) + r.cpu.len().min(18) + r.counters.len().min(12) + 3;
        let graph_h = 48.0 * self.scale;
        let h = rows as f32 * lh + graph_h + 3.0 * pad;
        let (x0, y0) = (pad, pad);
        self.rect(x0, y0, w, h.min(size.1 as f32 - 2.0 * pad), PANEL);
        let mut y = y0 + pad;
        let x = x0 + pad;
        let over = |ms: f64| if ms > budget_ms as f64 { BAD } else { WHITE };

        self.text(x, y, header, MUTE);
        y += lh;
        let fps = if r.median_ms > 0.0 { 1000.0 / r.median_ms } else { 0.0 };
        let cx = self.text(x, y, &format!("{:5.1} fps  {:6.2} ms", fps, r.median_ms), over(r.median_ms));
        self.text(cx, y, &format!("  p95 {:.2}  p99 {:.2}  max {:.2}", r.p95_ms, r.p99_ms, r.max_ms), MUTE);
        y += lh;
        let cx = self.text(x, y, &format!("GPU {:6.2} ms", r.gpu_median_ms), GPU);
        self.text(cx, y, &format!("  allocs {:.0}/f  {:.1} KiB/f", r.allocs_per_frame, r.bytes_per_frame / 1024.0), MUTE);
        y += lh + pad * 0.5;

        // Frame graph: the last frames as bars, CPU frame time with the GPU's busy time inside.
        let gw = w - 2.0 * pad;
        let top = (budget_ms as f64 * 1.25).max(r.p95_ms * 1.3).max(1.0);
        let bars: Vec<(f64, f64)> = ls_prof::with_history(|hist| {
            let n = hist.len().min(240);
            hist.iter().skip(hist.len() - n).map(|f| (f.ms(), f.gpu_ms())).collect()
        });
        let bw = gw / 240.0;
        for (i, (ms, gms)) in bars.iter().enumerate() {
            let bx = x + i as f32 * bw;
            let bh = ((ms / top).min(1.0) as f32) * graph_h;
            self.rect(bx, y + graph_h - bh, bw.max(1.0), bh, if *ms > top { BAD } else { CPU });
            if *gms > 0.0 {
                let gh = ((gms / top).min(1.0) as f32) * graph_h;
                self.rect(bx, y + graph_h - gh, (bw * 0.5).max(1.0), gh, GPU);
            }
        }
        let by = y + graph_h - (budget_ms as f64 / top) as f32 * graph_h;
        self.rect(x, by, gw, 1.0, GOOD);
        y += graph_h + pad;

        // GPU passes, in pass order, each with a bar scaled to the GPU frame.
        if !r.gpu.is_empty() {
            self.text(x, y, "GPU pass                 median    p95", MUTE);
            y += lh;
            for s in r.gpu.iter().take(16) {
                let frac = if r.gpu_median_ms > 0.0 { (s.median_ms / r.gpu_median_ms).min(1.0) as f32 } else { 0.0 };
                self.rect(x, y + lh - 3.0, gw * frac, 2.0, GPU);
                let name = format!("{}{}", " ".repeat(s.depth as usize), s.name);
                self.text(x, y, &format!("{:<22} {:8.3} {:6.3}", truncate(&name, 22), s.median_ms, s.p95_ms), WHITE);
                y += lh;
            }
        } else {
            self.text(x, y, "GPU pass timing: not available on this device", MUTE);
            y += lh;
        }
        self.text(x, y, "CPU scope                median    p95  calls allocs", MUTE);
        y += lh;
        for s in r.cpu.iter().take(18) {
            let frac = if r.median_ms > 0.0 { (s.median_ms / r.median_ms).min(1.0) as f32 } else { 0.0 };
            self.rect(x, y + lh - 3.0, gw * frac, 2.0, CPU);
            let name = format!("{}{}", " ".repeat(s.depth as usize), s.name);
            self.text(x, y, &format!("{:<22} {:8.3} {:6.3} {:6.1} {:6.1}", truncate(&name, 22), s.median_ms, s.p95_ms, s.calls_per_frame, s.allocs_per_frame), WHITE);
            y += lh;
        }
        if !r.counters.is_empty() {
            self.text(x, y, "counter", MUTE);
            y += lh;
            for (name, v) in r.counters.iter().take(12) {
                self.text(x, y, &format!("{:<22} {:>12}", truncate(name, 22), group_thousands(*v)), WHITE);
                y += lh;
            }
        }
    }

    /// Upload this frame's quads. Call before the pass that [`Overlay::draw`]s them.
    pub fn prepare(&mut self, gpu: &Gpu, size: (u32, u32), format: wgpu::TextureFormat) {
        self.pipeline(gpu, format);
        if self.verts.len() > self.vcap {
            self.vcap = self.verts.len().next_power_of_two();
            self.vbuf = Self::make_vbuf(&gpu.device, self.vcap);
        }
        let s = [size.0 as f32, size.1 as f32, 1.0 / size.0 as f32, 1.0 / size.1 as f32];
        gpu.queue.write_buffer(&self.screen_buf, 0, bytemuck::cast_slice(&s));
        if !self.verts.is_empty() {
            gpu.queue.write_buffer(&self.vbuf, 0, bytemuck::cast_slice(&self.verts));
        }
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, format: wgpu::TextureFormat) {
        if self.verts.is_empty() {
            return;
        }
        let Some(p) = self.pipelines.iter().find(|p| p.0 == format) else { return };
        pass.set_pipeline(&p.1);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.set_vertex_buffer(0, self.vbuf.slice(..));
        pass.draw(0..self.verts.len() as u32, 0..1);
    }

    /// After the frame's last draw of the overlay.
    pub fn clear(&mut self) {
        self.verts.clear();
    }
}

fn truncate(s: &str, n: usize) -> &str {
    if s.len() <= n { s } else { &s[..n] }
}

pub fn group_thousands(v: f64) -> String {
    let neg = v < 0.0;
    let digits = format!("{}", v.abs().round() as u64);
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if neg { format!("-{out}") } else { out }
}
