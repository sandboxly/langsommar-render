//! FRAME GENERATION (phase 85 over the path tracer, now on the tag `archive/rt-advanced`; phase
//! 105 over the raster and the hybrid frame): the textures and passes of one picture between
//! every two real ones. What it decides (when it is offered, the search's tolerances, the pacing,
//! standing aside, the cadence) is ls_rt framegen.rs; how it is presented is main.rs's loop; this
//! module makes the textures and pipelines and binds them.
//!
//! Per real frame B (renderer.rs, while generating):
//! - the post pass writes B's finished picture (graded, no interface) into [`FrameGen::frame_view`],
//!   one of a pair, so the last real frame A is still there;
//! - `shaders/fg_motion.wgsl` ([`FrameGen::motion`]) writes B's depth, B's motion back to A and
//!   A's motion on to B, after the raster's layers (the lake's sheet writes its velocity there);
//! - `shaders/fg_generate.wgsl` ([`FrameGen::generate`]) makes the in-between frame from A, B,
//!   their depths and the two motions;
//! - each present (`Renderer::fg_show`) copies the generated frame or B into the window's image
//!   (`shaders/fg_blit.wgsl`), and the interface is drawn over it there, fresh.

use crate::gpu::Gpu;
use glam::Mat4;
use ls_rt::framegen::{Block, Debug, Motion, Pair};

/// B's depth: the buffer's value and metres.
const Z: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// The motion each way: xy the uv offset, z the depth there, w found.
const MV: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Which picture a present shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    Generated,
    Real,
}

struct Targets {
    /// The frames' size and format (the window's).
    size: (u32, u32),
    format: wgpu::TextureFormat,
    /// The motion's size (the render's).
    msize: (u32, u32),
    frames: [wgpu::TextureView; 2],
    made: wgpu::TextureView,
    z: [wgpu::TextureView; 2],
    back: wgpu::TextureView,
    fwd: wgpu::TextureView,
}

pub struct FrameGen {
    targets: Option<Targets>,
    /// Which of the pair holds B, and whether the other is a usable A (ls_rt framegen.rs).
    pair: Pair,
    /// This frame's in-between frame was made.
    generated: bool,
    /// Last frame's clean clip-to-world (A's pixels back into the world).
    prev_inv_vp: Option<Mat4>,
    motion_pipeline: wgpu::ComputePipeline,
    motion_layout: wgpu::BindGroupLayout,
    gen_module: wgpu::ShaderModule,
    gen_layout: wgpu::BindGroupLayout,
    gen_pl: wgpu::PipelineLayout,
    gen_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    blit_module: wgpu::ShaderModule,
    blit_layout: wgpu::BindGroupLayout,
    blit_pl: wgpu::PipelineLayout,
    blit_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    sampler: wgpu::Sampler,
    block_buf: wgpu::Buffer,
    motion_buf: wgpu::Buffer,
    /// `--fgt=` and `--fgdebug=`.
    pub t: f32,
    pub debug: Debug,
}

fn entry(binding: u32, vis: wgpu::ShaderStages, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: vis, ty, count: None }
}

fn tex(filterable: bool) -> wgpu::BindingType {
    wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }
}

fn uniform() -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }
}

fn storage(format: wgpu::TextureFormat) -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format, view_dimension: wgpu::TextureViewDimension::D2 }
}

fn view(v: &wgpu::TextureView) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::TextureView(v)
}

/// The motion pass's source: ls_rt framegen's prelude (its blocks and constants), then the
/// shader (which splices in common.wgsl, the renderer's globals).
pub fn motion_source() -> String {
    format!("{}\n{}", ls_rt::framegen::prelude(), crate::shaders::source("fg_motion.wgsl"))
}

/// The generation pass's source.
pub fn generate_source() -> String {
    format!("{}\n{}", ls_rt::framegen::prelude(), crate::shaders::source("fg_generate.wgsl"))
}

impl FrameGen {
    pub fn new(gpu: &Gpu, globals: &wgpu::BindGroupLayout) -> FrameGen {
        let d = &gpu.device;
        let c = wgpu::ShaderStages::COMPUTE;
        let f = wgpu::ShaderStages::FRAGMENT;
        let motion_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fg motion"),
            entries: &[
                entry(0, c, wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }),
                entry(1, c, tex(false)),
                entry(2, c, tex(false)),
                entry(3, c, uniform()),
                entry(4, c, storage(Z)),
                entry(5, c, storage(MV)),
                entry(6, c, storage(MV)),
            ],
        });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("fg_motion.wgsl"), source: wgpu::ShaderSource::Wgsl(motion_source().into()) });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("fg motion"), bind_group_layouts: &[Some(globals), Some(&motion_layout)], immediate_size: 0 });
        let motion_pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("fg motion"), layout: Some(&pl), module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let gen_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fg generate"),
            entries: &[
                entry(0, f, tex(true)),
                entry(1, f, tex(true)),
                entry(2, f, tex(false)),
                entry(3, f, tex(false)),
                entry(4, f, tex(false)),
                entry(5, f, tex(false)),
                entry(6, f, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(7, f, uniform()),
            ],
        });
        let gen_module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("fg_generate.wgsl"), source: wgpu::ShaderSource::Wgsl(generate_source().into()) });
        let gen_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("fg generate"), bind_group_layouts: &[Some(&gen_layout)], immediate_size: 0 });
        let blit_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("fg blit"), entries: &[entry(0, f, tex(false))] });
        let blit_module = crate::shaders::module(d, "fg_blit.wgsl");
        let blit_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("fg blit"), bind_group_layouts: &[Some(&blit_layout)], immediate_size: 0 });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fg frames"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let buf = |label, size: usize| d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        FrameGen {
            targets: None,
            pair: Pair::default(),
            generated: false,
            prev_inv_vp: None,
            motion_pipeline,
            motion_layout,
            gen_module,
            gen_layout,
            gen_pl,
            gen_pipelines: Vec::new(),
            blit_module,
            blit_layout,
            blit_pl,
            blit_pipelines: Vec::new(),
            sampler,
            block_buf: buf("fg block", std::mem::size_of::<Block>()),
            motion_buf: buf("fg motion", std::mem::size_of::<Motion>()),
            t: ls_rt::framegen::T_EVEN,
            debug: Debug::Off,
        }
    }

    /// The start of a real frame: the textures at the window's `size` and `format` and the
    /// render's `msize`, and last frame's B made this frame's A. `reset` (a cut, a new size, the
    /// histories dropped) leaves no A: nothing is generated until the next frame.
    pub fn begin(&mut self, gpu: &Gpu, size: (u32, u32), format: wgpu::TextureFormat, msize: (u32, u32), reset: bool) {
        let fits = self.targets.as_ref().is_some_and(|t| t.size == size && t.format == format && t.msize == msize);
        if !fits {
            self.targets = Some(Self::make(gpu, size, format, msize));
            self.forget();
        }
        self.pair.begin(reset);
        self.generated = false;
    }

    /// A frame rendered without generation (standing aside, the Options' row off): the pair,
    /// B's depth and the inverse view-projection are not written, so nothing left in them may be
    /// the next generating frame's A (ls_rt framegen.rs `Pair`).
    pub fn forget(&mut self) {
        self.pair.forget();
        self.prev_inv_vp = None;
        self.generated = false;
    }

    fn make(gpu: &Gpu, size: (u32, u32), format: wgpu::TextureFormat, msize: (u32, u32)) -> Targets {
        use wgpu::TextureUsages as U;
        let make = |label, s: (u32, u32), format, usage| {
            gpu.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: s.0.max(1), height: s.1.max(1), depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let pic = U::RENDER_ATTACHMENT | U::TEXTURE_BINDING;
        let st = U::STORAGE_BINDING | U::TEXTURE_BINDING;
        Targets {
            size,
            format,
            msize,
            frames: [make("fg frame a", size, format, pic), make("fg frame b", size, format, pic)],
            made: make("fg generated", size, format, pic),
            z: [make("fg z a", msize, Z, st), make("fg z b", msize, Z, st)],
            back: make("fg back", msize, MV, st),
            fwd: make("fg fwd", msize, MV, st),
        }
    }

    /// Where the post pass writes B (after `begin`).
    pub fn frame_view(&self) -> Option<&wgpu::TextureView> {
        self.targets.as_ref().map(|t| &t.frames[self.pair.cur])
    }

    /// Whether this frame has an in-between frame to show.
    pub fn generated(&self) -> bool {
        self.generated
    }

    /// The motion pass. `vp`: this frame's CLEAN world-to-clip (without the temporal jitter: the
    /// pictures are unjittered, ls_rt framegen.rs `Motion`); `velocity`: the scene pass's velocity
    /// target and whether it was kept this frame (the wind's plants within their reach, a felled
    /// trunk, the animals, the fliers, the lake's sheet; renderer.rs keeps it while generating).
    pub fn motion(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, globals: &wgpu::BindGroup, depth: &wgpu::TextureView, velocity: (&wgpu::TextureView, bool), vp: Mat4, writes: Option<wgpu::ComputePassTimestampWrites>) {
        let Some(t) = &self.targets else { return };
        let inv = vp.inverse();
        let block = Motion {
            inv_vp_prev: self.prev_inv_vp.unwrap_or(Mat4::IDENTITY).to_cols_array(),
            vp_cur: vp.to_cols_array(),
            inv_vp_cur: inv.to_cols_array(),
            flags: [(self.pair.has_a() && self.prev_inv_vp.is_some()) as u8 as f32, 0.0, velocity.1 as u8 as f32, 0.0],
        };
        gpu.queue.write_buffer(&self.motion_buf, 0, bytemuck::bytes_of(&block));
        let prev = self.pair.a();
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fg motion"),
            layout: &self.motion_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view(depth) },
                wgpu::BindGroupEntry { binding: 1, resource: view(velocity.0) },
                wgpu::BindGroupEntry { binding: 2, resource: view(&t.z[prev]) },
                wgpu::BindGroupEntry { binding: 3, resource: self.motion_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: view(&t.z[self.pair.cur]) },
                wgpu::BindGroupEntry { binding: 5, resource: view(&t.back) },
                wgpu::BindGroupEntry { binding: 6, resource: view(&t.fwd) },
            ],
        });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("fg motion"), timestamp_writes: writes });
        pass.set_pipeline(&self.motion_pipeline);
        pass.set_bind_group(0, globals, &[]);
        pass.set_bind_group(1, &bind, &[]);
        pass.dispatch_workgroups(t.msize.0.div_ceil(8), t.msize.1.div_ceil(8), 1);
        drop(pass);
        self.prev_inv_vp = Some(inv);
        self.pair.rendered();
    }

    fn gen_pipeline(&mut self, gpu: &Gpu, format: wgpu::TextureFormat) -> usize {
        if let Some(i) = self.gen_pipelines.iter().position(|p| p.0 == format) {
            return i;
        }
        let p = Self::fullscreen(gpu, "fg generate", &self.gen_pl, &self.gen_module, format);
        self.gen_pipelines.push((format, p));
        self.gen_pipelines.len() - 1
    }

    fn blit_pipeline(&mut self, gpu: &Gpu, format: wgpu::TextureFormat) -> usize {
        if let Some(i) = self.blit_pipelines.iter().position(|p| p.0 == format) {
            return i;
        }
        let p = Self::fullscreen(gpu, "fg blit", &self.blit_pl, &self.blit_module, format);
        self.blit_pipelines.push((format, p));
        self.blit_pipelines.len() - 1
    }

    fn fullscreen(gpu: &Gpu, label: &str, pl: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(pl),
            vertex: wgpu::VertexState { module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(format.into())] }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// The in-between frame, from A and B, into its own texture, and into `also` (a probe's
    /// capture, `--fgseq=`) in that format. Nothing when there is no A.
    pub fn generate(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, writes: Option<wgpu::RenderPassTimestampWrites>, also: Option<(&wgpu::TextureView, wgpu::TextureFormat)>) {
        if !self.pair.can_generate() {
            return;
        }
        let Some(format) = self.targets.as_ref().map(|t| t.format) else { return };
        gpu.queue.write_buffer(&self.block_buf, 0, bytemuck::bytes_of(&Block::of(self.t, self.debug)));
        let main = self.gen_pipeline(gpu, format);
        let extra = also.map(|(_, f)| self.gen_pipeline(gpu, f));
        let t = self.targets.as_ref().unwrap();
        let (a, b) = (self.pair.a(), self.pair.cur);
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fg generate"),
            layout: &self.gen_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view(&t.frames[a]) },
                wgpu::BindGroupEntry { binding: 1, resource: view(&t.frames[b]) },
                wgpu::BindGroupEntry { binding: 2, resource: view(&t.z[a]) },
                wgpu::BindGroupEntry { binding: 3, resource: view(&t.z[b]) },
                wgpu::BindGroupEntry { binding: 4, resource: view(&t.back) },
                wgpu::BindGroupEntry { binding: 5, resource: view(&t.fwd) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: self.block_buf.as_entire_binding() },
            ],
        });
        let mut writes = writes;
        for (target, pipeline) in std::iter::once((&t.made, main)).chain(also.zip(extra).map(|((v, _), p)| (v, p))) {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("fg generate"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: writes.take(),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.gen_pipelines[pipeline].1);
            pass.set_bind_group(0, &bind, &[]);
            pass.draw(0..3, 0..1);
        }
        self.generated = true;
    }

    /// Copy the generated frame or B into `target` (a window's image, in `format`), the first
    /// thing of a present.
    pub fn show(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, which: Shown, target: &wgpu::TextureView, format: wgpu::TextureFormat) {
        let i = self.blit_pipeline(gpu, format);
        let Some(t) = &self.targets else { return };
        let src = match which {
            Shown::Generated if self.generated => &t.made,
            _ => &t.frames[self.pair.cur],
        };
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("fg blit"), layout: &self.blit_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: view(src) }] });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fg show"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.blit_pipelines[i].1);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// THE PRESENTS' RECORD (`--fgstat`): when the last present went out, and over the bench's
/// frames the interval between every two presents (ls_rt `Cadence`), how many were real and how
/// many generated. Kept by the loop that presents (main.rs), printed when the bench ends.
#[derive(Default)]
pub struct Presents {
    last: Option<std::time::Instant>,
    pub cadence: ls_rt::framegen::Cadence,
    pub real: u32,
    pub generated: u32,
}

impl Presents {
    /// A present went out now; `counting`: inside the bench's frames.
    pub fn presented(&mut self, generated: bool, counting: bool) {
        self.presented_at(std::time::Instant::now(), generated, counting);
    }

    /// A present reached the screen at `now` (midpoint pacing: a generated frame is shown when
    /// the GPU finishes it, which the loop learns a frame later; its present CALL is earlier).
    pub fn presented_at(&mut self, now: std::time::Instant, generated: bool, counting: bool) {
        if let (Some(l), true) = (self.last, counting) {
            self.cadence.push((now - l).as_secs_f64() * 1000.0);
            if generated {
                self.generated += 1;
            } else {
                self.real += 1;
            }
        }
        self.last = Some(now);
    }

    /// The probe's line: the presents a second, the real frames a second, the intervals'
    /// percentiles, the share within a quarter of the median, the histogram's bins (2 ms each,
    /// zeros dropped), what generating costs the GPU and the latency estimate: `render_ms` (the
    /// GPU's frame) plus the generation plus B held for the generated frame's turn.
    pub fn line(&self, render_ms: f64, gen_ms: f64, t: f32) -> String {
        let c = &self.cadence;
        let n = (self.real + self.generated).max(1) as f64;
        let rate = c.rate();
        let real_rate = rate * self.real as f64 / n;
        let period = if real_rate > 0.0 { 1000.0 / real_rate } else { 0.0 };
        let generating = self.generated > 0;
        let bins: Vec<String> = c.histogram().iter().enumerate().filter(|(_, k)| **k > 0).map(|(i, k)| format!("{}:{k}", i as f64 * ls_rt::framegen::BIN_MS)).collect();
        format!(
            "FGSTAT presented={rate:.1}/s real={real_rate:.1}/s generated={} real_frames={} interval p50={:.2} p95={:.2} p99={:.2} max={:.2} even={:.0}% hist[{}] gen_gpu={gen_ms:.3} latency={:.1} ms (render {render_ms:.1} + generation + B held {:.1})",
            self.generated,
            self.real,
            c.percentile(0.5),
            c.percentile(0.95),
            c.percentile(0.99),
            c.percentile(1.0),
            c.even(0.25) * 100.0,
            bins.join(" "),
            ls_rt::framegen::latency_ms(render_ms, period, gen_ms, t, generating),
            if generating { period * (1.0 - t as f64) } else { 0.0 },
        )
    }
}

#[cfg(test)]
mod tests {
    fn validates(name: &str, src: &str) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }

    /// The three passes' sources as the device gets them parse and validate.
    #[test]
    fn the_passes_validate() {
        validates("fg_motion.wgsl", &super::motion_source());
        validates("fg_generate.wgsl", &super::generate_source());
        validates("fg_blit.wgsl", &crate::shaders::source("fg_blit.wgsl"));
    }
}
