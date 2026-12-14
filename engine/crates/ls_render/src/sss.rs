//! SCREEN-SPACE SUBSURFACE SCATTERING on the effects row's High (2026-12-08; the user: "We can add
//! the screen space blur on the high effects setting"; RENDERING.CLAUDE.md "SUBSURFACE").
//!
//! The SUBSURFACE kind (props.wgsl kind 6) shades per pixel at every level. On High the scene pass
//! leaves out the kind's own per-pixel diffusion (its per-channel normal softening and wrap: the
//! globals' `world.z`), and this spreads the kind's front-diffuse light under the surface instead,
//! Jimenez's separable way, in three passes right after the scene pass:
//! 1. GATHER (props.rs `draw_gather`): the kind's parts alone drawn again over the scene's depth into
//!    `gather` (RGBA16Float): rgb the fogged front-diffuse term D, the same function the scene pass
//!    ran; alpha the material's PROFILE (0 none), so the target is its own mask: no stencil (the
//!    depth is Depth32Float) and no material-id buffer.
//! 2. BLUR H: `gather` into `across` (RGBA16Float), 17 taps (sss.wgsl).
//! 3. BLUR V + COMPOSITE: `across` into the frame, blended One + One: blur(D) - D. The flame inside,
//!    the transmission, the specular and the fog's inscatter stay as the scene pass wrote them.
//!
//! IT COSTS NOTHING WITHOUT A TRANSLUCENT PIXEL: no listed SUBSURFACE instance (props.rs
//! `sss_rect`), no pass and no texture touched; otherwise both blurs are scissored to the
//! instances' screen box grown by the kernel's reach. The targets exist only once a frame needed
//! them (dropped with `release`, at Low).
//!
//! A PROFILE is a material's per-channel reach, d_c = its row's distance x its subsurface map's
//! mean hue (props.rs `Props::profiles`); [`kernel`] turns it into the 17 taps.

use crate::gpu::{Gpu, GpuTimer};

/// The taps a pass takes: the centre and eight a side.
pub const TAPS: usize = 17;
/// The profiles one frame can blur (props.rs numbers them from 1).
pub const PROFILES: usize = 8;
/// How far the kernel reaches, in the red's (the furthest) distances.
pub const REACH: f32 = 3.0;
/// The reach's cap in pixels at 1440 lines (scaled with the frame's height): a candle at the eye
/// costs what one at arm's length does, its taps spread wider.
pub const CAP_PX: f32 = 64.0;
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The uniform: one row of numbers and the taps.
const PARAMS_BYTES: u64 = 16 + (PROFILES * TAPS * 16) as u64;

/// Burley's normalized diffusion along a line, one channel of reach `d` at `x` metres from the
/// centre: e^(-|x|/d) + e^(-|x|/3d) / 3 (the 2D profile's two lobes, without its 1/r, which the
/// separable approximation spreads over the two passes).
fn burley(x: f32, d: f32) -> f32 {
    let d = d.max(1e-5);
    (-x.abs() / d).exp() + (-x.abs() / (3.0 * d)).exp() / 3.0
}

/// A profile's 17 taps: [weight r, g, b, offset m], the offsets -R..R denser near the centre
/// (x = R sign(k) (k/8)^2, R = REACH x the furthest reach), each weight the profile at its offset
/// times the span the tap stands for, normalised per channel (the blur keeps the light's total).
/// The last tap's offset is R (sss.wgsl reads the reach there).
pub fn kernel(d: [f32; 3]) -> [[f32; 4]; TAPS] {
    let reach = REACH * d[0].max(d[1]).max(d[2]).max(1e-5);
    let half = (TAPS / 2) as i32;
    let x: Vec<f32> = (-half..=half).map(|k| reach * (k as f32).signum() * (k.abs() as f32 / half as f32).powi(2)).collect();
    let mut out = [[0.0f32; 4]; TAPS];
    for i in 0..TAPS {
        let lo = if i == 0 { x[0] } else { 0.5 * (x[i - 1] + x[i]) };
        let hi = if i == TAPS - 1 { x[TAPS - 1] } else { 0.5 * (x[i] + x[i + 1]) };
        let span = (hi - lo).max(1e-7);
        for c in 0..3 {
            out[i][c] = burley(x[i], d[c]) * span;
        }
        out[i][3] = x[i];
    }
    for c in 0..3 {
        let sum: f32 = out.iter().map(|t| t[c]).sum();
        for t in out.iter_mut() {
            t[c] /= sum;
        }
    }
    out
}

struct Sized {
    size: (u32, u32),
    gather: wgpu::TextureView,
    across: wgpu::TextureView,
    bind_h: wgpu::BindGroup,
    bind_v: wgpu::BindGroup,
    /// The depth the binds read (a new depth target makes them again).
    depth_generation: u64,
}

pub struct Sss {
    layout: wgpu::BindGroupLayout,
    h: wgpu::RenderPipeline,
    v: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    sized: Option<Sized>,
    /// The profiles last written to `params` (written again only when they change).
    written: Vec<[f32; 3]>,
}

/// What one frame's blur is handed.
pub struct Frame<'a> {
    pub size: (u32, u32),
    pub hdr: &'a wgpu::TextureView,
    /// The projection's y scale and the near plane.
    pub proj_y: f32,
    pub near: f32,
    /// The pixels the blurs touch: (x, y, w, h).
    pub rect: (u32, u32, u32, u32),
    pub profiles: &'a [[f32; 3]],
}

impl Sss {
    pub fn new(gpu: &Gpu) -> Sss {
        let d = &gpu.device;
        let fr = wgpu::ShaderStages::FRAGMENT;
        let tex = |binding, sample_type| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sss"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                tex(1, wgpu::TextureSampleType::Float { filterable: false }),
                tex(2, wgpu::TextureSampleType::Float { filterable: false }),
                tex(3, wgpu::TextureSampleType::Depth),
            ],
        });
        let shader = crate::shaders::module(d, "sss.wgsl");
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sss"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = |label, entry, target: wgpu::ColorTargetState| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(target)] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let h = pipeline("sss blur h", "fs_h", FORMAT.into());
        // Added into the frame: rgb One + One (the difference may be negative: a float target),
        // the alpha kept.
        let add = wgpu::BlendState {
            color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
            alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
        };
        let v = pipeline("sss blur v", "fs_v", wgpu::ColorTargetState { format: crate::renderer::HDR, blend: Some(add), write_mask: wgpu::ColorWrites::ALL });
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("sss"), size: PARAMS_BYTES, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Sss { layout, h, v, params, sized: None, written: Vec::new() }
    }

    /// The gather target for this frame (made, or made again at a new size or depth), to draw
    /// the SUBSURFACE parts into (props.rs `draw_gather`).
    pub fn gather_target(&mut self, gpu: &Gpu, size: (u32, u32), depth: &wgpu::TextureView, generation: u64) -> &wgpu::TextureView {
        if self.sized.as_ref().is_none_or(|s| s.size != size || s.depth_generation != generation) {
            let d = &gpu.device;
            let make = |label| {
                d.create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: FORMAT,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
            };
            let gather = make("sss gather");
            let across = make("sss across");
            let bind = |label, src: &wgpu::TextureView| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&gather) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(depth) },
                    ],
                })
            };
            let bind_h = bind("sss h", &gather);
            let bind_v = bind("sss v", &across);
            self.sized = Some(Sized { size, gather, across, bind_h, bind_v, depth_generation: generation });
        }
        &self.sized.as_ref().unwrap().gather
    }

    /// Effects at Low: the targets go (59 MB at 1440p).
    pub fn release(&mut self) {
        self.sized = None;
    }

    /// The two blurs, the second into the frame. After `gather_target` and the gather draw.
    pub fn blur(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, f: &Frame) {
        let Some(s) = &self.sized else { return };
        // The view's row every frame; the taps only when the profiles change (no allocation a
        // frame). ONE write of each a frame: a queue write lands before the whole submission, so
        // a second write for the V pass (the direction, first tried here) overwrote the H pass's
        // too; the direction is the entry point's (sss.wgsl `fs_h`, `fs_v`).
        let row = [f.proj_y, CAP_PX * f.size.1 as f32 / 1440.0, f.near, 0.0];
        gpu.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&row));
        if self.written != f.profiles {
            let mut taps = vec![[0f32; 4]; PROFILES * TAPS];
            for (i, d) in f.profiles.iter().take(PROFILES).enumerate() {
                taps[i * TAPS..(i + 1) * TAPS].copy_from_slice(&kernel(*d));
            }
            gpu.queue.write_buffer(&self.params, 16, bytemuck::cast_slice(&taps));
            self.written = f.profiles.to_vec();
        }
        let (x, y, w, h) = f.rect;
        for (label, pipeline, bind, target) in [("sss blur h", &self.h, &s.bind_h, &s.across), ("sss blur v", &self.v, &s.bind_v, f.hdr)] {
            let slot = timer.alloc(label);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: target, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(slot),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.set_scissor_rect(x, y, w, h);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEESWAX: [f32; 3] = [0.008, 0.008 * 0.62, 0.008 * 0.22];

    #[test]
    fn each_channel_keeps_its_light() {
        let k = kernel(BEESWAX);
        for c in 0..3 {
            let sum: f32 = k.iter().map(|t| t[c]).sum();
            assert!((sum - 1.0).abs() < 1e-5, "channel {c} sums to {sum}");
        }
    }

    #[test]
    fn the_taps_are_symmetric_and_end_at_the_reach() {
        let k = kernel(BEESWAX);
        assert_eq!(k[TAPS / 2][3], 0.0);
        assert!((k[TAPS - 1][3] - REACH * 0.008).abs() < 1e-7);
        for i in 0..TAPS {
            assert!((k[i][3] + k[TAPS - 1 - i][3]).abs() < 1e-7);
            for c in 0..3 {
                assert!((k[i][c] - k[TAPS - 1 - i][c]).abs() < 1e-6);
            }
        }
    }

    /// Red reaches furthest: its centre tap holds the least of its light, blue's the most.
    #[test]
    fn red_spreads_furthest() {
        let k = kernel(BEESWAX);
        let c = TAPS / 2;
        assert!(k[c][0] < k[c][1] && k[c][1] < k[c][2], "centre weights {:?}", k[c]);
    }
}
