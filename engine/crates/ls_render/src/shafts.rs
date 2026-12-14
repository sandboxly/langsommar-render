//! The sun shafts and the lens flare's CPU half: daylight_frame.gd's `shafts_mat` block, which
//! decides where the sun stands on the screen and how strongly the pass draws there. The pass
//! itself is post.wgsl's `sun_shafts` (game/shaders/shafts.gdshader, a canvas layer under the
//! grade in Godot: it reads the display-encoded frame and adds onto it before the grade runs).
//!
//! `Mask` is the pass's one structural departure from Godot, for cost: the bright pass
//! (shafts.gdshader `bright_at`) and the 48-tap march over it run at HALF resolution, two
//! small passes, and the grade reads the marched shafts filtered; the flare stays analytic at
//! full resolution. Godot marches every full-resolution pixel and encodes the frame at every
//! tap: looking into the sun at 1440p on the M2 Max that cost 3.0 ms (docs/rust-engine.md,
//! phase 66 B, has the after).

use crate::gpu::{Gpu, GpuTimer};
use glam::{Mat4, Vec3};

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The pass's four numbers for the globals: the sun's screen UV (x right, y down), how strongly
/// the pass draws (`on_screen` x the dry share: 0 skips it), and the dry share itself, which
/// scales `rays` and `flare` (both go as the eye goes under; Godot's `on_screen * dry`,
/// `rays * dry`, `flare * dry`).
///
/// `view_proj`: the frame's projection WITHOUT the antialiasing jitter (Godot's
/// `unproject_position`); `eye`; `sun_dir` toward the sun; `submerged`: 0 in air .. 1 with the
/// eye 0.35 m under (daylight_frame.gd `submerged_ease`).
pub fn uniforms(view_proj: Mat4, eye: Vec3, sun_dir: Vec3, submerged: f32) -> [f32; 4] {
    let elevation = sun_dir.y.clamp(-1.0, 1.0).asin();
    let sun_vis = smoothstep(-1.0, 2.5, elevation.to_degrees());
    let dry = 1.0 - submerged;
    let clip = view_proj * (eye + sun_dir * 100.0).extend(1.0);
    // Behind the camera: settled by geometry (`basis.z . sun_dir > 0`), which is w <= 0 here.
    if clip.w <= 0.0 || sun_vis <= 0.005 {
        return [0.5, 0.5, 0.0, dry];
    }
    let uv = (clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
    // The edge fade: streaks stay legitimate a little outside the frame.
    let outside = ((uv.0 - 0.5).abs().max((uv.1 - 0.5).abs()) - 0.5).max(0.0);
    let edge = 1.0 - (outside / 0.35).min(1.0);
    // The low-sun window: shafts are a low-sun phenomenon; at this world's 47-degree noon they
    // thin to 0.35. Under water the pass trades that for 1.15, then fades with `dry`.
    let low = 1.0 - smoothstep(0.5, 0.9, elevation.sin());
    let s = submerged;
    let on = edge * ((0.35 + 0.65 * low) * (1.0 - s) + 1.15 * s) * sun_vis;
    [uv.0, uv.1, on * dry, dry]
}

/// The bright pass at half resolution: display-encoded, so 8 bits a channel, as Godot's canvas.
pub const MASK: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// The marched shafts: a smooth ramp the grade adds, so finer than 8 bits.
pub const RAYS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// One half-resolution target and the bind group that reads it as the shafts' third group.
struct Target {
    view: wgpu::TextureView,
    bind: wgpu::BindGroup,
}

/// The shafts at half resolution: the bright pass (post.wgsl `fs_mask`), the march over it
/// (`fs_rays`), and the bind group the post pass reads the march through. The post pass's
/// pipeline takes `layout()` as its third group; `bind()` is always valid (1x1 before the
/// first `resize`).
pub struct Mask {
    bright_pipeline: wgpu::RenderPipeline,
    rays_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    bright: Target,
    rays: Target,
    size: (u32, u32),
}

impl Mask {
    /// `globals` and `source` are the post pass's groups 0 and 1 (the frame it grades);
    /// `shader` is post.wgsl.
    pub fn new(gpu: &Gpu, globals: &wgpu::BindGroupLayout, source: &wgpu::BindGroupLayout, shader: &wgpu::ShaderModule) -> Mask {
        let d = &gpu.device;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shaft mask"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            }],
        });
        let pipeline = |label, groups: &[Option<&wgpu::BindGroupLayout>], entry, format: wgpu::TextureFormat| {
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: groups, immediate_size: 0 });
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: shader, entry_point: Some(entry), compilation_options: Default::default(), targets: &[Some(format.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let bright_pipeline = pipeline("shaft mask", &[Some(globals), Some(source)], "fs_mask", MASK);
        let rays_pipeline = pipeline("shaft rays", &[Some(globals), Some(source), Some(&layout)], "fs_rays", RAYS_FORMAT);
        let bright = Self::target(gpu, &layout, (1, 1), MASK);
        let rays = Self::target(gpu, &layout, (1, 1), RAYS_FORMAT);
        Mask { bright_pipeline, rays_pipeline, layout, bright, rays, size: (1, 1) }
    }

    fn target(gpu: &Gpu, layout: &wgpu::BindGroupLayout, size: (u32, u32), format: wgpu::TextureFormat) -> Target {
        let view = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("shafts"),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shafts"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
        });
        Target { view, bind }
    }

    /// For a finished frame of `out_size`: the mask is half of it, rounded up.
    pub fn resize(&mut self, gpu: &Gpu, out_size: (u32, u32)) {
        let size = (out_size.0.div_ceil(2).max(1), out_size.1.div_ceil(2).max(1));
        if size != self.size {
            self.bright = Self::target(gpu, &self.layout, size, MASK);
            self.rays = Self::target(gpu, &self.layout, size, RAYS_FORMAT);
            self.size = size;
        }
    }

    pub fn layout(&self) -> &wgpu::BindGroupLayout {
        &self.layout
    }

    /// The marched shafts, for the post pass's third group.
    pub fn bind(&self) -> &wgpu::BindGroup {
        &self.rays.bind
    }

    /// The bright pass over `source` (the frame the post pass grades), then the march over it.
    /// Run them only when the pass draws: with the strength at 0 post.wgsl returns before it
    /// reads the shafts.
    pub fn run(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, globals: &wgpu::BindGroup, source: &wgpu::BindGroup) {
        let passes = [("shaft mask", &self.bright_pipeline, &self.bright.view, None), ("shaft rays", &self.rays_pipeline, &self.rays.view, Some(&self.bright.bind))];
        for (label, pipeline, view, reads) in passes {
            let slot = timer.alloc(label);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: timer.render_writes(slot),
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, globals, &[]);
            pass.set_bind_group(1, source, &[]);
            if let Some(b) = reads {
                pass.set_bind_group(2, b, &[]);
            }
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(eye: Vec3, at: Vec3) -> Mat4 {
        Mat4::perspective_rh(1.2, 16.0 / 9.0, 0.1, 1000.0) * Mat4::look_at_rh(eye, at, Vec3::Y)
    }

    #[test]
    fn sun_dead_ahead_is_the_centre() {
        let sun = Vec3::new(0.0, 0.3, -1.0).normalize();
        let u = uniforms(view(Vec3::ZERO, sun), Vec3::ZERO, sun, 0.0);
        assert!((u[0] - 0.5).abs() < 1e-4 && (u[1] - 0.5).abs() < 1e-4);
        // 17 degrees up: the low-sun window nearly full.
        assert!(u[2] > 0.9, "{u:?}");
    }

    #[test]
    fn behind_and_below_draw_nothing() {
        let sun = Vec3::new(0.0, 0.3, -1.0).normalize();
        assert_eq!(uniforms(view(Vec3::ZERO, -sun), Vec3::ZERO, sun, 0.0)[2], 0.0);
        let set = Vec3::new(0.0, -0.1, -1.0).normalize();
        assert_eq!(uniforms(view(Vec3::ZERO, set), Vec3::ZERO, set, 0.0)[2], 0.0);
    }

    #[test]
    fn noon_thins_and_water_closes() {
        let high = Vec3::new(0.0, 0.95, -0.3).normalize();
        let u = uniforms(view(Vec3::ZERO, high), Vec3::ZERO, high, 0.0);
        assert!((u[2] - 0.35).abs() < 1e-3, "{u:?}");
        assert_eq!(uniforms(view(Vec3::ZERO, high), Vec3::ZERO, high, 1.0)[2], 0.0);
    }
}
