//! CLOUD SHADOWS: the engine's own, an option Godot never had (phase 67; the user: "an optional
//! effect that can be toggled in the settings: Cloud shadows. On more potent hardware, this
//! shouldn't be a problem").
//!
//! A map of how much sun gets through the cloud deck, marched from the SAME density field the
//! sky draws (deck.wgsl `cloud_density_at` over the same weather map, storm and drift), so the
//! shadows are the clouds overhead and move and close with them. Every lit surface multiplies
//! its sun by it (common.wgsl `cloud_sun`, inside `sun_shadow`), and so do the lake and the
//! bounce light's sun.
//!
//! The map is indexed by where a receiver's sun ray crosses the plane y = 0 (`q = p.xz -
//! p.y * sun.xz / sun.y`), so one texel is right for a receiver at any height. It is
//! WORLD-anchored and TOROIDAL (repeat-addressed, `SPAN` metres across): a texel stands for the
//! cell nearest the eye's own `q`, and the eye walking only ever changes which cell a far-edge
//! texel stands for. So the map is updated a band of rows a frame, round and round, and never
//! has to move. World-anchored, because a map that moved with the eye (as the sky does, and as
//! Godot's dapple does) would carry the shadow you stand in along with you; with the map on,
//! the deck is anchored to the world as well (sky.wgsl `origin`), so the cloud over the sun is
//! the one whose shadow you are in.
//!
//! The rest of the old mechanism steps aside while the map is on (daylight.rs): the sun's
//! global dimming behind the deck keeps only its rain half (the map does the cloud half, place
//! by place, at that strength but only under the deck's thick cores: phases 67 B and C), and
//! Godot's weak dapple is off.

use crate::gpu::{Gpu, GpuTimer};
use crate::shaders;
use glam::{Vec2, Vec3};

/// The option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Off,
    /// Fewer steps through the deck, refreshed over twice as many frames.
    Low,
    High,
}

impl Level {
    pub const ALL: [Level; 3] = [Level::Off, Level::Low, Level::High];

    pub fn name(self) -> &'static str {
        match self {
            Level::Off => "off",
            Level::Low => "low",
            Level::High => "high",
        }
    }

    pub fn from_name(s: &str) -> Option<Level> {
        Level::ALL.into_iter().find(|l| l.name() == s)
    }

    /// (steps through the deck, frames a full refresh takes)
    fn params(self) -> (u32, u32) {
        match self {
            Level::Off => (0, 1),
            Level::Low => (6, 8),
            Level::High => (12, 4),
        }
    }
}

/// Texels a side, and the metres they cover: 4 m a texel, 2 km across, round the eye.
pub const N: u32 = 512;
pub const SPAN: f32 = 2048.0;
/// What the map holds: exp(-depth / 10), the sun's optical depth through the deck (deck.wgsl).
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// A jump of the eye's `q` past this (a teleport, a new world) refreshes the whole map at once.
const JUMP: f32 = SPAN * 0.25;
/// The sun's elevation under which the map is not drawn (sine): the shadows have faded out
/// (daylight.rs `cloud_map`), and the plane projection runs away.
const LOW_SUN: f32 = 0.05;

/// Where a receiver's sun ray crosses y = 0, per metre of its height: the shader's `q`.
pub fn slant(sun_dir: Vec3) -> Vec2 {
    Vec2::new(sun_dir.x, sun_dir.z) / sun_dir.y.max(LOW_SUN)
}

/// The map's four numbers for the globals: 1/SPAN, the strength (0: off, nothing is read), and
/// the slant. `strength` is daylight.rs's (it fades with a low sun and at night).
pub fn uniforms(level: Level, strength: f32, sun_dir: Vec3) -> [f32; 4] {
    let s = slant(sun_dir);
    let on = level != Level::Off && sun_dir.y > LOW_SUN;
    [1.0 / SPAN, if on { strength } else { 0.0 }, s.x, s.y]
}

/// The eye's own cell: the map is centred on it.
pub fn centre(eye: Vec3, sun_dir: Vec3) -> Vec2 {
    Vec2::new(eye.x, eye.z) - slant(sun_dir) * eye.y
}

/// Which rows a frame refreshes: the `frame`th band of `bands`, or all of them.
pub fn band(frame: u64, bands: u32, all: bool) -> (u32, u32) {
    if all || bands <= 1 {
        return (0, N);
    }
    let h = N.div_ceil(bands);
    let b = (frame % bands as u64) as u32;
    (b * h, ((b + 1) * h).min(N))
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    /// x: a texel's size (m), y: N, z: steps through the deck, w: 0
    a: [f32; 4],
    /// xy: the eye's cell `q`; zw: the slant
    b: [f32; 4],
    /// xyz: toward the sun
    c: [f32; 4],
}

pub struct CloudShadows {
    pub level: Level,
    pipeline: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// What the materials sample (repeat-addressed): white until the first refresh.
    pub view: wgpu::TextureView,
    /// The `q` of the last full refresh (None: none yet, or the level changed).
    full_at: Option<Vec2>,
}

impl CloudShadows {
    /// The next update draws the whole map again, as the first one does.
    pub fn redraw(&mut self) {
        self.full_at = None;
    }

    /// `deck_layout`: the sky's deck bind group's (the march reads the deck's uniforms, noise
    /// and weather map).
    pub fn new(gpu: &Gpu, deck_layout: &wgpu::BindGroupLayout) -> CloudShadows {
        let d = &gpu.device;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cloud shadows"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }],
        });
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("cloud shadows"), size: std::mem::size_of::<Params>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("cloud shadows"), layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }] });
        let shader = shaders::module(d, "deck.wgsl");
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("cloud shadows"), bind_group_layouts: &[Some(deck_layout), Some(&layout)], immediate_size: 0 });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cloud shadows"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs_shadow"), compilation_options: Default::default(), targets: &[Some(FORMAT.into())] }),
            multiview_mask: None,
            cache: None,
        });
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("cloud shadows"),
            size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let white = vec![255u8; (N * N) as usize];
        gpu.queue.write_texture(tex.as_image_copy(), &white, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(N), rows_per_image: None }, tex.size());
        CloudShadows { level: Level::Off, pipeline, params, bind, view: tex.create_view(&Default::default()), full_at: None }
    }

    pub fn set_level(&mut self, level: Level) {
        if level != self.level {
            self.level = level;
            self.full_at = None;
        }
    }

    /// This frame's band of the map, marched through the deck (after the sky's `prepare`: it
    /// reads the deck's uniforms). Nothing while off or with the sun too low to cast.
    pub fn update(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer, deck: &wgpu::BindGroup, frame: u64, eye: Vec3, sun_dir: Vec3) {
        if self.level == Level::Off || sun_dir.y <= LOW_SUN {
            return;
        }
        let (steps, bands) = self.level.params();
        let q = centre(eye, sun_dir);
        let all = self.full_at.is_none_or(|at| at.distance(q) > JUMP);
        if all {
            self.full_at = Some(q);
        }
        let (r0, r1) = band(frame, bands, all);
        let s = slant(sun_dir);
        let p = Params { a: [SPAN / N as f32, N as f32, steps as f32, 0.0], b: [q.x, q.y, s.x, s.y], c: [sun_dir.x, sun_dir.y, sun_dir.z, 0.0] };
        gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let slot = timer.alloc("cloud shadows");
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cloud shadows"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &self.view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes(slot),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, deck, &[]);
        pass.set_bind_group(1, &self.bind, &[]);
        pass.set_scissor_rect(0, r0, N, r1 - r0);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bands_cover_the_map_once_a_cycle() {
        for bands in [1u32, 4, 8] {
            let mut rows = vec![0u32; N as usize];
            for f in 0..bands as u64 {
                let (a, b) = band(f, bands, false);
                for r in a..b {
                    rows[r as usize] += 1;
                }
            }
            assert!(rows.iter().all(|&n| n == 1), "{bands} bands");
        }
        assert_eq!(band(3, 4, true), (0, N));
    }

    #[test]
    fn a_receiver_and_its_ray_share_a_cell() {
        // A point 30 m up and the point its sun ray crosses y = 0 at read the same texel.
        let sun = Vec3::new(0.4, 0.6, -0.3).normalize();
        let p = Vec3::new(120.0, 30.0, -40.0);
        let ground = p - sun * (p.y / sun.y);
        assert!(centre(p, sun).distance(Vec2::new(ground.x, ground.z)) < 1e-3);
    }

    #[test]
    fn off_and_night_read_nothing() {
        let up = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(uniforms(Level::Off, 0.85, up)[1], 0.0);
        assert_eq!(uniforms(Level::High, 0.85, Vec3::new(1.0, -0.1, 0.0).normalize())[1], 0.0);
        assert_eq!(uniforms(Level::High, 0.85, up)[1], 0.85);
    }
}
