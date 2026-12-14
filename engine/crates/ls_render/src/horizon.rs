//! THE TERRAIN'S HORIZON TOWARD THE SUN (2026-12-10; the user: "Evening ridges must cast long
//! shadows across the valleys"). The sun's cascades end at 130 m (medium) to ~200 m: past them a
//! ridge cast nothing, and in the evening the far valleys stood in full sun behind their hills.
//! This is the classic horizon-map answer (Max, "Horizon mapping: shadows for bump-mapped
//! surfaces", The Visual Computer, 1988), applied to the world's height map: per texel of the
//! world's height map the steepest rise of the ground toward the key light's azimuth, from
//! `NEAR` m out; common.wgsl `terrain_sun` compares the light's elevation with it, with a soft
//! penumbra, past the cascades and (as a floor under them) within.
//!
//! THE MAP FOLLOWS THE SUN WITHOUT A STEP. A compute pass (horizon.wgsl) marches every texel
//! toward the light's azimuth; it runs again whenever the azimuth has turned `AZ_STEP` (the day is
//! 24 real minutes: ~0.25 degrees a second, so about every half second), into the OLDER of two
//! maps, and the globals' weight eases from the one to the other over `BLEND_S`. The elevation is
//! the shader's own, every frame, so shadows lengthen smoothly; only the azimuth's slow turn is
//! sampled, and a cross-fade hides each sample. A jump (a load, `hour`, sleep) of more than
//! `JUMP_DEG` writes the new map and shows it at once. The ground's edits (a pad's relevel) rewrite
//! their texels of the height map (`write_heights`) and march again (eased like a turn).
//!
//! THE HEIGHTS ARE THE GAME'S (plain data, `texel_m` metres a texel over the world square), the
//! march and the maps are here. With none (Material Studio, `--nohorizon`) the globals' row is off
//! and two blank texels are bound.

use crate::gpu::Gpu;

/// The march: the first step (m; nearer occluders are the cascades'), each step's growth, the
/// most steps and the farthest reach (m). 24 m x 1.07^k reaches 1.2 km in 58 steps.
pub const NEAR: f32 = 24.0;
const GROWTH: f32 = 1.07;
const STEPS: u32 = 64;
const FAR: f32 = 1500.0;
/// March again when the light's azimuth has turned this far (degrees).
pub const AZ_STEP: f32 = 0.12;
/// A turn farther than this between two looks is a jump: shown at once.
pub const JUMP_DEG: f32 = 2.0;
/// The cross-fade from the old map to the new (s, real time).
pub const BLEND_S: f32 = 0.5;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub struct Horizon {
    pub views: [wgpu::TextureView; 2],
    maps: Option<Maps>,
    /// The weight of map 1 over map 0 now, and where it is easing to (0 or 1).
    weight: f32,
    goal: f32,
    /// The azimuth the newer map was marched for (radians), none before the first march.
    azimuth: Option<f32>,
    /// The height map changed: march again at the next look.
    dirty: bool,
    pub marches: u32,
}

struct Maps {
    size: u32,
    texel_m: f32,
    heights: wgpu::Texture,
    maps: [wgpu::Texture; 2],
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
}

impl Horizon {
    /// None: two blank texels, the row off.
    pub fn blank(gpu: &Gpu) -> Horizon {
        let mk = || {
            let t = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("no horizon"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            t.create_view(&Default::default())
        };
        Horizon { views: [mk(), mk()], maps: None, weight: 0.0, goal: 0.0, azimuth: None, dirty: false, marches: 0 }
    }

    /// The world's heights: `size`^2 texels of `texel_m` metres over the world square, rows along
    /// +z from its -x, -z corner.
    pub fn new(gpu: &Gpu, heights: &[f32], size: u32, texel_m: f32) -> Horizon {
        let d = &gpu.device;
        let ext = wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 };
        let tex = |label, format, usage| d.create_texture(&wgpu::TextureDescriptor { label: Some(label), size: ext, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format, usage, view_formats: &[] });
        let h = tex("horizon heights", wgpu::TextureFormat::R32Float, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let maps = [0, 1].map(|_| tex("horizon", FORMAT, wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING));
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("horizon"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly, format: FORMAT, view_dimension: wgpu::TextureViewDimension::D2 }, count: None },
            ],
        });
        let shader = crate::shaders::module(d, "horizon.wgsl");
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("horizon"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("horizon"), layout: Some(&pl), module: &shader, entry_point: Some("cs"), compilation_options: Default::default(), cache: None });
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("horizon"), size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let views = [maps[0].create_view(&Default::default()), maps[1].create_view(&Default::default())];
        let mut hz = Horizon { views, maps: Some(Maps { size, texel_m, heights: h, maps, pipeline, layout, params }), weight: 0.0, goal: 0.0, azimuth: None, dirty: false, marches: 0 };
        hz.write_heights(gpu, heights, (0, 0, size, size));
        hz
    }

    /// Rewrites the height map's texels in `rect` (x0, z0, x1, z1, exclusive ends) from `heights`
    /// (the whole map's, `size`^2), and marches again at the next look.
    pub fn write_heights(&mut self, gpu: &Gpu, heights: &[f32], rect: (u32, u32, u32, u32)) {
        let Some(m) = &self.maps else { return };
        let (x0, z0, x1, z1) = (rect.0.min(m.size), rect.1.min(m.size), rect.2.min(m.size), rect.3.min(m.size));
        if x1 <= x0 || z1 <= z0 {
            return;
        }
        let mut bytes = Vec::with_capacity(((x1 - x0) * (z1 - z0) * 4) as usize);
        for z in z0..z1 {
            for x in x0..x1 {
                bytes.extend_from_slice(&heights[(z * m.size + x) as usize].to_le_bytes());
            }
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &m.heights, mip_level: 0, origin: wgpu::Origin3d { x: x0, y: z0, z: 0 }, aspect: wgpu::TextureAspect::All },
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some((x1 - x0) * 4), rows_per_image: Some(z1 - z0) },
            wgpu::Extent3d { width: x1 - x0, height: z1 - z0, depth_or_array_layers: 1 },
        );
        self.dirty = true;
    }

    /// The look of a frame: `key_dir` the key light toward it (the sun's, the moon's at night),
    /// `real_dt` real seconds since the last look. Marches when the azimuth has turned (or the
    /// heights changed) and eases the weight.
    pub fn update(&mut self, gpu: &Gpu, key_dir: glam::Vec3, real_dt: f32) {
        let Some(m) = &self.maps else { return };
        let plan = glam::Vec2::new(key_dir.x, key_dir.z);
        if plan.length() > 1e-4 && key_dir.y > -0.05 {
            let az = plan.y.atan2(plan.x);
            let turned = self.azimuth.map(|a| angle_between(a, az).to_degrees());
            let due = self.dirty || turned.is_none_or(|t| t >= AZ_STEP);
            if due {
                // Into the map not shown most: the older one.
                let into = if self.goal > 0.5 { 0 } else { 1 };
                let dir = plan.normalize();
                let params: [f32; 8] = [dir.x, dir.y, m.texel_m, m.size as f32, NEAR, GROWTH, STEPS as f32, FAR];
                gpu.queue.write_buffer(&m.params, 0, bytemuck::cast_slice(&params));
                let out = m.maps[into].create_view(&Default::default());
                let hv = m.heights.create_view(&Default::default());
                let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("horizon"),
                    layout: &m.layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: m.params.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hv) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&out) },
                    ],
                });
                let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("horizon") });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("horizon"), timestamp_writes: None });
                    pass.set_pipeline(&m.pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    let groups = m.size.div_ceil(8);
                    pass.dispatch_workgroups(groups, groups, 1);
                }
                gpu.queue.submit([enc.finish()]);
                self.goal = into as f32;
                // A jump (the first march, a load, an hour set, a night slept) is shown at once.
                if turned.is_none_or(|t| t > JUMP_DEG) {
                    self.weight = self.goal;
                }
                self.azimuth = Some(az);
                self.dirty = false;
                self.marches += 1;
            }
        }
        let step = real_dt / BLEND_S;
        self.weight = if self.goal > self.weight { (self.weight + step).min(self.goal) } else { (self.weight - step).max(self.goal) };
    }

    /// The globals' row (`Globals::horizon`): x the weight of map 1 over map 0, y 1 = on, z NEAR.
    pub fn row(&self) -> [f32; 4] {
        [self.weight, if self.maps.is_some() && self.azimuth.is_some() { 1.0 } else { 0.0 }, NEAR, 0.0]
    }
}

/// The unsigned angle between two azimuths (radians).
fn angle_between(a: f32, b: f32) -> f32 {
    let d = (b - a).rem_euclid(std::f32::consts::TAU);
    d.min(std::f32::consts::TAU - d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_turn_is_measured_the_short_way_round() {
        assert!((angle_between(0.1, -0.1) - 0.2).abs() < 1e-6);
        assert!((angle_between(3.1, -3.1) - (std::f32::consts::TAU - 6.2)).abs() < 1e-5);
    }
}
