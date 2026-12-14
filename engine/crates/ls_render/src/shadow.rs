//! The sun's shadow: cascaded shadow maps.
//!
//! One, two or four cascades, as the shadows option says (pausemenu.gd `_apply_shadow_quality`:
//! low one split to 80 m, medium two to 130 m, high four to 130 m; settings.rs has the numbers).
//! Medium is the default and what the engine drew from phase 4. Each cascade is an orthographic view from the sun
//! fitted to a slice of the camera's frustum, snapped to its own texel grid so a moving camera
//! does not make the shadow edges swim. Each gets its own cull (terrain on the CPU, plants in
//! the compute pass) and one depth-only pass.

use crate::camera::Camera;
use crate::gpu::Gpu;
use glam::{Mat4, Vec3, Vec4};

/// The most cascades a tier asks for (high's four): the globals and the cull have room for
/// this many; a tier uses the first `count`.
pub const CASCADES: usize = 4;
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// How far behind a cascade's box the sun's "eye" stands: anything that tall still casts in.
const BACK: f32 = 250.0;
/// The wind every plant shader reads: the weather's scale (weather.gd WIND_CALM here; the
/// frame puts the weather's own `wind_scale` in x) and the strength daylight_frame.gd gave it at noon.
pub const WIND: [f32; 4] = [0.25, 0.15, 0.0, 0.0];

pub struct Cascade {
    pub view_proj: Mat4,
    /// Four side planes of the box (inward normals) and a fifth that always passes.
    pub planes: [Vec4; 5],
}

pub struct Shadows {
    pub res: u32,
    pub max_distance: f32,
    /// How many cascades the tier has, and where each ends (metres from the eye).
    pub count: usize,
    pub far: [f32; CASCADES],
    pub views: Vec<wgpu::TextureView>,
    pub array_view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    /// Group 0 of every shadow pipeline: the cascade's view-projection.
    pub layout: wgpu::BindGroupLayout,
    pub binds: Vec<wgpu::BindGroup>,
    bufs: Vec<wgpu::Buffer>,
    pub cascades: Vec<Cascade>,
    pub enabled: bool,
}

impl Shadows {
    /// Where each of `count` cascades ends, for a last one at `distance`: two keep the split
    /// at 26 m of 130 the engine has always had; four take Godot's own split ratios
    /// (DirectionalLight3D `directional_shadow_split_1..3`: 0.1, 0.2, 0.5).
    pub fn splits(count: usize, distance: f32) -> [f32; CASCADES] {
        let r: &[f32] = match count {
            1 => &[1.0],
            2 => &[0.2, 1.0],
            _ => &[0.1, 0.2, 0.5, 1.0],
        };
        std::array::from_fn(|i| r.get(i).map_or(distance, |k| k * distance))
    }

    /// The cascades' depth texture for a tier: a layer each, the views a pass draws into, and
    /// the array every lit shader reads.
    fn maps(gpu: &Gpu, res: u32, count: usize) -> (Vec<wgpu::TextureView>, wgpu::TextureView) {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow cascades"),
            // A layer a cascade, and at least two (a one-layer texture cannot be viewed as an array
            // on every backend).
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: count.max(2) as u32 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let views = (0..count as u32)
            .map(|i| tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: i, array_layer_count: Some(1), ..Default::default() }))
            .collect();
        let array_view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        ls_prof::gauge("shadow MiB", (res as f64 * res as f64 * 4.0 * count.max(2) as f64) / 1048576.0);
        (views, array_view)
    }

    /// Make the cascades again for another tier (the shadows option). The pipelines' layouts
    /// and the cascades' view buffers stay; the renderer makes its globals again, which name
    /// the new texture.
    pub fn retier(&mut self, gpu: &Gpu, tier: crate::quality::ShadowTier) {
        let count = tier.cascades.clamp(1, CASCADES);
        (self.views, self.array_view) = Self::maps(gpu, tier.res, count);
        (self.res, self.count, self.max_distance, self.far) = (tier.res, count, tier.distance, Self::splits(count, tier.distance));
        self.cascades.clear();
    }

    pub fn new(gpu: &Gpu, tier: crate::quality::ShadowTier) -> Shadows {
        let (res, count) = (tier.res, tier.cascades.clamp(1, CASCADES));
        let d = &gpu.device;
        let (views, array_view) = Self::maps(gpu, res, count);
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow compare"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow view"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let bufs: Vec<wgpu::Buffer> = (0..CASCADES)
            .map(|_| d.create_buffer(&wgpu::BufferDescriptor { label: Some("shadow view"), size: 96, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }))
            .collect();
        let binds = bufs
            .iter()
            .map(|b| d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("shadow view"), layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: b.as_entire_binding() }] }))
            .collect();
        Shadows { res, max_distance: tier.distance, count, far: Self::splits(count, tier.distance), views, array_view, sampler, layout, binds, bufs, cascades: Vec::new(), enabled: true }
    }

    /// The tier this was made for: a different one needs a new `Shadows` (its texture is sized
    /// by it).
    pub fn is(&self, tier: crate::quality::ShadowTier) -> bool {
        self.res == tier.res && self.count == tier.cascades.clamp(1, CASCADES) && self.max_distance == tier.distance
    }

    /// The pass name of cascade `c` (a profiler row each).
    pub fn pass_name(&self, c: usize) -> &'static str {
        match self.count {
            1 => "shadow",
            2 => ["shadow near", "shadow far"][c],
            _ => ["shadow 1", "shadow 2", "shadow 3", "shadow 4"][c],
        }
    }

    /// Fit the cascades to this frame's camera and sun.
    pub fn update(&mut self, gpu: &Gpu, camera: &Camera, aspect: f32, sun_dir: Vec3, time: f32, wind: [f32; 4]) {
        ls_prof::scope!("shadow fit");
        self.cascades.clear();
        let (fwd, right) = (camera.forward(), camera.right());
        let up = right.cross(fwd);
        let th = (camera.fov * 0.5).tan();
        let tw = th * aspect;
        let light_up = if sun_dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let mut near = 0.0f32;
        for (i, far) in self.far[..self.count].iter().copied().enumerate() {
            // The slice's bounding sphere: rotation of the camera does not change its size, so
            // the texel grid it is snapped to stays the same.
            let mut corners = [Vec3::ZERO; 8];
            for (k, d) in [near.max(camera.near), far].into_iter().enumerate() {
                for (j, (sx, sy)) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].into_iter().enumerate() {
                    corners[k * 4 + j] = camera.pos + fwd * d + right * (sx * tw * d) + up * (sy * th * d);
                }
            }
            let center = corners.iter().copied().sum::<Vec3>() / 8.0;
            let radius = corners.iter().map(|c| c.distance(center)).fold(0.0f32, f32::max).ceil();
            // Light space is laid out about a point NEAR THE SLICE, not about the world's origin.
            // The sun moves every frame (a day is twenty-four minutes: 0.0045 degrees a frame),
            // and a rotation about the origin slides everything 200 m from it by 1.6 cm a
            // frame, 0.4 of a texel: every leaf edge in the canopy's shadow re-rasterised each
            // frame and the dapple on the ground flickered ("shadows under the workbench were
            // flickering", from the first time the engine was played; measured: one frame of
            // sun changed 2.7 % of pixels by more than 12/255). About an anchor at most a few
            // metres from the slice's centre the same rotation slides it by its own radius
            // times the angle. The anchor is the centre on an 8 m grid, so it moves rarely,
            // and when it does the texel snap below absorbs it.
            let anchor = (center / 8.0).round() * 8.0;
            let view = Mat4::look_to_rh(anchor, -sun_dir, light_up);
            let texel = radius * 2.0 / self.res as f32;
            let mut c = view.transform_point3(center);
            c.x = (c.x / texel).round() * texel;
            c.y = (c.y / texel).round() * texel;
            // Light space looks down -z: the box spans z in [c.z - radius, c.z + BACK].
            let proj = Mat4::orthographic_rh(c.x - radius, c.x + radius, c.y - radius, c.y + radius, -(c.z + BACK), -(c.z - radius));
            let view_proj = proj * view;
            let r = |k: usize| view_proj.row(k);
            let norm = |p: Vec4| p / p.truncate().length();
            self.cascades.push(Cascade {
                view_proj,
                planes: [norm(r(3) + r(0)), norm(r(3) - r(0)), norm(r(3) + r(1)), norm(r(3) - r(1)), Vec4::new(0.0, 0.0, 0.0, 1.0)],
            });
            let mut u = [0f32; 24];
            u[..16].copy_from_slice(&view_proj.to_cols_array());
            u[16..20].copy_from_slice(&[camera.pos.x, camera.pos.y, camera.pos.z, time]);
            u[20..24].copy_from_slice(&wind);
            gpu.queue.write_buffer(&self.bufs[i], 0, bytemuck::cast_slice(&u));
            near = far;
        }
    }
}
