//! The sky: sky.gdshader, ported (docs/rust-engine.md, phase 28).
//!
//! Two passes, as Godot's sky shader has them. The DECK (deck.wgsl) is its `use_half_res_pass`:
//! the volumetric cloud deck marched at half the frame's resolution into a target of its own,
//! premultiplied, before the scene. The SKY (sky.wgsl) is its full-resolution pass, drawn last
//! in the scene pass where nothing else was: the gradient, the sun's lobes and disc behind
//! `sun_occlusion`, the Milky Way and the faint stars, and the deck over all of it; then the
//! catalogue's stars (stars.rs), the deck over them too.
//!
//! The data is the Godot game's: `game/data/clouds.bin` (the two noise cubes and the weather
//! map, mip-free as gfx_settings.gd loads them), `game/data/tex/milkyway.png` (the Milky Way in
//! galactic coordinates, tools/make-milkyway.ts, read raw) and `game/data/stars.bin` (the
//! catalogue's stars, stars.rs). The uniforms are daylight_frame.gd's (daylight.rs `SkyFrame`).

use crate::daylight::Daylight;
use crate::gpu::{Gpu, GpuTimer};
use crate::shaders;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;

/// The cloud setting (pausemenu.gd `CLOUD_PRESETS`: the march's step count scale). There is no
/// off: the weather reads the same deck the sky draws ("clouds off is not a setting").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quality {
    Low,
    Medium,
    High,
}

impl Quality {
    pub const ALL: [Quality; 3] = [Quality::Low, Quality::Medium, Quality::High];

    pub fn name(self) -> &'static str {
        match self {
            Quality::Low => "low",
            Quality::Medium => "medium",
            Quality::High => "high",
        }
    }

    pub fn from_name(s: &str) -> Option<Quality> {
        Quality::ALL.into_iter().find(|q| q.name() == s)
    }

    /// sky.gdshader's `deck_quality`: 96, 48 or 24 steps through the shell.
    pub fn scale(self) -> f32 {
        match self {
            Quality::Low => 0.25,
            Quality::Medium => 0.5,
            Quality::High => 1.0,
        }
    }
}

/// sky_params.wgsl's `SkyParams`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Params {
    inv_view_proj: [f32; 16],
    q: [f32; 4],
    r: [f32; 4],
    wind_pos: [f32; 4],
    drift: [f32; 4],
    storm: [f32; 4],
    bolt: [f32; 4],
    sun_dir: [f32; 4],
    sun_light: [f32; 4],
    sky_light: [f32; 4],
    ground_light: [f32; 4],
    horizon_haze: [f32; 4],
    zenith_c: [f32; 4],
    horizon_c: [f32; 4],
    sun_color: [f32; 4],
    night: [f32; 4],
    star_rot: [[f32; 4]; 3],
    size: [f32; 4],
    origin: [f32; 4],
    /// The moon (moon.rs `MoonFrame::params`).
    moon: [[f32; 4]; 5],
}

pub const DECK_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub struct Sky {
    pub quality: Quality,
    /// `--clouds=<0.125..1>`: a raw step scale in place of the setting's (gfx_settings.gd takes
    /// one too, "so the step sweep that established the cost curve can be re-run").
    pub raw_scale: Option<f32>,
    /// sky.gdshader `jitter_amp` (`--jitter=`; ships at 0).
    pub jitter: f32,
    params: wgpu::Buffer,
    worl: wgpu::TextureView,
    perl: wgpu::TextureView,
    pub weather_view: wgpu::TextureView,
    pub repeat: wgpu::Sampler,
    pub clamp: wgpu::Sampler,
    deck_layout: wgpu::BindGroupLayout,
    deck_pipeline: wgpu::RenderPipeline,
    sky_bind: wgpu::BindGroup,
    sky_pipeline: wgpu::RenderPipeline,
    /// The deck's target and the pass's bind group (made with the frame's targets: they read
    /// its depth).
    deck: Option<(wgpu::TextureView, wgpu::BindGroup, (u32, u32))>,
    /// A 1x1 transparent deck, for the globals before the first frame's targets exist.
    pub blank: wgpu::TextureView,
    /// The catalogue's stars, drawn after the sky (stars.rs).
    stars: crate::stars::Stars,
    /// The moon's face (moon.rs), bound with the sky's own textures.
    _moon: crate::moon::MoonFace,
    /// This frame is night enough for stars (`prepare`): by day they are not drawn at all.
    night: std::cell::Cell<bool>,
}

/// The half-resolution pass's size: Godot's half-res sky buffer.
pub fn deck_size(size: (u32, u32)) -> (u32, u32) {
    (size.0.div_ceil(2).max(1), size.1.div_ceil(2).max(1))
}

impl Sky {
    pub fn new(gpu: &Gpu, globals_layout: &wgpu::BindGroupLayout) -> Sky {
        ls_prof::scope!("sky init");
        let d = &gpu.device;
        let bin = crate::daylight::clouds_bin();
        let cube = |label, (n, bytes): &(usize, Vec<u8>)| {
            let n = *n as u32;
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            gpu.queue.write_texture(tex.as_image_copy(), bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(n * 4), rows_per_image: Some(n) }, tex.size());
            tex.create_view(&Default::default())
        };
        let flat = |label, w: u32, h: u32, bytes: &[u8]| {
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            gpu.queue.write_texture(tex.as_image_copy(), bytes, wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) }, tex.size());
            tex.create_view(&Default::default())
        };
        let worl = cube("worlnoise", &bin.worl);
        let perl = cube("perlworlnoise", &bin.perl);
        let wn = bin.weather.n as u32;
        let weather_view = flat("weathermap", wn, wn, &bin.weather.rgba);
        // Read raw: its rgb is an encoding (sqrt of the radiance over sky.wgsl's MW_MAX), its alpha
        // the unresolved stars' density (tools/make-milkyway.ts). Godot's import `fix_alpha_border`
        // (ported here as `fix_alpha_edges` until 2026-12-02) filled the old band's clear texels
        // with their neighbours' colour; on this one it would paint a fringe of glow.
        let mw = crate::assets::load_image("data/tex/milkyway.png");
        let milkyway = flat("milkyway", mw.w, mw.h, &mw.rgba);
        let blank = flat("no deck", 1, 1, &[0, 0, 0, 0]);
        let lin = |mode| d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky"),
            address_mode_u: mode,
            address_mode_v: mode,
            address_mode_w: mode,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let repeat = lin(wgpu::AddressMode::Repeat);
        let clamp = lin(wgpu::AddressMode::ClampToEdge);
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("sky params"), size: std::mem::size_of::<Params>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let fr = wgpu::ShaderStages::FRAGMENT;
        let uniform = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let tex = |binding, dim| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: dim, multisampled: false }, count: None };
        let samp = |binding| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None };
        let deck_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("deck"),
            entries: &[
                uniform(0),
                tex(1, wgpu::TextureViewDimension::D3),
                tex(2, wgpu::TextureViewDimension::D3),
                tex(3, wgpu::TextureViewDimension::D2),
                samp(4),
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let sky_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky"),
            entries: &[uniform(0), tex(1, wgpu::TextureViewDimension::D2), samp(2), tex(3, wgpu::TextureViewDimension::D2), tex(4, wgpu::TextureViewDimension::D2), samp(5)],
        });
        let moon = crate::moon::MoonFace::new(gpu);
        let sky_bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky"),
            layout: &sky_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&milkyway) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&repeat) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&moon.colour) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&moon.normal) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&moon.sampler) },
            ],
        });
        let deck_shader = shaders::module(d, "deck.wgsl");
        let deck_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("deck"), bind_group_layouts: &[Some(&deck_layout)], immediate_size: 0 });
        let deck_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("deck"),
            layout: Some(&deck_pl),
            vertex: wgpu::VertexState { module: &deck_shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &deck_shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(DECK_FORMAT.into())] }),
            multiview_mask: None,
            cache: None,
        });
        let sky_shader = shaders::module(d, "sky.wgsl");
        let sky_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sky"), bind_group_layouts: &[Some(globals_layout), Some(&sky_layout)], immediate_size: 0 });
        let sky_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&sky_pl),
            vertex: wgpu::VertexState { module: &sky_shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            // Passes only where the depth is still the clear value: the far plane.
            depth_stencil: Some(crate::renderer::depth_state(false, wgpu::CompareFunction::GreaterEqual)),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &sky_shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &crate::renderer::scene_targets(None) }),
            multiview_mask: None,
            cache: None,
        });
        let stars = crate::stars::Stars::new(gpu, globals_layout, &params);
        Sky { quality: Quality::Medium, raw_scale: None, jitter: 0.0, params, worl, perl, weather_view, repeat, clamp, deck_layout, deck_pipeline, sky_bind, sky_pipeline, deck: None, blank, stars, _moon: moon, night: std::cell::Cell::new(false) }
    }

    /// The deck's target for a frame of `size`, reading that frame's `depth`. Returns its view
    /// (the globals name it).
    pub fn resize(&mut self, gpu: &Gpu, size: (u32, u32), depth: &wgpu::TextureView) -> wgpu::TextureView {
        let half = deck_size(size);
        let view = gpu
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("cloud deck"),
                size: wgpu::Extent3d { width: half.0, height: half.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DECK_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("deck"),
            layout: &self.deck_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.worl) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&self.perl) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&self.weather_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.repeat) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(depth) },
            ],
        });
        self.deck = Some((view.clone(), bind, size));
        view
    }

    /// This frame's uniforms. `mirror`: march the lake's mirror of the deck below the horizon;
    /// `cull`: the depth is this frame's (the prepass ran), so texels it hides are skipped.
    /// `origin`: the eye's world xz while the cloud shadows anchor the deck to the world
    /// (cloud_shadow.rs), zero otherwise (Godot's deck, which moves with the eye).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&self, gpu: &Gpu, light: &Daylight, view_proj: Mat4, size: (u32, u32), sea_level: f32, mirror: bool, cull: bool, origin: glam::Vec2) {
        let f = &light.sky;
        let v = |v: glam::Vec3, w: f32| [v.x, v.y, v.z, w];
        let half = deck_size(size);
        let c = f.star_rot.to_cols_array_2d();
        let p = Params {
            inv_view_proj: view_proj.inverse().to_cols_array(),
            q: [self.raw_scale.unwrap_or(self.quality.scale()), self.jitter, f.coverage, f.density],
            // type_offset (never written: 0), cloud_time, ambient_level, sun_energy_u (1).
            r: [0.0, f.cloud_time, f.ambient_level, 1.0],
            wind_pos: [ls_weather::WIND_DIR[0], ls_weather::WIND_DIR[1], f.weather_pos.x, f.weather_pos.y],
            drift: [f.noise_drift.x, f.noise_drift.y, f.storm_anchor.x, f.storm_anchor.y],
            // bolt_reach: the uniform's default, 2600 m (daylight_frame.gd never writes it).
            storm: [f.storm_blob, f.storm_radius, f.bolt_level, 2600.0],
            bolt: [f.bolt_xz.x, f.bolt_xz.y, sea_level, (mirror as u32 | (cull as u32) << 1) as f32],
            sun_dir: v(light.sun_dir, f.disc_strength),
            sun_light: v(f.sun_light, 0.0),
            sky_light: v(f.sky_light, 0.0),
            ground_light: v(f.ground_light, 0.0),
            horizon_haze: v(f.horizon_haze, 0.0),
            zenith_c: v(light.zenith, 0.0),
            horizon_c: v(light.horizon, 0.0),
            sun_color: v(light.sun_color, 0.0),
            night: [f.overcast, light.night, f.time_f, 0.0],
            star_rot: [[c[0][0], c[0][1], c[0][2], 0.0], [c[1][0], c[1][1], c[1][2], 0.0], [c[2][0], c[2][1], c[2][2], 0.0]],
            size: [size.0 as f32, size.1 as f32, half.0 as f32, half.1 as f32],
            origin: [origin.x, origin.y, 0.0, 0.0],
            moon: light.moon.params(),
        };
        gpu.queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        self.night.set(light.night > 0.001);
    }

    /// The deck pass's layout and this frame size's bind group (its uniforms, noise and weather
    /// map): the cloud shadows' map marches the same deck (cloud_shadow.rs).
    pub fn deck_layout(&self) -> &wgpu::BindGroupLayout {
        &self.deck_layout
    }

    pub fn deck_bind(&self) -> Option<&wgpu::BindGroup> {
        self.deck.as_ref().map(|d| &d.1)
    }

    /// The half-resolution march, timed as "clouds".
    pub fn march(&self, enc: &mut wgpu::CommandEncoder, timer: &mut GpuTimer) {
        let Some((view, bind, _)) = &self.deck else { return };
        let slot = timer.alloc("clouds");
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("clouds"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: timer.render_writes(slot),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.deck_pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.draw(0..3, 0..1);
    }

    /// The full-resolution sky, in the scene pass (group 0 is the globals, already set).
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.sky_pipeline);
        pass.set_bind_group(1, &self.sky_bind, &[]);
        pass.draw(0..3, 0..1);
        if self.night.get() {
            self.stars.draw(pass);
        }
    }
}
