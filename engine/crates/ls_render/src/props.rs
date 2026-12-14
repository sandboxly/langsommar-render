//! Placed pieces: the workbench, the furniture, the shelter. glb models (glb.rs), each drawn
//! once per material with one matrix an instance.
//!
//! The list of what stands where is rebuilt by the game every frame (`clear`, `push`): there
//! are a handful of pieces, not a forest, and a list that is rebuilt cannot go stale. A model
//! is loaded the first time something asks for it.
//!
//! THE STATIONS' PARTS (phase 26) carry no image of their own: each wears a set by its name
//! (the game's `station_wear`: smelters.gd SETS, smithies.gd `material`), two of them more than an
//! albedo (props.wgsl: the embers, the pour). A vertex carries its colour (the pour's
//! timetable; the charge's tone), an instance two numbers of its own (`push_with`: the
//! embers' glow, the pour's clock and end), and a model whose fragments decide whether they
//! are there at all (the pour) is drawn `late`: after the rest, in no prepass, in no shadow.
//!
//! WHAT A MODEL IS AND WHAT IT WEARS IS THE GAME'S (2026-12-08, the renderer's own crate): the
//! names, the files, the Material Studio sets and their numbers are a [`Wardrobe`] (the game's
//! wardrobe.rs, the tables that were here), asked once per model and part. This file draws what
//! it is handed: the pipelines, the kinds, the upload, the instance list.

use crate::assets;
use crate::glb;
use crate::gpu::Gpu;
use crate::renderer::{scene_targets_velocity, depth_state};
use crate::shaders;
use crate::shadow::{SHADOW_FORMAT, Shadows};
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::sync::Arc;

struct Part {
    first_index: u32,
    count: u32,
    bind: wgpu::BindGroup,
    /// A clear part (`Kind::Water`): in no prepass, no shadow and not the opaque draw; drawn by
    /// `draw_water` over a copy of the frame. A model's clear parts come last in its indices.
    clear: bool,
    /// A SUBSURFACE part (`Kind::Subsurface`): drawn again by `draw_gather` for the screen-space
    /// blur on the effects row's High (sss.rs).
    sss: bool,
}

struct Model {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    parts: Vec<Part>,
    /// For the tracer (phase 72): each part's uniform and its albedo and glow textures (the
    /// raster's, kept), and the model's vertex count.
    rt_parts: Vec<RtPart>,
    vertices: u32,
    /// Drawn after everything else in the scene pass and in neither the depth prepass nor
    /// the shadow cascades: the smelter's pour, whose fragments decide for themselves whether
    /// the metal has reached them (a prepass has no fragment stage to ask).
    late: bool,
    /// The pour: its vertex stage moves the metal by the vertex colour's timetable.
    pour: bool,
    /// How many of its indices are opaque: the clear parts (`Part::clear`) follow them, so the
    /// prepass and the shadow draw `0..solid` in one call as before.
    solid: u32,
    /// Whether it has a clear part at all (the smithy's quench water).
    clear: bool,
    /// Whether it has a SUBSURFACE part (`Part::sss`).
    sss: bool,
    /// Whether a part glows while the instance burns (its `glow`, the instance's first number):
    /// then it casts no point light's shadow (`lamp_cast`).
    burns: bool,
    /// A light's own body (`Wardrobe::light_body`): casts no point light's shadow.
    body: bool,
}

/// A part that glows while its instance burns: the embers, or a SUBSURFACE part with an emitter.
fn u_burns(u: &ls_rt::material::PropUniform) -> bool {
    let kind = u.color[3] as u32;
    kind == Kind::Embers as u32 || (kind == Kind::Subsurface as u32 && u.emit[..3].iter().any(|c| *c > 0.0))
}

/// A part's record for the tracer: its uniform and its textures (albedo, normal, ao, roughness,
/// metallic, emission: ls_rt `MatRecord::prop`'s order).
struct RtPart {
    u: ls_rt::material::PropUniform,
    tex: [wgpu::TextureView; 6],
}

/// How a part is shaded (props.wgsl's `kind`).
#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Plain = 0,
    Embers = 1,
    Pour = 2,
    /// flower_bed_soil.gdshader: the bed's soil and the sown mound.
    Soil = 3,
    /// Alpha-cut on the albedo's alpha (the bed's plants on the meadow's atlas); drawn `late`.
    Cutout = 4,
    /// Still water (the smithy's quench bucket): a clear part (`Part::clear`), props.wgsl
    /// `fs_water` over a copy of the frame, as the window glass is. No tracer record (ls_rt
    /// `MatRecord::prop` keeps none for it): the tracer sees the bucket's floor through it.
    Water = 5,
    /// SUBSURFACE (2026-12-08, the beeswax candle first; honeycomb, soap, cheese, skin-like
    /// things after it): a translucent solid lit through itself, props.wgsl kind 6 (its header:
    /// per-channel diffusion, Beer-Lambert transmission of every light through the mesh's baked
    /// local thickness, an emitter inside). Everything it needs is plain data: a `Subsurface`
    /// row, the set's optional `<set>_subsurface.png` (msset.rs) and the mesh's colour alpha.
    /// It replaced the same day's WAX approximation (RENDERING.CLAUDE.md "SUBSURFACE").
    Subsurface = 6,
}

/// A SUBSURFACE material's row (props.wgsl kind 6, the uniform's `sss`, `emit` and `params`).
/// One row a material; a new translucent thing is a new row, not new shader code.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Subsurface {
    /// The scattering distance (m) at full strength: each channel's is this times the
    /// subsurface map's hue (white without a map: grey scattering).
    pub distance: f32,
    /// Metres per unit of the mesh's COLOR ALPHA, the baked local thickness (candle_build.py
    /// `bake_thickness`). A mesh with no vertex colour reads alpha 1: this IS its thickness.
    /// 0: the shader takes eight scattering distances.
    pub thickness_scale: f32,
    /// How strongly light from behind comes through (Frostbite's scale).
    pub transmission: f32,
    /// The SURFACE diffusion's reach (m), Burley's d of the screen-space blur on the effects
    /// row's High (sss.rs), times the map's mean hue per channel. Not `distance`: that is the
    /// light's transport deep into the body (the flame's glow, the transmission); at 8 mm as a
    /// surface reach it wiped out the candle's 11 mm honeycomb cells.
    pub surface: f32,
    /// An emitter inside, lit while the instance burns (its `glow`); None: none.
    pub emitter: Option<Emitter>,
}

/// Light entering a SUBSURFACE body through a horizontal disc (the candle's melt pool), in the
/// model's own frame: its centre, its radius (m), its radiance there (linear rgb x power), and
/// how much of the AO darkens it (0: none, it is light from inside).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Emitter {
    pub at: [f32; 3],
    pub radius: f32,
    pub radiance: [f32; 3],
    pub ao: f32,
}

/// BEESWAX (2026-12-08), tuned against shots and photographs of lit pillars (RENDERING.CLAUDE.md
/// "SUBSURFACE"): red reaches ~1 cm, so a lit pillar glows in its top 2-3 cm and the body below
/// stays wax. The thickness scale is candle_build.py's THICK_SCALE.
pub const BEESWAX: Subsurface = Subsurface {
    distance: 0.008,
    thickness_scale: 0.08,
    transmission: 3.0,
    surface: 0.002,
    emitter: Some(Emitter {
        // the pool: the dish's middle height (candle_build.py PROFILE), three quarters of the top
        at: [0.0, 0.0975, 0.0],
        radius: 0.026,
        radiance: [2.4, 1.8, 1.05],
        ao: 0.0,
    }),
};

impl Subsurface {
    /// The uniform's three rows: (params, sss, emit).
    pub fn uniform(&self) -> ([f32; 4], [f32; 4], [f32; 4]) {
        let e = self.emitter.unwrap_or(Emitter { at: [0.0; 3], radius: 0.0, radiance: [0.0; 3], ao: 0.0 });
        (
            [e.at[0], e.at[1], e.at[2], e.radius],
            [self.distance, self.thickness_scale, self.transmission, e.ao],
            // w: the surface reach, which `Props::upload` turns into the blur's profile number
            [e.radiance[0], e.radiance[1], e.radiance[2], self.surface],
        )
    }
}

pub struct Props {
    models: Vec<Model>,
    /// Model space bounds, by model: what the game sites a piece with.
    pub bounds: Vec<(Vec3, Vec3)>,
    /// Model space triangles, by model, every part: what the paint's aim meets a piece by (the
    /// game's game_paint.rs `piece_hit`, through ls_build's `Tris` built from these), its drawn
    /// shape rather than a cone about its middle.
    pub triangles: Vec<Arc<Vec<[[f32; 3]; 3]>>>,
    by_name: HashMap<String, Option<usize>>,
    /// Every texture file uploaded, by (path, sRGB, its size cap): `view`.
    files: HashMap<(String, bool, u32), wgpu::TextureView>,
    /// The lit pipelines (lit.rs): [drawing its own depth, EQUAL after the prepass, the clear
    /// parts' water over a copy of the frame, the SUBSURFACE gather (sss.rs)].
    lit: crate::lit::Lit<[wgpu::RenderPipeline; 4]>,
    depth_pipeline: wgpu::RenderPipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    /// Into a point light's shadow face (lamp_shadow.rs): a piece in hand casts nothing there
    /// (the torch would shade its own light), nor does a ghost.
    lamp_pipeline: wgpu::RenderPipeline,
    mat_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white: wgpu::TextureView,
    /// What a part that wears no set reads for its normal map (flat) and its metallic (none).
    flat: wgpu::TextureView,
    black: wgpu::TextureView,
    /// What a model of a name is and what its parts wear: the game's tables (`Wardrobe`).
    wardrobe: Box<dyn Wardrobe>,
    /// (model, matrix columns with the ghost flag in the last w), this frame's.
    /// This frame's pieces: model, pose (with the shader's per-instance numbers in its w's), and
    /// last frame's pose of a piece in hand (`push_held`; zeros otherwise).
    list: Vec<(usize, [f32; 16], [f32; 16], PaintBlock)>,
    /// Each piece's OWNER, beside `list` (`own_last`; `NO_OWNER` for most): the fixture a point
    /// light of the same owner (`Light::owner`) burns inside, so that light alone passes through it.
    owners: Vec<u32>,
    /// The pieces in hand (HELD_*), this frame's poses and last frame's.
    held_now: [Option<Mat4>; HELD_SLOTS],
    held_prev: [Option<Mat4>; HELD_SLOTS],
    /// PHOTO MODE (docs/capture.md §4.2): nothing in hand is drawn. What is held rides the eye,
    /// and photo mode's eye flies away from the body.
    pub hide_held: bool,
    /// Per model: its instances' range in the instance buffer, after `prepare`.
    ranges: Vec<(u32, u32)>,
    ibuf: wgpu::Buffer,
    icap: usize,
    /// The screen-space blur's profiles (sss.rs), numbered from 1 in the uniforms' `emit.w`: each a
    /// SUBSURFACE material's per-channel reach (m), its row's distance x its map's mean hue.
    profiles: Vec<[f32; 3]>,
}

/// A SUBSURFACE texture's mean HUE (linear, its brightest channel 1): what the screen-space blur
/// takes for the whole material (the per-pixel kind reads the map texel by texel). White without
/// a map, and for a map handed over on the GPU (`dress`: nothing to read back).
fn mean_hue(t: &Tex) -> [f32; 3] {
    let img = match t {
        Tex::File { rel, .. } => assets::load_image(rel),
        Tex::Image { image, .. } => assets::Image { w: image.w, h: image.h, rgba: image.rgba.clone() },
        _ => return [1.0; 3],
    };
    let lin = |c: u8| {
        let c = c as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let mut sum = [0.0f64; 3];
    for px in img.rgba.chunks_exact(4) {
        for c in 0..3 {
            sum[c] += lin(px[c]) as f64;
        }
    }
    let top = sum[0].max(sum[1]).max(sum[2]).max(1e-9);
    [(sum[0] / top) as f32, (sum[1] / top) as f32, (sum[2] / top) as f32]
}

/// Position, normal, uv, colour: twelve floats.
const VERT: usize = 48;
/// The vertex's attributes; ls_rt's PROP layout (the hit's fetch) is checked against them.
/// An instance: its pose (four columns), last frame's pose (four more) and its paint (four more:
/// [`Props::push_painted`]).
const INSTANCE_BYTES: u64 = 192;
/// A piece's paint (props.wgsl `paint_*`): its coat (rgb linear, negative bare; w the seconds since
/// its stroke began, negative when none), the coat the stroke covers (rgb, negative bare; w the
/// bands), the stroke's area (x0, x1, y0, y1 in the model's frame) and its timing (a band's
/// seconds, the drying seconds, the overshoot): ls_build stroke.rs `Stroke`.
pub type PaintBlock = [[f32; 4]; 4];
/// A piece with no paint on it.
use crate::lamp_shadow::NO_OWNER;

pub const BARE: PaintBlock = [[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, 0.0], [0.0; 4], [0.0; 4]];

/// The pieces in hand, each its own slot for last frame's pose (`Props::push_held`).
pub const HELD_TOOL: usize = 0;
pub const HELD_CAN: usize = 1;
pub const HELD_CAN_WATER: usize = 2;
pub const HELD_TORCH: usize = 3;
pub const HELD_PAINT: usize = 4;
pub const HELD_CANDLE: usize = 5;
pub const HELD_SCRAPER: usize = 6;
pub const HELD_SEED_BOMB: usize = 7;
const HELD_SLOTS: usize = 8;
const ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 7 => Float32x4];

impl Props {
    /// `scene_layout`: what a clear part reads, the frame before the transparents and its depth
    /// (renderer.rs `scene_copy_layout`: the panes' own, so the renderer's binds serve both).
    /// `wardrobe`: what a model of a name is and what it wears (the game's tables; `Bare`: none).
    pub fn new(gpu: &Gpu, globals_layout: &wgpu::BindGroupLayout, shadows: &Shadows, scene_layout: &wgpu::BindGroupLayout, wardrobe: Box<dyn Wardrobe>) -> Props {
        let d = &gpu.device;
        let fr = wgpu::ShaderStages::FRAGMENT;
        let mat_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prop material"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // The embers' Emission map (data, not colour); white on everything else.
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // A Material Studio set's normal, roughness, metallic and ao maps (props.wgsl).
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // the paint mask (`PAINTABLE`): black on a part that takes no paint
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        // 'static: the lit pipelines' builder keeps the layouts (lit.rs).
        // 8..11: last frame's pose of a piece in hand (`push_held`), its w 1 when there is one
        // 12..15: the paint (`PaintBlock`)
        const INSTANCE_ATTRS: [wgpu::VertexAttribute; 12] = wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4, 11 => Float32x4, 12 => Float32x4, 13 => Float32x4, 14 => Float32x4, 15 => Float32x4];
        let buffers = [
            Some(wgpu::VertexBufferLayout { array_stride: VERT as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &ATTRS }),
            Some(wgpu::VertexBufferLayout { array_stride: INSTANCE_BYTES, step_mode: wgpu::VertexStepMode::Instance, attributes: &INSTANCE_ATTRS }),
        ];
        let shader = shaders::module(d, "props.wgsl");
        // Group 2: the building's indoor map (indoor.wgsl), bound from the building at draw.
        let indoor_layout = crate::indoor::layout(d);
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("props"), bind_group_layouts: &[Some(globals_layout), Some(&mat_layout), Some(&indoor_layout)], immediate_size: 0 });
        // The water's: the same and the frame behind it (group 3).
        let water_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("props water"), bind_group_layouts: &[Some(globals_layout), Some(&mat_layout), Some(&indoor_layout), Some(scene_layout)], immediate_size: 0 });
        // The same vertices, depth only: the prepass (renderer.rs). The scene pipeline then tests
        // EQUAL against what this wrote and shades each pixel once.
        // Its own layout, the globals alone: the vertex stage reads no material, and a layout
        // that named one would want one bound.
        let depth_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("props depth"), bind_group_layouts: &[Some(globals_layout)], immediate_size: 0 });
        let depth_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("props depth"),
            layout: Some(&depth_pl),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &buffers },
            // Not culled: the models' windings are whatever their tools wrote, cloth is one-sided
            // geometry seen from both, and there are few enough pieces not to care.
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(depth_state(true, wgpu::CompareFunction::Greater)),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        // The lit pipelines in both builds of the shader (lit.rs): the traced one reads the traced sun.
        let lit_pl = pl.clone();
        let lit_water_pl = water_pl.clone();
        let lit_buffers = buffers.clone();
        let lit = crate::lit::Lit::new(d, "props.wgsl", &shader, move |d, m| {
            let pl = lit_pl.clone();
            let water_pl = lit_water_pl.clone();
            let buffers = lit_buffers.clone();
            let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("props"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &buffers },
                // Not culled: the models' windings are whatever their tools wrote, cloth is one-sided
                // geometry seen from both, and there are few enough pieces not to care.
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(depth_state(true, wgpu::CompareFunction::Greater)),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: m, entry_point: Some("fs"), compilation_options: Default::default(), targets: &scene_targets_velocity(None) }),
                multiview_mask: None,
                cache: None,
            });
            // The same again for a frame that laid depth down first: test EQUAL, write nothing, so a
            // pixel is shaded once. Both exist because the player can turn the prepass's reason
            // (ambient occlusion) off and on while playing.
            let pipeline_equal = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("props equal"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &buffers },
                // Not culled: the models' windings are whatever their tools wrote, cloth is one-sided
                // geometry seen from both, and there are few enough pieces not to care.
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(depth_state(false, wgpu::CompareFunction::Equal)),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: m, entry_point: Some("fs"), compilation_options: Default::default(), targets: &scene_targets_velocity(None) }),
                multiview_mask: None,
                cache: None,
            });
            // The clear parts' water (`draw_water`): both faces, behind the opaque depth, writing
            // none, its pixel whole (it composites what is behind it itself, as the panes do),
            // writing the surface's own velocity (it stands still; the floor under it is deeper).
            let water = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("props water"),
                layout: Some(&water_pl),
                vertex: wgpu::VertexState { module: m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &buffers },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(depth_state(false, wgpu::CompareFunction::Greater)),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: m, entry_point: Some("fs_water"), compilation_options: Default::default(), targets: &scene_targets_velocity(None) }),
                multiview_mask: None,
                cache: None,
            });
            // The SUBSURFACE gather (sss.rs, effects High): the kind's parts again over the scene's
            // depth, writing none, into the blur's own target (props.wgsl `fs_gather`).
            let gather = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("props sss gather"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: m, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &buffers },
                primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
                depth_stencil: Some(depth_state(false, wgpu::CompareFunction::GreaterEqual)),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: m, entry_point: Some("fs_gather"), compilation_options: Default::default(), targets: &[Some(crate::sss::FORMAT.into())] }),
                multiview_mask: None,
                cache: None,
            });
            [pipeline, pipeline_equal, water, gather]
        });
        let shadow_shader = shaders::module(d, "shadow.wgsl");
        let shadow_pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("props shadow"), bind_group_layouts: &[Some(&shadows.layout)], immediate_size: 0 });
        let shadow_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("props shadow"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState { module: &shadow_shader, entry_point: Some("vs_prop"), compilation_options: Default::default(), buffers: &buffers },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState { constant: 1, slope_scale: 1.5, clamp: 0.0 },
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let lamp_pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("props lamp shadow"),
            layout: Some(&shadow_pl),
            vertex: wgpu::VertexState { module: &shadow_shader, entry_point: Some("vs_prop_lamp"), compilation_options: Default::default(), buffers: &buffers },
            primitive: wgpu::PrimitiveState { cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SHADOW_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: crate::lamp_shadow::DEPTH_BIAS,
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("props"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });
        let white = assets::upload_mips(gpu, "white", &assets::build_mips(assets::Image { w: 1, h: 1, rgba: vec![255; 4] }, true), 0);
        let flat = assets::upload_mips(gpu, "flat normal", &assets::build_mips(assets::Image { w: 1, h: 1, rgba: vec![128, 128, 255, 255] }, false), 0);
        let black = assets::upload_mips(gpu, "black", &assets::build_mips(assets::Image { w: 1, h: 1, rgba: vec![0, 0, 0, 255] }, false), 0);
        let icap = 64;
        let ibuf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("prop instances"), size: icap as u64 * INSTANCE_BYTES, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Props { models: Vec::new(), bounds: Vec::new(), triangles: Vec::new(), by_name: HashMap::new(), files: HashMap::new(), lit, depth_pipeline, shadow_pipeline, lamp_pipeline, mat_layout, sampler, white, flat, black, wardrobe, list: Vec::new(), owners: Vec::new(), held_now: [None; HELD_SLOTS], held_prev: [None; HELD_SLOTS], hide_held: false, ranges: Vec::new(), ibuf, icap, profiles: Vec::new() }
    }

    /// The Options' ray tracing row (lit.rs).
    pub fn set_variant(&mut self, v: crate::shaders::Variant) {
        self.lit.set_variant(v);
    }

    /// The model of this name, loaded on first asking (the wardrobe says what the name is: a glb
    /// under game/, or a model the game builds). None, said once on the console, when there is no
    /// such model or it does not read.
    pub fn model(&mut self, gpu: &Gpu, name: &str) -> Option<usize> {
        if let Some(m) = self.by_name.get(name) {
            return *m;
        }
        ls_prof::scope!("prop load");
        let loaded = match self.wardrobe.load(name) {
            Ok(m) => Some(self.upload(gpu, name, m)),
            Err(e) => {
                eprintln!("PROP MISSING {e}");
                None
            }
        };
        self.by_name.insert(name.to_string(), loaded);
        loaded
    }

    /// A texture a part wears, on the GPU. A file is read and uploaded once, however many
    /// models wear it (the scarps' faces are a model each over the same tiles).
    fn view(&mut self, gpu: &Gpu, t: Tex) -> wgpu::TextureView {
        match t {
            Tex::White => self.white.clone(),
            Tex::Black => self.black.clone(),
            Tex::Flat => self.flat.clone(),
            Tex::File { rel, srgb, max } => {
                let key = (rel.clone(), srgb, max);
                if let Some(v) = self.files.get(&key) {
                    return v.clone();
                }
                let v = assets::upload_file(gpu, &rel, &assets::build_mips(assets::load_image(&rel), srgb), max);
                self.files.insert(key, v.clone());
                v
            }
            Tex::Image { label, image, srgb, max } => assets::upload_file(gpu, &label, &assets::build_mips(image, srgb), max),
        }
    }

    fn upload(&mut self, gpu: &Gpu, name: &str, m: glb::Model) -> usize {
        use wgpu::util::DeviceExt;
        let d = &gpu.device;
        let mut verts: Vec<f32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut parts = Vec::new();
        let mut rt_parts = Vec::new();
        let mut late = false;
        let mut pour = false;
        let mut burns = false;
        // What each part wears, asked once.
        let mut looks: Vec<Option<Look>> = m.parts.iter().map(|p| Some(self.wardrobe.look(name, &p.name, &m.materials[p.material.min(m.materials.len() - 1)]))).collect();
        // The clear parts last, so the opaque ones are one run of indices (`Model::solid`).
        let is_clear: Vec<bool> = looks.iter().map(|l| l.as_ref().is_some_and(|l| l.clear)).collect();
        let order = (0..m.parts.len()).filter(|i| !is_clear[*i]).chain((0..m.parts.len()).filter(|i| is_clear[*i]));
        let mut solid = 0u32;
        for i in order {
            let p = &m.parts[i];
            let look = looks[i].take().expect("each part once");
            let clear = look.clear;
            let base = (verts.len() * 4 / VERT) as u32;
            for i in 0..p.positions.len() {
                verts.extend_from_slice(&p.positions[i]);
                verts.extend_from_slice(&p.normals[i]);
                verts.extend_from_slice(&p.uvs[i]);
                verts.extend_from_slice(&p.colors[i]);
            }
            let first_index = indices.len() as u32;
            indices.extend(p.indices.iter().map(|i| i + base));
            if !clear {
                solid = indices.len() as u32;
            }
            late |= look.late;
            // a part that glows while the instance burns: the embers, a SUBSURFACE emitter
            burns |= u_burns(&look.u);
            pour |= look.pour;
            let mut u = look.u;
            // A SUBSURFACE part: its screen-space profile, numbered in its uniform (sss.rs).
            let sss = u.color[3] as u32 == Kind::Subsurface as u32;
            if sss {
                let hue = mean_hue(&look.glow);
                // `emit.w` carries the row's surface reach in (`Subsurface::uniform`), the
                // profile's number out
                let r = u.emit[3];
                u.emit[3] = self.profile([r * hue[0], r * hue[1], r * hue[2]]);
            }
            let [n, a, r, mt] = look.maps;
            let maps = [self.view(gpu, n), self.view(gpu, a), self.view(gpu, r), self.view(gpu, mt)];
            let glow_map = self.view(gpu, look.glow);
            let view = self.view(gpu, look.albedo);
            let mask = self.view(gpu, look.mask);
            let ubuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("prop material"), contents: bytemuck::bytes_of(&u), usage: wgpu::BufferUsages::UNIFORM });
            let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("prop material"),
                layout: &self.mat_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&glow_map) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&maps[0]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&maps[2]) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&maps[3]) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&maps[1]) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&mask) },
                ],
            });
            parts.push(Part { first_index, count: p.indices.len() as u32, bind, clear, sss });
            let [normal, ao, rough, metal] = maps;
            rt_parts.push(RtPart { u, tex: [view, normal, ao, rough, metal, glow_map] });
        }
        let vbuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(name), contents: bytemuck::cast_slice(&verts), usage: wgpu::BufferUsages::VERTEX | crate::rt::source::own_buffers(gpu) });
        let ibuf = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(name), contents: bytemuck::cast_slice(&indices), usage: wgpu::BufferUsages::INDEX | crate::rt::source::own_buffers(gpu) });
        println!("prop {name}: {} verts, {} tris, {} materials, {:.2} x {:.2} x {:.2} m", verts.len() * 4 / VERT, indices.len() / 3, parts.len(), m.max.x - m.min.x, m.max.y - m.min.y, m.max.z - m.min.z);
        let any_clear = parts.iter().any(|p| p.clear);
        let any_sss = parts.iter().any(|p| p.sss);
        self.models.push(Model { vbuf, ibuf, parts, rt_parts, vertices: (verts.len() * 4 / VERT) as u32, late, pour, solid, clear: any_clear, sss: any_sss, burns, body: self.wardrobe.light_body(name) });
        self.bounds.push((m.min, m.max));
        self.triangles.push(Arc::new(m.parts.iter().flat_map(|p| p.indices.chunks_exact(3).map(|t| [0, 1, 2].map(|k| p.positions[t[k] as usize]))).collect()));
        self.models.len() - 1
    }

    /// Forget last frame's pieces.
    pub fn clear(&mut self) {
        self.list.clear();
        self.owners.clear();
        self.held_prev = self.held_now;
        self.held_now = [None; HELD_SLOTS];
    }

    /// Stand a piece in this frame. `ghost`: a blueprint being sited.
    pub fn push(&mut self, model: usize, transform: Mat4, ghost: bool) {
        self.push_with(model, transform, ghost as u8 as f32, [0.0; 2]);
    }

    /// The same, with what the shader is told of this instance: `ghost` 0 built, 1 a
    /// blueprint, 2 a blueprint that may not stand there; `params` the instance's two numbers
    /// (the embers' glow; the pour's clock and where the run stops).
    pub fn push_with(&mut self, model: usize, transform: Mat4, ghost: f32, params: [f32; 2]) {
        let mut m = transform.to_cols_array();
        m[3] = params[0];
        m[7] = params[1];
        // The pour's vertices move in the vertex stage: said per instance, since that stage
        // reads no material.
        m[11] = self.models[model].pour as u8 as f32;
        m[15] = ghost;
        self.list.push((model, m, [0.0; 16], BARE));
        self.owners.push(NO_OWNER);
    }

    /// A piece MOVING through the world (a chunk flying to the hand, a stone tumbling): `prev` is
    /// its pose last frame, written as its own velocity as a piece in hand writes its own
    /// (`push_held_with`), so the temporal resolve does not smear it along its path (LANG-61).
    pub fn push_moved(&mut self, model: usize, transform: Mat4, prev: Mat4) {
        self.push_with(model, transform, 0.0, [0.0; 2]);
        let mut p = prev.to_cols_array();
        p[15] = 1.0;
        self.list.last_mut().unwrap().2 = p;
    }

    /// The piece just stood belongs to `owner`'s fixture: the point lights of that owner (a
    /// furnace's fire, a forge's coals: `Light::owner`) do not see it, every other light does.
    pub fn own_last(&mut self, owner: u32) {
        if let Some(o) = self.owners.last_mut() {
            *o = owner;
        }
    }

    /// A piece standing in the world with its paint (`PaintBlock`; furniture only, `PAINTABLE`).
    pub fn push_painted(&mut self, model: usize, transform: Mat4, paint: PaintBlock) {
        self.push_with(model, transform, 0.0, [0.0; 2]);
        self.list.last_mut().unwrap().3 = paint;
    }

    /// A piece IN HAND, in its slot (HELD_*): it moves with the eye, so the temporal resolve may
    /// not reproject it as if it stood in the world. It writes its own velocity from last
    /// frame's pose in the same slot (the user, 2026-12-02: "When moving, handheld tools have a
    /// weird surface flicker": with no velocity of its own the resolve looked for the tool's
    /// last frame where a world-fixed surface would have been, found something else, and the
    /// clamp threw the history away every frame, so the jitter showed on its surface).
    pub fn push_held(&mut self, slot: usize, model: usize, transform: Mat4) {
        self.push_held_with(slot, model, transform, [0.0; 2]);
    }

    /// The same, with its paint (`PaintBlock`: the paint tin in hand).
    pub fn push_held_painted(&mut self, slot: usize, model: usize, transform: Mat4, paint: PaintBlock) {
        if self.hide_held {
            return;
        }
        self.push_held(slot, model, transform);
        self.list.last_mut().unwrap().3 = paint;
    }

    /// The same, with the instance's two numbers (`push_with`: the can's water is told the rain).
    pub fn push_held_with(&mut self, slot: usize, model: usize, transform: Mat4, params: [f32; 2]) {
        if self.hide_held {
            return;
        }
        let prev = self.held_prev[slot].unwrap_or(transform);
        self.held_now[slot] = Some(transform);
        self.push_with(model, transform, 0.0, params);
        let mut p = prev.to_cols_array();
        p[15] = 1.0;
        self.list.last_mut().unwrap().2 = p;
    }

    /// Upload this frame's instances, grouped by model.
    pub fn prepare(&mut self, gpu: &Gpu) {
        ls_prof::scope!("props prepare");
        // by model (stable), the owners kept beside their pieces
        let mut order: Vec<usize> = (0..self.list.len()).collect();
        order.sort_by_key(|&k| self.list[k].0);
        self.list = order.iter().map(|&k| self.list[k]).collect();
        self.owners = order.iter().map(|&k| self.owners[k]).collect();
        if self.list.len() > self.icap {
            self.icap = self.list.len().next_power_of_two();
            self.ibuf = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("prop instances"), size: self.icap as u64 * INSTANCE_BYTES, usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        }
        self.ranges.clear();
        self.ranges.resize(self.models.len(), (0, 0));
        let mut flat: Vec<f32> = Vec::with_capacity(self.list.len() * 48);
        for (i, (model, m, prev, paint)) in self.list.iter().enumerate() {
            let r = &mut self.ranges[*model];
            if r.1 == 0 {
                r.0 = i as u32;
            }
            r.1 += 1;
            flat.extend_from_slice(m);
            flat.extend_from_slice(prev);
            flat.extend_from_slice(bytemuck::cast_slice(paint));
        }
        if !flat.is_empty() {
            gpu.queue.write_buffer(&self.ibuf, 0, bytemuck::cast_slice(&flat));
        }
        ls_prof::gauge("props", self.list.len() as f64);
    }

    fn draw_all(&self, pass: &mut wgpu::RenderPass<'_>, materials: bool, late: bool) {
        if self.list.is_empty() {
            return;
        }
        pass.set_vertex_buffer(1, self.ibuf.slice(..));
        let mut draws = 0;
        for (mi, m) in self.models.iter().enumerate() {
            let (first, n) = self.ranges[mi];
            if n == 0 || m.late != late {
                continue;
            }
            pass.set_vertex_buffer(0, m.vbuf.slice(..));
            pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            if materials {
                for p in m.parts.iter().filter(|p| !p.clear) {
                    pass.set_bind_group(1, &p.bind, &[]);
                    pass.draw_indexed(p.first_index..p.first_index + p.count, 0, first..first + n);
                    draws += 1;
                }
            } else {
                pass.draw_indexed(0..m.solid, 0, first..first + n);
                draws += 1;
            }
        }
        ls_prof::count("draws", draws as f64);
    }

    /// `indoor`: the building's indoor map (BuildingDraw::indoor_bind), group 2.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, after_depth: bool, indoor: &wgpu::BindGroup) {
        pass.set_bind_group(2, indoor, &[]);
        pass.set_pipeline(&self.lit.get()[after_depth as usize]);
        self.draw_all(pass, true, false);
        // The late ones lay their own depth: they were in no prepass.
        if self.list.iter().any(|i| self.models[i.0].late) {
            pass.set_pipeline(&self.lit.get()[0]);
            self.draw_all(pass, true, true);
        }
    }

    /// Whether a piece in this frame's list has a clear part (the renderer then copies the frame
    /// for it, as it does for a pane).
    pub fn has_water(&self) -> bool {
        self.list.iter().any(|i| self.models[i.0].clear)
    }

    /// The clear parts (the smithy's quench water) over a copy of the frame (`scene`: building.rs
    /// `glass_scene_bind`'s, the one the panes read), after the lake: props.wgsl `fs_water`.
    pub fn draw_water(&self, pass: &mut wgpu::RenderPass<'_>, indoor: &wgpu::BindGroup, scene: &wgpu::BindGroup) {
        if !self.has_water() {
            return;
        }
        pass.set_pipeline(&self.lit.get()[2]);
        pass.set_bind_group(2, indoor, &[]);
        pass.set_bind_group(3, scene, &[]);
        pass.set_vertex_buffer(1, self.ibuf.slice(..));
        for (mi, m) in self.models.iter().enumerate() {
            let (first, n) = self.ranges[mi];
            if n == 0 || !m.clear {
                continue;
            }
            pass.set_vertex_buffer(0, m.vbuf.slice(..));
            pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            for p in m.parts.iter().filter(|p| p.clear) {
                pass.set_bind_group(1, &p.bind, &[]);
                pass.draw_indexed(p.first_index..p.first_index + p.count, 0, first..first + n);
            }
        }
    }

    pub fn draw_depth(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.depth_pipeline);
        self.draw_all(pass, false, false);
    }

    pub fn draw_shadow(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_pipeline(&self.shadow_pipeline);
        self.draw_all(pass, false, false);
    }

    /// The pieces that cast into a point light's shadow: standing in the world (not in hand, not
    /// a ghost), drawn with the opaque (not `late`), not burning, whose posed box reaches into the
    /// sphere. A BURNING piece casts none: it is the light's source, and the frame's bulb stands
    /// for its flame (or a dozen flames: a shared candle bulb hangs 20 cm over the group's middle).
    /// MEASURED in Storberga: 15 lit candles under one bulb threw a star of shadows over the whole
    /// tabletop, dark where every flame lit it.
    /// Nor does a LIGHT'S BODY (`Wardrobe::light_body`: the burning campfire), into any light: its
    /// bulb hangs 3 cm over the log tent, which shaded its own stones black and threw log shadows
    /// over the sand (a fire's light comes from flames licking round the logs).
    /// FAILED, the same day: telling the fixture by NEARNESS (any piece whose box came within
    /// 0.1 m of the light). A torch held at a workbench's back corner (1.0 m off, the user's
    /// play) took the bench for its fixture, and the bench's shadow vanished as he stepped up.
    /// Nor does a FIXTURE into its own light (`own_last`, `Light::owner`; 2026-12-09): the
    /// smelter's core burns inside the furnace and the forge's coals in the hearth, so the
    /// station would shade its own fire entirely, yet it must shade the torch, the candles and the
    /// campfires like any piece. An explicit owner, never nearness (above) or a model name (the
    /// light bodies are skipped for every light: the station's own shadow would vanish).
    fn lamp_cast(&self, k: usize, owner: u32, origin: Vec3, reach: f32) -> bool {
        let i = &self.list[k];
        let m = &self.models[i.0];
        let b = &self.bounds[i.0];
        i.1[15] == 0.0 && i.2[15] != 1.0 && !self.lamp_skips(k, owner) && !m.late && m.solid > 0 && crate::lamp_shadow::box_in_sphere(b, &i.1, origin, reach)
    }

    /// A piece a light must not see even when its model's run is drawn for others of it:
    /// burning, a light's body, or the light's own fixture. (The face draws a model's instances
    /// as runs split around these: drawing the whole run let a burning candle beside an unlit
    /// one of the same model, and would let a smelter beside another, shade its own light.)
    fn lamp_skips(&self, k: usize, owner: u32) -> bool {
        let i = &self.list[k];
        let m = &self.models[i.0];
        (m.burns && i.1[3] > 0.0) || m.body || (owner != NO_OWNER && self.owners[k] == owner)
    }

    /// What casts into a point light's reach (lamp_shadow.rs): each such piece's model and pose.
    /// The pose's w's are left out: they carry the instance's numbers (the embers' glow
    /// flickers every frame, and must not redraw the light's faces).
    pub fn lamp_casters(&self, origin: Vec3, reach: f32, owner: u32, out: &mut crate::lamp_shadow::Casters) {
        for i in (0..self.list.len()).filter(|&k| self.lamp_cast(k, owner, origin, reach)).map(|k| &self.list[k]) {
            let mut m = i.1;
            (m[3], m[7], m[11]) = (0.0, 0.0, 0.0);
            out.add_pose(i.0 as u32, &m);
        }
    }

    /// Into one face of a point light's shadow: every model with a caster in the face, its
    /// instances' run (the shader drops the ones in hand and the ghosts).
    pub fn draw_lamp_shadow(&self, pass: &mut wgpu::RenderPass<'_>, face: &crate::lamp_shadow::LampFace) {
        if self.list.is_empty() {
            return;
        }
        pass.set_pipeline(&self.lamp_pipeline);
        pass.set_vertex_buffer(1, self.ibuf.slice(..));
        for (mi, m) in self.models.iter().enumerate() {
            let (first, n) = self.ranges[mi];
            if n == 0 {
                continue;
            }
            let seen = |k: usize| self.lamp_cast(k, face.owner, face.origin, face.reach) && crate::lamp_shadow::box_in_planes(&self.bounds[mi], &self.list[k].1, &face.planes);
            // the runs between the pieces this light skips, each drawn if any of it is in the face
            let mut bound = false;
            let mut k = first as usize;
            let end = (first + n) as usize;
            while k < end {
                if self.lamp_skips(k, face.owner) {
                    k += 1;
                    continue;
                }
                let start = k;
                while k < end && !self.lamp_skips(k, face.owner) {
                    k += 1;
                }
                if !(start..k).any(seen) {
                    continue;
                }
                if !bound {
                    pass.set_vertex_buffer(0, m.vbuf.slice(..));
                    pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
                    bound = true;
                }
                pass.draw_indexed(0..m.solid, 0, start as u32..k as u32);
            }
        }
    }

    // ---- THE SCREEN-SPACE SUBSURFACE (sss.rs, effects High)

    /// The number of a profile (a SUBSURFACE material's per-channel reach), from 1; 0 (no blur,
    /// said once) past sss.rs `PROFILES`.
    fn profile(&mut self, d: [f32; 3]) -> f32 {
        if let Some(i) = self.profiles.iter().position(|p| *p == d) {
            return (i + 1) as f32;
        }
        if self.profiles.len() >= crate::sss::PROFILES {
            eprintln!("SSS more than {} subsurface profiles: {d:?} takes no screen-space blur", crate::sss::PROFILES);
            return 0.0;
        }
        self.profiles.push(d);
        self.profiles.len() as f32
    }

    /// The profiles the uniforms number (sss.rs `Frame::profiles`).
    pub fn profiles(&self) -> &[[f32; 3]] {
        &self.profiles
    }

    /// The pixels this frame's SUBSURFACE pieces can cover, through `view_proj` onto a frame of
    /// `size`, grown by `margin` pixels (the blur's reach): (x, y, w, h). None when there is no
    /// such piece in the list or none is on screen (sss.rs then runs nothing). A piece reaching
    /// behind the eye takes the whole frame.
    pub fn sss_rect(&self, view_proj: Mat4, size: (u32, u32), margin: u32) -> Option<(u32, u32, u32, u32)> {
        let (w, h) = (size.0 as f32, size.1 as f32);
        let mut lo = glam::Vec2::splat(f32::MAX);
        let mut hi = glam::Vec2::splat(f32::MIN);
        let mut any = false;
        for (model, m, _, _) in &self.list {
            if !self.models[*model].sss || m[15] > 0.0 {
                continue;
            }
            // the pose without the shader's numbers in its w's (`push_with`)
            let mut pose = *m;
            pose[3] = 0.0;
            pose[7] = 0.0;
            pose[11] = 0.0;
            pose[15] = 1.0;
            let to_clip = view_proj * Mat4::from_cols_array(&pose);
            let (b0, b1) = self.bounds[*model];
            for k in 0..8 {
                let c = Vec3::new(if k & 1 == 0 { b0.x } else { b1.x }, if k & 2 == 0 { b0.y } else { b1.y }, if k & 4 == 0 { b0.z } else { b1.z });
                let p = to_clip * c.extend(1.0);
                if p.w <= 1e-4 {
                    return Some((0, 0, size.0, size.1));
                }
                let s = glam::Vec2::new((p.x / p.w * 0.5 + 0.5) * w, (0.5 - p.y / p.w * 0.5) * h);
                lo = lo.min(s);
                hi = hi.max(s);
                any = true;
            }
        }
        if !any {
            return None;
        }
        let x0 = (lo.x - margin as f32).floor().clamp(0.0, w) as u32;
        let y0 = (lo.y - margin as f32).floor().clamp(0.0, h) as u32;
        let x1 = (hi.x + margin as f32).ceil().clamp(0.0, w) as u32;
        let y1 = (hi.y + margin as f32).ceil().clamp(0.0, h) as u32;
        (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
    }

    /// The SUBSURFACE parts again, over the scene's depth, into sss.rs's gather target (a pass
    /// with that one target and the scene's depth): props.wgsl `fs_gather`.
    pub fn draw_gather(&self, pass: &mut wgpu::RenderPass<'_>, indoor: &wgpu::BindGroup) {
        pass.set_pipeline(&self.lit.get()[3]);
        pass.set_bind_group(2, indoor, &[]);
        pass.set_vertex_buffer(1, self.ibuf.slice(..));
        for (mi, m) in self.models.iter().enumerate() {
            let (first, n) = self.ranges[mi];
            if n == 0 || !m.sss {
                continue;
            }
            pass.set_vertex_buffer(0, m.vbuf.slice(..));
            pass.set_index_buffer(m.ibuf.slice(..), wgpu::IndexFormat::Uint32);
            for p in m.parts.iter().filter(|p| p.sss) {
                pass.set_bind_group(1, &p.bind, &[]);
                pass.draw_indexed(p.first_index..p.first_index + p.count, 0, first..first + n);
            }
        }
    }

    // ---- MATERIAL STUDIO'S PREVIEW (matpreview.rs, 2026-12-08): a model made in code and a
    // material made from maps handed over at runtime, both through the same upload and the same
    // bind group a `WEARS` row gets, so the preview IS this shader. Nothing above calls these.

    /// A model made in code (the preview's sphere, cube...), uploaded as a glb's is: its parts
    /// wear their plain base colour until `dress`ed. Replaces a model of the same name's lookup.
    pub fn insert(&mut self, gpu: &Gpu, name: &str, m: glb::Model) -> usize {
        let i = self.upload(gpu, name, m);
        self.by_name.insert(name.to_string(), Some(i));
        i
    }

    /// Puts a new mesh in the place of model `model` (its index stays; its old buffers are freed):
    /// a tool's preview whose mesh changes with every edit (modelpreview.rs) without a model a
    /// change piling up. Its parts wear what the wardrobe gives them until `dress`ed again.
    pub fn replace(&mut self, gpu: &Gpu, model: usize, name: &str, m: glb::Model) {
        let i = self.upload(gpu, name, m);
        if i != model {
            self.models.swap(model, i);
            self.bounds.swap(model, i);
            self.triangles.swap(model, i);
            self.models.pop();
            self.bounds.pop();
            self.triangles.pop();
        }
    }

    /// Re-dress one part of a model with maps from outside the `WEARS` table, as `upload` would
    /// dress a row with those maps: the kind follows from what is there (a subsurface map: the
    /// translucent kind; a cut: the alpha-cut kind, drawn late; else plain).
    pub fn dress(&mut self, gpu: &Gpu, model: usize, part: usize, d: &Dress) {
        use wgpu::util::DeviceExt;
        let (kind, params, glow, late, sss_u, emit) = if let Some(cut) = d.cutout {
            (Kind::Cutout, [cut, 0.0, 0.0, 0.0], self.white.clone(), true, [0.0; 4], [0.0; 4])
        } else if let Some(sss) = d.subsurface {
            // The SUBSURFACE kind as a row: beeswax's scattering, the body's thickness
            // (`Dress::thickness`; a mesh with no vertex colour reads alpha 1), no emitter.
            let row = Subsurface { thickness_scale: d.thickness, emitter: None, ..BEESWAX };
            let (params, sss_u, mut emit) = row.uniform();
            // its screen-space profile (sss.rs): grey (a map on the GPU is not read back)
            emit[3] = self.profile([row.surface; 3]);
            (Kind::Subsurface, params, sss.clone(), false, sss_u, emit)
        } else {
            (Kind::Plain, [0.0; 4], self.white.clone(), false, [0.0; 4], [0.0; 4])
        };
        let pick = |v: Option<&wgpu::TextureView>, none: &wgpu::TextureView| v.unwrap_or(none).clone();
        let maps = [pick(d.normal, &self.flat), pick(d.ao, &self.white), pick(d.roughness, &self.white), pick(d.metallic, &self.black)];
        let u = ls_rt::material::PropUniform {
            color: [d.tint[0], d.tint[1], d.tint[2], kind as u32 as f32],
            params,
            ms: [d.uv[0], d.uv[1], if d.normal.is_some() { 1.0 } else { 0.0 }, d.porosity],
            pbr: [d.specular, 1.0, 0.0, if d.metallic.is_some() { 1.0 } else { 0.0 }],
            sss: sss_u,
            emit,
        };
        let ubuf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("prop material"), contents: bytemuck::bytes_of(&u), usage: wgpu::BufferUsages::UNIFORM });
        use wgpu::BindingResource::TextureView as Tex;
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prop material"),
            layout: &self.mat_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: Tex(d.albedo) },
                wgpu::BindGroupEntry { binding: 3, resource: Tex(&glow) },
                wgpu::BindGroupEntry { binding: 4, resource: Tex(&maps[0]) },
                wgpu::BindGroupEntry { binding: 5, resource: Tex(&maps[2]) },
                wgpu::BindGroupEntry { binding: 6, resource: Tex(&maps[3]) },
                wgpu::BindGroupEntry { binding: 7, resource: Tex(&maps[1]) },
                wgpu::BindGroupEntry { binding: 8, resource: Tex(&self.black) },
            ],
        });
        let m = &mut self.models[model];
        m.late = late;
        m.parts[part].bind = bind;
        m.parts[part].sss = kind == Kind::Subsurface;
        m.sss = m.parts.iter().any(|p| p.sss);
        let [normal, ao, rough, metal] = maps;
        m.rt_parts[part] = RtPart { u, tex: [d.albedo.clone(), normal, ao, rough, metal, glow] };
    }
}

/// What a model of a name is and what each of its parts wears: the game's tables (its
/// wardrobe.rs: the Material Studio sets, the stations' parts, the bed's plants, the paint masks).
/// Asked once per model (`load`) and once per part (`look`) when the model is first drawn.
pub trait Wardrobe {
    /// The model this name stands for, as it is drawn (fitted).
    fn load(&mut self, name: &str) -> Result<glb::Model, String>;
    /// What part `part` (its glb material's or node's name) of model `model` wears; `mat` is the
    /// glb's own material for it.
    fn look(&mut self, model: &str, part: &str, mat: &glb::Material) -> Look;
    /// Whether this model is a point light's own body (a burning campfire): it casts nothing into
    /// the lights' shadows (`lamp_cast`), as a burning candle does not.
    fn light_body(&self, _model: &str) -> bool {
        false
    }
}

/// No tables: a model is only what is `insert`ed, and a part wears its glb's own material.
/// Material Studio's preview (matpreview.rs), which dresses its parts itself.
pub struct Bare;

impl Wardrobe for Bare {
    fn load(&mut self, name: &str) -> Result<glb::Model, String> {
        Err(format!("no model {name} (no wardrobe)"))
    }
    fn look(&mut self, model: &str, _part: &str, mat: &glb::Material) -> Look {
        Look::glb(model, mat, None)
    }
}

/// A texture a part wears, before it is on the GPU.
pub enum Tex {
    White,
    Black,
    /// A flat normal.
    Flat,
    /// A file under game/: decoded, mipped (sRGB or data), at most `max` texels a side.
    File { rel: String, srgb: bool, max: u32 },
    /// An image in hand (a glb's own), mipped the same way.
    Image { label: String, image: assets::Image, srgb: bool, max: u32 },
}

impl Tex {
    /// A file under game/ (`rel`), at most `max` a side.
    pub fn file(rel: &str, srgb: bool, max: u32) -> Tex {
        Tex::File { rel: rel.to_string(), srgb, max }
    }
}

/// What a part wears: its uniform (props.wgsl `PropUniform`: the kind in `color.a`), its textures
/// (binding 2 the albedo, 3 the glow or subsurface map, 4-7 normal, ao, roughness, metallic, 8 the
/// paint mask) and how it is drawn.
pub struct Look {
    pub u: ls_rt::material::PropUniform,
    pub albedo: Tex,
    pub glow: Tex,
    /// Normal, ao, roughness, metallic.
    pub maps: [Tex; 4],
    pub mask: Tex,
    /// A clear part (`Kind::Water`): over a copy of the frame, after the opaque.
    pub clear: bool,
    /// The model is drawn late (in no prepass, no shadow): its fragments decide (the pour, a cut).
    pub late: bool,
    /// The pour: its vertex stage moves the metal.
    pub pour: bool,
}

impl Look {
    /// A part wearing its glb's own material: its base colour, and its image (or `albedo`, the
    /// one worn instead: a baked tone) at 2048, nothing else.
    pub fn glb(model: &str, mat: &glb::Material, albedo: Option<Tex>) -> Look {
        let albedo = albedo.unwrap_or_else(|| match &mat.image {
            Some(bytes) => Tex::Image { label: model.to_string(), image: assets::decode_image(bytes, model), srgb: true, max: 2048 },
            None => Tex::White,
        });
        let u = ls_rt::material::PropUniform { color: [mat.base_color[0], mat.base_color[1], mat.base_color[2], 0.0], params: [0.0; 4], ms: [0.0; 4], pbr: [0.0; 4], sss: [0.0; 4], emit: [0.0; 4] };
        Look { u, albedo, glow: Tex::White, maps: Look::NO_MAPS, mask: Tex::Black, clear: false, late: false, pour: false }
    }

    /// What a part that wears no set reads: a flat normal, no occlusion, full roughness, no metal.
    pub const NO_MAPS: [Tex; 4] = [Tex::Flat, Tex::White, Tex::White, Tex::Black];
}

/// A material handed over at runtime (`Props::dress`): its maps on the GPU (None: what a part
/// that wears no such map reads) and the numbers a `WEARS` row would give.
pub struct Dress<'a> {
    pub albedo: &'a wgpu::TextureView,
    pub normal: Option<&'a wgpu::TextureView>,
    pub roughness: Option<&'a wgpu::TextureView>,
    pub metallic: Option<&'a wgpu::TextureView>,
    pub ao: Option<&'a wgpu::TextureView>,
    /// The colour light takes through the body (the translucent kind's map).
    pub subsurface: Option<&'a wgpu::TextureView>,
    /// Some(cut): the albedo's alpha is cut at it (the alpha-cut kind).
    pub cutout: Option<f32>,
    pub uv: [f32; 2],
    pub specular: f32,
    pub porosity: f32,
    /// The body's thickness for the translucent kind (m), where the mesh carries none of its own.
    pub thickness: f32,
    /// The base colour factor the albedo is multiplied by (linear; white = the map as it is): a
    /// tool's material colour (Arbor Studio's tint over its texture, modelpreview.rs).
    pub tint: [f32; 3],
}

/// The props' version for the tracer: only what `rt_placements` and `rt_meshes` read, the
/// model, the 3x4 `from_columns` keeps and whether the entry is a ghost. The first cut hashed all sixteen floats, and m[3] and
/// m[7] are the shader's per-instance params (a forge's glow, the pour's clock), m[11] the
/// late flag and m[15] the ghost's alpha that moves with every aim: a burning smithy or a
/// blueprint on the cursor made the props source dirty every frame, and the scene
/// re-collected, re-pooled and re-bound everything each time (caught in review, phase 72).
fn rt_list_version(models: usize, list: &[(usize, [f32; 16], [f32; 16], PaintBlock)]) -> u64 {
    let mut rows: Vec<[u32; 14]> = list
        .iter()
        .map(|(model, m, _, _)| {
            let cols = [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]], [m[12], m[13], m[14], m[15]]];
            let t = ls_rt::instance::from_columns(cols);
            let mut r = [0u32; 14];
            r[0] = *model as u32;
            r[1] = (m[15] > 0.0) as u32;
            for (o, f) in r[2..].iter_mut().zip(t) {
                *o = f.to_bits();
            }
            r
        })
        .collect();
    rows.sort_unstable();
    ls_rt::scene::version_of(&[&(models as u64).to_le_bytes(), bytemuck::cast_slice(&rows)])
}

/// The placed pieces for the tracer (phase 72): a BLAS a model, its parts the geometries (the
/// pour's left out: ls_rt `MatRecord::prop`), an instance a piece in this frame's list, a
/// blueprint as `prop_ghost` (the raster's alone). The list is rebuilt every frame, so the
/// version is its hash: a piece that did not move changes nothing.
impl crate::rt::RtSource for Props {
    fn rt_name(&self) -> &'static str {
        "props"
    }
    /// Phase 79b: every copy of a prop is DYN's (its rows rest there and never sway: ls_rt
    /// tiers.rs's `the_rest_tiers_are_built_off_the_frame`), so a piece moving (a timber thrown, a log carried) moves DYN alone:
    /// the list is the DYN version, the models the whole and the assets'.
    fn rt_version(&self) -> u64 {
        self.models.len() as u64
    }
    fn rt_dynamic_version(&self) -> u64 {
        rt_list_version(self.models.len(), &self.list)
    }
    fn rt_materials(&self) -> crate::rt::RtMaterials {
        let mut m = crate::rt::RtMaterials::default();
        for p in self.models.iter().flat_map(|md| md.rt_parts.iter()) {
            let k = m.textures.len() as u16;
            // Every part has a record (the pour's an empty one, never hit): a part's record is
            // its index in this list.
            m.records.push(ls_rt::MatRecord::prop(&p.u, std::array::from_fn(|i| Some(k + i as u16))).unwrap_or_else(bytemuck::Zeroable::zeroed));
            m.textures.extend(p.tex.iter().cloned());
        }
        m
    }
    fn rt_meshes<'a>(&'a self, out: &mut Vec<crate::rt::RtMesh<'a>>) {
        let row = ls_rt::tiers::row("prop").unwrap();
        let mut record = 0u32;
        for (k, md) in self.models.iter().enumerate() {
            let mut geoms = Vec::new();
            for (p, rp) in md.parts.iter().zip(&md.rt_parts) {
                if let Some(r) = ls_rt::MatRecord::prop(&rp.u, [None; 6]) {
                    geoms.push(crate::rt::RtGeom { first_index: p.first_index, index_count: p.count, base_vertex: 0, vertex_count: md.vertices, material: record, opaque: row.geometry_opaque(r.flags()) });
                }
                record += 1;
            }
            out.push(crate::rt::RtMesh { key: k as u64, version: 0, vbuf: &md.vbuf, ibuf: &md.ibuf, layout: ls_rt::VertexLayout::Prop, geoms });
        }
    }
    fn rt_placements(&self, _held: &ls_rt::wind::Held, out: &mut Vec<ls_rt::scene::Placement>) {
        let (row, ghost) = (ls_rt::tiers::row("prop").unwrap(), ls_rt::tiers::row("prop_ghost").unwrap());
        for (model, m, _, _) in &self.list {
            let md = &self.models[*model];
            if md.rt_parts.iter().all(|rp| ls_rt::MatRecord::prop(&rp.u, [None; 6]).is_none()) {
                continue;
            }
            let cols = [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]], [m[12], m[13], m[14], m[15]]];
            let inst = ls_rt::scene::Instance::still(*model as u64, ls_rt::instance::from_columns(cols), !md.late, false);
            out.extend(ls_rt::scene::placements(if m[15] > 0.0 { ghost } else { row }, &inst, false, false));
        }
    }
}

#[cfg(test)]
mod tests {
    /// ls_rt's PROP layout is this vertex: the stride, and every attribute the hit fetches at
    /// the offset and size the pipeline reads it.
    #[test]
    fn the_vertex_is_the_layout() {
        let d = ls_rt::VertexLayout::Prop.desc();
        assert_eq!(super::VERT as u32, d.stride);
        let a = super::ATTRS;
        assert_eq!(a.map(|a| a.offset as u32), [0, d.normal.unwrap().offset, d.uv.unwrap().offset, d.colour.unwrap().0.offset]);
        assert_eq!(a.map(|a| a.format.size() as u32), [12, d.normal.unwrap().format.bytes(), d.uv.unwrap().format.bytes(), d.colour.unwrap().0.format.bytes()]);
    }

    /// What the tracer never reads (the params in m[3] and m[7], the late flag in m[11], a
    /// ghost's alpha) leaves the version alone; a move, a model or a ghost appearing changes it.
    #[test]
    fn rt_version_reads_only_what_is_traced() {
        let mut m = [0.0f32; 16];
        (m[0], m[5], m[10], m[12], m[13], m[14]) = (1.0, 1.0, 1.0, 3.0, 2.0, -7.0);
        let v = |l: &[(usize, [f32; 16])]| super::rt_list_version(4, &l.iter().map(|(i, m)| (*i, *m, [0.0; 16], super::BARE)).collect::<Vec<_>>());
        let base = v(&[(1, m)]);
        let mut a = m;
        (a[3], a[7], a[11]) = (0.8, 12.5, 1.0);
        assert_eq!(v(&[(1, a)]), base);
        let mut g = m;
        g[15] = 0.4;
        let g2 = { let mut x = g; x[15] = 0.7; x };
        assert_ne!(v(&[(1, g)]), base);
        assert_eq!(v(&[(1, g)]), v(&[(1, g2)]));
        let mut mv = m;
        mv[12] = 3.5;
        assert_ne!(v(&[(1, mv)]), base);
        assert_ne!(v(&[(2, m)]), base);
        assert_eq!(v(&[(1, m), (2, mv)]), v(&[(2, mv), (1, m)]));
    }
}
