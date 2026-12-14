//! THE GAME'S LAYERS, AS THE FRAME SEES THEM (2026-12-08, the renderer's own crate): the terrain,
//! the water, the plants, the building, the flames, the creatures, the weather's particles and the
//! interface are the game's, and the frame (renderer.rs `frame`) asks them through this trait.
//!
//! ONE HOOK PER PLACE IN THE FRAME where the renderer drew them before the split, called where
//! they were drawn and in the same order, so the game's frame is the frame it was (the before and
//! after shots compared byte for byte: RENDERING.CLAUDE.md "ls_render"). Where the props were
//! drawn between two layers in one pass, the hook is called twice (`after_props`). Every hook
//! does nothing by default: [`NoWorld`] is the props under the sky (Material Studio's preview).

use crate::camera::Camera;
use crate::daylight::Daylight;
use crate::gpu::{Gpu, GpuTimer};
use crate::quality::Graphics;
use crate::renderer::Targets;
use crate::rt::{Reflect, RtSource};
use crate::shaders::Variant;
use crate::shadow::Shadows;
use glam::Mat4;

/// This frame as the layers see it.
pub struct View<'a> {
    pub camera: &'a Camera,
    pub light: &'a Daylight,
    pub time: f32,
    pub render_size: (u32, u32),
    /// The jittered view-projection the frame rasterises with, and the clean one.
    pub view_proj: Mat4,
    pub clean: Mat4,
    /// The weather's wind over the plants (`Globals::wind`).
    pub wind: [f32; 4],
    pub shadows: &'a Shadows,
    /// The cascades are drawn this frame.
    pub shadows_on: bool,
    /// What they draw (ls_rt shadow.rs `SUN_PATHS`): every caster, or the foliage alone while the
    /// split shadow (`--rtsplit=`) traces the solids.
    pub casters: ls_rt::shadow::Casters,
    /// The depth prepass runs, and the camera's plants are culled against the occluders' pyramid.
    pub prepass: bool,
    pub occlude: bool,
    /// The sun's shadow is traced this frame.
    pub traced: bool,
    /// The velocity target is kept (the temporal resolve or frame generation reads it).
    pub keep_velocity: bool,
    /// The GI's probes are on (the Options' row and a world that has them).
    pub gi_on: bool,
    /// The eye's eased submersion (the medium, the shafts' dry share).
    pub submerged: f32,
}

/// What an encoder-level hook draws with.
pub struct Ctx<'a> {
    pub gpu: &'a Gpu,
    pub globals: &'a wgpu::BindGroup,
    pub timer: &'a mut GpuTimer,
    pub targets: &'a Targets,
    /// The occluders' pyramid, as the plants' cull reads it (hiz.rs).
    pub hiz_occ: &'a wgpu::BindGroup,
    pub view: &'a View<'a>,
}

pub trait World {
    /// Every frame, after the frame's targets are (re)made: a layer's views of them (the water's
    /// of the frame behind it, the panes' late copy, the smoke's target). `t.generation` changes
    /// when they are made again.
    fn targets(&mut self, _gpu: &Gpu, _t: &Targets, _render_size: (u32, u32)) {}

    /// The interface: whether it draws frosted glass this frame, the glass's backdrop when it is
    /// made again, its blur, and the interface itself (over the output and over the capture).
    fn wants_glass(&self) -> bool {
        false
    }
    fn set_backdrop(&mut self, _gpu: &Gpu, _view: &wgpu::TextureView) {}
    fn glass_sigma(&self) -> f32 {
        0.0
    }
    fn draw_ui(&self, _pass: &mut wgpu::RenderPass<'_>, _format: wgpu::TextureFormat) {}

    /// The tracer's scene: the layers that cast a raster shadow, before the props and after them.
    fn rt_sources<'a>(&'a self, _after_props: bool, _out: &mut Vec<&'a dyn RtSource>) {}
    /// What the traced reflections are for: a lake, a pane.
    fn reflect(&self) -> Reflect {
        Reflect::default()
    }
    /// The lit shaders' build (lit.rs), every frame.
    fn set_variant(&mut self, _v: Variant) {}
    /// A lake (the sky's horizon and its shafts).
    fn has_water(&self) -> bool {
        false
    }
    /// The GI's probes exist (the Options' row turns them on).
    fn has_gi(&self) -> bool {
        false
    }

    /// This frame's uploads, after the globals and the props'.
    fn prepare(&mut self, _gpu: &Gpu, _v: &View) {}
    /// Compute before the shadows: the plants' cull, the eye's room, the GI's probes.
    fn compute(&mut self, _enc: &mut wgpu::CommandEncoder, _c: &mut Ctx) {}
    /// Cascade `cascade`'s casters, before the props and after them.
    /// `casters`: which of the layer's casters (ls_rt tiers.rs `Caster`) this cascade holds.
    fn draw_shadow(&self, _pass: &mut wgpu::RenderPass<'_>, _cascade: usize, _after_props: bool, _casters: ls_rt::shadow::Casters) {}
    /// What casts into a point light's reach (`origin`, `reach`), each caster `add`ed: a light's
    /// cached shadow faces are drawn again when this changes (lamp_shadow.rs, the shadows row's
    /// ultra). Add exactly what `draw_lamp_shadow` would draw there.
    fn lamp_casters(&self, _origin: glam::Vec3, _reach: f32, _out: &mut crate::lamp_shadow::Casters) {}
    /// This frame's lights whose faces are drawn (origin, reach), in `LampFace::light` order,
    /// after `prepare` and before `compute`: a layer that culls per light makes its lists here.
    fn prepare_lamps(&mut self, _gpu: &Gpu, _lights: &[(glam::Vec3, f32)]) {}
    /// One face of a point light's shadow: the casters in `face.planes` (the frame has bound the
    /// face's view as group 0, the cascades' layout).
    fn draw_lamp_shadow(&self, _pass: &mut wgpu::RenderPass<'_>, _face: &crate::lamp_shadow::LampFace) {}
    /// The depth prepass's occluders (before the pyramid).
    fn draw_occluders(&self, _pass: &mut wgpu::RenderPass<'_>) {}
    /// The camera's plants culled against the pyramid (`writes`: the timer's).
    fn cull_eye(&self, _enc: &mut wgpu::CommandEncoder, _hiz_occ: &wgpu::BindGroup, _writes: Option<wgpu::ComputePassTimestampWrites<'_>>) {}
    /// The rest of the prepass, before the props and after them.
    fn draw_depth(&self, _pass: &mut wgpu::RenderPass<'_>, _after_props: bool, _traced: bool) {}
    /// The scene pass, before the props and after them (the sky is drawn after).
    fn draw_scene(&self, _pass: &mut wgpu::RenderPass<'_>, _prepass: bool, _after_props: bool) {}
    /// The building's indoor map the props read (group 2); None: the renderer's blank.
    fn indoor_bind(&self) -> Option<&wgpu::BindGroup> {
        None
    }
    /// After the scene pass: the smoke's march.
    fn after_scene(&mut self, _enc: &mut wgpu::CommandEncoder, _c: &mut Ctx) {}

    /// Whether the layers' pass over a copy of the frame runs for the world (a lake or a pane).
    fn wants_layers(&self) -> bool {
        false
    }
    /// After the copy, before the layers' pass: the diver's shafts.
    fn before_layers(&mut self, _enc: &mut wgpu::CommandEncoder, _c: &mut Ctx) {}
    /// In the layers' pass, before the props' clear water: the lake.
    fn draw_layers(&self, _pass: &mut wgpu::RenderPass<'_>) {}
    /// The rest of the layers' pass, after the props' clear water: the panes (which may end the
    /// pass to copy the frame again and begin another), the smoke, the flames, the rain. `pass`
    /// is the open pass; it is ended here.
    fn finish_layers(&self, _enc: &mut wgpu::CommandEncoder, _pass: wgpu::RenderPass<'static>, _c: &mut Ctx) {}
    /// Over the finished layers, before the antialiasing: the watering can's drops, the sparks,
    /// the blueprints, the paint's outline.
    fn overlays(&mut self, _enc: &mut wgpu::CommandEncoder, _c: &mut Ctx) {}

    /// Before the frame is submitted, and after.
    fn before_submit(&mut self, _enc: &mut wgpu::CommandEncoder) {}
    fn after_submit(&mut self) {}

    /// The options changed (the plants' reach, the fire's style).
    fn set_graphics(&mut self, _g: &Graphics) {}
    /// The probe server's cut: every history dropped.
    fn rewind(&mut self, _gpu: &Gpu) {}
}

/// No world: the props under the sky.
pub struct NoWorld;

impl World for NoWorld {}
