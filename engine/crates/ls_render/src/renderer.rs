//! The frame: which passes exist, in what order, and what each draws.
//!
//!   cull, shadows, depth, gtao, clouds, scene, smoke, water, taa or upscale or fxaa, sharpen, post, ui:
//!   engine/README.md has the list, and `frame` below is it.
//!
//! What it is drawn at is the options' business: the renderer takes them as one plain
//! [`Graphics`] (quality.rs; settings.rs makes it), never the settings file.
//!
//! Every pass is timed (gpu.rs, `GpuTimer`) and named; nothing is drawn outside one.
//!
//! THE GAME'S LAYERS (the terrain, the water, the plants, the building, the flames, the
//! creatures, the weather, the interface) are drawn through the `World` the frame is handed
//! (world.rs), at the places in this list where they were drawn when they were fields here.

use crate::camera::Camera;
use crate::daylight::Daylight;
use crate::gpu::{Gpu, GpuTimer};
use crate::overlay::Overlay;
use crate::quality::Graphics;
use crate::shaders;
pub use crate::lamp_shadow::Cast;
use crate::shadow::{CASCADES, Shadows};
use crate::world::{Ctx, View, World};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, Mat4, Vec3};

pub const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub const SHOT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// The scene pass's second attachment: how far a pixel's surface moved since the last frame,
/// in screen UV (taa.wgsl). Only what moves on its own writes it (the plants, in the wind; the
/// water's sheet, which has no depth of its own); everything else leaves `VELOCITY_NONE` and
/// is reprojected from its depth.
pub const VELOCITY: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;
pub const VELOCITY_NONE: f64 = 100.0;

/// The scene pass's two colour targets for a pipeline that writes no velocity (the ground, the
/// sky, the flames): the attachment is there, the write mask is empty.
pub fn scene_targets(blend: Option<wgpu::BlendState>) -> [Option<wgpu::ColorTargetState>; 2] {
    [
        Some(wgpu::ColorTargetState { format: HDR, blend, write_mask: wgpu::ColorWrites::ALL }),
        Some(wgpu::ColorTargetState { format: VELOCITY, blend: None, write_mask: wgpu::ColorWrites::empty() }),
    ]
}

/// The same for a pipeline whose fragment shader writes `@location(1)`.
pub fn scene_targets_velocity(blend: Option<wgpu::BlendState>) -> [Option<wgpu::ColorTargetState>; 2] {
    [
        Some(wgpu::ColorTargetState { format: HDR, blend, write_mask: wgpu::ColorWrites::ALL }),
        Some(wgpu::ColorTargetState { format: VELOCITY, blend: None, write_mask: wgpu::ColorWrites::ALL }),
    ]
}

/// Antialiasing, the player's option.
///
/// - `Fxaa` is the Godot project's: one frame, edges found by luma and blurred along.
/// - `Taa` (the default) jitters the projection by a sub-pixel a frame and accumulates the
///   frames: the only one of the three that calms leaves, grass and needles thinner than a pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aa {
    Off,
    Fxaa,
    Taa,
}

impl Aa {
    pub const ALL: [Aa; 3] = [Aa::Off, Aa::Fxaa, Aa::Taa];

    pub fn name(self) -> &'static str {
        match self {
            Aa::Off => "off",
            Aa::Fxaa => "fxaa",
            Aa::Taa => "taa",
        }
    }

    pub fn from_name(s: &str) -> Option<Aa> {
        Aa::ALL.into_iter().find(|a| a.name() == s)
    }
}

/// How many sub-pixel offsets the jitter cycles through at the output size: Halton(2,3), the
/// first eight. Upscaling, every output pixel must be visited: `jitter_count`.
pub const JITTER_COUNT: u32 = 8;

/// The jitter's length for a frame drawn at `render` and shown at `output`: eight per output
/// pixel's worth of render pixel (8 x (output/render)^2, FSR 2's rule), at most 64.
pub fn jitter_count(render: (u32, u32), output: (u32, u32)) -> u32 {
    let k = (output.0 as f32 / render.0 as f32).max(1.0);
    ((JITTER_COUNT as f32 * k * k).ceil() as u32).clamp(JITTER_COUNT, 64)
}

fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

/// Frame `n`'s jitter, in render pixels, each way within (-0.5, 0.5), of a sequence `count` long.
pub fn jitter_px(n: u32, count: u32) -> (f32, f32) {
    let i = n % count + 1;
    (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Globals {
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    pub cam_pos: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_light: [f32; 4],
    pub sun_color: [f32; 4],
    pub ambient: [f32; 4],
    pub zenith: [f32; 4],
    pub horizon: [f32; 4],
    pub haze_near: [f32; 4],
    pub haze_far: [f32; 4],
    pub haze_sun: [f32; 4],
    pub viewport: [f32; 4],
    pub grade: [f32; 4],
    pub shadow_vp: [[f32; 16]; CASCADES],
    pub shadow: [f32; 4],
    pub shadow_far: [f32; 4],
    pub wind: [f32; 4],
    pub points: [[f32; 4]; POINT_SLOTS * 4],
    pub camera: [f32; 4],
    /// Last frame's view-projection, WITHOUT its jitter: where a moving vertex was.
    pub prev_view_proj: [f32; 16],
    /// This frame's (jittered) clip space to last frame's unjittered one, for what stood still.
    pub reproject: [f32; 16],
    /// Last frame's `cam_pos`: the eye and the wind's clock.
    pub prev_eye: [f32; 4],
    /// xy: this frame's jitter in screen UV; z: 1 = the velocity is kept (temporal antialiasing,
    /// or frame generation: the plants write theirs); w: 1 = there is a history to blend with.
    pub taa: [f32; 4],
    /// x: sun_occlusion; y: the lake's storm murk; z: the rain; w: the lightning's light.
    pub weather: [f32; 4],
    /// xy: where the sun ray over the eye pierces the deck on the weather map; z: the dapple.
    pub cloud_shadow: [f32; 4],
    /// The storm's blob: anchor xy, blob, radius.
    pub storm: [f32; 4],
    /// The ground's wetness (ls_wet.gdshaderinc): x `ls_wet`, y `ls_wet_drops`, z `ls_wet_dry`.
    pub wet: [f32; 4],
    /// x: the mip bias of the surfaces that take it; y, z: the mirror's steps and bisections;
    /// w: 1 = the bounce light is on.
    pub quality: [f32; 4],
    /// The finished frame's size: width, height, 1/width, 1/height.
    pub output: [f32; 4],
    /// The toadstool (trip.gd `shader_pair`): strength, its clock.
    pub trip: [f32; 4],
    /// The sun shafts and the lens flare (shafts.rs): the sun's screen UV, the pass's strength
    /// (0: skipped), the dry share.
    pub shafts: [f32; 4],
    /// The cloud shadows (cloud_shadow.rs): 1/span, strength (0: off), the slant.
    pub clouds_map: [f32; 4],
    /// The dawn mist (common.wgsl `mist`): x `ls_mist`, y `ls_mist_base` (the lake's surface).
    pub mist: [f32; 4],
    /// `ls_mist_color`.
    pub mist_color: [f32; 4],
    /// The world square (common.wgsl `world`): x its side (m), y its half. The canopy map and
    /// anything else laid over the whole world read where it is from here (1024 on generators
    /// 1-10, 3072 on the lake).
    pub world: [f32; 4],
    /// THE SKY'S SUN (2026-12-03, the moon): `sun_dir` and `sun_light` are the KEY light (the
    /// moon's at night, daylight.rs `key_dir`); this is the sun's own direction for what means the
    /// sun itself (the haze's lobe, the sky in reflections, the lake's murk, the day's gates).
    /// w: the moon's share of the key light (0 by day, 1 from the sun at -3.5 degrees).
    pub sky_sun: [f32; 4],
    /// The moon for the lake's mirror (common.wgsl `moon_mirror`): its direction and angular
    /// radius; its mean radiance (moon.rs `MoonFrame::mirror`).
    pub moon: [[f32; 4]; 3],
    /// THE POINT LIGHTS' SHADOWS (lamp_shadow.rs, the shadows row's ultra): per light two rows,
    /// its shadow's pinned origin and its first layer + 1 (0: unshadowed), then the faces' far
    /// plane (its reach); written after the layers' `prepare` (`plan_lamps`).
    pub lamps: [[f32; 4]; POINT_SLOTS * 2],
    /// x: 1/the faces' side (0: no light casts this frame, the lit shaders read nothing), y: tan
    /// of half a face's field of view, z: the faces' near plane.
    pub lamp: [f32; 4],
    /// x: how many of the point-light slots this frame fills: the lit shaders' loops stop there.
    pub points_used: [f32; 4],
    /// THE LIGHT UNDER THE TREES (canopy_light.rs `CanopyLight::row`): x the sky's strength per
    /// metre of crown, y the sun's past the cascades (0: off), z, w the heights' encoding.
    pub canopy: [f32; 4],
    /// THE TERRAIN'S HORIZON (horizon.rs `Horizon::row`; `horizon` above is the sky's colour): x the weight of map 1 over map 0, y 1 =
    /// on, z the march's first step (m).
    pub hills: [f32; 4],
    /// THE LIT LAW (lit_law.rs `LitLaw::row`, common.wgsl `ls_compose`): x 1 = the albedo twice
    /// on the direct light (`--albedo2`, the old law), y the direct light's gain.
    pub lit: [f32; 4],
}

/// The frame's point-light slots (common.wgsl `POINT_SLOTS`, the same number): the lit shaders
/// loop over the ones filled (`Globals::points_used`), so an unfilled slot costs nothing.
pub const POINT_SLOTS: usize = 8;

/// One of the frame's point lights (`POINT_SLOTS`): where, its reach, colour times energy, how fast it
/// falls off with distance (Godot's `omni_attenuation`: 2 is the inverse square), and for a
/// light that leaves through an opening the axis it leaves along and the cosine of the
/// opening's half-angle (-2: all round).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub pos: Vec3,
    pub range: f32,
    pub colour: Vec3,
    pub decay: f32,
    pub axis: Vec3,
    pub cone: f32,
    /// The height it reaches down to (m): nothing under it is lit. A light standing in a
    /// building gets its floor's top here, because the point lights cast no shadow and lit the
    /// ground under the deck through the boards (the user's shot of Storberga, 2026-12-08).
    /// `Light::NO_FLOOR` everywhere else. (On the shadows row's ultra the light casts a shadow
    /// and the floor is redundant, and harmless.)
    pub floor: f32,
    /// The room it stands in (ls_build `Building::room_at`; None: lights everything in reach).
    /// While it has no shadow (every shadows level but ultra, or a light that casts none) it
    /// lights only that room's insides (common.wgsl `point_reach`), as the walls would stop it: a
    /// candle in the attic lit the porch roof through the gable wall, and at high a candle lit
    /// the next room through the wall (the user's shots of Storberga, 2026-12-09). Never a light
    /// that moves: carried through a door it would snap from one side to the other.
    pub housed: Option<u32>,
    /// Whether it casts a shadow on the shadows row's ultra, and whether it moves (lamp_shadow.rs).
    pub cast: Cast,
    /// The fixture it burns inside (`lamp_shadow::NO_OWNER` for none): the props pieces stood with
    /// the same owner (`Props::own_last`) cast into every light but this one (a furnace's core,
    /// a forge's coals: their station would shade them whole).
    pub owner: u32,
    /// The size of what glows (m; 0 a point): the inverse square is taken from no nearer than
    /// this (`1 / (d^2 + size^2)`, common.wgsl `point_reach`), as an extended source lights what
    /// is inside its own size. The torch's flame (LANG-58): from a point 10 cm over the bark
    /// roll it lit its own head a hundred times the ground and blew it out to yellow-white.
    pub size: f32,
}

impl Light {
    /// No floor: the light reaches down as far as its range.
    pub const NO_FLOOR: f32 = -1.0e9;

    /// The same light, reaching no lower than `floor`.
    pub fn above(self, floor: f32) -> Light {
        Light { floor, ..self }
    }

    /// The same light, in a room (`housed`).
    pub fn housed(self, housed: Option<u32>) -> Light {
        Light { housed, ..self }
    }

    /// A bulb: all round, falling off by the inverse square (the fires, the torch), standing
    /// still and casting.
    pub fn bulb(pos: Vec3, range: f32, colour: Vec3) -> Light {
        Light { pos, range, colour, decay: 2.0, axis: Vec3::Y, cone: -2.0, floor: Light::NO_FLOOR, housed: None, cast: Cast::Still, owner: crate::lamp_shadow::NO_OWNER, size: 0.0 }
    }

    /// The same light, glowing from a body `size` across (`Light::size`).
    pub fn sized(self, size: f32) -> Light {
        Light { size, ..self }
    }

    /// The same light, carried: its shadow is drawn again every frame (the torch in hand).
    pub fn moving(self) -> Light {
        Light { cast: Cast::Moving, ..self }
    }
}

/// gfx_settings.gd: the player's default grade.
const CONTRAST_GAIN: f32 = 1.07;
const SATURATION_GAIN: f32 = 1.35;
const BRIGHTNESS_GAIN: f32 = 1.18;
/// The grade's white balance (post.wgsl `WARMTH`: red up, blue down, green a touch up, the
/// luminance kept). `--warmth=` is the lever, as in Godot. Godot's gfx_settings.gd WARMTH is
/// 0.04, and the engine matched it until phase 97 (the user, 2026-11-21: "the color grading could
/// be a tad warmer"): 0.055 was the mildest of 0.055 / 0.07 / 0.09 that read clearly warmer on
/// the meadow, the pine floor and the sand at 13:00 and 18:00 in RT off and hybrid (the
/// display-encoded R/B of a frame +6 %, about +250-300 K of white balance; 0.07 about +500 K).
/// A DELIBERATE DEPARTURE from Godot's grade; the sheets are named in docs/rust-engine.md.
pub const WARMTH: f32 = 0.055;

/// The frame's targets at a size (the world's layers read and draw into them: world.rs).
pub struct Targets {
    pub size: (u32, u32),
    /// The finished frame's size. Smaller `size`: the temporal upscaler runs, and the history
    /// and the sharpened image are this size.
    pub out_size: (u32, u32),
    pub hdr: wgpu::TextureView,
    pub hdr_tex: wgpu::Texture,
    /// The scene as it stood before the water: what the water refracts and mirrors.
    pub behind_tex: wgpu::Texture,
    pub behind: wgpu::TextureView,
    /// The window glass's and the props' clear water's view of the same (`scene_copy_bind`).
    /// (The water's own view of it, and the panes' late copy, are the world's: phase 86.)
    pub glass_bind: wgpu::BindGroup,
    pub depth: wgpu::TextureView,
    pub velocity: wgpu::TextureView,
    /// Counts up each time the targets are made: a layer's views of them are made again.
    pub generation: u64,
    post_bind: wgpu::BindGroup,
    /// The antialiased scene, and the post pass's view of it (FXAA on).
    aa: wgpu::TextureView,
    post_bind_aa: wgpu::BindGroup,
    /// Temporal antialiasing's two accumulated frames (made when it is on): each frame reads one
    /// and writes the other. `taa_bind[i]` READS history `i`; `post_bind_history[i]` is
    /// the grade's view of history `i`.
    history: Option<History>,
    /// The occlusion's and the deck's views as the globals name them (kept so the globals can be
    /// made again when the traced shadow's textures are).
    ao_view: wgpu::TextureView,
    deck_view: wgpu::TextureView,
}

struct History {
    views: [wgpu::TextureView; 2],
    taa_bind: [wgpu::BindGroup; 2],
    post_bind: [wgpu::BindGroup; 2],
    /// The sharpening pass's view of history `i`, and its target and the grade's view of that
    /// (made while sharpening is on).
    sharpen: Option<([wgpu::BindGroup; 2], wgpu::TextureView, wgpu::BindGroup)>,
}

pub struct FrameInput<'a> {
    pub camera: &'a Camera,
    pub hour: f32,
    /// The light of this frame and its weather (daylight.rs `Daylight::frame`).
    pub light: &'a Daylight,
    pub time: f32,
    /// Internal render resolution (the scene pass).
    pub render_size: (u32, u32),
    /// Where the finished frame goes: the swapchain's view, or the shot texture's. None: frame
    /// generation is on (phase 85, 105), and the frame goes into its pair, shown by `fg_show`.
    pub output: Option<&'a wgpu::TextureView>,
    pub output_format: wgpu::TextureFormat,
    pub output_size: (u32, u32),
    /// Also write the finished frame here (a screenshot of a windowed frame).
    pub capture: Option<&'a wgpu::TextureView>,
    /// The output and the capture read as raw bytes (their non-sRGB views): where the
    /// interface is drawn, so it blends in display space as Godot's canvas does (ui_gpu.rs).
    pub ui_output: Option<&'a wgpu::TextureView>,
    pub ui_capture: Option<&'a wgpu::TextureView>,
    /// Phase 85, `--fgseq=`: the generated frame also goes here (the shot's format).
    pub fg_capture: Option<&'a wgpu::TextureView>,
}

pub struct Renderer {
    pub timer: GpuTimer,
    /// The occluders' depth pyramid the camera's plants are culled against (hiz.rs).
    hiz: crate::hiz::Hiz,
    pub overlay: Overlay,
    /// The design's frosted glass: the frame graded at half size, blurred at a quarter, behind
    /// the interface's glass chips (glass.rs). Run only on a frame whose interface drew glass.
    pub glass: crate::glass::Glass,
    pub props: crate::props::Props,
    /// What the props' clear water and the world's panes read: the frame before the transparents
    /// and its depth (`scene_copy_layout`).
    pub scene_copy_layout: wgpu::BindGroupLayout,
    /// The props' indoor group in a frame whose world has no building (indoor.rs `blank`).
    indoor_blank: wgpu::BindGroup,
    /// The lake's level (m): the sky's horizon under it and the dawn mist's base (`Globals::mist`).
    pub sea_level: f32,
    /// The targets made so far (`Targets::generation`).
    targets_made: u64,
    pub ao: crate::ao::Ao,
    /// The sky and its cloud deck (sky.rs).
    pub sky: crate::sky::Sky,
    /// `--noprepass`: the scene pass lays its own depth, the A/B lever. THE DEPTH PREPASS IS
    /// ALWAYS ON otherwise (2026-12-04, docs/perf-2026-12.md 4.2). Phase 15 measured it as no
    /// win on the M2 Max and tied it to ambient occlusion; with the Arbor trees' foliage the
    /// scene pass's overdraw made AO OFF the slower frame: forest 22.3 ms GPU without the
    /// prepass against 16.6 with it (2560x1440, AO off both), the player's "faster" switch
    /// costing 2-4 ms.
    pub no_prepass: bool,
    /// `--noocclusion`: the camera's plants are not culled against the occluders (hiz.rs; the A/B).
    pub no_occlusion: bool,
    /// The sun shafts and the lens flare (Godot's `--no-shafts` turns them off).
    pub shafts: bool,
    /// The world square's side (m): the island's field (`Globals::world`).
    pub world: f32,
    /// The grade's white balance (`WARMTH`, `--warmth=`): an override of post.wgsl, so a change
    /// makes the post pipelines again (`set_warmth`).
    warmth: f32,
    /// `--aodbg`: every opaque surface draws its occlusion as grey.
    pub ao_debug: bool,
    /// THE LIT LAW's levers (`--albedo2`, `--litgain=`, `--litexp=`; lit_law.rs).
    pub lit_law: crate::lit_law::LitLaw,
    /// THE EYE'S ADAPTATION (exposure.rs): metered each frame before the grade.
    pub exposure: crate::exposure::Exposure,
    /// The toadstool's strength and clock (trip.gd `shader_pair`), for the grade.
    pub trip: [f32; 2],
    /// Antialiasing (the player's option; `--aa=`). Change it through `set_aa`.
    aa: Aa,
    fxaa_pipeline: wgpu::RenderPipeline,
    taa_pipeline: wgpu::RenderPipeline,
    upscale_pipeline: wgpu::RenderPipeline,
    taa_layout: wgpu::BindGroupLayout,
    rcas_pipeline: wgpu::RenderPipeline,
    sharp_buf: wgpu::Buffer,
    sharp_bind: wgpu::BindGroup,
    /// The options, as numbers (quality.rs). Change them through `set_graphics`.
    graphics: Graphics,
    /// The screen-space subsurface blur (sss.rs): its targets only while effects is High and a
    /// translucent piece has been on screen.
    sss: crate::sss::Sss,
    /// `--shadowres=`: every tier's cascades at this size.
    shadow_res: Option<u32>,
    /// SDFGI's probes, as the frame reads them (globals binding 8), and what updates them once a
    /// world is built (gi.rs).
    pub gi_field: crate::gi_field::Field,
    /// Frames drawn: the jitter's index, and which history is read.
    frame_no: u32,
    /// The history holds last frame's image (false on the first frame, after a resize, after
    /// the option changed).
    history_valid: bool,
    /// Last frame's unjittered view-projection and `cam_pos`.
    prev: Option<(DMat4, [f32; 4])>,
    /// The eye's forward last frame (a cut: ls_rt wind.rs `is_cut`).
    prev_fwd: Option<Vec3>,
    /// `--water=nomirror,flat`: the A/B levers for the water's two dear parts.
    pub water_levers: (bool, bool),
    /// The eye's eased submersion (main.rs eases it as daylight_frame.gd `submerged_ease`): the
    /// medium, the surface from below and the dry share of the sun shafts.
    pub submerged: f32,
    /// This frame's point lights, at most four.
    pub lights: Vec<Light>,
    pub shadows: Shadows,
    /// The point lights' shadows (lamp_shadow.rs): made while the shadows tier asks for them
    /// (ultra), dropped otherwise; the globals name `lamp_blank` then.
    lamps: Option<crate::lamp_shadow::LampShadows>,
    lamp_blank: wgpu::TextureView,
    /// The light under the trees (canopy_light.rs): the game's map, or a blank (`set_canopy_light`).
    canopy_light: crate::canopy_light::CanopyLight,
    /// The blank one, for a picture drawn away from the world (`studio_globals`).
    canopy_blank: crate::canopy_light::CanopyLight,
    /// The terrain's horizon toward the key light (horizon.rs): the game's, or a blank.
    horizon: crate::horizon::Horizon,
    horizon_blank: crate::horizon::Horizon,
    pub globals_buf: wgpu::Buffer,
    pub globals_layout: wgpu::BindGroupLayout,
    globals_bind: wgpu::BindGroup,
    targets: Option<Targets>,
    post_layout: wgpu::BindGroupLayout,
    post_shader: wgpu::ShaderModule,
    post: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    /// The shafts' half-resolution bright pass (shafts.rs), the post pass's third group.
    shaft_mask: crate::shafts::Mask,
    /// The last frame's graded-scene source (the post pass's second group): what [`Renderer::regrade`]
    /// grades again into a still with no interface (the world screen's picture of a save).
    last_post: Option<wgpu::BindGroup>,
    /// The recorder's crop of the grade: its crop, its format, its pipeline (`warm_crop`).
    /// The crops' grades, a few kept (the recorder's and photo mode's may run together: one slot
    /// would compile a pipeline every frame between them).
    post_crop: Vec<([f32; 4], wgpu::TextureFormat, wgpu::RenderPipeline)>,
    /// PHOTO MODE'S EXPOSURE (docs/capture.md §4.4): stops on top of the auto exposure, 0 in play.
    pub exposure_stops: f32,
    /// The cloud shadows' map (cloud_shadow.rs).
    pub clouds: crate::cloud_shadow::CloudShadows,
    linear: wgpu::Sampler,
    /// The tracer (rt/, phases 72-75): `None` unless a debug view (`--rtview=`) or the Options'
    /// ray tracing row (phase 75: the traced sun shadow) asks for it, and then its structures
    /// are built on the first frame. Nothing of the raster frame changes when it is `None`.
    pub rt: Option<crate::rt::Tracer>,
    /// What the run asked the tracer for (rt/mod.rs `Request`: debug views, the sun's cone, the
    /// shadow's scale). The tracer is made when a debug view or the Options' ray tracing row
    /// asks for it (`set_graphics`), and dropped when neither does.
    pub rt_req: crate::rt::Request,
    /// The hybrid shadow's scale following its cost (shadow_budget.rs, the reeds' fix).
    shadow_budget: crate::shadow_budget::Governor,
    /// The globals' binding 11 while nothing is traced: a 1x1 texture (common.wgsl reads it only
    /// when `shadow.w` says traced).
    rt_blank: wgpu::TextureView,
    /// The globals' binding 12 while the reflections are not traced (phase 76): a 1x1 of zeros,
    /// "no kind", so every reader keeps its own mirror.
    rt_blank_reflect: wgpu::TextureView,
    /// The globals by which of the shadow's and the reflections' two textures they name at 11
    /// and 12 (None: the blank), made when first asked for and dropped with the textures: the
    /// frame binds the pair it writes this frame, each kernel one that does not name its own
    /// storage target (a texture may not be both in one dispatch; rt/shadow.rs, rt/reflect.rs).
    globals_sets: Vec<(GlobalsKey, wgpu::BindGroup)>,
    /// This frame's globals for the shadow's kernel and the reflections' (`prepare_tracer`).
    rt_binds: Option<(wgpu::BindGroup, wgpu::BindGroup)>,
    /// Whether the reflections were traced last frame (a line when it changes).
    rt_was_reflected: bool,
    /// The traced shadow was drawn last frame (the cascades' state changes with it).
    rt_was_traced: bool,
    /// Phase 85, 105: frame generation's textures and passes (framegen.rs), made with the first
    /// frame that generates and kept (a few textures at the window's size) while the row is on.
    fg: Option<crate::framegen::FrameGen>,
    /// `--fgt=` and `--fgdebug=` for it.
    pub fg_levers: (f32, ls_rt::framegen::Debug),
    /// Whether it stands aside because the renderer keeps up with the screen (ls_rt framegen.rs
    /// `Aside`, its trials included; `--fgpass=0` never does), with the screen's refresh in ms.
    pub fg_aside: ls_rt::framegen::Aside,
    pub fg_pass: bool,
    pub refresh_ms: f32,
    /// `--fggap=FROM,TO`: the renderer's frames FROM..TO stand aside as if the GPU kept up (the
    /// probe of generation coming back: the first frame after the gap must make nothing).
    pub fg_gap: Option<(u32, u32)>,
    /// `--fgvel=0`: the motion pass ignores the velocity target (the eye's motion alone, as
    /// Godot's raster frame generation had): the A/B of what the velocity is worth in the crowns.
    pub fg_velocity: bool,
}

/// Which traced textures a globals bind group names at 11 (the shadow's) and 12 (the
/// reflections'): the index of one of their two, or None for the blank.
type GlobalsKey = (Option<usize>, Option<usize>);

/// A pass of the depth prepass over `depth` (renderer `frame`: the occluders, then the rest).
fn depth_pass<'e>(enc: &'e mut wgpu::CommandEncoder, depth: &'e wgpu::TextureView, load: wgpu::LoadOp<f32>, writes: Option<wgpu::RenderPassTimestampWrites<'e>>) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: depth, depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
        timestamp_writes: writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// The depth state every opaque pipeline uses: reverse-Z, so nearer is GREATER.
pub fn depth_state(write: bool, compare: wgpu::CompareFunction) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH,
        depth_write_enabled: Some(write),
        depth_compare: Some(compare),
        stencil: Default::default(),
        bias: Default::default(),
    }
}

impl Renderer {
    /// `wardrobe`: what the props' models are and wear (the game's tables; `props::Bare`: none).
    /// How many point lights this frame may light with (the shadows row's `lights`; 4 with the
    /// sun's shadow off).
    pub fn point_slots(&self) -> usize {
        self.graphics.shadows.map_or(crate::quality::BASE_LIGHTS, |t| t.lights).min(POINT_SLOTS)
    }

    pub fn new(gpu: &Gpu, graphics: Graphics, shadow_res: Option<u32>, wardrobe: Box<dyn crate::props::Wardrobe>) -> Renderer {
        ls_prof::scope!("renderer init");
        let d = &gpu.device;
        let globals_buf = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        const FRAGMENT_COMPUTE: wgpu::ShaderStages = wgpu::ShaderStages::FRAGMENT.union(wgpu::ShaderStages::COMPUTE);
        let globals_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                // The sun's shadow cascades ride with the globals: every lit shader reads them.
                // (the compute stage too since 2026-12-11: the split shadow's kernel skips its ray
                // where the foliage's cascades already shade wholly, pt_shadow.wgsl `split_trace`)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: FRAGMENT_COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false },
                    count: None,
                },
                // (the compute stage too: the reflections' kernel lights a mirrored hit with common.wgsl's
                // `point_lights`, whose lamp shadows compare through it and binding 13 since
                // 2026-12-08; FRAGMENT alone failed the kernel's pipeline with ray tracing on)
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison), count: None },
                // The frame's ambient occlusion (ao.rs), read by every opaque material at its own pixel.
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // Bindings 4-10 are read by the reflections' kernel too (phase 76: the hit is lit
                // as the raster lights it, the clouds' dapple and shadow, the deck, the GI's fill).
                // The weather map (the cloud dapple), the cloud deck (the sky and the lake's
                // mirror read it) and their samplers (sky.rs).
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 5, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                wgpu::BindGroupLayoutEntry { binding: 6, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 7, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
                // SDFGI's probes (gi.rs): every lit surface's fill while the GI option is on.
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                // ... and as the frame reads them: a filtered 3D texture (gi.rs `Field`).
                wgpu::BindGroupLayoutEntry { binding: 9, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D3, multisampled: false }, count: None },
                // The cloud shadows' map (cloud_shadow.rs), read through the repeating sampler.
                wgpu::BindGroupLayoutEntry { binding: 10, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // The traced sun shadow (phase 75, rt/shadow.rs): read with textureLoad.
                wgpu::BindGroupLayoutEntry { binding: 11, visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // The traced reflections (phase 76, rt/reflect.rs): words of halves, textureLoad.
                wgpu::BindGroupLayoutEntry { binding: 12, visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Uint, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // The point lights' shadow faces (lamp_shadow.rs; a blank unless the shadows row is
                // ultra), read through the cascades' comparison sampler.
                wgpu::BindGroupLayoutEntry { binding: 13, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
                // The canopy over the world square (canopy_light.rs), read by `ambient_at` and the
                // cascades' far end through the clamped linear sampler (binding 7); the
                // reflections' kernel lights its hits through `ambient_at` too.
                wgpu::BindGroupLayoutEntry { binding: 14, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                // The terrain's two horizon maps (horizon.rs), read by the cascades' `terrain_sun`.
                wgpu::BindGroupLayoutEntry { binding: 15, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 16, visibility: FRAGMENT_COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let gi_field = crate::gi_field::Field::new(gpu);
        // `--shadowres=` overrides the tier's size; with shadows off the cascades still exist
        // (the globals name them), at the medium tier, undrawn.
        let tier = graphics.shadows.unwrap_or(crate::quality::ShadowTier { cascades: 2, res: 2048, distance: 130.0, lamps: 0, lights: crate::quality::BASE_LIGHTS });
        let shadows = Shadows::new(gpu, crate::quality::ShadowTier { res: shadow_res.unwrap_or(tier.res), ..tier });
        let ao = crate::ao::Ao::new(gpu);
        let sky = crate::sky::Sky::new(gpu, &globals_layout);
        let clouds = crate::cloud_shadow::CloudShadows::new(gpu, sky.deck_layout());
        let rt_blank = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("rt shadow blank"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::rt::shadow::FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        // wgpu zero-initialises a texture: all four words 0, "no kind".
        let rt_blank_reflect = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("rt reflect blank"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::rt::reflect::FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let lamp_blank = crate::lamp_shadow::LampShadows::blank(gpu);
        let canopy_light = crate::canopy_light::CanopyLight::blank(gpu);
        let canopy_blank = crate::canopy_light::CanopyLight::blank(gpu);
        let horizon = crate::horizon::Horizon::blank(gpu);
        let horizon_blank = crate::horizon::Horizon::blank(gpu);
        let lamps = graphics.shadows.filter(|t| t.lamps > 0).map(|t| crate::lamp_shadow::LampShadows::new(gpu, &shadows.layout, t.lamps));
        let globals_bind = Self::make_globals_bind(gpu, &globals_layout, &globals_buf, &shadows, &ao.blank, &sky, &sky.blank, &gi_field, &clouds.view, (&rt_blank, &rt_blank_reflect), lamps.as_ref().map_or(&lamp_blank, |l| &l.array_view), &canopy_light.view, &horizon.views);
        let post_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // (the compute stage too since 2026-12-11: the split shadow's kernel skips its ray
                // where the foliage's cascades already shade wholly, pt_shadow.wgsl `split_trace`)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: FRAGMENT_COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let post_shader = shaders::module(d, "post.wgsl");
        let exposure = crate::exposure::Exposure::new(gpu);
        let fxaa_pipeline = {
            let shader = shaders::module(d, "fxaa.wgsl");
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("fxaa"), bind_group_layouts: &[Some(&globals_layout), Some(&post_layout)], immediate_size: 0 });
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("fxaa"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(HDR.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        // The temporal resolve: this frame, the history, the velocity, the depth.
        let fr = wgpu::ShaderStages::FRAGMENT;
        let tex = |binding, filterable| wgpu::BindGroupLayoutEntry { binding, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None };
        let taa_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("taa"),
            entries: &[
                tex(0, false),
                tex(1, true),
                tex(2, false),
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 4, visibility: fr, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        });
        let taa_pipeline = {
            let shader = shaders::module(d, "taa.wgsl");
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("taa"), bind_group_layouts: &[Some(&globals_layout), Some(&taa_layout)], immediate_size: 0 });
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("taa"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(HDR.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        // The temporal upscaler: the same inputs as the resolve, at the output size.
        let upscale_pipeline = {
            let shader = shaders::module(d, "upscale.wgsl");
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("upscale"), bind_group_layouts: &[Some(&globals_layout), Some(&taa_layout)], immediate_size: 0 });
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("upscale"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(HDR.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        // Sharpening (RCAS): the resolved image and its sampler (the post pass's layout), and
        // the sharpness.
        let sharp_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sharpen"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None }],
        });
        let sharp_buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("sharpen"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let sharp_bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("sharpen"), layout: &sharp_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: sharp_buf.as_entire_binding() }] });
        let rcas_pipeline = {
            let shader = shaders::module(d, "rcas.wgsl");
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sharpen"), bind_group_layouts: &[Some(&globals_layout), Some(&post_layout), Some(&sharp_layout)], immediate_size: 0 });
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("sharpen"),
                layout: Some(&pl),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some("fs"), compilation_options: Default::default(), targets: &[Some(HDR.into())] }),
                multiview_mask: None,
                cache: None,
            })
        };
        let linear = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear clamp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shaft_mask = crate::shafts::Mask::new(gpu, &globals_layout, &post_layout, &post_shader);
        // The props' clear water reads the frame through the panes' own layout (props.rs `draw_water`).
        let scene_copy_layout = scene_copy_layout(d);
        let props = crate::props::Props::new(gpu, &globals_layout, &shadows, &scene_copy_layout, wardrobe);
        let indoor_blank = crate::indoor::blank(gpu, &crate::indoor::layout(d));
        Renderer {
            shaft_mask,
            clouds,
            timer: GpuTimer::new(gpu),
            hiz: crate::hiz::Hiz::new(gpu),
            overlay: Overlay::new(gpu),
            glass: crate::glass::Glass::new(gpu),
            props,
            scene_copy_layout,
            indoor_blank,
            sea_level: 0.0,
            targets_made: 0,
            ao,
            sky,
            no_prepass: false,
            no_occlusion: false,
            shafts: true,
            world: 1024.0,
            warmth: WARMTH,
            ao_debug: false,
            lit_law: crate::lit_law::LitLaw::default(),
            exposure,
            trip: [0.0; 2],
            aa: Aa::Taa,
            fxaa_pipeline,
            taa_pipeline,
            upscale_pipeline,
            taa_layout,
            rcas_pipeline,
            sharp_buf,
            sharp_bind,
            sss: crate::sss::Sss::new(gpu),
            graphics,
            shadow_res,
            gi_field,
            frame_no: 0,
            history_valid: false,
            prev: None,
            prev_fwd: None,
            water_levers: (false, false),
            submerged: 0.0,
            lights: Vec::new(),
            shadows,
            lamps,
            lamp_blank,
            canopy_light,
            canopy_blank,
            horizon,
            horizon_blank,
            globals_buf,
            globals_layout,
            globals_bind,
            targets: None,
            post_layout,
            post_shader,
            post: Vec::new(),
            last_post: None,
            post_crop: Vec::new(),
            exposure_stops: 0.0,
            linear,
            rt: None,
            rt_req: Default::default(),
            shadow_budget: Default::default(),
            rt_blank,
            rt_blank_reflect,
            globals_sets: Vec::new(),
            rt_binds: None,
            rt_was_traced: false,
            fg: None,
            fg_levers: (ls_rt::framegen::T_EVEN, ls_rt::framegen::Debug::Off),
            fg_aside: ls_rt::framegen::Aside::default(),
            fg_pass: true,
            // winit reports 0 on some screens (jupiter's Sunshine display): 60 Hz then.
            refresh_ms: 1000.0 / 60.0,
            fg_gap: None,
            fg_velocity: true,
            rt_was_reflected: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn make_globals_bind(gpu: &Gpu, layout: &wgpu::BindGroupLayout, buf: &wgpu::Buffer, shadows: &Shadows, ao: &wgpu::TextureView, sky: &crate::sky::Sky, deck: &wgpu::TextureView, gi_field: &crate::gi_field::Field, clouds: &wgpu::TextureView, rt: (&wgpu::TextureView, &wgpu::TextureView), lamps: &wgpu::TextureView, canopy: &wgpu::TextureView, horizon: &[wgpu::TextureView; 2]) -> wgpu::BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&shadows.array_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&shadows.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(ao) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&sky.weather_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&sky.repeat) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(deck) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&sky.clamp) },
                wgpu::BindGroupEntry { binding: 8, resource: gi_field.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&gi_field.view) },
                wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(clouds) },
                wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(rt.0) },
                wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(rt.1) },
                wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(lamps) },
                wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(canopy) },
                wgpu::BindGroupEntry { binding: 15, resource: wgpu::BindingResource::TextureView(&horizon[0]) },
                wgpu::BindGroupEntry { binding: 16, resource: wgpu::BindingResource::TextureView(&horizon[1]) },
            ],
        })
    }

    /// A globals bind group of its own for a picture drawn away from the frame (thumbs.rs, the
    /// building parts' studio): `g`'s uniform in a buffer of its own, every texture the blank
    /// one where there is a blank (no occlusion, no cloud deck, nothing traced), the shadow map
    /// and the GI's as they are (the uniform turns them off: `shadow.w` 0, `quality.w` 0).
    /// The world's canopy (canopy_light.rs), from the next frame: the globals name its texture, so
    /// they are made again with the targets.
    pub fn set_canopy_light(&mut self, c: crate::canopy_light::CanopyLight) {
        self.canopy_light = c;
        self.targets = None;
        self.globals_sets.clear();
    }

    /// The canopy in place: a felled tree rewrites its texels (`CanopyLight::write`), and a lever
    /// its strengths, with no new bind group.
    pub fn canopy_light_mut(&mut self) -> &mut crate::canopy_light::CanopyLight {
        &mut self.canopy_light
    }

    /// The world's terrain horizon (horizon.rs), from the next frame (the globals name its maps).
    pub fn set_horizon(&mut self, h: crate::horizon::Horizon) {
        self.horizon = h;
        self.targets = None;
        self.globals_sets.clear();
    }

    /// The horizon in place: its look each frame and the ground's edits.
    pub fn horizon_mut(&mut self) -> &mut crate::horizon::Horizon {
        &mut self.horizon
    }

    pub fn studio_globals(&self, gpu: &Gpu, g: &Globals) -> wgpu::BindGroup {
        use wgpu::util::DeviceExt;
        let buf = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("studio globals"), contents: bytemuck::bytes_of(g), usage: wgpu::BufferUsages::UNIFORM });
        Self::make_globals_bind(gpu, &self.globals_layout, &buf, &self.shadows, &self.ao.blank, &self.sky, &self.sky.blank, &self.gi_field, &self.clouds.view, (&self.rt_blank, &self.rt_blank_reflect), &self.lamp_blank, &self.canopy_blank.view, &self.horizon_blank.views)
    }

    /// The probe server's CUT (serve.rs): every history the frame keeps is dropped, so the next
    /// frame starts as a new world's first frame does. The frame's targets are made again (the
    /// temporal antialiasing's history), the jitter sequence and the tracer's seed start over,
    /// the shadow governor, the cloud shadows' map and the GI probes start afresh.
    pub fn rewind(&mut self, gpu: &Gpu, world: &mut dyn World) {
        self.targets = None;
        self.globals_sets.clear();
        self.history_valid = false;
        self.prev = None;
        self.prev_fwd = None;
        self.frame_no = 0;
        self.rt_was_reflected = false;
        self.rt_was_traced = false;
        self.fg = None;
        self.fg_aside = ls_rt::framegen::Aside::default();
        self.shadow_budget.reset();
        self.clouds.redraw();
        if let Some(l) = &mut self.lamps {
            l.cache.clear();
        }
        world.rewind(gpu);
        if let Some(rt) = &mut self.rt {
            rt.rewind();
            // The governed shadow back at the machine's scale, where a new tracer makes it.
            if let Some(base) = rt.shadow_base() {
                if rt.shadow.as_ref().is_some_and(|s| s.scale != base) {
                    rt.shadow = rt.shadow.take().map(|s| s.rescaled(base));
                }
            }
        }
    }

    /// The tracer dropped: the next `set_graphics` makes it again from `rt_req`.
    pub fn drop_tracer(&mut self) {
        self.rt = None;
        self.targets = None;
        self.globals_sets.clear();
    }

    /// The player's ambient occlusion setting. Takes effect on the next frame (the frame's
    /// targets are rebuilt: the occlusion's resolution is the setting's).
    pub fn set_ao(&mut self, q: crate::ao::Quality) {
        if self.ao.quality != q {
            self.ao.quality = q;
            self.targets = None;
        }
    }

    /// The player's antialiasing setting. The frame's targets are rebuilt (the history exists
    /// only while temporal antialiasing is on), so it starts without one.
    pub fn set_aa(&mut self, aa: Aa) {
        if self.aa != aa {
            self.aa = aa;
            self.targets = None;
        }
    }

    /// The options the renderer honours live (quality.rs). What a change needs is done here:
    /// the shadow cascades rebuilt for a new tier, the frame's targets for a new sharpening,
    /// the plants' reach handed to the cull, the fire's style to the flames.
    pub fn set_graphics(&mut self, gpu: &Gpu, g: Graphics, world: &mut dyn World) {
        if let Some(t) = g.shadows {
            let t = crate::quality::ShadowTier { res: self.shadow_res.unwrap_or(t.res), ..t };
            if !self.shadows.is(t) {
                self.shadows.retier(gpu, t);
                // The globals name the cascades' texture: made again with the targets.
                self.targets = None;
            }
        }
        // The point lights' faces: made for a tier that casts (or a new face size), dropped
        // otherwise; the globals name them, so they are made again with the targets.
        let lamps = g.shadows.map_or(0, |t| t.lamps);
        if lamps != self.lamps.as_ref().map_or(0, |l| l.res) {
            self.lamps = (lamps > 0).then(|| crate::lamp_shadow::LampShadows::new(gpu, &self.shadows.layout, lamps));
            self.targets = None;
            self.globals_sets.clear();
        }
        if g.sharpen.is_some() != self.graphics.sharpen.is_some() {
            self.targets = None;
        }
        world.set_graphics(&g);
        self.clouds.set_level(g.cloud_shadows);
        self.set_tracing(gpu, &g);
        // Frame generation's textures go with its row (made again by the first frame that
        // generates; its pair starts with no A then).
        if !g.frame_gen {
            self.fg = None;
            self.fg_aside = ls_rt::framegen::Aside::default();
        }
        if !g.sss {
            self.sss.release();
        }
        self.graphics = g;
    }

    /// The tracer, made when a debug view (`--rtview=`) or the Options' ray tracing row asks for
    /// it and dropped when neither does (its structures go with it: the next one builds them
    /// again). A machine that does not trace keeps the raster frame, whatever the row says.
    fn set_tracing(&mut self, gpu: &Gpu, g: &Graphics) {
        use crate::quality::RayTracing;
        let level = g.ray_tracing;
        let want = level != RayTracing::Off || self.rt_req.debugs();
        let wind = self.rt_req.wind && (level != RayTracing::Off || self.rt_req.debugs());
        if self.rt.as_ref().is_some_and(|r| r.scene.wind_on != wind) {
            self.rt = None;
            self.targets = None;
        }
        if want && self.rt.is_none() && gpu.rt.offered() {
            let req = crate::rt::Request { wind, ..self.rt_req };
            self.rt = crate::rt::Tracer::new(gpu, req);
            // A debug view writes over the HDR target by a copy: the targets take COPY_DST.
            self.targets = None;
        } else if !want && self.rt.is_some() {
            self.rt = None;
            self.targets = None;
        }
        if let Some(rt) = &mut self.rt {
            let before = (rt.hybrid(), rt.shadow.as_ref().map(|s| s.scale), rt.split_level());
            rt.set_level(gpu, level, g.traced_shadows);
            if before != (rt.hybrid(), rt.shadow.as_ref().map(|s| s.scale), rt.split_level()) {
                // The globals are made again: naming the blanks, or the traced textures.
                self.targets = None;
                self.globals_sets.clear();
            }
        }
    }

    /// The hybrid shadow's resolution follows what its pass cost (shadow_budget.rs): a machine
    /// tracing the sun's shadow (one with the hardware: ls_rt shadow.rs `HYBRID_SUN`), no
    /// `--rtshadowscale=` or `--rthard=` pinning it (the hard experiment must never leave the
    /// full scale). A new rung is the shadow rescaled
    /// (rt/shadow.rs `rescaled`, phase 79b: its textures and the globals naming them are made
    /// again by `ensure`, its kernel kept); the Options making it again at the machine's scale
    /// starts the governor afresh.
    fn govern_shadow(budget: &mut crate::shadow_budget::Governor, rt: &mut crate::rt::Tracer) {
        let (Some(s), Some(base)) = (&rt.shadow, rt.shadow_base()) else { return };
        if rt.shadow_pinned() {
            return;
        }
        if s.scale == base && budget.factor() != 1.0 {
            budget.reset();
        }
        if budget.step(crate::shadow_budget::last_gpu_ms("rt shadow")) {
            let scale = base * budget.factor();
            println!("RT SHADOW governed: scale {scale:.3} (the pass over {} ms: shadow_budget.rs)", crate::shadow_budget::BUDGET_MS);
            ls_prof::count("event rt shadow rescale", 1.0);
            rt.shadow = rt.shadow.take().map(|s| s.rescaled(scale));
        }
    }

    /// Hand the tracer this frame's scene and wind, and make ready what the traced passes need:
    /// the shadow's and the reflections' textures at this render size and the globals naming
    /// them (the frame's: the textures written this frame; each kernel's: not its own target).
    /// Returns (the sun's shadow is traced this frame, the reflections are): `want`, the sun is
    /// up and the row says hybrid; the reflections whenever the row has them and there is a lake
    /// or a pane; both only once the structures are built.
    fn prepare_tracer(&mut self, gpu: &Gpu, f: &FrameInput, wind: &[f32; 4], want: bool, world: &dyn World) -> (bool, bool) {
        self.rt_binds = None;
        let reflect = world.reflect();
        let Some(rt) = &mut self.rt else { return (false, false) };
        let want_reflect = rt.reflect.is_some() && reflect.any();
        if want {
            Self::govern_shadow(&mut self.shadow_budget, rt);
        }
        let mut remade = false;
        if want {
            remade |= rt.shadow.as_mut().is_some_and(|s| s.ensure(gpu, f.render_size));
        }
        if want_reflect {
            remade |= rt.reflect.as_mut().is_some_and(|r| r.ensure(gpu, f.render_size));
        }
        if remade {
            self.globals_sets.clear();
        }
        // Every drawer that casts a raster shadow hands its part of the scene (rt/source.rs).
        let mut sources: Vec<&dyn crate::rt::RtSource> = Vec::new();
        world.rt_sources(false, &mut sources);
        sources.push(&self.props);
        world.rt_sources(true, &mut sources);
        // The raster's wind this frame (wind.wgsl's `eye_time` and `wind`), which the WIND
        // tier sways its plants by.
        let now = ls_rt::wind::Now { eye: f.camera.pos.to_array(), clock: f.time, scale: wind[0], strength: wind[1] };
        rt.prepare(gpu, &sources, &now, want, if want_reflect { reflect } else { Default::default() });
        let ready = rt.ready();
        let (traced, reflected) = (want && ready, want_reflect && ready);
        let ws = rt.shadow.as_ref().filter(|_| traced).map(|s| s.write);
        let wr = rt.reflect.as_ref().filter(|_| reflected).map(|r| r.write);
        if let Some(b) = self.globals_for(gpu, (ws, wr)) {
            self.globals_bind = b;
        }
        if traced || reflected {
            let shadow_kernel = self.globals_for(gpu, (ws.map(|w| w ^ 1), wr));
            let reflect_kernel = self.globals_for(gpu, (ws, None));
            self.rt_binds = shadow_kernel.zip(reflect_kernel);
        }
        if traced != self.rt_was_traced {
            self.rt_was_traced = traced;
            println!("RT the sun's shadow: {}", if traced { "traced" } else { "the cascades" });
        }
        if reflected != self.rt_was_reflected {
            self.rt_was_reflected = reflected;
            println!("RT the reflections: {}", if reflected { "traced" } else { "the raster's" });
        }
        (traced, reflected)
    }

    /// The globals naming these traced textures (made the first time, kept until the textures or
    /// the targets are made again). None before the targets exist.
    fn globals_for(&mut self, gpu: &Gpu, key: GlobalsKey) -> Option<wgpu::BindGroup> {
        if let Some((_, b)) = self.globals_sets.iter().find(|(k, _)| *k == key) {
            return Some(b.clone());
        }
        let t = self.targets.as_ref()?;
        let shadow = match key.0 {
            Some(i) => self.rt.as_ref()?.shadow.as_ref()?.view(i)?,
            None => &self.rt_blank,
        };
        let reflect = match key.1 {
            Some(i) => self.rt.as_ref()?.reflect.as_ref()?.view(i)?,
            None => &self.rt_blank_reflect,
        };
        ls_prof::count("event globals", 1.0);
        let b = Self::make_globals_bind(gpu, &self.globals_layout, &self.globals_buf, &self.shadows, &t.ao_view, &self.sky, &t.deck_view, &self.gi_field, &self.clouds.view, (shadow, reflect), self.lamps.as_ref().map_or(&self.lamp_blank, |l| &l.array_view), &self.canopy_light.view, &self.horizon.views);
        self.globals_sets.push((key, b.clone()));
        Some(b)
    }

    /// The lit shaders' build (lit.rs, shaders.rs `Variant`): the traced one while the row has the
    /// traced shadow (it reads the cascades, or none, on a frame that does not trace: night), the
    /// raster one otherwise, so with ray tracing off the frame runs the code it ran before phase
    /// 75. Every frame: a drawer made later (a world loaded, the first smoke) takes the row too.
    fn route_lit_variant(&mut self, world: &mut dyn World) {
        let v = crate::shaders::Variant { traced: self.rt.as_ref().is_some_and(|r| r.hybrid()) };
        self.props.set_variant(v);
        world.set_variant(v);
    }

    /// Whether the sun's shadow is traced this frame: the row asks, the tracer exists and the
    /// sun is up (the cascades' own test).
    fn traces_sun(&self, sun_y: f32) -> bool {
        self.rt.as_ref().is_some_and(|r| r.shadow.is_some()) && self.shadows.enabled && sun_y > 0.02
    }

    /// The size the world is drawn at for an output of `output` pixels on a window of scale
    /// factor `dpi` (the render resolution and the upscaler's preset).
    pub fn render_size(&self, output: (u32, u32), dpi: f32) -> (u32, u32) {
        self.graphics.render.size(output, dpi)
    }

    fn ensure_targets(&mut self, gpu: &Gpu, size: (u32, u32), out_size: (u32, u32)) {
        if self.targets.as_ref().is_some_and(|t| t.size == size && t.out_size == out_size) {
            return;
        }
        ls_prof::scope!("targets");
        let make = |label, format, usage| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        use wgpu::TextureUsages as U;
        // A debug view is copied over the scene (rt/debug.rs): only then may the target be written
        // by a copy.
        let traced = if self.rt.as_ref().is_some_and(|r| r.debug.is_some()) { U::COPY_DST } else { U::empty() };
        let hdr_tex = make("hdr", HDR, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC | traced);
        let hdr = hdr_tex.create_view(&Default::default());
        let behind_tex = make("behind the water", HDR, U::TEXTURE_BINDING | U::COPY_DST);
        let behind = behind_tex.create_view(&Default::default());
        let depth = make("depth", DEPTH, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING).create_view(&Default::default());
        self.hiz.resize(gpu, &depth, size.0, size.1);
        let aa = make("antialiased", HDR, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING).create_view(&Default::default());
        let velocity = make("velocity", VELOCITY, U::RENDER_ATTACHMENT | U::TEXTURE_BINDING).create_view(&Default::default());
        // A new size (or a setting that dropped the targets) is a frame without a history.
        self.history_valid = false;
        let upscaling = upscales(size, out_size);
        let hist_size = if upscaling { out_size } else { size };
        let make_hist = |label| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: hist_size.0, height: hist_size.1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR,
                usage: U::RENDER_ATTACHMENT | U::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let sharpen_on = self.graphics.sharpen.is_some();
        let history = (self.aa == Aa::Taa || upscaling).then(|| {
            let texs: [wgpu::Texture; 2] = std::array::from_fn(|i| make_hist(["history a", "history b"][i]));
            let views: [wgpu::TextureView; 2] = std::array::from_fn(|i| texs[i].create_view(&Default::default()));
            let taa_bind = std::array::from_fn(|i| {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("taa"),
                    layout: &self.taa_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[i]) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&velocity) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&depth) },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.linear) },
                    ],
                })
            });
            let post_bind = std::array::from_fn(|i| {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("post (history)"),
                    layout: &self.post_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[i]) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear) },
                    ],
                })
            });
            let sharpen = sharpen_on.then(|| {
                let out = make_hist("sharpened").create_view(&Default::default());
                let read = std::array::from_fn(|i| {
                    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("sharpen"),
                        layout: &self.post_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[i]) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear) },
                        ],
                    })
                });
                let post = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("post (sharpened)"),
                    layout: &self.post_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&out) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear) },
                    ],
                });
                (read, out, post)
            });
            History { views, taa_bind, post_bind, sharpen }
        });
        let post_bind_aa = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post (aa)"),
            layout: &self.post_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&aa) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear) },
            ],
        });
        let post_bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post"),
            layout: &self.post_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hdr) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.linear) },
            ],
        });
        // The occlusion texture is this size's, and the globals name it.
        let ao_view = if self.ao.quality != crate::ao::Quality::Off { self.ao.resize(gpu, size, &depth) } else { self.ao.blank.clone() };
        let deck_view = self.sky.resize(gpu, size, &depth);
        self.globals_bind = Self::make_globals_bind(gpu, &self.globals_layout, &self.globals_buf, &self.shadows, &ao_view, &self.sky, &deck_view, &self.gi_field, &self.clouds.view, (&self.rt_blank, &self.rt_blank_reflect), self.lamps.as_ref().map_or(&self.lamp_blank, |l| &l.array_view), &self.canopy_light.view, &self.horizon.views);
        // Made again for this size's targets, when something is traced (`globals_for`).
        self.globals_sets.clear();
        let glass_bind = scene_copy_bind(gpu, &self.scene_copy_layout, &behind, &depth);
        self.targets_made += 1;
        self.targets = Some(Targets { size, out_size, hdr, hdr_tex, behind_tex, behind, glass_bind, generation: self.targets_made, depth, post_bind, aa, post_bind_aa, velocity, history, ao_view, deck_view });
    }

    fn ensure_post(&mut self, gpu: &Gpu, format: wgpu::TextureFormat) {
        if self.post.iter().any(|p| p.0 == format) {
            return;
        }
        let p = self.make_post(gpu, format, None);
        self.post.push((format, p));
    }

    /// The grade's pipeline for `format`, reading the whole frame or only `crop` (uv: corner and
    /// size; post.wgsl `CROP_*`).
    fn make_post(&self, gpu: &Gpu, format: wgpu::TextureFormat, crop: Option<[f32; 4]>) -> wgpu::RenderPipeline {
        let d = &gpu.device;
        let c = crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        let crop_constants = [("CROP_X", c[0] as f64), ("CROP_Y", c[1] as f64), ("CROP_W", c[2] as f64), ("CROP_H", c[3] as f64)];
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post"),
            bind_group_layouts: &[Some(&self.globals_layout), Some(&self.post_layout), Some(self.shaft_mask.layout()), Some(&self.exposure.read_layout)],
            immediate_size: 0,
        });
        d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if crop.is_some() { "post (crop)" } else { "post" }),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &self.post_shader,
                entry_point: Some("vs"),
                compilation_options: if crop.is_some() { wgpu::PipelineCompilationOptions { constants: &crop_constants, ..Default::default() } } else { Default::default() },
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.post_shader,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions { constants: &[("WARMTH", self.warmth as f64)], ..Default::default() },
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// The grade's white balance (`--warmth=`; `WARMTH` by default). The post pipelines are
    /// compiled with it, so they are made again on the next frame when it moves.
    pub fn set_warmth(&mut self, warmth: f32) {
        if warmth != self.warmth {
            self.warmth = warmth;
            self.post.clear();
            self.post_crop.clear();
        }
    }

    /// Encode and submit one frame.
    pub fn frame(&mut self, gpu: &Gpu, f: &FrameInput, world: &mut dyn World) {
        ls_prof::scope!("render");
        self.ensure_targets(gpu, f.render_size, f.output_size);
        world.targets(gpu, self.targets.as_ref().expect("made above"), f.render_size);
        self.ensure_post(gpu, f.output_format);
        self.shaft_mask.resize(gpu, f.output_size);
        if f.capture.is_some() {
            self.ensure_post(gpu, SHOT);
        }
        // The interface's frosted glass (not the windows' glass, `glass` further down).
        let ui_glass = world.wants_glass();
        if ui_glass {
            self.ensure_post(gpu, crate::glass::FORMAT);
            if self.glass.ensure(gpu, f.output_size) {
                let v = self.glass.view().unwrap();
                world.set_backdrop(gpu, v);
            }
        }

        // ---- globals
        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        let aspect = f.render_size.0 as f32 / f.render_size.1 as f32;
        // Temporal antialiasing: everything rasterised this frame (depth, scene, water) goes
        // through a projection moved by a sub-pixel, a different one each frame. It is ONE
        // matrix in the globals, so the depth prepass and the scene pass that tests EQUAL
        // against it get the same bits. The shadow cascades are not jittered.
        // Upscaling, the temporal upscaler IS the antialiasing (as FSR 2 is Godot's): the jitter
        // runs whatever the antialiasing option says, and FXAA does not.
        let upscaling = upscales(f.render_size, f.output_size);
        let taa = self.aa == Aa::Taa || upscaling;
        let clean = f.camera.proj(aspect) * f.camera.view();
        let (jx, jy) = if taa { jitter_px(self.frame_no, if upscaling { jitter_count(f.render_size, f.output_size) } else { JITTER_COUNT }) } else { (0.0, 0.0) };
        // NDC is two units across the frame; clip.xy += jitter * clip.w.
        let jitter_ndc = (2.0 * jx / f.render_size.0 as f32, 2.0 * jy / f.render_size.1 as f32);
        let view_proj = Mat4::from_translation(Vec3::new(jitter_ndc.0, jitter_ndc.1, 0.0)) * clean;
        // This frame's jittered clip space to last frame's clean one. In doubles: the camera
        // stands hundreds of metres from the origin, and inverse-times-matrix in f32 leaves an
        // error of a tenth of a pixel, which a still frame would accumulate as a blur.
        let clean_d = clean.as_dmat4();
        let cam_pos = v4(f.camera.pos, f.time);
        let (prev_vp, prev_eye) = self.prev.unwrap_or((clean_d, cam_pos));
        // A cut: a teleport, a new pose (ls_rt wind.rs `is_cut`).
        let fwd = f.camera.forward();
        let cut = self.prev_fwd.is_some_and(|pf| {
            let moved = Vec3::new(cam_pos[0] - prev_eye[0], cam_pos[1] - prev_eye[1], cam_pos[2] - prev_eye[2]).length();
            ls_rt::wind::is_cut(moved, pf.dot(fwd))
        });
        self.prev_fwd = Some(fwd);
        // Phase 88a (review): the game's own cut (a respawn, a load, any jump) is a cut for the
        // wind's choice too, not only the probe server's `Tracer::rewind`. Before, a player moved
        // far traced the old place's choice until the worker's job landed (~45 frames).
        if cut {
            if let Some(rt) = &mut self.rt {
                rt.scene.cut = true;
            }
        }
        // Phase 85, 105: generating (main.rs leaves the output to frame generation), B goes into
        // the pair and last frame's B is A; a cut leaves no A (nothing between two unrelated
        // views).
        let fg_on = f.output.is_none();
        if fg_on {
            let fg = self.fg.get_or_insert_with(|| crate::framegen::FrameGen::new(gpu, &self.globals_layout));
            (fg.t, fg.debug) = self.fg_levers;
            fg.begin(gpu, f.output_size, f.output_format, f.render_size, cut || self.prev.is_none());
        } else if let Some(fg) = &mut self.fg {
            // Not generating this frame (standing aside, the row off): the next generating frame
            // has no A, rather than last generating frame's B through its stale camera (phase
            // 85a: one visibly wrong frame at every re-entry).
            fg.forget();
        }
        // The movers' velocity (the wind's plants near the eye, a felled trunk, the animals, the
        // fliers, the lake's sheet) is kept for the temporal antialiasing and for frame
        // generation's motion (phase 105: on the raster it is the only record of what moved
        // besides the eye; without it the crowns were cross-faded, Godot's flicker).
        let keep_velocity = taa || fg_on;
        let reproject = prev_vp * (DMat4::from_translation(glam::DVec3::new(jitter_ndc.0 as f64, jitter_ndc.1 as f64, 0.0)) * clean_d).inverse();
        self.prev = Some((clean_d, cam_pos));
        let light = f.light;
        // The weather's wind (weather.gd `wind_scale`: 0.25 calm .. 1.5 storm) over the plants.
        let mut wind = crate::shadow::WIND;
        wind[0] = light.sky.wind_scale;
        // ---- the tracer's structures, before the globals: whether the sun's shadow is traced
        // this frame decides what they say (phase 75).
        // The KEY light (daylight.rs `key_dir`): the sun by day, the moon by night. It is what the
        // cascades are cast from and what every lit shader's `sun_dir` and `sun_light` are.
        let key = light.key_dir;
        let (traced, reflected) = self.prepare_tracer(gpu, f, &wind, self.traces_sun(key.y), world);
        self.route_lit_variant(world);
        let gi_on = self.graphics.gi && world.has_gi();
        // The cascades are not drawn while the sun's shadow is traced: nothing reads them (the
        // animals, which cast no traced shadow, cast none then: deferred, docs/rust-engine.md).
        // Not for a key light too weak to cast a shadow anyone sees (a thin crescent, the moon in
        // the umbra, the moon under the deck): the cascades are the night's dearest pass (+4 ms
        // at the lake pose, as by day), and a shadow at a fiftieth of the full moon's light is lost
        // in the fill. It flips at that light, so nothing visible pops.
        // THE SPLIT (`--rtsplit=`, ls_rt shadow.rs `SUN_PATHS`): the cascades are drawn while the sun's
        // shadow is traced too, with the foliage alone, and the ray asks the solids alone.
        let cascades_can = self.shadows.enabled && self.graphics.shadows.is_some() && key.y > 0.02 && light.key_light.dot(glam::Vec3::new(0.2126, 0.7152, 0.0722)) > crate::moon::SHADOW_MIN_LIGHT;
        let split = self.rt.as_ref().is_some_and(|r| r.split());
        let paths = ls_rt::shadow::sun_paths(traced, split, cascades_can);
        let shadows_on = cascades_can && paths.cascades.any();
        let casters = paths.cascades;
        if shadows_on {
            self.shadows.update(gpu, f.camera, aspect, key, f.time, wind);
        }
        // the physical sun's reference: daylight.rs's clear sky of the hour (physsun.rs)
        let clear = self.lit_law.wants_clear().then(|| crate::daylight::Daylight::at(f.hour));
        let globals = Globals {
            view_proj: view_proj.to_cols_array(),
            inv_view_proj: view_proj.inverse().to_cols_array(),
            cam_pos,
            sun_dir: v4(key, f.hour),
            sun_light: v4(self.lit_law.key_light(light, clear.as_ref(), key.y), 0.0),
            sun_color: v4(light.sun_color, 0.0),
            ambient: v4(self.lit_law.ambient(light), 0.0),
            zenith: v4(light.zenith, 0.0),
            horizon: v4(light.horizon, 0.0),
            haze_near: v4(light.haze_near, light.fog_density),
            haze_far: v4(light.haze_far, light.air_extinction),
            haze_sun: v4(light.haze_sun, 0.0),
            viewport: [f.render_size.0 as f32, f.render_size.1 as f32, 1.0 / f.render_size.0 as f32, 1.0 / f.render_size.1 as f32],
            // The night keeps the plain grade, as daylight_frame.gd lerps it.
            grade: [light.exposure * self.lit_law.exposure() * self.exposure_stops.exp2(), CONTRAST_GAIN + (1.0 - CONTRAST_GAIN) * light.night, SATURATION_GAIN + (1.0 - SATURATION_GAIN) * light.night, BRIGHTNESS_GAIN + (1.0 - BRIGHTNESS_GAIN) * light.night],
            shadow_vp: std::array::from_fn(|i| self.shadows.cascades.get(i).map(|c| c.view_proj).unwrap_or(Mat4::IDENTITY).to_cols_array()),
            shadow: [
                self.shadows.count as f32,
                self.shadows.max_distance,
                1.0 / self.shadows.res as f32,
                if traced || shadows_on { paths.read } else { ls_rt::shadow::SHADOW_OFF },
            ],
            shadow_far: self.shadows.far,
            wind,
            camera: [f.camera.near, self.water_levers.0 as u8 as f32, self.water_levers.1 as u8 as f32, self.ao_debug as u8 as f32],
            points: std::array::from_fn(|i| {
                let l = self.lights.get(i / 4);
                match (l, i % 4) {
                    (Some(l), 0) => [l.pos.x, l.pos.y, l.pos.z, l.range],
                    (Some(l), 1) => [l.colour.x, l.colour.y, l.colour.z, l.decay],
                    (Some(l), 2) => [l.axis.x, l.axis.y, l.axis.z, l.cone],
                    (Some(l), _) => [l.floor, l.housed.map_or(0.0, |r| r as f32 + 1.0), l.size, 0.0],
                    _ => [0.0; 4],
                }
            }),
            prev_view_proj: prev_vp.as_mat4().to_cols_array(),
            reproject: reproject.as_mat4().to_cols_array(),
            prev_eye,
            // UV counts down the screen where NDC counts up.
            taa: [jitter_ndc.0 * 0.5, -jitter_ndc.1 * 0.5, keep_velocity as u8 as f32, (taa && self.history_valid) as u8 as f32],
            weather: [light.sky.overcast, light.sky.storm_murk, light.sky.rain, light.sky.lightning],
            cloud_shadow: [light.sky.cloud_shadow_uv.x, light.sky.cloud_shadow_uv.y, light.sky.cloud_shadow, 0.0],
            storm: [light.sky.storm_anchor.x, light.sky.storm_anchor.y, light.sky.storm_blob, light.sky.storm_radius],
            wet: [light.sky.wet[0], light.sky.wet[1], light.sky.wet[2], 0.0],
            // gfx_settings.gd `_publish_mip_bias`: log2(scale) while a temporal upscaler
            // reconstructs (MIP_BIAS_EXTRA 0), else 0.
            quality: [
                if upscaling { (f.render_size.0 as f32 / f.output_size.0 as f32).log2() } else { 0.0 },
                self.graphics.mirror.steps as f32,
                self.graphics.mirror.refine as f32,
                gi_on as u8 as f32,
            ],
            output: [f.output_size.0 as f32, f.output_size.1 as f32, 1.0 / f.output_size.0 as f32, 1.0 / f.output_size.1 as f32],
            trip: [self.trip[0], self.trip[1], 0.0, 0.0],
            shafts: if self.shafts {
                crate::shafts::uniforms(clean, f.camera.pos, light.sun_dir, self.submerged)
            } else {
                [0.5, 0.5, 0.0, 1.0]
            },
            clouds_map: crate::cloud_shadow::uniforms(self.clouds.level, light.sky.cloud_map, light.sun_dir),
            mist: [light.sky.mist, self.sea_level, 0.0, 0.0],
            mist_color: v4(light.sky.mist_color, 0.0),
            // z: the screen-space subsurface is on (props.wgsl leaves its per-pixel diffusion out)
            world: [self.world, self.world * 0.5, self.graphics.sss as u8 as f32, 0.0],
            sky_sun: v4(light.sun_dir, light.moon.key),
            moon: light.moon.mirror(),
            // the point lights' shadows: written after the layers' `prepare` (above `frame`'s encode)
            lamps: [[0.0; 4]; POINT_SLOTS * 2],
            lamp: [0.0; 4],
            points_used: [self.lights.len().min(POINT_SLOTS) as f32, 0.0, 0.0, 0.0],
            canopy: self.canopy_light.row(),
            hills: self.horizon.row(),
            lit: self.lit_law.row(),
        };
        gpu.queue.write_buffer(&self.globals_buf, 0, bytemuck::bytes_of(&globals));
        let prepass_on = !self.no_prepass || self.ao.quality != crate::ao::Quality::Off || traced;
        let deck_origin = if self.clouds.level != crate::cloud_shadow::Level::Off { glam::Vec2::new(f.camera.pos.x, f.camera.pos.z) } else { glam::Vec2::ZERO };
        self.sky.prepare(gpu, light, view_proj, f.render_size, self.sea_level, world.has_water(), prepass_on, deck_origin);
        self.props.prepare(gpu);
        let view = View {
            camera: f.camera,
            light,
            time: f.time,
            render_size: f.render_size,
            view_proj,
            clean,
            wind,
            shadows: &self.shadows,
            shadows_on,
            casters,
            prepass: prepass_on,
            occlude: prepass_on && !self.no_occlusion,
            traced,
            keep_velocity,
            gi_on,
            submerged: self.submerged,
        };
        world.prepare(gpu, &view);
        // ---- the point lights' shadows (lamp_shadow.rs; the shadows row's ultra): each casting
        // light's slot, its faces drawn again only when it moves or what casts into its reach
        // changed. After the layers' `prepare` (their instance lists are this frame's). Nothing
        // at all while no light burns.
        let mut lamp_draws: Vec<(usize, [crate::lamp_shadow::LampFace; crate::lamp_shadow::FACES])> = Vec::new();
        if let (Some(lamps), false) = (&mut self.lamps, self.lights.is_empty()) {
            use crate::lamp_shadow::{Casters, FACES, LampFace};
            ls_prof::scope!("lamp shadow plan");
            let ls: Vec<_> = self.lights.iter().take(POINT_SLOTS).map(|l| (l.pos, l.range, l.cast)).collect();
            let owners: Vec<u32> = self.lights.iter().take(POINT_SLOTS).map(|l| l.owner).collect();
            let (props, seen): (&crate::props::Props, &dyn World) = (&self.props, &*world);
            let plan = lamps.cache.plan(self.frame_no as u64, &ls, |li, o, r| {
                let mut c = Casters::default();
                seen.lamp_casters(o, r, &mut c);
                props.lamp_casters(o, r, owners[li], &mut c);
                c
            });
            let mut rows = [[0f32; 4]; POINT_SLOTS * 2];
            for (i, p) in plan.lights.iter().enumerate() {
                if let Some((slot, o, r)) = p {
                    rows[i * 2] = [o.x, o.y, o.z, (slot * FACES + 1) as f32];
                    rows[i * 2 + 1] = [*r, 0.0, 0.0, 0.0];
                }
            }
            if plan.lights.iter().any(Option::is_some) {
                let lamp = [1.0 / lamps.res as f32, crate::lamp_shadow::tan_half(lamps.res), crate::lamp_shadow::NEAR, 0.0];
                gpu.queue.write_buffer(&self.globals_buf, std::mem::offset_of!(Globals, lamps) as u64, bytemuck::cast_slice(&rows));
                gpu.queue.write_buffer(&self.globals_buf, std::mem::offset_of!(Globals, lamp) as u64, bytemuck::cast_slice(&lamp));
            }
            let mut drawn = Vec::new();
            for (light, &slot) in plan.draw.iter().enumerate() {
                let li = plan.lights.iter().position(|l| l.is_some_and(|l| l.0 == slot)).expect("a drawn slot is a light's");
                let (_, o, r) = plan.lights[li].unwrap();
                let owner = owners[li];
                let vps = lamps.write_faces(gpu, slot, o, r, cam_pos, wind);
                lamp_draws.push((slot, vps.map(|vp| LampFace { planes: crate::lamp_shadow::face_planes(vp), origin: o, reach: r, light, owner })));
                drawn.push((o, r));
            }
            // the layers that cull per light (the plants) make their lists for exactly these
            world.prepare_lamps(gpu, &drawn);
            ls_prof::count("lamp shadow faces drawn", (lamp_draws.len() * FACES) as f64);
        }
        self.overlay.prepare(gpu, f.output_size, crate::gpu::raw_format(f.output_format));

        let mut enc = {
            ls_prof::scope!("encode");
            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
            let targets = self.targets.as_ref().unwrap();

            // The depth prepass runs (below): the camera's plants are culled after its occluders,
            // against them (hiz.rs); without it, here with the shadows', unoccluded.
            let ao_on = self.ao.quality != crate::ao::Quality::Off;
            let prepass = !self.no_prepass || ao_on || traced;
            let occlude = prepass && !self.no_occlusion;
            self.hiz.set(gpu, view_proj, occlude);

            // ---- cull: which plants, at which level of detail; the eye's room by direction
            // (before the building reads it); the GI's probes' rays (before anything lit reads them)
            world.compute(&mut enc, &mut Ctx { gpu, globals: &self.globals_bind, timer: &mut self.timer, targets, hiz_occ: self.hiz.occ_bind(), view: &view });

            // ---- the sun's shadow cascades
            if shadows_on {
                for c in 0..self.shadows.count {
                    let slot = self.timer.alloc(self.shadows.pass_name(c));
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("shadow"),
                        color_attachments: &[],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &self.shadows.views[c],
                            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: self.timer.render_writes(slot),
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_bind_group(0, &self.shadows.binds[c], &[]);
                    world.draw_shadow(&mut pass, c, false, casters);
                    // The props are solids (ls_rt tiers.rs `prop`): traced in the split.
                    if casters.admits(ls_rt::tiers::Caster::Solid) {
                        self.props.draw_shadow(&mut pass);
                    }
                    world.draw_shadow(&mut pass, c, true, casters);
                }
            }
            // ---- the point lights' faces that changed (lamp_shadow.rs): one pass a face, timed
            // as one span from the first to the last
            if let (Some(lamps), false) = (&self.lamps, lamp_draws.is_empty()) {
                let slot = self.timer.alloc("lamp shadows");
                let n = lamp_draws.len() * crate::lamp_shadow::FACES;
                let mut k = 0;
                for (s, faces) in &lamp_draws {
                    for (fi, face) in faces.iter().enumerate() {
                        let layer = s * crate::lamp_shadow::FACES + fi;
                        // a middle pass writes neither (wgpu wants None rather than an empty pair)
                        let writes = self.timer.span(slot).filter(|_| k == 0 || k + 1 == n).map(|(query_set, b, e)| wgpu::RenderPassTimestampWrites { query_set, beginning_of_pass_write_index: (k == 0).then_some(b), end_of_pass_write_index: (k + 1 == n).then_some(e) });
                        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("lamp shadow"),
                            color_attachments: &[],
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                                view: &lamps.views[layer],
                                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                                stencil_ops: None,
                            }),
                            timestamp_writes: writes,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        pass.set_bind_group(0, &lamps.binds[layer], &[]);
                        world.draw_lamp_shadow(&mut pass, face);
                        self.props.draw_lamp_shadow(&mut pass, face);
                        k += 1;
                    }
                }
            }

            // ---- depth: everything opaque, positions only (leaves cut by their atlas). The
            // occluders first (the terrain and the building), their pyramid, the camera's plants
            // culled against it (hiz.rs), then the rest over them.
            // The traced shadow takes its points off this depth (phase 75).
            if prepass {
                let slot = self.timer.alloc("depth");
                let (slot_h, slot_c) = if occlude { (self.timer.alloc("hi-z"), self.timer.alloc("flora cull eye")) } else { (None, None) };
                let slot_late = self.timer.alloc("depth late");
                {
                    let mut pass = depth_pass(&mut enc, &targets.depth, wgpu::LoadOp::Clear(0.0), self.timer.render_writes(slot));
                    pass.set_bind_group(0, &self.globals_bind, &[]);
                    world.draw_occluders(&mut pass);
                }
                if occlude {
                    self.hiz.build(&mut enc, self.timer.compute_writes(slot_h));
                    world.cull_eye(&mut enc, self.hiz.occ_bind(), self.timer.compute_writes(slot_c));
                }
                let mut pass = depth_pass(&mut enc, &targets.depth, wgpu::LoadOp::Load, self.timer.render_writes(slot_late));
                pass.set_bind_group(0, &self.globals_bind, &[]);
                world.draw_depth(&mut pass, false, traced);
                self.props.draw_depth(&mut pass);
                // The animals too, while the shadow is traced: their pixels are then their own
                // points (skinned.rs `draw_depth`).
                world.draw_depth(&mut pass, true, traced);
            }
            // ---- the sun's traced shadow, from that depth (phase 75, rt/shadow.rs)
            if traced {
                let slot = self.timer.alloc("rt shadow");
                let writes = self.timer.compute_writes(slot);
                if let (Some(rt), Some((globals, _))) = (&mut self.rt, &self.rt_binds) {
                    let crate::rt::Tracer { scene, shadow, .. } = rt;
                    if let Some(sh) = shadow {
                        sh.run(gpu, &mut enc, scene, &self.globals_layout, globals, &targets.depth, writes);
                    }
                }
            }
            // ---- ambient occlusion, from that depth, before anything is shaded
            if ao_on {
                self.ao.run(gpu, &mut enc, &mut self.timer, f.camera.proj(f.render_size.0 as f32 / f.render_size.1 as f32), f.camera.near);
            }

            // ---- clouds: the deck, at half resolution (sky.gdshader's half-res pass)
            self.sky.march(&mut enc, &mut self.timer);
            // ---- the cloud shadows' map: a band of it, through the same deck
            if let Some(deck) = self.sky.deck_bind() {
                self.clouds.update(gpu, &mut enc, &mut self.timer, deck, self.frame_no as u64, f.camera.pos, light.sun_dir);
            }

            // ---- scene
            let slot = self.timer.alloc("scene");
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("scene"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &targets.hdr,
                            depth_slice: None,
                            resolve_target: None,
                            // The sky covers whatever the ground leaves: nothing to clear.
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        }),
                        // Velocity: kept only when the temporal resolve will read it.
                        Some(wgpu::RenderPassColorAttachment {
                            view: &targets.velocity,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: VELOCITY_NONE, g: VELOCITY_NONE, b: 0.0, a: 0.0 }), store: if keep_velocity { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard } },
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &targets.depth,
                        depth_ops: Some(wgpu::Operations { load: if prepass { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(0.0) }, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: self.timer.render_writes(slot),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &self.globals_bind, &[]);
                world.draw_scene(&mut pass, prepass, false);
                self.props.draw(&mut pass, prepass, world.indoor_bind().unwrap_or(&self.indoor_blank));
                // The building, the blows' chips, the fliers, the animals, the far bank: before the sky.
                world.draw_scene(&mut pass, prepass, true);
                self.sky.draw(&mut pass);
            }

            // ---- the screen-space subsurface (sss.rs, effects High): the translucent pieces'
            // light spread under their surface, before anything is drawn over them. Nothing at all
            // without such a piece on screen.
            if self.graphics.sss {
                let px = (crate::sss::CAP_PX * targets.size.1 as f32 / 1440.0).ceil() as u32 + 2;
                if let Some(rect) = self.props.sss_rect(view_proj, targets.size, px) {
                    let gather = self.sss.gather_target(gpu, targets.size, &targets.depth, targets.generation).clone();
                    let slot = self.timer.alloc("sss gather");
                    {
                        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("sss gather"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &gather, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store } })],
                            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &targets.depth, depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }), stencil_ops: None }),
                            timestamp_writes: self.timer.render_writes(slot),
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        pass.set_bind_group(0, &self.globals_bind, &[]);
                        self.props.draw_gather(&mut pass, world.indoor_bind().unwrap_or(&self.indoor_blank));
                    }
                    let proj = f.camera.proj(targets.size.0 as f32 / targets.size.1 as f32);
                    let frame = crate::sss::Frame { size: targets.size, hdr: &targets.hdr, proj_y: proj.y_axis.y.abs(), near: f.camera.near, rect, profiles: self.props.profiles() };
                    self.sss.blur(gpu, &mut enc, &mut self.timer, &frame);
                }
            }

            // ---- smoke: the plumes' march, at a fraction of the frame, cut by its depth
            world.after_scene(&mut enc, &mut Ctx { gpu, globals: &self.globals_bind, timer: &mut self.timer, targets, hiz_occ: self.hiz.occ_bind(), view: &view });

            // ---- water: over a copy of the scene, which it bends and mirrors; the window glass,
            // over a second copy taken after the lake (phase 86: Godot's one screen texture, taken
            // before the transparents, left the lake out of every pane, so a window onto it showed
            // the lake bed); then the smoke's target over the frame, and the flames, which no pane
            // hides (it writes no depth). A world with glass and no water still takes the first
            // copy and the pass, and its panes read that one.
            // A prop's clear part (the smithy's quench water) reads the same copy as a pane.
            let clear = self.props.has_water();
            if world.wants_layers() || clear {
                enc.copy_texture_to_texture(targets.hdr_tex.as_image_copy(), targets.behind_tex.as_image_copy(), wgpu::Extent3d { width: targets.size.0, height: targets.size.1, depth_or_array_layers: 1 });
                // ---- the traced reflections (phase 76, rt/reflect.rs): off the finished opaque
                // frame (its depth, and its sky for a pane's ray that leaves the world), before
                // the lake and the glass read them
                if reflected {
                    let slot = self.timer.alloc("rt reflect");
                    let writes = self.timer.compute_writes(slot);
                    if let (Some(rt), Some((_, globals))) = (&mut self.rt, &self.rt_binds) {
                        let crate::rt::Tracer { scene, reflect, .. } = rt;
                        if let Some(r) = reflect {
                            r.run(gpu, &mut enc, scene, &self.globals_layout, globals, &targets.depth, &targets.behind, writes);
                        }
                    }
                }
                // ---- the diver's light shafts, at half resolution, before the medium reads them
                world.before_layers(&mut enc, &mut Ctx { gpu, globals: &self.globals_bind, timer: &mut self.timer, targets, hiz_occ: self.hiz.occ_bind(), view: &view });
                let slot = self.timer.alloc("water");
                // The pass outlives this borrow of the encoder (wgpu `forget_lifetime`): the world
                // ends it, and may begin another (the panes' late copy).
                let mut pass = layer_pass(&mut enc, targets, keep_velocity, "water", self.timer.render_writes(slot)).forget_lifetime();
                pass.set_bind_group(0, &self.globals_bind, &[]);
                world.draw_layers(&mut pass);
                // The quench water over the copy before the lake: nothing of the lake is ever
                // behind a bucket's water, and it is the copy every frame with a copy has.
                if clear {
                    self.props.draw_water(&mut pass, world.indoor_bind().unwrap_or(&self.indoor_blank), &targets.glass_bind);
                }
                world.finish_layers(&mut enc, pass, &mut Ctx { gpu, globals: &self.globals_bind, timer: &mut self.timer, targets, hiz_occ: self.hiz.occ_bind(), view: &view });
            }

            // ---- over the layers: the watering can's drops, the pickaxe's sparks, the blueprints
            // and the paint's outline (the world's: world.rs `overlays`)
            world.overlays(&mut enc, &mut Ctx { gpu, globals: &self.globals_bind, timer: &mut self.timer, targets, hiz_occ: self.hiz.occ_bind(), view: &view });

            // ---- frame generation's motion (phase 85, 105; framegen.rs): this frame's depth, its
            // motion back to the last frame (the velocity where something wrote one, else the two
            // cameras) and the last frame's on to this one. After the layers: the lake's sheet
            // writes its velocity there.
            if let (true, Some(fg)) = (fg_on, self.fg.as_mut()) {
                let slot = self.timer.alloc("fg motion");
                fg.motion(gpu, &mut enc, &self.globals_bind, &targets.depth, (&targets.velocity, keep_velocity && self.fg_velocity), clean, self.timer.compute_writes(slot));
            }

            // ---- the tracer's debug view (phase 72): over the whole scene, before the
            // antialiasing and the grade
            if let Some(crate::rt::Tracer { scene, debug: Some(debug), .. }) = &mut self.rt {
                let slot = self.timer.alloc("rt debug");
                debug.run(gpu, &mut enc, scene, &self.globals_layout, &self.globals_bind, &targets.hdr_tex, &targets.depth, targets.size, self.timer.compute_writes(slot));
            }

            // ---- antialiasing: FXAA over the scene, before the grade (as Godot orders them)
            // ---- temporal antialiasing: this frame into the history, which the grade then reads
            let (read, write) = ((self.frame_no % 2) as usize, ((self.frame_no + 1) % 2) as usize);
            let history = targets.history.as_ref();
            if let Some(h) = history {
                let slot = self.timer.alloc(if upscaling { "upscale" } else { "taa" });
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("taa"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &h.views[write], depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.timer.render_writes(slot),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(if upscaling { &self.upscale_pipeline } else { &self.taa_pipeline });
                pass.set_bind_group(0, &self.globals_bind, &[]);
                pass.set_bind_group(1, &h.taa_bind[read], &[]);
                pass.draw(0..3, 0..1);
            }
            // ---- sharpen: RCAS over what the resolve wrote, into an image of its own (the
            // history must stay unsharpened, or every frame would sharpen it again)
            if let (Some(h), Some(stops)) = (history, self.graphics.sharpen) {
                if let Some((read_binds, out, _)) = &h.sharpen {
                    gpu.queue.write_buffer(&self.sharp_buf, 0, bytemuck::cast_slice(&[(-stops).exp2(), 0.0f32, 0.0, 0.0]));
                    let slot = self.timer.alloc("sharpen");
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("sharpen"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: out, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                        depth_stencil_attachment: None,
                        timestamp_writes: self.timer.render_writes(slot),
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&self.rcas_pipeline);
                    pass.set_bind_group(0, &self.globals_bind, &[]);
                    pass.set_bind_group(1, &read_binds[write], &[]);
                    pass.set_bind_group(2, &self.sharp_bind, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
            if self.aa == Aa::Fxaa && !upscaling {
                let slot = self.timer.alloc("fxaa");
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("fxaa"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &targets.aa, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.timer.render_writes(slot),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.fxaa_pipeline);
                pass.set_bind_group(0, &self.globals_bind, &[]);
                pass.set_bind_group(1, &targets.post_bind, &[]);
                pass.draw(0..3, 0..1);
            }

            // ---- post, into the output (and the capture, when a shot was asked for), over this
            // source; first the shafts' half-resolution bright pass over the same source.
            let (source, source_view) = match (history, self.aa) {
                (Some(History { sharpen: Some((_, out, sharpened)), .. }), _) if self.graphics.sharpen.is_some() => (sharpened, out),
                (Some(h), _) => (&h.post_bind[write], &h.views[write]),
                (None, Aa::Fxaa) => (&targets.post_bind_aa, &targets.aa),
                _ => (&targets.post_bind, &targets.hdr),
            };
            // the eye's adaptation, metered on what the grade is about to read (exposure.rs)
            self.exposure.run(gpu, &mut enc, &mut self.timer, source_view, &targets.depth);
            self.last_post = Some(source.clone());
            if globals.shafts[2] >= 0.001 {
                self.shaft_mask.run(&mut enc, &mut self.timer, &self.globals_bind, source);
            }
            // Generating, B goes into frame generation's pair, graded and with no interface.
            let out = if fg_on { self.fg.as_ref().and_then(|g| g.frame_view()) } else { f.output };
            let outputs = [(out, f.output_format, "post"), (f.capture, SHOT, "post (shot)")];
            for (view, format, name) in outputs {
                let Some(view) = view else { continue };
                let slot = self.timer.alloc(name);
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(name),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.timer.render_writes(slot),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_pipeline(&self.post.iter().find(|p| p.0 == format).unwrap().1);
                pass.set_bind_group(0, &self.globals_bind, &[]);
                pass.set_bind_group(1, source, &[]);
                pass.set_bind_group(2, self.shaft_mask.bind(), &[]);
                pass.set_bind_group(3, &self.exposure.read_bind, &[]);
                pass.draw(0..3, 0..1);
            }
            // ---- the glass behind the interface: the same grade into a half-size image, then
            // down to a quarter and blurred there (glass.rs)
            if let (true, Some(half)) = (ui_glass, self.glass.half_target()) {
                let slot = self.timer.alloc("glass grade");
                {
                    let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("glass grade"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: half, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
                        depth_stencil_attachment: None,
                        timestamp_writes: self.timer.render_writes(slot),
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    pass.set_pipeline(&self.post.iter().find(|p| p.0 == crate::glass::FORMAT).unwrap().1);
                    pass.set_bind_group(0, &self.globals_bind, &[]);
                    pass.set_bind_group(1, source, &[]);
                    pass.set_bind_group(2, self.shaft_mask.bind(), &[]);
                pass.set_bind_group(3, &self.exposure.read_bind, &[]);
                    pass.draw(0..3, 0..1);
                }
                self.glass.run(gpu, &mut enc, &mut self.timer, world.glass_sigma());
            }
            // ---- frame generation: the frame between the last real one and this (phase 85); the
            // interface is drawn over each present instead (`fg_show`), never interpolated
            if let (true, Some(fg)) = (fg_on, self.fg.as_mut()) {
                let slot = self.timer.alloc("fg generate");
                fg.generate(gpu, &mut enc, self.timer.render_writes(slot), f.fg_capture.map(|v| (v, SHOT)));
            }
            // ---- ui: the interface, then the profiler's overlay over it (the overlay is a
            // developer's and stays out of a shot), into the raw views of the same targets.
            let ui_out = if fg_on { None } else { f.ui_output };
            let uis = [(ui_out, crate::gpu::raw_format(f.output_format), "ui"), (f.ui_capture, crate::gpu::raw_format(SHOT), "ui (shot)")];
            for (i, (view, format, name)) in uis.into_iter().enumerate() {
                let Some(view) = view else { continue };
                let slot = self.timer.alloc(name);
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(name),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.timer.render_writes(slot),
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                world.draw_ui(&mut pass, format);
                if i == 0 {
                    self.overlay.draw(&mut pass, format);
                }
            }
            enc
        };
        world.before_submit(&mut enc);
        self.timer.resolve(gpu, &mut enc, ls_prof::frame_index());
        {
            ls_prof::scope!("submit");
            gpu.queue.submit([enc.finish()]);
        }
        self.exposure.after_submit(gpu);
        self.timer.after_submit();
        self.history_valid = taa;
        self.frame_no = self.frame_no.wrapping_add(1);
        world.after_submit();
        // Generating, the overlay is drawn over each present (`fg_show`) and cleared after the last.
        if !fg_on {
            self.overlay.clear();
        }
    }

    /// Phase 85, 105: whether this frame generates. The Options' row (or `--framegen`) asks, on a
    /// machine it is offered on (main.rs `graphics_of`), over the raster or the hybrid frame
    /// alike, and the renderer does not keep up with the screen by itself (`fg_aside`;
    /// `--fgpass=0` never stands aside).
    pub fn fg_wanted(&self) -> bool {
        let gap = self.fg_gap.is_some_and(|(a, b)| (a..b).contains(&self.frame_no));
        self.graphics.frame_gen && !(self.fg_pass && self.fg_aside.aside()) && !gap
    }

    /// After a frame, by the GPU's recent frame time without frame generation's own passes,
    /// and the frame's `dt_s`: stand aside or not (ls_rt framegen.rs `Aside`).
    pub fn fg_judge(&mut self, gpu_ms: f32, dt_s: f64) {
        let was = self.fg_aside.aside();
        self.fg_aside.step(gpu_ms, self.refresh_ms, dt_s);
        if was != self.fg_aside.aside() {
            ls_prof::count(if self.fg_aside.aside() { "event fg aside" } else { "event fg on" }, 1.0);
        }
    }

    /// Whether the frame just rendered made an in-between frame to show before it.
    pub fn fg_generated(&self) -> bool {
        self.fg.as_ref().is_some_and(|g| g.generated())
    }

    /// One present of a generating frame (phase 85): the generated frame or the real one
    /// copied into `output` (a window's image), the interface and the profiler's overlay over
    /// it, submitted. `present`: the image's texture when the present is HELD (main.rs's
    /// midpoint pacing): it is left ready to present, so that the present later adds no
    /// submission behind the next frame's work (A HELD PRESENT NEEDS ITS OWN PRESENT TRANSITION:
    /// wgpu otherwise moves it to PRESENT at the present itself, in a submission queued after
    /// everything since). `last`: the frame's last present (the overlay's quads are cleared
    /// after it).
    #[allow(clippy::too_many_arguments)]
    /// Compile the grade for a still's format ahead of the first save (the world's build, on the
    /// loader's thread), so the first picture does not compile a pipeline mid-play.
    pub fn warm_regrade(&mut self, gpu: &Gpu, format: wgpu::TextureFormat) {
        self.ensure_post(gpu, format);
    }

    /// THE STILL (the world screen's picture of a save, 2026-12-09): the last frame's scene graded
    /// again into `view` (any size: the grade reads its source by uv), with no interface, no
    /// overlay and no new scene pass. The globals and the shafts are still the last frame's, so
    /// the picture is that frame as the player saw it less what was drawn over it. One
    /// full-screen pass at the target's size; false before the first frame.
    pub fn regrade(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, format: wgpu::TextureFormat) -> bool {
        self.ensure_post(gpu, format);
        let pipeline = self.post.iter().find(|p| p.0 == format).unwrap().1.clone();
        self.regrade_with(enc, view, &pipeline)
    }

    /// Compile the recorder's crop of the grade (docs/capture.md §3.2) ahead of its first frame:
    /// the count-in's first frame, so no frame of the clip waits on a compile. A pipeline per
    /// crop: made again only when the window or the clip's shape changes.
    pub fn warm_crop(&mut self, gpu: &Gpu, format: wgpu::TextureFormat, crop: [f32; 4]) {
        if self.post_crop.iter().any(|(c, f, _)| *c == crop && *f == format) {
            return;
        }
        let p = self.make_post(gpu, format, Some(crop));
        if self.post_crop.len() >= 4 {
            self.post_crop.remove(0);
        }
        self.post_crop.push((crop, format, p));
    }

    /// THE RECORDER'S FRAME (docs/capture.md §3.2): as [`Renderer::regrade`], reading only
    /// `crop` of the last frame (uv: corner and size), graded straight into `view` (the clip's
    /// own size). No interface is in it: the grade's source is the scene.
    pub fn regrade_crop(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, format: wgpu::TextureFormat, crop: [f32; 4]) -> bool {
        self.warm_crop(gpu, format, crop);
        let pipeline = self.post_crop.iter().find(|(c, f, _)| *c == crop && *f == format).unwrap().2.clone();
        self.regrade_with(enc, view, &pipeline)
    }

    fn regrade_with(&mut self, enc: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline) -> bool {
        let Some(source) = self.last_post.clone() else { return false };
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("post (still)"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store } })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.globals_bind, &[]);
        pass.set_bind_group(1, &source, &[]);
        pass.set_bind_group(2, self.shaft_mask.bind(), &[]);
                pass.set_bind_group(3, &self.exposure.read_bind, &[]);
        pass.draw(0..3, 0..1);
        true
    }

    pub fn fg_show(&mut self, gpu: &Gpu, which: crate::framegen::Shown, output: &wgpu::TextureView, ui_output: &wgpu::TextureView, format: wgpu::TextureFormat, present: Option<&wgpu::Texture>, last: bool, world: &dyn World) -> wgpu::SubmissionIndex {
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fg show") });
        if let Some(fg) = &mut self.fg {
            fg.show(gpu, &mut enc, which, output, format);
        }
        {
            let raw = crate::gpu::raw_format(format);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ui (fg)"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: ui_output, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            world.draw_ui(&mut pass, raw);
            self.overlay.draw(&mut pass, raw);
        }
        if let Some(t) = present {
            enc.transition_resources(std::iter::empty(), std::iter::once(wgpu::TextureTransition { texture: t, selector: None, state: wgpu::TextureUses::PRESENT }));
        }
        if last {
            self.overlay.clear();
        }
        gpu.queue.submit([enc.finish()])
    }
}

/// Is a frame drawn at `render` and shown at `output` upscaled (the temporal upscaler runs)? A
/// render size above the output's is supersampled and read down by the grade's bilinear tap,
/// as Godot does past a scale of 1.
pub fn upscales(render: (u32, u32), output: (u32, u32)) -> bool {
    render.0 < output.0 || render.1 < output.1
}

/// Six planes of a view-projection, for culling on the CPU. Normals point inward.
pub fn frustum_planes(vp: Mat4) -> [glam::Vec4; 5] {
    let r = |i: usize| vp.row(i);
    // Reverse-Z with an infinite far plane: left, right, bottom, top, near. There is no far.
    [r(3) + r(0), r(3) - r(0), r(3) + r(1), r(3) - r(1), r(3) - r(2)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The jitter stays inside its pixel, repeats after JITTER_COUNT frames and visits that
    /// many different places; its mean is within a tenth of a pixel of the centre (the image
    /// must not sit visibly to one side of where it is without antialiasing).
    #[test]
    fn the_jitter_is_eight_places_inside_the_pixel() {
        let all: Vec<(f32, f32)> = (0..JITTER_COUNT).map(|n| jitter_px(n, JITTER_COUNT)).collect();
        for (i, a) in all.iter().enumerate() {
            assert!(a.0.abs() < 0.5 && a.1.abs() < 0.5);
            assert!(*a == jitter_px(i as u32 + JITTER_COUNT, JITTER_COUNT));
            assert!(all.iter().skip(i + 1).all(|b| b != a));
        }
        let n = JITTER_COUNT as f32;
        let mean = (all.iter().map(|a| a.0).sum::<f32>() / n, all.iter().map(|a| a.1).sum::<f32>() / n);
        assert!(mean.0.abs() < 0.1 && mean.1.abs() < 0.1, "{mean:?}");
    }

    /// The uniform block is what common.wgsl declares: all vec4 and mat4, so no padding.
    #[test]
    fn globals_are_whole_vec4s() {
        assert!(std::mem::size_of::<Globals>() % 16 == 0);
        assert!(std::mem::size_of::<Globals>() == 16 * (4 + 4 + 16 + 4 * CASCADES + 3 + 12 + 1 + 4 + 4 + 2 + 4 + 5 + 3 + 4 + 9 + 16 + 8 + 1 + 1 + 1 + 1));
        // the canopy's row (2026-12-10, canopy_light.rs); the lit law's (2026-12-10, lit_law.rs)
        // the sky's sun and the moon's rows (2026-12-03; a third, the sun on it, 2026-12-11); the lamps' 8 rows and their row (9);
        // POINT_SLOTS 8: four more lights' 16 rows and their shadows' 8, and `points_used`
        // (2026-12-08)
    }

    /// Upscaling, the jitter visits 8 places per output pixel's share of a render pixel: 32 at
    /// half resolution, every one of them different and inside the pixel.
    #[test]
    fn the_upscalers_jitter_is_longer() {
        assert_eq!(jitter_count((1280, 720), (2560, 1440)), 32);
        assert_eq!(jitter_count((2560, 1440), (2560, 1440)), JITTER_COUNT);
        assert_eq!(jitter_count((1707, 960), (2560, 1440)), 18);
        let all: Vec<(f32, f32)> = (0..32).map(|n| jitter_px(n, 32)).collect();
        for (i, a) in all.iter().enumerate() {
            assert!(a.0.abs() < 0.5 && a.1.abs() < 0.5);
            assert!(all.iter().skip(i + 1).all(|b| b != a));
        }
        assert!(upscales((1280, 720), (2560, 1440)) && !upscales((2560, 1440), (2560, 1440)) && !upscales((3840, 2160), (2560, 1440)));
    }
}

/// A pass of the raster's layers over the finished opaque frame: the frame loaded, the velocity
/// kept only when the temporal resolve reads it (the sheet has no depth of its own, so it writes
/// where it was), the depth read-only (tested against, and read as a texture by the same pass).
pub fn layer_pass<'e>(enc: &'e mut wgpu::CommandEncoder, targets: &Targets, keep_velocity: bool, label: &'static str, writes: Option<wgpu::RenderPassTimestampWrites<'_>>) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[
            Some(wgpu::RenderPassColorAttachment { view: &targets.hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } }),
            Some(wgpu::RenderPassColorAttachment {
                view: &targets.velocity,
                depth_slice: None,
                resolve_target: None,
                ops: if keep_velocity {
                    wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }
                } else {
                    wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Discard }
                },
            }),
        ],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment { view: &targets.depth, depth_ops: None, stencil_ops: None }),
        timestamp_writes: writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// What reads the frame before the transparents and its depth (the window glass, the props'
/// clear water, the watering can's drops): one layout, so the targets' one bind group serves all.
pub fn scene_copy_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    let fr = wgpu::ShaderStages::FRAGMENT;
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("building glass scene"),
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
        ],
    })
}

/// The bind group over a copy of the frame (`behind`) and the depth (per target size).
pub fn scene_copy_bind(gpu: &Gpu, layout: &wgpu::BindGroupLayout, behind: &wgpu::TextureView, depth: &wgpu::TextureView) -> wgpu::BindGroup {
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("building glass scene"),
        layout,
        entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(behind) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depth) }],
    })
}
