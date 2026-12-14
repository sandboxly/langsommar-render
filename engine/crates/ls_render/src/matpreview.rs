//! MATERIAL STUDIO'S LIVE PREVIEW (2026-12-08, the user: "I want the renderer to be extracted neatly
//! as a crate and used in MatStudio in the UI seamlessly"). One preview mesh wearing the maps the
//! editor hands over, drawn by the game's own frame (renderer.rs `frame`: its sky, its sun, fog,
//! cascades, GTAO, antialiasing and grade) with no world ([`NoWorld`]) through the props'
//! pipeline (props.rs `Props::dress`: the same bind group a game set's row gets), so what the
//! editor shows IS the game's shading, not an imitation of it. In the editor's own process, on a
//! device of its own (or one it hands over: `Gpu`): no window, no island, no socket.
//!
//! LIGHT: each environment is a row (`ENVS`): a clear day's `Daylight::at(hour)` as the game
//! computes it, the key light either the sky's own sun or turned to stand at a fixed angle to the
//! view (so orbiting keeps the lit side, or the backlight, where it was). No light is invented:
//! only its direction is moved, and in `neutral` the key is off and the day's fill alone remains.
//!
//! THE MAPS the game wears on a prop: albedo, normal, roughness, metallic, ao, and subsurface (the
//! SUBSURFACE kind); opacity as the alpha-cut kind (the flower bed's). Height and emission are not
//! worn by a prop in the game ([`WORN`] says which are), so the editor can tell its user.
//!
//! THE QUALITY is the game's defaults (`Quality::game`, held to the game's settings table by its
//! test, langsommar settings.rs), and may be set (`set_quality`) like the Options would.

use crate::camera::Camera;
use crate::daylight::Daylight;
use crate::glb;
use crate::gpu::{self, Gpu};
use crate::props::Dress;
use crate::quality::Graphics;
use crate::renderer::{Aa, FrameInput, Renderer, SHOT};
use crate::world::NoWorld;
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::time::Instant;

/// The channels a prop wears in the game (Material Studio's channel ids). The rest are unseen.
pub const WORN: [&str; 7] = ["albedo", "normal", "roughness", "metallic", "ao", "opacity", "subsurface"];
/// The preview meshes (`mesh`; anything else is the sphere) and environments (`ENVS`).
pub const MESHES: [&str; 5] = ["sphere", "cube", "plane", "cylinder", "torus"];
pub const ENVIRONMENTS: [&str; 5] = ["studio", "outdoor", "sunset", "neutral", "backlit"];

/// The body's thickness a SUBSURFACE preview mesh is judged at (m; props.rs `Dress::thickness`).
/// The meshes carry no baked thickness (a candle's colour alpha), so one constant: 2 cm, the
/// lit rim of a pillar candle where beeswax's ~1 cm red reach shows (props.rs BEESWAX). The
/// preview is then a candle-scale look at the material, not a 1 m ball of it (which would be
/// opaque, as a 1 m ball of wax is).
const SUBSURFACE_THICKNESS: f32 = 0.02;
/// A game set's row's defaults for a set with no row of its own: a dielectric's sheen (f0 0.04,
/// as most rows wear) and the game's `wear` porosity (how dark the rain makes it).
pub(crate) const SPECULAR: f32 = 0.5;
pub(crate) const POROSITY: f32 = 0.4;
/// The alpha cut of the opacity kind: the flower bed's (the game's flowers.rs `ALPHA_CUT`, which
/// its test holds this to).
pub const ALPHA_CUT: f32 = 0.4;
/// Frames drawn after a change: the temporal antialiasing's history settles in about this many
/// (its blend keeps a tenth of the new frame); then the preview idles.
pub const SETTLE_FRAMES: u32 = 24;
/// The largest side a frame may be.
pub(crate) const MAX_SIDE: u32 = 4096;
/// The largest side a map is uploaded at (the game's sets: props.rs).
pub(crate) const MAP_SIDE: u32 = 2048;

/// Where the key light comes from.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Key {
    /// The day's own sun, where the hour puts it.
    Sun,
    /// At a fixed angle to the view: radians round from the eye (0: from behind the eye, PI:
    /// from behind the mesh) and up.
    View { around: f32, up: f32 },
    /// No key light; the day's fill alone.
    Off,
}

struct Env {
    name: &'static str,
    hour: f32,
    key: Key,
    /// The fill as the island gives it (false), or greyed to the same luminance (true). Without
    /// the GI's probes the game's fill is its flat ambient, the sky's blue mixed with the
    /// island's grass bounce (daylight.rs `hemi_ground`, olive): right on the island, but under
    /// a mesh floating over nothing it turned oak green in `neutral` and the backlit front olive
    /// (seen 2026-12-08), and the game's default fill is the probes' anyway, not this mix. The
    /// sunset keeps its own: the evening's ground share is beige, and its warmth is the hour's.
    grey_fill: bool,
}

/// One row an environment; a new one is a row.
const ENVS: &[Env] = &[
    // The building menu's thumbnails' aim (thumbs.rs SUN_AZIMUTH, SUN_ELEVATION: upper left, in
    // front) under the early afternoon's light: the form reads, the lit side faces the eye.
    Env { name: "studio", hour: 13.0, key: Key::View { around: -0.75, up: 0.85 }, grey_fill: true },
    // The island's own afternoon, the sun where the clock puts it.
    Env { name: "outdoor", hour: 14.5, key: Key::Sun, grey_fill: true },
    // About six degrees up, an hour before the summer's 22:00 sunset.
    Env { name: "sunset", hour: 21.3, key: Key::Sun, grey_fill: false },
    // The sun behind the mesh, against the eye, a little above the view and 25 degrees aside,
    // so light coming through thin parts shows as a lit rim (the subsurface channel), in the
    // evening's lower fill so the rim reads against the unlit front.
    Env { name: "backlit", hour: 19.5, key: Key::View { around: std::f32::consts::PI + 0.44, up: 0.42 }, grey_fill: true },
    // The day's fill alone, for judging base colour without a highlight.
    Env { name: "neutral", hour: 13.0, key: Key::Off, grey_fill: true },
];

fn env(name: &str) -> &'static Env {
    ENVS.iter().find(|e| e.name == name).unwrap_or(&ENVS[0])
}

/// The orbit: Material Studio's yaw, pitch and distance about the origin (its Godot preview's
/// convention: the eye at (0, 0, distance) turned by pitch about x, then yaw about y).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Orbit {
    yaw: f32,
    pitch: f32,
    distance: f32,
}

impl Orbit {
    fn camera(&self) -> Camera {
        let mut c = Camera { yaw: self.yaw, pitch: self.pitch, near: 0.02, ..Default::default() };
        c.pos = c.rotation() * Vec3::new(0.0, 0.0, self.distance);
        c
    }
}

/// A direction from round-the-eye and up angles, the eye at `yaw` (thumbs.rs `dir`).
fn dir(azimuth: f32, elevation: f32) -> Vec3 {
    Vec3::new(azimuth.sin() * elevation.cos(), elevation.sin(), azimuth.cos() * elevation.cos())
}

/// The environment's light for the eye at `yaw`.
fn light(e: &Env, yaw: f32) -> Daylight {
    let mut l = Daylight::at(e.hour);
    match e.key {
        Key::Sun => {}
        Key::View { around, up } => {
            // Moved, not changed: the sky's sun follows the key so its disc and the haze's lobe
            // stand where the light comes from.
            let d = dir(yaw + around, up);
            l.key_dir = d;
            l.sun_dir = d;
        }
        Key::Off => l.key_light = Vec3::ZERO,
    }
    if e.grey_fill {
        l.ambient = Vec3::splat(luminance(l.ambient));
    }
    l
}

/// Rec. 709 luminance (the shaders' `vec3f(0.2126, 0.7152, 0.0722)`).
fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

// ---- the preview meshes, made as glb models (props.rs `Props::insert`) ----------------------------

/// A mesh as one part: positions, normals, uvs, white vertex colour (alpha 1: the SUBSURFACE
/// kind reads it as a thickness of `Dress::thickness`).
fn part(positions: Vec<[f32; 3]>, normals: Vec<[f32; 3]>, uvs: Vec<[f32; 2]>, indices: Vec<u32>) -> glb::Model {
    let (mut min, mut max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for p in &positions {
        min = min.min(Vec3::from(*p));
        max = max.max(Vec3::from(*p));
    }
    let colors = vec![[1.0; 4]; positions.len()];
    glb::Model {
        materials: vec![glb::Material { name: "preview".into(), base_color: [1.0; 4], image: None }],
        parts: vec![glb::Part { name: "preview".into(), material: 0, positions, normals, uvs, colors, indices }],
        min,
        max,
    }
}

/// A surface of revolution about y, `rings` x `segs` quads; `at(u, v)` -> (position, normal),
/// u round (0..1), v along (0..1). The uv is (u, v), the seam where u wraps.
fn lathe(segs: u32, rings: u32, at: impl Fn(f32, f32) -> (Vec3, Vec3)) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let (mut p, mut n, mut uv, mut ix) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for r in 0..=rings {
        for s in 0..=segs {
            let (u, v) = (s as f32 / segs as f32, r as f32 / rings as f32);
            let (pos, nor) = at(u, v);
            p.push(pos.into());
            n.push(nor.normalize_or_zero().into());
            uv.push([u, v]);
        }
    }
    let w = segs + 1;
    for r in 0..rings {
        for s in 0..segs {
            let (a, b, c, d) = (r * w + s, r * w + s + 1, (r + 1) * w + s, (r + 1) * w + s + 1);
            ix.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    (p, n, uv, ix)
}

/// Godot's preview meshes' sizes: a sphere of radius 0.5, a 1 m box, a 2 m plane facing +z, a
/// cylinder 0.5 round and 2 tall, a torus from 0.5 to 1.
fn mesh(name: &str) -> glb::Model {
    use std::f32::consts::{PI, TAU};
    match name {
        "cube" => {
            let (mut p, mut n, mut uv, mut ix) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            // Each face its own 0..1 square, the texture upright on the sides.
            for (normal, up) in [(Vec3::X, Vec3::Y), (Vec3::NEG_X, Vec3::Y), (Vec3::Z, Vec3::Y), (Vec3::NEG_Z, Vec3::Y), (Vec3::Y, Vec3::NEG_Z), (Vec3::NEG_Y, Vec3::Z)] {
                let right = up.cross(normal);
                let base = p.len() as u32;
                for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                    let pos = normal * 0.5 + right * (u - 0.5) + up * (0.5 - v);
                    p.push(pos.into());
                    n.push(normal.into());
                    uv.push([u, v]);
                }
                ix.extend_from_slice(&[base, base + 2, base + 1, base + 1, base + 2, base + 3]);
            }
            part(p, n, uv, ix)
        }
        "plane" => {
            let k = 64;
            let (p, n, uv, ix) = lathe(k, k, |u, v| (Vec3::new(u * 2.0 - 1.0, 1.0 - v * 2.0, 0.0), Vec3::Z));
            part(p, n, uv, ix)
        }
        "cylinder" => {
            let (mut p, mut n, mut uv, mut ix) = lathe(64, 16, |u, v| {
                let (s, c) = (u * TAU).sin_cos();
                (Vec3::new(s * 0.5, 1.0 - 2.0 * v, c * 0.5), Vec3::new(s, 0.0, c))
            });
            // The caps: a disc each, the texture laid flat across it.
            for (y, ny) in [(1.0f32, 1.0f32), (-1.0, -1.0)] {
                let base = p.len() as u32;
                p.push([0.0, y, 0.0]);
                n.push([0.0, ny, 0.0]);
                uv.push([0.5, 0.5]);
                for s in 0..=64u32 {
                    let (sn, c) = (s as f32 / 64.0 * TAU).sin_cos();
                    p.push([sn * 0.5, y, c * 0.5]);
                    n.push([0.0, ny, 0.0]);
                    uv.push([0.5 + sn * 0.5, 0.5 + c * 0.5]);
                }
                // Counter-clockwise seen from outside: round one way on the top, the other below.
                for s in 0..64u32 {
                    let (a, b) = (base + 1 + s, base + 2 + s);
                    ix.extend_from_slice(&if ny > 0.0 { [base, a, b] } else { [base, b, a] });
                }
            }
            part(p, n, uv, ix)
        }
        "torus" => {
            let (p, n, uv, ix) = lathe(96, 48, |u, v| {
                let (s, c) = (u * TAU).sin_cos();
                // Round the tube downward from its outer equator, so the lathe's quads face out.
                let (sv, cv) = (-v * TAU).sin_cos();
                let out = Vec3::new(s, 0.0, c);
                (out * (0.75 + 0.25 * cv) + Vec3::Y * 0.25 * sv, out * cv + Vec3::Y * sv)
            });
            part(p, n, uv, ix)
        }
        _ => {
            let (p, n, uv, ix) = lathe(128, 64, |u, v| {
                let (s, c) = (u * TAU).sin_cos();
                let (sp, cp) = (v * PI).sin_cos();
                let d = Vec3::new(s * sp, cp, c * sp);
                (d * 0.5, d)
            });
            part(p, n, uv, ix)
        }
    }
}

// ---- the session -------------------------------------------------------------------------------------

/// What the frame is drawn at: the options the renderer honours, as the game's Options make them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    pub graphics: Graphics,
    pub ao: crate::ao::Quality,
    pub aa: Aa,
    pub clouds: crate::sky::Quality,
}

impl Quality {
    /// The game's defaults (a fresh settings file: langsommar settings.rs `graphics`, `ao`, `aa`,
    /// `clouds`; its test `the_preview_draws_at_the_games_defaults` keeps them equal).
    pub fn game() -> Quality {
        use crate::quality::{Fire, Foliage, Mirror, RayTracing, RenderScale, ShadowTier};
        Quality {
            graphics: Graphics {
                render: RenderScale { preset: 1.0, height: None, raw: None },
                sharpen: Some(0.5),
                view_scale: 1.0,
                foliage: Foliage { range: 1.0, density: 1.0, falloff: 1.0, meadow: 0.5 },
                mirror: Mirror { steps: 20, refine: 4 },
                shadows: Some(ShadowTier { cascades: 2, res: 2048, distance: 130.0, lamps: 0, lights: crate::quality::BASE_LIGHTS }),
                fire: Fire::Volumetric,
                sss: true,
                gi: true,
                cloud_shadows: crate::cloud_shadow::Level::Off,
                ray_tracing: RayTracing::Off,
                traced_shadows: Default::default(),
                frame_gen: false,
            },
            ao: crate::ao::Quality::Medium,
            aa: Aa::Taa,
            clouds: crate::sky::Quality::Medium,
        }
    }
}

/// One map as the editor has it: RGBA8, rows packed, by Material Studio's channel id.
pub struct MapImage<'a> {
    pub channel: &'a str,
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

/// A colour channel goes up as sRGB (the albedo; the subsurface map is a colour too, as the game
/// uploads it), the rest as data.
pub(crate) fn srgb(channel: &str) -> bool {
    matches!(channel, "albedo" | "subsurface")
}

/// The frame's target: RGBA8 sRGB, its raw view for the (empty) interface pass. Shared with the
/// model preview (modelpreview.rs).
pub(crate) struct Target {
    pub(crate) size: (u32, u32),
    pub(crate) tex: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) ui: wgpu::TextureView,
}

impl Target {
    pub(crate) fn new(gpu: &Gpu, size: (u32, u32)) -> Target {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("matpreview"),
            size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SHOT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[gpu::raw_format(SHOT)],
        });
        let view = tex.create_view(&Default::default());
        let ui = gpu::raw_view(&tex);
        Target { size, tex, view, ui }
    }
}

/// A live material preview. Every setter records and restarts the settling; `frame` draws.
pub struct MaterialPreview {
    gpu: Gpu,
    renderer: Renderer,
    /// The preview meshes as props, made on first asking.
    models: HashMap<String, usize>,
    mesh: String,
    env: &'static Env,
    orbit: Orbit,
    uv: f32,
    size: (u32, u32),
    maps: HashMap<String, wgpu::TextureView>,
    /// Opacity is in the albedo's alpha: the alpha-cut kind.
    opacity: bool,
    /// A white map: the albedo of a material that has none.
    white: wgpu::TextureView,
    /// The mesh must be dressed again (a new material, mesh or uv scale).
    dirty: bool,
    /// Frames still to draw before the view has settled.
    settling: u32,
    target: Option<Target>,
    start: Instant,
}

impl MaterialPreview {
    /// On `gpu` (`Gpu::new(None)` for a device of the preview's own), at the game's defaults.
    pub fn new(gpu: Gpu) -> MaterialPreview {
        let q = Quality::game();
        let mut renderer = Renderer::new(&gpu, q.graphics, None, Box::new(crate::props::Bare));
        let white = crate::assets::upload_mips(&gpu, "matpreview white", &crate::assets::build_mips(crate::assets::Image { w: 1, h: 1, rgba: vec![255; 4] }, true), 0);
        Self::apply_quality(&gpu, &mut renderer, q);
        MaterialPreview {
            gpu,
            renderer,
            models: HashMap::new(),
            mesh: "sphere".into(),
            env: &ENVS[0],
            orbit: Orbit { yaw: 0.6, pitch: -0.35, distance: 1.7 },
            uv: 1.0,
            size: (512, 512),
            maps: HashMap::new(),
            opacity: false,
            white,
            dirty: true,
            settling: SETTLE_FRAMES,
            target: None,
            start: Instant::now(),
        }
    }

    pub(crate) fn apply_quality(gpu: &Gpu, r: &mut Renderer, q: Quality) {
        r.set_ao(q.ao);
        r.set_aa(q.aa);
        r.set_graphics(gpu, q.graphics, &mut NoWorld);
        r.sky.quality = q.clouds;
    }

    /// Draw at these options (the game's Options rows: the effects, the shadows, GTAO, ...).
    pub fn set_quality(&mut self, q: Quality) {
        Self::apply_quality(&self.gpu, &mut self.renderer, q);
        self.settling = SETTLE_FRAMES;
    }

    /// The device's adapter (the editor's status line).
    pub fn adapter(&self) -> &wgpu::AdapterInfo {
        &self.gpu.info
    }

    /// The material: its maps, opacity (if any) in the albedo's alpha. Maps of channels the game
    /// does not wear are left out (`WORN`).
    pub fn set_material(&mut self, maps: &[MapImage], opacity: bool) -> Result<(), String> {
        let mut views = HashMap::new();
        for m in maps.iter().filter(|m| WORN.contains(&m.channel)) {
            if m.width == 0 || m.height == 0 || m.rgba.len() != (m.width * m.height * 4) as usize {
                return Err(format!("{}: {} bytes is not {}x{} RGBA", m.channel, m.rgba.len(), m.width, m.height));
            }
            // As the game loads a set's PNG (props.rs `upload`): its mips, the same size cap.
            let mips = crate::assets::build_mips(crate::assets::Image { w: m.width, h: m.height, rgba: m.rgba.to_vec() }, srgb(m.channel));
            views.insert(m.channel.to_string(), crate::assets::upload_file(&self.gpu, m.channel, &mips, MAP_SIDE));
        }
        self.maps = views;
        self.opacity = opacity;
        self.dirty = true;
        self.settling = SETTLE_FRAMES;
        Ok(())
    }

    /// One of `MESHES`; anything else is the sphere.
    pub fn set_mesh(&mut self, name: &str) {
        let name = if MESHES.contains(&name) { name } else { "sphere" };
        if self.mesh != name {
            self.mesh = name.to_string();
            self.dirty = true;
            self.settling = SETTLE_FRAMES;
        }
    }

    /// One of `ENVIRONMENTS`; anything else is the studio.
    pub fn set_environment(&mut self, name: &str) {
        self.env = env(name);
        self.settling = SETTLE_FRAMES;
    }

    /// The orbit about the mesh: yaw, pitch (radians; negative looks down) and distance (m).
    pub fn set_camera(&mut self, yaw: f32, pitch: f32, distance: f32) {
        self.orbit = Orbit { yaw, pitch: pitch.clamp(-1.55, 1.55), distance: distance.clamp(0.3, 50.0) };
        self.settling = SETTLE_FRAMES;
    }

    /// Texture repeats across the mesh.
    pub fn set_uv_scale(&mut self, scale: f32) {
        self.uv = scale.clamp(0.01, 64.0);
        self.dirty = true;
        self.settling = SETTLE_FRAMES;
    }

    /// The frame's size in pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.size = (width.clamp(16, MAX_SIDE), height.clamp(16, MAX_SIDE));
        self.settling = SETTLE_FRAMES;
    }

    /// Whether the view is still settling after a change (`frame` would draw).
    pub fn settling(&self) -> bool {
        self.settling > 0
    }

    /// The next frame while the view settles: RGBA8, display-encoded, rows packed (width, height,
    /// pixels). None once it has settled (nothing would change). Err: the GPU reported an error.
    pub fn frame(&mut self) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        if self.settling == 0 {
            return Ok(None);
        }
        self.settling -= 1;
        self.draw().map(Some)
    }

    /// Draw one frame, settled or not.
    pub fn draw(&mut self) -> Result<(u32, u32, Vec<u8>), String> {
        let gpu = &self.gpu;
        let r = &mut self.renderer;
        let model = *self.models.entry(self.mesh.clone()).or_insert_with(|| r.props.insert(gpu, &format!("matpreview_{}", self.mesh), mesh(&self.mesh)));
        if self.dirty {
            let get = |c: &str| self.maps.get(c);
            let d = Dress {
                albedo: get("albedo").unwrap_or(&self.white),
                normal: get("normal"),
                roughness: get("roughness"),
                metallic: get("metallic"),
                ao: get("ao"),
                subsurface: get("subsurface"),
                cutout: self.opacity.then_some(ALPHA_CUT),
                uv: [self.uv, self.uv],
                specular: SPECULAR,
                porosity: POROSITY,
                thickness: SUBSURFACE_THICKNESS,
                tint: [1.0; 3],
            };
            r.props.dress(gpu, model, 0, &d);
            self.dirty = false;
        }
        r.props.clear();
        r.props.push(model, Mat4::IDENTITY, false);
        if self.target.as_ref().is_none_or(|t| t.size != self.size) {
            self.target = Some(Target::new(gpu, self.size));
        }
        let t = self.target.as_ref().expect("made above");
        let camera = self.orbit.camera();
        let light = light(self.env, self.orbit.yaw);
        r.frame(gpu, &FrameInput {
            camera: &camera,
            hour: self.env.hour,
            light: &light,
            time: self.start.elapsed().as_secs_f32(),
            render_size: t.size,
            output: Some(&t.view),
            output_format: SHOT,
            output_size: t.size,
            capture: None,
            ui_output: Some(&t.ui),
            ui_capture: None,
            fg_capture: None,
        }, &mut NoWorld);
        let px = crate::shot::read_rgba(gpu, &t.tex)?;
        // A failed pipeline still draws (CLAUDE.md): an error is said, never shown as a frame.
        let errors = gpu::take_gpu_error_lines();
        if !errors.is_empty() {
            return Err(format!("GPU ERROR {}", errors.join("; ")));
        }
        Ok(px)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_orbit_looks_at_the_origin_from_its_distance() {
        for (yaw, pitch) in [(0.0, 0.0), (0.6, -0.35), (-2.0, 1.2)] {
            let c = Orbit { yaw, pitch, distance: 1.7 }.camera();
            assert!((c.pos.length() - 1.7).abs() < 1e-4);
            assert!(c.forward().dot(-c.pos.normalize()) > 0.9999, "looks at the origin");
        }
        // Material Studio's default pitch (-0.35) is from above, as Godot's was.
        assert!(Orbit { yaw: 0.6, pitch: -0.35, distance: 1.7 }.camera().pos.y > 0.0);
    }

    #[test]
    fn backlit_keeps_the_sun_behind_the_mesh() {
        for yaw in [0.0, 1.0, 3.0, -2.0] {
            let eye = Orbit { yaw, pitch: -0.2, distance: 2.0 }.camera().pos.normalize();
            let l = light(env("backlit"), yaw);
            assert!(l.key_dir.dot(eye) < -0.5, "the key light comes from behind the mesh");
            assert!(l.key_dir.y > 0.0, "and from above the horizon");
            let st = light(env("studio"), yaw);
            assert!(st.key_dir.dot(eye) > 0.0, "the studio's key lights the side the eye sees");
        }
        assert_eq!(light(env("neutral"), 0.0).key_light, Vec3::ZERO);
        // A grey fill keeps its brightness and loses only its hue.
        let (day, grey) = (Daylight::at(13.0).ambient, light(env("neutral"), 0.0).ambient);
        assert!((luminance(grey) - luminance(day)).abs() < 1e-5 && grey.x == grey.y && grey.y == grey.z);
        assert_eq!(light(env("sunset"), 0.0).ambient, Daylight::at(21.3).ambient);
        assert!(Daylight::at(env("sunset").hour).key_dir.y > 0.0, "the sunset's sun is still up");
        assert_eq!(env("nonsense").name, "studio");
    }

    #[test]
    fn the_meshes_are_closed_and_well_formed() {
        for name in ["sphere", "cube", "plane", "cylinder", "torus"] {
            let m = mesh(name);
            let p = &m.parts[0];
            assert_eq!(p.positions.len(), p.normals.len());
            assert_eq!(p.positions.len(), p.uvs.len());
            assert!(p.indices.len() % 3 == 0 && p.indices.iter().all(|&i| (i as usize) < p.positions.len()), "{name}");
            assert!(p.normals.iter().all(|n| (Vec3::from(*n).length() - 1.0).abs() < 1e-3), "{name}: unit normals");
            // Outward winding (counter-clockwise seen from outside): each triangle's face normal
            // agrees with its vertices' normals.
            for t in p.indices.chunks_exact(3) {
                let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(p.positions[t[k] as usize]));
                let face = (b - a).cross(c - a);
                if face.length() < 1e-9 {
                    continue;
                }
                let n = Vec3::from(p.normals[t[0] as usize]) + Vec3::from(p.normals[t[1] as usize]) + Vec3::from(p.normals[t[2] as usize]);
                assert!(face.dot(n) > 0.0, "{name}: a triangle wound inward");
            }
        }
        assert!((mesh("sphere").max.y - 0.5).abs() < 1e-5);
    }

    /// The whole preview on a real device: a material dressed, a frame drawn, settled after
    /// SETTLE_FRAMES, and no GPU error. The orange albedo shows on the sphere at the frame's middle.
    #[test]
    fn a_material_draws_and_settles() {
        let (gpu, _) = Gpu::new(None);
        let mut p = MaterialPreview::new(gpu);
        p.resize(96, 64);
        let orange: Vec<u8> = [230u8, 120, 40, 255].repeat(16);
        p.set_material(&[MapImage { channel: "albedo", width: 4, height: 4, rgba: &orange }, MapImage { channel: "height", width: 4, height: 4, rgba: &orange }], false).unwrap();
        let mut frames = 0;
        let mut last = None;
        while let Some(f) = p.frame().unwrap() {
            frames += 1;
            last = Some(f);
        }
        assert_eq!(frames, SETTLE_FRAMES);
        let (w, h, px) = last.unwrap();
        assert_eq!((w, h, px.len()), (96, 64, 96 * 64 * 4));
        let mid = ((h / 2 * w + w / 2) * 4) as usize;
        let [r, g, b] = [px[mid], px[mid + 1], px[mid + 2]];
        assert!(r > g && g > b, "the middle is the orange sphere: {r} {g} {b}");
        assert!(p.set_material(&[MapImage { channel: "albedo", width: 4, height: 4, rgba: &[0; 3] }], false).is_err());
    }
}
