//! A TOOL'S MODEL UNDER THE GAME'S LIGHT (2026-12-10, the user: "I would like to use the game's
//! renderer in Arbor Studio as well"; docs/arbor-ms-interop.md, step B). The sibling of
//! `matpreview` (Material Studio's one mesh): a whole model of several parts, each part dressed by
//! the tool with its own maps, seen from a free camera at a chosen hour of a clear day, drawn by
//! the game's own frame (renderer.rs `frame`: sky, sun, fog, cascades, GTAO, antialiasing, grade)
//! with no world, through the props' pipeline (props.rs `Props::dress`). Arbor Studio draws its
//! trees with it.
//!
//! EACH PART IS A MODEL OF ITS OWN: the props keep one `late` flag a model (the alpha-cut kind is
//! drawn after the depth prepass, laying its own depth), so a tree's cut-out leaf cards and its
//! opaque bark cannot share one. A part's model is replaced in place when the mesh changes
//! (`Props::replace`), so a tool editing live never piles up models.
//!
//! THE LIGHT is `Daylight::at(hour)` as the game computes it, the sun where the clock puts it, with
//! the island's own fill (matpreview greys its fill for a mesh floating over nothing; a tree stands
//! on the ground here). THE GROUND is a disc of one colour, optional, so the tree's shadow and the
//! GTAO at its foot read.
//!
//! WHAT IT DOES NOT DRAW (until step C moves the game's tree shading into this crate): the props'
//! shading has no per-vertex colour (a part's colour is one factor, `PartLook::tint`), no
//! backlight or subsurface on a cut-out card (one kind a part), and no wind.

use crate::camera::Camera;
use crate::daylight::Daylight;
use crate::glb;
use crate::gpu::{self, Gpu};
use crate::matpreview::{srgb, MapImage, MaterialPreview, Quality, Target, ALPHA_CUT, MAP_SIDE, MAX_SIDE, POROSITY, SETTLE_FRAMES, SPECULAR};
use crate::props::Dress;
use crate::renderer::{FrameInput, Renderer, SHOT};
use crate::world::NoWorld;
use glam::{Mat4, Vec3};
use std::collections::HashMap;
use std::time::Instant;

/// The ground's name among the parts' models.
const GROUND: &str = "modelpreview_ground";
/// The translucent kind's body thickness when a part wears a subsurface map (m): a leaf's.
const LEAF_THICKNESS: f32 = 0.0005;

/// How a part is worn: its cut, texture repeats and colour factor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartLook {
    /// The albedo's alpha cuts holes (a leaf card).
    pub cutout: bool,
    /// Texture repeats across the part's uvs.
    pub uv: [f32; 2],
    /// The albedo's colour factor, linear (white: the map as it is).
    pub tint: [f32; 3],
}

impl Default for PartLook {
    fn default() -> Self {
        PartLook { cutout: false, uv: [1.0, 1.0], tint: [1.0; 3] }
    }
}

/// One part's uploaded maps and look.
struct Worn {
    maps: HashMap<String, wgpu::TextureView>,
    look: PartLook,
    dirty: bool,
}

/// A live preview of a tool's model. Every setter records and restarts the settling; `frame` draws.
pub struct ModelPreview {
    gpu: Gpu,
    renderer: Renderer,
    /// The props' model of each part, made on first asking and replaced in place after.
    models: Vec<usize>,
    /// How many of `models` the current mesh uses.
    parts: usize,
    worn: Vec<Worn>,
    /// The ground disc's model, whether it must be dressed, and its colour (linear).
    ground: Option<(usize, bool, [f32; 3])>,
    white: wgpu::TextureView,
    camera: Camera,
    hour: f32,
    size: (u32, u32),
    settling: u32,
    target: Option<Target>,
    start: Instant,
}

impl ModelPreview {
    /// On `gpu` (`Gpu::new(None)` for a device of the preview's own), at the game's defaults.
    pub fn new(gpu: Gpu) -> ModelPreview {
        let mut renderer = Renderer::new(&gpu, Quality::game().graphics, None, Box::new(crate::props::Bare));
        MaterialPreview::apply_quality(&gpu, &mut renderer, Quality::game());
        let white = crate::assets::upload_mips(&gpu, "modelpreview white", &crate::assets::build_mips(crate::assets::Image { w: 1, h: 1, rgba: vec![255; 4] }, true), 0);
        let camera = Camera { fov: 40f32.to_radians(), near: 0.05, ..Default::default() };
        ModelPreview { gpu, renderer, models: vec![], parts: 0, worn: vec![], ground: None, white, camera, hour: 13.0, size: (512, 512), settling: SETTLE_FRAMES, target: None, start: Instant::now() }
    }

    /// The device's adapter (the tool's status line).
    pub fn adapter(&self) -> &wgpu::AdapterInfo {
        &self.gpu.info
    }

    /// Draw at these options (the game's Options rows).
    pub fn set_quality(&mut self, q: Quality) {
        MaterialPreview::apply_quality(&self.gpu, &mut self.renderer, q);
        self.settling = SETTLE_FRAMES;
    }

    /// The model: its parts in the model's own space (metres, +Y up, as glTF and the game). A
    /// part keeps what it wears (`set_part`) across a new mesh, by its index.
    pub fn set_model(&mut self, parts: Vec<glb::Part>) {
        for (i, mut p) in parts.into_iter().enumerate() {
            p.material = 0;
            if p.colors.len() != p.positions.len() {
                p.colors = vec![[1.0; 4]; p.positions.len()];
            }
            let name = format!("modelpreview_{i}");
            let m = model_of(&name, p);
            if let Some(&slot) = self.models.get(i) {
                self.renderer.props.replace(&self.gpu, slot, &name, m);
            } else {
                let slot = self.renderer.props.insert(&self.gpu, &name, m);
                self.models.push(slot);
            }
            if self.worn.len() <= i {
                self.worn.push(Worn { maps: HashMap::new(), look: PartLook::default(), dirty: true });
            }
            self.worn[i].dirty = true;
            self.parts = i + 1;
        }
        self.settling = SETTLE_FRAMES;
    }

    /// How many parts the model has.
    pub fn parts(&self) -> usize {
        self.parts
    }

    /// What part `part` wears: its maps by Material Studio's channel ids (albedo, normal,
    /// roughness, metallic, ao, subsurface; others are left out) and its look. A subsurface map
    /// on a part that is not cut out wears the translucent kind; on a cut-out card it is not shown
    /// (the props have one kind a part: step C).
    pub fn set_part(&mut self, part: usize, maps: &[MapImage], look: PartLook) -> Result<(), String> {
        let w = self.worn.get_mut(part).ok_or_else(|| format!("no part {part}"))?;
        let mut views = HashMap::new();
        for m in maps.iter().filter(|m| crate::matpreview::WORN.contains(&m.channel) && m.channel != "opacity") {
            if m.width == 0 || m.height == 0 || m.rgba.len() != (m.width * m.height * 4) as usize {
                return Err(format!("{}: {} bytes is not {}x{} RGBA", m.channel, m.rgba.len(), m.width, m.height));
            }
            let mips = crate::assets::build_mips(crate::assets::Image { w: m.width, h: m.height, rgba: m.rgba.to_vec() }, srgb(m.channel));
            views.insert(m.channel.to_string(), crate::assets::upload_file(&self.gpu, m.channel, &mips, MAP_SIDE));
        }
        w.maps = views;
        w.look = look;
        w.dirty = true;
        self.settling = SETTLE_FRAMES;
        Ok(())
    }

    /// Changes only a part's look (no new maps).
    pub fn set_part_look(&mut self, part: usize, look: PartLook) {
        if let Some(w) = self.worn.get_mut(part) {
            if w.look != look {
                w.look = look;
                w.dirty = true;
                self.settling = SETTLE_FRAMES;
            }
        }
    }

    /// A ground disc of `radius` metres about the origin in one colour (sRGB bytes), or none.
    pub fn set_ground(&mut self, ground: Option<(f32, [u8; 3])>) {
        match ground {
            None => self.ground = None,
            Some((radius, rgb)) => {
                let model = disc(radius.max(0.5));
                let slot = match self.ground {
                    Some((slot, _, _)) => {
                        self.renderer.props.replace(&self.gpu, slot, GROUND, model);
                        slot
                    }
                    None => self.renderer.props.insert(&self.gpu, GROUND, model),
                };
                self.ground = Some((slot, true, rgb.map(linear)));
            }
        }
        self.settling = SETTLE_FRAMES;
    }

    /// The eye: where it stands, its yaw and pitch (radians; the game's convention: yaw about +Y,
    /// 0 looking down -Z, pitch up positive) and its vertical field of view (radians).
    pub fn set_view(&mut self, eye: [f32; 3], yaw: f32, pitch: f32, fov: f32) {
        let c = Camera { pos: Vec3::from(eye), yaw, pitch: pitch.clamp(-1.55, 1.55), fov: fov.clamp(0.05, 2.5), ..self.camera };
        if (c.pos, c.yaw, c.pitch, c.fov) != (self.camera.pos, self.camera.yaw, self.camera.pitch, self.camera.fov) {
            self.camera = c;
            self.settling = SETTLE_FRAMES;
        }
    }

    /// The hour of a clear midsummer day the light is the game's at (0..24).
    pub fn set_hour(&mut self, hour: f32) {
        let h = hour.rem_euclid(24.0);
        if h != self.hour {
            self.hour = h;
            self.settling = SETTLE_FRAMES;
        }
    }

    /// The frame's size in pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        let s = (width.clamp(16, MAX_SIDE), height.clamp(16, MAX_SIDE));
        if s != self.size {
            self.size = s;
            self.settling = SETTLE_FRAMES;
        }
    }

    /// Whether the view is still settling after a change (`frame` would draw).
    pub fn settling(&self) -> bool {
        self.settling > 0
    }

    /// The next frame while the view settles (width, height, RGBA8 display-encoded, rows packed);
    /// None once it has settled. Err: the GPU reported an error.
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
        for (i, w) in self.worn.iter_mut().enumerate().take(self.parts) {
            if !w.dirty {
                continue;
            }
            let get = |c: &str| w.maps.get(c);
            let cut = w.look.cutout;
            let d = Dress {
                albedo: get("albedo").unwrap_or(&self.white),
                normal: get("normal"),
                roughness: get("roughness"),
                metallic: get("metallic"),
                ao: get("ao"),
                subsurface: if cut { None } else { get("subsurface") },
                cutout: cut.then_some(ALPHA_CUT),
                uv: w.look.uv,
                specular: SPECULAR,
                porosity: POROSITY,
                thickness: LEAF_THICKNESS,
                tint: w.look.tint,
            };
            r.props.dress(gpu, self.models[i], 0, &d);
            w.dirty = false;
        }
        if let Some((slot, dirty, tint)) = &mut self.ground {
            if *dirty {
                // one colour: a white albedo under the ground's colour factor
                let d = Dress { albedo: &self.white, normal: None, roughness: None, metallic: None, ao: None, subsurface: None, cutout: None, uv: [1.0, 1.0], specular: SPECULAR, porosity: POROSITY, thickness: 0.0, tint: *tint };
                r.props.dress(gpu, *slot, 0, &d);
                *dirty = false;
            }
        }
        r.props.clear();
        for &m in &self.models[..self.parts] {
            r.props.push(m, Mat4::IDENTITY, false);
        }
        if let Some((slot, _, _)) = self.ground {
            r.props.push(slot, Mat4::IDENTITY, false);
        }
        if self.target.as_ref().is_none_or(|t| t.size != self.size) {
            self.target = Some(Target::new(gpu, self.size));
        }
        let t = self.target.as_ref().expect("made above");
        let light = Daylight::at(self.hour);
        r.frame(gpu, &FrameInput {
            camera: &self.camera,
            hour: self.hour,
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

/// One part as a model of its own.
fn model_of(name: &str, p: glb::Part) -> glb::Model {
    let (mut min, mut max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for q in &p.positions {
        min = min.min(Vec3::from(*q));
        max = max.max(Vec3::from(*q));
    }
    if p.positions.is_empty() {
        (min, max) = (Vec3::ZERO, Vec3::ZERO);
    }
    glb::Model { materials: vec![glb::Material { name: name.into(), base_color: [1.0; 4], image: None }], parts: vec![p], min, max }
}

/// sRGB byte to linear.
fn linear(c: u8) -> f32 {
    let v = c as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// A flat disc on y = 0 facing up.
fn disc(radius: f32) -> glb::Model {
    use std::f32::consts::TAU;
    let segs = 96u32;
    let (mut positions, mut normals, mut uvs, mut indices) = (vec![[0.0, 0.0, 0.0]], vec![[0.0, 1.0, 0.0]], vec![[0.5, 0.5]], vec![]);
    for s in 0..=segs {
        let (sn, cs) = (s as f32 / segs as f32 * TAU).sin_cos();
        positions.push([sn * radius, 0.0, cs * radius]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([0.5 + sn * 0.5, 0.5 + cs * 0.5]);
    }
    for s in 0..segs {
        // counter-clockwise seen from above
        indices.extend_from_slice(&[0, s + 1, s + 2]);
    }
    let colors = vec![[1.0; 4]; positions.len()];
    model_of(GROUND, glb::Part { name: GROUND.into(), material: 0, positions, normals, uvs, colors, indices })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A quad facing +z, 2 m wide, standing on the ground.
    fn quad() -> glb::Part {
        glb::Part {
            name: "q".into(),
            material: 0,
            positions: vec![[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 2.0, 0.0], [1.0, 2.0, 0.0]],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
            colors: vec![],
            indices: vec![0, 1, 2, 2, 1, 3],
        }
    }

    /// On a real device: two parts (an orange opaque one and a cut-out one whose left half is a
    /// hole), a frame drawn and settled, no GPU error; replacing the mesh keeps the model count.
    #[test]
    fn a_model_draws_its_parts_and_settles() {
        let (gpu, _) = Gpu::new(None);
        let mut p = ModelPreview::new(gpu);
        p.resize(96, 64);
        p.set_hour(13.0);
        p.set_view([0.0, 1.0, 5.0], 0.0, 0.0, 40f32.to_radians());
        let mut right = quad();
        for q in &mut right.positions {
            q[0] += 2.5;
        }
        p.set_model(vec![quad(), right]);
        let orange: Vec<u8> = [230u8, 120, 40, 255].repeat(16);
        p.set_part(0, &[MapImage { channel: "albedo", width: 4, height: 4, rgba: &orange }], PartLook::default()).unwrap();
        let half: Vec<u8> = (0..16).flat_map(|i| [40u8, 160, 60, if i % 4 < 2 { 0 } else { 255 }]).collect();
        p.set_part(1, &[MapImage { channel: "albedo", width: 4, height: 4, rgba: &half }], PartLook { cutout: true, ..Default::default() }).unwrap();
        p.set_ground(Some((10.0, [90, 110, 60])));
        let mut frames = 0;
        let mut last = None;
        while let Some(f) = p.frame().unwrap() {
            frames += 1;
            last = Some(f);
        }
        assert_eq!(frames, SETTLE_FRAMES);
        let (w, h, px) = last.unwrap();
        let at = |x: u32, y: u32| {
            let i = ((y * w + x) * 4) as usize;
            [px[i], px[i + 1], px[i + 2]]
        };
        let [r, g, b] = at(w / 2, h / 2);
        assert!(r > g && g > b, "the middle is the orange quad: {r} {g} {b}");
        let models = p.renderer.props.bounds.len();
        p.set_model(vec![quad(), quad()]);
        assert_eq!(p.renderer.props.bounds.len(), models, "a new mesh replaces the old in place");
        assert!(p.frame().unwrap().is_some(), "a new mesh settles again");
    }
}
