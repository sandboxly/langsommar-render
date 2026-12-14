//! THE POINT LIGHTS' SHADOWS (2026-12-08, the shadows row's "ultra"; the user: "On the max shadow
//! setting we can enable shadow casting from campfires, torches and candles").
//!
//! The candles in Storberga's dining room lit the porch roof outside through the wall, and the
//! ground under the deck through the boards (`Light::floor` stops only the second). A light that
//! casts (`Light::cast`) gets six depth faces about a fixed ORIGIN, one per axis direction, each a
//! layer of one 2D depth array: [`SLOTS`] lights x [`FACES`]. The lit shaders pick the face by the
//! major axis of (point - origin) and project analytically (common.wgsl `lamp_visibility`), the
//! same projection `face_view_proj` draws with ([`project`] is its CPU twin, and the tests hold
//! the two to each other): no cube map, so no cube-face convention to get wrong.
//!
//! FLICKER WITHOUT CRAWL. The Godot game cast no omni shadow because "a flickering omni shadow in
//! a canopy crawls". Here a flicker changes a light's energy only; the shadow's origin is PINNED
//! where the light was first seen and kept while the light stays within [`PIN`] of it (a shared
//! candle bulb, a fire's bulb), so its texels never move. A light marked [`Cast::Moving`] (the
//! torch and the candle in hand) is drawn again every frame from where it is.
//!
//! CACHED: a still light's faces are drawn once and again only when what casts into its reach
//! changes (the world's and the props' [`Casters`] hash) or its reach does. A light with nothing
//! in reach draws nothing and is read as unshadowed.
//!
//! The face's field of view is a little over 90 degrees ([`tan_half`]): a point near a face's
//! edge still has the whole PCF kernel inside that face, so no filter tap crosses into another.

use glam::{Mat4, Vec3, Vec4};

/// Lights whose faces are kept at once: the frame's four plus as many again, so walking between
/// rooms does not redraw a light that was one of the four a moment ago.
pub const SLOTS: usize = 8;
pub const FACES: usize = 6;
/// The faces' near plane (m): nothing closer to the light casts (the torch's own head is in hand
/// and casts nothing anyway).
pub const NEAR: f32 = 0.05;
/// How far a still light may wander from its pinned origin before the faces are drawn again from
/// where it is now (m). A shared candle bulb used to be its flames' flicker-weighted mean and
/// wobbled by centimetres; it is the plain mean since 2026-12-08, and the pin stays as a guard.
pub const PIN: f32 = 0.12;
/// A reach that changed by more than this share draws the faces again (their far plane).
const REACH_SLACK: f32 = 0.02;
/// Texels of the receiver's filter reach (common.wgsl `lamp_visibility`'s taps and the
/// bilinear compare): the face's field of view is widened by this many on every side.
pub const PCF_TEXELS: f32 = 2.5;

/// A light's owner (`Light::owner`, `Props::own_last`) when it has none: it sees every piece.
pub const NO_OWNER: u32 = 0;

/// Whether and how a light casts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cast {
    /// No shadow (the lightning, a firefly).
    None,
    /// Stands still: its faces are cached (a fire, a placed candle, a furnace).
    Still,
    /// Moves with the player: its faces are drawn every frame (the torch, the candle in hand).
    Moving,
}

/// tan of half the face's field of view: 1 (90 degrees) widened by the filter's reach.
pub fn tan_half(res: u32) -> f32 {
    1.0 + 2.0 * PCF_TEXELS / res as f32
}

/// Face `f`'s forward axis and the up its view is built with: +X, -X, +Y, -Y, +Z, -Z; up is +Y
/// except on the Y faces, where it is +Z. common.wgsl `lamp_face` builds the same two.
pub fn face_axes(f: usize) -> (Vec3, Vec3) {
    let axis = f / 2;
    let sign = if f % 2 == 0 { 1.0 } else { -1.0 };
    let mut fwd = Vec3::ZERO;
    fwd[axis] = sign;
    let up = if axis == 1 { Vec3::Z } else { Vec3::Y };
    (fwd, up)
}

/// The face's view-projection (depth 0..1, NOT reversed: the shadow pipelines' LessEqual).
pub fn face_view_proj(origin: Vec3, f: usize, far: f32, res: u32) -> Mat4 {
    let (fwd, up) = face_axes(f);
    let fov = 2.0 * tan_half(res).atan();
    Mat4::perspective_rh(fov, 1.0, NEAR, far.max(NEAR * 2.0)) * Mat4::look_to_rh(origin, fwd, up)
}

/// The face's planes for the casters' cull (inward; the four sides and the far plane).
pub fn face_planes(vp: Mat4) -> [Vec4; 5] {
    let r = |i: usize| vp.row(i);
    [r(3) + r(0), r(3) - r(0), r(3) + r(1), r(3) - r(1), r(3) - r(2)].map(|p| p / p.truncate().length())
}

/// The receiver's lookup, as common.wgsl `lamp_visibility` does it: (face, uv, depth) of `p`.
pub fn project(origin: Vec3, p: Vec3, far: f32, res: u32) -> (usize, [f32; 2], f32) {
    let d = p - origin;
    let a = d.abs();
    let axis = if a.x >= a.y && a.x >= a.z { 0 } else if a.y >= a.z { 1 } else { 2 };
    let f = axis * 2 + (d[axis] < 0.0) as usize;
    let (fwd, up) = face_axes(f);
    let s = fwd.cross(up);
    let u = s.cross(fwd);
    let w = d.dot(fwd);
    let cot = 1.0 / tan_half(res);
    let (x, y) = (d.dot(s) * cot / w, d.dot(u) * cot / w);
    let far = far.max(NEAR * 2.0);
    (f, [0.5 + 0.5 * x, 0.5 - 0.5 * y], far / (far - NEAR) * (1.0 - NEAR / w))
}

/// What casts into a light's reach, folded into one number: the world's layers and the props
/// each `add` what they would draw there. A different hash draws the faces again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Casters {
    pub hash: u64,
    pub count: u32,
}

impl Default for Casters {
    fn default() -> Casters {
        Casters { hash: 0xcbf2_9ce4_8422_2325, count: 0 }
    }
}

impl Casters {
    /// One caster: whatever numbers say what and where it is (its mesh, its pose).
    pub fn add(&mut self, words: &[u32]) {
        for w in words {
            for b in w.to_le_bytes() {
                self.hash = (self.hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        self.count += 1;
    }

    pub fn add_pose(&mut self, id: u32, m: &[f32; 16]) {
        let mut w = [0u32; 17];
        w[0] = id;
        for (o, v) in w[1..].iter_mut().zip(m) {
            *o = v.to_bits();
        }
        self.add(&w);
    }
}

/// The casters' depth bias in a face (the layers' lamp pipelines). Small: the receiver's normal
/// offset (common.wgsl `lamp_visibility`) does most of the work, scaled to the texel at its own
/// distance, which a constant in a perspective depth buffer cannot be.
pub const DEPTH_BIAS: wgpu::DepthBiasState = wgpu::DepthBiasState { constant: 2, slope_scale: 1.5, clamp: 0.0 };

/// Whether a box `b` (model space) posed by the columns `m` is inside every plane's half-space
/// somewhere (a face's cull; inward planes).
pub fn box_in_planes(b: &(Vec3, Vec3), m: &[f32; 16], planes: &[Vec4; 5]) -> bool {
    let col = |i: usize| Vec3::new(m[4 * i], m[4 * i + 1], m[4 * i + 2]);
    let corners: [Vec4; 8] = std::array::from_fn(|k| {
        let p = Vec3::new(if k & 1 == 0 { b.0.x } else { b.1.x }, if k & 2 == 0 { b.0.y } else { b.1.y }, if k & 4 == 0 { b.0.z } else { b.1.z });
        (col(0) * p.x + col(1) * p.y + col(2) * p.z + col(3)).extend(1.0)
    });
    planes.iter().all(|pl| corners.iter().any(|p| pl.dot(*p) >= 0.0))
}

/// Whether a box `b` (model space) posed by the columns `m` reaches into the sphere.
pub fn box_in_sphere(b: &(Vec3, Vec3), m: &[f32; 16], centre: Vec3, r: f32) -> bool {
    let col = |i: usize| Vec3::new(m[4 * i], m[4 * i + 1], m[4 * i + 2]);
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    for k in 0..8 {
        let p = Vec3::new(if k & 1 == 0 { b.0.x } else { b.1.x }, if k & 2 == 0 { b.0.y } else { b.1.y }, if k & 4 == 0 { b.0.z } else { b.1.z });
        let w = col(0) * p.x + col(1) * p.y + col(2) * p.z + col(3);
        (lo, hi) = (lo.min(w), hi.max(w));
    }
    centre.clamp(lo, hi).distance_squared(centre) <= r * r
}

/// One kept light.
#[derive(Clone, Copy, Debug)]
struct Slot {
    origin: Vec3,
    reach: f32,
    casters: Casters,
    moving: bool,
    /// The frame it was last given to a light (the least recent is given away first).
    used: u64,
    /// Its faces hold a drawing (false: never drawn, or nothing was in reach).
    drawn: bool,
    live: bool,
}

/// What the frame does with its lights' shadows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Per light, in the frame's order: its slot, origin and reach, None when it is read as
    /// unshadowed (it does not cast, or nothing is in its reach).
    pub lights: Vec<Option<(usize, Vec3, f32)>>,
    /// The slots whose six faces are drawn this frame.
    pub draw: Vec<usize>,
}

/// The slots between frames: which light each holds and whether its faces are current. Pure
/// bookkeeping, no GPU (unit-tested below).
#[derive(Debug)]
pub struct Cache {
    slots: [Slot; SLOTS],
}

impl Default for Cache {
    fn default() -> Cache {
        Cache { slots: [Slot { origin: Vec3::ZERO, reach: 0.0, casters: Casters::default(), moving: false, used: 0, drawn: false, live: false }; SLOTS] }
    }
}

impl Cache {
    /// Forget every drawing (a new world, the probe server's cut).
    pub fn clear(&mut self) {
        *self = Cache::default();
    }

    /// Give each light (`pos`, `reach`, `cast`) a slot for frame `frame`. `casters(light,
    /// origin, reach)` says what casts into a sphere now for the `light`th of `lights` (a
    /// fixture's own pieces cast into every light but its own).
    pub fn plan(&mut self, frame: u64, lights: &[(Vec3, f32, Cast)], mut casters: impl FnMut(usize, Vec3, f32) -> Casters) -> Plan {
        let mut plan = Plan::default();
        let mut taken = [false; SLOTS];
        for (li, &(pos, reach, cast)) in lights.iter().enumerate() {
            if cast == Cast::None || reach <= NEAR * 2.0 {
                plan.lights.push(None);
                continue;
            }
            let moving = cast == Cast::Moving;
            // the same light as before: a still one within its pin, a moving one in a moving slot
            let found = (0..SLOTS).filter(|&i| !taken[i] && self.slots[i].live && self.slots[i].moving == moving).min_by(|&a, &b| {
                self.slots[a].origin.distance_squared(pos).total_cmp(&self.slots[b].origin.distance_squared(pos))
            });
            let found = found.filter(|&i| moving || self.slots[i].origin.distance(pos) <= PIN);
            let i = match found {
                Some(i) => i,
                None => {
                    // the least recently used, an unused one first
                    let i = (0..SLOTS).filter(|&i| !taken[i]).min_by_key(|&i| (self.slots[i].live, self.slots[i].used)).expect("more slots than the frame's lights");
                    self.slots[i] = Slot { origin: pos, reach, casters: Casters::default(), moving, used: frame, drawn: false, live: true };
                    i
                }
            };
            taken[i] = true;
            let s = &mut self.slots[i];
            s.used = frame;
            let mut redraw = !s.drawn || moving;
            if moving {
                s.origin = pos;
            }
            if (s.reach - reach).abs() > s.reach * REACH_SLACK {
                s.reach = reach;
                redraw = true;
            }
            let now = casters(li, s.origin, s.reach);
            if now != s.casters {
                s.casters = now;
                redraw = true;
            }
            if now.count == 0 {
                // nothing to cast: no drawing, and the light reads unshadowed
                s.drawn = false;
                plan.lights.push(None);
                continue;
            }
            if redraw {
                s.drawn = true;
                plan.draw.push(i);
            }
            plan.lights.push(Some((i, s.origin, s.reach)));
        }
        plan
    }
}

/// The faces on the GPU: the depth array the lit shaders read (globals binding 13) and, per face,
/// the view the layers' shadow pipelines draw through (shadow.rs's layout: the same 96 bytes).
pub struct LampShadows {
    pub res: u32,
    pub views: Vec<wgpu::TextureView>,
    pub array_view: wgpu::TextureView,
    buf: wgpu::Buffer,
    pub binds: Vec<wgpu::BindGroup>,
    pub cache: Cache,
}

/// A face's uniform stride in its buffer (the device's uniform offset alignment).
const STRIDE: u64 = 256;

impl LampShadows {
    pub fn new(gpu: &crate::gpu::Gpu, layout: &wgpu::BindGroupLayout, res: u32) -> LampShadows {
        let d = &gpu.device;
        let n = (SLOTS * FACES) as u32;
        let tex = d.create_texture(&wgpu::TextureDescriptor {
            label: Some("lamp shadows"),
            size: wgpu::Extent3d { width: res, height: res, depth_or_array_layers: n },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: crate::shadow::SHADOW_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        ls_prof::gauge("lamp shadow MiB", (res as f64 * res as f64 * 4.0 * n as f64) / 1048576.0);
        let views = (0..n).map(|i| tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_array_layer: i, array_layer_count: Some(1), ..Default::default() })).collect();
        let array_view = tex.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("lamp shadow views"), size: STRIDE * n as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let binds = (0..n as u64)
            .map(|i| {
                d.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("lamp shadow view"),
                    layout,
                    entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &buf, offset: i * STRIDE, size: wgpu::BufferSize::new(96) }) }],
                })
            })
            .collect();
        LampShadows { res, views, array_view, buf, binds, cache: Cache::default() }
    }

    /// A blank array for the globals while no tier casts (two layers: an array view on every
    /// backend).
    pub fn blank(gpu: &crate::gpu::Gpu) -> wgpu::TextureView {
        gpu.device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("lamp shadows blank"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 2 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::shadow::SHADOW_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
    }

    /// Write slot `slot`'s six faces' views (the layers' vertex stages read the eye and the wind
    /// clock as the cascades' do: the rain chain sways in its shadow). Returns each face's
    /// view-projection.
    pub fn write_faces(&self, gpu: &crate::gpu::Gpu, slot: usize, origin: Vec3, reach: f32, eye_time: [f32; 4], wind: [f32; 4]) -> [Mat4; FACES] {
        std::array::from_fn(|f| {
            let vp = face_view_proj(origin, f, reach, self.res);
            let mut u = [0f32; 24];
            u[..16].copy_from_slice(&vp.to_cols_array());
            u[16..20].copy_from_slice(&eye_time);
            u[20..24].copy_from_slice(&wind);
            gpu.queue.write_buffer(&self.buf, (slot * FACES + f) as u64 * STRIDE, bytemuck::cast_slice(&u));
            vp
        })
    }
}

/// One face being drawn, as the layers' cull sees it.
pub struct LampFace {
    /// Its frustum (inward planes: four sides and the far plane).
    pub planes: [Vec4; 5],
    pub origin: Vec3,
    pub reach: f32,
    /// Which of this frame's drawn lights it is (< `DRAWS`): a layer that culls per light keeps
    /// one list per light drawn (`World::prepare_lamps` gave it the lights in this order).
    pub light: usize,
    /// The light's owner (`Light::owner`): its own fixture's pieces are not drawn into it.
    pub owner: u32,
}

/// The most lights whose faces are drawn in one frame: every light the frame lights (four).
pub const DRAWS: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;

    /// The receiver's analytic lookup lands on the texel and the depth the face's matrix drew.
    #[test]
    fn the_receiver_reads_what_the_face_drew() {
        let origin = Vec3::new(181.7, 2.4, 144.4);
        let (far, res) = (6.0, 512);
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        for _ in 0..2000 {
            let d = Vec3::new(rnd(), rnd(), rnd()) * 5.0;
            if d.length() < 0.2 {
                continue;
            }
            let p = origin + d;
            let (f, uv, depth) = project(origin, p, far, res);
            let c = face_view_proj(origin, f, far, res) * p.extend(1.0);
            let ndc = c.truncate() / c.w;
            assert!(c.w > 0.0, "in front of its face");
            assert!((ndc.x - (uv[0] * 2.0 - 1.0)).abs() < 1e-4 && (ndc.y - (1.0 - uv[1] * 2.0)).abs() < 1e-4, "uv {uv:?} against {ndc:?}");
            // f32 at Storberga's 180 m coordinates: 1e-5 measured apart, which is ~0.2 mm at 1 m
            // (d depth / d w = far*near/((far-near) w^2)), far under the faces' depth bias
            assert!((ndc.z - depth).abs() < 5e-5, "depth {depth} against {}", ndc.z);
            // the major axis keeps the whole filter inside the face
            let margin = PCF_TEXELS / res as f32;
            assert!(uv.iter().all(|u| *u >= margin * 0.99 && *u <= 1.0 - margin * 0.99), "{uv:?}");
        }
    }

    /// Every direction is in exactly the face its major axis names, and the faces' planes hold it.
    #[test]
    fn the_planes_hold_what_the_face_sees() {
        let o = Vec3::new(1.0, 2.0, 3.0);
        for f in 0..FACES {
            let (fwd, up) = face_axes(f);
            let p = o + fwd * 3.0 + up * 1.0;
            let planes = face_planes(face_view_proj(o, f, 10.0, 512));
            assert!(planes.iter().all(|pl| pl.dot(p.extend(1.0)) >= 0.0), "face {f}");
            assert!(planes.iter().any(|pl| pl.dot((o - fwd * 3.0).extend(1.0)) < 0.0), "face {f} sees behind");
            assert!(planes[4].dot((o + fwd * 11.0).extend(1.0)) < 0.0, "face {f}: past the reach");
        }
    }

    fn some(n: u32) -> Casters {
        let mut c = Casters::default();
        for i in 0..n {
            c.add(&[i]);
        }
        c
    }

    /// A still light is drawn once; its flicker (the same place) and a wobble inside the pin draw
    /// nothing; a change of what casts draws it again; past the pin it is drawn from where it is.
    #[test]
    fn a_still_light_is_drawn_once() {
        let mut c = Cache::default();
        let at = Vec3::new(1.0, 2.0, 3.0);
        let p = c.plan(1, &[(at, 4.5, Cast::Still)], |_, _, _| some(3));
        assert_eq!(p.draw.len(), 1);
        let p2 = c.plan(2, &[(at + Vec3::X * 0.05, 4.5, Cast::Still)], |_, _, _| some(3));
        assert!(p2.draw.is_empty(), "a wobble inside the pin is the same shadow");
        assert_eq!(p2.lights[0].unwrap().1, at, "the origin stays pinned");
        assert_eq!(c.plan(3, &[(at, 4.5, Cast::Still)], |_, _, _| some(4)).draw.len(), 1, "a chair moved");
        let p4 = c.plan(4, &[(at + Vec3::X * 0.5, 4.5, Cast::Still)], |_, _, _| some(4));
        assert_eq!(p4.draw.len(), 1);
        assert_eq!(p4.lights[0].unwrap().1, at + Vec3::X * 0.5);
    }

    /// A moving light is drawn every frame from where it is; a light with nothing in reach is
    /// read unshadowed and draws nothing; a light that does not cast takes no slot.
    #[test]
    fn moving_empty_and_none() {
        let mut c = Cache::default();
        for k in 0..3 {
            let at = Vec3::new(k as f32 * 0.3, 1.5, 0.0);
            let p = c.plan(k, &[(at, 13.0, Cast::Moving), (Vec3::ZERO, 5.0, Cast::Still), (Vec3::ONE, 5.0, Cast::None)], |_, o, _| if o == Vec3::ZERO { some(0) } else { some(2) });
            assert_eq!(p.draw.len(), 1, "only the torch");
            assert_eq!(p.lights[0].unwrap().1, at);
            assert!(p.lights[1].is_none() && p.lights[2].is_none());
        }
    }

    /// Lights that leave the frame's four keep their drawing while there are slots: coming back
    /// draws nothing.
    #[test]
    fn a_light_that_comes_back_is_still_drawn() {
        let mut c = Cache::default();
        let l = |i: usize| (Vec3::new(i as f32 * 3.0, 1.0, 0.0), 4.5, Cast::Still);
        assert_eq!(c.plan(1, &[l(0), l(1), l(2), l(3)], |_, _, _| some(1)).draw.len(), 4);
        assert_eq!(c.plan(2, &[l(4), l(5), l(6), l(7)], |_, _, _| some(1)).draw.len(), 4);
        assert!(c.plan(3, &[l(0), l(1), l(2), l(3)], |_, _, _| some(1)).draw.is_empty());
        // a ninth evicts the least recently used (4..7), not the four just used
        assert_eq!(c.plan(4, &[l(8), l(0)], |_, _, _| some(1)).draw.len(), 1);
        assert!(c.plan(5, &[l(1), l(2), l(3)], |_, _, _| some(1)).draw.is_empty());
    }
}
const _: () = assert!(SLOTS >= crate::renderer::POINT_SLOTS, "a cached shadow slot for every point light");
