//! The wind's tier (phase 74): which swaying plants stand in the per-frame WIND structure, and
//! where, so a traced shadow or mirror image moves with the raster's swaying tree.
//!
//! THE SWAY IS THE ENGINE'S OWN (langsommar `shaders/wind.wgsl`, the user's decision that the
//! look follows the engine's shaders), reproduced on the CPU as ONE AFFINE A PLANT. The raster
//! bends every vertex on its own (a Pivot Painter chain of up to four elements; a blade leaning
//! by the 1.7th power of its height); a TLAS instance has one 3x4. What a 3x4 can carry:
//!
//! - a TREE ([`Sway::Chain`], not root stems): wind.wgsl's trunk element, the root of every
//!   vertex's chain. It turns the whole tree about the trunk's pivot, by an angle that grows
//!   along the trunk (`along`, 0 at the pivot, 1 at its extent). One rotation about the pivot by
//!   that angle at [`Chain::reach`], an along fitted to the mesh's own vertices
//!   ([`fit_reach`]: least squares on the displacement), puts the crown where the raster's is on
//!   average. The branches' and twigs' own swing and the leaves' flutter are per-element and
//!   stay the raster's alone (centimetres at the crown; the canopy's agreement is measured).
//! - a CLUMP whose stems are its roots ([`Chain::stems`]: the ferns, the reeds): every stem
//!   swings as a branch on its own clock. One rotation about the clump's mean root, at the
//!   first stem's clock: the clump leans as a whole, its stems not out of step.
//! - the GROUND COVER ([`Sway::Cover`], wind.wgsl `foliage_wind`): the displacement at the
//!   blade's full height, as a shear of the mesh's y against its root (linear where the raster's
//!   is the 1.7th power: right at the tip, ahead of it below), the dip `|d|^2 / 2h` left out
//!   (second order), and the per-vertex phase replaced by the mesh's mean.
//!
//! NOT BUCKETED. Godot's tracer computed 128 shear matrices and gave every plant one by its
//! phase, because its GDScript could not afford a matrix a plant. Here a plant's affine is a few
//! sines (the whole held set, ~7k, is well under a millisecond: measured in the phase's entry),
//! and the TLAS needs a 3x4 an instance anyway, so each plant gets its own, at its own gust.
//!
//! WHO IS HELD ([`select`]): the nearest swaying plants of each kind, cover within 24 m (6000)
//! and trees within 80 m (1024) (`tiers::WindReach`), chosen again when the eye has moved
//! [`RESELECT_M`] from where it chose (or the plants changed). A held plant's rest copy is TAKEN
//! (STATIC) or absent (MID) by its row (`tiers::Row::copies`), so choosing again rebuilds MID
//! and rewrites STATIC's rows; between choices only the WIND structure is rebuilt, every frame.

use crate::instance::{self, from_pos_scale_quat};
use crate::scene::Placement;
use crate::tiers::{Tier, Wind, WindReach};

// wind.wgsl's constants (langsommar's rt tests compare them with the shader's text).
pub const TREE_WIND_DIR: [f32; 2] = [0.82, 0.57];
pub const TREE_WIND_SPEED: f32 = 1.1;
pub const TREE_GUST_VEL: [f32; 2] = [2.62, 1.82];
pub const TREE_GUST_CELL: f32 = 0.02;
pub const TREE_GUST_FLOOR: f32 = 0.25;
pub const TREE_WAVE: [f32; 2] = [0.61, 0.43];
pub const TREE_TRUNK_RATE: f32 = 1.2;
/// wind.wgsl `blow`: the force's reference strength and scale (the noon wind, a calm day).
pub const FORCE_STRENGTH: f32 = 0.15;
pub const FORCE_SCALE: f32 = 0.25;

/// The eye moves this far (m) from where the wind last chose, and it chooses again (the plan's
/// 5 m: a MID rebuild costs ~6 ms, phase 72, so not every frame).
pub const RESELECT_M: f32 = 5.0;

/// A CUT: the eye jumped (a teleport, a respawn, a probe's new pose) by more than this in one
/// frame, or turned by more than [`CUT_COS`]'s angle. The wind's choice is made again at once
/// (phase 88a: before, a player moved far traced the old place's choice until the worker's job
/// landed, ~45 frames). Walking moves 7.5 cm a frame at 60 fps and the fly probe a few tenths of
/// a metre; a hard mouse flick turns 30 degrees in a frame at 30 fps. (Phase 84's numbers, made
/// for the path tracer's history, now on `rt-advanced`.)
pub const CUT_METRES: f32 = 3.0;
pub const CUT_COS: f32 = 0.866;

/// Whether this frame is a cut: the eye moved `moved` metres, and its forward vectors' cosine.
pub fn is_cut(moved: f32, cos: f32) -> bool {
    moved > CUT_METRES || cos < CUT_COS
}

/// What the wind is this frame: the raster's `Globals` (`cam_pos` and its w, the clock; `wind`'s
/// x scale and y strength).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Now {
    pub eye: [f32; 3],
    pub clock: f32,
    pub scale: f32,
    pub strength: f32,
}

/// A pivot chain's root element, as the tracer leans it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chain {
    /// The element's joint and direction in mesh space, its length (m).
    pub pivot: [f32; 3],
    pub axis: [f32; 3],
    pub extent: f32,
    /// Its index in the mesh's pivot table (the branch clock's phase).
    pub element: f32,
    /// WindMesh b.x (the trunk's bend), b.y (a branch's, which a root stem swings with).
    pub trunk: f32,
    pub branch: f32,
    /// WindMesh a.zw: the near sway fades out between these (m from the eye).
    pub fade: [f32; 2],
    /// WindMesh c.x (`trunk_keep`: the trunk sways at any distance) and c.y (`root_stems`).
    pub keep: f32,
    pub stems: bool,
    /// The along at which one rotation stands for the trunk's growing one ([`fit_reach`]).
    pub reach: f32,
}

/// wind.wgsl `foliage_wind`'s numbers for one mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cover {
    /// WindMesh b: height, amount, speed, scatter; c.x: calm.
    pub height: f32,
    pub amount: f32,
    pub speed: f32,
    pub scatter: f32,
    pub calm: f32,
    /// The mesh's mean per-vertex phase (its uv.x).
    pub phase: f32,
}

/// How a mesh sways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sway {
    Still,
    Chain(Chain),
    Cover(Cover),
}

type V3 = [f32; 3];
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V3, k: f32) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn normalize(a: V3) -> V3 {
    mul(a, 1.0 / dot(a, a).sqrt().max(1e-12))
}
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// wind.wgsl `quat_inv_rotate`.
fn quat_inv_rotate(q: [f32; 4], v: V3) -> V3 {
    let u = [-q[0], -q[1], -q[2]];
    add(v, mul(cross(u, add(cross(u, v), mul(v, q[3]))), 2.0))
}

/// wind.wgsl `gust_hash` (u32 arithmetic, wrapping as WGSL's does).
fn gust_hash(x: i32, y: i32) -> f32 {
    let mut n = (x as u32).wrapping_mul(374761393).wrapping_add((y as u32).wrapping_mul(668265263));
    n = (n ^ (n >> 16)).wrapping_mul(0x45d9f3b);
    n = (n ^ (n >> 16)).wrapping_mul(0x45d9f3b);
    (n ^ (n >> 16)) as f32 / 4294967296.0
}

/// wind.wgsl `ls_gust`: 50 m cells of value noise drifting downwind.
pub fn gust(root: [f32; 2], wc: f32) -> f32 {
    let p = [(root[0] - wc * TREE_GUST_VEL[0]) * TREE_GUST_CELL, (root[1] - wc * TREE_GUST_VEL[1]) * TREE_GUST_CELL];
    let i = [p[0].floor(), p[1].floor()];
    let f = [p[0] - i[0], p[1] - i[1]];
    let f = [f[0] * f[0] * (3.0 - 2.0 * f[0]), f[1] * f[1] * (3.0 - 2.0 * f[1])];
    let c = [i[0] as i32, i[1] as i32];
    let n = mix(mix(gust_hash(c[0], c[1]), gust_hash(c[0] + 1, c[1]), f[0]), mix(gust_hash(c[0], c[1] + 1), gust_hash(c[0] + 1, c[1] + 1), f[0]), f[1]);
    TREE_GUST_FLOOR + (1.0 - TREE_GUST_FLOOR) * n
}

/// Rodrigues, as a 3x3 (rows): wind.wgsl `rotate_about`.
fn rotation(axis: V3, ang: f32) -> [V3; 3] {
    let (s, c) = ang.sin_cos();
    let [x, y, z] = axis;
    let t = 1.0 - c;
    [[c + x * x * t, x * y * t - z * s, x * z * t + y * s], [y * x * t + z * s, c + y * y * t, y * z * t - x * s], [z * x * t - y * s, z * y * t + x * s, c + z * z * t]]
}

/// The affine (row-major 3x4) that turns about `p` by `r`.
fn about(r: [V3; 3], p: V3) -> [f32; 12] {
    let rp = [dot(r[0], p), dot(r[1], p), dot(r[2], p)];
    [r[0][0], r[0][1], r[0][2], p[0] - rp[0], r[1][0], r[1][1], r[1][2], p[1] - rp[1], r[2][0], r[2][1], r[2][2], p[2] - rp[2]]
}

/// `a` after `b` (row-major 3x4s, the bottom row 0 0 0 1).
pub fn compose(a: &[f32; 12], b: &[f32; 12]) -> [f32; 12] {
    let mut o = [0.0; 12];
    for r in 0..3 {
        for c in 0..4 {
            let mut v = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c];
            if c == 3 {
                v += a[r * 4 + 3];
            }
            o[r * 4 + c] = v;
        }
    }
    o
}

impl Chain {
    /// The root element's angle at along 1 and the axis it turns about, in mesh space: wind.wgsl
    /// `blow`'s chain loop at depth 0. `ps`, `q`: the instance's position and scale, rotation.
    pub fn angle(&self, ps: [f32; 4], q: [f32; 4], now: &Now) -> (V3, f32) {
        let root = [ps[0], ps[2]];
        let dist = dot(sub([ps[0], ps[1], ps[2]], now.eye), sub([ps[0], ps[1], ps[2]], now.eye)).sqrt();
        let ww = 1.0 - smoothstep(self.fade[0], self.fade[1], dist);
        let wt = mix(ww, 1.0, self.keep);
        if ww <= 0.0 && wt <= 0.0 {
            return ([1.0, 0.0, 0.0], 0.0);
        }
        let wc = now.clock;
        let g = gust(root, wc);
        let force = now.strength / FORCE_STRENGTH * (0.6 + 0.4 * now.scale / FORCE_SCALE);
        let wl = normalize(quat_inv_rotate(q, [TREE_WIND_DIR[0], 0.0, TREE_WIND_DIR[1]]));
        let wave = root[0] * TREE_WAVE[0] + root[1] * TREE_WAVE[1];
        if !self.stems {
            let tc = cross([0.0, 1.0, 0.0], wl);
            let raxis = if dot(tc, tc) > 1e-4 { normalize(tc) } else { [1.0, 0.0, 0.0] };
            let sway = g * (0.5 + 0.5 * (wc * TREE_TRUNK_RATE - wave).sin());
            (raxis, self.trunk * force * wt * sway)
        } else {
            let c = cross(self.axis, wl);
            let raxis = if dot(c, c) > 0.01 { normalize(c) } else { normalize(add(cross(self.axis, [0.0, 1.0, 0.0]), [1e-4; 3])) };
            let freq = 1.6 / self.extent.max(0.25).sqrt();
            let ph = dot(self.pivot, [1.37, 0.71, 2.13]) + self.element * 0.618;
            let pt = wc * TREE_WIND_SPEED * freq + ph - wave;
            (raxis, self.branch * force * ww * g * (0.35 + 0.65 * (0.7 * pt.sin() + 0.3 * (pt * 2.3).sin())))
        }
    }

    /// The mesh-space affine: one turn about the pivot by the angle at [`Chain::reach`].
    pub fn affine(&self, ps: [f32; 4], q: [f32; 4], now: &Now) -> [f32; 12] {
        let (axis, ang) = self.angle(ps, q, now);
        about(rotation(axis, ang * self.reach), self.pivot)
    }

    /// Where wind.wgsl's root element alone puts a mesh-space vertex (the trunk's turn with the
    /// along growing: what [`Chain::affine`] stands in for). For the tests and the fit.
    pub fn exact(&self, v: V3, ps: [f32; 4], q: [f32; 4], now: &Now) -> V3 {
        let (axis, ang) = self.angle(ps, q, now);
        let along = (dot(sub(v, self.pivot), self.axis) / self.extent.max(0.05)).clamp(0.0, 1.0);
        let r = rotation(axis, ang * along);
        let d = sub(v, self.pivot);
        add(self.pivot, [dot(r[0], d), dot(r[1], d), dot(r[2], d)])
    }
}

/// The along at which one rotation about the pivot best stands for the trunk's growing one over
/// `points` (mesh space): for small angles a point at along `a` and distance `r` from the pivot
/// moves `ang * a * r`, the one rotation `ang * A * r`, so least squares gives
/// `A = sum(a r^2) / sum(r^2)`: the crown's far, heavy points decide. 1 for no points.
pub fn fit_reach(pivot: V3, axis: V3, extent: f32, points: impl IntoIterator<Item = V3>) -> f32 {
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for p in points {
        let d = sub(p, pivot);
        let a = (dot(d, axis) / extent.max(0.05)).clamp(0.0, 1.0) as f64;
        let r2 = dot(d, d) as f64;
        num += a * r2;
        den += r2;
    }
    if den > 0.0 { (num / den) as f32 } else { 1.0 }
}

impl Cover {
    /// wind.wgsl `foliage_wind`'s displacement at the blade's full height, mesh space.
    pub fn top(&self, ps: [f32; 4], q: [f32; 4], now: &Now) -> V3 {
        let root = [ps[0], ps[2]];
        let wc = now.clock;
        let ph = ps[0] * 0.14 + ps[2] * 0.11 + self.phase * self.scatter;
        let t = wc * self.speed;
        let dir = TREE_WIND_DIR;
        let along = root[0] * dir[0] + root[1] * dir[1] - wc * 3.2;
        let across = root[0] * -dir[1] + root[1] * dir[0];
        let g = 0.6 + 0.28 * (along * 0.21 + across * 0.05).sin() + 0.12 * (along * 0.47 - across * 0.17).sin();
        let sway = (t + ph).sin() * 0.72 + (t * 1.83 + ph * 2.1).sin() * 0.28;
        let force = self.amount * g * (now.scale + self.calm);
        let push = add(mul([dir[0], 0.0, dir[1]], 0.45 + 0.55 * sway), mul([-dir[1], 0.0, dir[0]], 0.4 * (t * 0.87 + ph * 1.3).cos()));
        mul(quat_inv_rotate(q, push), force / ps[3].max(1e-3))
    }

    /// The mesh-space affine: y sheared by the top's displacement over the height.
    pub fn affine(&self, ps: [f32; 4], q: [f32; 4], now: &Now) -> [f32; 12] {
        let d = mul(self.top(ps, q, now), 1.0 / self.height.max(1e-3));
        [1.0, d[0], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, d[2], 1.0, 0.0]
    }
}

impl Sway {
    /// The sway's affine: the raster's wind.
    pub fn affine(&self, ps: [f32; 4], q: [f32; 4], now: &Now) -> [f32; 12] {
        match self {
            Sway::Still => instance::IDENTITY,
            Sway::Chain(c) => c.affine(ps, q, now),
            Sway::Cover(c) => c.affine(ps, q, now),
        }
    }
}

/// (Phase 79's settling of the sway before the reach, the path tracer's, is on the branch
/// `rt-advanced` since 2026-11-22: hybrid keeps the raster's sway whole.)

/// A plant the wind may hold, as its drawer hands it (`RtSource::rt_swaying`): only one that is
/// traced, shown and at rest (a posed one is DYN's: `tiers::Row::tier`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    /// The drawer's own id for it ([`Held`] is keyed by it).
    pub id: u32,
    pub mesh: u64,
    pub pos_scale: [f32; 4],
    pub quat: [f32; 4],
    pub tint: u32,
    pub mask: u8,
    /// Its row's (`tiers::Row::wind`): which reach holds it.
    pub wind: Wind,
    pub sway: Sway,
}

impl Body {
    /// Its WIND copy now, swaying as the raster's wind sways it.
    pub fn placement(&self, now: &Now) -> Placement {
        let rest = from_pos_scale_quat(self.pos_scale, self.quat);
        Placement { mesh: self.mesh, tier: Tier::Wind, transform: compose(&rest, &self.sway.affine(self.pos_scale, self.quat, now)), tint: self.tint, fade: 1.0, bits: 0, mask: self.mask }
    }
}

/// Which of a drawer's plants the wind holds, by the drawer's id. (Phase 78b's eye it was chosen
/// from, the path tracer's grass ring's, is on the branch `rt-advanced` since 2026-11-22: a
/// choice that holds the same plants is now the same set.)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Held {
    words: Vec<u64>,
    count: u32,
}

impl Held {
    pub fn new(ids: impl IntoIterator<Item = u32>) -> Held {
        let mut h = Held::default();
        for id in ids {
            let (w, b) = (id as usize / 64, id % 64);
            if h.words.len() <= w {
                h.words.resize(w + 1, 0);
            }
            if h.words[w] & (1 << b) == 0 {
                h.words[w] |= 1 << b;
                h.count += 1;
            }
        }
        h
    }
    pub fn contains(&self, id: u32) -> bool {
        self.words.get(id as usize / 64).is_some_and(|w| w & (1 << (id % 64)) != 0)
    }
    pub fn len(&self) -> u32 {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// The plants the wind holds: of each kind, the nearest within its reach, up to its cap.
/// Returned as indices into `bodies`, nearest first within a kind (ties by index).
///
/// Phase 79b: ONE pass over the bodies, the reach tested on the squared distance first (with a
/// margin, then exactly on the distance as before), and only the cap's nearest sorted
/// (`select_nth_unstable_by` on the same total order): the path tracer's 292k swaying plants
/// took this 2.9 ms on jupiter, sorting every cover within its reach. Same answer as the sort
/// of all ([`select_by_sort`], the test).
pub fn select(bodies: &[Body], eye: [f32; 3], reach: &WindReach) -> Vec<usize> {
    let kinds = [(Wind::Tree, reach.tree_m, reach.tree_cap), (Wind::Cover, reach.cover_m, reach.cover_cap)];
    let far2 = kinds.map(|(_, m, _)| (m * 1.0001) * (m * 1.0001));
    let mut near: [Vec<(f32, usize)>; 2] = Default::default();
    for (i, b) in bodies.iter().enumerate() {
        let k = match b.wind {
            Wind::Tree => 0,
            Wind::Cover => 1,
            Wind::Still => continue,
        };
        let d = sub([b.pos_scale[0], b.pos_scale[1], b.pos_scale[2]], eye);
        let d2 = dot(d, d);
        if d2 <= far2[k] {
            let d = d2.sqrt();
            if reach.reaches(kinds[k].0, d) {
                near[k].push((d, i));
            }
        }
    }
    let mut out = Vec::new();
    for (k, mut v) in near.into_iter().enumerate() {
        let order = |a: &(f32, usize), b: &(f32, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        let cap = kinds[k].2 as usize;
        if v.len() > cap && cap > 0 {
            v.select_nth_unstable_by(cap - 1, order);
            v.truncate(cap);
        }
        v.sort_unstable_by(order);
        out.extend(v.into_iter().take(cap).map(|(_, i)| i));
    }
    out
}

/// [`select`] as phases 74-79 had it: every body's distance, each kind's in reach sorted whole.
pub fn select_by_sort(bodies: &[Body], eye: [f32; 3], reach: &WindReach) -> Vec<usize> {
    let mut out = Vec::new();
    for (kind, cap) in [(Wind::Tree, reach.tree_cap), (Wind::Cover, reach.cover_cap)] {
        let mut near: Vec<(f32, usize)> = bodies
            .iter()
            .enumerate()
            .filter(|(_, b)| b.wind == kind)
            .map(|(i, b)| {
                let d = sub([b.pos_scale[0], b.pos_scale[1], b.pos_scale[2]], eye);
                (dot(d, d).sqrt(), i)
            })
            .filter(|(d, _)| reach.reaches(kind, *d))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out.extend(near.into_iter().take(cap as usize).map(|(_, i)| i));
    }
    out
}

/// When the wind chooses again.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Selector {
    /// Where it last chose.
    pub at: Option<[f32; 3]>,
}

impl Selector {
    /// Whether to choose again this frame: never chosen, the plants changed, or the eye has
    /// moved [`RESELECT_M`].
    pub fn due(&self, eye: [f32; 3], plants_changed: bool) -> bool {
        match self.at {
            None => true,
            Some(a) => plants_changed || dot(sub(eye, a), sub(eye, a)) >= RESELECT_M * RESELECT_M,
        }
    }
    pub fn chose(&mut self, eye: [f32; 3]) {
        self.at = Some(eye);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instance::apply;
    use crate::masks;

    #[test]
    fn cuts() {
        assert!(!is_cut(0.075, 1.0), "a walking frame");
        assert!(!is_cut(0.4, 0.99), "flying, turning");
        assert!(is_cut(10.0, 1.0), "a teleport");
        assert!(is_cut(0.0, 0.5), "a sixty-degree flick");
    }

    const NOW: Now = Now { eye: [0.0, 1.7, 0.0], clock: 100.0, scale: 0.25, strength: 0.15 };
    const Q: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

    fn tree() -> Chain {
        Chain { pivot: [0.0, 0.0, 0.0], axis: [0.0, 1.0, 0.0], extent: 20.0, element: 0.0, trunk: 0.015, branch: 0.105, fade: [45.0, 85.0], keep: 1.0, stems: false, reach: 0.75 }
    }

    #[test]
    fn the_hash_is_wgsl_u32_arithmetic() {
        // Wrapping products of negative cells: WGSL's u32(i32) is a bit cast, as `as u32` is.
        let h = gust_hash(-3, 7);
        assert!((0.0..1.0).contains(&h));
        assert_ne!(gust_hash(0, 0), gust_hash(1, 0));
        let g = gust([10.0, -40.0], 100.0);
        assert!((TREE_GUST_FLOOR..=1.0).contains(&g));
    }

    /// No wind, no lean; the pivot never moves; the crown goes downwind.
    #[test]
    fn a_tree_leans_downwind_about_its_pivot() {
        let t = tree();
        let ps = [3.0, 0.0, 4.0, 1.0];
        let calm = Now { strength: 0.0, ..NOW };
        let m = t.affine(ps, Q, &calm);
        assert!(m.iter().zip(instance::IDENTITY.iter()).all(|(a, b)| (a - b).abs() < 1e-6));
        let m = t.affine(ps, Q, &NOW);
        let p = apply(&m, t.pivot);
        assert!(p.iter().all(|c| c.abs() < 1e-5), "the pivot stays: {p:?}");
        let top = apply(&m, [0.0, 20.0, 0.0]);
        assert!(top[0] * TREE_WIND_DIR[0] + top[2] * TREE_WIND_DIR[1] > 0.0, "downwind: {top:?}");
        // At the fitted along, the one turn and the growing one put a point in the same place.
        let v = [0.0, 15.0, 0.0];
        let fixed = Chain { reach: 0.75, ..t };
        let (a, b) = (apply(&fixed.affine(ps, Q, &NOW), v), fixed.exact(v, ps, Q, &NOW));
        assert!(a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-5), "{a:?} {b:?}");
    }

    /// A uniform column of points from the pivot to the extent: A = E[a^3] / E[a^2] = 3/4.
    #[test]
    fn the_reach_is_fitted() {
        let pts = (0..=1000).map(|i| [0.0, 20.0 * i as f32 / 1000.0, 0.0]);
        let a = fit_reach([0.0; 3], [0.0, 1.0, 0.0], 20.0, pts);
        assert!((a - 0.75).abs() < 0.003, "{a}");
        assert_eq!(fit_reach([0.0; 3], [0.0, 1.0, 0.0], 20.0, std::iter::empty()), 1.0);
    }

    /// The fit beats either end: over a crown, the one turn at the fitted along is nearer the
    /// growing turn than the turn at along 1 or at along 1/2.
    #[test]
    fn the_fit_is_the_best_single_turn() {
        let pts: Vec<V3> = (0..400).map(|i| [((i % 7) as f32 - 3.0) * 0.8, 8.0 + (i % 50) as f32 * 0.24, ((i % 5) as f32 - 2.0) * 0.8]).collect();
        let t = tree();
        let ps = [0.0, 0.0, 0.0, 1.0];
        let strong = Now { strength: 0.6, scale: 1.5, ..NOW };
        let err = |reach: f32| -> f32 {
            let c = Chain { reach, ..t };
            let m = c.affine(ps, Q, &strong);
            pts.iter().map(|p| {
                let (a, b) = (apply(&m, *p), c.exact(*p, ps, Q, &strong));
                dot(sub(a, b), sub(a, b))
            }).sum()
        };
        let fit = fit_reach(t.pivot, t.axis, t.extent, pts.iter().copied());
        assert!(err(fit) < err(1.0) && err(fit) < err(0.5), "{} {} {}", err(fit), err(1.0), err(0.5));
    }

    /// The cover's shear moves the tip by exactly `foliage_wind`'s displacement and the root not.
    #[test]
    fn the_cover_shears_from_its_root() {
        let c = Cover { height: 1.0, amount: 0.06, speed: 0.8, scatter: 3.0, calm: 0.0, phase: 0.5 };
        let ps = [5.0, 0.0, 9.0, 1.0];
        let m = c.affine(ps, Q, &NOW);
        assert_eq!(apply(&m, [0.2, 0.0, 0.1]), [0.2, 0.0, 0.1]);
        let tip = apply(&m, [0.0, 1.0, 0.0]);
        let d = c.top(ps, Q, &NOW);
        assert!((tip[0] - d[0]).abs() < 1e-6 && (tip[2] - d[2]).abs() < 1e-6 && tip[1] == 1.0);
        assert!(d[0] != 0.0);
    }

    /// The nearest of each kind within its reach, up to its cap; reselected by the eye's walk.
    #[test]
    fn who_the_wind_holds() {
        let body = |id: u32, x: f32, wind: Wind| Body { id, mesh: 0, pos_scale: [x, 0.0, 0.0, 1.0], quat: Q, tint: 0, mask: masks::SEEN, wind, sway: Sway::Still };
        let mut bodies: Vec<Body> = (0..100).map(|i| body(i, i as f32, Wind::Tree)).collect();
        bodies.extend((0..40).map(|i| body(100 + i, i as f32 * 0.5, Wind::Cover)));
        bodies.push(body(200, 1.0, Wind::Still));
        let reach = WindReach { cover_m: 10.0, cover_cap: 15, tree_m: 50.0, tree_cap: 30 };
        let s = select(&bodies, [0.0; 3], &reach);
        let trees: Vec<u32> = s.iter().map(|i| bodies[*i]).filter(|b| b.wind == Wind::Tree).map(|b| b.id).collect();
        assert_eq!(trees, (0..30).collect::<Vec<_>>(), "the nearest 30 trees");
        let cover: Vec<u32> = s.iter().map(|i| bodies[*i]).filter(|b| b.wind == Wind::Cover).map(|b| b.id).collect();
        assert_eq!(cover, (100..115).collect::<Vec<_>>(), "the nearest 15 within 10 m");
        assert!(!s.iter().any(|i| bodies[*i].id == 200), "nothing still");
        let all = select(&bodies, [0.0; 3], &WindReach::default());
        assert_eq!(all.len(), 81 + 40, "within 80 m and 24 m, under the caps");
        // Phase 79b's one pass is the sort of all, on a scattered field with ties and edges.
        let mut h = 12345u32;
        let mut rnd = || {
            h = h.wrapping_mul(1664525).wrapping_add(1013904223);
            (h >> 8) as f32 / (1u32 << 24) as f32
        };
        let field: Vec<Body> = (0..20000)
            .map(|i| {
                let wind = [Wind::Tree, Wind::Cover, Wind::Still][i % 3];
                let (x, z) = ((rnd() * 200.0 - 100.0).round() * 0.5, (rnd() * 200.0 - 100.0).round() * 0.5);
                Body { pos_scale: [x, 0.0, z, 1.0], ..body(i as u32, 0.0, wind) }
            })
            .chain([body(90000, 24.0, Wind::Cover), body(90001, 80.0, Wind::Tree)])
            .collect();
        for (eye, r) in [([0.0; 3], WindReach::default()), ([3.25, 1.0, -7.5], WindReach { cover_m: 9.0, cover_cap: 100, tree_m: 30.0, tree_cap: 7 }), ([0.0; 3], WindReach { cover_cap: 0, ..WindReach::default() })] {
            assert_eq!(select(&field, eye, &r), select_by_sort(&field, eye, &r));
        }

        let mut sel = Selector::default();
        assert!(sel.due([0.0; 3], false));
        sel.chose([0.0; 3]);
        assert!(!sel.due([4.9, 0.0, 0.0], false));
        assert!(sel.due([0.0, 0.0, 5.0], false));
        assert!(sel.due([0.0; 3], true));
    }

    #[test]
    fn held() {
        let h = Held::new([3, 70, 3, 1000]);
        assert_eq!(h.len(), 3);
        assert!(h.contains(3) && h.contains(70) && h.contains(1000));
        assert!(!h.contains(4) && !h.contains(5000));
        assert!(Held::default().is_empty());
    }

    /// A held plant's WIND copy is its rest 3x4 after the sway's: the root stays put.
    #[test]
    fn a_body_in_the_wind() {
        let b = Body { id: 0, mesh: 9, pos_scale: [10.0, 2.0, -4.0, 1.5], quat: [0.0, 0.38268343, 0.0, 0.9238795], tint: 0x80_8080, mask: masks::SEEN | masks::CASTS, wind: Wind::Tree, sway: Sway::Chain(tree()) };
        let p = b.placement(&NOW);
        assert_eq!((p.tier, p.bits, p.mesh, p.mask), (Tier::Wind, 0, 9, b.mask));
        let root = apply(&p.transform, [0.0; 3]);
        assert!((root[0] - 10.0).abs() < 1e-5 && (root[1] - 2.0).abs() < 1e-5 && (root[2] + 4.0).abs() < 1e-5);
        let top = apply(&p.transform, [0.0, 20.0, 0.0]);
        let still = apply(&from_pos_scale_quat(b.pos_scale, b.quat), [0.0, 20.0, 0.0]);
        let moved = sub(top, still);
        assert!(moved[0] * TREE_WIND_DIR[0] + moved[2] * TREE_WIND_DIR[1] > 0.0, "the world's downwind, whatever the plant's turn: {moved:?}");
    }
}
