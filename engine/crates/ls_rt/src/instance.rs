//! What a hit's instance and geometry index name, and where a TLAS instance stands.
//!
//! The chain a hit follows (phase 72's `trace`, 73's surface): the TLAS instance's custom index
//! (24 bits) is a ROW of [`InstanceRow`]; the row names its vertex layout (which pool, how to
//! read it) and the first of its BLAS's [`Geom`] rows; `geom_base + geometry_index` is the
//! geometry the ray hit, which names its material and where its triangles start in the pool;
//! then `primitive_index` and the barycentrics fetch and blend the three vertices.

use crate::vertex::VertexLayout;
use bytemuck::{Pod, Zeroable};

/// A TLAS instance's custom index is 24 bits (Vulkan's and Metal's both).
pub const CUSTOM_BITS: u32 = 24;
pub const MAX_ROWS: u32 = 1 << CUSTOM_BITS;

/// The row's custom index, checked.
pub fn custom_index(row: u32) -> u32 {
    assert!(row < MAX_ROWS, "instance row {row} past the custom index's 24 bits");
    row
}

/// An instance's row: 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct InstanceRow {
    /// Its BLAS's first [`Geom`] row.
    pub geom_base: u32,
    /// The plant's tint, rgb8 at flora's scale (0..2 as 0..255, `/` [`TINT_SCALE`]: flora.wgsl
    /// `p1`); a: how much of it is still there (255 whole; a dissolve lets the rest through).
    pub tint: u32,
    /// [`DEAD`] | [`TAKEN`] in the low byte ([`ROW_FLAGS_MASK`]), the [`VertexLayout`] in the
    /// next ([`ROW_LAYOUT_SHIFT`]).
    pub bits: u32,
    /// Reserved for the motion rows (phase 74's wind, 79's gradient). 0.
    pub mot: u32,
}

/// The row's flags byte, and where the vertex layout sits above it. The WGSL prelude's
/// `rt_row_layout` is written from these.
pub const ROW_FLAGS_MASK: u32 = 0xFF;
pub const ROW_LAYOUT_SHIFT: u32 = 8;
/// A tint channel's 0..255 is flora's 0..2: the stored byte over this.
pub const TINT_SCALE: f32 = 127.5;
/// A fade byte's 0..255 is 0..1.
pub const FADE_SCALE: f32 = 255.0;

/// Hidden, left standing in STATIC: every ray passes it.
pub const DEAD: u32 = 1;
/// Held now by the wind's or DYN's tier, left standing in STATIC. DYN is always bound, so
/// every ray passes a copy DYN took (it meets the posed one there). A copy the WIND tier took
/// is passed by EVERY ray whenever WIND is bound, including a light ray that does not trace
/// WIND (`FrameFlags::WIND_LIGHT` off): that ray then meets the plant nowhere, as Godot's
/// `wind_light` off left the wind's plants out of every shadow, bounce and mirror ray. The
/// alternative, passing it only on rays that trace WIND, made a STATIC bush cast an unswayed
/// shadow where a MID tree within 80 m (whose rest copy is simply absent) cast none: the first
/// cut of this rule, caught in review. [`crate::tiers::Row::light_meets`] is the rule.
pub const TAKEN: u32 = 2;
/// (Phase 79's HELD, the path tracer's light rays at rest, and phase 90a's COVER, its mover sun,
/// are on the branch `rt-advanced` since 2026-11-22.)
pub const ALL_BITS: [(&str, u32); 2] = [("DEAD", DEAD), ("TAKEN", TAKEN)];

/// Whether the any-hit filter passes a copy with these row bits (pt_scene.wgsl `rt_accept`):
/// every ray passes a DEAD copy and a TAKEN one.
pub fn passed(bits: u32) -> bool {
    bits & (DEAD | TAKEN) != 0
}
/// The tint of a plant with none (1.0 a channel, wholly there).
pub const TINT_NONE: u32 = 0xFF80_8080;

impl InstanceRow {
    pub fn new(geom_base: u32, layout: VertexLayout, tint_rgb: u32, fade: f32, bits: u32) -> InstanceRow {
        assert_eq!(bits & !ROW_FLAGS_MASK, 0, "the flags are the low byte");
        let a = (fade.clamp(0.0, 1.0) * FADE_SCALE + 0.5) as u32;
        InstanceRow { geom_base, tint: (tint_rgb & 0x00FF_FFFF) | a << 24, bits: bits | (layout as u32) << ROW_LAYOUT_SHIFT, mot: 0 }
    }
    pub fn layout(&self) -> u32 {
        (self.bits >> ROW_LAYOUT_SHIFT) & ROW_FLAGS_MASK
    }
    pub fn flags(&self) -> u32 {
        self.bits & ROW_FLAGS_MASK
    }
    /// The tint as the hit reads it: rgb at flora's 0..2 scale, a the fade (the WGSL prelude's
    /// `rt_row_tint`, written from the same constants).
    pub fn tint_rgba(&self) -> [f32; 4] {
        let b = |k: u32| ((self.tint >> (8 * k)) & 0xFF) as f32;
        [b(0) / TINT_SCALE, b(1) / TINT_SCALE, b(2) / TINT_SCALE, b(3) / FADE_SCALE]
    }
}

/// One geometry of a BLAS (flora: a bucket, one material; the building: a channel): 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Geom {
    /// Its first index in the pool's index buffer (a triangle is `first_index + 3 * primitive`).
    pub first_index: u32,
    /// Added to every index (the pool's vertex of the mesh's vertex 0).
    pub base_vertex: u32,
    /// Its [`crate::MatRecord`].
    pub material: u32,
    pub pad: u32,
}

/// A TLAS instance's transform (row-major 3x4, wgpu `TlasInstance::transform`) from a drawer's
/// column-major 4x4 (props and the building hand their instances as four columns).
///
/// FROM xyz ONLY: both drawers carry their own data in each column's w (props.wgsl: the glow,
/// the pour's clock, the ghost flag; building.wgsl: a ghost's rgba). Godot's tracer took a
/// transform's fourth row as it came and sent walls behind the far plane.
pub fn from_columns(c: [[f32; 4]; 4]) -> [f32; 12] {
    [c[0][0], c[1][0], c[2][0], c[3][0], c[0][1], c[1][1], c[2][1], c[3][1], c[0][2], c[1][2], c[2][2], c[3][2]]
}

/// The same from flora's instance record: position and uniform scale, and a unit quaternion
/// (x, y, z, w), as flora.wgsl `place` turns a vertex: `pos + rotate(q, v * scale)`.
pub fn from_pos_scale_quat(ps: [f32; 4], q: [f32; 4]) -> [f32; 12] {
    let [x, y, z, w] = q;
    let s = ps[3];
    // The rotation matrix of q, its columns times the scale.
    let m = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    [m[0][0] * s, m[0][1] * s, m[0][2] * s, ps[0], m[1][0] * s, m[1][1] * s, m[1][2] * s, ps[1], m[2][0] * s, m[2][1] * s, m[2][2] * s, ps[2]]
}

/// No move at all: what a drawer that draws at the world's own coordinates hands (the terrain,
/// the shore, the building's chunks).
pub const IDENTITY: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// A point through a row-major 3x4 (tests, and the CPU's own checks of what it placed).
pub fn apply(t: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| t[4 * r] * p[0] + t[4 * r + 1] * p[1] + t[4 * r + 2] * p[2] + t[4 * r + 3])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_16_bytes() {
        assert_eq!(std::mem::size_of::<InstanceRow>(), 16);
        assert_eq!(std::mem::size_of::<Geom>(), 16);
    }

    #[test]
    fn a_row_packs_and_unpacks() {
        let r = InstanceRow::new(77, VertexLayout::Building, 0x00_80_90_A0, 0.5, DEAD | TAKEN);
        assert_eq!((r.geom_base, r.layout(), r.flags()), (77, VertexLayout::Building as u32, DEAD | TAKEN));
        assert_eq!(r.tint & 0xFF_FFFF, 0x80_90_A0);
        assert_eq!(r.tint >> 24, 128);
        assert_eq!(InstanceRow::new(0, VertexLayout::Flora, 0x80_8080, 1.0, 0).tint, TINT_NONE);
        let none = InstanceRow { tint: TINT_NONE, ..Default::default() }.tint_rgba();
        assert!(none.iter().all(|c| (c - 1.0).abs() < 0.004), "{none:?}");
    }

    /// The any-hit's rule: DEAD and TAKEN passed; a live copy never.
    #[test]
    fn what_the_any_hit_passes() {
        assert!(!passed(0));
        assert!(passed(DEAD));
        assert!(passed(TAKEN), "a copy DYN or the wind took is passed by every ray");
    }

    #[test]
    #[should_panic]
    fn custom_index_is_24_bits() {
        custom_index(MAX_ROWS);
    }

    /// The ghost data in each column's w never reaches the transform.
    #[test]
    fn columns_from_xyz_only() {
        let cols = [[2.0, 0.0, 0.0, 9.0], [0.0, 3.0, 0.0, 9.0], [0.0, 0.0, 4.0, 9.0], [10.0, 20.0, 30.0, 2.0]];
        let t = from_columns(cols);
        assert_eq!(apply(&t, [1.0, 1.0, 1.0]), [12.0, 23.0, 34.0]);
        assert!(!t.contains(&9.0));
        assert_eq!(t, [2.0, 0.0, 0.0, 10.0, 0.0, 3.0, 0.0, 20.0, 0.0, 0.0, 4.0, 30.0]);
    }

    /// flora.wgsl `rotate(q, v)`: `v + 2 cross(q.xyz, cross(q.xyz, v) + q.w v)`, scaled, then
    /// moved; the matrix must place a vertex where the shader does.
    #[test]
    fn flora_placement_matches_the_shader() {
        fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
            let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
            let u = [q[0], q[1], q[2]];
            let c1 = cross(u, v);
            let c2 = cross(u, [c1[0] + q[3] * v[0], c1[1] + q[3] * v[1], c1[2] + q[3] * v[2]]);
            [v[0] + 2.0 * c2[0], v[1] + 2.0 * c2[1], v[2] + 2.0 * c2[2]]
        }
        let n = (0.3f32 * 0.3 + 0.5 * 0.5 + 0.1 * 0.1 + 0.8 * 0.8).sqrt();
        let q = [0.3 / n, 0.5 / n, -0.1 / n, 0.8 / n];
        let ps = [5.0, -2.0, 7.5, 1.7];
        let t = from_pos_scale_quat(ps, q);
        for v in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, -2.0, 0.7]] {
            let r = rotate(q, [v[0] * ps[3], v[1] * ps[3], v[2] * ps[3]]);
            let want = [ps[0] + r[0], ps[1] + r[1], ps[2] + r[2]];
            let got = apply(&t, v);
            for k in 0..3 {
                assert!((got[k] - want[k]).abs() < 1e-5, "{got:?} {want:?}");
            }
        }
    }
}
