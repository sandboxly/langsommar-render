//! What a drawer hands the tracer for each of its instances, as plain data, and how the tracer
//! decides what a change costs (phase 72).
//!
//! A drawer (langsommar `rt::RtSource`) names its meshes by a key of its own and hands one
//! [`Placement`] a copy it puts in a structure: which mesh, which tier, where (the TLAS 3x4),
//! the instance row's tint, fade and bits, and the mask. [`placements`] turns an instance and its
//! [`Row`] into those copies, so no drawer decides a tier, a DEAD bit or a mask by itself.
//!
//! WHAT A CHANGE COSTS ([`Signature`]): wgpu 30 rebuilds a TLAS in full, re-serialising every
//! instance (phase 70: 0.10-0.14 ms of CPU a 1000), and has no refit. So a tier keeps two
//! signatures: its STRUCTURE (which mesh, where, which mask: a change rebuilds the TLAS) and its
//! ROWS (tint, fade, DEAD and TAKEN bits: a change only rewrites the row buffer the hit reads).
//! Hiding a boulder or picking a fern changes STATIC's rows, never its structure: the copy
//! stays, flagged DEAD, which is the whole point of the flags (tiers.rs).

use crate::instance::{InstanceRow, TINT_NONE};
use crate::masks;
use crate::tiers::{Row, State, Tier};
use crate::vertex::VertexLayout;

/// One copy of an instance in one tier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// The drawer's own key for the mesh (its BLAS).
    pub mesh: u64,
    pub tier: Tier,
    /// Row-major 3x4, from xyz only (`instance::from_columns`, `from_pos_scale_quat`).
    pub transform: [f32; 12],
    /// rgb8 at flora's tint scale (`instance::TINT_SCALE`), as flora packs its own.
    pub tint: u32,
    /// 1 wholly there.
    pub fade: f32,
    /// [`crate::instance::DEAD`] | [`crate::instance::TAKEN`].
    pub bits: u32,
    /// [`masks`].
    pub mask: u8,
}

impl Placement {
    /// The row the hit reads, once the tracer knows where its mesh's geometry rows start.
    pub fn row(&self, geom_base: u32, layout: VertexLayout) -> InstanceRow {
        InstanceRow::new(geom_base, layout, self.tint, self.fade, self.bits)
    }
}

/// What an instance looks like to [`placements`]: its mesh, its rest pose and (posed) where it
/// is now, its tint, whether its raster casts a shadow and whether it holds glass.
#[derive(Clone, Copy, Debug)]
pub struct Instance {
    pub mesh: u64,
    pub rest: [f32; 12],
    pub now: Option<[f32; 12]>,
    pub tint: u32,
    pub raster_casts: bool,
    pub holds_glass: bool,
}

impl Instance {
    /// One that never moves, untinted.
    pub fn still(mesh: u64, at: [f32; 12], raster_casts: bool, holds_glass: bool) -> Instance {
        Instance { mesh, rest: at, now: None, tint: TINT_NONE & 0x00FF_FFFF, raster_casts, holds_glass }
    }
}

/// The copies of `inst` its row puts in the structures (`Row::copies`): the rest copy at the
/// rest pose, the moved one at `now`. `hidden`: gameplay hides it. `held`: the wind holds it
/// (`wind::Held`, phase 74): its rest copy is then TAKEN or absent, and its live copy is the
/// WIND one `wind::Body::placement` makes every frame, which this does not.
pub fn placements(row: &Row, inst: &Instance, hidden: bool, held: bool) -> impl Iterator<Item = Placement> + use<> {
    let state = State { hidden, posed: inst.now.is_some(), wind_held: held };
    let mask = masks::instance_mask(inst.raster_casts.then_some(row.cast), inst.holds_glass);
    let (rest_tier, inst) = (row.rest, *inst);
    row.copies(state).into_iter().flatten().filter(|c| c.tier != Tier::Wind).map(move |c| Placement {
        mesh: inst.mesh,
        tier: c.tier,
        transform: if c.tier == rest_tier { inst.rest } else { inst.now.unwrap_or(inst.rest) },
        tint: inst.tint,
        fade: 1.0,
        bits: c.bits,
        mask,
    })
}

/// A tier's two signatures (FNV-1a over the bytes that decide each).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Signature {
    pub structure: u64,
    pub rows: u64,
}

const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

impl Signature {
    /// Of a tier's copies, in the order they will be placed, each with the tracer's global
    /// name of its mesh's BLAS (a rebuilt BLAS is a new name: the TLAS over it is rebuilt).
    pub fn of<'a>(copies: impl IntoIterator<Item = (u64, &'a Placement)>) -> Signature {
        let (mut s, mut r) = (FNV_BASIS, FNV_BASIS);
        for (id, p) in copies {
            s = fnv(s, &id.to_le_bytes());
            s = fnv(s, bytemuck::cast_slice(&p.transform));
            s = fnv(s, &[p.mask]);
            r = fnv(r, &p.tint.to_le_bytes());
            r = fnv(r, &p.fade.to_bits().to_le_bytes());
            r = fnv(r, &p.bits.to_le_bytes());
        }
        Signature { structure: s, rows: r }
    }
}

/// A source's version: FNV-1a over whatever decides what it hands the tracer (a drawer whose
/// list is rebuilt every frame hashes the list; one that counts its own writes hands the count).
pub fn version_of(parts: &[&[u8]]) -> u64 {
    parts.iter().fold(FNV_BASIS, |h, p| fnv(h, p))
}

/// Whether a drawer's DYN copies follow its pose on this frame (langsommar rt/scene.rs `update`):
/// its DYN version moved since they were asked (`asked_dyn`), its LIVE placements (`live`) are
/// at its current whole version, and no placements of its own are pending (`reasking`: a job
/// will bring its DYN copies with its other tiers, in `land`). FAILED (phase 79b's first cut,
/// caught in review): following the pose as soon as the pending placements were ASKED. A tree
/// taken up into a pose then fell in DYN while the old choice still posed it upright in WIND,
/// the tree twice until the job landed (1-2 frames in hybrid, 5 or more under the path tracer).
pub fn dyn_follows_pose(live: Option<u64>, whole: u64, reasking: bool, asked_dyn: Option<u64>, dyn_now: u64) -> bool {
    !reasking && live == Some(whole) && asked_dyn != Some(dyn_now)
}

/// How many copies each tier holds.
pub fn counts<'a>(copies: impl IntoIterator<Item = &'a Placement>) -> [u32; 4] {
    let mut n = [0u32; 4];
    for p in copies {
        n[p.tier as usize] += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instance::{DEAD, TAKEN, apply};
    use crate::tiers::row;

    fn at(x: f32) -> [f32; 12] {
        [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    }

    #[test]
    fn a_boulder_hidden_and_posed() {
        let rock = row("rock").unwrap();
        let b = Instance { mesh: 7, rest: at(1.0), now: None, tint: 0x80_8080, raster_casts: true, holds_glass: false };
        let live: Vec<Placement> = placements(rock, &b, false, false).collect();
        assert_eq!(live.len(), 1);
        assert_eq!((live[0].tier, live[0].bits, live[0].mask), (Tier::Static, 0, masks::CASTS | masks::SEEN));
        let dead: Vec<Placement> = placements(rock, &b, true, false).collect();
        assert_eq!((dead.len(), dead[0].bits), (1, DEAD));
        let moved = Instance { now: Some(at(5.0)), ..b };
        let posed: Vec<Placement> = placements(rock, &moved, false, false).collect();
        assert_eq!(posed.len(), 2);
        assert_eq!((posed[0].tier, posed[0].bits, apply(&posed[0].transform, [0.0; 3])[0]), (Tier::Static, TAKEN, 1.0), "the rest copy stays where it was");
        assert_eq!((posed[1].tier, posed[1].bits, apply(&posed[1].transform, [0.0; 3])[0]), (Tier::Dyn, 0, 5.0), "the live one is where it is now");
    }

    /// A cap casts no raster shadow, so no traced one; it is seen.
    #[test]
    fn masks_follow_the_raster() {
        let cap = Instance::still(1, at(0.0), false, false);
        let p: Vec<Placement> = placements(row("mushroom").unwrap(), &cap, false, false).collect();
        assert_eq!(p[0].mask, masks::SEEN);
    }

    /// Hiding changes the rows and never the structure; moving changes the structure.
    #[test]
    fn what_a_change_costs() {
        let rock = row("rock").unwrap();
        let sig = |hidden: bool, x: f32| {
            let b = Instance::still(3, at(x), true, false);
            let v: Vec<Placement> = placements(rock, &b, hidden, false).collect();
            Signature::of(v.iter().map(|p| (p.mesh, p)))
        };
        let (a, hidden, moved) = (sig(false, 0.0), sig(true, 0.0), sig(false, 0.5));
        assert_eq!(a.structure, hidden.structure);
        assert_ne!(a.rows, hidden.rows);
        assert_ne!(a.structure, moved.structure);
        assert_eq!(a.rows, moved.rows);
        assert_eq!(a, sig(false, 0.0), "stable");
    }

    /// Held by the wind: a tree's MID copy is gone and a bush's STATIC one TAKEN; neither hands
    /// a WIND copy here (the wind's selector poses those every frame).
    #[test]
    fn held_by_the_wind() {
        let pine: Vec<Placement> = placements(row("pine").unwrap(), &Instance::still(1, at(0.0), true, false), false, true).collect();
        assert!(pine.is_empty());
        let bush: Vec<Placement> = placements(row("bush").unwrap(), &Instance::still(1, at(0.0), true, false), false, true).collect();
        assert_eq!(bush.iter().map(|p| (p.tier, p.bits)).collect::<Vec<_>>(), [(Tier::Static, TAKEN)]);
        let rock: Vec<Placement> = placements(row("rock").unwrap(), &Instance::still(1, at(0.0), true, false), false, true).collect();
        assert_eq!(rock.iter().map(|p| (p.tier, p.bits)).collect::<Vec<_>>(), [(Tier::Static, 0)], "the wind holds nothing still");
    }

    /// A tree taken up into a pose: its whole version moves (its placements re-asked, pending),
    /// then its pose every frame. DYN waits for the pending placements to land, then follows.
    #[test]
    fn dyn_waits_for_its_placements() {
        // Frame 0: posed; the whole version moved to 2, the job pending.
        assert!(!dyn_follows_pose(Some(1), 2, true, Some(10), 11), "pending: the pose waits");
        assert!(!dyn_follows_pose(Some(1), 2, false, Some(10), 11), "not landed: the live placements are old");
        // Landed: live at 2, the DYN copies at the version they were asked at (11), the pose on.
        assert!(dyn_follows_pose(Some(2), 2, false, Some(11), 14));
        assert!(!dyn_follows_pose(Some(2), 2, false, Some(14), 14), "nothing moved");
        // Another drawer's choice pending alone does not hold this one.
        assert!(dyn_follows_pose(Some(2), 2, false, Some(14), 15));
    }

    #[test]
    fn counted_by_tier() {
        let b = Instance { mesh: 1, rest: at(0.0), now: Some(at(1.0)), tint: 0, raster_casts: true, holds_glass: false };
        let v: Vec<Placement> = placements(row("rock").unwrap(), &b, false, false).chain(placements(row("pine").unwrap(), &Instance::still(2, at(0.0), true, false), false, false)).collect();
        assert_eq!(counts(&v), [1, 1, 1, 0]);
    }
}
