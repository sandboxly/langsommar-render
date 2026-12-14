//! Instance mask bits, and the ray masks that ask for them. A ray meets an instance only where
//! `ray_mask & instance_mask != 0`, so each bit is a question some ray asks.
//!
//! The engine's own bits, by meaning (Godot's were 0xF9 everything, 0xFB a glass holder, 0x04
//! an animal's proxy). Animals' shadow proxies are deferred (the user, 2026-11-19); when they
//! come they are a fourth bit only the shadow ray asks for, as Godot's mask 4 was.

/// Casts the sun's shadow as a SOLID (tiers.rs `Caster`): every shadow ray asks for it.
pub const CASTS: u8 = 1;
/// Seen: the eye's ray, the debug views and the mirror ask for it.
pub const SEEN: u8 = 2;
/// Holds window glass: the pane ray (DYN only) asks for this alone.
pub const GLASS: u8 = 4;
/// Casts the sun's shadow as FOLIAGE (tiers.rs `Caster`, 2026-12-11): the sun ray asks for it, the
/// split shadow's solid ray does not (`--rtsplit`: foliage casts through the cascades there).
pub const FOLIAGE: u8 = 8;
/// (Phase 79's REST, the path tracer's light rays at rest, is on the branch `rt-advanced`.)
pub const ALL: [(&str, u8); 4] = [("CASTS", CASTS), ("SEEN", SEEN), ("GLASS", GLASS), ("FOLIAGE", FOLIAGE)];

/// The rays.
pub const EYE_RAY: u8 = SEEN;
/// The sun's ray: everything that casts.
pub const SHADOW_RAY: u8 = CASTS | FOLIAGE;
/// The split shadow's sun ray (`--rtsplit`, 2026-12-11): the solids alone; the cascades cast the
/// foliage, and each pixel takes the darker of the two.
pub const SOLID_SHADOW_RAY: u8 = CASTS;
pub const MIRROR_RAY: u8 = SEEN;
/// The eye's ray looking for the window pane in front of a pixel (phase 76's reflections):
/// only what holds panes, DYN only.
pub const PANE_RAY: u8 = GLASS;

/// What each kind of ray asks of the any-hit filter (phase 73), beside its mask. A TABLE, so a
/// new ray is a row, and `rt_accept` branches on the row, never on
/// which ray it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub name: &'static str,
    /// Its id in the WGSL (`RT_RAY_<NAME>`), its index here.
    pub id: u32,
    pub mask: u8,
    /// The mip an alpha-cut card is tested at. A ray has no derivatives, so the raster's
    /// mip-loosened cut (flora.wgsl: `t.a * (1 + mip / 4) < cut` at the fragment's mip) cannot
    /// be followed; each ray takes the FIXED level the raster pass it stands for uses where it
    /// can: the eye's and the mirror's LOD 0 (the raster's cut up close, where it is seen), the
    /// shadow's LOD 1, shadow.wgsl's own ("a shadow needs the leaf's outline, not its veins"),
    /// so phase 75's traced shadow is cut as the cascades are. A test pins the 1 to shadow.wgsl.
    pub alpha_lod: f32,
    /// Whether window glass stops it. The eye sees the pane (the plan: "glass only for the eye
    /// ray") and so does the pane ray, which is the eye's ray asking only what holds panes, to
    /// find the pane a pixel looks through (phase 76: no pane is in the depth prepass). The
    /// raster's glass casts no shadow ("the sun comes into the room", building.wgsl), and the
    /// mirror sees through it as the raster's lake does.
    pub stops_on_glass: bool,
}

/// (The path tracer's PATH, BOUNCE, LOOK and LIGHT rows, phases 77-92, are on the branch
/// `rt-advanced` since 2026-11-22.)
pub const RAYS: [Ray; 5] = [
    Ray { name: "EYE", id: 0, mask: EYE_RAY, alpha_lod: 0.0, stops_on_glass: true },
    Ray { name: "SHADOW", id: 1, mask: SHADOW_RAY, alpha_lod: 1.0, stops_on_glass: false },
    Ray { name: "MIRROR", id: 2, mask: MIRROR_RAY, alpha_lod: 0.0, stops_on_glass: false },
    Ray { name: "PANE", id: 3, mask: PANE_RAY, alpha_lod: 0.0, stops_on_glass: true },
    // The split shadow's: the shadow ray's terms, the solids alone.
    Ray { name: "SOLID_SHADOW", id: 4, mask: SOLID_SHADOW_RAY, alpha_lod: 1.0, stops_on_glass: false },
];

/// An instance's mask. `casts`: by which path it casts (its row's [`crate::tiers::Caster`]), None
/// where the drawer's raster shadow pass does not draw this mesh
/// (flora.rs `mesh_shadowless`, the shore's none). IN HYBRID THE TRACED SHADOW IS CAST BY WHAT
/// THE RASTER'S IS: the caps, the twigs, the pebbles, the berries, the water plants and the
/// thin dead wood cast none there (flora.rs: "a 15 cm cap casts nothing anyone sees", "a
/// twig's shadow is sub-texel"), so phase 75's floor can be judged against the engine's own
/// cascades. They are still seen in the mirror. `holds_glass`: the instance's mesh has a glass range. (No row: whether a
/// row is traced at all is [`crate::Row::presence`]; what is traced is seen.)
pub fn instance_mask(casts: Option<Caster>, holds_glass: bool) -> u8 {
    let cast = match casts {
        None => 0,
        Some(Caster::Solid) => CASTS,
        Some(Caster::Foliage) => FOLIAGE,
    };
    SEEN | cast | if holds_glass { GLASS } else { 0 }
}

use crate::tiers::Caster;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_are_distinct() {
        let mut all = 0u8;
        for (_, b) in ALL {
            assert_eq!(b.count_ones(), 1);
            assert_eq!(all & b, 0);
            all |= b;
        }
    }

    #[test]
    fn the_rays() {
        for (i, r) in RAYS.iter().enumerate() {
            assert_eq!(r.id as usize, i, "{}", r.name);
        }
        let stopped: Vec<&str> = RAYS.iter().filter(|r| r.stops_on_glass).map(|r| r.name).collect();
        assert_eq!(stopped, ["EYE", "PANE"], "the eye, and the eye's ray looking for a pane");
        assert_eq!(RAYS[1].mask, SHADOW_RAY);
        assert!(RAYS.iter().all(|r| r.alpha_lod == 0.0 || r.name.ends_with("SHADOW")));
        // The split shadow's ray is the sun's, less the foliage.
        let solid = RAYS.iter().find(|r| r.name == "SOLID_SHADOW").unwrap();
        assert_eq!((solid.mask, solid.alpha_lod, solid.stops_on_glass), (SHADOW_RAY & !FOLIAGE, RAYS[1].alpha_lod, RAYS[1].stops_on_glass));
    }

    #[test]
    fn masks() {
        // A cap: no raster shadow, so none traced in hybrid; seen either way.
        assert_eq!(instance_mask(None, false), SEEN);
        // A building chunk with a window.
        let m = instance_mask(Some(Caster::Solid), true);
        assert!(m & SHADOW_RAY != 0 && m & EYE_RAY != 0 && m & PANE_RAY != 0);
        assert_eq!(instance_mask(Some(Caster::Solid), false) & PANE_RAY, 0, "a chunk with no window is not asked by the pane ray");
        assert_eq!(instance_mask(None, false) & MIRROR_RAY, SEEN, "the shore: in the mirror, in no shadow");
        // The split shadow: a tree is met by the sun's ray and not by the solids' ray; a boulder by both.
        let (tree, rock) = (instance_mask(Some(Caster::Foliage), false), instance_mask(Some(Caster::Solid), false));
        assert!(tree & SHADOW_RAY != 0 && tree & SOLID_SHADOW_RAY == 0 && tree & EYE_RAY != 0);
        assert!(rock & SHADOW_RAY != 0 && rock & SOLID_SHADOW_RAY != 0);
    }
}
