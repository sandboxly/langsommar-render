//! Which acceleration structure everything lives in, and on what terms. A TABLE, one row a
//! species or drawer: a new plant or drawer is a new row, never a new branch in the tracer.
//!
//! WHY TIERS AT ALL (phase 70, measured): wgpu 30 has no refit and re-serialises every TLAS
//! instance on every build, ~0.10-0.14 ms of CPU per 1000 instances (Mac, jupiter), so 300k
//! plants rebuilt in a frame is 40 ms. Instances are therefore split by how often they change:
//!
//! | tier | built | holds |
//! |---|---|---|
//! | STATIC | once a world, and on a foliage-option change; fast trace | the ground cover, boulders, the floor's dressing, the shore |
//! | MID | on reselect (the wind's choice moved, a hide, a dig) | the terrain chunks, the trees out of the wind's reach, the reeds |
//! | DYN | on a dirty mark; fast build | the props, the building, anything posed (a falling trunk, a leaning snag) |
//! | WIND | every frame; fast build | the cover within 24 m and the trees within 80 m, sheared (phase 74) |
//!
//! TREES AND REEDS ARE NEVER IN STATIC (Godot, measured: a reed bed standing in STATIC with its
//! near copies flagged taken cost 8 ms of any-hit work at one bed, 19.4 against 11.6 ms; in
//! MID, rebuilt when the wind's choice changes, 12.7). The terrain is MID because a dig
//! rebuilds its chunk's BLAS and wgpu REFUSES a TLAS older than a BLAS under it (phase 70 (b)):
//! the TLAS holding a chunk is rebuilt in the same frame, which MID is anyway.
//!
//! WHAT IS LEFT STANDING when an instance leaves its rest tier ([`RestCopy`]): a MID or DYN rebuild
//! simply leaves it out; STATIC is not rebuilt, so its copy stays and is flagged (DEAD when
//! hidden, TAKEN when the wind or DYN holds it now) and the any-hit filter passes the ray
//! through it. That is only possible on geometry built NON-OPAQUE, so a STATIC row that can be
//! hidden, moved or taken by the wind asks the filter ([`Row::asks_any_hit`]): the price of not
//! rebuilding 300k instances.
//!
//! GRASS AND FLOWERS ARE NOT TRACED (the user, 2026-11-19): they cast no raster shadow
//! (flora.rs `thin_far` > 0) and Ekholm alone has ~178k meadow grass. (The path tracer's grass,
//! a near ring at the foliage option's share, is on the branch `rt-advanced`.)

/// An acceleration structure, by how often it is rebuilt. Also the binding order.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tier {
    Static = 0,
    Mid = 1,
    Dyn = 2,
    Wind = 3,
}

/// When a tier is rebuilt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rebuild {
    /// Once a world (and when the foliage option changes what is drawn).
    World,
    /// When the wind's choice of what it holds changes, or something in it is hidden, shown or
    /// dug.
    Reselect,
    /// When something in it is marked dirty (added, removed, moved).
    Dirty,
    /// Every frame it holds anything.
    Frame,
}

impl Rebuild {
    /// Phase 79b (the hybrid's stutters): whether a change of the drawers' placements or of the
    /// wind's choice rebuilds the tier OFF the render thread, swapped in when its job is done
    /// (rt/scene.rs `Pending`), instead of on the frame that saw the change. MEASURED on jupiter
    /// (the stutter route, hybrid, 2560x1440): every choice the wind made (one per 5 m walked)
    /// spent 10-13 ms of the frame's CPU on STATIC's and MID's copies, signatures, rows and MID's
    /// build, taking a 13 ms frame to 26-28; the path tracer's 25-30 ms (its MID holds the
    /// grass ring). The world's and the choice's tiers go off the frame. DYN does not: it is
    /// small (the props, the building, the posed plants) and a posed copy follows its pose
    /// every frame (a falling tree), which a job landing a frame or two later would trail; WIND
    /// is the frame's own.
    pub fn off_frame(self) -> bool {
        matches!(self, Rebuild::World | Rebuild::Reselect)
    }
}

/// What the build is asked to favour (wgpu `AccelerationStructureFlags`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prefer {
    FastTrace,
    FastBuild,
}

#[derive(Clone, Copy, Debug)]
pub struct TierDesc {
    pub tier: Tier,
    pub name: &'static str,
    pub rebuilt: Rebuild,
    pub prefer: Prefer,
}

/// The four tiers, in binding order. `langsommar::rt::caps` refuses a device with fewer
/// acceleration structures a stage than this.
pub const TIERS: [TierDesc; 4] = [
    TierDesc { tier: Tier::Static, name: "STATIC", rebuilt: Rebuild::World, prefer: Prefer::FastTrace },
    TierDesc { tier: Tier::Mid, name: "MID", rebuilt: Rebuild::Reselect, prefer: Prefer::FastTrace },
    TierDesc { tier: Tier::Dyn, name: "DYN", rebuilt: Rebuild::Dirty, prefer: Prefer::FastBuild },
    TierDesc { tier: Tier::Wind, name: "WIND", rebuilt: Rebuild::Frame, prefer: Prefer::FastBuild },
];

/// The order a ray asks the tiers in (phase 74, measured): each query's reach shrinks to the
/// nearest hit so far, so the tier most likely to hold the NEAREST surface goes first and its
/// hit culls the others' farther candidates. WIND first: it holds the trees within 80 m and the
/// cover within 24 m. Asked last (binding order), it cost the M2 Max's forest debug pass 10-13
/// ms (116-118 to 129 ms): MID, without the near trees in it, traversed and alpha-tested the far
/// canopy behind them before WIND found the near one. MID next (the terrain, the far trees),
/// then STATIC and DYN.
pub const TRACE_ORDER: [Tier; 4] = [Tier::Wind, Tier::Mid, Tier::Static, Tier::Dyn];

impl Tier {
    pub fn desc(self) -> &'static TierDesc {
        &TIERS[self as usize]
    }
    /// Its bit in the frame block's `tiers` (which are bound and non-empty this frame).
    pub const fn bit(self) -> u32 {
        1 << self as u32
    }
}

/// Whether a row is in the structures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Presence {
    Out,
    /// Every instance.
    All,
    /// The share the raster draws at the foliage option (the dense species the option thins:
    /// gfx_settings.gd THINNABLE, flora.rs `THINNABLE_SPECIES`; the meadow grass by its own
    /// share). Phase 72 ports flora_cull.wgsl's hash so the tracer keeps the same plants.
    Drawn,
}

/// What moves a row's instances in the wind (phase 74's shear).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wind {
    /// Lies still (rocks, twigs, dead wood, the berries: flora.rs wind amount 0).
    Still,
    /// Ground cover that sways: held by WIND within [`WindReach::cover_m`].
    Cover,
    /// A tree that leans: held by WIND within [`WindReach::tree_m`].
    Tree,
}

/// Which drawer owns a row's instances (whose `RtSource` hands them to the tracer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawer {
    Terrain,
    Flora,
    Props,
    Building,
    Shore,
}

/// How a row casts the sun's shadow, for the split shadow (`--rtsplit`, 2026-12-11; ls_rt
/// shadow.rs `SunPaths`): FOLIAGE (the trees, the bushes, the reeds and ferns, every plant whose
/// shadow is a crawl of leaf-gap dapples) casts through the cascades, SOLID (the terrain, the
/// building, the props, rocks, dead wood, stumps and felled trunks) through a traced ray. Whether
/// a mesh casts at all is still its drawer's (`raster_casts`); this says only by which path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Caster {
    Solid,
    Foliage,
}

/// One species or drawer's terms.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// The flora species (flora.rs `slots` keys) or the drawer's own key.
    pub key: &'static str,
    pub drawer: Drawer,
    /// The tier it lives in when nothing holds it elsewhere.
    pub rest: Tier,
    pub wind: Wind,
    /// Gameplay hides single instances (picked, mined, gathered, swept away by a building,
    /// felled).
    pub hidable: bool,
    /// Gameplay moves single instances (posed: a falling trunk, a tree under the axe, a snag
    /// leaning, a boulder shrinking a size class).
    pub moves: bool,
    /// Whether, and how much of it, is traced. (Its `full` column, the path tracer's presence,
    /// is on the branch `rt-advanced` since 2026-11-22.)
    pub presence: Presence,
    /// By which path it casts in the split shadow ([`Caster`]).
    pub cast: Caster,
}

const fn flora(key: &'static str, rest: Tier, wind: Wind, hidable: bool, moves: bool, presence: Presence, cast: Caster) -> Row {
    Row { key, drawer: Drawer::Flora, rest, wind, hidable, moves, presence, cast }
}

use Caster::{Foliage, Solid};
use Presence::{All, Drawn, Out};
use Tier::{Dyn, Mid, Static};
use Wind::{Cover, Still, Tree};

/// Every species flora.rs places (its `slots` keys: SPECIES, PARTS, CLUTTER, the meadow grass,
/// the dead wood, the caps) and every other drawer. langsommar's flora tests check that the
/// flora rows and flora.rs agree: every species has a row, the Drawn ones are its thinnable
/// ones, the Cover ones are the ones its wind moves.
pub const ROWS: &[Row] = &[
    Row { key: "terrain", drawer: Drawer::Terrain, rest: Mid, wind: Still, hidable: false, moves: false, presence: All, cast: Solid },
    // The trees: MID out of the wind's reach. Felled, a tree is hidden and its stump and felled
    // half shown, all in MID, which is rebuilt for it.
    flora("pine", Mid, Tree, true, true, All, Foliage),
    flora("birch", Mid, Tree, true, true, All, Foliage),
    flora("spruce", Mid, Tree, true, true, All, Foliage),
    flora("oak", Mid, Tree, true, true, All, Foliage),
    flora("stump_pine", Mid, Still, true, true, All, Solid),
    flora("stump_birch", Mid, Still, true, true, All, Solid),
    flora("stump_spruce", Mid, Still, true, true, All, Solid),
    flora("stump_oak", Mid, Still, true, true, All, Solid),
    flora("felled_pine", Mid, Still, true, true, All, Solid),
    flora("felled_birch", Mid, Still, true, true, All, Solid),
    flora("felled_spruce", Mid, Still, true, true, All, Solid),
    flora("felled_oak", Mid, Still, true, true, All, Solid),
    // The pack's plants. Reeds never in STATIC (above); ferns are thinned by the option.
    flora("reed", Mid, Cover, true, false, All, Foliage),
    flora("bush", Static, Cover, true, false, All, Foliage),
    flora("fern", Static, Cover, true, false, Drawn, Foliage),
    // The baked cover. Grass and flowers: the user's decision, not traced (their rows stand so
    // that every species flora places has one).
    flora("grass", Static, Cover, true, false, Out, Foliage),
    flora("meadow_grass", Static, Cover, true, false, Out, Foliage),
    flora("flower", Static, Cover, true, false, Out, Foliage),
    flora("waterweed", Static, Cover, true, false, Drawn, Foliage),
    flora("lily", Static, Cover, true, false, Drawn, Foliage),
    // Boulders and deposits: mined out a course at a time, shrinking a size class.
    flora("rock", Static, Still, true, true, All, Solid),
    flora("berry", Static, Still, true, false, All, Foliage),
    flora("twig", Static, Still, true, false, All, Solid),
    flora("pebble", Static, Still, true, false, All, Solid),
    flora("driftwood", Static, Still, true, false, All, Solid),
    // The forest floor: the dead wood leans and topples under the axe; the caps are picked.
    flora("deadwood", Static, Still, true, true, All, Solid),
    flora("mushroom", Static, Still, true, false, All, Solid),
    flora("toadstool", Static, Still, true, false, All, Solid),
    // Placed pieces. A blueprint (a ghost) is drawn by the raster alone, as the animals are.
    Row { key: "prop", drawer: Drawer::Props, rest: Dyn, wind: Still, hidable: false, moves: true, presence: All, cast: Solid },
    Row { key: "prop_ghost", drawer: Drawer::Props, rest: Dyn, wind: Still, hidable: false, moves: true, presence: Out, cast: Solid },
    // The building's chunks and door leaves, glass and all; its ghosts are the raster's.
    Row { key: "building", drawer: Drawer::Building, rest: Dyn, wind: Still, hidable: false, moves: true, presence: All, cast: Solid },
    Row { key: "building_ghost", drawer: Drawer::Building, rest: Dyn, wind: Still, hidable: false, moves: true, presence: Out, cast: Solid },
    // The far bank: never changes; seen in the lake (the engine's raster lake reflects it);
    // casts no raster shadow (1.1 to 2.6 km out, unlit), so none in hybrid either (masks.rs).
    Row { key: "shore", drawer: Drawer::Shore, rest: Static, wind: Still, hidable: false, moves: false, presence: All, cast: Solid },
];

/// The tiers a ray of mask `mask` can meet anything in ([`Tier::bit`]s): every tier a row whose
/// instances answer that mask can be in ([`Row::tiers_held`]). The split shadow's solid ray
/// (`masks::SOLID_SHADOW_RAY`) skips the WIND tier this way: only plants sway, and plants are
/// foliage (2026-12-11, `the_casters`). Written into the WGSL as `rt_ray_tiers` (wgsl.rs).
pub fn ray_tiers(mask: u8) -> u32 {
    ROWS.iter()
        .filter(|r| crate::masks::instance_mask(Some(r.cast), r.drawer == Drawer::Building) & mask != 0)
        .fold(0, |b, r| b | r.tiers_held())
}

/// A row by its key.
pub fn row(key: &str) -> Option<&'static Row> {
    ROWS.iter().find(|r| r.key == key)
}

/// How far from the eye the wind holds what (phase 74; pathtracer.gd's measured caps).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindReach {
    pub cover_m: f32,
    pub cover_cap: u32,
    pub tree_m: f32,
    pub tree_cap: u32,
}

impl Default for WindReach {
    fn default() -> WindReach {
        WindReach { cover_m: 24.0, cover_cap: 6000, tree_m: 80.0, tree_cap: 1024 }
    }
}

impl WindReach {
    /// Whether a row's instance at `dist` metres is near enough for the wind to hold it (the
    /// selector then takes the nearest up to the caps).
    pub fn reaches(&self, wind: Wind, dist: f32) -> bool {
        match wind {
            Wind::Still => false,
            Wind::Cover => dist <= self.cover_m,
            Wind::Tree => dist <= self.tree_m,
        }
    }
}

/// An instance's state, as its drawer knows it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub hidden: bool,
    /// Posed away from its rest (it moves, or moved and stays where it came to rest outside
    /// the rest tier's last build).
    pub posed: bool,
    /// The wind's selector holds it this frame.
    pub wind_held: bool,
}

/// What stands in the rest tier for an instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestCopy {
    /// It is there, and it is the instance.
    Live,
    /// Left standing in STATIC, passed by every ray: it is hidden.
    Dead,
    /// Left standing in STATIC at its old pose, passed by every ray (`instance::TAKEN`): DYN
    /// holds it now (posed) or the WIND tier does, and a ray that meets it meets it there (a
    /// light ray with WIND off: nowhere, [`Row::light_meets`]).
    Taken,
    /// Left out of the rest tier's next build.
    Absent,
}

/// One copy an instance puts in a tier ([`Row::copies`]): its tier and its row bits
/// (`instance::DEAD`, `TAKEN`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierCopy {
    pub tier: Tier,
    pub bits: u32,
}

impl Row {
    /// Every tier one of its instances can be in ([`Tier::bit`]s; 0: not traced): its rest, DYN
    /// when gameplay moves it, WIND when the wind sways it.
    pub fn tiers_held(&self) -> u32 {
        if self.presence == Presence::Out {
            return 0;
        }
        self.rest.bit() | if self.moves { Tier::Dyn.bit() } else { 0 } | if self.wind != Wind::Still { Tier::Wind.bit() } else { 0 }
    }

    /// The tier an instance is in now: posed is DYN, held by the wind is WIND, else its rest.
    /// `None`: not in any (hidden in a tier that is rebuilt, or the row is not traced).
    pub fn tier(&self, s: State) -> Option<Tier> {
        if self.presence == Presence::Out || s.hidden {
            return None;
        }
        Some(if s.posed {
            Tier::Dyn
        } else if s.wind_held && self.wind != Wind::Still {
            Tier::Wind
        } else {
            self.rest
        })
    }

    /// What its rest tier holds for it.
    pub fn rest_copy(&self, s: State) -> RestCopy {
        if self.presence == Presence::Out {
            return RestCopy::Absent;
        }
        if self.tier(s) == Some(self.rest) {
            return RestCopy::Live;
        }
        if self.rest != Tier::Static {
            // MID is rebuilt without it.
            return RestCopy::Absent;
        }
        if s.hidden { RestCopy::Dead } else { RestCopy::Taken }
    }

    /// Whether the eye's ray meets the instance anywhere: wherever it is now. Every rest copy
    /// that is not [`RestCopy::Live`] is passed or absent.
    pub fn eye_meets(&self, s: State) -> bool {
        self.tier(s).is_some()
    }

    /// Whether a light ray (shadow, mirror) meets it anywhere. `wind_light`:
    /// `FrameFlags::WIND_LIGHT`. Off, an instance the wind holds is met nowhere, whatever its
    /// rest tier: its WIND copy is not traced and its STATIC copy, if it has one, is TAKEN and
    /// passed (Godot's `wind_light` off: "no shadow, bounce or mirror ray" meets the wind's
    /// plants). The first cut let a TAKEN copy stop exactly these rays, so a held bush cast
    /// its unswayed shadow while a held tree, whose MID copy is absent, cast none.
    pub fn light_meets(&self, s: State, wind_light: bool) -> bool {
        match self.tier(s) {
            None => false,
            Some(Tier::Wind) => wind_light,
            Some(_) => true,
        }
    }

    /// What an instance puts in the structures: its rest tier's copy (live, or flagged
    /// [`crate::instance::DEAD`] or [`crate::instance::TAKEN`]: [`Row::rest_copy`]) and, where
    /// it is in another tier now, that tier's live copy. At most two; `None` where there is none.
    pub fn copies(&self, s: State) -> [Option<TierCopy>; 2] {
        use crate::instance::{DEAD, TAKEN};
        let at = |bits: u32| Some(TierCopy { tier: self.rest, bits });
        let rest = match self.rest_copy(s) {
            RestCopy::Live => at(0),
            RestCopy::Dead => at(DEAD),
            RestCopy::Taken => at(TAKEN),
            RestCopy::Absent => None,
        };
        [rest, self.tier(s).filter(|t| *t != self.rest).map(|tier| TierCopy { tier, bits: 0 })]
    }

    /// Whether this row's geometry must be built non-opaque so the any-hit filter can pass a
    /// DEAD or TAKEN copy: a STATIC row that can be hidden, moved or held by the wind. (Its
    /// alpha-cut and glass materials ask anyway, [`crate::MatFlags::asks_any_hit`].)
    pub fn asks_any_hit(&self) -> bool {
        self.rest == Tier::Static && (self.hidable || self.moves || self.wind != Wind::Still)
    }

    /// Whether one of this row's geometries, of a material with `mat` flags, is built opaque.
    pub fn geometry_opaque(&self, mat: crate::MatFlags) -> bool {
        !self.asks_any_hit() && !mat.asks_any_hit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MatFlags;

    #[test]
    fn tiers_bind_in_order() {
        for (i, t) in TIERS.iter().enumerate() {
            assert_eq!(t.tier as usize, i);
        }
        assert_eq!(TIERS.len(), 4);
    }

    #[test]
    fn keys_are_unique() {
        for (i, r) in ROWS.iter().enumerate() {
            assert!(ROWS[i + 1..].iter().all(|o| o.key != r.key), "{}", r.key);
        }
    }

    /// The load-bearing ones: trees and reeds never in STATIC; the terrain in MID; grass and
    /// flowers out of hybrid; everything a ray is sent to see in some mode is in in hybrid but
    /// those and the ghosts.
    #[test]
    fn the_rules() {
        for r in ROWS {
            if r.wind == Wind::Tree || r.key == "reed" || r.key.starts_with("stump_") || r.key.starts_with("felled_") {
                assert_ne!(r.rest, Tier::Static, "{}", r.key);
            }
            // WIND is where things go, never where they rest.
            assert_ne!(r.rest, Tier::Wind, "{}", r.key);
        }
        assert_eq!(row("terrain").unwrap().rest, Tier::Mid);
        let hybrid_out: Vec<&str> = ROWS.iter().filter(|r| r.presence == Presence::Out).map(|r| r.key).collect();
        assert_eq!(hybrid_out, ["grass", "meadow_grass", "flower", "prop_ghost", "building_ghost"]);
    }

    /// The split shadow's two paths (`--rtsplit`): every plant that sways is foliage and casts
    /// through the cascades (the berries ride on the bushes); what lies still or is built is solid
    /// and traced: a stump and a felled trunk too, which are wood on the ground, not a crown.
    #[test]
    fn the_casters() {
        let foliage: Vec<&str> = ROWS.iter().filter(|r| r.cast == Caster::Foliage).map(|r| r.key).collect();
        assert_eq!(foliage, ["pine", "birch", "spruce", "oak", "reed", "bush", "fern", "grass", "meadow_grass", "flower", "waterweed", "lily", "berry"]);
        for r in ROWS {
            assert!(r.drawer == Drawer::Flora || r.cast == Caster::Solid, "{}: only plants are foliage", r.key);
            if r.wind != Wind::Still {
                assert_eq!(r.cast, Caster::Foliage, "{}: what sways casts through the cascades", r.key);
            }
        }
    }

    /// The solids' ray never asks WIND (nothing solid sways); every other ray asks all four.
    #[test]
    fn the_tiers_a_ray_asks() {
        let all = TIERS.iter().fold(0, |b, t| b | t.tier.bit());
        assert_eq!(ray_tiers(crate::masks::SOLID_SHADOW_RAY), all & !Tier::Wind.bit());
        for m in [crate::masks::SHADOW_RAY, crate::masks::EYE_RAY, crate::masks::MIRROR_RAY] {
            assert_eq!(ray_tiers(m), all, "{m}");
        }
        assert_eq!(ray_tiers(crate::masks::PANE_RAY), Tier::Dyn.bit(), "panes are the building's, in DYN");
    }

    #[test]
    fn where_an_instance_is() {
        let tree = row("pine").unwrap();
        let s = State::default();
        assert_eq!(tree.tier(s), Some(Tier::Mid));
        assert_eq!(tree.tier(State { wind_held: true, ..s }), Some(Tier::Wind));
        assert_eq!(tree.tier(State { posed: true, wind_held: true, ..s }), Some(Tier::Dyn), "a falling trunk is DYN's, not the wind's");
        assert_eq!(tree.tier(State { hidden: true, ..s }), None);
        // MID is rebuilt: a tree the wind holds, or that fell, is simply not in it.
        assert_eq!(tree.rest_copy(State { wind_held: true, ..s }), RestCopy::Absent);
        assert_eq!(tree.rest_copy(s), RestCopy::Live);
        // STATIC is not: the copy stays, flagged.
        let fern = row("fern").unwrap();
        assert_eq!(fern.rest_copy(State { wind_held: true, ..s }), RestCopy::Taken);
        assert_eq!(fern.rest_copy(State { hidden: true, ..s }), RestCopy::Dead);
        let rock = row("rock").unwrap();
        assert_eq!(rock.tier(State { wind_held: true, ..s }), Some(Tier::Static), "the wind holds nothing still");
        assert_eq!(rock.rest_copy(State { posed: true, ..s }), RestCopy::Taken);
        let grass = row("grass").unwrap();
        assert_eq!(grass.tier(s), None);
        assert_eq!(grass.rest_copy(s), RestCopy::Absent);
    }

    /// WIND_LIGHT off leaves every plant the wind holds out of the light's rays, whether it
    /// rests in STATIC (a TAKEN copy left standing) or in MID (no copy at all): a bush and a tree
    /// answer alike. On, both are met in WIND; a plant the wind does not hold is met either way.
    #[test]
    fn wind_light_treats_every_rest_tier_alike() {
        let s = State::default();
        let held = State { wind_held: true, ..s };
        for k in ["bush", "fern", "pine", "reed"] {
            let r = row(k).unwrap();
            assert!(!r.light_meets(held, false), "{k}: held, WIND_LIGHT off");
            assert!(r.light_meets(held, true), "{k}: held, WIND_LIGHT on");
            assert!(r.light_meets(s, false) && r.light_meets(s, true), "{k}: at rest");
            assert!(r.eye_meets(held), "{k}: the eye always sees it");
        }
        // The two rest copies differ (a flagged copy in STATIC, none in MID) and the answer
        // does not.
        let (bush, pine) = (row("bush").unwrap(), row("pine").unwrap());
        assert_eq!((bush.rest_copy(held), pine.rest_copy(held)), (RestCopy::Taken, RestCopy::Absent));
        assert_eq!(bush.light_meets(held, false), pine.light_meets(held, false));
        // DYN is always traced: a posed rock is met by every ray, its STATIC copy passed.
        let rock = row("rock").unwrap();
        let posed = State { posed: true, ..s };
        assert!(rock.light_meets(posed, false) && rock.eye_meets(posed));
        assert!(!rock.light_meets(State { hidden: true, ..s }, true));
    }

    /// Opaque unless the row must pass dead or taken copies or the material is cut or glass.
    #[test]
    fn opacity() {
        let none = MatFlags::default();
        assert!(row("terrain").unwrap().geometry_opaque(none));
        assert!(row("pine").unwrap().geometry_opaque(none), "a trunk in MID is opaque");
        assert!(!row("pine").unwrap().geometry_opaque(MatFlags::ALPHA), "its leaves are not");
        assert!(row("building").unwrap().geometry_opaque(none));
        assert!(!row("building").unwrap().geometry_opaque(MatFlags::GLASS));
        assert!(!row("rock").unwrap().geometry_opaque(none), "a boulder is mined out of STATIC");
        assert!(!row("bush").unwrap().geometry_opaque(none));
        assert!(row("shore").unwrap().geometry_opaque(none));
        // Every STATIC row but the shore asks: the table is honest about what that costs.
        let asking: Vec<&str> = ROWS.iter().filter(|r| r.rest == Tier::Static && !r.asks_any_hit()).map(|r| r.key).collect();
        assert_eq!(asking, ["shore"]);
    }

    /// The copies are the rest copy and the tier it is in now: a hidden boulder leaves a DEAD
    /// copy in STATIC and nothing else; a posed one a TAKEN copy and a live DYN one; a posed tree
    /// a live DYN one alone (MID is rebuilt without it).
    #[test]
    fn copies() {
        use crate::instance::{DEAD, TAKEN};
        let s = State::default();
        let pairs = |c: [Option<TierCopy>; 2]| c.map(|c| c.map(|c| (c.tier, c.bits)));
        let (rock, pine, grass) = (row("rock").unwrap(), row("pine").unwrap(), row("grass").unwrap());
        assert_eq!(pairs(rock.copies(s)), [Some((Tier::Static, 0)), None]);
        assert_eq!(pairs(rock.copies(State { hidden: true, ..s })), [Some((Tier::Static, DEAD)), None]);
        assert_eq!(pairs(rock.copies(State { posed: true, ..s })), [Some((Tier::Static, TAKEN)), Some((Tier::Dyn, 0))]);
        assert_eq!(pairs(pine.copies(State { posed: true, ..s })), [None, Some((Tier::Dyn, 0))]);
        assert_eq!(pairs(pine.copies(State { hidden: true, ..s })), [None, None]);
        assert_eq!(pairs(grass.copies(s)), [None, None]);
        // Held: the bush's STATIC copy is taken; the pine has none in MID.
        let (bush, held) = (row("bush").unwrap(), State { wind_held: true, ..s });
        assert_eq!(pairs(bush.copies(held)), [Some((Tier::Static, TAKEN)), Some((Tier::Wind, 0))]);
        assert_eq!(pine.copies(held)[0], None);
        // Every row: a live copy is met by the eye exactly when the table says it is, and every
        // other copy is passed.
        for r in ROWS {
            for bits in 0..8u32 {
                let st = State { hidden: bits & 1 != 0, posed: bits & 2 != 0, wind_held: bits & 4 != 0 };
                let live = r.copies(st).iter().flatten().filter(|c| !crate::instance::passed(c.bits)).count();
                assert_eq!(live == 1, r.eye_meets(st), "{} {st:?}", r.key);
                assert!(live <= 1);
            }
        }
    }

    #[test]
    fn wind_reach() {
        let w = WindReach::default();
        assert!(w.reaches(Wind::Cover, 24.0) && !w.reaches(Wind::Cover, 24.5));
        assert!(w.reaches(Wind::Tree, 80.0) && !w.reaches(Wind::Tree, 81.0));
        assert!(!w.reaches(Wind::Still, 0.0));
    }

    #[test]
    fn the_rest_tiers_are_built_off_the_frame() {
        let off: Vec<&str> = TIERS.iter().filter(|t| t.rebuilt.off_frame()).map(|t| t.name).collect();
        assert_eq!(off, ["STATIC", "MID"]);
        // The flora hands its DYN copies from its posed plants alone (flora.rs `rt_dynamic`):
        // none of its rows rests in DYN.
        assert!(ROWS.iter().filter(|r| r.drawer == Drawer::Flora).all(|r| r.rest != Tier::Dyn));
        // The props and the building hand every copy as DYN's (props.rs, building.rs: a piece
        // moving is their DYN version alone): their rows rest there and never sway.
        for r in ROWS.iter().filter(|r| matches!(r.drawer, Drawer::Props | Drawer::Building)) {
            assert_eq!((r.rest, r.wind), (Tier::Dyn, Wind::Still), "{}", r.key);
        }
    }

    #[test]
    fn every_tier_is_traced_once() {
        let mut o: Vec<u32> = TRACE_ORDER.iter().map(|t| *t as u32).collect();
        o.sort();
        assert_eq!(o, [0, 1, 2, 3]);
        assert_eq!(TRACE_ORDER[0], Tier::Wind, "the nearest first");
    }

    #[test]
    fn tier_bits() {
        assert_eq!(TIERS.map(|t| t.tier.bit()), [1, 2, 4, 8]);
    }
}
