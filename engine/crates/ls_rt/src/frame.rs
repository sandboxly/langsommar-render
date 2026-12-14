//! The tracer's per-frame block: what tracing adds to the raster's `Globals` (common.wgsl),
//! which the tracer's kernels bind as well for the camera, the sun, the sky and the haze. One
//! uniform, every member a 4-byte scalar in 16-byte rows, so the Rust and the WGSL layouts are
//! the same in a uniform buffer (`tests/wgsl.rs` compares every offset). Switches are real u32
//! bits, never Godot's `+0.5` floats.

use crate::masks;
use crate::tiers::Tier;
use bytemuck::{Pod, Zeroable};

/// What is traced this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameFlags(pub u32);

impl FrameFlags {
    /// Hybrid: the sun's shadow is traced (phase 75).
    pub const SHADOWS: FrameFlags = FrameFlags(1);
    /// Hybrid: the lake's mirror is traced (76).
    pub const REFLECT_LAKE: FrameFlags = FrameFlags(2);
    /// Hybrid: the window panes' reflection is traced (76).
    pub const REFLECT_PANES: FrameFlags = FrameFlags(4);
    /// The shadow's answer is blended with the same world point's last frame (`--rttemporal=0`).
    pub const TEMPORAL: FrameFlags = FrameFlags(8);
    /// The light's rays (shadow, mirror) trace the WIND tier too.
    /// Off, they leave the wind's plants out entirely, as Godot's `wind_light` did: they skip
    /// WIND and still pass its TAKEN copies in STATIC (`instance::TAKEN`), so a held bush and a
    /// held tree are equally absent (`tiers::Row::light_meets`). The eye's ray always traces
    /// WIND.
    pub const WIND_LIGHT: FrameFlags = FrameFlags(16);
    /// The reflections' answer is blended with the same surface's last frame (phase 76: only
    /// below the full scale, [`crate::reflect::temporal`], and only right after a frame that
    /// traced them, the shadow's `History`).
    pub const REFLECT_TEMPORAL: FrameFlags = FrameFlags(32);
    /// The shadow traced HARD (`--rthard=`, [`Hard`]): one query a pixel straight at the sun's
    /// centre, no history, no filter; the TAA is the only accumulator.
    pub const SHADOW_HARD: FrameFlags = FrameFlags(64);
    /// With SHADOW_HARD: the ray leaves from the pixel's CENTRE (the unjittered eye ray met with
    /// the surface's plane) rather than from the jittered sample the depth holds.
    pub const SHADOW_CENTRE: FrameFlags = FrameFlags(128);
    /// With SHADOW_HARD: the raw answers go through the two a-trous passes at full strength
    /// (`--rthard=filtered`: does a fixed blur alone bring the hard shadow's walk to the raster's?).
    pub const SHADOW_HARD_FILTER: FrameFlags = FrameFlags(256);
    /// THE SPLIT SHADOW (`--rtsplit`, [`Split`], 2026-12-11): with SHADOW_HARD, the ray asks the
    /// solids alone (`split_mask`: the cascades cast the foliage), and the raw texel keeps the
    /// blocker's distance (z) and the penumbra's radius in pixels (w) for the penumbra filter.
    pub const SHADOW_SPLIT: FrameFlags = FrameFlags(512);
    /// With SHADOW_SPLIT: no ray where the foliage's cascades already shade the point wholly
    /// (the darker of the two is taken, so the ray could not change it).
    pub const SHADOW_SPLIT_SKIP: FrameFlags = FrameFlags(1024);
    pub const ALL: [(&'static str, FrameFlags); 11] = [
        ("SHADOWS", FrameFlags::SHADOWS),
        ("REFLECT_LAKE", FrameFlags::REFLECT_LAKE),
        ("REFLECT_PANES", FrameFlags::REFLECT_PANES),
        ("TEMPORAL", FrameFlags::TEMPORAL),
        ("WIND_LIGHT", FrameFlags::WIND_LIGHT),
        ("REFLECT_TEMPORAL", FrameFlags::REFLECT_TEMPORAL),
        ("SHADOW_HARD", FrameFlags::SHADOW_HARD),
        ("SHADOW_CENTRE", FrameFlags::SHADOW_CENTRE),
        ("SHADOW_HARD_FILTER", FrameFlags::SHADOW_HARD_FILTER),
        ("SHADOW_SPLIT", FrameFlags::SHADOW_SPLIT),
        ("SHADOW_SPLIT_SKIP", FrameFlags::SHADOW_SPLIT_SKIP),
    ];

    pub const fn contains(self, o: FrameFlags) -> bool {
        self.0 & o.0 == o.0
    }
}

impl std::ops::BitOr for FrameFlags {
    type Output = FrameFlags;
    fn bitor(self, o: FrameFlags) -> FrameFlags {
        FrameFlags(self.0 | o.0)
    }
}

/// A debug view: the primary ray's hit painted as one thing (phases 72-73, `--rtview=`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebugView {
    Off = 0,
    /// The hit's interpolated normal.
    Normal = 1,
    /// The hit's distance, on a log ramp.
    Distance = 2,
    /// The terrain's four surface weights.
    TerrainWeights = 3,
    /// The hit's uv.
    Uv = 4,
    /// The hit's albedo (73).
    Albedo = 5,
    /// The vertex colour, decoded (73).
    VertexColour = 6,
    /// Glass magenta, the rest grey (73).
    Glass = 7,
    /// Which tier each hit came from.
    Tier = 8,
    /// The traced distance against the raster's depth, pixel by pixel ([`crate::agree`]): does
    /// the scene in the structures stand where the raster drew it (phase 72's check).
    Agree = 9,
}

impl DebugView {
    pub const ALL: [(&'static str, DebugView); 10] = [
        ("off", DebugView::Off),
        ("normal", DebugView::Normal),
        ("distance", DebugView::Distance),
        ("terrain", DebugView::TerrainWeights),
        ("uv", DebugView::Uv),
        ("albedo", DebugView::Albedo),
        ("vcol", DebugView::VertexColour),
        ("glass", DebugView::Glass),
        ("tier", DebugView::Tier),
        ("agree", DebugView::Agree),
    ];

    /// The Godot tracer's `--ptdbg=N` numbers for the same views (PATHTRACER.CLAUDE.md: 1
    /// albedo, 2 normal, 4 distance, 5 terrain weights, 6 vertex colour, 7 uv, 8 glass), so a
    /// command line from its notes still means the same picture. Its 3 (the gloss) has no
    /// engine view yet.
    pub const GODOT: [(u32, DebugView); 7] = [
        (1, DebugView::Albedo),
        (2, DebugView::Normal),
        (4, DebugView::Distance),
        (5, DebugView::TerrainWeights),
        (6, DebugView::VertexColour),
        (7, DebugView::Uv),
        (8, DebugView::Glass),
    ];

    /// `--rtview=<name>`.
    pub fn parse(s: &str) -> Option<DebugView> {
        DebugView::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }

    /// `--ptdbg=N`.
    pub fn from_godot(n: u32) -> Option<DebugView> {
        DebugView::GODOT.iter().find(|(k, _)| *k == n).map(|(_, v)| *v)
    }

    pub fn name(self) -> &'static str {
        DebugView::ALL[self as usize].0
    }
}

/// The block. 112 bytes: phase 71's six rows and phase 77's sun reach. (The path tracer's
/// numbers, phases 77-89, are on the branch `rt-advanced` since 2026-11-22.)
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RtFrame {
    /// [`FrameFlags`].
    pub flags: u32,
    /// The seed's frame counter ([`crate::seed::seed`]).
    pub frame: u32,
    /// [`DebugView`].
    pub view: u32,
    /// [`Tier::bit`] of each structure bound and non-empty this frame (an empty WIND is not
    /// traced at all).
    pub tiers: u32,

    /// The ray masks ([`masks`]).
    pub eye_mask: u32,
    pub shadow_mask: u32,
    pub mirror_mask: u32,
    pub pane_mask: u32,

    /// The world's canopy and stand maps (canopy.rs) as bindless slots: the terrain's floor and
    /// flora's cover shade (`canopy_shade`) both read them.
    pub canopy_slot: u32,
    pub stand_slot: u32,
    /// How many material records and instance rows are bound (a debug view paints an index past
    /// either instead of reading it).
    pub materials: u32,
    pub rows: u32,

    /// The sun's cone: the disc's radius on the unit tangent plane (pt_trace.glsl
    /// `cone_sample`), times `--rtsun=`; 0 is a hard edge.
    pub sun_cone: f32,
    /// The shadow ray's origin, off the depth buffer's point by `pull_base` along the surface's
    /// normal (from the depth, turned toward the eye) and `pull_sun + pull_per_m * distance` along
    /// the ray: the traced copy of a surface (a coarser terrain level far out, a leaf the wind
    /// holds elsewhere) may lie over the rasterised one (pt_trace.glsl's comment). On phase 70's
    /// load-bearing list, which pulled toward the eye; not since 2026-12-10, when that slid the
    /// dapple over the ground as the eye walked (pt_shadow.wgsl `depth_normal`).
    pub pull_base: f32,
    pub pull_per_m: f32,
    pub pull_sun: f32,

    /// The shadow's history: this frame's answer weighs `keep_new`, and only where last
    /// frame's distance to the same point matches within `match_rel * d + match_abs`.
    pub keep_new: f32,
    pub match_rel: f32,
    pub match_abs: f32,
    /// The shadow ray's reach (m).
    pub shadow_tmax: f32,

    /// The lake's mirror: the pixel's footprint is clamped to `lake_footprint` m (Godot: the 20x
    /// clamp speckled), and the wave's tilt of the ray damped by `kd = clamp(lake_kd / dist,
    /// lake_kd_floor, 1)` (following every facet blotched). kd guards the FAR lake only (it is 1
    /// inside `lake_kd` m): near it the flat mirror ray decides what is mirrored (pt_reflect.wgsl
    /// `lake_mirror`; the rippled ray alone put sand patches in the swash). 5 m and 1.5 % since
    /// 2026-12-09 (were 10 m and 12 %): at 12 % a resolved long train still swung the far bank's
    /// reflection by pixels while the bank stood still (the user: "The reflection of the far
    /// trees is moving"); water.wgsl `MIRROR_KD_*` damps the raster's read by the same numbers.
    pub lake_footprint: f32,
    pub lake_kd: f32,
    pub lake_kd_floor: f32,
    /// The pane ray starts this far past the glass (m).
    pub pane_tmin: f32,

    /// THE SUN'S CONE ENDS (phase 76's follow-up, docs/rust-engine.md): a sun ray samples the
    /// disc over its first `sun_reach` metres and runs parallel to the sun's centre after them
    /// (pt_scene.wgsl `rt_sun_visible`), so a caster farther off than that blurs no wider than
    /// `2 sun_cone sun_reach`. A plain cone at a low sun spread a birch 150 m off over metres
    /// and the long shadows on the sand were averaged away, where the raster's cascades keep
    /// them (a fixed filter of a texel or two, whatever the caster's distance).
    pub sun_reach: f32,
    /// The split shadow's ray mask ([`masks::SOLID_SHADOW_RAY`]: the solids; `--rtsplit`).
    pub split_mask: u32,
    pub pad_b: u32,
    pub pad_c: u32,
}

/// The numbers a run starts from, before its flags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tunables {
    pub sun_cone: f32,
    pub temporal: bool,
    /// [`RtFrame::sun_reach`] (`--rtsunreach=`).
    pub sun_reach: f32,
    /// `--rthard=` (an experiment behind a flag, 2026-12-11).
    pub hard: Hard,
    /// `--rtsplit[=filtered][,skip]` (an experiment behind a flag, 2026-12-11).
    pub split: Split,
}

/// THE SPLIT SHADOW (`--rtsplit`, 2026-12-11; RENDERING.CLAUDE.md): the user's idea after the hard
/// experiment failed on foliage. The FOLIAGE (tiers.rs `Caster`: the trees, the bushes, every
/// plant whose shadow is leaf-gap dapples) casts through the cascades, which walk steadily; the
/// SOLIDS (the terrain, the building, the props, rocks, dead wood) through one hard ray a pixel at
/// the sun's centre (the `--rthard=jitter` path: full scale, no history), which gives sharp
/// contact shadows; every lit shader takes the darker of the two (common.wgsl `sun_shadow`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub on: bool,
    /// The blocker-distance penumbra filter over the traced part (pt_shadow.wgsl `penumbra`).
    pub filtered: bool,
    /// No ray where the foliage's cascades already shade the point wholly.
    pub skip: bool,
}

impl Split {
    /// `--rtsplit`'s value: empty, `1` or `hard` the hard trace, `filtered` the filter over it,
    /// `skip` with either (`filtered,skip`), `0` or `off` none.
    pub fn parse(v: &str) -> Option<Split> {
        let mut s = Split { on: true, ..Split::default() };
        for w in v.split([',', '+']).filter(|w| !w.is_empty()) {
            match w {
                "0" | "off" => return (v == w).then_some(Split::default()),
                "1" | "hard" | "on" => {}
                "filtered" => s.filtered = true,
                "skip" => s.skip = true,
                _ => return None,
            }
        }
        Some(s)
    }
}

/// THE HARD SHADOW EXPERIMENT (`--rthard=jitter|centre`, 2026-12-11; RENDERING.CLAUDE.md): the
/// sun's shadow traced at the full scale, one query a pixel at the sun's centre (a point sun), no
/// history, no resolve, no filter, the raw answer read by the lit shaders as it is, so the TAA is
/// the only thing that accumulates. Off by default; a machine traces at 1.0 under it and the
/// governor does not step it down. `Jitter` leaves the ray from the point the depth holds (the
/// TAA's jittered sample: the edge is anti-aliased by the TAA as any raster edge is); `Centre`
/// from the pixel's unjittered centre on the surface's plane (Shadow of the Tomb Raider's
/// flat-ground flicker came from jittered origins).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Hard {
    #[default]
    Off,
    Jitter,
    Centre,
    /// `Jitter` and the filter's two passes at full strength over the raw answers.
    Filtered,
    /// `Filtered` twice over (four passes: a wider blur).
    Filtered2,
}

impl Hard {
    pub fn parse(v: &str) -> Option<Hard> {
        match v {
            "0" | "off" => Some(Hard::Off),
            "1" | "jitter" => Some(Hard::Jitter),
            "centre" | "center" => Some(Hard::Centre),
            "filtered" => Some(Hard::Filtered),
            "filtered2" => Some(Hard::Filtered2),
            _ => None,
        }
    }

    pub fn on(self) -> bool {
        self != Hard::Off
    }
}

/// The sun's cone ends this far from the point (m): `2 * 0.008 * 8` = 0.13 m of penumbra at
/// most, about what the raster's PCF gives a shadow across its cascades. Measured at the low-sun
/// shore pose (20:24, Greyhawk, the shadow at the full scale): the plain cone left the sand under
/// the birches 60-200 m up-sun with no streak at all, its mean luminance the raster's (0.2552
/// both, the shadow there but averaged flat); 24 m kept a faint streak, 12 m most of it, 6 m the
/// raster's (the sand's deviation 0.0487 against the raster's 0.0479, the plain cone's 0.0433).
/// 8 m: within the raster's band, and a contact shadow under it still the disc's.
pub const SUN_REACH: f32 = 8.0;

impl Default for Tunables {
    fn default() -> Tunables {
        // 0.008: the Godot tracer's tuned disc (pathtracer.gd `_put(o, sun_dir, 0.008)`), the
        // starting point; phase 75 judges it against the engine's own cascades.
        Tunables { sun_cone: 0.008, temporal: true, sun_reach: SUN_REACH, hard: Hard::Off, split: Split { on: false, filtered: false, skip: false } }
    }
}

impl RtFrame {
    /// The hybrid frame's block. `flags`: what is traced; `tiers`: what is bound.
    pub fn hybrid(t: &Tunables, flags: FrameFlags, frame: u32, view: DebugView, tiers: &[Tier]) -> RtFrame {
        let mut f = flags;
        if !t.temporal {
            f = FrameFlags(f.0 & !(FrameFlags::TEMPORAL.0 | FrameFlags::REFLECT_TEMPORAL.0));
        }
        match t.hard {
            Hard::Off => {}
            Hard::Jitter => f = f | FrameFlags::SHADOW_HARD,
            Hard::Centre => f = f | FrameFlags::SHADOW_HARD | FrameFlags::SHADOW_CENTRE,
            Hard::Filtered | Hard::Filtered2 => f = f | FrameFlags::SHADOW_HARD | FrameFlags::SHADOW_HARD_FILTER,
        }
        // The split traces the hard way (jittered origin, the sun's centre), the solids alone.
        if t.split.on {
            f = FrameFlags(f.0 & !(FrameFlags::SHADOW_CENTRE.0 | FrameFlags::SHADOW_HARD_FILTER.0)) | FrameFlags::SHADOW_HARD | FrameFlags::SHADOW_SPLIT;
            if t.split.skip {
                f = f | FrameFlags::SHADOW_SPLIT_SKIP;
            }
        }
        RtFrame {
            flags: f.0,
            frame,
            view: view as u32,
            tiers: tiers.iter().fold(0, |b, t| b | t.bit()),
            eye_mask: masks::EYE_RAY as u32,
            shadow_mask: masks::SHADOW_RAY as u32,
            mirror_mask: masks::MIRROR_RAY as u32,
            pane_mask: masks::PANE_RAY as u32,
            canopy_slot: crate::material::NO_SLOT as u32,
            stand_slot: crate::material::NO_SLOT as u32,
            materials: 0,
            rows: 0,
            sun_cone: t.sun_cone,
            pull_base: 0.02,
            pull_per_m: 0.003,
            pull_sun: 0.02,
            keep_new: 0.25,
            match_rel: 0.03,
            match_abs: 0.05,
            shadow_tmax: 20000.0,
            lake_footprint: 40.0,
            lake_kd: 5.0,
            lake_kd_floor: 0.015,
            pane_tmin: 0.05,
            sun_reach: t.sun_reach,
            split_mask: masks::SOLID_SHADOW_RAY as u32,
            pad_b: 0,
            pad_c: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole 16-byte rows, nothing implicit: the same in a uniform buffer and in WGSL.
    #[test]
    fn the_block_is_whole_rows() {
        assert_eq!(std::mem::size_of::<RtFrame>(), 112);
        assert_eq!(std::mem::size_of::<RtFrame>() % 16, 0);
        assert_eq!(std::mem::offset_of!(RtFrame, eye_mask), 16);
        assert_eq!(std::mem::offset_of!(RtFrame, sun_cone), 48);
        assert_eq!(std::mem::offset_of!(RtFrame, lake_footprint), 80);
        assert_eq!(std::mem::offset_of!(RtFrame, sun_reach), 96);
    }

    #[test]
    fn the_load_bearing_numbers() {
        let f = RtFrame::hybrid(&Tunables::default(), FrameFlags::SHADOWS | FrameFlags::TEMPORAL, 7, DebugView::Off, &[Tier::Static, Tier::Mid, Tier::Dyn]);
        assert_eq!((f.pull_base, f.pull_per_m, f.pull_sun), (0.02, 0.003, 0.02));
        assert_eq!((f.keep_new, f.match_rel, f.match_abs), (0.25, 0.03, 0.05));
        assert_eq!((f.lake_footprint, f.lake_kd, f.lake_kd_floor, f.pane_tmin), (40.0, 5.0, 0.015, 0.05));
        assert_eq!(f.tiers, 0b0111);
        assert_eq!(f.pane_mask, masks::GLASS as u32);
        assert!(FrameFlags(f.flags).contains(FrameFlags::TEMPORAL));
        let off = RtFrame::hybrid(&Tunables { temporal: false, ..Tunables::default() }, FrameFlags::SHADOWS | FrameFlags::TEMPORAL, 0, DebugView::Off, &[]);
        assert!(!FrameFlags(off.flags).contains(FrameFlags::TEMPORAL));
    }

    /// `--rthard=`: the two flags ride on the frame; off by default.
    #[test]
    fn the_hard_experiment() {
        let flags = |h: Hard| FrameFlags(RtFrame::hybrid(&Tunables { hard: h, ..Tunables::default() }, FrameFlags::SHADOWS, 0, DebugView::Off, &[]).flags);
        assert!(!flags(Hard::Off).contains(FrameFlags::SHADOW_HARD));
        assert!(flags(Hard::Jitter).contains(FrameFlags::SHADOW_HARD) && !flags(Hard::Jitter).contains(FrameFlags::SHADOW_CENTRE));
        assert!(flags(Hard::Centre).contains(FrameFlags::SHADOW_HARD | FrameFlags::SHADOW_CENTRE));
        assert_eq!(Tunables::default().hard, Hard::Off);
        assert_eq!((Hard::parse("jitter"), Hard::parse("centre"), Hard::parse("off"), Hard::parse("x")), (Some(Hard::Jitter), Some(Hard::Centre), Some(Hard::Off), None));
    }

    /// `--rtsplit`: the hard path's flag, the solids' mask, the skip only when asked; off by default.
    #[test]
    fn the_split_shadow() {
        let frame = |s: Split| RtFrame::hybrid(&Tunables { split: s, ..Tunables::default() }, FrameFlags::SHADOWS, 0, DebugView::Off, &[]);
        assert!(!FrameFlags(frame(Split::default()).flags).contains(FrameFlags::SHADOW_SPLIT));
        let on = frame(Split::parse("").unwrap());
        assert!(FrameFlags(on.flags).contains(FrameFlags::SHADOW_HARD | FrameFlags::SHADOW_SPLIT));
        assert!(!FrameFlags(on.flags).contains(FrameFlags::SHADOW_SPLIT_SKIP));
        assert_eq!((on.split_mask, on.shadow_mask), (masks::SOLID_SHADOW_RAY as u32, masks::SHADOW_RAY as u32), "the pane's glint still asks every caster");
        assert!(FrameFlags(frame(Split::parse("filtered,skip").unwrap()).flags).contains(FrameFlags::SHADOW_SPLIT_SKIP));
        assert_eq!(Split::parse("filtered"), Some(Split { on: true, filtered: true, skip: false }));
        assert_eq!(Split::parse("off"), Some(Split::default()));
        assert_eq!(Split::parse("soft"), None);
        assert_eq!(Tunables::default().split, Split::default());
    }

    #[test]
    fn views_parse() {
        for (n, v) in DebugView::ALL {
            assert_eq!(DebugView::parse(n), Some(v));
        }
        assert_eq!(DebugView::parse("nope"), None);
        assert_eq!(DebugView::from_godot(2), Some(DebugView::Normal));
        assert_eq!(DebugView::from_godot(3), None);
        assert_eq!(DebugView::Agree.name(), "agree");
        for (i, (_, v)) in DebugView::ALL.iter().enumerate() {
            assert_eq!(*v as usize, i);
        }
    }
}
