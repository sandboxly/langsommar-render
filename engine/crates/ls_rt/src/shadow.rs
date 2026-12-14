//! The hybrid mode's sun shadow (phase 75) as plain data: whether a machine traces it or takes
//! the cascades, at what fraction of the frame it traces, how big that target is, and how the lit
//! shaders' depth-aware upsample decides that a traced texel answers for a fragment. The wgpu side
//! is `ls_render/src/rt/shadow.rs`, the kernel `shaders/pt_shadow.wgsl`, the read `common.wgsl`
//! `traced_shadow`.
//!
//! WHY PER MACHINE: phase 72 measured one primary ray a pixel at 2560x1440 at 111 ms on the M2
//! Max (Metal's ray query runs in compute there: Apple's ray-tracing hardware begins with the M3)
//! and 4.5 ms on the R9700. One with the hardware (an M3 or later) and every Vulkan or DX12
//! adapter that offers ray query at all (RDNA 2 and later, RTX, Arc: ray query there IS the
//! hardware) trace every pixel. A machine that emulates it takes the sun's shadow from the
//! cascades in hybrid ([`HYBRID_SUN`], 2026-12-11) and keeps the traced reflections.

/// Whether the adapter traces in hardware or emulates ray query in compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accel {
    Hardware,
    Emulated,
}

/// How the hybrid mode casts the sun's shadow on a machine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SunShadow {
    /// Traced, at this fraction of the render size per axis (the lit shaders upsample it by depth).
    Traced(f32),
    /// The shadow map's cascades, as with ray tracing off.
    Cascades,
}

/// The hybrid sun shadow by [`Accel`] (2026-12-11, the user: the traced shadow while walking on
/// the M2 Max was "broken beyond anything we could accept").
///
/// THE EMULATED ROW TRACED A QUARTER until then. Phase 75 measured the forest bench at 2560x1440
/// on the M2 Max: the shadow cost +110 ms a frame at 1, +32 ms at 0.5 and +9.5 ms at 0.25 (a
/// shadow ray costs what a primary ray does there), so a quarter per axis was the only scale
/// inside the 33.3 ms target: ONE ray per 16 pixels, with a sun-disc sample, rebuilt by a history
/// and two a-trous passes. Still it held; walking it could not: the sparse texel grid is fixed to
/// the screen and slides over the ground, and every walked frame re-mixes the dapple onto it
/// (RENDERING.CLAUDE.md, the four motions: all four, Mellanstad 17:30, ground / far slope /
/// grass, hybrid+TAA 7.5 / 12.0 / 6.4 against the raster+TAA's 3.4 / 6.8 / 2.3, after every
/// history and filter fix that measured anything). Shipped games trace at least one ray a pixel
/// for their sun shadow; a quarter cannot be filtered into one. So a machine without the hardware
/// takes the cascades, which walk at the raster's figures, and keeps the traced reflections.
///
/// THE HARDWARE ROW FOLLOWED the same day (the user: "I'd rather eliminate raytracing than leave
/// it like this"). Its full-scale trace with a history walked 8.9 / 12.1 / 8.0 on the R9700 against
/// the raster's 4.7 / 7.3 / 2.9; the shipped games' recipe, one hard ray a pixel with no history
/// (`--rthard`), 8.5 / 13.3 / 7.5: TAA lags a hard edge by a pixel while walking, and a blur over it
/// still left 5.5 / 9.1 / 4.2. And it cost 15.9 ms of the 4K forest frame (36.2 ms against 16.7);
/// tracing only within 15 m still 9.3 ms (the ground under the near canopy is the cost).
/// So every machine takes the cascades; hybrid traces the reflections only.
/// `--rtshadowscale=` (and `--rthard=`) still trace on any machine: the probes' lever.
pub const HYBRID_SUN: [(Accel, SunShadow); 2] = [(Accel::Hardware, SunShadow::Cascades), (Accel::Emulated, SunShadow::Cascades)];

/// The first Apple silicon generation with ray-tracing hardware (the M3, 2023).
pub const APPLE_HARDWARE_FROM: u32 = 3;

/// What an adapter of this name on this backend traces with. Apple's names are "Apple M2 Max",
/// "Apple M3 Pro", "Apple M4"...: the generation decides. An Apple name the rule cannot read is
/// taken as emulated (the slow guess costs resolution, the fast one costs 100 ms a frame).
pub fn accel_of(adapter_name: &str, metal: bool) -> Accel {
    if !metal {
        return Accel::Hardware;
    }
    let generation = adapter_name
        .split_whitespace()
        .find_map(|w| w.strip_prefix('M').and_then(|n| n.parse::<u32>().ok()));
    match generation {
        Some(n) if n >= APPLE_HARDWARE_FROM => Accel::Hardware,
        _ => Accel::Emulated,
    }
}

/// How a machine casts the hybrid sun shadow ([`HYBRID_SUN`]).
pub fn hybrid_sun(a: Accel) -> SunShadow {
    HYBRID_SUN.iter().find(|r| r.0 == a).map(|r| r.1).unwrap_or(SunShadow::Cascades)
}

/// The scale a machine traces the sun's shadow at, or None where it takes the cascades. A run's
/// pinned scale (`--rtshadowscale=`, `--rthard=`) traces on any machine.
pub fn trace_scale(a: Accel, pinned: Option<f32>) -> Option<f32> {
    pinned.or(match hybrid_sun(a) {
        SunShadow::Traced(s) => Some(s),
        SunShadow::Cascades => None,
    })
}

/// The smallest scale a run may ask for (a quarter of a pixel in each axis below this is not a
/// shadow any more).
pub const MIN_SCALE: f32 = 0.125;

/// The traced target's size for a render size and a scale: rounded up, never empty.
pub fn target_size(render: (u32, u32), scale: f32) -> (u32, u32) {
    let s = scale.clamp(MIN_SCALE, 1.0);
    let f = |n: u32| ((n as f32 * s).ceil() as u32).max(1);
    (f(render.0), f(render.1))
}

/// The depth-aware upsample's test (common.wgsl `traced_shadow`): a traced texel answers for a
/// fragment when its point's distance from the eye is the fragment's within `rel * d + abs` m.
/// The SAME band as the shadow's history match (frame.rs `match_rel`, `match_abs`): both ask
/// "is this the same surface", and a test pins the raster's copy of the numbers to these.
pub const UPSAMPLE_REL: f32 = 0.03;
pub const UPSAMPLE_ABS: f32 = 0.05;

/// The traced shadow's history (the kernel's last-frame texture): whether this frame may blend
/// with it. Only a frame that traced leaves a history, and only the frame right after one may
/// read it: the kernel reprojects through LAST frame's matrix, so a texture written before a gap
/// (a night, the cascades' option off, a time skip: frames that did not trace) would be read
/// through the wrong matrix, with the sun hours away, and wherever the distance band matched
/// (a still eye) the evening's shadows ghosted into the morning at 75 % for ten frames (the
/// phase 75 review). A gap therefore forgets it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct History {
    /// Traced frames in a row, the current one included.
    run: u32,
}

impl History {
    /// This frame traces or not; true when it blends with a history.
    pub fn step(&mut self, traced: bool) -> bool {
        self.run = if traced { self.run.saturating_add(1) } else { 0 };
        self.run > 1
    }

    /// The textures were made again: nothing in them.
    pub fn forget(&mut self) {
        self.run = 0;
    }
}

/// THE RESOLVE (pt_shadow.wgsl `resolve`, 2026-12-10: the user, "raytraced shadows flicker while
/// the player is moving"). A texel's visibility is a running mean over the frames it has held,
/// up to `HISTORY_MAX` (16: the walk's 4 x 4 pixels of a quarter-scale texel, each once); the
/// history is clamped to this frame's 3 x 3 neighbourhood's mean plus or minus `CLAMP_SIGMA`
/// deviations, the deviation never below `CLAMP_FLOOR` (nine answers of 0 or 1 are often all
/// alike where the truth is 0.9, and a box of their deviation alone shut on them); a clamp that
/// moved the history by `x` keeps `1 - CLAMP_FORGET x` of its count. RENDERING.CLAUDE.md has the
/// measurements. The shadow no longer reads `keep_new` (the reflections' panes and near lake do).
pub const HISTORY_MAX: f32 = 16.0;
pub const CLAMP_SIGMA: f32 = 1.5;
pub const CLAMP_FLOOR: f32 = 0.2;
pub const CLAMP_FORGET: f32 = 4.0;

/// The Globals' `shadow.w` (common.wgsl): which shadow every lit shader reads. 0: none (night, the
/// option off), 1: the cascades, 2: the traced texture, 3: the darker of the two (the split).
pub const SHADOW_OFF: f32 = 0.0;
pub const SHADOW_CASCADES: f32 = 1.0;
pub const SHADOW_TRACED: f32 = 2.0;
pub const SHADOW_SPLIT: f32 = 3.0;

/// Which casters ([`Caster`]) a path of the sun's shadow draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Casters {
    pub solid: bool,
    pub foliage: bool,
}

impl Casters {
    pub const ALL: Casters = Casters { solid: true, foliage: true };
    pub const NONE: Casters = Casters { solid: false, foliage: false };
    pub const SOLID: Casters = Casters { solid: true, foliage: false };
    pub const FOLIAGE: Casters = Casters { solid: false, foliage: true };

    pub fn admits(self, c: Caster) -> bool {
        match c {
            Caster::Solid => self.solid,
            Caster::Foliage => self.foliage,
        }
    }

    pub fn any(self) -> bool {
        self.solid || self.foliage
    }

    /// The ray mask that asks for these casters (masks.rs).
    pub fn ray_mask(self) -> u8 {
        (if self.solid { crate::masks::CASTS } else { 0 }) | if self.foliage { crate::masks::FOLIAGE } else { 0 }
    }
}

/// How a frame casts the sun's shadow: what the cascades draw, what the ray asks for, and what
/// the lit shaders read (`shadow.w`). A TABLE, so a new split is a row ([`SUN_PATHS`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunPaths {
    pub name: &'static str,
    pub cascades: Casters,
    pub traced: Casters,
    pub read: f32,
}

/// THE SPLIT (`--rtsplit`, 2026-12-11, the user's idea; RENDERING.CLAUDE.md): the foliage's
/// dapples crawl under one hard ray a pixel while walking and cost ~16 ms of the 4K forest frame
/// (the any-hit alpha tests on leaves), so the foliage casts through the cascades, and a ray asks
/// only the solids, whose sharp contact shadows are what tracing is for.
pub const SUN_PATHS: [SunPaths; 3] = [
    SunPaths { name: "cascades", cascades: Casters::ALL, traced: Casters::NONE, read: SHADOW_CASCADES },
    SunPaths { name: "traced", cascades: Casters::NONE, traced: Casters::ALL, read: SHADOW_TRACED },
    SunPaths { name: "split", cascades: Casters::FOLIAGE, traced: Casters::SOLID, read: SHADOW_SPLIT },
];

/// The frame's row: traced or not, split or not. A split frame whose cascades cannot be drawn
/// (none this frame) traces everything instead, so nothing loses its shadow.
pub fn sun_paths(traced: bool, split: bool, cascades_drawn: bool) -> &'static SunPaths {
    let name = match (traced, split && cascades_drawn) {
        (false, _) => "cascades",
        (true, false) => "traced",
        (true, true) => "split",
    };
    SUN_PATHS.iter().find(|p| p.name == name).unwrap()
}

use crate::tiers::Caster;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apple_before_the_m3_emulates() {
        assert_eq!(accel_of("Apple M2 Max", true), Accel::Emulated);
        assert_eq!(accel_of("Apple M1", true), Accel::Emulated);
        assert_eq!(accel_of("Apple M3 Pro", true), Accel::Hardware);
        assert_eq!(accel_of("Apple M4", true), Accel::Hardware);
        assert_eq!(accel_of("Apple M10 Ultra", true), Accel::Hardware);
        assert_eq!(accel_of("Apple Paravirtual device", true), Accel::Emulated, "unreadable: the slow guess");
        assert_eq!(accel_of("AMD Radeon Graphics (RADV GFX1201)", false), Accel::Hardware);
    }

    #[test]
    fn the_scales() {
        assert_eq!(trace_scale(Accel::Hardware, None), None, "no machine traces the sun unpinned (HYBRID_SUN)");
        assert_eq!(trace_scale(Accel::Emulated, None), None, "an M1/M2 takes the cascades");
        assert_eq!(trace_scale(Accel::Emulated, Some(0.25)), Some(0.25), "a pinned scale traces anywhere");
        assert_eq!(trace_scale(Accel::Hardware, Some(0.5)), Some(0.5));
        assert_eq!(target_size((2560, 1440), 1.0), (2560, 1440));
        assert_eq!(target_size((2560, 1440), 0.5), (1280, 720));
        assert_eq!(target_size((1601, 901), 0.5), (801, 451), "rounded up: the last row is covered");
        assert_eq!(target_size((2560, 1440), 0.0), (320, 180), "clamped to MIN_SCALE");
        assert_eq!(target_size((1, 1), 0.125), (1, 1));
    }

    /// Each row casts every caster exactly once, and the split's ray is the solids' ray.
    #[test]
    fn the_sun_paths() {
        for p in SUN_PATHS {
            for c in [Caster::Solid, Caster::Foliage] {
                assert!(p.cascades.admits(c) != p.traced.admits(c), "{}: {c:?} cast by one path", p.name);
            }
        }
        let split = sun_paths(true, true, true);
        assert_eq!((split.read, split.traced.ray_mask()), (SHADOW_SPLIT, crate::masks::SOLID_SHADOW_RAY));
        assert_eq!(sun_paths(true, false, true).traced.ray_mask(), crate::masks::SHADOW_RAY);
        assert_eq!(sun_paths(true, true, false).name, "traced", "no cascades this frame: the ray asks everything");
        assert_eq!(sun_paths(false, true, true).name, "cascades");
    }

    /// A history only from the second traced frame in a row: a gap (a night, a frame the sun
    /// was too low) or new textures forget it.
    #[test]
    fn the_history_forgets_a_gap() {
        let mut h = History::default();
        assert!(!h.step(true), "the first frame has nothing to blend with");
        assert!(h.step(true));
        assert!(h.step(true));
        assert!(!h.step(false));
        assert!(!h.step(false), "the night");
        assert!(!h.step(true), "the sunrise starts afresh");
        assert!(h.step(true));
        h.forget();
        assert!(!h.step(true), "new textures");
        assert!(h.step(true));
    }

    /// The upsample asks the history's question with the history's numbers.
    #[test]
    fn the_upsample_band_is_the_historys() {
        let f = crate::RtFrame::hybrid(&Default::default(), crate::FrameFlags::SHADOWS, 0, crate::DebugView::Off, &[]);
        assert_eq!((UPSAMPLE_REL, UPSAMPLE_ABS), (f.match_rel, f.match_abs));
    }
}
