//! The hybrid mode's traced reflections (phase 76) as plain data: at what fraction of the frame
//! a machine traces them, whether that fraction keeps a history, what a texel of the target says
//! and how the readers (water.wgsl, building.wgsl's glass, through common.wgsl
//! `traced_reflection`) decide that a texel answers for their fragment. The wgpu side is
//! `langsommar/src/rt/reflect.rs`, the kernel `shaders/pt_reflect.wgsl`.
//!
//! WHAT IS TRACED: per texel, the depth prepass's pixel under it. A window pane in front of what
//! the depth holds (no pane is in the prepass: the pane ray, DYN only, finds it), else the lake
//! where the eye's ray meets y = 0 before the depth. The eye ray is mirrored (the lake about the
//! engine's own wave normal, waves.wgsl's `ls_wave_surface` at the texel's two steps and damped
//! by `kd`; a pane about its own normal), traced with the SEEN mask, and its hit lit cheaply
//! (albedo x the traced sun x the clouds, the engine's fill, the fires; fogged as the raster's
//! frame holds it). A ray that leaves the world reads the sky as the raster's own mirror would.
//!
//! WHY A SCALE PER MACHINE, AS FOR THE SHADOW: a ray costs the M2 Max about 33 ns whatever it is
//! (phase 75), and a lake texel asks two (the mirror and the hit's sun). The scales are measured
//! in phase 76 (docs/rust-engine.md).

use crate::shadow::Accel;

/// The reflections' resolution, as a fraction of the render size per axis, by [`Accel`]
/// (phase 76's measurements: docs/rust-engine.md, the shore pose at 2560x1440).
/// - Emulated (an M1/M2 Mac): a quarter, as the shadow. +4.9 ms of GPU at a quarter, +13.4 at a
///   half (the frame 33.0 ms, the Mac's whole budget), +44 at the full scale.
/// - Hardware: a HALF, not the full scale, though the full scale is affordable there. At the
///   full scale a texel is its pixel and keeps no history (a mirror takes no random numbers),
///   and the lake held still changed frame to frame twice as much as the raster's (over 8
///   levels on 3.1 % of the lake's pixels against 1.6 %: the far bank's crisp mirror image under
///   the temporal antialiasing's jitter); at a half, with the walk and the history, 1.2 %, and a
///   quarter of the rays.
pub const SCALES: [(Accel, f32); 2] = [(Accel::Hardware, 0.5), (Accel::Emulated, 0.25)];

/// The default scale for a machine (`--rtreflectscale=` overrides it).
pub fn default_scale(a: Accel) -> f32 {
    SCALES.iter().find(|r| r.0 == a).map(|r| r.1).unwrap_or(1.0)
}

/// Whether the reflections keep a history at this scale. At the full scale a texel is its pixel,
/// and a mirror takes no random numbers (phase 70's load-bearing list): the frame's own temporal
/// antialiasing resolves the jitter, and a history would only lag. Below it the texel's sample
/// walks inside the texel frame by frame (the shadow's R2 walk) and the history gathers the
/// texel's area: without it a quarter-resolution mirror crawls under a moving camera.
pub fn temporal(scale: f32) -> bool {
    scale < 1.0
}

/// What a texel holds (an `rgba32uint`, four words of two halves each):
/// - x: the radiance's red and green, y: its blue and the KIND'S SIGNED DISTANCE, z: the sun's
///   visibility at a pane (its glint's shadow) and nothing, w: nothing.
/// - The signed distance is the reflecting surface's distance from the eye: positive the lake,
///   negative a pane, [`NONE`] neither (Godot's tracer coded lake against pane by the sign too).
///   The readers' upsample and the history match both test a texel by it.
///
/// No kind: the texel saw land, the sky or nothing that mirrors.
pub const NONE: f32 = 0.0;

/// The kinds, as the WGSL names them (`RT_REFLECT_LAKE`, `RT_REFLECT_PANE`): the sign of the
/// distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    None,
    Lake,
    Pane,
}

/// A texel's kind from its signed distance.
pub fn kind_of(signed: f32) -> Kind {
    if signed > 0.0 {
        Kind::Lake
    } else if signed < 0.0 {
        Kind::Pane
    } else {
        Kind::None
    }
}

/// The signed distance a texel stores for a kind at `d` metres.
pub fn signed(kind: Kind, d: f32) -> f32 {
    match kind {
        Kind::Lake => d.max(MIN_DISTANCE),
        Kind::Pane => -d.max(MIN_DISTANCE),
        Kind::None => NONE,
    }
}

/// A surface nearer than this still stores a non-zero distance (a pane the eye stands against):
/// zero is "no kind". Half floats hold 6e-5 at the least; a centimetre is far above that.
pub const MIN_DISTANCE: f32 = 0.01;

/// How much of a reader's fragment the traced texels must cover before the reader skips the
/// raster's own mirror (water.wgsl's screen-space march). Below it the march runs and the two
/// are blended by the cover: a shoreline texel that saw land, a pane's rim at a quarter.
pub const COVER_FULL: f32 = 0.99;

/// The lake's history counts the frames a texel has held and takes 1/held of the new sample (a
/// running mean over the in-texel walk), up to `HISTORY_STILL` frames on a still view beyond
/// `4 * HISTORY_NEAR` m; it falls back to `1 / keep_new` frames where the view moved more than
/// `HISTORY_JITTER..HISTORY_MOVED` full pixels and on the near lake. pt_reflect.wgsl's comment
/// has the measurement (2026-12-09: the reflection of still trees moved, frozen time). Since
/// 2026-12-10 the panes count the same way (without the lake's near cap), the history is read
/// where the MIRROR IMAGE was (not the surface: a walk along the shore made the far bank's
/// reflection lag and catch up), bilinearly, and "moved" is that image's motion.
pub const HISTORY_STILL: f32 = 32.0;
pub const HISTORY_NEAR: f32 = 3.0;
pub const HISTORY_JITTER: f32 = 0.75;
pub const HISTORY_MOVED: f32 = 2.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_scales() {
        assert_eq!(default_scale(Accel::Hardware), 0.5, "a half holds still better than the full scale");
        assert_eq!(default_scale(Accel::Emulated), 0.25);
        assert!(SCALES.iter().all(|r| temporal(r.1)), "every machine's default keeps a history");
        assert!(!temporal(1.0), "a mirror at full scale takes no history");
        assert!(temporal(0.25) && temporal(0.5));
    }

    /// The sign is the kind, both ways, and a surface at the eye is still a kind.
    #[test]
    fn the_sign_is_the_kind() {
        for k in [Kind::Lake, Kind::Pane] {
            for d in [0.0, 0.004, 1.0, 900.0] {
                assert_eq!(kind_of(signed(k, d)), k, "{k:?} at {d}");
            }
        }
        assert_eq!(kind_of(signed(Kind::None, 3.0)), Kind::None);
        assert_eq!(signed(Kind::Pane, 2.0), -2.0);
    }
}
