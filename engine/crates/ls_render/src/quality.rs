//! What the renderer is asked to draw at: plain numbers, no names and no settings file.
//!
//! `settings.rs` turns the player's options (ls_ui's table, pausemenu.gd's rows and values) into
//! one [`Graphics`]; the renderer takes it whole (`Renderer::set_graphics`) and hands each part to
//! what it reaches. Nothing below knows that "medium" exists.

/// How many pixels the world is drawn at, against the window's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderScale {
    /// The upscaler's preset: the 3D buffer's linear size as a fraction of the LOGICAL
    /// resolution (pausemenu.gd UPSCALE_PRESETS; 1: native, nothing reconstructs).
    pub preset: f32,
    /// The render resolution row: a target HEIGHT in pixels, which overrides the preset's
    /// fraction (pausemenu.gd `_resolution_scale`). None: "native".
    pub height: Option<u32>,
    /// `--scale3d=`: a raw fraction over both (pausemenu.gd `cli_render_scale`).
    pub raw: Option<f32>,
}

/// pausemenu.gd SCALE_FLOOR: Godot's own floor for `scaling_3d_scale`.
pub const SCALE_FLOOR: f32 = 0.25;

impl RenderScale {

    /// The fraction of the window's pixels (each way) the world is drawn at. `dpi` is the
    /// window's scale factor: a preset is a fraction of the LOGICAL resolution, so on a 2x
    /// panel "native" draws the pixel count a 1x panel of the same size draws
    /// (pausemenu.gd `resolved_scale`, `display_scale`).
    pub fn fraction(&self, output: (u32, u32), dpi: f32) -> f32 {
        if let Some(r) = self.raw {
            return r.clamp(SCALE_FLOOR, 2.0);
        }
        if let Some(h) = self.height {
            // A named resolution is that many rows, whatever the panel (2.0: Godot's ceiling,
            // a resolution taller than the window supersamples it).
            return (h as f32 / output.1.max(1) as f32).clamp(SCALE_FLOOR, 2.0);
        }
        let display = if dpi <= 1.0 { 1.0 } else { 1.0 / dpi };
        (self.preset * display).clamp(SCALE_FLOOR, 1.0)
    }

    /// The render size for a window of `output` pixels.
    pub fn size(&self, output: (u32, u32), dpi: f32) -> (u32, u32) {
        let f = self.fraction(output, dpi);
        if (f - 1.0).abs() < 1e-3 {
            return output;
        }
        (((output.0 as f32 * f).round() as u32).max(1), ((output.1 as f32 * f).round() as u32).max(1))
    }
}

/// The sun's shadow, one tier of pausemenu.gd `_apply_shadow_quality`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowTier {
    /// How many cascades (Godot's ORTHOGONAL, PARALLEL_2_SPLITS, PARALLEL_4_SPLITS).
    pub cascades: usize,
    /// Each cascade's side in texels.
    pub res: u32,
    /// Where the last cascade ends, metres from the eye.
    pub distance: f32,
    /// The point lights' shadows (lamp_shadow.rs): each face's side in texels; 0, none (every
    /// tier but the top, "ultra": the candles, the fires and the torch cast nothing there).
    pub lamps: u32,
    /// How many point lights the frame lights with (renderer.rs `POINT_SLOTS` at most; the pool,
    /// light_pool.rs, chooses them). Each one filled costs every lit pixel (RENDERING.CLAUDE.md
    /// "The frame's point lights").
    pub lights: usize,
}

/// The point lights with the sun's shadow off: the Deck's and the low rows' four.
pub const BASE_LIGHTS: usize = 4;

/// How much ground cover is drawn (pausemenu.gd FOLIAGE_PRESETS).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foliage {
    /// Multiplies every species' cutoff.
    pub range: f32,
    /// The fraction of the thinnable species kept, everywhere.
    pub density: f32,
    /// How much of the distance thinning curve is blended in (0: every plant inside the
    /// cutoff is kept).
    pub falloff: f32,
    /// The share of the meadow's extra grass drawn (`meadow`: island.gd MEADOW_EXTRA, two a
    /// clump), on top of the density.
    pub meadow: f32,
}

impl Foliage {
    pub const FULL: Foliage = Foliage { range: 1.0, density: 1.0, falloff: 1.0, meadow: 0.5 };
}

/// The lake's mirror. The Godot game re-rendered a second camera every 1, 2 or 3 frames; the
/// engine's mirror is traced through the frame already drawn (phase 17), so a level is how
/// finely that trace walks the reflected ray, and off is the analytic sky and the deck alone,
/// as Godot's `mirror_mix` 0 is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mirror {
    /// Steps along the ray (0: no trace) and bisections at the crossing.
    pub steps: u32,
    pub refine: u32,
}

/// Which fire the campfires and the torches draw (pausemenu.gd `effects`): the ember quads, or
/// the raymarched volumetric fire. The light is the same either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fire {
    Embers,
    Volumetric,
}

/// Every graphics option the renderer honours live, as numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Graphics {
    pub render: RenderScale,
    /// AMD's RCAS after the temporal resolve, in stops (0 sharpest); None: off.
    pub sharpen: Option<f32>,
    /// Where detail ends (gfx_settings.gd VIEW_PRESETS `scale`): the trees' near model, the
    /// boulders' far twin, the dead wood's reach.
    pub view_scale: f32,
    pub foliage: Foliage,
    pub mirror: Mirror,
    /// None: no sun shadow.
    pub shadows: Option<ShadowTier>,
    pub fire: Fire,
    /// The screen-space subsurface blur (sss.rs; the effects row's High, 2026-12-08): the
    /// SUBSURFACE kind's light spread under its surface. Off, the kind's per-pixel diffusion.
    pub sss: bool,
    /// The bounce light (SDFGI).
    pub gi: bool,
    /// The clouds' shadows on the land (cloud_shadow.rs; the engine's own, not Godot's).
    pub cloud_shadows: crate::cloud_shadow::Level,
    /// The Options' ray tracing row (phase 75; rt/). Honoured only where the machine traces.
    pub ray_tracing: RayTracing,
    /// The Options' traced shadows row (experimental, 2026-12-11): the split shadow under the
    /// hybrid row, the foliage from the cascades and the solids traced (ls_rt frame.rs `Split`).
    /// Honoured only where the machine offers it (rt/mod.rs `Tracer::split_offered`).
    pub traced_shadows: ls_rt::frame::Split,
    /// Frame generation (phase 105; framegen.rs): the row, on a machine it is offered on (main.rs
    /// `graphics_of`), over the raster and the hybrid frame alike.
    pub frame_gen: bool,
}

/// The ray tracing row's levels, in its order (ls_ui `RT_LEVELS`). Hybrid traces the sun's
/// shadow (phase 75) and, from phase 76, the reflections on the lake and the window glass. (Its
/// "full", the path tracer of phases 77-94, is on the branch `rt-advanced` since 2026-11-22.)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayTracing {
    Off,
    Hybrid,
}

impl RayTracing {
    pub const ALL: [RayTracing; 2] = [RayTracing::Off, RayTracing::Hybrid];

    pub fn name(self) -> &'static str {
        match self {
            RayTracing::Off => "off",
            RayTracing::Hybrid => "hybrid",
        }
    }

    pub fn from_name(s: &str) -> Option<RayTracing> {
        RayTracing::ALL.into_iter().find(|r| r.name() == s)
    }
}

/// The traced shadows row's levels, in its order (ls_ui `TRACED_SHADOW_LEVELS`), and the split
/// each one runs (2026-12-11, the user: "make it available through the settings and mark it as
/// experimental (hide on mac and deck)"). Both skip the ray under the foliage's full shade (`skip`:
/// 2 ms saved in the village, nothing changed on screen past 0.7 % of the pixels);
/// soft adds the blocker-distance penumbra (+0.3-0.4 ms at 4K). RENDERING.CLAUDE.md "The split".
pub const TRACED_SHADOWS: [(&str, ls_rt::frame::Split); 3] = [
    ("off", ls_rt::frame::Split { on: false, filtered: false, skip: false }),
    ("sharp", ls_rt::frame::Split { on: true, filtered: false, skip: true }),
    ("soft", ls_rt::frame::Split { on: true, filtered: true, skip: true }),
];

/// A traced shadows level by its name; an unknown one is off.
pub fn traced_shadows(name: &str) -> ls_rt::frame::Split {
    TRACED_SHADOWS.iter().find(|r| r.0 == name).map(|r| r.1).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A preset is a fraction of the logical size; a named resolution is that many rows.
    #[test]
    fn the_render_size_is_godots() {
        let p = |preset| RenderScale { preset, height: None, raw: None };
        assert_eq!(p(1.0).size((2560, 1440), 1.0), (2560, 1440));
        assert_eq!(p(0.5).size((2560, 1440), 1.0), (1280, 720));
        assert_eq!(p(1.0).size((2560, 1440), 2.0), (1280, 720), "a 2x panel's native is its logical size");
        assert_eq!(p(0.667).size((1920, 1080), 1.0), (1281, 720));
        let h = RenderScale { preset: 0.5, height: Some(1080), raw: None };
        assert_eq!(h.size((2560, 1440), 1.0), (1920, 1080), "the resolution row wins over the preset");
        assert_eq!(h.size((1280, 720), 1.0), (1920, 1080), "and may supersample");
        assert_eq!(RenderScale { raw: Some(0.1), ..h }.size((1000, 1000), 1.0), (250, 250), "Godot's floor");
    }
}
