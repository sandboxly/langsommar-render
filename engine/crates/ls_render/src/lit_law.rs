//! THE LIT LAW's levers (common.wgsl `ls_compose`; the lighting regrade, 2026-12-10).
//!
//! Every lit surface is `albedo x (direct + ambient)`: the albedo once. The Godot game, and this
//! engine until the regrade, took it TWICE on the direct light (`albedo x (albedo x direct +
//! ambient)`, Godot's `light()` writing ALBEDO into DIFFUSE_LIGHT), which about doubled every
//! surface's saturation (NATURE.CLAUDE.md, "FOLIAGE IS TWICE AS SATURATED"). The user (2026-12-10,
//! "Fix it everywhere"): realism over the retired Godot game's parity.
//!
//! One row of the globals (`Globals::lit`), so the old law is one flag away in the same binary
//! (`--albedo2`, the A/B until the user signs the regrade off) and the compensation's levers can
//! be tried live through the probe server (`--litgain=`, `--litexp=`).

/// THE DIRECT LIGHT'S GAIN under the one-albedo law: 1, the light as the sun gives it (the physical
/// sun, physsun.rs, with the eye's adaptation, exposure.rs: the user's pick, 2026-12-10).
pub const DIRECT_GAIN: f32 = 1.0;

/// The gain that held the old law's brightness with daylight.rs's own sun and no adaptation (stage
/// 1's default, `--oldsun`): what stood where the second albedo stood, ~the scene's mean albedo.
pub const OLD_SUN_GAIN: f32 = 0.25;

/// THE EXPOSURE'S COMPENSATION under the one-albedo law: a factor on daylight.rs's exposure (the
/// grade's), so the standard poses keep their mean brightness. 1 under `--albedo2`.
pub const EXPOSURE: f32 = 1.0;

use glam::Vec3;

const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// `light` at its own luminance in the chromaticity of `colour`.
/// The gain that makes the clear noon sun and sky on the horizontal white (`LitLaw::adapted`):
/// daylight.rs's clear sky at 13:30 (the sun at its 47 degrees), the physical key on it.
fn noon_white_gain() -> Vec3 {
    static GAIN: std::sync::OnceLock<Vec3> = std::sync::OnceLock::new();
    *GAIN.get_or_init(|| {
        let l = crate::daylight::Daylight::at(13.5);
        let w = crate::physsun::key_light(l.key_dir.y, l.ambient, l.key_light, l.key_light) * l.key_dir.y + l.ambient;
        Vec3::splat(w.dot(LUMA)) / w
    })
}

fn once(light: Vec3, colour: Vec3) -> Vec3 {
    colour * (light.dot(LUMA) / colour.dot(LUMA).max(1e-6))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LitLaw {
    /// `--albedo2`: the old composition, the albedo twice on the direct light.
    pub albedo2: bool,
    /// The direct light's gain (`--litgain=`, `DIRECT_GAIN`).
    pub direct_gain: f32,
    /// The exposure's factor (`--litexp=`, `EXPOSURE`).
    pub exposure: f32,
    /// The key light by day is physsun.rs's clear-sky sun (the default; `--oldsun` turns it off):
    /// its colour by elevation, its strength by the IES sun:sky ratio, dimmed by the weather.
    pub physsun: bool,
    /// `--nowhite`: no chromatic adaptation (`adapted`), the physical sun's own colour.
    pub nowhite: bool,
    /// `--hexonce` (a lever only): the sun's and the fill's authored hexes linearised ONCE, as
    /// colours are meant (daylight.rs `godot_color_property` linearises them a second time, the
    /// Godot game's property quirk): each light keeps its luminance and takes that chromaticity.
    pub hexonce: bool,
}

impl Default for LitLaw {
    fn default() -> LitLaw {
        LitLaw { albedo2: false, direct_gain: DIRECT_GAIN, exposure: EXPOSURE, physsun: true, nowhite: false, hexonce: false }
    }
}

impl LitLaw {
    /// The globals' row (common.wgsl `g.lit`): x 1 = the albedo twice, y the direct light's gain.
    pub fn row(&self) -> [f32; 4] {
        if self.albedo2 { [1.0, 1.0, 0.0, 0.0] } else { [0.0, self.direct_gain, 0.0, 0.0] }
    }

    /// The globals' key light: daylight.rs's (under `--albedo2` or `--oldsun`, and by night); by day
    /// under `--hexonce` its luminance in the authored colour; by day the physical sun (physsun.rs),
    /// against `clear` (daylight.rs's clear sky of the hour) and dimmed by the weather.
    pub fn key_light(&self, light: &crate::daylight::Daylight, clear: Option<&crate::daylight::Daylight>, key_y: f32) -> Vec3 {
        let day = light.moon.key < 0.5;
        if let (true, false, true, Some(c)) = (self.physsun, self.albedo2, day, clear) {
            return crate::physsun::key_light(key_y, c.ambient, c.key_light, light.key_light) * self.adapted(light);
        }
        if self.hexonce && day { once(light.key_light, light.sun_color) } else { light.key_light }
    }

    /// THE EYE'S WHITE (chromatic adaptation, von Kries; phase 3b, 2026-12-10, the user: "It is
    /// VERY yellow now"): the eye takes the clear noon sun and sky on the horizontal as white. That
    /// illuminant is (1, 0.90, 0.74) in linear sRGB (~4600 K: the physical sun's ~4900 K and the
    /// fill), and a white sheet in the meadow read cream, the grass lemon. A per-channel gain of the
    /// white's luma over the white, on the sun and the fill only (the authored sky and haze keep their
    /// colour; the lamps stay warm, as an eye adapted to day sees them), weighed in by the sun's
    /// height (the night's moonlight is authored). FIXED, not metered: the low sun's warmth against
    /// the noon white is the dusk's, kept.
    pub fn adapted(&self, light: &crate::daylight::Daylight) -> Vec3 {
        if !self.wants_clear() || self.nowhite {
            return Vec3::ONE;
        }
        let t = ((light.sun_dir.y + 0.07) / 0.14).clamp(0.0, 1.0);
        Vec3::ONE.lerp(noon_white_gain(), t * t * (3.0 - 2.0 * t))
    }

    /// The physical sun wants daylight.rs's clear sky of the hour.
    pub fn wants_clear(&self) -> bool {
        self.physsun && !self.albedo2
    }

    /// The globals' flat fill: daylight.rs's, or under `--hexonce` its luminance in the authored colour.
    pub fn ambient(&self, light: &crate::daylight::Daylight) -> Vec3 {
        if self.hexonce { once(light.ambient, light.ambient_color) } else { light.ambient * self.adapted(light) }
    }

    /// The factor on the frame's exposure: none under the old law, which was tuned without one.
    pub fn exposure(&self) -> f32 {
        if self.albedo2 { 1.0 } else { self.exposure }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_old_law_is_the_identity_of_the_levers() {
        let old = LitLaw { albedo2: true, direct_gain: 0.3, exposure: 0.5, physsun: false, nowhite: false, hexonce: false };
        assert_eq!(old.row(), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(old.exposure(), 1.0);
        let new = LitLaw::default();
        assert!(new.physsun && new.wants_clear() && DIRECT_GAIN == 1.0);
        assert_eq!(new.row(), [0.0, DIRECT_GAIN, 0.0, 0.0]);
        assert_eq!(new.exposure(), EXPOSURE);
    }
}

#[cfg(test)]
mod white {
    /// A white sheet in clear sun reads white at noon and warm in the morning (the eye's white,
    /// `LitLaw::adapted`); before it, (1, 0.90, 0.72) at every hour: the user's "VERY yellow".
    #[test]
    fn the_noon_sun_and_sky_are_white_and_the_morning_warmer() {
        let law = super::LitLaw::default();
        let white = |h: f32| {
            let l = crate::daylight::Daylight::at(h);
            let w = law.key_light(&l, Some(&l), l.key_dir.y) * l.key_dir.y + law.ambient(&l);
            w / w.max_element()
        };
        let noon = white(13.0);
        assert!(noon.min_element() > 0.99, "noon {noon:?}");
        let morning = white(7.5);
        assert!(morning.z < noon.z - 0.03 && morning.x == 1.0, "morning {morning:?}");
    }
}
