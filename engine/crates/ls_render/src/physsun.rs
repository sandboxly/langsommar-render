//! THE PHYSICAL SUN (the lighting regrade, 2026-12-10; the user picked it over the authored sun and
//! made it the default, with the eye's adaptation, exposure.rs). `--oldsun` is daylight.rs's own
//! sun again (and the old gain 0.25), for the A/B.
//!
//! - ITS COLOUR: the extraterrestrial sun (a 5778 K blackbody, its spectrum's shape to first order)
//!   through the air along the Kasten & Young (1989) air mass: Rayleigh (Bodhaine et al. 1999's fit)
//!   and an Angstrom aerosol, beta 0.05 and alpha 1.3 (a clear day); ozone left out. Integrated
//!   against Wyman, Sloan & Shirley's (2013, JCGT 2(2)) fit of the CIE 1931 observer, to linear
//!   sRGB. 4260 K at 21 degrees, 4750 at 37.5, 4890 at 47 (McCamy's CCT).
//! - ITS STRENGTH against the sky: the IES clear-sky daylight availability (IES RP-21, the IES
//!   Lighting Handbook): direct normal E_dn = 127.5 klx exp(-0.21 m), sky on the horizontal
//!   E_kh = 0.8 + 15.5 sin(h)^0.5 klx. The sun on the horizontal over the frame's flat fill is
//!   held at E_dn sin(h) / E_kh: 2.5 at 21 degrees, 4.3 at 37.5, 5.0 at 47.
//!
//! daylight.rs's own sun is 3570-4000 K: its authored hexes go through sRGB-to-linear TWICE
//! (`godot_color_property`, the Godot game's property quirk, kept on purpose; once, they would be
//! 4680-4960 K), and its sun on the horizontal is ~2.2x the flat fill at 10:00.

use glam::Vec3;

const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

fn lobe(l: f32, mu: f32, s1: f32, s2: f32) -> f32 {
    let s = if l < mu { s1 } else { s2 };
    (-0.5 * ((l - mu) / s).powi(2)).exp()
}

/// The CIE 1931 observer at `l` nm (Wyman, Sloan & Shirley 2013, the multi-lobe fit).
fn cmf(l: f32) -> Vec3 {
    Vec3::new(
        1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) - 0.065 * lobe(l, 501.1, 20.4, 26.2),
        0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1),
        1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8),
    )
}

/// Kasten & Young (1989): the relative air mass at `h` degrees of elevation.
pub fn air_mass(h: f32) -> f32 {
    1.0 / (h.to_radians().sin() + 0.50572 * (h + 6.07995).powf(-1.6364))
}

/// The direct sun's colour at `h` degrees, linear sRGB at a luminance of 1.
pub fn sun_colour(h: f32) -> Vec3 {
    let m = air_mass(h.max(0.5));
    let mut xyz = Vec3::ZERO;
    let mut l = 380.0f32;
    while l <= 780.0 {
        let um = l / 1000.0;
        let e0 = 1.0 / (um.powi(5) * ((14388.0 / (um * 5778.0)).exp() - 1.0));
        let tau_r = 0.008569 * um.powi(-4) * (1.0 + 0.0113 * um.powi(-2) + 0.00013 * um.powi(-4));
        let tau_a = 0.05 * um.powf(-1.3);
        xyz += cmf(l) * e0 * (-(tau_r + tau_a) * m).exp();
        l += 5.0;
    }
    let rgb = Vec3::new(
        3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
        0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z,
    )
    .max(Vec3::ZERO);
    rgb / rgb.dot(LUMA).max(1e-6)
}

/// The IES clear sky: the sun on the horizontal over the sky on the horizontal, at `h` degrees.
pub fn sun_over_sky(h: f32) -> f32 {
    if h <= 0.0 {
        return 0.0;
    }
    let s = h.to_radians().sin();
    127.5 * (-0.21 * air_mass(h)).exp() * s / (0.8 + 15.5 * s.sqrt())
}

/// The key light with the physical sun: its colour by elevation, as strong on the horizontal as the
/// IES ratio says against the CLEAR sky's flat fill (`clear_ambient`, daylight.rs `Daylight::at`),
/// then dimmed by the weather as daylight.rs dims its own sun (`authored` over `clear_key`: the
/// deck over the sun, the rain, the storm; WEATHER.CLAUDE.md). `sun_dir_y` the sun's height;
/// `authored` daylight.rs's key light, kept below 0.5 degrees and blended in to 3 (the twilight's
/// and the moon's: nothing physical is claimed there).
pub fn key_light(sun_dir_y: f32, clear_ambient: Vec3, clear_key: Vec3, authored: Vec3) -> Vec3 {
    let h = sun_dir_y.clamp(-1.0, 1.0).asin().to_degrees();
    let w = ((h - 0.5) / 2.5).clamp(0.0, 1.0);
    if w <= 0.0 {
        return authored;
    }
    let weather = (authored.dot(LUMA) / clear_key.dot(LUMA).max(1e-6)).clamp(0.0, 1.0);
    let lum = sun_over_sky(h) * clear_ambient.dot(LUMA) / sun_dir_y.max(1e-3) * weather;
    authored.lerp(sun_colour(h) * lum, w * w * (3.0 - 2.0 * w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sun_reddens_toward_the_horizon_and_the_ratio_grows_with_height() {
        let (low, high) = (sun_colour(10.0), sun_colour(47.0));
        assert!(low.z / low.x < high.z / high.x, "{low} {high}");
        assert!((high.dot(LUMA) - 1.0).abs() < 1e-4);
        let r = |h| sun_over_sky(h);
        assert!(r(21.0) > 2.3 && r(21.0) < 2.7, "{}", r(21.0));
        assert!(r(47.0) > 4.8 && r(47.0) < 5.2, "{}", r(47.0));
        assert!(r(10.0) < r(21.0) && r(21.0) < r(47.0));
    }
}
