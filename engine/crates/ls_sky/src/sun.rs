//! main.gd's sun curve, in doubles: `elev01` is what the creature systems key off.
//! Moved here from ls_creatures `fliers::sun` (2026-12-08) so the renderer (ls_render) can read
//! it without the creatures' world crates; ls_creatures re-exports it.

// THE ONE SUN CURVE: daylight.rs reads these (the light, the sky, the sound), so the creatures
// and the light can never disagree on when it is night.
// THE NIGHT IS SEVEN HOURS, 22:00 to 5:00 (the user, 2026-12-02: "extend the night by one hour
// on each end"; it was 23:00 to 4:00, main.gd's). Solar noon (13.5) and the deepest of the
// night (1.5) stay where they were.
pub const SUNRISE_H: f64 = 5.0;
pub const SUNSET_H: f64 = 22.0;
pub const MAX_ELEVATION: f64 = 47.0;
const DAY_H: f64 = SUNSET_H - SUNRISE_H;
const NIGHT_H: f64 = 24.0 - DAY_H;
/// The deepest the sun goes at 1:30: a SOUTHERN Swedish LATE SUMMER night (the user,
/// 2026-12-02: "We're talking South Swedish late summer here", then "Yes build it"), 56 N
/// in late August, where the sun gets to -15..-24 degrees at midnight: astronomical night,
/// the Milky Way out. main.gd's was -12.4 (nautical twilight all night).
pub const MIN_ELEVATION: f64 = -18.0;
/// What `elev01` maps the elevation through: main.gd's floor (-47 x 5/19), KEPT when the sun
/// went deeper, and `elev01` held at 0 below it. Every day colour ramp (the golden hour, the
/// warmth, the dusk lift) and the creatures key off `elev01`; through the new floor they
/// would all have shifted in full daylight.
pub const ELEV01_FLOOR: f64 = -MAX_ELEVATION * 5.0 / 19.0;

/// GDScript `fposmod` for floats.
fn fposmod(x: f64, y: f64) -> f64 {
    let v = x % y;
    if (v < 0.0 && y > 0.0) || (v > 0.0 && y < 0.0) { v + y } else { v }
}

/// main.gd `sun_elev_deg`.
pub fn elev_deg(h: f64) -> f64 {
    let x = fposmod(h, 24.0);
    if (SUNRISE_H..SUNSET_H).contains(&x) {
        return MAX_ELEVATION * (std::f64::consts::PI * (x - SUNRISE_H) / DAY_H).sin();
    }
    let since_set = fposmod(x - SUNSET_H, 24.0);
    MIN_ELEVATION * (std::f64::consts::PI * since_set / NIGHT_H).sin()
}

/// main.gd `elev01`: 0 from the sun at ELEV01_FLOOR down, 1 at solar noon.
pub fn elev01(h: f64) -> f64 {
    ((elev_deg(h) - ELEV01_FLOOR) / (MAX_ELEVATION - ELEV01_FLOOR)).max(0.0)
}
