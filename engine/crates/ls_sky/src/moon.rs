//! THE MOON'S ASTRONOMY (2026-12-03), engine-free: where the moon stands, how much of it is lit,
//! how far it is, and when the earth's shadow falls on it, as a PURE FUNCTION OF GAME TIME.
//! Nothing is saved and nothing is rolled: the same day is the same moon in every world and
//! every replay ("rolls are hashes, never streams"). The renderer (langsommar `moon.rs`,
//! `daylight.rs`) draws it and lights the night with it; later gameplay (the fairy doors and the
//! troll-stone runes that show by full moonlight) asks [`is_full`].
//!
//! THE CYCLE (the user, 2026-12-03, all final): the SYNODIC month is 12 game days (a game day is
//! 24 real minutes). The ANOMALISTIC month (perigee to perigee: the size) and the DRACONIC month
//! (node to node: the eclipses) are compressed by the same factor as the synodic one
//! (29.530589 -> 12), so the three beat against each other as the real ones do: a supermoon
//! season comes round every ~14 lunations (the real "full moon cycle", 411 days, here 167 game
//! days), and an eclipse season twice in every ~11.7 (the real 173-day half eclipse year), with
//! no random roll anywhere. Which full moons are blood moons is settled by the clock.
//!
//! THE SKY IS THE REAL ONE (langsommar daylight.rs `star_rot`): latitude 56 N, the Sun held at
//! right ascension 10h15m (late August: the summer never ends, so the Sun never moves along the
//! ecliptic), the local sidereal time following the game's own noon. The moon's ecliptic
//! longitude is the Sun's plus the elongation; its latitude comes from the 5.145 degree
//! inclination and the argument of latitude; it is rotated into the world through the same frame
//! as the stars, so a late-summer full moon stands low in the south at midnight (about 23 degrees
//! up), opposite the Sun, and the waxing moon hangs low in the west at dusk. Compass north is
//! -z, east +x, up +y.
//!
//! THE DISTANCE follows the real curve continuously: the drawn size is `1 / distance`, the
//! light `1 / distance^2`. The eccentricity is the one that gives the real extremes (356,400 km
//! to 406,700 km, evection included), so a full moon at perigee is 14 % wider and 30 % brighter
//! than one at apogee: the SUPERMOON with no special case.
//!
//! THE ECLIPSE is geometry against a disc ECLIPSE_DIAMETER_DEG wide: the earth's umbra and
//! penumbra are circles about the antisolar point, UMBRA_RADII and PENUMBRA_RADII lunar radii wide
//! (both shrink with the moon's distance as the disc does). The drawn disc is larger
//! (DIAMETER_DEG) and the renderer draws the shadow on it magnified by `drawn_scale`, so the
//! eclipses' rate and days do not move with the drawn size: enlarged 1.6x -> 2.2x without that,
//! the same UMBRA_RADII made far more full moons total (the test below failed). A full moon at a node passes through them: the
//! penumbra's soft edge crossing the disc first, then the dark red umbra. UMBRA_RADII is tuned so
//! about one full moon in ten is TOTAL (the BLOOD MOON; measured by
//! `about_one_full_moon_in_ten_is_a_blood_moon`); the real 2.7 would give one in seventeen.

use glam::DVec3;

/// The synodic month, new moon to new moon, in game days.
pub const SYNODIC_DAYS: f64 = 12.0;
/// The real months (days), and the compression that maps the real synodic onto ours.
const REAL_SYNODIC: f64 = 29.530589;
const REAL_ANOMALISTIC: f64 = 27.554550;
const REAL_DRACONIC: f64 = 27.212221;
const COMPRESS: f64 = SYNODIC_DAYS / REAL_SYNODIC;
/// Perigee to perigee (the size), game days: 11.197.
pub const ANOMALISTIC_DAYS: f64 = REAL_ANOMALISTIC * COMPRESS;
/// Node to node (the eclipses), game days: 11.058.
pub const DRACONIC_DAYS: f64 = REAL_DRACONIC * COMPRESS;

/// The instant of the first full moon: day 6 at 01:30, the deepest of the night. The synodic
/// month is a whole number of days, so EVERY full moon is exact at 01:30 (on days 6, 18, 30 ...):
/// the full moon always culminates in the dead of night, and its eclipse (centred on the full
/// instant) always happens in the dark. Day 0 is a new moon: a new world's first nights are dark,
/// and the moon waxes through its first week (the young crescents set in the twilight: the
/// late-summer evening ecliptic is shallow).
pub const FIRST_FULL: f64 = 6.0 + 1.5 / 24.0;
/// The argument of latitude (degrees from the ascending node) at day 0. Chosen so the first
/// blood moon is not the first full moon: the first total eclipse comes on day 54 (the fifth
/// full moon), then day 126 (at perigee: a super blood moon) and day 198; the first partial on
/// day 258 (`the_calendar_of_the_first_full_moons` prints the list).
const F0_DEG: f64 = 40.0;
/// The mean anomaly (degrees from perigee) at day 0: the first full moons are small (apogee at
/// day ~40), the first supermoon season comes round at days ~114-150.
const M0_DEG: f64 = 250.0;

/// The orbit's inclination to the ecliptic, degrees.
pub const INCLINATION_DEG: f64 = 5.145;
/// The obliquity of the ecliptic (J2000), degrees.
pub const OBLIQUITY_DEG: f64 = 23.4393;
/// The orbit's effective eccentricity: (1 + e) / (1 - e) = 406,700 / 356,400 = 1.141, the real
/// apogee over the real perigee (the mean orbit's 0.0549 gives only 1.116; evection makes up the
/// rest at the full and new moons, which is when anyone looks).
pub const ECCENTRICITY: f64 = 0.0659;

/// The sky's latitude (daylight.rs reads it): the pole stands this high over the north.
/// SOUTHERN Sweden (the user, 2026-12-02: "We're talking South Swedish late summer here").
pub const LATITUDE_DEG: f64 = 56.0;
/// The Sun's right ascension, hours (daylight.rs reads it): late August, the 25th.
pub const SUN_RA_H: f64 = 10.25;
/// Solar noon, the game hour the Sun crosses the meridian (`crate::sun`'s middle).
const NOON_H: f64 = (crate::sun::SUNRISE_H + crate::sun::SUNSET_H) * 0.5;

/// The moon's angular DIAMETER at mean distance, degrees: 4.7x the real 0.518, so it is a presence
/// in the game's 70 degree view (about 44 px across at 1440p, 33 at 1080p). Tried the same day
/// (the user, 2026-12-03): 1.6x (0.83, 15 px at 1440p) read as a bright dot; 2.2x (1.14, 20 px)
/// "still way too small"; 5.5x (2.85, 52 px) "a tad too big", so 15 % less.
pub const DIAMETER_DEG: f64 = 2.42;
/// The disc the eclipses are reckoned against, degrees: the size UMBRA_RADII was tuned at (one
/// full moon in ten total, the first on day 54). Independent of the drawn size; do not change it
/// without retuning UMBRA_RADII.
pub const ECLIPSE_DIAMETER_DEG: f64 = 0.83;
/// The earth's shadow, in lunar radii (both scale with the moon's distance as the disc does).
/// The real umbra is ~2.7 radii, the penumbra ~4.8; the umbra is tuned (see the module).
pub const UMBRA_RADII: f64 = 2.94;
pub const PENUMBRA_RADII: f64 = 4.9;
/// What the umbra leaves of the moon's light: the sunsets of the whole earth, refracted. The
/// colour is the renderer's.
pub const UMBRA_LIGHT: f64 = 0.012;
/// How near the full instant a moon counts as FULL for [`is_full`]: half a synodic day each way,
/// the whole of the night it is full in (22:00 to 05:00 is within a quarter day of 01:30).
pub const FULL_WINDOW_DAYS: f64 = 0.5;

/// The elongation, degrees east of the Sun along the ecliptic, 0..360: 0 new, 90 first quarter,
/// 180 full, 270 last quarter.
pub fn elongation_deg(days: f64) -> f64 {
    (180.0 + 360.0 * (days - FIRST_FULL) / SYNODIC_DAYS).rem_euclid(360.0)
}

/// Days since the nearest full moon (negative: before it).
pub fn from_full(days: f64) -> f64 {
    let d = (days - FIRST_FULL).rem_euclid(SYNODIC_DAYS);
    if d > SYNODIC_DAYS * 0.5 { d - SYNODIC_DAYS } else { d }
}

/// The night of a full moon (within [`FULL_WINDOW_DAYS`] of the instant): fairy doors and runes.
pub fn is_full(days: f64) -> bool {
    from_full(days).abs() < FULL_WINDOW_DAYS
}

/// The argument of latitude, degrees from the ascending node.
fn arg_latitude_deg(days: f64) -> f64 {
    F0_DEG + 360.0 * days / DRACONIC_DAYS
}

/// The moon's distance over its mean (1 at mean; 0.938..1.066).
pub fn distance(days: f64) -> f64 {
    let m = (M0_DEG + 360.0 * days / ANOMALISTIC_DAYS).to_radians();
    1.0 - ECCENTRICITY * m.cos()
}

/// The ecliptic -> J2000 equatorial rotation of a unit vector (x toward the equinox).
fn ecliptic_to_eq(lon: f64, lat: f64) -> DVec3 {
    let e = OBLIQUITY_DEG.to_radians();
    let (sl, cl) = lon.sin_cos();
    let (sb, cb) = lat.sin_cos();
    DVec3::new(cb * cl, cb * sl * e.cos() - sb * e.sin(), cb * sl * e.sin() + sb * e.cos())
}

/// The Sun's ecliptic longitude, radians: the one on the ecliptic at right ascension SUN_RA_H.
fn sun_longitude() -> f64 {
    let a = (SUN_RA_H * 15.0).to_radians();
    a.sin().atan2(a.cos() * OBLIQUITY_DEG.to_radians().cos())
}

/// The J2000 equatorial -> world rotation at `hour`, its three columns: the transpose of
/// daylight.rs `star_rot` (langsommar moon.rs `the_moon_is_in_the_stars_frame` holds them together).
pub fn star_rot(hour: f64) -> [DVec3; 3] {
    let phi = LATITUDE_DEG.to_radians();
    let (north, up, east) = (-DVec3::Z, DVec3::Y, DVec3::X);
    let meridian = -phi.sin() * north + phi.cos() * up;
    let pole = phi.cos() * north + phi.sin() * up;
    let lst = (hour - NOON_H + SUN_RA_H) / 24.0 * std::f64::consts::TAU;
    let (s, c) = lst.sin_cos();
    // columns of equatorial -> world; their transpose is world -> equatorial
    let cols = [c * meridian - s * east, s * meridian + c * east, pole];
    [cols[0], cols[1], cols[2]]
}

/// A J2000 equatorial unit vector into the world at `hour`.
fn eq_to_world(hour: f64, eq: DVec3) -> DVec3 {
    let c = star_rot(hour);
    c[0] * eq.x + c[1] * eq.y + c[2] * eq.z
}

/// The moon of one instant: everything the sky, the light and the game ask of it.
#[derive(Clone, Copy, Debug)]
pub struct Moon {
    /// Toward the moon, world (unit).
    pub dir: DVec3,
    /// Toward the Sun on the celestial sphere, world (unit): the light on the moon's face, and
    /// the antisolar point the earth's shadow is centred on. (The game's sun path is a stylised
    /// curve within a few degrees of this one.)
    pub sun: DVec3,
    /// The ecliptic's north pole, world (unit): the moon's spin axis, so its face turns with the
    /// sky through the night as the real one does.
    pub pole: DVec3,
    /// The elongation, degrees (0 new, 180 full).
    pub elongation_deg: f64,
    /// The phase angle, degrees: Sun-moon-earth, 0 at full, 180 at new.
    pub phase_angle_deg: f64,
    /// The illuminated fraction of the disc, 0..1.
    pub illuminated: f64,
    /// Distance over the mean (the drawn size is its inverse).
    pub distance: f64,
    /// The drawn disc's angular radius, radians.
    pub radius: f64,
    /// The eclipse's disc's angular radius, radians (ECLIPSE_DIAMETER_DEG): the umbra, penumbra
    /// and shadow_sep are in its geometry; the drawn disc is `drawn_scale` times it.
    pub eclipse_radius: f64,
    /// The earth's umbra and penumbra at the moon, angular radii, radians.
    pub umbra: f64,
    pub penumbra: f64,
    /// How far the moon's centre is from the shadow's, radians.
    pub shadow_sep: f64,
    /// The share of the moon's light the earth's shadow leaves (1: no eclipse).
    pub eclipse_light: f64,
    /// The share of the disc inside the umbra (1: totality).
    pub umbra_cover: f64,
}

impl Moon {
    /// How much larger the drawn disc is than the eclipse's: the renderer magnifies the earth's
    /// shadow by it about the disc's centre, so the drawn eclipse is the reckoned one.
    pub fn drawn_scale() -> f64 {
        DIAMETER_DEG / ECLIPSE_DIAMETER_DEG
    }

    /// The moon at `days` (the game's continuous day count: the hour is its fraction).
    pub fn at(days: f64) -> Moon {
        let hour = days.rem_euclid(1.0) * 24.0;
        let el = elongation_deg(days);
        let f = arg_latitude_deg(days).to_radians();
        let beta = (INCLINATION_DEG.to_radians().sin() * f.sin()).asin();
        let lsun = sun_longitude();
        let dir = eq_to_world(hour, ecliptic_to_eq(lsun + el.to_radians(), beta)).normalize();
        let sun = eq_to_world(hour, ecliptic_to_eq(lsun, 0.0)).normalize();
        let pole = eq_to_world(hour, ecliptic_to_eq(0.0, std::f64::consts::FRAC_PI_2)).normalize();
        let cos_e = dir.dot(sun).clamp(-1.0, 1.0);
        let phase_angle = 180.0 - cos_e.acos().to_degrees();
        let dist = distance(days);
        let radius = (DIAMETER_DEG * 0.5).to_radians() / dist;
        let eclipse_radius = (ECLIPSE_DIAMETER_DEG * 0.5).to_radians() / dist;
        let shadow_sep = dir.dot(-sun).clamp(-1.0, 1.0).acos();
        let (umbra, penumbra) = (eclipse_radius * UMBRA_RADII, eclipse_radius * PENUMBRA_RADII);
        let (eclipse_light, umbra_cover) = shadow_on_disc(shadow_sep, eclipse_radius, umbra, penumbra);
        Moon {
            dir,
            sun,
            pole,
            elongation_deg: el,
            phase_angle_deg: phase_angle,
            illuminated: (1.0 - cos_e) * 0.5,
            distance: dist,
            radius,
            eclipse_radius,
            umbra,
            penumbra,
            shadow_sep,
            eclipse_light,
            umbra_cover,
        }
    }

    /// The moon's light at the earth over a mean-distance full moon's: the phase law (Allen's,
    /// the real one: a quarter moon is a tenth of the full, not half, the opposition surge and
    /// the rough surface), the distance's inverse square (the SUPERMOON's 30 %) and the eclipse.
    /// Not the air: the renderer's extinction and the horizon are its own.
    pub fn brightness(&self) -> f64 {
        let i = self.phase_angle_deg.abs();
        let mag = 0.026 * i + 4.0e-9 * i.powi(4);
        10f64.powf(-0.4 * mag) / (self.distance * self.distance) * self.eclipse_light
    }

    /// Altitude over the horizon, degrees.
    pub fn altitude_deg(&self) -> f64 {
        self.dir.y.clamp(-1.0, 1.0).asin().to_degrees()
    }
}

/// The illumination at a point `s` radians from the shadow's centre: 1 outside the penumbra, a
/// ramp across it (the share of the Sun's disc the earth leaves, near enough linear), UMBRA_LIGHT
/// inside the umbra. The renderer's shader draws the same function per pixel.
pub fn shadow_light(s: f64, umbra: f64, penumbra: f64) -> f64 {
    if s <= umbra {
        UMBRA_LIGHT
    } else {
        UMBRA_LIGHT + (1.0 - UMBRA_LIGHT) * ((s - umbra) / (penumbra - umbra)).min(1.0)
    }
}

/// The shadow over the whole disc: (the mean light, the share in the umbra), from a fixed
/// pattern of 7 rings over the disc (127 points), area-weighted.
fn shadow_on_disc(sep: f64, radius: f64, umbra: f64, penumbra: f64) -> (f64, f64) {
    if sep - radius >= penumbra {
        return (1.0, 0.0);
    }
    const RINGS: usize = 7;
    let (mut light, mut under, mut n) = (0.0, 0.0, 0.0);
    for ring in 0..=RINGS {
        let rr = ring as f64 / RINGS as f64 * radius;
        let count = if ring == 0 { 1 } else { 6 * ring };
        // each sample stands for an annulus slice: weight by its ring's area share
        let w = if ring == 0 { 1.0 } else { rr };
        for k in 0..count {
            let a = k as f64 / count as f64 * std::f64::consts::TAU;
            let (x, y) = (sep + rr * a.cos(), rr * a.sin());
            let s = (x * x + y * y).sqrt();
            light += shadow_light(s, umbra, penumbra) * w;
            under += (s <= umbra) as u8 as f64 * w;
            n += w;
        }
    }
    (light / n, under / n)
}

/// How a full moon goes: the deepest the earth's shadow reaches into it around its instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FullMoon {
    Clear,
    /// The penumbra only: a dimming, hard to see.
    Penumbral,
    /// The umbra bites a part of the disc.
    Partial,
    /// The whole disc in the umbra: the BLOOD MOON.
    Total,
}

/// The eclipse of the `n`th full moon (0 is day 6's), and the moon at its deepest.
pub fn full_moon(n: i64) -> (FullMoon, Moon) {
    let t0 = FIRST_FULL + n as f64 * SYNODIC_DAYS;
    // the deepest point is within a few game hours of the full instant
    let mut best = Moon::at(t0);
    let mut k = -120;
    while k <= 120 {
        let m = Moon::at(t0 + k as f64 * 0.002);
        if m.shadow_sep - m.eclipse_radius < best.shadow_sep - best.eclipse_radius {
            best = m;
        }
        k += 1;
    }
    let r = best.eclipse_radius;
    let kind = if best.shadow_sep + r <= best.umbra {
        FullMoon::Total
    } else if best.shadow_sep - r < best.umbra {
        FullMoon::Partial
    } else if best.shadow_sep - r < best.penumbra {
        FullMoon::Penumbral
    } else {
        FullMoon::Clear
    };
    (kind, best)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cycle: new at day 0, full at day 6 01:30, every 12 days; the illuminated fraction
    /// and the phase angle agree; the full moon stands opposite the Sun, low in the south at
    /// 01:30; a waxing crescent hangs low in the west at dusk.
    #[test]
    fn the_cycle_is_twelve_days_and_full_at_one_thirty() {
        assert!(elongation_deg(0.0) < 2.0 || elongation_deg(0.0) > 358.0);
        for n in 0..5 {
            let t = FIRST_FULL + 12.0 * n as f64;
            let m = Moon::at(t);
            assert!(m.illuminated > 0.99, "full {n}: {}", m.illuminated);
            assert!(is_full(t) && is_full(t - 0.3) && !is_full(t + 0.7));
            assert!((t.rem_euclid(1.0) * 24.0 - 1.5).abs() < 1e-6);
            // low in the south, opposite the Sun
            assert!(m.dir.z > 0.9 && (m.altitude_deg() - 23.0).abs() < 7.0, "full moon at {:?}, {} up", m.dir, m.altitude_deg());
        }
        // half a cycle on, new; a quarter, half lit
        assert!(Moon::at(FIRST_FULL + 6.0).illuminated < 0.01);
        assert!((Moon::at(FIRST_FULL - 3.0).illuminated - 0.5).abs() < 0.05);
        // a waxing crescent at dusk (day 2, 21:30): low in the west-south-west, under half lit. The
        // late-summer evening ecliptic is shallow, so the evening crescents stand LOW (as at 56 N
        // in August), and the game's sun sets 1.4 h after the real one (22:00 against 20:36).
        let c = Moon::at(2.0 + 21.5 / 24.0);
        assert!(c.dir.x < 0.0 && c.altitude_deg() > 3.0 && c.illuminated < 0.5 && c.elongation_deg < 90.0, "crescent at {:?} {} up, {} lit", c.dir, c.altitude_deg(), c.illuminated);
        // the moon rises in the east: a waning gibbous, two nights after full, at 23:00
        let w = Moon::at(FIRST_FULL + 1.9);
        assert!(w.dir.x > 0.0, "waning gibbous at {:?}", w.dir);
        // the compressed months
        assert!((ANOMALISTIC_DAYS - 11.197).abs() < 0.001 && (DRACONIC_DAYS - 11.058).abs() < 0.001);
    }

    /// The supermoon: perigee over apogee is 14 % wider and 30 % brighter, and the size follows
    /// the distance continuously.
    #[test]
    fn a_perigee_full_moon_is_fourteen_percent_wider() {
        let (near, far) = (1.0 - ECCENTRICITY, 1.0 + ECCENTRICITY);
        assert!(((far / near) - 1.14).abs() < 0.005);
        assert!(((far / near).powi(2) - 1.30).abs() < 0.01);
        let (mut lo, mut hi) = (f64::MAX, 0.0f64);
        for k in 0..2000 {
            let d = distance(k as f64 * 0.01);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        assert!((hi / lo - 1.141).abs() < 0.003, "{lo} {hi}");
        let full = Moon::at(FIRST_FULL);
        assert!((full.radius * 2.0 * full.distance - DIAMETER_DEG.to_radians()).abs() < 1e-9);
    }

    /// THE BLOOD MOON's rate, measured over 10,000 full moons: about one in ten is total. Also
    /// how many are partial and penumbral, and the supermoons' share (a full moon within 3 % of
    /// perigee's size).
    #[test]
    fn about_one_full_moon_in_ten_is_a_blood_moon() {
        let n = 10_000;
        let (mut total, mut partial, mut pen, mut super_) = (0, 0, 0, 0);
        for i in 0..n {
            let (kind, m) = full_moon(i);
            match kind {
                FullMoon::Total => total += 1,
                FullMoon::Partial => partial += 1,
                FullMoon::Penumbral => pen += 1,
                FullMoon::Clear => {}
            }
            if m.distance < (1.0 - ECCENTRICITY) * 1.03 {
                super_ += 1;
            }
        }
        let rate = total as f64 / n as f64;
        println!("of {n} full moons: {total} total ({:.1} %), {partial} partial, {pen} penumbral, {super_} supermoons", rate * 100.0);
        assert!((0.09..=0.11).contains(&rate), "blood moons {rate}");
    }

    /// The first full moons of a new world, printed (the docs quote them), with the first blood
    /// moon where F0_DEG puts it.
    #[test]
    fn the_calendar_of_the_first_full_moons() {
        let mut first_total = None;
        for n in 0..40 {
            let (kind, m) = full_moon(n);
            println!("day {:>4}: {kind:?} size {:.3} light {:.3}", FIRST_FULL as i64 + 12 * n, 1.0 / m.distance, m.brightness());
            if kind == FullMoon::Total && first_total.is_none() {
                first_total = Some(n);
            }
        }
        assert_eq!(full_moon(0).0, FullMoon::Clear, "the first full moon is a plain one");
        assert_eq!(first_total, Some(4), "the first blood moon is day 54's");
    }

    /// A total eclipse dims the moon to UMBRA_LIGHT; a clear full moon is 1.
    #[test]
    fn totality_takes_the_light() {
        let (kind, m) = (0..200).map(full_moon).find(|(k, _)| *k == FullMoon::Total).unwrap();
        assert_eq!(kind, FullMoon::Total);
        assert!(m.umbra_cover > 0.999 && (m.eclipse_light - UMBRA_LIGHT).abs() < 1e-9);
        let clear = Moon::at(FIRST_FULL);
        assert_eq!((clear.eclipse_light, clear.umbra_cover), (1.0, 0.0));
    }
}
