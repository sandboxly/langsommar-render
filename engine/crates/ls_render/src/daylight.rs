//! The light of an hour and its weather: a port of `daylight_frame.gd`'s `_daylight`.
//!
//! Same clock (sunrise 04:00, sunset 23:00, 47 degrees at the top), same palette
//! (`main.gd`'s `P`, from src/core/Palette.ts), same energies. Since phase 28 the weather
//! half too ([`SkyState`], [`Daylight::frame`]): the storm calendar run against the clock, the
//! storm's shading of the sky and the haze, the sun through the deck (`sun_block`, read off
//! the weather map along the sun ray), the overcast fill and exposure, the cloud dapple, the
//! rain's air, the lightning's light, and every uniform the sky's deck takes. In
//! daylight_frame.gd's order, the dawn mist included ([`mist_level`], [`mist_color`]). The moon
//! (moon.rs, 2026-12-03) is the night's key light: [`Daylight::key_dir`]. Not ported: the indoor fill, wetness and the rain's streaks (phase B: [`Daylight::rain`] and [`Daylight::wind_scale`] are their hooks).

use glam::{Mat3, Vec2, Vec3};
use ls_weather::{CloudClock, CloudsBin, Weather, WeatherMap, WIND_DIR};

/// The sun's curve is ls_creatures' (`fliers::sun`): one place says when it is night.
pub const SUNRISE_H: f32 = ls_sky::sun::SUNRISE_H as f32;
pub const SUNSET_H: f32 = ls_sky::sun::SUNSET_H as f32;
pub const MAX_ELEVATION: f32 = ls_sky::sun::MAX_ELEVATION as f32;
const DAY_H: f32 = SUNSET_H - SUNRISE_H;

/// The sun's azimuth at `hour` (radians about Y: the sun is at `(sin, _, cos)` of it). A probe
/// that faces the sun turns the camera to this plus pi (`--yaw=sun`, main.rs).
///
/// THE SUN CROSSES THE SOUTH (2026-12-02, the user: "Do it", turning the sun's path around).
/// The compass and the map (ls_ui minimap.rs) put north at -z and east at +x. main.gd's sun rose
/// at +x, the east, but stood at noon over -z, the NORTH, and sank at midnight in the south: the
/// noon sun of the southern hemisphere, so the real stars (`star_rot`) could not turn with it
/// without mirroring every constellation. Now it rises in the east (+x), stands in the south (+z)
/// at noon and sets in the west (-x), and the stars wheel with it about a pole over the north.
/// Every daytime shadow falls the other way along z from before.
pub fn sun_azimuth(hour: f32) -> f32 {
    ((SUNRISE_H + SUNSET_H) * 0.5 - hour) / 24.0 * std::f32::consts::TAU
}
const NIGHT_H: f32 = 24.0 - DAY_H;
const MIN_ELEVATION: f32 = ls_sky::sun::MIN_ELEVATION as f32;
const ELEV01_FLOOR: f32 = ls_sky::sun::ELEV01_FLOOR as f32;
/// THE DEEP NIGHT (2026-12-02, with the sun's new -18 degree floor): past the twilight the sky,
/// the haze and the fill go on darkening, DARK_FROM..DARK_TO degrees, to these. Before, every
/// night colour was reached at -2 degrees and held, so the night had one shade, the blue of
/// nautical twilight. The fill keeps DARK_FILL of itself: dark, never black, the way is seen (0.6 left a house at 1:30 a black block).
const DARK_FROM: f32 = -6.0;
const DARK_TO: f32 = -16.0;
const DARK_ZENITH: u32 = 0x050913;
const DARK_HORIZON: u32 = 0x141a28;
const DARK_HAZE: u32 = 0x161c2a;
const DARK_FILL: f32 = 0.8;
/// The cloud deck's light at the deepest night: the deck lit as at twilight read as pale grey
/// clouds glowing over a black sky (measured at 1:30 against the zenith).
const DARK_DECK: f32 = 0.35;
/// main.gd: `ambient_scale`.
const AMBIENT_SCALE: f32 = 1.3;
/// gfx_settings.gd: HAZE_GAIN, haze_warm: the fair-weather floor of the WEATHER's haze, which rain
/// and the deck lerp to 1.0 (`fog_density` below). 0.35 in Godot; 0.24 on 2026-12-10 (the
/// forest-light pass). The same day the clear air left it for its own term (AERIAL PERSPECTIVE,
/// `air_extinction` below, common.wgsl `fog`): `fog_density` is now only what the weather adds
/// over that floor, 0 on a fair day, and at full rain or a closed deck what it always was less
/// the floor (2.6x and 1x the reference, less 0.24x), which the clear air gives back.
const HAZE_GAIN: f32 = 0.24;
/// THE CLEAR AIR (aerial perspective, 2026-12-10; the user: "We also should add some aerial
/// perspective to support the impression of depth"). Its extinction at 550 nm on the ground, from a
/// visual range by the meteorological optical range's definition (5% of a beam left: beta = ln 20 /
/// V = 3.0 / V; WMO CIMO guide): SMHI calls 10-30 km "good" visibility and over 30 km "very good";
/// a fair Swedish summer noon is taken at 25 km (1.2e-4/m). TIMES `AIR_WORLD_SCALE`: the island and
/// its lake stand in for a lake landscape about three times their size (the far shore at 2-4 km
/// where Siljan's or Amungen's lies at 6-20), and at the true air nothing on them would reach the
/// distances where layers part (measured on a Commons photo of Amungen, Dalarna: the forest across
/// the lake at ~2 km kept 0.27 of the horizon sky's luminance but turned blue, the islands at ~6 km
/// reached 0.64, the ridges at ~20 km met the sky). A tuned choice, stated as one: at 6x a fair
/// noon veils 500 m by 30%, 1 km 51%, 2 km 76%, 4 km 94%. It was 3x (16 / 30 / 51 / 76 %) until
/// the user judged a far shore at 300-700 m too crisp (2026-12-10, "somewhat stronger", picked as
/// roughly double at shore distances). The morning and evening air is the warm haze's 1.64x (the
/// reference density's 0.0046 / 0.0028).
const AIR_VISIBILITY_M: f32 = 25_000.0;
const AIR_WORLD_SCALE: f32 = 6.0;
const HAZE_WARM: f32 = 1.0;
/// daylight_frame.gd: the exposure the night is pulled down to.
const NIGHT_EXPOSURE: f32 = 0.60;

/// `main.gd`'s `sun_elev_deg`: zero exactly at sunrise and sunset.
pub fn sun_elev_deg(h: f32) -> f32 {
    let x = h.rem_euclid(24.0);
    if (SUNRISE_H..SUNSET_H).contains(&x) {
        return MAX_ELEVATION * (std::f32::consts::PI * (x - SUNRISE_H) / DAY_H).sin();
    }
    let since_set = (x - SUNSET_H).rem_euclid(24.0);
    MIN_ELEVATION * (std::f32::consts::PI * since_set / NIGHT_H).sin()
}

/// The sky's latitude: the celestial pole stands this high over the north (-z, the compass's),
/// where the midnight sun is. SOUTHERN Sweden, Småland and Skåne (the user, 2026-12-02: "We're talking South
/// Swedish late summer here"); Sky.ts's pole stood at 60.
const LATITUDE_DEG: f32 = ls_sky::moon::LATITUDE_DEG as f32;
/// The Sun's right ascension, hours: the season the sky shows. Late August (the 25th: 10h 15m),
/// the same night every night, as the summer never ends.
const SUN_RA_H: f32 = ls_sky::moon::SUN_RA_H as f32;

/// The world -> J2000 equatorial rotation at `hour` (sky.wgsl and stars.wgsl `star_rot`): the
/// real sky, as it stands over a lake in southern Sweden on a late-August night, so the
/// catalogue's stars (stars.rs) and the Milky Way's galactic map (tools/make-milkyway.ts) are
/// where they are: at midnight the Summer Triangle high in the south-west, the band from Aquila
/// and Cygnus over the zenith down to Cassiopeia and Perseus rising in the north-east, the Plough
/// low in the north.
///
/// The local sidereal time follows the game's own sun: `hour - noon` is the Sun's hour angle, plus
/// its right ascension SUN_RA_H. A proper rotation, so the constellations read the right way
/// round. North is the compass's -z and east +x (ls_ui minimap.rs), and the sun (`sun_azimuth`)
/// rises in that east and crosses the south, so the stars rise in the east and wheel WITH it.
/// (Until 2026-12-02 the sun stood in the north at noon, and the stars, kept unmirrored, turned
/// against it.)
pub fn star_rot(hour: f32) -> Mat3 {
    let phi = LATITUDE_DEG.to_radians();
    let (north, up, east) = (-Vec3::Z, Vec3::Y, Vec3::X);
    // the celestial equator on the meridian (hour angle 0), and the pole
    let meridian = -phi.sin() * north + phi.cos() * up;
    let pole = phi.cos() * north + phi.sin() * up;
    let lst = (hour - (SUNRISE_H + SUNSET_H) * 0.5 + SUN_RA_H) / 24.0 * std::f32::consts::TAU;
    let (s, c) = lst.sin_cos();
    // a star at (RA a, Dec d) stands at hour angle lst - a: J2000 -> world, column by column
    let eq_to_world = Mat3::from_cols(c * meridian - s * east, s * meridian + c * east, pole);
    eq_to_world.transpose()
}

/// 0 at the deepest point of the night, 1 at solar noon.
pub fn elev01(h: f32) -> f32 {
    ((sun_elev_deg(h) - ELEV01_FLOOR) / (MAX_ELEVATION - ELEV01_FLOOR)).max(0.0)
}

/// An sRGB hex colour, in linear light (`main.gd`'s `_c`).
pub fn hex(c: u32) -> Vec3 {
    let f = |v: u32| {
        let s = (v & 0xff) as f32 / 255.0;
        if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    Vec3::new(f(c >> 16), f(c >> 8), f(c))
}

/// What Godot does to a `Color` PROPERTY on its way to the renderer. The game computed its
/// sun and ambient colours in linear light and then assigned them to `light_color` and
/// `ambient_light_color`, which Godot treats as sRGB and linearises AGAIN. The look was tuned
/// through that second curve (daylight_frame.gd:494 undoes it by hand for the same reason), so
/// it is part of the look: without it the noon beach is yellow-white instead of orange.
fn godot_color_property(c: Vec3) -> Vec3 {
    let f = |s: f32| if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) };
    Vec3::new(f(c.x), f(c.y), f(c.z))
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn luma(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

fn warm_haze(base: Vec3, blue: Vec3, warm: Vec3, k: f32) -> Vec3 {
    let cool = base * blue;
    let hot = base * warm;
    cool.lerp(hot * (luma(cool) / luma(hot).max(1e-4)), k)
}

#[derive(Clone, Debug)]
pub struct Daylight {
    pub sun_dir: Vec3,
    /// Colour only: what the sky's disc and glow use.
    pub sun_color: Vec3,
    /// Colour times energy: what a surface receives at normal incidence.
    pub sun_light: Vec3,
    /// The flat fill every surface gets (Godot's ambient colour times its energy).
    pub ambient: Vec3,
    /// The fill's authored colour in linear light, BEFORE `godot_color_property`'s second curve
    /// (the lighting regrade's `--hexonce` lever, lit_law.rs; `sun_color` is the sun's).
    pub ambient_color: Vec3,
    pub zenith: Vec3,
    pub horizon: Vec3,
    pub haze_near: Vec3,
    pub haze_far: Vec3,
    pub haze_sun: Vec3,
    /// The weather's haze over the clear air, per metre at the ground (common.wgsl `fog`).
    pub fog_density: f32,
    /// The clear air's extinction at 550 nm per metre at the ground (`AIR_VISIBILITY_M`).
    pub air_extinction: f32,
    pub exposure: f32,
    /// 1 in the dead of night.
    pub night: f32,
    /// The weather's half (all at their clear-day values from [`Daylight::at`]).
    pub sky: SkyFrame,
    /// The moon (moon.rs): its disc, its light, by the phase, the distance, the eclipse and the air.
    pub moon: crate::moon::MoonFrame,
    /// THE KEY LIGHT: what every lit shader takes as its one directional light, and what the
    /// shadow cascades are cast from (the globals' `sun_dir` and `sun_light`). The sun while it
    /// is above -1 degrees, the moon below: the sun's light is gone at -1 and the moon's comes up
    /// from there to -3.5 (`MoonFrame::key`), so the hand-over is at no light and nothing pops.
    /// `sun_dir` and `sun_color` stay the sun's (the sky, the haze's lobe, the lake's murk).
    pub key_dir: Vec3,
    pub key_light: Vec3,
}

/// What daylight_frame.gd writes to the sky material and the weather's globals in a frame.
#[derive(Clone, Debug, Default)]
pub struct SkyFrame {
    pub disc_strength: f32,
    pub time_f: f32,
    pub star_rot: Mat3,
    pub coverage: f32,
    pub density: f32,
    pub ambient_level: f32,
    pub sun_light: Vec3,
    pub sky_light: Vec3,
    pub ground_light: Vec3,
    pub horizon_haze: Vec3,
    pub weather_pos: Vec2,
    pub noise_drift: Vec2,
    pub cloud_time: f32,
    pub storm_anchor: Vec2,
    pub storm_blob: f32,
    pub storm_radius: f32,
    pub bolt_level: f32,
    pub bolt_xz: Vec2,
    /// `sun_occlusion` = `overcast`: the deck has closed over the sun.
    pub overcast: f32,
    pub sun_block: f32,
    pub cloud_shadow_uv: Vec2,
    pub cloud_shadow: f32,
    /// The cloud shadows' strength (cloud_shadow.rs): the share of the sun a cloud takes where
    /// it stands, 0 with the option off; faded out with a low sun as the dapple is.
    pub cloud_map: f32,
    pub rain: f32,
    /// The rain as it is SEEN and heard (the streaks, the rings, the hiss): `rain`, faded out with
    /// the storm's cloud over the end of its tail (RAIN_SEEN_BLOB). The weather's rain follows the
    /// falling envelope to nothing, and the streaks' participation goes as its square root, so
    /// the last hour's 0.06 drew a quarter of the streaks under a sky that had cleared (the
    /// user, 2026-12-11: "a storm just ended, but the rain effect is not fully cleared"). The
    /// ground still dries and the barrels still fill by `rain`. A pinned rain is drawn as pinned.
    pub rain_seen: f32,
    pub storm_murk: f32,
    /// `m.lightning_bolt`: the bolt's light on the land, and where it stands (metres from the
    /// eye in x and z; the light is 700 m over the strike).
    pub lightning: f32,
    pub strike_xz: Vec2,
    pub wind_scale: f32,
    /// `ls_wet`, `ls_wet_drops`, `ls_wet_dry` (ls_wet.gdshaderinc).
    pub wet: [f32; 3],
    /// daylight_frame.gd `rain_light`: the hemisphere's sky colour times the fill's energy
    /// x 0.16, before the lightning's share (precip.gd tints the rings with it).
    pub rain_light: Vec3,
    /// `ls_mist`: the dawn mist's peak density, 0..1 ([`mist_level`], or `--mist=`'s pin).
    pub mist: f32,
    /// `ls_mist_color` ([`mist_color`]).
    pub mist_color: Vec3,
}

/// THE DAWN MIST's day curve (daylight_frame.gd's `---- the dawn mist` block; the shader half is
/// common.wgsl `mist`). One row: what each number is for is in daylight_frame.gd's header.
pub struct MistCurve {
    /// What `ls_mist` reaches at the top of the dawn curve (1.0 is the shader's full density;
    /// a step below it so `--mist=` can always show more than any morning).
    pub peak: f32,
    /// The day-cycle floor, as a share of the peak: a breath over the water all day.
    pub floor: f32,
    /// What full rain or a closed deck leaves of the clock's mist.
    pub weather_min: f32,
    /// The curve on the 12..36 clock (no midnight wrap): rising 22:00 -> 03:30, holding to
    /// 06:30, gone to the floor by 09:30.
    pub rise: (f32, f32),
    pub burn: (f32, f32),
    /// The mist's colour: this share of the sun's colour in the near haze, then pulled this far
    /// to its own luminance.
    pub sun_share: f32,
    pub desaturate: f32,
}

pub const MIST: MistCurve = MistCurve { peak: 0.75, floor: 0.02, weather_min: 0.15, rise: (22.0, 27.5), burn: (30.5, 33.5), sun_share: 0.20, desaturate: 0.55 };

/// daylight_frame.gd `mist_level`: the clock's curve (floored), thinned by rain and the closed
/// deck (`overcast`), unless `--mist=` pins it.
pub fn mist_level(hour: f32, rain: f32, overcast: f32, pin: Option<f32>) -> f32 {
    if let Some(p) = pin {
        return p;
    }
    let hour = hour.rem_euclid(24.0);
    let hw = if hour < 12.0 { hour + 24.0 } else { hour };
    let mist01 = smoothstep(MIST.rise.0, MIST.rise.1, hw) * (1.0 - smoothstep(MIST.burn.0, MIST.burn.1, hw));
    let clear = lerp(1.0, MIST.weather_min, rain.max(overcast));
    MIST.peak * mist01.max(MIST.floor) * clear
}

/// daylight_frame.gd `ls_mist_color`: the near haze (with the storm's shading and the flash
/// already in it) warmed by a fifth of the sun, then pulled halfway to its own luminance.
pub fn mist_color(haze_near: Vec3, sun_color: Vec3) -> Vec3 {
    let c = haze_near.lerp(sun_color, MIST.sun_share);
    c.lerp(Vec3::splat(luma(c)), MIST.desaturate)
}

/// daylight_frame.gd's storm numbers (its header has why each is what it is).
const OVERCAST_IN: f32 = 0.30;
const OVERCAST_OUT: f32 = 0.90;
const OVERCAST_FILL: f32 = 0.55;
const OVERCAST_EXPOSURE: f32 = 0.86;
const OVERCAST_FILL_TINT: u32 = 0x63707e;
const OVERCAST_TINT_MIX: f32 = 0.70;
const CLOUD_DENSITY_CALM: f32 = 0.05;
const CLOUD_DENSITY_STORM: f32 = 0.11;
const STORM_DECK_AMBIENT: f32 = 0.45;
const STORM_COVERAGE: f64 = 0.95;
/// The storm's blob over which the seen rain fades out (Frame `rain_seen`): at 0.35 the sky is
/// still a third storm-dark, at 0.1 it has nearly cleared. On the way in the blob is already 1.
const RAIN_SEEN_BLOB: (f32, f32) = (0.1, 0.35);
const STORM_SUN_BLOCK: f32 = 0.94;
const SUN_BLOCK_HALFLIFE: f32 = 3.0;
/// The share of the cloud half of the sun's dimming a cloud's core takes where it stands, with the
/// cloud shadows on. Phase 67 B set 0.7 (0.6 of the sun) on the reading that the full 0.85 was
/// what made the shade overcast; it was not (that was the thin cloud casting shade everywhere,
/// common.wgsl `CLOUD_OD_LO`), and at 0.7 the patches were a 9 % dimming nobody saw. MEASURED
/// (phase 67 C): taking ALL of the direct sun off the land at the sheet's pose dims it by only
/// 15 % at the median, 29 % at the 5th percentile (the sky light and the tonemap carry the rest),
/// so the share is not where the faintness was. Back to Godot's own closed-deck 0.85.
const CLOUD_SHADE: f32 = 1.0;
/// The bolt's light on the land at its peak, overhead (the sun at noon is about 2).
pub const FLASH_ENERGY: f32 = 9.0;
/// The flash's OmniLight3D colour, `Color(0.86, 0.9, 1.0)`: a colour property, so sRGB.
pub const FLASH_COLOUR: [f32; 3] = [0.86, 0.9, 1.0];

/// `game/data/clouds.bin`, read once: the sky's noise and the weather map.
pub fn clouds_bin() -> &'static CloudsBin {
    static BIN: std::sync::OnceLock<CloudsBin> = std::sync::OnceLock::new();
    BIN.get_or_init(|| {
        let path = crate::assets::game_dir().join("data/clouds.bin");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        CloudsBin::parse(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    })
}

/// The weather's persistent half: weather.gd, main.gd's cloud clocks and coverage dial, and
/// daylight_frame.gd's eased `sun_block`.
#[derive(Clone, Debug)]
pub struct SkyState {
    pub weather: Weather,
    pub clouds: CloudClock,
    /// main.gd `cloud_coverage_base` (`--coverage=`; F7 cycles it in the Godot game).
    pub coverage_base: f64,
    /// `--rain=<0..1>` pins the rain.
    pub rain_pin: Option<f64>,
    /// `--wind=S`: the weather's wind scale pinned (0.25 calm .. 1.5 storm), a probe's lever.
    pub wind_pin: Option<f64>,
    /// `--mist=<0..1>` pins the dawn mist (daylight_frame.gd `mist_pin`).
    pub mist_pin: Option<f32>,
    /// `--wet=` and `--wetdry=` pin the ground's wetness (daylight_frame.gd's levers).
    pub wet_pin: Option<f32>,
    pub dry_pin: Option<f32>,
    /// daylight_frame.gd `wet`, `wet_drops`, `wet_dry`: the world's wetness, the rain's
    /// speckle come so far, the soaked ground dried so far. Not saved, as in the Godot game:
    /// a loaded world starts dry.
    pub wet: f32,
    pub wet_drops: f32,
    pub wet_dry: f32,
    sun_block: f32,
    sun_block_settled: bool,
    /// The cloud shadows are on (cloud_shadow.rs): the deck is read where the world is, the
    /// sun's dimming behind the deck keeps only its rain half (the map does the clouds', place
    /// by place) and the dapple is off.
    pub spatial_clouds: bool,
}

impl SkyState {
    pub fn new(world_seed: i64) -> SkyState {
        SkyState { weather: Weather::new(world_seed), clouds: CloudClock::default(), coverage_base: 0.3, rain_pin: None, wind_pin: None, mist_pin: None, wet_pin: None, dry_pin: None, wet: 0.0, wet_drops: 0.0, wet_dry: 1.0, sun_block: 0.0, sun_block_settled: false, spatial_clouds: false }
    }

    /// daylight_frame.gd's wet clocks, on the world's dt (a passed or slept storm leaves the
    /// ground as wet as the hours say).
    fn wet_frame(&mut self, dt: f32) {
        const DRY_S: f32 = 240.0;
        let rain = self.weather.rain as f32;
        let wet_target = smoothstep(0.03, 0.5, rain);
        let wet_tau = if wet_target > self.wet { lerp(25.0, 8.0, rain) } else { 180.0 };
        self.wet += (wet_target - self.wet) * (1.0 - (-dt / wet_tau).exp());
        if let Some(p) = self.wet_pin {
            self.wet = p;
        } else if self.rain_pin.is_some() {
            self.wet = wet_target;
        }
        if rain > 0.004 {
            // As fast as the drops fall: a drizzle of 0.1 covers it in ~40 s, a downpour in 7.
            self.wet_drops = (self.wet_drops + dt * rain.powf(0.75) / 7.0).min(1.0);
            if self.wet_drops >= 1.0 {
                self.wet_dry = 0.0;
            }
        } else if self.wet_dry < 1.0 {
            self.wet_drops = 0.0;
            self.wet_dry = (self.wet_dry + dt / DRY_S).min(1.0);
        } else {
            self.wet_drops = (self.wet_drops - dt / 45.0).max(0.0);
        }
        if self.wet_pin.is_some() || self.rain_pin.is_some() {
            let p = self.wet_pin.unwrap_or(wet_target);
            self.wet_drops = p;
            self.wet_dry = if p >= 1.0 { 0.0 } else { 1.0 };
        }
        if let Some(d) = self.dry_pin {
            self.wet_drops = 0.0;
            self.wet_dry = d;
        }
    }

    fn map(&self) -> &'static WeatherMap {
        &clouds_bin().weather
    }
}

/// gfx_settings.gd `_atmosphere_luminance`: the march's analytic atmosphere, luminance only.
fn atmosphere_luminance(eye: Vec3, sun_dir: Vec3) -> f32 {
    use std::f32::consts::PI;
    let zenith_angle = sun_dir.y.clamp(-1.0, 1.0);
    let sun_energy = (1.0 - (-((PI / 2.0) - zenith_angle.acos())).exp()).max(0.0) * 1000.0;
    let sun_fade = 1.0 - (1.0 - sun_dir.y.exp()).clamp(0.0, 1.0);
    let rayleigh_coefficient = 2.0 - (1.0 - sun_fade);
    let zen = eye.y.max(0.0).acos();
    let optical_mass = 1.0 / (zen.cos() + 0.15 * (93.885 - zen.to_degrees()).powf(-1.253));
    let rayleigh_scatter = 8.4e3 * optical_mass;
    let mie_scatter = 1.25e3 * optical_mass;
    let cos_theta = eye.dot(sun_dir);
    let rayleigh_phase = (3.0 / (16.0 * PI)) * (1.0 + (cos_theta * 0.5 + 0.5).powf(2.0));
    let (k, g) = (0.0795774715459f32, 0.8f32);
    let mie_phase = k * (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_theta).powf(1.5);
    let horizon_boost = (1.0 - zenith_angle).powf(5.0).clamp(0.0, 1.0);
    let cos_disc = 0.00872663806f32.cos();
    let cos_half = (0.00872663806f32 * 0.5).cos();
    let sun_disk = smoothstep(cos_disc, cos_half, cos_theta);
    let rc = [0.26, 0.41, 0.58];
    let mc = [0.63, 0.77, 0.92];
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        let rb = rayleigh_coefficient * rc[i] * 0.0001;
        let mb = 10.0 * 0.005 * mc[i] * 0.000434;
        let extinction = (-(rb * rayleigh_scatter + mb * mie_scatter)).exp();
        let ratio = (rb * rayleigh_phase + mb * mie_phase) / (rb + mb);
        let mut lin = (sun_energy * ratio * (1.0 - extinction)).max(0.0).powf(1.5);
        lin *= 1.0 + ((sun_energy * ratio * extinction).max(0.0).powf(0.5) - 1.0) * horizon_boost;
        let l0 = sun_energy * 1900.0 * extinction * sun_disk;
        out[i] = ((lin + l0) * 0.04).powf(1.0 / (1.2 + 1.2 * sun_fade)) * 0.1;
    }
    out[0] * 0.2126 + out[1] * 0.7152 + out[2] * 0.0722
}

fn hue_at_luminance(c: Vec3, luminance: f32) -> Vec3 {
    c * (luminance / luma(c).max(1e-4))
}

fn whiten(v: Vec3, w: f32) -> Vec3 {
    v.lerp(Vec3::splat(luma(v)), w)
}

/// Godot's `Color.darkened`.
fn darkened(c: Vec3, amount: f32) -> Vec3 {
    c * (1.0 - amount)
}

impl Daylight {
    /// The clear sky of an hour (no weather at all: no storm, no deck over the sun).
    #[allow(dead_code)]
    pub fn at(hour: f32) -> Daylight {
        Daylight::frame(hour, 0.0, 0.0, 0.0, Vec2::ZERO, None)
    }

    /// daylight_frame.gd `_daylight`, in its order. `elapsed`: real seconds (the stars'
    /// twinkle); `dt`: this frame's real step (`dt_last`: the storm's eases and its bolts);
    /// `days`: the day clock (weather.gd's calendar); `cam_xz`: the eye. With `sky`, the
    /// storm calendar is RUN (weather.gd `update` and `update_ground`, so call this once a
    /// frame); without it the hour is a clear day.
    pub fn frame(hour: f32, elapsed: f32, dt: f32, days: f64, cam_xz: Vec2, mut sky: Option<&mut SkyState>) -> Daylight {
        let elevation_deg = sun_elev_deg(hour);
        let t = elev01(hour);
        let elevation = elevation_deg.to_radians();
        let sun_vis = smoothstep(-1.0, 2.5, elevation_deg);
        let night = 1.0 - smoothstep(-2.0, 1.5, elevation_deg);
        let dark = smoothstep(DARK_FROM, DARK_TO, elevation_deg);
        let warm = 1.0 - smoothstep(0.0, 0.9, t);
        let golden = 1.0 - smoothstep(0.0, 0.45, t);

        let hemi_sky = hex(0x9cc4ea).lerp(hex(0xa8b4d8), warm).lerp(hex(0x46536e), night);
        let hemi_ground = hex(0xa3ad74).lerp(hex(0x8f8a6f), warm).lerp(hex(0x252c31), night);

        let azimuth = sun_azimuth(hour);
        let ce = elevation.cos();
        let sun_dir = Vec3::new(azimuth.sin() * ce, elevation.sin(), azimuth.cos() * ce).normalize();

        let sun_color = hex(0xffb877).lerp(hex(0xfff0c9), smoothstep(0.02, 0.75, t)) * lerp(0.25, 1.0, sun_vis);
        let dusk_lift = 1.0 - smoothstep(0.0, 0.45, t);
        // Godot hands a light() function colour * energy * PI and the game's shaders divide by
        // PI: what reaches a surface is colour * energy.
        let mut energy = lerp(2.1, 3.9, smoothstep(0.0, 0.8, t)) * sun_vis / std::f32::consts::PI * 1.625 * lerp(1.0, 1.7, dusk_lift);

        let mut zenith = hex(0x4a6fa8).lerp(hex(0x2c7ad0), smoothstep(0.1, 0.75, t));
        let mut horizon = hex(0xf0c79c).lerp(hex(0xbcd8ee), smoothstep(0.05, 0.6, t));
        zenith = zenith.lerp(hex(0x101c30), night).lerp(hex(DARK_ZENITH), dark);
        horizon = horizon.lerp(hex(0x3a4460), night * 0.85).lerp(hex(DARK_HORIZON), dark * 0.85);
        // THE STORM SHADES THE WHOLE SKY. Reads LAST frame's blob, as daylight_frame.gd does.
        let blob_last = sky.as_ref().map(|s| s.weather.blob as f32).unwrap_or(0.0);
        if blob_last > 0.0 {
            let (zl, hl) = (luma(zenith), luma(horizon));
            zenith = darkened(zenith.lerp(Vec3::splat(zl), 0.7 * blob_last), 0.5 * blob_last);
            horizon = darkened(horizon.lerp(Vec3::splat(hl), 0.6 * blob_last), 0.45 * blob_last);
        }

        let mut f = SkyFrame { disc_strength: lerp(9.0, 5.0, t), time_f: elapsed, wind_scale: ls_weather::WIND_CALM as f32, wet: [0.0, 0.0, 1.0], ..Default::default() };
        if night > 0.001 {
            f.star_rot = star_rot(hour);
        }

        // ---- the storm calendar, and the deck it drives
        let mut coverage = 0.3f64;
        if let Some(s) = sky.as_deref_mut() {
            s.weather.update(dt as f64, days, WIND_DIR, s.clouds.weather_pos);
            coverage = s.coverage_base.max(s.weather.blob * STORM_COVERAGE);
            f.storm_anchor = Vec2::from_array(s.weather.anchor);
            f.storm_blob = s.weather.blob as f32;
            f.storm_radius = s.weather.radius as f32;
            f.weather_pos = Vec2::from_array(s.clouds.weather_pos);
            f.noise_drift = Vec2::from_array(s.clouds.noise_drift);
            f.cloud_time = s.clouds.time as f32;
        }
        f.coverage = coverage as f32;
        let blob = f.storm_blob;
        f.density = lerp(CLOUD_DENSITY_CALM, CLOUD_DENSITY_STORM, blob);
        let low_sun = smoothstep(0.08, 0.35, sun_dir.y);
        let sun_lum = atmosphere_luminance(sun_dir, sun_dir);
        f.sun_light = hue_at_luminance(sun_color, sun_lum.max(0.05));
        let amb_dir = Vec3::new(1.0, 1.0, 0.0).normalize();
        let gnd_dir = Vec3::new(1.0, -1.0, 0.0).normalize();
        let sky_lum = atmosphere_luminance(amb_dir, sun_dir).max(0.18);
        let gnd_lum = atmosphere_luminance(gnd_dir, sun_dir).max(0.15);
        f.sky_light = whiten(hue_at_luminance(hemi_sky, sky_lum), 0.6 * low_sun);
        f.ground_light = whiten(hue_at_luminance(hemi_ground, gnd_lum), 0.85 * low_sun);
        let deck_ambient = 2.5 * sun_dir.y.max(0.25) * lerp(1.0, STORM_DECK_AMBIENT, blob) * lerp(1.0, DARK_DECK, dark);
        f.ambient_level = deck_ambient;
        f.horizon_haze = horizon;

        // The sun through the deck: the weather map along the sun ray at three heights.
        if let Some(s) = sky.as_deref_mut() {
            let map = s.map();
            let flat = sun_dir.y.max(0.25) as f64;
            let mut wp = s.clouds.weather_pos;
            // The deck where the world is, with the cloud shadows on (cloud_shadow.rs).
            if s.spatial_clouds {
                wp = [wp[0] + cam_xz.x * 0.00006, wp[1] + cam_xz.y * 0.00006];
            }
            let mut b = 0.0f64;
            for height in [1800.0f64, 2500.0, 3200.0] {
                let reach = height / flat;
                b += map.coverage_at(0.5 + sun_dir.x as f64 * reach * 0.00006 + wp[0] as f64, 0.5 + sun_dir.z as f64 * reach * 0.00006 + wp[1] as f64, &s.weather);
            }
            let mut block_target = smoothstep(0.12, 0.5, (coverage * (b / 3.0)) as f32);
            // RAIN OVERHEAD CLOSES THE SKY (last frame's rain).
            block_target = block_target.max(smoothstep(0.04, 0.35, s.weather.rain as f32));
            if s.sun_block_settled {
                s.sun_block += (block_target - s.sun_block) * (1.0 - 0.5f32.powf(dt / SUN_BLOCK_HALFLIFE));
            } else {
                s.sun_block = block_target;
                s.sun_block_settled = true;
            }
            let dim = lerp(0.85, STORM_SUN_BLOCK, blob);
            if s.spatial_clouds {
                // The clouds' share goes to the map; the rain's stays global.
                energy *= 1.0 - dim * smoothstep(0.04, 0.35, s.weather.rain as f32).min(s.sun_block);
                f.cloud_map = CLOUD_SHADE * dim * smoothstep(0.06, 0.2, sun_dir.y);
            } else {
                energy *= 1.0 - dim * s.sun_block;
            }
            // The spatial half: the island dappled by the clouds crossing it.
            let reach2 = 2500.0 / flat;
            f.cloud_shadow_uv = Vec2::new((0.5 + sun_dir.x as f64 * reach2 * 0.00006 + wp[0] as f64) as f32, (0.5 + sun_dir.z as f64 * reach2 * 0.00006 + wp[1] as f64) as f32);
            f.cloud_shadow = if s.spatial_clouds { 0.0 } else { 0.3 * smoothstep(0.06, 0.2, sun_dir.y) * (1.0 - s.sun_block) };
            f.sun_block = s.sun_block;
        }
        let overcast = smoothstep(OVERCAST_IN, OVERCAST_OUT, f.sun_block);
        f.overcast = overcast;

        // Under a lid the fill is the underside of a cloud.
        let ambient_color = hemi_sky.lerp(hemi_ground, 0.45).lerp(hex(OVERCAST_FILL_TINT), OVERCAST_TINT_MIX * overcast);
        let mut ambient_energy = lerp(1.42, 1.72, smoothstep(0.0, 0.8, t)) * lerp(1.0, 1.9, night) * AMBIENT_SCALE * lerp(1.0, 0.55, dusk_lift) * lerp(1.0, OVERCAST_FILL, overcast) * lerp(1.0, DARK_FILL, dark);

        f.rain_light = hemi_sky * (ambient_energy * 0.16);
        // ---- the storm's weather on the ground
        if let Some(s) = sky.as_deref_mut() {
            let wp = s.clouds.weather_pos;
            let overhead = s.map().coverage_at(0.5 + wp[0] as f64, 0.5 + wp[1] as f64, &s.weather);
            s.weather.update_ground(dt as f64, overhead);
            if let Some(pin) = s.rain_pin {
                s.weather.rain = pin;
            }
            s.wet_frame(dt);
            f.wet = [s.wet_drops.max(1.0 - s.wet_dry), s.wet_drops, s.wet_dry];
            f.rain = s.weather.rain as f32;
            f.rain_seen = if s.rain_pin.is_some() { f.rain } else { f.rain * smoothstep(RAIN_SEEN_BLOB.0, RAIN_SEEN_BLOB.1, s.weather.blob as f32) };
            f.storm_murk = (s.weather.rain * 1.15).min(1.0) as f32;
            f.wind_scale = s.wind_pin.unwrap_or(s.weather.wind_scale) as f32;
            // Lightning: squared, because a linear ramp reads as a lamp being turned up.
            let bolt = (s.weather.flash * s.weather.flash) as f32;
            f.lightning = bolt * lerp(0.08, 1.0, s.weather.flash_near as f32);
            f.bolt_level = bolt * 14.0;
            f.bolt_xz = Vec2::from_array(s.weather.strike_xz);
            f.strike_xz = f.bolt_xz;
            if f.lightning > 0.0 {
                f.ambient_level = deck_ambient + f.lightning * 16.0;
                ambient_energy += f.lightning * 2.1;
            }
        }
        let _ = cam_xz;

        let (haze_near_p, haze_far_noon, haze_far_low, haze_night) = (hex(0xc8dcea), hex(0x8fb6d8), hex(0xd0bcb4), hex(0x2e3850));
        let haze_night = haze_night.lerp(hex(DARK_HAZE), dark);
        let haze_k = HAZE_WARM * (1.0 - night);
        let mut haze_near = warm_haze(haze_near_p.lerp(haze_far_low, warm * 0.5).lerp(haze_night, night), Vec3::new(0.84, 0.97, 1.12), Vec3::new(1.12, 1.0, 0.9), haze_k);
        let mut haze_far = warm_haze(haze_far_noon.lerp(haze_far_low, warm).lerp(haze_night, night), Vec3::new(0.78, 0.95, 1.18), Vec3::new(1.18, 1.0, 0.88), haze_k);
        // The same storm shading as the sky gradient: aerial haze is scattered skylight.
        if blob > 0.0 {
            let (hnl, hfl) = (luma(haze_near), luma(haze_far));
            haze_near = darkened(haze_near.lerp(Vec3::splat(hnl), 0.6 * blob), 0.4 * blob);
            haze_far = darkened(haze_far.lerp(Vec3::splat(hfl), 0.6 * blob), 0.45 * blob);
        }
        // The forward-scatter lobe collapses into the far haze as the deck closes.
        let haze_sun = horizon.lerp(sun_color, 0.45 + golden * 0.3).lerp(haze_far, overcast);
        if f.lightning > 0.0 {
            haze_near += Vec3::splat(f.lightning * 0.3);
            haze_far += Vec3::splat(f.lightning * 0.45);
        }
        // The weather's haze over the clear air (`HAZE_GAIN`): 0 on a fair day; a downpour
        // thickens the old air to 2.6x.
        let fog_density = lerp(0.0028, 0.0046, warm) * (lerp(HAZE_GAIN, 1.0, f.rain.max(overcast)) * (1.0 + 1.6 * f.rain * f.rain) - HAZE_GAIN);
        // The clear air itself (`AIR_VISIBILITY_M`), on every day.
        let air_extinction = 3.0 / AIR_VISIBILITY_M * AIR_WORLD_SCALE * lerp(1.0, 0.0046 / 0.0028, warm);
        // The dawn mist: this frame's rain and deck, after the haze it stands in front of.
        f.mist = mist_level(hour, f.rain, overcast, sky.as_ref().and_then(|s| s.mist_pin));
        f.mist_color = mist_color(haze_near, sun_color);

        // ---- THE MOON: the night's key light, by its phase and the air, under the deck. Its
        // instant is the hour's own day (`Daylight::at` passes no day count).
        let mut moon = crate::moon::MoonFrame::at(days.floor() + hour as f64 / 24.0, elevation_deg);
        if let Some(s) = sky.as_deref() {
            // The deck along the moon's ray, as the sun's `sun_block` reads it (not eased: the map
            // moves slowly and the moon is never the key light in a hurry).
            let map = s.map();
            let flat = moon.dir.y.max(0.25) as f64;
            let mut wp = s.clouds.weather_pos;
            if s.spatial_clouds {
                wp = [wp[0] + cam_xz.x * 0.00006, wp[1] + cam_xz.y * 0.00006];
            }
            let mut b = 0.0f64;
            for height in [1800.0f64, 2500.0, 3200.0] {
                let reach = height / flat;
                b += map.coverage_at(0.5 + moon.dir.x as f64 * reach * 0.00006 + wp[0] as f64, 0.5 + moon.dir.z as f64 * reach * 0.00006 + wp[1] as f64, &s.weather);
            }
            let block = smoothstep(0.12, 0.5, (coverage * (b / 3.0)) as f32).max(smoothstep(0.04, 0.35, s.weather.rain as f32));
            moon.shade(1.0 - lerp(0.85, STORM_SUN_BLOCK, blob) * block);
        }
        let (key_dir, key_light) = if elevation_deg > -1.0 { (sun_dir, godot_color_property(sun_color) * energy) } else { (moon.dir, moon.light) };
        // The moonlit sky's fill (moon.rs `MoonFrame::fill`); and the sky itself, its haze, a deep
        // blue under a full moon rather than black.
        let (moon_fill, moon_sky) = (moon.fill, moon.sky);

        Daylight {
            sun_dir,
            sun_color,
            sun_light: godot_color_property(sun_color) * energy,
            ambient: godot_color_property(ambient_color) * ambient_energy + moon_fill,
            ambient_color,
            zenith: zenith + moon_sky,
            horizon: horizon + moon_sky * 1.4,
            haze_near: haze_near + moon_sky * 1.2,
            haze_far: haze_far + moon_sky * 1.2,
            haze_sun,
            fog_density,
            air_extinction,
            exposure: lerp(1.02, 0.92, t.clamp(0.0, 1.0)) * lerp(1.0, NIGHT_EXPOSURE, night) * lerp(1.0, OVERCAST_EXPOSURE, overcast),
            night,
            sky: f,
            moon,
            key_dir,
            key_light,
        }
    }
}

impl Daylight {
    /// The sun's energy alone (Godot's `sun.light_energy`, which underwater.gdshader's shafts
    /// take as `sun_energy`): `sun_light` is the colour as Godot's property hands it times this.
    pub fn sun_energy(&self) -> f32 {
        let c = godot_color_property(self.sun_color).max_element();
        if c > 1e-6 { self.sun_light.max_element() / c } else { 0.0 }
    }

    /// daylight_frame.gd's `_flash_light`: an OmniLight3D with no falloff and no shadow over
    /// the strike, 700 m up, `lightning_bolt x FLASH_ENERGY`. (where, colour times energy), or
    /// none while it is under 0.002.
    pub fn flash_light(&self, eye: Vec3) -> Option<(Vec3, Vec3)> {
        let f = &self.sky;
        (f.lightning > 0.002).then(|| (eye + Vec3::new(f.strike_xz.x, 700.0, f.strike_xz.y), godot_color_property(Vec3::from_array(FLASH_COLOUR)) * (f.lightning * FLASH_ENERGY)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_is_main_gds() {
        assert!(sun_elev_deg(SUNRISE_H).abs() < 1e-4);
        assert!(sun_elev_deg(SUNSET_H).abs() < 1e-3);
        assert!((sun_elev_deg(13.5) - MAX_ELEVATION).abs() < 1e-3, "solar noon is midway");
        assert!((sun_elev_deg(1.5) - MIN_ELEVATION).abs() < 1e-3, "the deepest of the night is at 1:30");
        assert!(elev01(1.5) == 0.0 && elev01(22.0) > 0.2, "elev01 maps through the kept floor");
        let (dusk, deep) = (Daylight::at(22.3), Daylight::at(1.5));
        assert!(luma(deep.zenith) < luma(dusk.zenith) * 0.6, "the night darkens past the twilight");
        assert!((elev01(13.5) - 1.0).abs() < 1e-5);
        let noon = Daylight::at(13.0);
        assert!(noon.sun_dir.y > 0.7 && noon.night == 0.0);
        // 3.9 / PI * 1.625 at full elevation.
        assert!((noon.sun_light.x - 2.017).abs() < 0.03, "{}", noon.sun_light.x);
    }

    /// The sky at solar midnight is the real one over 56 N in late August: Vega 50 degrees up in
    /// the west-south-west, Polaris 56 up in the north, Cassiopeia's Schedar high in the north-east;
    /// the rotation proper (the constellations not mirrored).
    #[test]
    fn the_midnight_sky_is_the_real_one() {
        let noon = (SUNRISE_H + SUNSET_H) * 0.5;
        let world = |rot: Mat3, ra: f32, dec: f32| {
            let (ra, dec) = (ra.to_radians(), dec.to_radians());
            rot.transpose() * Vec3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin())
        };
        let alt = |v: Vec3| v.y.asin().to_degrees();
        let rot = star_rot(noon - 12.0);
        assert!((rot.determinant() - 1.0).abs() < 1e-5);
        // the compass's north is -z, its east +x (see `star_rot`)
        let vega = world(rot, 279.2346, 38.7836);
        assert!((alt(vega) - 50.2).abs() < 1.0 && vega.x < 0.0 && vega.z > 0.0, "Vega {vega}");
        let polaris = world(rot, 37.95, 89.26);
        assert!((alt(polaris) - 56.0).abs() < 1.0 && polaris.z < 0.0, "Polaris {polaris}");
        let schedar = world(rot, 10.127, 56.537);
        assert!(alt(schedar) > 50.0 && schedar.x > 0.0 && schedar.z < 0.0, "Schedar {schedar}");
        // Three hours on, Vega has gone down toward the west.
        let later = world(star_rot(noon - 9.0), 279.2346, 38.7836);
        assert!(alt(later) < alt(vega) && later.x < vega.x, "Vega later {later}");
        // The sun rises in the east, stands in the south at noon, sets in the west.
        let sun = |h: f32| { let a = sun_azimuth(h); Vec3::new(a.sin(), 0.0, a.cos()) };
        assert!(sun(SUNRISE_H).x > 0.5 && sun(noon).z > 0.99 && sun(SUNSET_H).x < -0.5);
    }

    /// The dawn mist's day curve and weather factor against Godot's own numbers: daylight_frame.gd's
    /// lines run headless over this table (hour, rain, overcast -> ls_mist), and its colour rule
    /// over one near haze and sun (`Color.get_luminance` is Rec. 709, as `luma`).
    #[test]
    fn the_dawn_mist_is_daylight_frame_gds() {
        let godot = [
            (0.0, 0.0, 0.0, 0.2253944), (2.0, 0.0, 0.0, 0.6130729), (3.5, 0.0, 0.0, 0.75), (5.75, 0.0, 0.0, 0.75),
            (6.5, 0.0, 0.0, 0.75), (8.0, 0.0, 0.0, 0.375), (9.5, 0.0, 0.0, 0.015), (10.0, 0.0, 0.0, 0.015),
            (13.0, 0.0, 0.0, 0.015), (22.0, 0.0, 0.0, 0.015), (23.5, 0.0, 0.0, 0.1369271), (5.75, 1.0, 0.0, 0.1125),
            (5.75, 0.0, 1.0, 0.1125), (5.75, 0.4, 0.2, 0.495), (7.25, 0.3, 0.6, 0.3100781),
        ];
        for (h, rain, overcast, want) in godot {
            let got = mist_level(h, rain, overcast, None);
            assert!((got - want).abs() < 2e-6, "hour {h} rain {rain} overcast {overcast}: {got} against Godot's {want}");
        }
        assert_eq!(mist_level(13.0, 1.0, 1.0, Some(0.75)), 0.75, "the pin wins over hour and weather");
        let c = mist_color(Vec3::new(0.71, 0.78, 0.86), Vec3::new(1.0, 0.8, 0.55));
        assert!((c - Vec3::new(0.7754850, 0.7826850, 0.7889851)).abs().max_element() < 2e-6, "{c}");
        // Through a whole frame: a clear dawn is the peak, mid-morning the floor.
        assert!((Daylight::at(5.75).sky.mist - 0.75).abs() < 1e-6);
        assert!((Daylight::at(10.0).sky.mist - 0.015).abs() < 1e-6);
    }
}
