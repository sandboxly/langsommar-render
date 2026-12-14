//! The storm calendar: `game/weather.gd`, ported line for line (docs/rust-engine.md, phase 28).
//!
//! A storm is a blob painted over the weather map: it forms on the upwind horizon over six
//! game hours, freezes its anchor at the break, and is carried over the island by the same
//! drift that moves every cloud. The deck the sky marches, the shadow it casts, the rain and
//! the thunder all read the same blob. weather.gd's own header has the whole design.
//!
//! THIS IS A STREAM PORT, NOT A HASH. weather.gd rolls its storms and its bolts from two
//! Godot `RandomNumberGenerator`s (PCG32, seeded from the world's seed), and a save carries
//! their states. [`Pcg32`] is Godot's generator to the bit, so the same world and the same
//! save give the same storms, at the same hours, with the same bolts.
//!
//! THE TYPES ARE GODOT'S. A GDScript `float` is an f64; a `Vector2` is two f32s, and Godot
//! does its arithmetic in f32 (a `float` operand is cast to f32 first). Every field and every
//! expression below keeps the type and the order of evaluation weather.gd has, which is what
//! makes `tests/weather.rs` (its golden, what the Godot game's weather.gd did) bit-exact.
//!
//! Also here, because the storm needs them to run: main.gd's cloud clocks ([`CloudClock`]) and
//! the CPU's read of the weather map (`daylight_frame.gd` `_map_coverage_at`, [`WeatherMap`]).

/// Godot 4's `RandomNumberGenerator` (core/math/random_pcg.h over thirdparty/misc/pcg.cpp):
/// PCG32 with Godot's default stream, its float and its bounded draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pcg32 {
    /// `RandomNumberGenerator.state`: what a save carries.
    pub state: u64,
    inc: u64,
}

/// `PCG_DEFAULT_INC_64`, Godot's `RandomPCG::DEFAULT_INC`.
const PCG_DEFAULT_INC: u64 = 1442695040888963407;
/// `RandomPCG::DEFAULT_SEED`, what a generator holds before it is seeded.
const PCG_DEFAULT_SEED: u64 = 12047754176567800795;

impl Default for Pcg32 {
    fn default() -> Pcg32 {
        Pcg32::seeded(PCG_DEFAULT_SEED)
    }
}

impl Pcg32 {
    /// `rng.seed = s` (`pcg32_srandom_r` on Godot's stream).
    pub fn seeded(seed: u64) -> Pcg32 {
        let mut r = Pcg32 { state: 0, inc: (PCG_DEFAULT_INC << 1) | 1 };
        r.next_u32();
        r.state = r.state.wrapping_add(seed);
        r.next_u32();
        r
    }

    /// `pcg32_random_r`: Godot's `randi()`.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// `RandomPCG::randf`: two draws, the first only for the exponent. An f32, which GDScript
    /// hands on as a `float` (f64).
    pub fn randf(&mut self) -> f32 {
        let proto_exp_offset = self.next_u32();
        if proto_exp_offset == 0 {
            return 0.0;
        }
        let significand = (self.next_u32() | 0x8000_0001) as f32;
        // ldexpf by -32 - clz: a power of two, exact.
        let e = -32 - proto_exp_offset.leading_zeros() as i32;
        significand * f32::from_bits(((127 + e) as u32) << 23)
    }

    /// GDScript's GLOBAL `randf()` (`Math::randf`), which is NOT `RandomNumberGenerator.randf`:
    /// ONE draw, over `RANDOM_32BIT_MAX` in float32 (measured 2026-11-18: `seed(n); randf()` is
    /// the first `randi()` over 2^32, and the stream moves on by one draw, not two).
    pub fn global_randf(&mut self) -> f32 {
        self.next_u32() as f32 / u32::MAX as f32
    }

    /// `randf_range(from, to)` (`RandomPCG::random(float, float)`): in float32.
    pub fn randf_range(&mut self, from: f32, to: f32) -> f32 {
        self.randf() * (to - from) + from
    }

    /// `pcg32_boundedrand_r`: a draw in 0..bound without modulo bias.
    fn bounded(&mut self, bound: u32) -> u32 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let r = self.next_u32();
            if r >= threshold {
                return r % bound;
            }
        }
    }

    /// `randi_range(from, to)` (`RandomPCG::random`), both ends included.
    pub fn randi_range(&mut self, from: i64, to: i64) -> i64 {
        if from == to {
            return from;
        }
        self.bounded(((from - to).unsigned_abs() as u32).wrapping_add(1)) as i64 + from.min(to)
    }
}

/// The storm's clock, in game hours: how long the cumulonimbus builds on the horizon, how
/// long the downpour holds, and when the last of it is gone.
pub const FORM_H: f64 = 6.0;
pub const PEAK_H: f64 = 4.0;
pub const END_H: f64 = 9.0;
/// Where it forms: map-uv units upwind of overhead (~5 km, low on the sky).
pub const UPWIND: f64 = 0.3;
pub const GAP_DIE: i64 = 4;
pub const WINDOW_START: f64 = 12.0;
pub const WINDOW_END: f64 = 22.0;
pub const NIGHT_SHARE: f64 = 0.25;
pub const WIND_CALM: f64 = 0.25;
pub const WIND_STORM: f64 = 1.5;
/// The weather map's scale: the sky shader's WEATHER_SCALE, 0.00006 uv a metre.
pub const METRES_PER_UV: f64 = 1.0 / 0.00006;
/// A flash past this is below the horizon's haze.
pub const LIGHTNING_RANGE_M: f64 = 14000.0;

/// GDScript's `fposmod` (Math::fposmod, doubles).
pub fn fposmod(x: f64, y: f64) -> f64 {
    let mut v = x % y;
    if (v < 0.0 && y > 0.0) || (v > 0.0 && y < 0.0) {
        v += y;
    }
    v + 0.0
}

/// GDScript's `smoothstep` (Math::smoothstep, doubles).
pub fn smoothstep(from: f64, to: f64, s: f64) -> f64 {
    if (from - to).abs() < 1e-5 {
        return if from <= to { if s <= from { 0.0 } else { 1.0 } } else if s <= to { 1.0 } else { 0.0 };
    }
    let t = ((s - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// GDScript's `lerpf`.
pub fn lerpf(from: f64, to: f64, w: f64) -> f64 {
    from + (to - from) * w
}

/// `Vector2.length()`, in f32 as Godot computes it.
fn len2(v: [f32; 2]) -> f32 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

/// weather.gd. Field for field; the private ones are its `_`-prefixed.
#[derive(Clone, Debug)]
pub struct Weather {
    pub next_storm_at: f64,
    pub storm_count: i64,
    rng: Pcg32,
    /// Lightning's own stream (weather.gd: "same seed and same frames must throw the same bolts").
    bolt_rng: Pcg32,
    prev_days: f64,
    frozen_anchor: [f32; 2],
    has_anchor: bool,
    /// 0..1 as the storm wall builds on the horizon.
    pub forming: f64,
    /// 0..1 while the storm itself is on.
    pub envelope: f64,
    /// Eased storm mood: the foliage wind.
    pub level: f64,
    /// What the map is painted with right now: max(forming, envelope).
    pub blob: f64,
    pub anchor: [f32; 2],
    pub radius: f64,
    /// 0..1 rain overhead.
    pub rain: f64,
    pub wind_scale: f64,
    /// The flash envelope; `strike` is set on the frame a bolt lands (0 overhead .. 1 at the
    /// edge of hearing), -1 otherwise: the thunder's cue.
    pub flash: f64,
    pub strike: f64,
    /// Where the last bolt struck: metres from the player, and its offset in world x/z.
    pub strike_m: f64,
    pub strike_xz: [f32; 2],
    /// How strongly the last bolt lights the SCENE, 0..1.
    pub flash_near: f64,
    /// Player to storm centre, metres (huge when there is no storm).
    pub storm_m: f64,
    flickers: i64,
    flicker_in: f64,
    flash_amp: f64,
    weather_pos: [f32; 2],
    /// `--storm`: force the storm overhead on the next `update`, against the clock as it
    /// then stands.
    pub force_pending: bool,
}

impl Default for Weather {
    fn default() -> Weather {
        Weather {
            next_storm_at: 0.0,
            storm_count: 0,
            rng: Pcg32::default(),
            bolt_rng: Pcg32::default(),
            prev_days: f64::NAN,
            frozen_anchor: [0.0, 0.0],
            has_anchor: false,
            forming: 0.0,
            envelope: 0.0,
            level: 0.0,
            blob: 0.0,
            anchor: [0.5, 0.5],
            radius: 0.1,
            rain: 0.0,
            wind_scale: WIND_CALM,
            flash: 0.0,
            strike: -1.0,
            strike_m: -1.0,
            strike_xz: [0.0, 0.0],
            flash_near: 0.0,
            storm_m: 1e9,
            flickers: 0,
            flicker_in: 0.0,
            flash_amp: 1.0,
            weather_pos: [0.0, 0.0],
            force_pending: false,
        }
    }
}

/// weather.gd `snapshot()`: what `update`/`update_ground` cannot recompute. The RNG states
/// travel as STRINGS in the save (a JSON number drops bits above 2^53); the caller writes
/// these fields under weather.gd's own keys.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub next_storm_at: f64,
    pub storm_count: i64,
    pub prev_days: f64,
    pub anchor: [f32; 2],
    pub has_anchor: bool,
    pub level: f64,
    pub rain: f64,
    pub flash: f64,
    pub flickers: i64,
    pub flicker_in: f64,
    pub flash_amp: f64,
    pub flash_near: f64,
    pub strike_xz: [f32; 2],
    /// `str(_rng.state)`: Godot's int is signed, so a state over 2^63 is written negative.
    pub rng: i64,
    pub bolt: i64,
}

impl Weather {
    /// weather.gd `setup`.
    pub fn new(seed_value: i64) -> Weather {
        Weather {
            rng: Pcg32::seeded(((seed_value ^ 0x570a2b) & 0xffff_ffff) as u64),
            bolt_rng: Pcg32::seeded(((seed_value ^ 0xb0175) & 0xffff_ffff) as u64),
            ..Default::default()
        }
    }

    /// The two generators' states (main and bolt), as a probe prints them.
    pub fn rng_states(&self) -> (u64, u64) {
        (self.rng.state, self.bolt_rng.state)
    }

    /// Roll the next storm: the first breaks after 1d4 days, thereafter every 1d4+1 days, at
    /// a gaussian hour in the afternoon-to-evening window; one in four at night.
    pub fn roll_next(&mut self) {
        let gap = (if self.storm_count == 0 { 1 } else { 2 }) + self.rng.randi_range(0, GAP_DIE - 1);
        let day = self.next_storm_at.floor() as i64 + gap;
        let r1 = self.rng.randf() as f64;
        let r2 = self.rng.randf() as f64;
        let gauss = (r1 + r2 + self.rng.randf() as f64 - 1.5) * 1.3;
        let mut hour = (17.0 + gauss * 2.0).clamp(WINDOW_START, WINDOW_END);
        // The night roll reuses the far digits of draws already made (weather.gd).
        if fposmod(r1 * 97.0, 1.0) < NIGHT_SHARE {
            hour = 23.5 + fposmod(r2 * 53.0, 1.0) * 4.0;
        }
        self.next_storm_at = day as f64 + hour / 24.0;
        self.storm_count += 1;
        self.has_anchor = false;
    }

    /// Console/CLI lever: pull the next storm to half a game-hour from now.
    pub fn force(&mut self) -> &'static str {
        self.next_storm_at = self.prev_days + 0.5 / 24.0;
        self.has_anchor = false;
        "storm called in — it breaks within the half hour"
    }

    /// Debug lever: put the core DIRECTLY overhead, two hours into its peak.
    pub fn force_overhead(&mut self, now_days: f64, weather_pos: [f32; 2]) {
        self.next_storm_at = now_days - 2.0 / 24.0;
        self.frozen_anchor = [0.5 + weather_pos[0], 0.5 + weather_pos[1]];
        self.has_anchor = true;
        self.prev_days = now_days;
    }

    /// `--stormsoon=<h>` (probes.gd): the calendar's next storm breaks h hours from now.
    pub fn storm_soon(&mut self, total_days: f64, hours: f64) {
        self.next_storm_at = total_days + hours / 24.0;
    }

    pub fn describe(&self) -> String {
        let eta = (self.next_storm_at - self.prev_days) * 24.0;
        if self.envelope > 0.0 {
            return format!("storm overhead — rain {:.2}, wind level {:.2}, blob {:.2}", self.rain, self.level, self.blob);
        }
        if self.forming > 0.0 {
            return format!("storm forming on the horizon, breaks in {eta:.1}h");
        }
        format!("next storm in {eta:.1}h (day {})", self.next_storm_at.floor() as i64)
    }

    /// The blob's contribution at a point in weather-map uv space: x the coverage floor, y how
    /// far the type is dragged towards cumulonimbus.
    pub fn blob_at(&self, uv: [f32; 2]) -> [f32; 2] {
        if self.blob <= 0.002 {
            return [0.0, 0.0];
        }
        let mut d = [fposmod(uv[0] as f64, 1.0) as f32 - self.anchor[0], fposmod(uv[1] as f64, 1.0) as f32 - self.anchor[1]];
        d[0] = (d[0] as f64 - (d[0] as f64).round()) as f32;
        d[1] = (d[1] as f64 - (d[1] as f64).round()) as f32;
        let fall = 1.0 - (d[0] * d[0] + d[1] * d[1]) as f64 / (self.radius * self.radius);
        if fall <= 0.0 {
            return [0.0, 0.0];
        }
        let w = self.blob * fall * fall;
        [w as f32, (w * 1.8).min(1.0) as f32]
    }

    /// weather.gd `update`: the calendar against the clock. `wind_dir_n` the normalised wind
    /// in map-uv space; `weather_pos` the drift the map has accumulated.
    pub fn update(&mut self, dt: f64, total_days: f64, wind_dir_n: [f32; 2], weather_pos: [f32; 2]) {
        if self.force_pending {
            self.force_pending = false;
            self.force_overhead(total_days, weather_pos);
        }
        if self.next_storm_at == 0.0 {
            self.roll_next();
        }
        while total_days > self.next_storm_at + END_H / 24.0 {
            self.roll_next();
        }
        let hours_to_break = (self.next_storm_at - total_days) * 24.0;
        self.forming = if hours_to_break > 0.0 && hours_to_break < FORM_H { 1.0 - hours_to_break / FORM_H } else { 0.0 };
        let since = -hours_to_break;
        self.envelope = if since >= 0.0 {
            if since < PEAK_H { 1.0 } else { 1.0 - smoothstep(PEAK_H, END_H, since) }
        } else {
            0.0
        };
        self.blob = self.forming.max(self.envelope);
        let up = UPWIND as f32;
        let live = [0.5 + wind_dir_n[0] * up + weather_pos[0], 0.5 + wind_dir_n[1] * up + weather_pos[1]];
        if since >= 0.0 && !self.has_anchor {
            self.frozen_anchor = live;
            self.has_anchor = true;
        }
        let a = if self.has_anchor { self.frozen_anchor } else { live };
        self.anchor = [fposmod(a[0] as f64, 1.0) as f32, fposmod(a[1] as f64, 1.0) as f32];
        self.radius = 0.1 + 0.16 * self.blob;
        self.level += ((self.forming * 0.5).max(self.envelope) - self.level) * (1.0 - 0.5f64.powf(dt / 5.0));
        self.wind_scale = WIND_CALM + (WIND_STORM - WIND_CALM) * self.level;
        self.weather_pos = weather_pos;
        self.prev_days = total_days;
    }

    /// weather.gd `update_ground`: what the storm does on the ground. `overhead` is the map's
    /// own coverage where the player stands, blob included ([`WeatherMap::coverage_at`]).
    pub fn update_ground(&mut self, dt: f64, overhead: f64) {
        let wet = smoothstep(0.42, 0.78, overhead);
        let target = self.envelope * (0.25 * wet + 0.75 * wet * wet);
        if target > self.rain {
            // The rain arrives in three beats: drops, drizzle, downpour.
            self.rain = target.min(self.rain + dt * (0.003 + 0.03 * self.rain + 0.35 * self.rain * self.rain));
        } else {
            self.rain += (target - self.rain) * (1.0 - 0.5f64.powf(dt / 2.0));
        }

        self.strike = -1.0;
        self.strike_m = -1.0;
        // Where the cell is: its anchor against the player's own spot on the map, wrapped, in metres.
        let rel0 = [self.anchor[0] - (0.5 + self.weather_pos[0]), self.anchor[1] - (0.5 + self.weather_pos[1])];
        let m = METRES_PER_UV as f32;
        let rel = [
            (fposmod(rel0[0] as f64 + 0.5, 1.0) - 0.5) as f32 * m,
            (fposmod(rel0[1] as f64 + 0.5, 1.0) - 0.5) as f32 * m,
        ];
        self.storm_m = if self.blob > 0.002 { len2(rel) as f64 } else { 1e9 };
        let live = smoothstep(0.3, 0.9, self.forming).max(self.envelope);
        let closing = 1.0 - smoothstep(1500.0, LIGHTNING_RANGE_M, self.storm_m);
        let rate = live * lerpf(1.0 / 16.0, 1.0 / 3.0, closing) * (if self.storm_m < LIGHTNING_RANGE_M + self.radius * METRES_PER_UV { 1.0 } else { 0.0 });
        if rate > 0.0 && (self.bolt_rng.randf() as f64) < dt * rate {
            let r = self.radius * METRES_PER_UV * 0.45 * (self.bolt_rng.randf() as f64).sqrt();
            let a = self.bolt_rng.randf() as f64 * std::f64::consts::TAU;
            let (c, s, rf) = (a.cos() as f32, a.sin() as f32, r as f32);
            self.strike_xz = [rel[0] + c * rf, rel[1] + s * rf];
            self.strike_m = (len2(self.strike_xz) as f64).max(120.0);
            self.strike = (self.strike_m / LIGHTNING_RANGE_M).clamp(0.0, 1.0);
            // A far flash is a glow in its own clouds; a near one is white.
            self.flash_amp = lerpf(0.3, 1.0, 1.0 - smoothstep(700.0, 9000.0, self.strike_m));
            self.flash_near = 1.0 - smoothstep(400.0, 6000.0, self.strike_m);
            self.flash = self.flash_amp;
            self.flickers = if (self.bolt_rng.randf() as f64) < 0.55 { 1 + (self.bolt_rng.next_u32() % 2) as i64 } else { 0 };
            self.flicker_in = 0.06 + self.bolt_rng.randf() as f64 * 0.09;
        }
        // Fast decay, long tail.
        self.flash = (self.flash - dt * 2.6).max(0.0);
        if self.flickers > 0 {
            self.flicker_in -= dt;
            if self.flicker_in <= 0.0 {
                self.flash = self.flash.max(self.flash_amp * (0.55 + self.bolt_rng.randf() as f64 * 0.45));
                self.flickers -= 1;
                self.flicker_in = 0.05 + self.bolt_rng.randf() as f64 * 0.1;
            }
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            next_storm_at: self.next_storm_at,
            storm_count: self.storm_count,
            prev_days: if self.prev_days.is_nan() { 0.0 } else { self.prev_days },
            anchor: self.frozen_anchor,
            has_anchor: self.has_anchor,
            level: self.level,
            rain: self.rain,
            flash: self.flash,
            flickers: self.flickers,
            flicker_in: self.flicker_in,
            flash_amp: self.flash_amp,
            flash_near: self.flash_near,
            strike_xz: self.strike_xz,
            rng: self.rng.state as i64,
            bolt: self.bolt_rng.state as i64,
        }
    }

    /// weather.gd `restore`. The caller supplies weather.gd's defaults for keys a save lacks
    /// (see the engine's game.rs): every field here is what the dictionary held.
    pub fn restore(&mut self, s: &Snapshot) {
        self.next_storm_at = s.next_storm_at;
        self.storm_count = s.storm_count;
        self.prev_days = s.prev_days;
        self.frozen_anchor = s.anchor;
        self.has_anchor = s.has_anchor;
        self.level = s.level;
        self.rain = s.rain;
        self.flash = s.flash;
        self.flickers = s.flickers;
        self.flicker_in = s.flicker_in;
        self.flash_amp = s.flash_amp;
        self.flash_near = s.flash_near;
        self.strike_xz = s.strike_xz;
        self.strike = -1.0;
        self.strike_m = -1.0;
        self.rng.state = s.rng as u64;
        self.bolt_rng.state = s.bolt as u64;
    }
}

/// main.gd's cloud clocks: "drift integrated, never recomputed from t x wind". Not saved (a
/// boot starts them where main.gd declares them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudClock {
    pub time: f64,
    pub weather_pos: [f32; 2],
    pub noise_drift: [f32; 2],
}

/// daylight_frame.gd: `wind_speed` and `wind_dir`, which never change.
pub const WIND_DIR: [f32; 2] = [1.0, 0.0];

impl Default for CloudClock {
    fn default() -> CloudClock {
        CloudClock { time: 0.0, weather_pos: [0.31, 0.17], noise_drift: [310.0, 170.0] }
    }
}

impl CloudClock {
    /// One step of the world's dt (main.gd `_process`), in Vector2's f32 as Godot does it:
    /// `wdir * 1.2 * 0.001 * _world_dt`, left to right.
    pub fn advance(&mut self, world_dt: f64) {
        self.time += world_dt;
        let w = world_dt as f32;
        for i in 0..2 {
            self.weather_pos[i] += WIND_DIR[i] * 1.2f32 * 0.001f32 * w;
            self.noise_drift[i] += WIND_DIR[i] * 1.2f32 * 12.0f32 * w;
        }
    }
}

/// The weather map (`game/data/clouds.bin`'s `weather` block): RGBA8, `n` x `n`. Its blue
/// channel is the coverage the sky marches, the rain reads and the ground's dapple casts.
#[derive(Clone, Debug)]
pub struct WeatherMap {
    pub n: usize,
    pub rgba: Vec<u8>,
}

impl WeatherMap {
    /// daylight_frame.gd `_map_coverage_at`: bilinear blue, the storm riding on top of it.
    pub fn coverage_at(&self, u: f64, v: f64, weather: &Weather) -> f64 {
        let storm = weather.blob_at([u as f32, v as f32])[0] as f64;
        let n = self.n;
        let x = fposmod(u, 1.0) * (n - 1) as f64;
        let y = fposmod(v, 1.0) * (n - 1) as f64;
        let (ix, iy) = (x as usize, y as usize);
        let (fx, fy) = (x - ix as f64, y - iy as f64);
        let b = |i: usize, j: usize| self.rgba[(j * n + i) * 4 + 2] as f64 / 255.0;
        let (ix1, iy1) = ((ix + 1).min(n - 1), (iy + 1).min(n - 1));
        let (b00, b10, b01, b11) = (b(ix, iy), b(ix1, iy), b(ix, iy1), b(ix1, iy1));
        lerpf(lerpf(b00, b10, fx), lerpf(b01, b11, fx), fy).max(storm)
    }
}

/// `game/data/clouds.bin` (gfx_settings.gd `_load_cloud_textures`): a little-endian u32 header
/// length, a JSON header, then the blob. Two cubes of RGBA8 noise (`worl`, `perl`, n^3 each)
/// and the weather map.
#[derive(Clone, Debug)]
pub struct CloudsBin {
    pub worl: (usize, Vec<u8>),
    pub perl: (usize, Vec<u8>),
    pub weather: WeatherMap,
}

impl CloudsBin {
    pub fn parse(bytes: &[u8]) -> Result<CloudsBin, String> {
        let hl = u32::from_le_bytes(bytes.get(0..4).ok_or("short")?.try_into().unwrap()) as usize;
        let head = std::str::from_utf8(bytes.get(4..4 + hl).ok_or("short header")?).map_err(|e| e.to_string())?;
        let blob = &bytes[4 + hl..];
        // The header is three small objects of integers: read them without a JSON crate.
        let num = |block: &str, key: &str| -> Result<usize, String> {
            let b = head.find(&format!("\"{block}\"")).ok_or(format!("no {block}"))?;
            let rest = &head[b..];
            let k = rest.find(&format!("\"{key}\"")).ok_or(format!("no {block}.{key}"))?;
            let after = rest[k + key.len() + 2..].trim_start_matches([' ', ':']);
            let end = after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len());
            after[..end].parse().map_err(|e| format!("{block}.{key}: {e}"))
        };
        let cube = |key: &str| -> Result<(usize, Vec<u8>), String> {
            let (n, off) = (num(key, "n")?, num(key, "offset")?);
            Ok((n, blob.get(off..off + n * n * n * 4).ok_or(format!("{key} past the end"))?.to_vec()))
        };
        let (wn, woff) = (num("weather", "w")?, num("weather", "offset")?);
        Ok(CloudsBin {
            worl: cube("worl")?,
            perl: cube("perl")?,
            weather: WeatherMap { n: wn, rgba: blob.get(woff..woff + wn * wn * 4).ok_or("weather past the end")?.to_vec() },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_generator_is_pcg32_with_godots_stream() {
        // PCG32's reference (pcg32-demo, seed 42, stream 54) checks the core; Godot's stream
        // and float are checked against the Godot game in tests/weather.rs.
        let mut r = Pcg32 { state: 0, inc: (54u64 << 1) | 1 };
        r.next_u32();
        r.state = r.state.wrapping_add(42);
        r.next_u32();
        let got: Vec<u32> = (0..6).map(|_| r.next_u32()).collect();
        assert_eq!(got, [0xa15c02b7, 0x7b47f409, 0xba1d3330, 0x83d2f293, 0xbfa4784b, 0xcbed606e]);
    }

    #[test]
    fn a_storm_runs_its_course() {
        let mut w = Weather::new(577749403);
        w.update(0.016, 13.0 / 24.0, WIND_DIR, [0.31, 0.17]);
        assert!(w.next_storm_at > 1.0 && w.next_storm_at < 6.0, "{}", w.next_storm_at);
        let at = w.next_storm_at;
        w.update(0.016, at - 3.0 / 24.0, WIND_DIR, [0.31, 0.17]);
        assert!((w.forming - 0.5).abs() < 1e-9 && w.envelope == 0.0);
        w.update(0.016, at + 1.0 / 24.0, WIND_DIR, [0.31, 0.17]);
        assert!(w.envelope == 1.0 && w.blob == 1.0);
        w.update(0.016, at + 10.0 / 24.0, WIND_DIR, [0.31, 0.17]);
        assert!(w.next_storm_at > at, "the next one is rolled once this one is over");
    }
}
