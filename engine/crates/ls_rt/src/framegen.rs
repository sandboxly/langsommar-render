//! FRAME GENERATION (phase 85; on the raster and hybrid frames since phase 105) as policy:
//! whether it is offered, the in-between frame's search and its tolerances, when a present is
//! due, when the renderer keeps up with the screen by itself and generation stands aside, and the
//! presents' cadence as the probe measures it. Plain data: `langsommar/src/framegen.rs` makes the
//! textures and binds [`Block`] and [`Motion`], `shaders/fg_motion.wgsl` and `fg_generate.wgsl`
//! read them and the constants of [`prelude`], main.rs presents by [`Pacing`].
//!
//! WHAT IT IS (Godot's framegen.gd, ported by its lessons, PATHTRACER.CLAUDE.md "Frame
//! generation"). One picture BETWEEN every two real ones: the real frame B is rendered, then
//! the window is shown a frame `t` = 0.5 of the way from the last real frame A to B, then B.
//! INTERPOLATED, NOT EXTRAPOLATED: the in-between frame is found from BOTH ends, so a surface
//! that one frame hides (behind a trunk the eye passes, the edge of the screen) is taken from
//! the other; an extrapolation from B alone has no picture for what B hides, and a hole there on
//! every generated frame is exactly the artefact that shows. The price is latency: B is shown
//! half a real frame late (`latency_ms`). Godot measured the motion's worth on its tracer in
//! the fast forest pan: 3.3 levels of difference between the frames along the motion against
//! 10.3 without it.
//!
//! WHAT KNOWS ITS OWN MOTION (phase 105). Built over the path tracer (phase 85, now on the tag
//! `archive/rt-advanced`), whose own motion record covered the wind's plants. On the raster the
//! scene pass's VELOCITY target does that job: the wind's sway of every plant on its near level
//! or within flora.wgsl's `VELOCITY_REACH`, a felled trunk's fall, the skinned animals, the
//! fliers, the lake's sheet. Godot's raster frame generation had camera-only motion, and its
//! crowns flickered in play ("Tree canopies are flickering when moving relative to the camera",
//! 2026-11-12): what has no velocity is moved by the eye alone, so keep a mover writing one.
//!
//! The HUD is never interpolated: it is drawn over every presented frame, real or generated
//! (renderer.rs `fg_show`), from the frame's interface list.

/// Whether the Options offer frame generation on this machine: everywhere but the Steam Deck
/// (the user, 2026-11-27, keeping Godot's rule; the Deck plays native at 25-30 fps and is told by
/// the engine's rt/caps.rs `Machine`). Neither the ray tracing row nor the machine's ray query
/// decides it: it runs over the raster and the hybrid frame alike.
pub fn offered(steam_deck: bool) -> bool {
    !steam_deck
}

/// The in-between frame's place between A (0) and B (1). Presented at even intervals it is the
/// middle (Godot's `t`, measured 0.50 on jupiter's 60 Hz screen).
pub const T_EVEN: f32 = 0.5;

/// Two depths are ONE surface within this share of the distance, plus [`Z_ABS`] metres (Godot's
/// `Z_TOL`: a reprojected point lands between texels, and at a grazing angle neighbours differ).
pub const Z_TOL: f32 = 0.1;
pub const Z_ABS: f32 = 0.02;
/// A search has found its pixel when it lands within this many pixels of it (Godot's
/// `FOUND_PX`).
pub const FOUND_PX: f32 = 1.5;
/// The fixed-point search's steps: which pixel of B is at this spot at time t (Godot's three).
pub const SEARCH_STEPS: u32 = 3;
/// The motion is clamped to this many screens (Godot's `MV_MAX`).
pub const MV_MAX: f32 = 4.0;
/// The bow in the hand (skinned.wgsl's viewmodel) squeezes its depth into the last 0.2 % of
/// reversed Z: past this it is fixed to the screen and has no motion (Godot's `HAND_DEPTH`).
pub const HAND_DEPTH: f32 = 0.998;
/// The sky's depth in metres for the comparisons: as far as anything gets.
pub const SKY_Z: f32 = 1.0e5;

/// What the generation pass writes (`--fgdebug=`): the frame, or one of Godot's four views.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Debug {
    Off = 0,
    /// The motion from B, 40x, blue where B's point was behind A's eye.
    Motion = 1,
    /// Which answer each pixel took: white both frames from B, green B alone, blue A's, red
    /// neither (the cross-fade in place).
    Answer = 2,
    /// The two frames' difference along B's motion, 4x.
    Along = 3,
    /// The same with no motion at all, 4x.
    Still = 4,
}

pub const DEBUGS: [(&str, Debug); 5] = [("off", Debug::Off), ("motion", Debug::Motion), ("answer", Debug::Answer), ("along", Debug::Along), ("still", Debug::Still)];

impl Debug {
    /// `--fgdebug=1..4` as Godot numbered them, or by name.
    pub fn from_flag(v: &str) -> Option<Debug> {
        DEBUGS.iter().find(|d| d.0 == v).map(|d| d.1).or_else(|| v.parse::<usize>().ok().and_then(|i| DEBUGS.get(i)).map(|d| d.1))
    }
}

/// The generation pass's block: 32 bytes (the prelude's `FgBlock`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Block {
    /// [`T_EVEN`], or `--fgt=`.
    pub t: f32,
    pub z_tol: f32,
    pub z_abs: f32,
    pub found_px: f32,
    /// [`Debug`].
    pub debug: u32,
    pub steps: u32,
    pub _pad: [u32; 2],
}

impl Block {
    pub fn of(t: f32, debug: Debug) -> Block {
        Block { t: t.clamp(0.0, 1.0), z_tol: Z_TOL, z_abs: Z_ABS, found_px: FOUND_PX, debug: debug as u32, steps: SEARCH_STEPS, _pad: [0; 2] }
    }
}

/// The motion pass's block: 208 bytes (the prelude's `FgMotion`). The cameras, all of them
/// UNJITTERED, with the matrices in column order: last frame's inverse (A's pixels back into the
/// world), this frame's projection (into B) and its inverse (B's pixels into the world). Clean,
/// not the jittered ones the depth was drawn through, because the pictures are: the temporal
/// resolve leaves B's pixel at its unjittered place, and an offset measured from the jittered one
/// would move every generated frame by this frame's sub-pixel jitter, a different one each frame.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Motion {
    pub inv_vp_prev: [f32; 16],
    pub vp_cur: [f32; 16],
    pub inv_vp_cur: [f32; 16],
    /// x: there is a last frame (A's depth is whole); y: unused (phase 85's path tracer's own
    /// motion); z: the scene pass's velocity is kept this frame.
    pub flags: [f32; 4],
}

/// HOW A PAIR OF FRAMES REACHES THE SCREEN.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pacing {
    /// Vsync: the generated frame and B are presented together and the display's queue shows
    /// them a refresh apart (Godot's measurement: ONLY A VSYNCED QUEUE SHOWS THEM A REFRESH
    /// APART; the two are ready almost together). The render then runs at half the refresh.
    Queue,
    /// No vsync: B's present is HELD until halfway between the generated frame's and the next
    /// one (`due`), with the next real frame's work already queued on the GPU, so the GPU never
    /// idles for the spacing (Godot slept between them, and "the GPU idles for what it gained").
    Midpoint,
}

impl Pacing {
    /// FAILED, do not retry: holding B under vsync when a real frame takes more than 2.5
    /// refreshes (jupiter, ultra at 60 ms on 60 Hz). The queue paired presents 16.7 and 44 ms
    /// apart ("even" 50%); holding made it worse: real 16.4 to 14.7 a second, intervals 0 and
    /// 48 ms, p99 131. A FIFO swapchain shows the generated frame at its vblank, not when the
    /// GPU finishes it, so the hold's clock is wrong; and the hold waits on acquire.
    pub fn of(vsync: bool) -> Pacing {
        if vsync {
            Pacing::Queue
        } else {
            Pacing::Midpoint
        }
    }
}

/// When B is due: `t` of the way from the generated frame's completion to the next one's,
/// which comes a real period after it.
pub fn due(generated_done_s: f64, period_s: f64, t: f32) -> f64 {
    generated_done_s + period_s * (1.0 - t as f64)
}

/// The real frames' period, smoothed (an exponential average over about [`PERIOD_FRAMES`]
/// frames; a single slow frame, a choice landing, moves it a little), in seconds.
pub const PERIOD_FRAMES: f64 = 8.0;
/// A gap longer than this (a hitch, a world loading, a pause) is not a period: it restarts the
/// average.
pub const PERIOD_MAX_S: f64 = 0.25;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Period {
    pub s: Option<f64>,
}

impl Period {
    /// One real frame `dt` seconds after the last.
    pub fn step(&mut self, dt: f64) -> Option<f64> {
        if !(dt > 0.0) || dt > PERIOD_MAX_S {
            self.s = None;
            return None;
        }
        let k = 1.0 / PERIOD_FRAMES;
        self.s = Some(self.s.map_or(dt, |s| s + (dt - s) * k));
        self.s
    }
}

/// THE PAIR of real frames (the last frame A, this frame B) and whether A may be generated from.
/// A is usable only when it was rendered the frame just before B, through the same chain: a
/// frame rendered WITHOUT generation (standing aside, the Options' row off, a probe's own
/// output) writes neither the pair nor the depth and inverse view-projection A is mapped
/// through, so the frame after it has no A (`forget`). Without that, the first generated frame
/// after generation came back blended against a B seconds old, through a stale camera: one
/// visibly wrong frame at every re-entry, and the 0.85/1.0 hysteresis at medium (14.5 ms on a
/// 16.7 ms refresh) could re-enter repeatedly (review of phase 85).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pair {
    /// Which of the two holds B this frame.
    pub cur: usize,
    /// The other holds A: a real frame rendered into the pair the frame before.
    have_a: bool,
    /// This frame rendered B (the next `begin` flips the pair).
    rendered: bool,
}

impl Pair {
    /// The start of a generating frame: last frame's B becomes A when it was rendered into the
    /// pair; `reset` (a cut, the tracer's chain restarted) leaves no A.
    pub fn begin(&mut self, reset: bool) {
        if self.rendered {
            self.cur ^= 1;
            self.have_a = true;
        }
        if reset {
            self.have_a = false;
        }
        self.rendered = false;
    }

    /// B was rendered into the pair this frame (its motion pass ran).
    pub fn rendered(&mut self) {
        self.rendered = true;
    }

    /// A frame without generation (or new textures): nothing in the pair is A any more.
    pub fn forget(&mut self) {
        self.have_a = false;
        self.rendered = false;
    }

    /// The index of A.
    pub fn a(&self) -> usize {
        1 - self.cur
    }

    /// A holds the frame before B.
    pub fn has_a(&self) -> bool {
        self.have_a
    }

    /// An in-between frame can be made this frame: A is there and B was rendered.
    pub fn can_generate(&self) -> bool {
        self.have_a && self.rendered
    }
}

/// STANDING ASIDE (Godot's `_pass`): when the renderer keeps up with the screen by itself, a
/// generated frame only halves the real rate under vsync and adds latency without vsync. Off
/// when the GPU's frame is under [`ASIDE_BELOW`] of the refresh, back on over [`ASIDE_ABOVE`]
/// (the gap keeps a frame that sits on the line from switching every frame).
pub const ASIDE_BELOW: f32 = 0.85;
pub const ASIDE_ABOVE: f32 = 1.0;
/// WHILE GENERATING THE GPU'S FRAME READS HIGH, so the line above is never crossed from that
/// side by a renderer that could keep up: at half the real rate the GPU clocks down, and the
/// frame carries the motion pass (phase 105, the M2 Max at 1600x900: 15 ms alone, 17.8 ms
/// generating, locked at 30 real where it could run 60). FAILED: judging that time against
/// the line alone, however the gap is set — no constant fits every GPU's clocking. So under
/// [`TRIAL_BELOW`] of the refresh it TRIES standing aside: [`TRIAL_SETTLE`] real frames for the
/// clocks and the timer to catch up, then the time judged against [`ASIDE_ABOVE`]. A failed
/// trial shows that many frames unpaced, so the next waits twice as long, from
/// [`TRIAL_WAIT_S`] up to [`TRIAL_WAIT_MAX_S`]; a passed one stays aside and resets the wait.
pub const TRIAL_BELOW: f32 = 1.3;
pub const TRIAL_SETTLE: u32 = 16;
/// The GPU time judged is the median of this many newest timed frames (main.rs `end_frame`); a
/// trial's settle covers it.
pub const JUDGE_FRAMES: usize = 8;
/// A switch outside a trial needs its side of the line held this long: with the median alone,
/// the Mac's hybrid at 1600x900 (13-17 ms by the view) switched 19 times in 80 s, a change of
/// cadence every four seconds. A trial's failure goes back at once.
pub const HOLD_S: f64 = 1.0;
pub const TRIAL_WAIT_S: f64 = 2.0;
pub const TRIAL_WAIT_MAX_S: f64 = 32.0;

/// Whether generation stands aside, and its trials (above).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aside {
    aside: bool,
    /// Frames into a trial, while one runs.
    trial: Option<u32>,
    /// Until the next trial, and the wait after a failed one.
    wait_s: f64,
    backoff_s: f64,
    /// How long the other side of the line has held.
    held_s: f64,
}

impl Default for Aside {
    /// It STARTS aside and comes on only once the GPU misses the refresh.
    fn default() -> Aside {
        Aside { aside: true, trial: None, wait_s: TRIAL_WAIT_S, backoff_s: TRIAL_WAIT_S, held_s: 0.0 }
    }
}

impl Aside {
    pub fn aside(&self) -> bool {
        self.aside
    }

    /// Whether `over` (the other side of the line) has held [`HOLD_S`]; it resets when not.
    fn held(&mut self, over: bool, dt_s: f64) -> bool {
        self.held_s = if over { self.held_s + dt_s } else { 0.0 };
        let held = self.held_s >= HOLD_S;
        if held {
            self.held_s = 0.0;
        }
        held
    }

    /// After a frame: `gpu_ms` the GPU's recent frame without frame generation's own passes (0
    /// when there is no timer: nothing changes), `refresh_ms` the screen's, `dt_s` the frame's.
    pub fn step(&mut self, gpu_ms: f32, refresh_ms: f32, dt_s: f64) {
        if !(gpu_ms > 0.0) || !(refresh_ms > 0.0) {
            return;
        }
        if self.aside {
            if let Some(n) = self.trial {
                if n + 1 < TRIAL_SETTLE {
                    self.trial = Some(n + 1);
                } else if gpu_ms < refresh_ms * ASIDE_ABOVE {
                    self.trial = None;
                    self.backoff_s = TRIAL_WAIT_S;
                    self.wait_s = TRIAL_WAIT_S;
                } else {
                    self.trial = None;
                    self.aside = false;
                    self.backoff_s = (self.backoff_s * 2.0).min(TRIAL_WAIT_MAX_S);
                    self.wait_s = self.backoff_s;
                }
            } else if self.held(gpu_ms >= refresh_ms * ASIDE_ABOVE, dt_s) {
                self.aside = false;
                self.wait_s = self.backoff_s;
            }
        } else if self.held(gpu_ms < refresh_ms * ASIDE_BELOW, dt_s) {
            self.aside = true;
        } else if gpu_ms < refresh_ms * TRIAL_BELOW {
            self.wait_s -= dt_s;
            if self.wait_s <= 0.0 {
                self.aside = true;
                self.trial = Some(0);
                self.held_s = 0.0;
            }
        }
    }
}

/// THE ADDED LATENCY, estimated: what an input waits from the frame it was read in to the
/// screen. Without generation: the frame's render. With it: the render, the generation, and B
/// held for the generated frame's turn (`1 - t` of a real period).
pub fn latency_ms(render_ms: f64, period_ms: f64, gen_ms: f64, t: f32, generating: bool) -> f64 {
    if generating {
        render_ms + gen_ms + period_ms * (1.0 - t as f64)
    } else {
        render_ms
    }
}

/// THE PRESENTS' CADENCE (`--fgstat`): every interval between two presents, as the probe's
/// histogram and percentiles. Even pacing is a narrow peak at half the real period.
#[derive(Clone, Debug, Default)]
pub struct Cadence {
    pub intervals_ms: Vec<f64>,
}

/// The histogram's bins, ms: [0, 2), [2, 4), ... the last open.
pub const BIN_MS: f64 = 2.0;
pub const BINS: usize = 25;

impl Cadence {
    pub fn push(&mut self, ms: f64) {
        self.intervals_ms.push(ms);
    }

    pub fn histogram(&self) -> [u32; BINS] {
        let mut h = [0u32; BINS];
        for &ms in &self.intervals_ms {
            h[((ms / BIN_MS).max(0.0) as usize).min(BINS - 1)] += 1;
        }
        h
    }

    /// The `p`-th percentile (0..1) of the intervals.
    pub fn percentile(&self, p: f64) -> f64 {
        if self.intervals_ms.is_empty() {
            return 0.0;
        }
        let mut v = self.intervals_ms.clone();
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize]
    }

    /// Presents a second over the run.
    pub fn rate(&self) -> f64 {
        let s: f64 = self.intervals_ms.iter().sum();
        if s > 0.0 {
            self.intervals_ms.len() as f64 * 1000.0 / s
        } else {
            0.0
        }
    }

    /// How even the presents are: the share of intervals within `tol` (0.25: a quarter) of the
    /// median.
    pub fn even(&self, tol: f64) -> f64 {
        if self.intervals_ms.is_empty() {
            return 0.0;
        }
        let m = self.percentile(0.5);
        self.intervals_ms.iter().filter(|&&x| (x - m).abs() <= tol * m).count() as f64 / self.intervals_ms.len() as f64
    }
}

/// The prelude's part: the debug views, the hand's depth, the sky's, and the two blocks.
pub fn prelude() -> String {
    let mut s = String::new();
    for (n, d) in DEBUGS {
        s.push_str(&format!("const FG_DEBUG_{}: u32 = {}u;\n", n.to_uppercase(), d as u32));
    }
    for (n, v) in [("FG_HAND_DEPTH", HAND_DEPTH), ("FG_SKY_Z", SKY_Z), ("FG_MV_MAX", MV_MAX)] {
        s.push_str(&format!("const {n}: f32 = {v:?};\n"));
    }
    s.push_str(
        "\n// ls_rt::framegen::Block: 32 bytes.\nstruct FgBlock {\n    t: f32,\n    z_tol: f32,\n    z_abs: f32,\n    found_px: f32,\n    debug: u32,\n    steps: u32,\n    pad0: u32,\n    pad1: u32,\n}\n\n// ls_rt::framegen::Motion: 208 bytes.\nstruct FgMotion {\n    inv_vp_prev: mat4x4f,\n    vp_cur: mat4x4f,\n    inv_vp_cur: mat4x4f,\n    flags: vec4f,\n}\n",
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blocks_are_whole_rows() {
        assert_eq!(std::mem::size_of::<Block>(), 32);
        assert_eq!(std::mem::size_of::<Motion>(), 208);
        assert!(prelude().contains("struct FgBlock") && prelude().contains("struct FgMotion"));
    }

    /// A frame rendered without generation leaves no A: generation coming back (standing aside
    /// ends, the row switched on) waits one frame, and never blends against an old B.
    #[test]
    fn a_frame_without_generation_forgets_a() {
        let mut p = Pair::default();
        p.begin(false);
        p.rendered();
        assert!(!p.can_generate(), "the first frame has no A");
        p.begin(false);
        p.rendered();
        assert!(p.can_generate());
        let b = p.cur;
        // standing aside for a while
        p.forget();
        p.forget();
        p.begin(false);
        assert!(!p.has_a(), "the old B is not A after frames without generation");
        assert_eq!(p.cur, b, "nothing flipped: the pair was not written");
        p.rendered();
        assert!(!p.can_generate());
        p.begin(false);
        p.rendered();
        assert!(p.can_generate(), "one generating frame later A is whole again");
        assert_eq!(p.a(), b, "A is the frame rendered after generation came back");
        p.begin(true);
        p.rendered();
        assert!(!p.can_generate(), "a cut leaves no A");
    }

    /// Offered on every machine but the Steam Deck, whatever the ray tracing row says.
    #[test]
    fn it_is_offered_everywhere_but_the_deck() {
        assert!(offered(false));
        assert!(!offered(true));
    }

    /// Godot's numbering of the debug views, and their names.
    #[test]
    fn the_debug_views_parse() {
        assert_eq!(Debug::from_flag("2"), Some(Debug::Answer));
        assert_eq!(Debug::from_flag("still"), Some(Debug::Still));
        assert_eq!(Debug::from_flag("9"), None);
    }

    /// B is due halfway between the generated frame and the next one.
    #[test]
    fn b_is_due_halfway() {
        assert!((due(10.0, 0.030, 0.5) - 10.015).abs() < 1e-12);
        assert!((due(10.0, 0.030, 0.25) - 10.0225).abs() < 1e-12);
    }

    /// The period follows the real frames, and a hitch restarts it.
    #[test]
    fn the_period_settles_and_a_hitch_restarts_it() {
        let mut p = Period::default();
        for _ in 0..200 {
            p.step(0.028);
        }
        assert!((p.s.unwrap() - 0.028).abs() < 1e-9);
        p.step(0.036);
        assert!(p.s.unwrap() > 0.028 && p.s.unwrap() < 0.030, "one slow frame moves it an eighth");
        assert_eq!(p.step(1.0), None);
        assert_eq!(p.step(0.020), Some(0.020));
    }

    fn run(a: &mut Aside, gpu_ms: f32, frames: u32) {
        for _ in 0..frames {
            a.step(gpu_ms, 1000.0 / 60.0, 1.0 / 30.0);
        }
    }

    /// Under the line it stands aside, over it it generates, and between them it keeps what it
    /// did (60 Hz: 16.7 ms); no timer changes nothing.
    #[test]
    fn it_stands_aside_when_the_renderer_keeps_up() {
        let mut a = Aside::default();
        assert!(a.aside(), "it starts aside");
        run(&mut a, 15.0, 100);
        assert!(a.aside(), "between the lines: as it was");
        run(&mut a, 17.0, 20);
        assert!(a.aside(), "not held a second yet");
        run(&mut a, 17.0, 11);
        assert!(!a.aside());
        run(&mut a, 0.0, 1000);
        assert!(!a.aside(), "no timer: as it was");
        run(&mut a, 10.0, 31);
        assert!(a.aside());
    }

    /// The M2 Max's case: 15 ms alone reads 17.8 generating. A trial finds it keeps up.
    #[test]
    fn a_trial_frees_a_renderer_that_reads_high_while_generating() {
        let mut a = Aside::default();
        run(&mut a, 17.8, 31);
        assert!(!a.aside());
        run(&mut a, 17.8, (TRIAL_WAIT_S * 30.0) as u32 + 1);
        assert!(a.aside(), "the trial began");
        run(&mut a, 15.0, TRIAL_SETTLE);
        run(&mut a, 15.0, 1000);
        assert!(a.aside(), "kept up: it stays aside");
    }

    /// A renderer that cannot keep up fails its trials, each wait twice the last; far over the
    /// line it never tries.
    #[test]
    fn failed_trials_back_off() {
        let mut a = Aside::default();
        run(&mut a, 20.0, 31);
        let mut gaps = vec![];
        for _ in 0..6 {
            let mut n = 0u32;
            while !a.aside() {
                run(&mut a, 20.0, 1);
                n += 1;
            }
            gaps.push(n);
            run(&mut a, 20.0, TRIAL_SETTLE);
            assert!(!a.aside(), "the trial failed");
        }
        // 2, 4, 8, 16, 32, 32 s at 30 real frames a second, give or take the clock's rounding.
        for (g, want) in gaps.iter().zip([60u32, 120, 240, 480, 960, 960]) {
            assert!(g.abs_diff(want) <= 1, "{gaps:?}");
        }
        let mut far = Aside::default();
        run(&mut far, 30.0, 10_000);
        assert!(!far.aside(), "over TRIAL_BELOW: no trials");
    }

    /// The latency: B waits half a real period for the generated frame's turn.
    #[test]
    fn b_waits_half_a_period() {
        assert_eq!(latency_ms(25.0, 33.3, 0.5, 0.5, false), 25.0);
        assert!((latency_ms(25.0, 33.3, 0.5, 0.5, true) - (25.0 + 0.5 + 16.65)).abs() < 1e-9);
    }

    /// The cadence: an even run is one narrow bin, at twice the real rate.
    #[test]
    fn the_cadence_of_an_even_run() {
        let mut c = Cadence::default();
        for i in 0..120 {
            c.push(if i % 2 == 0 { 16.6 } else { 16.8 });
        }
        let h = c.histogram();
        assert_eq!(h[8], 120);
        assert!((c.rate() - 1000.0 / 16.7).abs() < 0.1);
        assert_eq!(c.even(0.25), 1.0);
        c.push(50.0);
        assert_eq!(c.histogram()[BINS - 1], 1);
        assert!(c.percentile(1.0) == 50.0 && c.percentile(0.5) < 17.0);
    }
}
