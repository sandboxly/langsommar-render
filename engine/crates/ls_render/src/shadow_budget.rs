//! The traced sun shadow's resolution, governed by what it costs (2026-11-20, the user after a
//! play test on jupiter: "Wading through the reeds still cuts FPS by a factor of roughly 4").
//!
//! WHAT WAS MEASURED (docs/rust-engine.md, phase 78c, "Reeds, the loading screen and a world that loads
//! while the window lives"; R9700, 2560x1440, the Options at their top, Greyhawk at 13:00):
//! standing in the island's densest reed cell (108 clumps in 4x4 m, `--pos=21.6,1.4,-87.6`)
//! the hybrid mode's `rt shadow` pass takes 11.0 ms against 1.5 at the shore and 6.6 in the
//! spruce forest; the frame 22.5 ms against 10.5 (the raster's 8.9 in the same bed: the raster
//! is not what explodes). Every pixel there is a blade a metre from the eye, and its ray toward
//! the sun threads the bed: the cost is the WALK of the structures, not the alpha cut. FAILED
//! there, each measured: every alpha card taken as opaque (-0.6 ms), a budget of 8 or 24 passed
//! cards a ray (nothing), the rays forced opaque (nothing), the WIND tier built for trace
//! (nothing), the tiers asked in the reverse order (nothing); the reeds held by the wind left
//! out of the light's rays (-7.5 ms, and their shadows with them), half of them (-3 ms). Half
//! the shadow's resolution per axis: 3.1 ms.
//!
//! SO THE SCALE FOLLOWS THE COST. A machine that traces every pixel steps the shadow's target
//! down a rung when the pass has cost more than [`BUDGET_MS`] (the median of [`SAMPLES`]
//! frames), and back up when the rung above is predicted (the cost goes with the texels) to fit
//! in [`UP_SHARE`] of it; a change is followed by [`HOLD`] frames of no change (the timer reads
//! a frame or three late, and new textures restart the history). At 2560x1440 the shore and the
//! forest never leave the full scale; inside the bed the shadow is traced at 0.71 and the
//! history's R2 walk fills each texel's area in a few frames. At 3840x2160 (the R9700's target)
//! the spruce forest's pass is 12.0 ms and it steps to 0.71 too (6.4 ms, the frame 22.4 -> 16.6);
//! the shore (2.1 ms) stays full. Since 2026-12-11 every machine takes the cascades in hybrid
//! (ls_rt shadow.rs `HYBRID_SUN`), so the governor acts only on a probe's traced shadow, and `--rtshadowscale=` or
//! `--rthard=` pins the scale (the hard experiment must never leave 1.0).
//!
//! This sits OUTSIDE rt/ on purpose (the tracer is another workflow's that day): the renderer
//! asks it each frame and, when the rung moves, hands the tracer a shadow at the new scale
//! through rt's own constructor, as the Options' row does.

/// The rungs, as fractions of the machine's scale per axis: full, half the texels, a quarter.
pub const RUNGS: [f32; 3] = [1.0, std::f32::consts::FRAC_1_SQRT_2, 0.5];

/// What the pass may cost (ms, its GPU span) before the scale steps down. Above the spruce
/// forest's on the R9700 (6.6 ms its median, frames of 8 and 9 among them), so only a pose like
/// the reed bed's moves it. FAILED at 8: the forest stepped down too.
pub const BUDGET_MS: f32 = 10.0;

/// The rung above is taken when its predicted cost is under this share of the budget (the
/// hysteresis: a pose on the edge does not flip every second). FAILED at 0.75 (of a budget of
/// 8): the forest stepped down in its first frames, while the structures were still being built,
/// and never came back; at 0.95 a forest that stepped down (4.6 ms at the next rung, 9.2
/// predicted) comes back and the reed bed (5.8 there, 11.6 predicted) stays.
pub const UP_SHARE: f32 = 0.95;

/// Frames of timings a decision looks at (their median), and frames of no change after one.
pub const SAMPLES: usize = 15;
pub const HOLD: u32 = 30;
/// Frames before the first decision: the first frames of a world build the structures and
/// trace with no history, and cost what no later frame does.
pub const WARMUP: u32 = 60;

/// The governor's state between frames.
#[derive(Clone, Debug)]
pub struct Governor {
    rung: usize,
    hold: u32,
    seen: Vec<f32>,
}

impl Default for Governor {
    fn default() -> Governor {
        Governor { rung: 0, hold: WARMUP, seen: Vec::new() }
    }
}

impl Governor {
    /// The fraction of the machine's scale to trace at now.
    pub fn factor(&self) -> f32 {
        RUNGS[self.rung]
    }

    /// Back to the full scale (the tracer's shadow was made again by the Options).
    pub fn reset(&mut self) {
        *self = Governor::default();
    }

    /// Last frame's cost of the pass, if the timer had it; true when the factor changed.
    pub fn step(&mut self, ms: Option<f32>) -> bool {
        if self.hold > 0 {
            self.hold -= 1;
            return false;
        }
        let Some(ms) = ms.filter(|m| m.is_finite() && *m > 0.0) else { return false };
        self.seen.push(ms);
        if self.seen.len() < SAMPLES {
            return false;
        }
        let mut s = std::mem::take(&mut self.seen);
        s.sort_by(f32::total_cmp);
        let median = s[s.len() / 2];
        let before = self.rung;
        if median > BUDGET_MS && self.rung + 1 < RUNGS.len() {
            self.rung += 1;
        } else if self.rung > 0 {
            let up = RUNGS[self.rung - 1] / RUNGS[self.rung];
            if median * up * up < BUDGET_MS * UP_SHARE {
                self.rung -= 1;
            }
        }
        if self.rung != before {
            self.hold = HOLD;
        }
        self.rung != before
    }
}

/// The newest GPU timing of a pass the profiler holds (ms): the timer's readback arrives a frame
/// or three after the frame it measured. None on a device without timestamp queries.
pub fn last_gpu_ms(name: &str) -> Option<f32> {
    ls_prof::with_history(|h| h.iter().rev().take(8).find_map(|f| f.gpu.iter().find(|s| s.name == name).map(|s| (s.end - s.start) as f32 * 1e-6)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(g: &mut Governor, ms: f32, frames: usize) -> usize {
        (0..frames).filter(|_| g.step(Some(ms))).count()
    }

    fn warm() -> Governor {
        let mut g = Governor::default();
        assert_eq!(run(&mut g, 50.0, WARMUP as usize), 0, "the first frames decide nothing");
        g
    }

    /// A pose that stepped down and costs under the budget at full comes back (the forest).
    #[test]
    fn the_forest_comes_back() {
        let mut g = warm();
        assert_eq!(run(&mut g, 11.0, SAMPLES), 1);
        assert_eq!(run(&mut g, 4.6, HOLD as usize + SAMPLES), 1);
        assert_eq!(g.factor(), 1.0);
        assert_eq!(run(&mut g, 6.6, 600), 0);
    }

    /// The shore (1.5 ms) and the forest (6.6, frames of 9) never leave the full scale.
    #[test]
    fn cheap_poses_stay_full() {
        let mut g = warm();
        assert_eq!(run(&mut g, 1.5, 600) + run(&mut g, 6.6, 600) + run(&mut g, 9.0, 600), 0);
        assert_eq!(g.factor(), 1.0);
    }

    /// The reed bed (11 ms at full) steps to the next rung, where it costs about half, and stays;
    /// leaving it (0.8 ms there) goes back to full.
    #[test]
    fn the_reed_bed_steps_down_and_back() {
        let mut g = warm();
        assert_eq!(run(&mut g, 11.0, SAMPLES), 1);
        assert_eq!(g.factor(), RUNGS[1]);
        assert_eq!(run(&mut g, 5.8, 600), 0, "half the texels fit: no flipping back and forth");
        assert_eq!(run(&mut g, 0.8, HOLD as usize + SAMPLES), 1);
        assert_eq!(g.factor(), 1.0);
    }

    /// One slow frame is not a decision (the median), a missing timing is no sample, and a
    /// change holds still while the timer catches up.
    #[test]
    fn a_spike_is_not_a_decision() {
        let mut g = warm();
        for i in 0..SAMPLES * 4 {
            g.step(Some(if i % 5 == 0 { 40.0 } else { 2.0 }));
            g.step(None);
        }
        assert_eq!(g.factor(), 1.0);
        assert_eq!(run(&mut g, 30.0, SAMPLES), 1);
        assert_eq!(run(&mut g, 30.0, HOLD as usize), 0, "held");
        assert_eq!(run(&mut g, 30.0, SAMPLES), 1);
        assert_eq!(g.factor(), *RUNGS.last().unwrap());
        assert_eq!(run(&mut g, 30.0, 300), 0, "the last rung is the floor");
    }
}
