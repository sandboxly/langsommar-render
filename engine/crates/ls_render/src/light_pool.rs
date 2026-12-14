//! THE FRAME'S POINT LIGHTS, CHOSEN WITHOUT A POP (2026-12-08). The frame has a few point-light
//! slots (renderer.rs `Globals::points`); a world often has more lights than that (a torch in
//! hand, a campfire, a burning smelter's two, the candles' bulbs). They were the nearest few to the
//! eye, cut hard: the user, walking from Storberga's house toward his fire, "the candle light in
//! the house ... suddenly snaps off" when the fire took the candles' slot.
//!
//! Now a light ENTERS and LEAVES by fading (`FADE_S`), a light already in keeps its slot unless
//! another is clearly better placed (`STAY`), and one that goes out (a candle snuffed, a fire
//! spent) fades from its last look. Better placed means nearer the edge of its reach: the eye
//! inside a light's reach first, then by how far outside (a bright fire 20 m off before a lone
//! candle 15 m off). The light in hand (`Cast::Moving`) always has a slot, first.
//!
//! A light whose reach misses the view (`reaches_view`: the camera's frustum, or its mirror in the
//! lake's) takes no slot at all: every slot filled costs every lit pixel whether or not the light
//! reaches it (MEASURED: a candle 40 m behind the camera cost the candle room +0.32 ms on high).
//! It lights nothing on screen, so it goes and comes back WHOLE, unseen; only lights competing for
//! the slots in view fade.

use crate::lamp_shadow::Cast;
use crate::renderer::Light;
use glam::{Mat4, Vec3};

/// Seconds a light takes to come in or go out.
pub const FADE_S: f32 = 0.35;
/// The same light as last frame: within this (m). A still light's bulb never moves (the fires',
/// the furnaces', the candles' shared bulbs stand still); one that moved further is another
/// light (candles lit or snuffed move their group's middle), and the two cross-fade.
pub const MATCH: f32 = 0.3;
/// A light in the pool keeps its slot against one better placed by less than this (m, or
/// `STAY_SHARE` of its distance, whichever is more): two lights about as far do not trade.
pub const STAY: f32 = 2.0;
pub const STAY_SHARE: f32 = 0.15;
/// Metres added to a light's reach for the view test: the temporal history and the jitter see a
/// little past the frustum's edge.
pub const VIEW_MARGIN: f32 = 0.5;

/// Whether a light's reach (a sphere) touches the view of `view_proj` (reverse-Z, no far plane),
/// or, with `mirror_y`, its mirror image in a water plane at that height (the lake's reflection).
pub fn reaches_view(view_proj: Mat4, mirror_y: Option<f32>, l: &Light) -> bool {
    if l.cast == Cast::Moving {
        return true;
    }
    let planes = crate::renderer::frustum_planes(view_proj);
    let r = l.range + VIEW_MARGIN;
    let inside = |p: Vec3| planes.iter().all(|pl| pl.truncate().dot(p) + pl.w >= -r * pl.truncate().length());
    inside(l.pos) || mirror_y.is_some_and(|y| inside(Vec3::new(l.pos.x, 2.0 * y - l.pos.y, l.pos.z)))
}

struct Kept {
    light: Light,
    weight: f32,
    want: bool,
}

#[derive(Default)]
pub struct LightPool {
    kept: Vec<Kept>,
    /// Chosen at least once: the first frame takes its lights at once (a shot, a load).
    warm: bool,
    /// Last frame's lights out of view: one coming into view comes in whole.
    hidden: Vec<Vec3>,
}

/// How well placed a light is for the eye (less is better).
fn score(l: &Light, eye: Vec3) -> f32 {
    if l.cast == Cast::Moving {
        return f32::NEG_INFINITY;
    }
    l.pos.distance(eye) - l.range
}

impl LightPool {
    /// At most `slots` of `candidates` for this frame, each faded by how far in it is (its
    /// colour scaled), the light in hand first. `dt`: seconds since the last frame. `seen`:
    /// whether a light's reach touches the view (`reaches_view`); one that does not takes no slot.
    pub fn choose(&mut self, dt: f32, eye: Vec3, candidates: &[Light], slots: usize, seen: impl Fn(&Light) -> bool) -> Vec<Light> {
        let visible: Vec<bool> = candidates.iter().map(&seen).collect();
        // last frame's lights, found again (or gone: they fade from their last look)
        let mut taken = vec![false; candidates.len()];
        let mut found = vec![None; self.kept.len()];
        for (k, kept) in self.kept.iter_mut().enumerate() {
            let held = kept.light.cast == Cast::Moving;
            let best = (0..candidates.len())
                .filter(|&i| !taken[i] && (candidates[i].cast == Cast::Moving) == held)
                .map(|i| (i, candidates[i].pos.distance(kept.light.pos)))
                .filter(|&(_, d)| held || d <= MATCH)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((i, _)) = best {
                taken[i] = true;
                found[k] = Some(i);
                kept.light = candidates[i];
            }
        }
        // a light gone out of view goes at once: it lights nothing on screen
        let mut k = 0;
        self.kept.retain(|_| {
            let keep = found[k].is_none_or(|i| visible[i]);
            k += 1;
            keep
        });
        found.retain(|f| f.is_none_or(|i| visible[i]));
        // the wanted: the best placed in view, those already in favoured by STAY
        let kept_of: Vec<Option<usize>> = (0..candidates.len()).map(|i| found.iter().position(|f| *f == Some(i))).collect();
        let mut order: Vec<(usize, f32)> = candidates
            .iter()
            .enumerate()
            .filter(|(i, _)| visible[*i])
            .map(|(i, l)| {
                let s = score(l, eye);
                (i, if kept_of[i].is_some() { s - STAY.max(STAY_SHARE * l.pos.distance(eye)) } else { s })
            })
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let wanted: Vec<usize> = order.iter().take(slots).map(|o| o.0).collect();
        for (k, kept) in self.kept.iter_mut().enumerate() {
            kept.want = found[k].is_some_and(|i| wanted.contains(&i));
        }
        // newcomers, best first, while a slot is free (one still fading out holds its slot)
        let start = if self.warm { 0.0 } else { 1.0 };
        for &i in &wanted {
            if kept_of[i].is_some() {
                continue;
            }
            let busy = self.kept.iter().filter(|k| k.weight > 0.0 || k.want).count();
            if busy >= slots {
                // the light in hand does not wait for a fade: the worst placed goes at once
                if candidates[i].cast != Cast::Moving {
                    continue;
                }
                if let Some(w) = self.kept.iter().enumerate().filter(|(_, k)| k.light.cast != Cast::Moving).max_by(|a, b| score(&a.1.light, eye).total_cmp(&score(&b.1.light, eye))).map(|(w, _)| w) {
                    self.kept.remove(w);
                }
            }
            let unseen = self.hidden.iter().any(|h| h.distance(candidates[i].pos) <= MATCH);
            self.kept.push(Kept { light: candidates[i], weight: if unseen { 1.0 } else { start }, want: true });
        }
        self.warm = true;
        self.hidden = candidates.iter().zip(&visible).filter(|(_, v)| !**v).map(|(l, _)| l.pos).collect();
        let step = if FADE_S > 0.0 { dt.max(0.0) / FADE_S } else { 1.0 };
        for k in &mut self.kept {
            k.weight = (k.weight + if k.want { step } else { -step }).clamp(0.0, 1.0);
        }
        self.kept.retain(|k| k.weight > 0.0 || k.want);
        let mut out: Vec<Light> = self
            .kept
            .iter()
            .filter(|k| k.weight > 0.0)
            .map(|k| {
                let w = k.weight * k.weight * (3.0 - 2.0 * k.weight);
                Light { colour: k.light.colour * w, ..k.light }
            })
            .collect();
        out.sort_by_key(|l| l.cast != Cast::Moving);
        out.truncate(slots);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bulb(x: f32, range: f32) -> Light {
        Light::bulb(Vec3::new(x, 0.0, 0.0), range, Vec3::ONE)
    }

    /// Walking from one light toward another, the far one never drops by more than one fade
    /// step a frame, and never more lights than slots.
    #[test]
    fn a_light_never_pops() {
        let mut pool = LightPool::default();
        let lights = [bulb(0.0, 5.0), bulb(10.0, 5.0), bulb(40.0, 5.0)];
        let dt = 1.0 / 60.0;
        let mut last = [0.0f32; 3];
        let mut first = true;
        for step in 0..600 {
            let eye = Vec3::new(-20.0 + step as f32 * 0.15, 0.0, 0.0);
            let out = pool.choose(dt, eye, &lights, 2, |_| true);
            assert!(out.len() <= 2);
            let mut now = [0.0f32; 3];
            for l in &out {
                let i = lights.iter().position(|c| c.pos == l.pos).unwrap();
                now[i] = l.colour.x;
            }
            if !first {
                for i in 0..3 {
                    assert!((now[i] - last[i]).abs() <= 1.5 * dt / FADE_S + 1e-4, "light {i} jumped {} -> {} at step {step}", last[i], now[i]);
                }
            }
            first = false;
            last = now;
        }
    }

    /// Two lights about as far do not trade places frame by frame (the hysteresis).
    #[test]
    fn near_equals_do_not_trade() {
        let mut pool = LightPool::default();
        let lights = [bulb(10.0, 5.0), bulb(-10.0, 5.0)];
        let mut ins = Vec::new();
        for step in 0..200 {
            let eye = Vec3::new(((step as f32) * 0.3).sin() * 0.8, 0.0, 0.0);
            let out = pool.choose(1.0 / 60.0, eye, &lights, 1, |_| true);
            ins.push(out.iter().find(|l| l.colour.x > 0.99).map(|l| l.pos.x));
        }
        let changes = ins.windows(2).filter(|w| w[0].is_some() && w[1].is_some() && w[0] != w[1]).count();
        assert_eq!(changes, 0);
    }

    /// The light in hand is always in, first, at once when there is room, and the first frame
    /// takes its lights whole.
    #[test]
    fn the_light_in_hand_comes_first() {
        let mut pool = LightPool::default();
        let lights = [bulb(1.0, 5.0), bulb(2.0, 5.0)];
        let out = pool.choose(1.0 / 60.0, Vec3::ZERO, &lights, 2, |_| true);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|l| l.colour.x == 1.0), "the first frame takes its lights whole");
        let torch = Light::bulb(Vec3::new(0.0, 1.5, 0.0), 13.0, Vec3::ONE).moving();
        let out = pool.choose(1.0 / 60.0, Vec3::ZERO, &[torch, lights[0], lights[1]], 2, |_| true);
        assert_eq!(out[0].cast, Cast::Moving);
        assert!(out.len() <= 2);
    }

    /// A light out of view takes no slot, and one coming back into view comes in whole.
    #[test]
    fn out_of_view_takes_no_slot() {
        let mut pool = LightPool::default();
        let lights = [bulb(1.0, 5.0), bulb(50.0, 5.0)];
        pool.choose(1.0 / 60.0, Vec3::ZERO, &lights, 1, |_| true);
        let far_hidden = |l: &Light| l.pos.x < 10.0;
        // the near one hidden: the far one takes the slot (fading in, a slot is free at once)
        let out = pool.choose(1.0 / 60.0, Vec3::ZERO, &lights, 1, |l| !far_hidden(l));
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pos.x, 50.0);
        // back in view, the near one has to wait for the far one to fade: only one slot
        for _ in 0..40 {
            pool.choose(1.0 / 60.0, Vec3::ZERO, &lights, 1, |_| true);
        }
        let out = pool.choose(1.0 / 60.0, Vec3::ZERO, &lights, 1, |_| true);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pos.x, 1.0);
        // with room, a light coming into view comes in whole
        let mut pool = LightPool::default();
        pool.choose(1.0 / 60.0, Vec3::ZERO, &lights, 2, |l| l.pos.x < 10.0);
        let out = pool.choose(1.0 / 60.0, Vec3::ZERO, &lights, 2, |_| true);
        assert!(out.iter().any(|l| l.pos.x == 50.0 && l.colour.x == 1.0));
    }

    /// The view test: a sphere behind the eye is out, one ahead in, its mirror counts.
    #[test]
    fn the_view_test() {
        let vp = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1) * Mat4::look_to_rh(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
        assert!(reaches_view(vp, None, &bulb(0.0, 5.0)));
        let ahead = Light::bulb(Vec3::new(0.0, 2.0, -30.0), 5.0, Vec3::ONE);
        let behind = Light::bulb(Vec3::new(0.0, 2.0, 30.0), 5.0, Vec3::ONE);
        assert!(reaches_view(vp, None, &ahead));
        assert!(!reaches_view(vp, None, &behind));
        // looking down at the water: a light over it, above the view, shows in the mirror
        let down = Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 0.1) * Mat4::look_to_rh(Vec3::new(0.0, 2.0, 0.0), Vec3::new(0.0, -0.5, -1.0), Vec3::Y);
        let over = Light::bulb(Vec3::new(0.0, 10.0, -30.0), 1.0, Vec3::ONE);
        assert!(!reaches_view(down, None, &over));
        assert!(reaches_view(down, Some(0.0), &over));
    }

    /// A light that goes out fades from its last look.
    #[test]
    fn a_light_gone_fades() {
        let mut pool = LightPool::default();
        let l = [bulb(1.0, 5.0)];
        pool.choose(1.0 / 60.0, Vec3::ZERO, &l, 4, |_| true);
        let out = pool.choose(1.0 / 60.0, Vec3::ZERO, &[], 4, |_| true);
        assert_eq!(out.len(), 1);
        assert!(out[0].colour.x > 0.9 && out[0].colour.x < 1.0);
        let mut n = 0;
        while !pool.choose(1.0 / 60.0, Vec3::ZERO, &[], 4, |_| true).is_empty() {
            n += 1;
        }
        assert!((18..=24).contains(&n), "{n} frames");
    }
}
