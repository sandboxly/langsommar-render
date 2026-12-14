//! ROOMS OF LIGHT (2026-12-08; the user: "both seem to make sense. The switch while approaching
//! must not be sudden though"). Two things a lit room does for the frame's few point-light slots
//! (light_pool.rs):
//!
//! - THE ROOM'S LIGHT FAR OFF (`room_lod`). Near the eye each candle group keeps its own bulb;
//!   past `LOD_NEAR` the bulbs of one room hand over to ONE bulb for the room, complete past
//!   `LOD_FAR`: a room of eight candle groups takes one slot from the yard, not eight. Only the
//!   intensities blend (`(1 - w)` on the room's own bulbs, `w` on the room's), each bulb where it
//!   always is (the room's at the plain mean of its bulbs), so no light and no shadow origin
//!   slides. The blend is a continuous function of the eye's distance: there is no switch to
//!   flicker, so it needs no hysteresis of its own (a step of the eye is a step of the weights).
//!   The room's bulb is as bright as keeps the MEAN LIGHT ON THE ROOM'S WALLS what the bulbs it
//!   stands for give them (`wall_mean`, the shader's falloff over `Building::room_walls`), so
//!   the walls hold their light through the band.
//! - THE ROOM'S GLOW (`glow`). Whatever of a room's light has no slot this frame (the pool full,
//!   a light fading out of it, every row's four on the Deck) comes back as an even glow on the
//!   room's inside surfaces (indoor.wgsl `ls_room_glow`), as bright as its MEAN on the walls. So
//!   a lit room never reads dark through its windows, and glow + light stays about constant as
//!   a light fades in or out of the pool: the pool's fade is the glow's, the other way.

use crate::lamp_shadow::Cast;
use crate::renderer::Light;
use glam::Vec3;

/// Metres from the eye to a room's middle where its bulbs begin to hand over to the room's one.
/// From inside the house a room is within ~8 m; from the yard, past ~15 m, a room's few candle
/// groups are one warm patch through its windows.
pub const LOD_NEAR: f32 = 12.0;
/// ...and where the room's one bulb has all of it.
pub const LOD_FAR: f32 = 20.0;
/// The room bulb's reach: to its farthest wall and this much past it, at most `REACH_MAX`.
pub const REACH_PAST: f32 = 1.0;
pub const REACH_MAX: f32 = 12.0;
/// The height over the floor the walls are weighed at (m): about a candle's, where its light is.
pub const WALL_HEIGHT: f64 = 1.2;
/// The falloffs the room's one bulb may take (the shader's `decay`: 2 the inverse square, 0 an
/// even light to its reach): the one that spreads it over the walls as the room's bulbs did.
pub const DECAYS: [f32; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];
/// The rooms the glow can tell apart (indoor.wgsl `MAX_GLOW_ROOMS`): a room past it never glows.
pub const MAX_GLOW_ROOMS: usize = 64;

/// A light of the frame's candidates, with its room and how much it lights that room's walls.
#[derive(Clone, Copy, Debug)]
pub struct Lit {
    pub light: Light,
    pub room: Option<u32>,
    /// The mean light on its room's walls per unit of its colour (`wall_mean`); 0 out of a room.
    pub wall: f32,
}

/// What `light` puts on a surface at `p` facing `n`, per unit of its colour: common.wgsl
/// `point_reach`'s falloff (no floor, no cone: a candle has neither) times the cosine.
pub fn irradiance(light: &Light, p: Vec3, n: Vec3) -> f32 {
    let to = light.pos - p;
    let d2 = to.length_squared();
    let d = d2.sqrt();
    if d >= light.range {
        return 0.0;
    }
    let r = d / light.range;
    let r4 = r * r * r * r;
    let mut fall = (1.0 - r4) * (1.0 - r4);
    if light.decay == 2.0 {
        fall /= d2.max(0.01);
    } else {
        fall *= d.max(0.1).powf(-light.decay);
    }
    fall * n.dot(to / d.max(1e-3)).max(0.0)
}

/// The mean of `irradiance` over a room's wall samples (position, inward normal).
pub fn wall_mean(light: &Light, walls: &[(Vec3, Vec3)]) -> f32 {
    if walls.is_empty() {
        return 0.0;
    }
    walls.iter().map(|(p, n)| irradiance(light, *p, *n)).sum::<f32>() / walls.len() as f32
}

/// The frame's candle bulbs, each with its room (None: in none), handed over room by room to one
/// bulb a room by the eye's distance (above). `walls(room)`: the room's wall samples
/// (`Building::room_walls`). A room of one bulb keeps it.
pub fn room_lod(bulbs: &[(Light, Option<u32>)], eye: Vec3, walls: &dyn Fn(u32) -> Vec<(Vec3, Vec3)>) -> Vec<Lit> {
    let mut out = Vec::new();
    let mut rooms: Vec<u32> = bulbs.iter().filter_map(|b| b.1).collect();
    rooms.sort_unstable();
    rooms.dedup();
    for (l, _) in bulbs.iter().filter(|b| b.1.is_none()) {
        out.push(Lit { light: *l, room: None, wall: 0.0 });
    }
    for room in rooms {
        let mine: Vec<&Light> = bulbs.iter().filter(|b| b.1 == Some(room)).map(|b| &b.0).collect();
        let w = walls(room);
        let means: Vec<f32> = mine.iter().map(|l| wall_mean(l, &w)).collect();
        if mine.len() < 2 || w.is_empty() {
            out.extend(mine.iter().zip(&means).map(|(l, m)| Lit { light: **l, room: Some(room), wall: *m }));
            continue;
        }
        let mid = mine.iter().map(|l| l.pos).sum::<Vec3>() / mine.len() as f32;
        let far = w.iter().map(|(p, _)| p.distance(mid)).fold(0.0f32, f32::max);
        let first = mine[0];
        let base = Light { pos: mid, range: (far + REACH_PAST).min(REACH_MAX).max(first.range), colour: Vec3::ONE, cast: Cast::Still, ..*first };
        // THE FALLOFF that spreads the one bulb over the walls as the room's many did: of
        // `DECAYS`, the one whose light on each wall sample, scaled to the same mean, is nearest
        // theirs. MEASURED (Storberga, 40 candles): with the candles' inverse square the room's
        // bulb in its middle put 3.7x the candles' light on an inner wall 4.5 m off.
        let theirs: Vec<f32> = w.iter().map(|(p, n)| mine.iter().map(|l| l.colour.x * irradiance(l, *p, *n)).sum()).collect();
        let theirs_mean = theirs.iter().sum::<f32>() / theirs.len() as f32;
        let fit = |decay: f32| {
            let u = Light { decay, ..base };
            let one: Vec<f32> = w.iter().map(|(p, n)| irradiance(&u, *p, *n)).collect();
            let m = one.iter().sum::<f32>() / one.len() as f32;
            let k = if m > 0.0 { theirs_mean / m } else { 0.0 };
            one.iter().zip(&theirs).map(|(a, b)| (a * k - b) * (a * k - b)).sum::<f32>()
        };
        let decay = DECAYS.iter().copied().min_by(|a, b| fit(*a).total_cmp(&fit(*b))).unwrap_or(base.decay);
        let unit = Light { decay, ..base };
        let unit_mean = wall_mean(&unit, &w);
        // the room's bulb: as bright as gives the walls what the bulbs it stands for give them
        let colour = if unit_mean > 0.0 { mine.iter().zip(&means).map(|(l, m)| l.colour * *m).sum::<Vec3>() / unit_mean } else { Vec3::ZERO };
        let t = ((mid.distance(eye) - LOD_NEAR) / (LOD_FAR - LOD_NEAR)).clamp(0.0, 1.0);
        // smoothstep: exactly 0 and 1 at the band's ends, so neither set is cut while it still
        // carries light (a cut at 1 % was a 0.15 % step on the walls)
        let k = t * t * (3.0 - 2.0 * t);
        if k < 1.0 {
            out.extend(mine.iter().zip(&means).map(|(l, m)| Lit { light: Light { colour: l.colour * (1.0 - k), ..**l }, room: Some(room), wall: *m }));
        }
        if k > 0.0 {
            out.push(Lit { light: Light { colour: colour * k, ..unit }, room: Some(room), wall: unit_mean });
        }
    }
    out
}

/// Each room's glow (rgb, w unused), `MAX_GLOW_ROOMS` of them: the light of `lits` the frame's
/// `chosen` lights do not carry, at its mean on the walls. A chosen light is a candidate's own,
/// faded (light_pool.rs: its colour scaled, its place the same).
pub fn glow(lits: &[Lit], chosen: &[Light]) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; MAX_GLOW_ROOMS];
    for lit in lits {
        let Some(room) = lit.room.filter(|r| (*r as usize) < MAX_GLOW_ROOMS) else { continue };
        let full = lit.light.colour.max_element();
        if full <= 0.0 {
            continue;
        }
        let served = chosen.iter().filter(|c| c.pos.distance_squared(lit.light.pos) < 1e-6).map(|c| (c.colour.max_element() / full).clamp(0.0, 1.0)).fold(0.0f32, f32::max);
        let g = lit.light.colour * (lit.wall * (1.0 - served));
        let o = &mut out[room as usize];
        o[0] += g.x;
        o[1] += g.y;
        o[2] += g.z;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candle(x: f32, z: f32) -> Light {
        Light { decay: 2.0, cast: Cast::Still, ..Light::bulb(Vec3::new(x, 1.0, z), 6.0, Vec3::new(1.0, 0.6, 0.3)) }
    }

    /// A 5 m square room's walls, sampled every half metre at 1.2 m.
    fn square() -> Vec<(Vec3, Vec3)> {
        let mut w = Vec::new();
        for i in 0..10 {
            let s = -2.25 + i as f32 * 0.5;
            w.push((Vec3::new(s, 1.2, -2.5), Vec3::Z));
            w.push((Vec3::new(s, 1.2, 2.5), -Vec3::Z));
            w.push((Vec3::new(-2.5, 1.2, s), Vec3::X));
            w.push((Vec3::new(2.5, 1.2, s), -Vec3::X));
        }
        w
    }

    fn walls_total(lits: &[Lit]) -> Vec3 {
        lits.iter().map(|l| l.light.colour * l.wall).sum()
    }

    /// Through the band the walls' mean light holds, and near it the bulbs are the room's own,
    /// far the room's one; nothing moves.
    #[test]
    fn the_walls_hold_their_light_through_the_band() {
        let bulbs = [(candle(-1.5, -1.0), Some(0)), (candle(1.2, 0.8), Some(0)), (candle(0.5, -1.8), Some(0))];
        let walls = |_: u32| square();
        let near = room_lod(&bulbs, Vec3::new(0.0, 1.6, 5.0), &walls);
        assert_eq!(near.len(), 3);
        let far = room_lod(&bulbs, Vec3::new(0.0, 1.6, 40.0), &walls);
        assert_eq!(far.len(), 1);
        let base = walls_total(&near);
        for step in 0..60 {
            let lits = room_lod(&bulbs, Vec3::new(0.0, 1.6, 5.0 + step as f32 * 0.5), &walls);
            let t = walls_total(&lits);
            assert!((t - base).abs().max_element() < base.max_element() * 1e-3, "{t:?} against {base:?} at step {step}");
            for l in &lits {
                assert!(bulbs.iter().any(|b| b.0.pos == l.light.pos) || l.light.pos == far[0].light.pos);
            }
        }
    }

    /// The glow is what has no slot: all of it with none chosen, nothing with all chosen whole,
    /// half with a light half faded in.
    #[test]
    fn the_glow_is_what_has_no_slot() {
        let bulbs = [(candle(-1.5, -1.0), Some(2)), (candle(1.2, 0.8), Some(2))];
        let lits = room_lod(&bulbs, Vec3::ZERO, &|_| square());
        let all = walls_total(&lits);
        let g = glow(&lits, &[]);
        assert!((Vec3::new(g[2][0], g[2][1], g[2][2]) - all).abs().max_element() < 1e-6);
        let whole: Vec<Light> = lits.iter().map(|l| l.light).collect();
        assert!(glow(&lits, &whole)[2][0].abs() < 1e-6);
        let half: Vec<Light> = lits.iter().map(|l| Light { colour: l.light.colour * 0.5, ..l.light }).collect();
        assert!((glow(&lits, &half)[2][0] - all.x * 0.5).abs() < 1e-5);
        assert!(glow(&lits, &[])[0][0] == 0.0, "only its own room glows");
    }
}
