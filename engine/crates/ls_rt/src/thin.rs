//! Which of a dense species' plants the tracer holds: the share the raster draws at the foliage
//! option ([`Presence::Drawn`]), decided by THE SAME HASH flora_cull.wgsl keeps a tuft by, so a
//! fern the raster drops is not in the structures either (phase 72; the plan's "flora thinning
//! parity").
//!
//! What the cull does (flora_cull.wgsl, `THINNABLE`): `u = (hash(i) & 0xffff) / 65535`, and an
//! instance is dropped when `u >= density * (meadow grass ? meadow : 1)` (the foliage option's
//! `density` and `meadow` shares). The hash is the instance's slot in flora's instance array
//! (`i`), so a tuft does not flicker as the camera moves, and neither does the tracer's copy.
//!
//! What the tracer does NOT follow: the cull's distance thinning (`thin_far`, the grass and the
//! flowers thinning toward their end) and the end distances themselves. A structure built once a
//! world cannot follow the eye, and the species with a distance thinning that matter (grass,
//! flowers) are not traced anyway. (The path tracer's grass ring, which did follow it, is on the
//! branch `rt-advanced` since 2026-11-22.)
//!
//! langsommar's flora tests read flora_cull.wgsl and check it still names these constants.

use crate::seed;
use crate::tiers::{Presence, Row};

/// The hash's low bits the cull reads, and their scale to [0, 1].
pub const KEEP_MASK: u32 = 0xFFFF;
pub const KEEP_SCALE: f32 = 65535.0;

/// The foliage option's shares (quality.rs `Foliage`: `density`, `meadow`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Share {
    pub density: f32,
    pub meadow: f32,
}

impl Share {
    pub const FULL: Share = Share { density: 1.0, meadow: 1.0 };
}

/// The cull's `u` for instance slot `slot`. (The GPU's division may round its last bit
/// differently; a tuft exactly on the line is one in 65536.)
pub fn keep_number(slot: u32) -> f32 {
    (seed::hash(slot) & KEEP_MASK) as f32 / KEEP_SCALE
}

/// Whether the cull keeps a thinnable instance at this share. `meadow_grass`: the instance is
/// the meadow's extra grass (flora.rs `MEADOW`), thinned by the meadow share on top.
pub fn kept(slot: u32, meadow_grass: bool, share: Share) -> bool {
    let flat_keep = share.density * if meadow_grass { share.meadow } else { 1.0 };
    keep_number(slot) < flat_keep
}

/// Whether an instance of `row` is in the structures at all.
pub fn traced(row: &Row, slot: u32, meadow_grass: bool, share: Share) -> bool {
    match row.presence {
        Presence::Out => false,
        Presence::All => true,
        Presence::Drawn => kept(slot, meadow_grass, share),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiers::row;

    /// flora_cull.wgsl's lines, worked by hand in u64 for a few slots (pinned: a change to the
    /// constants changes these).
    #[test]
    fn the_cull_hash() {
        let by_hand = |i: u64| -> u32 {
            let m = 1u64 << 32;
            let mut h = (i * 747_796_405 + 2_891_336_453) % m;
            h = (((h >> ((h >> 28) + 4)) ^ h) * 277_803_737) % m;
            ((h >> 22) ^ h) as u32
        };
        for i in [0u32, 1, 2, 77, 123_456, 999_999, u32::MAX] {
            assert_eq!(seed::hash(i), by_hand(i as u64), "slot {i}");
        }
        assert_eq!(keep_number(0), (by_hand(0) & 0xFFFF) as f32 / 65535.0);
    }

    /// The share kept is the density (the hash is uniform enough over 200k slots), and the meadow
    /// grass is thinned by its own share on top.
    #[test]
    fn shares() {
        let n = 200_000u32;
        let frac = |m: bool, s: Share| (0..n).filter(|&i| kept(i, m, s)).count() as f64 / n as f64;
        assert!((frac(false, Share { density: 0.55, ..Share::FULL }) - 0.55).abs() < 0.005);
        assert!((frac(true, Share { density: 0.55, meadow: 0.25, ..Share::FULL }) - 0.1375).abs() < 0.005);
        // The cull drops `u >= keep`, and u reaches 1 exactly where the low 16 bits are all set:
        // even at the full share it drops such a tuft (none among these 200k slots happens to
        // be one; the first is found below). So does the tracer.
        let full = frac(false, Share::FULL);
        assert!(full > 0.9999, "{full}");
        assert!(!kept((0..).find(|&i| seed::hash(i) & KEEP_MASK == KEEP_MASK).unwrap(), false, Share::FULL));
        assert_eq!(frac(true, Share { meadow: 0.0, ..Share::FULL }), 0.0, "--nomeadow");
        // Nested: what a lower share keeps, a higher one keeps too (the cull's hard in/out).
        for i in 0..10_000 {
            if kept(i, false, Share { density: 0.25, ..Share::FULL }) {
                assert!(kept(i, false, Share { density: 0.55, ..Share::FULL }));
            }
        }
    }

    #[test]
    fn presence_decides() {
        let s = Share { density: 0.25, meadow: 0.0 };
        let (grass, fern, rock) = (row("grass").unwrap(), row("fern").unwrap(), row("rock").unwrap());
        assert!((0..100).all(|i| !traced(grass, i, false, s)), "grass is not traced");
        assert!((0..100).all(|i| traced(rock, i, false, s)), "a rock is always in");
        let ferns = (0..10_000).filter(|&i| traced(fern, i, false, s)).count();
        assert!((2300..2700).contains(&ferns), "{ferns}: the option's quarter of the ferns");
    }
}
