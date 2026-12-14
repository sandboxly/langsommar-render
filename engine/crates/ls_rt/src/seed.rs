//! The random numbers a pixel's rays take: a pure function of the pixel and the frame, so a
//! path can be traced again with the very numbers it was traced with (the A-SVGF gradient,
//! phase 79, re-traces last frame's samples) and a mirror can be traced with none at all
//! (phase 70's list: mirrors take no random numbers).
//!
//! Godot's tracer's, kept because it was measured working there: the seed is a linear mix of
//! the pixel and the frame (pt_trace.glsl), one step of the stream thrown away so neighbouring
//! pixels' first numbers do not lie on a line, then PCG-RXS-M-XS (32 bits) a number. The WGSL
//! copy ([`crate::wgsl`]) is written from these constants, never with numbers of its own. No
//! test runs it here (no GPU); the first kernel that draws with it (phase 75) checks it against
//! [`seed`] and [`rnd`] on the device.

pub const PX_X: u32 = 1973;
pub const PX_Y: u32 = 9277;
pub const FRAME: u32 = 26699;
pub const LCG_MUL: u32 = 747_796_405;
pub const LCG_ADD: u32 = 2_891_336_453;
pub const MIX: u32 = 277_803_737;
/// PCG-RXS-M-XS's shifts on 32 bits: the top bits pick the random shift, offset by the base.
pub const RXS_TOP: u32 = 28;
pub const RXS_BASE: u32 = 4;
pub const XS: u32 = 22;
/// The output keeps the top 24 bits (see [`rnd`]).
pub const OUT_SHIFT: u32 = 8;
pub const OUT_SCALE: f32 = 1.0 / 16_777_216.0;

/// One step of the stream's state.
pub const fn step(s: u32) -> u32 {
    s.wrapping_mul(LCG_MUL).wrapping_add(LCG_ADD)
}

/// The state a pixel starts from in a frame: the mix, and the first number discarded.
pub const fn seed(px: [u32; 2], frame: u32) -> u32 {
    step(px[0].wrapping_mul(PX_X).wrapping_add(px[1].wrapping_mul(PX_Y)).wrapping_add(frame.wrapping_mul(FRAME)).wrapping_add(1))
}

/// PCG-RXS-M-XS's output permutation of a state.
pub const fn permute(x: u32) -> u32 {
    let w = ((x >> ((x >> RXS_TOP) + RXS_BASE)) ^ x).wrapping_mul(MIX);
    (w >> XS) ^ w
}

/// One number of a stream started at `i`: flora_cull.wgsl's per-instance hash (`h = i * 747796405u
/// + 2891336453u`, then the same permutation), which decides which tufts the foliage option
/// keeps ([`crate::thin`]). The same constants as the stream, which is why they live here.
pub const fn hash(i: u32) -> u32 {
    permute(step(i))
}

/// The next number in [0, 1), and the state after it.
pub fn rnd(s: &mut u32) -> f32 {
    *s = step(*s);
    let w = permute(*s);
    // The top 24 bits, which an f32 holds exactly. Godot's `float(w) / 2^32` rounds the top
    // 128 values of w up to 1.0, which a [0, 1) sample must never be (a cone sample at its rim,
    // an index of `floor(n * u)` one past the end).
    (w >> OUT_SHIFT) as f32 * OUT_SCALE
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pinned, and worked again by hand in u64, independent of the wrapping arithmetic above.
    #[test]
    fn known_values() {
        let by_hand = |px: [u64; 2], fr: u64| -> u32 {
            let m = 1u64 << 32;
            let s0 = (px[0] * 1973 + px[1] * 9277 + fr * 26699 + 1) % m;
            ((s0 * 747_796_405 + 2_891_336_453) % m) as u32
        };
        for (px, fr) in [([0, 0], 0), ([1, 0], 0), ([1279, 719], 12345), ([2559, 1439], u32::MAX as u64)] {
            assert_eq!(seed([px[0] as u32, px[1] as u32], fr as u32), by_hand(px, fr));
        }
        assert_eq!(seed([0, 0], 0), 3_639_132_858);
        let mut s = seed([0, 0], 0);
        let a = rnd(&mut s);
        assert_eq!(s, step(3_639_132_858));
        assert!((0.0..1.0).contains(&a));
    }

    /// Never 1.0: the largest w gives the largest f32 below it.
    #[test]
    fn below_one() {
        let w = u32::MAX;
        assert!(((w >> OUT_SHIFT) as f32 * OUT_SCALE) < 1.0);
        assert_eq!(32 - OUT_SHIFT, f32::MANTISSA_DIGITS, "the kept bits are exactly an f32's");
        assert_eq!(OUT_SCALE, 1.0 / (1u32 << (32 - OUT_SHIFT)) as f32);
        assert!((w as f32 * (1.0 / 4_294_967_296.0)) == 1.0, "what Godot's division gives");
    }

    /// Pure: the same pixel and frame give the same numbers, any other frame others.
    #[test]
    fn stateless() {
        let draw = |px, f| {
            let mut s = seed(px, f);
            [rnd(&mut s), rnd(&mut s), rnd(&mut s)]
        };
        assert_eq!(draw([12, 34], 5), draw([12, 34], 5));
        assert_ne!(draw([12, 34], 5), draw([12, 34], 6));
        assert_ne!(draw([12, 34], 5), draw([13, 34], 5));
    }

    /// Uniform enough, and neighbours' first numbers uncorrelated: a 512x512 tile's first and
    /// second numbers, their means, and the correlation of each pixel's first number with its
    /// right-hand neighbour's.
    #[test]
    fn neighbours_are_not_correlated() {
        let n = 512u32;
        let mut first = Vec::with_capacity((n * n) as usize);
        let mut mean2 = 0.0f64;
        for y in 0..n {
            for x in 0..n {
                let mut s = seed([x, y], 3);
                first.push(rnd(&mut s) as f64);
                mean2 += rnd(&mut s) as f64;
            }
        }
        let count = (n * n) as f64;
        let mean = first.iter().sum::<f64>() / count;
        mean2 /= count;
        assert!((mean - 0.5).abs() < 0.005 && (mean2 - 0.5).abs() < 0.005, "{mean} {mean2}");
        let var = first.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / count;
        let mut cov = 0.0;
        for y in 0..n {
            for x in 0..n - 1 {
                let i = (y * n + x) as usize;
                cov += (first[i] - mean) * (first[i + 1] - mean);
            }
        }
        let corr = cov / (n * (n - 1)) as f64 / var;
        assert!(corr.abs() < 0.01, "{corr}");
    }
}
