//! The colour operations a texture is toned by, per texel in LINEAR light, as the shaders that
//! used to do it at runtime did them after the (sRGB-decoding) texture fetch: flora.wgsl's
//! `grade(col * albedo_gain, hue, saturation)` (the Godot game's boulder.gdshader and
//! rock_body.gdshaderinc, `ALBEDO = photo * albedo_gain` with the chroma scaled about the texel's
//! own luminance), clay.gdshader's `photo * albedo_gain * tint` after the saturation,
//! viewmodel.gdshader's `mix(luma, albedo, saturation)`, and props.wgsl's `albedo * color`.
//!
//! Every one of them is linear in the texel except the clamp at 1 (an 8-bit texture holds
//! nothing over it) and grade.wgsl's luminance rescale, which is exactly 1 for a pure
//! saturation of at most 1 and differs from 1 only through a hue turn. So toning before the
//! mip chain equals toning after the fetch, within one 8-bit level, wherever nothing clips.

/// One texture's tone. `NONE` is the identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tone {
    /// A turn of the hue about the grey axis, radians (grade.wgsl `hue`).
    pub hue: f32,
    /// How much of the chroma is kept about the texel's luminance (1: all of it).
    pub saturation: f32,
    /// A multiplier on all three channels (Godot's `albedo_gain`).
    pub gain: f32,
    /// A multiplier per channel, after the gain.
    pub tint: [f32; 3],
    /// The texel's distance from the IMAGE'S MEAN kept (1: all of it), and a floor at this share
    /// of the mean: building.gdshader's `grain_contrast` and `knot_floor`,
    /// `max(mix(mean, tex, contrast), mean * floor)`, before everything else. The mean is the
    /// whole image's in linear light (the shader's last mip level).
    pub contrast: f32,
    pub floor: f32,
}

impl Tone {
    pub const NONE: Tone = Tone { hue: 0.0, saturation: 1.0, gain: 1.0, tint: [1.0; 3], contrast: 1.0, floor: 0.0 };
}

/// Rec. 709 luminance: grade.wgsl `LUMA`, viewmodel.gdshader's and boulder.gdshader's.
pub const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// grade.wgsl `grade`, line for line: the hue turned about the grey axis, the chroma scaled
/// about the turned colour's luminance (never below 0), the original luminance put back.
pub fn grade(c: [f32; 3], hue: f32, sat: f32) -> [f32; 3] {
    let k = 0.577_350_27f32;
    let l0 = dot(c, LUMA);
    let (cs, sn) = (hue.cos(), hue.sin());
    // cross(k, c) with k = (k, k, k).
    let cr = [k * c[2] - k * c[1], k * c[0] - k * c[2], k * c[1] - k * c[0]];
    let kd = k * (k * c[0] + k * c[1] + k * c[2]) * (1.0 - cs);
    let mut r = [c[0] * cs + cr[0] * sn + kd, c[1] * cs + cr[1] * sn + kd, c[2] * cs + cr[2] * sn + kd];
    let l1 = dot(r, LUMA);
    for v in &mut r {
        *v = (l1 + (*v - l1) * sat).max(0.0);
    }
    let s = l0 / dot(r, LUMA).max(1e-6);
    [r[0] * s, r[1] * s, r[2] * s]
}

/// A linear colour toned: graded, then times the gain and the tint. Not clamped. (The contrast
/// about the mean is `about_mean`'s, which the bake applies first: it needs the whole image.)
pub fn apply(c: [f32; 3], t: &Tone) -> [f32; 3] {
    let g = if t.hue == 0.0 && t.saturation == 1.0 { c } else { grade(c, t.hue, t.saturation) };
    [g[0] * t.gain * t.tint[0], g[1] * t.gain * t.tint[1], g[2] * t.gain * t.tint[2]]
}

/// `max(mix(mean, c, contrast), mean * floor)`, per channel (building.gdshader's order).
pub fn about_mean(c: [f32; 3], mean: [f32; 3], t: &Tone) -> [f32; 3] {
    std::array::from_fn(|k| (mean[k] + (c[k] - mean[k]) * t.contrast).max(mean[k] * t.floor))
}

/// The sRGB transfer function, both ways (IEC 61966-2-1, as the GPU's sRGB formats decode).
pub fn to_linear(c: u8) -> f32 {
    let c = c as f32 / 255.0;
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn to_srgb8(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let e = if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
    (e * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pure_saturation_is_the_props_tone_and_the_viewmodels_mix() {
        // props.rs `tone` and skinned.wgsl's viewmodel: y + (c - y) * s, no rescale.
        let c = [0.31, 0.12, 0.05];
        let y = dot(c, LUMA);
        for s in [0.25, 0.3, 0.55, 0.62, 0.72, 1.0] {
            let g = grade(c, 0.0, s);
            for k in 0..3 {
                assert!((g[k] - (y + (c[k] - y) * s)).abs() < 1e-6, "s {s} channel {k}: {g:?}");
            }
        }
    }

    #[test]
    fn a_hue_turn_keeps_the_luminance() {
        let c = [0.4, 0.15, 0.04];
        let g = grade(c, 0.08, 1.0);
        assert!((dot(g, LUMA) - dot(c, LUMA)).abs() < 1e-6);
        assert!(g != c);
    }

    #[test]
    fn the_transfer_round_trips_every_level() {
        for i in 0..=255u8 {
            assert_eq!(to_srgb8(to_linear(i)), i);
        }
    }
}
