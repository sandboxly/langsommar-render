//! A row baked: its master decoded, every texel toned in linear light, halved (in linear light,
//! as assets.rs `build_mips` does) to the row's largest side, and only then encoded to sRGB
//! eight bits, once. The alpha is carried as the mips carry it.

use crate::decode::{self, Image};
use crate::ops::{self, Tone};
use crate::table::Row;
use std::path::Path;

/// What a bake did, for the log.
pub struct Report {
    pub master: (u32, u32),
    /// Share of the master's texels with a channel the tone took over 1 (clamped: an 8-bit
    /// texture cannot hold more).
    pub clipped: f64,
    /// HSV saturation and value, mean over the texels with a value over 0.05, before and after.
    pub sat: (f64, f64),
    pub val: (f64, f64),
}

pub fn bake(row: &Row, game: &Path) -> (Image, Report) {
    let src = decode::load(&game.join(row.master));
    tone_image(&src, &row.tone, row.max_side)
}

pub fn tone_image(src: &Image, tone: &Tone, max_side: u32) -> (Image, Report) {
    let (mut w, mut h) = (src.w, src.h);
    let lut: Vec<f32> = (0..=255u8).map(ops::to_linear).collect();
    let mut clipped = 0usize;
    let about = tone.contrast != 1.0 || tone.floor != 0.0;
    let mean = if about {
        let mut m = [0.0f64; 3];
        for p in src.rgba.chunks_exact(4) {
            for k in 0..3 {
                m[k] += lut[p[k] as usize] as f64;
            }
        }
        let n = (src.rgba.len() / 4).max(1) as f64;
        m.map(|v| (v / n) as f32)
    } else {
        [0.0; 3]
    };
    let mut rgb: Vec<[f32; 3]> = src
        .rgba
        .chunks_exact(4)
        .map(|p| {
            let c = [lut[p[0] as usize], lut[p[1] as usize], lut[p[2] as usize]];
            let c = ops::apply(if about { ops::about_mean(c, mean, tone) } else { c }, tone);
            if c.iter().any(|&v| v > 1.0) {
                clipped += 1;
            }
            c.map(|v| v.clamp(0.0, 1.0))
        })
        .collect();
    let mut alpha: Vec<u8> = src.rgba.chunks_exact(4).map(|p| p[3]).collect();
    while w.max(h) > max_side {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut nrgb = vec![[0.0f32; 3]; (nw * nh) as usize];
        let mut na = vec![0u8; (nw * nh) as usize];
        for y in 0..nh {
            let (y0, y1) = ((y * 2).min(h - 1), (y * 2 + 1).min(h - 1));
            for x in 0..nw {
                let (x0, x1) = ((x * 2).min(w - 1), (x * 2 + 1).min(w - 1));
                let i = [(y0 * w + x0) as usize, (y0 * w + x1) as usize, (y1 * w + x0) as usize, (y1 * w + x1) as usize];
                let o = (y * nw + x) as usize;
                for c in 0..3 {
                    nrgb[o][c] = (rgb[i[0]][c] + rgb[i[1]][c] + rgb[i[2]][c] + rgb[i[3]][c]) * 0.25;
                }
                na[o] = ((alpha[i[0]] as u32 + alpha[i[1]] as u32 + alpha[i[2]] as u32 + alpha[i[3]] as u32 + 2) / 4) as u8;
            }
        }
        (rgb, alpha, w, h) = (nrgb, na, nw, nh);
    }
    let mut out = Vec::with_capacity(rgb.len() * 4);
    for (c, a) in rgb.iter().zip(&alpha) {
        out.extend_from_slice(&[ops::to_srgb8(c[0]), ops::to_srgb8(c[1]), ops::to_srgb8(c[2]), *a]);
    }
    let img = Image { w, h, rgba: out };
    let report = Report { master: (src.w, src.h), clipped: clipped as f64 / (src.w as f64 * src.h as f64), sat: (hsv(src).0, hsv(&img).0), val: (hsv(src).1, hsv(&img).1) };
    (img, report)
}

/// Mean HSV saturation and value over the texels whose value is over 0.05 (in the encoded
/// bytes, as tools/workbench/tripo_fix.py measured the bench).
fn hsv(img: &Image) -> (f64, f64) {
    let (mut s, mut v, mut n) = (0.0f64, 0.0f64, 0usize);
    for p in img.rgba.chunks_exact(4) {
        let mx = p[0].max(p[1]).max(p[2]) as f64 / 255.0;
        let mn = p[0].min(p[1]).min(p[2]) as f64 / 255.0;
        if mx > 0.05 {
            s += (mx - mn) / mx;
            v += mx;
            n += 1;
        }
    }
    (s / n.max(1) as f64, v / n.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halving_averages_in_linear_light_and_clamps_first() {
        // A 2x2 of black and white halves to linear 0.5 (sRGB 188), not to 128.
        let src = Image { w: 2, h: 2, rgba: vec![0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 0, 255, 255, 255, 255, 255] };
        let (img, _) = tone_image(&src, &Tone::NONE, 1);
        assert_eq!((img.w, img.h), (1, 1));
        assert_eq!(img.rgba, vec![188, 188, 188, 255]);
        // Doubled, the white clips at 1 BEFORE the average: still 188, half the texels clipped.
        let (img, r) = tone_image(&src, &Tone { gain: 2.0, ..Tone::NONE }, 1);
        assert_eq!(img.rgba, vec![188, 188, 188, 255]);
        assert_eq!(r.clipped, 0.5);
    }
}
