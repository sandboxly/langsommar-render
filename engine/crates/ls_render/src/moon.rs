//! THE MOON, drawn and lighting the night (2026-12-03; the astronomy, engine-free, is
//! `ls_sky::moon`: where it stands, its phase, its distance, the earth's shadow on it).
//!
//! Two halves. [`MoonFrame::at`] is the moon's light this instant: the disc's radiance and the
//! light it sheds on the island, by its phase, its distance (the supermoon), the eclipse, the
//! air it shines through and the sun's twilight; daylight.rs makes it the night's KEY LIGHT
//! (`Daylight::key_dir`, `key_light`) and lifts the night's fill by it. [`MoonFace`] is the GPU
//! half: the baked face (game/data/tex/moon.png and moon_normal.png, tools/make-moon.ts, NASA SVS's
//! CGI Moon Kit) with its mips, which the sky pass (sky.wgsl `moon_disc`) wraps on a lit sphere,
//! and the sky's uniforms for it.
//!
//! What was measured and what failed: RENDERING.CLAUDE.md, "THE MOON".

use glam::Vec3;
use ls_sky::moon::Moon as Astro;

/// The moonlight on the ground from a mean-distance full moon at the zenith, clear air: linear
/// colour times energy (the noon sun is ~2.0 in the same units). COOL and DESATURATED: the eye's
/// night vision (the Purkinje shift) reads moonlight blue whatever its spectrum, and every film
/// and game grades it so; the user's brief was a full-moon night that stays clearly NIGHT.
/// Three times the first tuned value (0.15, 0.19, 0.27), at the user's word (2026-12-03): with it a
/// full-moon night was only a little brighter than a new-moon one.
const MOON_LIGHT: Vec3 = Vec3::new(0.45, 0.57, 0.81);
/// The share of the key light the night's fill gains under the moon: the moonlit sky's own
/// scatter, a modest lift so the shade is not black under a full moon.
const MOON_FILL: f32 = 0.25;
/// The key light (luminance) below which no shadow is cast: a fiftieth of a full moon's (moon.rs
/// MOON_LIGHT, ~0.57). The cascades cost at night what they cost by day.
pub const SHADOW_MIN_LIGHT: f32 = 0.012;
/// The share of the moonlight the sky's colour gains (the zenith; the horizon and the haze a
/// little more): a full moon's sky is a deep blue, a new moon's stays black.
const MOON_SKY: f32 = 0.03;
/// The disc's radiance at the full moon's centre per unit albedo, at night and by day. At night
/// the bright highlands read near white after the night's exposure without clamping (the frame
/// clamps at 1: a clamped disc loses its maria). By day it adds to the blue: the pale daytime moon.
const DISC_NIGHT: f32 = 3.3;
const DISC_DAY: f32 = 0.55;
/// The dark side's earthshine (the "old moon in the new moon's arms") at a new moon, over the lit
/// side's radiance at full; it fades as the earth seen from the moon wanes.
const EARTHSHINE: f32 = 0.018;
/// The aureole: the moonlight scattered in the air round the disc (sky.wgsl `moon_halo`), over
/// the disc's radiance.
const HALO: f32 = 0.022;
/// How much the phase's per-area dimming (the opposition surge: a quarter moon is a tenth of the
/// full, not half) is kept on the disc's own surface. The eye adapts; a crescent at the real
/// per-area brightness was a smudge on the twilight.
const SURGE_KEEP: f64 = 0.6;
/// The air's extinction, magnitudes per airmass (R, G, B), as stars.wgsl EXT_K: the moon low on
/// the horizon dims and turns orange.
const EXT_K: Vec3 = Vec3::new(0.10, 0.15, 0.25);

/// The moon's frame: what the sky draws and what the light takes.
#[derive(Clone, Copy, Debug, Default)]
pub struct MoonFrame {
    /// Toward the moon (world), the celestial sun lighting its face, its spin axis.
    pub dir: Vec3,
    pub sun: Vec3,
    pub pole: Vec3,
    /// The drawn disc's angular radius, the earth's umbra and penumbra (radians; the shadow's
    /// magnified to the drawn disc by `drawn_scale`, ls_creatures moon.rs).
    pub radius: f32,
    pub umbra: f32,
    pub penumbra: f32,
    /// The illuminated fraction, the share of its light the earth's shadow leaves.
    pub illuminated: f32,
    pub eclipse_light: f32,
    /// The disc's radiance multiplier per unit albedo at full lighting (rgb: the air's colour in
    /// it), its earthshine (over that), its halo strength.
    pub disc: Vec3,
    pub earthshine: f32,
    pub halo: Vec3,
    /// The moonlight as the KEY light (colour times energy): faded in by `key` through the twilight.
    pub light: Vec3,
    /// What the night's fill gains from the moon: the moonlit sky's scatter (MOON_FILL), and,
    /// through the hand-over, the share of the moonlight the key has not taken yet (what a flat
    /// ground would have had from it), so the light on the island holds while the key changes
    /// hands and only the shadows' direction does. 0 by day.
    pub fill: Vec3,
    /// What the sky's colour and its haze gain (MOON_SKY): a deep blue under a full moon. 0 by day.
    pub sky: Vec3,
    /// The twilight's hand-over: 0 while the sun is the key light (above -1 degrees), 1 from
    /// -3.5 down (-7 dipped the dawn: the moon left before the twilight came). The light is faded
    /// by it, so the key changes from sun to moon at no light at all.
    pub key: f32,
}

/// Kasten and Young's airmass, finite at the horizon (stars.wgsl `airmass`).
fn airmass(s: f32) -> f32 {
    let h = s.max(0.0);
    1.0 / (h + 0.025 * (-11.0 * h).exp())
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The Lommel-Seeliger sphere's phase function (Hapke): what the disc's per-pixel shading
/// already integrates to at phase angle `a` (radians), so the surge is the rest of the real law.
fn lommel_seeliger(a: f64) -> f64 {
    if a < 1e-4 {
        return 1.0;
    }
    let q = (a * 0.25).tan().recip();
    (1.0 - (a * 0.5).sin() * (a * 0.5).tan() * q.ln()).max(1e-3)
}

impl MoonFrame {
    /// The moon at `days` (the game's continuous day count), with the sun `sun_elev` degrees up
    /// (the game's sun: when the night is).
    pub fn at(days: f64, sun_elev: f32) -> MoonFrame {
        let m = Astro::at(days);
        let v = |d: glam::DVec3| d.as_vec3();
        let dir = v(m.dir);
        // the air: extinction per channel by the airmass, and the horizon taking it
        let x = airmass(dir.y);
        let ext = Vec3::new(10f32.powf(-0.4 * EXT_K.x * (x - 1.0)), 10f32.powf(-0.4 * EXT_K.y * (x - 1.0)), 10f32.powf(-0.4 * EXT_K.z * (x - 1.0)));
        let alt = dir.y.clamp(-1.0, 1.0).asin().to_degrees();
        let above = smoothstep(-0.6, 0.4, alt);
        let air = ext * above;
        // the whole moon's light (phase law, distance, eclipse) and the surface's share of it
        let bright = m.brightness() as f32;
        let a = m.phase_angle_deg.to_radians();
        let law = 10f64.powf(-0.4 * (0.026 * m.phase_angle_deg + 4.0e-9 * m.phase_angle_deg.powi(4)));
        let surge = (law / lommel_seeliger(a)).min(1.0).powf(SURGE_KEEP) as f32;
        let dist2 = (1.0 / (m.distance * m.distance)) as f32;
        let night = smoothstep(2.0, -8.0, sun_elev);
        let gain = DISC_DAY + (DISC_NIGHT - DISC_DAY) * night;
        let disc = air * (gain * surge * dist2);
        let key = smoothstep(-1.0, -3.5, sun_elev);
        // The moon's light is there whatever the sun does; only by day it is lost in the sun's.
        // `twilight` ends it at sunrise: from 3 degrees up nothing of it is drawn or lit.
        let twilight = smoothstep(3.0, -1.0, sun_elev);
        // The light falls on the ground by its own altitude too: the key light's n.l does that,
        // so only the air's colour and the horizon here.
        let full = MOON_LIGHT * air * bright;
        let light = full * key;
        let fill = full * (twilight * (MOON_FILL + (1.0 - key) * dir.y.max(0.0)));
        let sky = full * (twilight * MOON_SKY);
        // the halo: the disc's whole radiance into the air near it (full disc area, eclipse in)
        let halo = air * (HALO * gain * bright * twilight);
        MoonFrame {
            dir,
            sun: v(m.sun),
            pole: v(m.pole),
            radius: m.radius as f32,
            umbra: (m.umbra * Astro::drawn_scale()) as f32,
            penumbra: (m.penumbra * Astro::drawn_scale()) as f32,
            illuminated: m.illuminated as f32,
            eclipse_light: m.eclipse_light as f32,
            disc,
            // over the lit side's radiance, which carries the surge: earthshine has none
            earthshine: EARTHSHINE * (1.0 - m.illuminated as f32) * night / surge.max(0.05),
            halo,
            light,
            fill,
            sky,
            key,
        }
    }

    /// The deck closing over the moon: its light, fill and sky lift by `k` (1 clear).
    pub fn shade(&mut self, k: f32) {
        self.light *= k;
        self.fill *= k;
        self.sky *= k;
    }

    /// The sky's uniforms for the moon (sky_params.wgsl `moon_*`).
    pub fn params(&self) -> [[f32; 4]; 5] {
        let v = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        [
            v(self.dir, self.radius),
            v(self.sun, self.earthshine),
            v(self.pole, self.umbra),
            v(self.disc, self.penumbra),
            v(self.halo, Astro::drawn_scale() as f32),
        ]
    }

    /// The globals' two rows for the lake's mirror of the disc (common.wgsl `moon_mirror`):
    /// where it is and how big; its radiance (the disc's at the lit fraction's mean) and that
    /// fraction; the sun that lights it, so the mirror draws its phase.
    pub fn mirror(&self) -> [[f32; 4]; 3] {
        let lit = self.disc * (self.illuminated * self.eclipse_light * 0.5);
        [[self.dir.x, self.dir.y, self.dir.z, self.radius], [lit.x, lit.y, lit.z, self.illuminated], [self.sun.x, self.sun.y, self.sun.z, 0.0]]
    }
}

/// moon.png's width (the shader's level of detail reads it).
pub const MOON_FACE_W: u32 = 512;

/// The face's two textures, with their mips, and their sampler: repeat round the longitude,
/// clamped at the poles, trilinear (the disc is a few dozen pixels: its level is chosen per
/// pixel from the pixel's angle, so it neither shimmers nor blurs).
pub struct MoonFace {
    pub colour: wgpu::TextureView,
    pub normal: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
}

impl MoonFace {
    pub fn new(gpu: &crate::gpu::Gpu) -> MoonFace {
        let d = &gpu.device;
        let upload = |label, rel: &str, srgb: bool| {
            let img = crate::assets::load_image(rel);
            assert_eq!((img.w, img.h), (MOON_FACE_W, MOON_FACE_W / 2), "{rel}: not the baked size (npm run bake:moon, in tools/)");
            let mips = crate::assets::build_mips(img, srgb);
            let tex = d.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: MOON_FACE_W, height: MOON_FACE_W / 2, depth_or_array_layers: 1 },
                mip_level_count: mips.levels.len() as u32,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: if srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm },
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            for (level, (w, h, bytes)) in mips.levels.iter().enumerate() {
                gpu.queue.write_texture(
                    wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: level as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    bytes,
                    wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(*h) },
                    wgpu::Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
                );
            }
            tex.create_view(&Default::default())
        };
        let colour = upload("moon", "data/tex/moon.png", true);
        let normal = upload("moon normal", "data/tex/moon_normal.png", false);
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("moon"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        MoonFace { colour, normal, sampler }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ls_sky::moon::{FIRST_FULL, SYNODIC_DAYS};

    /// The moon stands in the stars' own frame: the astronomy's rotation (ls_creatures, f64) is
    /// daylight.rs `star_rot`, column for column, at every hour.
    #[test]
    fn the_moon_is_in_the_stars_frame() {
        for k in 0..48 {
            let h = k as f32 * 0.5;
            let ours = ls_sky::moon::star_rot(h as f64);
            let theirs = crate::daylight::star_rot(h).transpose();
            for c in 0..3 {
                assert!((ours[c].as_vec3() - theirs.col(c)).abs().max_element() < 1e-5, "hour {h} column {c}");
            }
        }
    }

    /// The moon lights the night by its phase: a full moon at 01:30 is the key light, a new moon
    /// gives none, the day gives none, and the hand-over is at no light at all.
    #[test]
    fn the_full_moon_lights_the_night_and_the_new_moon_does_not() {
        let full = MoonFrame::at(FIRST_FULL, -18.0);
        let new = MoonFrame::at(FIRST_FULL + SYNODIC_DAYS * 0.5, -18.0);
        assert!(full.key == 1.0 && full.light.y > 0.015, "{:?}", full.light);
        assert!(new.light.y < full.light.y * 0.01, "{:?}", new.light);
        // the hand-over: no key light at -1 degrees, but the moon's light is in the fill, and the
        // fill plus what the key gives flat ground hold within a few percent through it
        let over = |e: f32| {
            let m = MoonFrame::at(FIRST_FULL, e);
            (m.fill + m.light * m.dir.y.max(0.0)).y
        };
        assert_eq!(MoonFrame::at(FIRST_FULL, -1.0).light, Vec3::ZERO);
        let (a, b, c) = (over(-1.0), over(-2.2), over(-6.0));
        assert!((a / c - 1.0).abs() < 0.03 && (b / c - 1.0).abs() < 0.03, "{a} {b} {c}");
        // by day nothing of it is drawn into the light
        let day = MoonFrame::at(FIRST_FULL + 0.5, 30.0);
        assert_eq!((day.light, day.fill, day.sky), (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO));
        // cool: more blue than red
        assert!(full.light.z > full.light.x * 1.3);
        // what the disc's own shading integrates to at a quarter (Hapke): the surge is the rest
        let lommel = lommel_seeliger(std::f64::consts::FRAC_PI_2);
        assert!((lommel - 0.377).abs() < 0.01, "{lommel}");
    }
}
