//#include "common.wgsl"
//#include "sky_params.wgsl"

// THE STARS (stars.rs, 2026-12-02): the Yale Bright Star Catalogue, every star to magnitude 6.5
// (game/data/stars.bin, tools/make-stars.ts), drawn as one small quad each, additively, over the
// sky pass (sky.wgsl), at the far plane where nothing else was drawn.
//
// What the research behind it found (RENDERING.CLAUDE.md, "THE STARS ARE THE REAL SKY"): a star is
// far smaller than a pixel, so what is drawn is its ENERGY spread over a footprint a pixel or so
// wide (Schneegans et al., "Smaller than Pixels", EG 2025). A gaussian of STAR_SIGMA 0.6 px sums to
// the same energy wherever its centre falls in a pixel (within ~0.2 %), so a star cannot crawl or
// shimmer as the camera turns or the temporal jitter moves it. A peak may never pass PEAK_MAX (the
// frame is clamped at 1 before the grade, and the resolve clamps too): a clamped peak would lose
// energy unevenly. So a BRIGHT star grows WIDER, not brighter past white (Gaia Sky's way), and the
// brightest few get a halo, the eye's own glare. Magnitudes are compressed by STAR_GAMMA, as Gaia
// Sky's "brightness power" does, so mag 6.5 is still a point and Sirius is not a lamp.
// Toward the horizon the air takes a star's light (EXT_K: magnitudes per airmass, more of the blue
// than the red, so low stars dim and redden) and makes it twinkle more deeply and more slowly
// (scintillation grows with the airmass).

@group(1) @binding(0) var<uniform> sky: SkyParams;

// A star of magnitude STAR_REF_MAG peaks at STAR_REF_PEAK (linear, before the night's exposure).
const STAR_REF_MAG = 6.0;
const STAR_REF_PEAK = 0.32;
const STAR_GAMMA = 0.75;
const STAR_SIGMA = 0.6;
const PEAK_MAX = 0.95;
// The glare: a share of a bright star's energy in a wide exponential, from magnitude HALO_MAG up.
const HALO_MAG = 2.0;
const HALO_SHARE = 0.10;
const HALO_PX = 2.2;
// The atmosphere's extinction, magnitudes per airmass (R, V, B: 0.10, 0.15, 0.25 at a good site).
const EXT_K = vec3f(0.10, 0.15, 0.25);
// The twinkle's depth straight up, its growth per airmass, its ceiling.
const TWINKLE_ZENITH = 0.10;
const TWINKLE_PER_AIRMASS = 0.07;
const TWINKLE_MAX = 0.6;

struct V {
    @builtin(position) pos: vec4f,
    // the fragment's offset from the star's centre, pixels
    @location(0) off: vec2f,
    // the core's peak colour, its 1 / (2 sigma^2), the halo's peak and its 1 / radius
    @location(1) core: vec3f,
    @location(2) k: vec3f,
    @location(3) dir: vec3f,
}

fn hash11(n0: u32) -> f32 {
    var n = (n0 ^ (n0 >> 16u)) * 0x45d9f3bu;
    n = (n ^ (n >> 16u)) * 0x45d9f3bu;
    return f32(n ^ (n >> 16u)) / 4294967296.0;
}

// The air between the eye and a star `s` (sin of its altitude) high: Kasten and Young's airmass,
// finite at the horizon.
fn airmass(s: f32) -> f32 {
    let h = max(s, 0.0);
    return 1.0 / (h + 0.025 * exp(-11.0 * h));
}

// How dark the twilight is: 0 with the sun 2 degrees down, 1 from 12 down (the game's night
// bottoms out at -18 at 1:30; sky.wgsl's band and faint field take the same ramp).
fn deep_night() -> f32 {
    return smoothstep(-0.035, -0.21, sky.sun_dir.y);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32, @location(0) eq: vec4f, @location(1) colour: vec4f) -> V {
    var o: V;
    o.pos = vec4f(2.0, 2.0, 0.0, 1.0);
    let night_f = sky.night.y;
    // world = the inverse of star_rot (world -> J2000 equatorial), a rotation: its transpose
    let rot = mat3x3f(sky.star_rot0.xyz, sky.star_rot1.xyz, sky.star_rot2.xyz);
    let dir = transpose(rot) * eq.xyz;
    if (night_f <= 0.001 || dir.y <= 0.0) { return o; }
    // THE MOON (2026-12-03): no star shows through its disc, and a bright moon's glare takes the
    // faint ones out of the whole sky (the limiting magnitude rises by up to two) and the near ones
    // round it.
    let to_moon = length(dir - sky.moon_dir.xyz);
    if (sky.moon_dir.y > -0.02 && to_moon < sky.moon_dir.w * 1.08) { return o; }
    let moon_sky = min(dot(sky.moon_halo.rgb, vec3f(0.2126, 0.7152, 0.0722)) * 18.0, 1.0);
    // The twilight's limiting magnitude: the bright stars come out first.
    let mag_lim = mix(1.0, 6.6, deep_night()) - 2.0 * moon_sky;
    var seen = smoothstep(mag_lim + 0.6, mag_lim - 0.6, eq.w) * night_f;
    seen *= 1.0 - min(moon_sky * 2.0 * exp(-to_moon / 0.08), 0.9);
    if (seen <= 0.0) { return o; }

    // The air: extinction (per channel, so low stars redden) and the twinkle.
    let x = airmass(dir.y);
    let ext = pow(vec3f(10.0), -0.4 * EXT_K * (x - 1.0));
    let fade = smoothstep(0.015, 0.12, dir.y);
    let tw_depth = min(TWINKLE_ZENITH + TWINKLE_PER_AIRMASS * (x - 1.0), TWINKLE_MAX);
    let rate = mix(1.0, 0.55, saturate((x - 1.0) / 8.0));
    let t = sky.night.z * rate;
    let h0 = hash11(ii * 3u + 1u) * 6.2832;
    let h1 = hash11(ii * 3u + 2u) * 6.2832;
    let f0 = 1.3 + hash11(ii * 3u + 3u) * 1.6;
    // Each channel its own phase as the air thickens: a low bright star flashes colours.
    let chroma = vec3f(-1.0, 0.0, 1.0) * saturate((x - 1.5) * 0.12);
    let w = (sin(t * f0 + h0 + chroma) + 0.6 * sin(t * f0 * 2.37 + h1 - chroma) + 0.35 * sin(t * f0 * 4.11 + h0 * 1.7)) / 1.95;
    let twinkle = 1.0 + tw_depth * w;

    // The star's energy, in units of (linear radiance x pixels).
    let energy = STAR_REF_PEAK * 6.2832 * STAR_SIGMA * STAR_SIGMA * pow(10.0, -0.4 * STAR_GAMMA * (eq.w - STAR_REF_MAG));
    let tint = colour.rgb * ext * twinkle * seen * fade;
    let halo_e = energy * HALO_SHARE * smoothstep(HALO_MAG, HALO_MAG - 2.5, eq.w);
    let core_e = energy - halo_e;
    // A core may not pass PEAK_MAX in any channel: past it the star widens, keeping its energy.
    let cmax = max(max(tint.r, tint.g), max(tint.b, 1e-4));
    let sigma = max(STAR_SIGMA, sqrt(core_e * cmax / (6.2832 * PEAK_MAX)));
    o.core = tint * core_e / (6.2832 * sigma * sigma);
    let halo_r = HALO_PX * (1.0 + 0.25 * max(0.0, HALO_MAG - eq.w));
    o.k = vec3f(0.5 / (sigma * sigma), halo_e * cmax / (6.2832 * halo_r * halo_r), 1.0 / halo_r);
    o.dir = dir;

    // The quad: wide enough for the core to 3.2 sigma and the halo to where it is a 255th of its peak.
    var r = 3.2 * sigma + 0.5;
    if (halo_e > 0.0) { r = max(r, halo_r * log(max(o.k.y * 255.0, 1.0))); }
    let corner = vec2f(f32(vi & 1u), f32((vi >> 1u) & 1u)) * 2.0 - 1.0;
    // a direction, not a point: w = 0 leaves the eye's translation out
    let clip = g.view_proj * vec4f(dir, 0.0);
    if (clip.w <= 0.0) { return o; }
    o.off = corner * r;
    o.pos = vec4f(clip.xy + corner * r * 2.0 * g.viewport.zw * clip.w, 0.0, clip.w);
    return o;
}

@fragment
fn fs(i: V) -> @location(0) vec4f {
    let d2 = dot(i.off, i.off);
    let core = i.core * exp(-d2 * i.k.x);
    // the halo, in the core's colour (its normalised tint)
    let tint = i.core / max(max(i.core.r, i.core.g), max(i.core.b, 1e-6));
    let halo = tint * i.k.y * exp(-sqrt(d2) * i.k.z);
    var col = core + halo;
    // The deck over the stars, and the dawn mist in front of them, as the sky pass has them.
    let deck = cloud_deck(i.pos.xy * g.viewport.zw);
    col *= (1.0 - deck.a) * (1.0 - sky_mist(i.dir, g.cam_pos.y - g.mist.y));
    return vec4f(col, 0.0);
}
