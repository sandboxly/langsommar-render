//#include "common.wgsl"

@group(1) @binding(0) var hdr: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;
// shafts.rs `Mask`, at half resolution: what fs_rays reads is the bright pass (fs_mask wrote
// it); what fs reads is the marched shafts (fs_rays wrote them).
@group(2) @binding(0) var shaft_tex: texture_2d<f32>;
// THE EYE'S ADAPTATION (exposure.rs, exposure.wgsl): x the exposure, multiplied in before the clamp.
struct AutoExposure { v: vec4f }
@group(3) @binding(0) var<storage, read> auto_exposure: AutoExposure;

struct V {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

// THE RECORDER'S CROP (docs/capture.md §3.2): the part of the frame the grade reads, in uv
// (corner and size). The whole frame by default; the recorder's pipeline is compiled with its
// crop (Renderer::regrade_crop), so a clip is graded straight into its own size.
override CROP_X: f32 = 0.0;
override CROP_Y: f32 = 0.0;
override CROP_W: f32 = 1.0;
override CROP_H: f32 = 1.0;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> V {
    var o: V;
    o.pos = fullscreen(vi);
    o.uv = vec2f(CROP_X, CROP_Y) + vec2f(o.pos.x * 0.5 + 0.5, 0.5 - o.pos.y * 0.5) * vec2f(CROP_W, CROP_H);
    return o;
}

// grading.gdshader, ported. Godot's tonemapper was LINEAR, and the grade ran on the
// display-encoded image, so: clamp, encode to sRGB, grade there, decode for the sRGB target.
const LIFT = 0.012;
const CONTRAST = 1.12;
const PIVOT = 0.5;
const SATURATION = 1.07;
const HIGHLIGHT_DESAT = 0.16;
const SHADOW_TINT = vec3f(0.276, 0.451, 0.687);
const HIGHLIGHT_TINT = vec3f(1.0, 0.855, 0.567);
const SPLIT = vec2f(0.04, 0.044);
const VIGNETTE = 0.22;
const GRAIN = 0.012;
const LUMA = vec3f(0.2126, 0.7152, 0.0722);
// gfx_settings.gd WARMTH: the grade's white balance ("a bit warmer"), red up, blue down,
// green a touch up, normalised to keep the luminance. Missing from this port until phase 28 B,
// and the cause of the flash's tone: Godot's white went cream (blue clipped ~13 % under red),
// the engine's stayed neutral, and every storm grey sat bluer than Godot's. An override: the
// value is renderer.rs `WARMTH` (0.055 since phase 97, a tad warmer than Godot's 0.04;
// `--warmth=` the lever), the post pipeline compiled with it.
override WARMTH: f32 = 0.055;

fn to_srgb(c: vec3f) -> vec3f {
    return mix(c * 12.92, 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, step(vec3f(0.0031308), c));
}

fn to_linear(c: vec3f) -> vec3f {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3f(2.4)), step(vec3f(0.04045), c));
}

// grading.gdshader `hue_rotate`: about the greyscale axis, `turns` in rotations.
fn hue_rotate(c: vec3f, turns: f32) -> vec3f {
    let a = turns * 6.2831853;
    let s = sin(a);
    let o = cos(a);
    let k = 0.5773503;
    let m = (1.0 - o) / 3.0;
    return vec3f(dot(c, vec3f(o + m, m - k * s, m + k * s)), dot(c, vec3f(m + k * s, o + m, m - k * s)), dot(c, vec3f(m - k * s, m + k * s, o + m)));
}

// shafts.gdshader, ported: the sun shafts and the analytic lens flare, which Godot draws as a
// canvas layer (2) under the grade (5). So it reads what the grade reads, the frame encoded for
// display and clamped, adds onto it (an 8-bit canvas: the sum clamps at white), and the grade
// then runs over the sum. THE ENGINE'S ONE DEPARTURE FROM GODOT, for cost: the bright pass
// (fs_mask) and the radial march over it (fs_rays: 48 taps, density 0.86, decay 0.97) run at
// half resolution, and the grade reads the marched shafts filtered. The flare's visibility keeps the full-resolution bright
// pass: its four taps are the same for every pixel (cheap), and on the half-resolution mask
// the disc came out from behind a trunk a step late (3.3 at the step where Godot reads 5.1).
// `rays` 2.4 and `flare` 1.6 are daylight_frame.gd's, `g.sun_color` its `sun_colour` (the
// linear colour, fed to the encoded image as Godot feeds it).
const SHAFT_SAMPLES = 48;
const SHAFT_THRESHOLD = 0.80;
const SHAFT_KNEE = 0.35;
const SHAFT_RADIUS = 0.85;
const SHAFT_DENSITY = 0.86;
const SHAFT_DECAY = 0.97;
const SHAFT_RAYS = 2.4;
const SHAFT_FLARE = 1.6;

fn shaft_aspect() -> f32 {
    return g.output.x * g.output.w;
}

// shafts.gdshader `bright_at`: the frame there over the threshold, fading out from the sun.
fn bright_at(uv: vec2f) -> vec3f {
    let c = to_srgb(clamp(textureSampleLevel(hdr, samp, uv, 0.0).rgb, vec3f(0.0), vec3f(1.0)));
    let b = smoothstep(SHAFT_THRESHOLD, SHAFT_THRESHOLD + SHAFT_KNEE, dot(c, LUMA));
    let d = (uv - g.shafts.xy) * vec2f(shaft_aspect(), 1.0);
    let falloff = 1.0 - smoothstep(0.0, SHAFT_RADIUS, length(d));
    return c * b * falloff * falloff;
}

// The march's read: the half-resolution bright pass, filtered (shafts.rs `Mask`).
fn bright_mask(uv: vec2f) -> vec3f {
    return textureSampleLevel(shaft_tex, samp, uv, 0.0).rgb;
}

fn disc_shape(uv: vec2f, centre: vec2f, radius: f32, softness: f32) -> f32 {
    let d = length((uv - centre) * vec2f(shaft_aspect(), 1.0));
    return 1.0 - smoothstep(radius * (1.0 - softness), radius, d);
}

fn ring_shape(uv: vec2f, centre: vec2f, radius: f32, width: f32) -> f32 {
    let d = length((uv - centre) * vec2f(shaft_aspect(), 1.0));
    return 1.0 - smoothstep(0.0, width, abs(d - radius));
}

// The shafts at `uv0`: the radial march toward the sun over the bright pass.
fn shaft_march(uv0: vec2f) -> vec3f {
    let sun_uv = g.shafts.xy;
    var uv = uv0;
    let stp = (uv0 - sun_uv) * (SHAFT_DENSITY / f32(SHAFT_SAMPLES));
    var sum = vec3f(0.0);
    var illumination = 1.0;
    for (var k = 0; k < SHAFT_SAMPLES; k++) {
        uv -= stp;
        sum += bright_mask(uv) * illumination;
        illumination *= SHAFT_DECAY;
    }
    return (sum / f32(SHAFT_SAMPLES)) * g.sun_color.rgb * SHAFT_RAYS * g.shafts.w * g.shafts.z;
}

// What the shafts layer adds at `uv` (display-encoded): the marched shafts (half resolution,
// filtered) and the flare.
fn sun_shafts(uv0: vec2f) -> vec3f {
    let on = g.shafts.z;
    let rays = SHAFT_RAYS * g.shafts.w;
    if (on < 0.001 || rays < 0.001) {
        return vec3f(0.0);
    }
    let sun_uv = g.shafts.xy;
    let sun_colour = g.sun_color.rgb;
    var col = textureSampleLevel(shaft_tex, samp, uv0, 0.0).rgb;
    let flare = SHAFT_FLARE * g.shafts.w;
    if (flare > 0.001) {
        var visible = 0.0;
        for (var k = 0; k < 4; k++) {
            let a = f32(k) * 1.5707963;
            visible += dot(bright_at(sun_uv + vec2f(cos(a), sin(a)) * 0.012), vec3f(0.333));
        }
        visible = clamp(visible * 0.25 * 3.0, 0.0, 1.0) * on;
        if (visible > 0.001) {
            let centre = vec2f(0.5);
            let to_centre = centre - sun_uv;
            var fl = vec3f(0.0);
            fl += disc_shape(uv0, sun_uv + to_centre * 0.35, 0.055, 0.9) * vec3f(0.55, 0.72, 0.95) * 0.30;
            fl += disc_shape(uv0, sun_uv + to_centre * 0.62, 0.028, 0.8) * vec3f(0.95, 0.80, 0.55) * 0.38;
            fl += disc_shape(uv0, sun_uv + to_centre * 1.00, 0.078, 1.0) * vec3f(0.80, 0.88, 0.72) * 0.16;
            fl += disc_shape(uv0, sun_uv + to_centre * 1.45, 0.040, 0.9) * vec3f(0.95, 0.72, 0.62) * 0.22;
            fl += disc_shape(uv0, sun_uv + to_centre * 1.85, 0.020, 0.7) * vec3f(0.70, 0.90, 0.85) * 0.26;
            fl += ring_shape(uv0, centre, 0.34, 0.06) * vec3f(0.72, 0.82, 0.95) * 0.07;
            fl += disc_shape(uv0, sun_uv, 0.10, 1.0) * sun_colour * 0.30;
            col += fl * sun_colour * visible * flare;
        }
    }
    return col;
}

// The bright pass, once a pixel of the half-resolution mask the march reads. Its texel centre
// falls between four of the frame's pixels, so the filtered fetch is their average.
@fragment
fn fs_mask(i: V) -> @location(0) vec4f {
    return vec4f(bright_at(i.uv), 1.0);
}

// The march, once a pixel of the half-resolution shafts the grade reads.
@fragment
fn fs_rays(i: V) -> @location(0) vec4f {
    return vec4f(shaft_march(i.uv), 1.0);
}

@fragment
fn fs(i: V) -> @location(0) vec4f {
    // THE TOADSTOOL (grading.gdshader, trip.gd): "slow, low-frequency, and LATERAL". A barrel
    // plus a travelling ripple, displaced INWARD so every fetch is inside the picture, and a
    // radial chromatic drift, zero at the centre where the crosshair lives.
    let trip = g.trip.x;
    let trip_t = g.trip.y;
    var hdr_c: vec3f;
    // Where the grade reads the frame (the toadstool warps the layer under it, shafts and all).
    var at = i.uv;
    if trip > 0.001 {
        let d0 = i.uv - 0.5;
        let r = length(d0);
        let wave = sin(r * 9.0 - trip_t * 0.9) * 0.055 + sin(i.uv.y * 5.0 + trip_t * 0.55) * 0.035;
        let k = (0.03 + r * r * 0.14 + wave * 0.10) * trip;
        let warped = i.uv - d0 * k;
        at = warped;
        let ca = (0.0010 + 0.0024 * (0.5 + 0.5 * sin(trip_t * 0.7))) * trip;
        hdr_c = vec3f(
            textureSampleLevel(hdr, samp, warped + d0 * ca, 0.0).r,
            textureSampleLevel(hdr, samp, warped, 0.0).g,
            textureSampleLevel(hdr, samp, warped - d0 * ca, 0.0).b);
    } else {
        hdr_c = textureSampleLevel(hdr, samp, i.uv, 0.0).rgb;
    }
    // The shafts layer under the grade, onto the encoded frame, clamped as the 8-bit canvas is.
    // The eye's exposure goes on the linear frame BEFORE the clamp (a bright frame's highlights come
    // back); daylight.rs's own (`grade.x`, the Godot game's) stays where Godot had it, after.
    hdr_c *= auto_exposure.v.x;
    var col = min(to_srgb(clamp(hdr_c, vec3f(0.0), vec3f(1.0))) + sun_shafts(at), vec3f(1.0));
    col *= pow(g.grade.x, 0.4545);
    let wb = vec3f(1.0 + WARMTH, 1.0 + 0.2 * WARMTH, 1.0 - 1.4 * WARMTH);
    col *= wb / dot(wb, LUMA);
    col = pow(max(col, vec3f(0.0)), vec3f(1.0 / g.grade.w));
    col = vec3f(LIFT) + col * (1.0 - LIFT);
    col = (col - PIVOT) * CONTRAST * g.grade.y + PIVOT;
    let l = clamp(dot(col, LUMA), 0.0, 1.0);
    let shadow_w = pow(1.0 - l, 2.0);
    let high_w = pow(l, 2.0);
    col += (SHADOW_TINT - 0.5) * shadow_w * SPLIT.x;
    col += (HIGHLIGHT_TINT - 0.5) * high_w * SPLIT.y;
    let grey = dot(col, LUMA);
    let sat = mix(SATURATION, 1.0 - HIGHLIGHT_DESAT * 0.35, high_w * HIGHLIGHT_DESAT) * g.grade.z;
    col = mix(vec3f(grey), col, sat);
    // The toadstool's colour, after the grade: "the grade is the August and must still be the
    // August underneath". A +/- 0.07 turn of hue and the saturation breathing.
    if trip > 0.001 {
        col = hue_rotate(col, sin(trip_t * 0.23) * 0.07 * trip);
        let breathe = 1.0 + (0.22 + 0.17 * sin(trip_t * 0.41)) * trip;
        col = mix(vec3f(dot(col, LUMA)), col, breathe);
    }
    let d = i.uv - 0.5;
    // ...and the corners pulse, slowly, up to about three times their usual depth.
    let vig = VIGNETTE * (1.0 + 2.0 * trip * (0.5 + 0.5 * sin(trip_t * 0.62)));
    col *= 1.0 - vig * dot(d, d) * 1.9;
    let n = fract(sin(dot(i.uv * 1024.0 + fract(g.cam_pos.w / 64.0) * 64.0, vec2f(12.9898, 78.233))) * 43758.5453);
    col += (n - 0.5) * GRAIN;
    return vec4f(to_linear(clamp(col, vec3f(0.0), vec3f(1.0))), 1.0);
}
