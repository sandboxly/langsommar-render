//#include "common.wgsl"

// Sharpening: AMD's Robust Contrast-Adaptive Sharpening (RCAS, FidelityFX FSR 1, MIT), the
// pass FSR 2 runs after its resolve and Godot's `fsr_sharpness` drives (pausemenu.gd
// `_apply_sharpening`). Only the sharpener: FSR 1's spatial upscale was tried in the Godot game
// and rejected on its picture, and is not here.
//
// A cross of five reads; the negative lobe is as strong as the cross allows without any of
// the four neighbours taking the centre past black or white (that limit is what makes it
// "robust": no ringing past the range the neighbourhood already spans), times the sharpness,
// which is 2^-stops (`sharp.x`: 0 the sharpest, 2 nearly off). It runs on the square root of
// the colour, near enough the perceptual signal it was designed for, after the temporal
// resolve and before the grade.

@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

struct Sharp {
    con: vec4f,   // x: 2^-stops
}
@group(2) @binding(0) var<uniform> sharp: Sharp;

// FSR_RCAS_LIMIT: the lobe's ceiling, 0.25 - 1/16.
const LIMIT = 0.1875;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return fullscreen(vi);
}

fn at(p: vec2i) -> vec3f {
    let size = vec2i(textureDimensions(src));
    return sqrt(clamp(textureLoad(src, clamp(p, vec2i(0), size - vec2i(1)), 0).rgb, vec3f(0.0), vec3f(1.0)));
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let p = vec2i(frag.xy);
    let e4 = textureLoad(src, p, 0);
    let e = sqrt(clamp(e4.rgb, vec3f(0.0), vec3f(1.0)));
    let b = at(p + vec2i(0, -1));
    let d = at(p + vec2i(-1, 0));
    let f = at(p + vec2i(1, 0));
    let h = at(p + vec2i(0, 1));
    let mn4 = min(min(b, d), min(f, h));
    let mx4 = max(max(b, d), max(f, h));
    // How far each neighbour may pull before the centre leaves [0, 1].
    let hit_min = mn4 / max(4.0 * mx4, vec3f(1e-5));
    let hit_max = (vec3f(1.0) - mx4) / min(4.0 * mn4 - 4.0, vec3f(-1e-5));
    let lobe3 = max(-hit_min, hit_max);
    let lobe = max(-LIMIT, min(max(lobe3.r, max(lobe3.g, lobe3.b)), 0.0)) * sharp.con.x;
    let c = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    let lin = clamp(c, vec3f(0.0), vec3f(1.0));
    return vec4f(lin * lin, e4.a);
}
