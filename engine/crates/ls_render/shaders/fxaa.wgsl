//#include "common.wgsl"

// Antialiasing: FXAA, as the Godot project has it (`screen_space_aa=1`, MSAA off). The edge's
// direction from the four diagonal neighbours' luma, two then four taps along it, the wider
// blend kept only where it stays inside the neighbourhood's luma range.
//
// Where Godot runs it: after the tonemap, before the grade (grading.gdshader is a canvas layer
// over the finished frame). So this reads the scene clamped to display range, which is what
// the tonemap (linear) leaves, and the grade and its grain come after and stay sharp.

@group(1) @binding(0) var scene: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

const FXAA_REDUCE_MIN = 1.0 / 128.0;
const FXAA_REDUCE_MUL = 1.0 / 8.0;
const FXAA_SPAN_MAX = 8.0;

struct V {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> V {
    var o: V;
    o.pos = fullscreen(vi);
    o.uv = vec2f(o.pos.x * 0.5 + 0.5, 0.5 - o.pos.y * 0.5);
    return o;
}

fn tap(uv: vec2f) -> vec3f {
    return clamp(textureSampleLevel(scene, samp, uv, 0.0).rgb, vec3f(0.0), vec3f(1.0));
}

// Luma as the eye has it: the frame is linear here, FXAA's thresholds are perceptual.
fn luma(c: vec3f) -> f32 {
    return dot(sqrt(c), vec3f(0.299, 0.587, 0.114));
}

@fragment
fn fs(i: V) -> @location(0) vec4f {
    let px = g.viewport.zw;
    let m = tap(i.uv);
    let l_nw = luma(tap(i.uv + vec2f(-1.0, -1.0) * px));
    let l_ne = luma(tap(i.uv + vec2f(1.0, -1.0) * px));
    let l_sw = luma(tap(i.uv + vec2f(-1.0, 1.0) * px));
    let l_se = luma(tap(i.uv + vec2f(1.0, 1.0) * px));
    let l_m = luma(m);
    let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
    let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
    var dir = vec2f(-((l_nw + l_ne) - (l_sw + l_se)), (l_nw + l_sw) - (l_ne + l_se));
    let reduce = max((l_nw + l_ne + l_sw + l_se) * 0.25 * FXAA_REDUCE_MUL, FXAA_REDUCE_MIN);
    let rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + reduce);
    dir = clamp(dir * rcp, vec2f(-FXAA_SPAN_MAX), vec2f(FXAA_SPAN_MAX)) * px;
    let a = 0.5 * (tap(i.uv + dir * (1.0 / 3.0 - 0.5)) + tap(i.uv + dir * (2.0 / 3.0 - 0.5)));
    let b = a * 0.5 + 0.25 * (tap(i.uv + dir * -0.5) + tap(i.uv + dir * 0.5));
    let l_b = luma(b);
    if (l_b < l_min || l_b > l_max) { return vec4f(a, 1.0); }
    return vec4f(b, 1.0);
}
