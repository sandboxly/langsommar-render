// THE EYE'S ADAPTATION (exposure.rs; the lighting regrade, 2026-12-10). One workgroup meters the
// frame the grade is about to read (linear, before its clamp) and moves the exposure toward what
// it wants; post.wgsl multiplies it in before the clamp. Self-contained: no globals.
//
// THE METER: 1024 taps (256 threads x 4, a 32 x 32 grid, each tap at the centre of its cell) of
// log2 luminance into a 64-bin histogram, weighted toward the centre of the frame, the darkest
// LOW_TRIM and the brightest HIGH_TRIM of the weight left out (the sun's disc, a bright sky
// through a crown, a black doorway: none of them may pump the exposure), the rest averaged in log.
// THE ADAPTATION, in log2 exposure: toward a brighter scene (the exposure falls) fast, toward a
// darker one slowly, as an eye; clamped between a floor and a ceiling so the night stays night and
// a room stays a little dim.

struct Params {
    // x: dt (s); y: mode (0 adapt, 1 snap to the target, 2 fixed); z: the fixed exposure; w: 1 = the
    // state is fresh (snap once)
    a: vec4f,
    // x: log2 of the reference luminance; y: the adaptation's strength (1 full, 0 none); z: log2
    // floor; w: log2 ceiling
    b: vec4f,
    // x: tau toward brighter (s); y: tau toward darker (s); z: the centre weight's fall; w: unused
    c: vec4f,
}

// x: the exposure now (linear); y: the metered log2 luminance; z: the target (linear); w: taps used
struct State { v: vec4f }

@group(0) @binding(0) var frame: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> state: State;
@group(0) @binding(2) var<uniform> p: Params;
// The scene's depth (reverse-Z, the sky at 0): the sky weighs SKY_WEIGHT, so a beach looking out
// over the lake is metered on the beach, not the sky.
@group(0) @binding(3) var depth: texture_depth_2d;
const SKY_WEIGHT = 0.25;

const BINS = 64u;
const LOG_MIN = -14.0;
const LOG_MAX = 4.0;
const LOW_TRIM = 0.08;
const HIGH_TRIM = 0.12;
const LUMA = vec3f(0.2126, 0.7152, 0.0722);

var<workgroup> hist: array<atomic<u32>, BINS>;

@compute @workgroup_size(16, 16)
fn meter(@builtin(local_invocation_index) li: u32, @builtin(local_invocation_id) lid: vec3u) {
    if (li < BINS) { atomicStore(&hist[li], 0u); }
    workgroupBarrier();
    let size = vec2f(textureDimensions(frame));
    for (var k = 0u; k < 4u; k++) {
        let cell = vec2u(lid.x * 2u + (k & 1u), lid.y * 2u + (k >> 1u));
        let uv = (vec2f(cell) + 0.5) / 32.0;
        let px = vec2i(uv * size);
        let c = textureLoad(frame, px, 0).rgb;
        let lum = max(dot(c, LUMA), 1e-5);
        let t = clamp((log2(lum) - LOG_MIN) / (LOG_MAX - LOG_MIN), 0.0, 0.9999);
        let d = (uv - 0.5) * vec2f(1.0, 0.75);
        let sky = textureLoad(depth, vec2i(uv * vec2f(textureDimensions(depth))), 0) <= 0.0;
        let w = max(1.0 - p.c.z * dot(d, d) * 4.0, 0.1) * select(1.0, SKY_WEIGHT, sky);
        atomicAdd(&hist[u32(t * f32(BINS))], u32(w * 256.0));
    }
    workgroupBarrier();
    if (li != 0u) { return; }
    var total = 0.0;
    for (var i = 0u; i < BINS; i++) { total += f32(atomicLoad(&hist[i])); }
    let lo = total * LOW_TRIM;
    let hi = total * (1.0 - HIGH_TRIM);
    var below = 0.0;
    var sum = 0.0;
    var wsum = 0.0;
    for (var i = 0u; i < BINS; i++) {
        let n = f32(atomicLoad(&hist[i]));
        // the share of this bin inside [lo, hi] of the cumulative weight
        let take = max(min(below + n, hi) - max(below, lo), 0.0);
        let centre = LOG_MIN + (f32(i) + 0.5) / f32(BINS) * (LOG_MAX - LOG_MIN);
        sum += take * centre;
        wsum += take;
        below += n;
    }
    let metered = select(p.b.x, sum / max(wsum, 1e-4), wsum > 0.0);
    // The target: the reference over the metered, by the adaptation's strength, in log2.
    let target_log = clamp((p.b.x - metered) * p.b.y, p.b.z, p.b.w);
    var now_log = log2(max(state.v.x, 1e-4));
    if (p.a.y > 1.5) {
        now_log = log2(max(p.a.z, 1e-4));
    } else if (p.a.y > 0.5 || p.a.w > 0.5 || !(state.v.x > 0.0)) {
        now_log = target_log;
    } else {
        let tau = select(p.c.y, p.c.x, target_log < now_log);
        now_log += (target_log - now_log) * (1.0 - exp(-p.a.x / max(tau, 1e-3)));
    }
    state.v = vec4f(exp2(now_log), metered, exp2(target_log), wsum);
}
