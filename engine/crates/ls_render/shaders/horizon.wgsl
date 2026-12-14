// THE TERRAIN'S HORIZON TOWARD THE SUN (horizon.rs, 2026-12-10): per texel of the world's height
// map, the steepest rise of the ground toward the key light's azimuth, from HORIZON_NEAR metres out
// (nearer, the cascades see it), as a tangent, with how far off it stands and the texel's own
// height. common.wgsl `terrain_sun` compares the key light's elevation with it: so a ridge shades
// the valley behind it past the cascades' reach, and an evening's hills throw long shadows.

struct Params {
    dir: vec4f,    // xy: the unit plan direction toward the light; z: metres a texel; w: the side in texels
    march: vec4f,  // x: the first step (m); y: each step's growth; z: steps; w: the farthest (m)
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var heights: texture_2d<f32>;
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba16float, write>;

// The height map at a point in texels (bilinear, clamped at the edge).
fn height_at(t: vec2f) -> f32 {
    let n = i32(p.dir.w);
    let f = t - 0.5;
    let b = floor(f);
    let w = f - b;
    let i = vec2i(b);
    let h00 = textureLoad(heights, clamp(i, vec2i(0), vec2i(n - 1)), 0).r;
    let h10 = textureLoad(heights, clamp(i + vec2i(1, 0), vec2i(0), vec2i(n - 1)), 0).r;
    let h01 = textureLoad(heights, clamp(i + vec2i(0, 1), vec2i(0), vec2i(n - 1)), 0).r;
    let h11 = textureLoad(heights, clamp(i + vec2i(1, 1), vec2i(0), vec2i(n - 1)), 0).r;
    return mix(mix(h00, h10, w.x), mix(h01, h11, w.x), w.y);
}

@compute @workgroup_size(8, 8)
fn cs(@builtin(global_invocation_id) id: vec3u) {
    let n = u32(p.dir.w);
    if (id.x >= n || id.y >= n) { return; }
    let here = vec2f(id.xy) + 0.5;
    let h0 = textureLoad(heights, vec2i(id.xy), 0).r;
    var best = -10.0;
    var at = 1.0e4;
    var s = p.march.x;
    let steps = i32(p.march.z);
    for (var k = 0; k < steps; k++) {
        let q = here + p.dir.xy * (s / p.dir.z);
        if (any(q < vec2f(0.0)) || any(q > vec2f(f32(n)))) { break; }
        let t = (height_at(q) - h0) / s;
        if (t > best) {
            best = t;
            at = s;
        }
        s = min(s * p.march.y, p.march.w);
        if (s >= p.march.w) { break; }
    }
    textureStore(out_tex, vec2i(id.xy), vec4f(best, at, h0, 1.0));
}
