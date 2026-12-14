// GTAO's denoise. A port of game/shaders/ls_gtao_denoise.glsl: a 5x5 average that only takes
// neighbours at the pixel's own depth (so occlusion does not bleed across a silhouette),
// then the power that sets how hard a crease reads.
//
// It is also the UPSAMPLE when the horizon pass ran at half resolution: the output is always
// one texel per pixel of the frame, the pixel's depth is read from the frame's own depth
// buffer, and the 5x5 is taken on the horizon pass's grid around it.

struct Params {
    inv_proj: mat4x4f,
    a: vec4f,
    b: vec4f,            // xy the frame's size
    c: vec4f,            // x power, y depth tolerance (a share of the depth)
    d: vec4f,            // x: the near plane; y: the horizon pass's pixel in the frame's (1 or 2); z, w: the horizon pass's
    e: vec4f,            // x: the strength, how much of the occlusion is laid on (ao.rs STRENGTH)
}
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var raw_tex: texture_2d<f32>;
@group(0) @binding(2) var depth_tex: texture_depth_2d;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(f32((vi << 1u) & 2u) * 2.0 - 1.0, f32(vi & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let pix = vec2i(frag.xy);
    let d = textureLoad(depth_tex, pix, 0);
    if (d <= 0.0) { return vec4f(1.0); }   // the sky
    let zlin = pc.d.x / d;
    let size = vec2i(textureDimensions(raw_tex));
    let centre = pix / i32(pc.d.y);
    let tol = 1.0 / max(zlin * pc.c.y, 1e-4);
    var sum = 0.0;
    var wsum = 0.0;
    // 5x5 over a full-resolution horizon pass's sixteen rotations, 3x3 over a half one's four.
    var r = 2;
    if (pc.d.y > 1.5) { r = 1; }
    for (var y = -r; y <= r; y++) {
        for (var x = -r; x <= r; x++) {
            let q = clamp(centre + vec2i(x, y), vec2i(0), size - vec2i(1));
            let s = textureLoad(raw_tex, q, 0).rg;
            var wt = max(0.0, 1.0 - abs(s.y - zlin) * tol);
            if (x != 0 || y != 0) { wt *= 0.85; }
            sum += s.x * wt;
            wsum += wt;
        }
    }
    // Nothing at this depth among the neighbours (a thin thing against a far wall, at half
    // resolution): no occlusion is known for it, which is not the same as none.
    if (wsum < 1e-3) { return vec4f(1.0); }
    return vec4f(1.0 - pc.e.x * (1.0 - pow(sum / wsum, pc.c.x)), 0.0, 0.0, 1.0);
}
