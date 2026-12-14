// GROUND-TRUTH AMBIENT OCCLUSION, the horizon pass. A port of game/shaders/ls_gtao.glsl
// (Jimenez et al. 2016, in the form Intel's XeGTAO ships), whose header is the argument: per
// pixel, a few SLICES through the view vector; in each, the highest horizon on either side is
// searched in the depth buffer, and the visible arc between the two is integrated against the
// cosine lobe of the normal projected into the slice, analytically. A flat surface is exactly
// 1 and a crease exactly as dark as the cosine-weighted sky it hides: not SSAO's halo.
//
// An occluder only counts while it is within the RADIUS in 3D. Normals are rebuilt from depth
// (on each axis the neighbour across the smaller step, so a silhouette pixel takes the surface
// it belongs to): half this world's materials override their normal for lighting, which is
// not the geometry AO is about.
//
// A fragment pass here where Godot's was compute: its outputs (two half floats; one byte) are
// not storage formats in WebGPU's core. Output: (visibility, linear depth) for the denoise.

struct Params {
    inv_proj: mat4x4f,   // inverse of the camera's projection, as rendered (reverse Z)
    a: vec4f,            // x radius (m), y falloff share, z px per metre at 1 m, w max radius (px)
    b: vec4f,            // xy size, z fade start (m), w fade end (m)
    c: vec4f,            // x power, y the denoise's depth tolerance; z, w: 1/proj.x.x, 1/proj.y.y
    d: vec4f,            // x: the near plane (m); y: this pass's pixels are this many of the frame's (1 or 2); z: slices; w: steps a side
    e: vec4f,            // x: the strength (the denoise's)
}
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var depth_tex: texture_depth_2d;

const PI = 3.14159265;
const HALF_PI = 1.57079633;
// Three slices of eight steps a side is the game's; the player's Low setting asks for fewer.

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(f32((vi << 1u) & 2u) * 2.0 - 1.0, f32(vi & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

fn fetch_d(p: vec2i) -> f32 {
    return textureLoad(depth_tex, clamp(p, vec2i(0), vec2i(pc.b.xy) - vec2i(1)), 0);
}

// A pixel and its depth, in view space. Pixels count down the screen and NDC counts up.
//
// Not through the inverse projection, as the GLSL did: for the engine's own projection
// (perspective, reverse Z, infinite far plane) the inverse is three multiplies. Depth d is
// near/d metres down -z; x and y follow from the pixel and the two focal terms. (Measured:
// it bought nothing, 11.44 -> 11.32 ms in the forest. The pass is bound by its fifty depth
// reads a pixel, not by arithmetic; what bought something was running it on fewer pixels.)
fn unproject(px: vec2f, d: f32) -> vec3f {
    let z = pc.d.x / max(d, 1e-7);
    let ndc = vec2f(px.x / pc.b.x * 2.0 - 1.0, 1.0 - px.y / pc.b.y * 2.0);
    return vec3f(ndc.x * pc.c.z * z, ndc.y * pc.c.w * z, -z);
}

fn vpos(p: vec2i) -> vec3f {
    return unproject(vec2f(p) + 0.5, fetch_d(p));
}

// The 4x4 ordered dither: sixteen slice rotations over a 4x4 block, which the 5x5 denoise
// averages back into one smooth value.
fn bayer4(p: vec2i) -> f32 {
    let m = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    return m[(p.y & 3) * 4 + (p.x & 3)] / 16.0;
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    // At half resolution each of this pass's pixels stands for a 2x2 of the frame's and reads
    // the frame's depth at its own corner of it; every radius below stays in the frame's pixels.
    let pix = vec2i(frag.xy) * i32(pc.d.y);
    let d = fetch_d(pix);
    if (d <= 0.0) {   // the sky: nothing to occlude
        return vec4f(1.0, 65000.0, 0.0, 0.0);
    }
    let P = unproject(vec2f(pix) + 0.5, d);
    let zlin = -P.z;
    let fade = smoothstep(pc.b.z, pc.b.w, zlin);
    let radius = pc.a.x;
    let screen_r = min(radius * pc.a.z / zlin, pc.a.w);
    if (fade >= 1.0 || screen_r < 2.0) {
        return vec4f(1.0, zlin, 0.0, 0.0);
    }

    let pl = vpos(pix + vec2i(-1, 0));
    let pr = vpos(pix + vec2i(1, 0));
    let pd = vpos(pix + vec2i(0, -1));
    let pu = vpos(pix + vec2i(0, 1));
    var dx = P - pl;
    if (abs(pr.z - P.z) < abs(P.z - pl.z)) { dx = pr - P; }
    var dy = P - pd;
    if (abs(pu.z - P.z) < abs(P.z - pd.z)) { dy = pu - P; }
    let V = normalize(-P);
    var N = normalize(cross(dx, dy));
    if (dot(N, V) < 0.0) { N = -N; }

    // The falloff (XeGTAO's): full weight to (1 - falloff) of the radius, none past it.
    let falloff_range = max(pc.a.y * radius, 1e-3);
    let falloff_from = radius - falloff_range;
    let falloff_mul = -1.0 / falloff_range;
    let falloff_add = falloff_from / falloff_range + 1.0;

    // Sixteen slice rotations over a 4x4 block at full resolution, for a 5x5 denoise; four
    // over a 2x2 at half, for a 3x3 (a 5x5 there would smear ten of the frame's pixels).
    var slice_noise = bayer4(vec2i(frag.xy)) + 1.0 / 32.0;
    if (pc.d.y > 1.5) {
        let q = vec2i(frag.xy) & vec2i(1);
        slice_noise = f32((q.x * 2 + q.y * 3) & 3) / 4.0 + 1.0 / 8.0;
    }
    let step_noise = fract(52.9829189 * fract(0.06711056 * f32(pix.x) + 0.00583715 * f32(pix.y)));

    let SLICES = i32(pc.d.z);
    let STEPS = i32(pc.d.w);
    var vis = 0.0;
    for (var s = 0; s < SLICES; s++) {
        let phi = (f32(s) + slice_noise) / f32(SLICES) * PI;
        let omega = vec2f(cos(phi), sin(phi));
        // The slice's direction in view space, from the projection itself: every angle is
        // measured from the view vector toward it, so no flip or handedness can turn a
        // horizon round.
        let q = unproject(vec2f(pix) + 0.5 + omega, d) - P;
        let ortho = normalize(q - dot(q, V) * V);
        let axis = cross(ortho, V);
        let proj_n = N - axis * dot(N, axis);
        let proj_len = length(proj_n);
        if (proj_len < 1e-4) {
            vis += 1.0;
            continue;
        }
        let cos_n = clamp(dot(proj_n, V) / proj_len, -1.0, 1.0);
        let n = sign(dot(proj_n, ortho)) * acos(cos_n);
        // The tangent plane is the lowest either horizon can be.
        let low_p = cos(n + HALF_PI);
        let low_m = cos(n - HALF_PI);
        var hc_p = low_p;
        var hc_m = low_m;
        for (var j = 0; j < STEPS; j++) {
            var t = (f32(j) + fract(step_noise + f32(j) * 0.618034)) / f32(STEPS);
            t *= t;   // denser near the pixel, where contact occlusion lives
            let off = max(t * screen_r, 1.5 + f32(j));
            let o = omega * off;
            let sp = vpos(vec2i(vec2f(pix) + 0.5 + o));
            let sm = vpos(vec2i(vec2f(pix) + 0.5 - o));
            let dp = sp - P;
            let dm = sm - P;
            let lp = length(dp);
            let lm = length(dm);
            let wp = clamp(lp * falloff_mul + falloff_add, 0.0, 1.0);
            let wm = clamp(lm * falloff_mul + falloff_add, 0.0, 1.0);
            hc_p = max(hc_p, mix(low_p, dot(dp, V) / max(lp, 1e-5), wp));
            hc_m = max(hc_m, mix(low_m, dot(dm, V) / max(lm, 1e-5), wm));
        }
        let h_p = n + clamp(acos(clamp(hc_p, -1.0, 1.0)) - n, -HALF_PI, HALF_PI);
        let h_m = n + clamp(-acos(clamp(hc_m, -1.0, 1.0)) - n, -HALF_PI, HALF_PI);
        let sin_n = sin(n);
        let arc_p = (cos_n + 2.0 * h_p * sin_n - cos(2.0 * h_p - n)) * 0.25;
        let arc_m = (cos_n + 2.0 * h_m * sin_n - cos(2.0 * h_m - n)) * 0.25;
        vis += proj_len * (arc_p + arc_m);
    }
    vis = clamp(vis / f32(SLICES), 0.0, 1.0);
    vis = mix(vis, 1.0, fade);
    return vec4f(vis, zlin, 0.0, 0.0);
}
