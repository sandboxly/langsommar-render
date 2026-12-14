// SCREEN-SPACE SUBSURFACE SCATTERING (2026-12-08; sss.rs; RENDERING.CLAUDE.md "SUBSURFACE"): the
// SUBSURFACE kind's diffuse light, spread under the surface on the effects row's High. Jimenez's
// separable SSS: two passes of 17 taps, H then V, over the GATHER target props.wgsl `fs_gather`
// wrote (rgb: the kind's fogged front-diffuse term D, a: the material's profile, 0 none: the target
// is its own mask). The V pass ADDS blur(D) - D to the frame, so the flame inside, the
// transmission, the specular and the fog's inscatter stay as the scene pass shaded them.
// - THE KERNEL is a profile's (sss.rs `kernel`): per channel Burley's normalized-diffusion shape
//   along a line, taps at +-R (k/8)^2 metres, R = 3 x the red reach, weighted by their span and
//   normalised per channel.
// - WORLD TO SCREEN: the taps' metres in pixels at the centre's depth, the reach capped at
//   `cap_px` (a candle at the eye does not run away in cost; its taps spread wider).
// - FOLLOW-SURFACE: a tap of another profile (or none) is the centre's own value, and a tap is
//   pulled back to it as its depth leaves the centre's by up to the reach: nothing bleeds across a
//   silhouette, onto the table behind or off it.

struct Params {
    a: vec4f,                     // x: proj_y (the projection's y scale), y: the cap (px), z: the near plane
    taps: array<vec4f, 136>,      // 8 profiles x 17 taps: rgb the weights, w the offset (m)
}
@group(0) @binding(0) var<uniform> pc: Params;
// what is blurred: the gather target (H) or the H pass's result (V)
@group(0) @binding(1) var src: texture_2d<f32>;
// the gather target: its alpha the mask and the profile, its rgb the centre's D (V subtracts it)
@group(0) @binding(2) var gather: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_depth_2d;

const TAPS: i32 = 17;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return vec4f(f32((vi << 1u) & 2u) * 2.0 - 1.0, f32(vi & 2u) * 2.0 - 1.0, 0.0, 1.0);
}

fn blur(frag: vec4f, dir: vec2f) -> vec3f {
    let pix = vec2i(frag.xy);
    let g0 = textureLoad(gather, pix, 0);
    let prof = i32(g0.a + 0.5);
    if (prof <= 0) { discard; }
    let size = vec2i(textureDimensions(src));
    let zc = pc.a.z / max(textureLoad(depth_tex, pix, 0), 1e-9);
    let base = (prof - 1) * TAPS;
    let reach = pc.taps[base + TAPS - 1].w;
    // metres to pixels here, and the cap
    let ppm = pc.a.x * f32(size.y) * 0.5 / zc;
    let shrink = min(1.0, pc.a.y / max(reach * ppm, 1e-4));
    let centre = textureLoad(src, pix, 0).rgb;
    var sum = vec3f(0.0);
    for (var k = 0; k < TAPS; k++) {
        let t = pc.taps[base + k];
        let q = clamp(pix + vec2i(round(dir * (t.w * ppm * shrink))), vec2i(0), size - 1);
        var s = textureLoad(src, q, 0).rgb;
        let same = abs(textureLoad(gather, q, 0).a - g0.a) < 0.5;
        let zq = pc.a.z / max(textureLoad(depth_tex, q, 0), 1e-9);
        s = select(centre, mix(s, centre, clamp(abs(zq - zc) / reach, 0.0, 1.0)), same);
        sum += t.xyz * s;
    }
    return sum;
}

@fragment
fn fs_h(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    return vec4f(blur(frag, vec2f(1.0, 0.0)), 1.0);
}

// Into the frame, blended One + One: what the blur moved (the alpha untouched).
@fragment
fn fs_v(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let d = textureLoad(gather, vec2i(frag.xy), 0).rgb;
    return vec4f(blur(frag, vec2f(0.0, 1.0)) - d, 0.0);
}
