// FRAME GENERATION, the picture (phase 85, 105; framegen.rs, ls_rt framegen.rs): a frame BETWEEN
// the last two real ones, `t` of the way from A to B, from their finished pictures (graded, no
// interface), their depths and fg_motion.wgsl's motion. Godot's framegen.gdshader, ported.
//
// The in-between frame is found from both ends, because each frame knows only its own surfaces:
//   from B  which of B's pixels is at this spot at time t (a fixed point of B's motion), and
//           where that surface was in A;
//   from A  which of A's pixels is at this spot at time t, and where it went.
// Where a search finds its surface in the other frame too, the two colours are mixed; where it
// does not (the surface was hidden there), its own colour stands. Of two answers the NEARER
// surface wins, as it does on screen; B's unless A's is clearly nearer, because B's motion is
// the one that knows what moved besides the eye. Where neither search lands (a fast mover's
// smear, the screen's edge on a turn) the two frames are cross-faded in place. The interface is
// in neither frame: it is drawn over this, fresh (renderer.rs `fg_show`).

@group(0) @binding(0) var frame_a: texture_2d<f32>;
@group(0) @binding(1) var frame_b: texture_2d<f32>;
@group(0) @binding(2) var z_a: texture_2d<f32>;
@group(0) @binding(3) var z_b: texture_2d<f32>;
@group(0) @binding(4) var mv_back: texture_2d<f32>;
@group(0) @binding(5) var mv_fwd: texture_2d<f32>;
@group(0) @binding(6) var samp: sampler;
@group(0) @binding(7) var<uniform> fb: FgBlock;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

fn inside(u: vec2f) -> bool {
    return all(u >= vec2f(0.0)) && all(u <= vec2f(1.0));
}

// Nearest texel of a motion or depth image at `u` (they are not filtered: a mix of two
// surfaces' motions is neither's).
fn near(t: texture_2d<f32>, u: vec2f) -> vec4f {
    let s = vec2i(textureDimensions(t));
    return textureLoad(t, clamp(vec2i(floor(u * vec2f(s))), vec2i(0), s - 1), 0);
}

fn colour(t: texture_2d<f32>, u: vec2f) -> vec3f {
    return textureSampleLevel(t, samp, u, 0.0).rgb;
}

fn same(za: f32, zb: f32) -> bool {
    return abs(za - zb) < fb.z_tol * max(za, zb) + fb.z_abs;
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let res = vec2f(textureDimensions(frame_b));
    let p = frag.xy / res;
    let t = fb.t;
    let b0 = colour(frame_b, p);

    // From B: q is the pixel of B whose surface is at p at time t.
    let s = 1.0 - t;
    var q = p;
    var mb = near(mv_back, q);
    for (var i = 0u; i < fb.steps; i++) {
        q = p - s * mb.xy;
        mb = near(mv_back, q);
    }
    let ok1 = inside(q) && length((q + s * mb.xy - p) * res) < fb.found_px;
    let qa = q + mb.xy;
    let in_a = mb.w > 0.5 && inside(qa) && same(near(z_a, qa).y, mb.z);
    let cb = colour(frame_b, q);
    let c1 = select(cb, mix(colour(frame_a, qa), cb, t), in_a);
    let z1 = mix(mb.z, near(z_b, q).y, t);

    // From A: r is the pixel of A whose surface is at p at time t.
    var r = p;
    var mf = near(mv_fwd, r);
    for (var i = 0u; i < fb.steps; i++) {
        r = p - t * mf.xy;
        mf = near(mv_fwd, r);
    }
    let ok2 = inside(r) && length((r + t * mf.xy - p) * res) < fb.found_px;
    let rb = r + mf.xy;
    let in_b = mf.w > 0.5 && inside(rb) && same(near(z_b, rb).y, mf.z);
    let ca = colour(frame_a, r);
    let c2 = select(ca, mix(ca, colour(frame_b, rb), t), in_b);
    let z2 = mix(near(z_a, r).y, mf.z, t);

    var col = b0;
    // 0 both frames from B, 1 B alone, 2 A's, 3 neither.
    var took = 0u;
    if (ok1 && ok2) {
        let nearer = z2 < z1 * (1.0 - fb.z_tol) - fb.z_abs;
        col = select(c1, c2, nearer);
        took = select(select(1u, 0u, in_a), 2u, nearer);
    } else if (ok1) {
        col = c1;
        took = select(1u, 0u, in_a);
    } else if (ok2) {
        col = c2;
        took = 2u;
    } else {
        col = mix(colour(frame_a, p), b0, t);
        took = 3u;
    }
    if (fb.debug == FG_DEBUG_MOTION) {
        col = vec3f(abs(mb.xy) * 40.0, select(1.0, 0.0, mb.w > 0.5));
    } else if (fb.debug == FG_DEBUG_ANSWER) {
        var tint = array<vec3f, 4>(vec3f(1.0), vec3f(0.3, 1.0, 0.3), vec3f(0.3, 0.5, 1.0), vec3f(1.0, 0.2, 0.2));
        col *= tint[took];
    } else if (fb.debug == FG_DEBUG_ALONG) {
        // What is left between the two frames once B's motion is undone...
        col = select(vec3f(0.0, 0.0, 0.3), abs(cb - colour(frame_a, qa)) * 4.0, in_a);
    } else if (fb.debug == FG_DEBUG_STILL) {
        // ...against what is between them with no motion at all.
        col = abs(b0 - colour(frame_a, p)) * 4.0;
    }
    return vec4f(col, 1.0);
}
