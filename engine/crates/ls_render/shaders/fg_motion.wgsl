// FRAME GENERATION, the motion pass (phase 85, 105; framegen.rs, ls_rt framegen.rs). Once per
// REAL frame, after the raster's layers, at the render's size: where each pixel of this frame (B)
// was in the last one (A), and where each pixel of A is in B. Godot's fg_motion.glsl, ported:
//
//   z_out     B's depth: x the depth buffer's value (reverse Z), y metres along the view axis
//   back_out  per pixel of B: xy the uv offset to the same point in A, z its depth there
//             (metres), w 0 when it was behind A's eye
//   fwd_out   per pixel of A: the same, towards B
//
// WHAT B KNOWS OF ITS OWN MOTION: what the scene pass wrote a velocity for (renderer.rs
// `VELOCITY`, kept while generating: the wind's sway of every plant on its near level or within
// flora.wgsl's VELOCITY_REACH, a felled trunk's fall, the skinned animals, the fliers, the lake's
// sheet); else the depth through both cameras (the eye's motion alone: the ground, the
// building, the props, the sky, the far plants, whose sway is a fraction of a pixel). Phase 85
// took the path tracer's own motion record for the wind's plants; on the raster the velocity
// target is that record. A's motion towards B is the two cameras alone, as Godot's: A has no
// record of where its points went.
//
// EVERY CAMERA HERE IS THE CLEAN ONE (ls_rt framegen.rs `Motion`): the pictures A and B are the
// temporal resolve's, where a pixel stands at its unjittered place, and the velocity is measured
// from there too (common.wgsl `velocity`). The depth was drawn jittered, so a depth read here sits
// up to half a pixel from the point it is unprojected as: a sub-pixel slip in depth only, which
// the generator's same-surface band absorbs; an offset measured from the jittered place would
// move the whole generated frame by the jitter, a different sub-pixel every frame.
//#include "common.wgsl"

@group(1) @binding(0) var depth_tex: texture_depth_2d;
@group(1) @binding(1) var vel_tex: texture_2d<f32>;
@group(1) @binding(2) var z_prev: texture_2d<f32>;
@group(1) @binding(3) var<uniform> fm: FgMotion;
@group(1) @binding(4) var z_out: texture_storage_2d<rg32float, write>;
@group(1) @binding(5) var back_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(6) var fwd_out: texture_storage_2d<rgba16float, write>;

// A point (homogeneous: the sky is a direction, w 0) through `to_clip`, as an offset from `uv`
// and its depth there.
fn moved(world: vec4f, to_clip: mat4x4f, uv: vec2f, z_here: f32, sky: bool) -> vec4f {
    // A point is divided through first: an undivided one projects to the same place, but its
    // clip w (the depth compared against the other frame's) is scaled by the inverse's w, and
    // the generator then found almost nothing in the other frame (phase 85's first strips: the
    // answer view green, B's colour alone, over nearly the whole forest).
    let c = to_clip * select(world / world.w, world, sky);
    if (c.w < 1e-3) {
        return vec4f(0.0, 0.0, z_here, 0.0);
    }
    let there = vec2f(c.x, -c.y) / c.w * 0.5 + 0.5;
    return vec4f(clamp(there - uv, vec2f(-FG_MV_MAX), vec2f(FG_MV_MAX)), select(c.w, FG_SKY_Z, sky), 1.0);
}

// Metres along the view axis of a depth-buffer value through a clip-to-world inverse and its
// world-to-clip (the clip's w).
fn metres(ndc: vec2f, d: f32, inv: mat4x4f, vp: mat4x4f) -> f32 {
    if (d <= 0.0) {
        return FG_SKY_Z;
    }
    let w = inv * vec4f(ndc, d, 1.0);
    return (vp * vec4f(w.xyz / w.w, 1.0)).w;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(textureDimensions(z_out));
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let p = vec2i(id.xy);
    let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    // ---- B: this frame
    let d = textureLoad(depth_tex, p, 0);
    let sky = d <= 0.0;
    let z = metres(ndc, d, fm.inv_vp_cur, fm.vp_cur);
    textureStore(z_out, p, vec4f(d, z, 0.0, 0.0));
    var back = vec4f(0.0, 0.0, z, 1.0);
    if (d < FG_HAND_DEPTH) {
        let wh = fm.inv_vp_cur * vec4f(ndc, d, 1.0);
        // The eye's motion alone: the point through last frame's (clean) camera.
        back = moved(wh, g.prev_view_proj, uv, z, sky);
        let vel = textureLoad(vel_tex, p, 0).xy;
        if (fm.flags.z > 0.5 && vel.x < VELOCITY_NONE * 0.5 && !velocity_reactive(vel)) {
            // Moving on its own: its velocity (common.wgsl `velocity`, from the unjittered
            // place to last frame's) is the offset back to A.
            back = vec4f(clamp(vel, vec2f(-FG_MV_MAX), vec2f(FG_MV_MAX)), back.z, back.w);
        }
    }
    textureStore(back_out, p, back);

    // ---- A: the last frame, towards this one (the two cameras alone)
    var fwd = vec4f(0.0, 0.0, FG_SKY_Z, 0.0);
    if (fm.flags.x > 0.5) {
        let za = textureLoad(z_prev, p, 0);
        fwd = vec4f(0.0, 0.0, za.y, 1.0);
        if (za.x < FG_HAND_DEPTH) {
            let wh = fm.inv_vp_prev * vec4f(ndc, za.x, 1.0);
            fwd = moved(wh, fm.vp_cur, uv, za.y, za.x <= 0.0);
        }
    }
    textureStore(fwd_out, p, fwd);
}
