// The tracer's debug views (phase 72, `--rtview=<name>` or Godot's `--ptdbg=N`): the primary
// ray of every pixel traced through the scene's structures and its hit painted as one thing,
// into the frame's HDR target in place of the raster's scene (rt/debug.rs copies it there, so
// the views pass through the frame's grade like everything else). The ray leaves through the
// same jittered matrix the raster used this frame, so the agreement count compares a pixel with
// itself.
//#include "common.wgsl"
//#include "pt_scene.wgsl"
//#include "pt_surface.wgsl"

@group(3) @binding(0) var out_tex: texture_storage_2d<rgba16float, write>;
@group(3) @binding(1) var depth_tex: texture_depth_2d;
@group(3) @binding(2) var<storage, read_write> agree_counts: array<atomic<u32>>;

// Past the far shore (2.6 km): the eye's ray meets everything the island has.
const EYE_REACH = 100000.0;
// The distance view's log ramp ends here (m).
const DISTANCE_RAMP = 4000.0;
// What a missed ray paints: a dark sky, so a gap in the structures shows.
const MISS = vec3f(0.02, 0.03, 0.06);

// The tier view's colours: STATIC blue, MID green, DYN orange, WIND magenta.
fn tier_colour(t: u32) -> vec3f {
    if (t == RT_TIER_STATIC) { return vec3f(0.15, 0.35, 1.0); }
    if (t == RT_TIER_MID) { return vec3f(0.2, 0.85, 0.25); }
    if (t == RT_TIER_DYN) { return vec3f(1.0, 0.55, 0.1); }
    return vec3f(1.0, 0.2, 0.9);
}

// The agreement view: agree grey, the traced surface nearer red, farther blue, the raster's
// alone yellow, the trace's alone cyan, neither black.
fn agree_colour(c: u32) -> vec3f {
    if (c == RT_AGREE_AGREE) { return vec3f(0.35); }
    if (c == RT_AGREE_NEARER) { return vec3f(1.0, 0.1, 0.1); }
    if (c == RT_AGREE_FARTHER) { return vec3f(0.1, 0.3, 1.0); }
    if (c == RT_AGREE_RASTER_ONLY) { return vec3f(1.0, 0.9, 0.1); }
    if (c == RT_AGREE_TRACE_ONLY) { return vec3f(0.1, 0.9, 0.9); }
    return vec3f(0.0);
}

// ls_rt agree.rs `classify`, from the same constants. `raster` < 0: no depth there.
fn classify(raster: f32, traced: f32, found: bool) -> u32 {
    if (raster >= 0.0 && found) {
        if (abs(traced - raster) <= RT_AGREE_REL * raster + RT_AGREE_ABS) { return RT_AGREE_AGREE; }
        return select(RT_AGREE_FARTHER, RT_AGREE_NEARER, traced < raster);
    }
    if (raster >= 0.0) { return RT_AGREE_RASTER_ONLY; }
    if (found) { return RT_AGREE_TRACE_ONLY; }
    return RT_AGREE_SKY;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = vec2u(g.viewport.xy);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    // The pixel's centre through this frame's (jittered) matrix, as the raster drew it: NDC y
    // counts up where the pixel row counts down (the engine's y flip).
    let ndc = vec2f((f32(id.x) + 0.5) * g.viewport.z * 2.0 - 1.0, 1.0 - (f32(id.y) + 0.5) * g.viewport.w * 2.0);
    let eye = g.cam_pos.xyz;
    // Reverse-Z: depth 1 is the near plane.
    let near4 = g.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let near = near4.xyz / near4.w;
    let dir = normalize(near - eye);
    // The pixel's cone: the angle to the next pixel's ray, through the same matrix.
    let side4 = g.inv_view_proj * vec4f(ndc + vec2f(2.0 * g.viewport.z, 0.0), 1.0, 1.0);
    let spread = distance(side4.xyz / side4.w, near) / distance(near, eye);
    var h: RtHit;
    let found = rt_trace(eye, dir, distance(near, eye), EYE_REACH, rt.eye_mask, RT_RAY_EYE, &h);

    let dz = textureLoad(depth_tex, vec2i(id.xy), 0);
    var raster = -1.0;
    if (dz > 0.0) {
        let p4 = g.inv_view_proj * vec4f(ndc, dz, 1.0);
        raster = distance(p4.xyz / p4.w, eye);
    }
    let cls = classify(raster, h.t, found);
    atomicAdd(&agree_counts[cls], 1u);

    var col = MISS;
    if (rt.view == RT_VIEW_AGREE) {
        col = agree_colour(cls);
    } else if (found) {
        let s = rt_surface(h, eye, dir, spread);
        if (rt.view == RT_VIEW_NORMAL) {
            col = s.normal * 0.5 + 0.5;
        } else if (rt.view == RT_VIEW_DISTANCE) {
            col = vec3f(1.0 - clamp(log2(1.0 + h.t) / log2(1.0 + DISTANCE_RAMP), 0.0, 1.0));
        } else if (rt.view == RT_VIEW_TERRAIN) {
            // sand yellow, rock grey, turf green, mud brown; not the terrain: dark.
            let k = s.weights;
            col = select(vec3f(0.05), k.x * vec3f(0.95, 0.8, 0.35) + k.y * vec3f(0.5) + k.z * vec3f(0.15, 0.7, 0.15) + k.w * vec3f(0.4, 0.25, 0.1), s.lay == RT_LAYOUT_TERRAIN);
        } else if (rt.view == RT_VIEW_UV) {
            col = select(vec3f(0.05), vec3f(fract(s.uv), 0.0), s.has_uv);
        } else if (rt.view == RT_VIEW_ALBEDO) {
            col = rt_albedo(s, dir);
        } else if (rt.view == RT_VIEW_VCOL) {
            col = s.colour.rgb;
        } else if (rt.view == RT_VIEW_GLASS) {
            col = select(vec3f(0.3), vec3f(1.0, 0.0, 1.0), (mats[s.material].flags & RT_M_GLASS) != 0u);
        } else if (rt.view == RT_VIEW_TIER) {
            col = tier_colour(h.tier) * (0.55 + 0.45 * abs(s.normal.y));
        }
    }
    textureStore(out_tex, vec2i(id.xy), vec4f(col, 1.0));
}
