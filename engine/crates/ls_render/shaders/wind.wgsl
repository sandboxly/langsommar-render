// The wind. A port of game/shaders/veg_wind.gdshaderinc and of the two vertex paths that used
// it: nordic_tree.gdshader's Pivot Painter chain (trees, shrubs, ferns, reeds) and
// clutter.gdshader's `foliage_wind` (grass, flowers, the water plants).
//
// Everything is computed in the MESH's own space from the vertex's REST position, so a plant
// is the same shape in the scene pass and in every shadow cascade. The including shader
// declares group 1 bindings 2 and 3 through this file.

struct Pivot {
    pos_parent: vec4f,   // the joint, metres in mesh space; w: the parent's index (itself: a root)
    axis_extent: vec4f,  // the element's direction; w: its length
    chain: vec4i,        // the element chain, itself first, its root last, -1 past it (flora.rs gpu_pivots)
}
//#include "wind_tree.wgsl"
@group(1) @binding(2) var<storage, read> wind_meshes: array<WindMesh>;
@group(1) @binding(3) var<storage, read> pivots: array<Pivot>;
// Each placement's `TreeWind` this frame, written by the cull of every view that draws it.
@group(1) @binding(9) var<storage, read> tree_winds: array<TreeWind>;

fn rotate_about(v: vec3f, axis: vec3f, ang: f32) -> vec3f {
    let c = cos(ang);
    let s = sin(ang);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

struct Blown {
    pos: vec3f,
    normal: vec3f,
}

// `rest`, `normal`: mesh space. `elem`: the vertex's element in its tree's pivot table.
// `phase`: the ground cover's per-vertex phase. `origin_scale`, `quat`: the instance.
// `leaf`: the surface is leaves. `eye_time`: the CAMERA's position (also in a shadow pass:
// the fade is by distance from the player) and the wind clock. `wind`: x scale (0.25 calm ..
// 1.5 storm), y strength (0.15 at noon).
fn blow(rest: vec3f, normal: vec3f, elem: i32, phase: f32, mesh: u32, origin_scale: vec4f, quat: vec4f, leaf: bool, eye_time: vec4f, wind: vec4f) -> Blown {
    var out: Blown;
    out.pos = rest;
    out.normal = normal;
    let wm = wind_meshes[mesh];
    let wc = eye_time.w;
    let root = origin_scale.xz;
    if (wm.a.x > 1.5) {
        // ---- foliage_wind: the blade leans downwind by the square-ish of its height.
        let height = wm.b.x;
        let bend = pow(clamp(rest.y / height, 0.0, 1.0), 1.7);
        let ph = origin_scale.x * 0.14 + origin_scale.z * 0.11 + phase * wm.b.w;
        let t = wc * wm.b.z;
        let gust = grass_gust(root, wc);
        let sway = sin(t + ph) * 0.72 + sin(t * 1.83 + ph * 2.1) * 0.28;
        let force = bend * wm.b.y * gust * (wind.x + wm.c.x);
        let push = vec3f(TREE_WIND_DIR.x, 0.0, TREE_WIND_DIR.y) * (0.45 + 0.55 * sway) + vec3f(-TREE_WIND_DIR.y, 0.0, TREE_WIND_DIR.x) * 0.4 * cos(t * 0.87 + ph * 1.3);
        let d = quat_inv_rotate(quat, push) * force / max(origin_scale.w, 1e-3);
        out.pos = rest + d;
        out.pos.y -= dot(d, d) * 0.5 / height;
        return out;
    }
    if (wm.a.x < 0.5) { return out; }

    // ---- the Pivot Painter chain
    return blow_chain(rest, normal, elem, wm, leaf, wc, tree_wind(wm, origin_scale, quat, eye_time, wind));
}

// `blow` for a placement whose `TreeWind` the cull wrote this frame (`inst`, its index): a tree's
// chain without the per-tree work, anything else as `blow`.
fn blow_drawn(rest: vec3f, normal: vec3f, elem: i32, phase: f32, mesh: u32, inst: u32, origin_scale: vec4f, quat: vec4f, leaf: bool, eye_time: vec4f, wind: vec4f) -> Blown {
    let wm = wind_meshes[mesh];
    if (wm.a.x > 0.5 && wm.a.x < 1.5) {
        return blow_chain(rest, normal, elem, wm, leaf, eye_time.w, tree_winds[inst]);
    }
    return blow(rest, normal, elem, phase, mesh, origin_scale, quat, leaf, eye_time, wind);
}

// The chain of one vertex, from its placement's TreeWind.
fn blow_chain(rest: vec3f, normal: vec3f, elem: i32, wm: WindMesh, leaf: bool, wc: f32, tw: TreeWind) -> Blown {
    var out: Blown;
    out.pos = rest;
    out.normal = normal;
    let ww = tw.a.w;
    let wt = tw.b.w;
    if (ww <= 0.0 && wt <= 0.0) { return out; }
    let wl = tw.a.xyz;
    let t = wc * TREE_WIND_SPEED;
    let base = i32(wm.a.y);
    // The element chain, own element first, root last (parent == self): one load, made on the
    // CPU (flora.rs `gpu_pivots`). Walking the parents here was four dependent reads a vertex.
    let chain = pivots[base + elem].chain;
    let n = select(select(select(4, 3, chain.w < 0), 2, chain.z < 0), 1, chain.y < 0);
    var v = rest;
    var nrm = normal;
    var tip = 0.0;
    // Past the fade (ww 0) every level but the trunk turns by an angle of exactly zero and the
    // quiver adds exactly zero: start at the root, the same bits for a fraction of the work
    // (most of a forest's vertices stand there; docs/perf-2026-12.md, the Arbor trees).
    // (`tip` is only the quiver's, which ww zeroes.)
    let k0 = select(0, n - 1, ww <= 0.0);
    // Innermost first, each about its own REST pivot: the parent's rotation then carries the
    // already-swung child with it, which is the hierarchy, composed.
    for (var k = k0; k < n; k++) {
        let id = chain[k];
        let depth = n - 1 - k;
        let p = pivots[base + id].pos_parent.xyz;
        let ax = pivots[base + id].axis_extent;
        let ph = dot(p, vec3f(1.37, 0.71, 2.13)) + f32(id) * 0.618;
        // The angle grows along the element, so it FLEXES from a joint that stays put.
        let along = clamp(dot(rest - p, ax.xyz) / max(ax.w, 0.05), 0.0, 1.0);
        if (k == 0) { tip = along; }
        var raxis: vec3f;
        var ang: f32;
        if (depth == 0 && wm.c.y < 0.5) {
            let tc = cross(vec3f(0.0, 1.0, 0.0), wl);
            raxis = vec3f(1.0, 0.0, 0.0);
            if (dot(tc, tc) > 1e-4) { raxis = normalize(tc); }
            ang = tw.b.x * along;
        } else {
            let c = cross(ax.xyz, wl);
            raxis = normalize(cross(ax.xyz, vec3f(0.0, 1.0, 0.0)) + vec3f(1e-4));
            if (dot(c, c) > 0.01) { raxis = normalize(c); }
            // Longer limbs swing slower: a pendulum's frequency goes as 1/sqrt(length).
            let freq = 1.6 / sqrt(max(ax.w, 0.25));
            var amp = wm.b.z;
            if (depth == 1 || wm.c.y > 0.5) { amp = wm.b.y; }
            let pt = t * freq + ph - tw.b.z;
            ang = amp * tw.b.y * (0.35 + 0.65 * (0.7 * sin(pt) + 0.3 * sin(pt * 2.3))) * along;
        }
        v = p + rotate_about(v - p, raxis, ang);
        nrm = rotate_about(nrm, raxis, ang);
    }
    // The leaves' own quiver, zero at the joint.
    if (wm.b.w > 0.0 && leaf) {
        let q = rest * vec3f(2.3, 1.7, 3.1);
        v += vec3f(sin(t * 5.0 + q.x + q.y), 0.5 * sin(t * 6.3 + q.y + q.z), sin(t * 4.1 + q.z + q.x)) * wm.b.w * tw.b.y * tip;
    }
    out.pos = v;
    out.normal = nrm;
    return out;
}
