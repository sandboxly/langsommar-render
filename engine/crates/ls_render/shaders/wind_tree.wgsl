// The wind's per-TREE half (docs/perf-2026-12.md, the Arbor trees): what is the same for every
// vertex of one placement in one frame. flora_cull.wgsl works it out once per drawn tree into
// `TreeWind` (flora.rs `tree_winds`); wind.wgsl's `blow` reads it, and works it out itself where
// no row stands for the placement (the previous frame's sway, for the TAA's velocity). Both run
// `tree_wind`, so both see the same values. Included by wind.wgsl and flora_cull.wgsl: no bindings.

struct WindMesh {
    a: vec4f,   // x: 0 still, 1 pivot chain, 2 ground cover; y: first pivot; z, w: fade near, far (m)
    b: vec4f,   // chain: trunk, branch, twig bend (rad), leaf flutter (m). cover: height, amount, speed, scatter
    c: vec4f,   // chain: x trunk_keep, y root_stems. cover: x calm
}
const TREE_WIND_DIR = vec2f(0.82, 0.57);
const TREE_WIND_SPEED = 1.1;
const TREE_GUST_VEL = vec2f(2.62, 1.82);
const TREE_GUST_CELL = 0.02;
const TREE_GUST_FLOOR = 0.25;
const TREE_WAVE = vec2f(0.61, 0.43);
const TREE_TRUNK_RATE = 1.2;

fn gust_hash(i: vec2i) -> f32 {
    var n = u32(i.x) * 374761393u + u32(i.y) * 668265263u;
    n = (n ^ (n >> 16u)) * 0x45d9f3bu;
    n = (n ^ (n >> 16u)) * 0x45d9f3bu;
    return f32(n ^ (n >> 16u)) / 4294967296.0;
}

// The gust field: 50 m cells of value noise drifting downwind at 3.2 m/s.
fn ls_gust(origin_xz: vec2f, wc: f32) -> f32 {
    let p = (origin_xz - wc * TREE_GUST_VEL) * TREE_GUST_CELL;
    let i = floor(p);
    var f = p - i;
    f = f * f * (3.0 - 2.0 * f);
    let c = vec2i(i);
    let n = mix(mix(gust_hash(c), gust_hash(c + vec2i(1, 0)), f.x), mix(gust_hash(c + vec2i(0, 1)), gust_hash(c + vec2i(1, 1)), f.x), f.y);
    return TREE_GUST_FLOOR + (1.0 - TREE_GUST_FLOOR) * n;
}

// THE GRASS'S GUST FRONTS (veg_wind.gdshaderinc `foliage_wind`): two waves of about 30 and 13 m
// crossing the meadow downwind at 3.2 m/s, 0.2 .. 1.0 (mean 0.6). ONE law: the scatter's ground
// cover bends by it (wind.wgsl `blow`), the dense cover (cover.wgsl) and the grass's sheen
// (grass_sheen.wgsl) read the same fronts, so the sheen's waves roll with the bend.
fn grass_gust(xz: vec2f, wc: f32) -> f32 {
    let along = dot(xz, TREE_WIND_DIR) - wc * 3.2;
    let across = dot(xz, vec2f(-TREE_WIND_DIR.y, TREE_WIND_DIR.x));
    return 0.6 + 0.28 * sin(along * 0.21 + across * 0.05) + 0.12 * sin(along * 0.47 - across * 0.17);
}

fn quat_inv_rotate(q: vec4f, v: vec3f) -> vec3f {
    let u = -q.xyz;
    return v + 2.0 * cross(u, cross(u, v) + q.w * v);
}

// One placement's wind this frame. a: the wind's direction in MESH space (xyz), `ww` the
// branches' share by distance (w). b: x the trunk's angle before `along` (wm.b.x * force * wt *
// its sway), y `force * ww * gust` (the branches' and the quiver's common factor), z the root's
// wave phase `dot(root, TREE_WAVE)`, w `wt` (the trunk's share: 0 with ww 0, nothing moves).
struct TreeWind {
    a: vec4f,
    b: vec4f,
}

fn tree_wind(wm: WindMesh, origin_scale: vec4f, quat: vec4f, eye_time: vec4f, wind: vec4f) -> TreeWind {
    var o: TreeWind;
    let wc = eye_time.w;
    let root = origin_scale.xz;
    let dist = distance(origin_scale.xyz, eye_time.xyz);
    let ww = 1.0 - smoothstep(wm.a.z, wm.a.w, dist);
    let wt = mix(ww, 1.0, wm.c.x);
    let gust = ls_gust(root, wc);
    let force = wind.y / 0.15 * (0.6 + 0.4 * wind.x / 0.25);
    // The wind in MESH space: every pivot is a mesh-space rest position.
    let wl = normalize(quat_inv_rotate(quat, vec3f(TREE_WIND_DIR.x, 0.0, TREE_WIND_DIR.y)));
    let wave = dot(root, TREE_WAVE);
    let sway = gust * (0.5 + 0.5 * sin(wc * TREE_TRUNK_RATE - wave));
    o.a = vec4f(wl, ww);
    o.b = vec4f(wm.b.x * force * wt * sway, force * ww * gust, wave, wt);
    return o;
}
