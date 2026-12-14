// Depth-only passes into a shadow cascade. Group 0 is the cascade's view, not the globals.
struct ShadowView {
    view_proj: mat4x4f,
    eye_time: vec4f,   // the CAMERA's position and the wind clock: a shadow sways with its plant
    wind: vec4f,
}
@group(0) @binding(0) var<uniform> sv: ShadowView;

// ---- the ground: positions only
@vertex
fn vs_terrain(@location(0) pos: vec3f) -> @builtin(position) vec4f {
    return sv.view_proj * vec4f(pos, 1.0);
}

// ---- plants: instanced from the cascade's own visible list, leaves cut by their atlas
struct Instance {
    pos_scale: vec4f,
    quat: vec4f,
    mesh: u32,
    p0: u32,
    p1: u32,
    p2: u32,
}
@group(1) @binding(0) var<storage, read> instances: array<Instance>;
@group(1) @binding(1) var<storage, read> visible: array<u32>;
//#include "wind.wgsl"
//#include "chain.wgsl"

struct Material {
    tint_gain: vec4f,
    tile: vec4f,
    kind: vec4f,
    grade: vec4f,
}
@group(2) @binding(0) var<uniform> mat: Material;
@group(2) @binding(1) var samp: sampler;
@group(2) @binding(2) var atlas: texture_2d<f32>;

struct V {
    @builtin(position) clip: vec4f,
    @location(0) uv: vec2f,
    // flora.wgsl's `fade`: how far through a dissolve between a tree's levels (flora_cull.wgsl
    // SAME_LEVEL), negative for the far level's copy. 0: none.
    @location(1) @interpolate(flat) fade: f32,
    // The clip w: 1 in a cascade (orthographic), the depth along the face's axis in a point
    // light's face (lamp_shadow.rs), which `fs_flora` reads.
    @location(2) w: f32,
}

// A plant's surface this near a point light (m along its face's axis) casts nothing into it: a
// bush whose leaves brushed a campfire's bulb blacked out the whole fire (MEASURED on Ekholm,
// 2026-12-08: the ground round the fire went dark, with no shadow shape at all). A cascade's w is
// 1, past it, so the sun's shadow is untouched.
const LAMP_PLANT_NEAR: f32 = 0.4;

fn rotate(q: vec4f, v: vec3f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

@vertex
fn vs_flora(@location(0) pos: vec3f, @location(1) normal: vec4f, @location(2) uv: vec2f, @builtin(instance_index) ii: u32) -> V {
    let entry = visible[ii];
    let inst = instances[entry & 0xffffffu];
    var o: V;
    o.fade = f32((entry >> 24u) & 0x3fu) / 63.0 * select(1.0, -1.0, (entry >> 31u) != 0u);
    let b = blow_drawn(pos, normal.xyz, i32(round(normal.w * 32767.0)), uv.x, inst.mesh, entry & 0xffffffu, inst.pos_scale, inst.quat, mat.kind.x > 0.5 && mat.kind.x < 1.5, sv.eye_time, sv.wind);
    o.clip = sv.view_proj * vec4f(inst.pos_scale.xyz + rotate(inst.quat, b.pos * inst.pos_scale.w), 1.0);
    o.uv = uv;
    o.w = o.clip.w;
    return o;
}

// flora.wgsl's `lod_cut` in the cascade's texels, without the temporal jitter (a cascade has
// none): the two copies take complementary texels of one noise, which the filtered lookup
// reads as a blend of the two shadows.
fn lod_cut(fade: f32, px: vec2f) -> bool {
    if (fade == 0.0) { return false; }
    let n = fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715))));
    if (fade > 0.0) { return n < fade; }
    return n >= -fade;
}

@fragment
fn fs_flora(i: V) {
    if (i.w < LAMP_PLANT_NEAR) { discard; }
    if (lod_cut(i.fade, i.clip.xy)) { discard; }
    // One mip down on purpose: a shadow needs the leaf's outline, not its veins.
    if (mat.kind.x > 0.5 && mat.kind.x < 2.5 && textureSampleLevel(atlas, samp, i.uv, 1.0).a < mat.kind.y) { discard; }
}

// ---- placed pieces: a matrix an instance
@vertex
fn vs_prop(@location(0) pos: vec3f, @location(3) m0: vec4f, @location(4) m1: vec4f, @location(5) m2: vec4f, @location(6) m3: vec4f) -> @builtin(position) vec4f {
    // A ghost casts nothing: it is thrown behind the far plane.
    let world = mat3x3f(m0.xyz, m1.xyz, m2.xyz) * pos + m3.xyz;
    return sv.view_proj * vec4f(world, 1.0) + vec4f(0.0, 0.0, m3.w * 1e6, 0.0);
}

// ---- placed pieces into a point light's shadow face (lamp_shadow.rs): a piece in hand (its last
// pose's w 1, props.rs `push_held_with`) casts nothing, or the torch would shade its own light
@vertex
fn vs_prop_lamp(@location(0) pos: vec3f, @location(3) m0: vec4f, @location(4) m1: vec4f, @location(5) m2: vec4f, @location(6) m3: vec4f, @location(11) p3: vec4f) -> @builtin(position) vec4f {
    let world = mat3x3f(m0.xyz, m1.xyz, m2.xyz) * pos + m3.xyz;
    let gone = select(m3.w, 1.0, p3.w == 1.0);
    // thrown past the far plane: a perspective w grows with the distance, so z must outrun it
    return sv.view_proj * vec4f(world, 1.0) + vec4f(0.0, 0.0, gone * 1e6, 0.0);
}

// ---- the building's members: a placed piece's, a rain chain swaying as it does in the scene
@vertex
fn vs_building(@location(0) pos: vec3f, @location(3) m0: vec4f, @location(4) m1: vec4f, @location(5) m2: vec4f, @location(6) m3: vec4f, @location(9) uv2: vec2f) -> @builtin(position) vec4f {
    let rest = mat3x3f(m0.xyz, m1.xyz, m2.xyz) * pos + m3.xyz;
    let world = rest + chain_sway(rest, uv2, sv.eye_time.w, sv.wind.x);
    return sv.view_proj * vec4f(world, 1.0) + vec4f(0.0, 0.0, m3.w * 1e6, 0.0);
}
