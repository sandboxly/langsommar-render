// The plants' surface, the parts of it that are pure functions of a material and a point: ONE
// definition (phase 73) for flora.wgsl's raster and the tracer's hit surface (pt_surface.wgsl),
// which hands them the same record numbers the raster's uniform holds (ls_rt material.rs). Only
// what differs between a fragment and a ray (a derivative against a ray's footprint) is the
// caller's.

// A cut's outline radius rides in the vertex alpha over this many metres (flora.rs
// CUT_RAD_MAX).
const CUT_RAD_SCALE = 2.0;

fn cut_hash(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}
fn cut_noise(p: vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(cut_hash(i), cut_hash(i + vec2f(1.0, 0.0)), f.x), mix(cut_hash(i + vec2f(0.0, 1.0)), cut_hash(i + vec2f(1.0, 1.0)), f.x), f.y);
}

// The ring count at `m` (metres from the pith): latewood lines 9 mm apart, bent by a slow noise.
// A caller fades them by how many rings its pixel spans (`aa`): fwidth in the raster, the ray's
// footprint over 9 mm in the tracer.
const RING_WIDTH = 0.009;
fn end_grain_rings(m: vec2f) -> f32 {
    return length(m) / RING_WIDTH + (cut_noise(m * 7.0) - 0.5) * 3.0 + (cut_noise(m * 31.0) - 0.5) * 0.8;
}

// nordic_tree.gdshader `end_grain`: a fresh saw cut. `rad`: the outline's radius here.
// Heartwood, sapwood, latewood, the pith, the cambium, and the bark as a dark rim. The colours
// are the record's (flora.wgsl Material): heart `tile.rgb`, sap `tint_gain.rgb` from `tile.w`
// of the radius, bark `grade.rgb`.
fn end_grain_colour(m: vec2f, rad: f32, rings: f32, aa: f32, heart: vec3f, sap: vec3f, sap_from: f32, bark: vec3f) -> vec3f {
    let rm = length(m);
    let r = rm / max(rad, 1e-3);
    let f = fract(rings);
    let late = smoothstep(0.62, 0.86, f) * (1.0 - smoothstep(0.9, 1.0, f));
    var col = mix(heart, sap, smoothstep(sap_from - 0.08, sap_from + 0.08, r));
    col *= 1.0 - 0.38 * late * aa;
    col *= mix(0.55, 1.0, smoothstep(0.003, 0.02, rm));
    let camb = smoothstep(0.86, 0.9, r) * (1.0 - smoothstep(0.9, 0.93, r));
    col = mix(col, vec3f(0.42, 0.40, 0.18), camb * 0.5);
    return mix(col, bark, smoothstep(0.9, 0.95, r));
}

// The bark's tile set: how much of the unique bark (against the tiling one) shows at `uv_y` up
// the trunk. `tile`: the material's (z the trunk's fade height, w 1 = blend the tile set in).
fn bark_unique_share(uv_y: f32, tile: vec4f) -> f32 {
    let r = clamp(uv_y / tile.z, 0.0, 1.0);
    return mix(1.0, clamp(4.0 * r * r, 0.0, 1.0), tile.w);
}

// nordic_tree.gdshader: the moss lies where the ORM's alpha puts it (`orm_a` times the
// material's `amount`, a prop's bark only), darker where the bark faces the eye and full at its
// silhouette. `facing`: the normal against the way back to the eye, 0..1.
fn bark_moss(col: vec3f, moss: vec3f, facing: f32, orm_a: f32, amount: f32) -> vec3f {
    return mix(col, moss * mix(0.6, 1.0, (1.0 - facing) * (1.0 - facing)), clamp(orm_a * amount, 0.0, 1.0));
}
