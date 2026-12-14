// Bind group 0 of every pipeline: the frame's globals. One buffer, written once a frame.
struct Globals {
    view_proj: mat4x4f,       // what everything is rasterised through: with this frame's sub-pixel jitter when temporal antialiasing is on
    inv_view_proj: mat4x4f,   // its inverse: a pixel of THIS frame back to the world
    cam_pos: vec4f,     // xyz; w = time, seconds
    sun_dir: vec4f,     // xyz, TOWARD the sun; w = hour of day
    sun_light: vec4f,   // linear rgb times energy: what a surface facing the sun receives
    sun_color: vec4f,   // the sun's colour alone: the disc and the glow
    ambient: vec4f,     // the flat fill, colour times energy
    zenith: vec4f,
    horizon: vec4f,
    haze_near: vec4f,   // w = fog density per metre
    haze_far: vec4f,
    haze_sun: vec4f,
    viewport: vec4f,    // render width, height, 1/width, 1/height
    grade: vec4f,       // exposure, contrast gain, saturation gain, brightness gain
    shadow_vp: array<mat4x4f, 4>,
    shadow: vec4f,      // x: how many cascades (1, 2 or 4), y: the last one's reach (m), z: 1/resolution, w: 1 = on
    shadow_far: vec4f,  // where each cascade ends (m)
    wind: vec4f,        // x: the weather's scale (0.25 calm .. 1.5 storm), y: strength (0.15 at noon)
    points: array<vec4f, 32>, // POINT_SLOTS point lights, four rows each: xyz + reach; colour times energy + the falloff's exponent; the axis it leaves along + the cosine of its opening (-2: all round); x: the floor it reaches down to
    camera: vec4f,      // x: the near plane (m): a depth d is near/d metres from the eye; y: 1 = the water traces no mirror; z: 1 = the water is flat; w: 1 = draw the occlusion alone (levers)
    prev_view_proj: mat4x4f,  // last frame's view-projection, without its jitter: where a moving vertex was
    reproject: mat4x4f,       // this frame's (jittered) clip space to last frame's unjittered one: where what stood still was
    prev_eye: vec4f,          // last frame's cam_pos: the eye, and the wind's clock in w
    taa: vec4f,               // xy: this frame's jitter in screen UV; z: 1 = temporal antialiasing on (write velocity); w: 1 = there is a history
    weather: vec4f,           // x: sun_occlusion (the sky's lobes and disc behind a closed deck); y: the lake's storm murk; z: the rain; w: the lightning's light (daylight_frame.gd `lightning_bolt`)
    cloud_shadow: vec4f,      // xy: ls_cloud_shadow_uv; z: ls_cloud_shadow (the dapple's strength)
    storm: vec4f,             // the storm's blob on the weather map: xy anchor, z blob, w radius (ls_storm_*)
    wet: vec4f,               // the ground's wetness: x ls_wet, y ls_wet_drops, z ls_wet_dry (ls_wet.gdshaderinc)
    quality: vec4f,           // x: the mip bias of the surfaces that take it (log2 render/output while a temporal upscaler reconstructs; gfx_settings `ls_mip_bias`); y: the mirror's steps; z: its bisections; w: 1 = the bounce light (gi.wgsl) is on
    output: vec4f,            // the finished frame's width, height, 1/width, 1/height (the temporal upscaler writes at this size)
    trip: vec4f,              // x: the toadstool's strength (trip.gd, 0 sober); y: its own clock, seconds (post.wgsl)
    shafts: vec4f,            // the sun shafts and flare (shafts.rs): xy the sun's screen UV, z the pass's strength (0: off), w the dry share
    clouds_map: vec4f,        // the cloud shadows (cloud_shadow.rs): x 1/the map's span (m), y the strength (0: off), zw sun.xz / sun.y
    mist: vec4f,              // the dawn mist (daylight.rs `mist_level`): x ls_mist (0..1), y ls_mist_base (the lake's surface, m)
    mist_color: vec4f,        // ls_mist_color
    world: vec4f,             // the world square: x its side (m), y its half (renderer.rs `Globals::world`)
    sky_sun: vec4f,           // THE SUN ITSELF: xyz toward it, w the moon's share of the key light (0 by day, 1 from the sun at -3.5 degrees). `sun_dir` and `sun_light` are the KEY light (the moon's at night, daylight.rs `key_dir`); the haze's lobe, the sky in reflections, the lake's murk and the day's gates read this
    moon: array<vec4f, 3>,    // the moon for the lake's mirror (`moon_mirror`): xyz toward it, w its angular radius; rgb its mean radiance, w its lit fraction; xyz the celestial sun lighting it
    lamps: array<vec4f, 16>,  // the point lights' shadows (lamp_shadow.rs), two rows a light: its shadow's origin + its first face's layer + 1 (0: unshadowed); x the faces' far plane
    lamp: vec4f,              // x: 1/a face's side (0: no light casts this frame), y: tan of half a face's field of view, z: the near plane
    points_used: vec4f,       // x: how many of the point-light slots this frame fills (the loops stop there)
    canopy: vec4f,            // the light under the trees (canopy_light.rs): x the sky's strength per metre of crown, y the sun's past the cascades (0: off), z, w the heights' encoding (base, span)
    hills: vec4f,             // the terrain's horizon (horizon.rs): x the weight of map 1 over map 0, y 1 = on, z the march's first step (m)
    lit: vec4f,               // THE LIT LAW (lit_law.rs, `ls_compose`): x 1 = the albedo twice on the direct light (`--albedo2`, the old law), y the direct light's gain
}

// The point lights' slots (renderer.rs `POINT_SLOTS`): the frame fills the first `points_used.x`.
const POINT_SLOTS = 8;
fn point_count() -> i32 { return i32(g.points_used.x); }

// What the velocity target holds where nothing wrote it: the resolve reprojects from depth.
const VELOCITY_NONE = 100.0;
// THE REACTIVE MARK (2026-12-11, the user: after a storm "faint vertical streaks ... when I turn
// the camera, the rain animation is played"). What moves through a pixel without a surface of its
// own (the rain: no depth, no motion that history could follow) writes this into the velocity's
// red channel by a MIN blend (rain.rs `react`), leaving whatever the surface behind it wrote
// everywhere else. With a still camera the TAA took a tenth of each frame against a loose box,
// so a falling streak was averaged into a faint static smear, and only a turning camera (blend
// 0.4, tight box) showed the rain animate. The resolves read a marked pixel as moving
// (`velocity_reactive`) and reproject it from depth, as one with no velocity.
const VELOCITY_REACTIVE = -100.0;
fn velocity_reactive(v: vec2f) -> bool { return v.x < VELOCITY_REACTIVE * 0.5; }

// How far the surface at this fragment moved since last frame, in screen UV (to add to a
// pixel's UV to find it in the history). `prev`: its clip position last frame (x, y, w)
// through `prev_view_proj`; `frag`: this fragment's pixel position. The jitter comes off:
// the history is the unjittered image.
fn velocity(prev: vec3f, frag: vec2f) -> vec4f {
    let was = vec2f(prev.x, -prev.y) / prev.z * 0.5 + 0.5;
    return vec4f(was - (frag * g.viewport.zw - g.taa.xy), 0.0, 0.0);
}
@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_samp: sampler_comparison;
@group(0) @binding(3) var ao_tex: texture_2d<f32>;
// The point lights' shadow faces (lamp_shadow.rs; the shadows row's ultra): six layers a light,
// read through `shadow_samp`. A blank array on every other row (`g.lamp.x` 0 reads nothing).
@group(0) @binding(13) var lamp_map: texture_depth_2d_array;
// The weather map (game/data/clouds.bin), the cloud deck the sky marched this frame
// (deck.wgsl, half resolution, premultiplied; the lake's mirror of it below the horizon),
// and their samplers: repeating for the map, clamped for the deck.
@group(0) @binding(4) var weather_map: texture_2d<f32>;
@group(0) @binding(5) var repeat_samp: sampler;
@group(0) @binding(6) var deck_tex: texture_2d<f32>;
@group(0) @binding(7) var clamp_lin: sampler;
// The cloud shadows' map (cloud_shadow.rs): the sun's transmittance through the deck at the
// cell of the plane y = 0 a receiver's sun ray crosses; world-anchored, repeat-addressed.
@group(0) @binding(10) var cloud_shadow_tex: texture_2d<f32>;
// The traced sun shadow (phase 75, rt/shadow.rs, pt_shadow.wgsl): x the visibility, y the
// distance from the eye of the point it was traced from (-1 the sky), at the render size times
// the machine's scale. A 1x1 blank while ray tracing is off; read only when `g.shadow.w` says
// SHADOW_TRACED. Only in the RT_TRACED variant (shaders.rs `Variant`): with ray tracing off the
// lit shaders are the cascades' alone, the same source they were before phase 75.
//#if RT_TRACED
@group(0) @binding(11) var rt_sun_tex: texture_2d<f32>;
// The traced reflections (phase 76, rt/reflect.rs, pt_reflect.wgsl): four words of halves a
// texel (the radiance, the surface's distance signed by its kind, a pane's sun), at the render
// size times the machine's scale. A 1x1 blank (all zero: no kind anywhere) while nothing is
// traced, so every reader falls back to its own mirror.
@group(0) @binding(12) var rt_reflect_tex: texture_2d<u32>;
//#endif

// ---- SDFGI's probes (gi.rs, gi.wgsl): four cascades of 9 x 7 x 9, an L1 spherical harmonic of
// the light arriving at each, per colour. Read by every lit surface in place of the flat fill
// while the global illumination option is on (`g.quality.w`): with SDFGI on, Godot takes the
// diffuse ambient from the GI instead of `ambient_light_color`.
struct GiProbe {
    r: vec4f,
    g: vec4f,
    b: vec4f,
    key: vec4f,   // xyz: the probe's grid coordinate; w: frames gathered (negative: buried)
}
struct GiField {
    cascades: array<vec4f, 4>,   // xyz: the grid's first probe (probe units); w: probe spacing (m)
    params: vec4f,               // x: the height texture's span, y: its offset (m); z: bounce feedback; w: energy
    probes: array<GiProbe>,
}
const GI_PX = 9u;
const GI_PY = 7u;
const GI_PER_CASCADE = 567u;
// SDFGI's own scale, ported (phase 61): sdfgi_integrate.glsl weighs a ray 4 / ray_count where the
// sphere's measure is 4 pi / ray_count, and its MODE_STORE multiplies the harmonic by 4 again
// before the band weights (1, 2/3, 1/4); a uniform sky of radiance L stores 4 L / pi, not L. So
// every probe Godot reads, for a surface and for its own bounce feedback, is 4 / pi over the
// irradiance-over-pi the harmonics here hold.
const GI_SCALE = 4.0 / 3.14159265;
@group(0) @binding(8) var<storage, read> gi_field: GiField;

fn gi_slot(c: u32, q: vec3i) -> u32 {
    let dims = vec3i(i32(GI_PX), i32(GI_PY), i32(GI_PX));
    let s = (q % dims + dims) % dims;
    return c * GI_PER_CASCADE + u32((s.z * i32(GI_PY) + s.y) * i32(GI_PX) + s.x);
}

// One cascade's light at `p` facing `n`: rgb, and in w how much the cascade covers p (0 outside,
// fading to 0 over its outermost probe cell, so the next cascade takes over without a seam).
fn gi_cascade(c: u32, p: vec3f, n: vec3f) -> vec4f {
    let cas = gi_field.cascades[c];
    let local = p / cas.w - cas.xyz;
    let top = vec3f(f32(GI_PX - 1u), f32(GI_PY - 1u), f32(GI_PX - 1u));
    if (any(local < vec3f(0.0)) || any(local > top)) {
        return vec4f(0.0);
    }
    let edge = min(local, top - local);
    let cover = clamp(min(edge.x, min(edge.y, edge.z)), 0.0, 1.0);
    let base = vec3i(floor(min(local, top - vec3f(1e-3))));
    let f = local - vec3f(base);
    var sum = vec3f(0.0);
    var wsum = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let o = vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32((k >> 2u) & 1u));
        let q = vec3i(cas.xyz) + base + o;
        let pr = gi_field.probes[gi_slot(c, q)];
        let tri = mix(1.0 - f, f, vec3f(o));
        var w = tri.x * tri.y * tri.z;
        // Occlusion (`use_occlusion`): a probe under the ground lends almost nothing; and a probe
        // behind the surface, less (the normal weight of irradiance probes).
        let to = normalize(vec3f(q) * cas.w - p + n * 0.1);
        let facing = (dot(to, n) + 1.0) * 0.5;
        w *= facing * facing + 0.2;
        if (pr.key.w < 0.0) { w *= 0.05; }
        if (any(vec3i(pr.key.xyz) != q) || pr.key.w == 0.0) { w = 0.0; }
        // L1 irradiance (Ramamoorthi and Hanrahan): A0 = pi Y00, A1 = 2 pi / 3 Y1.
        let sh = vec4f(0.886227, 1.023328 * n.y, 1.023328 * n.z, 1.023328 * n.x);
        sum += w * max(vec3f(dot(pr.r, sh), dot(pr.g, sh), dot(pr.b, sh)), vec3f(0.0));
        wsum += w;
    }
    if (wsum <= 1e-5) {
        return vec4f(0.0);
    }
    // Irradiance over pi (the radiance of a uniform sky that would light it the same, which is
    // what the flat fill it replaces is), in SDFGI's scale: GI_SCALE.
    return vec4f(sum / wsum / 3.14159265 * GI_SCALE, cover);
}

// The light arriving at `p` facing `n` from the probes, finest cascade first; the flat fill
// where no cascade reaches (past 360 m). The probes' own buffer, read probe by probe: what the
// update pass bounces off (gi.wgsl), which writes the texture the frame reads instead.
fn gi_irradiance_probes(p: vec3f, n: vec3f) -> vec3f {
    var col = vec3f(0.0);
    var left = 1.0;
    for (var c = 0u; c < 4u; c++) {
        let s = gi_cascade(c, p, n);
        col += s.rgb * s.w * left;
        left *= 1.0 - s.w;
        if (left <= 0.0) { break; }
    }
    return col + g.ambient.rgb * left;
}

// THE PROBES AS THE FRAME READS THEM: a filtered 3D texture, as Godot's SDFGI keeps its probes
// (gi.wgsl writes it with the probes). Each cascade's grid in world order (not the toroidal
// order of the buffer), its four harmonic coefficients one tile after another along z:
// 9 x 7 x (9 x 4 coefficients x 4 cascades). A texel is rgb = the coefficient times the
// probe's weight, a = the weight (0 for a probe not yet gathered, 0.05 for one buried in the
// ground: the occlusion), so one hardware trilinear read a coefficient is the weighted sum
// and rgb / a its weighted mean. Four filtered reads a cascade, where the buffer took eight
// probes of 64 bytes each.
const GI_TILES = 16.0;
@group(0) @binding(9) var gi_tex: texture_3d<f32>;

fn gi_cascade_tex(c: u32, p: vec3f, n: vec3f) -> vec4f {
    let cas = gi_field.cascades[c];
    let local = p / cas.w - cas.xyz;
    let top = vec3f(f32(GI_PX - 1u), f32(GI_PY - 1u), f32(GI_PX - 1u));
    if (any(local < vec3f(0.0)) || any(local > top)) {
        return vec4f(0.0);
    }
    let edge = min(local, top - local);
    let cover = clamp(min(edge.x, min(edge.y, edge.z)), 0.0, 1.0);
    let dims = vec3f(f32(GI_PX), f32(GI_PY), f32(GI_PX) * GI_TILES);
    let base = vec3f(local.xy + 0.5, local.z + 0.5 + f32(c * 4u) * f32(GI_PX)) / dims;
    let tile = f32(GI_PX) / dims.z;
    let c0 = textureSampleLevel(gi_tex, clamp_lin, base, 0.0);
    let c1 = textureSampleLevel(gi_tex, clamp_lin, base + vec3f(0.0, 0.0, tile), 0.0);
    let c2 = textureSampleLevel(gi_tex, clamp_lin, base + vec3f(0.0, 0.0, 2.0 * tile), 0.0);
    let c3 = textureSampleLevel(gi_tex, clamp_lin, base + vec3f(0.0, 0.0, 3.0 * tile), 0.0);
    if (c0.a <= 1e-4) {
        return vec4f(0.0);
    }
    // L1 irradiance (Ramamoorthi and Hanrahan), over pi, in SDFGI's scale, as `gi_cascade`.
    let e = 0.886227 * c0.rgb + 1.023328 * (c1.rgb * n.y + c2.rgb * n.z + c3.rgb * n.x);
    return vec4f(max(e / c0.a, vec3f(0.0)) / 3.14159265 * GI_SCALE, cover);
}

fn gi_irradiance(p: vec3f, n: vec3f) -> vec3f {
    var col = vec3f(0.0);
    var left = 1.0;
    for (var c = 0u; c < 4u; c++) {
        let s = gi_cascade_tex(c, p, n);
        col += s.rgb * s.w * left;
        left *= 1.0 - s.w;
        if (left <= 0.0) { break; }
    }
    return col + g.ambient.rgb * left;
}

// ---- THE LIGHT UNDER THE TREES (canopy_light.rs, langsommar canopy_light.rs; 2026-12-10). The
// map over the world square: R how dense the canopy is (the crowns' cover, blurred), G its top and
// B its underside (world heights, `g.canopy.z + byte * g.canopy.w`). The light that has to come
// down through crowns to reach a point goes by Beer-Lambert through density x the metres of crown
// above it: the sky's (`canopy_sky`, every surface's fill) and, past the sun's cascades, the sun's
// (`canopy_sun`). A point above the crowns, or out of the wood, reads 1.
@group(0) @binding(14) var canopy_light_tex: texture_2d<f32>;

// Where a surface's canopy is read: this far (m) along its normal's plan. A trunk's or a crown's
// side facing out of a wood sees the open sky beside it, the floor between trunks the crowns over
// it (it faces up, so it reads its own column).
const CANOPY_SIDE = 3.0;
// Past the cascades the sun's ray is followed up through the crown layer in CANOPY_SUN_TAPS steps
// (the rise above the point at each, and the metres of rise it stands for), each tap the column the
// ray crosses there: so the floor of a wood, the lower crowns and a meadow's strip on a wood's lee
// side are shaded, the crowns' tops and an open crest are not. Its horizontal reach is held to
// CANOPY_SUN_REACH (a sun 11 degrees up would otherwise read 100 m off).
const CANOPY_SUN_TAPS = array<vec2f, 4>(vec2f(2.0, 4.0), vec2f(6.0, 5.0), vec2f(12.0, 7.0), vec2f(20.0, 9.0));
const CANOPY_SUN_REACH = 60.0;

// (density, top, underside) of the canopy over `xz`.
fn canopy_read(xz: vec2f) -> vec3f {
    let t = textureSampleLevel(canopy_light_tex, clamp_lin, (xz + g.world.y) / g.world.x, 0.0);
    return vec3f(t.r, g.canopy.z + t.g * g.canopy.w, g.canopy.z + t.b * g.canopy.w);
}

// The metres of crown in column `c` above a point at height `y`: none above the top, the whole
// layer below its underside.
fn canopy_above(c: vec3f, y: f32) -> f32 {
    return max(c.y - max(y, c.z), 0.0);
}

// The share of the open sky's light that reaches `p` facing `n` through the crowns over it.
fn canopy_sky(p: vec3f, n: vec3f) -> f32 {
    if (g.canopy.x <= 0.0) { return 1.0; }
    let c = canopy_read(p.xz + n.xz * CANOPY_SIDE);
    return exp(-g.canopy.x * c.x * canopy_above(c, p.y));
}

// The share of the sun that reaches `p` through the crowns, as a wood's average: where the
// cascades end (and with them off), in place of a shadow map. Beer-Lambert through density x the
// metres of the ray inside each tap's crown layer (its column's top and underside, a metre soft).
fn canopy_sun(p: vec3f) -> f32 {
    let s = g.sun_dir.y;
    if (g.canopy.y <= 0.0 || s <= 0.0) { return 1.0; }
    let slope = max(s, 0.18);
    let run = g.sun_dir.xz / slope;
    var od = 0.0;
    for (var k = 0; k < 4; k++) {
        let tap = CANOPY_SUN_TAPS[k];
        var off = run * tap.x;
        let len = length(off);
        if (len > CANOPY_SUN_REACH) { off *= CANOPY_SUN_REACH / len; }
        let c = canopy_read(p.xz + off);
        let y = p.y + tap.x;
        let inside = clamp(c.y - y + 0.5, 0.0, 1.0) * clamp(y - c.z + 0.5, 0.0, 1.0);
        od += c.x * inside * tap.y;
    }
    return exp(-g.canopy.y * od / slope);
}

// ---- THE TERRAIN'S HORIZON (horizon.rs, horizon.wgsl; 2026-12-10). Two maps of the world square
// (the older and the newer march toward the key light's azimuth, `g.hills.x` the newer's weight):
// r the steepest rise of the ground toward the light from `g.hills.z` m out (a tangent), g how far
// off it stands (m), b the texel's own height. A point lit above the ground (a crown) sees over it
// by its height over the texel, at that distance.
@group(0) @binding(15) var hills_a: texture_2d<f32>;
@group(0) @binding(16) var hills_b: texture_2d<f32>;

// The penumbra, as a tangent: the sun's own half-width (0.27 degrees) and the map's texel (4 m)
// seen from where the ridge stands, so a far ridge's edge is as soft as a texel there and never
// steps or crawls as the elevation sinks.
const HILLS_PEN_SUN = 0.0047;
const HILLS_PEN_TEXEL = 4.0;

fn hills_one(t: vec4f, p: vec3f, tan_key: f32) -> f32 {
    let far = max(t.g, 1.0);
    let rise = t.r - (p.y - t.b) / far;
    let pen = HILLS_PEN_SUN + HILLS_PEN_TEXEL / far;
    return smoothstep(-pen, pen, tan_key - rise);
}

// How much of the key light the far terrain lets through to `p`: 1 where no ridge stands between.
fn terrain_sun(p: vec3f) -> f32 {
    if (g.hills.y < 0.5 || g.sun_dir.y <= 0.0) { return 1.0; }
    let uv = (p.xz + g.world.y) / g.world.x;
    let tan_key = g.sun_dir.y / max(length(g.sun_dir.xz), 1e-4);
    let a = hills_one(textureSampleLevel(hills_a, clamp_lin, uv, 0.0), p, tan_key);
    let b = hills_one(textureSampleLevel(hills_b, clamp_lin, uv, 0.0), p, tan_key);
    return mix(a, b, g.hills.x);
}

// The diffuse fill of a lit surface: SDFGI's while it is on, the flat colour otherwise; under
// the trees, what the crowns let through of it (`canopy_sky`).
fn ambient_at(p: vec3f, n: vec3f) -> vec3f {
    let under = canopy_sky(p, n);
    if (g.quality.w > 0.5) {
        return gi_irradiance(p + n * 0.2, n) * gi_field.params.w * under;
    }
    return g.ambient.rgb * under;
}

// sky.gdshader's HALF_RES_COLOR: the deck at a screen UV.
fn cloud_deck(uv: vec2f) -> vec4f {
    return textureSampleLevel(deck_tex, clamp_lin, uv, 0.0);
}

// fog.gdshaderinc `langsommar_storm_cover`: the storm blob, as weather.gd paints it.
fn storm_cover(uv: vec2f) -> f32 {
    if (g.storm.z <= 0.002) { return 0.0; }
    var d = fract(uv) - g.storm.xy;
    d -= round(d);
    let fall = 1.0 - dot(d, d) / (g.storm.w * g.storm.w);
    if (fall <= 0.0) { return 0.0; }
    return g.storm.z * fall * fall;
}

// fog.gdshaderinc `langsommar_cloud_dapple`: the deck's shadow on the ground, the same
// weather map sampled where each sun ray pierces the deck at mid-height. On BEFORE the haze.
fn cloud_dapple(rgb: vec3f, world: vec3f) -> vec3f {
    if (g.cloud_shadow.z <= 0.001) { return rgb; }
    let cuv = (world.xz - g.cam_pos.xz) * 0.00006 + g.cloud_shadow.xy;
    let ccov = max(textureSampleLevel(weather_map, repeat_samp, cuv, 0.0).b, storm_cover(cuv));
    return rgb * (1.0 - g.cloud_shadow.z * smoothstep(0.32, 0.62, ccov));
}

// ls_ao.gd LIGHT_AFFECT: how much of the DIRECT light the occlusion takes too. True ambient
// occlusion takes none; a little gives sunlit ground its volume.
const AO_LIGHT_AFFECT = 0.3;

// The frame's ambient occlusion at this pixel (GTAO, ao.rs): 1 open, 0 hidden. A texture of
// another size (none this frame; AO off) is no occlusion.
fn ls_ao(frag: vec2f) -> f32 {
    let s = vec2f(textureDimensions(ao_tex));
    if (s.x != g.viewport.x || s.y != g.viewport.y) { return 1.0; }
    return textureLoad(ao_tex, vec2i(frag), 0).r;
}

// THE SHADE IS THE DECK'S THICK PARTS, NOT ITS TRANSMITTANCE (phase 67 B). The deck is a thin
// medium: under a broken sky (coverage 0.45) the sun's path through the whole shell had an
// optical depth over 2.3 almost everywhere over the island (transmittance under 0.1), so read
// as transmittance the shadows covered it all and the land went flat and blue, overcast, not
// drifting clouds. Measured on the top-down shot: 19 % of the island past depth 3.6, none past
// 6.9. So the shade ramps in over CLOUD_OD_LO..CLOUD_OD_HI of depth: the cores cast it, the
// thin veil between them does not, and the edges stay soft. Tried: 2.5..4.5 (67 B's first, a
// pale 5 %), 1.8..3.2 (67 B) and 1.2..2.6 (67 C): past 1.8 the ramp was already saturated in
// the cores (the same 0.86 at the 5th percentile for all three), so lowering it widens the
// patches (15 % of the top-down frame darkened past 15 %, from 7 %) and the darkness is
// daylight.rs `CLOUD_SHADE`'s.
const CLOUD_OD_LO = 1.2;
const CLOUD_OD_HI = 2.6;

// How much of the sun the clouds let through to a point (cloud_shadow.rs): 1 with the option
// off, at night and with a low sun. The strength is daylight.rs `cloud_map`: the share of the
// sun a cloud's core takes.
fn cloud_sun(world: vec3f) -> f32 {
    if (g.clouds_map.y <= 0.001) { return 1.0; }
    let q = world.xz - g.clouds_map.zw * world.y;
    let t = textureSampleLevel(cloud_shadow_tex, repeat_samp, q * g.clouds_map.x, 0.0).r;
    let od = -10.0 * log(max(t, 1e-4));
    let core = smoothstep(CLOUD_OD_LO, CLOUD_OD_HI, od);
    // The map is toroidal and 2 km across: past 700 m it would start to repeat itself, so the
    // shadows fade out between 700 and 980 m from the eye.
    let reach = 1.0 - smoothstep(0.34, 0.48, length(world.xz - g.cam_pos.xz) * g.clouds_map.x);
    return 1.0 - g.clouds_map.y * reach * core;
}

// How much of the sun reaches a point: 1 lit, 0 shadowed. The cascades' shadow, or with ray
// tracing's hybrid mode the traced one (phase 75: THIS is the one switch, so every lit shader,
// the smoke and the animals get it), and the clouds' (every lit surface reads the sun through
// this).
// THE SPLIT (`--rtsplit=`, 2026-12-11; ls_rt shadow.rs `SUN_PATHS`): the cascades hold the
// foliage alone and the traced texture the solids alone, and a point takes the darker of the two
// (never their product: where both shade, the shade is the same sun blocked twice).
fn sun_shadow(world: vec3f, n: vec3f) -> f32 {
//#if RT_TRACED
    if (g.shadow.w > SHADOW_SPLIT - 0.5) {
        return min(cascade_shadow(world, n), traced_shadow(world)) * cloud_sun(world);
    }
    if (g.shadow.w > SHADOW_TRACED - 0.5) {
        return traced_shadow(world) * cloud_sun(world);
    }
//#endif
    return cascade_shadow(world, n) * cloud_sun(world);
}

// `g.shadow.w` of the split (ls_rt shadow.rs `SHADOW_SPLIT`; a test pins it): outside the traced
// build, as the split's kernel reads it too (pt_shadow.wgsl `split_trace`).
const SHADOW_SPLIT = 3.0;

//#if RT_TRACED
// `g.shadow.w`: ls_rt shadow.rs `SHADOW_OFF`, `SHADOW_CASCADES`, `SHADOW_TRACED` (a test pins
// them, and the band below, to ls_rt's).
const SHADOW_TRACED = 2.0;
// The upsample's same-surface band (ls_rt shadow.rs `UPSAMPLE_REL`, `UPSAMPLE_ABS`): the
// history's match, so "this texel is my surface" means one thing.
const RT_UPSAMPLE_REL = 0.03;
const RT_UPSAMPLE_ABS = 0.05;

// The traced shadow at a point the frame drew: the four texels round its pixel, each weighed by
// the bilinear share and by whether its traced point is this one (its distance from the eye
// within the band). At the full scale the pixel's own texel is the answer exactly (its centre is
// the pixel's, through the same jittered matrix); at a fraction the depth keeps a trunk's shadow
// off the ground behind it. A point no texel saw (the smoke's march inside a plume, a leaf
// thinner than a texel) takes the bilinear blend of the four, which is the shadow on the surface
// behind it on screen.
fn traced_shadow(world: vec3f) -> f32 {
    let dims = vec2i(textureDimensions(rt_sun_tex));
    let c = g.view_proj * vec4f(world, 1.0);
    let uv = vec2f(c.x, -c.y) / c.w * 0.5 + 0.5;
    let d = distance(world, g.cam_pos.xyz);
    let band = RT_UPSAMPLE_REL * d + RT_UPSAMPLE_ABS;
    let f = uv * vec2f(dims) - 0.5;
    let b = floor(f);
    let t = f - b;
    var sum = 0.0;
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2i(k & 1, k >> 1);
        let q = clamp(vec2i(b) + o, vec2i(0), dims - 1);
        let h = textureLoad(rt_sun_tex, q, 0);
        let wb = select(1.0 - t.x, t.x, o.x == 1) * select(1.0 - t.y, t.y, o.y == 1);
        // exp2(-2 dd / band): a texel one band away weighs a quarter; the floor keeps the blend
        // defined where none matches.
        let w = wb * (exp2(-2.0 * abs(h.y - d) / band) + 1e-4);
        sum += w * h.x;
        wsum += w;
    }
    return clamp(sum / max(wsum, 1e-8), 0.0, 1.0);
}

// The sun at a point the depth prepass never saw and that sees no traced texel of its own: the
// window glass (building.rs draws no pane into the prepass, so every texel round a pane is the
// room behind it). Traced, the upsample's depth test matched nothing there and the glint took
// the shadow of the interior seen through the pane: under a roof mostly shadow, so a sunlit
// window lost its glint (phase 75 review). The cascades sample the pane's own point; traced,
// it takes the clouds alone: a pane in a tree's or an eave's shadow glints, the lesser error
// (the glint is a highlight at the mirror angle; a sunlit pane facing the sun is where it is
// seen). Phase 76 traces rays at the glass for its reflection and takes the glint's own
// shadow with them. (The RT_TRACED variant only: without it building.wgsl reads `sun_shadow`.)
// Phase 76 does: the reflections' kernel asks one sun ray from the pane's own point and keeps
// it in the pane's texels, read here where they cover the pane; a pane at a quarter's rim that
// no texel saw keeps the clouds alone.
fn sun_shadow_pane(world: vec3f, n: vec3f) -> f32 {
    if (g.shadow.w > SHADOW_TRACED - 0.5) {
        let r = traced_reflection_at(world, RT_REFLECT_PANE);
        return mix(1.0, r.sun, r.cover) * cloud_sun(world);
    }
    return sun_shadow(world, n);
}

// The kinds a reflection texel holds, as the sign of its distance (ls_rt reflect.rs `Kind`).
const RT_REFLECT_LAKE = 1.0;
const RT_REFLECT_PANE = -1.0;
// ls_rt reflect.rs `COVER_FULL`: the traced texels cover a fragment this much, and the reader's
// own mirror (water.wgsl's march) is not run.
const RT_REFLECT_COVER_FULL = 0.99;

struct RtReflection {
    // what the mirror shows, as the frame would hold it (lit and hazed to the hit)
    rgb: vec3f,
    // how much of the fragment the traced texels answer for: 0 none (another kind, the blank),
    // 1 all of it; the reader blends its own mirror by the rest
    cover: f32,
    // a pane's sun at its own point (the glint's shadow)
    sun: f32,
}

// The traced reflection of the surface of kind `kind` at screen `uv`, `d` metres from the eye:
// the four texels round it, each weighed bilinearly and only where it saw the same kind. The
// lake is one plane, so any lake texel answers for any lake fragment (a distance test would
// drop the far lake, where a quarter's texel spans tens of metres of it); a pane's texel must
// also be at this pane's distance (the upsample band of the shadow), or a pane would take the
// one behind it.
fn traced_reflection(uv: vec2f, d: f32, kind: f32) -> RtReflection {
    let dims = vec2i(textureDimensions(rt_reflect_tex));
    let band = RT_UPSAMPLE_REL * d + RT_UPSAMPLE_ABS;
    let f = uv * vec2f(dims) - 0.5;
    let b = floor(f);
    let t = f - b;
    var o: RtReflection;
    o.rgb = vec3f(0.0);
    o.sun = 0.0;
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let e = vec2i(k & 1, k >> 1);
        let q = clamp(vec2i(b) + e, vec2i(0), dims - 1);
        let h = textureLoad(rt_reflect_tex, q, 0);
        let bd = unpack2x16float(h.y);
        if (bd.y * kind <= 0.0) { continue; }
        var w = select(1.0 - t.x, t.x, e.x == 1) * select(1.0 - t.y, t.y, e.y == 1);
        if (kind < 0.0 && abs(abs(bd.y) - d) > band) { w = 0.0; }
        o.rgb += w * vec3f(unpack2x16float(h.x), bd.x);
        o.sun += w * unpack2x16float(h.z).x;
        wsum += w;
    }
    o.rgb /= max(wsum, 1e-6);
    o.sun /= max(wsum, 1e-6);
    o.cover = clamp(wsum, 0.0, 1.0);
    return o;
}

// The same at a world point (its own pixel, through this frame's matrix).
fn traced_reflection_at(world: vec3f, kind: f32) -> RtReflection {
    let c = g.view_proj * vec4f(world, 1.0);
    return traced_reflection(vec2f(c.x, -c.y) / c.w * 0.5 + 0.5, distance(world, g.cam_pos.xyz), kind);
}
//#endif

// The cascades' share: four bilinear comparisons (a 3x3 texel tent), the receiver pushed along
// its normal so a surface does not shadow itself.
fn cascade_shadow(world: vec3f, n: vec3f) -> f32 {
    let d = distance(world, g.cam_pos.xyz);
    // Past the last cascade (or with none), the wood's average shade (`canopy_sun`) and the far
    // terrain's (`terrain_sun`). Within the cascades neither is evaluated: they are six texture
    // taps, and reading them for every fragment (a `mix` evaluates both sides) cost the village
    // pose 1.9 ms of GPU on this Mac (2026-12-10); only the fade band below pays for them.
    if (g.shadow.w < 0.5 || d >= g.shadow.y) { return canopy_sun(world) * terrain_sun(world); }
    var ci = 0;
    let count = i32(g.shadow.x);
    for (var k = 0; k < count - 1; k++) {
        if (d > g.shadow_far[k]) { ci = k + 1; }
    }
    let texel_m = g.shadow_far[ci] * 2.4 * g.shadow.z;
    let p = world + n * texel_m * 1.5 + g.sun_dir.xyz * texel_m;
    let lp = g.shadow_vp[ci] * vec4f(p, 1.0);
    let uv = lp.xy * vec2f(0.5, -0.5) + 0.5;
    let o = g.shadow.z * 0.75;
    var s = textureSampleCompareLevel(shadow_map, shadow_samp, uv + vec2f(-o, -o), ci, lp.z);
    s += textureSampleCompareLevel(shadow_map, shadow_samp, uv + vec2f(o, -o), ci, lp.z);
    s += textureSampleCompareLevel(shadow_map, shadow_samp, uv + vec2f(-o, o), ci, lp.z);
    s += textureSampleCompareLevel(shadow_map, shadow_samp, uv + vec2f(o, o), ci, lp.z);
    // Shadows end by fading out, not at a line.
    let fade = smoothstep(g.shadow.y * 0.85, g.shadow.y, d);
    if (fade <= 0.0) { return s * 0.25; }
    return mix(s * 0.25, canopy_sun(world) * terrain_sun(world), fade);
}

// One triangle that covers the screen: vertex_index 0..2, no buffers.
fn fullscreen(vi: u32) -> vec4f {
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

// The world-space ray through a pixel (reverse-Z: ndc z = 1 is the near plane).
fn view_ray(ndc: vec2f) -> vec3f {
    let a = g.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let b = g.inv_view_proj * vec4f(ndc, 0.5, 1.0);
    return normalize(b.xyz / b.w - a.xyz / a.w);
}

// PHASE 89a: the eye's ray through a pixel, EXACT where the eye stands hundreds of metres from the
// origin: a point EYE_RAY_Z deep (near / 1e-4 = 800 m) less the eye. `view_ray` takes two points
// 8 cm apart off an f32 inverse with the eye's translation in it, and their rounding turns the ray
// by up to 0.28 of a pixel at (-230, 2.5, 40) (1.8 at (1000, 3, -800)): the SAME way every frame
// the eye holds. The path tracer's motion said the point had moved by that turn, its resolve took
// its history whole at rest from there, and the far crowns smeared tens of pixels sideways over
// a few hundred frames (phase 89a, finding 5). The raster keeps `view_ray`: nothing of it
// accumulates the error.
const EYE_RAY_Z = 1e-4;

fn eye_ray(ndc: vec2f) -> vec3f {
    let b = g.inv_view_proj * vec4f(ndc, EYE_RAY_Z, 1.0);
    return normalize(b.xyz / b.w - g.cam_pos.xyz);
}

// The sky without its clouds: sky.gdshader's `skyBase`, verbatim.
fn sky_color(dir: vec3f) -> vec3f {
    let h = clamp(dir.y, -1.0, 1.0);
    let t = pow(abs(h), 0.38);
    var col = mix(g.horizon.rgb, g.zenith.rgb, t);
    col *= mix(0.86, 1.0, smoothstep(-0.25, 0.05, h));
    // the sun's own lobes (`sky_sun`: at night `sun_dir` is the moon's key light)
    let cos_sun = max(dot(dir, g.sky_sun.xyz), 0.0);
    let sun_through = 1.0 - g.weather.x;
    col += g.sun_color.rgb * pow(cos_sun, 9.0) * 0.15 * sun_through;
    col += g.sun_color.rgb * pow(cos_sun, 2.2) * 0.035 * sun_through;
    return col;
}

// The sky with an OVERCAST over it, for a mirror that cannot read the deck (a vessel's water
// looking up near the zenith, off the frame where the deck was marched): the clear sky taken to
// its own grey by how far the deck has closed (`g.weather.x`). A rain barrel under a closed sky
// mirrored the clear sky's blue (2026-12-03).
fn sky_overcast(dir: vec3f) -> vec3f {
    let clear = sky_color(dir);
    return mix(clear, vec3f(dot(clear, vec3f(0.2126, 0.7152, 0.0722))), g.weather.x);
}

// THE MOON IN THE LAKE (2026-12-03): the disc's mean radiance (moon.rs `MoonFrame::mirror`) where a
// mirrored ray `dir` meets it, spread by `spread` radians (the pixel and the slopes it cannot
// resolve), never narrower than a pixel, its energy kept as it widens so a rippled mirror smears
// the disc into the glitter path rather than flashing it on and off. The sky pass draws the
// textured disc; the mirror is a lake's, where the face would not survive the ripples anyway.
fn moon_mirror(dir: vec3f, spread: f32) -> vec3f {
    let r = g.moon[0].w;
    if (r <= 0.0) { return vec3f(0.0); }
    let ang = length(dir - g.moon[0].xyz);
    if (ang > r + 3.0 * spread + 0.01) { return vec3f(0.0); }
    // the angle a pixel spans at the frame's centre
    let px = length(view_ray(vec2f(0.0, 0.0)) - view_ray(vec2f(0.0, 2.0 * g.viewport.w)));
    let w = max(spread, px);
    let cover = clamp((r + w - ang) / (2.0 * w), 0.0, 1.0);
    // ITS PHASE (2026-12-11, "the moon is always full": the mirror drew a round disc at the mean
    // radiance whatever the phase). Where the mirror resolves the disc, the sphere under the ray
    // is lit by the sun as the sky's disc is (sky.wgsl `moon_disc`), at the lit side's own
    // radiance (the mean over the lit fraction); as the ripples smear it wider than the disc it
    // eases back to the even mean, which is all a smear can show.
    let c = g.moon[0].xyz;
    let o = (dir - c * dot(dir, c)) / r;
    let mu = sqrt(max(1.0 - dot(o, o), 0.0));
    let nrm = normalize(o - c * mu);
    let lit = smoothstep(-0.04, 0.04, dot(nrm, g.moon[2].xyz)) / max(g.moon[1].w, 0.125);
    let sharp = clamp(1.0 - w / r, 0.0, 1.0);
    return g.moon[1].rgb * cover * (r * r / (r * r + w * w)) * mix(1.0, lit, sharp);
}

// Godot's sky reflection on a lit material (scene_forward_clustered.glsl, `//radiance` and the
// environment BRDF), for the creatures: the reflection BENT TOWARD THE NORMAL by roughness^2
// before the horizon test, `ndotv` clamped to 0, Karis's BRDF with `clamp(50 f0.g, metallic,
// 1)`. The bend is what matters (phase 48b, measured on the geese): a rough face whose normal
// points away from the eye (a two-sided material's back face, unflipped as goose.gdshader
// does) keeps its reflection out of the horizon test and takes the grazing Fresnel, about a
// third of the sky: the blue in a goose's raised wing. Without the bend those faces went
// black in the horizon term and the plumage read flat beige. The sky is `sky_color`, the
// gradient and the sun's lobes Godot's radiance map holds, not blurred by the roughness (the
// gradient is already soft; the sun's lobe is not, which is the dragonflies' remaining gap).
// water_optics.gdshaderinc `LS_EXT_SUN` (water.wgsl's copy): extinction per metre on the sun's
// and the sky's path down through the lake.
const LS_EXT_SUN = vec3f(0.09, 0.0625, 0.08);

// water_optics.gdshaderinc `ls_water_column_down`: what reaches a point under the surface `sea`
// of the light from above (1 above the waterline). Godot's lit materials under water (the
// lake bed as the GI sees it, the fish) multiply their ALBEDO by it.
fn ls_water_column_down(p: vec3f, sea: f32) -> vec3f {
    let depth = sea - p.y;
    if (depth <= 0.0) { return vec3f(1.0); }
    return exp(-LS_EXT_SUN * depth);
}

fn godot_sky_specular(n: vec3f, v: vec3f, rough: f32, f0: vec3f, metallic: f32) -> vec3f {
    let ndv = clamp(dot(n, v), 0.0, 1.0);
    let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
    let a004 = min(r.x * r.x, exp2(-9.28 * ndv)) * r.x + r.y;
    let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
    let rv = mix(reflect(-v, n), n, rough * rough);
    let horizon = min(1.0 + dot(rv, n), 1.0);
    return sky_color(normalize(rv)) * horizon * horizon * (ab.x * f0 + ab.y * clamp(50.0 * f0.g, metallic, 1.0));
}

// fog.gdshaderinc: `langsommar_fog` (`fog`) and `langsommar_fog_mist` (`fog_mist`, what
// `apply_fog` writes). Haze that thins with height, coloured near/far and warmed toward the sun,
// and in front of it the dawn mist on the lake (`mist`).
const FOG_HEIGHT_FALLOFF = 0.035;

// ---- AERIAL PERSPECTIVE (2026-12-10; daylight.rs `AIR_VISIBILITY_M` says how much air). The clear
// air is its own term, under the weather's haze: Rayleigh and Mie extinction by wavelength, with
// the aerosols' scale height, and an in-scatter that IS THE SKY at the horizon in that azimuth.
// An infinitely long path's radiance is the sky's at its end (Bruneton & Neyret, "Precomputed
// Atmospheric Scattering", 2008: L = T L0 + S, S -> the sky as T -> 0), and our sky is analytic
// (`sky_color`, the sky pass's own gradient and lobes), so the in-scatter is read from it per
// pixel, exactly, and land meets the sky at the horizon in the sky's colour. Before, the haze
// converged to `haze_far`, darker and bluer than the horizon (10:00: luminance 0.42 against
// 0.66; at 07:00 a mauve grey against a blue), a band under the horizon the far shore never left.
// Hillaire ("A Scalable and Production Ready Sky and Atmosphere Rendering Technique", EGSR 2020)
// keeps this in a 32x32x32 froxel volume because his sky is marched through LUTs and the volume
// carries the shadows; ours has neither, so the few ALU here cost less than a volume's read.
//
// By wavelength: the air's extinction at 550 nm is `g.haze_far.w`; at sea level Rayleigh is
// 13.5e-6/m of the 1.2e-4 a 25 km visual range has (11%), and it goes as lambda^-4: at 680 / 550
// / 440 nm 0.43 / 1 / 2.45 of its green. So blue is lost (and gained from the sky) 16% faster than
// green, red 6% slower: a far forest turns blue before it turns pale, as it does on the shots
// (the forest across Amungen at ~2 km: (0.08, 0.10, 0.13) linear against (0.08, 0.08, 0.04) near).
const AIR_SPECTRUM = vec3f(0.937, 1.0, 1.159);
// The aerosols' scale height (m): the boundary layer's haze is ~1-1.5 km deep. Not the weather's
// 29 m (`FOG_HEIGHT_FALLOFF`), under which a hilltop 2 km off was CLEARER than the shore at 300 m.
const AIR_SCALE_HEIGHT = 1200.0;
// The Mie forward glow toward the sun: the aerosols' single scattering, which the sky's own lobes
// (at the horizon) do not hold. It grows with the path and is lost again with it, (1 - T) T, so
// it peaks where half the air is in front (2 km at a fair noon) and the land still meets the sky.
const AIR_MIE_GLOW = 0.9;

// NOTHING IN `fog` MAY BRANCH (measured 2026-12-10, same binary, only common.wgsl swapped, the
// scene pass at the forest and village poses): HEAD's fog against no fog at all differed by
// 0.1-0.25 ms, the clear air alone (with its `if`) cost +0.15, but the air and the weather's haze
// together, each with an `if` in its path integral, cost +1.15 at the forest and +0.9 at the
// village. The same sum with the two `if`s gone (the air's integral as a series, the weather's
// as a `select`) costs +0.2. Putting the weather's term behind a UNIFORM branch (0 on a fair
// day) made it +1.15 again although the branch never ran. A compile-level cliff in the flora,
// cover and building shaders this is inlined into (three times in flora's `shade`), not
// arithmetic: keep `fog` straight-line code.
//
// The clear air's mean density along the eye's path to a point `dy` above or below it, as a
// share of the ground's: exp(-h0/H) (1 - e^-x) / x with x = dy / H, by its series. With H = 1200 m
// x stays under 0.1 on the island (a camera 120 m up looking at the water), where the four terms
// are exact to 1e-7, and at x = 1 still to 0.6%.
fn air_mean(dy: f32) -> f32 {
    let x = dy * (1.0 / AIR_SCALE_HEIGHT);
    let series = 1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0)));
    return exp(-max(g.cam_pos.y, 0.0) * (1.0 / AIR_SCALE_HEIGHT)) * max(series, 0.0);
}

// The sky at the horizon toward the plan direction `flat` (unit, y = 0): `sky_color` at h = 0 to
// the bit, its gradient a constant there (the horizon colour x mix(0.86, 1, smoothstep(-0.25,
// 0.05, 0)) = 0.98963) and pow(c, 9) as multiplies. `fog` reads it per fragment, so it is
// the few multiplies, not the full `sky_color` (three pow, a smoothstep) the first cut read.
fn sky_horizon(flat: vec3f) -> vec3f {
    let c = max(dot(flat, g.sky_sun.xyz), 0.0);
    let c2 = c * c;
    let c8 = c2 * c2 * c2 * c2;
    let sun_through = 1.0 - g.weather.x;
    return g.horizon.rgb * 0.98963 + g.sun_color.rgb * (c8 * c * 0.15 + pow(c, 2.2) * 0.035) * sun_through;
}

// The weather's haze (fog.gdshaderinc `langsommar_fog`, unchanged): rgb its colour, a how much of
// it lies in between. 0 on a fair day since the clear air left it (daylight.rs `fog_density`).
// Branch-free (above): the near-level path's limit by `select`, its first two terms.
fn weather_haze(dir: vec3f, dist: f32) -> vec4f {
    let k = FOG_HEIGHT_FALLOFF;
    let x = k * dir.y * dist;
    let mean = exp(-max(g.cam_pos.y, 0.0) * k) * select((1.0 - exp(-x)) / x, 1.0 - 0.5 * x, abs(x) < 1e-3);
    let f = 1.0 - exp(-g.haze_near.w * max(mean * dist, 0.0));
    var haze = mix(g.haze_near.rgb, g.haze_far.rgb, smoothstep(20.0, 420.0, dist));
    let ts = max(dot(dir, g.sky_sun.xyz), 0.0);
    let t2 = ts * ts;
    haze = mix(haze, g.haze_sun.rgb, t2 * t2 * 0.65);
    return vec4f(haze, f);
}

// rgb: the air's colour toward `world`; a: how much of it lies in between. Two layers folded as
// `fog_mist` folds the mist: the clear air behind, the weather's haze in front of it (the
// weather's alpha a_w over the air's a_a: a = a_a + a_w - a_a a_w). The transmittance is one
// number (green's) so every caller's mix(c, rgb, a) holds; the air's in-scatter is per channel.
// Folded, not shared by optical depth: a per-channel share of the depth (vec3 divides) is exact
// for two media in one path but was part of the first cut's cost; the fold is scalar, and it is
// the order the eye sees them in when the weather's 29 m layer lies low and the air above.
// Branch-free: see `air_mean`.
// Targets above the eye take the horizon's colour too (the sky's at their elevation would be
// bluer by a little): one sky read, not two.
fn fog(world: vec3f) -> vec4f {
    let delta = world - g.cam_pos.xyz;
    let dist = length(delta);
    let dir = delta / max(dist, 1e-4);
    let w = weather_haze(dir, dist);
    // the clear air
    let ta = g.haze_far.w * AIR_SPECTRUM * (air_mean(delta.y) * dist);
    let t_air = exp(-ta);
    let plan = vec2f(dir.x, dir.z);
    let flat = vec3f(plan.x, 0.0, plan.y) * inverseSqrt(max(dot(plan, plan), 1e-8));
    // Under a closing deck the light scattered into the path is the deck's, not a sunlit sky's:
    // the air takes the weather haze's colour by how far the deck has closed. With the sky's grey
    // (`sky_overcast`) an overcast 10:00 lifted the island at 1 km to a pale band (measured on the
    // shots, 2026-12-10): the deck is darker than the clear horizon it greys.
    let sky_h = mix(sky_horizon(flat), w.rgb, g.weather.x);
    let ts = max(dot(dir, g.sky_sun.xyz), 0.0);
    let ts2 = ts * ts;
    let glow = ts2 * ts2 * ts2 * AIR_MIE_GLOW * (1.0 - g.weather.x);
    let a_air = 1.0 - t_air.g;
    let air = sky_h * (1.0 - t_air) + g.haze_sun.rgb * (glow * a_air * t_air.g);
    // fold: the weather in front
    let a = a_air + w.a - a_air * w.a;
    return vec4f((air * (1.0 - w.a) + w.rgb * w.a) / max(a, 1e-5), a);
}

// THE DAWN MIST (fog.gdshaderinc `langsommar_mist`): the second exponential height layer, a
// blanket a couple of metres deep lying ON the lake. Derived, not dialled (fog.gdshaderinc's
// notes): FALLOFF 1.1/m is a 0.91 m scale height; SIGMA 0.09/m the extinction at the waterline
// at `ls_mist` 1, so a standing eye sees a half-veil at 50 m and the far shore gone.
const MIST_FALLOFF = 1.1;
const MIST_SIGMA = 0.09;

// The blanket's G(h) = (1 - exp(-k h)) / k above its anchor, ZERO below it: under the waterline
// is water, not air (an unclamped exponential there painted the shallow bed solid grey in
// Godot), and it is what makes the mirror's virtual ray carry exactly the reflected leg.
fn mist_column(h: f32) -> f32 {
    return select(0.0, (1.0 - exp(-MIST_FALLOFF * h)) / MIST_FALLOFF, h > 0.0);
}

// The mist's opacity along the segment `a` to `b`: the closed-form line integral of the density,
// (G(h_b) - G(h_a)) / dir.y, with the level-flight limit (density at `a` times length) at
// dir.y ~ 0.
fn mist_segment(a: vec3f, b: vec3f) -> f32 {
    if (g.mist.x <= 0.0) { return 0.0; }
    let delta = b - a;
    let dist = length(delta);
    if (dist < 1e-4) { return 0.0; }
    let dy = delta.y / dist;
    let ha = a.y - g.mist.y;
    let hb = b.y - g.mist.y;
    var integral = dist * select(0.0, exp(-MIST_FALLOFF * ha), ha > 0.0);
    if (abs(dy) > 1e-4) {
        integral = (mist_column(hb) - mist_column(ha)) / dy;
    }
    return 1.0 - exp(-g.mist.x * MIST_SIGMA * max(integral, 0.0));
}

// Along the eye ray to `world`.
fn mist(world: vec3f) -> f32 {
    return mist_segment(g.cam_pos.xyz, world);
}

// A REFLECTION READ OFF THE FRAME carries the eye's mist to what it shows; Godot's mirror camera
// rendered it through the REFLECTED leg instead (from the mirror at `mirror` to `hit`), which
// over the lake is far mistier: the leg lies in the blanket (an islet 150 m out: 0.19 from the
// eye, 0.68 off the water). The mist is one colour composited in front, so a second layer of
// transmittance T_leg / T_eye turns the one into the other exactly. Only ever adds: where the
// leg is clearer than the eye's ray the read keeps what it has.
fn mist_reflected(col: vec3f, mirror: vec3f, hit: vec3f) -> vec3f {
    if (g.mist.x <= 0.0) { return col; }
    let t_eye = 1.0 - mist(hit);
    let t_leg = 1.0 - mist_segment(mirror, hit);
    if (t_leg >= t_eye) { return col; }
    return mix(col, g.mist_color.rgb, 1.0 - t_leg / max(t_eye, 1e-5));
}

// The mist toward the sky along `dir` from an eye `eye_h` over the lake (sky.gdshader's share):
// the whole column above, which converges for dir.y > 0, so the blanket meets the dome without a
// seam by construction. Below the horizon dir.y is floored: those rays saturate to the mist.
fn sky_mist(dir: vec3f, eye_h: f32) -> f32 {
    if (g.mist.x <= 0.0) { return 0.0; }
    let column = (1.0 / MIST_FALLOFF - mist_column(eye_h)) / max(dir.y, 1e-3);
    return 1.0 - exp(-g.mist.x * MIST_SIGMA * column);
}

// fog.gdshaderinc `langsommar_fog_mist`: the haze, then the mist IN FRONT of it, folded into one
// (colour, alpha) so a single mix against the scene is both in sequence: the alpha is
// f + m - f m, the haze weighs f (1 - m), the mist m. At ls_mist 0 exactly `fog`.
fn fog_mist(world: vec3f) -> vec4f {
    let f = fog(world);
    let m = mist(world);
    if (m <= 0.0) { return f; }
    let a = f.a + m - f.a * m;
    return vec4f((f.rgb * (f.a * (1.0 - m)) + g.mist_color.rgb * m) / max(a, 1e-5), a);
}

// `apply_fog` with the dawn mist already worked out (`m`, 0..1): the building and the placed
// pieces pass indoor.wgsl's `indoor_mist`, the mist of the eye ray's part out of doors.
fn apply_fog_with_mist(color: vec3f, world: vec3f, m: f32) -> vec3f {
    let f = fog(world);
    var a = f.a;
    var rgb = f.rgb;
    if (m > 0.0) {
        a = f.a + m - f.a * m;
        rgb = (f.rgb * (f.a * (1.0 - m)) + g.mist_color.rgb * m) / max(a, 1e-5);
    }
    return mix(color, rgb, a);
}

// What every lit Godot material writes as its FOG (`langsommar_fog_mist`): the haze and the mist.
fn apply_fog(color: vec3f, world: vec3f) -> vec3f {
    let f = fog_mist(world);
    return mix(color, f.rgb, f.a);
}

// What an UNLIT Godot shader that calls `langsommar_cloud_dapple` does (shore.gdshader): the
// cloud's shadow, then the air in front of it. A lit one dapples its albedo (`lit`).
fn apply_air(color: vec3f, world: vec3f) -> vec3f {
    return apply_fog(cloud_dapple(color, world), world);
}

// THE LIT LAW (the lighting regrade, 2026-12-10; RENDERING.CLAUDE.md "THE LIT LAW"): every lit
// surface is its albedo times the light it receives, `albedo x (direct + ambient)`, the albedo ONCE.
// Every lit shader composes its diffuse through `ls_compose`; one that must shape its direct light
// before the albedo goes on (flora.wgsl's leaf, the knee) takes `ls_direct_k` where the second
// albedo stood. `direct`: the sun's and the lamps' light with their shadows and the direct share of
// the AO; `ambient`: the fill (GI, sky, indoor day) with its occlusion.
//
// THE OLD LAW, `albedo x (albedo x direct + ambient)`, was the Godot game's: every `light()` in
// game/shaders wrote `DIFFUSE_LIGHT += ALBEDO * LIGHT_COLOR * ATT * ndl / PI` and Godot multiplies
// DIFFUSE_LIGHT by the albedo again when it composes the pixel. Squaring a colour about doubles its
// saturation and kills its weakest channel first (spruce needles 0.26 -> 0.61 on screen, oak
// 0.49 -> 0.89: NATURE.CLAUDE.md "FOLIAGE IS TWICE AS SATURATED"); the user retired it ("Fix it
// everywhere"). `--albedo2` brings it back in the same binary (`g.lit.x`), for the A/B.
fn ls_direct_k(albedo: vec3f) -> vec3f {
    return select(vec3f(g.lit.y), albedo, g.lit.x > 0.5);
}

fn ls_compose(albedo: vec3f, direct: vec3f, ambient: vec3f) -> vec3f {
    return albedo * (ls_direct_k(albedo) * direct + ambient);
}

// The direct light's gain where the albedo already went on once in the old law too: the animals
// (skinned.wgsl), the GI's bounce off the ground (gi.wgsl), a prop's light off its own hollows and
// a vessel's water (props.wgsl). 1 under `--albedo2`, so the old look is the old look; under the lit
// law the gain `ls_compose` gives the direct light, so a bounce leaves the ground with the light the
// eye sees on it and an animal stands in the same sun as the grass.
fn ls_direct_gain() -> f32 {
    return select(g.lit.y, 1.0, g.lit.x > 0.5);
}

// Sun plus the fill, through the lit law.
//
// THE CLOUD'S SHADOW GOES ON THE ALBEDO, BEFORE THIS (phase 42): every lit Godot shader wrote
// `ALBEDO = langsommar_cloud_dapple(ALBEDO, world_pos)`. Under the old law the sun took the
// dapple twice and the fill once (a beach under a cloud read 35 % over Godot's when the port put
// it on the lit colour); under the lit law both take it once.
// Callers pass `cloud_dapple(albedo, world)` and finish with `apply_fog`; `apply_air` is for
// what is unlit (the far shore).
// `ao`: the pixel's ambient occlusion. It takes the ambient light in full and the direct by
// AO_LIGHT_AFFECT, as Godot applies a material's AO.
fn lit(albedo: vec3f, n: vec3f, shadow: f32, world: vec3f, ao: f32) -> vec3f {
    return lit_sun(albedo, n, vec3f(shadow), world, ao);
}

// `lit` with the sun's share coloured: `sun` is its shadow times what else only the sun gets
// (the bed's slant and caustic under the lake, caustics.wgsl), as a Godot `light()` that
// multiplies the directional light alone.
fn lit_sun(albedo: vec3f, n: vec3f, sun: vec3f, world: vec3f, ao: f32) -> vec3f {
    let ndl = max(dot(n, g.sun_dir.xyz), 0.0);
    // `--aodbg`: the occlusion alone, as grey.
    if (g.camera.w > 0.5) { return vec3f(ao * 0.6); }
    let direct = mix(1.0, ao, AO_LIGHT_AFFECT);
    return ls_compose(albedo, (g.sun_light.rgb * ndl * sun + point_lights(world, n)) * direct, ambient_at(world, n) * ao);
}

// ---- THE POINT LIGHTS' SHADOWS (lamp_shadow.rs; the shadows row's ultra, 2026-12-08). Six
// depth faces about a fixed origin a light, projected analytically: the face is the major axis of
// (p - origin), its view lamp_shadow.rs `face_view_proj` (look_to_rh with up +Y, +Z on the Y
// faces; a perspective of tan_half `g.lamp.y`), its CPU twin `project`, held to each other by a test.
// The flicker moves no texel: the origin is pinned (lamp_shadow.rs `PIN`).

// Each fragment's visibility of the four lights, set once by `lamp_shadows` before its lighting;
// `point_light` multiplies it in. Left at 1 by what never sets it (the smoke, the drops) and on
// every row but ultra.
var<private> lamp_vis: array<f32, POINT_SLOTS> = array<f32, POINT_SLOTS>(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0);
var<private> lamp_done: bool = false;
// How far this fragment is inside a house's room (indoor.wgsl `ls_indoor_which`), for the
// lights that stand in one (`point_reach`, renderer `Light::housed`). -1: the caller does not
// know (the ground, the plants, the smoke), and every light reaches it. The building and the
// pieces set it before their lighting.
var<private> surf_indoor: f32 = -1.0;
// The rooms round it, for a housed light's own room (`point_reach`): the indoor map's four
// texels nearest the air in front of it (their third channel, 1 + the room's number; 0 none) and
// their bilinear weights (indoor.wgsl `ls_room_texels`, which the building and the pieces call).
var<private> surf_rooms: vec4f = vec4f(0.0);
var<private> surf_room_w: vec4f = vec4f(0.0);

// The receiver's offsets, in texels at the receiver's own distance: along the normal (more as the
// light grazes) and toward the light. FAILED: a fixed offset in metres; a perspective face's
// texel grows with the distance, so a candle's shadow bit 2 m off and floated 20 cm off.
const LAMP_NORMAL_TEXELS = 1.5;
const LAMP_TOWARD_TEXELS = 1.0;

// Light `i`'s visibility at `world` facing `n` (geometric normal; zero for none): a 3x3 of bilinear
// compares, two texels wide, on the face the point falls in.
fn lamp_visibility(i: i32, world: vec3f, n: vec3f) -> f32 {
    let s = g.lamps[i * 2];
    if (s.w < 0.5 || g.lamp.x <= 0.0) { return 1.0; }
    let far = g.lamps[i * 2 + 1].x;
    let to = s.xyz - world;
    let dist = max(length(to), 1e-3);
    let l = to / dist;
    let texel = 2.0 * g.lamp.y * dist * g.lamp.x;
    let ndl = clamp(dot(n, l), 0.0, 1.0);
    let p = world + n * (texel * LAMP_NORMAL_TEXELS * sqrt(1.0 - ndl * ndl)) + l * (texel * LAMP_TOWARD_TEXELS);
    let d = p - s.xyz;
    let a = abs(d);
    var axis = 2;
    if (a.x >= a.y && a.x >= a.z) { axis = 0; } else if (a.y >= a.z) { axis = 1; }
    var fwd = vec3f(0.0);
    fwd[axis] = select(1.0, -1.0, d[axis] < 0.0);
    let face = axis * 2 + select(0, 1, d[axis] < 0.0);
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), axis == 1);
    let rs = cross(fwd, up);
    let us = cross(rs, fwd);
    let w = max(dot(d, fwd), g.lamp.z);
    let cot = 1.0 / g.lamp.y;
    let uv = vec2f(0.5 + 0.5 * dot(d, rs) * cot / w, 0.5 - 0.5 * dot(d, us) * cot / w);
    let depth = far / (far - g.lamp.z) * (1.0 - g.lamp.z / w);
    // past the reach there is no light to shadow; the far plane would read it lit anyway
    if (depth >= 1.0) { return 1.0; }
    let layer = i32(s.w - 0.5) + face;
    // Four bilinear compares half a texel off the centre: each weighs 2x2 texels, so the four
    // make a flat-topped tent over 3x3, smooth enough. MEASURED (Mac, 1440p, a campfire on
    // the sand among reeds, its faces cached): the 3x3 grid of nine taps cost the scene pass
    // +0.76 ms, every reed and blade in reach paying nine taps under its overdraw.
    var sum = 0.0;
    for (var k = 0; k < 4; k++) {
        let o = vec2f(f32(k & 1), f32(k >> 1u)) - 0.5;
        sum += textureSampleCompareLevel(lamp_map, shadow_samp, uv + o * g.lamp.x, layer, depth);
    }
    return sum * 0.25;
}

// Set this fragment's visibility of the lights (`lamp_vis`), before its lighting; a second call
// is nothing. `n`: the surface's geometric normal. `point_lights` calls it with the shading normal
// for whatever has not (the ground, the plants); the building and the pieces call it first with
// their geometric one.
fn lamp_shadows(world: vec3f, n: vec3f) {
    if (lamp_done || g.lamp.x <= 0.0 || g.points[0].w <= 0.0) { return; }
    lamp_done = true;
    for (var i = 0; i < point_count(); i++) {
        // Out of the light's reach its shadow is never read (`point_reach` is 0): no lookup.
        // MEASURED before this test: every filled slot cost ultra ~0.2 ms more than high at
        // 1440p, the shadow projected for pixels the light could not reach.
        let p = g.points[i * 4];
        let to = p.xyz - world;
        if (dot(to, to) < p.w * p.w) {
            lamp_vis[i] = lamp_visibility(i, world, n);
        }
    }
}

// The fires' bulbs: what the four point lights put on a surface facing `n`. Godot's omni
// falloff: a power of the distance (`omni_attenuation`; 2, the inverse square, for the fires
// and the torch), windowed to nothing at the reach. No shadows (campfires.gd's bulbs cast
// none: a flickering omni shadow in a canopy crawls); a light that in the Godot game left
// its furnace only through an opening, by its shadow, is given that opening as a cone here
// (the smelter's core). The caller multiplies by the albedo twice, as for the sun.
// On the shadows row's ultra the light is shadowed: `lamp_vis`, set by `lamp_shadows` (its
// origin pinned, so the flicker is energy and never a moving shadow).
fn point_light(i: i32, world: vec3f) -> vec4f {
    var l = point_reach(i, world);
    l.w *= lamp_vis[i];
    return l;
}

// `point_light` without the shadow (the SUBSURFACE kind's transmission samples its own).
fn point_reach(i: i32, world: vec3f) -> vec4f {
    // xyz: toward the light, unit; w: what arrives, before the colour (0: nothing).
    let p = g.points[i * 4];
    if (p.w <= 0.0) { return vec4f(0.0); }
    // Nothing under the light's floor: a candle in a room must not light the ground under the
    // deck through the boards (no shadows here to stop it). Renderer `Light::floor`.
    if (world.y < g.points[i * 4 + 3].x) { return vec4f(0.0); }
    // Only the house's insides, from a light standing in a room with no shadow this frame: a
    // candle lit the porch roof through the gable wall (the user's shot of Storberga,
    // 2026-12-09). Renderer `Light::housed`; a shadowed light is stopped by the walls themselves
    // and still spills out of an open door.
    // ONLY ITS OWN ROOM (the user, 2026-12-09, at high: "candle light extends into the
    // neighboring room through the walls"): the share of the four texels round the surface's air
    // that are the light's room, blended, so in an open doorway between two rooms the light
    // fades over a texel (0.2 m) instead of drawing the map's staircase across a turned house.
    var housed = 1.0;
    let home = g.points[i * 4 + 3].y;
    if (home > 0.5 && surf_indoor >= 0.0 && !(g.lamp.x > 0.0 && g.lamps[i * 2].w > 0.0)) {
        let mine = select(vec4f(0.0), vec4f(1.0), abs(surf_rooms - vec4f(home)) < vec4f(0.5));
        housed = surf_indoor * dot(surf_room_w, mine);
        if (housed <= 0.0) { return vec4f(0.0); }
    }
    let to = p.xyz - world;
    let d2 = dot(to, to);
    let d = sqrt(d2);
    if (d >= p.w) { return vec4f(0.0); }
    let dir = to / max(d, 1e-3);
    let r = d / p.w;
    let r4 = r * r * r * r;
    var fall = (1.0 - r4) * (1.0 - r4);
    let decay = g.points[i * 4 + 1].w;
    if (decay == 2.0) {
        // an extended source (renderer `Light::size`; 0 a point) lights what is inside its size
        // as from its size away
        let size = g.points[i * 4 + 3].z;
        fall /= max(d2 + size * size, 0.01);
    } else {
        fall *= pow(max(d, 0.1), -decay);
    }
    let cone = g.points[i * 4 + 2];
    if (cone.w > -1.5) {
        fall *= smoothstep(cone.w - 0.1, cone.w + 0.1, dot(-dir, cone.xyz));
    }
    return vec4f(dir, fall * housed);
}

fn point_lights(world: vec3f, n: vec3f) -> vec3f {
    var sum = vec3f(0.0);
    // The lights are filled from slot 0: an empty first slot is no lights at all, which is
    // nearly every frame. Without this the loop cost 0.24 ms of GPU in the forest pose, unlit.
    if (g.points[0].w <= 0.0) { return sum; }
    lamp_shadows(world, n);
    for (var i = 0; i < point_count(); i++) {
        let l = point_light(i, world);
        if (l.w <= 0.0) { continue; }
        sum += g.points[i * 4 + 1].rgb * l.w * max(dot(n, l.xyz), 0.0);
    }
    return sum;
}

// ---- WET SURFACES: game/shaders/ls_wet.gdshaderinc, ported (Lagarde, "Water drop 3b").
// The ground wets drop by drop (`g.wet.y`, the speckle come so far) and dries in patches
// (`g.wet.z`, a noise field crossed lowest first); `g.wet.x` only says whether there is
// anything to draw. Porous surfaces darken (and grow richer, never greyer); what faces up
// takes a film: a roughness drop, the sky's mirror on it and the lights' glint.
fn ls_wet_on() -> bool { return g.wet.x > 0.001; }

fn ls_wet_hash(c: vec2f) -> vec3f {
    var p = fract(vec3f(c.x, c.y, c.x) * vec3f(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

fn ls_wet_noise(p: vec2f) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(ls_wet_hash(i).x, ls_wet_hash(i + vec2f(1.0, 0.0)).x, f.x),
        mix(ls_wet_hash(i + vec2f(0.0, 1.0)).x, ls_wet_hash(i + vec2f(1.0, 1.0)).x, f.x), f.y);
}

// One size of drop marks: cells of `cell` metres, a mark in some of them, landed once the
// cover passes its own moment, then spreading.
//
// SPLATTERS, NOT DISCS, AND NO GRID (the engine's own; the user: the drops "read as perfect
// circles, and the pattern looks gridded"). Godot's mark was a disc at a spot jittered over the
// middle half of its cell, in every cell, so the cells showed as rows. Now a fifth of the cells
// stay dry, a drop lands anywhere in its cell, and each is its own shape: a size, a stretch along
// a turn of its own, an edge broken by three to six lobes and a finer ripple, and up to three
// droplets thrown off beyond it. Still wetness only: what it marks darkens and glosses as before.
fn ls_wet_marks(q: vec2f, cell: f32, cover: f32) -> f32 {
    let gq = q / cell;
    let base = floor(gq);
    var wet = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let c = base + vec2f(f32(x), f32(y));
            let h = ls_wet_hash(c);
            let age = cover * 1.2 - h.z;
            if (age <= 0.0) { continue; }
            let k = ls_wet_hash(c + 71.37);
            if (k.x < 0.2) { continue; }
            let m = ls_wet_hash(c - 29.11);
            // Its size, and how far it has spread; capped so a mark stays within the 3 x 3 it is
            // looked up from.
            let r = min((0.12 + 0.6 * age) * (0.55 + 0.7 * k.y), 0.55);
            // Into the drop's own frame: turned and stretched.
            let turn = k.z * 6.2832;
            let cs = vec2f(cos(turn), sin(turn));
            let d0 = gq - (c + h.xy);
            var d = vec2f(dot(d0, cs), dot(d0, vec2f(-cs.y, cs.x)));
            d.x /= 1.0 + 0.35 * m.x;
            let len = length(d);
            let a = atan2(d.y, d.x);
            let lobes = 3.0 + floor(m.y * 4.0);
            let edge = r * (1.0 + 0.12 * sin(lobes * a + m.z * 6.2832) + 0.06 * sin((2.0 * lobes + 1.0) * a + k.x * 9.0));
            wet = max(wet, 1.0 - smoothstep(edge - 0.08, edge, len));
            // The droplets thrown off: out along their own bearings, a share of the mark's size.
            for (var s = 0; s < 3; s++) {
                let t = ls_wet_hash(c + f32(s) * 13.7 + 5.3);
                if (t.z < 0.45) { continue; }
                let b = t.x * 6.2832;
                let at = vec2f(cos(b), sin(b)) * r * (1.2 + 0.4 * t.y);
                let sr = r * (0.12 + 0.12 * t.z);
                wet = max(wet, 1.0 - smoothstep(sr - 0.05, sr, length(d - at)));
            }
        }
    }
    return wet;
}

// 0..1: how wet this spot is, before its exposure. `fw`: the marks' footprint, a pixel's
// width in metres on the surface's own plane (the caller's fwidth, taken outside branches).
fn ls_wet_pattern(wn: vec3f, wp: vec3f, fwq: f32) -> f32 {
    var wet = 0.0;
    if (g.wet.z < 0.999) {
        let n = 0.8 * ls_wet_noise(wp.xz * 0.7) + 0.2 * ls_wet_noise(wp.xz * 1.9 + 17.0);
        let at = g.wet.z * 1.4 - 0.2;
        wet = smoothstep(at - 0.2, at + 0.2, n);
    }
    if (g.wet.y > 0.001 && wet < 0.999) {
        let an = abs(wn);
        var q = wp.xy;
        if (an.y >= max(an.x, an.z)) { q = wp.xz; } else if (an.x > an.z) { q = wp.zy; }
        // Three sizes at scales that do not divide each other, the larger two turned off the
        // smallest's axes, so no lattice lines up with another.
        let qa = vec2f(q.x * 0.81 - q.y * 0.59, q.x * 0.59 + q.y * 0.81);
        let qb = vec2f(q.x * 0.36 + q.y * 0.93, -q.x * 0.93 + q.y * 0.36);
        var drops = max(ls_wet_marks(q, 0.045, g.wet.y), ls_wet_marks(qa + 3.7, 0.071, g.wet.y * 0.85));
        drops = max(drops, ls_wet_marks(qb + 11.3, 0.113, g.wet.y * 0.75));
        let fw = fwq / 0.045;
        drops = mix(drops, smoothstep(0.0, 0.9, g.wet.y), smoothstep(0.35, 1.2, fw));
        drops = max(drops, smoothstep(0.82, 1.0, g.wet.y));
        wet = max(wet, drops);
    }
    return wet;
}

// The footprint for `ls_wet_pattern`: Godot's max(fwidth(q.x), fwidth(q.y)) for the plane the
// marks lie on. Uniform control flow: call it at the top of a fragment.
fn ls_wet_footprint(wn: vec3f, wp: vec3f) -> f32 {
    let an = abs(wn);
    var q = wp.xy;
    if (an.y >= max(an.x, an.z)) { q = wp.xz; } else if (an.x > an.z) { q = wp.zy; }
    return max(fwidth(q.x), fwidth(q.y));
}

fn ls_wet_exposure(wn: vec3f) -> f32 {
    let up = clamp(wn.y, -1.0, 1.0);
    return select(mix(0.6, 0.25, -up), mix(0.6, 1.0, up), up >= 0.0);
}

// How wet THIS surface is: the world's wetness times its exposure to the sky, nothing under
// the waterline (`sea`).
fn ls_wet_at(wn: vec3f, wp: vec3f, sea: f32, fwq: f32) -> f32 {
    return ls_wet_pattern(wn, wp, fwq) * ls_wet_exposure(wn) * smoothstep(sea - 0.06, sea + 0.01, wp.y);
}

// What has no surface to mark (a blade, a leaf): the wet share of the ground, evenly.
fn ls_wet_even_at(wn: vec3f, wp: vec3f, sea: f32) -> f32 {
    let share = max(smoothstep(0.0, 0.9, g.wet.y), 1.0 - g.wet.z);
    return share * ls_wet_exposure(wn) * smoothstep(sea - 0.06, sea + 0.01, wp.y);
}

// Wet is darker and RICHER, never greyer (LS_WET_RICH), by Lagarde's porosity.
const LS_WET_RICH = 0.3;
fn ls_wet_albedo(albedo: vec3f, porosity: f32, wet: f32) -> vec3f {
    let grey = dot(albedo, vec3f(0.2126, 0.7152, 0.0722));
    let rich = max(mix(vec3f(grey), albedo, 1.0 + LS_WET_RICH * wet), vec3f(0.0));
    return rich * mix(1.0, mix(1.0, 0.2, porosity), wet);
}

fn ls_wet_roughness(rough: f32, wet: f32, up: f32) -> f32 {
    return mix(rough, mix(0.42, 0.18, clamp(up, 0.0, 1.0)), wet * wet);
}

// The film's highlight, one light's worth (`lc`: Godot's LIGHT_COLOR, colour x energy x PI).
fn ls_wet_gloss(n: vec3f, v: vec3f, l: vec3f, lc: vec3f, att: f32, rough: f32) -> vec3f {
    let ndl = dot(n, l);
    if (rough > 0.97 || ndl <= 0.0) { return vec3f(0.0); }
    let h = normalize(v + l);
    let ndh = max(dot(n, h), 0.0);
    let ndv = max(dot(n, v), 1e-4);
    let a = rough * rough;
    let a2 = a * a;
    let dd = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * dd * dd);
    let vis = 0.5 / (ndl * sqrt(ndv * ndv * (1.0 - a2) + a2) + ndv * sqrt(ndl * ndl * (1.0 - a2) + a2));
    let fr = 0.02 + 0.98 * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    return lc * (att * ndl * min(d_ggx * vis * fr, 4.0) * (1.0 - smoothstep(0.6, 0.97, rough)));
}

// The film's whole specular: the sun's and the four lights' glints, and the sky in it.
// Godot's own part of this is its sky reflection on a material's SPECULAR (f0 = 0.16 s^2,
// Karis's environment BRDF with Godot's `clamp(50 f0)` on the bias): here the sky is
// `sky_color` (the gradient and the sun's lobes, the deck-free sky Godot's radiance map holds)
// read along the reflection, unblurred by the roughness. `shadow`: the sun's (LS_ATT).
// A FILM'S SHINE CROSSES THE RAIN (2026-12-11, the user, in a downpour: "The shine on the distant
// water also seems to defy the haze"). Measured: the bright slabs on the far waterline were a far
// islet's wet beach, and the shine on it was THE LIGHTNING's: a bolt is a point light with no
// falloff and a 30 km reach (main.rs, `flash_light`), so its glint lit every wet beach in sight
// and nothing veiled it (the beach went with the whole film off; with the sun's gloss and the
// sky's reflection zeroed it stayed). Every term here now takes the rain's own extinction, about
// 500 m of visibility in a downpour, 0.006 a metre, over both legs of the light's path
// (RAIN_SHINE_K): a lamp 5 m off keeps 94 %, a bolt's glint on a beach 400 m off nothing.
// FAILED first: the fog's alpha once more, which is thin in front of a far shore (the rain's own
// walls, rain.wgsl, do most of its greying), and changed nothing (68 -> 63 grey levels).
const RAIN_SHINE = vec2f(0.02, 0.5);
const RAIN_SHINE_K = 0.012;
fn rain_through(world: vec3f) -> f32 {
    let share = smoothstep(RAIN_SHINE.x, RAIN_SHINE.y, g.weather.z);
    if (share <= 0.0) { return 1.0; }
    return exp(-RAIN_SHINE_K * share * distance(world, g.cam_pos.xyz));
}

fn ls_wet_specular(n: vec3f, world: vec3f, rough: f32, spec: f32, shadow: f32, ao: f32) -> vec3f {
    if (spec <= 0.0 && rough > 0.97) { return vec3f(0.0); }
    let v = normalize(g.cam_pos.xyz - world);
    let through = rain_through(world);
    var s = ls_wet_gloss(n, v, g.sun_dir.xyz, g.sun_light.rgb * 3.14159265, shadow, rough) * through;
    if (g.points[0].w > 0.0) {
        for (var i = 0; i < point_count(); i++) {
            let l = point_light(i, world);
            if (l.w <= 0.0) { continue; }
            s += ls_wet_gloss(n, v, l.xyz, g.points[i * 4 + 1].rgb * 3.14159265, l.w, rough) * through;
        }
    }
    if (spec > 0.0) {
        let ndv = max(dot(n, v), 1e-4);
        let f0 = 0.16 * spec * spec;
        let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
        let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
        let r = rough * c0 + c1;
        let a004 = min(r.x * r.x, exp2(-9.28 * ndv)) * r.x + r.y;
        let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
        let rv = reflect(-v, n);
        // Godot's horizon occlusion of a reflection that points into the surface.
        let horizon = min(1.0 + dot(rv, n), 1.0);
        s += sky_color(rv) * horizon * horizon * (ab.x * f0 + ab.y * clamp(50.0 * f0, 0.0, 1.0)) * ao * through;
    }
    return s;
}

// ---- a metal's light (building.wgsl's metal sets, the aged brass; pt_surface.wgsl's record)

// Karis's analytic environment BRDF (Godot's `env_brdf_approx`, as `fs_glass` and the wet film
// write it inline): the scale and bias on f0 of what a surface of roughness `rough` returns of
// an even surround, at `nv` = N.V.
fn env_brdf_ab(rough: f32, nv: f32) -> vec2f {
    let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    return vec2f(-1.04, 1.04) * a004 + r.zw;
}

// One light's GGX lobe on f0 (Godot's `light_compute` specular: D_GGX, the height-correlated
// Smith visibility, Schlick on L.H), times N.L. Multiply by the light's colour x energy x PI.
fn ggx_lobe(n: vec3f, v: vec3f, l: vec3f, rough: f32, f0: vec3f) -> vec3f {
    let ndl = clamp(dot(n, l), 0.0, 1.0);
    if (ndl <= 0.0) { return vec3f(0.0); }
    let h = normalize(v + l);
    let ndh = clamp(dot(n, h), 0.0, 1.0);
    let nv = max(dot(n, v), 1e-4);
    let a = max(rough * rough, 0.002);
    let a2 = a * a;
    let dd = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * dd * dd);
    let vis = 0.5 / (ndl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(ndl * ndl * (1.0 - a2) + a2));
    let fr = f0 + (vec3f(1.0) - f0) * pow(1.0 - clamp(dot(l, h), 0.0, 1.0), 5.0);
    return fr * (ndl * d_ggx * vis);
}
