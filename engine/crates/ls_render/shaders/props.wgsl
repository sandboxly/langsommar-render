//#include "common.wgsl"

// Placed pieces: glb models, one draw a (model, material), instanced by a per-instance matrix.
//
// A MATERIAL STUDIO SET (2026-11-21, props.rs WEARS, msset.rs): a part that wears one reads its
// normal, roughness, metallic and ao maps as workbench.gdshaderinc does: `uv_scale`, the normal
// map at `normal_strength` faded out from 2 to 6 m, roughness = map x rough_gain + rough_bias,
// metal = map x metal_amount, the rain darkening by `porosity`, the map's AO on the indirect, and
// Godot's GGX specular (f0 from `specular`, or the albedo where metal). A part with no set reads
// the defaults (flat normal at strength 0, specular 0): the light it always had.
// THE TANGENT FRAME IS DERIVED, NOT READ: the props' vertex has none (the bed's wood has none in
// its glb either). Godot's binormal is cross(N, T) * w with ITS w, the negation of mikktspace's
// (CLAUDE.md), so Godot's B points along -dP/dv: toward the image's top, the normal map's +green.
// The frame below is built from the screen derivatives of the position and the uv (dP/du, dP/dv
// exactly, Schuler's cotangent frame) and the map's y is laid along -dP/dv. Derived, not tuned.
//
//   kind 3, SOIL   flower_bed_soil.gdshader: the flower bed's soil and the sown mound. DRY soil
//           is a pale dusty crust, MOIST soil the texture darkened and enriched, and the aimed
//           slot (or a berry's 2x2 block) lit. The mound's `a` is its moisture, `b` 0. The bed's
//           are PACKED (`slot_wet`): each slot's moisture in five bits, `a` the first row's, `b`
//           -(1 + code + 16 x the second row's), the code what is lit: 1..8 a slot + 1, 10..12 a
//           block's left column + 10, else nothing.
//   kind 4, CUTOUT the flower bed's plants (flowers.rs `garden`): the meadow's atlas, cut at
//           params.x. Drawn `late` (no prepass, no shadow: a prepass has no fragment to cut).
//
// TWO MATERIALS ARE MORE THAN THEIR ALBEDO (phase 26), both out of workbench.gdshaderinc:
//   kind 1, WB_EMBERS  the smelter's burning charge and the smithy's coals. The embers set's
//           Emission map is DATA: R the heat (the cracks hottest), G the block's id, B the ash
//           crust. The heat becomes a blackbody glow, dark red through orange to yellow-white,
//           and moves: each block breathes on its own clock, and a slow hot draught rolls up
//           through the bed. The instance's `a` is the fire's strength (`glow`).
//   kind 2, WB_POUR    the smelter's cast metal. The mesh's COLOR is the pour's TIMETABLE, in
//           units of the whole four-mould pour: r when the metal reaches this point, g how
//           long an ingot takes to fill (0 on a stream), b the ingot's floor, model y. The
//           instance's `a` is the pour's clock (`pour_now`) and `b` where this run stops
//           (`pour_end`). A stream is revealed behind its front, an ingot's top rises from its
//           floor, and everything cools from white-yellow through orange and dull red.
// Of that shader NOT here: the normal, roughness, ao and metallic maps and the GGX lobe (a
// cold ingot is its albedo, lit as stone is), the rain's darkening, the cloud dapple.
//
//   kind 6, SUBSURFACE (2026-12-08; replaced the same day's WAX approximation, RENDERING.CLAUDE.md
//           "SUBSURFACE"): a translucent solid lit THROUGH itself, the beeswax candle first;
//           honeycomb, soap, cheese, skin-like things after it. PLAIN DATA, no per-thing code:
//           the row (props.rs `Subsurface`: `sss`, `emit` and `params` below), the set's
//           `_subsurface.png` (Material Studio's channel: hue the colour light takes through,
//           brightness how much passes; white without one) and the mesh's COLOR ALPHA (its LOCAL
//           THICKNESS, baked by the inverted-normal ray average, x `sss.y` metres). `ss_light`:
//           (1) DIFFUSION per channel: a channel's scattering distance is the row's distance x the
//               map's hue; the mapped normal softens toward the body's by it (red loses the
//               honeycomb's detail first) and the light wraps the curvature (the local radius,
//               half the thickness) by it, energy-conserving (pre-integrated skin's idea).
//           (2) TRANSMISSION for the sun and every bulb: Beer-Lambert per channel through the
//               chord a sphere of the local thickness has along the light (T max(-n.l, min)),
//               along Barre-Brisebois' bent view lobe and a back-diffuse share; the sun's share is
//               shadowed at the far side.
//           (3) AN EMITTER INSIDE (the flame, while the instance burns: its `glow`): a disc
//               (`params`: centre in the model's frame, radius) the light enters by (the melt
//               pool); every point glows by exp(-L / d) per channel, L its distance from the disc,
//               spread as rho / (rho + L). A lit candle is never dark under its own flame,
//               whatever bulb it got.
//           Fog, the sun's shadow and the AO stay common.wgsl's; the specular block runs after.

struct Material {
    color: vec4f,   // rgb: the base colour factor (and the set's albedo_gain); a: the kind
    params: vec4f,  // kind 2: x = cool_span, pour units from white heat to dark; kind 4: x = the cut
    ms: vec4f,      // a set's uv scale x, y; normal strength; porosity
    pbr: vec4f,     // specular, rough_gain, rough_bias, metal_amount
    sss: vec4f,     // kind 6: x scattering distance (m), y metres per unit of colour alpha (the
                    // thickness), z transmission strength, w the emitter's share in the AO
    emit: vec4f,    // kind 6: the emitter's radiance at its disc (linear rgb x power); w the
                    // screen-space blur's PROFILE (props.rs numbers them from 1; sss.rs)
}
@group(1) @binding(0) var<uniform> mat: Material;
@group(1) @binding(1) var samp: sampler;
@group(1) @binding(2) var albedo: texture_2d<f32>;
@group(1) @binding(3) var emission: texture_2d<f32>;
@group(1) @binding(4) var normal_map: texture_2d<f32>;
@group(1) @binding(5) var rough_map: texture_2d<f32>;
@group(1) @binding(6) var metal_map: texture_2d<f32>;
@group(1) @binding(7) var ao_map: texture_2d<f32>;

//#include "indoor.wgsl"
//#include "rain_rings.wgsl"
//#include "paint.wgsl"
// The paint mask (props.rs `PAINTABLE`): 1 where the piece's wood takes a coat; black elsewhere.
@group(1) @binding(8) var paint_mask: texture_2d<f32>;

struct VIn {
    @location(0) pos: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) m0: vec4f,   // w: the instance's `a` (glow, or pour_now)
    @location(4) m1: vec4f,   // w: the instance's `b` (pour_end)
    @location(5) m2: vec4f,   // w: 1 = this is the pour (the vertex stage moves it)
    @location(6) m3: vec4f,   // xyz: the translation; w: 1 = ghost, 2 = a ghost that may not stand there
    @location(7) color: vec4f,
    // a piece in hand (props.rs `push_held`): last frame's pose; p3.w 1 when there is one
    @location(8) p0: vec4f,
    @location(9) p1: vec4f,
    @location(10) p2: vec4f,
    @location(11) p3: vec4f,
    // the piece's paint (props.rs `PaintBlock`): the coat (w the stroke's clock), the old coat
    // (w the bands), the stroke's area, its timing
    @location(12) q0: vec4f,
    @location(13) q1: vec4f,
    @location(14) q2: vec4f,
    @location(15) q3: vec4f,
}

struct V {
    // Invariant: the depth prepass and the scene pass must land on the same depth, bit for bit.
    @invariant @builtin(position) clip: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) ghost: f32,
    @location(4) color: vec4f,   // the vertex colour; on the pour: arrive, fill, pour_now, pour_end
    // flat: the soil packs 24 bits in each (`slot_wet`), which an interpolation would smear
    @location(5) @interpolate(flat) glow: f32,
    @location(6) local: vec3f,   // the model's own position (the soil's slots)
    @location(7) @interpolate(flat) lit_code: f32,  // the instance's `b` (the soil's lit slot or block)
    @location(8) prev_world: vec4f,  // a piece in hand: where this point was last frame; w 1 then
    @location(9) @interpolate(flat) q0: vec4f,
    @location(10) @interpolate(flat) q1: vec4f,
    @location(11) @interpolate(flat) q2: vec4f,
    @location(12) @interpolate(flat) q3: vec4f,
}

@vertex
fn vs(i: VIn) -> V {
    var o: V;
    let m = mat3x3f(i.m0.xyz, i.m1.xyz, i.m2.xyz);
    var pos = i.pos;
    o.color = i.color;
    if (i.m2.w > 0.5) {
        let reached = min(i.m0.w, i.m1.w);
        var arrive = i.color.r;
        var fill = 1.0;
        if (i.color.g > 0.0) {
            // an ingot: its top rises from the mould's floor as it fills, and the top is the last metal in
            fill = clamp((reached - i.color.r) / i.color.g, 0.0, 1.0);
            pos.y = mix(i.color.b, pos.y, fill);
            arrive = i.color.r + i.color.g * fill;
        }
        o.color = vec4f(arrive, fill, i.m0.w, i.m1.w);
    }
    o.world = m * pos + i.m3.xyz;
    o.normal = m * i.normal;
    o.uv = i.uv;
    o.ghost = i.m3.w;
    o.glow = i.m0.w;
    o.local = pos;
    o.lit_code = i.m1.w;
    o.clip = g.view_proj * vec4f(o.world, 1.0);
    o.q0 = i.q0;
    o.q1 = i.q1;
    o.q2 = i.q2;
    o.q3 = i.q3;
    o.prev_world = vec4f(0.0);
    if (i.p3.w > 0.5) {
        o.prev_world = vec4f(mat3x3f(i.p0.xyz, i.p1.xyz, i.p2.xyz) * pos + i.p3.xyz, 1.0);
    }
    return o;
}

struct Out {
    @location(0) color: vec4f,
    // A piece stands still: no velocity of its own. Written all the same, because without a
    // depth prepass a piece drawn over a plant must take the plant's off the pixel. A piece in
    // hand writes its own (it moves with the eye, not the world).
    @location(1) velocity: vec4f,
}

@fragment
fn fs(i: V, @builtin(front_facing) front: bool) -> Out {
    var o: Out;
    o.color = shade(i, front);
    o.velocity = vec4f(VELOCITY_NONE);
    if (i.prev_world.w > 0.5) {
        o.velocity = velocity((g.prev_view_proj * vec4f(i.prev_world.xyz, 1.0)).xyw, i.clip.xy);
    }
    return o;
}

// THE SUBSURFACE GATHER (effects High; sss.rs): the kind's parts drawn again over the scene's
// depth into their own target: rgb the front-diffuse term the scene pass added, fogged as it was
// (the fog is affine, mix(c, fog, a): fog(D) - fog(0) is D's share of the pixel); a the profile,
// the target's own mask. A blueprint is no wax: it takes none of the blur.
@fragment
fn fs_gather(i: V, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    ss_front_d = vec3f(0.0);
    _ = shade(i, front);
    if (i.ghost > 0.5 || u32(mat.color.a + 0.5) != 6u) { discard; }
    var n = normalize(i.normal);
    if (!front) { n = -n; }
    let m = indoor_mist(i.world, ls_indoor_which(i.world, n));
    let d = apply_fog_with_mist(ss_front_d, i.world, m) - apply_fog_with_mist(vec3f(0.0), i.world, m);
    return vec4f(d, mat.emit.w);
}

fn wb_hash3(p0: vec3f) -> f32 {
    var p = fract(p0 * 0.3183099 + vec3f(0.71, 0.113, 0.419));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

fn wb_vnoise(x: vec3f) -> f32 {
    let i = floor(x);
    var f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(wb_hash3(i), wb_hash3(i + vec3f(1.0, 0.0, 0.0)), f.x), mix(wb_hash3(i + vec3f(0.0, 1.0, 0.0)), wb_hash3(i + vec3f(1.0, 1.0, 0.0)), f.x), f.y),
        mix(mix(wb_hash3(i + vec3f(0.0, 0.0, 1.0)), wb_hash3(i + vec3f(1.0, 0.0, 1.0)), f.x), mix(wb_hash3(i + vec3f(0.0, 1.0, 1.0)), wb_hash3(i + vec3f(1.0, 1.0, 1.0)), f.x), f.y), f.z);
}

// heat 0..~1.3 to a glowing colour's chromaticity (Planck's locus, roughly 800 K to 1500 K)
fn wb_blackbody(h: f32) -> vec3f {
    var c = mix(vec3f(0.35, 0.01, 0.0), vec3f(0.95, 0.12, 0.01), smoothstep(0.05, 0.45, h));
    c = mix(c, vec3f(1.0, 0.42, 0.06), smoothstep(0.4, 0.7, h));
    c = mix(c, vec3f(1.0, 0.75, 0.32), smoothstep(0.65, 0.95, h));
    return mix(c, vec3f(1.0, 0.94, 0.82), smoothstep(0.92, 1.25, h));
}

// workbench.gdshaderinc: `glow_energy` and `heat_energy`.
const GLOW_ENERGY = 9.0;
const HEAT_ENERGY = 6.0;
// crafting.gd GHOST_OK_HEX 0x9fd6b4 and GHOST_BAD_HEX 0xd88f86, linear.
const GHOST_OK = vec3f(0.3467, 0.6724, 0.4564);
const GHOST_BAD = vec3f(0.6867, 0.2747, 0.2384);
// flower_bed_soil.gdshader: dry_gain, moist_gain, lit_gain, lit_glow, soil_half, cols, rows.
const SOIL_DRY_GAIN = 3.4;
const SOIL_MOIST_GAIN = 2.2;
const SOIL_LIT_GAIN = 1.3;
const SOIL_LIT_GLOW = vec3f(0.025, 0.02, 0.012);
const SOIL_HALF = vec2f(0.73, 0.38);
const SOIL_GRID = vec2f(4.0, 2.0);

// The bed's soil wet SLOT BY SLOT (the watering can soaks one slot at a time; game.rs packs
// each slot's moisture in five bits: the first row's four slots in `a`, the second row's in `b`
// over the lit code, `b` negated). Read bilinearly between the slots' centres, so a watered slot
// is a soft dark patch, not a square.
fn slot_wet(a: f32, b: f32, local: vec3f) -> f32 {
    let rows = array<u32, 2>(u32(round(a)), u32(round(-b - 1.0)) >> 4u);
    let p = (local.xz + SOIL_HALF) / (2.0 * SOIL_HALF) * SOIL_GRID - 0.5;
    let c0 = clamp(floor(p), vec2f(0.0), SOIL_GRID - 1.0);
    let f = clamp(p - c0, vec2f(0.0), vec2f(1.0));
    let c1 = min(c0 + 1.0, SOIL_GRID - 1.0);
    var v = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    let xs = array<u32, 2>(u32(c0.x), u32(c1.x));
    let ys = array<u32, 2>(u32(c0.y), u32(c1.y));
    for (var k = 0u; k < 4u; k++) {
        let x = xs[k & 1u];
        let y = ys[k >> 1u];
        v[k] = f32((rows[y] >> (5u * x)) & 31u) / 31.0;
    }
    return mix(mix(v[0], v[1], f.x), mix(v[2], v[3], f.x), f.y);
}

// The soil's albedo (flower_bed_soil.gdshader `fragment`): `wet` its moisture or the rain's,
// `code` what is lit. Returns the albedo and, in w, how much of SOIL_LIT_GLOW it emits.
fn soil(tex: vec3f, tex_ao: f32, wet: f32, local: vec3f, code: f32) -> vec4f {
    var alb = tex * mix(0.75, 1.0, tex_ao);
    let lum = dot(alb, vec3f(0.2126, 0.7152, 0.0722));
    var dusty = mix(alb, vec3f(lum) * vec3f(1.2, 1.0, 0.74), 0.42) * SOIL_DRY_GAIN;
    dusty *= mix(0.92, 1.12, smoothstep(0.02, 0.08, lum));
    alb = mix(dusty, ls_wet_albedo(alb * SOIL_MOIST_GAIN, 0.6, 1.0), wet);
    let p = (local.xz + SOIL_HALF) / (2.0 * SOIL_HALF) * SOIL_GRID;
    var inside = 0.0;
    let c = i32(round(code));
    if (c >= 10) {
        let q = (p - vec2f(f32(c - 10), 0.0)) / vec2f(2.0, SOIL_GRID.y);
        if (q.x >= 0.0 && q.x <= 1.0) {
            let f = abs(q - 0.5) * 2.0;
            inside = (1.0 - smoothstep(0.7, 0.97, f.x)) * (1.0 - smoothstep(0.55, 0.95, f.y));
        }
    } else if (c >= 1) {
        let cell = floor(p);
        let idx = i32(cell.y) * i32(SOIL_GRID.x) + i32(cell.x);
        let f = abs(fract(p) - 0.5) * 2.0;
        if (idx == c - 1) {
            inside = (1.0 - smoothstep(0.55, 0.95, f.x)) * (1.0 - smoothstep(0.5, 0.95, f.y));
        }
    }
    return vec4f(alb * mix(1.0, SOIL_LIT_GAIN, inside), inside);
}

// ---- kind 6, SUBSURFACE (see the header; RENDERING.CLAUDE.md "SUBSURFACE"). The constants are
// the KIND's, not one material's: every material's own numbers are its row.
// How far the scattering must reach, against the normal map's detail (m), to smooth it away.
const SS_DETAIL = 0.005;
// The bent view lobe of the transmission (Barre-Brisebois / Frostbite): the normal's bend of the
// light's direction and the lobe's power; and the back-diffuse share beside it.
const SS_DISTORT = 0.3;
const SS_POWER = 4.0;
const SS_BACK = 0.35;
// The thinnest chord a light is taken to cross, as a share of the local thickness (a silhouette).
const SS_CHORD_MIN = 0.03;
// How far past the body the sun's transmission asks the shadow map (m): beyond a texel of its
// own outline.
const SS_SHADOW_PAST = 0.03;

// Per channel, a wrapped, energy-conserving diffuse: `ndl` each channel's n.l, `w` its wrap.
fn ss_wrap(ndl: vec3f, w: vec3f) -> vec3f {
    return max(ndl + w, vec3f(0.0)) / ((1.0 + w) * (1.0 + w));
}

// One light's transmission through the body, per channel: `l` toward the light, `n` the body's
// normal, `v` toward the eye, `thick` the local thickness (m), `d` the channel distances.
fn ss_through(l: vec3f, n: vec3f, v: vec3f, thick: f32, d: vec3f) -> vec3f {
    let back = -dot(n, l);
    let chord = thick * max(back, SS_CHORD_MIN);
    let lobe = pow(clamp(dot(v, -normalize(l + n * SS_DISTORT)), 0.0, 1.0), SS_POWER);
    return exp(-chord / d) * (lobe + SS_BACK * max(back, 0.0));
}

// The subsurface light: `alb` the dappled albedo, `sn` the mapped normal, `n` the body's, `local`
// the point in the model's frame, `thick_a` the vertex colour's alpha, `shadow` the sun's,
// `direct` the AO's share of the direct light, `ambient` the fill already occluded, `ss` the
// subsurface map (linear), `lit` the emitter (0 out).
// The kind's front-diffuse term of the pixel `shade` last lit (`ss_light`), for `fs_gather`: the
// same function's own number, not a second derivation of it.
var<private> ss_front_d: vec3f;

fn ss_light(alb: vec3f, sn: vec3f, n: vec3f, world: vec3f, local: vec3f, thick_a: f32, shadow: f32, direct: f32, ambient: vec3f, ss: vec3f, lit: f32, ao: f32) -> vec3f {
    let v = normalize(g.cam_pos.xyz - world);
    // the map: its hue the per-channel distance, its brightness how much passes
    let amount = max(max(ss.r, ss.g), max(ss.b, 1e-4));
    let d = max(mat.sss.x * ss / amount, vec3f(1e-4));
    let thick = max(select(mat.sss.x * 8.0, thick_a * mat.sss.y, mat.sss.y > 0.0), 1e-4);
    // (1) diffusion: each channel's normal softened by its reach, its light wrapped round the
    // curvature (a sphere of the local thickness). On the effects row's High (`g.world.z`) the
    // NORMAL's softening is the screen-space blur's (sss.rs: millimetres, what a screen blur does
    // well) and only the wrap stays (centimetres, the curvature's, past any 64 px kernel).
    // FAILED: both left out at High: the bulb's terminator crossed the candle's side as a hard
    // black band through the honeycomb's normals, which the blur then smeared.
    let screen = g.world.z > 0.5;
    let k = select(d / (d + vec3f(SS_DETAIL)), vec3f(0.0), screen);
    let nr = normalize(mix(sn, n, k.r));
    let ng = normalize(mix(sn, n, k.g));
    let nb = normalize(mix(sn, n, k.b));
    let w = min(d / (0.5 * thick), vec3f(1.0));
    let sun_l = g.sun_dir.xyz;
    var front = g.sun_light.rgb * ss_wrap(vec3f(dot(nr, sun_l), dot(ng, sun_l), dot(nb, sun_l)), w) * shadow;
    // (2) transmission: the sun's shadowed only by what stands BEYOND the body (its own
    // attenuation is the Beer-Lambert term): sampled along the light past the local thickness.
    // FAILED: at world - n T (across the body at a silhouette) and at the chord's far end, both
    // within a shadow texel (1-2 cm) of the body's own outline in the sun's map: the candle
    // shaded its own transmission and the backlit rim went dark.
    let far = sun_shadow(world + sun_l * (thick + SS_SHADOW_PAST), sun_l);
    var behind = g.sun_light.rgb * ss_through(sun_l, n, v, thick, d) * far * cloud_sun(world);
    if (g.points[0].w > 0.0) {
        for (var i = 0; i < point_count(); i++) {
            let pl = point_reach(i, world);
            if (pl.w <= 0.0) { continue; }
            let lc = g.points[i * 4 + 1].rgb * pl.w;
            front += lc * lamp_vis[i] * ss_wrap(vec3f(dot(nr, pl.xyz), dot(ng, pl.xyz), dot(nb, pl.xyz)), w);
            // the bulb's transmission shadowed only by what stands beyond the body, as the sun's
            // (a candle's own wax would otherwise darken its backlit side under its own bulb)
            var through = 1.0;
            if (g.lamp.x > 0.0) { through = lamp_visibility(i, world + pl.xyz * (thick + SS_SHADOW_PAST), vec3f(0.0)); }
            behind += lc * through * ss_through(pl.xyz, n, v, thick, d);
        }
    }
    // (3) the emitter: from its disc (the pool) down and out through the body
    let rho = max(mat.params.w, 1e-4);
    let dr = max(length(local.xz - mat.params.xz) - rho, 0.0);
    let dh = max(mat.params.y - local.y, 0.0);
    let l_in = sqrt(dr * dr + dh * dh);
    let inner = mat.emit.rgb * (lit * exp(-l_in / d) * (rho / (rho + l_in)) * mix(1.0, ao, mat.sss.w));
    // the front-diffuse term, what the screen-space blur spreads (`fs_gather`)
    ss_front_d = alb * ls_direct_k(alb) * front * direct;
    return ss_front_d + alb * ambient + alb * amount * (behind * mat.sss.z + inner);
}

fn shade(i: V, front: bool) -> vec4f {
    var n = normalize(i.normal);
    // ONE NORMAL ON BOTH FACES for the cutout plants, as the meadow's flowers (flora.wgsl: the
    // up normal of a petal lights it from either side; flipped, a back face faced the ground).
    if (!front && u32(mat.color.a + 0.5) != 4u) { n = -n; }
    // the point lights' shadows off the piece's own face, not its normal map (shadows row ultra)
    lamp_shadows(i.world, n);
    // Every derivative and every sample first, in uniform control flow.
    let uv = i.uv * select(vec2f(1.0), mat.ms.xy, mat.ms.x > 0.0);
    let dp1 = dpdx(i.world);
    let dp2 = dpdy(i.world);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let wet_fw = ls_wet_footprint(n, i.world);
    // Inside a covered room (indoor.wgsl): no rain, and the day's ambient for the GI (below).
    let room = ls_indoor_which(i.world, n);
    let inside = room.x;
    surf_indoor = inside;
    ls_room_texels(i.world, n, room);
    let texa = textureSample(albedo, samp, uv);
    let tex = texa.rgb * mat.color.rgb;
    let ed = textureSample(emission, samp, i.uv).rgb;
    // SUBSURFACE: the colour light takes through it and how much (kind 6), at the set's scale
    let ss_tex = textureSample(emission, samp, uv).rgb;
    let nm_tex = textureSample(normal_map, samp, uv).rgb;
    let rough_tex = textureSample(rough_map, samp, uv).r;
    let metal_tex = textureSample(metal_map, samp, uv).r;
    let tex_ao = textureSample(ao_map, samp, uv).r;
    let pmask = textureSample(paint_mask, samp, i.uv).r;
    let pmean = textureSampleLevel(albedo, samp, uv, PAINT_MEAN_MIP).rgb * mat.color.rgb;
    let kind = u32(mat.color.a + 0.5);
    let t = g.cam_pos.w;
    var alb = tex * i.color.rgb;
    var glow = vec3f(0.0);
    if (kind == 2u) {
        // the timetable is not a colour
        let arrive = i.color.x;
        let now = i.color.z;
        if (i.color.y <= 0.0 || arrive > min(now, i.color.w) + 1e-4) { discard; }
        let heat = clamp(1.0 - (now - arrive) / mat.params.x, 0.0, 1.0);
        // a liquid's skin: dark where it glows, not the cold metal's lustre
        alb = mix(tex, vec3f(0.08, 0.04, 0.03), smoothstep(0.05, 0.4, heat));
        // white-yellow as it runs, orange, dull red, then nothing
        var hot = mix(vec3f(0.55, 0.04, 0.0), vec3f(1.0, 0.32, 0.04), smoothstep(0.15, 0.55, heat));
        hot = mix(hot, vec3f(1.0, 0.78, 0.42), smoothstep(0.7, 1.0, heat));
        glow = hot * pow(heat, 1.6) * HEAT_ENERGY;
    } else if (kind == 4u) {
        if (texa.a < mat.params.x) { discard; }
    } else if (kind == 1u) {
        let id = ed.g;
        // each block on its own slow beat (0.4-1.1 rad/s), out of step with its neighbours
        let beat = 0.5 + 0.5 * sin(t * (0.4 + 0.7 * id) + id * 47.0);
        // the draught: hot gusts rolling up through the bed, and a finer shimmer over them
        let q = i.world * 5.0 + vec3f(0.0, -t * 0.45, t * 0.12);
        let gust = wb_vnoise(q) * 0.65 + wb_vnoise(q * 2.7 + vec3f(t * 0.3)) * 0.35;
        // the body of a block glows too, dull red; a third of them, by id, have gone nearly dark
        let body = mix(0.36, 0.14, smoothstep(0.62, 0.7, id));
        var h = max(ed.r, body) * mix(0.7, 1.15, beat) * mix(0.55, 1.4, gust);
        // ash insulates: under it only a dull glow
        h *= 1.0 - 0.75 * ed.b;
        h *= i.glow;
        // what glows is lit from within: its own surface colour gives way to the light
        alb *= 1.0 - 0.8 * smoothstep(0.25, 0.7, h);
        glow = wb_blackbody(h) * pow(max(h, 0.0), 2.4) * GLOW_ENERGY;
    }
    // The normal map, Godot's way (see the header): NORMAL_MAP rebuilt to unit length, mixed in
    // by NORMAL_MAP_DEPTH (normal_strength, faded out from 2 to 6 m), along the derived frame.
    var sn = n;
    if (mat.ms.z > 0.0) {
        let dp2perp = cross(dp2, n);
        let dp1perp = cross(n, dp1);
        let t = dp2perp * duv1.x + dp1perp * duv2.x;
        let b = dp2perp * duv1.y + dp1perp * duv2.y;
        let inv = inverseSqrt(max(max(dot(t, t), dot(b, b)), 1e-20));
        let nm = nm_tex * 2.0 - 1.0;
        let nz = sqrt(max(1.0 - dot(nm.xy, nm.xy), 0.0));
        let depth = mat.ms.z * (1.0 - smoothstep(2.0, 6.0, distance(i.world, g.cam_pos.xyz)));
        sn = normalize(mix(n, normalize(t * inv * nm.x - b * inv * nm.y + n * nz), depth));
    }
    var rough = clamp(rough_tex * mat.pbr.y + mat.pbr.z, 0.04, 1.0);
    var metal = clamp(metal_tex * mat.pbr.w, 0.0, 1.0);
    // THE PAINT (paint.wgsl, as on the building): on the mask's wood, over the old coat or the
    // bare wood, swept on by the brush while its stroke runs (BUILDMODE.CLAUDE.md "Paint")
    if (kind == 0u && pmask > 0.0 && (i.q0.x >= 0.0 || i.q0.w >= 0.0)) {
        var cover = select(0.0, 1.0, i.q0.x >= 0.0);
        var fresh = 0.0;
        var old_alb = alb;
        var old_rough = rough;
        if (i.q0.w >= 0.0) {
            let s = paint_sweep(i.local.xy, i.q2, i.q1.w, i.q3.x, i.q3.z, i.q3.y, i.q0.w);
            cover = s.x;
            fresh = s.y;
            if (i.q1.x >= 0.0) {
                old_alb = paint_albedo(i.q1.rgb, tex, pmean, vec3f(1.0), i.local);
                old_rough = PAINT_ROUGH;
            }
        }
        // (a bare new coat is a SCRAPE, the scraper's: the wood comes back behind the blade)
        var new_alb = alb;
        var new_rough = rough;
        if (i.q0.x >= 0.0) {
            new_alb = paint_albedo(i.q0.rgb, tex, pmean, vec3f(1.0), i.local) * mix(1.0, PAINT_FRESH_DARK, fresh);
            new_rough = mix(PAINT_ROUGH, PAINT_FRESH_ROUGH, fresh);
        }
        let m = pmask * cover;
        let base = mix(alb, old_alb, pmask);
        alb = mix(base, new_alb, m);
        rough = mix(mix(rough, old_rough, pmask), new_rough, m);
        metal *= 1.0 - pmask * select(cover, 1.0, i.q1.x >= 0.0);
    }
    var ao_m = tex_ao;
    if (kind == 3u) {
        // THE SOIL: its moisture is the instance's, or the rain's (gated on the rain, as terrain
        // is: ungated, the drying field read a never-rained bed as wet).
        var wet = i.glow;
        var code = i.lit_code;
        if (code < 0.0) {
            wet = slot_wet(i.glow, code, i.local);
            code = f32(u32(round(-code - 1.0)) & 15u);
        }
        if (ls_wet_on()) { wet = max(wet, ls_wet_at(n, i.world, 0.0, wet_fw)); }
        let sl = soil(tex, tex_ao, wet, i.local, code);
        alb = sl.rgb;
        glow = SOIL_LIT_GLOW * sl.w;
        ao_m = 1.0;
    } else if (ls_wet_on() && (kind == 0u || kind == 4u) && inside < 0.5) {
        // RAIN (workbench.gdshaderinc): what faces up darkens by the material's porosity (0.4
        // where it wears no set) and its roughness drops, nothing turned down.
        let wet = ls_wet_at(n, i.world, 0.0, wet_fw) * smoothstep(-0.3, 0.1, n.y);
        alb = ls_wet_albedo(alb, select(0.4, mat.ms.w, mat.ms.x > 0.0), wet);
        rough = mix(rough, rough * 0.55, wet * smoothstep(0.1, 0.6, n.y));
    }
    let shadow = sun_shadow(i.world, n);
    let ad = cloud_dapple(alb, i.world);
    let ao = ls_ao(i.clip.xy);
    // INDOORS (workbench.gdshaderinc's LS_CEILING_FILL, as building.wgsl has it): the GI sees
    // straight through a house (buildings are not in its field), so in a covered room the
    // indirect fades out by `ls_in` and the day's ambient, neutral, comes back in its place,
    // times the screen AO and the set's cavities. Without it the furniture in a room took the
    // open sky's fill and glowed against the walls in a storm (the user, 2026-11-24).
    let ls_in = inside * indoor.fill.x;
    let ad_d = ad * (1.0 - metal);
    // `lit` with the ambient's occlusion apart from the direct's (Godot's AO and the
    // AO_LIGHT_AFFECT LS_CEILING_FILL rescales so the sun's share is untouched).
    var c = vec3f(ao * 0.6);
    if (g.camera.w < 0.5) {
        let ndl = max(dot(sn, g.sun_dir.xyz), 0.0);
        let direct = mix(1.0, ao * ao_m, AO_LIGHT_AFFECT);
        // THE BOUNCE (2026-12-03): what the set's AO takes of the sky comes back as light off
        // what hides it, the prop itself: its albedo lit by the sun and the sky (Jimenez's
        // multi-bounce idea, with the sun). A rain barrel's floor sees a tenth of the sky (its AO
        // map); lit by that alone it was black, lit as open ground it was the blue sky's colour.
        let bounce = (1.0 - ao_m) * ad_d * (g.sun_light.rgb * (max(g.sun_dir.y, 0.0) * PROP_BOUNCE_SUN * ls_direct_gain()) + ambient_at(i.world, sn) * PROP_BOUNCE_SKY);
        // THE LIT LAW (common.wgsl `ls_compose`): the albedo once. The bounce keeps its own albedo:
        // it is light that came off the prop's own surface.
        c = ls_compose(ad_d, (g.sun_light.rgb * ndl * shadow + point_lights(i.world, sn) + ls_room_glow(i.world, n, room)) * direct, (ambient_at(i.world, sn) * ao_m + bounce) * ao * (1.0 - ls_in));
    }
    let amb = mix(g.ambient.rgb, vec3f(dot(g.ambient.rgb, vec3f(0.2126, 0.7152, 0.0722))), indoor.fill.y);
    if (g.camera.w < 0.5) { c += ad_d * amb * ao * ao_m * ls_in; }
    if (kind == 6u && g.camera.w < 0.5) {
        // SUBSURFACE: its own light in place of the plain diffuse (the ambient's share is the same)
        let direct = mix(1.0, ao * ao_m, AO_LIGHT_AFFECT);
        let ambient = (ambient_at(i.world, sn) * ao_m * (1.0 - ls_in) + amb * ao_m * ls_in) * ao;
        c = ss_light(ad_d, sn, n, i.world, i.local, i.color.a, shadow, direct, ambient, ss_tex, i.glow, ao * ao_m);
    }
    // Godot's light(): the GGX lobe on f0 = mix(0.16 specular^2, albedo, metal) for the sun and
    // the fires; the fill through Karis's environment BRDF, so a rough metal is not black.
    if ((mat.pbr.x > 0.0 || metal > 0.0) && g.camera.w < 0.5) {
        let v = normalize(g.cam_pos.xyz - i.world);
        let f0 = mix(vec3f(0.16 * mat.pbr.x * mat.pbr.x), alb, metal);
        let dap = cloud_dapple(vec3f(1.0), i.world).r;
        var spec = g.sun_light.rgb * (3.14159265 * shadow * dap) * ggx_lobe(sn, v, g.sun_dir.xyz, rough, f0);
        if (g.points[0].w > 0.0) {
            for (var k = 0; k < point_count(); k++) {
                let l = point_light(k, i.world);
                if (l.w <= 0.0) { continue; }
                spec += g.points[k * 4 + 1].rgb * (3.14159265 * l.w) * ggx_lobe(sn, v, l.xyz, rough, f0);
            }
        }
        let ab = env_brdf_ab(rough, max(dot(sn, v), 1e-4));
        c += spec * mix(1.0, ao, AO_LIGHT_AFFECT) + (ambient_at(i.world, sn) * (1.0 - ls_in) + amb * ls_in) * ao * ao_m * (f0 * ab.x + ab.y);
    }
    if (g.camera.w < 0.5) { c += glow; }
    if (i.ghost > 0.5) {
        // A blueprint: the piece in the ghost's tint, pulsing, so it is not mistaken for
        // built: green where it may stand, red where it may not (crafting.gd `aim_ghost`).
        let pulse = 0.75 + 0.25 * sin(g.cam_pos.w * 4.0);
        c = mix(c, select(GHOST_OK, GHOST_BAD, i.ghost > 1.5) * pulse, 0.6);
    }
    c = apply_fog_with_mist(c, i.world, indoor_mist(i.world, room));
    return vec4f(c, 1.0);
}

// ---- kind 5, WATER: still water in a vessel (the smithy's quench bucket), drawn by props.rs
// `draw_water` after the lake, over the copy of the frame the window panes read (group 3), writing
// no depth: what is under it was drawn by the opaque pass, so the surface composites it itself.
// The lake's optics where they apply (water.wgsl: its Fresnel, its IOR, its frame-read depth and
// its marched mirror), the vessel's own where they do not:
//   THE DEPTH under a pixel is the frame's (the floor, a stave below the waterline), as the lake's.
//   REFRACTION is the true bend: the refracted ray (Snell, IOR 1.333) is carried down to the
//   floor's depth and the frame read where it lands, so the bucket reads shallower than it is and
//   its far staves step at the waterline, as a real one does. A read that lands on something in
//   FRONT of the surface (the rim) keeps the straight one, as the lake's lens does.
//   THE BODY IS CLEAR, in every vessel (the quench bucket, the watering can, the rain barrel; the
//   user, 2026-12-03: "Water is not blue. Water is blue when it reflects a blue sky. Water itself
//   is colorless and reflective and refractive"). The view's path and the light's path down to
//   the floor pay QW_EXT, grey and small: what is under the water shows through it, darkened only
//   by being wet (QW_WET). Any colour the surface shows is what it mirrors and what lies under it.
//   THE MIRROR: the reflected ray of the flat surface marched through the frame over a vessel's
//   reach (QW_MARCH: the far staves, the rim, the forge beside it), the sky where it finds
//   nothing; the rippled bounce moves where on that image it reads. Fresnel (f0 0.0204): straight
//   down it is two percent, grazing nearly all of it.
//   THE RIPPLE: the set's normal map, twice, drifting slowly across each other in world xz: a
//   surface at rest that is still alive, never a flat sheet. The glint of the sun and the forge's
//   fire is the set's roughness map on the GGX lobe.
@group(3) @binding(0) var water_behind: texture_2d<f32>;
@group(3) @binding(1) var water_depth: texture_depth_2d;

const QW_F0 = 0.0204;
const QW_IOR = 1.333;
// Extinction per metre: clear water, the same in r, g and b (no tint). FAILED: 3.0, 3.5, 4.3, a
// dark brown-black quench water: a barrel's floor 0.8 m down kept under 1 % of its light, and the
// water read as the blue sky's 2-6 % mirror over black, navy (and the can's and the bucket's blue
// too). Pure water's own red absorption (0.35/m) is invisible at a vessel's depth and left out.
const QW_EXT = vec3f(0.3, 0.3, 0.3);
// THE RIPPLE is mostly analytic: three long, slow, shallow swells crossing (wavelength, slope,
// speed), smooth at any distance. The set's normal map is worn at its own strength only, for the
// fine grain: its slopes are under 0.03 in EIGHT LEVELS (bytes 124..132), so amplified (3x, the
// first cut) it laid terraced contours over the mirror and the water read as a matte film.
const QW_SWELL = array<vec4f, 3>(
    vec4f(0.83, 0.56, 0.071, 0.009),   // xy direction, z wavelength (m), w slope
    vec4f(-0.47, 0.88, 0.043, 0.006),
    vec4f(0.21, -0.98, 0.113, 0.007),
);
const QW_SWELL_SPEED = array<f32, 3>(0.021, 0.014, 0.027);   // m/s
// What is under the water is wet: wood and iron darken (ls_wet_albedo's porous darkening, by
// its rough mean over a wet board).
const QW_WET = 0.62;
// The set's tile is 0.5 m (tools/smithy/tripo_fix.py).
const QW_TILE = 2.0;
// THE RAIN ON IT (2026-12-03, the user: "when it rains, the water in the bucket and also in the
// rainwater barrel should be disturbed in the same way the lake surface is"): the lake's own
// rings (rain_rings.wgsl), its lattices scaled down QW_RING_SCALE times, since the lake's are
// sized to read from the shore (its smallest ring reaches 23 cm, a vessel's whole width) and a
// real drop's ring is 5-12 cm across in its second of life. The instance's `b` (`lit_code`) is
// how much of the sky's rain reaches it, 0..1 (game.rs: 0 under a roof, so a sheltered bucket
// lies still). The weight and the slope are the lake's (water.wgsl RING_SLOPE).
// THE BOUNCE off a prop's own hollows (`fs`): the share of the sun's light on the ground that
// reaches the surfaces hiding a point (about half of a hollow's walls face the sun), and of the sky.
const PROP_BOUNCE_SUN = 0.5;
const PROP_BOUNCE_SKY = 0.5;
// How far past where the bent ray lands the frame may lie and still be the vessel's floor (m).
const QW_BENT_SLACK = 0.12;
const QW_RING_SCALE = 3.0;
const QW_RING_SLOPE = 1.6;
// THE SPOUT'S STREAM landing in it (game_rain.rs `barrel_water`): the instance's `glow` packs where
// (the disc's own x and z, -1..1, in 64 steps) and how hard (16 steps); the water churns there in
// rings that never stop while it pours, broken by a fast chop.
const QW_JET_RING = 0.05;   // m, the churn's reach at full flow
const QW_JET_SPEED = 0.35;  // m/s, its rings running out

// The spout's churn: the slope (x, z) at a disc-local point `l` (the unit disc's own x, z) for the
// packed `code`, the disc's world radius `r_world`, at time `t`.
fn qw_jet(l: vec2f, code: f32, r_world: f32, t: f32) -> vec2f {
    let c = u32(max(code, 0.0) + 0.5);
    let amount = f32(c / 4096u) / 15.0;
    if (amount <= 0.0) { return vec2f(0.0); }
    let at = vec2f(f32((c / 64u) % 64u), f32(c % 64u)) / 31.5 - 1.0;
    let d = (l - at) * r_world;
    let r = length(d) + 1e-4;
    let reach = QW_JET_RING * (0.4 + 0.6 * amount);
    // rings running out from the plunge, a new one every 1/14 s, dying over the reach
    let ph = 6.2831853 * (r / 0.012 - t * QW_JET_SPEED / 0.012);
    let env = exp(-r / reach) * amount;
    // the chop: the plunge breaks the surface into a jumble right where it lands
    let chop = vec2f(sin(d.x * 310.0 + t * 37.0) + sin(d.y * 270.0 - t * 41.0), cos(d.y * 290.0 + t * 33.0) - cos(d.x * 330.0 - t * 29.0));
    return (d / r) * sin(ph) * env * 0.35 + chop * 0.18 * amount * exp(-r / (0.4 * reach));
}

// The mirror's march: its first step, its growth, how many (reaching about 3 m).
const QW_MARCH_T0 = 0.006;
const QW_MARCH_GROW = 1.32;
const QW_MARCH_STEPS = 24;

fn qw_fresnel(cos_i: f32) -> f32 {
    let m = clamp(1.0 - cos_i, 0.0, 1.0);
    let m2 = m * m;
    return QW_F0 + (1.0 - QW_F0) * m2 * m2 * m;
}

// A world point on screen: uv and view depth (water.wgsl `screen_uv`).
fn qw_screen(p: vec3f) -> vec3f {
    let c = g.view_proj * vec4f(p, 1.0);
    return vec3f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5, c.w);
}

// The view depth of what the frame drew at `uv` (water.wgsl `scene_distance`).
fn qw_scene(uv: vec2f) -> f32 {
    let px = clamp(vec2i(uv * g.viewport.xy), vec2i(0), vec2i(g.viewport.xy) - vec2i(1));
    return g.camera.x / max(textureLoad(water_depth, px, 0), 1e-7);
}

// The mirror (water.wgsl `traced_mirror`, over a vessel's reach): how far along `r` the frame
// is met, and 1, or 0 where it is not.
// Not jittered, as the lake's is: over a few centimetres of stave the jitter dithered the edge of
// what it met into a grain the shot never resolved.
fn qw_mirror(p: vec3f, r: vec3f) -> vec2f {
    var t = QW_MARCH_T0;
    var prev = 0.0;
    for (var i = 0; i < QW_MARCH_STEPS; i++) {
        let s = qw_screen(p + r * t);
        if (s.z <= 0.0 || s.x < 0.0 || s.x > 1.0 || s.y < 0.0 || s.y > 1.0) { break; }
        let scene = qw_scene(s.xy);
        if (s.z > scene && s.z - scene < 0.25 * t + 0.04) {
            var lo = prev;
            var hi = t;
            for (var k = 0; k < 5; k++) {
                let mid = 0.5 * (lo + hi);
                let m = qw_screen(p + r * mid);
                if (m.z > qw_scene(m.xy)) { hi = mid; } else { lo = mid; }
            }
            return vec2f(hi, 1.0);
        }
        prev = t;
        t *= QW_MARCH_GROW;
    }
    return vec2f(0.0);
}

@fragment
fn fs_water(i: V, @builtin(front_facing) front: bool) -> Out {
    // Every sample first, in uniform control flow.
    let t = g.cam_pos.w;
    let q = i.world.xz * QW_TILE;
    let n1 = textureSample(normal_map, samp, q + t * vec2f(0.013, 0.008)).xy * 2.0 - 1.0;
    let n2 = textureSample(normal_map, samp, q * 1.37 + vec2f(0.31, 0.62) - t * vec2f(0.009, 0.015)).yx * 2.0 - 1.0;
    var swell = vec2f(0.0);
    for (var k = 0; k < 3; k++) {
        let w = QW_SWELL[k];
        let ph = 6.2831853 * (dot(i.world.xz, w.xy) - QW_SWELL_SPEED[k] * t) / w.z;
        swell += w.xy * (w.w * cos(ph));
    }
    let rough_tex = textureSample(rough_map, samp, q + t * vec2f(0.013, 0.008)).r;
    let body = textureSample(albedo, samp, q).rgb * mat.color.rgb;
    let footprint = clamp(max(length(dpdx(i.world.xz)), length(dpdy(i.world.xz))), 0.0, 40.0);
    // the disc's world radius (the spout's churn): its local x's length in the world
    let r_world = length(dpdx(i.world.xz)) / max(length(dpdx(i.local.xz)), 1e-6);

    var up = normalize(i.normal);
    if (!front) { up = -up; }
    var slope = (n1 + n2) * 0.5 + swell;
    let rain_on = g.weather.z * clamp(i.lit_code, 0.0, 1.0);
    if (rain_on > 0.01) {
        slope += rain_rings(i.world.xz * QW_RING_SCALE, t, rain_on, footprint * QW_RING_SCALE) * ((0.45 + 0.55 * rain_on) * QW_RING_SLOPE);
    }
    if (i.glow > 0.5) {
        slope += qw_jet(i.local.xz, i.glow, r_world, t);
    }
    let n = normalize(up + vec3f(slope.x, 0.0, slope.y) - up * dot(vec3f(slope.x, 0.0, slope.y), up));

    let to_eye = g.cam_pos.xyz - i.world;
    let dist = length(to_eye);
    let v = to_eye / max(dist, 1e-4);
    let cos_i = clamp(dot(v, n), 0.0, 1.0);
    let fres = qw_fresnel(cos_i);
    let suv = i.clip.xy * g.viewport.zw;
    let surf_w = qw_screen(i.world).z;

    // ---- the depth under the pixel, from the frame
    let behind_d = textureLoad(water_depth, vec2i(i.clip.xy), 0);
    var depth = 0.0;
    if (behind_d > 1e-7 && surf_w > 1e-4) {
        let bed = g.cam_pos.xyz - to_eye * ((g.camera.x / behind_d) / surf_w);
        depth = max(dot(i.world - bed, up), 0.0);
    }

    // ---- what is under it, bent: the refracted ray carried down to that depth
    let down = refract(-v, n, 1.0 / QW_IOR);
    let cos_t = max(-dot(down, up), 0.05);
    let path = depth / cos_t;
    let lands = qw_screen(i.world + down * path);
    var uv = suv;
    let ruv = clamp(lands.xy, vec2f(0.002), vec2f(0.998));
    // The bent read only where the frame there lies about where the ray lands: in the vessel.
    // Past it (far beyond the landing) the read is something outside the vessel seen past its
    // wall, which a deep barrel's water near its rim showed as a grass blade lying on the water
    // (2026-12-03); before the surface it is the near rim.
    let rd = qw_scene(ruv);
    if (lands.z > 1e-4 && rd > surf_w - 0.01 && rd < lands.z + QW_BENT_SLACK) { uv = ruv; }
    let floor_col = textureSampleLevel(water_behind, clamp_lin, uv, 0.0).rgb * QW_WET;
    // The view's path and the light's own down to the floor.
    let through = exp(-QW_EXT * (path + depth));
    let sun_up = clamp(g.sun_dir.y * 2.0, 0.0, 1.0);
    let sun_col = g.sun_light.rgb * cloud_sun(i.world);
//#if RT_TRACED
    let shadow = sun_shadow_pane(i.world, up);
//#else
    let shadow = sun_shadow(i.world, up);
//#endif
    let lit_body = body * (ambient_at(i.world, up) + (sun_col * max(g.sun_dir.y, 0.0) * shadow + point_lights(i.world, up)) * ls_direct_gain());
    let under = floor_col * through + lit_body * (vec3f(1.0) - exp(-QW_EXT * path));

    // ---- what it mirrors
    let rv = reflect(-v, n);
    let sky_dir = normalize(vec3f(rv.x, max(rv.y, 0.02), rv.z));
    // the sky, grey under an overcast (common.wgsl `sky_overcast`: looking down into a vessel its
    // mirror looks up near the zenith, off the frame, where the lake's marched deck has nothing)
    var mirror_col = sky_overcast(sky_dir);
    let origin = i.world + up * 0.002;
    let found = qw_mirror(origin, reflect(-v, up));
    if (found.y > 0.0) {
        let h = qw_screen(origin + rv * found.x);
        let huv = clamp(h.xy, vec2f(0.002), vec2f(0.998));
        let edge = min(min(h.x, 1.0 - h.x), min(h.y, 1.0 - h.y));
        // What the rippled read lands on must not be nearer than the surface mirroring it.
        let ok = step(surf_w - 0.01, qw_scene(huv));
        mirror_col = mix(mirror_col, textureSampleLevel(water_behind, clamp_lin, huv, 0.0).rgb, smoothstep(0.0, 0.04, edge) * ok);
    }

    // ---- the glints: the sun and the fires on the GGX lobe, rough by the set's map
    let rough = clamp(rough_tex * mat.pbr.y, 0.04, 1.0);
    let f0 = vec3f(QW_F0);
    var spec = sun_col * (3.14159265 * shadow) * ggx_lobe(n, v, g.sun_dir.xyz, rough, f0);
    if (g.points[0].w > 0.0) {
        for (var k = 0; k < point_count(); k++) {
            let l = point_light(k, i.world);
            if (l.w <= 0.0) { continue; }
            spec += g.points[k * 4 + 1].rgb * (3.14159265 * l.w) * ggx_lobe(n, v, l.xyz, rough, f0);
        }
    }
    // A sharp lobe on a sub-pixel ripple sparkles from frame to frame: held under the lake's cap.
    spec = min(spec, vec3f(8.0));

    var c = under * (1.0 - fres) + mirror_col * fres + spec;
    if (i.ghost > 0.5) {
        let pulse = 0.75 + 0.25 * sin(g.cam_pos.w * 4.0);
        c = mix(c, select(GHOST_OK, GHOST_BAD, i.ghost > 1.5) * pulse, 0.6);
    }
    // FOG, as the panes': what is under it was fogged where it was drawn; the haze in front of
    // what the surface itself sends (its mirror and glints) is the pane's `fg.a * fres`.
    let fg = fog(i.world);
    c = mix(c, fg.rgb, fg.a * fres);
    var o: Out;
    o.color = vec4f(c, 1.0);
    o.velocity = velocity((g.prev_view_proj * vec4f(i.world, 1.0)).xyw, i.clip.xy);
    return o;
}
