// The hybrid mode's traced reflections (phase 76; rt/reflect.rs, ls_rt reflect.rs). After the
// opaque scene and the copy the transparents read, before the water's pass: every texel of the
// target (the render size times the machine's scale) takes the pixel under it and asks
//   1. whether a WINDOW PANE stands in front of what the depth holds: the eye's own ray against
//      DYN alone with the pane mask (no pane is in the depth prepass, building.rs `draw_depth`);
//   2. else whether the LAKE is there: the eye's ray meets y = 0 before the depth (water.wgsl
//      draws its sheet there, tested against the bed's depth).
// and mirrors the eye's ray off it: the pane about its own normal, the lake about the engine's
// own wave normal (waves.wgsl `ls_wave_surface`, water.wgsl's field) at the texel's footprint
// (clamped to `lake_footprint`, 40 m) with its tilt damped by kd = clamp(lake_kd / d,
// lake_kd_floor, 1): phase 70's load-bearing list (Godot's tracer measured both: the 20x clamp
// speckled, following every facet blotched). kd guards the FAR lake only; near it the FLAT
// mirror ray decides what is mirrored and the rippled one only where it reads (`lake_mirror`,
// water.wgsl's march). The mirror ray is traced with the SEEN mask
// through every tier (the WIND tier too: the mirrored crowns sway with the raster's) and its hit
// lit by `mirror_hit`: cheap, and no random numbers (a mirror takes none).
//
// The texel (an rgba32uint, ls_rt reflect.rs): the radiance's three halves, the surface's
// distance from the eye SIGNED BY ITS KIND (+ the lake, - a pane, 0 neither), and at a pane the
// sun's visibility from the pane's own point: the glint's shadow, which phase 75 left to the
// clouds alone (common.wgsl `sun_shadow_pane`).
//
// The radiance is what the RASTER'S FRAME WOULD HOLD THERE: the hit lit, then fogged from the
// eye to the hit (`apply_fog` at the hit), as water.wgsl's screen-space mirror reads a pixel of
// the frame. The readers then do what they did with their own mirror: the lake fogs its surface,
// the glass its reflected share.
//#include "common.wgsl"
// water.wgsl's clock (a test pins the two): the wave field is the lake's, frame for frame.
const WATER_CLOCK = 0.2;
fn wave_clock() -> f32 {
    return g.cam_pos.w * WATER_CLOCK;
}
//#include "waves.wgsl"
//#include "pt_scene.wgsl"
//#include "pt_surface.wgsl"

@group(3) @binding(0) var refl_out: texture_storage_2d<rgba32uint, write>;
@group(3) @binding(1) var refl_was: texture_2d<u32>;
@group(3) @binding(2) var depth_tex: texture_depth_2d;
// The frame as it stood before the transparents (the copy the water and the glass read): the
// sky a pane's mirror ray leaves into, where it is on screen (`sky_seen`).
@group(3) @binding(3) var frame_tex: texture_2d<f32>;

// The R2 walk inside a texel below the full scale (pt_shadow.wgsl's).
const R2 = vec2f(0.7548776662, 0.5698402910);
const R2_PERIOD = 4096u;
// ls_rt reflect.rs `HISTORY_*` (the history's count, below).
const RT_REFLECT_HISTORY_STILL = 32.0;
const RT_REFLECT_HISTORY_NEAR = 3.0;
const RT_REFLECT_HISTORY_JITTER = 0.75;
const RT_REFLECT_HISTORY_MOVED = 2.0;
// ls_rt reflect.rs `MIN_DISTANCE` (a test pins it): a surface at the eye is still a kind.
const RT_REFLECT_MIN_DISTANCE = 0.01;
// The lake's plane: world.rs SEA_LEVEL, water.wgsl's sheet.
const SEA = 0.0;
// The cascades' test for a sun worth a shadow ray (renderer.rs `traces_sun`).
const SUN_UP = 0.02;
// water.wgsl's bounce: never under the plane (a ripple cannot send the mirror into the lake).
const BOUNCE_FLOOR = 0.012;
// Inside this cosine of the sun the frame's sky holds sky.wgsl's DISC (its smoothstep starts at
// 0.99965): a pane does not take it from the frame, the glint is the sun in the glass.
const SUN_DISC_COS = 0.9996;
// f16 holds 65504; nothing lit comes near it, but a texel must never be inf.
const RADIANCE_MAX = 60000.0;

fn sun_dir_up() -> bool {
    return g.sun_dir.y > SUN_UP;
}

// Whether the sun reaches `p` (facing `n`), as the traced shadow asks it: the shadow mask, the
// sun's centre (a mirror takes no random numbers), the WIND tier by WIND_LIGHT.
fn sun_seen(p: vec3f, n: vec3f, toward_eye: vec3f, d: f32) -> f32 {
    let l = g.sun_dir.xyz;
    if (!sun_dir_up() || dot(n, l) <= 0.0) {
        return 0.0;
    }
    let o = p + toward_eye * (rt.pull_base + rt.pull_per_m * d) + l * rt.pull_sun;
    return select(0.0, 1.0, rt_visible(o, l, 0.0, rt.shadow_tmax, rt.shadow_mask));
}

// What the lake's mirror shows where its ray leaves the world: water.wgsl's own escape, the sky
// and the cloud deck that deck.wgsl marched for the MIRRORED ray where the lake can be (its
// texel is where the mirror image falls on screen). The frame's sky is not read here: it holds
// the sun's disc, and the lake's glitter is already the sun in the water.
fn lake_sky(r: vec3f) -> vec3f {
    var col = sky_color(r);
    let mc = g.view_proj * vec4f(r.x, -r.y, r.z, 0.0);
    if (mc.w > 1e-4) {
        let muv = clamp(vec2f(mc.x / mc.w * 0.5 + 0.5, 0.5 - mc.y / mc.w * 0.5), vec2f(0.0), vec2f(1.0));
        let dk = cloud_deck(muv);
        col = col * (1.0 - dk.a) + dk.rgb;
    }
    // The dawn mist's whole column, as water.wgsl's own escape takes it.
    return mix(col, g.mist_color.rgb, sky_mist(r, 0.0));
}

// What a pane's mirror shows where its ray leaves the world: SKY_SEEN (PATHTRACER.CLAUDE.md, the
// Godot tracer's trap): the frame's own pixel in that direction ONLY where the depth there is
// the sky. Read wherever the direction is on screen, the foreground trunks were mirrored into
// the far lake. Elsewhere, and in the sun's disc, the engine's sky.
fn pane_sky(r: vec3f) -> vec3f {
    let c = g.view_proj * vec4f(r, 0.0);
    if (c.w > 1e-4 && dot(r, g.sun_dir.xyz) < SUN_DISC_COS) {
        let uv = vec2f(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
        if (all(uv >= vec2f(0.0)) && all(uv < vec2f(1.0))) {
            let px = vec2i(uv * g.viewport.xy);
            if (textureLoad(depth_tex, px, 0) <= 0.0) {
                return textureLoad(frame_tex, px, 0).rgb;
            }
        }
    }
    return sky_color(r);
}

// The hit of a mirror ray, lit cheaply, as the raster's frame would hold it (common.wgsl `lit`'s
// terms: the albedo twice under the sun, the clouds' dapple on the albedo, the fill and the
// fires; then the haze from the eye). The traced sun, not the cascades: one shadow ray from the
// hit. The face the mirror sees is the one lit (a plant lit from either side in the raster
// takes the face toward the ray). The far bank is baked colour, unlit (shore.wgsl).
// `spread`: the radians the texel's cone opens; `before`: the metres the ray came before the
// mirror (the cone is that much wider at the hit).
fn mirror_hit(h: RtHit, o: vec3f, d: vec3f, spread: f32, before: f32) -> vec3f {
    let s = rt_surface(h, o, d, spread * (before + h.t) / max(h.t, 1e-3));
    let m = mats[s.material];
    let albedo = rt_albedo(s, d);
    // The haze and the mist from the eye, as the raster's frame holds them; then the mist the
    // reflected leg adds over that (common.wgsl `mist_reflected`, as water.wgsl's own read).
    if (m.kind == RT_KIND_SHORE) {
        return mist_reflected(apply_air(albedo, s.world), o, s.world);
    }
    var n = s.normal;
    if (dot(n, d) > 0.0) {
        n = -n;
    }
    let sun = sun_seen(s.world, n, -d, before + h.t) * cloud_sun(s.world);
    return mist_reflected(apply_fog(lit_sun(cloud_dapple(albedo, s.world), n, vec3f(sun), s.world, 1.0), s.world), o, s.world);
}

// A pane's mirror ray: its hit lit, or the sky it leaves into. w: how far the mirror ray went
// (the image's depth behind the glass, which the history reprojects by), -1 the sky.
fn pane_mirror(o: vec3f, r: vec3f, spread: f32, before: f32) -> vec4f {
    var h: RtHit;
    if (rt_trace(o, r, 0.0, rt.shadow_tmax, rt.mirror_mask, RT_RAY_MIRROR, &h)) {
        return vec4f(mirror_hit(h, o, r, spread, before), h.t);
    }
    return vec4f(pane_sky(r), -1.0);
}

// The lake's mirror, as water.wgsl's march finds it: the FLAT mirror ray (`flat_r`, the eye's
// ray about the plane) says WHETHER the mirror sees anything and how far away; the rippled ray
// `r` only says where on that image the texel reads. Where the flat ray leaves the world the
// texel is the sky the rippled ray points at; where it meets a surface at t, the rippled ray is
// traced from RIPPLE_NEAR x t on (what it meets nearer is a facet diving into the beach in
// front, not the image) and reads the sky where it passes over the silhouette.
// FAILED (first build, measured in the low-sun sheet): tracing the rippled ray alone, with kd =
// clamp(lake_kd / d, ...) as the only guard. kd is 1 everywhere inside 10 m, so near the shore
// the full facet tilt plus the 0.012 bounce floor sent grazing rays into the sand banks, and the
// swash the raster shows as streaks of sky became hard orange and blue patches in the facets'
// pattern at every scale: water.wgsl's own documented failure, brought back.
const RIPPLE_NEAR = 0.5;
// Within this cosine the ripple does not move the ray enough to trace it again (the far lake,
// where kd is at its floor): the flat hit is the rippled one.
const RIPPLE_SAME_COS = 0.99999;
// w: the FLAT mirror ray's distance to what it meets (-1 the sky): where the mirror image stands
// behind the plane, which the history reprojects by (the ripple only moves where it is read).
fn lake_mirror(o: vec3f, flat_r: vec3f, r: vec3f, spread: f32, before: f32) -> vec4f {
    var hf: RtHit;
    if (!rt_trace(o, flat_r, 0.0, rt.shadow_tmax, rt.mirror_mask, RT_RAY_MIRROR, &hf)) {
        return vec4f(lake_sky(r), -1.0);
    }
    if (dot(flat_r, r) >= RIPPLE_SAME_COS) {
        return vec4f(mirror_hit(hf, o, flat_r, spread, before), hf.t);
    }
    var hr: RtHit;
    if (rt_trace(o, r, hf.t * RIPPLE_NEAR, rt.shadow_tmax, rt.mirror_mask, RT_RAY_MIRROR, &hr)) {
        return vec4f(mirror_hit(hr, o, r, spread, before), hf.t);
    }
    return vec4f(lake_sky(r), hf.t);
}

fn pack_texel(rgb: vec3f, signed_d: f32, sun: f32, held: f32) -> vec4u {
    let c = clamp(rgb, vec3f(0.0), vec3f(RADIANCE_MAX));
    return vec4u(pack2x16float(c.rg), pack2x16float(vec2f(c.b, signed_d)), pack2x16float(vec2f(sun, held)), 0u);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let lo = textureDimensions(refl_out);
    if (id.x >= lo.x || id.y >= lo.y) {
        return;
    }
    let full = vec2u(g.viewport.xy);
    // Below the full scale the sample walks inside the texel (pt_shadow.wgsl's R2 walk, each
    // texel from its own place in the sequence: one offset for every texel at once shifted the
    // whole mirror image by up to a texel frame by frame) and the history gathers the area; at
    // the full scale it is the pixel's centre.
    var walk = vec2f(0.5);
    if (lo.x < full.x) {
        walk = fract(vec2f(0.5) + f32((rt.frame + (rt_seed(id.xy, 0u) >> 20u)) % R2_PERIOD) * R2);
    }
    let uv = (vec2f(id.xy) + walk) / vec2f(lo);
    let px = min(vec2u(uv * vec2f(full)), full - 1u);
    // The pixel's ray through this frame's (jittered) matrix, as the raster drew it (the
    // engine's y flip: NDC y up, rows down).
    let ndc = vec2f((f32(px.x) + 0.5) * g.viewport.z * 2.0 - 1.0, 1.0 - (f32(px.y) + 0.5) * g.viewport.w * 2.0);
    let eye = g.cam_pos.xyz;
    let near4 = g.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let near = near4.xyz / near4.w;
    let dir = normalize(near - eye);
    // The texel's cone: a pixel's angle (the next pixel's ray) times the pixels a texel spans.
    let side4 = g.inv_view_proj * vec4f(ndc + vec2f(2.0 * g.viewport.z, 0.0), 1.0, 1.0);
    let spread = distance(side4.xyz / side4.w, near) / distance(near, eye) * f32(full.x) / f32(lo.x);
    let dz = textureLoad(depth_tex, vec2i(px), 0);
    var scene_d = rt.shadow_tmax;
    if (dz > 0.0) {
        let p4 = g.inv_view_proj * vec4f(ndc, dz, 1.0);
        scene_d = distance(p4.xyz / p4.w, eye);
    }

    var signed_d = 0.0;
    var col = vec3f(0.0);
    var sun = 1.0;
    var p = vec3f(0.0);
    // How far behind the surface the mirror image stands (-1: the sky, at infinity).
    var behind = -1.0;
    // ---- 1. a pane in front of what the depth holds
    if ((rt.flags & RT_FRAME_REFLECT_PANES) != 0u && (rt.tiers & (1u << RT_TIER_DYN)) != 0u) {
        var h: RtHit;
        let reach = scene_d - (rt.pull_base + rt.pull_per_m * scene_d);
        let t0 = distance(near, eye);
        if (reach > t0 && rt_query(RT_TIER_DYN, eye, dir, t0, reach, rt.pane_mask, RT_RAY_PANE, RAY_FLAG_NONE, &h)) {
            let s = rt_surface(h, eye, dir, spread);
            if ((mats[s.material].flags & RT_M_GLASS) != 0u) {
                p = s.world;
                // The pane's own plane, toward the eye (the raster's glass flips its back face).
                var n = s.geo;
                if (dot(n, dir) > 0.0) {
                    n = -n;
                }
                let m = pane_mirror(p + n * rt.pane_tmin, reflect(dir, n), spread, h.t);
                col = m.rgb;
                behind = m.w;
                sun = sun_seen(p, n, -dir, h.t);
                signed_d = -max(h.t, RT_REFLECT_MIN_DISTANCE);
            }
        }
    }
    // ---- 2. the lake, where the eye's ray meets its plane before the depth
    if (signed_d == 0.0 && (rt.flags & RT_FRAME_REFLECT_LAKE) != 0u && eye.y > SEA && dir.y < -1e-6) {
        let tw = (SEA - eye.y) / dir.y;
        if (tw < scene_d) {
            p = eye + dir * tw;
            p.y = SEA;
            // The texel's steps on the sheet, as water.wgsl's dpdx and dpdy: across the view
            // `spread` radians at tw metres, along it that over the ray's grazing sine, each
            // clamped. The wave field fades each train by its cycles along them (waves.wgsl), as
            // the raster at its own pixel.
            let along = normalize(vec2f(dir.x, dir.z) + vec2f(1e-6, 0.0));
            let sx = vec2f(-along.y, along.x) * min(tw * spread, rt.lake_footprint);
            let sy = along * min(tw * spread / max(-dir.y, 1e-3), rt.lake_footprint);
            var n = vec3f(0.0, 1.0, 0.0);
            // `--water=flat` (camera.z): the flat lake, as the raster's.
            if (g.camera.z < 0.5) {
                n = ls_wave_surface(p.xz, sx, sy).xyz;
            }
            let kd = clamp(rt.lake_kd / tw, rt.lake_kd_floor, 1.0);
            n = normalize(vec3f(n.x * kd, n.y, n.z * kd));
            var r = reflect(dir, n);
            r.y = max(abs(r.y), BOUNCE_FLOOR);
            r = normalize(r);
            let m = lake_mirror(p + vec3f(0.0, rt.pull_base, 0.0), vec3f(dir.x, -dir.y, dir.z), r, spread, tw);
            col = m.rgb;
            behind = m.w;
            signed_d = max(tw, RT_REFLECT_MIN_DISTANCE);
        }
    }

    // ---- the history: the same mirror image last frame (through last frame's unjittered
    // matrix), kept only where those texels were the same kind, and for a pane at this point's
    // distance from last frame's eye. Only below the full scale (ls_rt reflect.rs `temporal`).
    var held = 1.0;
    if (signed_d != 0.0 && (rt.flags & RT_FRAME_REFLECT_TEMPORAL) != 0u) {
        // WHERE THE HISTORY IS (2026-12-10, the user: "reflections are flickering in raytracing
        // mode and also swaying"). A mirror image does not move with the mirror: it stands as far
        // behind the surface as the mirrored thing stands in front of it, on the eye's own ray
        // (the sky at infinity). The first build reprojected the SURFACE point, so walking along
        // the shore every texel read last frame's image from where the water had been, and the
        // far bank's reflection lagged the walk and caught up: the sway. Now the image's own
        // point (or direction) is reprojected, and the texel's history, its whole area, is read
        // at the texel's centre moved by that motion (unjittered both ends: a still view reads
        // its own texel exactly), bilinearly over the four texels of the same kind (the nearest
        // one snapped the image to the quarter's grid every frame the view moved).
        var img = vec4f(dir, 0.0);
        if (behind > 0.0) {
            img = vec4f(eye + dir * (abs(signed_d) + behind), 1.0);
        }
        let c = g.prev_view_proj * img;
        if (c.w > 0.0) {
            let was_uv = vec2f(c.x, -c.y) / c.w * 0.5 + 0.5;
            let now_uv = (vec2f(px) + 0.5) * g.viewport.zw - g.taa.xy;
            let f = ((vec2f(id.xy) + 0.5) / vec2f(lo) + was_uv - now_uv) * vec2f(lo) - 0.5;
            let b = floor(f);
            let t = f - b;
            let pd = distance(p, g.prev_eye.xyz);
            var hc = vec3f(0.0);
            var hs = 0.0;
            var hn = 0.0;
            var hw = 0.0;
            for (var k = 0; k < 4; k++) {
                let e = vec2i(k & 1, k >> 1);
                let q = vec2i(b) + e;
                if (any(q < vec2i(0)) || any(q >= vec2i(lo))) { continue; }
                let h = textureLoad(refl_was, q, 0);
                let hb = unpack2x16float(h.y);
                // NOT THE DISTANCE FOR THE LAKE (measured: the first build tested it, and held
                // still the far lake boiled in texel-sized blocks, over 16 levels on 1.7 % of the
                // lake's pixels against the raster's 0.23 %): the sample walks inside its texel,
                // and at a grazing quarter-resolution texel the walk moves the point by more than
                // the 3 % band. The lake is one plane: any lake texel is the same surface.
                let same = signed_d > 0.0 || abs(abs(hb.y) - pd) <= rt.match_rel * pd + rt.match_abs;
                if (hb.y * signed_d <= 0.0 || !same) { continue; }
                let w = select(1.0 - t.x, t.x, e.x == 1) * select(1.0 - t.y, t.y, e.y == 1);
                let was = unpack2x16float(h.z);
                hc += w * vec3f(unpack2x16float(h.x), hb.x);
                hs += w * was.x;
                hn += w * was.y;
                hw += w;
            }
            if (hw > 1e-3) {
                // HOW MANY FRAMES THE HISTORY HOLDS (2026-12-09, the user: the far trees'
                // reflection moved while the trees stood still). With time frozen and a still
                // camera the traced reflection of the island changed 1.56 levels a frame against
                // the trees' 1.08 and the raster mirror's 1.09; with the walk pinned to the
                // texel's centre it fell to 0.75, so it was the walk: each frame the quarter-scale
                // texel samples another full pixel inside it, through a 4 x 4 field of leaves, and
                // `keep_new` 0.25 is an exponential mean that never settles (it keeps 14 % of a
                // sample's variance). The texel counts the frames it has held (`held`, its fourth
                // half) and takes 1/held of the new sample, up to HISTORY_STILL frames: a running
                // mean over the walk. 1/keep_new still caps it where the image moved more than the
                // TAA's jitter (HISTORY_JITTER..HISTORY_MOVED full pixels) and on the near lake
                // (HISTORY_NEAR..4x m), whose resolved waves must not smear. Measured, frozen:
                // 1.56 -> 0.96 levels; time running: 2.37 -> 1.78; no loss of sharpness panning
                // or strafing (gradient energy 15.39 / 15.37). The panes count the same way since
                // 2026-12-10 (they kept `keep_new`'s exponential mean, and flickered by it).
                var still = RT_REFLECT_HISTORY_STILL;
                if (signed_d > 0.0) {
                    still = mix(1.0 / rt.keep_new, still, smoothstep(RT_REFLECT_HISTORY_NEAR, 4.0 * RT_REFLECT_HISTORY_NEAR, signed_d));
                }
                // The image's motion in full pixels (the first build measured it from the walk's
                // sample, which put up to a pixel of "motion" into a still view).
                let moved = length((was_uv - now_uv) * vec2f(full));
                let cap = mix(still, 1.0 / rt.keep_new, smoothstep(RT_REFLECT_HISTORY_JITTER, RT_REFLECT_HISTORY_MOVED, moved));
                let n = hw;
                held = min(hn / n * min(n, 1.0) + 1.0, cap);
                col = mix(hc / n, col, 1.0 / held);
                sun = mix(hs / n, sun, 1.0 / held);
            }
        }
    }
    textureStore(refl_out, id.xy, pack_texel(col, signed_d, sun, held));
}
