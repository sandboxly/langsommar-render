// The volumetric cloud deck: sky.gdshader's HALF-RES PASS, ported line for line.
//
// Godot marches the deck in its sky shader's `use_half_res_pass` into a half-resolution
// buffer, every pixel of it, and the full-resolution pass composites `HALF_RES_COLOR` over
// the gradient (sky.wgsl). This pass is that buffer: a full-screen triangle at half the
// frame's size, premultiplied rgb and alpha. The functions below are sky.gdshader's, in its
// order, with its comments' substance kept short; the reasons for every constant are there.
//
// TWO THINGS GODOT DOES NOT DO HERE, both written down in docs/rust-engine.md (phase 28):
//  - Below the horizon Godot writes nothing. Here, where the lake can be (the depth there is
//    under the water's level, or there is no depth), the texel marches the MIRRORED ray
//    instead: the lake's reflection of the deck (water.wgsl). Godot gets the same picture
//    from its mirror camera, a second render of the whole scene with its own half-res sky.
//  - Above the horizon a texel the frame's depth hides completely (every full-resolution
//    pixel its bilinear read can reach is geometry) is not marched: nothing of it can be
//    seen. Only with the depth prepass on (flag 2), where the depth is this frame's.

//#include "sky_params.wgsl"

@group(0) @binding(0) var<uniform> sky: SkyParams;
@group(0) @binding(1) var worlnoise: texture_3d<f32>;
@group(0) @binding(2) var perlworlnoise: texture_3d<f32>;
@group(0) @binding(3) var weathermap: texture_2d<f32>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var depth_tex: texture_depth_2d;

const G_RADIUS = 6000000.0;
// Cloud floor at 1000 m, top at 4000 m (sky.gdshader: "a nordic summer sky hangs low").
const SKY_B_RADIUS = 6001000.0;
const SKY_T_RADIUS = 6004000.0;

fn cloud_hash(p0: vec3f) -> f32 {
    var p = fract(p0 * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

fn remap(v: f32, o_min: f32, o_max: f32, n_min: f32, n_max: f32) -> f32 {
    return n_min + (((v - o_min) / (o_max - o_min)) * (n_max - n_min));
}

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let k = 0.0795774715459;
    return k * (1.0 - g * g) / pow(1.0 + g * g - 2.0 * g * cos_theta, 1.5);
}

fn height_fraction_for(len: f32) -> f32 {
    return clamp((len - SKY_B_RADIUS) / (SKY_T_RADIUS - SKY_B_RADIUS), 0.0, 1.0);
}

fn mix_gradients(cloud_type: f32) -> vec4f {
    let STRATUS = vec4f(0.02, 0.05, 0.09, 0.11);
    let STRATOCUMULUS = vec4f(0.02, 0.2, 0.48, 0.625);
    let CUMULUS = vec4f(0.01, 0.0625, 0.78, 1.0);
    let stratus = 1.0 - clamp(cloud_type * 2.0, 0.0, 1.0);
    let strato = 1.0 - abs(cloud_type - 0.5) * 2.0;
    let cumulus = clamp(cloud_type - 0.5, 0.0, 1.0) * 2.0;
    return STRATUS * stratus + STRATOCUMULUS * strato + CUMULUS * cumulus;
}

fn density_height_gradient(h_frac: f32, cloud_type: f32) -> f32 {
    let g = mix_gradients(cloud_type);
    return smoothstep(g.x, g.y, h_frac) - smoothstep(g.z, g.w, h_frac);
}

fn intersect_sphere(pos: vec3f, dir: vec3f, r: f32) -> f32 {
    let a = dot(dir, dir);
    let b = 2.0 * dot(dir, pos);
    let c = dot(pos, pos) - r * r;
    // THE DISCRIMINANT MUST BE FLOORED (a grazing ray drives it negative).
    let d = sqrt(max(b * b - 4.0 * a * c, 0.0));
    return max(-b - d, -b + d) / (2.0 * a);
}

// The weather map with the storm painted in (weather.gd `blob_at`, the same curve).
fn weather_at(uv: vec2f) -> vec3f {
    var w = textureSampleLevel(weathermap, samp, uv, 0.0).xyz;
    let storm_blob = sky.storm.x;
    if (storm_blob > 0.002) {
        var d = fract(uv) - sky.drift.zw;
        d -= round(d);
        let storm_radius = sky.storm.y;
        let fall = 1.0 - dot(d, d) / (storm_radius * storm_radius);
        if (fall > 0.0) {
            let b = storm_blob * fall * fall;
            // CAPPED below 1: at ~1 the remap's threshold hits zero.
            w.z = max(w.z, min(b, 0.85));
        }
        // The TYPE drag is GLOBAL, not blob-local.
        w.x += (0.95 - w.x) * min(1.0, storm_blob * 1.8);
    }
    return w;
}

// The storm's underside: mammatus.
const MAM_BASE = 0.17;
const MAM_DEPTH = 0.16;
const MAM_SCALE = 0.0009;
const MAM_SKIN = 0.045;

fn cloud_density_at(pip: vec3f, weather: vec3f, mip: f32) -> f32 {
    // The textures carry no mips (gfx_settings.gd: "the march's mip args clamp to the base
    // level"), so every read is of level 0, as Godot's are.
    var p = pip;
    let h_frac = height_fraction_for(length(p));
    p = vec3f(p.x + sky.drift.x + sky.origin.x, p.y, p.z + sky.drift.y + sky.origin.y);
    let n = textureSampleLevel(perlworlnoise, samp, p * 0.00008, 0.0);
    let fbm = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
    let type_c = clamp(weather.r + sky.r.x, 0.0, 1.0);
    var g = density_height_gradient(h_frac, type_c);
    let storminess = smoothstep(0.78, 0.92, type_c);
    if (storminess > 0.0) {
        let mn = textureSampleLevel(worlnoise, samp, vec3f(p.x * MAM_SCALE, 0.37, p.z * MAM_SCALE), 0.0).rgb;
        let sag = sqrt(clamp(1.0 - mn.r, 0.0, 1.0));
        let base = MAM_BASE - MAM_DEPTH * sag + (mn.b - 0.5) * 0.05;
        let ms = smoothstep(base - MAM_SKIN * 0.4, MAM_BASE + MAM_SKIN, h_frac);
        let mam_g = ms * (2.0 - ms) - smoothstep(0.70, 0.95, h_frac);
        g = mix(g, clamp(mam_g, 0.0, 1.0), storminess);
    }
    var base_cloud = remap(n.r, -(1.0 - fbm), 1.0, 0.0, 1.0);
    let weather_coverage = sky.q.z * weather.b;
    base_cloud = remap(base_cloud * g, 1.0 - weather_coverage, 1.0, 0.0, 1.0);
    base_cloud *= weather_coverage;
    // EXACT early-out: from here the erosion only subtracts.
    if (base_cloud <= 0.0) {
        return 0.0;
    }
    let wd = normalize(sky.wind_pos.xy);
    let ct = sky.r.y;
    p = vec3f(p.x - ct * wd.x * 40.0, p.y - ct * 40.0, p.z - ct * wd.y * 40.0);
    let hn = textureSampleLevel(worlnoise, samp, p * 0.001, 0.0).rgb;
    var hfbm = hn.r * 0.625 + hn.g * 0.25 + hn.b * 0.125;
    hfbm = mix(hfbm, 1.0 - hfbm, clamp(h_frac * 4.0, 0.0, 1.0));
    base_cloud = remap(base_cloud, hfbm * 0.4 * h_frac * (1.0 - 0.75 * storminess), 1.0, 0.0, 1.0);
    return pow(clamp(base_cloud, 0.0, 1.0), (1.0 - h_frac) * 0.8 + 0.5);
}

fn cloud_march(pos: vec3f, raystep: vec3f, depth: i32, sun_dir_w: vec3f) -> vec4f {
    var RANDOM_VECTORS = array<vec3f, 6>(
        vec3f( 0.38051305,  0.92453449, -0.02111345),
        vec3f(-0.50625799, -0.03590792, -0.86163418),
        vec3f(-0.32509218, -0.94557439,  0.01428793),
        vec3f( 0.09026238, -0.27376545,  0.95755165),
        vec3f( 0.28128598,  0.42443639, -0.86065785),
        vec3f(-0.16852403,  0.14748697,  0.97460106));
    let cloud_density = sky.q.w;
    var T = 1.0;
    var alpha = 0.0;
    let ss = length(raystep);
    let dir = normalize(raystep);
    var p = pos;
    let lss = (SKY_T_RADIUS - SKY_B_RADIUS) / 36.0;
    let ldir = normalize(sun_dir_w);
    var L = vec3f(0.0);
    let cos_theta = dot(ldir, dir);
    let phase = max(max(hg_phase(cos_theta, 0.6), hg_phase(cos_theta, 0.4 - 1.4 * ldir.y)), hg_phase(cos_theta, -0.2));
    let atmosphere_sun = sky.sun_light.rgb * sky.r.w * ss * 0.1;
    let WEATHER_SCALE = 0.00006;
    let weather_pos = sky.wind_pos.zw;
    var storm_amp = 0.0;
    for (var i = 0; i < depth; i++) {
        let amp = max(sky.q.y, storm_amp);
        p = pos + dir * ((f32(i) + amp * cloud_hash(dir * 4000.0 + vec3f(f32(i) * 7.31))) * ss);
        let weather_sample = weather_at((p.xz + sky.origin.xy) * WEATHER_SCALE + 0.5 + weather_pos);
        storm_amp = smoothstep(0.78, 0.92, clamp(weather_sample.x + sky.r.x, 0.0, 1.0));
        let t = cloud_density_at(p, weather_sample, 0.0);
        let dt2 = exp(-cloud_density * t * ss);
        T *= dt2;
        if (t > 0.0) {
            var lp = p;
            var cd = 0.0;
            for (var j = 0; j < 6; j++) {
                lp += (ldir + RANDOM_VECTORS[j] * f32(j)) * lss;
                let lweather = weather_at((lp.xz + sky.origin.xy) * WEATHER_SCALE + 0.5 + weather_pos);
                cd += cloud_density_at(lp, lweather, f32(j));
            }
            lp = p + ldir * 18.0 * lss;
            let lh = height_fraction_for(length(lp));
            // Without weather_pos, as sky.gdshader has it.
            let lweather2 = weather_at((lp.xz + sky.origin.xy) * WEATHER_SCALE + 0.5);
            cd += pow(cloud_density_at(lp, lweather2, 5.0), (1.0 - lh) * 0.8 + 0.5);

            let beers = exp(-cloud_density * cd * lss);
            let beers2 = exp(-cloud_density * cd * lss * 0.25) * 0.7;
            let beers_total = max(beers, beers2);
            let h_frac = height_fraction_for(length(p));
            var ambient = mix(sky.ground_light.rgb, vec3f(1.0), smoothstep(0.0, 1.0, h_frac))
                * (cloud_density * ss) * mix(sky.sky_light.rgb, vec3f(1.0), 0.4) * sky.r.z;
            let bolt_level = sky.storm.z;
            if (bolt_level > 0.0) {
                let bd = (p.xz - sky.bolt.xy) / sky.storm.w;
                ambient += (cloud_density * ss) * vec3f(0.85, 0.9, 1.0) * (bolt_level * exp(-dot(bd, bd)));
            }
            alpha += (1.0 - dt2) * (1.0 - alpha);
            L += (ambient + beers_total * atmosphere_sun * phase * alpha) * T * t;
            // Opaque is opaque: below 0.4% transmittance the tail cannot move a channel.
            if (T < 0.004) {
                break;
            }
        }
    }
    return clamp(vec4f(L, alpha), vec4f(0.0), vec4f(1.0));
}

// The half-res pass's body: one direction's deck, hazed at the horizon, premultiplied.
fn deck(dir: vec3f) -> vec4f {
    let cam = vec3f(0.0, G_RADIUS, 0.0);
    let start = cam + dir * intersect_sphere(cam, dir, SKY_B_RADIUS);
    let endp = cam + dir * intersect_sphere(cam, dir, SKY_T_RADIUS);
    let shelldist = length(endp - start);
    // FLOORED and CONSTANT per tier (sky.gdshader: a count that varies prints rings).
    let steps = floor(max(8.0, 96.0 * sky.q.x));
    let volume = cloud_march(start, dir * (shelldist / steps), i32(steps), sky.sun_dir.xyz);
    // Aerial perspective at the horizon.
    let haze = smoothstep(0.55, 0.97, 1.0 - dir.y);
    let hazed = mix(volume.rgb, sky.horizon_haze.rgb * volume.a, haze);
    let rim = 1.0 - smoothstep(0.97, 1.0, 1.0 - dir.y);
    return vec4f(hazed * rim, volume.a * rim);
}

struct V {
    @builtin(position) pos: vec4f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> V {
    var o: V;
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

fn ray(ndc: vec2f) -> vec3f {
    let a = sky.inv_view_proj * vec4f(ndc, 1.0, 1.0);
    let b = sky.inv_view_proj * vec4f(ndc, 0.5, 1.0);
    return normalize(b.xyz / b.w - a.xyz / a.w);
}

@fragment
fn fs(i: V) -> @location(0) vec4f {
    let half_px = sky.size.zw;
    let ndc = vec2f(i.pos.x / half_px.x * 2.0 - 1.0, 1.0 - i.pos.y / half_px.y * 2.0);
    let dir = ray(ndc);
    let flags = u32(sky.bolt.w);
    // The full-resolution pixels this texel's bilinear reads can reach: 4x4 around its 2x2.
    let t = vec2i(i.pos.xy);
    let full = vec2i(sky.size.xy);
    var any_far = false;
    var any_lake = false;
    if (dir.y > 0.0 && (flags & 2u) == 0u) { any_far = true; }
    if ((dir.y > 0.0 && !any_far) || (dir.y <= 0.0 && (flags & 1u) != 0u)) {
        for (var y = 2 * t.y - 1; y <= 2 * t.y + 2; y++) {
            for (var x = 2 * t.x - 1; x <= 2 * t.x + 2; x++) {
                let q = clamp(vec2i(x, y), vec2i(0), full - 1);
                let d = textureLoad(depth_tex, q, 0);
                if (d <= 0.0) { any_far = true; continue; }
                if (dir.y <= 0.0) {
                    let n = vec2f((f32(q.x) + 0.5) / sky.size.x * 2.0 - 1.0, 1.0 - (f32(q.y) + 0.5) / sky.size.y * 2.0);
                    let w = sky.inv_view_proj * vec4f(n, d, 1.0);
                    if (w.y / w.w < sky.bolt.z + 0.25) { any_lake = true; }
                }
            }
        }
    }
    if (dir.y > 0.0) {
        if (!any_far) { return vec4f(0.0); }
        return deck(dir);
    }
    // Below the horizon: the lake's mirror of the deck, where there can be lake.
    if ((flags & 1u) != 0u && (any_far || any_lake)) {
        let m = vec3f(dir.x, -dir.y, dir.z);
        if (m.y > 0.0) { return deck(m); }
    }
    return vec4f(0.0);
}

// ---- THE CLOUD SHADOWS' MAP (cloud_shadow.rs): the sun's transmittance through this deck, for
// the ground under it. A texel is a cell of the plane y = 0 (the one nearest the eye's own
// cell: the map is toroidal), and its value is the sun ray from there marched up through the
// shell, the same `cloud_density_at` over the same weather the deck draws, in WORLD
// coordinates (the deck is anchored to the world while the map is on: `sky.origin`).
struct ShadowParams {
    a: vec4f,   // x: a texel (m), y: texels a side, z: steps through the shell
    b: vec4f,   // xy: the eye's cell; zw: sun.xz / sun.y
    c: vec4f,   // xyz: toward the sun
}
@group(1) @binding(0) var<uniform> sp: ShadowParams;

// The sun is not a point: a cloud's edge at height h casts a penumbra about h x 0.0093 wide
// (its angular size). Each step reads at its own point of that disc (a golden-angle spiral),
// so the edge comes out soft for the same number of reads, not a stencil.
const SUN_RADIUS = 0.00465;

@fragment
fn fs_shadow(i: V) -> @location(0) vec4f {
    let texel = sp.a.x;
    let span = texel * sp.a.y;
    let t = i.pos.xy * texel;
    let q = t + span * round((sp.b.xy - t) / span);
    let sun = normalize(sp.c.xyz);
    let steps = i32(sp.a.z);
    let h0 = SKY_B_RADIUS - G_RADIUS;
    let seg = (SKY_T_RADIUS - SKY_B_RADIUS) / f32(steps);
    // Metres of ray a step stands for (the deck's `ss`, the same Beer law).
    let ds = seg / sun.y;
    let WEATHER_SCALE = 0.00006;
    var od = 0.0;
    for (var k = 0; k < steps; k++) {
        let h = h0 + (f32(k) + 0.5) * seg;
        let a = f32(k) * 2.39996323;
        let r = sqrt((f32(k) + 0.5) / f32(steps)) * SUN_RADIUS * h / sun.y;
        let xz = q + sp.b.zw * h + vec2f(cos(a), sin(a)) * r;
        let w = weather_at(xz * WEATHER_SCALE + 0.5 + sky.wind_pos.zw);
        // The deck's frame: the eye at the origin, so the world point less the anchor.
        od += cloud_density_at(vec3f(xz.x - sky.origin.x, G_RADIUS + h, xz.y - sky.origin.y), w, 0.0);
    }
    // Stored as exp(-od / 10), not the transmittance itself: the deck's optical depth through
    // the whole shell runs 2..7 under a broken sky, and 8 bits of exp(-od) would keep none of
    // that (common.wgsl `cloud_sun` takes the depth back out).
    return vec4f(exp(-0.1 * sky.q.w * od * ds), 0.0, 0.0, 1.0);
}
