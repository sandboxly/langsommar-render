// The traced hit's albedo (phase 73): what the raster's own shader of that drawer would put in
// its ALBEDO at that point, from the same record numbers (ls_rt material.rs encodes them from the
// drawers' own uniforms) and, where the raster has a function for it, THE SAME FUNCTION: the
// ground's `ground()` (ground.wgsl), the grade (grade.wgsl), the end grain, the bark's tile set
// and moss (flora_surface.wgsl). What a ray cannot have is replaced, and said where: the
// fragment's derivatives by the ray's footprint (pt_scene.wgsl `RtSurface.fp`), the relief's
// normal maps by nothing (no light reads them before the path tracer), the indoor map by
// "outdoors".
//
// NOT in the albedo, as in the raster where they are light, not colour: the wetness, the cloud
// dapple, the water column, the AO. The look is calibrated on its own (the user, 2026-11-19);
// this is the engine's surface, not Godot's tracer's `surface_albedo`.
//
// Needs pt_scene.wgsl (the records, `rt_sample_fp`) and the frame block's world maps.
//#include "grade.wgsl"
//#include "ground.wgsl"
//#include "flora_surface.wgsl"
//#include "paint.wgsl"

// ---- the ground: ground.wgsl's hooks over the terrain record's slots (its slot roles are
// GROUND_*'s order: ls_rt `MaterialKind::Terrain`, pinned by langsommar's rt tests). The record
// is the hit's, set before `ground()` is asked.
var<private> rt_ground_mat: RtMaterial;

fn ground_set(which: u32, uv: vec2f, gx: vec2f, gy: vec2f) -> vec4f {
    let slot = rt_slot(rt_ground_mat, which);
    if (slot == RT_NO_SLOT) { return vec4f(0.5); }
    return textureSampleGrad(rt_tex[slot], rt_samp, uv, gx, gy);
}

// The relief's normals: never read (the albedo asks `ground()` with no relief), but the hook
// must exist.
fn ground_floor_normal(which: u32, uv: vec2f, gx: vec2f, gy: vec2f) -> vec4f {
    return vec4f(0.5, 0.5, 1.0, 1.0);
}

// Where the trees stand (canopy.rs), crowns and stand combined as terrain.wgsl's `fs` and
// flora.wgsl's `canopy_shade` combine them: R conifer, G deciduous. The tracer's one sampler
// repeats, so the uv is clamped (the raster's canopy sampler clamps).
fn rt_canopy(world: vec3f) -> vec2f {
    if (rt.canopy_slot == RT_NO_SLOT || rt.stand_slot == RT_NO_SLOT) { return vec2f(0.0); }
    let cuv = clamp(canopy_uv(world.xz), vec2f(0.0), vec2f(1.0));
    let crowns = textureSampleLevel(rt_tex[rt.canopy_slot], rt_samp, cuv, 0.0).rg;
    let stands = textureSampleLevel(rt_tex[rt.stand_slot], rt_samp, cuv, 0.0).rg;
    return vec2f(1.0) - (vec2f(1.0) - crowns) * (vec2f(1.0) - stands);
}

// terrain.wgsl `fs`: the mud grain at its two scales, the canopy, then `ground()` with the
// footprint as both gradients and no relief.
fn rt_ground_albedo(m: RtMaterial, s: RtSurface) -> vec3f {
    rt_ground_mat = m;
    let uv = s.world.xz;
    let fp = s.fp;
    let mud = mix(ground_set(GROUND_MUD, uv * 0.15, vec2f(fp * 0.15, 0.0), vec2f(0.0, fp * 0.15)).r, ground_set(GROUND_MUD, uv * 0.0275, vec2f(fp * 0.0275, 0.0), vec2f(0.0, fp * 0.0275)).r, 0.45);
    return ground(s.world, s.colour.rgb, s.weights, mud, rt_canopy(s.world), vec2f(fp, 0.0), vec2f(0.0, fp), 0.0, sides_top()).albedo;
}

// flora.wgsl `canopy_shade`: the light under a crown, one factor on the cover's whole pixel,
// which the raster multiplies in after its light. Here it is part of the albedo (a mirror or a
// bounce sees the same darker blade). `fill`: the material's (p[0].rgb).
fn rt_canopy_shade(world: vec3f, fill: vec3f) -> vec3f {
    let can = rt_canopy(world);
    return mix(vec3f(1.0), fill, smoothstep(0.15, 0.55, clamp(can.r + can.g, 0.0, 1.0)));
}

// ---- the plants: flora.wgsl `shade`, kind by kind. p = [tint_gain, tile, grade, [kind.w]].
fn rt_flora_albedo(m: RtMaterial, s: RtSurface, d: vec3f) -> vec3f {
    let slot0 = rt_slot(m, 0u);
    var tinted = vec3f(1.0);
    if ((m.flags & RT_M_VERTEX_COLOUR) != 0u) { tinted *= s.colour.rgb; }
    if ((m.flags & RT_M_INSTANCE_TINT) != 0u) { tinted *= s.tint.rgb; }
    if (m.kind == RT_KIND_END_GRAIN) {
        // A cut's cap: the grain drawn at the cut's outline radius, its rings faded by how many
        // of them the footprint spans (the raster's fwidth). No grade, no gain.
        let rings = end_grain_rings(s.uv);
        let aa = 1.0 - smoothstep(0.3, 0.7, s.fp / RING_WIDTH);
        return end_grain_colour(s.uv, s.colour.a * CUT_RAD_SCALE, rings, aa, m.p[1].rgb, m.p[0].rgb, m.p[1].w, m.p[2].rgb);
    }
    if (m.kind == RT_KIND_COVER || m.kind == RT_KIND_FLOWER) {
        // The baked cover: the vertex colour times the plant's tint is the albedo; the flowers
        // that times their atlas. Graded, then shaded under a crown.
        var base = tinted;
        if (m.kind == RT_KIND_FLOWER && slot0 != RT_NO_SLOT) { base *= rt_sample_fp(slot0, s.uv, s.uv_fp).rgb; }
        var c = grade(base, m.p[2].x, m.p[2].y);
        if ((m.flags & RT_M_CANOPY_SHADE) != 0u) { c *= rt_canopy_shade(s.world, m.p[0].rgb); }
        return c;
    }
    var t = vec4f(1.0);
    if (slot0 != RT_NO_SLOT && s.has_uv) { t = rt_sample_fp(slot0, s.uv, s.uv_fp); }
    var col = t.rgb;
    if (m.kind == RT_KIND_BARK) {
        // The tile set by height on the trunk, and a prop's moss where its ORM's alpha says.
        let tile = rt_slot(m, 3u);
        if (tile != RT_NO_SLOT) {
            let tuv = s.uv * m.p[1].xy;
            col = mix(rt_sample_fp(tile, tuv, s.uv_fp * max(m.p[1].x, m.p[1].y)).rgb, col, bark_unique_share(s.uv.y, m.p[1]));
        }
        let moss = rt_slot(m, 6u);
        let orm = rt_slot(m, 2u);
        if (moss != RT_NO_SLOT && orm != RT_NO_SLOT) {
            let facing = clamp(dot(s.normal, -d), 0.0, 1.0);
            let mc = rt_sample_fp(moss, s.uv * m.p[2].zw, s.uv_fp * max(m.p[2].z, m.p[2].w)).rgb;
            col = bark_moss(col, mc, facing, rt_sample_fp(orm, s.uv, s.uv_fp).a, m.p[3].x);
        }
    }
    if ((m.flags & RT_M_FOLIAGE) != 0u) { col *= m.p[0].rgb; }
    if (m.kind == RT_KIND_PHOTO) {
        // An authored boulder, stone or berry: the photo times the plant's tint.
        col = t.rgb * tinted;
    } else {
        // `ALBEDO = col * albedo_gain * COLOR.rgb`: a prop's own tint (the dead wood's).
        col *= tinted;
    }
    // The pack's gain; no grade: a toned photo is baked (ls_tone), as the raster's.
    return col * m.p[0].w;
}

// ---- the building: building.wgsl `fs`'s texture at its uv scale times the vertex colour (the
// PBR sets, 2026-12-02: the contrast round the mean, the desaturation and the set's tint are
// retired, their fields at identity). p = [a, b, c, [d.xyz, e.x]].
// NOT here: the sun's bleach and the foot's darkening, which need the indoor map (outdoors is
// assumed: neither is applied).
// THE SPECULAR (slot 3 every set's roughness; RT_M_METAL with slot 4, the doors' aged brass):
// the tracer's surfaces are diffuse, so a set is the albedo that returns what the raster's
// returns of an even surround: its diffuse share, albedo x (1 - metallic), plus Karis's
// environment BRDF on f0 = mix(0.04, albedo, metallic) at the map's roughness, seen along the
// ray (building.wgsl's fill term). The sun's GGX glint has no diffuse equivalent and is not here.
// flower_bed_soil.gdshader `dry_gain` (props.wgsl SOIL_DRY_GAIN).
const PROP_SOIL_DRY_GAIN = 3.4;
fn rt_board_albedo(m: RtMaterial, s: RtSurface, d: vec3f) -> vec3f {
    // building.wgsl `fs`: the set's albedo as baked (the PBR sets tone nothing at run time,
    // 2026-12-02) times the board's tint, and the environment's share of its specular on the
    // roughness map: f0 0.04, or the albedo where the metallic map says metal.
    let slot0 = rt_slot(m, 0u);
    var tex = vec3f(1.0);
    let uv = s.uv * m.p[0].xy;
    let fp = s.uv_fp * max(m.p[0].x, m.p[0].y);
    if (slot0 != RT_NO_SLOT) {
        tex = rt_sample_fp(slot0, uv, fp).rgb;
    }
    var alb = tex * s.colour.rgb;
    var rough_paint = -1.0;
    // the paint (paint.wgsl, as building.wgsl `fs` lays it dry): the coat over the grain
    if (s.paint.x >= 0.0 && slot0 != RT_NO_SLOT) {
        let mean = rt_sample_level(slot0, uv, PAINT_MEAN_MIP).rgb;
        alb = paint_albedo(s.paint.rgb, tex, mean, s.colour.rgb, s.world);
        rough_paint = PAINT_ROUGH;
    }
    let rs = rt_slot(m, 3u);
    let ms = rt_slot(m, 4u);
    if (rs != RT_NO_SLOT && s.has_uv) {
        var rough = rt_sample_fp(rs, uv, fp).r;
        var metal = 0.0;
        if ((m.flags & RT_M_METAL) != 0u && ms != RT_NO_SLOT) { metal = rt_sample_fp(ms, uv, fp).r; }
        if (rough_paint >= 0.0) {
            rough = rough_paint;
            metal = 0.0;
        }
        let f0 = mix(vec3f(0.04), alb, metal);
        let ab = env_brdf_ab(rough, clamp(abs(dot(s.normal, d)), 1e-4, 1.0));
        return alb * (1.0 - metal) + f0 * ab.x + ab.y;
    }
    return alb;
}

// The albedo of any hit, by its record's kind.
fn rt_albedo(s: RtSurface, d: vec3f) -> vec3f {
    let m = mats[s.material];
    if (m.kind == RT_KIND_TERRAIN) { return rt_ground_albedo(m, s); }
    // The far bank's colour is baked (shore.wgsl: unlit, its vertex colour is the picture).
    if (m.kind == RT_KIND_SHORE) { return s.colour.rgb; }
    // building.wgsl `fs_glass`: the pane's tint (what it does to the frame behind it).
    if (m.kind == RT_KIND_GLASS) { return m.p[1].rgb; }
    if (m.kind == RT_KIND_BOARD) { return rt_board_albedo(m, s, d); }
    if (m.kind == RT_KIND_PROP || m.kind == RT_KIND_EMBERS) {
        // props.wgsl: the albedo (at a Material Studio set's uv scale, p[2].xy) times the colour
        // factor times the vertex colour.
        let slot0 = rt_slot(m, 0u);
        let sc = select(vec2f(1.0), m.p[2].xy, m.p[2].x > 0.0);
        let uv = s.uv * sc;
        let fp = s.uv_fp * max(sc.x, sc.y);
        var c = m.p[0].rgb;
        if (slot0 != RT_NO_SLOT && s.has_uv) { c *= rt_sample_fp(slot0, uv, fp).rgb; }
        if ((m.flags & RT_M_VERTEX_COLOUR) != 0u) { c *= s.colour.rgb; }
        // The flower bed's soil (props.wgsl kind 3, flower_bed_soil.gdshader): its map's ao in
        // the albedo, and the DRY soil's dusty crust (the bed's moisture is per instance, which
        // the record has not: a traced bed reads dry).
        if (u32(m.p[0].w + 0.5) == 3u) {
            let as_ = rt_slot(m, 2u);
            if (as_ != RT_NO_SLOT && s.has_uv) { c *= mix(0.75, 1.0, rt_sample_fp(as_, uv, fp).r); }
            let lum = dot(c, LUMA);
            c = mix(c, vec3f(lum) * vec3f(1.2, 1.0, 0.74), 0.42) * PROP_SOIL_DRY_GAIN * mix(0.92, 1.12, smoothstep(0.02, 0.08, lum));
        }
        // A metal set (workbench.gdshaderinc's metal_tex x metal_amount): the boards' answer,
        // its diffuse share plus Karis's environment BRDF along the ray.
        let rs = rt_slot(m, 3u);
        let ms = rt_slot(m, 4u);
        if ((m.flags & RT_M_METAL) != 0u && ms != RT_NO_SLOT && s.has_uv) {
            let metal = clamp(rt_sample_fp(ms, uv, fp).r * m.p[3].w, 0.0, 1.0);
            var rough = 1.0;
            if (rs != RT_NO_SLOT) { rough = rt_sample_fp(rs, uv, fp).r; }
            rough = clamp(rough * m.p[3].y + m.p[3].z, 0.04, 1.0);
            let f0 = mix(vec3f(0.16 * m.p[3].x * m.p[3].x), c, metal);
            let ab = env_brdf_ab(rough, clamp(abs(dot(s.normal, d)), 1e-4, 1.0));
            return c * (1.0 - metal) + f0 * ab.x + ab.y;
        }
        return c;
    }
    return rt_flora_albedo(m, s, d);
}
