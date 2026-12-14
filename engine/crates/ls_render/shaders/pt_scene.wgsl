// The tracer's scene (phase 72): what every tracing kernel reads. rt/mod.rs `kernel` puts
// before it the enables, ls_rt's prelude (every constant and record struct, written from the
// Rust tables) and the bindings (rt/scene.rs `wgsl_bindings`: the tiers' TLASes `tlas_<tier>`,
// their rows `rows_<tier>`, `geoms`, `mats`, a pool pair `v_<layout>`/`i_<layout>`, the frame
// block `rt`, the bindless table `rt_tex` and `rt_samp`). Nothing here is a number of its own.
//
// THE CHAIN A HIT FOLLOWS (ls_rt/instance.rs): the TLAS instance's custom index is a row of
// its tier's rows; the row names the vertex layout and its BLAS's first geometry row;
// `geom_base + geometry_index` names the material and where the triangle's indices start in
// the layout's pool; the primitive index and the barycentrics fetch and blend the vertices.

// ---- the rows and the pools, by tier and by layout

fn rt_row(tier: u32, i: u32) -> RtRow {
    if (tier == RT_TIER_STATIC) { return rows_static[i]; }
    if (tier == RT_TIER_MID) { return rows_mid[i]; }
    if (tier == RT_TIER_DYN) { return rows_dyn[i]; }
    return rows_wind[i];
}

fn rt_index(lay: u32, i: u32) -> u32 {
    if (lay == RT_LAYOUT_TERRAIN) { return i_terrain[i]; }
    if (lay == RT_LAYOUT_FLORA) { return i_flora[i]; }
    if (lay == RT_LAYOUT_PROP) { return i_prop[i]; }
    if (lay == RT_LAYOUT_BUILDING) { return i_building[i]; }
    return i_shore[i];
}

fn rt_word(lay: u32, w: u32) -> u32 {
    if (lay == RT_LAYOUT_TERRAIN) { return v_terrain[w]; }
    if (lay == RT_LAYOUT_FLORA) { return v_flora[w]; }
    if (lay == RT_LAYOUT_PROP) { return v_prop[w]; }
    if (lay == RT_LAYOUT_BUILDING) { return v_building[w]; }
    return v_shore[w];
}

fn rt_position(lay: u32, v: u32) -> vec3f {
    let w = v * rt_stride(lay);
    return vec3f(bitcast<f32>(rt_word(lay, w)), bitcast<f32>(rt_word(lay, w + 1u)), bitcast<f32>(rt_word(lay, w + 2u)));
}

// One attribute of vertex `v`, decoded by the format the layout table names (ls_rt vertex.rs):
// a colour stored as its square root comes back squared (linear), a three-float colour with
// alpha 1. An attribute the layout has not comes back zero (`rt_has` says which).
fn rt_fetch(lay: u32, v: u32, attr: u32) -> vec4f {
    let a = rt_attr(lay, attr);
    let w = v * rt_stride(lay) + a.x;
    if (a.y == RT_FMT_FLOAT32X2) {
        return vec4f(bitcast<f32>(rt_word(lay, w)), bitcast<f32>(rt_word(lay, w + 1u)), 0.0, 0.0);
    }
    if (a.y == RT_FMT_FLOAT32X3) {
        return vec4f(bitcast<f32>(rt_word(lay, w)), bitcast<f32>(rt_word(lay, w + 1u)), bitcast<f32>(rt_word(lay, w + 2u)), 1.0);
    }
    if (a.y == RT_FMT_FLOAT32X4) {
        return vec4f(bitcast<f32>(rt_word(lay, w)), bitcast<f32>(rt_word(lay, w + 1u)), bitcast<f32>(rt_word(lay, w + 2u)), bitcast<f32>(rt_word(lay, w + 3u)));
    }
    if (a.y == RT_FMT_SNORM16X4) {
        return vec4f(unpack2x16snorm(rt_word(lay, w)), unpack2x16snorm(rt_word(lay, w + 1u)));
    }
    if (a.y == RT_FMT_UNORM8X4) {
        let c = unpack4x8unorm(rt_word(lay, w));
        return select(c, vec4f(c.rgb * c.rgb, c.a), a.z == 1u);
    }
    return vec4f(0.0);
}

fn rt_has(lay: u32, attr: u32) -> bool {
    return rt_attr(lay, attr).y != RT_FMT_NONE;
}

// ---- tracing

// What a ray met: enough to fetch its surface.
struct RtHit {
    t: f32,
    tier: u32,
    row: u32,
    geom: u32,
    prim: u32,
    bary: vec2f,
    front: bool,
    w2o: mat4x3f,
}

// A triangle's three vertices in its layout's pool.
fn rt_triangle(lay: u32, g: RtGeom, prim: u32) -> vec3u {
    let at = g.first_index + 3u * prim;
    return vec3u(rt_index(lay, at), rt_index(lay, at + 1u), rt_index(lay, at + 2u)) + vec3u(g.base_vertex);
}

// The any-hit filter: asked only by what was built non-opaque (ls_rt Row::geometry_opaque: a
// STATIC row that can be hidden, moved or held by the wind, an alpha-cut or glass material).
// In order (phase 73):
//   1. the DEAD and TAKEN copies are passed by every ray (ls_rt instance.rs);
//   2. window glass stops only a ray whose row says so (ls_rt masks.rs RAYS: the eye's);
//   3. an alpha-cut card (the record's ALPHA flag: flora's leaves, cutouts and flowers, the
//      raster's kinds 1, 2 and 7, the only ones any raster pass cuts) is cut against the
//      record's `cut` in its atlas's alpha at the ray's FIXED level (RAYS `alpha_lod`): the eye's
//      LOD 0 is flora.wgsl's test where its mip is 0 (its `* (1 + mip / 4)` loosening, the
//      flowers' plain cut, need a derivative a ray has not: far crowns trace a little thinner
//      than they draw), the shadow's LOD 1 is shadow.wgsl's exactly. Nothing else in the
//      raster discards (the pour is not traced: ls_rt material.rs).
// No per-plant fade: the LOD dissolve is the raster's alone (a placement's fade is 1).
fn rt_accept(tier: u32, c: RayIntersection, ray: u32) -> bool {
    let r = rt_row(tier, c.instance_custom_data);
    if ((r.bits & (RT_ROW_DEAD | RT_ROW_TAKEN)) != 0u) {
        return false;
    }
    let g = geoms[r.geom_base + c.geometry_index];
    let m = mats[g.material];
    if ((m.flags & RT_M_GLASS) != 0u) {
        return rt_ray_stops_on_glass(ray);
    }
    let slot = rt_slot(m, 0u);
    if ((m.flags & RT_M_ALPHA) == 0u || slot == RT_NO_SLOT) {
        return true;
    }
    let lay = rt_row_layout(r);
    let v = rt_triangle(lay, g, c.primitive_index);
    let w = vec3f(1.0 - c.barycentrics.x - c.barycentrics.y, c.barycentrics);
    let uv = (rt_fetch(lay, v.x, RT_ATTR_UV) * w.x + rt_fetch(lay, v.y, RT_ATTR_UV) * w.y + rt_fetch(lay, v.z, RT_ATTR_UV) * w.z).xy;
    return rt_sample_level(slot, uv, rt_ray_alpha_lod(ray)).a >= m.cut;
}

// One tier's nearest accepted hit within [tmin, tmax]. The TLAS is picked by a branch around
// the initialisation only (a ray query cannot be handed a structure as an argument).
//
// NEVER NAME A LOCAL `desc` (or `params`, `ray`, `cull_mode`) in a function that initialises a
// ray query: naga 30's Metal writer opens a block with `RayDesc desc = <the argument>;`, and
// with the argument a local called `desc` that line is `RayDesc desc = desc;`, which in C++
// reads the new, uninitialised variable. Every ray then missed, silently, with gpu_errors=0
// (phase 72: a day of bisecting; the same body under another name worked only because naga
// had renamed its `desc` to `desc_1`).
fn rt_query(tier: u32, o: vec3f, d: vec3f, tmin: f32, tmax: f32, mask: u32, ray: u32, flags: u32, hit: ptr<function, RtHit>) -> bool {
    var rq: ray_query;
    let rd = RayDesc(flags, mask, tmin, tmax, o, d);
    if (tier == RT_TIER_STATIC) {
        rayQueryInitialize(&rq, tlas_static, rd);
    } else if (tier == RT_TIER_MID) {
        rayQueryInitialize(&rq, tlas_mid, rd);
    } else if (tier == RT_TIER_DYN) {
        rayQueryInitialize(&rq, tlas_dyn, rd);
    } else {
        rayQueryInitialize(&rq, tlas_wind, rd);
    }
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE && rt_accept(tier, c, ray)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let q = rayQueryGetCommittedIntersection(&rq);
    if (q.kind == RAY_QUERY_INTERSECTION_NONE) {
        return false;
    }
    (*hit).t = q.t;
    (*hit).tier = tier;
    (*hit).row = q.instance_custom_data;
    (*hit).geom = q.geometry_index;
    (*hit).prim = q.primitive_index;
    (*hit).bary = q.barycentrics;
    (*hit).front = q.front_face;
    (*hit).w2o = q.world_to_object;
    return true;
}

// The nearest hit over every bound tier, in ls_rt's TRACE_ORDER (the wind's near plants first),
// each query's reach shrunk to the nearest hit so far (the plan: no DEAD re-trace loop; a passed copy is passed in the filter).
// `ray`: its row in ls_rt masks.rs RAYS (`RT_RAY_*`).
fn rt_trace(o: vec3f, d: vec3f, tmin: f32, tmax: f32, mask: u32, ray: u32, hit: ptr<function, RtHit>) -> bool {
    var found = false;
    var reach = tmax;
    for (var k = 0u; k < 4u; k++) {
        let tier = rt_trace_tier(k);
        if ((rt.tiers & (1u << tier)) == 0u) {
            continue;
        }
        if (rt_query(tier, o, d, tmin, reach, mask, ray, RAY_FLAG_NONE, hit)) {
            found = true;
            reach = (*hit).t;
        }
    }
    return found;
}

// Whether nothing stands between o and o + d * tmax (a shadow ray: the first accepted hit ends
// it). Phase 75's sun shadow. A light ray meets the wind's plants only with WIND_LIGHT (ls_rt
// frame.rs): without it the WIND tier is skipped and its TAKEN rest copies are passed, so a held
// plant casts nothing, as Godot's `wind_light` off did.
fn rt_visible(o: vec3f, d: vec3f, tmin: f32, tmax: f32, mask: u32) -> bool {
    return rt_blocker(o, d, tmin, tmax, mask, RT_RAY_SHADOW) < 0.0;
}

// rt_visible's query, saying WHERE: the distance along d to the first accepted hit the walk met
// (any blocker, not the nearest: the query ends on the first), or -1 where nothing stands in the
// way. The hard shadow experiment (pt_shadow.wgsl, `--rthard=`) keeps it for a penumbra filter.
// `ray`: its row in ls_rt masks.rs RAYS (the sun's, or the split shadow's solids alone).
fn rt_blocker(o: vec3f, d: vec3f, tmin: f32, tmax: f32, mask: u32, ray: u32) -> f32 {
    var h: RtHit;
    let wind_light = (rt.flags & RT_FRAME_WIND_LIGHT) != 0u;
    for (var k = 0u; k < 4u; k++) {
        let tier = rt_trace_tier(k);
        if (tier == RT_TIER_WIND && !wind_light) {
            continue;
        }
        // (rt_ray_tiers: only the tiers that can hold what this ray asks for; the split's solid
        // ray skips WIND, whose plants are all foliage)
        if ((rt.tiers & rt_ray_tiers(ray) & (1u << tier)) != 0u && rt_query(tier, o, d, tmin, tmax, mask, ray, RAY_FLAG_TERMINATE_ON_FIRST_HIT, &h)) {
            return h.t;
        }
    }
    return -1.0;
}

// A direction inside the sun's cone: a uniform point of the disc of radius `cone` on the plane
// tangent to `l` at its tip (pt_trace.glsl `cone_sample`). `u`: two uniform numbers.
fn rt_sun_ray(l: vec3f, cone: f32, u: vec2f) -> vec3f {
    let up = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(l.y) > 0.9);
    let t = normalize(cross(up, l));
    let b = cross(l, t);
    let r = cone * sqrt(u.x);
    let a = 6.28318531 * u.y;
    return normalize(l + t * (r * cos(a)) + b * (r * sin(a)));
}

// Whether the sun reaches `o` through the point `u` of its disc. THE CONE ENDS AT
// `rt.sun_reach` (phase 76's follow-up): the ray leaves toward a point of the disc and, past the
// reach, runs on parallel to the sun's centre from where it got to, so its offset from the
// centre's ray stops growing and a caster farther off blurs no wider than 2 cone x reach.
// FAILED, the plain cone (phases 75-76): at 20:24 on the Greyhawk shore the birches 60-200 m
// up-sun cast their long shadows across the sand in the raster (its cascades filter a texel or
// two whatever the caster's distance); traced, each shadow was spread over the metres the cone
// opens at that distance and the canopy's gaps averaged it flat (the sand's mean luminance the
// raster's to the fourth digit, the streaks gone). Two queries where the first finds nothing.
fn rt_sun_visible(o: vec3f, l: vec3f, cone: f32, u: vec2f, mask: u32) -> bool {
    let d = rt_sun_ray(l, cone, u);
    if (rt.sun_reach <= 0.0 || cone <= 0.0) {
        return rt_visible(o, d, 0.0, rt.shadow_tmax, mask);
    }
    if (!rt_visible(o, d, 0.0, rt.sun_reach, mask)) {
        return false;
    }
    return rt_visible(o + d * rt.sun_reach, l, 0.0, rt.shadow_tmax, mask);
}

// ---- the surface at a hit

struct RtSurface {
    // ls_rt MatRecord index, the vertex layout
    material: u32,
    lay: u32,
    // where the ray met it
    world: vec3f,
    // the interpolated normal in the world (the triangle's where the layout carries none), and
    // the triangle's own. Turned to face the ray on a back face where the material's raster
    // turns it (FLIP_BACK: props.wgsl and building.wgsl `if (!front) n = -n`); NOT on the
    // plants: flora.wgsl lights a leaf, a blade or a cap by its vertex normal from either side
    // (the leaf's light wraps and transmits; the cover's "one normal on both faces", phase 46).
    normal: vec3f,
    geo: vec3f,
    // the ray met the RASTER's front: the ray query's `front_face` (counter-clockwise as the ray
    // sees it: phase 70 (a), the raster's `front_facing` on both backends, with wgpu's default
    // winding), turned where the record says the raster's front is clockwise (ls_rt
    // `MatFlags::CLOCKWISE`: the ground and the kit, wound for Godot). Phase 95a: before it, a
    // wall or the ground seen from outside read as a back face (harmless to the path tracer,
    // whose every reader faces the normal toward the ray; not to the probe field's test).
    front: bool,
    uv: vec2f,
    has_uv: bool,
    // the vertex colour, linear (white where the layout has none)
    colour: vec4f,
    // the terrain's four surface weights (sand, rock, turf, mud)
    weights: vec4f,
    // the building's paint (ls_build kit/coat.rs: rgb linear, negative bare; w the part's code)
    paint: vec4f,
    // the instance row's tint (flora's 0..2 scale) and fade
    tint: vec4f,
    // THE RAY'S FOOTPRINT (phase 73): the metres one pixel's cone spans at the hit, widened by
    // the slant (the geometric mean of the two axes' stretch, so a grazing hit is not blurred
    // across as much as along), and the same in the triangle's uv units. A texture is read with
    // these as its gradients (`rt_sample_fp`), where the raster's fragment has derivatives.
    fp: f32,
    uv_fp: f32,
}

// A direction from object space to the world: the transpose of world_to_object's 3x3, so a
// scaled instance's normal stays a normal.
fn rt_normal_to_world(w2o: mat4x3f, n: vec3f) -> vec3f {
    return normalize(vec3f(dot(w2o[0], n), dot(w2o[1], n), dot(w2o[2], n)));
}

// The slant's widening of a footprint is capped here (a ray along a surface would read the
// smallest mip).
const RT_SLANT_FLOOR = 0.1;

// `o`, `d`: the ray (d unit); `spread`: the radians one pixel's cone opens (the caller's: the
// eye's from its projection, a mirror's widened by the surface it left).
fn rt_surface(h: RtHit, o: vec3f, d: vec3f, spread: f32) -> RtSurface {
    let r = rt_row(h.tier, h.row);
    let lay = rt_row_layout(r);
    let g = geoms[r.geom_base + h.geom];
    let v = rt_triangle(lay, g, h.prim);
    let v0 = v.x;
    let v1 = v.y;
    let v2 = v.z;
    let w = vec3f(1.0 - h.bary.x - h.bary.y, h.bary.x, h.bary.y);
    let p0 = rt_position(lay, v0);
    let e1 = rt_position(lay, v1) - p0;
    let e2 = rt_position(lay, v2) - p0;
    let m = mats[g.material];
    var s: RtSurface;
    s.material = g.material;
    s.lay = lay;
    s.world = o + d * h.t;
    s.front = h.front != ((m.flags & RT_M_CLOCKWISE) != 0u);
    s.geo = rt_normal_to_world(h.w2o, cross(e1, e2));
    s.normal = s.geo;
    if (rt_has(lay, RT_ATTR_NORMAL)) {
        let n = rt_fetch(lay, v0, RT_ATTR_NORMAL).xyz * w.x + rt_fetch(lay, v1, RT_ATTR_NORMAL).xyz * w.y + rt_fetch(lay, v2, RT_ATTR_NORMAL).xyz * w.z;
        s.normal = rt_normal_to_world(h.w2o, n);
    }
    if ((m.flags & RT_M_FLIP_BACK) != 0u && !s.front) {
        s.normal = -s.normal;
        s.geo = -s.geo;
    }
    s.has_uv = rt_has(lay, RT_ATTR_UV);
    let t0 = rt_fetch(lay, v0, RT_ATTR_UV).xy;
    let t1 = rt_fetch(lay, v1, RT_ATTR_UV).xy;
    let t2 = rt_fetch(lay, v2, RT_ATTR_UV).xy;
    s.uv = t0 * w.x + t1 * w.y + t2 * w.z;
    s.colour = vec4f(1.0);
    if (rt_has(lay, RT_ATTR_COLOUR)) {
        s.colour = rt_fetch(lay, v0, RT_ATTR_COLOUR) * w.x + rt_fetch(lay, v1, RT_ATTR_COLOUR) * w.y + rt_fetch(lay, v2, RT_ATTR_COLOUR) * w.z;
    }
    // the building's paint (negative: bare), the provoking vertex's: a part's are all one
    s.paint = vec4f(-1.0);
    if (rt_has(lay, RT_ATTR_PAINT)) {
        s.paint = rt_fetch(lay, v0, RT_ATTR_PAINT);
    }
    s.weights = rt_fetch(lay, v0, RT_ATTR_SURFACE) * w.x + rt_fetch(lay, v1, RT_ATTR_SURFACE) * w.y + rt_fetch(lay, v2, RT_ATTR_SURFACE) * w.z;
    s.tint = rt_row_tint(r);
    s.fp = h.t * spread / sqrt(max(abs(dot(s.geo, d)), RT_SLANT_FLOOR));
    // uv units a metre, from the triangle (a ray cone's texture LOD): the uv area over the
    // world area; the instance's scale is one over a column of world_to_object (uniform).
    let obj_area = length(cross(e1, e2));
    let inst_scale = 1.0 / max(length(h.w2o[0]), 1e-6);
    let uv_area = abs((t1.x - t0.x) * (t2.y - t0.y) - (t2.x - t0.x) * (t1.y - t0.y));
    s.uv_fp = s.fp * sqrt(uv_area / max(obj_area * inst_scale * inst_scale, 1e-12));
    return s;
}

// A texture of the record's slot at a fixed level (the any-hit filter's cut).
fn rt_sample_level(slot: u32, uv: vec2f, lod: f32) -> vec4f {
    return textureSampleLevel(rt_tex[slot], rt_samp, uv, lod);
}

// A texture of the record's slot over a footprint of `fp` (in its uv units): the level a pixel's
// cone that wide reads, as the raster's derivatives would pick it (isotropic).
fn rt_sample_fp(slot: u32, uv: vec2f, fp: f32) -> vec4f {
    return textureSampleGrad(rt_tex[slot], rt_samp, uv, vec2f(fp, 0.0), vec2f(0.0, fp));
}
