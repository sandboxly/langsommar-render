// THE GROUND'S ALBEDO, one definition (phase 73): terrain.wgsl draws it and lays it into
// SDFGI's albedo map, and the tracer's hit surface (pt_surface.wgsl) shades a traced terrain
// hit with it. A port of game/shaders/terrain.gdshader's surface: the generator's vertex colour
// carries the hue, three photo sets (grass, sand, rock) centred on mid-grey carry the grain, the
// four surface weights (sand, rock, turf, mud) say which applies where, and under the trees the
// pack's own floor. Needs grade.wgsl, and two functions of the including shader, which binds
// the sets its own way (named textures in the raster, the bindless table in the tracer):
//   fn ground_set(which: u32, uv: vec2f, gx: vec2f, gy: vec2f) -> vec4f
//   fn ground_floor_normal(which: u32, uv: vec2f, gx: vec2f, gy: vec2f) -> vec4f
// `which` is one of GROUND_* below: THE SAME ORDER AS ls_rt's terrain slot roles (material.rs
// `MaterialKind::Terrain`), which langsommar's rt tests pin.

const GROUND_MUD: u32 = 0u;
const GROUND_GRASS: u32 = 1u;
const GROUND_SAND: u32 = 2u;
const GROUND_ROCK: u32 = 3u;
const GROUND_MULCH: u32 = 4u;
const GROUND_MOSS: u32 = 5u;
const GROUND_ROOTS: u32 = 6u;
const GROUND_LEAVES: u32 = 7u;

// nordic_trees.gd: TURF_* and GROUND_GRADE; terrain.gdshader's uniform defaults.
const TURF_FLOOR = 0.21;
const TURF_KEEP = 0.35;
const TURF_RED = 0.85;
const TURF_GAIN = 1.3;
const TURF_RG_MAX = 1.04;
const TURF_KNEE = 0.2;
// -10 degrees, sat 0.80 (the lighting regrade, 2026-12-10): in step with flora.rs's grass
// `grade_deg` (-7, sat 0.85), so tuft and turf stay matched (NATURE.CLAUDE.md "Grass and turf").
// The old -17.5 (-19.5 before) answered the albedo squared; with the albedo once the meadow went
// lemon. +17 was "too green", 0 "right in the middle", -10 "another midway towards yellow", and
// then (2026-12-11) -5, "a tad greener", with the tufts' -2 (flora.rs: -7 / -4 moved too little).
const TURF_HUE = -0.08726646;
const TURF_SAT = 0.80;
const MUD_HUE = -0.00872665;    // -0.5 degrees
const MUD_SAT = 0.91;
const GRASS_NORM = 6.5;
const SAND_NORM = 2.0;
const ROCK_NORM = 5.45;
const PHOTO_MIX = 0.7;
const GRASS_CHROMA = 0.35;
const BUMP = 0.5;
// terrain.gdshader `floor_gain` ("the floor takes the bark's gain, so it sits under the trunks
// the way" the pack lit it) and `floor_bump_depth`; canopy_map.gd's world square.
const FLOOR_GAIN = 1.5;
const FLOOR_BUMP = 0.5;
// The canopy map spans the world square (canopy.rs): 1024 m on generators 1-10, 3072 on the lake.
fn canopy_uv(xz: vec2f) -> vec2f {
    return (xz + g.world.y) / g.world.x;
}
const SEA_LEVEL = 0.0;

fn turf_colour(c_in: vec3f) -> vec3f {
    var c = c_in;
    let l = dot(c, LUMA);
    c.r = mix(max(c.r, c.g * TURF_RED), c.r, smoothstep(1.0, 1.8, l / TURF_FLOOR));
    let lifted = dot(c, LUMA);
    var want = l;
    if (l < TURF_FLOOR) { want = TURF_FLOOR - (TURF_FLOOR - l) * TURF_KEEP; }
    want *= TURF_GAIN;
    if (want > TURF_KNEE) { want = TURF_KNEE + (want - TURF_KNEE) * 0.3; }
    return c * want / max(lifted, 1e-4);
}

fn turf_ceiling(c_in: vec3f) -> vec3f {
    var c = c_in;
    let l = dot(c, LUMA);
    c.r = min(c.r, c.g * TURF_RG_MAX);
    return c * l / max(dot(c, LUMA), 1e-4);
}

// The ground's albedo, and what the relief below needs of it: `fs` draws it, `fs_bake` lays it
// into SDFGI's albedo map (phase 44: Godot voxelises this ALBEDO output, not the vertex colour).
// `mud`: the mud grain at the two scales; `can`: the canopy and stand cover; `gx`, `gy`: the
// gradients every set is read with; `near`: the relief's fade (0 reads no normal map); `sides`:
// where the granite is projected from (`sides_of`, `sides_top`).
struct Ground {
    albedo: vec3f,
    floor_n: vec3f,
    forest_w: f32,
    sandiness: f32,
}

// THE ROCK FROM THE SIDE (2026-11-24, the user on a bank: "the texture is stretched"). Every
// set is projected from above (world xz), so on a steep face a texel is pulled down the slope
// into streaks (twice its length at 60 degrees, five times at 78). Where the ground is steep the
// granite is projected from the side as well: along x (its zy) and along z (its xy), weighted
// by how much the face looks that way. Only the granite: a face steep enough to stretch is rock
// (a bank's face is painted rock, terrain.rs `paint_bank`), and the turf and the floor keep
// Godot's top-down projection everywhere. Below `SIDE_FROM` (32 degrees) nothing changes.
const SIDE_FROM: f32 = 0.85;
const SIDE_FULL: f32 = 0.65;

// The three projections' weights (x-facing, top, z-facing) and the side ones' gradients.
struct Sides {
    w: vec3f,
    gx_x: vec2f,
    gy_x: vec2f,
    gx_z: vec2f,
    gy_z: vec2f,
}

// From above only (the albedo map's bake, the tracer).
fn sides_top() -> Sides {
    return Sides(vec3f(0.0, 1.0, 0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0));
}

// `n`: the geometric normal; the gradients those of world.zy and world.xy.
fn sides_of(n: vec3f, gx_x: vec2f, gy_x: vec2f, gx_z: vec2f, gy_z: vec2f) -> Sides {
    let side = smoothstep(SIDE_FROM, SIDE_FULL, abs(n.y));
    let xz = n.xz * n.xz;
    let split = xz / max(xz.x + xz.y, 1e-6);
    return Sides(vec3f(side * split.x, 1.0 - side, side * split.y), gx_x, gy_x, gx_z, gy_z);
}

// The granite's photo at its two scales, from each projection that has a weight.
fn rock_photo(world: vec3f, sd: Sides, gx: vec2f, gy: vec2f) -> vec3f {
    var c = vec3f(0.0);
    if (sd.w.y > 0.0) {
        let uv = world.xz;
        c += sd.w.y * mix(ground_set(GROUND_ROCK, uv * 0.18, gx * 0.18, gy * 0.18).rgb, ground_set(GROUND_ROCK, uv * 0.035, gx * 0.035, gy * 0.035).rgb, 0.45);
    }
    if (sd.w.x > 0.0) {
        let uv = world.zy;
        c += sd.w.x * mix(ground_set(GROUND_ROCK, uv * 0.18, sd.gx_x * 0.18, sd.gy_x * 0.18).rgb, ground_set(GROUND_ROCK, uv * 0.035, sd.gx_x * 0.035, sd.gy_x * 0.035).rgb, 0.45);
    }
    if (sd.w.z > 0.0) {
        let uv = world.xy;
        c += sd.w.z * mix(ground_set(GROUND_ROCK, uv * 0.18, sd.gx_z * 0.18, sd.gy_z * 0.18).rgb, ground_set(GROUND_ROCK, uv * 0.035, sd.gx_z * 0.035, sd.gy_z * 0.035).rgb, 0.45);
    }
    return c;
}

// What the leftover share falls to as turf and mud both vanish (above, `others`): small next to
// one 8-bit step of either weight (1/255), so nothing with any weight changes visibly.
const OTHERS_FLOOR: f32 = 1e-3;

fn ground(world: vec3f, color: vec3f, sw: vec4f, mud: f32, can: vec2f, gx: vec2f, gy: vec2f, near: f32, sides: Sides) -> Ground {
    let uv = world.xz;
    let mud_shore = sw.w * (1.0 - smoothstep(0.2, 0.6, world.y - SEA_LEVEL));
    let mud_inland = sw.w - mud_shore;

    var mud_albedo = grade(color * mix(1.0, mud * 2.0, 0.3), MUD_HUE, MUD_SAT);

    // The forest floor. `forest_w` also swaps the turf's relief for the floor's below.
    // The maps are read everywhere (two samples); the floor's own sets only where a tree
    // stands near, which is why they are sampled by gradients taken OUT HERE: a derivative
    // may not be taken inside a branch.
    //
    // EVERY PHOTO SET IS READ ONLY WHERE IT SHOWS, the ground's three older ones too (phase
    // 27): the turf's not under a closed floor, the sand's only where there is sand, the
    // granite's only on granite, each relief only where it has depth. A set whose weight is
    // nothing was read and multiplied by nothing. MEASURED at 1440p, GPU ms, shore / forest
    // / birchwood: 7.74 / 9.74 / 10.66 before there was a floor; 7.73 / 10.45 / 11.46 with
    // the floor's eight sets read unconditionally; 7.73 / 10.23 / 10.92 with the floor's
    // read by weight; 7.39 / 9.78 / 10.71 with the older three read by weight as well. The
    // picture: 114 of 1.44 million pixels at the shore differ by more than 2/255 (the worst
    // by 10), on the far ground at a grazing angle, where an explicit gradient picks its
    // mip a hair differently from an implicit one.
    // WHAT DID NOT HELP: the anisotropy. 8x against 4x on the floor's sets was 10.27 against
    // 10.23 ms. (A first reading said no anisotropy made the floor free; that run had bound
    // a CLAMPING sampler, and every read of a tiling set then lands on one edge texel.)
    let cover = clamp(can.r + can.g, 0.0, 1.0);
    var forest_w = 0.0;
    var floor_a = vec3f(0.0);
    var floor_n = vec3f(0.5, 0.5, 1.0);
    if (cover > 0.002) {
        // "A RAGGED edge, not the splat's smooth bump: the mud grain (already sampled above,
        // 6.7 m and 36 m scales) pushes the threshold around so the litter frays into the
        // turf in tongues and islands."
        forest_w = smoothstep(0.15, 0.55, cover + (mud - 0.5) * 0.5);
        if (forest_w > 0.0) {
            // "Conifer floor: mulch and moss in metre-scale patches (the slow grain), mossy
            // roots breaking through the mulch the way MF_Layer_Mulch lays them."
            let mossy = smoothstep(0.38, 0.62, ground_set(GROUND_MUD, uv * 0.031, gx * 0.031, gy * 0.031).r);
            let rootsw = smoothstep(0.55, 0.75, ground_set(GROUND_MUD, uv * 0.11, gx * 0.11, gy * 0.11).r);
            let decid = can.g / max(can.r + can.g, 1e-3);
            // The Godot shader reads all four sets (and their four normals) and mixes; three
            // of the four weights are 0 or 1 over most of a floor (a patch is moss or it is
            // mulch; the roots break through a third of the mulch; a stand is conifer or it
            // is not).
            // The Godot shader's three mixes, multiplied out: mulch and moss by the patch,
            // the roots over both by `rootsw * (1 - patch)`, the leaves over all by `decid`.
            let roots = rootsw * (1.0 - mossy);
            let w_leaves = decid;
            let w_roots = (1.0 - decid) * roots;
            let w_moss = (1.0 - decid) * (1.0 - roots) * mossy;
            let w_mulch = (1.0 - decid) * (1.0 - roots) * (1.0 - mossy);
            var litter = vec3f(0.0);
            if (w_mulch > 0.0) { litter += w_mulch * ground_set(GROUND_MULCH, uv * 0.2, gx * 0.2, gy * 0.2).rgb; }
            if (w_moss > 0.0) { litter += w_moss * ground_set(GROUND_MOSS, uv * 0.5, gx * 0.5, gy * 0.5).rgb; }
            if (w_roots > 0.0) { litter += w_roots * ground_set(GROUND_ROOTS, uv * 0.2, gx * 0.2, gy * 0.2).rgb; }
            if (w_leaves > 0.0) { litter += w_leaves * ground_set(GROUND_LEAVES, uv * 0.2, gx * 0.2, gy * 0.2).rgb; }
            floor_a = litter * FLOOR_GAIN;
            mud_albedo = mix(mud_albedo, floor_a, forest_w);
            // The relief is gone by 18 m (the turf's own fade): no read past it.
            if (near > 0.0) {
                var fn_ = vec3f(0.0);
                if (w_mulch > 0.0) { fn_ += w_mulch * ground_floor_normal(GROUND_MULCH, uv * 0.2, gx * 0.2, gy * 0.2).xyz; }
                if (w_moss > 0.0) { fn_ += w_moss * ground_floor_normal(GROUND_MOSS, uv * 0.5, gx * 0.5, gy * 0.5).xyz; }
                if (w_roots > 0.0) { fn_ += w_roots * ground_floor_normal(GROUND_ROOTS, uv * 0.2, gx * 0.2, gy * 0.2).xyz; }
                if (w_leaves > 0.0) { fn_ += w_leaves * ground_floor_normal(GROUND_LEAVES, uv * 0.2, gx * 0.2, gy * 0.2).xyz; }
                floor_n = fn_;
            }
        }
    }
    var grass_albedo = floor_a;
    if (sw.z > 0.0 && forest_w < 1.0) {
        var grass_photo = mix(ground_set(GROUND_GRASS, uv * 0.5, gx * 0.5, gy * 0.5).rgb, ground_set(GROUND_GRASS, uv * 0.1, gx * 0.1, gy * 0.1).rgb, 0.35);
        grass_photo = mix(vec3f(dot(grass_photo, LUMA)), grass_photo, GRASS_CHROMA);
        grass_albedo = mix(turf_ceiling(grade(turf_colour(color) * mix(vec3f(1.0), grass_photo * GRASS_NORM, PHOTO_MIX), TURF_HUE, TURF_SAT)), floor_a, forest_w);
    }
    // NOTHING LEFT OVER IS BLACK (the user, 2026-11-24: "the waterline looks odd"). Where neither
    // turf nor inland mud has any weight, Godot's mix (and this one, until now) came out as
    // 0 / 1e-3: black, which then showed through wherever sand fell short of 1 (under the lake,
    // where `bed_w` ramps in, and beside rock). The weights are 8-bit here, so a triangle whose
    // three corners all round to no turf is exactly zero: the black came in triangle by
    // triangle, a dark staircase under the shallows. A sliver of the silt's own colour in the
    // mix: as both weights go to nothing the leftover share is silt, continuously.
    let others = (grass_albedo * sw.z + mud_albedo * (mud_inland + OTHERS_FLOOR)) / (sw.z + mud_inland + OTHERS_FLOOR);

    let bed_w = smoothstep(0.05, 0.8, SEA_LEVEL - world.y) * (1.0 - sw.y);
    let sandiness = max(max(sw.x, mud_shore), bed_w);
    var albedo = others;
    if (sandiness > 0.0) {
        let sand_photo = mix(ground_set(GROUND_SAND, uv * 0.35, gx * 0.35, gy * 0.35).rgb, ground_set(GROUND_SAND, uv * 0.071, gx * 0.071, gy * 0.071).rgb, 0.35);
        albedo = mix(others, color * mix(vec3f(1.0), sand_photo * SAND_NORM, PHOTO_MIX), sandiness);
    }

    if (sw.y > 0.0) {
        albedo = mix(albedo, color * mix(vec3f(1.0), rock_photo(world, sides, gx, gy) * ROCK_NORM, PHOTO_MIX), sw.y);
    }
    return Ground(albedo, floor_n, forest_w, sandiness);
}

