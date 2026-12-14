// THE INDOOR LIGHT MAP, shared by building.wgsl and props.wgsl (both are lit as Godot's
// ls_ceiling.gdshaderinc has it: building.gdshader and workbench.gdshaderinc include it).
// The caller binds group 2's bindings 2 and 3 (building.rs `indoor_layout`).

// The indoor map (ls_build::indoor, building.gd `ls_indoor_tex`): per 0.2 m of ground the
// lowest floor, the highest ceiling and whether it is a covered room's footprint. Group 2's
// bindings 2 and 3: the glass's group 2 holds the frame behind it at 0 and 1.
struct Indoor {
    rect: vec4f,   // ls_indoor_rect: the first layer's corner (m), texels a metre, its layers (0: no map)
    fill: vec4f,   // x: ls_fill_amount (1 - night), y: ls_fill_neutral
    eye: vec4f,    // the eye (xyz) and whether `indoor_eye` holds its room this frame (w: 1)
    // Each layer's corner (m): a layer is one house's storey (ls_build::indoor THE HOUSES).
    origins: array<vec4f, 32>,
    // Each room's glow (rgb; ls_render light_lod.rs `glow`): its candles' light that has no
    // point-light slot this frame, at its mean on the room's walls. The room is the map's third
    // channel (ls_build::indoor `rooms_into`: 1 + the room's number).
    glow: array<vec4f, 64>,
}
// One layer a storey (ls_build::indoor `indoor_layers`, THE STOREYS): each holds only that
// floor's rooms, with its own outline in the edge channel.
@group(2) @binding(2) var indoor_tex: texture_2d_array<f32>;
@group(2) @binding(3) var<uniform> indoor: Indoor;
// THE EYE'S ROOM BY DIRECTION (indoor_eye.rs, 2026-12-04): how far a ray from the eye runs in the
// eye's covered room before it leaves it, per direction (octahedral, `ls_oct_*`), drawn each
// frame by indoor_eye.wgsl with the walk below while the eye stands in a storey's layer and
// there is mist. Every pixel walked it itself, up to 56 steps of the map: from inside a house,
// ~4 ms a frame (docs/perf-2026-12.md).
@group(2) @binding(4) var indoor_eye: texture_2d<f32>;

// The octahedral map of the unit sphere onto [-1, 1]^2, and back.
fn ls_oct_encode(d: vec3f) -> vec2f {
    let n = d / (abs(d.x) + abs(d.y) + abs(d.z));
    var e = n.xz;
    if (n.y < 0.0) {
        e = (1.0 - abs(n.zx)) * select(vec2f(-1.0), vec2f(1.0), n.xz >= vec2f(0.0));
    }
    return e;
}

fn ls_oct_decode(e: vec2f) -> vec3f {
    var n = vec3f(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (n.y < 0.0) {
        let xz = (1.0 - abs(n.zx)) * select(vec2f(-1.0), vec2f(1.0), n.xz >= vec2f(0.0));
        n = vec3f(xz.x, n.y, xz.y);
    }
    return normalize(n);
}

// The eye's run along `d` (from the eye), from the map: its nearest texel.
fn ls_eye_run(d: vec3f) -> f32 {
    let s = vec2i(textureDimensions(indoor_eye));
    let uv = ls_oct_encode(d) * 0.5 + 0.5;
    let i = clamp(vec2i(uv * vec2f(s)), vec2i(0), s - 1);
    return textureLoad(indoor_eye, i, 0).r;
}

fn ls_indoor_texel(xz: vec2f, l: i32) -> vec4f {
    let s = vec2i(textureDimensions(indoor_tex));
    let i = vec2i(floor((xz - indoor.origins[l].xy) * indoor.rect.z));
    if (i.x < 0 || i.y < 0 || i.x >= s.x || i.y >= s.y) {
        return vec4f(1e6, -1e6, 0.0, 0.0);
    }
    return textureLoad(indoor_tex, i, l, 0);
}

// The rooms' outline near xz, as a signed distance (m, + inside a covered room's footprint):
// the map's fourth channel (ls_build::indoor `with_edges`) blended bilinearly. A distance field
// blends back to the straight line it measures, so the outline is where the walls stand at any
// turn of the house, not the world-aligned 0.2 m staircase the footprint flag makes (play-test,
// Sommarfors, 2026-11-24: "The sawtooth pattern is back", wedges along every wall's foot; the
// bilinear blend of the whole test, 2026-11-23, had only softened the steps).
fn ls_indoor_edge(xz: vec2f, l: i32) -> f32 {
    let s = vec2i(textureDimensions(indoor_tex));
    let tp = (xz - indoor.origins[l].xy) * indoor.rect.z - 0.5;
    let i0 = vec2i(floor(tp));
    // THE LAYER'S RECT FIRST (2026-12-04): a point none of whose four texels is in the layer
    // answers the outside's -0.4 without a load. Every building pixel asks every storey's layer
    // (`ls_indoor_which`, `indoor_mist`'s eye), up to 32, nearly all of them other houses': the
    // per-texel tests through a local array (registers spilled to memory) cost the building's
    // pixels ~0.5 ms a frame on the M2 Max (docs/perf-2026-12.md).
    if (i0.x < -1 || i0.y < -1 || i0.x >= s.x || i0.y >= s.y) {
        return -0.4;
    }
    let f = fract(tp);
    let d00 = ls_indoor_edge_at(i0, s, l);
    let d10 = ls_indoor_edge_at(i0 + vec2i(1, 0), s, l);
    let d01 = ls_indoor_edge_at(i0 + vec2i(0, 1), s, l);
    let d11 = ls_indoor_edge_at(i0 + vec2i(1, 1), s, l);
    return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// One texel of the edge channel; outside the layer, -0.4 (outside any room).
fn ls_indoor_edge_at(i: vec2i, s: vec2i, l: i32) -> f32 {
    if (i.x < 0 || i.y < 0 || i.x >= s.x || i.y >= s.y) {
        return -0.4;
    }
    return textureLoad(indoor_tex, i, l, 0).a;
}

// ls_ceiling.gdshaderinc `ls_indoor`: the air 0.3 m out along the normal is over a room's
// footprint (a wall's outside face is out), and the surface, lifted 0.4 m along the normal's
// vertical, lies between that room's floor and its ceiling + 0.12 (a roof's top face is out,
// a board's edge turned down the slope stays in). An upright face also takes the floor and
// ceiling of the air it looks into (the gable over a wall top). The footprint is the edge
// field's (above), a centimetre's ramp across the outline; the heights are the texels' (each
// room's margin carries its span, so a texel just outside the outline still has it).
// One storey's layer `l`.
fn ls_indoor_in(p: vec3f, n: vec3f, l: i32) -> f32 {
    let ax = p.xz + n.xz * 0.3;
    let over = smoothstep(-0.01, 0.01, ls_indoor_edge(ax, l));
    if (over <= 0.0) {
        return 0.0;
    }
    let air = ls_indoor_texel(ax, l);
    var span = ls_indoor_texel(p.xz, l);
    if (abs(n.y) < 0.5) {
        span.r = min(span.r, air.r);
        span.g = max(span.g, air.g);
    }
    let y = p.y + n.y * 0.4;
    return over * select(0.0, 1.0, y > span.r - 0.05 && y < span.g + 0.12);
}

// Indoors in any storey's layer, and which (-1: none).
fn ls_indoor_which(p: vec3f, n: vec3f) -> vec2f {
    var best = vec2f(0.0, -1.0);
    for (var l = 0; l < i32(indoor.rect.w); l++) {
        let v = ls_indoor_in(p, n, l);
        if (v > best.x) {
            best = vec2f(v, f32(l));
            if (v >= 1.0) { break; }
        }
    }
    return best;
}

// THE ROOM'S GLOW at a surface `ls_indoor_which` found indoors (`which`: its weight and layer):
// the light of the room's candles no slot carries, as an even light on everything in the room
// (ls_render light_lod.rs "ROOMS OF LIGHT"). The caller adds it where it adds the point lights.
const MAX_GLOW_ROOMS = 64;
fn ls_room_glow(p: vec3f, n: vec3f, which: vec2f) -> vec3f {
    if (which.x <= 0.0 || which.y < 0.0) { return vec3f(0.0); }
    let id = i32(ls_indoor_texel(p.xz + n.xz * 0.3, i32(which.y)).b + 0.5) - 1;
    if (id < 0 || id >= MAX_GLOW_ROOMS) { return vec3f(0.0); }
    return indoor.glow[id].rgb * which.x;
}

// The rooms round a surface `ls_indoor_which` found indoors, for the housed lights (common.wgsl
// `surf_rooms`, `point_reach`): the four texels of its layer nearest the air 0.3 m along its
// normal (as `ls_room_glow` reads one), and their bilinear weights. Call it before the lighting.
fn ls_room_texels(p: vec3f, n: vec3f, which: vec2f) {
    if (which.x <= 0.0 || which.y < 0.0) { return; }
    let l = i32(which.y);
    let s = vec2i(textureDimensions(indoor_tex));
    let tp = (p.xz + n.xz * 0.3 - indoor.origins[l].xy) * indoor.rect.z - 0.5;
    let i0 = vec2i(floor(tp));
    let f = fract(tp);
    var ids = vec4f(0.0);
    let at = array<vec2i, 4>(i0, i0 + vec2i(1, 0), i0 + vec2i(0, 1), i0 + vec2i(1, 1));
    for (var k = 0; k < 4; k++) {
        let q = at[k];
        if (q.x >= 0 && q.y >= 0 && q.x < s.x && q.y < s.y) {
            ids[k] = textureLoad(indoor_tex, q, l, 0).b;
        }
    }
    surf_rooms = ids;
    surf_room_w = vec4f((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
}

fn ls_indoor(p: vec3f, n: vec3f) -> f32 {
    return ls_indoor_which(p, n).x;
}

// THE DAWN MIST OF THE RAY'S OUTDOOR PART (the user, 2026-11-24: "Morning mist leaks into
// buildings", then, of a first cut that weighed the mist by `ls_indoor` at the surface: "now
// there's a hard edge on the threshold"). The mist lies densest in the first metre or two over
// the lake, where a shore cabin's rooms stand, and is integrated along the whole eye ray. Here
// the ray is walked back from the surface toward the eye over the map, while it stays in a
// covered room (its footprint, between its floor and ceiling), and only the rest, from where it
// leaves the room to the eye, takes mist: on the threshold that is nearly the whole ray (the
// mist eases in across the doorway), with the eye in the same room none. Steps of 0.25 m, at
// most 14 m of room; only for a surface in a room while there is mist.
const INDOOR_MIST_STEP = 0.25;
const INDOOR_MIST_REACH = 14.0;

// How far the ray from `start` along `dir` runs in a covered room before it leaves it (0 when
// `start` is not in one; `in_room`: the start is known to be, a surface `ls_indoor` passed,
// whose own point may sit on the outline). The footprint is the edge field's (a signed
// distance, so the crossing between the last step in and the first out is placed by
// interpolation, along the wall's true line), and a ceiling or floor crossing is solved on its
// plane. FAILED: the texels' 0.2 m footprint flag and the exit at a whole step drew the
// world-aligned staircase across a turned house's rooms ("now we have the good old sawtooth
// pattern").
fn room_run(start: vec3f, dir: vec3f, reach: f32, in_room: bool, l: i32) -> f32 {
    var e_prev = ls_indoor_edge(start.xz, l);
    var span = ls_indoor_texel(start.xz, l);
    if (!in_room) {
        if (e_prev <= 0.0 || span.b < 0.5 || start.y < span.r - 0.05 || start.y > span.g + 0.12) { return 0.0; }
    }
    e_prev = max(e_prev, 0.01);
    var t = 0.0;
    loop {
        if (t >= reach) { return reach; }
        let tn = t + INDOOR_MIST_STEP;
        let q = start + dir * tn;
        let e = ls_indoor_edge(q.xz, l);
        var hit = 1e9;
        if (e <= 0.0) {
            hit = t + INDOOR_MIST_STEP * clamp(e_prev / max(e_prev - e, 1e-5), 0.0, 1.0);
        }
        if (abs(dir.y) > 1e-5) {
            let lo = (span.r - 0.05 - start.y) / dir.y;
            let hi = (span.g + 0.12 - start.y) / dir.y;
            let plane = select(lo, hi, dir.y > 0.0);
            if (plane >= t && plane < tn) { hit = min(hit, plane); }
        }
        if (hit < 1e8) { return min(hit, reach); }
        let tx = ls_indoor_texel(q.xz, l);
        if (tx.b > 0.5) { span = tx; }
        e_prev = e;
        t = tn;
    }
    return reach;
}

// THE DAWN MIST OF THE RAY'S OUTDOOR PART (the user, 2026-11-24: "Morning mist leaks into
// buildings"). The mist lies densest in the first metre or two over the lake, where a shore
// cabin's rooms stand, and is integrated along the whole eye ray; here the ray's stretch in a
// room at EITHER END is left out: the surface's room (seen in through a door, the mist eases in
// across the doorway; with the eye in the same room, none) and the eye's (seen out through a
// door, the porch boards at the threshold take almost none and more further out). FAILED: the
// whole ray's mist weighed by `ls_indoor` at the surface ("now there's a hard edge on the
// threshold"), and then the surface's end alone, which left the edge for an eye inside looking
// out (the porch took the mist of the metres of room behind the door: "we have the hard edge on
// the threshold again"). Only the building and the placed pieces read the map; anything else
// seen from a room keeps its whole ray's mist.
// `room`: ls_indoor_which at the surface (how far indoors, and in which storey's layer).
fn indoor_mist(p: vec3f, room: vec2f) -> f32 {
    if (g.mist.x <= 0.0) { return 0.0; }
    if (indoor.rect.w < 0.5) { return mist(p); }
    let eye = g.cam_pos.xyz;
    let to_eye = eye - p;
    let dist = length(to_eye);
    let dir = to_eye / max(dist, 1e-4);
    // The eye's room first, from the map (`ls_eye_room_run`, drawn once a frame): a surface the
    // eye's own room reaches takes no mist and walks nothing (every surface of the room the eye
    // stands in). Then the surface's. The same sum as walking both: either run long enough
    // to close the ray answers 0 whichever is taken first.
    var near = 0.0;
    if (indoor.eye.w > 0.5) { near = ls_eye_run(-dir); }
    if (near >= dist) { return 0.0; }
    var far = 0.0;
    if (room.x > 0.0) { far = room_run(p, dir, min(dist - near, INDOOR_MIST_REACH), true, i32(room.y)); }
    if (far + near >= dist) { return 0.0; }
    return mist_segment(eye - dir * near, p + dir * far);
}

// The eye's room run along `d` (from `eye`): whichever storey's layer holds it (indoor_eye.wgsl).
fn ls_eye_room_run(eye: vec3f, d: vec3f) -> f32 {
    var run = 0.0;
    for (var l = 0; l < i32(indoor.rect.w); l++) {
        run = max(run, room_run(eye, d, INDOOR_MIST_REACH, false, l));
    }
    return run;
}
