// The hybrid mode's traced sun shadow (phase 75; rt/shadow.rs). After the depth prepass, before
// the scene, in TWO DISPATCHES (2026-12-10):
//   `main`    every texel of the shadow's target (the render size times the machine's scale,
//             ls_rt shadow.rs) takes the depth buffer's point under one of its pixels and asks
//             one ray toward a point on the sun's disc whether anything that casts stands in the
//             way. The raw answer goes to the RAW texture.
//   `resolve` blends that answer with the same surface's history: the history reprojected by the
//             point's own motion, read bilinearly and weighed by whether its texels saw this
//             surface, clamped to what this frame's neighbourhood says, and averaged over as
//             many frames as the texel has held (up to SHADOW_HISTORY_MAX).
// The texel keeps the point's distance from the eye, which both the history match and the lit
// shaders' depth-aware upsample (common.wgsl `traced_shadow`) test a surface by.
//
// The targets are rgba16float. RAW: x this frame's answer (1 lit), y the point's distance from
// the eye (m; -1 for the sky). The RESOLVED texture (what the lit shaders read): x the blended
// visibility, y the distance, z this frame's raw answer, w the frames it has held.
//
// LOAD-BEARING (docs/rust-engine.md, phase 70's list): the origin is pulled off the surface,
// 0.02 along its normal (from the depth, turned toward the eye) and 0.02 + 0.003 d along the ray
// (the traced copy of a surface, a coarser terrain level far out or a leaf the wind holds a
// little elsewhere, may lie over the rasterised one). NOT toward the eye, as phase 70 had it
// (2026-12-10, `depth_normal`'s comment has why: the dapple slid over the ground as one walked);
// the history is the same WORLD point reprojected through last frame's matrix (the engine's y flip:
// NDC y up, texel rows down) and is kept only where last frame's distance matches.
//
// WHY THE RESOLVE (2026-12-10, the user: "raytraced shadows flicker while the player is moving").
// The first build blended in the trace itself: the history read at the NEAREST texel of the
// reprojected point, kept or refused whole by the distance band, and mixed at `keep_new` 0.25.
// Measured on the M2 Max (a quarter: one texel per 4 x 4 pixels), frame-synchronised against the
// raster while strafing past house 2 at 09:24: the grass and the house's shadow edge changed by up
// to 7 levels a frame where the raster changed by nothing (RENDERING.CLAUDE.md has the numbers).
// Three faults, each a known one: (1) 0.25 is an exponential mean that never settles: over the
// walk's 16 pixels it keeps 14 % of a sample's variance, and at an edge a sample is 0 or 1;
// (2) the nearest texel of a quarter-resolution history, read again every frame while the view
// moves, snaps the edge to the 4-pixel grid and back; (3) in grass every walk step lands on a
// blade or the ground between, the band refused the history wholesale, and the texel showed a
// raw 0 or 1. Now: a running mean over the held frames, the history read bilinearly with each
// tap weighed by its surface match (the upsample's weight), a partial match keeping that share of
// the count, and the neighbourhood's clamp to throw out what this frame no longer sees (a leaf
// the wind moved, a felled tree). The walk is scrambled per texel, so a quarter-resolution edge
// is noise the history averages, not a staircase the whole frame steps together.
//#include "common.wgsl"
//#include "pt_scene.wgsl"

@group(3) @binding(0) var shadow_out: texture_storage_2d<rgba16float, write>;
@group(3) @binding(1) var shadow_was: texture_2d<f32>;
@group(3) @binding(2) var depth_tex: texture_depth_2d;
// `resolve`: this frame's raw answers (`main` writes them through binding 0).
@group(3) @binding(3) var shadow_raw: texture_2d<f32>;

// The R2 low-discrepancy sequence's steps (the plastic number's inverse powers), and the frame
// count it wraps at (f32 precision).
const R2 = vec2f(0.7548776662, 0.5698402910);
const R2_PERIOD = 4096u;
// ls_rt shadow.rs: the frames a texel's mean runs over at most, the neighbourhood clamp's width
// in standard deviations, the deviation it assumes at the least, and how much of the count a
// clamp takes away per unit it moved the history (a test pins all four).
const SHADOW_HISTORY_MAX = 16.0;
const SHADOW_CLAMP_SIGMA = 1.5;
const SHADOW_CLAMP_FLOOR = 0.2;
const SHADOW_CLAMP_FORGET = 4.0;
// A texel with no history of its own takes its neighbourhood's mean, then its own answers more
// over this many frames.
const SHADOW_SPATIAL_FULL = 4.0;
// The filter: full strength where the view moved the texel this many texels or more, or where it
// has held fewer than this many frames.
const SHADOW_FILTER_MOVE = 0.5;
const SHADOW_FILTER_HELD = 8.0;
// The filter's surface match: `rt.match_rel` and `match_abs`'s defaults (ls_rt frame.rs). The
// filter passes bind only group 3 (rt/shadow.rs `empty`: the scene's groups cost the CPU), so
// they cannot read `rt`.
const SHADOW_FILTER_MATCH_REL = 0.03;
const SHADOW_FILTER_MATCH_ABS = 0.05;
// The split shadow's penumbra filter (`penumbra`): the widest radius it blurs (pixels; also how far
// it looks for a blocker), the taps of each of its two gathers, the radius below which a texel is
// left sharp (a contact shadow), and the least slant `split_trace` divides by.
const PENUMBRA_MAX_PX = 8.0;
const PENUMBRA_TAPS = 16;
const PENUMBRA_SHARP_PX = 0.75;
const PENUMBRA_SLANT_MIN = 0.2;

// The full-resolution pixel texel `id` samples this frame. At a fraction of the frame the place
// inside the texel walks the R2 sequence frame by frame, so the history gathers the texel's
// whole area instead of point-sampling its centre. Each texel starts the sequence at its own
// place (a hash of the texel): the walk is then noise across the frame rather than one offset
// every texel takes at once (with one offset a quarter's staircase stepped along every edge
// together, frame by frame). At the full scale it is the pixel itself.
fn walk_pixel(id: vec2u, lo: vec2u) -> vec2u {
    let full = vec2u(g.viewport.xy);
    if (lo.x >= full.x) {
        return min(id, full - 1u);
    }
    let start = rt_seed(id, 0u) >> 20u;
    let walk = fract(vec2f(0.5) + f32((rt.frame + start) % R2_PERIOD) * R2);
    let uv = (vec2f(id) + walk) / vec2f(lo);
    return min(vec2u(uv * vec2f(full)), full - 1u);
}

// The world point the depth holds at pixel `px` (`dz` > 0), through this frame's jittered matrix.
fn depth_point(px: vec2u, dz: f32) -> vec3f {
    let ndc = vec2f((f32(px.x) + 0.5) * g.viewport.z * 2.0 - 1.0, 1.0 - (f32(px.y) + 0.5) * g.viewport.w * 2.0);
    let p4 = g.inv_view_proj * vec4f(ndc, dz, 1.0);
    return p4.xyz / p4.w;
}

// The surface's normal at pixel `px` (its point `p`), from the depth: on each axis the nearer of
// the two neighbours (a silhouette takes the surface's own side), turned toward the eye. Where
// neither axis has a neighbour on a surface, toward the eye.
//
// WHY NOT TOWARD THE EYE (2026-12-10, the user: crown shadows "flickering badly" with ray tracing,
// walking, the edges crawling). Phase 70 pulled the origin toward the eye by 0.02 + 0.003 d. The
// shadow a point gets is then the one at a spot a few millimetres up and toward the eye, and at a
// low sun a rise of h moves that spot h / tan(elevation) along the ground: walking, the eye moves,
// the spot moves, and the whole traced dapple SLID over the ground, about a pixel a frame at 4 m
// at 17:24 (the slide of last frame's raw answer, reprojected onto this frame, against the
// converged truth: +1.1/-0.9 px a tile pulled toward the eye, at most 0.4 px pulled along the
// normal, 0.0 turning on the spot). A still eye shows nothing; the history then blended
// misaligned dapples, which read as the crawl, the shimmer and shadows paler while walking. A
// pull along the normal is the same everywhere a frame sees the point, and along the ray it moves
// nothing: what the ray asks is the same whatever its start. Pulled along the sun alone (no
// normal) the leaves nearest the eye lost light (the traced copy of a leaf, coarser or held by the
// wind, then lay over the origin): the normal's 0.02 keeps them as before.
fn depth_normal(px: vec2u, p: vec3f, eye: vec3f) -> vec3f {
    let full = vec2i(g.viewport.xy);
    let c = vec2i(px);
    var e = array<vec3f, 2>();
    for (var a = 0; a < 2; a++) {
        let step = select(vec2i(0, 1), vec2i(1, 0), a == 0);
        var best = vec3f(0.0);
        var bd = 1e30;
        for (var sgn = -1; sgn <= 1; sgn += 2) {
            let q = clamp(c + step * sgn, vec2i(0), full - 1);
            let dz = textureLoad(depth_tex, q, 0);
            if (dz <= 0.0 || all(q == c)) { continue; }
            let v = (depth_point(vec2u(q), dz) - p) * f32(sgn);
            let dd = dot(v, v);
            if (dd < bd) { bd = dd; best = v; }
        }
        e[a] = best;
    }
    let n = cross(e[1], e[0]);
    let len = length(n);
    if (len < 1e-12) {
        return normalize(eye - p);
    }
    return select(n, -n, dot(n, eye - p) < 0.0) / len;
}

// The hard experiment's unjittered origin (`--rthard=centre`): where the eye's ray through the
// pixel's CENTRE in the clean (unjittered) frame meets the plane of the surface the depth holds
// at `p` (normal `n`). The depth is the jittered sample's; this frame's clean uv of a point is its
// jittered uv less `g.taa.xy` (pt_shadow `resolve`, common.wgsl's velocity), so the clean
// centre is the jittered uv `centre + g.taa.xy`. Grazing, or more than a few pixels' footprint
// off `p` (a silhouette), it keeps `p`.
fn centre_point(px: vec2u, p: vec3f, n: vec3f, eye: vec3f) -> vec3f {
    let uv = (vec2f(px) + 0.5) * g.viewport.zw + g.taa.xy;
    let p4 = g.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
    let dir = normalize(p4.xyz / p4.w - eye);
    let den = dot(dir, n);
    if (abs(den) < 1e-3) {
        return p;
    }
    let q = eye + dir * (dot(p - eye, n) / den);
    let px_m = distance(p, eye) * 2.0 * g.viewport.w;
    return select(p, q, distance(q, p) < 4.0 * px_m + 1e-3);
}

// THE SPLIT SHADOW (`--rtsplit=`, ls_rt frame.rs `Split`, 2026-12-11): the hard ray asks the
// SOLIDS alone (`rt.split_mask`, ls_rt masks.rs SOLID_SHADOW_RAY: the foliage casts through the
// cascades, which every lit shader takes the darker of; common.wgsl `sun_shadow`). The texel keeps
// x the answer, y the point's distance, z the blocker's distance along the ray (-1: none) and w the
// penumbra's radius in pixels for `penumbra`: how wide the sun's disc (`rt.sun_cone`, its angular
// radius) spreads the blocker's edge at that distance, on this surface, seen from the eye.
// `skip`: no ray where the foliage's cascades already shade the point wholly (the darker is taken,
// so the ray could not change it); the texel says lit.
fn split_trace(id: vec2u, px: vec2u, p: vec3f, n: vec3f, o: vec3f, d: f32) {
    let l = g.sun_dir.xyz;
    if ((rt.flags & RT_FRAME_SHADOW_SPLIT_SKIP) != 0u && g.shadow.w > SHADOW_SPLIT - 0.5 && cascade_shadow(p, n) <= 0.0) {
        textureStore(shadow_out, id, vec4f(1.0, d, -1.0, 0.0));
        return;
    }
    let t = rt_blocker(o, l, 0.0, rt.shadow_tmax, rt.split_mask, RT_RAY_SOLID_SHADOW);
    var r = 0.0;
    if (t >= 0.0) {
        // One pixel's angle, between the eye's rays through this pixel and the next.
        let ndc = vec2f((f32(px.x) + 0.5) * g.viewport.z * 2.0 - 1.0, 1.0 - (f32(px.y) + 0.5) * g.viewport.w * 2.0);
        let angle = length(eye_ray(ndc + vec2f(2.0 * g.viewport.z, 0.0)) - eye_ray(ndc));
        let v = normalize(g.cam_pos.xyz - p);
        // The penumbra on the surface (half its width: t times the disc's angular radius, spread by
        // the sun's slant on it) over one pixel's footprint there (spread by the eye's slant).
        let half_m = t * rt.sun_cone / max(dot(n, l), PENUMBRA_SLANT_MIN);
        let px_m = d * angle / max(abs(dot(n, v)), PENUMBRA_SLANT_MIN);
        r = min(half_m / px_m, PENUMBRA_MAX_PX);
    }
    textureStore(shadow_out, id, vec4f(select(1.0, 0.0, t >= 0.0), d, t, r));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let lo = textureDimensions(shadow_out);
    if (id.x >= lo.x || id.y >= lo.y) {
        return;
    }
    let px = walk_pixel(id.xy, lo);
    let dz = textureLoad(depth_tex, vec2i(px), 0);
    if (dz <= 0.0) {
        // Reverse-Z: 0 is the sky. Lit, and no surface to match.
        textureStore(shadow_out, id.xy, vec4f(1.0, -1.0, 0.0, 0.0));
        return;
    }
    let p = depth_point(px, dz);
    let eye = g.cam_pos.xyz;
    let d = distance(p, eye);
    let l = g.sun_dir.xyz;
    let n = depth_normal(px, p, eye);
    if ((rt.flags & RT_FRAME_SHADOW_HARD) != 0u) {
        // THE HARD EXPERIMENT (`--rthard=`, ls_rt frame.rs `Hard`): the full scale, one query at
        // the sun's centre, and the raw answer is what the lit shaders read (rt/shadow.rs runs
        // this pass alone, into their texture): no history, no filter, the TAA the only mean.
        // z keeps the blocker's distance along the ray (-1: none) for a penumbra filter.
        var q = p;
        if ((rt.flags & RT_FRAME_SHADOW_CENTRE) != 0u) {
            q = centre_point(px, p, n, eye);
        }
        let dq = distance(q, eye);
        let o = q + n * rt.pull_base + l * (rt.pull_sun + rt.pull_per_m * dq);
        if ((rt.flags & RT_FRAME_SHADOW_SPLIT) != 0u) {
            split_trace(id.xy, px, p, n, o, d);
            return;
        }
        let t = rt_blocker(o, l, 0.0, rt.shadow_tmax, rt.shadow_mask, RT_RAY_SHADOW);
        // `filtered`: z is the filter's strength (full) in place of the blocker's distance.
        let z = select(t, 1.0, (rt.flags & RT_FRAME_SHADOW_HARD_FILTER) != 0u);
        textureStore(shadow_out, id.xy, vec4f(select(1.0, 0.0, t >= 0.0), d, z, 1.0));
        return;
    }
    let o = p + n * rt.pull_base + l * (rt.pull_sun + rt.pull_per_m * d);
    var s = rt_seed(id.xy, rt.frame);
    let u = vec2f(rt_rnd(&s), rt_rnd(&s));
    let vis = select(0.0, 1.0, rt_sun_visible(o, l, rt.sun_cone, u, rt.shadow_mask));
    textureStore(shadow_out, id.xy, vec4f(vis, d, 0.0, 0.0));
}

// The surface-match weight the upsample uses (common.wgsl `traced_shadow`): a texel one band
// away weighs a quarter.
fn same_surface(a: f32, b: f32, band: f32) -> f32 {
    return exp2(-2.0 * abs(a - b) / band);
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) id: vec3u) {
    let lo = textureDimensions(shadow_out);
    if (id.x >= lo.x || id.y >= lo.y) {
        return;
    }
    let raw = textureLoad(shadow_raw, vec2i(id.xy), 0);
    let vis = raw.x;
    let d = raw.y;
    if (d <= 0.0) {
        textureStore(shadow_out, id.xy, vec4f(1.0, -1.0, 1.0, 0.0));
        return;
    }
    let band = rt.match_rel * d + rt.match_abs;

    // This frame's neighbourhood on the same surface: the mean and deviation of the 3 x 3 raw
    // answers, each weighed by its surface match (a blade's answer does not widen the ground's).
    var m1 = 0.0;
    var m2 = 0.0;
    var mw = 0.0;
    for (var k = 0; k < 9; k++) {
        let q = clamp(vec2i(id.xy) + vec2i(k % 3 - 1, k / 3 - 1), vec2i(0), vec2i(lo) - 1);
        let n = textureLoad(shadow_raw, q, 0);
        if (n.y <= 0.0) { continue; }
        let w = same_surface(n.y, d, band);
        m1 += w * n.x;
        m2 += w * n.x * n.x;
        mw += w;
    }
    m1 /= mw;
    // Nine answers of 0 or 1 are often all alike where the truth is 0.9 (a texel's share of a
    // dappled spot): a box of their deviation alone would shut on 1 in four frames of ten there
    // and pull the history with it, the flicker this pass is for. The floor keeps it open.
    let sigma = sqrt(max(m2 / mw - m1 * m1, 0.0) + SHADOW_CLAMP_FLOOR * SHADOW_CLAMP_FLOOR);
    let box_lo = min(m1 - SHADOW_CLAMP_SIGMA * sigma, vis);
    let box_hi = max(m1 + SHADOW_CLAMP_SIGMA * sigma, vis);

    var out = m1;
    var held = 1.0;
    var moved = 0.0;
    if ((rt.flags & RT_FRAME_TEMPORAL) != 0u) {
        // The point this texel traced, again (the same walk, the same depth), and where it was
        // last frame. The texel's history is its whole area, centred on the texel: it is read at
        // the texel's centre moved by the point's motion (unjittered both ends), so a still view
        // reads its own texel exactly and a moving one reads bilinearly between four.
        let px = walk_pixel(id.xy, lo);
        let p = depth_point(px, textureLoad(depth_tex, vec2i(px), 0));
        let c = g.prev_view_proj * vec4f(p, 1.0);
        if (c.w > 0.0) {
            let was_uv = vec2f(c.x, -c.y) / c.w * 0.5 + 0.5;
            let now_uv = (vec2f(px) + 0.5) * g.viewport.zw - g.taa.xy;
            let f = ((vec2f(id.xy) + 0.5) / vec2f(lo) + was_uv - now_uv) * vec2f(lo) - 0.5;
            let b = floor(f);
            let t = f - b;
            let pd = distance(p, g.prev_eye.xyz);
            let pband = rt.match_rel * pd + rt.match_abs;
            var hv = 0.0;
            var hn = 0.0;
            var hw = 0.0;
            for (var k = 0; k < 4; k++) {
                let e = vec2i(k & 1, k >> 1);
                let q = vec2i(b) + e;
                if (any(q < vec2i(0)) || any(q >= vec2i(lo))) { continue; }
                let h = textureLoad(shadow_was, q, 0);
                if (h.y <= 0.0) { continue; }
                let w = select(1.0 - t.x, t.x, e.x == 1) * select(1.0 - t.y, t.y, e.y == 1) * same_surface(h.y, pd, pband);
                hv += w * h.x;
                hn += w * h.w;
                hw += w;
            }
            if (hw > 1e-3) {
                // A partial match (a texel half on this surface, a rim) keeps that share of the
                // count: the new answer weighs more where the history is less sure.
                // A clamp that moved the history (a shadow that left, a leaf the wind moved) also
                // shortens its count, so the rest of it goes in a few frames, not sixteen.
                let h0 = hv / hw;
                let hist = clamp(h0, box_lo, box_hi);
                let kept = max(1.0 - SHADOW_CLAMP_FORGET * abs(hist - h0), 0.0);
                held = min(hn / hw * min(hw, 1.0) * kept + 1.0, SHADOW_HISTORY_MAX);
                moved = length(f - vec2f(id.xy));
                let fresh = mix(m1, vis, clamp((held - 1.0) / SHADOW_SPATIAL_FULL, 0.0, 1.0));
                out = mix(hist, fresh, 1.0 / held);
            }
        }
    }
    // How much the filter may blur this texel: by how far the view moved it (a still view's
    // history is already its area's mean) or how short its history is.
    let blur = max(clamp(moved / SHADOW_FILTER_MOVE, 0.0, 1.0), clamp(1.0 - (held - 1.0) / SHADOW_FILTER_HELD, 0.0, 1.0));
    textureStore(shadow_out, id.xy, vec4f(out, d, blur, held));
}

// The filter (2026-12-10, RENDERING.CLAUDE.md): two a-trous passes of a 3 x 3 B-spline over the
// resolved texels, steps 1 and 2, each neighbour weighed by its surface match and by the centre's
// `blur` (z). Its input is binding 3, its output binding 0; the history keeps the unfiltered mean.
fn filter_at(id: vec2u, step: i32) {
    let lo = textureDimensions(shadow_out);
    if (id.x >= lo.x || id.y >= lo.y) {
        return;
    }
    let c = textureLoad(shadow_raw, vec2i(id.xy), 0);
    if (c.y <= 0.0 || c.z <= 0.0) {
        textureStore(shadow_out, id.xy, c);
        return;
    }
    let band = SHADOW_FILTER_MATCH_REL * c.y + SHADOW_FILTER_MATCH_ABS;
    var sum = c.x * 0.25;
    var ws = 0.25;
    for (var k = 0; k < 9; k++) {
        if (k == 4) { continue; }
        let o = vec2i(k % 3 - 1, k / 3 - 1);
        let q = vec2i(id.xy) + o * step;
        if (any(q < vec2i(0)) || any(q >= vec2i(lo))) { continue; }
        let n = textureLoad(shadow_raw, q, 0);
        if (n.y <= 0.0) { continue; }
        let w = select(0.25, 0.5, o.x == 0) * select(0.25, 0.5, o.y == 0) * same_surface(n.y, c.y, band) * c.z;
        sum += w * n.x;
        ws += w;
    }
    textureStore(shadow_out, id.xy, vec4f(sum / ws, c.y, c.z, c.w));
}

@compute @workgroup_size(8, 8)
fn filter_1(@builtin(global_invocation_id) id: vec3u) {
    filter_at(id.xy, 1);
}

@compute @workgroup_size(8, 8)
fn filter_2(@builtin(global_invocation_id) id: vec3u) {
    filter_at(id.xy, 2);
}

// A Vogel disc's k-th of `n` taps (the golden angle; fixed, no per-pixel turn: a turn is noise the
// TAA would have to hide while walking).
fn vogel(k: i32, n: i32) -> vec2f {
    let a = f32(k) * 2.39996323;
    return vec2f(cos(a), sin(a)) * sqrt((f32(k) + 0.5) / f32(n));
}

// THE SPLIT SHADOW'S PENUMBRA (`--rtsplit=filtered`, 2026-12-11): a blocker-distance filter over the
// hard answers, history-free. It looks PENUMBRA_MAX_PX round the texel for shadowed texels on the
// same surface and takes their mean radius (w, from the blocker's distance: `split_trace`), then
// averages the answers on the same surface within that radius. A contact shadow (a wall's foot, a
// boulder's seat: radius under PENUMBRA_SHARP_PX) stays hard; a far eave's spreads. Input binding 3
// (the raw answers), output binding 0, as the a-trous passes.
@compute @workgroup_size(8, 8)
fn penumbra(@builtin(global_invocation_id) id: vec3u) {
    let lo = textureDimensions(shadow_out);
    if (id.x >= lo.x || id.y >= lo.y) {
        return;
    }
    let c = textureLoad(shadow_raw, vec2i(id.xy), 0);
    if (c.y <= 0.0) {
        textureStore(shadow_out, id.xy, c);
        return;
    }
    let band = SHADOW_FILTER_MATCH_REL * c.y + SHADOW_FILTER_MATCH_ABS;
    var rs = select(0.0, c.w, c.x < 0.5);
    var rn = select(0.0, 1.0, c.x < 0.5);
    for (var k = 0; k < PENUMBRA_TAPS; k++) {
        let q = vec2i(id.xy) + vec2i(round(vogel(k, PENUMBRA_TAPS) * PENUMBRA_MAX_PX));
        if (any(q < vec2i(0)) || any(q >= vec2i(lo))) { continue; }
        let n = textureLoad(shadow_raw, q, 0);
        if (n.y <= 0.0 || n.x >= 0.5) { continue; }
        let w = same_surface(n.y, c.y, band);
        rs += w * n.w;
        rn += w;
    }
    let r = rs / max(rn, 1e-4);
    if (rn < 1e-3 || r < PENUMBRA_SHARP_PX) {
        textureStore(shadow_out, id.xy, c);
        return;
    }
    var sum = c.x;
    var ws = 1.0;
    for (var k = 0; k < PENUMBRA_TAPS; k++) {
        let q = vec2i(id.xy) + vec2i(round(vogel(k, PENUMBRA_TAPS) * r));
        if (any(q < vec2i(0)) || any(q >= vec2i(lo))) { continue; }
        let n = textureLoad(shadow_raw, q, 0);
        if (n.y <= 0.0) { continue; }
        let w = same_surface(n.y, c.y, band);
        sum += w * n.x;
        ws += w;
    }
    textureStore(shadow_out, id.xy, vec4f(sum / ws, c.y, c.z, c.w));
}
