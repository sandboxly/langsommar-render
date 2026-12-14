// RAIN RINGS ON THE LAKE (phase 68; the user: "raindrops do not disturb the water surface of the
// lake yet"). Godot's water.gdshader has `drop_rings`, two lattices to 32 m, ported as it was
// until now: on a lake seen from the shore it was too faint and too near to read. This is the
// engine's own, in its place:
//
// - Four lattices of cells at different sizes and lifetimes. In each cell a drop falls once a
//   cycle at a spot and a time HASHED from the cell and the cycle (no streams: every frame and
//   every run agree), and only in the share of cells the rain's intensity lets drop.
// - A drop's ring is a short travelling packet (two crests behind the front) that widens and
//   dies out; its slope goes into the water's normal, so the mirror, the Fresnel and the sun's
//   glitter all break up where it passes. NORMAL ONLY (the user): no colour, foam or brightness
//   of its own (a pale crest fleck was tried and taken out); what shows is the sky and the sun
//   it tilts the mirror to. Real seconds, not the wave clock (a ring is not a wave of the
//   lake's: it runs at its own speed whatever the wind does).
// - The nearest 2 x 2 cells of each lattice, not 3 x 3 (ring_layer): 3 x 3 cost 2.1 ms on the
//   Mac at 1440p with the lake filling the view, 2 x 2 about 1.1.
// - Each lattice fades where its ring would be under about a pixel (the pixel's footprint
//   against the ring's width), so the small rings go first and the large ones carry it further.
//   Past them the rain only roughens: water.wgsl widens the unresolved slopes (a lake in rain
//   reads matte far out).

fn ring_hash3(p: vec2f) -> vec3f {
    let q = vec3f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)), dot(p, vec2f(419.2, 371.9)));
    return fract(sin(q) * 43758.5453123);
}

// One lattice at `p` (m): its slope (x, z). `cell` (m), `life` (s), `on`: the share of
// cells that drop this cycle.
fn ring_layer(p: vec2f, cell: f32, life: f32, seed: f32, t: f32, on: f32) -> vec2f {
    // THE NEAREST 2 x 2 CELLS, NOT 3 x 3 (2.25 times fewer): a drop lands in the middle half of
    // its cell and its ring stops at 0.55 of a cell (its packet 0.12 past that), so a ring never
    // reaches a point 0.75 of a cell away, which every cell outside the nearest four is.
    let ci = floor(p / cell - 0.5);
    var acc = vec2f(0.0);
    for (var j = 0; j <= 1; j++) {
        for (var k = 0; k <= 1; k++) {
            let c = ci + vec2f(f32(k), f32(j));
            // The cell's own offset in time, then this cycle's drop: where, and whether at all.
            let tt = t / life + ring_hash3(c + seed).x;
            let cycle = floor(tt);
            let phase = fract(tt);
            let h = ring_hash3(c + seed + cycle * 17.31);
            if (h.z > on) { continue; }
            let centre = (c + 0.25 + h.xy * 0.5) * cell;
            let d = p - centre;
            let r = length(d) + 1e-4;
            let width = 0.06 * cell;
            let x = (r - phase * cell * 0.55) / width;
            // The packet: a front and two crests behind it, gone as the cycle ends.
            let fade = (1.0 - phase) * (1.0 - phase) * smoothstep(0.0, 0.08, phase);
            let env = exp(-0.18 * x * x) * fade * step(x, 2.0);
            let wave = sin(x * 2.2);
            acc += (d / r) * env * wave;
        }
    }
    return acc;
}

// All four lattices at a point of the lake: the slope (x, z), for `rain` 0..1 and a
// pixel's `footprint` (m).
fn rain_rings(p: vec2f, t: f32, rain: f32, footprint: f32) -> vec2f {
    let on = clamp(0.25 + 0.75 * rain, 0.0, 1.0);
    var acc = vec2f(0.0);
    // (cell m, life s, seed, weight)
    let layers = array<vec4f, 4>(vec4f(0.42, 0.75, 3.7, 0.55), vec4f(0.72, 0.95, 11.3, 0.7), vec4f(1.2, 1.2, 23.9, 0.8), vec4f(2.0, 1.5, 41.1, 0.9));
    for (var l = 0; l < 4; l++) {
        let L = layers[l];
        let resolved = 1.0 - smoothstep(0.07 * L.x, 0.21 * L.x, footprint);
        if (resolved > 0.01) {
            acc += ring_layer(p, L.x, L.y, L.z, t, on) * (L.w * resolved);
        }
    }
    return acc;
}
