// THE RAIN CHAIN'S SWAY (2026-12-03, the user: "The sway would be awesome"). A chain hanging from a
// gutter's spout (ls_build gutters.rs `CHAIN_HANG`) swings as a pendulum in the weather's wind:
// a lean downwind breathing with a slow gust, and a swing about it at a hung chain's period, with
// a little across the wind. A swing starts at the top and runs down the chain at CHAIN_WAVE_C
// (a chain is no rod: it bends as it goes). The kit marks the chain's vertices (kit/gutter.rs
// `chain`): uv2.x CHAIN_TAG, uv2.y -(1 + s), s metres under the rod. Each chain's phase is where
// it hangs (continuous, so a chain's own links agree). THE CPU HAS ITS TWIN, drops.rs
// `chain_sway`, for the water running down it: change both together.
const CHAIN_TAG = -100.0;
const CHAIN_WIND_DIR = vec2f(0.82, 0.57);   // wind.wgsl TREE_WIND_DIR
const CHAIN_LEAN = 0.03;                    // rad a unit of wind scale (storm 1.5: ~2.6 degrees)
const CHAIN_OSC = 0.015;                    // the swing's, rad a unit of wind scale
// The most it strays (m), approached softly (tanh): a chain's foot in a barrel never reaches its
// staves (0.26 m in, a link's 15 mm half width), however long the chain or hard the wind. At
// 0.06 / 0.025 and no cap a storm swung a 2.3 m chain's foot 0.3 m: through the staves.
const CHAIN_MAX = 0.14;
const CHAIN_CROSS = 0.6;                    // the swing across the wind, of the swing along it
const CHAIN_PERIOD = vec2f(2.8, 2.3);       // s: along and across (a 2-2.5 m hung chain's)
const CHAIN_GUST_RATE = 0.31;               // rad/s
const CHAIN_WAVE_C = 4.0;                   // m/s down the chain
const CHAIN_PHASE_K = vec2f(0.37, 0.53);    // rad a metre of where it hangs

// The offset of a chain's vertex at rest at `rest` (world), tagged `uv2`, at the wind clock `wc`
// and the weather's wind scale `scale` (0.25 calm .. 1.5 storm). Nothing for anything else.
fn chain_sway(rest: vec3f, uv2: vec2f, wc: f32, scale: f32) -> vec3f {
    if (uv2.x > CHAIN_TAG * 0.5) { return vec3f(0.0); }
    let s = max(-uv2.y - 1.0, 0.0);
    let ph = dot(rest.xz, CHAIN_PHASE_K);
    let t = wc - s / CHAIN_WAVE_C;
    let tau = 6.2831853;
    let gust = 0.6 + 0.4 * sin(CHAIN_GUST_RATE * t + 0.5 * ph);
    let along = scale * (CHAIN_LEAN * gust + CHAIN_OSC * sin(tau / CHAIN_PERIOD.x * t + ph));
    let across = scale * CHAIN_OSC * CHAIN_CROSS * sin(tau / CHAIN_PERIOD.y * t + 1.7 * ph);
    let d = normalize(CHAIN_WIND_DIR);
    let raw = (d * along + vec2f(-d.y, d.x) * across) * s;
    let len = length(raw);
    let off = raw * (CHAIN_MAX * tanh(len / CHAIN_MAX) / max(len, 1e-6));
    return vec3f(off.x, 0.0, off.y);
}
