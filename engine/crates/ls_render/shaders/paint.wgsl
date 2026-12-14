// THE PAINT's look over wood (ls_build kit/coat.rs; BUILDMODE.CLAUDE.md "Paint"), one function
// for the two that draw it: the raster (building.wgsl `fs`) and the traced hit (pt_surface.wgsl
// `rt_board_albedo`, the hybrid's reflections). Self-contained: each includes it once.

// How much of the board's tint and of the grain's light and dark show through the coat, the
// mip its grain is measured against, its roughness dry.
const PAINT_TINT = 0.5;
const PAINT_GRAIN = 0.35;
const PAINT_MEAN_MIP = 6.0;
const PAINT_ROUGH = 0.55;
const PAINT_LUM = vec3f(0.2126, 0.7152, 0.0722);

// THE MOTTLE (2026-12-07, the user: "a mottled Larssonian palette"; the softened colours are
// ls_game paint.rs `soften`): a hand-mixed linseed coat, brushed on, is never one flat colour.
// It lies cloudy: a patch a shade lighter, one denser, and where it went on thin it reads chalkier
// and greyer. Two octaves of value noise in metres (PAINT_MOTTLE_M blotches over a finer
// PAINT_MOTTLE_FINE_M grain) move its lightness by PAINT_MOTTLE_L and grey it by up to
// PAINT_MOTTLE_GREY. `p` is a place that moves with the wood: the world for what stands (the same
// for a member being brushed and its merged chunk, so a coat does not jump when it dries), the
// leaf's own space for a door (it swings) and the model's for furniture.
// (First 0.35 m / 0.08 m, 7 % and 16 %, then 13 % and 30 %: both lost under the grain and the
// battens on a sunlit wall; 90 % showed the blotches were there, probe 2026-12-07. Then 22 % and
// 35 % grey, visible; the user, the same day: "When I said colors should be mottled, I think I used
// the wrong term. The finish should be fairly even. But the tones need to be not so saturated". So
// the coat is EVEN: a whisper of lightness left, as a brushed coat is never a print, and no greying,
// which had also lowered the coats' saturation on average: the tones' calm is the palette's job,
// paint.rs `soften`, not a cloud's.)
const PAINT_MOTTLE_M = 0.5;
const PAINT_MOTTLE_FINE_M = 0.12;
const PAINT_MOTTLE_L = 0.04;
const PAINT_MOTTLE_GREY = 0.0;

fn paint_hash3(p: vec3f) -> f32 {
    return fract(sin(dot(p, vec3f(127.1, 311.7, 74.7))) * 43758.5453);
}

fn paint_noise(p: vec3f) -> f32 {
    let c = floor(p);
    let f = p - c;
    let u = f * f * (3.0 - 2.0 * f);
    let x00 = mix(paint_hash3(c), paint_hash3(c + vec3f(1.0, 0.0, 0.0)), u.x);
    let x10 = mix(paint_hash3(c + vec3f(0.0, 1.0, 0.0)), paint_hash3(c + vec3f(1.0, 1.0, 0.0)), u.x);
    let x01 = mix(paint_hash3(c + vec3f(0.0, 0.0, 1.0)), paint_hash3(c + vec3f(1.0, 0.0, 1.0)), u.x);
    let x11 = mix(paint_hash3(c + vec3f(0.0, 1.0, 1.0)), paint_hash3(c + vec3f(1.0, 1.0, 1.0)), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn paint_mottle(coat: vec3f, p: vec3f) -> vec3f {
    let shade = 0.65 * paint_noise(p / PAINT_MOTTLE_M) + 0.35 * paint_noise(p / PAINT_MOTTLE_FINE_M + 17.0);
    let thin = paint_noise(p / PAINT_MOTTLE_M + 41.0);
    let lit = coat * (1.0 + PAINT_MOTTLE_L * (2.0 * shade - 1.0));
    return mix(lit, vec3f(dot(lit, PAINT_LUM)), PAINT_MOTTLE_GREY * smoothstep(0.35, 0.85, thin));
}

// The paint's albedo over wood whose texel is `tex` (its mip's mean `mean`) and tint `tint`, at the
// place `p` (the mottle's, above).
fn paint_albedo(coat: vec3f, tex: vec3f, mean: vec3f, tint: vec3f, p: vec3f) -> vec3f {
    let grain = clamp(dot(tex, PAINT_LUM) / max(dot(mean, PAINT_LUM), 1e-3), 0.6, 1.4);
    return paint_mottle(coat, p) * mix(1.0, grain, PAINT_GRAIN) * mix(vec3f(1.0), tint, PAINT_TINT);
}

// Fresh paint: glossier and a shade deeper than dry, until it dries (ls_build stroke.rs DRY_S).
const PAINT_FRESH_ROUGH = 0.12;
const PAINT_FRESH_DARK = 0.88;
// The bristles' columns (m) and how ragged they leave the stroke's edge (m); the seam between
// two bands wanders this far (m) so it never reads as a ruled line.
const PAINT_BRISTLE_M = 0.006;
const PAINT_BRISTLE_RAG = 0.05;
const PAINT_SEAM_WANDER = 0.03;

fn paint_hash1(x: f32) -> f32 {
    return fract(sin(x * 127.1 + 311.7) * 43758.5453);
}

// THE BRUSH'S SWEEP at the point `p` of the stroke's plane (ls_build stroke.rs `Stroke`, whose
// `brush` moves the brush model by the same numbers): `area` x0, x1, y0, y1; `bands` of
// `band_s` seconds, the first down, then up, then down, each carried `overshoot` past its end;
// `t` seconds since it began. Gives (how much of the new coat covers p, how wet it is).
fn paint_sweep(p: vec2f, area: vec4f, bands: f32, band_s: f32, overshoot: f32, dry: f32, t: f32) -> vec2f {
    let n = max(bands, 1.0);
    let w = (area.y - area.x) / n;
    let xw = p.x + PAINT_SEAM_WANDER * sin(p.y * 9.0 + floor((p.x - area.x) / w) * 1.7);
    let k = clamp(floor((xw - area.x) / w), 0.0, n - 1.0);
    let len = max(area.w - area.z, 0.05);
    let v = clamp((p.y - area.z) / len, 0.0, 1.0);
    let along = select(1.0 - v, v, (u32(k) & 1u) == 1u);
    let rag = ((paint_hash1(floor(p.x / PAINT_BRISTLE_M)) - 0.5) + 0.6 * (paint_hash1(floor(p.x / (PAINT_BRISTLE_M * 5.0)) + 7.0) - 0.5)) * PAINT_BRISTLE_RAG / len;
    let reach = (t - k * band_s) / band_s * (1.0 + overshoot);
    let cover = smoothstep(-0.01, 0.01, reach - along + rag);
    let passed = k * band_s + clamp(along - rag, 0.0, 1.0) / (1.0 + overshoot) * band_s;
    let wet = cover * (1.0 - smoothstep(0.0, dry, t - passed));
    return vec2f(cover, wet);
}
