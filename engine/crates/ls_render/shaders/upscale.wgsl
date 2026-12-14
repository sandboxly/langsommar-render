//#include "common.wgsl"

// The temporal upscaler: taa.wgsl's resolve run at the OUTPUT size (the upscaling option,
// pausemenu.gd's FSR 2 presets). The world is drawn smaller, through a projection jittered a
// sub-pixel a frame over a longer sequence (renderer.rs: 8 x (output/render)^2 offsets, so every
// output pixel is visited); each output pixel takes the frame's samples nearest its own centre,
// weighted by how near they fell, into a history kept at the output size.
//
// What is taa.wgsl's, unchanged in intent: the frame clamped to display range, the clip box in
// YCoCg of the square root, box and blend by speed, the ragged slack, the history's alpha
// carrying speed, the nearest depth's motion, Catmull-Rom on the history.
//
// What is new, phase 21's list for "a temporal upscaler":
//   * the history is at the output size and the grade reads it 1:1;
//   * this frame's colour at an output pixel is a Gaussian over the 3x3 render pixels round it,
//     by each sample's JITTERED distance to the output pixel's centre in OUTPUT pixels, and the
//     blend is scaled by how much weight landed (a frame whose samples all fell far off says
//     little about this pixel; the history keeps it);
//   * a second, wider Gaussian (in render pixels) stands in where there is no history and is
//     what a fast-moving pixel leans on;
//   * depth and velocity are read at the render size by nearest depth, as before; motion is in
//     screen UV, which both sizes share.
// A reactive mask, since 2026-12-11, for the rain only (common.wgsl VELOCITY_REACTIVE); the embers
// and the water's glitter still have none.

@group(1) @binding(0) var cur_tex: texture_2d<f32>;
@group(1) @binding(1) var hist_tex: texture_2d<f32>;
@group(1) @binding(2) var vel_tex: texture_2d<f32>;
@group(1) @binding(3) var depth_tex: texture_depth_2d;
@group(1) @binding(4) var samp: sampler;

const BLEND = 0.1;
const BLEND_MOVE = 0.4;
const MOVE_PX = 4.0;
const CLIP_STILL = 2.0;
const CLIP_MOVE = 1.0;
const STILL_SLACK = 0.1;
const RAGGED = vec2f(0.02, 0.08);
// NO SLACK UNDER A LIGHTNING FLASH (2026-11-23, the storm port). The flash lights the whole
// frame in one frame and fades over the next twenty; everywhere else the box clips the dark
// history to the bright frame at once, but where the slack holds it, it lingers: the lake bed's
// ridges under the water (the sheet does not write depth, so the 3x3 sees the bed's silhouettes)
// drew as dark contour lines across a flashing lake, and every crown's rim as a dark halo. The
// slack is gone while the flash term (`g.weather.w`, daylight.rs's `lightning`) is above this.
const FLASH_NO_SLACK = vec2f(0.0, 0.01);
// The sharp kernel's width, in output pixels: a sample half an output pixel off weighs 0.42.
// PHASE 97 (the user: "contrast of the ground textures is quite washed out", jupiter at
// "quality"): 0.47 until then. At 0.667 the ground's fine contrast (luma high-pass, sigma 2 px)
// kept 67-70 % of native's still, 56-62 % walking (Godot's FSR 2 keeps ~92 %). Measured at
// meadow, pine floor and sand, quality + RCAS medium: 0.38 with the frame's own estimate (below)
// +15-17 % still; 0.30 and 0.25 kept LESS (fewer samples weigh, the history smooths), with less
// shimmer (0.28 / 0.21 levels a frame against 0.44); 0.38's 0.39.
const SIGMA_OUT = 0.38;
// Moving, the soft image's share where no sample fell near (`aim`): 1 until phase 97, which
// leaned the walking ground on a 0.9-output-pixel blur; at a half, walking keeps +10 % of its
// fine contrast with no ghost or speckle seen in a pan or a strafe (docs/rust-engine.md, phase 97).
const SOFT_MOVE = 0.5;
// The soft kernel's, in render pixels: a spatial upsample with no ringing.
const SIGMA_RENDER = 0.6;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    return fullscreen(vi);
}

fn to_ycocg(c: vec3f) -> vec3f {
    return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

fn from_ycocg(c: vec3f) -> vec3f {
    return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn cur(p: vec2i) -> vec3f {
    let size = vec2i(g.viewport.xy);
    return clamp(textureLoad(cur_tex, clamp(p, vec2i(0), size - vec2i(1)), 0).rgb, vec3f(0.0), vec3f(1.0));
}

// taa.wgsl's Catmull-Rom, over the history at the OUTPUT size.
fn history(uv: vec2f) -> vec4f {
    let size = g.output.xy;
    let pos = uv * size;
    let c = floor(pos - 0.5) + 0.5;
    let f = pos - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (c - 1.0) * g.output.zw;
    let t12 = (c + w2 / w12) * g.output.zw;
    let t3 = (c + 2.0) * g.output.zw;
    var sum = vec4f(0.0);
    sum += vec4f(textureSampleLevel(hist_tex, samp, vec2f(t12.x, t0.y), 0.0).rgb, 1.0) * (w12.x * w0.y);
    sum += vec4f(textureSampleLevel(hist_tex, samp, vec2f(t0.x, t12.y), 0.0).rgb, 1.0) * (w0.x * w12.y);
    let mid = textureSampleLevel(hist_tex, samp, vec2f(t12.x, t12.y), 0.0);
    sum += vec4f(mid.rgb, 1.0) * (w12.x * w12.y);
    sum += vec4f(textureSampleLevel(hist_tex, samp, vec2f(t3.x, t12.y), 0.0).rgb, 1.0) * (w3.x * w12.y);
    sum += vec4f(textureSampleLevel(hist_tex, samp, vec2f(t12.x, t3.y), 0.0).rgb, 1.0) * (w12.x * w3.y);
    return vec4f(max(sum.rgb / sum.a, vec3f(0.0)), mid.a);
}

// Whether the rain marked this pixel or one beside it (a streak is a pixel or two wide, and
// jitters across its neighbours from frame to frame).
fn reactive_near(p: vec2i) -> bool {
    let size = vec2i(g.viewport.xy);
    var any = false;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(p + vec2i(x, y), vec2i(0), size - vec2i(1));
            any = any || velocity_reactive(textureLoad(vel_tex, q, 0).xy);
        }
    }
    return any;
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let size = vec2i(g.viewport.xy);
    let ouv = frag.xy * g.output.zw;
    // Where the output pixel's centre falls among the render pixels' samples: the sample of
    // render pixel q lies at unjittered UV (q + 0.5) / render - jitter (common.wgsl `velocity`).
    let rp = (ouv + g.taa.xy) * g.viewport.xy - 0.5;
    let base = vec2i(floor(rp + 0.5));
    let out_per_render = g.output.x * g.viewport.z;

    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);
    var sharp = vec3f(0.0);
    var sharp_w = 0.0;
    var soft = vec3f(0.0);
    var soft_w = 0.0;
    var near_d = -1.0;
    var far_d = 2.0;
    var near_p = base;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(base + vec2i(x, y), vec2i(0), size - vec2i(1));
            let lin = cur(q);
            let c = to_ycocg(sqrt(lin));
            m1 += c;
            m2 += c * c;
            let off = vec2f(q) - rp;
            let d_out = off * out_per_render;
            let ws = exp(-dot(d_out, d_out) / (2.0 * SIGMA_OUT * SIGMA_OUT));
            sharp += lin * ws;
            sharp_w += ws;
            let wr = exp(-dot(off, off) / (2.0 * SIGMA_RENDER * SIGMA_RENDER));
            soft += lin * wr;
            soft_w += wr;
            let d = textureLoad(depth_tex, q, 0);
            far_d = min(far_d, d);
            if (d > near_d) {
                near_d = d;
                near_p = q;
            }
        }
    }
    let soft_c = soft / max(soft_w, 1e-5);
    // How much this frame says about this exact pixel: 1 when a sample fell on its centre.
    let say = clamp(sharp_w, 0.0, 1.0);
    // Phase 97: the frame's sharp estimate whenever any sample weighs at all (the blend's
    // alpha below already scales by `say`). Until then `now` leaned on the soft image by
    // 1 - say, so every frame put a 0.9-output-pixel blur into the still picture's history.
    let now = select(soft_c, sharp / max(sharp_w, 1e-5), sharp_w > 1e-3);
    let this_frame = vec4f(soft_c, 1.0);
    if (g.taa.w < 0.5) { return this_frame; }

    var motion = textureLoad(vel_tex, near_p, 0).xy;
    // The rain's mark (common.wgsl VELOCITY_REACTIVE) on any of the nine: this pixel moves.
    let react = reactive_near(near_p);
    if (motion.x > VELOCITY_NONE * 0.5 || velocity_reactive(motion)) {
        let uv_n = (vec2f(near_p) + 0.5) * g.viewport.zw;
        let was = g.reproject * vec4f(uv_n.x * 2.0 - 1.0, 1.0 - uv_n.y * 2.0, near_d, 1.0);
        motion = vec2f(was.x, -was.y) / was.w * 0.5 + 0.5 - (uv_n - g.taa.xy);
    }
    let uv = ouv + motion;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return this_frame; }

    let h = history(uv);
    let own = max(clamp(length(motion * g.output.xy) / MOVE_PX, 0.0, 1.0), select(0.0, 1.0, react));
    let moving = max(own, clamp(h.a, 0.0, 1.0));
    var hist = to_ycocg(sqrt(h.rgb));
    let mean = m1 / 9.0;
    let ragged = smoothstep(RAGGED.x, RAGGED.y, (near_d - far_d) / max(near_d, 1e-7));
    let dev = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0))) * mix(CLIP_STILL, CLIP_MOVE, moving) + STILL_SLACK * (1.0 - moving) * (1.0 - moving) * ragged
        * (1.0 - smoothstep(FLASH_NO_SLACK.x, FLASH_NO_SLACK.y, g.weather.w));
    let off = hist - mean;
    let over = abs(off) / max(dev, vec3f(1e-5));
    let worst = max(over.x, max(over.y, over.z));
    if (worst > 1.0) { hist = mean + off / worst; }

    let was = max(from_ycocg(hist), vec3f(0.0));
    // Still, a frame adds what landed on this pixel; moving, the soft image carries it.
    let aim = mix(now, soft_c, moving * (1.0 - say) * SOFT_MOVE);
    let alpha = mix(BLEND * say, BLEND_MOVE, moving);
    return vec4f(mix(was * was, aim, alpha), own);
}
