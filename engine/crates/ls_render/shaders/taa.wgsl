//#include "common.wgsl"

// Temporal antialiasing: the resolve. Every frame is rasterised through a projection moved by
// a sub-pixel (renderer.rs, Halton(2,3), eight offsets); this pass finds where each pixel's
// surface was a frame ago, reads the accumulated image there, pulls it into the range this
// frame's neighbourhood allows, and blends a little of this frame in. What comes out is next
// frame's history and what the grade reads.
//
// It runs where FXAA runs: after the water and the flames, before the grade, at the render
// resolution. The frame is CLAMPED TO DISPLAY RANGE first, as FXAA's taps are: the game's
// tonemapper is linear, so the grade clips at 1 anyway, and an average of clipped samples is
// what a supersampled frame would show. It also means one sample of the sun's glitter or a
// flame's heart weighs 1, not 40, with no tonemap-and-back about the blend. (If a real
// tonemapper or bloom ever reads this image, that has to become a luminance weight.)

@group(1) @binding(0) var cur_tex: texture_2d<f32>;
@group(1) @binding(1) var hist_tex: texture_2d<f32>;
@group(1) @binding(2) var vel_tex: texture_2d<f32>;
@group(1) @binding(3) var depth_tex: texture_depth_2d;
@group(1) @binding(4) var samp: sampler;

// How much of each new frame goes in. 0.1 is nineteen frames of memory: the eight jitter
// offsets are all in it more than twice over. Where the image moves by MOVE_PX pixels a frame
// or more, BLEND_MOVE: the history there has been resampled every frame and has less to say.
const BLEND = 0.1;
const BLEND_MOVE = 0.4;
const MOVE_PX = 4.0;
// The history may sit this many standard deviations of the 3x3 neighbourhood from its mean:
// CLIP_STILL where nothing moves (nothing is uncovered there, and a tight box makes a leaf
// thinner than a pixel flicker as the jitter walks over it), CLIP_MOVE at MOVE_PX and over
// (where a loose box is a trail behind every trunk).
const CLIP_STILL = 2.0;
const CLIP_MOVE = 1.0;
// A crown against the sky still flickered at any number of deviations: on the frames whose
// nine samples all miss a gap smaller than a pixel the spread is NOTHING, and the history
// (which remembers the gap) is cut to the leaf. So where nothing moves and the 3x3's depths
// are ragged (its nearest and farthest differ by RAGGED.x .. RAGGED.y of the nearest: foliage,
// an edge), the box gets this much room on top, in square-root units. NOT on smooth surfaces:
// given everywhere, each ember of a campfire drew a streak up the sand behind it, and so
// would anything else that moves without writing a velocity.
const STILL_SLACK = 0.1;
const RAGGED = vec2f(0.02, 0.08);
// NO SLACK UNDER A LIGHTNING FLASH (2026-11-23, the storm port). The flash lights the whole
// frame in one frame and fades over the next twenty; everywhere else the box clips the dark
// history to the bright frame at once, but where the slack holds it, it lingers: the lake bed's
// ridges under the water (the sheet does not write depth, so the 3x3 sees the bed's silhouettes)
// drew as dark contour lines across a flashing lake, and every crown's rim as a dark halo. The
// slack is gone while the flash term (`g.weather.w`, daylight.rs's `lightning`) is above this.
const FLASH_NO_SLACK = vec2f(0.0, 0.01);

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

// The history through a Catmull-Rom filter: the sixteen texels about `uv` in five bilinear
// reads (the four corners, a few percent of the weight, are dropped). Bilinear alone blurs
// the image a little more every frame the camera moves.
// a: how fast what is in the history was moving (the middle read's; see `fs`).
fn history(uv: vec2f) -> vec4f {
    let size = g.viewport.xy;
    let pos = uv * size;
    let c = floor(pos - 0.5) + 0.5;
    let f = pos - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let t0 = (c - 1.0) * g.viewport.zw;
    let t12 = (c + w2 / w12) * g.viewport.zw;
    let t3 = (c + 2.0) * g.viewport.zw;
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
    let p = vec2i(frag.xy);
    let size = vec2i(g.viewport.xy);

    // This frame's 3x3: its mean and spread (in YCoCg of the square root, which is near enough
    // how the eye spaces brightness: the box is then as tight in a shadow as in the sun),
    // and the nearest of its nine depths. The nearest one's motion is the pixel's: an edge
    // pixel half covered by a branch then follows the branch, not the hill behind it.
    var m1 = vec3f(0.0);
    var m2 = vec3f(0.0);
    var centre = vec3f(0.0);
    var near_d = -1.0;
    var far_d = 2.0;
    var near_p = p;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = clamp(p + vec2i(x, y), vec2i(0), size - vec2i(1));
            let c = to_ycocg(sqrt(cur(q)));
            m1 += c;
            m2 += c * c;
            if (x == 0 && y == 0) { centre = c; }
            let d = textureLoad(depth_tex, q, 0);
            far_d = min(far_d, d);
            if (d > near_d) {   // reverse-Z: nearer is greater
                near_d = d;
                near_p = q;
            }
        }
    }
    let now = from_ycocg(centre);
    // Alone (no history, or none of this place): alpha 1, so the next frame is wary of it.
    let this_frame = vec4f(now * now, 1.0);
    if (g.taa.w < 0.5) { return this_frame; }

    // Where that surface was a frame ago. What moves on its own wrote it (the plants in the
    // wind, the water's sheet); everything else stood still and is reprojected from its depth
    // through both frames' matrices. A sky pixel (depth 0) is a point at infinity: homogeneous
    // all the way, never divided before the matrix.
    var motion = textureLoad(vel_tex, near_p, 0).xy;
    // The rain's mark (common.wgsl VELOCITY_REACTIVE) on any of the nine: this pixel moves.
    let react = reactive_near(near_p);
    if (motion.x > VELOCITY_NONE * 0.5 || velocity_reactive(motion)) {
        let uv_n = (vec2f(near_p) + 0.5) * g.viewport.zw;
        let was = g.reproject * vec4f(uv_n.x * 2.0 - 1.0, 1.0 - uv_n.y * 2.0, near_d, 1.0);
        motion = vec2f(was.x, -was.y) / was.w * 0.5 + 0.5 - (uv_n - g.taa.xy);
    }
    let uv = frag.xy * g.viewport.zw + motion;
    // Off the screen last frame: there is no history of it.
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { return this_frame; }

    // The history, clipped toward this neighbourhood's mean until it is inside the box: what
    // was there a frame ago and is not there now (a trunk the camera has walked past) is cut
    // back to colours that are.
    // How fast this pixel's surface moves, 0..1 — or how fast what the history holds here WAS
    // moving, if that is more. The history's alpha carries it from frame to frame: the
    // ground a falling trunk has just uncovered stands still itself, and judged by that
    // alone it kept the trunk as a ragged trail (seen in `--playtest --shotat=fall`).
    let h = history(uv);
    let own = max(clamp(length(motion * g.viewport.xy) / MOVE_PX, 0.0, 1.0), select(0.0, 1.0, react));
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

    // The blend itself in linear light: half a pixel of leaf over sky is half of each one's light.
    let was = max(from_ycocg(hist), vec3f(0.0));
    return vec4f(mix(was * was, this_frame.rgb, mix(BLEND, BLEND_MOVE, moving)), own);
}
