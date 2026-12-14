// The design system's frosted glass (glass.rs, docs/claude/UI.CLAUDE.md "Glass"): the graded
// frame, already read down to half size by the grade itself (a 2x2 box: each half-size pixel's
// centre falls between four of the frame's), read down again to a quarter (`fs_down`: another
// 2x2 box), then a separable Gaussian at the quarter (`fs_blur`, once across, once down). All
// in display-space bytes, as CSS blurs, and as the interface that samples it blends.
struct Blur { dir: vec2f, sigma: f32, _pad: f32 }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var<uniform> blur: Blur;

struct V {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> V {
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: V;
    o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2f(p.x, 1.0 - p.y);
    return o;
}

@fragment
fn fs_down(i: V) -> @location(0) vec4f {
    return vec4f(textureSampleLevel(src, samp, i.uv, 0.0).rgb, 1.0);
}

// Seventeen taps, a texel apart: up to a sigma of about 3.4 texels the kernel's tails are
// under 2 %. A deeper blur (a glass window's, 2026-12-09: 32 reference px, 8 quarter texels at
// 1440p) spreads the same seventeen taps to keep 2.5 sigma inside them: a tap every
// sigma / 3.4 texels, read bilinearly, which at these radii leaves no visible steps. Up to
// 3.4 (the HUD's 10 px everywhere but 4K) the taps stay a texel apart, as before.
@fragment
fn fs_blur(i: V) -> @location(0) vec4f {
    let texel = 1.0 / vec2f(textureDimensions(src));
    let s = max(blur.sigma, 0.3);
    let step = max(1.0, s / 3.4);
    var acc = vec3f(0.0);
    var wsum = 0.0;
    for (var k = -8; k <= 8; k++) {
        let x = f32(k) * step;
        let w = exp(-0.5 * x * x / (s * s));
        acc += textureSampleLevel(src, samp, i.uv + blur.dir * texel * x, 0.0).rgb * w;
        wsum += w;
    }
    return vec4f(acc / wsum, 1.0);
}
