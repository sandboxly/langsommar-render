// The profiler overlay and any other screen-space text: coloured quads, optionally cut out of
// the font atlas. Positions are pixels from the top left.
struct Screen { size: vec4f }
@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var font: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct V {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) color: vec4f,
}

@vertex
fn vs(@location(0) pos: vec2f, @location(1) uv: vec2f, @location(2) color: vec4f) -> V {
    var o: V;
    o.pos = vec4f(pos.x * screen.size.z * 2.0 - 1.0, 1.0 - pos.y * screen.size.w * 2.0, 0.0, 1.0);
    o.uv = uv;
    o.color = color;
    return o;
}

@fragment
fn fs(i: V) -> @location(0) vec4f {
    let a = textureSampleLevel(font, samp, i.uv, 0.0).r;
    return vec4f(i.color.rgb, i.color.a * a);
}

// Into a raw view of an sRGB target (the ui pass): encode as the hardware would have.
@fragment
fn fs_encode(i: V) -> @location(0) vec4f {
    let a = textureSampleLevel(font, samp, i.uv, 0.0).r;
    let c = i.color.rgb;
    let e = select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
    return vec4f(e, i.color.a * a);
}
