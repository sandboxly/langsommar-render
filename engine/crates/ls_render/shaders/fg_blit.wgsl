// FRAME GENERATION, a present (phase 85, 105; renderer.rs `fg_show`): the generated frame or the real
// one, as the post pass left it, copied into the window's image before the interface is drawn
// over it. A draw, not a texture copy: the window's image takes no copies on every backend, and
// its format may be the other byte order of the frame's.

@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) frag: vec4f) -> @location(0) vec4f {
    let s = vec2i(textureDimensions(src));
    return vec4f(textureLoad(src, clamp(vec2i(frag.xy), vec2i(0), s - 1), 0).rgb, 1.0);
}
