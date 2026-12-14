// THE OCCLUDERS' DEPTH PYRAMID (hiz.rs): each texel the FARTHEST depth (reverse-Z: the least) of
// the depth texels under it, level 0 at half the frame. Built from the terrain's and the
// building's depth alone, before the camera's plants are culled against it (flora_cull.wgsl
// `occluded`).

@group(0) @binding(0) var depth_in: texture_depth_2d;
@group(0) @binding(1) var dst0: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var dst: texture_storage_2d<r32float, write>;

// Level 0: two by two of the frame's depth (an odd edge's missing column or row is its own).
@compute @workgroup_size(8, 8)
fn from_depth(@builtin(global_invocation_id) id: vec3u) {
    let s = textureDimensions(dst0);
    if (id.x >= s.x || id.y >= s.y) {
        return;
    }
    let ds = vec2i(textureDimensions(depth_in)) - 1;
    let b = vec2i(id.xy) * 2;
    let a = textureLoad(depth_in, min(b, ds), 0);
    let c = textureLoad(depth_in, min(b + vec2i(1, 0), ds), 0);
    let d = textureLoad(depth_in, min(b + vec2i(0, 1), ds), 0);
    let e = textureLoad(depth_in, min(b + vec2i(1, 1), ds), 0);
    textureStore(dst0, vec2i(id.xy), vec4f(min(min(a, c), min(d, e)), 0.0, 0.0, 0.0));
}

// Every further level: two by two of the one below. A level is half the one below rounded DOWN
// (as a mip chain is sized), so the last texel of a row or column also takes the odd one left
// over, or the far depth there would be lost and a plant at the frame's edge culled wrongly.
@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3u) {
    let s = textureDimensions(dst);
    if (id.x >= s.x || id.y >= s.y) {
        return;
    }
    let ss = vec2i(textureDimensions(src)) - 1;
    let b = vec2i(id.xy) * 2;
    let e = vec2i(select(1, 2, id.x == s.x - 1u), select(1, 2, id.y == s.y - 1u));
    var m = 1e9;
    for (var y = 0; y <= e.y; y++) {
        for (var x = 0; x <= e.x; x++) {
            m = min(m, textureLoad(src, min(b + vec2i(x, y), ss), 0).r);
        }
    }
    textureStore(dst, vec2i(id.xy), vec4f(m, 0.0, 0.0, 0.0));
}
