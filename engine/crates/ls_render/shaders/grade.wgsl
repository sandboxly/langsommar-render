// ls_grade.gdshaderinc: a hue turn about the grey axis and a saturation, luminance kept. ONE
// definition (phase 73): the ground (ground.wgsl), the plants (flora.wgsl) and the tracer's hit
// surface (pt_surface.wgsl) grade with it, so a traced albedo cannot drift from the raster's.
// Until phase 73 terrain.wgsl and flora.wgsl each carried a copy.

const LUMA = vec3f(0.2126, 0.7152, 0.0722);

fn grade(c: vec3f, hue: f32, sat: f32) -> vec3f {
    let k = vec3f(0.57735027);
    let l0 = dot(c, LUMA);
    let cs = cos(hue);
    let sn = sin(hue);
    var r = c * cs + cross(k, c) * sn + k * dot(k, c) * (1.0 - cs);
    let l1 = dot(r, LUMA);
    r = max(vec3f(l1) + (r - vec3f(l1)) * sat, vec3f(0.0));
    return r * (l0 / max(dot(r, LUMA), 1e-6));
}
