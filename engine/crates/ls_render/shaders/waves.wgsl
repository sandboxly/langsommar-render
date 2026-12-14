// The wave field. A port of game/shaders/water_surface.gdshaderinc, whose header and
// docs/water.md hold the derivation: directional waves fitted to a 2 m/s lake's spectrum
// (forty-four since 2026-12-09, were sixteen: the far lake read as a few repeating trains; the
// table and the measurement are tools/water/wave_spectrum.py's), domain-warped so no crest runs straight for long, plus three octaves of drifting
// gradient noise for the capillary end. The surface is a SLOPE DISTRIBUTION: what a pixel's
// footprint cannot resolve is not dropped but handed on as slope variance, which widens the
// sun's track and blurs the mirror by the same amount.
//
// The including shader supplies `wave_clock()`: seconds, the water's own.
// Ported: the slopes with their level of detail, and the Hessian (the caustics' lens, phase 60).

const LS_WAVE_N = 44;
const LS_WAVE_T = array<vec4f, 44>(
    vec4f(0.275555, -0.075077, 0.0494555, 1.67384),
    vec4f(0.273863, 0.202660, 0.0414580, 1.82817),
    vec4f(0.405343, 0.029495, 0.0347538, 1.99673),
    vec4f(0.410939, -0.257243, 0.0291337, 2.18083),
    vec4f(0.508996, 0.274587, 0.0244225, 2.38191),
    vec4f(0.678273, -0.126141, 0.0204731, 2.60153),
    vec4f(0.492025, -0.659713, 0.0171624, 2.84140),
    vec4f(0.944856, 0.266601, 0.0143870, 3.10339),
    vec4f(1.356532, -0.772639, 0.0147684, 3.91344),
    vec4f(1.137033, 1.212097, 0.0137431, 4.03781),
    vec4f(1.736055, -0.038305, 0.0130669, 4.12738),
    vec4f(1.106673, -1.480735, 0.0121597, 4.25854),
    vec4f(1.639482, 1.021190, 0.0115614, 4.35300),
    vec4f(1.861580, -0.779378, 0.0109925, 4.44956),
    vec4f(0.739020, 2.017345, 0.0102293, 4.59097),
    vec4f(2.190984, 0.488649, 0.0097260, 4.69281),
    vec4f(1.580275, -1.792664, 0.0090508, 4.84195),
    vec4f(1.515056, 1.984771, 0.0086054, 4.94936),
    vec4f(2.607492, -0.516513, 0.0080080, 5.10665),
    vec4f(0.533699, -2.725625, 0.0076139, 5.21993),
    vec4f(2.488114, 1.493541, 0.0072393, 5.33573),
    vec4f(2.386739, -1.961485, 0.0067367, 5.50531),
    vec4f(0.674642, 3.156607, 0.0064052, 5.62744),
    vec4f(3.423881, 0.291956, 0.0059605, 5.80630),
    vec4f(1.106146, -3.415799, 0.0056672, 5.93511),
    vec4f(2.249733, 3.090039, 0.0052738, 6.12376),
    vec4f(3.599842, -1.729380, 0.0050143, 6.25962),
    vec4f(-1.299229, 4.048173, 0.0046662, 6.45859),
    vec4f(4.008913, 1.913689, 0.0044366, 6.60188),
    vec4f(2.276701, -4.044771, 0.0042183, 6.74836),
    vec4f(0.732335, 4.886612, 0.0039254, 6.96289),
    vec4f(5.120509, -0.659567, 0.0037323, 7.11739),
    vec4f(-0.956702, -5.412247, 0.0034731, 7.34366),
    vec4f(3.635166, 4.445660, 0.0033022, 7.50663),
    vec4f(4.350702, -4.294848, 0.0030730, 7.74530),
    vec4f(-2.554844, 5.854489, 0.0029218, 7.91719),
    vec4f(6.430009, 1.788745, 0.0027780, 8.09292),
    vec4f(0.452035, -7.090703, 0.0025851, 8.35028),
    vec4f(1.224924, 7.322033, 0.0024579, 8.53564),
    vec4f(7.216019, -3.223070, 0.0022873, 8.80712),
    vec4f(-5.579508, -6.087438, 0.0021748, 9.00266),
    vec4f(6.429443, 5.994956, 0.0020238, 9.28906),
    vec4f(3.423738, -8.523089, 0.0019242, 9.49535),
    vec4f(-4.032129, 8.708895, 0.0018295, 9.70624));
const LS_WAVE_PH = array<f32, 44>(0.62832, 5.37135, 3.83121, 2.29106, 0.75091, 5.49394, 3.95379, 2.41365, 0.87350, 5.61653, 4.07638, 2.53623, 0.99609, 5.73912, 4.19897, 2.65882, 1.11868, 5.86171, 4.32156, 2.78141, 1.24126, 5.98430, 4.44415, 2.90400, 1.36385, 6.10689, 4.56674, 3.02659, 1.48644, 6.22948, 4.68933, 3.14918, 1.60903, 0.06888, 4.81192, 3.27177, 1.73162, 0.19147, 4.93451, 3.39436, 1.85421, 0.31406, 5.05710, 3.51695);
// frequency (1/m), amplitude (m), temporal rate, drift speed (m/s)
const LS_OCT = array<vec4f, 3>(vec4f(1.81818, 0.0386046, 0.84284, 0.46356), vec4f(3.84615, 0.0163095, 1.22791, 0.31926), vec4f(8.33333, 0.0067032, 1.82179, 0.21861));
const LS_OCT_R = array<vec2f, 3>(vec2f(0.978031, 0.208460), vec2f(0.932327, -0.361615), vec2f(0.862807, 0.505533));
const LS_OCT_ANISO = 0.850;
const LS_NOISE_VAR_G = 0.24878;
const LS_WARP = vec3f(2.400, 24.000, 0.0200);
const LS_WAVE_CLOCK = 2.0;

fn ls_wave_seconds() -> f32 {
    return wave_clock() * LS_WAVE_CLOCK;
}

fn ls_wave_mix(n0: u32) -> u32 {
    var n = (n0 ^ (n0 >> 16u)) * 0x45d9f3bu;
    n = (n ^ (n >> 16u)) * 0x45d9f3bu;
    return n ^ (n >> 16u);
}

fn ls_wave_grad(c: vec3f) -> vec3f {
    let i = vec3i(c);
    let n = ls_wave_mix(u32(i.x) * 374761393u + u32(i.y) * 668265263u + u32(i.z) * 1442695041u);
    return vec3f(f32(n & 1023u), f32((n >> 10u) & 1023u), f32((n >> 20u) & 1023u)) / 511.5 - 1.0;
}

// Gradient noise with its analytic derivative: x the value, yzw the gradient.
fn ls_gnoise(x: vec3f) -> vec4f {
    let i = floor(x);
    let f = x - i;
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let ga = ls_wave_grad(i);
    let gb = ls_wave_grad(i + vec3f(1.0, 0.0, 0.0));
    let gc = ls_wave_grad(i + vec3f(0.0, 1.0, 0.0));
    let gd = ls_wave_grad(i + vec3f(1.0, 1.0, 0.0));
    let ge = ls_wave_grad(i + vec3f(0.0, 0.0, 1.0));
    let gf = ls_wave_grad(i + vec3f(1.0, 0.0, 1.0));
    let gg = ls_wave_grad(i + vec3f(0.0, 1.0, 1.0));
    let gh = ls_wave_grad(i + vec3f(1.0, 1.0, 1.0));
    let va = dot(ga, f);
    let vb = dot(gb, f - vec3f(1.0, 0.0, 0.0));
    let vc = dot(gc, f - vec3f(0.0, 1.0, 0.0));
    let vd = dot(gd, f - vec3f(1.0, 1.0, 0.0));
    let ve = dot(ge, f - vec3f(0.0, 0.0, 1.0));
    let vf = dot(gf, f - vec3f(1.0, 0.0, 1.0));
    let vg = dot(gg, f - vec3f(0.0, 1.0, 1.0));
    let vh = dot(gh, f - vec3f(1.0, 1.0, 1.0));
    let k1 = va - vb - vc + vd;
    let k2 = va - vc - ve + vg;
    let k3 = va - vb - ve + vf;
    let k4 = -va + vb + vc - vd + ve - vf - vg + vh;
    let v = va + u.x * (vb - va) + u.y * (vc - va) + u.z * (ve - va) + u.x * u.y * k1 + u.y * u.z * k2 + u.z * u.x * k3 + u.x * u.y * u.z * k4;
    let d = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.z * (ge - ga) + u.x * u.y * (ga - gb - gc + gd) + u.y * u.z * (ga - gc - ge + gg) + u.z * u.x * (ga - gb - ge + gf)
        + u.x * u.y * u.z * (-ga + gb + gc - gd + ge - gf - gg + gh)
        + du * (vec3f(vb - va, vc - va, ve - va) + u.yzx * vec3f(k1, k2, k3) + u.zxy * vec3f(k3, k1, k2) + u.yzx * u.zxy * k4);
    return vec4f(v, d);
}

struct Warp {
    off: vec2f,
    jac: vec4f,
}

// The domain warp and its Jacobian: every wavevector is bent by it.
fn ls_wave_warp(pos: vec2f) -> Warp {
    let t = ls_wave_seconds() * LS_WARP.z;
    let c = pos / LS_WARP.y;
    let nx = ls_gnoise(vec3f(c, t));
    let nz = ls_gnoise(vec3f(c + vec2f(31.7, 17.3), t + 5.3));
    let k = LS_WARP.x / LS_WARP.y;
    var w: Warp;
    w.jac = vec4f(1.0 + k * nx.y, k * nx.z, k * nz.y, 1.0 + k * nz.z);
    w.off = LS_WARP.x * vec2f(nx.x, nz.x);
    return w;
}

// One noise octave drifting along its own bearing: x the height, yz its gradient.
fn ls_octave(o: i32, pos: vec2f) -> vec3f {
    let oc = LS_OCT[o];
    let r = LS_OCT_R[o];
    let t = ls_wave_seconds();
    let along = dot(pos, r) - oc.w * t;
    let across = dot(pos, vec2f(-r.y, r.x));
    let n = ls_gnoise(vec3f(along * oc.x, across * oc.x * LS_OCT_ANISO, t * oc.z + f32(o) * 7.13));
    let da = n.y * oc.x;
    let dc = n.z * oc.x * LS_OCT_ANISO;
    return vec3f(n.x, da * r.x - dc * r.y, da * r.y + dc * r.x);
}

// How much of a wave a pixel still resolves, by `c`: the wave's cycles per pixel along the
// pixel's worse screen axis. Gone by 0.5, the Nyquist limit: a wave the pixel grid samples at
// fewer than two points a cycle comes back as a false, slower wave (the moire, below). What it
// loses is not dropped: `lost` hands it to the roughness.
fn ls_octave_w(c: f32) -> f32 {
    return 1.0 - smoothstep(LS_LOD_KEEP, LS_LOD_GONE, c);
}

// THE LOD IS PER TRAIN AND ANISOTROPIC (2026-12-09, the user: "The waves on the water look very
// repetitive and create a moiree pattern"). `dx`, `dy`: the pixel's steps on the sheet (dpdx and
// dpdy of the world point). A train's cycles per pixel along each screen axis are its WARPED
// wavevector dotted with the step, over 2 pi; the pixel keeps the train while both are under the
// Nyquist limit. The old LOD took one isotropic footprint (the longer step) against the train's
// length and faded over 0.28..1.10 of a wavelength, so it still drew 0.82 of a train sampled at
// two pixels a cycle and half of one at 1.4: at 60-110 m from a bank 7.7 m up (0.6-1.0 m a pixel
// along the view) the 1.8 m and 1.48 m trains sat at 0.41-0.49 cycles a pixel, and came back as
// pixel-fine stripes beating into the moire (WATER.CLAUDE.md, "The moire"). Measured on the
// frame, the share of the open water's detail at periods under 3 pixels: 25 % far and 35 % mid
// before, 4 % and 9 % after; frame-to-frame flicker with the camera still -17..-22 %.
// The noise octaves are isotropic, so they take the longer step, a cell counting as a cycle.
const LS_LOD_KEEP = 0.25;
const LS_LOD_GONE = 0.5;

// xyz: the surface normal; w: the mean square slope the footprint could not resolve.
fn ls_wave_surface(pos: vec2f, dx: vec2f, dy: vec2f) -> vec4f {
    let warp = ls_wave_warp(pos);
    let q = pos + warp.off;
    let jac = warp.jac;
    let ts = ls_wave_seconds();
    var gr = vec2f(0.0);
    var lost = 0.0;
    for (var i = 0; i < LS_WAVE_N; i++) {
        let w = LS_WAVE_T[i];
        let k = length(w.xy);
        let kk = vec2f(w.x * jac.x + w.y * jac.z, w.x * jac.y + w.y * jac.w);
        let wt = ls_octave_w(max(abs(dot(kk, dx)), abs(dot(kk, dy))) / 6.2831853);
        let ak = w.z * k;
        lost += (1.0 - wt * wt) * ak * ak * 0.5;
        if (wt > 0.0) {
            gr += kk * (w.z * wt * cos(dot(w.xy, q) - w.w * ts + LS_WAVE_PH[i]));
        }
    }
    let fp = max(length(dx), length(dy));
    for (var o = 0; o < 3; o++) {
        let f = LS_OCT[o].x;
        let wt = ls_octave_w(fp * f);
        let a = LS_OCT[o].y;
        lost += (1.0 - wt * wt) * a * a * f * f * LS_NOISE_VAR_G * (1.0 + LS_OCT_ANISO * LS_OCT_ANISO);
        if (wt > 0.0) {
            gr += ls_octave(o, pos).yz * (a * wt);
        }
    }
    return vec4f(normalize(vec3f(-gr.x, 1.0, -gr.y)), lost);
}

// The capillary octaves alone, -1..1: what breaks up the foam's edge.
fn ls_wave_dither(pos: vec2f) -> f32 {
    var h = 0.0;
    var a = 0.0;
    for (var o = 0; o < 3; o++) {
        h += LS_OCT[o].y * ls_octave(o, pos).x;
        a += LS_OCT[o].y;
    }
    return clamp(h / (a * 0.45), -1.0, 1.0);
}

// THE WIND SEA'S CURVATURE, for the caustics (phase 60; caustics.wgsl): water_surface.gdshaderinc
// `ls_wave_hessian`. The first LS_WAVE_LONG trains are the basin's swell, ~1/1000 of the wind
// sea's curvature: the caustics skip them.
const LS_WAVE_LONG = 8;
// The noise's mean square Laplacian per unit frequency, measured on the generator's replica.
const LS_NOISE_LAP2 = 8.8988;
// The wind sea's mean square Laplacian, and the share the caustics' sharpest blur keeps.
const LS_WAVE_CURV2 = 2.75434;
const LS_WAVE_CURV2_NEAR = 0.6771;

// (hxx, hzz, hxz) at `pos`, low-passed by a Gaussian of `sigma` metres: each train scaled by its
// transfer function exp(-(k sigma)^2 / 2), each octave by the same at its lattice frequency, its
// Hessian differenced from its analytic gradient over 0.12 of a cell. w: the share of the
// curvature power that survived the blur.
fn ls_wave_hessian(pos: vec2f, sigma: f32) -> vec4f {
    let warp = ls_wave_warp(pos);
    let q = pos + warp.off;
    let jac = warp.jac;
    let ts = ls_wave_seconds();
    var hh = vec3f(0.0);
    var kept = 0.0;
    let s2 = sigma * sigma;
    for (var i = LS_WAVE_LONG; i < LS_WAVE_N; i++) {
        let w = LS_WAVE_T[i];
        let k2 = dot(w.xy, w.xy);
        let gs = exp(-0.5 * k2 * s2);
        let c = w.z * k2;
        kept += 0.5 * c * c * gs * gs;
        let a = w.z * gs;
        if (a < 1e-6) { continue; }
        let gk = vec2f(w.x * jac.x + w.y * jac.z, w.x * jac.y + w.y * jac.w);
        let s = -a * sin(dot(w.xy, q) - w.w * ts + LS_WAVE_PH[i]);
        hh += s * vec3f(gk.x * gk.x, gk.y * gk.y, gk.x * gk.y);
    }
    for (var o = 0; o < 3; o++) {
        let f = LS_OCT[o].x;
        let kf = 6.2831853 * f;
        let gs = exp(-0.5 * kf * kf * s2);
        let a = LS_OCT[o].y * gs;
        let c = LS_OCT[o].y * f * f;
        kept += c * c * LS_NOISE_LAP2 * gs * gs;
        if (a < 1e-6) { continue; }
        let d = 0.12 / f;
        let gxp = ls_octave(o, pos + vec2f(d, 0.0)).yz;
        let gxm = ls_octave(o, pos - vec2f(d, 0.0)).yz;
        let gzp = ls_octave(o, pos + vec2f(0.0, d)).yz;
        let gzm = ls_octave(o, pos - vec2f(0.0, d)).yz;
        hh += a * vec3f(gxp.x - gxm.x, gzp.y - gzm.y, gzp.x - gzm.x) / (2.0 * d);
    }
    return vec4f(hh, kept / LS_WAVE_CURV2);
}

// `ls_wave_hessian_q(pos, sigma, true)`, the COARSE Hessian for the diver's shaft march
// (water.wgsl `fs_medium`): no warp, the first ripple octave only, forward differences. The
// march samples a slab metres thick and runs eight times a pixel, so a shaft is too soft for the
// warp's drift or the fine octaves to show in it. Only the curvature is returned (the shafts do
// not scale by the share kept).
fn ls_wave_hessian_coarse(pos: vec2f, sigma: f32) -> vec3f {
    let ts = ls_wave_seconds();
    var hh = vec3f(0.0);
    let s2 = sigma * sigma;
    for (var i = LS_WAVE_LONG; i < LS_WAVE_N; i++) {
        let w = LS_WAVE_T[i];
        let k2 = dot(w.xy, w.xy);
        let a = w.z * exp(-0.5 * k2 * s2);
        if (a < 1e-6) { continue; }
        let s = -a * sin(dot(w.xy, pos) - w.w * ts + LS_WAVE_PH[i]);
        hh += s * vec3f(w.x * w.x, w.y * w.y, w.x * w.y);
    }
    let f = LS_OCT[0].x;
    let kf = 6.2831853 * f;
    let a = LS_OCT[0].y * exp(-0.5 * kf * kf * s2);
    if (a >= 1e-6) {
        let d = 0.12 / f;
        let g0 = ls_octave(0, pos).yz;
        let gx = ls_octave(0, pos + vec2f(d, 0.0)).yz;
        let gz = ls_octave(0, pos + vec2f(0.0, d)).yz;
        hh += a * vec3f(gx.x - g0.x, gz.y - g0.y, gz.x - g0.x) / d;
    }
    return hh;
}
