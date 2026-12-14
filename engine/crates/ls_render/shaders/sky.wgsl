//#include "common.wgsl"
//#include "sky_params.wgsl"

// sky.gdshader's FULL-RES PASS, ported: the gradient, the sun's two lobes and its disc (both
// gated by `sun_occlusion`), the night sky (the Milky Way and the faint field on the
// celestial sphere), and the volumetric deck (deck.wgsl, half resolution) premultiplied over
// all of it, and the dawn mist's share of the sky in front of the deck (`sky_mist`). Not ported:
// the underwater drown (`ls_drown`, inert in the Godot game too unless `--perf=nomedium`).
// The catalogue's stars are drawn after this pass (stars.wgsl), the deck over them too.

@group(1) @binding(0) var<uniform> sky: SkyParams;
@group(1) @binding(1) var milkyway: texture_2d<f32>;
@group(1) @binding(2) var mw_samp: sampler;
// The moon's face (moon.rs `MoonFace`, tools/make-moon.ts): colour (sRGB) and relief, with mips.
@group(1) @binding(3) var moon_face: texture_2d<f32>;
@group(1) @binding(4) var moon_relief: texture_2d<f32>;
@group(1) @binding(5) var moon_samp: sampler;

struct V {
    @builtin(position) pos: vec4f,
    @location(0) ndc: vec2f,
}

// Drawn AFTER the opaque geometry, at the far plane (reverse-Z: depth 0), with a depth test
// that passes only where nothing was drawn: the sky shades exactly the pixels that show it.
@vertex
fn vs(@builtin(vertex_index) vi: u32) -> V {
    var o: V;
    let p = fullscreen(vi);
    o.pos = vec4f(p.xy, 0.0, 1.0);
    o.ndc = p.xy;
    return o;
}

// INTEGER ARITHMETIC (sky.gdshader: bit-identical on every GPU).
fn sky_mix(n0: u32) -> u32 {
    var n = (n0 ^ (n0 >> 16u)) * 0x45d9f3bu;
    n = (n ^ (n >> 16u)) * 0x45d9f3bu;
    return n ^ (n >> 16u);
}

fn sky_hash3(p: vec3f) -> vec3f {
    let c = vec3i(p);
    let n = u32(c.x) * 374761393u + u32(c.y) * 668265263u + u32(c.z) * 1442695041u;
    let a = sky_mix(n);
    let b = sky_mix(a ^ 0x9e3779b9u);
    let d = sky_mix(b ^ 0x85ebca6bu);
    return vec3f(f32(a), f32(b), f32(d)) / 4294967296.0;
}

// THE MILKY WAY (tools/make-milkyway.ts): a map of the galaxy in galactic coordinates, so it lies
// where the catalogue's stars (stars.wgsl) say it does. Its rgb is sqrt(radiance / MW_MAX), an
// encoding (an 8-bit linear texel cannot hold a glow of 0.02 without banding), decoded here and
// drawn as it comes: the look is baked by the tool, never curved or gained at runtime.
const MW_MAX = 0.12;
// J2000 equatorial -> galactic (the IAU's rotation; rows), as WGSL's column-major constructor
// takes it: the transpose's columns.
const EQ_TO_GAL = mat3x3f(
    vec3f(-0.0548755604, 0.4941094279, -0.8676661490),
    vec3f(-0.8734370902, -0.4448296300, -0.1980763734),
    vec3f(-0.4838350155, 0.7469822445, 0.4559837762));

// The band's radiance (rgb) and its unresolved stars' density (a) along an equatorial direction.
fn milky_way(eq: vec3f) -> vec4f {
    let gal = EQ_TO_GAL * eq;
    let u = atan2(gal.y, gal.x) * 0.15915494 + 0.5;
    let v = 0.5 - asin(clamp(gal.z, -1.0, 1.0)) * 0.31830989;
    let t = textureSampleLevel(milkyway, mw_samp, vec2f(u, v), 0.0);
    return vec4f(t.rgb * t.rgb * MW_MAX, t.a);
}

// THE FAINT FIELD: the stars below the catalogue's limit (magnitude 6.5), unresolved dust that
// gives the sky its grain, densest in the band. Each a point a pixel wide (`px`: the angle a pixel
// spans here), at most FAINT_PEAK, under the catalogue's faintest; no glow, a slow shallow twinkle.
// The catalogue's stars, the bright, coloured and sparkling ones, are stars.wgsl's.
const FAINT_SIGMA = 0.6;
const FAINT_PEAK = 0.11;
fn faint_layer(dir: vec3f, scale: f32, density: f32, t: f32, px: f32) -> vec3f {
    let p = dir * scale;
    let cell = floor(p);
    let h = sky_hash3(cell);
    if (h.z > density) { return vec3f(0.0); }
    // anywhere in the cell but its rim (Sky.ts's 0.3..0.7 lined faint stars up in rows)
    let point = cell + 0.1 + 0.8 * h;
    let d = length(p - point) / (scale * px);
    let core = exp(-d * d / (2.0 * FAINT_SIGMA * FAINT_SIGMA));
    let twinkle = 1.0 - 0.2 * (0.5 + 0.5 * sin(t * (1.1 + h.x * 2.0) + h.y * 6.2832));
    let tint = mix(vec3f(1.0, 0.92, 0.84), vec3f(0.86, 0.92, 1.0), h.y);
    return tint * core * (0.25 + 0.75 * h.x * h.x) * FAINT_PEAK * twinkle;
}

// THE MOON (2026-12-03; moon.rs, the astronomy ls_creatures moon.rs). A lit sphere, drawn
// analytically where its disc covers the pixel: the face (NASA SVS's CGI Moon Kit: LROC colour,
// LOLA relief) wrapped by the moon's own longitude and latitude, its north on the ecliptic's pole
// so the face turns with the sky through the night; lit by the REAL sun's direction, so the phase,
// the terminator's tilt and the crater shadows along it come out of the lighting, not a mask.
// Lommel-Seeliger, the lunar law: a full moon is a flat disc, no limb darkening; the opposition
// surge (a quarter moon a tenth of the full) is moon.rs's, in `moon_a`.
//
// CRISP AND STILL: the disc's edge is the exact coverage of a pixel `px` wide (it neither stair-
// steps nor crawls under the jitter); the face's level of detail is the texels a pixel spans
// there, foreshortened toward the limb, so the trilinear filter neither shimmers nor blurs. The
// angle from the centre is a CHORD (`length(dir - c)`), not an acos: an acos of a cosine a
// hair under 1 has f32 steps a twentieth of the disc wide.
//
// THE EARTH'S SHADOW: umbra and penumbra round the antisolar point (ls_creatures moon.rs
// `shadow_light`, the same law the light takes): the penumbra's soft edge crossing the disc, then
// the umbra's refracted red, brighter toward its rim (the earth's sunsets bend more light there).
const UMBRA_COLOUR = vec3f(0.19, 0.052, 0.017);

fn moon_shadow(s: f32, umbra: f32, penumbra: f32) -> vec3f {
    if (s <= umbra) {
        let rim = s / umbra;
        return UMBRA_COLOUR * (0.55 + 0.9 * rim * rim * rim * rim);
    }
    let t = min((s - umbra) / (penumbra - umbra), 1.0);
    return mix(UMBRA_COLOUR * 1.45, vec3f(1.0), t);
}

// The disc at `dir`: rgb its radiance (premultiplied by its coverage), a its coverage.
fn moon_disc(dir: vec3f, px: f32) -> vec4f {
    let c = sky.moon_dir.xyz;
    let r = sky.moon_dir.w;
    let off = dir - c * dot(dir, c);
    let ang = length(off);
    let cover = clamp((r - ang) / px + 0.5, 0.0, 1.0);
    if (cover <= 0.0 || dot(dir, c) <= 0.0) { return vec4f(0.0); }
    // the sphere's normal under this pixel (the tangent offset, in radii, and toward the eye)
    let o = off / r;
    let mu = sqrt(max(1.0 - dot(o, o), 0.0));
    let nrm = normalize(o - c * mu);
    // the moon's own frame: its pole, the sub-earth meridian, east (Mare Crisium on the right)
    let zb = sky.moon_pole.xyz;
    let xb = normalize(-c - zb * dot(-c, zb));
    let yb = cross(zb, xb);
    let lon = atan2(dot(nrm, yb), dot(nrm, xb));
    let lat = asin(clamp(dot(nrm, zb), -1.0, 1.0));
    let uv = vec2f(lon * 0.15915494 + 0.5, 0.5 - lat * 0.31830989);
    let lod = log2(max(f32(textureDimensions(moon_face).x) * px / (4.0 * r) / max(mu, 0.2), 1.0));
    let albedo = textureSampleLevel(moon_face, moon_samp, uv, lod).rgb;
    let t = textureSampleLevel(moon_relief, moon_samp, uv, lod).xyz * 2.0 - 1.0;
    // the relief's frame on the sphere (east and north along the surface)
    var east = cross(zb, nrm);
    east = select(xb, east / max(length(east), 1e-5), length(east) > 1e-4);
    let north = cross(nrm, east);
    let nb = normalize(east * t.x + north * t.y + nrm * t.z);
    let l = sky.moon_sun.xyz;
    // the relief may shade, never light past the geometric terminator
    let mu0 = max(dot(nb, l), 0.0) * smoothstep(-0.02, 0.06, dot(nrm, l));
    // Lommel-Seeliger falls off linearly toward the terminator; on a disc a dozen pixels wide that
    // read a half moon as a crescent. The ramp is eased (full stays 1, the bright limb 1.5):
    // the terminator stays where it is, the lit half reads as a half.
    let lit = pow(2.0 * mu0 / (mu0 + max(mu, 0.05)), 0.6);
    // the shadow's centre is reckoned against a smaller disc (ls_creatures moon.rs
    // ECLIPSE_DIAMETER_DEG): its offset from the disc's centre is magnified with the disc
    let shadow = moon_shadow(length(off + (c + l) * sky.moon_halo.w), sky.moon_pole.w, sky.moon_a.w);
    let rad = albedo * sky.moon_a.rgb * (lit * shadow + sky.moon_sun.w);
    return vec4f(rad * cover, cover);
}

// The aureole: the moonlight the air scatters round the disc, a tight core and a wide skirt.
fn moon_halo(dir: vec3f) -> vec3f {
    let a = length(dir - sky.moon_dir.xyz);
    return sky.moon_halo.rgb * (0.55 * exp(-a / 0.012) + 0.30 * exp(-a / 0.06) + 0.15 * exp(-a / 0.3));
}

// The deck's floor above the lake (deck.wgsl SKY_B_RADIUS - G_RADIUS).
const CLOUD_FLOOR_M = 1000.0;
// The rain over which the haze comes to fill the column up to the clouds (`fs`).
const RAIN_COLUMN = vec2f(0.02, 0.5);
// The most of the sky the rain's column veils (`fs`).
const RAIN_COLUMN_MAX = 0.6;

@fragment
fn fs(i: V) -> @location(0) vec4f {
    let dir = view_ray(i.ndc);
    let h = clamp(dir.y, -1.0, 1.0);
    // the angle a pixel spans here (the rays' spread across the quad), in uniform control flow
    let px = max(length(fwidth(dir)) * 0.7071, 1e-5);
    // The moon (nothing while it is down: the land hides the disc and the air takes the glow).
    var moon = vec4f(0.0);
    var halo = vec3f(0.0);
    if (sky.moon_dir.y > -0.02) {
        moon = moon_disc(dir, px);
        halo = moon_halo(dir);
    }

    // Gradient plus sun: skyBase, verbatim.
    let t = pow(clamp(abs(h), 0.0, 1.0), 0.38);
    var col = mix(sky.horizon_c.rgb, sky.zenith_c.rgb, t);
    col *= mix(0.86, 1.0, smoothstep(-0.25, 0.05, h));
    let cos_sun = dot(dir, sky.sun_dir.xyz);
    // SQUARED for the disc, linear for the lobes: cloud takes the small bright thing first.
    let sun_through = 1.0 - sky.night.x;
    col += sky.sun_color.rgb * pow(max(cos_sun, 0.0), 9.0) * 0.15 * sun_through;
    col += sky.sun_color.rgb * pow(max(cos_sun, 0.0), 2.2) * 0.035 * sun_through;
    let disc = smoothstep(0.99965, 0.99992, cos_sun);
    col += sky.sun_color.rgb * disc * sky.sun_dir.w * sun_through * sun_through;

    // The night sky.
    let night_f = sky.night.y;
    // The night's depth is the day ramp's own (daylight.rs DARK_ZENITH, 2026-12-02); a
    // darkening toward the zenith here (NIGHT_DEEPEN, the same day) doubled it to black.
    if (night_f > 0.001) {
        // the celestial sphere: world -> J2000 equatorial (daylight.rs `star_rot`)
        let eq = mat3x3f(sky.star_rot0.xyz, sky.star_rot1.xyz, sky.star_rot2.xyz) * dir;
        let mw = milky_way(eq);
        // How dark the twilight is: the band and the faint field come out only as the sky
        // darkens (stars.wgsl's `deep_night`, the same ramp).
        let deep = smoothstep(-0.035, -0.21, sky.sun_dir.y);
        let t = sky.night.z;
        let faint = faint_layer(eq, 150.0, 0.45 + 0.55 * mw.a, t, px)
            + faint_layer(eq, 230.0, 0.85 * mw.a, t * 1.3, px);
        // the air's extinction and the fog meeting the sky at the horizon
        let horizon_fade = smoothstep(0.02, 0.3, dir.y);
        // A bright moon washes the band and the faint field out of the sky round it, and the disc
        // stands in front of them.
        let wash = 1.0 - min(dot(sky.moon_halo.rgb, vec3f(0.2126, 0.7152, 0.0722)) * 14.0, 0.85);
        col += (mw.rgb + faint) * night_f * deep * horizon_fade * wash * (1.0 - moon.a);
    }
    // The disc, in the air (the sun's lobes and the gradient are the air in front of it), and the
    // air's glow round it.
    col += moon.rgb + halo;

    // The volumetric deck, premultiplied over everything below it, the stars included.
    // Below the horizon Godot's buffer holds nothing; this one holds the lake's mirror there
    // (deck.wgsl), which is not the sky's.
    if (dir.y > 0.0) {
        let deck = cloud_deck(i.pos.xy * g.viewport.zw);
        col = col * (1.0 - deck.a) + deck.rgb;
        // THE MOON LIGHTS THE CLOUDS: the deck's march knows only the sun, so the moonlight is laid
        // on what it drew: a fill over the whole deck by the moon's strength, a forward lobe
        // brightening the cloud near it, and the thin edges silvered (alpha's middle).
        if (sky.moon_halo.r > 1e-6) {
            let a = length(dir - sky.moon_dir.xyz);
            let lobe = exp(-a / 0.15);
            let edge = deck.a * (1.0 - deck.a) * 4.0;
            col += sky.moon_halo.rgb * (deck.a * (0.35 + 2.5 * lobe) + edge * 3.0 * exp(-a / 0.05));
        }
    }
    // THE WEATHER'S HAZE ON THE SKY AND THE CLOUDS (the user, 2026-12-11, in the rain: "Trees are
    // affected by the haze but the clouds aren't which looks wrong"). Every lit surface takes
    // `weather_haze` by its distance (common.wgsl `fog`); the deck took only its fixed horizon fade
    // (deck.wgsl `deck`), so in a downpour the far trees greyed out under crisp clouds. The same
    // term, toward the cloud floor (deck.wgsl, 1000 m): the layer is tens of metres deep, so there
    // it has saturated, and the sky between the clouds, further still, takes the same veil.
    // Nothing on a fair day (the weather's haze is 0 then: daylight.rs `fog_density`).
    // The haze is a low layer, though, and looking up the eye leaves it at once (the first cut
    // changed nothing a player would see). RAIN FILLS THE COLUMN up to the cloud it falls from:
    // under rain (`g.weather.z`, RAIN_COLUMN) the haze's ground density runs the whole way to the
    // floor, so a cloud is at least a kilometre of rain away, further than the far shore.
    if (dir.y > 0.0) {
        let to_floor = max(CLOUD_FLOOR_M - g.cam_pos.y, 1.0) / max(dir.y, 1e-3);
        let w = weather_haze(dir, to_floor);
        // At most RAIN_COLUMN_MAX of it (the user, the same day: "it is a bit sad that the clouds
        // simply disappear completely in the haze now"): a kilometre of downpour hid the deck
        // whole; the cloud base still shows through rain, darker and lighter.
        let column = min(1.0 - exp(-g.haze_near.w * to_floor), RAIN_COLUMN_MAX) * smoothstep(RAIN_COLUMN.x, RAIN_COLUMN.y, g.weather.z);
        col = mix(col, w.rgb, max(w.a, column));
    }
    // The dawn mist's share of the sky (sky.gdshader), so the blanket does not end in a seam where
    // geometry stops: the whole column above the eye, after the deck (the blanket stands in front
    // of the clouds).
    col = mix(col, g.mist_color.rgb, sky_mist(dir, g.cam_pos.y - g.mist.y));
    return vec4f(col, 1.0);
}
