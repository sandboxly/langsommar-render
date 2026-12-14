// The sky's own uniforms: sky.gdshader's, written each frame by daylight.rs as
// daylight_frame.gd writes them (sky.rs packs them). Read by the deck's half-resolution march
// (deck.wgsl) and by the sky's full-resolution pass (sky.wgsl). Every member a vec4.
struct SkyParams {
    inv_view_proj: mat4x4f,  // this frame's (jittered) view-projection, inverted: the march's rays
    q: vec4f,         // deck_quality, jitter_amp, cloud_coverage, cloud_density
    r: vec4f,         // type_offset, cloud_time, ambient_level, sun_energy_u
    wind_pos: vec4f,  // wind_direction.xy, weather_pos.xy
    drift: vec4f,     // noise_drift.xy, storm_anchor.xy
    storm: vec4f,     // storm_blob, storm_radius, bolt_level, bolt_reach
    bolt: vec4f,      // bolt_xz.xy; z: the lake's level; w: flags (1: march the lake's mirror, 2: skip what the depth hides)
    sun_dir: vec4f,   // xyz; w: sun_disc_strength
    sun_light: vec4f,
    sky_light: vec4f,
    ground_light: vec4f,
    horizon_haze: vec4f,
    zenith_c: vec4f,
    horizon_c: vec4f,
    sun_color: vec4f,
    night: vec4f,     // sun_occlusion, night_f, time_f, 0
    star_rot0: vec4f, // star_rot's three columns
    star_rot1: vec4f,
    star_rot2: vec4f,
    size: vec4f,      // the frame's width and height, the deck's width and height
    origin: vec4f,    // xy: the eye's world xz, added to where the deck is read, while the cloud shadows (cloud_shadow.rs) anchor it to the world; 0 otherwise (Godot's deck moves with the eye)
    // THE MOON (moon.rs `MoonFrame::params`, 2026-12-03)
    moon_dir: vec4f,  // xyz toward it; w its drawn angular radius (radians)
    moon_sun: vec4f,  // xyz the celestial sun lighting its face; w the earthshine (over the lit side)
    moon_pole: vec4f, // xyz its spin axis (the ecliptic's pole); w the earth's umbra's angular radius
    moon_a: vec4f,    // rgb the disc's radiance per unit albedo at full lighting (the air's colour in it); w the penumbra's radius
    moon_halo: vec4f, // rgb the aureole's strength (0 by day); w the drawn disc over the eclipse's (the shadow's magnification)
}
