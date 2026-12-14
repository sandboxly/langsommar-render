//! WGSL sources. Embedded in the binary; `//#include "x.wgsl"` splices another file in.
//! With `LS_SHADER_DIR` set they are read from disk instead, so a shader can be edited without
//! rebuilding: it may name several directories (the platform's path list: `a:b`), and a file is
//! read from the first that has it (the core's `ls_render/shaders/` and the game's
//! `langsommar/shaders/` since the renderer became its own crate, 2026-12-08).
//!
//! THE CORE'S SHADERS ARE HERE, THE GAME'S LAYERS' IN THE GAME: a source is looked up in the
//! libraries a caller names (the game's own table, its `shaders.rs`), then in [`CORE`]. So a
//! game shader includes `common.wgsl` as before, and the renderer never knows the game's names.

/// A table of embedded sources, by file name.
pub type Library = &'static [(&'static str, &'static str)];

/// The renderer's own: the frame's passes, the props, the sky, the tracer, and the files the
/// game's shaders include (common.wgsl and the surfaces the tracer shares).
pub const CORE: Library = SOURCES;

const SOURCES: &[(&str, &str)] = &[
    ("common.wgsl", include_str!("../shaders/common.wgsl")),
    ("sky.wgsl", include_str!("../shaders/sky.wgsl")),
    ("stars.wgsl", include_str!("../shaders/stars.wgsl")),
    ("sky_params.wgsl", include_str!("../shaders/sky_params.wgsl")),
    ("deck.wgsl", include_str!("../shaders/deck.wgsl")),
    ("indoor.wgsl", include_str!("../shaders/indoor.wgsl")),
    ("hiz.wgsl", include_str!("../shaders/hiz.wgsl")),
    ("post.wgsl", include_str!("../shaders/post.wgsl")),
    ("exposure.wgsl", include_str!("../shaders/exposure.wgsl")),
    ("grade.wgsl", include_str!("../shaders/grade.wgsl")),
    ("ground.wgsl", include_str!("../shaders/ground.wgsl")),
    ("waves.wgsl", include_str!("../shaders/waves.wgsl")),
    ("rain_rings.wgsl", include_str!("../shaders/rain_rings.wgsl")),
    ("wind.wgsl", include_str!("../shaders/wind.wgsl")),
    ("wind_tree.wgsl", include_str!("../shaders/wind_tree.wgsl")),
    ("chain.wgsl", include_str!("../shaders/chain.wgsl")),
    ("flora_surface.wgsl", include_str!("../shaders/flora_surface.wgsl")),
    ("gtao.wgsl", include_str!("../shaders/gtao.wgsl")),
    ("gtao_denoise.wgsl", include_str!("../shaders/gtao_denoise.wgsl")),
    ("fxaa.wgsl", include_str!("../shaders/fxaa.wgsl")),
    ("taa.wgsl", include_str!("../shaders/taa.wgsl")),
    ("upscale.wgsl", include_str!("../shaders/upscale.wgsl")),
    ("rcas.wgsl", include_str!("../shaders/rcas.wgsl")),
    ("props.wgsl", include_str!("../shaders/props.wgsl")),
    ("sss.wgsl", include_str!("../shaders/sss.wgsl")),
    ("horizon.wgsl", include_str!("../shaders/horizon.wgsl")),
    ("paint.wgsl", include_str!("../shaders/paint.wgsl")),
    ("shadow.wgsl", include_str!("../shaders/shadow.wgsl")),
    ("pt_scene.wgsl", include_str!("../shaders/pt_scene.wgsl")),
    ("pt_surface.wgsl", include_str!("../shaders/pt_surface.wgsl")),
    ("pt_debug.wgsl", include_str!("../shaders/pt_debug.wgsl")),
    ("pt_shadow.wgsl", include_str!("../shaders/pt_shadow.wgsl")),
    ("pt_reflect.wgsl", include_str!("../shaders/pt_reflect.wgsl")),
    ("fg_motion.wgsl", include_str!("../shaders/fg_motion.wgsl")),
    ("fg_generate.wgsl", include_str!("../shaders/fg_generate.wgsl")),
    ("fg_blit.wgsl", include_str!("../shaders/fg_blit.wgsl")),
];

fn raw(libs: &[Library], name: &str) -> String {
    if let Some(dirs) = std::env::var_os("LS_SHADER_DIR") {
        for dir in std::env::split_paths(&dirs) {
            if let Ok(s) = std::fs::read_to_string(dir.join(name)) {
                return s;
            }
        }
    }
    libs.iter().chain(std::iter::once(&CORE)).flat_map(|l| l.iter()).find(|s| s.0 == name).unwrap_or_else(|| panic!("no shader {name}")).1.to_string()
}

/// Which build of a shader (the phase 75 review): with ray tracing's traced sun shadow, the lit
/// shaders read the traced texture (common.wgsl `traced_shadow`) behind a uniform branch; with it
/// off they must be the cascades' alone, because the branch and its four-tap upsample compiled
/// into every lit pipeline cost the Mac's raster frame 0.05-0.07 ms and moved 5.5-6.0k pixels
/// (against 1.5-2.2k run to run) with nothing traced. So the traced code sits between
/// `//#if RT_TRACED` and `//#endif` (`//#else` too) and only the traced variant has it: a drawer
/// builds its lit pipelines from [`Variant::RASTER`] always, and from [`Variant::TRACED`] only
/// once the Options' row turns the traced shadow on (lit.rs `Lit`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Variant {
    pub traced: bool,
}

impl Variant {
    pub const RASTER: Variant = Variant { traced: false };
    pub const TRACED: Variant = Variant { traced: true };

    fn defines(&self, name: &str) -> bool {
        match name {
            "RT_TRACED" => self.traced,
            _ => panic!("shaders: no define {name}"),
        }
    }
}

/// The raster's source of a shader (no define set): what every pipeline that does not read the
/// traced shadow is built from.
pub fn source(name: &str) -> String {
    source_variant(name, Variant::RASTER)
}

/// A shader's source in a variant: `//#include` spliced, `//#if`/`//#else`/`//#endif` decided
/// (they nest; the directive lines themselves are dropped, so the raster variant's code is the
/// source as it was before the defines existed).
pub fn source_variant(name: &str, v: Variant) -> String {
    source_variant_in(&[], name, v)
}

/// `source_variant`, looked up in `libs` before the core (an include too).
pub fn source_variant_in(libs: &[Library], name: &str, v: Variant) -> String {
    let mut out = String::new();
    // One entry per open `//#if`: whether its lines are kept.
    let mut open: Vec<bool> = Vec::new();
    let kept = |open: &[bool]| open.iter().all(|k| *k);
    for line in raw(libs, name).lines() {
        let t = line.trim();
        if let Some(d) = t.strip_prefix("//#if ") {
            open.push(v.defines(d.trim()));
            continue;
        }
        if t == "//#else" {
            let last = open.last_mut().unwrap_or_else(|| panic!("{name}: //#else with no //#if"));
            *last = !*last;
            continue;
        }
        if t == "//#endif" {
            open.pop().unwrap_or_else(|| panic!("{name}: //#endif with no //#if"));
            continue;
        }
        if !kept(&open) {
            continue;
        }
        if let Some(inc) = t.strip_prefix("//#include \"").and_then(|r| r.strip_suffix('"')) {
            out.push_str(&source_variant_in(libs, inc, v));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    assert!(open.is_empty(), "{name}: an //#if is never closed");
    out
}

pub fn module(device: &wgpu::Device, name: &str) -> wgpu::ShaderModule {
    module_variant(device, name, Variant::RASTER)
}

pub fn module_variant(device: &wgpu::Device, name: &str, v: Variant) -> wgpu::ShaderModule {
    module_variant_in(device, &[], name, v)
}

/// `module_variant`, looked up in `libs` before the core.
pub fn module_variant_in(device: &wgpu::Device, libs: &[Library], name: &str, v: Variant) -> wgpu::ShaderModule {
    let label = format!("{name}{}", if v.traced { " (traced)" } else { "" });
    device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(&label), source: wgpu::ShaderSource::Wgsl(source_variant_in(libs, name, v).into()) })
}
