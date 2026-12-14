//! A drawer's lit pipelines in the shader's two builds (shaders.rs `Variant`, the phase 75
//! review): the raster build, made with the drawer, and the traced build (common.wgsl reads the
//! traced sun shadow), made the first time the Options' ray tracing row turns the traced shadow
//! on and kept after. With ray tracing off nothing of the traced build exists, so the raster
//! frame runs the very code it ran before phase 75.
//!
//! The renderer routes the row to every drawer each frame (`set_variant`: a flag compared, the
//! build made once); a drawer reads its pipelines through `get`. The depth, shadow and ghost
//! pipelines read no sun and are not here.

use crate::shaders::{self, Library, Variant};

pub struct Lit<P> {
    device: wgpu::Device,
    shader: &'static str,
    /// Where the shader's source is looked up, before the core: a game layer's shader (the
    /// terrain, the plants) is the game's, not ls_render's. The traced build is compiled from
    /// here at runtime; looked up in the core alone it panicked "no shader terrain.wgsl" the
    /// moment the Options turned ray tracing on in play (the user, 2026-12-09: "I turned on
    /// raytracing and the game crashed").
    libs: &'static [Library],
    /// The pipelines from a module of the shader (the drawer's own descriptors). Send: a world
    /// is built on a worker thread while the window draws the loading screen (main.rs `App`).
    build: Box<dyn Fn(&wgpu::Device, &wgpu::ShaderModule) -> P + Send + Sync>,
    raster: P,
    /// The traced build once made, kept after.
    others: Vec<(Variant, P)>,
    on: Variant,
}

impl<P> Lit<P> {
    /// The raster build now, from `module` (the drawer's raster module of `shader`, which its
    /// other pipelines share).
    pub fn new(device: &wgpu::Device, shader: &'static str, module: &wgpu::ShaderModule, build: impl Fn(&wgpu::Device, &wgpu::ShaderModule) -> P + Send + Sync + 'static) -> Lit<P> {
        Lit::new_in(device, &[], shader, module, build)
    }

    /// `new`, the shader looked up in `libs` before the core (a game layer's shader).
    pub fn new_in(device: &wgpu::Device, libs: &'static [Library], shader: &'static str, module: &wgpu::ShaderModule, build: impl Fn(&wgpu::Device, &wgpu::ShaderModule) -> P + Send + Sync + 'static) -> Lit<P> {
        let raster = build(device, module);
        Lit { device: device.clone(), shader, libs, build: Box::new(build), raster, others: Vec::new(), on: Variant::RASTER }
    }

    /// The row: the build of variant `v` (made the first time).
    pub fn set_variant(&mut self, v: Variant) {
        if v != Variant::RASTER && !self.others.iter().any(|(k, _)| *k == v) {
            ls_prof::scope!("lit traced build");
            ls_prof::count("event lit compile", 1.0);
            let t0 = std::time::Instant::now();
            let module = shaders::module_variant_in(&self.device, self.libs, self.shader, v);
            self.others.push((v, (self.build)(&self.device, &module)));
            println!("RT LIT {} build {v:?} in {:.0} ms", self.shader, t0.elapsed().as_secs_f64() * 1e3);
        }
        self.on = v;
    }

    /// This frame's pipelines.
    pub fn get(&self) -> &P {
        self.others.iter().find(|(k, _)| *k == self.on).map_or(&self.raster, |(_, p)| p)
    }
}
