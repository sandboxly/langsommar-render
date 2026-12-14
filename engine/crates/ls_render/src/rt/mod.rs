//! Ray and path tracing (phases 70-83, docs/rust-engine.md). Phase 70 is the gate: what the
//! machine can trace ([`caps`]) and `--rtprobe`. Phase 72 puts the scene in acceleration
//! structures and traces its primary rays: [`source`] is the `RtSource` trait each drawer
//! implements (its materials, meshes and placements; the tracer never reaches into a drawer),
//! [`scene`] builds from them a BLAS a mesh, the per-layout vertex pools, the bindless texture
//! table and the four tiers' TLASes, and [`debug`] traces every pixel's primary ray through
//! `shaders/pt_scene.wgsl` and `pt_debug.wgsl` into the HDR target (`--rtview=`, `--ptdbg=`).
//! Phase 75 traces the sun's shadow ([`shadow`], `shaders/pt_shadow.wgsl`), which
//! every lit shader reads through common.wgsl's `sun_shadow` in place of the cascades while the
//! Options' ray tracing row says hybrid. Phase 76 traces the reflections of the lake and the
//! window panes ([`reflect`], `shaders/pt_reflect.wgsl`), which water.wgsl and the glass read
//! through common.wgsl's `traced_reflection` in place of their raster mirror. The path tracer
//! (phases 77-94) and its frame generation (85) are on the branch `rt-advanced` since 2026-11-22
//! (docs/rust-engine.md). Everything the tracer reads that is not a GPU object (material records, the tier table, masks, rows, the
//! frame block, the seed, the WGSL prelude) is the engine-free crate `ls_rt` (phase 71): this
//! module uploads and binds it, and decides nothing it holds.
//!
//! The order the user chose (2026-11-19): hybrid first (traced sun shadows, then reflections
//! on the lake and the window glass); the animals' traced shadows deferred. The look is
//! calibrated on its own, not matched to the Godot tracer's.

pub mod caps;
pub mod debug;
pub mod reflect;
pub mod scene;
pub mod shadow;
pub mod source;

pub use caps::RtCaps;
pub use source::{RtGeom, RtMaterials, RtMesh, RtSource};

use crate::gpu::Gpu;
use ls_rt::DebugView;

/// What a run asked the tracer for (`--rtview=`, `--ptdbg=`, `--rtwind=`, phase 75's `--rtsun=`,
/// `--rttemporal=`, `--rtshadowscale=`, 76's `--rtreflections=`, `--rtreflectscale=`, and 77's
/// `--rtsunreach=`). Whether the
/// tracer runs (off or hybrid) is the Options' row (`--rt=` sets it for a session), not a field
/// here: a request with no debug view and the row off builds nothing, and the raster frame is
/// the frame it was.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Request {
    pub view: DebugView,
    /// The wind's tier (phase 74; `--rtwind=0` leaves every plant at rest, the A/B lever).
    pub wind: bool,
    /// The sun's cone (`--rtsun=`, times ls_rt's base), where it ends (`--rtsunreach=` m, 0: a
    /// plain cone) and whether the shadow keeps a history (`--rttemporal=0`).
    pub tun: ls_rt::frame::Tunables,
    /// The shadow's scale (`--rtshadowscale=`); None: the machine's (ls_rt shadow.rs).
    pub scale: Option<f32>,
    /// Phase 76: the hybrid level traces the reflections too (`--rtreflections=0`: the shadow
    /// alone, the A/B lever), at `reflect_scale` (`--rtreflectscale=`; None: the machine's,
    /// ls_rt reflect.rs).
    pub reflections: bool,
    pub reflect_scale: Option<f32>,
    /// `--rtsplit=` was given: the run's split, whatever the Options' traced shadows row says.
    pub split_pinned: bool,
}

/// The traced shadows row is offered with ray-tracing hardware, off a Mac.
pub fn offers_split(accel: ls_rt::shadow::Accel, metal: bool) -> bool {
    accel == ls_rt::shadow::Accel::Hardware && !metal
}

impl Default for Request {
    fn default() -> Request {
        Request {
            view: DebugView::Off,
            wind: true,
            tun: Default::default(),
            scale: None,
            reflections: true,
            reflect_scale: None,
            split_pinned: false,
        }
    }
}

impl Request {
    /// From the run's flags: `flag(name)` is the value of `--name=` (args.rs `str`).
    pub fn from_flags<'a>(flag: impl Fn(&str) -> Option<&'a str>) -> Result<Request, String> {
        let num = |name: &str| -> Result<Option<f32>, String> { flag(name).map(|v| v.parse::<f32>().map_err(|_| format!("{name}={v}: a number"))).transpose() };
        let int = |name: &str| -> Result<Option<u32>, String> { flag(name).map(|v| v.parse::<u32>().map_err(|_| format!("{name}={v}: a whole number"))).transpose() };
        let godot = int("--ptdbg")?;
        let view = match (flag("--rtview"), godot) {
            (Some(v), _) => DebugView::parse(v).ok_or_else(|| format!("--rtview={v}: one of {}", DebugView::ALL.iter().map(|v| v.0).collect::<Vec<_>>().join(", ")))?,
            (None, Some(n)) => DebugView::from_godot(n).ok_or_else(|| format!("--ptdbg={n}: Godot's views 1 to 8"))?,
            (None, None) => DebugView::Off,
        };
        let on_off = |name: &str| match int(name)? {
            None | Some(1) => Ok(true),
            Some(0) => Ok(false),
            Some(n) => Err(format!("{name}={n}: 0 or 1")),
        };
        let wind = on_off("--rtwind")?;
        let temporal = on_off("--rttemporal")?;
        let base = ls_rt::frame::Tunables::default();
        let sun = match num("--rtsun")? {
            None => 1.0,
            Some(k) if (0.0..=20.0).contains(&k) => k,
            Some(k) => return Err(format!("--rtsun={k}: the disc's size, 0 (a point) to 20 times the base")),
        };
        let sun_reach = match num("--rtsunreach")? {
            None => base.sun_reach,
            Some(k) if (0.0..=10000.0).contains(&k) => k,
            Some(k) => return Err(format!("--rtsunreach={k}: metres, 0 (the plain cone) or more")),
        };
        let fraction = |name: &str| match num(name)? {
            None => Ok(None),
            Some(k) if (ls_rt::shadow::MIN_SCALE..=1.0).contains(&k) => Ok(Some(k)),
            Some(k) => Err(format!("{name}={k}: {} to 1", ls_rt::shadow::MIN_SCALE)),
        };
        let scale = fraction("--rtshadowscale")?;
        let reflections = on_off("--rtreflections")?;
        let reflect_scale = fraction("--rtreflectscale")?;
        let hard = match flag("--rthard") {
            None => ls_rt::frame::Hard::Off,
            Some(v) => ls_rt::frame::Hard::parse(v).ok_or_else(|| format!("--rthard={v}: jitter, centre or off"))?,
        };
        let split = match flag("--rtsplit") {
            None => ls_rt::frame::Split::default(),
            Some(v) => ls_rt::frame::Split::parse(v).ok_or_else(|| format!("--rtsplit={v}: hard or filtered, each with ,skip; or off"))?,
        };
        Ok(Request {
            view,
            wind,
            tun: ls_rt::frame::Tunables { sun_cone: base.sun_cone * sun, temporal, sun_reach, hard, split },
            scale,
            reflections,
            reflect_scale,
            split_pinned: flag("--rtsplit").is_some(),
        })
    }

    /// A debug view replaces the scene (phases 72-74).
    pub fn debugs(&self) -> bool {
        self.view != DebugView::Off
    }

    /// The shadow's scale the run pins: `--rtshadowscale=`, or the full scale under `--rthard=`
    /// (ls_rt frame.rs `Hard`). A pinned scale traces on any machine (ls_rt shadow.rs
    /// `trace_scale`) and the governor leaves it alone (shadow_budget.rs).
    pub fn pinned_scale(&self) -> Option<f32> {
        if self.tun.hard.on() || self.tun.split.on {
            Some(1.0)
        } else {
            self.scale
        }
    }
}

/// The tracer as the renderer routes it: the scene's structures, built on the first frame that
/// traces, and the passes that trace them: the debug views (72-74) and the sun's shadow (75).
pub struct Tracer {
    pub scene: scene::Scene,
    pub debug: Option<debug::Debug>,
    /// The sun's traced shadow, while the Options' row says hybrid on a machine that traces it
    /// (ls_rt shadow.rs `HYBRID_SUN`: one without ray-tracing hardware takes the cascades).
    pub shadow: Option<shadow::TracedShadow>,
    /// The lake's and the panes' traced reflections, while the row says hybrid (phase 76; not
    /// with `--rtreflections=0`).
    pub reflect: Option<reflect::TracedReflection>,
    req: Request,
    /// The Options' row says hybrid (whether or not the sun's shadow is traced).
    on: bool,
    /// What this machine traces with, and so its scales when the run sets none.
    accel: ls_rt::shadow::Accel,
    /// The adapter is Apple's (no traced shadows row there: [`Tracer::split_offered`]).
    metal: bool,
    frame: u32,
    reported: bool,
}

impl Tracer {
    /// Back to the frame a new tracer starts from: its per-frame seed (the probe server's cut;
    /// the histories go with the renderer's targets).
    pub fn rewind(&mut self) {
        self.frame = 0;
        self.scene.cut = true;
    }

    /// `None` (and a line saying why) where this machine does not trace: the run goes on raster.
    pub fn new(gpu: &Gpu, req: Request) -> Option<Tracer> {
        if !gpu.rt.offered() {
            println!("RT not offered here ({}): tracing ignored", gpu.rt.describe());
            return None;
        }
        if !gpu.features.contains(caps::BINDING_ARRAYS) {
            println!("RT the device has no binding arrays: the tracer needs the texture table");
            return None;
        }
        let mut scene = scene::Scene::new(gpu);
        scene.wind_on = req.wind;
        let accel = ls_rt::shadow::accel_of(&gpu.info.name, gpu.info.backend == wgpu::Backend::Metal);
        let shadow = match ls_rt::shadow::trace_scale(accel, req.pinned_scale()) {
            Some(s) if req.tun.split.on => format!("the shadow split at scale {s} (the foliage from the cascades, the solids traced hard: {:?})", req.tun.split),
            Some(s) => format!("the shadow's scale {s}{}", if req.tun.hard.on() { format!(" ({:?}: hard, no history)", req.tun.hard) } else { String::new() }),
            None => "the sun's shadow from the cascades".into(),
        };
        let reflect_scale = req.reflect_scale.unwrap_or(ls_rt::reflect::default_scale(accel));
        println!("RT tracer: {:?} ({}), {shadow}, the reflections' {}", accel, gpu.info.name, if req.reflections { reflect_scale.to_string() } else { "off".into() });
        let metal = gpu.info.backend == wgpu::Backend::Metal;
        Some(Tracer { scene, debug: req.debugs().then(|| debug::Debug::new(gpu, req.view)), shadow: None, reflect: None, req, on: false, accel, metal, frame: 0, reported: false })
    }

    /// The Options' row: hybrid traces the sun's shadow (where the machine traces it: ls_rt
    /// shadow.rs `HYBRID_SUN`; elsewhere the cascades cast it) and (unless the run said
    /// `--rtreflections=0`) the reflections; off, neither.
    /// `split`: the Options' traced shadows row (experimental), honoured where the machine offers
    /// it ([`Tracer::split_offered`]) and the run did not pin `--rtsplit=`.
    pub fn set_level(&mut self, gpu: &Gpu, level: crate::quality::RayTracing, split: ls_rt::frame::Split) {
        use crate::quality::RayTracing;
        let on = level != RayTracing::Off;
        self.on = on;
        let split_before = self.req.tun.split;
        if !self.req.split_pinned {
            self.req.tun.split = if self.split_offered() { split } else { Default::default() };
        }
        let shadow_scale = self.shadow_base().filter(|_| on);
        if shadow_scale != self.shadow.as_ref().map(|s| s.scale) || split_before != self.req.tun.split {
            self.shadow = shadow_scale.map(|s| shadow::TracedShadow::new(gpu, s, self.req.tun.hard, self.req.tun.split));
        }
        let reflect = on && self.req.reflections;
        if reflect != self.reflect.is_some() {
            self.reflect = reflect.then(|| reflect::TracedReflection::new(gpu, self.req.reflect_scale.unwrap_or(ls_rt::reflect::default_scale(self.accel))));
        }
    }

    /// Whether the row is on (hybrid's passes exist; the sun's shadow may still be the cascades').
    pub fn hybrid(&self) -> bool {
        self.on
    }

    /// The machine's base scale for the traced shadow, the run's pin first; None: the cascades.
    pub fn shadow_base(&self) -> Option<f32> {
        ls_rt::shadow::trace_scale(self.accel, self.req.pinned_scale())
    }

    /// Where the Options' traced shadows row is offered: ray-tracing hardware, and not a Mac (the
    /// user, 2026-12-11: "hide on mac and deck"; the Deck traces nothing at all).
    pub fn split_offered(&self) -> bool {
        offers_split(self.accel, self.metal)
    }

    /// The split shadow (`--rtsplit=`, ls_rt frame.rs `Split`): the foliage from the cascades, the
    /// solids traced.
    pub fn split(&self) -> bool {
        self.req.tun.split.on
    }

    /// The split this frame runs (off, hard, filtered; skip or not): a change makes the shadow again.
    pub fn split_level(&self) -> ls_rt::frame::Split {
        self.req.tun.split
    }

    /// The run's pinned shadow scale (`--rtshadowscale=`, `--rthard=`): the governor's hands off.
    pub fn shadow_pinned(&self) -> bool {
        self.req.pinned_scale().is_some()
    }

    /// The structures are built and bound (after the first `prepare`).
    pub fn ready(&self) -> bool {
        self.scene.bind.is_some() && self.scene.tex_bind.is_some()
    }

    /// Bring the structures up to the drawers (the first call builds everything), pose the
    /// wind's plants as the raster's wind (`now`: its clock and strength this frame) and write
    /// the frame block. `shadows`: the sun's shadow is traced this frame; `reflect`: what the
    /// reflections trace this frame (the lake, the panes; neither: they are not traced).
    pub fn prepare(&mut self, gpu: &Gpu, sources: &[&dyn RtSource], now: &ls_rt::wind::Now, shadows: bool, reflect: Reflect) {
        ls_prof::scope!("rt prepare");
        let rebuilt = self.scene.update(gpu, sources, now);
        if rebuilt && !self.reported {
            for l in self.scene.report() {
                println!("{l}");
            }
            self.reported = true;
        }
        let counts = self.scene.counts();
        let tiers: Vec<ls_rt::Tier> = ls_rt::TIERS.iter().filter(|t| counts[t.tier as usize] > 0).map(|t| t.tier).collect();
        // The light's rays trace the wind's plants: the shadow moves with the swaying crown
        // (phase 74's point). A history only from the second frame of the textures on.
        // A frame that does not trace (the sun down, the cascades' option off, the structures not
        // bound) still steps the history, which forgets it: the next traced frame starts afresh
        // (ls_rt shadow.rs `History`).
        let mut flags = ls_rt::FrameFlags::WIND_LIGHT;
        let traced = shadows && self.ready();
        if let Some(s) = &mut self.shadow {
            if traced {
                flags = flags | ls_rt::FrameFlags::SHADOWS;
            }
            if s.next_frame(traced) {
                flags = flags | ls_rt::FrameFlags::TEMPORAL;
            }
        }
        let reflected = reflect.any() && self.ready();
        if let Some(r) = &mut self.reflect {
            if reflected && reflect.lake {
                flags = flags | ls_rt::FrameFlags::REFLECT_LAKE;
            }
            if reflected && reflect.panes {
                flags = flags | ls_rt::FrameFlags::REFLECT_PANES;
            }
            if r.next_frame(reflected) {
                flags = flags | ls_rt::FrameFlags::REFLECT_TEMPORAL;
            }
        }
        let view = self.debug.as_ref().map(|d| d.view).unwrap_or(DebugView::Off);
        let mut f = ls_rt::RtFrame::hybrid(&self.req.tun, flags, self.frame, view, &tiers);
        f.materials = self.scene.material_count();
        [f.canopy_slot, f.stand_slot] = self.scene.world_maps();
        f.rows = counts.iter().sum();
        gpu.queue.write_buffer(&self.scene.frame_buf, 0, bytemuck::bytes_of(&f));
        self.frame = self.frame.wrapping_add(1);
    }

    /// The probe's lines at a shot: the agreement with the raster's depth, and the scene.
    pub fn shot_lines(&self, gpu: &Gpu) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(d) = &self.debug {
            if let Some(c) = d.agreement(gpu) {
                out.push(format!("RT AGREE view={} {}", d.view.name(), c.line()));
            }
        }
        if let Some(s) = &self.shadow {
            let (w, h) = s.size().unwrap_or((0, 0));
            out.push(format!("RT SHADOW scale={} size={w}x{h} sun_cone={} sun_reach={} temporal={} hard={:?} split={:?}", s.scale, self.req.tun.sun_cone, self.req.tun.sun_reach, self.req.tun.temporal, self.req.tun.hard, self.req.tun.split));
        } else if self.on {
            out.push("RT SHADOW cascades (this machine does not trace the sun's shadow: ls_rt shadow.rs HYBRID_SUN)".into());
        }
        if let Some(r) = &self.reflect {
            let (w, h) = r.size().unwrap_or((0, 0));
            out.push(format!("RT REFLECT scale={} size={w}x{h} temporal={}", r.scale, self.req.tun.temporal && ls_rt::reflect::temporal(r.scale)));
        }
        out.extend(self.scene.report());
        out
    }
}

/// What the reflections trace this frame: the lake (there is water), the panes (the building
/// has glass). Neither: the pass does not run and the readers keep their raster mirror.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reflect {
    pub lake: bool,
    pub panes: bool,
}

impl Reflect {
    pub fn any(self) -> bool {
        self.lake || self.panes
    }
}

/// `--rtprobe`: the adapter's and the device's ray-tracing features and limits, and the
/// verdict, then exit. No world is built. The functional cases (winding, a BLAS rebuilt under
/// a live TLAS, binding arrays, TLAS build cost, trusted modules) are `examples/rq_probe.rs`.
pub fn probe() -> bool {
    let (gpu, _) = Gpu::new(None);
    let (af, df) = (gpu.adapter.features(), gpu.features);
    let i = &gpu.info;
    println!("RTPROBE adapter: {} backend={:?} type={:?} driver={} {}", i.name, i.backend, i.device_type, i.driver, i.driver_info);
    for (name, f) in [
        ("EXPERIMENTAL_RAY_QUERY", wgpu::Features::EXPERIMENTAL_RAY_QUERY),
        ("EXPERIMENTAL_RAY_TRACING_PIPELINES", wgpu::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES),
        ("EXPERIMENTAL_RAY_HIT_VERTEX_RETURN", wgpu::Features::EXPERIMENTAL_RAY_HIT_VERTEX_RETURN),
        ("EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS", wgpu::Features::EXTENDED_ACCELERATION_STRUCTURE_VERTEX_FORMATS),
        ("ACCELERATION_STRUCTURE_BINDING_ARRAY", wgpu::Features::ACCELERATION_STRUCTURE_BINDING_ARRAY),
        ("TEXTURE_BINDING_ARRAY", wgpu::Features::TEXTURE_BINDING_ARRAY),
        ("SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING", wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
        ("PARTIALLY_BOUND_BINDING_ARRAY", wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY),
        ("TIMESTAMP_QUERY", wgpu::Features::TIMESTAMP_QUERY),
        ("TIMESTAMP_QUERY_INSIDE_ENCODERS", wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
    ] {
        println!("RTPROBE   {name}: adapter={} device={}", af.contains(f), df.contains(f));
    }
    let l = gpu.device.limits();
    println!(
        "RTPROBE   limits: as_per_stage={} tlas_instances={} blas_primitives={} blas_geometries={} binding_array_elements={} sampled_textures_per_stage={} storage_buffer_binding_size={}",
        l.max_acceleration_structures_per_shader_stage,
        l.max_tlas_instance_count,
        l.max_blas_primitive_count,
        l.max_blas_geometry_count,
        l.max_binding_array_elements_per_shader_stage,
        l.max_sampled_textures_per_shader_stage,
        l.max_storage_buffer_binding_size
    );
    println!("RTPROBE rt: {} gpu_errors={}", gpu.rt.describe(), crate::gpu::gpu_errors());
    crate::gpu::gpu_errors() == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validated(src: &str) -> (naga::Module, naga::valid::ModuleInfo) {
        let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("{e:?}"));
        (module, info)
    }

    /// The debug kernel as the device gets it: the enables, ls_rt's prelude, the scene's
    /// bindings from the tables, pt_debug.wgsl with common.wgsl and pt_scene.wgsl spliced in.
    #[test]
    fn the_debug_kernel_validates() {
        validated(&debug::kernel("pt_debug.wgsl", 256));
    }

    /// Phase 72's silent day: naga's Metal writer opens a ray query's initialisation with
    /// `RayDesc desc = <argument>;`, so an argument that is a local called `desc` becomes
    /// `RayDesc desc = desc;` (the new variable reading itself) and every ray misses with no
    /// error anywhere. pt_scene.wgsl names its descriptor otherwise; this keeps it so.
    #[test]
    fn no_ray_desc_reads_itself_in_metal() {
        let (module, info) = validated(&debug::kernel("pt_debug.wgsl", 256));
        let opts = naga::back::msl::Options { lang_version: (2, 4), fake_missing_bindings: true, ..Default::default() };
        let (msl, _) = naga::back::msl::write_string(&module, &info, &opts, &Default::default()).unwrap();
        let bad: Vec<&str> = msl.lines().filter(|l| l.trim_start().starts_with("RayDesc desc = desc;")).collect();
        assert!(bad.is_empty(), "a ray query's descriptor reads itself in the Metal source: {bad:?}");
        assert!(msl.contains("intersection_query"), "the kernel traces");
    }

    // The tests that hold the tracer against the GAME'S shaders (terrain.wgsl and flora.wgsl with
    // the shared surfaces, flora_cull.wgsl's hash, water.wgsl's clock and the readers' kinds) are
    // the game's since the renderer became its own crate: langsommar shaders.rs `tests`.

    /// ground.wgsl's sets are ls_rt's terrain slots, in the same order: the tracer's
    /// `ground_set` reads slot `set` of the terrain record.
    #[test]
    fn the_ground_sets_are_the_terrain_slots() {
        let roles = ls_rt::MaterialKind::Terrain.slot_roles();
        let src = crate::shaders::source("ground.wgsl");
        for (i, want) in ["MUD", "GRASS", "SAND", "ROCK", "MULCH", "MOSS", "ROOTS", "LEAVES"].iter().enumerate() {
            assert!(src.contains(&format!("const GROUND_{want}: u32 = {i}u;")), "GROUND_{want}");
            let role = roles[i].unwrap().trim_start_matches("floor_").to_uppercase();
            assert_eq!(role, *want, "slot {i}");
        }
    }

    /// The shadow ray cuts a card at shadow.wgsl's own level, so the traced shadow (phase 75) is
    /// cut as the cascades are.
    #[test]
    fn the_shadow_ray_cuts_as_the_cascades() {
        let shadow = ls_rt::masks::RAYS.iter().find(|r| r.name == "SHADOW").unwrap();
        let src = crate::shaders::source("shadow.wgsl");
        assert!(src.contains(&format!("textureSampleLevel(atlas, samp, i.uv, {:.1}).a < mat.kind.y", shadow.alpha_lod)));
    }

    /// ls_rt's copy of the wind (wind.rs) is wind.wgsl's: the constants the CPU sways the WIND
    /// tier with are the ones the raster bends with.
    #[test]
    fn the_wind_is_wind_wgsl() {
        use ls_rt::wind::*;
        let src = crate::shaders::source("wind.wgsl");
        for line in [
            format!("const TREE_WIND_DIR = vec2f({:?}, {:?});", TREE_WIND_DIR[0], TREE_WIND_DIR[1]),
            format!("const TREE_WIND_SPEED = {TREE_WIND_SPEED:?};"),
            format!("const TREE_GUST_VEL = vec2f({:?}, {:?});", TREE_GUST_VEL[0], TREE_GUST_VEL[1]),
            format!("const TREE_GUST_CELL = {TREE_GUST_CELL:?};"),
            format!("const TREE_GUST_FLOOR = {TREE_GUST_FLOOR:?};"),
            format!("const TREE_WAVE = vec2f({:?}, {:?});", TREE_WAVE[0], TREE_WAVE[1]),
            format!("const TREE_TRUNK_RATE = {TREE_TRUNK_RATE:?};"),
            format!("let force = wind.y / {FORCE_STRENGTH:?} * (0.6 + 0.4 * wind.x / {FORCE_SCALE:?});"),
        ] {
            assert!(src.contains(&line), "wind.wgsl has no `{line}`");
        }
    }

    /// The bindings name every tier and every vertex layout of ls_rt's tables.
    #[test]
    fn the_bindings_follow_the_tables() {
        let b = scene::wgsl_bindings(256);
        for t in ls_rt::TIERS {
            assert!(b.contains(&format!("var tlas_{}: acceleration_structure;", t.name.to_lowercase())));
            assert!(b.contains(&format!("var<storage, read> rows_{}: array<RtRow>;", t.name.to_lowercase())));
        }
        for l in ls_rt::vertex::LAYOUTS {
            assert!(b.contains(&format!("var<storage, read> v_{}: array<u32>;", l.name.to_lowercase())));
        }
        assert!(b.contains("binding_array<texture_2d<f32>, 256>"));
    }

    #[test]
    fn the_flags() {
        let parse = |flags: &[(&str, &str)]| {
            let flags: Vec<(String, String)> = flags.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            Request::from_flags(|name| flags.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str()))
        };
        let r = parse(&[("--rtwind", "0")]).unwrap();
        assert!(!r.debugs(), "the wind alone views nothing");
        let r = parse(&[("--rtview", "agree")]).unwrap();
        assert_eq!((r.view, r.wind), (DebugView::Agree, true));
        let r = parse(&[("--ptdbg", "4"), ("--rtwind", "0")]).unwrap();
        assert_eq!((r.view, r.wind), (DebugView::Distance, false));
        assert!(parse(&[("--rtview", "nope")]).is_err());
        assert!(parse(&[("--rtview", "normal"), ("--rtwind", "2")]).is_err());
        // Phase 75's.
        let r = parse(&[("--rtsun", "2"), ("--rttemporal", "0"), ("--rtshadowscale", "0.5")]).unwrap();
        assert_eq!((r.tun.sun_cone, r.tun.temporal, r.scale), (ls_rt::frame::Tunables::default().sun_cone * 2.0, false, Some(0.5)));
        assert_eq!(parse(&[]).unwrap(), Request::default());
        assert!(parse(&[("--rtshadowscale", "0.01")]).is_err());
        assert!(parse(&[("--rtsun", "-1")]).is_err());
        assert!(parse(&[("--rttemporal", "3")]).is_err());
        assert!(parse(&[("--rtsun", "big")]).is_err(), "a number");
        // Phase 76's.
        let r = parse(&[("--rtreflections", "0"), ("--rtreflectscale", "0.5")]).unwrap();
        assert_eq!((r.reflections, r.reflect_scale), (false, Some(0.5)));
        assert!(Request::default().reflections, "hybrid reflects unless told not to");
        assert!(parse(&[("--rtreflections", "2")]).is_err());
        assert!(parse(&[("--rtreflectscale", "1.5")]).is_err());
        // Phase 77's.
        let r = parse(&[("--rtsunreach", "0")]).unwrap();
        assert_eq!(r.tun.sun_reach, 0.0);
        assert_eq!(Request::default().tun.sun_reach, ls_rt::frame::SUN_REACH);
        assert!(parse(&[("--ptdbg", "3")]).is_err(), "Godot's 3 was the path tracer's light");
        // 2026-12-11's: the hard experiment pins the full scale (any machine traces it, the
        // governor leaves it alone); a pinned scale alone pins that.
        let r = parse(&[("--rthard", "jitter"), ("--rtshadowscale", "0.25")]).unwrap();
        assert_eq!((r.tun.hard, r.pinned_scale()), (ls_rt::frame::Hard::Jitter, Some(1.0)));
        assert_eq!(parse(&[("--rthard", "centre")]).unwrap().tun.hard, ls_rt::frame::Hard::Centre);
        assert_eq!(parse(&[("--rtshadowscale", "0.5")]).unwrap().pinned_scale(), Some(0.5));
        assert_eq!(Request::default().pinned_scale(), None);
        assert!(parse(&[("--rthard", "soft")]).is_err());
        // The split shadow pins the full scale too.
        let r = parse(&[("--rtsplit", "filtered,skip")]).unwrap();
        assert_eq!((r.tun.split, r.pinned_scale()), (ls_rt::frame::Split { on: true, filtered: true, skip: true }, Some(1.0)));
        assert!(parse(&[("--rtsplit", "soft")]).is_err());
        assert!(!Request::default().tun.split.on);
    }

    /// The shadow's kernel as the device gets it.
    #[test]
    fn the_shadow_kernel_validates() {
        let (module, info) = validated(&shadow::kernel(256));
        let opts = naga::back::msl::Options { lang_version: (2, 4), fake_missing_bindings: true, ..Default::default() };
        let (msl, _) = naga::back::msl::write_string(&module, &info, &opts, &Default::default()).unwrap();
        assert!(!msl.lines().any(|l| l.trim_start().starts_with("RayDesc desc = desc;")));
    }

    /// The reflections' kernel as the device gets it (and no `RayDesc desc = desc;` in Metal).
    #[test]
    fn the_reflect_kernel_validates() {
        let (module, info) = validated(&reflect::kernel(256));
        let opts = naga::back::msl::Options { lang_version: (2, 4), fake_missing_bindings: true, ..Default::default() };
        let (msl, _) = naga::back::msl::write_string(&module, &info, &opts, &Default::default()).unwrap();
        assert!(!msl.lines().any(|l| l.trim_start().starts_with("RayDesc desc = desc;")));
        assert!(msl.contains("intersection_query"), "the kernel traces");
    }

    /// The raster's copy of the shadow's switch and the upsample's band (common.wgsl) are ls_rt's.
    #[test]
    fn the_traced_shadow_reads_ls_rts_numbers() {
        let src = crate::shaders::source_variant("common.wgsl", crate::shaders::Variant::TRACED);
        assert!(src.contains(&format!("const SHADOW_TRACED = {:?};", ls_rt::shadow::SHADOW_TRACED)));
        assert!(src.contains(&format!("const RT_UPSAMPLE_REL = {:?};", ls_rt::shadow::UPSAMPLE_REL)));
        assert!(src.contains(&format!("const RT_UPSAMPLE_ABS = {:?};", ls_rt::shadow::UPSAMPLE_ABS)));
        // The resolve's numbers (pt_shadow.wgsl `resolve`).
        let k = crate::shaders::source("pt_shadow.wgsl");
        for (name, v) in [("HISTORY_MAX", ls_rt::shadow::HISTORY_MAX), ("CLAMP_SIGMA", ls_rt::shadow::CLAMP_SIGMA), ("CLAMP_FLOOR", ls_rt::shadow::CLAMP_FLOOR), ("CLAMP_FORGET", ls_rt::shadow::CLAMP_FORGET)] {
            assert!(k.contains(&format!("const SHADOW_{name} = {v:?};")), "SHADOW_{name}");
        }
        assert!(src.contains(&format!("const SHADOW_SPLIT = {:?};", ls_rt::shadow::SHADOW_SPLIT)));
        assert_eq!((ls_rt::shadow::SHADOW_OFF, ls_rt::shadow::SHADOW_CASCADES), (0.0, 1.0), "renderer.rs writes shadows_on as 0 or 1");
    }
}
