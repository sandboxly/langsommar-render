//! The scene in acceleration structures (phase 72): one BLAS a drawer's mesh, the four tiers'
//! TLASes (ls_rt::TIERS), the rows a hit's custom index names, the geometry rows and material
//! records, the vertex pools the hit reads its attributes from, and the bindless texture table.
//! Everything here is built from what the drawers hand over ([`RtSource`]); nothing here knows
//! what a tree or a wall is.
//!
//! BUILT LAZILY: nothing exists until the first frame that traces (`--rtview=`, later the
//! option), and then everything is built at once. After that a drawer's version decides: a
//! changed drawer is asked again, a mesh whose version moved gets a new BLAS, and each tier is
//! compared by its two signatures (ls_rt::scene::Signature): a different STRUCTURE rebuilds its
//! TLAS (a full rebuild: wgpu 30 has no refit, phase 70), different ROWS only rewrite its row
//! buffer. A TLAS over a rebuilt BLAS is always rebuilt in the same frame: wgpu refuses a TLAS
//! older than a BLAS under it (phase 70 (b)), which the structure signature sees because a new
//! BLAS is a new mesh id.
//!
//! THE POOLS: Metal has no hit vertex return (phase 70), so the hit reads its triangle's three
//! vertices from the drawer's own buffers as storage, one binding pair a vertex layout. A layout
//! whose meshes all live in one buffer pair (the terrain, flora, the shore) is bound in place; a
//! layout with a pair a mesh (props, the building) is copied into one pool on the GPU, since a
//! storage binding cannot be an array of buffers there (and the BLAS is built from the drawer's
//! own buffers either way).

use super::source::{RtGeom, RtMaterials, RtMesh, RtSource};
use crate::gpu::Gpu;
use ls_rt::instance::{Geom, InstanceRow};
use ls_rt::scene::{Placement, Signature};
use ls_rt::vertex::LAYOUTS;
use ls_rt::tiers::{Rebuild, WindReach};
use ls_rt::wind::{Body, Held, Now, Selector};
use ls_rt::{MatRecord, Tier, TIERS, VertexLayout};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// The bindless table's size is a multiple of this (the shader is compiled for the size: a
/// table that outgrows it recompiles the kernels once). Phase 70 read 384 slots on both
/// machines; the island's materials hold about 200 textures.
const TEXTURE_STEP: usize = 256;

/// A drawer's last answer, kept for the tiers built from it and for the pools.
struct SourceState {
    name: &'static str,
    /// The versions last asked (rt/source.rs): the whole, the assets', the DYN copies'.
    version: Option<u64>,
    assets: Option<u64>,
    dynamic_version: Option<u64>,
    materials: RtMaterials,
    /// Its first record in the whole table.
    mat_base: u32,
    meshes: Vec<MeshCopy>,
    /// Its copies but DYN's (shared with a tiers' job, phase 79b), and its DYN copies.
    placements: Arc<Vec<Placement>>,
    dynamic: Vec<Placement>,
    /// The list the last rest copies were in, back from the job, for the next to be asked into
    /// (warm pages: a fresh 3-5 MB list a choice page-faults on its first touch).
    spare: Vec<Placement>,
    /// The plants the wind may hold (phase 74), which of them it holds (`picks`, into
    /// `bodies`; `held` by the drawer's ids) and their WIND copies this frame.
    bodies: Vec<Body>,
    picks: Vec<usize>,
    held: Held,
    wind: Vec<Placement>,
    /// How many updates found its version moved and asked it again (`RT SOURCES`): a source
    /// that counts up while nothing it traces changes hashes something it should not.
    collected: u32,
}

struct MeshCopy {
    key: u64,
    version: u64,
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    layout: VertexLayout,
    geoms: Vec<RtGeom>,
}

#[derive(Clone)]
struct BlasEntry {
    blas: wgpu::Blas,
    version: u64,
    /// A name no other BLAS ever had: the structure signature's mesh id.
    id: u64,
    layout: VertexLayout,
    /// Its first row in the geometry table (set on every table rewrite).
    geom_base: u32,
}

/// A layout's pool as the hit reads it.
struct Pool {
    vbuf: wgpu::Buffer,
    ibuf: wgpu::Buffer,
    /// (source, mesh key) -> (vertex offset, index offset) in the pool: 0 where bound in place.
    offsets: HashMap<(usize, u64), (u32, u32)>,
    /// Bytes this module owns for it (0 in place).
    owned: u64,
}

struct TierAs {
    tlas: wgpu::Tlas,
    capacity: u32,
    rows: wgpu::Buffer,
    count: u32,
    sig: Signature,
    built: bool,
}

/// One tier's last build, for the probe line and the profiler.
#[derive(Clone, Copy, Debug, Default)]
pub struct TierBuild {
    pub instances: u32,
    pub fill_ms: f64,
    pub encode_ms: f64,
    pub finish_ms: f64,
    pub submit_ms: f64,
    /// The submit until the GPU was done (measured on the first build only, which waits).
    pub wait_ms: f64,
    /// Rebuilt this update (else only its rows were rewritten, or nothing).
    pub rebuilt: bool,
    pub rows_rewritten: bool,
}

pub struct Scene {
    sources: Vec<SourceState>,
    /// Shared with a tiers' job (phase 79b): copied on write, which only a drawer's assets do.
    blases: Arc<HashMap<(usize, u64), BlasEntry>>,
    next_id: u64,
    tiers: Vec<TierAs>,
    pools: Vec<Pool>,
    geoms: wgpu::Buffer,
    materials: wgpu::Buffer,
    material_count: u32,
    textures: Vec<wgpu::TextureView>,
    texture_capacity: usize,
    /// The world's canopy maps' slots in the table (crowns, stand), `NO_SLOT` without them.
    world_maps: [u32; 2],
    pub frame_buf: wgpu::Buffer,
    pub layout: wgpu::BindGroupLayout,
    pub tex_layout: wgpu::BindGroupLayout,
    pub bind: Option<wgpu::BindGroup>,
    pub tex_bind: Option<wgpu::BindGroup>,
    sampler: wgpu::Sampler,
    blank: wgpu::TextureView,
    /// The last update's builds, by tier, and the BLASes it built and how long they took.
    pub builds: [TierBuild; 4],
    pub blas_built: u32,
    pub blas_triangles: u64,
    pub blas_ms: f64,
    /// Whether that update waited for the GPU to finish the BLASes (the first; on Metal, any).
    pub blas_waited: bool,
    updates: u32,
    /// The wind's tier (phase 74): off (`--rtwind=0`) nothing is held and every plant stands
    /// at rest, as in phase 72.
    pub wind_on: bool,
    /// Phase 87: the frame is a cut (`Tracer::rewind`: a pose, a teleport, a mode): the wind's
    /// choice, if due, is made and built ON the next frame (`update_now`), not by the job.
    /// FAILED (the state before): a cut 34 m from the last choice (the probe server's shore,
    /// then the forest) traced the shore's choice for the job's ~45 frames, the near crowns at
    /// rest and unswaying, 1.6 levels from a cold start's frames (a new tracer 0.15).
    pub cut: bool,
    reach: WindReach,
    selector: Selector,
    /// How often the wind chose, and its last frame: plants held, CPU ms to pose them and to
    /// build the structure.
    pub wind_choices: u32,
    /// The last choice's CPU ms: choosing, and the placements handed again for it (the MID
    /// rebuild it causes is MID's line).
    pub wind_choose_ms: f64,
    pub wind_held: u32,
    pub wind_pose_ms: f64,
    pub wind_build_ms: f64,
    /// A tier's TLAS or rows were reallocated: the bind group is made again.
    rebind: bool,
    /// Phase 79b: STATIC's and MID's job in flight, and the finished jobs: how many, the last
    /// one's wall time from its start to its tiers going live, and in how many frames.
    pending: Option<Pending>,
    /// The geometry table, kept on the CPU: each BLAS's rows stay in their SLOT from update to
    /// update (2026-11-27), so the tiers already live still read the right rows after a
    /// drawer's meshes change, and that change can be built by the job instead of on the
    /// frame. A gone mesh's slot RETIRES (left as it was) until a job built without it has
    /// landed; only then is it free.
    geom_table: Vec<Geom>,
    geom_slots: HashMap<(usize, u64), (u32, u32)>,
    geom_free: Vec<(u32, u32)>,
    geom_retiring: Vec<(u32, u32)>,
    pub jobs: u32,
    pub job_ms: f64,
    pub job_frames: u32,
}

/// What each drawer's versions are this frame (rt/source.rs).
struct Versions {
    whole: u64,
    assets: u64,
    dynamic: u64,
}

/// The wind's choice and the drawers' placements, waiting for the tiers built from them
/// (phase 79b, `Scene::start`): each drawer's next state (None: as it is), and the job's answer.
struct Pending {
    /// The job's answer, once the placements are all asked and it has started.
    rx: Option<std::sync::mpsc::Receiver<Vec<TierDone>>>,
    next: Vec<Option<SourceNext>>,
    /// Per drawer whose placements are asked again: the parts so far (`Scene::ask`).
    asking: Vec<Option<Asking>>,
    started: Instant,
    frames: u32,
    /// The geometry slots retired before this choice began: free once its tiers are live.
    retired: Vec<(u32, u32)>,
}

struct Asking {
    /// The whole version it is asked at: another before the last part drops the choice.
    at: u64,
    parts: u32,
    done: u32,
    list: Vec<Placement>,
}

struct SourceNext {
    /// The whole version its placements were asked at (None: not asked again).
    version: Option<u64>,
    bodies: Option<Vec<Body>>,
    picks: Vec<usize>,
    held: Held,
    rest: Option<Arc<Vec<Placement>>>,
    /// Its DYN copies asked with `rest`, and the DYN version they were asked at: live in `land`.
    dynamic: Option<(Vec<Placement>, u64)>,
}

/// One tier as a job built it: its new structure if that moved, its rows if they did.
struct TierDone {
    tier: Tier,
    count: u32,
    sig: Signature,
    rows: Option<Vec<InstanceRow>>,
    tlas: Option<(wgpu::Tlas, u32)>,
    build: TierBuild,
}

fn storage(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

/// The scene group's bindings (pt_scene.wgsl group 1): the tiers' TLASes, their rows, the
/// geometry rows, the materials, a pool pair a layout, the frame block.
pub const B_TLAS: u32 = 0;
pub const B_ROWS: u32 = 4;
pub const B_GEOMS: u32 = 8;
pub const B_MATERIALS: u32 = 9;
pub const B_POOLS: u32 = 10;
pub const B_FRAME: u32 = B_POOLS + 2 * LAYOUTS.len() as u32;

/// Every storage buffer is at least one of the largest record (a material, 96 bytes): a binding
/// smaller than one element of its array fails validation, and an empty tier still binds.
const MIN_BUFFER: usize = 256;

fn buffer_with(gpu: &Gpu, label: &str, bytes: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
    let size = bytes.len().max(MIN_BUFFER).next_multiple_of(4) as u64;
    let b = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    if !bytes.is_empty() {
        gpu.queue.write_buffer(&b, 0, bytes);
    }
    b
}

impl Scene {
    pub fn new(gpu: &Gpu) -> Scene {
        let d = &gpu.device;
        let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..TIERS.len() as u32)
            .map(|i| wgpu::BindGroupLayoutEntry { binding: B_TLAS + i, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::AccelerationStructure { vertex_return: false }, count: None })
            .collect();
        entries.extend((0..TIERS.len() as u32).map(|i| storage(B_ROWS + i)));
        entries.push(storage(B_GEOMS));
        entries.push(storage(B_MATERIALS));
        entries.extend((0..2 * LAYOUTS.len() as u32).map(|i| storage(B_POOLS + i)));
        entries.push(wgpu::BindGroupLayoutEntry { binding: B_FRAME, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("rt scene"), entries: &entries });
        let tex_layout = Self::tex_layout(gpu, TEXTURE_STEP);
        let sampler = d.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("rt"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let blank = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("rt blank"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let frame_buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("rt frame"), size: std::mem::size_of::<ls_rt::RtFrame>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let empty = |label| buffer_with(gpu, label, &[], wgpu::BufferUsages::STORAGE);
        Scene {
            sources: Vec::new(),
            blases: Arc::new(HashMap::new()),
            next_id: 1,
            tiers: Vec::new(),
            pools: Vec::new(),
            geoms: empty("rt geoms"),
            materials: empty("rt materials"),
            material_count: 0,
            textures: Vec::new(),
            texture_capacity: TEXTURE_STEP,
            world_maps: [ls_rt::material::NO_SLOT as u32; 2],
            frame_buf,
            layout,
            tex_layout,
            bind: None,
            tex_bind: None,
            sampler,
            blank,
            builds: Default::default(),
            blas_built: 0,
            blas_triangles: 0,
            blas_ms: 0.0,
            blas_waited: false,
            updates: 0,
            wind_on: true,
            cut: false,
            reach: WindReach::default(),
            selector: Selector::default(),
            wind_choices: 0,
            wind_choose_ms: 0.0,
            wind_held: 0,
            wind_pose_ms: 0.0,
            wind_build_ms: 0.0,
            rebind: false,
            pending: None,
            geom_table: Vec::new(),
            geom_slots: HashMap::new(),
            geom_free: Vec::new(),
            geom_retiring: Vec::new(),
            jobs: 0,
            job_ms: 0.0,
            job_frames: 0,
        }
    }

    fn tex_layout(gpu: &Gpu, n: usize) -> wgpu::BindGroupLayout {
        gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt textures"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                    count: std::num::NonZeroU32::new(n as u32),
                },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
            ],
        })
    }

    /// The bindless table's size the kernels are compiled for.
    pub fn texture_capacity(&self) -> usize {
        self.texture_capacity
    }

    /// How many instances each tier holds (bound and built).
    pub fn counts(&self) -> [u32; 4] {
        std::array::from_fn(|t| self.tiers.get(t).map_or(0, |a| a.count))
    }

    /// The canopy's crowns and stand as slots of the bindless table (the frame block's).
    pub fn world_maps(&self) -> [u32; 2] {
        self.world_maps
    }

    pub fn material_count(&self) -> u32 {
        self.material_count
    }

    /// The bytes of buffers this module owns (rows, geometry rows, records, copied pools).
    /// The acceleration structures' own memory is not reported by wgpu on Metal or Vulkan
    /// (its counters fill only on DX12): measured from outside (docs, phase 72).
    pub fn owned_bytes(&self) -> u64 {
        self.tiers.iter().map(|t| t.rows.size()).sum::<u64>() + self.geoms.size() + self.materials.size() + self.pools.iter().map(|p| p.owned).sum::<u64>()
    }

    /// Ask every drawer whose version moved, and rebuild what that reaches; let the wind choose
    /// again when it is due; pose the wind's plants. True when anything but the WIND tier was
    /// rebuilt or rewritten (on this frame, or a job's tiers swapped in on it).
    ///
    /// Phase 79b (the hybrid's stutters), THREE PATHS by what moved (rt/source.rs's versions):
    /// - the first update, or a drawer's ASSETS (a new model, a dug chunk, the foliage option):
    ///   everything on this frame, as before (`update_now`). New BLASes need their TLASes
    ///   rebuilt with them (phase 70 (b)) and Metal waits for them; it is rare.
    /// - a drawer's placements (a plant picked, a tree taken up into a pose) or the wind's
    ///   choice (the eye walked `RESELECT_M`): the swaying plants and the placements are asked on
    ///   this frame and the choice made (`start`), and STATIC and MID (ls_rt `Rebuild::off_frame`)
    ///   are built by a job on a worker thread (`build_off_frame`: new TLASes and rows). They go
    ///   live whole on the first frame after the job is done (`land`), with the choice and the
    ///   placements they were built from, so a held plant is never in WIND and in MID at once,
    ///   nor in neither. Until then the frame traces the last choice's structures. The DYN
    ///   copies asked with those placements go live in `land` too, never before (below).
    /// - a DYN copy's pose alone (a falling tree): `rt_dynamic` asked, DYN rebuilt on the frame,
    ///   but only for a drawer whose live placements are its current ones. FAILED (79b's first
    ///   cut, caught in review): rebuilding a drawer's DYN while its new placements were still
    ///   pending. A tree taken up into a pose bumps flora's whole version on its first frame;
    ///   its DYN copy then fell from the next frame on while the old picks still posed its WIND
    ///   copy upright and swaying until the job landed: the tree twice, for 1-2 frames in hybrid
    ///   and 5 or more under the path tracer. Now its pose waits for `land` (that long a delay
    ///   on the fall's first frames, never a double).
    pub fn update(&mut self, gpu: &Gpu, sources: &[&dyn RtSource], now: &Now) -> bool {
        ls_prof::scope!("rt update");
        while self.sources.len() < sources.len() {
            self.sources.push(SourceState {
                name: sources[self.sources.len()].rt_name(),
                version: None,
                assets: None,
                dynamic_version: None,
                materials: RtMaterials::default(),
                mat_base: 0,
                meshes: Vec::new(),
                placements: Arc::new(Vec::new()),
                dynamic: Vec::new(),
                spare: Vec::new(),
                bodies: Vec::new(),
                picks: Vec::new(),
                held: Held::default(),
                wind: Vec::new(),
                collected: 0,
            });
        }
        let first = self.updates == 0;
        let ver: Vec<Versions> = sources.iter().map(|s| Versions { whole: s.rt_version(), assets: s.rt_assets_version(), dynamic: s.rt_dynamic_version() }).collect();
        let assets: Vec<bool> = ver.iter().zip(&self.sources).map(|(v, st)| st.assets != Some(v.assets)).collect();
        let (mut moved, mut dyn_moved) = (false, false);
        let cut = std::mem::take(&mut self.cut) && self.wind_on && self.selector.due(now.eye, false);
        // A drawer's meshes moved (a lake chunk streamed in or out, a dig) without a cut: its
        // BLASes and the tables on this frame, the tiers by the job, as for a plant picked
        // (2026-11-27). FAILED (phases 72-79b's one path, `update_now` for every asset change):
        // the lake streams a terrain chunk every ~1.8 s on a walk, and every one rebuilt STATIC
        // and MID on the frame and asked every placement again: 95 frames of 80-300 ms in a
        // half-hour on jupiter (R9700, 4K), the median 91. "We cannot EVER have these frame drops."
        let meshes_only = !(first || cut) && assets.iter().any(|d| *d);
        if meshes_only {
            self.refresh_meshes(gpu, sources, &ver, &assets);
        }
        if first || cut {
            if self.pending.is_some() {
                // Its tiers were built over BLASes this update may replace.
                ls_prof::count("event rt job dropped", 1.0);
                self.drop_pending();
            }
            moved = self.update_now(gpu, sources, now, &ver, &assets);
        } else {
            self.builds.iter_mut().for_each(|b| (b.rebuilt, b.rows_rewritten) = (false, false));
            let (landed, landed_dyn) = self.land(gpu);
            (moved, dyn_moved) = (moved | landed, landed_dyn);
            let placed: Vec<bool> = ver.iter().zip(&self.sources).map(|(v, st)| st.version != Some(v.whole)).collect();
            let any_placed = placed.iter().any(|p| *p);
            if self.pending.is_none() && (any_placed || (self.wind_on && self.selector.due(now.eye, false))) {
                self.begin(sources, now, &ver, &placed);
            } else {
                self.ask(gpu, sources, &ver);
            }
            // ---- a DYN copy's pose alone: only once the drawer's LIVE placements are its current
            // ones (none of its own pending), so DYN never runs ahead of WIND, MID and STATIC
            for (i, s) in sources.iter().enumerate() {
                let reasking = self.pending.as_ref().is_some_and(|p| p.next[i].as_ref().is_some_and(|n| n.version.is_some()));
                let st = &mut self.sources[i];
                if ls_rt::scene::dyn_follows_pose(st.version, ver[i].whole, reasking, st.dynamic_version, ver[i].dynamic) {
                    ls_prof::scope!("rt dynamic");
                    st.dynamic_version = Some(ver[i].dynamic);
                    st.dynamic.clear();
                    s.rt_dynamic(&st.held, &mut st.dynamic);
                    dyn_moved = true;
                }
            }
            if dyn_moved {
                ls_prof::count("event rt dyn", 1.0);
                self.build_tier(gpu, Tier::Dyn, false);
            }
        }
        // ---- the wind's plants, posed every frame
        {
            ls_prof::scope!("rt wind");
            let t0 = Instant::now();
            for st in &mut self.sources {
                st.wind.clear();
                st.wind.extend(st.picks.iter().map(|i| st.bodies[*i].placement(now)));
            }
            self.wind_held = self.sources.iter().map(|s| s.wind.len() as u32).sum();
            let t1 = Instant::now();
            for t in TIERS.iter().filter(|t| t.rebuilt == Rebuild::Frame) {
                self.build_tier(gpu, t.tier, first);
            }
            self.wind_pose_ms = (t1 - t0).as_secs_f64() * 1e3;
            self.wind_build_ms = t1.elapsed().as_secs_f64() * 1e3;
        }
        if self.rebind || self.bind.is_none() {
            ls_prof::count("event rt bind", 1.0);
            self.bind = Some(self.bind_group(gpu));
            self.rebind = false;
        }
        moved || dyn_moved
    }

    /// The first update, or a drawer's assets moved: every changed drawer asked again, the
    /// choice made, and every tier but WIND rebuilt on this frame (phases 72-78's one path).
    fn update_now(&mut self, gpu: &Gpu, sources: &[&dyn RtSource], now: &Now, ver: &[Versions], assets: &[bool]) -> bool {
        let first = self.updates == 0;
        let dirty: Vec<bool> = ver.iter().zip(&self.sources).zip(assets).map(|((v, st), a)| *a || st.version != Some(v.whole) || st.dynamic_version != Some(v.dynamic)).collect();
        let any_dirty = dirty.iter().any(|d| *d);
        // ---- ask the changed drawers again
        {
            ls_prof::scope!("rt collect");
            for (i, s) in sources.iter().enumerate().filter(|(i, _)| dirty[*i]) {
                let st = &mut self.sources[i];
                ls_prof::count(collect_event(st.name), 1.0);
                (st.version, st.dynamic_version) = (Some(ver[i].whole), Some(ver[i].dynamic));
                st.collected += 1;
                if assets[i] {
                    st.assets = Some(ver[i].assets);
                    st.materials = s.rt_materials();
                    let mut meshes = Vec::new();
                    s.rt_meshes(&mut meshes);
                    st.meshes = meshes.into_iter().filter(|m| !m.geoms.is_empty()).map(|m: RtMesh| MeshCopy { key: m.key, version: m.version, vbuf: m.vbuf.clone(), ibuf: m.ibuf.clone(), layout: m.layout, geoms: m.geoms }).collect();
                }
                st.bodies.clear();
                s.rt_swaying(&mut st.bodies);
            }
        }
        // ---- the wind chooses again (the eye walked RESELECT_M, or the plants changed): a
        // source whose held set moved hands its placements again, so its rest copies are TAKEN
        // or absent (MID rebuilt, STATIC's rows rewritten)
        let mut replace = dirty.clone();
        let t_choose = Instant::now();
        let choosing = self.wind_on && self.selector.due(now.eye, any_dirty);
        if choosing {
            ls_prof::scope!("rt wind choose");
            for (i, st) in self.sources.iter_mut().enumerate() {
                let (picks, held) = choose(&st.bodies, now.eye, &self.reach);
                st.picks = picks;
                if held != st.held {
                    st.held = held;
                    replace[i] = true;
                }
            }
            self.selector.chose(now.eye);
            self.wind_choices += 1;
            ls_prof::count("event rt choose", 1.0);
        }
        for (i, s) in sources.iter().enumerate().filter(|(i, _)| replace[*i]) {
            ls_prof::scope!("rt placements");
            let st = &mut self.sources[i];
            let (rest, dynamic) = placements_of(*s, &st.held, std::mem::take(&mut st.spare), st.placements.len() + st.dynamic.len());
            (st.placements, st.dynamic) = (Arc::new(rest), dynamic);
        }
        if choosing {
            self.wind_choose_ms = t_choose.elapsed().as_secs_f64() * 1e3;
        }
        self.updates += 1;
        self.collect_gpu(gpu, assets, first);
        // The geometry rows and the material table are new buffers.
        self.rebind = true;
        ls_prof::count("event rt restructure", 1.0);
        for t in TIERS.iter().filter(|t| t.rebuilt != Rebuild::Frame) {
            self.build_tier(gpu, t.tier, first);
        }
        // Every tier is built over the slots as they are: the retired ones are free.
        let mut gone = std::mem::take(&mut self.geom_retiring);
        self.geom_free.append(&mut gone);
        true
    }

    /// A pending choice given up: the slots it would have freed retire again.
    fn drop_pending(&mut self) {
        if let Some(mut p) = self.pending.take() {
            self.geom_retiring.append(&mut p.retired);
        }
    }

    /// The drawers whose meshes moved, asked again and their BLASes, pools and geometry rows
    /// made on this frame; the tiers stay as they are (their rows' slots still hold) until the
    /// job rebuilds them: the drawer's placements are marked as not asked, so `begin` asks them.
    fn refresh_meshes(&mut self, gpu: &Gpu, sources: &[&dyn RtSource], ver: &[Versions], assets: &[bool]) {
        ls_prof::scope!("rt meshes");
        ls_prof::count("event rt meshes", 1.0);
        for (i, s) in sources.iter().enumerate().filter(|(i, _)| assets[*i]) {
            let st = &mut self.sources[i];
            ls_prof::count(collect_event(st.name), 1.0);
            st.assets = Some(ver[i].assets);
            st.materials = s.rt_materials();
            let mut meshes = Vec::new();
            s.rt_meshes(&mut meshes);
            st.meshes = meshes.into_iter().filter(|m| !m.geoms.is_empty()).map(|m: RtMesh| MeshCopy { key: m.key, version: m.version, vbuf: m.vbuf.clone(), ibuf: m.ibuf.clone(), layout: m.layout, geoms: m.geoms }).collect();
            // Its placements name meshes by key: asked again by the job's path, whatever its
            // whole version says (a pending choice asked them over the old set).
            st.version = None;
        }
        if self.pending.as_ref().is_some_and(|p| p.rx.is_none()) {
            self.drop_pending();
        }
        self.collect_gpu(gpu, assets, false);
        self.rebind = true;
    }

    /// `n` rows of the geometry table: the first free run that fits, else the table's end.
    fn alloc_geoms(&mut self, n: u32) -> u32 {
        if let Some(k) = self.geom_free.iter().position(|f| f.1 >= n) {
            let (base, len) = self.geom_free[k];
            if len == n {
                self.geom_free.swap_remove(k);
            } else {
                self.geom_free[k] = (base + n, len - n);
            }
            return base;
        }
        let base = self.geom_table.len() as u32;
        self.geom_table.resize(self.geom_table.len() + n as usize, Geom { first_index: 0, base_vertex: 0, material: 0, pad: 0 });
        base
    }

    /// The placements a drawer's version or the wind's choice moved (phase 79b), FIRST FRAME:
    /// the swaying plants of the drawers that moved asked again and the wind's choice made. The
    /// placements are asked from the next frame on (`ask`), the job started after them.
    fn begin(&mut self, sources: &[&dyn RtSource], now: &Now, ver: &[Versions], placed: &[bool]) {
        ls_prof::scope!("rt begin");
        let t0 = Instant::now();
        let choosing = self.wind_on;
        let mut next: Vec<Option<SourceNext>> = Vec::with_capacity(sources.len());
        let mut asking: Vec<Option<Asking>> = Vec::with_capacity(sources.len());
        for (i, s) in sources.iter().enumerate() {
            let st = &mut self.sources[i];
            let bodies = placed[i].then(|| {
                ls_prof::scope!("rt swaying");
                ls_prof::count(collect_event(st.name), 1.0);
                let mut b = Vec::new();
                s.rt_swaying(&mut b);
                b
            });
            let (picks, held) = if choosing {
                ls_prof::scope!("rt wind choose");
                choose(bodies.as_ref().unwrap_or(&st.bodies), now.eye, &self.reach)
            } else {
                (st.picks.clone(), st.held.clone())
            };
            let replace = placed[i] || held != st.held;
            asking.push(replace.then(|| {
                let mut list = std::mem::take(&mut st.spare);
                list.clear();
                list.reserve(st.placements.len() + st.dynamic.len());
                Asking { at: ver[i].whole, parts: s.rt_parts().max(1), done: 0, list }
            }));
            next.push((choosing || replace).then(|| SourceNext { version: placed[i].then_some(ver[i].whole), bodies, picks, held, rest: None, dynamic: None }));
        }
        if choosing {
            self.selector.chose(now.eye);
            self.wind_choices += 1;
            ls_prof::count("event rt choose", 1.0);
        }
        self.wind_choose_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.pending = Some(Pending { rx: None, next, asking, started: Instant::now(), frames: 0, retired: std::mem::take(&mut self.geom_retiring) });
    }

    /// The pending choice's placements, one part of each drawer's a frame (`RtSource::rt_parts`:
    /// no frame walks all of a large drawer's); after
    /// the last, STATIC's and MID's job starts, and the DYN copies wait with it for `land`. A
    /// drawer whose version moved meanwhile drops the pending choice, and the next frame begins
    /// again.
    fn ask(&mut self, gpu: &Gpu, sources: &[&dyn RtSource], ver: &[Versions]) {
        let Some(p) = &mut self.pending else { return };
        if p.rx.is_some() {
            return;
        }
        if p.asking.iter().enumerate().any(|(i, a)| a.as_ref().is_some_and(|a| a.at != ver[i].whole)) {
            ls_prof::count("event rt asked again", 1.0);
            self.drop_pending();
            return;
        }
        {
            ls_prof::scope!("rt placements");
            for (i, s) in sources.iter().enumerate() {
                let (Some(a), Some(n)) = (&mut p.asking[i], &p.next[i]) else { continue };
                if a.done < a.parts {
                    s.rt_placements_part(&n.held, a.done, a.parts, &mut a.list);
                    a.done += 1;
                }
            }
        }
        if p.asking.iter().any(|a| a.as_ref().is_some_and(|a| a.done < a.parts)) {
            return;
        }
        // ---- every part asked: the rest copies to the job, the DYN copies kept for `land`
        for (i, a) in p.asking.iter_mut().enumerate() {
            let Some(a) = a.take() else { continue };
            let (rest, dynamic) = split(a.list);
            if let Some(n) = &mut p.next[i] {
                n.rest = Some(Arc::new(rest));
                n.dynamic = Some((dynamic, ver[i].dynamic));
            }
        }
        // ---- STATIC's and MID's job, over every drawer's rest copies as they will be
        let rest: Vec<Arc<Vec<Placement>>> = p.next.iter().zip(&self.sources).map(|(n, st)| n.as_ref().and_then(|n| n.rest.clone()).unwrap_or_else(|| st.placements.clone())).collect();
        let olds: Vec<(Tier, Signature, bool)> = TIERS.iter().filter(|t| t.rebuilt.off_frame()).map(|t| (t.tier, self.tiers[t.tier as usize].sig, self.tiers[t.tier as usize].built)).collect();
        let (device, queue, blases) = (gpu.device.clone(), gpu.queue.clone(), self.blases.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::Builder::new()
            .name("rt tiers".into())
            .spawn(move || {
                let done: Vec<TierDone> = olds.into_iter().map(|(tier, sig, built)| build_off_frame(&device, &queue, tier, &rest, &blases, sig, built)).collect();
                // Before answering: the lists go back whole to the frame (`spare`).
                drop((rest, blases));
                let _ = tx.send(done);
            })
            .expect("rt: the tiers' worker thread");
        ls_prof::count("event rt job", 1.0);
        p.rx = Some(rx);
    }

    /// A finished job's tiers go live, with the choice, the placements and the DYN copies they
    /// were built from. True when a tier was rebuilt or its rows rewritten; the second, when the
    /// DYN copies changed (DYN is rebuilt on this frame).
    fn land(&mut self, gpu: &Gpu) -> (bool, bool) {
        let Some(p) = &mut self.pending else { return (false, false) };
        p.frames += 1;
        let Some(rx) = &p.rx else { return (false, false) };
        let done = match rx.try_recv() {
            Ok(done) => done,
            Err(std::sync::mpsc::TryRecvError::Empty) => return (false, false),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                eprintln!("RT ERROR the tiers' job ended without its tiers: the last choice stays");
                self.drop_pending();
                return (false, false);
            }
        };
        ls_prof::scope!("rt land");
        let mut p = self.pending.take().unwrap();
        self.geom_free.append(&mut p.retired);
        (self.job_ms, self.job_frames) = (p.started.elapsed().as_secs_f64() * 1e3, p.frames);
        self.jobs += 1;
        let mut dyn_moved = false;
        for (st, n) in self.sources.iter_mut().zip(p.next) {
            let Some(n) = n else { continue };
            if let Some((dynamic, at)) = n.dynamic {
                if dynamic != st.dynamic {
                    st.dynamic = dynamic;
                    dyn_moved = true;
                }
                st.dynamic_version = Some(at);
            }
            if let Some(v) = n.version {
                st.version = Some(v);
                st.collected += 1;
            }
            if let Some(b) = n.bodies {
                st.bodies = b;
            }
            (st.picks, st.held) = (n.picks, n.held);
            if let Some(r) = n.rest {
                if let Ok(old) = Arc::try_unwrap(std::mem::replace(&mut st.placements, r)) {
                    st.spare = old;
                }
            }
        }
        let mut moved = false;
        for d in done {
            const EVENT: [&str; 4] = ["event rt tlas static", "event rt tlas mid", "event rt tlas dyn", "event rt tlas wind"];
            const GAUGE: [&str; 4] = ["rt static", "rt mid", "rt dyn", "rt wind"];
            let a = &mut self.tiers[d.tier as usize];
            if let Some(rows) = &d.rows {
                if a.rows.size() < (rows.len() * 16).max(16) as u64 {
                    a.rows = buffer_with(gpu, "rt rows", bytemuck::cast_slice(rows), wgpu::BufferUsages::STORAGE);
                    self.rebind = true;
                } else if !rows.is_empty() {
                    gpu.queue.write_buffer(&a.rows, 0, bytemuck::cast_slice(rows));
                }
            }
            if let Some((tlas, capacity)) = d.tlas {
                ls_prof::count(EVENT[d.tier as usize], d.count as f64);
                (a.tlas, a.capacity) = (tlas, capacity);
                self.rebind = true;
            }
            moved |= d.build.rebuilt || d.build.rows_rewritten;
            (a.built, a.count, a.sig) = (true, d.count, d.sig);
            ls_prof::gauge(GAUGE[d.tier as usize], d.count as f64);
            if std::env::var_os("LS_RT_JOBLOG").is_some() {
                let b = d.build;
                println!("RT JOB {} n={} rebuilt={} fill={:.1} encode={:.1} finish={:.1} submit={:.1} wall={:.1} frames={}", d.tier.desc().name, d.count, b.rebuilt, b.fill_ms, b.encode_ms, b.finish_ms, b.submit_ms, self.job_ms, self.job_frames);
            }
            self.builds[d.tier as usize] = d.build;
        }
        ls_prof::count("event rt land", 1.0);
        (moved, dyn_moved)
    }

    /// What a changed drawer's answer reaches on the GPU: the material table and the textures,
    /// the BLASes, the pools and the geometry rows.
    fn collect_gpu(&mut self, gpu: &Gpu, dirty: &[bool], first: bool) {
        // ---- the materials and the textures, every drawer's end to end
        let mut records: Vec<MatRecord> = Vec::new();
        let mut textures: Vec<wgpu::TextureView> = Vec::new();
        for st in &mut self.sources {
            st.mat_base = records.len() as u32;
            let base = textures.len() as u16;
            records.extend(st.materials.records.iter().map(|r| r.with_slot_base(base)));
            textures.extend(st.materials.textures.iter().cloned());
            if let Some(maps) = st.materials.world_maps {
                self.world_maps = maps.map(|m| base as u32 + m as u32);
            }
        }
        self.material_count = records.len() as u32;
        self.materials = buffer_with(gpu, "rt materials", bytemuck::cast_slice(&records), wgpu::BufferUsages::STORAGE);
        let textures_changed = textures != self.textures;
        if textures_changed {
            ls_prof::count("event rt textures", 1.0);
            if textures.len() > self.texture_capacity {
                self.texture_capacity = textures.len().next_multiple_of(TEXTURE_STEP);
                self.tex_layout = Self::tex_layout(gpu, self.texture_capacity);
            }
            self.textures = textures;
            let mut views: Vec<&wgpu::TextureView> = self.textures.iter().collect();
            views.resize(self.texture_capacity, &self.blank);
            self.tex_bind = Some(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rt textures"),
                layout: &self.tex_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureViewArray(&views) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&self.sampler) }],
            }));
        }

        // ---- the BLASes: a new one for a new mesh or a new version; the gone ones dropped
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt blas") });
        let t0 = Instant::now();
        let mut pending: Vec<((usize, u64), Vec<wgpu::BlasTriangleGeometrySizeDescriptor>)> = Vec::new();
        {
            ls_prof::scope!("rt blas");
            for (i, st) in self.sources.iter().enumerate().filter(|(i, _)| dirty[*i]) {
                let keep: std::collections::HashSet<u64> = st.meshes.iter().map(|m| m.key).collect();
                Arc::make_mut(&mut self.blases).retain(|k, _| k.0 != i || keep.contains(&k.1));
                for m in &st.meshes {
                    if self.blases.get(&(i, m.key)).is_some_and(|b| b.version == m.version) {
                        continue;
                    }
                    let sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor> = m
                        .geoms
                        .iter()
                        .map(|g| wgpu::BlasTriangleGeometrySizeDescriptor {
                            vertex_format: wgpu::VertexFormat::Float32x3,
                            vertex_count: g.vertex_count,
                            index_format: Some(wgpu::IndexFormat::Uint32),
                            index_count: Some(g.index_count),
                            flags: if g.opaque { wgpu::AccelerationStructureGeometryFlags::OPAQUE } else { wgpu::AccelerationStructureGeometryFlags::empty() },
                        })
                        .collect();
                    let blas = gpu.device.create_blas(
                        &wgpu::CreateBlasDescriptor { label: Some(st.name), flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build },
                        wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: sizes.clone() },
                    );
                    Arc::make_mut(&mut self.blases).insert((i, m.key), BlasEntry { blas, version: m.version, id: self.next_id, layout: m.layout, geom_base: 0 });
                    self.next_id += 1;
                    pending.push(((i, m.key), sizes));
                }
            }
            self.blas_built = pending.len() as u32;
            ls_prof::count("event rt blas", pending.len() as f64);
            self.blas_triangles = 0;
            if !pending.is_empty() {
                let mesh_of = |k: &(usize, u64)| self.sources[k.0].meshes.iter().find(|m| m.key == k.1).unwrap();
                let entries: Vec<wgpu::BlasBuildEntry> = pending
                    .iter()
                    .map(|(k, sizes)| {
                        let m = mesh_of(k);
                        let stride = m.layout.desc().stride as u64;
                        wgpu::BlasBuildEntry {
                            blas: &self.blases[k].blas,
                            geometry: wgpu::BlasGeometries::TriangleGeometries(
                                m.geoms
                                    .iter()
                                    .zip(sizes)
                                    .map(|(g, size)| wgpu::BlasTriangleGeometry { size, vertex_buffer: &m.vbuf, first_vertex: g.base_vertex, vertex_stride: stride, index_buffer: Some(&m.ibuf), first_index: Some(g.first_index), transform_buffer: None, transform_buffer_offset: None })
                                    .collect(),
                            ),
                        }
                    })
                    .collect();
                self.blas_triangles = pending.iter().map(|(k, _)| mesh_of(k).geoms.iter().map(|g| g.index_count as u64 / 3).sum::<u64>()).sum();
                enc.build_acceleration_structures(entries.iter(), std::iter::empty());
            }
        }

        // ---- the pools: in place where a layout has one buffer pair, else copied into one
        {
            ls_prof::scope!("rt pools");
            let rebuild_layout: Vec<bool> = LAYOUTS.iter().map(|l| self.pools.is_empty() || self.sources.iter().enumerate().any(|(i, st)| dirty[i] && st.meshes.iter().any(|m| m.layout == l.layout))).collect();
            let mut pools = Vec::with_capacity(LAYOUTS.len());
            let old = std::mem::take(&mut self.pools);
            let mut old = old.into_iter();
            for (li, l) in LAYOUTS.iter().enumerate() {
                let was = old.next();
                if !rebuild_layout[li] {
                    pools.push(was.unwrap());
                    continue;
                }
                let meshes: Vec<(usize, &MeshCopy)> = self.sources.iter().enumerate().flat_map(|(i, st)| st.meshes.iter().filter(|m| m.layout == l.layout).map(move |m| (i, m))).collect();
                // In place only where the drawer made its pool a storage buffer (`shared_pool`):
                // one prop model in the world is one pair too, and its buffers are not.
                let storage = |b: &wgpu::Buffer| b.usage().contains(wgpu::BufferUsages::STORAGE);
                let one_pair = meshes.first().is_some_and(|(_, f)| storage(&f.vbuf) && storage(&f.ibuf) && meshes.iter().all(|(_, m)| m.vbuf == f.vbuf && m.ibuf == f.ibuf));
                if one_pair {
                    let (_, f) = meshes[0];
                    pools.push(Pool { vbuf: f.vbuf.clone(), ibuf: f.ibuf.clone(), offsets: meshes.iter().map(|(i, m)| ((*i, m.key), (0, 0))).collect(), owned: 0 });
                    continue;
                }
                // Copied: each mesh's whole buffers end to end (vertex sizes are whole vertices,
                // indices whole u32s), its offsets in vertices and indices.
                let mut offsets = HashMap::new();
                let (mut vb, mut ib) = (0u64, 0u64);
                for (i, m) in &meshes {
                    offsets.insert((*i, m.key), ((vb / l.stride as u64) as u32, (ib / 4) as u32));
                    vb += m.vbuf.size();
                    ib += m.ibuf.size();
                }
                let make = |label, size: u64| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                let (vbuf, ibuf) = (make("rt pool verts", vb), make("rt pool indices", ib));
                for (i, m) in &meshes {
                    let (v, x) = offsets[&(*i, m.key)];
                    enc.copy_buffer_to_buffer(&m.vbuf, 0, &vbuf, v as u64 * l.stride as u64, m.vbuf.size());
                    enc.copy_buffer_to_buffer(&m.ibuf, 0, &ibuf, x as u64 * 4, m.ibuf.size());
                }
                pools.push(Pool { owned: vbuf.size() + ibuf.size(), vbuf, ibuf, offsets });
            }
            self.pools = pools;
        }

        // ---- the geometry rows: every BLAS's in its slot (kept while its mesh is, `geom_table`)
        {
            let live: std::collections::HashSet<(usize, u64)> = self.blases.keys().copied().collect();
            let gone: Vec<(usize, u64)> = self.geom_slots.keys().filter(|k| !live.contains(k)).copied().collect();
            for k in gone {
                let slot = self.geom_slots.remove(&k).unwrap();
                self.geom_retiring.push(slot);
            }
            let mut rows: Vec<((usize, u64), Vec<Geom>)> = Vec::new();
            for (i, st) in self.sources.iter().enumerate() {
                for m in &st.meshes {
                    if !self.blases.contains_key(&(i, m.key)) {
                        continue;
                    }
                    let (v0, i0) = self.pools[m.layout as usize].offsets.get(&(i, m.key)).copied().unwrap_or((0, 0));
                    rows.push(((i, m.key), m.geoms.iter().map(|g| Geom { first_index: i0 + g.first_index, base_vertex: v0 + g.base_vertex, material: st.mat_base + g.material, pad: 0 }).collect()));
                }
            }
            for (k, g) in rows {
                let n = g.len() as u32;
                let base = match self.geom_slots.get(&k) {
                    Some(&(base, len)) if len == n => base,
                    other => {
                        if let Some(&old) = other {
                            self.geom_retiring.push(old);
                        }
                        let base = self.alloc_geoms(n);
                        self.geom_slots.insert(k, (base, n));
                        base
                    }
                };
                self.geom_table[base as usize..(base + n) as usize].copy_from_slice(&g);
                if let Some(b) = Arc::make_mut(&mut self.blases).get_mut(&k) {
                    b.geom_base = base;
                }
            }
            self.geoms = buffer_with(gpu, "rt geoms", bytemuck::cast_slice(&self.geom_table), wgpu::BufferUsages::STORAGE);
        }
        gpu.queue.submit([enc.finish()]);
        self.blas_ms = t0.elapsed().as_secs_f64() * 1e3;
        // A TLAS build must not start before the BLASes under it are built, and on Metal nothing
        // makes it wait: wgpu-hal 30's Metal `place_acceleration_structure_barrier` is empty, and
        // Metal cannot track the hazard itself, since a TLAS names its BLASes only by resource id
        // inside the instance buffer. So a later update's new BLASes raced their TLAS and lost:
        // the `--rooftest` houses (built on the second update) were in DYN's instance list and
        // never hit, while a TLAS that also held the first update's terrain hit them (it took
        // long enough to build), and a wait after every BLAS build (a temporary switch) made them
        // appear (agree 38.2% -> 67.6%). Vulkan and DX12 get wgpu's barrier and need no wait.
        // Waiting stalls the CPU for the BLAS build: a later phase defers a new BLAS into its
        // tier until `on_submitted_work_done` says it is built, instead.
        let hazard = self.blas_built > 0 && gpu.info.backend == wgpu::Backend::Metal;
        self.blas_waited = first || hazard;
        if first || hazard {
            ls_prof::count("event rt blas wait", 1.0);
            gpu.device.poll(wgpu::PollType::wait_indefinitely()).ok();
            self.blas_ms = t0.elapsed().as_secs_f64() * 1e3;
        }

        // ---- the tiers' structures (built by the caller)
        while self.tiers.len() < TIERS.len() {
            let tlas = gpu.device.create_tlas(&wgpu::CreateTlasDescriptor { label: Some("rt tlas"), max_instances: 1, flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE, update_mode: wgpu::AccelerationStructureUpdateMode::Build });
            self.tiers.push(TierAs { tlas, capacity: 1, rows: buffer_with(gpu, "rt rows", &[], wgpu::BufferUsages::STORAGE), count: 0, sig: Signature::default(), built: false });
        }
    }

    /// One tier: its copies from every drawer, in drawer order; its TLAS rebuilt when the
    /// structure moved (or never built), its rows rewritten when they did.
    fn build_tier(&mut self, gpu: &Gpu, tier: Tier, wait: bool) {
        const SCOPE: [&str; 4] = ["rt tlas static", "rt tlas mid", "rt tlas dyn", "rt tlas wind"];
        ls_prof::scope!(SCOPE[tier as usize]);
        let t0 = Instant::now();
        let mut copies: Vec<(&BlasEntry, &Placement)> = Vec::new();
        let mut missing = 0;
        for (i, st) in self.sources.iter().enumerate() {
            for p in st.placements.iter().chain(&st.dynamic).chain(st.wind.iter()).filter(|p| p.tier == tier) {
                match self.blases.get(&(i, p.mesh)) {
                    Some(b) => copies.push((b, p)),
                    None => missing += 1,
                }
            }
        }
        if missing > 0 {
            eprintln!("RT ERROR {missing} placements in {} name a mesh their drawer did not hand over", tier.desc().name);
        }
        // A tier rebuilt every frame (WIND) is not hashed: its transforms move every frame, and
        // hashing ~7k of them byte by byte would cost what the build saves. An empty one is built
        // once (empty) and then left alone.
        let sig_scope = ls_prof::scope("rt tier sig");
        let every_frame = tier.desc().rebuilt == Rebuild::Frame;
        let structure = if every_frame { if copies.is_empty() { 0 } else { self.tiers[tier as usize].sig.structure.wrapping_add(1) } } else { Signature::of(copies.iter().map(|(b, p)| (b.id, *p))).structure };
        let rows: Vec<InstanceRow> = copies.iter().map(|(b, p)| p.row(b.geom_base, b.layout)).collect();
        let rows_sig = ls_rt::scene::version_of(&[bytemuck::cast_slice(&rows)]);
        drop(sig_scope);
        let a = &mut self.tiers[tier as usize];
        let n = copies.len() as u32;
        let mut build = TierBuild { instances: n, ..Default::default() };
        if rows_sig != a.sig.rows || !a.built {
            if a.rows.size() < (rows.len() * 16).max(16) as u64 {
                a.rows = buffer_with(gpu, "rt rows", bytemuck::cast_slice(&rows), wgpu::BufferUsages::STORAGE);
                self.rebind = true;
            } else if !rows.is_empty() {
                gpu.queue.write_buffer(&a.rows, 0, bytemuck::cast_slice(&rows));
            }
            build.rows_rewritten = true;
        }
        if structure != a.sig.structure || !a.built {
            if n > a.capacity || a.capacity > 2 * n.max(1024) {
                a.capacity = n.max(1);
                self.rebind = true;
                a.tlas = gpu.device.create_tlas(&wgpu::CreateTlasDescriptor { label: Some(tier.desc().name), max_instances: a.capacity, flags: flags_of(tier), update_mode: wgpu::AccelerationStructureUpdateMode::Build });
            }
            let fill_scope = ls_prof::scope("rt tier fill");
            for (k, (b, p)) in copies.iter().enumerate() {
                a.tlas[k] = Some(wgpu::TlasInstance::new(&b.blas, p.transform, ls_rt::instance::custom_index(k as u32), p.mask));
            }
            if let Some(rest) = a.tlas.get_mut_slice(n as usize..a.capacity as usize) {
                rest.iter_mut().for_each(|x| *x = None);
            }
            drop(fill_scope);
            let t1 = Instant::now();
            let _submit_scope = ls_prof::scope("rt tier build");
            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt tlas") });
            enc.build_acceleration_structures(std::iter::empty(), std::iter::once(&a.tlas));
            let t2 = Instant::now();
            let cb = enc.finish();
            let t3 = Instant::now();
            gpu.queue.submit([cb]);
            let t4 = Instant::now();
            if wait {
                gpu.device.poll(wgpu::PollType::wait_indefinitely()).ok();
            }
            let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
            (build.fill_ms, build.encode_ms, build.finish_ms, build.submit_ms) = (ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4));
            build.wait_ms = if wait { ms(t4, Instant::now()) } else { 0.0 };
            build.rebuilt = true;
            a.built = true;
            if tier != Tier::Wind {
                const EVENT: [&str; 4] = ["event rt tlas static", "event rt tlas mid", "event rt tlas dyn", "event rt tlas wind"];
                ls_prof::count(EVENT[tier as usize], n as f64);
            }
        }
        a.count = n;
        a.sig = Signature { structure, rows: rows_sig };
        const GAUGE: [&str; 4] = ["rt static", "rt mid", "rt dyn", "rt wind"];
        ls_prof::gauge(GAUGE[tier as usize], n as f64);
        self.builds[tier as usize] = build;
    }

    fn bind_group(&self, gpu: &Gpu) -> wgpu::BindGroup {
        let mut entries: Vec<wgpu::BindGroupEntry> = self.tiers.iter().enumerate().map(|(i, t)| wgpu::BindGroupEntry { binding: B_TLAS + i as u32, resource: t.tlas.as_binding() }).collect();
        entries.extend(self.tiers.iter().enumerate().map(|(i, t)| wgpu::BindGroupEntry { binding: B_ROWS + i as u32, resource: t.rows.as_entire_binding() }));
        entries.push(wgpu::BindGroupEntry { binding: B_GEOMS, resource: self.geoms.as_entire_binding() });
        entries.push(wgpu::BindGroupEntry { binding: B_MATERIALS, resource: self.materials.as_entire_binding() });
        for (li, p) in self.pools.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: B_POOLS + 2 * li as u32, resource: p.vbuf.as_entire_binding() });
            entries.push(wgpu::BindGroupEntry { binding: B_POOLS + 2 * li as u32 + 1, resource: p.ibuf.as_entire_binding() });
        }
        entries.push(wgpu::BindGroupEntry { binding: B_FRAME, resource: self.frame_buf.as_entire_binding() });
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("rt scene"), layout: &self.layout, entries: &entries })
    }

    /// The probe's lines: per tier, what it holds and what its last build cost.
    pub fn report(&self) -> Vec<String> {
        let mut out = vec![format!(
            "RT SCENE sources={} blas={} (built {} this update, {} tris, {:.1} ms{}) materials={} textures={} (table {}) owned={:.1} MiB",
            self.sources.iter().map(|s| format!("{}:{}/{}tris", s.name, s.placements.len() + s.dynamic.len(), s.meshes.iter().flat_map(|m| m.geoms.iter()).map(|g| g.index_count as u64 / 3).sum::<u64>())).collect::<Vec<_>>().join(","),
            self.blases.len(),
            self.blas_built,
            self.blas_triangles,
            self.blas_ms,
            if self.blas_waited { ", waited" } else { "" },
            self.material_count,
            self.textures.len(),
            self.texture_capacity,
            self.owned_bytes() as f64 / 1048576.0
        )];
        out.push(format!(
            "RT WIND on={} choices={} (last {:.2} ms) held={} (of {} swaying) pose={:.3} ms build={:.3} ms",
            self.wind_on,
            self.wind_choices,
            self.wind_choose_ms,
            self.wind_held,
            self.sources.iter().map(|s| s.bodies.len()).sum::<usize>(),
            self.wind_pose_ms,
            self.wind_build_ms
        ));
        out.push(format!("RT SOURCES updates={} collected={}", self.updates, self.sources.iter().map(|s| format!("{}:{}", s.name, s.collected)).collect::<Vec<_>>().join(",")));
        for t in TIERS {
            let b = &self.builds[t.tier as usize];
            out.push(format!(
                "RT TIER {} instances={} rebuilt={} rows={} fill={:.2} encode={:.2} finish={:.2} submit={:.2} wait={:.2} total={:.2} ms",
                t.name,
                b.instances,
                b.rebuilt,
                b.rows_rewritten,
                b.fill_ms,
                b.encode_ms,
                b.finish_ms,
                b.submit_ms,
                b.wait_ms,
                b.fill_ms + b.encode_ms + b.finish_ms + b.submit_ms + b.wait_ms
            ));
        }
        out
    }
}

/// The wind's choice among a drawer's swaying plants: which it holds, and as a set.
fn choose(bodies: &[Body], eye: [f32; 3], reach: &WindReach) -> (Vec<usize>, Held) {
    let picks = ls_rt::wind::select(bodies, eye, reach);
    let held = Held::new(picks.iter().map(|k| bodies[*k].id));
    (picks, held)
}

/// A drawer's placements under `held`: its rest copies, and its DYN copies (phase 79b keeps them
/// apart: DYN is rebuilt on the frame, the rest by a job).
/// `all`: a list to reuse; `hint`: how many it handed last time (reserved, not grown).
fn placements_of(s: &dyn RtSource, held: &Held, mut all: Vec<Placement>, hint: usize) -> (Vec<Placement>, Vec<Placement>) {
    all.clear();
    all.reserve(hint);
    s.rt_placements(held, &mut all);
    split(all)
}

/// A drawer's placements apart: the rest copies, the DYN copies.
fn split(mut all: Vec<Placement>) -> (Vec<Placement>, Vec<Placement>) {
    let dynamic: Vec<Placement> = all.iter().filter(|p| p.tier == Tier::Dyn).copied().collect();
    if !dynamic.is_empty() {
        all.retain(|p| p.tier != Tier::Dyn);
    }
    (all, dynamic)
}

/// One tier of the job (phase 79b), on the worker: its copies from every drawer's rest list, in
/// drawer order, their signatures and rows against the live tier's, and when the structure moved
/// a NEW TLAS built and submitted from here (the live one is in use by the frames until the
/// tiers land; wgpu's queue orders this build before any frame that binds it, which is
/// submitted after the job has answered). No BLAS is new on this path, so Metal's hazard
/// (`collect_gpu`) does not arise.
fn build_off_frame(device: &wgpu::Device, queue: &wgpu::Queue, tier: Tier, rest: &[Arc<Vec<Placement>>], blases: &HashMap<(usize, u64), BlasEntry>, old: Signature, built: bool) -> TierDone {
    const SCOPE: [&str; 4] = ["rt job static", "rt job mid", "rt job dyn", "rt job wind"];
    ls_prof::scope!(SCOPE[tier as usize]);
    let t0 = Instant::now();
    let mut copies: Vec<(&BlasEntry, &Placement)> = Vec::new();
    let mut missing = 0;
    for (i, list) in rest.iter().enumerate() {
        for p in list.iter().filter(|p| p.tier == tier) {
            match blases.get(&(i, p.mesh)) {
                Some(b) => copies.push((b, p)),
                None => missing += 1,
            }
        }
    }
    if missing > 0 {
        eprintln!("RT ERROR {missing} placements in {} name a mesh their drawer did not hand over", tier.desc().name);
    }
    let structure = Signature::of(copies.iter().map(|(b, p)| (b.id, *p))).structure;
    let rows: Vec<InstanceRow> = copies.iter().map(|(b, p)| p.row(b.geom_base, b.layout)).collect();
    let rows_sig = ls_rt::scene::version_of(&[bytemuck::cast_slice(&rows)]);
    let n = copies.len() as u32;
    let mut build = TierBuild { instances: n, ..Default::default() };
    let t1 = Instant::now();
    let tlas = (structure != old.structure || !built).then(|| {
        let capacity = n.max(1);
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor { label: Some(tier.desc().name), max_instances: capacity, flags: flags_of(tier), update_mode: wgpu::AccelerationStructureUpdateMode::Build });
        for (k, (b, p)) in copies.iter().enumerate() {
            tlas[k] = Some(wgpu::TlasInstance::new(&b.blas, p.transform, ls_rt::instance::custom_index(k as u32), p.mask));
        }
        let t2 = Instant::now();
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt tlas job") });
        enc.build_acceleration_structures(std::iter::empty(), std::iter::once(&tlas));
        let t3 = Instant::now();
        let cb = enc.finish();
        let t4 = Instant::now();
        queue.submit([cb]);
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        (build.fill_ms, build.encode_ms, build.finish_ms, build.submit_ms) = (ms(t0, t2), ms(t2, t3), ms(t3, t4), ms(t4, Instant::now()));
        build.rebuilt = true;
        (tlas, capacity)
    });
    if tlas.is_none() {
        build.fill_ms = (t1 - t0).as_secs_f64() * 1e3;
    }
    let rows = (rows_sig != old.rows || !built).then_some(rows);
    build.rows_rewritten = rows.is_some();
    TierDone { tier, count: n, sig: Signature { structure, rows: rows_sig }, rows, tlas, build }
}

/// The frame log's name for a drawer asked again (framelog.rs: a counter's name is static).
fn collect_event(source: &str) -> &'static str {
    match source {
        "terrain" => "event rt collect terrain",
        "flora" => "event rt collect flora",
        "props" => "event rt collect props",
        "building" => "event rt collect building",
        "shore" => "event rt collect shore",
        _ => "event rt collect other",
    }
}

/// ls_rt's preference, as wgpu's flags.
fn flags_of(tier: Tier) -> wgpu::AccelerationStructureFlags {
    // Phase 78b's measurement lever: `LS_RT_FAST_TRACE=WIND,DYN` builds those tiers for trace.
    if std::env::var("LS_RT_FAST_TRACE").is_ok_and(|v| v.split(',').any(|n| n.eq_ignore_ascii_case(tier.desc().name))) {
        return wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE;
    }
    match tier.desc().prefer {
        ls_rt::tiers::Prefer::FastTrace => wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        ls_rt::tiers::Prefer::FastBuild => wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD,
    }
}

/// The scene's bindings as WGSL (groups 1 and 2), named from the tables: `tlas_<tier>` and
/// `rows_<tier>` a tier, `v_<layout>`/`i_<layout>` a vertex layout, in the binding numbers
/// [`Scene::new`] lays out. `textures`: the bindless table's size.
pub fn wgsl_bindings(textures: usize) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    for (i, t) in TIERS.iter().enumerate() {
        writeln!(s, "@group(1) @binding({}) var tlas_{}: acceleration_structure;", B_TLAS + i as u32, t.name.to_lowercase()).unwrap();
    }
    for (i, t) in TIERS.iter().enumerate() {
        writeln!(s, "@group(1) @binding({}) var<storage, read> rows_{}: array<RtRow>;", B_ROWS + i as u32, t.name.to_lowercase()).unwrap();
    }
    writeln!(s, "@group(1) @binding({B_GEOMS}) var<storage, read> geoms: array<RtGeom>;").unwrap();
    writeln!(s, "@group(1) @binding({B_MATERIALS}) var<storage, read> mats: array<RtMaterial>;").unwrap();
    for (i, l) in LAYOUTS.iter().enumerate() {
        let n = l.name.to_lowercase();
        writeln!(s, "@group(1) @binding({}) var<storage, read> v_{n}: array<u32>;", B_POOLS + 2 * i as u32).unwrap();
        writeln!(s, "@group(1) @binding({}) var<storage, read> i_{n}: array<u32>;", B_POOLS + 2 * i as u32 + 1).unwrap();
    }
    writeln!(s, "@group(1) @binding({B_FRAME}) var<uniform> rt: RtFrame;").unwrap();
    writeln!(s, "@group(2) @binding(0) var rt_tex: binding_array<texture_2d<f32>, {textures}>;").unwrap();
    writeln!(s, "@group(2) @binding(1) var rt_samp: sampler;").unwrap();
    s
}
