//! What a drawer hands the tracer (phase 72): the one interface between the drawers and the
//! acceleration structures. Each drawer implements [`RtSource`] in its own file (terrain.rs,
//! flora.rs, props.rs, building.rs, shore.rs), from its own data; the tracer never reaches into
//! a drawer, and a new drawer is a new impl, not a new branch in rt/scene.rs.
//!
//! A drawer hands:
//! - its MATERIALS: ls_rt records encoded from its own uniforms, their texture slots indices
//!   into the drawer's own texture list (the tracer lays every drawer's list end to end in the
//!   bindless table and moves the slots up);
//! - its MESHES: a key of its own, a content version (a dug terrain chunk's changes), the vertex
//!   and index buffers the raster draws from (BLAS input: Metal has no hit vertex return, so the
//!   hit reads the same buffers' attributes through the layout ls_rt names), and per geometry its
//!   range, material and opacity;
//! - its PLACEMENTS: one `ls_rt::scene::Placement` a copy, which ls_rt derives from the drawer's
//!   row in `ls_rt::ROWS` and the instance's state (hidden, posed), never decided here;
//! - the plants the WIND may hold (phase 74), with each one's sway (`ls_rt::wind::Body`), and
//!   its placements again whenever the wind's choice moves (`held`);
//! - its VERSION: when it changes, the tracer asks for all three again and rebuilds what the
//!   change reaches (a tier's TLAS, or only its rows: ls_rt::scene::Signature). Phase 79b
//!   splits it, so a change asks again only what it touched: the ASSETS' version (materials and
//!   meshes), the whole version (a placement hidden, shown, taken up into a pose: the
//!   placements and the swaying plants), and the version of the DYN copies alone (a posed
//!   copy moving: a falling tree, a log rocking).

use ls_rt::scene::Placement;
use ls_rt::wind::{Body, Held};
use ls_rt::{MatRecord, VertexLayout};

/// The BufferUsages a drawer's pool adds when tracing is offered on this machine, for a pool the
/// tracer reads in place (one vertex buffer and one index buffer for all the drawer's meshes:
/// the terrain, flora, the shore): the BLAS is built from it, the hit reads it as storage.
/// Nothing where tracing is not offered: the raster's buffers are then exactly what they were.
pub fn shared_pool(gpu: &crate::gpu::Gpu) -> wgpu::BufferUsages {
    if gpu.rt.offered() { wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::STORAGE } else { wgpu::BufferUsages::empty() }
}

/// The same for a drawer with a buffer pair per mesh (props, the building): the BLAS is built
/// from each, and the tracer copies them into one pool a layout for the hit to read (a storage
/// binding cannot be an array of buffers on Metal).
pub fn own_buffers(gpu: &crate::gpu::Gpu) -> wgpu::BufferUsages {
    if gpu.rt.offered() { wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_SRC } else { wgpu::BufferUsages::empty() }
}

/// One geometry of a mesh's BLAS: a range of its index buffer, one material.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtGeom {
    /// Into the mesh's index buffer, in indices.
    pub first_index: u32,
    pub index_count: u32,
    /// Added to every index (the draw's base vertex), and how many vertices from there the
    /// indices reach.
    pub base_vertex: u32,
    pub vertex_count: u32,
    /// Into the drawer's own [`RtMaterials::records`].
    pub material: u32,
    /// Built opaque: no ray asks the any-hit filter about it (`Row::geometry_opaque`).
    pub opaque: bool,
}

/// One mesh: a BLAS.
pub struct RtMesh<'a> {
    /// The drawer's own name for it (a placement names it by this).
    pub key: u64,
    /// Its content: a different version rebuilds the BLAS (and every TLAS over it, phase 70 (b)).
    pub version: u64,
    pub vbuf: &'a wgpu::Buffer,
    pub ibuf: &'a wgpu::Buffer,
    pub layout: VertexLayout,
    pub geoms: Vec<RtGeom>,
}

/// A drawer's materials, their slots indices into `textures`.
#[derive(Default)]
pub struct RtMaterials {
    pub records: Vec<MatRecord>,
    pub textures: Vec<wgpu::TextureView>,
    /// The world's canopy maps (crowns, stand), indices into `textures`, from the drawer that
    /// owns them (the terrain): the frame block's `canopy_slot` and `stand_slot` (phase 73).
    pub world_maps: Option<[usize; 2]>,
}

pub trait RtSource {
    /// For the probe lines.
    fn rt_name(&self) -> &'static str;
    /// Changes whenever anything below would (but [`RtSource::rt_dynamic`] alone).
    fn rt_version(&self) -> u64;
    /// Phase 79b: changes whenever [`RtSource::rt_materials`] or [`RtSource::rt_meshes`] would.
    /// When the whole version moves and this does not, only the placements and the swaying
    /// plants are asked again: the material and texture tables, the BLASes and the pools stay
    /// (MEASURED, `--floortest` in hybrid on the Mac: a log rocking or a tree falling asked the
    /// flora for everything every frame, 7-11 ms of `rt collect` alone a frame for 230 frames).
    fn rt_assets_version(&self) -> u64 {
        self.rt_version()
    }
    /// Phase 79b: changes when a DYN copy moves and nothing else does (`rt_version` stays).
    /// The tracer then asks [`RtSource::rt_dynamic`] alone and rebuilds DYN alone. A drawer
    /// whose DYN copies never move by themselves keeps the default.
    fn rt_dynamic_version(&self) -> u64 {
        0
    }
    /// Phase 79b: the DYN copies of [`RtSource::rt_placements`], and only those, in its order.
    fn rt_dynamic(&self, held: &Held, out: &mut Vec<Placement>) {
        let mut all = Vec::new();
        self.rt_placements(held, &mut all);
        out.extend(all.into_iter().filter(|p| p.tier == ls_rt::Tier::Dyn));
    }
    fn rt_materials(&self) -> RtMaterials;
    fn rt_meshes<'a>(&'a self, out: &mut Vec<RtMesh<'a>>);
    /// `held`: which of its plants (by the ids it gave them in [`RtSource::rt_swaying`]) the
    /// wind holds now: their rest copies are TAKEN or absent (`ls_rt::scene::placements`).
    fn rt_placements(&self, held: &Held, out: &mut Vec<Placement>);
    /// Phase 79b: in how many parts `rt_placements_part` hands the placements, one a frame
    /// after a choice (scene.rs `ask`): a drawer with many (the flora's plants) splits them
    /// so no frame walks them all. One by default.
    fn rt_parts(&self) -> u32 {
        1
    }
    /// Part `part` of `parts`: every part in order is `rt_placements` exactly.
    fn rt_placements_part(&self, held: &Held, part: u32, parts: u32, out: &mut Vec<Placement>) {
        if part + 1 == parts {
            self.rt_placements(held, out);
        }
    }
    /// The plants the wind may hold (phase 74): traced, shown and at rest, with their sway. A
    /// drawer with nothing that sways hands none.
    fn rt_swaying(&self, _out: &mut Vec<Body>) {}
}
