//! Ray tracing as plain data (phase 71; docs/rust-engine.md, phases 70-83). No GPU in it: the
//! wgpu side is `langsommar/src/rt/`, which uploads what this crate encodes and binds what it
//! declares.
//!
//! WHAT LIVES HERE, and who reads it:
//! - [`material`]: one [`material::MatRecord`] per drawer material, ENCODED FROM THE ENGINE'S
//!   OWN UNIFORMS (flora.wgsl's, building.wgsl's, props.wgsl's), never from Godot's tracer: the
//!   user's decision (2026-11-19) is that the tracer's look is calibrated on its own. The hit
//!   shader (phase 73) reads the same numbers the raster does (the drawers fill these very
//!   uniform types), so the two cannot drift.
//! - [`vertex`]: how each drawer's vertex pool is laid out, for the hit's attribute fetch
//!   (Metal has no vertex return: phase 70).
//! - [`tiers`]: the table of every species and drawer: the tier it rests in (STATIC, MID, DYN;
//!   WIND near the eye), whether it is traced at all in each mode, whether its geometry must
//!   ask the any-hit filter, and what is left standing in its rest tier when it moves.
//! - [`masks`]: instance mask bits and the ray masks that ask for them.
//! - [`instance`]: the instance row a hit's custom index names, the geometry rows under it,
//!   and the 3x4 a TLAS instance is placed with.
//! - [`frame`]: the per-frame block the tracer's shaders read beside the raster's `Globals`.
//! - [`seed`]: the stateless per-pixel seed and the random stream off it.
//! - [`scene`] (phase 72): the copies a drawer hands the tracer per instance (`Placement`, from
//!   its row and its state), and the two signatures that decide whether a tier's TLAS is rebuilt
//!   or only its rows rewritten.
//! - [`thin`] (72): flora_cull.wgsl's keep hash, so a `Drawn` species holds the share the raster
//!   draws at the foliage option.
//! - [`agree`] (72): the classes a pixel's traced distance falls in against the raster's depth.
//! - [`shadow`] (75): the hybrid sun shadow's scale per machine (an M2 emulates ray query, an
//!   M3 or a Radeon traces in hardware), its target's size, and the upsample's same-surface band.
//! - [`reflect`] (76): the traced reflections' scale per machine, whether it keeps a history,
//!   and what a texel of their target says (the kind by the distance's sign).
//! - [`wind`] (74): which swaying plants the per-frame WIND structure holds, and each one's
//!   sway as one affine, reproduced from the engine's own wind.wgsl.
//! - [`framegen`] (85, raster and hybrid since 105): frame generation: whether it is offered,
//!   the in-between frame's search and tolerances, when a present is due, when it stands aside,
//!   and the presents' cadence as the probe measures it. Its blocks have their own small prelude
//!   (`framegen::prelude`, `tests/framegen.rs`).
//! - [`wgsl`]: the WGSL prelude GENERATED from all of the above, so no shader carries a
//!   hand-copied constant (`tests/wgsl.rs` validates it with naga and compares every struct's
//!   size and offsets with the Rust record's).
//!
//! The path tracer's tables (phases 77-94: `trace`, `light`, `exposure`, `temporal`, `upscale`,
//! `finish`, `optics`, `native`, `budget`) and the traced GI's (`gi`, phases 91-102)
//! are on the branch `rt-advanced` since 2026-11-22 (docs/rust-engine.md).

pub mod agree;
pub mod frame;
pub mod framegen;
pub mod instance;
pub mod masks;
pub mod material;
pub mod reflect;
pub mod scene;
pub mod seed;
pub mod shadow;
pub mod thin;
pub mod tiers;
pub mod vertex;
pub mod wgsl;
pub mod wind;

pub use frame::{DebugView, FrameFlags, RtFrame};
pub use instance::{Geom, InstanceRow};
pub use material::{MatFlags, MatRecord, MaterialKind};
pub use tiers::{Presence, Row, Tier, TIERS};
pub use vertex::VertexLayout;
