//! LANGSOMMAR'S RENDERER, as a library (2026-12-08; it was the `langsommar` binary's own
//! modules until Material Studio needed to draw a material exactly as the game does).
//!
//! What is here is the frame and everything it needs with no world in it: the device and the
//! pass timer (gpu.rs), the camera, the day's light and the sky (daylight.rs, sky.rs, moon.rs,
//! stars.rs, cloud_shadow.rs), the sun's cascades (shadow.rs), GTAO (ao.rs), the passes from the
//! depth prepass to the grade (renderer.rs), the props and their materials (props.rs, msset.rs),
//! frame generation (framegen.rs) and the tracer (rt/).
//!
//! THE GAME'S LAYERS ARE NOT HERE: the terrain, the water, the plants, the building, the flames,
//! the creatures, the weather's particles and the interface are drawn by the game through the
//! [`world::World`] trait, one hook at each place in the frame where they were drawn before the
//! split, in the same order, so the game's frame is the same frame (bit for bit: RENDERING.CLAUDE.md
//! "ls_render"). With no world ([`world::NoWorld`]) the frame is the props under the sky: what
//! Material Studio's preview draws (matpreview.rs).
//!
//! The dependencies are kept to plain-data crates (ls_rt, ls_tone, ls_weather, ls_sky, ls_prof): no
//! world generator, no audio, no interface, so an embedding program stays small.

pub mod ao;
pub mod assets;
pub mod camera;
pub mod canopy_light;
pub mod cloud_shadow;
pub mod daylight;
pub mod exposure;
pub mod framegen;
pub mod gi_field;
pub mod glass;
pub mod glb;
pub mod gpu;
pub mod hiz;
pub mod horizon;
pub mod indoor;
pub mod lamp_shadow;
pub mod light_lod;
pub mod light_pool;
pub mod lit;
pub mod lit_law;
pub mod physsun;
pub mod matpreview;
pub mod modelpreview;
pub mod moon;
pub mod msset;
pub mod overlay;
pub mod props;
pub mod quality;
pub mod renderer;
pub mod rt;
pub mod shaders;
pub mod shadow;
pub mod shadow_budget;
pub mod shafts;
pub mod shot;
pub mod sky;
pub mod sss;
pub mod stars;
pub mod world;
