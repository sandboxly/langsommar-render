//! The sky's clock, with no engine and no world under it: the sun's curve through the game day
//! (`sun`) and the moon's astronomy (`moon`). The creatures key off the sun, the renderer lights
//! the world and draws the sky by both, so both live below either: the renderer (ls_render) is
//! used by Material Studio, which must not pull the creatures' world crates (ls_gen, ls_island)
//! to know when it is night. ls_creatures re-exports both under their old paths.
pub mod moon;
pub mod sun;
