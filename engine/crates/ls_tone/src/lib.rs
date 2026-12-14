//! Toning baked into the textures (2026-11-20, docs/rust-engine.md "Toning baked into the
//! textures"). The user: "process the texture image files and save the desaturated version then
//! load it in the engine without further modification. Otherwise we end up with custom shader
//! for every color-graded asset."
//!
//! So no shader and no load path in the engine tones a texture any more. A model whose photo
//! the Godot game toned at runtime (a gain, a saturation, a hue turn, a tint) wears a file this
//! crate baked from the untouched master, by a row of [`table::ROWS`]:
//!
//! ```sh
//! cd engine && cargo run --release -p ls_tone            # bake every row
//! cd engine && cargo run --release -p ls_tone -- --check # is every baked file current?
//! cd engine && cargo run --release -p ls_tone -- stone_chip_albedo cabinet_albedo
//! ```
//!
//! - [`decode`]: the one image decoder (the engine's `assets::decode_image` is it);
//! - [`ops`]: the colour operations, in linear light, as the shaders did them;
//! - [`table`]: which master becomes which file, at which tone (a new asset is a new row);
//! - [`bake`]: a row toned, halved to its size, encoded.
//!
//! `cargo test -p ls_tone` re-bakes every row in memory and fails on a file that is missing or
//! stale (tests/current.rs).

pub mod bake;
pub mod decode;
pub mod ops;
pub mod table;

pub use table::baked;

/// game/, from this crate's own place in the tree (the tool and its test run from anywhere).
pub fn game_dir() -> std::path::PathBuf {
    if let Ok(d) = std::env::var("LS_GAME_DIR") {
        return d.into();
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../game")
}
