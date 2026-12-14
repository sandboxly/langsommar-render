//! THE TABLE: which master becomes which baked file, and how it is toned. A new toned asset is a
//! new row here, a `cargo run --release -p ls_tone`, and the engine asking for it by name
//! (`ls_tone::baked`); nothing else changes. A model worn at several tones gets one row per
//! tone.
//!
//! The masters are never written; the baked files sit in game/assets/toned/.
//!
//! The numbers are the Godot game's, cited by name, as the engine carried them until
//! 2026-11-20 (docs/rust-engine.md, "Toning baked into the textures").

use crate::ops::Tone;

/// Where the baked files live, under game/.
pub const DIR: &str = "assets/toned";

pub struct Row {
    /// The baked file's stem: `<DIR>/<name>.png`, and what the engine asks `baked` for.
    pub name: &'static str,
    /// The untouched master, under game/.
    pub master: &'static str,
    pub tone: Tone,
    /// The largest side kept (halved in linear light, as assets.rs `build_mips` halves, until
    /// it fits): the most the engine ever uploads of it, so a 4096 photo is not stored at a
    /// size nothing reads. props.rs and flora.rs (`--texmax`, 1024 by default) upload at most
    /// 2048; the viewmodel reads its 2048 map whole.
    pub max_side: u32,
}

impl Row {
    pub fn out(&self) -> String {
        format!("{DIR}/{}.png", self.name)
    }
}

const fn row(name: &'static str, master: &'static str, tone: Tone) -> Row {
    Row { name, master, tone, max_side: 2048 }
}

const fn gain_sat(gain: f32, saturation: f32) -> Tone {
    Tone { gain, saturation, ..Tone::NONE }
}

/// clay.gd/boulders.gd CLAY_TINT: "the map's orange to the icon's brick red".
const CLAY_TINT: [f32; 3] = [0.8, 0.95, 0.8];
/// The dug clay lump's, matched to the scarp's face (LANG-42; its row says how).
const LUMP_GAIN: f32 = 0.58;
const LUMP_TINT: [f32; 3] = [0.8, 1.3, 0.9];
/// boulders.gd CLAY_GAIN and CLAY_SATURATION.
const CLAY_GAIN: f32 = 1.3;
const CLAY_SATURATION: f32 = 0.6;

pub const ROWS: &[Row] = &[
    // ---- the world's stones (flora.rs, kind 5: was `grade(photo * gain, 0, saturation)`)
    // boulders.gd TONE: the gain that brings each authored boulder's photo to the old
    // vertex-coloured granite's luminance.
    row("boulder_1_albedo", "assets/staticmesh/boulder_1_albedo.jpg", gain_sat(1.94, 1.0)),
    row("boulder_2_albedo", "assets/staticmesh/boulder_2_albedo.jpg", gain_sat(1.71, 1.0)),
    row("boulder_3_albedo", "assets/staticmesh/boulder_3_albedo.jpg", gain_sat(2.00, 1.0)),
    // boulders.gd ORES: the deposits, brought to the granite's luminance; copper's 0.55 is "a
    // LOOK call, not a measured match: the turquoise of the veins shouted".
    row("ore_copper_albedo", "assets/staticmesh/ore_copper_albedo.jpg", gain_sat(1.63, 0.55)),
    row("ore_iron_albedo", "assets/staticmesh/ore_iron_albedo.jpg", gain_sat(1.82, 1.0)),
    // boulders.gd STONE_TONE / STONE_SATURATION: "at 0.3 red sits 1.2x blue". ONE row for both
    // wearers: the loose pebbles (flora.rs) and the stone mining sheds (props.rs, debris.gd).
    row("stone_chip_albedo", "assets/staticmesh/stone_chip_albedo.jpg", gain_sat(2.82, 0.3)),
    // The Karljohan (flora.rs PORCINI_HUE until 2026-11-20): Tripo's caps are an orange chestnut
    // that the warm sun turned brick red; the hue turned 0.08 rad toward yellow, toward
    // mushrooms.gd's KARL_CAP 0x8a5c31. "Taking saturation out instead (0.7) left a maroon cap
    // on a blue-grey stem; 0.15 turned the cream stem green."
    row("porcini_0_albedo", "assets/staticmesh/porcini_0_albedo.jpg", Tone { hue: 0.08, ..Tone::NONE }),
    row("porcini_1_albedo", "assets/staticmesh/porcini_1_albedo.jpg", Tone { hue: 0.08, ..Tone::NONE }),
    row("porcini_2_albedo", "assets/staticmesh/porcini_2_albedo.jpg", Tone { hue: 0.08, ..Tone::NONE }),
    // ---- what the hand carries off (props.rs, toned on the CPU at load until 2026-11-20)
    // boulders.gd LOG_GAIN / LOG_SATURATION: the log a trunk is bucked into.
    row("log_chunk_albedo", "assets/staticmesh/log_chunk_albedo.jpg", gain_sat(1.25, 0.72)),
    // boulders.gd ORE_CHUNKS: copper at "its deposit's 0.55 saturation so chunk and deposit
    // read as one ore"; iron's rust "is what keeps it apart from the greyed stone chip".
    row("ore_chunk_copper_albedo", "assets/staticmesh/ore_chunk_copper_albedo.jpg", gain_sat(1.48, 0.55)),
    row("ore_chunk_iron_albedo", "assets/staticmesh/ore_chunk_iron_albedo.jpg", gain_sat(2.35, 1.0)),
    // clay.gdshader `photo * albedo_gain * tint` after the saturation; the lump's map is the
    // darker ("0.135 against the mound's 0.289") and takes 1.9 on top. (The mound's own row went
    // with its Tripo model, LANG-38: it wears a baked Material Studio set, tools/clay_mound/.)
    // LANG-42 (2026-12-13): matched to the scarp's face (tools/clay_mound/, the damp ochre-brown
    // LANG-41 gave it), whose foot the lumps lie at. Measured in linear light over the whole map:
    // the face 0.125 0.066 0.033, the lump at 1.9 x CLAY_GAIN with CLAY_TINT 0.526 0.221 0.134,
    // 3.7 x as bright and redder (it read as orange beside the face). Now LUMP_GAIN and LUMP_TINT.
    row("clay_lump_albedo", "assets/staticmesh/clay_lump_albedo.jpg", Tone { gain: LUMP_GAIN, saturation: CLAY_SATURATION, tint: LUMP_TINT, ..Tone::NONE }),
    // kilns.gd KILN_GAIN at `_model`'s default saturation 0.6; PILE_GAIN and LUMP_GAIN at 0.25:
    // "charcoal's maps measure 0.045-0.051 ... at x1-2.7 it photographed as a blue-black hole,
    // at x10 as silver".
    row("kiln_albedo", "assets/staticmesh/kiln_albedo.jpg", gain_sat(1.0, 0.6)),
    row("charcoal_pile_albedo", "assets/staticmesh/charcoal_pile_albedo.jpg", gain_sat(4.5, 0.25)),
    row("charcoal_lump_albedo", "assets/staticmesh/charcoal_lump_albedo.jpg", gain_sat(4.0, 0.25)),
    // smelters.gd SETS and EMBERS: `albedo_gain` 4.0 on the charge's charcoal and on the embers
    // (the smelter's and the smithy's hearth: one map, one tone). The embers' emission map is
    // not a colour and is not toned.
    row("charcoal_albedo", "assets/smelter/materials/charcoal_albedo.png", gain_sat(4.0, 1.0)),
    row("embers_albedo", "assets/smelter/materials/embers_albedo.png", gain_sat(4.0, 1.0)),
    // ---- the hand (skinned.wgsl's viewmodel kind until 2026-11-20): archery.gd ARM_SATURATION,
    // viewmodel.gdshader's "saturation out before the light".
    row("bow_fp_arm_albedo", "assets/staticmesh/bow_fp_arm_albedo.jpg", gain_sat(1.0, 0.62)),
    // ---- the crafted cabinet: NOT a Godot number. The user (2026-11-20) wanted its wood
    // desaturated to sit with the cabin's boards, as the workbench's was (tools/workbench/
    // tripo_fix.py step 7: half-way to grey, x1.12; the bench's wood measured HSV saturation
    // 0.63 -> 0.33, value 0.50 -> 0.46). The cabinet's map is a brighter, more orange pine
    // (saturation 0.74, value 0.59): 0.55 of its chroma and x1.05 bring it to 0.41 and 0.54.
    // TRIED 0.45 (0.34, the bench's own number): in the cabin's cool indoor fill the cabinet's
    // slab top, a flat ochre in the map, read blue-grey slate; 0.55 keeps it a warm grey and the
    // body a brown beside the boards (docs/screenshots/rust-engine-cabinet-toned.png). The Godot
    // game, which is being retired, keeps the master's orange.
    row("cabinet_albedo", "assets/staticmesh/cabinet_albedo.jpg", gain_sat(1.05, 0.55)),
    // ---- the flower bed (props.rs WEARS). Its wood is the HOUSES' weathered board as baked: its
    // row (`flower_bed_board_albedo`, building.gdshader's grain contrast, knot floor, desaturation
    // and tint) went with the houses' runtime toning, 2026-12-02 (tools/building/materials/).
    // The sown mound: flower_beds.gd's `fresh` soil, `albedo_gain` 1.7 ("freshly turned soil is
    // drier and paler than the bed's: on the bed's own shade the mound of a just-sown seed was
    // invisible from standing height"). The bed's own soil wears the master as it is.
    row("garden_soil_fresh_albedo", "assets/flower_bed/garden_soil_albedo.png", gain_sat(1.7, 1.0)),
    // THE OIL PRESS's wood at the painting table's tone (2026-12-13, the user: "Grade the wood
    // material of the oil press to be the same tone as the painting table's"). Measured in linear
    // light, the press's mean (0.354, 0.206, 0.131), luma 0.232, against the table's wood (its
    // texels with metallic < 0.2) at (0.221, 0.145, 0.092), luma 0.157: the gain is the lumas'
    // ratio, the tint the two chromas' (each mean over its luma), so the means meet.
    // THEN (LANG-10, 2026-12-13, the user: "The oil press material also reads darker than the
    // workbench and the painting table"): the means met, the pieces did not, because the press
    // multiplies its albedo by its painted light (oilpress_export.py `paint`, the vertex COLOR, mean
    // 0.667 over the wood by area) in direct AND ambient light, where the furniture's texture AO
    // (mean 0.75) darkens only 30 % of the direct (common.wgsl AO_LIGHT_AFFECT): ~0.90 of its
    // albedo reaches the sun. So the gain is 0.678 x 0.90 / 0.667 (the press's set is authored 1.25 x
    // bright for exactly that COLOR; the first gain had taken the lift back out).
    row("press_wood_albedo", "assets/oilpress/materials/press_wood_albedo.png", Tone { gain: 0.915, tint: [0.921, 1.038, 1.034], ..Tone::NONE }),
    // ---- the bee shelf's timber (tools/skep): the houses' weathered board, SILVERED. Worn by the
    // HIGH model, which since 2026-12-08 is only the bake's source: tools/skep/skep_bake.py reads
    // this row's output into the low model's baked set (props.rs WEARS `skep`/`wood`, skep_wood). Under the single skep the houses' brown board (HSV value 0.41, saturation
    // 0.27) read as a dark varnished pedestal, half the toy look the user turned down ("looks a bit
    // like it came from a Pokemon game ... Make it more realistic"); wood left out in the weather
    // for years is grey, as the Skansen skeps' boards are. At saturation 0.4 the shelf's frame, roof
    // and back (2026-12-07) still read brown in the engine's warm 11:00 sun, a cabinet; at 0.2 they
    // are the silver-grey against which the straw's gold and the lichen show.
    row("skep_board_albedo", "assets/building/materials/weathered_board_albedo.png", gain_sat(1.7, 0.2)),
    // ---- the clay daub on the bee shelf's oldest skep (tools/skep; since 2026-12-08 baked into the
    // skeps' set, skep_skeps, as the timber's row is into skep_wood): the smelter's casting_clay,
    // paler and drier (dung and clay, dried grey-khaki in the sun). As the casting
    // clay is (HSV value 0.43, saturation 0.31) the patch read as a dark rusty hole in the straw;
    // at saturation 0.45 still an orange patch beside the straw in the 11:00 sun.
    row("skep_daub_albedo", "assets/smelter/materials/casting_clay_albedo.png", gain_sat(1.5, 0.3)),
];

/// The baked file a row names, under game/, for the engine to load as it is. Panics on a name
/// with no row: a typo must not quietly fall back to an untoned master.
pub fn baked(name: &str) -> String {
    ROWS.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("ls_tone has no row {name:?} (crates/ls_tone/src/table.rs)")).out()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_has_its_own_file() {
        let mut names: Vec<&str> = ROWS.iter().map(|r| r.name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), ROWS.len(), "two rows write one file");
        for r in ROWS {
            assert!(!r.master.starts_with(DIR), "{}: a master must not be a baked file", r.name);
        }
    }
}
