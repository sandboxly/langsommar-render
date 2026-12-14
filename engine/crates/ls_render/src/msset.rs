//! A MATERIAL STUDIO SET as it lands in the game's tree (the user, 2026-11-21: "those were
//! materials from Material Studio. We need to support them in the Rust engine as well!").
//!
//! Material Studio exports a set as `<dir>/<name>_<map>.png` (albedo, normal, roughness,
//! metallic, ao, height), and for most sets a Godot `StandardMaterial3D` beside them,
//! `<dir>/<name>.tres`, naming which maps it wears and its scalars (`roughness`, `metallic`).
//! Some sets have no .tres (the smelter's and the smithy's: their Godot scripts load the maps by
//! name). So: the .tres when there is one (its `*_texture = ExtResource(..)` lines resolved through
//! its `[ext_resource]` paths), else the files that exist. Paths are under `game/`.
//!
//! What a set's maps MEAN to a surface is the wearer's (props.rs `WEARS`, props.wgsl): this is
//! only where they are.

use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MsSet {
    pub albedo: Option<String>,
    pub normal: Option<String>,
    pub roughness: Option<String>,
    pub metallic: Option<String>,
    pub ao: Option<String>,
    /// `<name>_subsurface.png` (2026-12-08, Material Studio's subsurface channel): the colour
    /// light takes through the material (hue) and how much passes (brightness). Found by its file
    /// whether or not there is a .tres (Godot's StandardMaterial3D has no slot that means it).
    /// Worn by the SUBSURFACE kind alone (props.wgsl kind 6: hue the per-channel scattering, brightness how much passes); absent, white: grey scattering at the row's distance.
    pub subsurface: Option<String>,
    /// The .tres's scalars (Godot's defaults where it says nothing: roughness 1, metallic 0).
    /// A map present multiplies its scalar, as StandardMaterial3D does.
    pub roughness_value: f32,
    pub metallic_value: f32,
}

/// The maps a set may carry, as Material Studio names their files and as the .tres names them.
const MAPS: [(&str, &str); 5] = [("albedo", "albedo_texture"), ("normal", "normal_texture"), ("roughness", "roughness_texture"), ("metallic", "metallic_texture"), ("ao", "ao_texture")];

impl MsSet {
    fn slot(&mut self, map: &str) -> &mut Option<String> {
        match map {
            "albedo" => &mut self.albedo,
            "normal" => &mut self.normal,
            "roughness" => &mut self.roughness,
            "metallic" => &mut self.metallic,
            _ => &mut self.ao,
        }
    }

    /// The set `name` in `dir` (both under `game/`, e.g. "assets/flower_bed", "garden_soil").
    pub fn load(game: &Path, dir: &str, name: &str) -> MsSet {
        let sss = format!("{dir}/{name}_subsurface.png");
        let subsurface = game.join(&sss).exists().then_some(sss);
        let tres = game.join(dir).join(format!("{name}.tres"));
        if let Ok(text) = std::fs::read_to_string(&tres) {
            return MsSet { subsurface, ..parse_tres(&text) };
        }
        let mut set = MsSet { roughness_value: 1.0, ..Default::default() };
        for (map, _) in MAPS {
            // Material Studio's metal map is `_metallic`; the smithy's hand export says `_metal`.
            for file in [format!("{dir}/{name}_{map}.png"), format!("{dir}/{name}_metal.png")] {
                if (map != "metallic" && file.ends_with("_metal.png")) || !game.join(&file).exists() {
                    continue;
                }
                *set.slot(map) = Some(file);
                break;
            }
        }
        set.metallic_value = if set.metallic.is_some() { 1.0 } else { 0.0 };
        MsSet { subsurface, ..set }
    }
}

/// A StandardMaterial3D .tres as Material Studio writes it: `[ext_resource ... path="res://..."
/// id="..."]` lines, then `<map>_texture = ExtResource("<id>")` and the scalars.
pub fn parse_tres(text: &str) -> MsSet {
    let mut ids: HashMap<String, String> = HashMap::new();
    let attr = |line: &str, key: &str| -> Option<String> {
        let at = line.find(&format!("{key}=\""))? + key.len() + 2;
        Some(line[at..at + line[at..].find('"')?].to_string())
    };
    let mut set = MsSet { roughness_value: 1.0, ..Default::default() };
    for line in text.lines().map(str::trim) {
        if line.starts_with("[ext_resource") {
            if let (Some(path), Some(id)) = (attr(line, "path"), attr(line, "id")) {
                ids.insert(id, path.trim_start_matches("res://").to_string());
            }
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { continue };
        let (key, value) = (key.trim(), value.trim());
        if let Some((map, _)) = MAPS.iter().find(|m| m.1 == key) {
            let id = value.trim_start_matches("ExtResource(\"").trim_end_matches("\")");
            *set.slot(map) = ids.get(id).cloned();
        } else if key == "roughness" {
            set.roughness_value = value.parse().unwrap_or(1.0);
        } else if key == "metallic" {
            set.metallic_value = value.parse().unwrap_or(0.0);
        }
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    /// game/assets/flower_bed/garden_soil.tres, as Material Studio wrote it.
    #[test]
    fn the_soil_tres_names_its_four_maps() {
        let s = parse_tres(include_str!("../../../../game/assets/flower_bed/garden_soil.tres"));
        assert_eq!(s.albedo.as_deref(), Some("assets/flower_bed/garden_soil_albedo.png"));
        assert_eq!(s.normal.as_deref(), Some("assets/flower_bed/garden_soil_normal.png"));
        assert_eq!(s.roughness.as_deref(), Some("assets/flower_bed/garden_soil_roughness.png"));
        assert_eq!(s.ao.as_deref(), Some("assets/flower_bed/garden_soil_ao.png"));
        assert_eq!((s.metallic, s.roughness_value, s.metallic_value), (None, 1.0, 0.0));
    }

    /// The sets with and without a .tres, off the disk.
    #[test]
    fn sets_load_from_the_tree() {
        let game = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        let board = MsSet::load(&game, "assets/building/materials", "weathered_board");
        assert!(board.albedo.is_some() && board.normal.is_some() && board.ao.is_some());
        let brass = MsSet::load(&game, "assets/building/materials", "aged_brass");
        assert!(brass.metallic.is_some(), "{brass:?}");
        // (the smithy's hand-exported `smithy_*` set, the one `_metal` map, was never tracked and
        // is gone from the tree; the fallback stays for any such export)
        let iron = MsSet::load(&game, "assets/oilpress/materials", "press_iron");
        assert_eq!(iron.metallic.as_deref(), Some("assets/oilpress/materials/press_iron_metallic.png"));
    }
}
