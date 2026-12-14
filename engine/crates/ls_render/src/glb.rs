//! Binary glTF, as much of it as the game's models use: the placed pieces (the workbench, the
//! furniture, the shelter), all under `game/assets/staticmesh/`.
//!
//! Read: the node tree with its transforms, triangle primitives with float positions, normals
//! and uvs (interleaved or not), the vertex colour (float or normalised u8/u16: the smelter's
//! pour keeps its timetable there), u8/u16/u32 indices, and per material its name, its base
//! colour factor and its base colour image (embedded PNG/JPEG/WebP, or a file beside the glb).
//! `load_by_node` keeps a primitive WITHOUT a material apart by its node's name (smithy.glb's
//! `body`, `embers` and `water` carry none: smithies.gd tells them apart by name, up to the
//! first dot); `load` merges them into one part, as it always has.
//! NOT read: skins, animations, morph targets, cameras, sparse accessors, KHR_texture_transform
//! (the bed's duvet tiles by it and is drawn untiled). Nodes named `col_*` are the exporter's
//! colliders and are skipped.

use glam::{Mat4, Quat, Vec3};
use serde_json::Value;

pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    /// The base colour image's bytes, still encoded.
    pub image: Option<Vec<u8>>,
}

/// Everything of one material, in the model's own space (node transforms applied).
pub struct Part {
    /// The material's name, or (no material) the node's up to its first dot.
    pub name: String,
    pub material: usize,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    /// COLOR_0, linear; white where the file has none.
    pub colors: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

pub struct Model {
    pub materials: Vec<Material>,
    pub parts: Vec<Part>,
    pub min: Vec3,
    pub max: Vec3,
}

struct Doc<'a> {
    json: Value,
    bin: &'a [u8],
}

impl Doc<'_> {
    fn view(&self, index: usize) -> (&[u8], usize) {
        let v = &self.json["bufferViews"][index];
        let off = v["byteOffset"].as_u64().unwrap_or(0) as usize;
        let len = v["byteLength"].as_u64().unwrap_or(0) as usize;
        (&self.bin[off..off + len], v["byteStride"].as_u64().unwrap_or(0) as usize)
    }

    /// An accessor's elements as `n` f32 each.
    fn floats<const N: usize>(&self, accessor: &Value) -> Vec<[f32; N]> {
        let a = &self.json["accessors"][accessor.as_u64().unwrap() as usize];
        assert_eq!(a["componentType"].as_u64(), Some(5126), "only float vertex attributes are read");
        let (bytes, stride) = self.view(a["bufferView"].as_u64().unwrap() as usize);
        let off = a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let stride = if stride == 0 { N * 4 } else { stride };
        (0..a["count"].as_u64().unwrap() as usize)
            .map(|i| std::array::from_fn(|k| f32::from_le_bytes(bytes[off + i * stride + k * 4..off + i * stride + k * 4 + 4].try_into().unwrap())))
            .collect()
    }

    /// COLOR_0: three or four components, float or normalised unsigned.
    fn colors(&self, accessor: &Value) -> Vec<[f32; 4]> {
        let a = &self.json["accessors"][accessor.as_u64().unwrap() as usize];
        let comps = if a["type"].as_str() == Some("VEC3") { 3 } else { 4 };
        let (size, scale) = match a["componentType"].as_u64() {
            Some(5121) => (1, 255.0),
            Some(5123) => (2, 65535.0),
            _ => (4, 1.0),
        };
        let (bytes, stride) = self.view(a["bufferView"].as_u64().unwrap() as usize);
        let off = a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let stride = if stride == 0 { comps * size } else { stride };
        (0..a["count"].as_u64().unwrap() as usize)
            .map(|i| {
                std::array::from_fn(|k| {
                    if k >= comps {
                        return 1.0;
                    }
                    let b = &bytes[off + i * stride + k * size..];
                    match size {
                        1 => b[0] as f32 / scale,
                        2 => u16::from_le_bytes([b[0], b[1]]) as f32 / scale,
                        _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    }
                })
            })
            .collect()
    }

    fn indices(&self, accessor: &Value) -> Vec<u32> {
        let a = &self.json["accessors"][accessor.as_u64().unwrap() as usize];
        let (bytes, _) = self.view(a["bufferView"].as_u64().unwrap() as usize);
        let off = a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let n = a["count"].as_u64().unwrap() as usize;
        match a["componentType"].as_u64() {
            Some(5121) => bytes[off..off + n].iter().map(|b| *b as u32).collect(),
            Some(5123) => bytes[off..off + n * 2].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect(),
            _ => bytes[off..off + n * 4].chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        }
    }
}

fn local(node: &Value) -> Mat4 {
    if let Some(m) = node["matrix"].as_array() {
        let f: Vec<f32> = m.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
        return Mat4::from_cols_slice(&f);
    }
    let f = |k: &str, def: &[f32]| -> Vec<f32> { node[k].as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or(def.to_vec()) };
    let (t, r, s) = (f("translation", &[0.0; 3]), f("rotation", &[0.0, 0.0, 0.0, 1.0]), f("scale", &[1.0; 3]));
    Mat4::from_scale_rotation_translation(Vec3::from_slice(&s), Quat::from_slice(&r), Vec3::from_slice(&t))
}

pub fn load(path: &std::path::Path) -> Result<Model, String> {
    load_with(path, false)
}

/// The same, with the primitives that carry no material kept apart by their node's name.
pub fn load_by_node(path: &std::path::Path) -> Result<Model, String> {
    load_with(path, true)
}

fn load_with(path: &std::path::Path, by_node: bool) -> Result<Model, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 20 || &bytes[0..4] != b"glTF" {
        return Err(format!("{}: not a glb", path.display()));
    }
    let jlen = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let json: Value = serde_json::from_slice(&bytes[20..20 + jlen]).map_err(|e| format!("{}: {e}", path.display()))?;
    let bin = if bytes.len() > 28 + jlen { &bytes[28 + jlen..] } else { &[][..] };
    let doc = Doc { json, bin };
    let j = &doc.json;

    let image_bytes = |index: usize| -> Option<Vec<u8>> {
        let img = &j["images"][index];
        if let Some(uri) = img["uri"].as_str() {
            return std::fs::read(path.parent()?.join(uri)).ok();
        }
        Some(doc.view(img["bufferView"].as_u64()? as usize).0.to_vec())
    };
    let mut materials: Vec<Material> = j["materials"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|m| {
            let pbr = &m["pbrMetallicRoughness"];
            let base_color = pbr["baseColorFactor"].as_array().map(|a| std::array::from_fn(|i| a[i].as_f64().unwrap_or(1.0) as f32)).unwrap_or([1.0; 4]);
            let image = pbr["baseColorTexture"]["index"].as_u64().and_then(|t| {
                let tex = &j["textures"][t as usize];
                let src = tex["extensions"]["EXT_texture_webp"]["source"].as_u64().or(tex["source"].as_u64())?;
                image_bytes(src as usize)
            });
            Material { name: m["name"].as_str().unwrap_or("").to_string(), base_color, image }
        })
        .collect();
    if materials.is_empty() {
        materials.push(Material { name: String::new(), base_color: [0.8, 0.8, 0.8, 1.0], image: None });
    }

    let mut parts: Vec<Part> = Vec::new();
    let (mut min, mut max) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    // Walk the scene's roots; a file with no scene offers every parentless node.
    let nodes = j["nodes"].as_array().cloned().unwrap_or_default();
    let mut roots: Vec<usize> = j["scenes"][j["scene"].as_u64().unwrap_or(0) as usize]["nodes"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64().map(|v| v as usize)).collect()).unwrap_or_default();
    if roots.is_empty() {
        let children: Vec<u64> = nodes.iter().flat_map(|n| n["children"].as_array().cloned().unwrap_or_default()).filter_map(|v| v.as_u64()).collect();
        roots = (0..nodes.len()).filter(|i| !children.contains(&(*i as u64))).collect();
    }
    let mut stack: Vec<(usize, Mat4)> = roots.into_iter().map(|r| (r, Mat4::IDENTITY)).collect();
    while let Some((ni, parent)) = stack.pop() {
        let node = &nodes[ni];
        let world = parent * local(node);
        for c in node["children"].as_array().into_iter().flatten() {
            stack.push((c.as_u64().unwrap() as usize, world));
        }
        if node["name"].as_str().is_some_and(|n| n.starts_with("col_")) {
            continue;
        }
        let Some(mesh) = node["mesh"].as_u64() else { continue };
        let normal_m = world.inverse().transpose();
        for prim in j["meshes"][mesh as usize]["primitives"].as_array().into_iter().flatten() {
            if prim["mode"].as_u64().unwrap_or(4) != 4 || prim["attributes"]["POSITION"].is_null() {
                continue;
            }
            let pos: Vec<[f32; 3]> = doc.floats(&prim["attributes"]["POSITION"]);
            let nor: Vec<[f32; 3]> = if prim["attributes"]["NORMAL"].is_null() { vec![[0.0, 1.0, 0.0]; pos.len()] } else { doc.floats(&prim["attributes"]["NORMAL"]) };
            let uv: Vec<[f32; 2]> = if prim["attributes"]["TEXCOORD_0"].is_null() { vec![[0.0, 0.0]; pos.len()] } else { doc.floats(&prim["attributes"]["TEXCOORD_0"]) };
            let idx = if prim["indices"].is_null() { (0..pos.len() as u32).collect() } else { doc.indices(&prim["indices"]) };
            let col: Vec<[f32; 4]> = if prim["attributes"]["COLOR_0"].is_null() { vec![[1.0; 4]; pos.len()] } else { doc.colors(&prim["attributes"]["COLOR_0"]) };
            let material = prim["material"].as_u64().unwrap_or(0) as usize;
            let name = match prim["material"].as_u64() {
                Some(m) => materials.get(m as usize).map(|m| m.name.clone()).unwrap_or_default(),
                None if by_node => node["name"].as_str().unwrap_or("").split('.').next().unwrap_or("").to_string(),
                None => String::new(),
            };
            let part = match parts.iter_mut().find(|p| p.material == material && p.name == name) {
                Some(p) => p,
                None => {
                    parts.push(Part { name, material, positions: Vec::new(), normals: Vec::new(), uvs: Vec::new(), colors: Vec::new(), indices: Vec::new() });
                    parts.last_mut().unwrap()
                }
            };
            let base = part.positions.len() as u32;
            for p in &pos {
                let w = world.transform_point3(Vec3::from_array(*p));
                min = min.min(w);
                max = max.max(w);
                part.positions.push(w.to_array());
            }
            part.normals.extend(nor.iter().map(|n| normal_m.transform_vector3(Vec3::from_array(*n)).normalize_or_zero().to_array()));
            part.uvs.extend_from_slice(&uv);
            part.colors.extend_from_slice(&col);
            // A mirrored node flips the winding with it.
            let flip = world.determinant() < 0.0;
            for t in idx.chunks_exact(3) {
                part.indices.extend_from_slice(&if flip { [base + t[0], base + t[2], base + t[1]] } else { [base + t[0], base + t[1], base + t[2]] });
            }
        }
    }
    if parts.is_empty() {
        return Err(format!("{}: no triangles", path.display()));
    }
    Ok(Model { materials, parts, min, max })
}
