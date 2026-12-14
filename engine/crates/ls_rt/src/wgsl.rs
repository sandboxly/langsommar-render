//! The WGSL prelude the tracer's shaders begin with (phase 72 prepends it in shaders.rs),
//! WRITTEN FROM THIS CRATE'S TABLES: every kind, flag, mask, bit, layout offset and seed
//! constant a shader names comes from the Rust that encodes it, so the two cannot disagree
//! (the plan's rule 9: never a hand-pasted copy). `tests/wgsl.rs` parses and validates it with
//! wgpu's own naga and compares every struct's size and member offsets with the Rust record's.

use crate::agree;
use crate::frame::{DebugView, FrameFlags};
use crate::instance;
use crate::masks;
use crate::material::{MatFlags, MaterialKind, NO_SLOT};
use crate::seed;
use crate::tiers::TIERS;
use crate::vertex::{ATTRIBUTES, Encoding, Format, LAYOUTS};
use std::fmt::Write;

/// The prelude: constants, the four record structs, and the slot, seed and random helpers.
pub fn prelude() -> String {
    let mut s = String::new();
    let mut c = |name: &str, v: u32| writeln!(s, "const {name}: u32 = {v}u;").unwrap();
    // f32 constants through the same closure's string, written as Rust's shortest round-trip
    // decimal, which WGSL parses back to the same f32 (the test reads them back).
    let cf = |name: &str, v: f32| format!("const {name}: f32 = {v:?};\n");
    for k in MaterialKind::ALL {
        c(&format!("RT_KIND_{}", k.name()), k as u32);
    }
    for (n, f) in MatFlags::ALL {
        c(&format!("RT_M_{n}"), f.0);
    }
    // Phase 95a: the kinds whose back face is inside a solid (`MaterialKind::closed`), a bit a kind.
    c("RT_KINDS_CLOSED", MaterialKind::ALL.iter().filter(|k| k.closed()).fold(0, |m, k| m | 1 << *k as u32));
    c("RT_NO_SLOT", NO_SLOT as u32);
    for (n, b) in masks::ALL {
        c(&format!("RT_MASK_{n}"), b as u32);
    }
    for r in masks::RAYS {
        c(&format!("RT_RAY_{}", r.name), r.id);
    }
    for (n, b) in instance::ALL_BITS {
        c(&format!("RT_ROW_{n}"), b);
    }
    for t in TIERS {
        c(&format!("RT_TIER_{}", t.name), t.tier as u32);
    }
    for (n, f) in FrameFlags::ALL {
        c(&format!("RT_FRAME_{n}"), f.0);
    }
    for (n, v) in DebugView::ALL {
        c(&format!("RT_VIEW_{}", n.to_uppercase()), v as u32);
    }
    // A layout's stride and attribute offsets in u32 words (the pools are read as words).
    for d in LAYOUTS {
        c(&format!("RT_LAYOUT_{}", d.name), d.layout as u32);
        c(&format!("RT_{}_STRIDE", d.name), d.stride / 4);
        for (attr, a) in ATTRIBUTES.iter().zip(d.attrs()) {
            if let Some(a) = a {
                c(&format!("RT_{}_{attr}", d.name), a.offset / 4);
            }
        }
    }
    for (i, attr) in ATTRIBUTES.iter().enumerate() {
        c(&format!("RT_ATTR_{attr}"), i as u32);
    }
    c("RT_FMT_NONE", 0);
    for (n, f) in Format::ALL {
        c(&format!("RT_FMT_{n}"), f.id());
    }
    c("RT_SEED_PX_X", seed::PX_X);
    c("RT_SEED_PX_Y", seed::PX_Y);
    c("RT_SEED_FRAME", seed::FRAME);
    c("RT_LCG_MUL", seed::LCG_MUL);
    c("RT_LCG_ADD", seed::LCG_ADD);
    c("RT_PCG_MIX", seed::MIX);
    c("RT_PCG_RXS_TOP", seed::RXS_TOP);
    c("RT_PCG_RXS_BASE", seed::RXS_BASE);
    c("RT_PCG_XS", seed::XS);
    c("RT_RND_SHIFT", seed::OUT_SHIFT);
    for (n, k) in agree::CLASSES {
        c(&format!("RT_AGREE_{}", n.to_uppercase()), k as u32);
    }
    c("RT_AGREE_CLASSES", agree::CLASSES.len() as u32);
    c("RT_ROW_FLAGS_MASK", instance::ROW_FLAGS_MASK);
    c("RT_ROW_LAYOUT_SHIFT", instance::ROW_LAYOUT_SHIFT);
    for (n, v) in [("RT_RND_SCALE", seed::OUT_SCALE), ("RT_TINT_SCALE", instance::TINT_SCALE), ("RT_FADE_SCALE", instance::FADE_SCALE), ("RT_AGREE_REL", agree::REL), ("RT_AGREE_ABS", agree::ABS)] {
        s.push_str(&cf(n, v));
    }
    s.push_str(&layout_functions());
    s.push_str(&ray_functions());
    s.push_str(&order_function());
    s.push_str(BODY);
    s
}

/// `rt_stride(layout)` (u32 words a vertex) and `rt_attr(layout, attr)`: (word offset, format,
/// 1 when the colour is stored as its square root), `RT_FMT_NONE` where the layout has no such
/// attribute. Written from [`LAYOUTS`], in the constants' names: the hit's fetch decodes by
/// the format the table says, never by a layout it knows.
fn layout_functions() -> String {
    let mut s = String::from("\nfn rt_stride(lay: u32) -> u32 {\n");
    for d in LAYOUTS {
        writeln!(s, "    if (lay == RT_LAYOUT_{0}) {{ return RT_{0}_STRIDE; }}", d.name).unwrap();
    }
    s.push_str("    return 0u;\n}\n\nfn rt_attr(lay: u32, attr: u32) -> vec3u {\n");
    for d in LAYOUTS {
        for (attr, a) in ATTRIBUTES.iter().zip(d.attrs()) {
            let Some(a) = a else { continue };
            let sqrt = *attr == "COLOUR" && d.colour.is_some_and(|c| c.1 == Encoding::Sqrt);
            let fmt = Format::ALL.iter().find(|(_, f)| *f == a.format).unwrap().0;
            writeln!(s, "    if (lay == RT_LAYOUT_{0} && attr == RT_ATTR_{attr}) {{ return vec3u(RT_{0}_{attr}, RT_FMT_{fmt}, {1}u); }}", d.name, sqrt as u32).unwrap();
        }
    }
    s.push_str("    return vec3u(0u, RT_FMT_NONE, 0u);\n}\n");
    s
}

/// `rt_ray_alpha_lod(ray)` and `rt_ray_stops_on_glass(ray)`, from [`masks::RAYS`]: the any-hit
/// filter asks the ray's row, never which ray it is.
fn ray_functions() -> String {
    let mut s = String::from("\nfn rt_ray_alpha_lod(ray: u32) -> f32 {\n");
    for r in masks::RAYS {
        writeln!(s, "    if (ray == RT_RAY_{}) {{ return {:?}; }}", r.name, r.alpha_lod).unwrap();
    }
    s.push_str("    return 0.0;\n}\n\nfn rt_ray_tiers(ray: u32) -> u32 {\n");
    // The tiers a ray can meet anything in (tiers.rs `ray_tiers`): a query of a tier that holds
    // nothing the ray asks for still walks its structure.
    for r in masks::RAYS {
        writeln!(s, "    if (ray == RT_RAY_{}) {{ return {}u; }}", r.name, crate::tiers::ray_tiers(r.mask)).unwrap();
    }
    let all = crate::tiers::TIERS.iter().fold(0, |b, t| b | t.tier.bit());
    writeln!(s, "    return {all}u;\n}}\n\nfn rt_ray_stops_on_glass(ray: u32) -> bool {{").unwrap();
    let stops: Vec<String> = masks::RAYS.iter().filter(|r| r.stops_on_glass).map(|r| format!("ray == RT_RAY_{}", r.name)).collect();
    writeln!(s, "    return {};", if stops.is_empty() { "false".to_string() } else { stops.join(" || ") }).unwrap();
    s.push_str("}\n");
    s
}

/// `rt_trace_tier(k)`: the k-th tier a ray asks ([`crate::tiers::TRACE_ORDER`]).
fn order_function() -> String {
    let mut s = String::from("\nfn rt_trace_tier(k: u32) -> u32 {\n");
    for (k, t) in crate::tiers::TRACE_ORDER.iter().enumerate() {
        writeln!(s, "    if (k == {k}u) {{ return RT_TIER_{}; }}", t.desc().name).unwrap();
    }
    s.push_str("    return RT_TIER_STATIC;\n}\n");
    s
}

/// The structs and helpers. The structs' members are 4-byte scalars and vec4s only, in the
/// Rust records' order: no implicit padding in either language.
const BODY: &str = r#"
// ls_rt::MatRecord (material.rs): 96 bytes.
struct RtMaterial {
    kind: u32,
    flags: u32,
    cut: f32,
    ex: f32,
    slots: vec4u,
    p: array<vec4f, 4>,
}

// ls_rt::InstanceRow (instance.rs): the custom index's row. 16 bytes.
struct RtRow {
    geom_base: u32,
    tint: u32,
    bits: u32,
    mot: u32,
}

// ls_rt::Geom (instance.rs): one geometry of a BLAS. 16 bytes.
struct RtGeom {
    first_index: u32,
    base_vertex: u32,
    material: u32,
    pad: u32,
}

// ls_rt::RtFrame (frame.rs): 112 bytes.
struct RtFrame {
    flags: u32,
    frame: u32,
    view: u32,
    tiers: u32,
    eye_mask: u32,
    shadow_mask: u32,
    mirror_mask: u32,
    pane_mask: u32,
    canopy_slot: u32,
    stand_slot: u32,
    materials: u32,
    rows: u32,
    sun_cone: f32,
    pull_base: f32,
    pull_per_m: f32,
    pull_sun: f32,
    keep_new: f32,
    match_rel: f32,
    match_abs: f32,
    shadow_tmax: f32,
    lake_footprint: f32,
    lake_kd: f32,
    lake_kd_floor: f32,
    pane_tmin: f32,
    sun_reach: f32,
    split_mask: u32,
    pad_b: u32,
    pad_c: u32,
}

// A record's texture slot i (0..8): two u16 a word, low half first. RT_NO_SLOT: none. (The
// 16s and the 1s here are the two-u16-a-word packing itself, material.rs `MatRecord::new`.)
fn rt_slot(m: RtMaterial, i: u32) -> u32 {
    return extractBits(m.slots[i >> 1u], (i & 1u) * 16u, 16u);
}

fn rt_row_layout(r: RtRow) -> u32 {
    return (r.bits >> RT_ROW_LAYOUT_SHIFT) & RT_ROW_FLAGS_MASK;
}

// The plant's tint (flora's 0..2 scale) and how much of it is still there.
fn rt_row_tint(r: RtRow) -> vec4f {
    let t = vec4f(unpack4xU8(r.tint));
    return vec4f(t.rgb / RT_TINT_SCALE, t.a / RT_FADE_SCALE);
}

// ls_rt::seed: the state a pixel starts a frame from, and the stream off it.
fn rt_step(s: u32) -> u32 {
    return s * RT_LCG_MUL + RT_LCG_ADD;
}

fn rt_seed(px: vec2u, frame: u32) -> u32 {
    return rt_step(px.x * RT_SEED_PX_X + px.y * RT_SEED_PX_Y + frame * RT_SEED_FRAME + 1u);
}

fn rt_rnd(s: ptr<function, u32>) -> f32 {
    *s = rt_step(*s);
    let x = *s;
    var w = ((x >> ((x >> RT_PCG_RXS_TOP) + RT_PCG_RXS_BASE)) ^ x) * RT_PCG_MIX;
    w = (w >> RT_PCG_XS) ^ w;
    return f32(w >> RT_RND_SHIFT) * RT_RND_SCALE;
}
"#;
