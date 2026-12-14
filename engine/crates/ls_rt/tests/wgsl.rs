//! The generated prelude against the Rust records, through the naga wgpu 30.0.2 compiles
//! shaders with: it parses, it validates bound as the tracer will bind it (the frame block a
//! uniform, the records storage arrays), and every struct's size and every member's offset is
//! the Rust record's. A field added on one side only fails here, not as a garbled picture.

use ls_rt::frame::RtFrame;
use ls_rt::instance::{Geom, InstanceRow};
use ls_rt::material::MatRecord;
use std::mem::{offset_of, size_of};

fn module() -> naga::Module {
    // Bound and used the way the kernels will: a uniform block and three storage arrays, read
    // in an entry point, so the validator checks each address space's layout rules.
    let src = format!(
        "{}\n{}",
        ls_rt::wgsl::prelude(),
        r#"
@group(0) @binding(0) var<uniform> rt: RtFrame;
@group(0) @binding(1) var<storage, read> mats: array<RtMaterial>;
@group(0) @binding(2) var<storage, read> rows: array<RtRow>;
@group(0) @binding(3) var<storage, read> geoms: array<RtGeom>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    var s = rt_seed(id.xy, rt.frame);
    let r = rows[id.x];
    let g = geoms[r.geom_base];
    let m = mats[g.material];
    out[id.x] = rt_rnd(&s) + f32(rt_slot(m, 3u)) + rt_row_tint(r).a + f32(rt_row_layout(r)) + m.p[2].y + rt.sun_cone + f32(rt_stride(rt_row_layout(r)) + rt_attr(RT_LAYOUT_FLORA, RT_ATTR_COLOUR).y);
}
"#
    );
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}\n{src}", e.emit_to_string(&src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    module
}

/// (size, [(member, offset)]) of a struct in the module.
fn layout(m: &naga::Module, name: &str) -> (u32, Vec<(String, u32)>) {
    let ty = m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("no struct {name}")).1;
    match &ty.inner {
        naga::TypeInner::Struct { members, span } => (*span, members.iter().map(|mb| (mb.name.clone().unwrap(), mb.offset)).collect()),
        _ => panic!("{name} is not a struct"),
    }
}

fn offsets(m: &naga::Module, name: &str) -> std::collections::HashMap<String, u32> {
    layout(m, name).1.into_iter().collect()
}

#[test]
fn the_prelude_validates() {
    module();
}

#[test]
fn material_record() {
    let m = module();
    assert_eq!(layout(&m, "RtMaterial").0 as usize, size_of::<MatRecord>());
    let o = offsets(&m, "RtMaterial");
    assert_eq!(o["kind"] as usize, offset_of!(MatRecord, kind));
    assert_eq!(o["flags"] as usize, offset_of!(MatRecord, flags));
    assert_eq!(o["cut"] as usize, offset_of!(MatRecord, cut));
    assert_eq!(o["ex"] as usize, offset_of!(MatRecord, ex));
    assert_eq!(o["slots"] as usize, offset_of!(MatRecord, slots));
    assert_eq!(o["p"] as usize, offset_of!(MatRecord, p));
}

#[test]
fn rows() {
    let m = module();
    assert_eq!(layout(&m, "RtRow").0 as usize, size_of::<InstanceRow>());
    let o = offsets(&m, "RtRow");
    assert_eq!([o["geom_base"], o["tint"], o["bits"], o["mot"]].map(|v| v as usize), [offset_of!(InstanceRow, geom_base), offset_of!(InstanceRow, tint), offset_of!(InstanceRow, bits), offset_of!(InstanceRow, mot)]);
    assert_eq!(layout(&m, "RtGeom").0 as usize, size_of::<Geom>());
    let o = offsets(&m, "RtGeom");
    assert_eq!([o["first_index"], o["base_vertex"], o["material"], o["pad"]].map(|v| v as usize), [offset_of!(Geom, first_index), offset_of!(Geom, base_vertex), offset_of!(Geom, material), offset_of!(Geom, pad)]);
}

/// Every member of the frame block, by name, at the Rust field's offset.
#[test]
fn frame_block() {
    let m = module();
    let (size, members) = layout(&m, "RtFrame");
    assert_eq!(size as usize, size_of::<RtFrame>());
    let rust: [(&str, usize); 28] = [
        ("flags", offset_of!(RtFrame, flags)),
        ("frame", offset_of!(RtFrame, frame)),
        ("view", offset_of!(RtFrame, view)),
        ("tiers", offset_of!(RtFrame, tiers)),
        ("eye_mask", offset_of!(RtFrame, eye_mask)),
        ("shadow_mask", offset_of!(RtFrame, shadow_mask)),
        ("mirror_mask", offset_of!(RtFrame, mirror_mask)),
        ("pane_mask", offset_of!(RtFrame, pane_mask)),
        ("canopy_slot", offset_of!(RtFrame, canopy_slot)),
        ("stand_slot", offset_of!(RtFrame, stand_slot)),
        ("materials", offset_of!(RtFrame, materials)),
        ("rows", offset_of!(RtFrame, rows)),
        ("sun_cone", offset_of!(RtFrame, sun_cone)),
        ("pull_base", offset_of!(RtFrame, pull_base)),
        ("pull_per_m", offset_of!(RtFrame, pull_per_m)),
        ("pull_sun", offset_of!(RtFrame, pull_sun)),
        ("keep_new", offset_of!(RtFrame, keep_new)),
        ("match_rel", offset_of!(RtFrame, match_rel)),
        ("match_abs", offset_of!(RtFrame, match_abs)),
        ("shadow_tmax", offset_of!(RtFrame, shadow_tmax)),
        ("lake_footprint", offset_of!(RtFrame, lake_footprint)),
        ("lake_kd", offset_of!(RtFrame, lake_kd)),
        ("lake_kd_floor", offset_of!(RtFrame, lake_kd_floor)),
        ("pane_tmin", offset_of!(RtFrame, pane_tmin)),
        ("sun_reach", offset_of!(RtFrame, sun_reach)),
        ("split_mask", offset_of!(RtFrame, split_mask)),
        ("pad_b", offset_of!(RtFrame, pad_b)),
        ("pad_c", offset_of!(RtFrame, pad_c)),
    ];
    assert_eq!(members.len(), rust.len(), "a member on one side only");
    // 28 four-byte members fill the block: no field the list above forgot.
    assert_eq!(rust.len() * 4, size_of::<RtFrame>());
    for ((name, off), (rn, ro)) in members.iter().zip(rust) {
        assert_eq!((name.as_str(), *off as usize), (rn, ro));
    }
}

/// The constants a shader reads are the crate's.
#[test]
fn constants_come_from_the_tables() {
    let p = ls_rt::wgsl::prelude();
    for (want, line) in [
        (ls_rt::MaterialKind::Glass as u32, "RT_KIND_GLASS"),
        (ls_rt::MatFlags::ALPHA.0, "RT_M_ALPHA"),
        (ls_rt::masks::GLASS as u32, "RT_MASK_GLASS"),
        (ls_rt::instance::TAKEN, "RT_ROW_TAKEN"),
        (ls_rt::Tier::Wind as u32, "RT_TIER_WIND"),
        // the paint (2026-12-06) grew the building's vertex by a vec4 after its uv2
        (88 / 4, "RT_BUILDING_STRIDE"),
        (64 / 4, "RT_BUILDING_UV2"),
        (72 / 4, "RT_BUILDING_PAINT"),
        (ls_rt::seed::LCG_MUL, "RT_LCG_MUL"),
        (ls_rt::masks::RAYS[1].id, "RT_RAY_SHADOW"),
        // the split shadow (2026-12-11): the foliage's bit and the solids' ray
        (ls_rt::masks::FOLIAGE as u32, "RT_MASK_FOLIAGE"),
        (ls_rt::masks::RAYS[4].id, "RT_RAY_SOLID_SHADOW"),
        (ls_rt::FrameFlags::SHADOW_SPLIT.0, "RT_FRAME_SHADOW_SPLIT"),
        (ls_rt::FrameFlags::SHADOW_SPLIT_SKIP.0, "RT_FRAME_SHADOW_SPLIT_SKIP"),
    ] {
        assert!(p.contains(&format!("const {line}: u32 = {want}u;")), "{line}");
    }
    // The f32 constants read back to the Rust values' bits.
    for (want, name) in [(ls_rt::seed::OUT_SCALE, "RT_RND_SCALE"), (ls_rt::instance::TINT_SCALE, "RT_TINT_SCALE"), (ls_rt::instance::FADE_SCALE, "RT_FADE_SCALE")] {
        let line = p.lines().find(|l| l.starts_with(&format!("const {name}: f32 = "))).unwrap_or_else(|| panic!("{name}"));
        let v: f32 = line.rsplit("= ").next().unwrap().trim_end_matches(';').parse().unwrap();
        assert_eq!(v.to_bits(), want.to_bits(), "{name}");
    }
    for (want, line) in [
        (ls_rt::instance::ROW_LAYOUT_SHIFT, "RT_ROW_LAYOUT_SHIFT"),
        (ls_rt::instance::ROW_FLAGS_MASK, "RT_ROW_FLAGS_MASK"),
        (ls_rt::seed::RXS_TOP, "RT_PCG_RXS_TOP"),
        (ls_rt::seed::RXS_BASE, "RT_PCG_RXS_BASE"),
        (ls_rt::seed::XS, "RT_PCG_XS"),
        (ls_rt::seed::OUT_SHIFT, "RT_RND_SHIFT"),
    ] {
        assert!(p.contains(&format!("const {line}: u32 = {want}u;")), "{line}");
    }
    // The layout table's functions, from the table: flora's colour is a square root, the
    // building's is not, the shore has no normal.
    assert!(p.contains("if (lay == RT_LAYOUT_FLORA && attr == RT_ATTR_COLOUR) { return vec3u(RT_FLORA_COLOUR, RT_FMT_UNORM8X4, 1u); }"));
    assert!(p.contains("if (lay == RT_LAYOUT_BUILDING && attr == RT_ATTR_COLOUR) { return vec3u(RT_BUILDING_COLOUR, RT_FMT_FLOAT32X4, 0u); }"));
    assert!(!p.contains("RT_LAYOUT_SHORE && attr == RT_ATTR_NORMAL"));
    // The rays' table: the shadow's cut one mip down, glass stopping the eye and the eye's pane
    // ray (phase 76) alone.
    assert!(p.contains("    if (ray == RT_RAY_SHADOW) { return 1.0; }"));
    assert!(p.contains("    if (ray == RT_RAY_SOLID_SHADOW) { return 1.0; }"), "the split's ray cuts a card as the shadow's does");
    assert!(p.contains(&format!("    if (ray == RT_RAY_SOLID_SHADOW) {{ return {}u; }}", ls_rt::tiers::ray_tiers(ls_rt::masks::SOLID_SHADOW_RAY))), "the split's ray skips the tiers that hold no solid");
    assert!(p.contains("    return ray == RT_RAY_EYE || ray == RT_RAY_PANE;"));
    assert!(p.contains(&format!("const RT_FMT_SNORM16X4: u32 = {}u;", ls_rt::vertex::Format::Snorm16x4.id())));
    // The helpers name the constants, not their values: below the constants, no number but
    // the 0s, 1s, 2s and 16s of the slot packing and a pointer's arithmetic.
    let body = &p[p.find("struct RtMaterial").unwrap()..];
    let helpers: String = body[body.find("fn rt_slot").unwrap()..].lines().map(|l| l.split("//").next().unwrap()).collect::<Vec<_>>().join("\n");
    for tok in helpers.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '_')) {
        if tok.starts_with(|c: char| c.is_ascii_digit()) {
            assert!(["0u", "1u", "16u", "1"].contains(&tok), "a hand-typed number {tok} in the helpers");
        }
    }
}
