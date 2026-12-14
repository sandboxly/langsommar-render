//! Frame generation's prelude (ls_rt framegen.rs) against its Rust blocks, through the naga wgpu
//! compiles shaders with: it parses, it validates bound as rt/framegen.rs binds it (both blocks
//! uniforms), and each block's size and members' offsets are the Rust record's.

use ls_rt::framegen::{Block, Motion};
use std::mem::{offset_of, size_of};

fn module() -> naga::Module {
    let src = format!(
        "{}\n{}",
        ls_rt::framegen::prelude(),
        r#"
@group(0) @binding(0) var<uniform> fb: FgBlock;
@group(0) @binding(1) var<uniform> fm: FgMotion;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    out[id.x] = fb.t + f32(fb.debug + fb.steps) + fm.inv_vp_cur[1].y + fm.vp_cur[0].x + fm.flags.z + FG_HAND_DEPTH + f32(FG_DEBUG_STILL);
}
"#
    );
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}\n{src}", e.emit_to_string(&src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
    module
}

fn layout(m: &naga::Module, name: &str) -> (u32, std::collections::HashMap<String, u32>) {
    let ty = m.types.iter().find(|(_, t)| t.name.as_deref() == Some(name)).unwrap_or_else(|| panic!("no struct {name}")).1;
    match &ty.inner {
        naga::TypeInner::Struct { members, span } => (*span, members.iter().map(|mb| (mb.name.clone().unwrap(), mb.offset)).collect()),
        _ => panic!("{name} is not a struct"),
    }
}

#[test]
fn frame_generation_blocks() {
    let m = module();
    let (size, o) = layout(&m, "FgBlock");
    assert_eq!(size as usize, size_of::<Block>());
    assert_eq!(o["debug"] as usize, offset_of!(Block, debug));
    assert_eq!(o["steps"] as usize, offset_of!(Block, steps));
    let (size, o) = layout(&m, "FgMotion");
    assert_eq!(size as usize, size_of::<Motion>());
    assert_eq!(o["vp_cur"] as usize, offset_of!(Motion, vp_cur));
    assert_eq!(o["inv_vp_cur"] as usize, offset_of!(Motion, inv_vp_cur));
    assert_eq!(o["flags"] as usize, offset_of!(Motion, flags));
}
