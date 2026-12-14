//! The building's indoor light map as the lit shaders read it (indoor.wgsl, group 2): its
//! layout, and a blank one for a frame with no building (Material Studio's preview). What fills
//! it (the rooms, the eye's room, the paint's stroke) is the game's building (building.rs).

use crate::gpu::Gpu;

/// The indoor map's bind group layout (indoor.wgsl: group 2, bindings 2 and 3). The building's
/// lit pipelines and the placed pieces' both take it; wgpu treats the two identical layouts
/// as one, so the building's group binds in either.
pub fn layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    let fr = wgpu::ShaderStages::FRAGMENT;
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("building indoor"),
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 2, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2Array, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 3, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 4, visibility: fr, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            // the brush's stroke (building.wgsl `Stroke`, ls_build stroke.rs): the building's own
            wgpu::BindGroupLayoutEntry { binding: 5, visibility: fr, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ],
    })
}

/// The blank's uniforms' size: zeros, larger than the game's indoor and stroke blocks (building.rs
/// `INDOOR_UNIFORM`, `STROKE_UNIFORM` check it), so `rect.w` 0 (nothing indoors) and no stroke.
pub const BLANK_BYTES: u64 = 4096;

/// The indoor bind group of a frame with no building: a 1x1 map, an empty eye, zero uniforms.
pub fn blank(gpu: &Gpu, layout: &wgpu::BindGroupLayout) -> wgpu::BindGroup {
    use wgpu::util::DeviceExt;
    let d = &gpu.device;
    let tex = |label, format| {
        d.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    };
    let map = tex("indoor blank", wgpu::TextureFormat::Rgba32Float).create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
    let eye = tex("indoor eye blank", wgpu::TextureFormat::R32Float).create_view(&Default::default());
    let zeros = vec![0u8; BLANK_BYTES as usize];
    let buf = |label| d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &zeros, usage: wgpu::BufferUsages::UNIFORM });
    let (indoor, stroke) = (buf("indoor blank"), buf("stroke blank"));
    d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("indoor blank"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&map) },
            wgpu::BindGroupEntry { binding: 3, resource: indoor.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&eye) },
            wgpu::BindGroupEntry { binding: 5, resource: stroke.as_entire_binding() },
        ],
    })
}
