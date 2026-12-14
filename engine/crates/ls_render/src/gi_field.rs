//! The GI's probes as the frame reads them (globals bindings 8 and 9): made with the renderer,
//! before any world, so the globals can name them. What fills them (the probes' update over a
//! world's height and albedo) is the game's (langsommar gi.rs, Godot's SDFGI ported).

use crate::gpu::Gpu;

pub const CASCADES: usize = 4;
pub const PX: usize = 9;
pub const PY: usize = 7;
pub const PER_CASCADE: usize = PX * PY * PX;
pub const HEADER: u64 = 16 * 5;
pub const PROBE_BYTES: u64 = 64;
pub const FIELD_BYTES: u64 = HEADER + (CASCADES * PER_CASCADE) as u64 * PROBE_BYTES;

/// The probes' texture as the frame reads them (common.wgsl `gi_tex`): each cascade's grid in
/// world order, its four L1 coefficients a tile apart along z.
pub const TEX_SIZE: [u32; 3] = [PX as u32, PY as u32, (PX * 4 * CASCADES) as u32];

/// The probes every lit shader reads: the buffer (globals binding 8: the cascades' header, and
/// the probes the update bounces off) and the filtered 3D texture the frame samples (binding
/// 9). Made with the renderer, before any world, so the globals can name them.
pub struct Field {
    pub buf: wgpu::Buffer,
    pub view: wgpu::TextureView,
}

impl Field {
    pub fn new(gpu: &Gpu) -> Field {
        let buf = field_buffer(gpu);
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdfgi probes"),
            size: wgpu::Extent3d { width: TEX_SIZE[0], height: TEX_SIZE[1], depth_or_array_layers: TEX_SIZE[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        Field { buf, view }
    }
}

pub fn field_buffer(gpu: &Gpu) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sdfgi probes"),
        size: FIELD_BYTES,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}
