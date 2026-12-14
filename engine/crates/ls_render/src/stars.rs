//! The night sky's stars: the Yale Bright Star Catalogue (game/data/stars.bin, baked by
//! tools/make-stars.ts from tools/stars/bsc5.csv), one instanced quad a star, drawn additively
//! after the sky pass (shaders/stars.wgsl), at the far plane where nothing else was drawn.
//!
//! The sky owns it (sky.rs draws it after itself, with its own uniforms: `star_rot`, the night,
//! the twinkle's clock). Why a catalogue, why points a pixel wide and what the research found:
//! RENDERING.CLAUDE.md, "THE STARS ARE THE REAL SKY".

use crate::gpu::Gpu;
use crate::renderer::{depth_state, scene_targets};
use crate::shaders;

/// One star as stars.bin holds it: its J2000 direction and V magnitude, its linear colour.
pub const STRIDE: usize = 32;

/// stars.bin: "LSST", version 1, the count, then `count` records of eight f32, brightest first.
pub fn parse(bytes: &[u8]) -> &[u8] {
    assert!(bytes.len() >= 12 && &bytes[0..4] == b"LSST", "stars.bin: not a star file");
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    assert_eq!(version, 1, "stars.bin: version {version}");
    let n = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    assert_eq!(bytes.len(), 12 + n * STRIDE, "stars.bin: {n} stars do not fill the file");
    &bytes[12..]
}

pub struct Stars {
    pipeline: wgpu::RenderPipeline,
    stars: wgpu::Buffer,
    count: u32,
    bind: wgpu::BindGroup,
}

impl Stars {
    /// `params`: the sky's uniforms (sky_params.wgsl).
    pub fn new(gpu: &Gpu, globals_layout: &wgpu::BindGroupLayout, params: &wgpu::Buffer) -> Stars {
        use wgpu::util::DeviceExt;
        let d = &gpu.device;
        let path = crate::assets::game_dir().join("data/stars.bin");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e} (npm run bake:stars, in tools/)", path.display()));
        let records = parse(&bytes);
        let stars = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("stars"), contents: records, usage: wgpu::BufferUsages::VERTEX });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stars"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("stars"), layout: &layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }] });
        let module = shaders::module(d, "stars.wgsl");
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("stars"), bind_group_layouts: &[Some(globals_layout), Some(&layout)], immediate_size: 0 });
        // Light adds: the sky under a star is already drawn, and the star's alpha (0) leaves the
        // frame's alone.
        let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stars"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: STRIDE as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
                })],
            },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, cull_mode: None, ..Default::default() },
            // As the sky: only where the depth is still the clear value (the far plane).
            depth_stencil: Some(depth_state(false, wgpu::CompareFunction::GreaterEqual)),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &scene_targets(Some(wgpu::BlendState { color: add, alpha: add })) }),
            multiview_mask: None,
            cache: None,
        });
        Stars { pipeline, stars, count: (records.len() / STRIDE) as u32, bind }
    }

    /// In the scene pass after the sky (group 0 is the globals, already set).
    pub fn draw(&self, pass: &mut wgpu::RenderPass) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(1, &self.bind, &[]);
        pass.set_vertex_buffer(0, self.stars.slice(..));
        pass.draw(0..4, 0..self.count);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The baked catalogue: every star of the Yale catalogue with a magnitude, brightest first,
    /// Sirius at the head where the catalogue has it (RA 101.29, Dec -16.72).
    #[test]
    fn the_catalogue_is_the_yale_one_brightest_first() {
        let bytes = std::fs::read(crate::assets::game_dir().join("data/stars.bin")).unwrap();
        let r = parse(&bytes);
        let f = |i: usize, k: usize| f32::from_le_bytes(r[i * STRIDE + k * 4..i * STRIDE + k * 4 + 4].try_into().unwrap());
        assert_eq!(r.len() / STRIDE, 9096);
        assert_eq!(f(0, 3), -1.46);
        let (ra, dec) = (f(0, 1).atan2(f(0, 0)).to_degrees(), f(0, 2).asin().to_degrees());
        assert!((ra - 101.287).abs() < 0.01 && (dec + 16.716).abs() < 0.01, "Sirius at {ra} {dec}");
        assert!((1..r.len() / STRIDE).all(|i| f(i, 3) >= f(i - 1, 3)));
    }
}
