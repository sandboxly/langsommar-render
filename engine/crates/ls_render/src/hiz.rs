//! THE OCCLUDERS' DEPTH PYRAMID (2026-12-04; the user, of the frame inside a house: "we are not
//! drawing any trees then"). Nothing hid what a wall or a hill stands in front of: from inside
//! Storberga's house the camera's view drew the village and the forest behind the walls, ~1 ms.
//! The depth prepass now draws the terrain and the building first; this pyramid of their
//! farthest depth (hiz.wgsl) is built from it, and the CAMERA's plants are culled against it
//! (flora_cull.wgsl `occluded`) before they are drawn. Same frame, so nothing pops: a tree is
//! dropped only where this frame's own walls and ground cover all of it. The window panes are no
//! part of the prepass, so what stands behind a window is seen. The shadow views are not culled
//! (a hidden tree's shadow can fall in view).
use crate::gpu::Gpu;

/// The cull's group 1 (flora_cull.wgsl): the pyramid, and its uniform.
pub fn occ_layout(d: &wgpu::Device) -> wgpu::BindGroupLayout {
    let c = wgpu::ShaderStages::COMPUTE;
    d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("occlusion"),
        entries: &[
            wgpu::BindGroupLayoutEntry { binding: 0, visibility: c, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: false }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            wgpu::BindGroupLayoutEntry { binding: 1, visibility: c, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
        ],
    })
}

/// flora_cull.wgsl `Occ`: the (jittered) view-projection the depth was drawn with; the frame's
/// size, the pyramid's levels, and whether to cull (w).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct OccUniform {
    view_proj: [f32; 16],
    size: [f32; 4],
}

pub struct Hiz {
    from_depth: wgpu::ComputePipeline,
    down: wgpu::ComputePipeline,
    tex: wgpu::Texture,
    /// Level 0's group (the frame's depth in), then one a further level.
    binds: Vec<wgpu::BindGroup>,
    size: (u32, u32),
    occ_layout: wgpu::BindGroupLayout,
    occ_buf: wgpu::Buffer,
    occ_bind: wgpu::BindGroup,
}

impl Hiz {
    pub fn new(gpu: &Gpu) -> Hiz {
        let d = &gpu.device;
        let module = crate::shaders::module(d, "hiz.wgsl");
        let pipe = |entry: &str| d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("hi-z"), layout: None, module: &module, entry_point: Some(entry), compilation_options: Default::default(), cache: None });
        let (from_depth, down) = (pipe("from_depth"), pipe("down"));
        let occ_layout = occ_layout(d);
        let occ_buf = d.create_buffer(&wgpu::BufferDescriptor { label: Some("occlusion"), size: std::mem::size_of::<OccUniform>() as u64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let tex = Self::pyramid(gpu, 1, 1);
        let occ_bind = Self::occ_group(gpu, &occ_layout, &tex, &occ_buf);
        Hiz { from_depth, down, tex, binds: Vec::new(), size: (0, 0), occ_layout, occ_buf, occ_bind }
    }

    fn pyramid(gpu: &Gpu, w: u32, h: u32) -> wgpu::Texture {
        let mips = 32 - w.max(h).leading_zeros();
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hi-z"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        })
    }

    fn occ_group(gpu: &Gpu, layout: &wgpu::BindGroupLayout, tex: &wgpu::Texture, buf: &wgpu::Buffer) -> wgpu::BindGroup {
        let all = tex.create_view(&Default::default());
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("occlusion"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&all) }, wgpu::BindGroupEntry { binding: 1, resource: buf.as_entire_binding() }],
        })
    }

    /// A new frame size: the pyramid over `depth` (the frame's, `w` x `h`).
    pub fn resize(&mut self, gpu: &Gpu, depth: &wgpu::TextureView, w: u32, h: u32) {
        let (bw, bh) = (w.div_ceil(2).max(1), h.div_ceil(2).max(1));
        self.tex = Self::pyramid(gpu, bw, bh);
        let level = |m: u32| self.tex.create_view(&wgpu::TextureViewDescriptor { base_mip_level: m, mip_level_count: Some(1), ..Default::default() });
        let mut binds = vec![gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hi-z 0"),
            layout: &self.from_depth.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depth) }, wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&level(0)) }],
        })];
        for m in 1..self.tex.mip_level_count() {
            binds.push(gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hi-z"),
                layout: &self.down.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&level(m - 1)) }, wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&level(m)) }],
            }));
        }
        self.binds = binds;
        self.size = (w, h);
        self.occ_bind = Self::occ_group(gpu, &self.occ_layout, &self.tex, &self.occ_buf);
    }

    /// This frame's camera and whether its plants are culled against the pyramid.
    pub fn set(&self, gpu: &Gpu, view_proj: glam::Mat4, on: bool) {
        let on = on && !self.binds.is_empty();
        let u = OccUniform { view_proj: view_proj.to_cols_array(), size: [self.size.0 as f32, self.size.1 as f32, self.tex.mip_level_count() as f32, on as i32 as f32] };
        gpu.queue.write_buffer(&self.occ_buf, 0, bytemuck::bytes_of(&u));
    }

    /// Builds the pyramid from the depth drawn so far.
    pub fn build(&self, enc: &mut wgpu::CommandEncoder, writes: Option<wgpu::ComputePassTimestampWrites>) {
        if self.binds.is_empty() {
            return;
        }
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("hi-z"), timestamp_writes: writes });
        let (bw, bh) = (self.tex.width(), self.tex.height());
        for (m, bind) in self.binds.iter().enumerate() {
            pass.set_pipeline(if m == 0 { &self.from_depth } else { &self.down });
            pass.set_bind_group(0, bind, &[]);
            let (w, h) = ((bw >> m).max(1), (bh >> m).max(1));
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
    }

    /// The cull's group 1.
    pub fn occ_bind(&self) -> &wgpu::BindGroup {
        &self.occ_bind
    }
}
