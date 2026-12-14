//! THE EYE'S ADAPTATION (the lighting regrade, 2026-12-10; `exposure.wgsl`). With the physical sun
//! (physsun.rs) the scene's brightness spans what no fixed exposure holds: the stage-1 shots
//! matched the old look at 0.5 in the forest, 0.7 in the meadow and 0.8 on the shore. One compute
//! workgroup a frame meters the image the grade reads and eases a 16-byte state toward its target;
//! post.wgsl multiplies the state in BEFORE its clamp (so a bright frame's highlights come back,
//! where the old daylight exposure, applied after the clamp, greyed them).
//!
//! Levers (main.rs, the probe server's `set`): `--aesnap` the target each frame (no easing:
//! deterministic shots), `--aefixed=V` a fixed exposure, `--noae` the exposure 1 (the old look),
//! `--aelog` prints the meter every 30 frames (a readback; a probe only).

use crate::gpu::Gpu;

/// log2 of the metered luminance that maps to an exposure of 1 (RENDERING.CLAUDE.md "THE EYE'S
/// ADAPTATION": measured on the bench's poses, so the open meadow at 10:00 sits near 0.6).
pub const REF_LOG2: f32 = -3.05;
/// How much of the difference the eye takes out: 1 every scene the same grey, 0 none. Half, so a
/// forest stays darker than a beach.
pub const STRENGTH: f32 = 0.5;
/// The exposure's floor and ceiling (linear). The ceiling is 1, the light as it is: the eye only
/// stops DOWN for the physical sun's brightness, never opens up past it, so the night stays night
/// and a room as dim as it was (the old look's room was already at 1).
pub const FLOOR: f32 = 0.3;
pub const CEILING: f32 = 1.0;
/// Seconds to take ~63 % of a step toward a brighter scene (the exposure falls) and a darker one.
pub const TAU_BRIGHTER: f32 = 0.6;
pub const TAU_DARKER: f32 = 2.4;
/// How fast the meter's weight falls from the frame's centre (0 flat).
pub const CENTRE: f32 = 0.8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Adapt,
    /// The target each frame.
    Snap,
    Fixed(f32),
}

pub struct Exposure {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    state: wgpu::Buffer,
    params: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// The post pass's read of the state (post.wgsl group 3).
    pub read_layout: wgpu::BindGroupLayout,
    pub read_bind: wgpu::BindGroup,
    last: Option<std::time::Instant>,
    fresh: bool,
    pub mode: Mode,
    /// Off: the state holds 1 (the old look: `--noae`, `--albedo2`, `--oldsun`).
    pub on: bool,
    pub log: bool,
    frames: u32,
}

impl Exposure {
    pub fn new(gpu: &Gpu) -> Exposure {
        let d = &gpu.device;
        let module = crate::shaders::module(d, "exposure.wgsl");
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 1, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 2, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 3, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false }, count: None },
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("exposure"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("exposure"), layout: Some(&pl), module: &module, entry_point: Some("meter"), compilation_options: Default::default(), cache: None });
        let state = d.create_buffer(&wgpu::BufferDescriptor { label: Some("exposure state"), size: 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        gpu.queue.write_buffer(&state, 0, bytemuck::cast_slice(&[1.0f32, 0.0, 1.0, 0.0]));
        let params = d.create_buffer(&wgpu::BufferDescriptor { label: Some("exposure params"), size: 48, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let readback = d.create_buffer(&wgpu::BufferDescriptor { label: Some("exposure readback"), size: 16, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let read_layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure (read)"),
            entries: &[wgpu::BindGroupLayoutEntry { binding: 0, visibility: wgpu::ShaderStages::FRAGMENT, ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None }],
        });
        let read_bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("exposure (read)"), layout: &read_layout, entries: &[wgpu::BindGroupEntry { binding: 0, resource: state.as_entire_binding() }] });
        Exposure { pipeline, layout, state, params, readback, read_layout, read_bind, last: None, fresh: true, mode: Mode::Adapt, on: true, log: false, frames: 0 }
    }

    /// Meter `frame` (the image the grade reads, linear) and ease the state. Off, the state is 1.
    pub fn run(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, timer: &mut crate::gpu::GpuTimer, frame: &wgpu::TextureView, depth: &wgpu::TextureView) {
        let now = std::time::Instant::now();
        let dt = self.last.map_or(0.0, |l| (now - l).as_secs_f32()).min(0.1);
        self.last = Some(now);
        let (mode, fixed) = match (self.on, self.mode) {
            (false, _) => (2.0, 1.0),
            (true, Mode::Adapt) => (0.0, 1.0),
            (true, Mode::Snap) => (1.0, 1.0),
            (true, Mode::Fixed(v)) => (2.0, v),
        };
        let p: [f32; 12] = [dt, mode, fixed, self.fresh as u8 as f32, REF_LOG2, STRENGTH, FLOOR.log2(), CEILING.log2(), TAU_BRIGHTER, TAU_DARKER, CENTRE, 0.0];
        self.fresh = false;
        gpu.queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&p));
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exposure"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(frame) },
                wgpu::BindGroupEntry { binding: 1, resource: self.state.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(depth) },
            ],
        });
        let slot = timer.alloc("exposure");
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("exposure"), timestamp_writes: timer.compute_writes(slot) });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.frames += 1;
        if self.log && self.frames % 30 == 0 {
            enc.copy_buffer_to_buffer(&self.state, 0, &self.readback, 0, 16);
        }
    }

    /// After the frame's submit: `--aelog`'s print (blocks on the GPU; a probe only).
    pub fn after_submit(&self, gpu: &Gpu) {
        if !(self.log && self.frames % 30 == 0) {
            return;
        }
        let slice = self.readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        if let Ok(range) = slice.get_mapped_range() {
            let v: Vec<f32> = bytemuck::cast_slice(&range).to_vec();
            println!("AE f{} exposure {:.3} metered_log2 {:.2} target {:.3} weight {:.0}", self.frames, v[0], v[1], v[2], v[3]);
        }
        self.readback.unmap();
    }

    /// Snap on the next frame (a new world, a teleport).
    pub fn reset(&mut self) {
        self.fresh = true;
    }
}
