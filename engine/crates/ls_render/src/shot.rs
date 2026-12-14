//! A frame as a PNG: copy the texture into a buffer, wait for it, write it.

use crate::gpu::Gpu;

/// `tex` must be Rgba8UnormSrgb with COPY_SRC. Blocks until the GPU has finished.
pub fn save_png(gpu: &Gpu, tex: &wgpu::Texture, path: &std::path::Path) -> Result<(), String> {
    let (w, h, pixels) = read_rgba(gpu, tex)?;
    write_png(path, w, h, &pixels)
}

/// The texture's pixels, RGBA8, rows packed (`--ptseq` compares two frames' bytes).
pub fn read_rgba(gpu: &Gpu, tex: &wgpu::Texture) -> Result<(u32, u32, Vec<u8>), String> {
    ls_prof::scope!("shot");
    let (w, h) = (tex.width(), tex.height());
    let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shot"),
        size: (row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| e.to_string())?;
    let data = buf.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let start = (y * row) as usize;
        pixels.extend_from_slice(&data[start..start + (w * 4) as usize]);
    }
    Ok((w, h, pixels))
}

/// RGBA8 pixels as a PNG.
pub fn write_png(path: &std::path::Path, w: u32, h: u32, pixels: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(pixels).map_err(|e| e.to_string())
}

/// The change between two frames as Godot's `--ptseq` measured it (pathtracer.gd `probe`): the
/// frames as RGB8, every 7th byte, the mean absolute difference in levels and the share of those
/// bytes that moved more than 8.
pub fn seq_change(a: &[u8], b: &[u8]) -> (f64, f64) {
    let rgb = |p: &[u8]| -> Vec<u8> { p.chunks_exact(4).flat_map(|c| [c[0], c[1], c[2]]).collect() };
    let (a, b) = (rgb(a), rgb(b));
    let (mut sum, mut big, mut n) = (0u64, 0u64, 0u64);
    for i in (0..a.len().min(b.len())).step_by(7) {
        let d = a[i].abs_diff(b[i]);
        sum += d as u64;
        big += (d > 8) as u64;
        n += 1;
    }
    (sum as f64 / n.max(1) as f64, 100.0 * big as f64 / n.max(1) as f64)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_change_is_godots_measure() {
        let a = vec![10u8; 4 * 70];
        let mut b = a.clone();
        assert_eq!(super::seq_change(&a, &b), (0.0, 0.0));
        // Every red byte 20 levels up: the alpha bytes are not compared.
        for c in b.chunks_exact_mut(4) {
            c[0] = 30;
            c[3] = 0;
        }
        let (mean, big) = super::seq_change(&a, &b);
        assert!(big > 25.0 && big < 40.0, "a third of the sampled bytes are red: {big}");
        assert!((mean - 20.0 * big / 100.0).abs() < 1e-9);
    }
}
