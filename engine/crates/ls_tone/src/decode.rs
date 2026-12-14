//! Image bytes to RGBA8: the ONE decoder. The engine's `assets::decode_image` is this function,
//! and the bake reads its masters with it, so a baked texel is toned from exactly the texel the
//! engine used to tone on the GPU (another JPEG decoder rounds its IDCT differently: libjpeg's
//! and zune's disagree by a level on a few percent of a photo's texels).

pub struct Image {
    pub w: u32,
    pub h: u32,
    /// RGBA, 8 bits.
    pub rgba: Vec<u8>,
}

/// Decode a PNG, JPEG or WebP by its own magic (a glb's embedded image has no file name).
/// `what` names it in a panic.
pub fn decode(bytes: &[u8], what: &str) -> Image {
    if bytes.starts_with(&[0xff, 0xd8]) {
        let mut dec = zune_jpeg::JpegDecoder::new(std::io::Cursor::new(bytes));
        let px = dec.decode().unwrap_or_else(|e| panic!("{what}: {e}"));
        let info = dec.info().unwrap();
        let n = (info.width as usize) * (info.height as usize);
        let comps = px.len() / n;
        let mut rgba = Vec::with_capacity(n * 4);
        for p in px.chunks_exact(comps) {
            let (r, g, b) = if comps >= 3 { (p[0], p[1], p[2]) } else { (p[0], p[0], p[0]) };
            rgba.extend_from_slice(&[r, g, b, 255]);
        }
        return Image { w: info.width as u32, h: info.height as u32, rgba };
    }
    if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let mut dec = image_webp::WebPDecoder::new(std::io::Cursor::new(bytes)).unwrap_or_else(|e| panic!("{what}: {e}"));
        let (w, h) = dec.dimensions();
        let mut buf = vec![0; dec.output_buffer_size().unwrap_or_else(|| panic!("{what}: too large"))];
        dec.read_image(&mut buf).unwrap_or_else(|e| panic!("{what}: {e}"));
        let rgba = if dec.has_alpha() { buf } else { buf.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect() };
        return Image { w, h, rgba };
    }
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = dec.read_info().unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut buf = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap_or_else(|e| panic!("{what}: {e}"));
    let px = &buf[..info.buffer_size()];
    let n = (info.width * info.height) as usize;
    let mut rgba = Vec::with_capacity(n * 4);
    match info.color_type {
        png::ColorType::Rgba => rgba.extend_from_slice(px),
        png::ColorType::Rgb => px.chunks_exact(3).for_each(|p| rgba.extend_from_slice(&[p[0], p[1], p[2], 255])),
        png::ColorType::Grayscale => px.iter().for_each(|p| rgba.extend_from_slice(&[*p, *p, *p, 255])),
        png::ColorType::GrayscaleAlpha => px.chunks_exact(2).for_each(|p| rgba.extend_from_slice(&[p[0], p[0], p[0], p[1]])),
        png::ColorType::Indexed => unreachable!("EXPAND removes palettes"),
    }
    Image { w: info.width, h: info.height, rgba }
}

/// Read and decode a file.
pub fn load(path: &std::path::Path) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    decode(&bytes, &path.display().to_string())
}

/// Write RGBA8 as a PNG: RGB when every texel is opaque (a photo's alpha is all 255, and a
/// channel of 255s still costs its share of the deflate).
pub fn write_png(path: &std::path::Path, img: &Image) {
    let opaque = img.rgba.chunks_exact(4).all(|p| p[3] == 255);
    let file = std::fs::File::create(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), img.w, img.h);
    enc.set_color(if opaque { png::ColorType::Rgb } else { png::ColorType::Rgba });
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::High);
    // The bytes are sRGB-encoded colour; say so, as the masters' exporters do.
    enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let mut w = enc.write_header().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let data: Vec<u8> = if opaque { img.rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect() } else { img.rgba.clone() };
    w.write_image_data(&data).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}
