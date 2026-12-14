//! Where the assets are, and how a texture gets from a file to the GPU.
//!
//! The assets are read in place from `game/`, the asset and data directory (docs/rust-engine.md,
//! A5; the Godot project until 2026-12-02), found from `LS_GAME_DIR`, beside the executable in a
//! packaged build, or by walking up from the working directory and the executable. Every route
//! asks for the same file the engine reads anyway: the icon atlas (`textures/icons.png`).
//! Last, the checkout this crate was built from (`CARGO_MANIFEST_DIR`'s `game/`): how a program
//! built against this crate from elsewhere (Material Studio's preview) finds the sky's files.

/// The file every route to `game/` asks for (ls_ui `art::ICONS_ATLAS`, which names the same).
pub const MARKER: &str = "textures/icons.png";

use crate::gpu::Gpu;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub fn game_dir() -> &'static Path {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        if let Ok(d) = std::env::var("LS_GAME_DIR") {
            return PathBuf::from(d);
        }
        // A packaged build (scripts/publish-build.sh): game/ beside the binary (Windows, Linux),
        // or in the app bundle's Resources/ (macOS), asked for first.
        if let Some(bin) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
            for dir in [bin.join("game"), bin.join("../Resources/game")] {
                if dir.join(MARKER).is_file() {
                    return dir;
                }
            }
        }
        let starts = [std::env::current_dir().ok(), std::env::current_exe().ok()];
        for start in starts.into_iter().flatten() {
            for dir in start.ancestors() {
                if dir.join("game").join(MARKER).is_file() {
                    return dir.join("game");
                }
            }
        }
        let built = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if built.join(MARKER).is_file() {
            return built;
        }
        panic!("cannot find game/ (set LS_GAME_DIR)");
    })
}

/// RGBA8, and the one decoder every texture is read with: ls_tone's, so a baked texture
/// (game/assets/toned/, `ls_tone::baked`) was toned from exactly the texels this would read.
pub use ls_tone::decode::Image;

/// Decode a PNG, JPEG or WebP under `game/` into RGBA8.
pub fn load_image(rel: &str) -> Image {
    let path = game_dir().join(rel);
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        let hint = if rel.starts_with(ls_tone::table::DIR) { " (a baked texture: run `cargo run --release -p ls_tone` in engine/)" } else { "" };
        panic!("{}: {e}{hint}", path.display())
    });
    decode_image(&bytes, rel)
}

/// Decode image bytes by their own magic (a glb's embedded image has no file name).
pub fn decode_image(bytes: &[u8], what: &str) -> Image {
    ls_tone::decode::decode(bytes, what)
}

pub struct Mips {
    pub srgb: bool,
    /// (width, height, RGBA8), largest first.
    pub levels: Vec<(u32, u32, Vec<u8>)>,
}

/// The whole mip chain of an image, on the CPU (so it can run on any thread).
/// `srgb`: colour data, averaged in linear light — a box filter in gamma space darkens every mip.
pub fn build_mips(img: Image, srgb: bool) -> Mips {
    let to_lin: Vec<f32> = (0..256)
        .map(|i| {
            let c = i as f32 / 255.0;
            if !srgb { c } else if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
        })
        .collect();
    // linear -> sRGB through a 4096-entry table: powf per texel is most of the cost otherwise.
    let from_lin: Vec<u8> = (0..4096)
        .map(|i| {
            let v = i as f32 / 4095.0;
            let e = if !srgb { v } else if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
            (e * 255.0 + 0.5).clamp(0.0, 255.0) as u8
        })
        .collect();
    let (mut w, mut h) = (img.w, img.h);
    let mut levels = vec![(w, h, img.rgba)];
    while w > 1 || h > 1 {
        let level = &levels.last().unwrap().2;
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = vec![0u8; (nw * nh * 4) as usize];
        for y in 0..nh {
            let (y0, y1) = ((y * 2).min(h - 1), (y * 2 + 1).min(h - 1));
            for x in 0..nw {
                let (x0, x1) = ((x * 2).min(w - 1), (x * 2 + 1).min(w - 1));
                let i = [((y0 * w + x0) * 4) as usize, ((y0 * w + x1) * 4) as usize, ((y1 * w + x0) * 4) as usize, ((y1 * w + x1) * 4) as usize];
                let o = ((y * nw + x) * 4) as usize;
                for c in 0..3 {
                    let s = to_lin[level[i[0] + c] as usize] + to_lin[level[i[1] + c] as usize] + to_lin[level[i[2] + c] as usize] + to_lin[level[i[3] + c] as usize];
                    next[o + c] = from_lin[(s * 0.25 * 4095.0 + 0.5) as usize];
                }
                next[o + 3] = ((level[i[0] + 3] as u32 + level[i[1] + 3] as u32 + level[i[2] + 3] as u32 + level[i[3] + 3] as u32 + 2) / 4) as u8;
            }
        }
        levels.push((nw, nh, next));
        w = nw;
        h = nh;
    }
    Mips { srgb, levels }
}

/// How much coverage each mip level below the first gains over the first's (a share of it per
/// level). At 0 (the first's coverage at every level) a birch stand 70 m off stood near bare,
/// its white branches over a few green specks: the crown's depth that fills a far tree is not in
/// one card. MEASURED on the stand (leaf share of the crowns' rows, 14 m / 70 m): the loosened cut
/// 0.73 / 0.71, fill 0 0.61 / 0.56, 0.05 0.66 / 0.62, 0.1 0.69 / 0.66, 0.15 0.71 / 0.68. At 0.1
/// a far stand is green and still shows its branches; near, the crowns stay open.
pub const CUTOUT_FILL: f32 = 0.1;

/// A cut-out's mip chain (2026-12-02, the user: "birch crowns appear as too dense"): every level
/// below the first has its alpha scaled so the share of texels at or over `cut` is the first
/// level's (Castano, "Computing Alpha Mipmaps", 2010). A box filter averages a leaf's edge with
/// the gap beside it, so coverage falls with each level and a far crown dissolves; the shader
/// loosened the cut by the mip to hold it (`t.a * (1 + mip * 0.25)`, nordic_tree.gdshader), which
/// over-shot: at a crown's distance every leaf grew and filled its gaps (a birch stand 57 % leaf
/// with the cut plain, 70 % loosened, and its fringe dark). Scaled here, the cut is the same at
/// every distance and the crown keeps the density it was drawn with, plus `fill` of it a level.
pub fn build_mips_cutout(img: Image, srgb: bool, cut: f32, fill: f32) -> Mips {
    let mut mips = build_mips(img, srgb);
    let thresh = (cut * 255.0).round() as u32;
    let coverage = |rgba: &[u8], scale: f32| -> f32 {
        let n = rgba.len() / 4;
        let hit = rgba.chunks_exact(4).filter(|p| ((p[3] as f32 * scale).round() as u32) >= thresh).count();
        hit as f32 / n.max(1) as f32
    };
    let target = coverage(&mips.levels[0].2, 1.0);
    for (k, level) in mips.levels.iter_mut().enumerate().skip(1) {
        let target = (target * (1.0 + fill * k as f32)).min(1.0);
        // coverage rises with the scale: bisect for the one that meets the target
        let (mut lo, mut hi) = (0.0f32, 16.0f32);
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if coverage(&level.2, mid) < target { lo = mid } else { hi = mid }
        }
        let scale = 0.5 * (lo + hi);
        for p in level.2.chunks_exact_mut(4) {
            p[3] = (p[3] as f32 * scale).round().min(255.0) as u8;
        }
    }
    mips
}

/// The texture quality option (texture_quality.gd): how many top mip levels every texture that
/// is a FILE bound to a 3D surface drops. Set when a world is built (`set_texture_drop`), read
/// by `upload_file`; what is made at runtime (the canopy map, the interface, a pivot table) is
/// uploaded by `upload_mips` and never reduced, as Godot leaves its ImageTextures alone.
static TEXTURE_DROP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// texture_quality.gd MIN_SIDE: nothing under 256 px on its short side is reduced further.
const DROP_MIN_SIDE: u32 = 256;

pub fn set_texture_drop(levels: u32) {
    TEXTURE_DROP.store(levels, std::sync::atomic::Ordering::Relaxed);
}

/// texture_quality.gd `_reduced`: the option's levels, fewer if the short side would fall
/// under 256.
fn drop_for(w: u32, h: u32) -> usize {
    let mut n = TEXTURE_DROP.load(std::sync::atomic::Ordering::Relaxed);
    while n > 0 && (w.min(h) >> n) < DROP_MIN_SIDE {
        n -= 1;
    }
    n as usize
}

/// Upload a texture read from a file: `upload_mips`, less the levels the texture quality
/// option drops.
pub fn upload_file(gpu: &Gpu, label: &str, mips: &Mips, max_dim: u32) -> wgpu::TextureView {
    upload_levels(gpu, label, mips, max_dim, drop_for(mips.levels[0].0, mips.levels[0].1))
}

/// Upload a mip chain, dropping the levels larger than `max_dim` (0: keep all).
pub fn upload_mips(gpu: &Gpu, label: &str, mips: &Mips, max_dim: u32) -> wgpu::TextureView {
    upload_levels(gpu, label, mips, max_dim, 0)
}

fn upload_levels(gpu: &Gpu, label: &str, mips: &Mips, max_dim: u32, drop: usize) -> wgpu::TextureView {
    let fit = if max_dim == 0 { 0 } else { mips.levels.iter().take_while(|l| l.0.max(l.1) > max_dim).count() };
    let skip = fit.max(drop).min(mips.levels.len() - 1);
    let levels = &mips.levels[skip..];
    let format = if mips.srgb { wgpu::TextureFormat::Rgba8UnormSrgb } else { wgpu::TextureFormat::Rgba8Unorm };
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: levels[0].0, height: levels[0].1, depth_or_array_layers: 1 },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (mip, (w, h, data)) in levels.iter().enumerate() {
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: mip as u32, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
            wgpu::Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
        );
    }
    ls_prof::count("texture MiB", levels.iter().map(|l| l.2.len()).sum::<usize>() as f64 / 1048576.0);
    tex.create_view(&Default::default())
}

/// Load, upload, and say how long it took.
pub fn texture(gpu: &Gpu, rel: &str, srgb: bool) -> wgpu::TextureView {
    ls_prof::scope!("texture");
    upload_file(gpu, rel, &build_mips(load_image(rel), srgb), 0)
}

