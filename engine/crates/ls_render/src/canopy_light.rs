//! THE LIGHT UNDER THE TREES (2026-12-10): a map of the canopy over the world square that every
//! lit shader reads through common.wgsl (`canopy_sky` in `ambient_at`, `canopy_sun` past the
//! sun's cascades), so the open sky's light is taken away under and inside a wood, and a far wood
//! is shaded below its crowns where the shadow maps no longer reach.
//!
//! WHY (the user, on a Kingdom Come: Deliverance 2 shot: "Let's try the forest lighting thing").
//! Measured on the shots: KCD2's forest masses read a median linear luminance of 0.013-0.022 (p10
//! 0.006) under a 0.40 sky, ours 0.16-0.22 (p10 0.11) under a 0.35-0.39 one. Two of the causes are
//! here: the fill (`ambient_at`: the GI probes, which see only the terrain, or the flat sky) was the
//! open sky's under every crown, and past the last cascade (130 m at medium) every leaf and trunk
//! was fully sunlit. HOW OTHERS DO IT (checked 2026-12-10): CryEngine, KCD2's engine, traces its
//! voxelised scene for the sky's occlusion (SVOGI, Kajalin's SVOTI; Warhorse credits him for KCD's
//! lighting), but its own manual says procedural and merged vegetation cast no voxel occlusion, so
//! a wood's large-scale darkness there comes from the trees that are voxelised and from the shadow
//! maps. The nearest precedent for this map is Assassin's Creed III/IV's "World AO": the world's
//! depth rendered from above offline, blurred, and read per pixel for the large-scale sky occlusion
//! of buildings and trees (St-Amour, GDC 2013; Wronski, "Road to Next-Gen Graphics", GDC 2014).
//! RDR2 likewise bakes a large-scale AO (Bauer, "Creating the Atmospheric World of Red Dead
//! Redemption 2", SIGGRAPH 2019 Advances). Ours is built from the placed trees, not a render, so
//! the axe can change it (langsommar canopy_light.rs).
//!
//! WHAT IS HERE IS ONLY THE CORE'S HALF: the texture and its uniform row. What the map says is the
//! game's (langsommar `canopy_light.rs` builds it from the trees that stand), handed over as plain
//! data ([`CanopyMap`]). With none (Material Studio's preview, `--nocanopylight`) the map is a blank
//! texel and the row's x and y are 0: `canopy_sky` and `canopy_sun` return 1 before they read it.

use crate::gpu::Gpu;

/// The heights are stored in 8 bits as `(y - HEIGHT_BASE) / HEIGHT_SPAN`: a metre a step from
/// -16 m to 239 m (the deepest lake bed to over the highest crown on any generator), bilinear
/// between texels. common.wgsl reads the two from the row (`g.canopy.z`, `w`).
pub const HEIGHT_BASE: f32 = -16.0;
pub const HEIGHT_SPAN: f32 = 255.0;

/// The map as plain data: `size`^2 texels over the world square, rows along +z, each R = how dense
/// the canopy is over the texel (0..1, the crowns' cover, blurred), G = the canopy's top and B its
/// underside (the crowns' lowest leaves), both world heights encoded by [`encode_height`].
#[derive(Clone, Debug, Default)]
pub struct CanopyMap {
    pub size: usize,
    pub texels: Vec<[u8; 4]>,
}

pub fn encode_height(y: f32) -> u8 {
    (((y - HEIGHT_BASE) / HEIGHT_SPAN).clamp(0.0, 1.0) * 255.0).round() as u8
}

pub fn decode_height(b: u8) -> f32 {
    HEIGHT_BASE + b as f32 / 255.0 * HEIGHT_SPAN
}

/// The two strengths the shaders apply, per metre of crown along the way (common.wgsl
/// `canopy_sky`, `canopy_sun`): Beer-Lambert through `density x metres`. 0 turns either off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    pub sky: f32,
    pub sun: f32,
}

pub struct CanopyLight {
    pub view: wgpu::TextureView,
    tex: Option<wgpu::Texture>,
    size: usize,
    pub strength: Strength,
}

impl CanopyLight {
    /// No canopy anywhere: one texel that says so, and the row off.
    pub fn blank(gpu: &Gpu) -> CanopyLight {
        let (tex, view) = Self::texture(gpu, 1);
        gpu.queue.write_texture(tex.as_image_copy(), &[0, 0, 0, 0], wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) }, wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 });
        CanopyLight { view, tex: Some(tex), size: 1, strength: Strength { sky: 0.0, sun: 0.0 } }
    }

    /// The game's map, at `strength`.
    pub fn new(gpu: &Gpu, map: &CanopyMap, strength: Strength) -> CanopyLight {
        let (tex, view) = Self::texture(gpu, map.size as u32);
        let mut c = CanopyLight { view, tex: Some(tex), size: map.size, strength };
        c.write(gpu, map, (0, 0, map.size, map.size));
        c
    }

    /// Writes the texels of `map` in the rectangle (x0, z0, x1, z1) (exclusive ends): a felled tree
    /// rewrites only the ground its crown and the blur reached.
    pub fn write(&mut self, gpu: &Gpu, map: &CanopyMap, rect: (usize, usize, usize, usize)) {
        let Some(tex) = &self.tex else { return };
        if map.size != self.size {
            return;
        }
        let (x0, z0, x1, z1) = (rect.0.min(self.size), rect.1.min(self.size), rect.2.min(self.size), rect.3.min(self.size));
        if x1 <= x0 || z1 <= z0 {
            return;
        }
        let w = x1 - x0;
        let mut bytes = Vec::with_capacity(w * (z1 - z0) * 4);
        for z in z0..z1 {
            for t in &map.texels[z * self.size + x0..z * self.size + x1] {
                bytes.extend_from_slice(t);
            }
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d { x: x0 as u32, y: z0 as u32, z: 0 }, aspect: wgpu::TextureAspect::All },
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w as u32 * 4), rows_per_image: Some((z1 - z0) as u32) },
            wgpu::Extent3d { width: w as u32, height: (z1 - z0) as u32, depth_or_array_layers: 1 },
        );
    }

    /// The globals' row (`Globals::canopy`): the two strengths, then the heights' encoding.
    pub fn row(&self) -> [f32; 4] {
        [self.strength.sky, self.strength.sun, HEIGHT_BASE, HEIGHT_SPAN]
    }

    fn texture(gpu: &Gpu, size: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("canopy light"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Linear, not sRGB: the channels are a density and two heights.
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        (tex, view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_height_survives_its_byte_within_half_a_metre() {
        for y in [-16.0f32, -3.2, 0.0, 12.7, 41.3, 120.0, 239.0] {
            assert!((decode_height(encode_height(y)) - y).abs() <= 0.5, "{y}");
        }
        assert_eq!(encode_height(-40.0), 0);
        assert_eq!(encode_height(400.0), 255);
    }
}
