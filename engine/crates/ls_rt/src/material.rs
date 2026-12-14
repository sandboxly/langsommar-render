//! The material records the hit shader reads (phase 73 on), one per drawer material.
//!
//! EVERY RECORD IS ENCODED FROM THE ENGINE'S OWN UNIFORM, the bytes the raster shader of that
//! drawer is handed (flora.wgsl `Material`, building.wgsl `Material`, props.wgsl `Material`):
//! the uniform types below ARE the ones flora.rs, building.rs and props.rs fill and upload
//! (one definition, not a copy kept in step: a review found the first cut had copies),
//! never from Godot's tracer: the user's decision (2026-11-19) is that the tracer's look is
//! calibrated on its own, and a hit that reads the raster's own numbers cannot drift from it.
//! The kinds below are the raster's kinds, folded where they differ only in which textures
//! they read (flora's 5 and 6 are one [`MaterialKind::Photo`], 6 with no normal map).
//!
//! THE GODOT TRACER'S COLOUR TRAP DOES NOT EXIST HERE, by construction: pathtracer.gd read
//! shader parameters itself and had to know that a `source_color` is sRGB and a Vector3 raw
//! ("raw, the wallpaper went pale"). The engine's drawers already hand their shaders linear
//! values (building.rs converts the board's tint, flora.rs its leaf tint), and these encoders
//! copy those values verbatim (`tests` pin the copy). A colour converted here would be a
//! second conversion.
//!
//! Layout: 96 bytes, six 16-byte rows ([`MatRecord`]). The plan's 64 came from Godot's record;
//! the engine's flora material alone is 64 bytes of parameters before its seven textures, and
//! the board's is 80.

use bytemuck::{Pod, Zeroable};

/// How a hit on this material is shaded: which raster shader's branch it is.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaterialKind {
    /// terrain.wgsl `ground()`: the vertex colour, the surface weights, three photo sets and
    /// the forest floor's four. Its constants are terrain.wgsl's; the record carries slots.
    Terrain = 0,
    /// flora.wgsl kind 0: bark, the tile set blended in by height, a prop's moss.
    Bark = 1,
    /// flora.wgsl kind 1: a leaf card, alpha-cut, the leaf's own light.
    Leaf = 2,
    /// flora.wgsl kind 2: an alpha-tested solid.
    Cutout = 3,
    /// flora.wgsl kind 3: the baked ground cover, vertex colour times the plant's tint, graded.
    Cover = 4,
    /// flora.wgsl kind 4: a saw cut's end grain, drawn, no texture.
    EndGrain = 5,
    /// flora.wgsl kinds 5 and 6: a photographed model (boulder, stone, berry), times the
    /// plant's tint; 6 is the one with no normal map.
    Photo = 6,
    /// flora.wgsl kind 7: the meadow's flowers, the atlas times the plant's tint, alpha-cut.
    Flower = 7,
    /// props.wgsl kind 0: a placed piece's albedo times its colour factor and vertex colour.
    Prop = 8,
    /// props.wgsl kind 1: the smelter's and the smithy's embers, glowing (EMISSIVE).
    Embers = 9,
    /// building.wgsl `fs`: a board set (rough, planed, slate, fitting).
    Board = 10,
    /// building.wgsl `fs_glass`: the window glass.
    Glass = 11,
    /// shore.wgsl: the far bank, unlit, its baked colour.
    Shore = 12,
}

impl MaterialKind {
    pub const ALL: [MaterialKind; 13] = [
        MaterialKind::Terrain,
        MaterialKind::Bark,
        MaterialKind::Leaf,
        MaterialKind::Cutout,
        MaterialKind::Cover,
        MaterialKind::EndGrain,
        MaterialKind::Photo,
        MaterialKind::Flower,
        MaterialKind::Prop,
        MaterialKind::Embers,
        MaterialKind::Board,
        MaterialKind::Glass,
        MaterialKind::Shore,
    ];

    pub fn name(self) -> &'static str {
        match self {
            MaterialKind::Terrain => "TERRAIN",
            MaterialKind::Bark => "BARK",
            MaterialKind::Leaf => "LEAF",
            MaterialKind::Cutout => "CUTOUT",
            MaterialKind::Cover => "COVER",
            MaterialKind::EndGrain => "END_GRAIN",
            MaterialKind::Photo => "PHOTO",
            MaterialKind::Flower => "FLOWER",
            MaterialKind::Prop => "PROP",
            MaterialKind::Embers => "EMBERS",
            MaterialKind::Board => "BOARD",
            MaterialKind::Glass => "GLASS",
            MaterialKind::Shore => "SHORE",
        }
    }

    /// PHASE 95a: whether a ray that meets this kind's BACK face started inside a solid (the
    /// probe field's back-face test, gi_field.wgsl; the prelude's `RT_KINDS_CLOSED` mask). True
    /// only where the raster's winding is known and the surface closes a solid: the ground
    /// (a height field: under it is inside), the kit's boards (building.rs culls their backs),
    /// and the pack's glTF trunks and photographed stones (counter-clockwise, the format's).
    /// Everything else has no back: the sheets (leaves, cover, flowers, cut-outs, glass) are
    /// lit from either side, the props' windings are "whatever their tools wrote" (props.rs
    /// draws them unculled), the end grain's cap and the shore's haze are open sheets.
    pub fn closed(self) -> bool {
        matches!(self, MaterialKind::Terrain | MaterialKind::Bark | MaterialKind::Photo | MaterialKind::Board)
    }

    /// What each of the record's eight texture slots holds for this kind; `None` is never read.
    /// The encoders store only these (a slot the kind does not read is [`NO_SLOT`]), so the
    /// bindless table holds no texture nothing samples.
    pub fn slot_roles(self) -> [Option<&'static str>; SLOTS] {
        const N: Option<&str> = None;
        match self {
            // terrain.wgsl's sets as `ground()` reads them for the albedo. The relief's normal
            // sets are the path tracer's (77), in a second record then.
            MaterialKind::Terrain => [Some("mud"), Some("grass"), Some("sand"), Some("rock"), Some("floor_mulch"), Some("floor_moss"), Some("floor_roots"), Some("floor_leaves")],
            MaterialKind::Bark => [Some("atlas"), Some("normal"), Some("orm"), Some("tile"), Some("tile_normal"), Some("tile_orm"), Some("moss"), N],
            MaterialKind::Leaf | MaterialKind::Cutout => [Some("atlas"), Some("normal"), Some("orm"), N, N, N, N, N],
            MaterialKind::Photo => [Some("atlas"), Some("normal"), N, N, N, N, N, N],
            MaterialKind::Flower => [Some("atlas"), N, N, N, N, N, N, N],
            MaterialKind::Cover | MaterialKind::EndGrain | MaterialKind::Shore => [N; SLOTS],
            // a Material Studio set's maps where the part wears one (props.rs WEARS)
            MaterialKind::Prop => [Some("albedo"), Some("normal"), Some("ao"), Some("roughness"), Some("metallic"), N, N, N],
            MaterialKind::Embers => [Some("albedo"), N, N, N, N, N, Some("emission"), N],
            // roughness and metallic: a metal set's only ([`MatFlags::METAL`])
            MaterialKind::Board => [Some("albedo"), Some("normal"), Some("ao"), Some("roughness"), Some("metallic"), N, N, N],
            // window_glass.gdshader's ripple map, in the normal's place as the raster binds it.
            MaterialKind::Glass => [N, Some("ripple"), N, N, N, N, N, N],
        }
    }
}

/// Properties a hit branches on without decoding its kind: the any-hit filter (phase 73), the
/// mirror (76), the shadow (75). Real bits, never Godot's `+0.5` floats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
#[repr(transparent)]
pub struct MatFlags(pub u32);

impl MatFlags {
    /// Alpha-tested against `cut` in the slot-0 texture's alpha, at LOD 0 (phase 73: the
    /// raster's mip-loosened cut needs derivatives a ray does not have).
    pub const ALPHA: MatFlags = MatFlags(1);
    /// A leaf: flora.wgsl's wrapped light and its share of AO spared (`ao_relief`, p[3].x).
    pub const FOLIAGE: MatFlags = MatFlags(2);
    /// Window glass: only the eye's ray stops on it (phase 73's filter).
    pub const GLASS: MatFlags = MatFlags(4);
    /// Lit by nothing: its colour is baked (the shore's haze).
    pub const UNLIT: MatFlags = MatFlags(8);
    /// Glows by itself (the embers).
    pub const EMISSIVE: MatFlags = MatFlags(16);
    /// The albedo is times the vertex colour (decoded as the layout says: flora and terrain keep
    /// it as its square root).
    pub const VERTEX_COLOUR: MatFlags = MatFlags(32);
    /// The albedo is times the instance row's tint (flora's per-plant tint).
    pub const INSTANCE_TINT: MatFlags = MatFlags(64);
    /// Never wets (the berries in flora.wgsl; a board set's `dry`).
    pub const DRY: MatFlags = MatFlags(128);
    /// The normal turns to face the ray on a back face (props.wgsl and building.wgsl do;
    /// flora's cover keeps one normal on both faces, phase 46).
    pub const FLIP_BACK: MatFlags = MatFlags(256);
    /// Darkened under a crown by `canopy_shade` with p[0].rgb as the fill (flora's cover and
    /// flowers).
    pub const CANOPY_SHADE: MatFlags = MatFlags(512);
    /// A metal board set (building.wgsl `e.z`, the aged brass): slots 3 and 4 hold its
    /// roughness and metallic maps ([`MatRecord::metal`]).
    pub const METAL: MatFlags = MatFlags(1024);
    /// PHASE 95a: the raster's front is CLOCKWISE (Godot's convention: terrain.rs and
    /// building.rs draw with `FrontFace::Cw`; the generator and the kit wind for Godot). A ray
    /// query's `front_face` is counter-clockwise AS THE RAY SEES IT (phase 70 (a)) and the tracer
    /// takes the raster's index buffers as they are, so on these the ray's "front" is the
    /// raster's back: pt_scene.wgsl `rt_surface` turns `front` into the raster's by this bit.
    /// Phase 95's field kernel (now on `rt-advanced`) read the ray's front as the raster's and
    /// took every ray that met the ground or a wall from outside for one that started inside it
    /// (docs/rust-engine.md phase 95a). langsommar's tests pin the bit to the pipelines'
    /// `FrontFace`. (2048 was phase 92's SOLID_TO_LIGHT, the path tracer's, on `rt-advanced`.)
    pub const CLOCKWISE: MatFlags = MatFlags(4096);

    pub const ALL: [(&'static str, MatFlags); 12] = [
        ("ALPHA", MatFlags::ALPHA),
        ("FOLIAGE", MatFlags::FOLIAGE),
        ("GLASS", MatFlags::GLASS),
        ("UNLIT", MatFlags::UNLIT),
        ("EMISSIVE", MatFlags::EMISSIVE),
        ("VERTEX_COLOUR", MatFlags::VERTEX_COLOUR),
        ("INSTANCE_TINT", MatFlags::INSTANCE_TINT),
        ("DRY", MatFlags::DRY),
        ("FLIP_BACK", MatFlags::FLIP_BACK),
        ("CANOPY_SHADE", MatFlags::CANOPY_SHADE),
        ("METAL", MatFlags::METAL),
        ("CLOCKWISE", MatFlags::CLOCKWISE),
    ];

    pub const fn union(self, o: MatFlags) -> MatFlags {
        MatFlags(self.0 | o.0)
    }
    pub const fn contains(self, o: MatFlags) -> bool {
        self.0 & o.0 == o.0
    }
    /// Whether a ray must ask the any-hit filter about this material at all: what is alpha-cut
    /// and the glass (which only the eye's ray stops on). Everything else is opaque, or the
    /// traversal's cost explodes (the plan, 5).
    pub const fn asks_any_hit(self) -> bool {
        self.0 & (MatFlags::ALPHA.0 | MatFlags::GLASS.0) != 0
    }
}

impl std::ops::BitOr for MatFlags {
    type Output = MatFlags;
    fn bitor(self, o: MatFlags) -> MatFlags {
        self.union(o)
    }
}

/// Texture slots a record carries, two u16 a word.
pub const SLOTS: usize = 8;
/// A slot that holds nothing. The bindless table is far below 65535 entries (phase 70 measured
/// 384 read from one array; the island's materials hold some 200 distinct textures).
pub const NO_SLOT: u16 = 0xFFFF;

/// One material as the hit shader reads it. 96 bytes; every member 4-byte, in 16-byte rows, so
/// it is the same in a storage buffer and in WGSL (`tests/wgsl.rs` checks the offsets).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MatRecord {
    /// [`MaterialKind`].
    pub kind: u32,
    /// [`MatFlags`].
    pub flags: u32,
    /// The alpha cut (ALPHA only; 0 otherwise).
    pub cut: f32,
    /// One number a kind needs beside its rows: a board's sheen power.
    pub ex: f32,
    /// [`SLOTS`] bindless texture slots, two u16 a word, low half first; [`NO_SLOT`] for none.
    pub slots: [u32; 4],
    /// The kind's parameters, as its raster uniform holds them (see each encoder).
    pub p: [[f32; 4]; 4],
}

impl MatRecord {
    fn new(kind: MaterialKind, flags: MatFlags, cut: f32, ex: f32, slots: [Option<u16>; SLOTS], p: [[f32; 4]; 4]) -> MatRecord {
        let roles = kind.slot_roles();
        let s: [u16; SLOTS] = std::array::from_fn(|i| if roles[i].is_some() { slots[i].unwrap_or(NO_SLOT) } else { NO_SLOT });
        MatRecord { kind: kind as u32, flags: flags.0, cut, ex, slots: std::array::from_fn(|w| s[2 * w] as u32 | (s[2 * w + 1] as u32) << 16), p }
    }

    pub fn kind(&self) -> Option<MaterialKind> {
        MaterialKind::ALL.into_iter().find(|k| *k as u32 == self.kind)
    }
    pub fn flags(&self) -> MatFlags {
        MatFlags(self.flags)
    }
    /// Slot `i` (0..8), `None` where the kind reads nothing there.
    pub fn slot(&self, i: usize) -> Option<u16> {
        let s = (self.slots[i / 2] >> (16 * (i % 2))) as u16;
        (s != NO_SLOT).then_some(s)
    }

    /// The same record with every slot it holds moved up by `base`: a drawer encodes its slots
    /// as indices into its own texture list, and the tracer lays every drawer's list end to end
    /// in the bindless table (phase 72). An empty slot stays empty.
    pub fn with_slot_base(&self, base: u16) -> MatRecord {
        let mut r = *self;
        let s: [u16; SLOTS] = std::array::from_fn(|i| self.slot(i).map_or(NO_SLOT, |v| {
            let moved = v as u32 + base as u32;
            assert!(moved < NO_SLOT as u32, "texture slot {moved} past the record's u16");
            moved as u16
        }));
        r.slots = std::array::from_fn(|w| s[2 * w] as u32 | (s[2 * w + 1] as u32) << 16);
        r
    }

    /// A flora.wgsl material: its uniform verbatim, laid out as
    /// `p = [tint_gain, tile, grade, [kind.w, 0, 0, 0]]`, the kind from `kind.x`, the cut from
    /// `kind.y` where the kind is cut at all (every pack material carries 0.42 there, bark too;
    /// only kinds 1, 2 and 7 read it), and `kind.z` (1: times the instance's tint, the dead wood's; 2: times the vertex
    /// colour alone, an Arbor tree's) as flags. Textures in flora's bind order: atlas, normal, orm, tile, tile normal, tile
    /// orm, moss. `None` for an unknown kind: a new flora kind needs a row here first.
    pub fn flora(u: &FloraUniform, tex: [Option<u16>; 7]) -> Option<MatRecord> {
        let kind_x = u.kind[0].round();
        let prop_tint = u.kind[2] > 0.5;
        let tinted = MatFlags::VERTEX_COLOUR | MatFlags::INSTANCE_TINT;
        let (kind, mut flags, cut) = match kind_x as i32 {
            0 => (MaterialKind::Bark, MatFlags::default(), 0.0),
            1 => (MaterialKind::Leaf, MatFlags::ALPHA | MatFlags::FOLIAGE, u.kind[1]),
            2 => (MaterialKind::Cutout, MatFlags::ALPHA, u.kind[1]),
            3 => (MaterialKind::Cover, tinted | MatFlags::CANOPY_SHADE, 0.0),
            4 => (MaterialKind::EndGrain, MatFlags::default(), 0.0),
            5 => (MaterialKind::Photo, tinted, 0.0),
            // "The berries are not wetted, as in Godot."
            6 => (MaterialKind::Photo, tinted | MatFlags::DRY, 0.0),
            7 => (MaterialKind::Flower, MatFlags::ALPHA | tinted | MatFlags::CANOPY_SHADE, u.kind[1]),
            // A boulder in a tiling set (flora.wgsl, triplanar): traced as the photo it wore
            // before (still its atlas), a bounce's colour, not its detail.
            8 => (MaterialKind::Photo, tinted, 0.0),
            _ => return None,
        };
        // kind.z 2: an Arbor tree, times its vertex colour alone (no instance tint).
        if u.kind[2] > 1.5 {
            flags = flags | MatFlags::VERTEX_COLOUR;
        } else if prop_tint {
            flags = flags | tinted;
        }
        let mut slots = [None; SLOTS];
        slots[..7].copy_from_slice(&tex);
        // Kind 6 reads no normal map (the geometry's own normal): its slot is empty.
        if kind_x as i32 == 6 {
            slots[1] = None;
        }
        Some(MatRecord::new(kind, flags, cut, 0.0, slots, [u.tint_gain, u.tile, u.grade, [u.kind[3], 0.0, 0.0, 0.0]]))
    }

    /// A building.wgsl board set: `p = [a, b, c, [d.x, d.y, d.z, e.x]]` (uv scale, normal
    /// strength, porosity; tint, desaturation; grain contrast, knot floor, sawn, fibre; saw,
    /// check, bleach, sheen), `ex` the sheen's power (e.y), and `d.w` (never wets) as DRY.
    /// Textures: albedo, normal, ao.
    pub fn board(u: &BoardUniform, albedo: Option<u16>, normal: Option<u16>, ao: Option<u16>) -> MatRecord {
        let [a, b, c, d, e] = u.0;
        let mut flags = MatFlags::VERTEX_COLOUR | MatFlags::FLIP_BACK | MatFlags::CLOCKWISE;
        if d[3] > 0.5 {
            flags = flags | MatFlags::DRY;
        }
        MatRecord::new(MaterialKind::Board, flags, 0.0, e[1], [albedo, normal, ao, None, None, None, None, None], [a, b, c, [d[0], d[1], d[2], e[0]]])
    }

    /// A board record made a METAL (building.wgsl's `e.z`: a set with `metal` in building.rs):
    /// its roughness and metallic maps in slots 3 and 4. The uniform's metal switch is 0 or 1
    /// (the map is the metallic, as Material Studio's export has `metallic = 1.0`), so the flag
    /// is all of it the record needs.
    pub fn metal(&self, roughness: Option<u16>, metallic: Option<u16>) -> MatRecord {
        let mut s: [Option<u16>; SLOTS] = std::array::from_fn(|i| self.slot(i));
        s[3] = roughness;
        s[4] = metallic;
        MatRecord::new(MaterialKind::Board, self.flags() | MatFlags::METAL, self.cut, self.ex, s, self.p)
    }

    /// A board record with its ROUGHNESS map in slot 3 (building.wgsl: every set is lit on its
    /// roughness map since the PBR sets, 2026-12-02), not a metal.
    pub fn rough(&self, roughness: Option<u16>) -> MatRecord {
        let mut s: [Option<u16>; SLOTS] = std::array::from_fn(|i| self.slot(i));
        s[3] = roughness;
        MatRecord::new(MaterialKind::Board, self.flags(), self.cut, self.ex, s, self.p)
    }

    /// building.wgsl `fs_glass`: `p = [a, b, 0, 0]` (ior, refraction, edge fade, sheen; tint).
    /// The ripple map is its normal.
    pub fn glass(u: &BoardUniform, ripple: Option<u16>) -> MatRecord {
        let [a, b, ..] = u.0;
        MatRecord::new(MaterialKind::Glass, MatFlags::GLASS | MatFlags::FLIP_BACK | MatFlags::CLOCKWISE, 0.0, 0.0, [None, ripple, None, None, None, None, None, None], [a, b, [0.0; 4], [0.0; 4]])
    }

    /// A props.wgsl material: `p = [color.rgb kind, params, ms, pbr]`, its kind from `color.a`
    /// (also in `p[0].w`, for the soil's branch). `tex`: albedo, normal, ao, roughness, metallic
    /// (a Material Studio set's maps, props.rs `WEARS`; `None` where the part wears none) and
    /// the embers' emission. METAL when the part has a metallic map and `pbr.w` (metal_amount).
    /// The cutout (kind 4, the flower bed's plants on the meadow's atlas) cuts at `params.x`.
    /// `None` for the pour (kind 2): its vertex stage moves the metal and its fragments decide
    /// whether they exist from a timetable in the vertex colour, which no ray can follow. It
    /// stays rasterised, as the animals do, and casts no traced shadow (it casts no raster
    /// one either: props.rs draws it `late`, in no shadow pass).
    pub fn prop(u: &PropUniform, tex: [Option<u16>; 6]) -> Option<MatRecord> {
        let base = MatFlags::VERTEX_COLOUR | MatFlags::FLIP_BACK;
        let (kind, mut flags, cut) = match (u.color[3] + 0.5) as u32 {
            0 | 3 => (MaterialKind::Prop, base, 0.0),
            1 => (MaterialKind::Embers, base | MatFlags::EMISSIVE, 0.0),
            4 => (MaterialKind::Prop, base | MatFlags::ALPHA, u.params[0]),
            // SUBSURFACE (kind 6, the candle): a plain prop to the tracer; its diffusion, its glow through
            // and its flame's warmth are the raster's (props.wgsl).
            6 => (MaterialKind::Prop, base, 0.0),
            _ => return None,
        };
        if tex[4].is_some() && u.pbr[3] > 0.0 {
            flags = flags | MatFlags::METAL;
        }
        let c = u.color;
        Some(MatRecord::new(kind, flags, cut, 0.0, [tex[0], tex[1], tex[2], tex[3], tex[4], None, tex[5], None], [[c[0], c[1], c[2], c[3]], u.params, u.ms, u.pbr]))
    }

    /// terrain.wgsl's ground: its eight albedo sets in [`MaterialKind::Terrain`]'s slot order.
    /// Everything else `ground()` needs is a terrain.wgsl constant or a world map (the canopy
    /// and stand maps are the frame block's: flora's cover reads them too).
    pub fn terrain(sets: [Option<u16>; SLOTS]) -> MatRecord {
        MatRecord::new(MaterialKind::Terrain, MatFlags::VERTEX_COLOUR | MatFlags::CLOCKWISE, 0.0, 0.0, sets, [[0.0; 4]; 4])
    }

    /// shore.wgsl: unlit, its baked colour.
    pub fn shore() -> MatRecord {
        MatRecord::new(MaterialKind::Shore, MatFlags::UNLIT | MatFlags::VERTEX_COLOUR, 0.0, 0.0, [None; SLOTS], [[0.0; 4]; 4])
    }
}

/// flora.wgsl's `Material` uniform. flora.rs fills THIS type (it is flora.rs's
/// `MaterialUniform`, imported, not copied), so the raster's uniform and the record encoded
/// from it have one definition.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FloraUniform {
    pub tint_gain: [f32; 4],
    pub tile: [f32; 4],
    pub kind: [f32; 4],
    pub grade: [f32; 4],
    /// x: 1 = the material's ORM is a full one (a Material Studio material, tools/arbor
    /// `full_orm`): its green the bark's roughness, its red occludes the direct light too (by
    /// AO_LIGHT_AFFECT), its alpha a leaf's light through the blade. 0 (every other material):
    /// the ORM's red alone, on the ambient, as before. yzw: unused.
    pub maps: [f32; 4],
}

/// building.wgsl's `Material` uniform (a, b, c, d, e). building.rs builds its board sets' and
/// the glass's uniform buffers from THIS type.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct BoardUniform(pub [[f32; 4]; 5]);

/// props.wgsl's `Material` uniform. props.rs builds every part's uniform buffer from THIS type.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PropUniform {
    pub color: [f32; 4],
    pub params: [f32; 4],
    /// A Material Studio set's wear (props.rs WEARS): uv scale x, y; normal strength; porosity.
    pub ms: [f32; 4],
    /// workbench.gdshaderinc's light: specular, rough_gain, rough_bias, metal_amount.
    pub pbr: [f32; 4],
    /// The SUBSURFACE kind's row (props.rs `Subsurface`): scattering distance, thickness scale,
    /// transmission, the emitter's AO share. Zero for every other kind.
    pub sss: [f32; 4],
    /// The SUBSURFACE kind's emitter radiance (linear rgb x power). Zero for every other kind.
    pub emit: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex7() -> [Option<u16>; 7] {
        [Some(10), Some(11), Some(12), Some(13), Some(14), Some(15), Some(16)]
    }

    /// props.wgsl's `Material`: six vec4 rows (color, params, ms, pbr, and the SUBSURFACE kind's
    /// sss and emit). A row added on one side only shifts every material's numbers.
    #[test]
    fn a_prop_uniform_is_six_rows() {
        assert_eq!(std::mem::size_of::<PropUniform>(), 96);
        assert_eq!(std::mem::offset_of!(PropUniform, sss), 64);
        assert_eq!(std::mem::offset_of!(PropUniform, emit), 80);
    }

    #[test]
    fn a_record_is_six_rows() {
        assert_eq!(std::mem::size_of::<MatRecord>(), 96);
        assert_eq!(std::mem::align_of::<MatRecord>(), 4);
        assert_eq!(std::mem::offset_of!(MatRecord, slots), 16);
        assert_eq!(std::mem::offset_of!(MatRecord, p), 32);
    }

    /// The flora kinds as flora.wgsl numbers them, each to its record kind, flags and cut.
    #[test]
    fn flora_kinds_map_as_the_shader_branches() {
        let at = |k: f32, cut: f32, z: f32| MatRecord::flora(&FloraUniform { tint_gain: [0.5, 0.6, 0.7, 1.3], tile: [2.0, 3.0, 0.5, 1.0], kind: [k, cut, z, 0.25], grade: [-0.3, 0.9, 6.0, 7.0], maps: [0.0; 4] }, tex7()).unwrap();
        // Bark carries 0.42 in kind.y like every pack material and is not cut.
        let bark = at(0.0, 0.42, 0.0);
        assert_eq!((bark.kind(), bark.flags(), bark.cut), (Some(MaterialKind::Bark), MatFlags::default(), 0.0));
        let leaf = at(1.0, 0.42, 0.0);
        assert_eq!((leaf.kind(), leaf.flags(), leaf.cut), (Some(MaterialKind::Leaf), MatFlags::ALPHA | MatFlags::FOLIAGE, 0.42));
        assert_eq!(at(2.0, 0.42, 0.0).flags(), MatFlags::ALPHA);
        let cover = at(3.0, 0.0, 0.0);
        assert!(cover.flags().contains(MatFlags::VERTEX_COLOUR | MatFlags::INSTANCE_TINT | MatFlags::CANOPY_SHADE) && !cover.flags().asks_any_hit());
        assert_eq!(at(4.0, 0.0, 0.0).kind(), Some(MaterialKind::EndGrain));
        let (boulder, berry) = (at(5.0, 0.0, 0.0), at(6.0, 0.0, 0.0));
        assert_eq!((boulder.kind(), berry.kind()), (Some(MaterialKind::Photo), Some(MaterialKind::Photo)));
        assert_eq!((boulder.slot(1), berry.slot(1)), (Some(11), None), "kind 6 reads no normal map");
        assert!(berry.flags().contains(MatFlags::DRY) && !boulder.flags().contains(MatFlags::DRY));
        let flower = at(7.0, 0.5, 0.0);
        assert_eq!((flower.flags().contains(MatFlags::ALPHA | MatFlags::CANOPY_SHADE), flower.cut), (true, 0.5));
        // kind.z: the dead wood's bark is times the piece's tint.
        assert!(at(0.0, 0.42, 1.0).flags().contains(MatFlags::VERTEX_COLOUR | MatFlags::INSTANCE_TINT));
        assert!(MatRecord::flora(&FloraUniform { kind: [8.0, 0.0, 0.0, 0.0], ..Default::default() }, tex7()).is_none());
    }

    /// The parameters are the uniform's own bits: nothing converted, nothing reordered but the
    /// kind row.
    #[test]
    fn flora_parameters_are_copied_verbatim() {
        let u = FloraUniform { tint_gain: [0.123, 0.456, 0.789, 1.25], tile: [3.0, 4.0, 0.7, 1.0], kind: [1.0, 0.42, 0.0, 0.35], grade: [-0.2, 0.8, 5.0, 6.0], maps: [0.0; 4] };
        let r = MatRecord::flora(&u, tex7()).unwrap();
        assert_eq!(r.p, [u.tint_gain, u.tile, u.grade, [0.35, 0.0, 0.0, 0.0]]);
    }

    /// A kind stores only the slots it reads: a leaf's tile set and moss are not bound.
    #[test]
    fn slots_follow_the_roles() {
        let leaf = MatRecord::flora(&FloraUniform { kind: [1.0, 0.42, 0.0, 0.0], ..Default::default() }, tex7()).unwrap();
        assert_eq!((0..SLOTS).map(|i| leaf.slot(i)).collect::<Vec<_>>(), vec![Some(10), Some(11), Some(12), None, None, None, None, None]);
        let bark = MatRecord::flora(&FloraUniform::default(), tex7()).unwrap();
        assert_eq!((0..SLOTS).map(|i| bark.slot(i)).collect::<Vec<_>>(), vec![Some(10), Some(11), Some(12), Some(13), Some(14), Some(15), Some(16), None]);
        for k in MaterialKind::ALL {
            assert_eq!(k.slot_roles().len(), SLOTS);
        }
    }

    /// building.rs's rough board as it fills the uniform (srgb tint already linear there).
    #[test]
    fn a_board_keeps_every_number_the_shader_reads() {
        let u = BoardUniform([[1.0, 2.0, 0.6, 0.4], [0.9, 0.8, 0.7, 0.3], [1.4, 0.5, 1.0, 0.25], [0.06, 0.45, 0.15, 1.0], [0.0, 18.0, 0.0, 0.0]]);
        let r = MatRecord::board(&u, Some(1), Some(2), Some(3));
        assert_eq!(r.kind(), Some(MaterialKind::Board));
        assert_eq!(r.p, [u.0[0], u.0[1], u.0[2], [0.06, 0.45, 0.15, 0.0]]);
        assert_eq!(r.ex, 18.0);
        assert!(r.flags().contains(MatFlags::DRY | MatFlags::FLIP_BACK | MatFlags::VERTEX_COLOUR | MatFlags::CLOCKWISE));
        assert!(!r.flags().asks_any_hit());
        let wet = MatRecord::board(&BoardUniform([[0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.7, 18.0, 0.0, 0.0]]), None, None, None);
        assert!(!wet.flags().contains(MatFlags::DRY));
        assert_eq!(wet.p[3][3], 0.7, "the slate's sheen");
        // a plain board leaves the metal's slots empty; a metal fills them and is flagged
        assert_eq!((r.slot(3), r.slot(4), r.flags().contains(MatFlags::METAL)), (None, None, false));
        let m = r.metal(Some(4), Some(5));
        assert_eq!((m.slot(0), m.slot(2), m.slot(3), m.slot(4)), (Some(1), Some(3), Some(4), Some(5)));
        assert!(m.flags().contains(MatFlags::METAL | MatFlags::DRY) && !m.flags().asks_any_hit());
        assert_eq!((m.p, m.ex), (r.p, r.ex));
        // a dielectric set's roughness rides in slot 3 with no METAL flag
        let d = r.rough(Some(4));
        assert_eq!((d.slot(0), d.slot(3), d.slot(4), d.flags().contains(MatFlags::METAL)), (Some(1), Some(4), None, false));
        assert_eq!((d.p, d.ex, d.flags()), (r.p, r.ex, r.flags()));
    }

    #[test]
    fn glass_asks_the_filter_and_keeps_its_ripple() {
        let g = MatRecord::glass(&BoardUniform([[1.52, 0.45, 0.035, 0.7], [0.86, 0.94, 0.88, 0.0], [0.0; 4], [0.0; 4], [0.0; 4]]), Some(7));
        assert!(g.flags().contains(MatFlags::GLASS | MatFlags::CLOCKWISE) && g.flags().asks_any_hit());
        assert_eq!((g.slot(0), g.slot(1)), (None, Some(7)));
        assert_eq!(g.p[0], [1.52, 0.45, 0.035, 0.7]);
    }

    #[test]
    fn props_kinds_and_the_pour_left_out() {
        let tex = |k: u16| [Some(k), Some(k + 1), Some(k + 2), Some(k + 3), Some(k + 4), Some(k + 5)];
        let plain = MatRecord::prop(&PropUniform { color: [1.0, 0.9, 0.8, 0.0], ..Default::default() }, tex(4)).unwrap();
        assert_eq!((plain.kind(), plain.slot(0), plain.slot(1), plain.slot(6)), (Some(MaterialKind::Prop), Some(4), Some(5), None));
        assert!(!plain.flags().contains(MatFlags::METAL), "a metallic map without metal_amount is not a metal");
        let metal = MatRecord::prop(&PropUniform { color: [1.0; 4].map(|_| 0.0), pbr: [0.5, 1.0, 0.0, 1.0], ..Default::default() }, tex(4)).unwrap();
        assert!(metal.flags().contains(MatFlags::METAL) && metal.slot(4) == Some(8));
        let embers = MatRecord::prop(&PropUniform { color: [4.0, 4.0, 4.0, 1.0], ..Default::default() }, tex(4)).unwrap();
        assert_eq!((embers.kind(), embers.slot(6)), (Some(MaterialKind::Embers), Some(9)));
        assert!(embers.flags().contains(MatFlags::EMISSIVE));
        let cut = MatRecord::prop(&PropUniform { color: [1.0, 1.0, 1.0, 4.0], params: [0.4, 0.0, 0.0, 0.0], ..Default::default() }, tex(4)).unwrap();
        assert!(cut.flags().contains(MatFlags::ALPHA) && cut.cut == 0.4);
        assert!(MatRecord::prop(&PropUniform { color: [1.0, 1.0, 1.0, 2.0], params: [0.3, 0.0, 0.0, 0.0], ..Default::default() }, tex(4)).is_none());
    }

    #[test]
    fn terrain_and_shore() {
        let t = MatRecord::terrain(std::array::from_fn(|i| Some(i as u16 + 100)));
        assert_eq!((0..SLOTS).map(|i| t.slot(i).unwrap()).collect::<Vec<_>>(), (100..108).collect::<Vec<_>>());
        assert!(t.flags().contains(MatFlags::CLOCKWISE), "the generator winds for Godot");
        let s = MatRecord::shore();
        assert!(s.flags().contains(MatFlags::UNLIT) && (0..SLOTS).all(|i| s.slot(i).is_none()));
        assert!(!s.flags().contains(MatFlags::CLOCKWISE));
    }

    #[test]
    fn slots_move_up_and_empty_ones_stay_empty() {
        let leaf = MatRecord::flora(&FloraUniform { kind: [1.0, 0.42, 0.0, 0.0], ..Default::default() }, tex7()).unwrap();
        let moved = leaf.with_slot_base(100);
        assert_eq!((0..SLOTS).map(|i| moved.slot(i)).collect::<Vec<_>>(), vec![Some(110), Some(111), Some(112), None, None, None, None, None]);
        assert_eq!((moved.kind, moved.flags, moved.p), (leaf.kind, leaf.flags, leaf.p));
    }

    #[test]
    fn flag_bits_are_distinct() {
        let mut all = 0;
        for (_, f) in MatFlags::ALL {
            assert_eq!(f.0.count_ones(), 1);
            assert_eq!(all & f.0, 0);
            all |= f.0;
        }
    }
}
