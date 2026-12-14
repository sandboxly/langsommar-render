//! How each drawer's vertex pool is laid out, for the hit's attribute fetch.
//!
//! Metal has no hit vertex return (phase 70, measured), so a hit reads its triangle's three
//! vertices out of the drawer's own pool as a storage buffer: the instance row names the
//! layout, the geometry row the first index and base vertex. Every pool has its position as
//! Float32x3 at offset 0 (a BLAS's vertex input). One row a drawer, taken from the drawer's
//! own vertex: each drawer's own `the_vertex_is_the_layout` test (terrain.rs, flora.rs,
//! props.rs, building.rs, shore.rs) compares its stride and the attributes' offsets (props,
//! building and shore: also their sizes, from the pipeline's `vertex_attr_array!`) with its
//! row here.

/// A drawer's vertex pool.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VertexLayout {
    /// terrain.rs `Vert`: position, Snorm16x4 normal, Unorm8x4 colour, Unorm8x4 surface weights.
    Terrain = 0,
    /// flora.rs `Vert`: position, Snorm16x4 normal (w: the wind's pivot element), Float32x2 uv,
    /// Unorm8x4 colour (a: a cut's outline radius over 2 m).
    Flora = 1,
    /// props.rs: position, Float32x3 normal, Float32x2 uv, Float32x4 colour.
    Prop = 2,
    /// building.rs: position, Float32x3 normal, Float32x2 uv, Float32x4 tangent, Float32x4
    /// colour (a: the board's slot), Float32x2 uv2.
    Building = 3,
    /// shore.rs: position, Float32x3 colour.
    Shore = 4,
}

/// How an attribute is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Float32x2,
    Float32x3,
    Float32x4,
    Snorm16x4,
    Unorm8x4,
}

impl Format {
    /// The WGSL prelude's names (`RT_FMT_<name>`, numbered from 1: 0 is "none").
    pub const ALL: [(&'static str, Format); 5] = [
        ("FLOAT32X2", Format::Float32x2),
        ("FLOAT32X3", Format::Float32x3),
        ("FLOAT32X4", Format::Float32x4),
        ("SNORM16X4", Format::Snorm16x4),
        ("UNORM8X4", Format::Unorm8x4),
    ];

    /// Its number in the prelude (0 is no attribute).
    pub fn id(self) -> u32 {
        Format::ALL.iter().position(|(_, f)| *f == self).unwrap() as u32 + 1
    }

    pub const fn bytes(self) -> u32 {
        match self {
            Format::Float32x2 => 8,
            Format::Float32x3 => 12,
            Format::Float32x4 => 16,
            Format::Snorm16x4 => 8,
            Format::Unorm8x4 => 4,
        }
    }
}

/// How a stored colour becomes the linear colour the raster shader uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    /// Stored as its square root so eight bits keep the dark end: the shader squares it
    /// (terrain.wgsl and flora.wgsl `i.color.rgb * i.color.rgb`).
    Sqrt,
    /// Used as stored (props, the building, the shore).
    Raw,
}

/// One attribute: its byte offset in the vertex and its format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attr {
    pub offset: u32,
    pub format: Format,
}

const fn at(offset: u32, format: Format) -> Option<Attr> {
    Some(Attr { offset, format })
}

/// A layout's row: the stride and where the hit finds each attribute.
#[derive(Clone, Copy, Debug)]
pub struct LayoutDesc {
    pub layout: VertexLayout,
    pub name: &'static str,
    pub stride: u32,
    pub normal: Option<Attr>,
    pub uv: Option<Attr>,
    pub colour: Option<(Attr, Encoding)>,
    /// The terrain's four surface weights (sand, rock, turf, mud).
    pub surface: Option<Attr>,
    /// The building's tangent (w: the binormal's sign, Godot's handedness) and second uv (y:
    /// the height over the wall's foot, which darkens a rough board's foot).
    pub tangent: Option<Attr>,
    pub uv2: Option<Attr>,
    /// The building's paint (ls_build kit/coat.rs: rgb the coat's linear colour, negative when
    /// bare; w the part's code): pt_surface.wgsl `rt_board_albedo` lays it as the raster does.
    pub paint: Option<Attr>,
}

pub const LAYOUTS: [LayoutDesc; 5] = [
    LayoutDesc { layout: VertexLayout::Terrain, name: "TERRAIN", stride: 28, normal: at(12, Format::Snorm16x4), uv: None, colour: Some((Attr { offset: 20, format: Format::Unorm8x4 }, Encoding::Sqrt)), surface: at(24, Format::Unorm8x4), tangent: None, uv2: None, paint: None },
    LayoutDesc { layout: VertexLayout::Flora, name: "FLORA", stride: 32, normal: at(12, Format::Snorm16x4), uv: at(20, Format::Float32x2), colour: Some((Attr { offset: 28, format: Format::Unorm8x4 }, Encoding::Sqrt)), surface: None, tangent: None, uv2: None, paint: None },
    LayoutDesc { layout: VertexLayout::Prop, name: "PROP", stride: 48, normal: at(12, Format::Float32x3), uv: at(24, Format::Float32x2), colour: Some((Attr { offset: 32, format: Format::Float32x4 }, Encoding::Raw)), surface: None, tangent: None, uv2: None, paint: None },
    LayoutDesc { layout: VertexLayout::Building, name: "BUILDING", stride: 88, normal: at(12, Format::Float32x3), uv: at(24, Format::Float32x2), colour: Some((Attr { offset: 48, format: Format::Float32x4 }, Encoding::Raw)), surface: None, tangent: at(32, Format::Float32x4), uv2: at(64, Format::Float32x2), paint: at(72, Format::Float32x4) },
    LayoutDesc { layout: VertexLayout::Shore, name: "SHORE", stride: 24, normal: None, uv: None, colour: Some((Attr { offset: 12, format: Format::Float32x3 }, Encoding::Raw)), surface: None, tangent: None, uv2: None, paint: None },
];

/// The attributes a hit can ask for, by name, in the prelude's numbering (`RT_ATTR_<name>`).
pub const ATTRIBUTES: [&str; 7] = ["NORMAL", "UV", "COLOUR", "SURFACE", "TANGENT", "UV2", "PAINT"];

impl LayoutDesc {
    /// Its attributes in [`ATTRIBUTES`]' order (`None`: the layout has none).
    pub fn attrs(&self) -> [Option<Attr>; 7] {
        [self.normal, self.uv, self.colour.map(|c| c.0), self.surface, self.tangent, self.uv2, self.paint]
    }
}

impl VertexLayout {
    pub fn desc(self) -> &'static LayoutDesc {
        &LAYOUTS[self as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_in_enum_order() {
        for (i, d) in LAYOUTS.iter().enumerate() {
            assert_eq!(d.layout as usize, i);
        }
    }

    /// Every attribute lies inside the vertex, none overlaps another or the position, and every
    /// offset is 4-byte aligned (the hit reads the pool as u32 words).
    #[test]
    fn attributes_fit_their_stride() {
        for d in &LAYOUTS {
            let mut spans = vec![(0u32, 12u32)];
            for a in d.attrs().into_iter().flatten() {
                assert_eq!(a.offset % 4, 0, "{}", d.name);
                assert!(a.offset + a.format.bytes() <= d.stride, "{}", d.name);
                spans.push((a.offset, a.offset + a.format.bytes()));
            }
            spans.sort();
            for w in spans.windows(2) {
                assert!(w[0].1 <= w[1].0, "{} overlaps", d.name);
            }
            // Packed: every byte of the drawer's vertex is one of these attributes, so a drawer
            // that grows an attribute fails here until its row says where it went.
            let used: u32 = spans.iter().map(|s| s.1 - s.0).sum();
            assert_eq!(used, d.stride, "{}", d.name);
        }
    }

    /// The plan's strides (and the drawers': each drawer's `the_vertex_is_the_layout` test
    /// compares its own).
    #[test]
    fn strides() {
        assert_eq!(LAYOUTS.map(|d| d.stride), [28, 32, 48, 88, 24]);
    }
}
