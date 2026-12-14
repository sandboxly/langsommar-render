//! Does the scene in the acceleration structures stand where the raster drew it? (Phase 72's
//! check, "measure, do not eyeball".) The debug kernel traces the primary ray of every pixel
//! through the same jittered matrix the raster used, reads the raster's depth at that pixel, and
//! counts the pixel into one [`Class`]; `--rtview=agree` paints the same classes.
//!
//! What is EXPECTED to disagree, so the numbers can be read: whatever the raster draws and the
//! hybrid structures leave out (the grass and the flowers, the animals, the fliers, the ghosts,
//! the sky's own depth); the structures' rest pose against the raster's wind sway; the tracer's
//! LOD 0 against the raster's far levels of detail and billboards; and the leaves' edges, which
//! the raster resolves by alpha-to-coverage while the trace cuts at the record's `cut` (the
//! alpha test is in `rt_accept` since phase 72, at LOD 0). What must NOT disagree: the ground,
//! the trunks, the boulders, the building.

/// A pixel's class. The order is the stats buffer's (one u32 counter each).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Both hit, within [`REL`] x distance + [`ABS`].
    Agree = 0,
    /// Both hit; the traced surface is nearer than the raster's.
    Nearer = 1,
    /// Both hit; the traced surface is farther.
    Farther = 2,
    /// The raster drew something; the ray met nothing.
    RasterOnly = 3,
    /// The ray met something where the raster drew no depth: a leaf's edge the raster's
    /// alpha-to-coverage left open and the trace's alpha cut keeps, a branch the wind has
    /// swayed out of that pixel, or a LOD 0 crown wider than the raster's far level or
    /// billboard (the far shore is drawn depth-tested, so it is not here).
    TraceOnly = 4,
    /// Neither: the sky.
    Sky = 5,
}

pub const CLASSES: [(&str, Class); 6] = [
    ("agree", Class::Agree),
    ("nearer", Class::Nearer),
    ("farther", Class::Farther),
    ("raster_only", Class::RasterOnly),
    ("trace_only", Class::TraceOnly),
    ("sky", Class::Sky),
];

/// The tolerance: 1 % of the distance plus 5 cm. The traced and the rasterised triangle are the
/// same triangle, so within a pixel's footprint they agree far tighter; the margin is the depth
/// buffer's own precision far out and the interpolation of a single pixel's depth.
pub const REL: f32 = 0.01;
pub const ABS: f32 = 0.05;

/// The class of one pixel from the raster's distance (`None`: no depth there) and the traced
/// hit's (`None`: missed). The kernel does the same in WGSL from the same constants.
pub fn classify(raster: Option<f32>, traced: Option<f32>) -> Class {
    match (raster, traced) {
        (Some(r), Some(t)) => {
            if (t - r).abs() <= REL * r + ABS {
                Class::Agree
            } else if t < r {
                Class::Nearer
            } else {
                Class::Farther
            }
        }
        (Some(_), None) => Class::RasterOnly,
        (None, Some(_)) => Class::TraceOnly,
        (None, None) => Class::Sky,
    }
}

/// A frame's counts, and the line a probe prints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts(pub [u32; 6]);

impl Counts {
    pub fn total(&self) -> u32 {
        self.0.iter().sum()
    }

    /// Of the pixels both drew, the share that agree: the number that says the structures stand
    /// where the raster's geometry does.
    pub fn agree_of_both(&self) -> f64 {
        let both = self.0[0] + self.0[1] + self.0[2];
        if both == 0 { 0.0 } else { self.0[0] as f64 / both as f64 }
    }

    /// `agree=93.10% nearer=... sky=...` (shares of every pixel), then `of_both=`.
    pub fn line(&self) -> String {
        let n = self.total().max(1) as f64;
        let mut s: Vec<String> = CLASSES.iter().map(|(name, c)| format!("{name}={:.2}%", 100.0 * self.0[*c as usize] as f64 / n)).collect();
        s.push(format!("of_both={:.2}%", 100.0 * self.agree_of_both()));
        s.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_in_order() {
        for (i, (_, c)) in CLASSES.iter().enumerate() {
            assert_eq!(*c as usize, i);
        }
    }

    #[test]
    fn classify_by_the_tolerance() {
        assert_eq!(classify(Some(100.0), Some(101.04)), Class::Agree);
        assert_eq!(classify(Some(100.0), Some(101.1)), Class::Farther);
        assert_eq!(classify(Some(100.0), Some(98.9)), Class::Nearer);
        assert_eq!(classify(Some(0.5), Some(0.554)), Class::Agree, "5 cm near the eye");
        assert_eq!(classify(Some(3.0), None), Class::RasterOnly);
        assert_eq!(classify(None, Some(3.0)), Class::TraceOnly);
        assert_eq!(classify(None, None), Class::Sky);
    }

    #[test]
    fn the_line() {
        let c = Counts([90, 5, 5, 0, 0, 100]);
        assert_eq!(c.agree_of_both(), 0.9);
        assert!(c.line().starts_with("agree=45.00% nearer=2.50%"));
        assert!(c.line().ends_with("of_both=90.00%"));
    }
}
