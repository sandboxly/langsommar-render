//! A run's frame-time tail (phase 79b, the hybrid's stutters): what a player feels as a
//! stutter is not the median but the rare long frame, so a route is judged by its maximum, its
//! 99th and 99.9th percentiles and how many frames ran over a line (25 ms: a frame and a half
//! at 60 Hz, the brief's line).

use crate::report::percentile;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tail {
    pub frames: usize,
    pub median: f64,
    pub p99: f64,
    pub p999: f64,
    pub max: f64,
    /// Frames longer than `line` ms.
    pub over: usize,
    pub line: f64,
}

impl Tail {
    /// Over every frame time in `ms` (any order).
    pub fn of(ms: &[f64], line: f64) -> Tail {
        let mut s: Vec<f64> = ms.iter().copied().filter(|m| m.is_finite()).collect();
        s.sort_by(|a, b| a.total_cmp(b));
        Tail {
            frames: s.len(),
            median: percentile(&s, 0.5),
            p99: percentile(&s, 0.99),
            p999: percentile(&s, 0.999),
            max: s.last().copied().unwrap_or(0.0),
            over: s.iter().filter(|m| **m > line).count(),
            line,
        }
    }

    /// One line for a probe's log.
    pub fn line(&self) -> String {
        format!("frames={} median={:.2} p99={:.2} p99.9={:.2} max={:.2} over{:.0}={}", self.frames, self.median, self.p99, self.p999, self.max, self.line, self.over)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tail_of_a_run() {
        // 1000 frames of 10 ms and five stutters.
        let mut ms = vec![10.0; 995];
        ms.extend([30.0, 40.0, 26.0, 80.0, 24.0]);
        let t = Tail::of(&ms, 25.0);
        assert_eq!((t.frames, t.median, t.max, t.over), (1000, 10.0, 80.0, 4));
        assert_eq!(t.p99, 10.0, "ten long frames would reach the 99th; five do not");
        assert_eq!(t.p999, 40.0);
        assert_eq!(Tail::of(&[], 25.0).frames, 0);
    }
}
