//! Statistics over a run of frames: frame-time percentiles, and per scope the median, p95 and
//! worst time it took PER FRAME (a scope entered forty times a frame is one row, summed).

use crate::json::{esc, key, num};
use crate::Frame;
use std::collections::HashMap;
use std::fmt::Write;

#[derive(Clone, Debug)]
pub struct ScopeStat {
    pub name: &'static str,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub calls_per_frame: f64,
    /// CPU scopes only: allocations per frame inside the scope.
    pub allocs_per_frame: f64,
    /// Depth in the tree (CPU) or as given (GPU): the table indents by it.
    pub depth: u16,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub frames: usize,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub min_ms: f64,
    /// GPU busy time per frame, over the frames that have GPU spans.
    pub gpu_median_ms: f64,
    pub gpu_p95_ms: f64,
    pub allocs_per_frame: f64,
    pub bytes_per_frame: f64,
    /// A tree in depth-first order: scopes under the scope that enclosed them, siblings slowest
    /// first. The same name under two parents is two rows.
    pub cpu: Vec<ScopeStat>,
    /// In first-seen order: the order the passes run in.
    pub gpu: Vec<ScopeStat>,
    /// Median of every counter.
    pub counters: Vec<(&'static str, f64)>,
}

pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

struct Acc {
    per_frame: Vec<f64>,
    cur: f64,
    calls: u64,
    allocs: u64,
    depth: u16,
    order: usize,
}

struct Node {
    name: &'static str,
    parent: usize,
    per_frame: Vec<f64>,
    cur: f64,
    calls: u64,
    allocs: u64,
}

fn tree_stats(nodes: Vec<Node>, frames: usize) -> Vec<ScopeStat> {
    let mut stat: Vec<ScopeStat> = Vec::with_capacity(nodes.len());
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    let mut roots = Vec::new();
    for (i, mut n) in nodes.into_iter().enumerate() {
        n.per_frame.sort_by(|x, y| x.total_cmp(y));
        stat.push(ScopeStat {
            name: n.name,
            median_ms: percentile(&n.per_frame, 0.5),
            p95_ms: percentile(&n.per_frame, 0.95),
            max_ms: *n.per_frame.last().unwrap_or(&0.0),
            calls_per_frame: n.calls as f64 / frames.max(1) as f64,
            allocs_per_frame: n.allocs as f64 / frames.max(1) as f64,
            depth: 0,
        });
        if n.parent == usize::MAX { roots.push(i) } else { kids[n.parent].push(i) }
    }
    let by_time = |list: &mut Vec<usize>, stat: &Vec<ScopeStat>| {
        list.sort_by(|a, b| stat[*b].median_ms.total_cmp(&stat[*a].median_ms).then(stat[*a].name.cmp(stat[*b].name)));
    };
    by_time(&mut roots, &stat);
    let mut out = Vec::with_capacity(stat.len());
    let mut stack: Vec<(usize, u16)> = roots.into_iter().rev().map(|i| (i, 0)).collect();
    while let Some((i, depth)) = stack.pop() {
        let mut row = stat[i].clone();
        row.depth = depth;
        out.push(row);
        let mut k = std::mem::take(&mut kids[i]);
        by_time(&mut k, &stat);
        stack.extend(k.into_iter().rev().map(|c| (c, depth + 1)));
    }
    out
}

fn stats(map: HashMap<&'static str, Acc>, frames: usize, by_time: bool) -> Vec<ScopeStat> {
    let mut rows: Vec<(usize, ScopeStat)> = map
        .into_iter()
        .map(|(name, mut a)| {
            // A scope absent from a frame took 0 ms in it.
            a.per_frame.resize(frames, 0.0);
            a.per_frame.sort_by(|x, y| x.total_cmp(y));
            (a.order, ScopeStat {
                name,
                median_ms: percentile(&a.per_frame, 0.5),
                p95_ms: percentile(&a.per_frame, 0.95),
                max_ms: *a.per_frame.last().unwrap_or(&0.0),
                calls_per_frame: a.calls as f64 / frames.max(1) as f64,
                allocs_per_frame: a.allocs as f64 / frames.max(1) as f64,
                depth: a.depth,
            })
        })
        .collect();
    if by_time {
        rows.sort_by(|a, b| b.1.median_ms.total_cmp(&a.1.median_ms).then(a.1.name.cmp(b.1.name)));
    } else {
        rows.sort_by_key(|r| r.0);
    }
    rows.into_iter().map(|r| r.1).collect()
}

impl Report {
    pub fn build<'a>(frames: impl Iterator<Item = &'a Frame>) -> Report {
        let mut times = Vec::new();
        let mut gpu_times = Vec::new();
        let mut nodes: Vec<Node> = Vec::new();
        let mut index: HashMap<(usize, &'static str), usize> = HashMap::new();
        let mut parent: Vec<usize> = Vec::new();
        let mut node_of: Vec<usize> = Vec::new();
        let mut pending: HashMap<(u16, u16), Vec<usize>> = HashMap::new();
        let mut gpu: HashMap<&'static str, Acc> = HashMap::new();
        let mut counters: Vec<(&'static str, Vec<f64>)> = Vec::new();
        let (mut allocs, mut bytes) = (0u64, 0u64);
        let mut n = 0usize;
        let mut gpu_n = 0usize;
        for f in frames {
            n += 1;
            times.push(f.ms());
            allocs += f.allocs;
            bytes += f.bytes;
            // Which span encloses which. A thread's buffer holds spans in the order they ENDED,
            // so a parent comes after its children: the next span one level up on that thread.
            let n_spans = f.spans.len();
            parent.clear();
            parent.resize(n_spans, usize::MAX);
            pending.clear();
            for (i, s) in f.spans.iter().enumerate() {
                if let Some(kids) = pending.remove(&(s.thread, s.depth + 1)) {
                    for k in kids {
                        parent[k] = i;
                    }
                }
                pending.entry((s.thread, s.depth)).or_default().push(i);
            }
            node_of.clear();
            node_of.resize(n_spans, usize::MAX);
            for i in (0..n_spans).rev() {
                let s = &f.spans[i];
                let p = if parent[i] == usize::MAX { usize::MAX } else { node_of[parent[i]] };
                let id = *index.entry((p, s.name)).or_insert_with(|| {
                    nodes.push(Node { name: s.name, parent: p, per_frame: vec![0.0; n - 1], cur: 0.0, calls: 0, allocs: 0 });
                    nodes.len() - 1
                });
                node_of[i] = id;
                let node = &mut nodes[id];
                node.cur += (s.end - s.start) as f64 * 1e-6;
                node.calls += 1;
                node.allocs += s.allocs as u64;
            }
            for node in nodes.iter_mut() {
                node.per_frame.push(node.cur);
                node.cur = 0.0;
            }
            if !f.gpu.is_empty() {
                gpu_n += 1;
                gpu_times.push(f.gpu_ms());
                for s in &f.gpu {
                    let order = gpu.len();
                    let a = gpu.entry(s.name).or_insert(Acc { per_frame: Vec::new(), cur: 0.0, calls: 0, allocs: 0, depth: s.depth, order });
                    a.cur += (s.end - s.start) as f64 * 1e-6;
                    a.calls += 1;
                    a.depth = a.depth.min(s.depth);
                }
                for a in gpu.values_mut() {
                    a.per_frame.push(a.cur);
                    a.cur = 0.0;
                }
            }
            for (name, v) in &f.counters {
                match counters.iter_mut().find(|c| c.0 == *name) {
                    Some(c) => c.1.push(*v),
                    None => counters.push((name, vec![*v])),
                }
            }
        }
        if n == 0 {
            return Report::default();
        }
        // `per_frame` only got a value on frames after the scope first appeared; `stats` pads.
        let mean = times.iter().sum::<f64>() / n as f64;
        times.sort_by(|a, b| a.total_cmp(b));
        gpu_times.sort_by(|a, b| a.total_cmp(b));
        Report {
            frames: n,
            median_ms: percentile(&times, 0.5),
            mean_ms: mean,
            p95_ms: percentile(&times, 0.95),
            p99_ms: percentile(&times, 0.99),
            max_ms: *times.last().unwrap(),
            min_ms: times[0],
            gpu_median_ms: percentile(&gpu_times, 0.5),
            gpu_p95_ms: percentile(&gpu_times, 0.95),
            allocs_per_frame: allocs as f64 / n as f64,
            bytes_per_frame: bytes as f64 / n as f64,
            cpu: tree_stats(nodes, n),
            gpu: stats(gpu, gpu_n, false),
            counters: counters
                .into_iter()
                .map(|(name, mut v)| {
                    v.sort_by(|a, b| a.total_cmp(b));
                    (name, percentile(&v, 0.5))
                })
                .collect(),
        }
    }

    /// The report as text, for a terminal or a log.
    pub fn table(&self) -> String {
        let mut o = String::new();
        let _ = writeln!(
            o,
            "frames {}  median {:.2} ms  mean {:.2}  p95 {:.2}  p99 {:.2}  max {:.2}  ({:.1} fps)",
            self.frames, self.median_ms, self.mean_ms, self.p95_ms, self.p99_ms, self.max_ms,
            if self.median_ms > 0.0 { 1000.0 / self.median_ms } else { 0.0 }
        );
        let _ = writeln!(
            o,
            "gpu    median {:.2} ms  p95 {:.2}    allocations {:.0}/frame, {:.1} KiB/frame",
            self.gpu_median_ms, self.gpu_p95_ms, self.allocs_per_frame, self.bytes_per_frame / 1024.0
        );
        if !self.gpu.is_empty() {
            let _ = writeln!(o, "\n  GPU pass                      median      p95      max");
            for s in &self.gpu {
                let name = format!("{}{}", "  ".repeat(s.depth as usize), s.name);
                let _ = writeln!(o, "  {:<28} {:>7.3}  {:>7.3}  {:>7.3}", name, s.median_ms, s.p95_ms, s.max_ms);
            }
        }
        if !self.cpu.is_empty() {
            let _ = writeln!(o, "\n  CPU scope                     median      p95      max   calls  allocs");
            for s in &self.cpu {
                let name = format!("{}{}", "  ".repeat(s.depth as usize), s.name);
                let _ = writeln!(
                    o,
                    "  {:<28} {:>7.3}  {:>7.3}  {:>7.3}  {:>6.1}  {:>6.1}",
                    name, s.median_ms, s.p95_ms, s.max_ms, s.calls_per_frame, s.allocs_per_frame
                );
            }
        }
        if !self.counters.is_empty() {
            let _ = writeln!(o, "\n  counter                       median");
            for (name, v) in &self.counters {
                let _ = writeln!(o, "  {:<28} {:>9.0}", name, v);
            }
        }
        o
    }

    pub fn to_json(&self) -> String {
        let mut o = String::from("{");
        for (k, v) in [
            ("frames", self.frames as f64),
            ("median_ms", self.median_ms),
            ("mean_ms", self.mean_ms),
            ("p95_ms", self.p95_ms),
            ("p99_ms", self.p99_ms),
            ("max_ms", self.max_ms),
            ("min_ms", self.min_ms),
            ("gpu_median_ms", self.gpu_median_ms),
            ("gpu_p95_ms", self.gpu_p95_ms),
            ("allocs_per_frame", self.allocs_per_frame),
            ("bytes_per_frame", self.bytes_per_frame),
        ] {
            key(k, &mut o);
            num(v, &mut o);
            o.push(',');
        }
        for (k, rows) in [("cpu", &self.cpu), ("gpu", &self.gpu)] {
            key(k, &mut o);
            o.push('[');
            for (i, s) in rows.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                }
                o.push('{');
                key("name", &mut o);
                esc(s.name, &mut o);
                for (k, v) in [
                    ("median_ms", s.median_ms),
                    ("p95_ms", s.p95_ms),
                    ("max_ms", s.max_ms),
                    ("calls", s.calls_per_frame),
                    ("allocs", s.allocs_per_frame),
                    ("depth", s.depth as f64),
                ] {
                    o.push(',');
                    key(k, &mut o);
                    num(v, &mut o);
                }
                o.push('}');
            }
            o.push_str("],");
        }
        key("counters", &mut o);
        o.push('{');
        for (i, (name, v)) in self.counters.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            key(name, &mut o);
            num(*v, &mut o);
        }
        o.push_str("}}");
        o
    }
}
