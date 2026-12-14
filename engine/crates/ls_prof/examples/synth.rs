//! A synthetic frame loop, to look at the dashboard without the engine:
//!   cargo run -p ls_prof --example synth -- 7878     then open http://localhost:7878
//! Runs for the given number of seconds (second argument, default 30) and prints the report.

use ls_prof::{GpuSpan, scope};
use std::time::{Duration, Instant};

#[global_allocator]
static ALLOC: ls_prof::TrackingAlloc = ls_prof::TrackingAlloc;

fn spin(us: u64) {
    let t = Instant::now();
    while t.elapsed() < Duration::from_micros(us) {
        std::hint::spin_loop();
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let port: u16 = args.next().and_then(|a| a.parse().ok()).unwrap_or(7878);
    let secs: u64 = args.next().and_then(|a| a.parse().ok()).unwrap_or(30);
    let port = ls_prof::http::serve(port).expect("bind");
    println!("dashboard: http://localhost:{port}");
    let t0 = Instant::now();
    let mut i = 0u64;
    while t0.elapsed() < Duration::from_secs(secs) {
        {
            scope!("update");
            {
                scope!("creatures");
                spin(400 + (i % 7) * 30);
                let _v: Vec<u64> = (0..64).collect();
            }
            {
                scope!("player");
                spin(120);
            }
        }
        std::thread::scope(|s| {
            for _ in 0..2 {
                std::thread::Builder::new().name("worker".into()).spawn_scoped(s, || {
                    scope!("cull job");
                    spin(300);
                }).unwrap();
            }
        });
        {
            scope!("render");
            {
                scope!("encode");
                spin(700);
            }
            scope!("submit");
            spin(if i % 240 == 239 { 30_000 } else { 200 });
        }
        ls_prof::count("draws", 41.0);
        ls_prof::count("triangles", 1_800_000.0 + (i % 50) as f64 * 1000.0);
        ls_prof::gauge("instances visible", 52_000.0);
        {
            scope!("present");
            spin(5000);
        }
        let (index, _) = ls_prof::frame_mark();
        let ms = |v: f64| (v * 1e6) as u64;
        ls_prof::gpu_spans(index, vec![
            GpuSpan { name: "shadows", start: 0, end: ms(1.2), depth: 0 },
            GpuSpan { name: "opaque", start: ms(1.2), end: ms(4.4), depth: 0 },
            GpuSpan { name: "terrain", start: ms(1.2), end: ms(2.0), depth: 1 },
            GpuSpan { name: "trees", start: ms(2.0), end: ms(4.4), depth: 1 },
            GpuSpan { name: "water", start: ms(4.4), end: ms(5.3), depth: 0 },
            GpuSpan { name: "post", start: ms(5.3), end: ms(5.9), depth: 0 },
        ]);
        i += 1;
    }
    print!("{}", ls_prof::report(0).table());
}
