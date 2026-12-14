//! Chrome trace-event JSON: open the file in https://ui.perfetto.dev or chrome://tracing.
//!
//! Process 1 is the CPU, one track per thread. Process 2 is the GPU, one track, each frame's
//! passes laid at the frame's CPU start (the two clocks are not comparable; durations are).
//! Counters become counter tracks. Frames are instant markers.

use crate::json::{esc, key, num};
use crate::Frame;
use std::fmt::Write;

pub fn chrome_trace<'a>(frames: impl Iterator<Item = &'a Frame>, threads: &[String]) -> String {
    let mut o = String::with_capacity(1 << 20);
    o.push_str("{\"displayTimeUnit\":\"ms\",\"traceEvents\":[");
    o.push_str("{\"ph\":\"M\",\"pid\":1,\"name\":\"process_name\",\"args\":{\"name\":\"CPU\"}},");
    o.push_str("{\"ph\":\"M\",\"pid\":2,\"name\":\"process_name\",\"args\":{\"name\":\"GPU\"}},");
    o.push_str("{\"ph\":\"M\",\"pid\":2,\"tid\":0,\"name\":\"thread_name\",\"args\":{\"name\":\"passes\"}}");
    for (i, t) in threads.iter().enumerate() {
        let _ = write!(o, ",{{\"ph\":\"M\",\"pid\":1,\"tid\":{i},\"name\":\"thread_name\",\"args\":{{\"name\":");
        esc(t, &mut o);
        o.push_str("}}");
    }
    for f in frames {
        let us = |ns: u64| ns as f64 / 1000.0;
        let _ = write!(o, ",{{\"ph\":\"i\",\"s\":\"g\",\"pid\":1,\"tid\":0,\"ts\":{:.3},\"name\":\"frame {}\"}}", us(f.start), f.index);
        for s in &f.spans {
            o.push_str(",{\"ph\":\"X\",\"pid\":1,");
            let _ = write!(o, "\"tid\":{},\"ts\":{:.3},\"dur\":{:.3},", s.thread, us(s.start), us(s.end - s.start));
            key("name", &mut o);
            esc(s.name, &mut o);
            if s.allocs > 0 {
                let _ = write!(o, ",\"args\":{{\"allocs\":{},\"bytes\":{}}}", s.allocs, s.bytes);
            }
            o.push('}');
        }
        for s in &f.gpu {
            o.push_str(",{\"ph\":\"X\",\"pid\":2,\"tid\":0,");
            let _ = write!(o, "\"ts\":{:.3},\"dur\":{:.3},", us(f.start + s.start), us(s.end - s.start));
            key("name", &mut o);
            esc(s.name, &mut o);
            o.push('}');
        }
        for (name, v) in &f.counters {
            let _ = write!(o, ",{{\"ph\":\"C\",\"pid\":1,\"ts\":{:.3},", us(f.start));
            key("name", &mut o);
            esc(name, &mut o);
            o.push_str(",\"args\":{\"value\":");
            num(*v, &mut o);
            o.push_str("}}");
        }
        let _ = write!(o, ",{{\"ph\":\"C\",\"pid\":1,\"ts\":{:.3},\"name\":\"frame ms\",\"args\":{{\"value\":{:.3}}}}}", us(f.start), f.ms());
    }
    o.push_str("]}");
    o
}
