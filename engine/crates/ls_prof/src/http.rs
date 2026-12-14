//! The live dashboard: `ls_prof::http::serve(7878)`, then open http://localhost:7878.
//!
//! A forty-line HTTP/1.1 server on its own thread, answering from the profiler's history. It
//! binds 0.0.0.0, so a frame running on another machine (jupiter, the Deck) can be watched from
//! this one's browser. Nothing is pushed: the page polls, and a page nobody has open costs
//! nothing.
//!
//!   /                 the page
//!   /api/summary      frame times of the history, the report, live memory
//!   /api/frame?i=N    one frame whole: every CPU span, every GPU pass (no `i`: the newest)
//!   /api/hitches      the kept hitches, worst first (summaries)
//!   /trace.json       the history as a Perfetto trace
//!   /report.json      the report alone

use crate::json::{esc, key, num};
use crate::{Frame, alloc, hitches, report, thread_names, trace, with_history};
use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};

const PAGE: &str = include_str!("dashboard.html");

/// Start the dashboard. Returns the port actually bound (pass 0 for any free one).
pub fn serve(port: u16) -> std::io::Result<u16> {
    let listener = TcpListener::bind(("0.0.0.0", port))?;
    let port = listener.local_addr()?.port();
    std::thread::Builder::new().name("ls_prof http".into()).spawn(move || {
        for stream in listener.incoming().flatten() {
            let _ = handle(stream);
        }
    })?;
    Ok(port)
}

fn handle(mut stream: TcpStream) -> std::io::Result<()> {
    stream.set_read_timeout(Some(std::time::Duration::from_secs(2)))?;
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line)?;
    let path = line.split_whitespace().nth(1).unwrap_or("/");
    let (route, query) = path.split_once('?').unwrap_or((path, ""));
    let (ctype, body) = match route {
        "/" => ("text/html; charset=utf-8", PAGE.to_string()),
        "/api/summary" => ("application/json", summary()),
        "/api/frame" => {
            let want = query.strip_prefix("i=").and_then(|v| v.parse::<u64>().ok());
            ("application/json", frame_json(want))
        }
        "/api/hitches" => ("application/json", hitches_json()),
        "/trace.json" => ("application/json", with_history(|h| trace::chrome_trace(h.iter(), &thread_names()))),
        "/report.json" => ("application/json", report(0).to_json()),
        _ => {
            return stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
    };
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body.as_bytes())
}

fn summary() -> String {
    let mut o = String::from("{");
    with_history(|h| {
        key("frames", &mut o);
        o.push('[');
        for (i, f) in h.iter().enumerate() {
            if i > 0 {
                o.push(',');
            }
            // [index, cpu frame ms, gpu ms, allocations]
            let _ = write!(o, "[{},{:.3},{:.3},{}]", f.index, f.ms(), f.gpu_ms(), f.allocs);
        }
        o.push_str("],");
    });
    key("report", &mut o);
    o.push_str(&report(0).to_json());
    let (live, peak) = alloc::live_bytes();
    let _ = write!(o, ",\"live_bytes\":{live},\"peak_bytes\":{peak}}}");
    o
}

fn frame_body(f: &Frame, o: &mut String) {
    let _ = write!(o, "{{\"index\":{},\"ms\":{:.3},\"gpu_ms\":{:.3},\"allocs\":{},\"bytes\":{},", f.index, f.ms(), f.gpu_ms(), f.allocs, f.bytes);
    key("spans", o);
    o.push('[');
    for (i, s) in f.spans.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        // [name, thread, depth, start ms from the frame's start, duration ms, allocations]
        o.push('[');
        esc(s.name, o);
        let _ = write!(o, ",{},{},{:.4},{:.4},{}]", s.thread, s.depth, (s.start as f64 - f.start as f64) * 1e-6, (s.end - s.start) as f64 * 1e-6, s.allocs);
    }
    o.push_str("],");
    key("gpu", o);
    o.push('[');
    for (i, s) in f.gpu.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push('[');
        esc(s.name, o);
        let _ = write!(o, ",{},{:.4},{:.4}]", s.depth, s.start as f64 * 1e-6, (s.end - s.start) as f64 * 1e-6);
    }
    o.push_str("],");
    key("counters", o);
    o.push('{');
    for (i, (name, v)) in f.counters.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        key(name, o);
        num(*v, o);
    }
    o.push_str("},");
    key("threads", o);
    o.push('[');
    for (i, t) in thread_names().iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        esc(t, o);
    }
    o.push_str("]}");
}

fn frame_json(want: Option<u64>) -> String {
    let mut o = String::new();
    let found = with_history(|h| {
        // The newest frame has no GPU spans yet: "newest" means the newest that has them, if any.
        let f = match want {
            Some(i) => h.iter().find(|f| f.index == i),
            None => h.iter().rev().find(|f| !f.gpu.is_empty()).or(h.back()),
        };
        if let Some(f) = f {
            frame_body(f, &mut o);
        }
        f.is_some()
    });
    if !found {
        // Not in the history any more: a hitch is still kept whole.
        if let Some(f) = want.and_then(|i| hitches().into_iter().find(|f| f.index == i)) {
            frame_body(&f, &mut o);
        } else {
            o.push_str("null");
        }
    }
    o
}

fn hitches_json() -> String {
    let mut o = String::from("[");
    for (i, f) in hitches().iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        // The slowest depth-0 scope names the hitch.
        let worst = f.spans.iter().filter(|s| s.depth == 0).max_by_key(|s| s.end - s.start);
        let _ = write!(o, "{{\"index\":{},\"ms\":{:.3},\"gpu_ms\":{:.3},\"allocs\":{},\"worst\":", f.index, f.ms(), f.gpu_ms(), f.allocs);
        esc(worst.map(|s| s.name).unwrap_or(""), &mut o);
        o.push('}');
    }
    o.push(']');
    o
}
