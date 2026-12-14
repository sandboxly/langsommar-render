//! A JSON writer in forty lines, so the profiler needs no serde.

pub fn esc(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A number JSON can hold: NaN and the infinities become 0.
pub fn num(v: f64, out: &mut String) {
    use std::fmt::Write;
    if !v.is_finite() {
        out.push('0');
    } else if v == v.trunc() && v.abs() < 1e15 {
        let _ = write!(out, "{}", v as i64);
    } else {
        let _ = write!(out, "{:.4}", v);
    }
}

pub fn key(k: &str, out: &mut String) {
    esc(k, out);
    out.push(':');
}
