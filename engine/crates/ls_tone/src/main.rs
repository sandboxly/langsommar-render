//! `cargo run --release -p ls_tone [-- --check] [ROW...]`: bake the table's rows (all, or the
//! ones named) into game/assets/toned/, or with `--check` only compare them with what is there
//! and exit 1 on any that is missing or stale. See lib.rs.

use ls_tone::{bake, decode, game_dir, table};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = args.iter().any(|a| a == "--check");
    let names: Vec<&str> = args.iter().filter(|a| !a.starts_with("--")).map(String::as_str).collect();
    for n in &names {
        if !table::ROWS.iter().any(|r| r.name == *n) {
            eprintln!("no row {n}");
            std::process::exit(2);
        }
    }
    let game = game_dir();
    let dir = game.join(table::DIR);
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let rows: Vec<&table::Row> = table::ROWS.iter().filter(|r| names.is_empty() || names.contains(&r.name)).collect();
    // Every row on its own thread: a 4096 master toned in floats is ~200 MB, and there are a
    // score of them at most.
    let results: Vec<(String, bool)> = std::thread::scope(|s| {
        let handles: Vec<_> = rows
            .iter()
            .map(|r| {
                let game = &game;
                s.spawn(move || {
                    let (img, rep) = bake::bake(r, game);
                    let path = game.join(r.out());
                    let line = format!(
                        "{:<26} {}x{} -> {}x{}  gain {:.3} sat {:.3} hue {:.3} tint {:?}  clipped {:.3}%  HSV sat {:.3} -> {:.3}, value {:.3} -> {:.3}",
                        r.name, rep.master.0, rep.master.1, img.w, img.h, r.tone.gain, r.tone.saturation, r.tone.hue, r.tone.tint, rep.clipped * 100.0, rep.sat.0, rep.sat.1, rep.val.0, rep.val.1
                    );
                    if check {
                        let same = path.exists() && {
                            let have = decode::load(&path);
                            (have.w, have.h) == (img.w, img.h) && have.rgba == img.rgba
                        };
                        (format!("{} {line}", if same { "current" } else { "STALE  " }), same)
                    } else {
                        decode::write_png(&path, &img);
                        let kb = std::fs::metadata(&path).map(|m| m.len() / 1024).unwrap_or(0);
                        (format!("wrote {line}  ({kb} KiB)"), true)
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut ok = true;
    for (line, good) in results {
        println!("{line}");
        ok &= good;
    }
    if !ok {
        eprintln!("ls_tone: stale or missing baked textures; run `cargo run --release -p ls_tone`");
        std::process::exit(1);
    }
}
