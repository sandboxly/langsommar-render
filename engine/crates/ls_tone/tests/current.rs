//! Every baked file is what its row makes of its master today: a row's tone changed, or a master
//! repainted, without `cargo run --release -p ls_tone` fails here, not in a screenshot.

use ls_tone::{bake, decode, game_dir, table};

#[test]
fn every_baked_texture_is_current() {
    let game = game_dir();
    let stale: Vec<String> = std::thread::scope(|s| {
        let hs: Vec<_> = table::ROWS
            .iter()
            .map(|r| {
                let game = &game;
                s.spawn(move || {
                    let path = game.join(r.out());
                    if !path.exists() {
                        return Some(format!("{} is missing", r.out()));
                    }
                    let (want, _) = bake::bake(r, game);
                    let have = decode::load(&path);
                    ((have.w, have.h) != (want.w, want.h) || have.rgba != want.rgba).then(|| format!("{} is stale", r.out()))
                })
            })
            .collect();
        hs.into_iter().filter_map(|h| h.join().unwrap()).collect()
    });
    assert!(stale.is_empty(), "{stale:?}: run `cargo run --release -p ls_tone` in engine/");
}
