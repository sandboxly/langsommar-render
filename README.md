# langsommar-render

The renderer of Langsommar, a cozy open-world game, as a Rust library on
wgpu: the sky, sun and moon, the weather's light, fog, cascaded shadows, GTAO, TAA, the grade, and
the live previews that Material Studio and Arbor Studio draw with it.

This repository is generated from the game's own tree, which is not public, and keeps its layout:
the crates are under `engine/crates/`. Arbor Studio and Material Studio link `ls_render` by path,
expecting this repository checked out at `../gamedev/langsommar` beside them. `game/data/` holds
the files the renderer reads at runtime (the milky way, the stars, the clouds, the moon); point
`LS_GAME_DIR` at `game/` when the program runs from elsewhere.

| Crate | What it is |
|---|---|
| `ls_render` | the renderer: device, frame, sky, daylight, fog, shadows, GTAO, TAA, grade, the material and model previews |
| `ls_rt` | ray tracing's plain data: records, tiers, masks, the WGSL prelude |
| `ls_tone` | the one texture decoder |
| `ls_sky` | the sun's path through the game day and the moon's astronomy |
| `ls_weather` | the storm calendar, the weather map, the cloud clock and the wind |
| `ls_prof` | the frame profiler |

Pull requests are not merged here: the next sync overwrites this tree.
