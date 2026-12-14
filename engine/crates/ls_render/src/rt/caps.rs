//! What this machine can trace, resolved ONCE at boot from the adapter (phase 70).
//!
//! The user's decisions (2026-11-19): ray tracing is OFFERED on the Mac (Metal's ray query
//! works on the M2 Max through wgpu 30) and NOT on the Steam Deck, whatever its RADV reports
//! ("raytracing on the deck seems outright insane"). Everywhere else it is offered where the
//! adapter has ray query and the acceleration-structure limits the tracer's tiers need.
//!
//! The answer is plain data ([`RtCaps`]); the interface reads only its `offered()` (ls_ui
//! `Offers`), so nothing in ls_ui knows wgpu.

/// The features the tracer runs on: ray query in compute shaders (no ray-tracing pipeline:
/// wgpu 30 has no public API for one and Metal never reports it).
pub const RAY_QUERY: wgpu::Features = wgpu::Features::EXPERIMENTAL_RAY_QUERY;

/// The hit shader's textures as one `binding_array<texture_2d<f32>>` indexed by the material
/// record (phase 72). Not required to offer tracing: without them the textures go into a
/// `texture_2d_array` per size class instead (rt/textures.rs, later).
pub const BINDING_ARRAYS: wgpu::Features =
    wgpu::Features::TEXTURE_BINDING_ARRAY.union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);

/// The tiers bound at once: STATIC, MID, DYN and WIND (`ls_rt::TIERS`, phase 71).
/// WebGPU's minimum is 1; Metal reports 29.
pub const MIN_AS_PER_STAGE: u32 = ls_rt::TIERS.len() as u32;

/// STATIC holds every placed plant and boulder: 290-323k on Godot's islands, ~460k with
/// Ekholm's meadow grass. Vulkan and Metal report 2^24.
pub const MIN_TLAS_INSTANCES: u32 = 1 << 19;

/// What kind of machine this is, for what is offered on it. Told from the OS, never by a
/// hostname: the RT box is itself called jupiter, which is the Deck's own codename.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Machine {
    SteamDeck,
    Other,
}

impl Machine {
    /// framegen.gd `offered`'s test, the Godot game's: Steam's `SteamDeck=1`, or the DMI board
    /// vendor Valve (the Deck in desktop mode, or started outside Steam). NOT gamescope: a
    /// gamescope session on a desktop with a ray-tracing card is not a Deck.
    pub fn detect() -> Machine {
        let env = std::env::var("SteamDeck").ok();
        let vendor = std::fs::read_to_string("/sys/devices/virtual/dmi/id/board_vendor").ok();
        Machine::from(env.as_deref(), vendor.as_deref())
    }

    pub fn from(steamdeck_env: Option<&str>, board_vendor: Option<&str>) -> Machine {
        if steamdeck_env == Some("1") || board_vendor.is_some_and(|v| v.trim() == "Valve") { Machine::SteamDeck } else { Machine::Other }
    }
}

/// Why tracing is not offered on this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The user's decision: no ray tracing on the Deck (~30 fps without it).
    SteamDeck,
    /// `--nort`: the device was asked for no ray-tracing features (the A/B lever for "does
    /// asking for them change the raster frame").
    AskedOff,
    /// The adapter has no ray query, or the device refused it.
    NoRayQuery,
    /// Ray query, but too few acceleration structures per stage or instances per TLAS.
    Limits,
}

impl Refusal {
    pub fn describe(self) -> &'static str {
        match self {
            Refusal::SteamDeck => "the Steam Deck",
            Refusal::AskedOff => "--nort",
            Refusal::NoRayQuery => "no ray query on this adapter",
            Refusal::Limits => "acceleration-structure limits too small",
        }
    }
}

/// The acceleration-structure limits the device was created with (`required_limits` is the
/// adapter's: wgpu's defaults leave every one of these at 0).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsLimits {
    pub per_stage: u32,
    pub tlas_instances: u32,
    pub blas_primitives: u32,
    pub blas_geometries: u32,
}

impl AsLimits {
    pub fn of(l: &wgpu::Limits) -> AsLimits {
        AsLimits {
            per_stage: l.max_acceleration_structures_per_shader_stage,
            tlas_instances: l.max_tlas_instance_count,
            blas_primitives: l.max_blas_primitive_count,
            blas_geometries: l.max_blas_geometry_count,
        }
    }

    fn enough(&self) -> bool {
        self.per_stage >= MIN_AS_PER_STAGE && self.tlas_instances >= MIN_TLAS_INSTANCES
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtCaps {
    /// The device has ray query enabled.
    pub ray_query: bool,
    /// The device has [`BINDING_ARRAYS`] enabled.
    pub binding_arrays: bool,
    /// `max_binding_array_elements_per_shader_stage` (the bindless textures' ceiling).
    pub binding_array_elements: u32,
    pub limits: AsLimits,
    /// None: offered.
    pub refusal: Option<Refusal>,
}

impl RtCaps {
    /// What to ask the device for, of what the adapter has. Nothing on a machine that will not
    /// be offered tracing: a Deck's device stays exactly the raster engine's.
    pub fn wanted(adapter: wgpu::Features, machine: Machine, asked_off: bool) -> wgpu::Features {
        if machine == Machine::SteamDeck || asked_off || !adapter.contains(RAY_QUERY) {
            return wgpu::Features::empty();
        }
        adapter & (RAY_QUERY | BINDING_ARRAYS)
    }

    /// From what the DEVICE got (not what the adapter advertised: the request may have been
    /// refused and retried without).
    pub fn resolve(device: wgpu::Features, limits: &wgpu::Limits, machine: Machine, asked_off: bool) -> RtCaps {
        let ray_query = device.contains(RAY_QUERY);
        let as_limits = AsLimits::of(limits);
        let refusal = if machine == Machine::SteamDeck {
            Some(Refusal::SteamDeck)
        } else if asked_off {
            Some(Refusal::AskedOff)
        } else if !ray_query {
            Some(Refusal::NoRayQuery)
        } else if !as_limits.enough() {
            Some(Refusal::Limits)
        } else {
            None
        };
        RtCaps {
            ray_query,
            binding_arrays: device.contains(BINDING_ARRAYS),
            binding_array_elements: limits.max_binding_array_elements_per_shader_stage,
            limits: as_limits,
            refusal,
        }
    }

    pub fn offered(&self) -> bool {
        self.refusal.is_none()
    }

    /// The boot line's words.
    pub fn describe(&self) -> String {
        let l = &self.limits;
        let what = match self.refusal {
            None => "offered".to_string(),
            Some(r) => format!("not offered ({})", r.describe()),
        };
        format!(
            "{what}; ray_query={} binding_arrays={} (elements {}) as_per_stage={} tlas_instances={} blas_primitives={} blas_geometries={}",
            self.ray_query, self.binding_arrays, self.binding_array_elements, l.per_stage, l.tlas_instances, l.blas_primitives, l.blas_geometries
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metal_limits() -> wgpu::Limits {
        // The M2 Max as measured (docs/rust-engine.md, phase 70).
        wgpu::Limits {
            max_acceleration_structures_per_shader_stage: 29,
            max_tlas_instance_count: 16_777_216,
            max_blas_primitive_count: 268_435_456,
            max_blas_geometry_count: 16_777_216,
            ..wgpu::Limits::default()
        }
    }

    #[test]
    fn the_deck_is_told_by_steam_or_its_board_never_by_gamescope() {
        assert_eq!(Machine::from(Some("1"), None), Machine::SteamDeck);
        assert_eq!(Machine::from(None, Some("Valve\n")), Machine::SteamDeck);
        assert_eq!(Machine::from(Some("0"), Some("ASUSTeK COMPUTER INC.\n")), Machine::Other);
        assert_eq!(Machine::from(None, None), Machine::Other);
    }

    #[test]
    fn the_deck_asks_for_nothing_and_is_offered_nothing() {
        let all = RAY_QUERY | BINDING_ARRAYS;
        assert!(RtCaps::wanted(all, Machine::SteamDeck, false).is_empty());
        // Even if its device had ray query, the row stays off the Deck.
        let c = RtCaps::resolve(all, &metal_limits(), Machine::SteamDeck, false);
        assert_eq!(c.refusal, Some(Refusal::SteamDeck));
        assert!(!c.offered());
    }

    #[test]
    fn ray_query_and_the_limits_offer_it_and_binding_arrays_are_not_required() {
        let c = RtCaps::resolve(RAY_QUERY, &metal_limits(), Machine::Other, false);
        assert!(c.offered() && !c.binding_arrays);
        assert_eq!(RtCaps::wanted(RAY_QUERY | wgpu::Features::TIMESTAMP_QUERY, Machine::Other, false), RAY_QUERY);
    }

    #[test]
    fn no_ray_query_or_small_limits_or_nort_refuse() {
        assert_eq!(RtCaps::resolve(BINDING_ARRAYS, &metal_limits(), Machine::Other, false).refusal, Some(Refusal::NoRayQuery));
        // wgpu's default limits: what a device created without `required_limits` gets.
        assert_eq!(RtCaps::resolve(RAY_QUERY, &wgpu::Limits::default(), Machine::Other, false).refusal, Some(Refusal::Limits));
        assert_eq!(RtCaps::resolve(RAY_QUERY, &metal_limits(), Machine::Other, true).refusal, Some(Refusal::AskedOff));
        assert!(RtCaps::wanted(RAY_QUERY, Machine::Other, true).is_empty());
    }
}
