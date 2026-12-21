//! nativ64-title: what nativ64 adds to the title besides its renderer, placed and installed for
//! vkx runs. Ported from larp's hook package and larp-hle (GPL-3.0-or-later); larp's renderer and
//! its Direct3D 12 base are gone.
//!
//! What `nativ64-run` calls: [`vkx_provider`] while the image loads (with `--check` too), then
//! [`xma::install`] and [`dsp::install`] before the title's entry point, and the [`glue`]'s vkx
//! menu functions when the single-player cheats are on.
//!
//! - [`hooks`]: the shared hook sets (mouse camera, menu and map input, button prompts, DualSense
//!   effects, the game bug fixes, the grown atMemoryPool, the HDR calibration hold, the save key
//!   capture, and the cheats' script tick), each gated on the reviewed build.
//! - [`hle`]: the Cheats page and the cheats themselves.
//! - [`xma`] and [`dsp`]: the XMA decoder and the DSP convolutions for nativ64's audio.
//! - [`game`] and [`formats`]: the tables and decoders these need, vendored from larp.

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("nativ64-title supports Linux x86_64 only");

/// One line in the run log: stderr, which the launcher keeps as `title.log`, prefixed like the
/// crate's other lines. `nativ64-run` installs no `tracing` subscriber, so this crate's
/// `tracing` events (the prompts, cheats, hook and allocator results) never reached a log.
macro_rules! title_log {
    ($($arg:tt)*) => { eprintln!("nativ64-title: {}", format_args!($($arg)*)) };
}

pub mod dsp;
pub mod formats;
pub mod tables;
pub mod glue;
pub mod hle;
pub mod hooks;
pub mod loader;
pub mod xma;

use nativ64::image_patch::Provider;
use std::path::PathBuf;

/// `~/.local/state/nativ64-launcher`, where the launcher keeps its state.
pub fn state_dir() -> PathBuf {
    let home = std::env::var_os("HOME").unwrap_or_else(|| "/tmp".into());
    PathBuf::from(home).join(".local/state/nativ64-launcher")
}

/// The shared hook sets a vkx run places after vkx's own rules: direct mouse camera, menu and
/// map, DualSense effects, button prompts, the game bug fixes and the rest of
/// [`hooks::vkx_sets_requested`]. `None` when none is asked for. Pass the same unmodified
/// source bytes supplied to `Image::load`: the range allocator is keyed by their SHA-256.
pub fn vkx_provider(source_pe: &[u8]) -> Option<Provider> {
    if !hooks::vkx_sets_requested() {
        return None;
    }
    let range_source_matches = hooks::range_allocator::matches_source(source_pe);
    Some(Provider::new(move |patcher| {
        let check = glue::check_build(patcher);
        hooks::install_vkx_sets(patcher, check, range_source_matches);
    }))
}

/// The LARP_* variables a run is given are no longer read: their names (never their values),
/// for one warning line. The launcher converts saved profiles to the NATIV64_VKX_* names.
pub fn retired_larp_vars() -> Vec<String> {
    let mut names: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| k.starts_with("LARP_"))
        .collect();
    names.sort();
    names
}
