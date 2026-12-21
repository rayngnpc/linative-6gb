//! Native PE32+ loader: parses an image, maps it, applies relocations and binds its imports
//! to `nativ64` exports (or to trap stubs), and runs its entry point on a thread with a
//! fake TEB/PEB and static TLS.

mod error;
mod exports;
pub mod fault;
mod image;
pub mod mods;
pub mod pengvin;
pub mod vise_overlay;
pub mod module;
#[cfg(feature = "vkx")]
pub mod sdk;
mod pe;
pub mod save_tag;
mod stubs;
pub mod teb;
mod threads;
mod tls;

pub use error::LoadError;
/// The image patch hook's types (`LoadOptions::patches`); they live in `nativ64` so that a
/// provider can be written without depending on the loader.
pub use nativ64::image_patch as patch;
/// The import binding hook's types (`LoadOptions::imports`), in `nativ64` for the same reason.
pub use nativ64::import_hook;
pub use image::{Image, ImportEntry, LoadOptions};
pub use pe::{DataDir, Pe, Section};
pub use stubs::trace_calls;

/// The experimental vkx backend (`NATIV64_D3D12=vkx`, the `vkx` feature): selecting it.
#[cfg(feature = "vkx")]
pub mod vkx {
    /// Whether the environment asks for vkx (`NATIV64_D3D12=vkx`).
    pub fn requested() -> bool {
        std::env::var_os("NATIV64_D3D12").is_some_and(|v| v == "vkx")
    }

    /// Selects vkx: starts its memory manager (which claims its address windows) and gives it
    /// the loader's way to run title code on a thread of its own, and routes DirectStorage's page
    /// reads and the host's writes into title memory through it. Call before anything maps
    /// memory that could land in a window; [`crate::Image::load`] refuses to run before it when
    /// [`requested`]. nativ64's own XMem (nativ64-gpu) is then never bound or started.
    pub fn select(memory: &nativ64_vkx::memory::Config) -> Result<(), String> {
        nativ64_vkx::memory::start(memory)?;
        nativ64_vkx::memory::set_adopter(crate::threads::adopt);
        // vkx's own DLLs (DLSS-NR) go through nativ64's PE loader.
        nativ64_vkx::memory::set_module_loader(nativ64_vkx::memory::ModuleLoader {
            load: |path, check, resolve| {
                crate::module::load_checked(path, check, move |m, n| resolve(m, n))
                    .map(|l| (l.base, l.size))
                    .map_err(|e| e.to_string())
            },
            init: crate::module::init,
            export: crate::module::export,
        });
        // DirectStorage's page reads and the host's writes into title memory go through vkx.
        nativ64_vkx::storage::install();
        Ok(())
    }
}

/// The `vkx` feature links the experimental renderer's archive.
#[cfg(all(test, feature = "vkx"))]
mod vkx_link {
    #[test]
    fn the_vkx_archive_links_and_answers_its_version() {
        assert_eq!(nativ64_vkx::abi_version().0, nativ64_vkx::ABI_MAJOR);
        assert!(nativ64_vkx::abi_version().1 >= 3);
    }
}
