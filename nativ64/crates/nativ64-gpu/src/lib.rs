//! XMem, DirectStorage and Wayland support for the host and renderer.

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("nativ64-gpu supports Linux x86_64 only");

pub mod wsi;
pub mod xcrdapi;
pub mod xmem;

use nativ64::{normalize_module, Export};

/// One table per Windows module file. Add a new module file here.
pub static TABLES: &[&[Export]] = &[xcrdapi::EXPORTS, xmem::EXPORTS];

/// Every registered host service export.
pub fn exports() -> impl Iterator<Item = &'static Export> {
    TABLES.iter().flat_map(|t| t.iter())
}

pub fn lookup(module: &str, name: &str) -> Option<&'static Export> {
    let m = normalize_module(module);
    exports().find(|e| e.module == m && e.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_works() {
        assert!(lookup("XCRDAPI.dll", "DStorageGetFactory").is_some());
        assert!(lookup("XMEM.dll", "XMemAlloc").is_some());
        assert!(lookup("D3D12_XS.dll", "D3D12ConfigureVirtualMemoryX").is_none());
        assert!(lookup("xg_xs", "XGCreateTextureComputer").is_none());
    }
}
