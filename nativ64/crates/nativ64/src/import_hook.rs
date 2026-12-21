//! A hook on import binding: another address for an import than the one it resolved to.
//!
//! Nothing here knows which imports or why. The loader (`nativ64-loader`, its
//! `LoadOptions::imports`) asks a [`Hook`] about every import of every image it binds (the main
//! image and each package DLL) that resolved to an address, before it writes that address into
//! the importer's import address table. The hook sees who imports, the module and symbol
//! imported, the address resolved, and whether that is an export of a DLL the package ships
//! (else one of nativ64's own). It returns another address to bind, or `None` to bind the one
//! resolved. The typical use is a wrapper around a package DLL's function that calls the
//! original (the address it was given) and does something before or after it.
//!
//! Imports left unresolved (trap stubs) are not offered, nor are addresses that
//! `GetProcAddress` returns at run time. Without a hook nothing changes. Every import a hook
//! rebinds is logged once (`nativ64: import ... bound to a hook's address`).

use std::sync::Arc;

/// One resolved import, as the loader is about to bind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Import<'a> {
    /// The importing module's file name in lowercase; empty for the main image.
    pub importer: &'a str,
    /// The module named in the import table, as written there.
    pub module: &'a str,
    /// The symbol's name, or `#ordinal`.
    pub name: &'a str,
    /// The address it resolved to.
    pub address: u64,
    /// Whether `address` is an export of a DLL the package ships (mapped by the loader); else
    /// it is one of nativ64's own.
    pub from_package: bool,
}

/// A hook: called for each resolved import (see the module doc).
#[derive(Clone)]
pub struct Hook(pub Arc<dyn Fn(&Import) -> Option<u64> + Send + Sync>);

impl Hook {
    pub fn new(f: impl Fn(&Import) -> Option<u64> + Send + Sync + 'static) -> Hook {
        Hook(Arc::new(f))
    }

    /// The address to bind for `import`: the hook's, else the one resolved. Logs a change.
    pub fn bind(&self, import: &Import) -> u64 {
        match (self.0)(import) {
            Some(to) if to != import.address => {
                eprintln!(
                    "nativ64: import {}!{} of {} bound to a hook's address ({:#x} for {:#x})",
                    import.module,
                    import.name,
                    if import.importer.is_empty() { "the exe" } else { import.importer },
                    to,
                    import.address
                );
                to
            }
            _ => import.address,
        }
    }
}

impl std::fmt::Debug for Hook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Hook")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn import(name: &str, from_package: bool) -> Import<'_> {
        Import {
            importer: "",
            module: "Lib.dll",
            name,
            address: 0x1000,
            from_package,
        }
    }

    #[test]
    fn the_hooks_address_is_bound_where_it_gives_one() {
        let hook = Hook::new(|i| (i.from_package && i.name == "wrapped").then_some(0x2000));
        assert_eq!(hook.bind(&import("wrapped", true)), 0x2000);
        assert_eq!(hook.bind(&import("wrapped", false)), 0x1000);
        assert_eq!(hook.bind(&import("other", true)), 0x1000);
        // giving back the same address is no change
        let same = Hook::new(|i| Some(i.address));
        assert_eq!(same.bind(&import("wrapped", true)), 0x1000);
    }
}
