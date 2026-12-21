//! A DLL loaded while the title runs: a renderer's library (vkx's DLSS-NR,
//! `nvngx_dlssnr.dll`), mapped by nativ64's own PE loader.
//!
//! [`load`] maps and binds it as a package DLL, each import offered to the caller's resolver
//! first (the library's own thunks), then to a package DLL or nativ64's exports; it registers it
//! with nativ64 (`GetModuleHandle`, `GetProcAddress`, fault attribution). No code of it runs
//! yet: the caller may set up what its `DllMain` reads. [`init`] then runs its TLS callbacks and
//! `DllMain(DLL_PROCESS_ATTACH)` on a nativ64 thread (a TEB and static TLS, its own included),
//! which works before `run_main` too; after it, threads attached later get its TLS and thread
//! notifications. [`export`] resolves its exports. Never unloaded.

use crate::image::{Image, Resolve};
use crate::threads::{self, Module};
use crate::LoadError;
use std::path::Path;
use std::sync::Mutex;

const DLL_PROCESS_ATTACH: u32 = 1;

struct Loaded {
    image: Image,
    initialised: bool,
}

// SAFETY: a mapped image is plain memory and its tables; nativ64 shares them across threads
// as it does the package DLLs'.
unsafe impl Send for Loaded {}

static LOADED: Mutex<Vec<Loaded>> = Mutex::new(Vec::new());

/// A loaded module: its base and image size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedModule {
    pub base: u64,
    pub size: usize,
}

/// Maps and binds the DLL at `path`; `resolve` is asked first for each import (module, name).
/// A second load of the same file returns the first.
pub fn load(path: &Path, resolve: impl Fn(&str, &str) -> Option<u64> + Send + Sync + 'static) -> Result<LoadedModule, LoadError> {
    load_checked(path, &|_| Ok(()), resolve)
}

/// [`load`], with `check` shown the file's bytes before anything is mapped: its Err refuses the
/// load ([`LoadError::Refused`]). The bytes checked are the bytes mapped.
pub fn load_checked(
    path: &Path,
    check: &dyn Fn(&[u8]) -> Result<(), String>,
    resolve: impl Fn(&str, &str) -> Option<u64> + Send + Sync + 'static,
) -> Result<LoadedModule, LoadError> {
    load_impl(path, check, resolve, false)
}

/// The renderer SDK must never execute a trap-bound import or adopt a DLL
/// mapped earlier under a different resolver. The caller owns initialization.
#[cfg(feature = "vkx")]
pub(crate) fn load_sdk(
    path: &Path,
    check: &dyn Fn(&[u8]) -> Result<(), String>,
    resolve: impl Fn(&str, &str) -> Option<u64> + Send + Sync + 'static,
) -> Result<LoadedModule, LoadError> {
    load_impl(path, check, resolve, true)
}

fn load_impl(
    path: &Path,
    check: &dyn Fn(&[u8]) -> Result<(), String>,
    resolve: impl Fn(&str, &str) -> Option<u64> + Send + Sync + 'static,
    strict: bool,
) -> Result<LoadedModule, LoadError> {
    let full = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let name = full
        .file_name()
        .map(|n| n.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if strict && (nativ64::process::registered_module(&name).is_some()
        || loaded.iter().any(|l| Path::new(l.image.path()) == full)) {
        return Err(LoadError::Refused(format!("{name} already registered")));
    }
    if let Some(l) = loaded.iter().find(|l| Path::new(l.image.path()) == full) {
        return Ok(LoadedModule { base: l.image.base(), size: l.image.size() });
    }
    let data = std::fs::read(&full).map_err(|e| LoadError::Os("read", e.raw_os_error().unwrap_or(0)))?;
    check(&data).map_err(LoadError::Refused)?;
    let image = Image::load_late(&data, &name, &full, Resolve(std::sync::Arc::new(resolve)))?;
    if strict {
        let missing: Vec<_> = image.unresolved().map(|i| i.display()).collect();
        if !missing.is_empty() {
            return Err(LoadError::Refused(format!("{name}: unresolved imports {missing:?}")));
        }
    }
    let (base, size) = (image.base(), image.size());
    nativ64::process::register_image_range(base as usize, size);
    let ex = image.exports_arc();
    nativ64::process::register_module(
        &name,
        &full.to_string_lossy(),
        base as usize,
        std::sync::Arc::new(move |r| ex.get(r).map(|a| a as usize)),
    );
    crate::fault::register_dll(&name, base, size);
    loaded.push(Loaded { image, initialised: false });
    Ok(LoadedModule { base, size })
}

/// Runs the module's TLS callbacks and `DllMain(base, DLL_PROCESS_ATTACH, 0)` on a nativ64
/// thread made for it (a TEB, the static TLS of the images known so far and its own). Err when
/// it is not loaded, the thread could not be set up, or `DllMain` returned FALSE. Once.
pub fn init(base: u64) -> Result<(), String> {
    let (tls, main) = {
        let loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
        let l = loaded
            .iter()
            .find(|l| l.image.base() == base)
            .ok_or_else(|| format!("no module loaded at {base:#x}"))?;
        if l.initialised {
            return Ok(());
        }
        (l.image.tls_info(), l.image.dll_main())
    };
    let tls_for_thread = tls.clone();
    let outcome = std::thread::Builder::new()
        .name("nativ64-dllmain".into())
        .stack_size(8 << 20)
        .spawn(move || -> Result<(), String> {
            let mut result = Ok(());
            let ran = threads::adopt_with(tls_for_thread.as_ref(), &mut || {
                if let Some((_, info)) = &tls_for_thread {
                    // SAFETY: the thread's TEB and TLS (this module's included) are installed.
                    unsafe { crate::tls::run_callbacks_reason(info, base, DLL_PROCESS_ATTACH) };
                }
                if let Some(m) = main {
                    // SAFETY: the entry point of a mapped DLL is a DllMain.
                    let f: extern "win64" fn(u64, u32, usize) -> i32 =
                        unsafe { std::mem::transmute(m as usize) };
                    if f(base, DLL_PROCESS_ATTACH, 0) == 0 {
                        result = Err("DllMain(DLL_PROCESS_ATTACH) returned FALSE".into());
                    }
                }
            });
            if !ran {
                return Err("could not set up a nativ64 thread for its DllMain".into());
            }
            result
        })
        .map_err(|e| format!("thread: {e}"))?
        .join()
        .map_err(|_| "its DllMain panicked".to_string())?;
    outcome?;
    let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = loaded.iter_mut().find(|l| l.image.base() == base) {
        l.initialised = true;
        threads::add_late(tls, Module { base, dll_main: main, tls: l.image.tls_info().map(|t| t.1) });
    }
    Ok(())
}

/// The address of the module's export `name`, or None.
pub fn export(base: u64, name: &str) -> Option<u64> {
    let loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
    loaded
        .iter()
        .find(|l| l.image.base() == base)
        .and_then(|l| l.image.export(nativ64::process::ExportRef::Name(name)))
}
