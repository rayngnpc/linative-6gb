//! Import binding for the Win64 Vulkan providers. Mapping only: no DllMain,
//! registration, thread attach or provider code until dependencies are complete.
//! Keep this resolver separate from the title and the NR module loader.
pub mod anr;
mod discovery;
mod xefg;
pub use xefg::worker::{configure as configure_xefg, verified as verified_xefg};
pub mod intel;
use crate::image::Resolve;
use crate::{Image, LoadOptions};
use nativ64::process::ExportRef;
use nativ64_vkx::trust::{hex, sha256};
use std::ffi::{c_char, c_void, CString};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub enum Provider {
    XeFg,
    Xess,
    AmdFg,
    Anr,
}

impl Provider {
    fn verify(self, bytes: &[u8]) -> Result<(), String> {
        let expected = match self {
            Self::Anr => "138abe36a55003847dcf2b18c5e208138fb8e542b263cfeeb36613f362cee6f6",
            Self::XeFg => "ec5e0c65e075570c6ede72618bb666d0be0c2e10b2ea9762c0fe8cb8e375ab27",
            Self::Xess => "251659dd84a3e84de67c886a4186e01f3eca49b00641906fe38bb6b807e5d5b7",
            Self::AmdFg => "d002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4",
        };
        let actual = hex(&sha256(bytes));
        if actual != expected {
            return Err(format!("{self:?}: unknown SDK SHA-256 {actual}"));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Bindings {
    pub total: usize,
    pub missing: Vec<String>,
    pub missing_runtime: Vec<String>,
}

const RUNTIME: &[&str] = &["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"];

/// Bind against the runtime DLLs of the already mapped package. Never search
/// the SDK directory for dependencies, and don't leave a registered module or
/// callable entry point behind. Missing CRT dependencies are reported separately.
pub fn audit(provider: Provider, bytes: &[u8], package: &Image) -> Result<Bindings, String> {
    provider.verify(bytes)?;
    let mut missing_runtime = Vec::new();
    let mut runtime = Vec::new();
    for dll in package
        .dlls()
        .iter()
        .filter(|d| RUNTIME.contains(&d.name()))
    {
        runtime.push((dll.name().to_owned(), dll.exports_arc()));
        missing_runtime.extend(
            dll.unresolved()
                .map(|i| format!("{}: {}", dll.name(), i.display())),
        );
    }
    let resolve = Resolve(Arc::new(move |module, name| {
        if let Some((_, exports)) = runtime.iter().find(|(n, _)| n.eq_ignore_ascii_case(module)) {
            return exports.get(ExportRef::Name(name));
        }
        sdk_import(module, name)
    }));
    let opts = LoadOptions {
        resolve: Some(resolve),
        ..LoadOptions::default()
    };
    let image = Image::load(bytes, &opts).map_err(|e| e.to_string())?;
    Ok(Bindings {
        total: image.imports.len(),
        missing: image.unresolved().map(|i| i.display()).collect(),
        missing_runtime,
    })
}

extern "C" {
    fn vkx_sdk_vulkan_import(name: *const c_char) -> *const c_void;
}

fn sdk_import(module: &str, name: &str) -> Option<u64> {
    let module = nativ64::normalize_module(module);
    let addr = match (module.as_str(), name) {
        ("vulkan-1", _) => {
            let name = CString::new(name).ok()?;
            // SAFETY: the C string outlives the lookup. Only Win64 wrappers are returned.
            let ptr = unsafe { vkx_sdk_vulkan_import(name.as_ptr()) };
            return (!ptr.is_null()).then_some(ptr as u64);
        }
        ("user32", "EqualRect") => equal_rect as *const (),
        ("user32", "OffsetRect") => offset_rect as *const (),
        ("ole32", "StringFromGUID2") => nativ64::lookup("combase", name)?.addr,
        ("kernel32", "GetProcessHeap") => process_heap as *const (),
        ("kernel32", "HeapAlloc") => heap_alloc as *const (),
        ("kernel32", "HeapFree") => heap_free as *const (),
        ("shlwapi", "PathRemoveFileSpecW") => remove_file as *const (),
        ("api-ms-win-crt-math", "floorf") => floorf as *const (),
        ("api-ms-win-crt-environment", "getenv") => getenv as *const (),
        ("api-ms-win-crt-environment", "_dupenv_s") => dupenv as *const (),
        ("api-ms-win-crt-environment", "getenv_s") => getenv_s as *const (),
        ("api-ms-win-crt-environment", "_wgetenv_s") => wgetenv_s as *const (),
        _ => return discovery::lookup(&module, name),
    };
    Some(addr as u64)
}

type Rect = [i32; 4];

unsafe extern "win64" fn equal_rect(a: *const Rect, b: *const Rect) -> i32 {
    i32::from(!a.is_null() && !b.is_null() && a.read_unaligned() == b.read_unaligned())
}

unsafe extern "win64" fn offset_rect(rect: *mut Rect, x: i32, y: i32) -> i32 {
    if rect.is_null() {
        return 0;
    }
    let mut values = rect.read_unaligned();
    for (coord, delta) in values.iter_mut().zip([x, y, x, y]) {
        *coord = coord.wrapping_add(delta);
    }
    rect.write_unaligned(values);
    1
}

extern "win64" fn floorf(f: f32) -> f32 {
    f.floor()
}

extern "win64" fn process_heap() -> usize {
    static HEAP: u8 = 0;
    &HEAP as *const u8 as usize
}

unsafe extern "win64" fn heap_alloc(heap: usize, flags: u32, bytes: usize) -> *mut c_void {
    if heap != process_heap() || flags & !9 != 0 {
        return std::ptr::null_mut();
    }
    if flags & 8 != 0 {
        libc::calloc(1, bytes.max(1))
    } else {
        libc::malloc(bytes.max(1))
    }
}

unsafe extern "win64" fn heap_free(heap: usize, flags: u32, ptr: *mut c_void) -> i32 {
    if heap != process_heap() || flags & !1 != 0 {
        return 0;
    }
    libc::free(ptr);
    1
}

// The provider sees an empty guest environment, never the host environment.
extern "win64" fn getenv(_: *const c_char) -> *const c_char {
    std::ptr::null()
}
unsafe extern "win64" fn dupenv(out: *mut *mut c_char, len: *mut usize, key: *const c_char) -> i32 {
    if out.is_null() || key.is_null() {
        return libc::EINVAL;
    }
    *out = std::ptr::null_mut();
    if !len.is_null() {
        *len = 0;
    }
    0
}
unsafe fn empty_env<T: Default>(len: *mut usize, buf: *mut T, size: usize, key: *const T) -> i32 {
    if len.is_null() || key.is_null() || buf.is_null() != (size == 0) {
        return libc::EINVAL;
    }
    *len = 0;
    if size != 0 {
        *buf = T::default();
    }
    0
}
unsafe extern "win64" fn getenv_s(
    len: *mut usize,
    buf: *mut c_char,
    size: usize,
    key: *const c_char,
) -> i32 {
    empty_env(len, buf, size, key)
}
unsafe extern "win64" fn wgetenv_s(
    len: *mut usize,
    buf: *mut u16,
    size: usize,
    key: *const u16,
) -> i32 {
    empty_env(len, buf, size, key)
}

unsafe extern "win64" fn remove_file(path: *mut u16) -> i32 {
    if path.is_null() {
        return 0;
    }
    let mut cut = 0;
    for i in 0..260 {
        match *path.add(i) {
            0 => {
                if cut == i {
                    return 0;
                }
                *path.add(cut) = 0;
                return 1;
            }
            47 | 92 => {
                cut = if i == 0 || (i == 2 && *path.add(1) == 58) {
                    i + 1
                } else {
                    i
                }
            }
            _ => {}
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolver_is_scoped() {
        for p in [Provider::Xess, Provider::XeFg, Provider::AmdFg, Provider::Anr] {
            assert!(p.verify(b"unrecognized").is_err());
        }
        assert!(sdk_import("vulkan-1.dll", "vkCmdDispatch").is_some());
        assert!(sdk_import("vulkan-1.dll", "vkQueueSubmit").is_none());
        assert!(sdk_import("other.dll", "vkCmdDispatch").is_none());
        assert!(sdk_import("ole32.dll", "StringFromGUID2").is_some());
        assert!(sdk_import("api-ms-win-crt-math-l1-1-0.dll", "floorf").is_some());
    }

    #[test]
    fn win64_rectangle_coordinates_are_signed_longs() {
        unsafe {
            let mut r = [-1, -2, i32::MAX, 10];
            let expected = [0, -4, i32::MIN, 8];
            assert_eq!(equal_rect(&r, &expected), 0);
            assert_eq!(offset_rect(&mut r, 1, -2), 1);
            assert_eq!(equal_rect(&r, &expected), 1);
            assert_eq!(offset_rect(std::ptr::null_mut(), 1, 0), 0);
        }
    }

    #[test]
    fn win64_heap_paths_and_environment() {
        unsafe {
            let heap = process_heap();
            let ptr = heap_alloc(heap, 8, 24);
            assert!(!ptr.is_null());
            assert_eq!(std::slice::from_raw_parts(ptr.cast::<u8>(), 24), &[0; 24]);
            assert_eq!(heap_free(0, 0, ptr), 0);
            assert_eq!(heap_free(heap, 0, ptr), 1);
            let mut buf = [1i8; 8];
            let mut len = 42;
            assert_eq!(
                getenv_s(&mut len, buf.as_mut_ptr(), buf.len(), c"HOME".as_ptr()),
                0
            );
            assert_eq!((len, buf[0]), (0, 0));
            let mut path: Vec<u16> = "C:\\sdk\\lib.dll\0".encode_utf16().collect();
            for want in ["C:\\sdk", "C:\\"] {
                assert_eq!(remove_file(path.as_mut_ptr()), 1);
                let end = path.iter().position(|&x| x == 0).unwrap();
                assert_eq!(String::from_utf16(&path[..end]).unwrap(), want);
            }
            assert_eq!(remove_file(path.as_mut_ptr()), 0);
        }
    }

    #[test]
    #[ignore = "requires local package and the two pinned vendor SDKs; no code executed"]
    fn mapped_imports() {
        let path = std::path::PathBuf::from(std::env::var_os("NATIV64_TITLE_EXE").unwrap());
        let package = Image::load(
            &std::fs::read(&path).unwrap(),
            &LoadOptions {
                search_dirs: vec![path.parent().unwrap().into()],
                ..LoadOptions::default()
            },
        )
        .unwrap();
        if let Some(path) = std::env::var_os("NATIV64_TEST_XEFG_DLL") {
            let bytes = std::fs::read(path).unwrap();
            let report = audit(Provider::XeFg, &bytes, &package).unwrap();
            assert_eq!(report.total, 319);
            assert!(report.missing.is_empty(), "XeFG: {:?}", report.missing);
            assert!(report.missing_runtime.is_empty());
        }
        for (provider, key, total, limit) in [
            (Provider::Xess, "NATIV64_TEST_XESS_DLL", 299, 0),
            (Provider::AmdFg, "NATIV64_TEST_AMD_FG_DLL", 173, 21),
        ] {
            let bytes = std::fs::read(std::env::var_os(key).unwrap()).unwrap();
            let report = audit(provider, &bytes, &package).unwrap();
            eprintln!(
                "{provider:?}: missing={}/{} runtime={} {:#?}",
                report.missing.len(),
                report.total,
                report.missing_runtime.len(),
                report.missing
            );
            if matches!(provider, Provider::Xess) {
                eprintln!("Shared runtime: {:#?}", report.missing_runtime);
            }
            assert_eq!(report.total, total);
            assert!(report.missing.len() <= limit);
            assert!(report.missing_runtime.is_empty());
            assert!(report
                .missing
                .iter()
                .all(|name| !name.starts_with("vulkan-1.dll!")
                    || matches!(
                        name.split_once('!').unwrap().1,
                        "vkQueueSubmit"
                            | "vkCreateSwapchainKHR"
                            | "vkAcquireNextImageKHR"
                            | "vkDeviceWaitIdle"
                            | "vkGetSwapchainImagesKHR"
                            | "vkWaitSemaphores"
                            | "vkQueuePresentKHR"
                            | "vkQueueWaitIdle"
                            | "vkGetPhysicalDeviceSurfaceSupportKHR"
                            | "vkDestroySwapchainKHR"
                    )));
        }
    }
}
