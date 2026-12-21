//! The pinned XeSS SDK can be attached after the guest CRT. No extra DLL
//! search directories, no inherited GPU provider and no queue submission.
use super::{sdk_import, Provider, RUNTIME};
use crate::module;
use nativ64::process::{registered_module, ExportRef};
use std::path::Path;
use std::sync::{Arc,OnceLock};

pub(super) fn resolve(dll: &str, name: &str) -> Option<u64> {
    if RUNTIME.iter().any(|d| d.eq_ignore_ascii_case(dll)) {
        return registered_module(dll)?
            .export(ExportRef::Name(name))
            .map(|address| address as u64);
    }
    sdk_import(dll, name)
}

/// The loader normally serves the Vulkan loader through GetProcAddress.
/// Only return the Win64 entry points, never a native driver pointer.
pub(super) fn ensure_root_signatures() -> Result<(),String> {
    static ROOT: OnceLock<Result<(),String>> = OnceLock::new();
    ROOT.get_or_init(register_root_signatures).clone()
}

fn register_root_signatures() -> Result<(), String> {
    static HANDLE: u8 = 0;
    if registered_module("d3d12.dll").is_some() {
        return Err("a D3D12 library is already registered".into());
    }
    unsafe extern "win64" {
        fn vkx_sdk_serialize_root(desc: usize, version: u32, blob: usize, err: usize) -> i32;
        fn host_D3D12SerializeVersionedRootSignature(desc: usize, blob: usize, err: usize) -> i32;
        fn host_D3D12CreateRootSignatureDeserializer(
            data: usize,
            size: usize,
            id: usize,
            out: usize,
        ) -> i32;
    }
    nativ64::process::register_module(
        "d3d12.dll",
        "C:\\Windows\\System32\\d3d12.dll",
        &HANDLE as *const u8 as usize,
        Arc::new(|r| match r {
            ExportRef::Name("D3D12SerializeRootSignature") => {
                Some(vkx_sdk_serialize_root as *const () as usize)
            }
            ExportRef::Name("D3D12SerializeVersionedRootSignature") => {
                Some(host_D3D12SerializeVersionedRootSignature as *const () as usize)
            }
            ExportRef::Name("D3D12CreateRootSignatureDeserializer") => {
                Some(host_D3D12CreateRootSignatureDeserializer as *const () as usize)
            }
            _ => None,
        }),
    );
    Ok(())
}

pub(super) fn ensure_vulkan() -> Result<(), String> {
    static VULKAN: OnceLock<Result<(),String>> = OnceLock::new();
    VULKAN.get_or_init(register_vulkan).clone()
}

fn register_vulkan() -> Result<(), String> {
    static HANDLE: u8 = 0;
    if registered_module("vulkan-1.dll").is_some() {
        return Err("a Vulkan loader is already registered".into());
    }
    nativ64::process::register_module(
        "vulkan-1.dll",
        "C:\\Windows\\System32\\vulkan-1.dll",
        &HANDLE as *const u8 as usize,
        Arc::new(|r| match r {
            ExportRef::Name(name) => {
                let ptr = sdk_import("vulkan-1.dll", name).map(|p| p as usize);
                #[cfg(test)]
                eprintln!("XeSS VK lookup: {name} bound={}", ptr.is_some());
                ptr
            }
            _ => None,
        }),
    );
    Ok(())
}

#[derive(Debug)]
pub struct Xess {
    base: u64,
}

impl Xess {
    // The stored path is the provider's own absolute path. Only an initialized
    // host with its CRT installed may call this, not a package discovery scan.
    pub(crate) unsafe fn attach(path: &Path) -> Result<Self, String> {
        if !path.is_absolute()
            || path.file_name().and_then(|v| v.to_str()) != Some("libxess.dll")
            || path.canonicalize().as_deref().ok() != Some(path)
        {
            return Err("expected the canonical libxess.dll path".into());
        }
        if !RUNTIME.iter().all(|d| registered_module(d).is_some()) {
            return Err("XeSS needs the initialized package C++ runtime".into());
        }
        let loaded = module::load_sdk(path, &|bytes| Provider::Xess.verify(bytes), resolve)
            .map_err(|e| e.to_string())?;
        let sdk = Self { base: loaded.base };
        for name in [
            "xessGetVersion",
            "xessVKGetRequiredInstanceExtensions",
            "xessVKGetRequiredDeviceExtensions",
            "xessVKGetRequiredDeviceFeatures",
            "xessVKCreateContext",
            "xessVKInit",
            "xessSetVelocityScale",
            "xessVKExecute",
            "xessDestroyContext",
        ] {
            sdk.export(name)?;
        }
        ensure_root_signatures()?;
        ensure_vulkan()?;
        #[cfg(test)]
        eprintln!("XeSS: exports checked, attaching DLL");
        module::init(loaded.base)?;
        Ok(sdk)
    }
    pub(crate) fn export(&self, name: &str) -> Result<u64, String> {
        module::export(self.base, name).ok_or_else(|| format!("XeSS lacks {name}"))
    }
}

type Serve = unsafe extern "C" fn(*mut std::ffi::c_void, *const u64);
unsafe extern "C" {
    fn vkx_set_intel_worker(worker: unsafe extern "C" fn(Serve, *mut std::ffi::c_void) -> i32);
}
static PATH: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
static INTEL: std::sync::OnceLock<Result<Xess, String>> = std::sync::OnceLock::new();

// Register the request, not the DLL. The guest CRT is initialized by the time
// the first real upscaler context is requested. No code runs in --check.
pub fn verified(path: &Path) -> bool {
    path.is_absolute()
        && path.file_name().and_then(|x| x.to_str()) == Some("libxess.dll")
        && path
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == 77_795_704)
        && std::fs::read(path).is_ok_and(|bytes| Provider::Xess.verify(&bytes).is_ok())
}

pub fn configure_for_package(path: &Path, image: &crate::Image) -> Result<(), String> {
    for name in RUNTIME {
        let dep = image
            .dlls()
            .iter()
            .find(|d| d.name() == *name)
            .ok_or_else(|| format!("missing {name}"))?;
        if dep.unresolved().next().is_some() {
            return Err(format!("{name} has unresolved imports"));
        }
    }
    configure(path)
}

fn configure(path: &Path) -> Result<(), String> {
    if !verified(path) {
        return Err("unrecognized Intel runtime".into());
    }
    let path = path.canonicalize().map_err(|e| e.to_string())?;
    if path.file_name().and_then(|n| n.to_str()) != Some("libxess.dll") {
        return Err("expected libxess.dll".into());
    }
    PATH.set(path)
        .map_err(|_| "Intel provider already configured")?;
    unsafe {
        vkx_set_intel_worker(enter);
    }
    Ok(())
}

fn provider() -> Result<&'static Xess, &'static str> {
    let path = PATH.get().ok_or("XeSS not configured")?;
    INTEL
        .get_or_init(|| unsafe { Xess::attach(path) })
        .as_ref()
        .map_err(|e| e.as_str())
}

unsafe extern "C" fn enter(serve: Serve, context: *mut std::ffi::c_void) -> i32 {
    let sdk = match provider() {
        Ok(sdk) => sdk,
        Err(e) => {
            eprintln!("vkx: Intel provider unavailable: {e}");
            return -1;
        }
    };
    let names = [
        "xessVKCreateContext",
        "xessVKInit",
        "xessSetVelocityScale",
        "xessVKExecute",
        "xessDestroyContext",
        "xessVKGetRequiredDeviceExtensions",
        "xessVKGetRequiredDeviceFeatures",
        "xessVKGetRequiredInstanceExtensions",
    ];
    let mut exports = [0; 8];
    for (out, name) in exports.iter_mut().zip(names) {
        let Ok(addr) = sdk.export(name) else {
            return -1;
        };
        *out = addr;
    }
    if crate::threads::adopt(&mut || unsafe { serve(context, exports.as_ptr()) }) {
        0
    } else {
        -1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64_vkx::trust::{hex, sha256};
    use std::ffi::c_char;

    #[test]
    #[ignore = "isolated process only: pinned Microsoft runtime and Intel SDK; no title"]
    fn version_and_requirements() {
        let dir = std::path::PathBuf::from(std::env::var_os("NATIV64_INTEL_TEST_DIR").unwrap());
        let renderer = std::env::var_os("NATIV64_INTEL_TEST_RENDERER").is_some();
        if renderer {
            crate::vkx::select(&nativ64_vkx::memory::Config {
                title_budget: "stock".into(),
                trace_vm: false,
            })
            .unwrap();
        }
        crate::fault::install(0, 0);
        crate::threads::install(crate::threads::ThreadImages {
            tls_images: vec![],
            modules: vec![],
        });
        // Test-only CRT list. Production uses DLLs already attached by the package.
        for (dll, digest) in [
            (
                "vcruntime140.dll",
                "9385104cc3e031dbbcb63f156134a0f6afff455e0ff6887f5a9e1c5f7e2706b0",
            ),
            (
                "vcruntime140_1.dll",
                "0dbd6859f825ab8acab1fa25b6bd1a091d35ca2dbe3185c1187192f2d2ac8154",
            ),
            (
                "msvcp140.dll",
                "6036fdb3ee3a5813ef0b17462219ebcee5f06b46ef738bacde07aa797e6d2b75",
            ),
        ] {
            let loaded = module::load_sdk(
                &dir.join(dll),
                &|bytes| {
                    if hex(&sha256(bytes)) == digest {
                        Ok(())
                    } else {
                        Err("unrecognized runtime".into())
                    }
                },
                resolve,
            )
            .unwrap();
            eprintln!("attaching {dll}");
            module::init(loaded.base).unwrap();
        }
        let fg = std::env::var_os("NATIV64_INTEL_TEST_FG").is_some();
        if fg && !renderer {
            if let Ok(device) = std::env::var("NATIV64_INTEL_TEST_GPU") {
                super::super::xefg::worker::configure(&dir).unwrap();
                unsafe extern "C" { fn vkx_test_xefg(vendor:u32) -> i32; }
                assert_eq!(unsafe { vkx_test_xefg(u32::from_str_radix(&device,16).unwrap()) },0);
                return;
            }
            register_root_signatures().unwrap();
            super::super::xefg::exercise(&dir);
            return;
        }
        // A live title has already queued callbacks before the first upscale.
        // Pre-existing workers have CRT TLS but no slot for the late Intel DLL.
        let (tx, rx) = std::sync::mpsc::channel();
        nativ64::process::run_on_guest_pool(move || tx.send(std::thread::current().id()).unwrap()).unwrap();
        let before_sdk = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        eprintln!("attaching Intel XeSS");
        configure(&dir.join("libxess.dll")).unwrap();
        if renderer {
            use nativ64_vkx::{device, settings};
            let settings = settings::from_env(|k| std::env::var(k).ok());
            assert_eq!(settings.fsr.version, 5);
            if fg {
                assert!(settings.xefg.is_some() && settings.motion_fg);
                super::super::xefg::worker::configure(&dir).unwrap();
            }
            let mut guards = Vec::new();
            for name in [
                if std::env::var("NATIV64_INTEL_TEST_GPU").unwrap() == "1002" {
                    "radeon"
                } else {
                    "rtx"
                },
                "heavy",
            ] {
                let file = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(format!("local/native/{name}.lock"))
                    .unwrap();
                file.try_lock().unwrap();
                guards.push(file);
            }
            device::start(&device::Config {
                window: device::Window::Headless,
                fsr: settings.fsr.clone(),
                motion_fg: fg, intel_fg: fg,
                ..settings.device_base()
            })
            .unwrap();
            unsafe extern "C" {
                fn vkx_test_renderer_dispatch() -> i32;
                fn vkx_test_xefg(vendor: u32) -> i32;
            }
            // External providers require real image usages for the compatibility
            // checks. The renderer fixture checks retention before and after
            // submit, including the last frame after the guest context is gone.
            assert_eq!(unsafe { vkx_test_renderer_dispatch() }, 0);
            let (tx, rx) = std::sync::mpsc::channel();
            nativ64::process::run_on_guest_pool(move || tx.send(std::thread::current().id()).unwrap()).unwrap();
            assert_ne!(before_sdk, rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
            if fg { assert_eq!(unsafe { vkx_test_xefg(0) }, 0); }
            device::stop();
            eprintln!("XeSS vkx handoff passed");
            return;
        }
        let sdk = provider().unwrap();
        eprintln!("XeSS: DLL initialized");
        let mut version = [0u16; 4];
        let mut count = 0;
        let mut names: *const *const c_char = std::ptr::null();
        let mut minimum = 0;
        let mut codes = [-1, -1];
        assert!(crate::threads::adopt(&mut || unsafe {
            let ver: unsafe extern "win64" fn(*mut u16) -> i32 =
                std::mem::transmute(sdk.export("xessGetVersion").unwrap());
            let requirements: unsafe extern "win64" fn(
                *mut u32,
                *mut *const *const c_char,
                *mut u32,
            ) -> i32 =
                std::mem::transmute(sdk.export("xessVKGetRequiredInstanceExtensions").unwrap());
            eprintln!("XeSS: calling version");
            codes[0] = ver(version.as_mut_ptr());
            eprintln!("XeSS: calling instance requirements");
            codes[1] = requirements(&mut count, &mut names, &mut minimum);
        }));
        eprintln!("XeSS version={version:?} codes={codes:?} instance extensions={count} min Vulkan={minimum:#x}");
        if let Ok(device) = std::env::var("NATIV64_INTEL_TEST_GPU") {
            let vendor = u32::from_str_radix(&device, 16).unwrap();
            unsafe extern "C" {
                fn vkx_test_xess(functions: *const u64, vendor: u32) -> i32;
            }
            let functions = [
                "xessVKCreateContext",
                "xessVKInit",
                "xessSetVelocityScale",
                "xessVKExecute",
                "xessDestroyContext",
                "xessVKGetRequiredDeviceExtensions",
                "xessVKGetRequiredDeviceFeatures",
            ]
            .map(|s| sdk.export(s).unwrap());
            let mut status = -1;
            assert!(crate::threads::adopt(&mut || {
                status = unsafe { vkx_test_xess(functions.as_ptr(), vendor) };
            }));
            assert_eq!(status, 0);
        }
        assert_eq!(codes, [0, 0]);
        assert!(version[0] != 0 && count == 0 && minimum <= (1 << 22 | 4 << 12));
    }
}
