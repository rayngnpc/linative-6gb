//! vkx's own DLLs (DLSS-NR's `nvngx_dlssnr.dll`) through nativ64's PE loader (`vkx.h` 0.12
//! `load_module`, `init_module`, `module_export`), before any title runs: a small PE DLL built
//! here with mingw (`tests/data/vkx_module_test.c`) is mapped through vkx's callback the way
//! DLSS-NR's is (vkx's NR Win32 thunks first, nativ64's own for the rest), its DllMain runs on a
//! nativ64 thread, and its exports resolve and run. Skipped (said so) without
//! `x86_64-w64-mingw32-gcc`.
#![cfg(feature = "vkx")]

use std::ffi::{CStr, CString, c_char};
use std::path::PathBuf;

unsafe extern "C" {
    fn vkx_module_test_load(
        path: *const c_char,
        export_name: *const c_char,
        out_export: *mut u64,
        out_thunk_imports: *mut u32,
        why: *mut c_char,
        why_len: u64,
    ) -> i32;
}

fn build_dll() -> Option<PathBuf> {
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/vkx_module_test.c");
    let out = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("vkx_module_test.dll");
    let status = std::process::Command::new("x86_64-w64-mingw32-gcc")
        .args(["-shared", "-nostdlib", "-O1", "-o"])
        .arg(&out)
        .arg(&src)
        .args(["-lkernel32", "-Wl,-e,DllMain"])
        .status()
        .ok()?;
    status.success().then_some(out)
}

fn load(path: &std::path::Path, export: &str) -> Result<(u64, u32), String> {
    let p = CString::new(path.to_string_lossy().as_bytes()).unwrap();
    let e = CString::new(export).unwrap();
    let (mut addr, mut thunks) = (0u64, 0u32);
    let mut why = [0 as c_char; 512];
    // SAFETY: NUL-terminated strings and out pointers of the stated sizes.
    let r = unsafe {
        vkx_module_test_load(p.as_ptr(), e.as_ptr(), &mut addr, &mut thunks, why.as_mut_ptr(), why.len() as u64)
    };
    match r {
        1 => Ok((addr, thunks)),
        // SAFETY: the library NUL-terminates `why`.
        _ => Err(unsafe { CStr::from_ptr(why.as_ptr()) }.to_string_lossy().into_owned()),
    }
}

#[test]
fn a_dll_loads_through_vkxs_callback_with_dllmain_on_a_nativ64_thread() {
    let Some(dll) = build_dll() else {
        eprintln!("skipped: no x86_64-w64-mingw32-gcc to build the test DLL");
        return;
    };
    // vkx selected as the runner selects it (its memory, the thread adopter and the module
    // loader); no title is loaded and run_main never runs: the adoption is the load-time one.
    // SAFETY: set before the selection; this test binary has this one test.
    unsafe { std::env::set_var("NATIV64_D3D12", "vkx") };
    nativ64_loader::vkx::select(&nativ64_vkx::memory::Config {
        title_budget: "stock".into(),
        trace_vm: false,
    })
    .unwrap();

    // Not a known NVIDIA build: refused before anything is mapped. A copy renamed as the NR
    // library, with one byte more than the test DLL, so its hash is its own.
    let bytes = std::fs::read(&dll).unwrap();
    let renamed = dll.with_file_name("nvngx_dlssnr.dll");
    let mut other = bytes.clone();
    other.push(0);
    std::fs::write(&renamed, &other).unwrap();
    let err = load(&renamed, "vkx_test_add").unwrap_err();
    eprintln!("refusal: {err}");
    assert!(err.contains("refused") && err.contains("not a known NVIDIA build"), "{err}");
    assert!(err.contains(&nativ64_vkx::trust::hex(&nativ64_vkx::trust::sha256(&other))), "{err}");
    // The test DLL's own hash allowed: it loads through the same path.
    nativ64_vkx::trust::allow_for_tests(nativ64_vkx::trust::sha256(&bytes));

    let (add, thunks) = load(&dll, "vkx_test_add").unwrap();
    assert_ne!(add, 0, "vkx_test_add resolved");
    // GetCurrentThreadId is one of vkx's NR thunks; GetTickCount64 is not (nativ64's own).
    assert_eq!(thunks, 1, "imports bound to vkx's NR thunks");
    // SAFETY: the export is `int vkx_test_add(int, int)` of a Windows x64 DLL.
    let f: extern "win64" fn(i32, i32) -> i32 = unsafe { std::mem::transmute(add as usize) };
    assert_eq!(f(2, 3), 5);
    let (state, _) = load(&dll, "vkx_test_state").unwrap();
    // SAFETY: the export is `unsigned long long vkx_test_state(void)`.
    let g: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(state as usize) };
    let s = g();
    eprintln!("DllMain state: {s:#x}");
    assert_eq!(s & 1, 1, "DllMain(DLL_PROCESS_ATTACH) ran");
    assert_eq!(s & 2, 2, "on a thread with a TEB (a nativ64 thread)");
    assert_eq!(s & 4, 4, "GetCurrentThreadId through vkx's thunk");
    assert_eq!(s & 8, 8, "GetTickCount64 through nativ64");

    // A second load is the same module (DllMain once).
    let (again, _) = load(&dll, "vkx_test_add").unwrap();
    assert_eq!(again, add);

    // A file that is not there: a refusal that says so.
    let err = load(std::path::Path::new("/nonexistent/nvngx_dlssnr.dll"), "x").unwrap_err();
    eprintln!("refusal: {err}");
    assert!(err.contains("read"), "{err}");
}
