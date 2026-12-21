//! Apex FG V.B20. No proxy, installer or SDK directory on the guest search path.
//! Keep the verified packs in memory: PE file IO cannot see the title or host files.
use super::{sdk_import, Provider};
use crate::module;
use nativ64::api_ms_win_core_errorhandling::set_last_error;
use nativ64_vkx::trust::{hex, sha256};
use std::collections::BTreeMap;
use std::ffi::{c_void, CStr};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const DLL: &str = "nvngx_dlssg.dll";
type Files = BTreeMap<String, Vec<u8>>;
static FILES: OnceLock<Files> = OnceLock::new();
static DIRECTORY: OnceLock<PathBuf> = OnceLock::new();

// NATIV64_VKX_ANR_DIR, else the first lib/anr-fg beside the runner (the package ships one),
// else the user's data folder.
fn directory(get: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    directory_from(nativ64::self_exe().as_deref(), get)
}

fn directory_from(exe: Option<&Path>, get: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(dir) = get("NATIV64_VKX_ANR_DIR").filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(dir)).filter(|p| p.is_absolute());
    }
    let mut candidates = nativ64_vkx::trust::package_candidates(exe, get, "anr-fg");
    let user = candidates.pop().filter(|p| p.is_absolute());
    candidates
        .into_iter()
        .find(|p| p.is_absolute() && p.join(DLL).is_file())
        .or(user)
}

fn packs(root: &Path) -> Result<Files, String> {
    let mut files = Files::new();
    let mut add = |name: &str| -> Result<(), String> {
        let path = root.join(name);
        if !path
            .symlink_metadata()
            .is_ok_and(|m| m.is_file() && m.len() <= 600_000)
        {
            return Err(format!("missing or invalid {name}"));
        }
        files.insert(
            name.to_owned(),
            std::fs::read(path).map_err(|e| e.to_string())?,
        );
        Ok(())
    };
    for name in [
        "nr_fg.ini",
        "size_table.json",
        "path_table.json",
        "adapters/pack.nrx",
        "kernels/pack.nrx",
        "kernels-portable/pack.nrx",
    ] {
        add(name)?;
    }
    for dir in std::fs::read_dir(root.join("programs"))
        .map_err(|e| e.to_string())?
        .take(32)
    {
        let dir = dir.map_err(|e| e.to_string())?;
        let name = dir.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("fg-lite-") && dir.file_type().is_ok_and(|t| t.is_dir()) {
            add(&format!("programs/{name}/pack.nrx"))?;
        }
    }
    // Sorted relative paths, each NUL-terminated and followed by its binary SHA-256.
    let mut manifest = Vec::new();
    for (name, data) in &files {
        manifest.extend(name.as_bytes());
        manifest.push(0);
        manifest.extend(sha256(data));
    }
    if hex(&sha256(&manifest)) != "dd029682d42851f16a433d7718496726ecb0f4ad12622513c331bea011acc7e1"
    {
        return Err("expected the complete, unchanged ANR FG V.B20 dlssg directory".into());
    }
    Ok(files)
}
fn installation(get: impl Fn(&str) -> Option<String>) -> Result<(PathBuf, Files), String> {
    let dir = directory(get).ok_or("expected an absolute ANR folder")?;
    let dll = dir.join(DLL);
    if !dll
        .symlink_metadata()
        .is_ok_and(|m| m.is_file() && m.len() == 3_684_136)
    {
        return Err("missing ANR FG V.B20 nvngx_dlssg.dll".into());
    }
    Provider::Anr.verify(&std::fs::read(dll).map_err(|e| e.to_string())?)?;
    let dir = dir.canonicalize().map_err(|e| e.to_string())?;
    let files = packs(&dir)?;
    Ok((dir, files))
}
pub fn available(get: impl Fn(&str) -> Option<String>) -> bool {
    nativ64_vkx::abi_version().1 >= 40 && installation(get).is_ok()
}
pub fn configure() -> Result<nativ64_vkx::device::AnrWorker, String> {
    if nativ64_vkx::abi_version().1 < 40 {
        return Err("ANR requires vkx ABI 0.40".into());
    }
    let (dir, files) = installation(|k| std::env::var(k).ok())?;
    DIRECTORY.set(dir).map_err(|_| "ANR already configured")?;
    FILES
        .set(files)
        .map_err(|_| "ANR packs already configured")?;
    Ok(enter)
}
fn attach() -> Result<[u64; 6], String> {
    let dll = DIRECTORY.get().ok_or("ANR not configured")?.join(DLL);
    let image = module::load_sdk(&dll, &|bytes| Provider::Anr.verify(bytes), resolve)
        .map_err(|e| e.to_string())?;
    let mut exports = [0; 6];
    for (addr, suffix) in exports.iter_mut().zip([
        "Init_Ext2",
        "PopulateParameters_Impl",
        "CreateFeature1",
        "EvaluateFeature",
        "ReleaseFeature",
        "Shutdown1",
    ]) {
        let name = format!("NVSDK_NGX_VULKAN_{suffix}");
        *addr = module::export(image.base, &name).ok_or(name)?;
    }
    super::intel::ensure_vulkan()?;
    module::init(image.base)?;
    // Init_Ext2 starts CRT threads before the title calls run_main. Without
    // these hooks pthreads inherit the worker's GS and outlive its TEB.
    if nativ64::process::thread_hooks().is_none() {
        nativ64::process::set_thread_hooks(crate::threads::attach, crate::threads::detach);
    }
    Ok(exports)
}
unsafe extern "C" fn enter(
    serve: unsafe extern "C" fn(*mut c_void, *const u64),
    context: *mut c_void,
    resolver: ResolveVk,
) -> i32 {
    VK.get_or_init(|| resolver);
    // Shutdown1 is a no-op in V.B20; never reuse cached device pointers.
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.set(()).is_err() {
        return -1;
    }
    match attach() {
        Ok(table) if crate::threads::adopt(&mut || serve(context, table.as_ptr())) => 0,
        Err(e) => {
            eprintln!("vkx: ANR: {e}");
            -1
        }
        _ => -1,
    }
}

// A private handle range for the provider's synchronous CRT reads.
type File = Cursor<&'static [u8]>;
static OPEN: Mutex<BTreeMap<usize, File>> = Mutex::new(BTreeMap::new());
const LOG: usize = 0x414e5200;
unsafe fn wide(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    let len = (0..32768).find(|&i| *p.add(i) == 0).unwrap_or(0);
    String::from_utf16_lossy(std::slice::from_raw_parts(p, len))
}
unsafe fn ansi(p: *const u8) -> String {
    if p.is_null() {
        return String::new();
    }
    CStr::from_ptr(p.cast()).to_string_lossy().into_owned()
}
fn find(path: &str) -> Option<&'static [u8]> {
    let path = path.replace('\\', "/");
    let root = DIRECTORY.get()?.to_str()?;
    let name = path.strip_prefix(root)?.strip_prefix('/')?;
    FILES.get()?.get(name).map(Vec::as_slice)
}
fn open(path: String) -> usize {
    if path.ends_with(".log") {
        return LOG;
    }
    if let Some(data) = find(&path) {
        let mut files = OPEN.lock().unwrap();
        if let Some(h) = (LOG + 1..LOG + 256).find(|h| !files.contains_key(h)) {
            files.insert(h, Cursor::new(data));
            return h;
        }
    }
    set_last_error(2);
    usize::MAX
}
unsafe extern "win64" fn open_w(p: *const u16) -> usize {
    open(wide(p))
}
unsafe extern "win64" fn open_a(p: *const u8) -> usize {
    open(ansi(p))
}
unsafe extern "win64" fn attr_w(p: *const u16) -> u32 {
    attributes(wide(p))
}
unsafe extern "win64" fn attr_a(p: *const u8) -> u32 {
    attributes(ansi(p))
}
fn attributes(path: String) -> u32 {
    if find(&format!("{path}/pack.nrx")).is_some() {
        return 0x10;
    }
    if find(&path).is_some() {
        0x80
    } else {
        set_last_error(2);
        u32::MAX
    }
}
unsafe extern "win64" fn close(h: usize) -> i32 {
    if h == LOG || OPEN.lock().unwrap().remove(&h).is_some() {
        return 1;
    }
    nativ64::api_ms_win_core_handle::CloseHandle(h)
}
unsafe extern "win64" fn read(
    h: usize,
    buf: *mut u8,
    n: u32,
    out: *mut u32,
    ov: *const c_void,
) -> i32 {
    if buf.is_null() || out.is_null() || !ov.is_null() {
        return 0;
    }
    *out = 0;
    let mut files = OPEN.lock().unwrap();
    let Some(f) = files.get_mut(&h) else {
        return 0;
    };
    *out = f
        .read(std::slice::from_raw_parts_mut(buf, n as usize))
        .unwrap_or(0) as u32;
    1
}
unsafe extern "win64" fn write(h: usize, buf: *const u8, n: u32, out: *mut u32) -> i32 {
    if h != LOG || buf.is_null() {
        return 0;
    }
    // Never let the DLL create a log alongside the installation or dump raw
    // addresses and per-frame parameters into the launcher report.
    let text = String::from_utf8_lossy(std::slice::from_raw_parts(buf, n as usize));
    for line in text.lines().filter(|s| s.contains("[error]")) {
        if let Some(dir) = DIRECTORY.get().and_then(|d| d.to_str()) {
            eprintln!(
                "vkx: ANR: {}",
                line.trim_matches('\0').replace(dir, "<anr-fg>")
            );
        }
    }
    if !out.is_null() {
        *out = n;
    }
    1
}
unsafe extern "win64" fn seek(h: usize, delta: i64, out: *mut u64, method: u32) -> i32 {
    let mut files = OPEN.lock().unwrap();
    let Some(f) = files.get_mut(&h) else {
        return 0;
    };
    let pos = match method {
        0 if delta >= 0 => SeekFrom::Start(delta as u64),
        1 => SeekFrom::Current(delta),
        2 => SeekFrom::End(delta),
        _ => return 0,
    };
    let Ok(p) = f.seek(pos) else {
        return 0;
    };
    if !out.is_null() {
        *out = p;
    }
    1
}
unsafe extern "win64" fn size(h: usize, out: *mut u64) -> i32 {
    let files = OPEN.lock().unwrap();
    let Some(f) = files.get(&h) else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    *out = f.get_ref().len() as u64;
    1
}
unsafe extern "win64" fn realloc(heap: usize, flags: u32, p: *mut c_void, n: usize) -> *mut c_void {
    if heap != super::process_heap() || flags & !1 != 0 {
        return std::ptr::null_mut();
    }
    libc::realloc(p, n.max(1))
}
unsafe extern "win64" fn heap_size(heap: usize, _: u32, p: *mut c_void) -> usize {
    if heap != super::process_heap() || p.is_null() {
        return usize::MAX;
    }
    libc::malloc_usable_size(p)
}
extern "win64" fn unavailable() -> usize {
    set_last_error(120);
    0
}
extern "win64" fn invalid() -> usize {
    set_last_error(2);
    usize::MAX
}
extern "win64" fn yes() -> u32 {
    1
}
extern "win64" fn acp() -> u32 {
    65001
}
extern "win64" fn locale() -> u32 {
    0x409
}
extern "win64" fn environment() -> *const u16 {
    static EMPTY: [u16; 2] = [0; 2];
    EMPTY.as_ptr()
}
// As elsewhere in the loader, guest modules stay resident until process exit.
extern "win64" fn free_and_exit(_: usize, code: u32) -> ! {
    nativ64::handles::end_current_thread(code)
}
extern "win64" fn fatal() -> ! {
    std::process::abort()
}
type ResolveVk = unsafe extern "C" fn(*const std::ffi::c_char) -> *mut c_void;
static VK: OnceLock<ResolveVk> = OnceLock::new();
// NRI also loads vulkan-1 dynamically. Give only this DLL its borrowed-device
// table; an Intel provider sharing the device still gets the original resolver.
unsafe extern "win64" fn proc_address(h: usize, name: *const std::ffi::c_char) -> *const c_void {
    if name as usize > 65535
        && nativ64::process::registered_module("vulkan-1.dll").is_some_and(|m| m.base == h)
    {
        return VK.get().map_or(std::ptr::null(), |f| f(name).cast_const());
    }
    nativ64::api_ms_win_core_libraryloader::GetProcAddress(h, name)
}
fn resolve(dll: &str, name: &str) -> Option<u64> {
    if dll.eq_ignore_ascii_case("user32.dll")
        && matches!(
            name,
            "GetAsyncKeyState" | "GetKeyNameTextA" | "MapVirtualKeyA"
        )
    {
        return Some(unavailable as *const () as u64);
    }
    if !dll.eq_ignore_ascii_case("kernel32.dll") {
        return None;
    }
    let addr = match name {
        "GetProcAddress" => proc_address as *const (),
        "HeapReAlloc" => realloc as *const (),
        "HeapSize" => heap_size as *const (),
        "CreateFileW" => open_w as *const (),
        "CreateFileA" => open_a as *const (),
        "GetFileAttributesW" => attr_w as *const (),
        "GetFileAttributesA" => attr_a as *const (),
        "CloseHandle" => close as *const (),
        "SetFilePointerEx" => seek as *const (),
        "GetFileSizeEx" => size as *const (),
        "ReadFile" => read as *const (),
        "WriteFile" => write as *const (),
        "GetFileType" | "FreeEnvironmentStringsW" | "IsValidCodePage" | "IsValidLocale" => {
            yes as *const ()
        }
        "GetEnvironmentStringsW" => environment as *const (),
        "GetACP" | "GetOEMCP" | "GetConsoleOutputCP" => acp as *const (),
        "GetUserDefaultLCID" => locale as *const (),
        "FindFirstFileA" | "FindFirstFileExW" | "CreateToolhelp32Snapshot" | "GetStdHandle" => {
            invalid as *const ()
        }
        "ExitThread" => nativ64::api_ms_win_crt_runtime::_endthreadex as *const (),
        "DebugBreak" => unavailable as *const (),
        "FreeLibraryAndExitThread" => free_and_exit as *const (),
        "ExitProcess" => fatal as *const (),
        "CompareStringW"
        | "CreateDirectoryA"
        | "CreateDirectoryW"
        | "CopyFileW"
        | "DeleteFileA"
        | "EnumSystemLocalesW"
        | "FindNextFileA"
        | "FindResourceW"
        | "GetConsoleMode"
        | "GetConsoleScreenBufferInfo"
        | "GetDateFormatW"
        | "GetDiskFreeSpaceExA"
        | "GetLocaleInfoW"
        | "GetLogicalProcessorInformationEx"
        | "GetShortPathNameW"
        | "GetSystemDirectoryW"
        | "GetThreadTimes"
        | "GetTimeFormatW"
        | "GetTimeZoneInformation"
        | "HeapQueryInformation"
        | "LCMapStringW"
        | "LoadResource"
        | "LockResource"
        | "Module32FirstW"
        | "Module32NextW"
        | "MoveFileExA"
        | "ReadConsoleW"
        | "RemoveDirectoryA"
        | "SetConsoleCtrlHandler"
        | "SetConsoleTextAttribute"
        | "SetEnvironmentVariableW"
        | "SetStdHandle"
        | "SizeofResource"
        | "WriteConsoleA"
        | "WriteConsoleW" => unavailable as *const (),
        _ => return sdk_import(dll, name),
    };
    Some(addr as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_prefers_the_package_and_rejects_an_unknown_dll() {
        assert_eq!(
            directory_from(None, |k| (k == "HOME").then(|| "/home/somebody".into())).unwrap(),
            Path::new("/home/somebody/.local/share/nativ64/anr-fg")
        );
        assert_eq!(
            directory_from(None, |k| (k == "XDG_DATA_HOME").then(|| "/data".into())).unwrap(),
            Path::new("/data/nativ64/anr-fg")
        );
        assert!(directory_from(None, |_| Some("relative".into())).is_none());
        // A package: <root>/lib/anr-fg beside a runner four folders down wins over the user's folder.
        let root = std::env::temp_dir().join(format!("anr-package-{}", std::process::id()));
        let runner = root.join("nativ64/target/larp/release/nativ64-run");
        std::fs::create_dir_all(runner.parent().unwrap()).unwrap();
        let home = |k: &str| (k == "HOME").then(|| "/home/somebody".into());
        assert_eq!(
            directory_from(Some(&runner), home).unwrap(),
            Path::new("/home/somebody/.local/share/nativ64/anr-fg")
        );
        std::fs::create_dir_all(root.join("lib/anr-fg")).unwrap();
        std::fs::File::create(root.join("lib/anr-fg").join(DLL)).unwrap();
        assert_eq!(directory_from(Some(&runner), home).unwrap(), root.join("lib/anr-fg"));
        let set = |k: &str| (k == "NATIV64_VKX_ANR_DIR").then(|| "/elsewhere".into());
        assert_eq!(directory_from(Some(&runner), set).unwrap(), Path::new("/elsewhere"));
        std::fs::remove_dir_all(root).unwrap();
        let dir = std::env::temp_dir().join(format!("anr-invalid-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let get =
            |k: &str| (k == "NATIV64_VKX_ANR_DIR").then(|| dir.to_string_lossy().into_owned());
        std::fs::File::create(dir.join(DLL))
            .unwrap()
            .set_len(3_684_136)
            .unwrap();
        assert!(installation(get).unwrap_err().contains("SHA-256"));
        assert!(packs(&dir).unwrap_err().contains("nr_fg.ini"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn provider_reads_the_verified_snapshot_not_host_paths() {
        DIRECTORY.set("/anr".into()).unwrap();
        FILES
            .set(Files::from([("kernels/pack.nrx".into(), b"abc".to_vec())]))
            .unwrap();
        assert_eq!(attributes("/anr/kernels".into()), 0x10);
        assert_eq!(open("/anr/../other".into()), usize::MAX);
        assert_eq!(open("/other/kernels/pack.nrx".into()), usize::MAX);
        let h = open(r"\anr\kernels\pack.nrx".into());
        let mut buf = [0; 2];
        let mut len = 0;
        let mut pos = 0;
        unsafe {
            assert_eq!(size(h, &mut pos), 1);
            assert_eq!(pos, 3);
            assert_eq!(seek(h, -2, &mut pos, 2), 1);
            assert_eq!(read(h, buf.as_mut_ptr(), 2, &mut len, std::ptr::null()), 1);
            assert_eq!(len, 2);
            assert_eq!(&buf, b"bc");
            assert_eq!(close(h), 1);
            assert_eq!(size(h, &mut pos), 0);
        }
        assert!(resolve("kernel32.dll", "UnexpectedImport").is_none());
        assert!(resolve("other.dll", "CreateFileW").is_none());
    }
}
