//! Mods built on VISE, the MIT script extender (<https://github.com/letilav0/VISE>): with
//! `NATIV64_VISE_DIR` naming an extracted VISE Linux runner bundle, the runner opens the bundle's
//! `libvise_core.so` itself once the title's image is mapped and every nativ64 patch is placed,
//! just before the title's main, and starts it on that folder (`vise_core_bootstrap_utf8`, VISE's
//! "programmatic Linux bootstrap"). VISE then finds the image, places its script-thread hook and
//! loads the folder's `plugins/*.so` and `scripts/*.luau`; its own log is `vise.log` there.
//!
//! Started this way, and not by `LD_PRELOAD`, VISE never loads into the runner's helper
//! processes, and it cannot patch the title while nativ64 still is. [`prepare`] sets
//! `VISE_LINUX_DISABLE=1` at the start of `main`, so the library's constructor does not start it
//! on its own when it is opened. A VISE already preloaded by the player is left alone.
//!
//! The lines go to the run log with the prefix `nativ64-mods:`; the launcher reads them.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The variable naming the VISE folder.
pub const DIR_VAR: &str = "NATIV64_VISE_DIR";
/// The library the folder must hold.
pub const CORE: &str = "libvise_core.so";
/// How long the log waits for VISE to find the image before it says so.
const WAIT: Duration = Duration::from_secs(600);

/// `vise_core_status_info_t` (`core/include/vise/core_runtime.h`, V2: 40 bytes).
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Status {
    size: u32,
    state: i32,
    loaded_plugins: u32,
    failed_plugins: u32,
    matched_image_base: u64,
    tick_count: u64,
    luau_watch_active: u32,
    reserved: u32,
}

const STOPPED: i32 = 0;
const WAITING: i32 = 1;
const ACTIVE: i32 = 2;
const FAILED: i32 = 3;

type Bootstrap = unsafe extern "C" fn(*const c_char) -> c_int;
type GetStatus = unsafe extern "C" fn(*mut Status) -> c_int;

/// The VISE folder the run asks for, if any (an empty value asks for none).
pub fn requested() -> Option<PathBuf> {
    std::env::var_os(DIR_VAR).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// At the start of `main`, while the runner has one thread: keeps the library's constructor from
/// starting VISE by itself when [`start`] opens it.
pub fn prepare() {
    if requested().is_some() {
        std::env::set_var("VISE_LINUX_DISABLE", "1");
    }
    // VISE 0.8's debug server (DevBridge) runs any Luau it is sent, with no login unless a token is
    // set. Its Linux library has no code that starts it; its variables still never reach a run.
    for (k, _) in std::env::vars_os() {
        if k.to_str().is_some_and(|k| k.starts_with("VISE_DEV_BRIDGE")) {
            std::env::remove_var(k);
        }
    }
}

/// Why the folder cannot be used, or the library to open. Only a folder and library of this
/// user that no one else may write: the library runs inside the game.
pub fn check(dir: &Path) -> Result<PathBuf, String> {
    if !dir.is_absolute() {
        return Err(format!("{} is not an absolute path", dir.display()));
    }
    let uid = unsafe { libc::getuid() };
    let owned = |p: &Path, what: &str| -> Result<std::fs::Metadata, String> {
        let m = std::fs::metadata(p).map_err(|e| format!("{what} {}: {e}", p.display()))?;
        if m.uid() != uid {
            return Err(format!("{what} {} belongs to another user", p.display()));
        }
        if m.permissions().mode() & 0o002 != 0 {
            return Err(format!("{what} {} can be written by anyone", p.display()));
        }
        Ok(m)
    };
    if !owned(dir, "the folder")?.is_dir() {
        return Err(format!("{} is not a folder", dir.display()));
    }
    let lib = dir.join(CORE);
    if !owned(&lib, "the library")?.is_file() {
        return Err(format!("{} is not a file", lib.display()));
    }
    Ok(lib)
}

/// Whether a VISE core is already in the process through `LD_PRELOAD`.
fn preloaded() -> bool {
    std::env::var("LD_PRELOAD").is_ok_and(|v| v.split([':', ' ']).any(|p| p.ends_with(CORE)))
}

fn dl_error() -> String {
    // SAFETY: dlerror returns NULL or a NUL-terminated string owned by libc.
    let e = unsafe { libc::dlerror() };
    if e.is_null() { "unknown error".into() } else { unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned() }
}

/// Opens and starts VISE when the run asks for it. Call after every patch of the image is placed
/// and before the title's main runs. Never fails the run: a VISE that cannot start is logged.
pub fn start() {
    let Some(dir) = requested() else { return };
    if preloaded() {
        eprintln!("nativ64-mods: VISE is already loaded through LD_PRELOAD; {} is not loaded again", dir.display());
        return;
    }
    match start_in(&dir) {
        Ok(Some(status)) => {
            let spawned = std::thread::Builder::new().name("nativ64-mods".into()).spawn(move || watch(status));
            if let Err(e) = spawned {
                eprintln!("nativ64-mods: VISE's state is not followed: {e}");
            }
        }
        Ok(None) => {}
        Err(why) => eprintln!("nativ64-mods: VISE not started: {why}"),
    }
}

/// Opens the folder's library and starts it; the way to read its state, when it has one.
fn start_in(dir: &Path) -> Result<Option<GetStatus>, String> {
    let lib = check(dir)?;
    let c_lib = CString::new(lib.as_os_str().as_encoded_bytes()).map_err(|_| "the path holds a NUL".to_string())?;
    let c_dir = CString::new(dir.as_os_str().as_encoded_bytes()).map_err(|_| "the path holds a NUL".to_string())?;
    // SAFETY: a NUL-terminated path. The library is the player's VISE; it stays loaded.
    let h = unsafe { libc::dlopen(c_lib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() {
        return Err(format!("{}: {}", lib.display(), dl_error()));
    }
    let sym = |name: &CStr| -> Result<*mut c_void, String> {
        // SAFETY: a live handle and a NUL-terminated name.
        let p = unsafe { libc::dlsym(h, name.as_ptr()) };
        if p.is_null() { Err(format!("{} has no {}", lib.display(), name.to_string_lossy())) } else { Ok(p) }
    };
    // SAFETY: the prototypes of core_runtime.h (VISE_CALL is the C convention on Linux).
    let bootstrap: Bootstrap = unsafe { std::mem::transmute(sym(c"vise_core_bootstrap_utf8")?) };
    let status: Option<GetStatus> = sym(c"vise_core_get_status").ok().map(|p| unsafe { std::mem::transmute(p) });
    // SAFETY: a NUL-terminated folder; the call returns at once and works on a thread of its own.
    if unsafe { bootstrap(c_dir.as_ptr()) } != 1 {
        return Err(format!("it refused to start on {} (see vise.log there)", dir.display()));
    }
    eprintln!("nativ64-mods: VISE started from {}", dir.display());
    Ok(status)
}

/// One line when VISE has found the image (with its plugin counts) or has given up, and one if it
/// has not after [`WAIT`].
fn watch(get: GetStatus) {
    let read = || {
        let mut s = Status { size: std::mem::size_of::<Status>() as u32, ..Status::default() };
        // SAFETY: a sized V2 status the call fills.
        (unsafe { get(&mut s) } == 1).then_some(s)
    };
    let since = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let Some(s) = read() else {
            eprintln!("nativ64-mods: VISE gives no state");
            return;
        };
        match s.state {
            ACTIVE if s.matched_image_base != 0 => {
                // The plugins load just after the match: give them a moment.
                std::thread::sleep(Duration::from_secs(2));
                let s = read().unwrap_or(s);
                eprintln!(
                    "nativ64-mods: VISE active: {} plugins loaded, {} failed, Luau scripts {}",
                    s.loaded_plugins,
                    s.failed_plugins,
                    if s.luau_watch_active != 0 { "watched" } else { "not watched" }
                );
                return;
            }
            FAILED | STOPPED => {
                eprintln!("nativ64-mods: VISE stopped without starting its plugins (see vise.log)");
                return;
            }
            WAITING | ACTIVE => {}
            other => {
                eprintln!("nativ64-mods: VISE reports state {other}");
                return;
            }
        }
        if since.elapsed() > WAIT {
            eprintln!("nativ64-mods: VISE has not found the game's image after {} s (see vise.log)", WAIT.as_secs());
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_is_the_v2_layout() {
        assert_eq!(std::mem::size_of::<Status>(), 40);
    }

    #[test]
    fn a_folder_needs_the_library_and_safe_permissions() {
        let d = std::env::temp_dir().join(format!("nativ64-mods-test-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(check(Path::new("relative")).unwrap_err().contains("absolute"));
        assert!(check(&d).unwrap_err().contains(CORE));
        let lib = d.join(CORE);
        std::fs::write(&lib, b"").unwrap();
        std::fs::set_permissions(&lib, std::fs::Permissions::from_mode(0o666)).unwrap();
        assert!(check(&d).unwrap_err().contains("anyone"));
        std::fs::set_permissions(&lib, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(check(&d).unwrap(), lib);
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert!(check(&d).unwrap_err().contains("anyone"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// With `NATIV64_TEST_VISE_DIR` naming a VISE Linux folder built from source: the real library opens, starts on
    /// the folder, and waits for a game image (there is none in a test).
    #[test]
    #[ignore = "needs a VISE build: NATIV64_TEST_VISE_DIR"]
    fn a_real_vise_starts_and_waits_for_the_image() {
        let dir = PathBuf::from(std::env::var_os("NATIV64_TEST_VISE_DIR").expect("NATIV64_TEST_VISE_DIR"));
        std::env::set_var("VISE_LINUX_DISABLE", "1");
        let get = start_in(&dir).expect("VISE starts").expect("VISE reports its state");
        std::thread::sleep(Duration::from_millis(300));
        let mut s = Status { size: std::mem::size_of::<Status>() as u32, ..Status::default() };
        assert_eq!(unsafe { get(&mut s) }, 1);
        assert_eq!(s.size, 40, "the V2 status");
        assert_eq!(s.state, WAITING, "no game image in a test");
        assert_eq!(s.matched_image_base, 0);
        let log = std::fs::read_to_string(dir.join("vise.log")).expect("vise.log");
        assert!(log.contains("bootstrap started"), "{log}");
    }

    #[test]
    fn a_preloaded_core_is_seen() {
        // Read only: the variable of this test process.
        let had = std::env::var("LD_PRELOAD").ok();
        assert_eq!(preloaded(), had.is_some_and(|v| v.contains(CORE)));
    }
}
