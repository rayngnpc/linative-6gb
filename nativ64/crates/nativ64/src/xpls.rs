//! Persistent local storage of the game runtime (`XPersistentLocalStorage*`), served from
//! `QueryApiImpl`: a folder of the title's own that keeps what the title writes there across
//! runs.
//!
//! The title is given the Windows path [`PATH`]. Its file calls resolve it through
//! [`crate::paths`] like any other title path, so the folder on the host is that path's write
//! mapping, `<write dir>/PersistentLocalStorage` (`$XDG_DATA_HOME/nativ64/<exe stem>/...`, the
//! per-title data directory beside the game save root; never the install directory, never a
//! cache). The folder is made the first time the title asks for the path or the space. Nothing
//! is kept in memory: what is on disk is the storage.
//!
//! The space reported is the config's `<PersistentLocalStorage><SizeMB>`, less what the folder
//! holds; what can be written now is also bounded by the host disk. Asking the user for more
//! space completes at once: granted when the space left covers the request, otherwise declined
//! (`E_ABORT`), as there is nobody to ask and the size is fixed.
//!
//! Interface ids, slot order and the space structure's field order come from another loader's
//! tables; the meaning of each method from the public GDK documentation; no code is shared. Each
//! slot logs its first use. No Wine oracle exists.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::com::Guid;
use crate::xasync::{self, AsyncBlock, E_ABORT, E_INVALIDARG};
use crate::xgame::{title_config, FirstUse, E_FAIL};
use crate::xgameruntime::{new_object, table, Table, S_OK};

pub type HRESULT = i32;

/// The persistent local storage API id.
pub const PROVIDER: Guid = Guid::new(
    0xf4fa_f4d4,
    0x2d04,
    0x4fce,
    [0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84],
);
/// The interface this title asks for.
pub const IID: Guid = Guid::new(
    0x41a4_e10c,
    0x5a7e,
    0x41d9,
    [0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6],
);

/// `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)`: the title declares no persistent local storage.
pub const E_NOT_SUPPORTED: HRESULT = 0x8007_0032u32 as i32;
/// `E_ACCESSDENIED`: the folder would be inside the package.
pub const E_ACCESSDENIED: HRESULT = 0x8007_0005u32 as i32;

/// The path the title is given (with its trailing separator, so names can be appended).
pub const PATH: &str = "T:\\PersistentLocalStorage\\";

/// The host folder behind [`PATH`]: its write mapping.
pub fn host_dir() -> Option<PathBuf> {
    let dir = crate::paths::map_write_path(PATH)?;
    #[cfg(test)]
    assert!(
        dir.starts_with(std::env::temp_dir()),
        "tests keep persistent local storage in a temporary directory, not {}",
        dir.display()
    );
    Some(dir)
}

/// The quota in bytes, if the config declares one.
fn quota() -> Option<u64> {
    title_config()
        .persistent_local_storage_mb
        .map(|mb| mb.saturating_mul(1 << 20))
}

/// The folder, made if missing; `Err` with the HRESULT for the title.
fn folder() -> Result<PathBuf, HRESULT> {
    static SAID: AtomicBool = AtomicBool::new(false);
    let first = !SAID.swap(true, Ordering::Relaxed);
    if quota().is_none() {
        if first {
            eprintln!(
                "nativ64: XPersistentLocalStorage: the title config declares no \
                 <PersistentLocalStorage>, refused"
            );
        }
        return Err(E_NOT_SUPPORTED);
    }
    let Some(dir) = host_dir() else {
        return Err(E_FAIL);
    };
    if crate::paths::is_under_any(&dir, &crate::paths::package_dirs()) {
        if first {
            eprintln!(
                "nativ64: XPersistentLocalStorage refuses {}: inside the title's package",
                dir.display()
            );
        }
        return Err(E_ACCESSDENIED);
    }
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("nativ64: XPersistentLocalStorage {}: {e}", dir.display());
        return Err(E_FAIL);
    }
    if first {
        eprintln!(
            "nativ64: XPersistentLocalStorage {PATH} is {} ({} MB)",
            dir.display(),
            quota().unwrap_or(0) >> 20
        );
    }
    Ok(dir)
}

/// Bytes of the files under `dir` (symbolic links not followed).
fn used_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|e| match e.path().symlink_metadata() {
            Ok(m) if m.is_dir() => used_bytes(&e.path()),
            Ok(m) => m.len(),
            Err(_) => 0,
        })
        .sum()
}

/// What the host file system lets us write under `dir`; unlimited when it cannot say.
fn disk_free(dir: &Path) -> u64 {
    let Ok(text) = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()) else {
        return u64::MAX;
    };
    // SAFETY: a valid path string and a zeroed out-structure.
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(text.as_ptr(), &mut s) != 0 {
            return u64::MAX;
        }
        (s.f_bavail as u64).saturating_mul(s.f_frsize as u64)
    }
}

/// `XPersistentLocalStorageSpaceInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpaceInfo {
    /// What can be written now: the space left, as far as the host disk allows.
    pub available_free_bytes: u64,
    /// The quota less what is used.
    pub total_free_bytes: u64,
    pub used_bytes: u64,
    /// The quota.
    pub total_bytes: u64,
}

const _: () = assert!(size_of::<SpaceInfo>() == 32);

fn space() -> Result<SpaceInfo, HRESULT> {
    let dir = folder()?;
    let total = quota().unwrap_or(0);
    let used = used_bytes(&dir);
    let free = total.saturating_sub(used);
    Ok(SpaceInfo {
        available_free_bytes: free.min(disk_free(&dir)),
        total_free_bytes: free,
        used_bytes: used,
        total_bytes: total,
    })
}

// The object's methods.

type This = *mut std::ffi::c_void;

static USED: FirstUse = FirstUse::new();

/// The bytes [`PATH`] takes with its NUL.
const PATH_SIZE: usize = PATH.len() + 1;

/// `XPersistentLocalStorageGetPathSize(out)`: with the NUL.
extern "win64" fn path_size(_: This, out: *mut usize) -> HRESULT {
    USED.note(3, "XPersistentLocalStorageGetPathSize");
    if out.is_null() {
        return E_INVALIDARG;
    }
    if let Err(hr) = folder() {
        return hr;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(PATH_SIZE) };
    S_OK
}

/// `XPersistentLocalStorageGetPath(size, buffer, used)`. A buffer too small fails with
/// `E_FAIL` (the console's documented answer), nothing written but the size needed.
extern "win64" fn path(_: This, size: usize, buffer: *mut u8, used: *mut usize) -> HRESULT {
    USED.note(4, "XPersistentLocalStorageGetPath");
    if let Err(hr) = folder() {
        return hr;
    }
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(PATH_SIZE) };
    }
    if buffer.is_null() {
        return E_INVALIDARG;
    }
    if size < PATH_SIZE {
        return E_FAIL;
    }
    // SAFETY: the buffer holds `size >= PATH_SIZE` bytes.
    unsafe {
        buffer.copy_from_nonoverlapping(PATH.as_ptr(), PATH.len());
        buffer.add(PATH.len()).write(0);
    }
    S_OK
}

/// `XPersistentLocalStorageGetSpaceInfo(out)`.
extern "win64" fn space_info(_: This, out: *mut SpaceInfo) -> HRESULT {
    USED.note(5, "XPersistentLocalStorageGetSpaceInfo");
    if out.is_null() {
        return E_INVALIDARG;
    }
    match space() {
        Ok(s) => {
            // SAFETY: checked non-null; the title passes room for the structure.
            unsafe { out.write(s) };
            S_OK
        }
        Err(hr) => hr,
    }
}

/// Identity of our prompts.
static PROMPT: u8 = 0;

/// `XPersistentLocalStoragePromptUserForSpaceAsync(bytes, block)`: nobody to ask; granted when
/// the space left covers `bytes`, declined otherwise.
extern "win64" fn prompt_for_space(_: This, bytes: u64, block: *mut AsyncBlock) -> HRESULT {
    USED.note(6, "XPersistentLocalStoragePromptUserForSpaceAsync");
    let hr = match space() {
        Ok(s) if bytes <= s.total_free_bytes => S_OK,
        Ok(s) => {
            eprintln!(
                "nativ64: XPersistentLocalStoragePromptUserForSpaceAsync {bytes} bytes: only {} \
                 left, declined",
                s.total_free_bytes
            );
            E_ABORT
        }
        Err(hr) => hr,
    };
    xasync::finished(block, (&raw const PROMPT).cast(), hr, Vec::new())
}

/// `XPersistentLocalStoragePromptUserForSpaceResult(block)`.
extern "win64" fn prompt_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    USED.note(7, "XPersistentLocalStoragePromptUserForSpaceResult");
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const PROMPT).cast(), 0, none, none.cast())
}

const SLOTS: usize = 8;
static VTBL: Table<SLOTS> = table!(SLOTS;
    path_size,        // 3
    path,             // 4
    space_info,       // 5
    prompt_for_space, // 6
    prompt_result,    // 7
);
static IIDS: [Guid; 1] = [IID];

/// The persistent local storage object for `QueryApiImpl`.
pub fn query(api: &Guid, iid: &Guid) -> Option<*mut std::ffi::c_void> {
    (*api == PROVIDER && *iid == IID).then(|| new_object(&VTBL, &IIDS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_ms_win_core_file::{CreateFileW, ReadFile, WriteFile};
    use crate::com::{release, ComObject};
    use crate::xgame::tests::use_config;
    use crate::xgame::TitleConfig;
    use crate::xgameruntime::{method, QueryApiImpl};
    use std::ffi::c_void;

    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const CREATE_ALWAYS: u32 = 2;
    const OPEN_EXISTING: u32 = 3;
    const INVALID_HANDLE_VALUE: usize = usize::MAX;

    /// Holds the main-module lock and points the write directory at the same temporary
    /// directory the file API tests use (`XDG_DATA_HOME`), so nothing reaches the user's data.
    /// The storage folder starts empty.
    struct Sandbox {
        _lock: std::sync::MutexGuard<'static, ()>,
    }
    fn sandbox() -> Sandbox {
        let lock = crate::paths::MAIN_MODULE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let root = std::env::temp_dir().join(format!("nativ64-wr-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let ours = std::env::var_os("XDG_DATA_HOME")
            .is_some_and(|v| PathBuf::from(v).starts_with(std::env::temp_dir()));
        if !ours {
            std::env::set_var("XDG_DATA_HOME", &root);
        }
        assert!(crate::paths::write_dir().starts_with(std::env::temp_dir()));
        let _ = std::fs::remove_dir_all(host_dir().unwrap());
        Sandbox { _lock: lock }
    }

    fn config(mb: Option<u64>) -> TitleConfig {
        TitleConfig {
            persistent_local_storage_mb: mb,
            ..TitleConfig::default()
        }
    }

    fn object() -> *mut c_void {
        let mut obj = std::ptr::null_mut();
        // SAFETY: valid GUIDs and out pointer.
        assert_eq!(unsafe { QueryApiImpl(&PROVIDER, &IID, &mut obj) }, S_OK);
        assert!(!obj.is_null());
        obj
    }
    fn drop_object(o: *mut c_void) {
        // SAFETY: one reference from `object`.
        assert_eq!(unsafe { release(o as *mut ComObject<Table<SLOTS>, ()>) }, 0);
    }

    type SizeFn = extern "win64" fn(This, *mut usize) -> HRESULT;
    type PathFn = extern "win64" fn(This, usize, *mut u8, *mut usize) -> HRESULT;
    type SpaceFn = extern "win64" fn(This, *mut SpaceInfo) -> HRESULT;

    /// The path as the title reads it: the size first, then the text.
    fn title_path(o: *mut c_void) -> String {
        // SAFETY: the slots' real signatures.
        let (size_of_path, get): (SizeFn, PathFn) = unsafe { (method(o, 3), method(o, 4)) };
        let mut size = 0;
        assert_eq!(size_of_path(o, &mut size), S_OK);
        let mut buf = vec![0xffu8; size];
        let mut used = 0;
        assert_eq!(get(o, size, buf.as_mut_ptr(), &mut used), S_OK);
        assert_eq!(used, size);
        assert_eq!(buf[size - 1], 0);
        String::from_utf8(buf[..size - 1].to_vec()).unwrap()
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    #[test]
    fn the_path_and_its_size() {
        let _s = sandbox();
        let _c = use_config(config(Some(2048)));
        let o = object();
        assert_eq!(title_path(o), PATH);
        assert!(host_dir().unwrap().is_dir(), "made on first ask");
        assert!(host_dir().unwrap().starts_with(crate::paths::write_dir()));
        // SAFETY: the slot's real signature.
        let get: PathFn = unsafe { method(o, 4) };
        let mut buf = [0xffu8; PATH_SIZE];
        let mut used = 0;
        assert_eq!(get(o, PATH_SIZE - 1, buf.as_mut_ptr(), &mut used), E_FAIL);
        assert_eq!(used, PATH_SIZE);
        assert_eq!(buf, [0xff; PATH_SIZE]);
        assert_eq!(
            get(o, PATH_SIZE, std::ptr::null_mut(), &mut used),
            E_INVALIDARG
        );
        assert_eq!(
            get(o, PATH_SIZE, buf.as_mut_ptr(), std::ptr::null_mut()),
            S_OK
        );
        // SAFETY: as above.
        let size: SizeFn = unsafe { method(o, 3) };
        assert_eq!(size(o, std::ptr::null_mut()), E_INVALIDARG);
        drop_object(o);
    }

    #[test]
    fn a_title_without_storage_is_refused() {
        let _s = sandbox();
        let _c = use_config(config(None));
        let o = object();
        // SAFETY: the slots' real signatures.
        let (size, space): (SizeFn, SpaceFn) = unsafe { (method(o, 3), method(o, 5)) };
        let mut n = 7;
        assert_eq!(size(o, &mut n), E_NOT_SUPPORTED);
        assert_eq!(n, 7);
        let mut info = SpaceInfo::default();
        assert_eq!(space(o, &mut info), E_NOT_SUPPORTED);
        assert!(!host_dir().unwrap().exists());
        drop_object(o);
    }

    /// A file the title makes under the path, through its own `CreateFileW`, is in the host
    /// folder, counts in the space, and is there for the next run (a new object, nothing kept
    /// in memory) through the same mapping.
    #[test]
    fn a_title_file_lands_in_the_folder_and_stays() {
        let _s = sandbox();
        let _c = use_config(config(Some(1)));
        let o = object();
        let file = format!("{}profile\\settings.bin", title_path(o));
        let dir = format!("{}profile", title_path(o));
        let data: Vec<u8> = (0..1000u32).map(|i| i as u8).collect();
        // SAFETY: the file API's documented arguments; buffers live across the calls.
        unsafe {
            let d = wide(&dir);
            assert_eq!(
                crate::api_ms_win_core_file::CreateDirectoryW(d.as_ptr(), std::ptr::null()),
                1
            );
            let name = wide(&file);
            let h = CreateFileW(
                name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                std::ptr::null(),
                CREATE_ALWAYS,
                0,
                0,
            );
            assert_ne!(h, INVALID_HANDLE_VALUE);
            let mut n = 0u32;
            assert_eq!(
                WriteFile(h, data.as_ptr(), 1000, &mut n, std::ptr::null()),
                1
            );
            assert_eq!(n, 1000);
            crate::handles::close_handle(h);
        }
        let host = host_dir().unwrap().join("profile").join("settings.bin");
        assert_eq!(std::fs::read(&host).unwrap(), data, "{}", host.display());

        // SAFETY: the slot's real signature.
        let space: SpaceFn = unsafe { method(o, 5) };
        let mut info = SpaceInfo::default();
        assert_eq!(space(o, &mut info), S_OK);
        assert_eq!(info.total_bytes, 1 << 20);
        assert_eq!(info.used_bytes, 1000);
        assert_eq!(info.total_free_bytes, (1 << 20) - 1000);
        assert!(info.available_free_bytes <= info.total_free_bytes);
        assert_eq!(space(o, std::ptr::null_mut()), E_INVALIDARG);
        drop_object(o);

        // The next run: a new object, the same path, the file read back through the mapping.
        let o = object();
        assert_eq!(title_path(o), PATH);
        // SAFETY: as above.
        unsafe {
            let name = wide(&format!("{}PROFILE\\Settings.bin", title_path(o)));
            let h = CreateFileW(
                name.as_ptr(),
                GENERIC_READ,
                1,
                std::ptr::null(),
                OPEN_EXISTING,
                0,
                0,
            );
            assert_ne!(h, INVALID_HANDLE_VALUE);
            let mut back = vec![0u8; 2000];
            let mut n = 0u32;
            assert_eq!(
                ReadFile(h, back.as_mut_ptr(), 2000, &mut n, std::ptr::null()),
                1
            );
            assert_eq!(&back[..n as usize], &data[..]);
            crate::handles::close_handle(h);
        }
        drop_object(o);
        let _ = std::fs::remove_dir_all(host_dir().unwrap());
    }

    #[test]
    fn a_prompt_is_granted_within_the_space_left() {
        let _s = sandbox();
        let _c = use_config(config(Some(1)));
        std::fs::create_dir_all(host_dir().unwrap()).unwrap();
        std::fs::write(host_dir().unwrap().join("x"), [0u8; 100]).unwrap();
        let o = object();
        // SAFETY: the slots' real signatures.
        let (prompt, result): (
            extern "win64" fn(This, u64, *mut AsyncBlock) -> HRESULT,
            extern "win64" fn(This, *mut AsyncBlock) -> HRESULT,
        ) = unsafe { (method(o, 6), method(o, 7)) };
        let left = (1u64 << 20) - 100;
        for (bytes, expect) in [(left, S_OK), (left + 1, E_ABORT)] {
            let mut b = AsyncBlock {
                queue: std::ptr::null(),
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            };
            assert_eq!(prompt(o, bytes, &mut b), S_OK);
            assert_eq!(xasync::XAsyncGetStatus(&mut b, true), expect);
            assert_eq!(result(o, &mut b), expect, "{bytes} bytes");
        }
        drop_object(o);
        let _ = std::fs::remove_dir_all(host_dir().unwrap());
    }

    #[test]
    fn only_the_title_interface_is_served() {
        assert!(query(&PROVIDER, &PROVIDER).is_none());
        assert!(query(&IID, &IID).is_none());
    }
}
