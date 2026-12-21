//! The capture API of the game runtime (`XAppCapture*`) and the shell object beside it, served
//! from `QueryApiImpl` only while an engine can take a picture of its window
//! ([`set_capture_source`]; vkx can, larp cannot, and without a source both stay refused as
//! before).
//!
//! The title's photo mode calls `XAppCaptureTakeScreenshot` (slot 5, offset 0x28) from a
//! task-queue thread and reports the photo as saved only when it succeeds. The frame shown next
//! is written as a PNG under [`crate::paths::photo_dir`] (`photo-YYYYMMDD-HHMMSS[-n].png`), and
//! the call returns once the file exists, so "saved" is true. The shell object (`XLaunchUri`,
//! `XDisplayAcquireTimeoutDeferral`, `XDisplayCloseTimeoutDeferral`) has its full table: a short
//! one let the title read past it. Provider and interface ids are those the title's `.rdata`
//! holds (provider at RVA 0x5f411c0, interface 0x5f411d0, shell 0x5f41090); the design follows
//! PengVIn's capture provider (pengvin-hle `modules/display.rs`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use crate::com::{Guid, E_FAIL, E_INVALIDARG, E_POINTER};
use crate::xgame::FirstUse;
use crate::xgameruntime::{new_object, table, Table, E_NOTIMPL, S_OK};

/// The capture API id.
pub const PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// The capture interface this title asks for.
pub const IID: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);
/// The shell API (its own interface id too).
pub const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);

/// How long the title's call waits for its picture (a 1080p frame read back and written took
/// about 120 ms in PengVIn's measurement).
pub const PHOTO_WAIT_MS: u32 = 5000;

/// The engine's camera: writes the next shown frame as a PNG at the path, waiting up to the
/// milliseconds given. 0 written, 1 no frame in time, any other value an error.
pub type CaptureSource = fn(&Path, u32) -> i32;

static SOURCE: RwLock<Option<CaptureSource>> = RwLock::new(None);

/// Serves the capture and shell APIs with `source` (`None`: refused again).
pub fn set_capture_source(source: Option<CaptureSource>) {
    *SOURCE.write().unwrap_or_else(|e| e.into_inner()) = source;
}

fn source() -> Option<CaptureSource> {
    *SOURCE.read().unwrap_or_else(|e| e.into_inner())
}

static USED: FirstUse = FirstUse::new();
static SHELL_USED: FirstUse = FirstUse::new();

type This = *mut c_void;

/// `XAppCaptureTakeScreenshotResult`: the picture's id as a C string, and the formats it was
/// kept in (offset 0xFA).
#[repr(C)]
pub struct ScreenshotResult {
    pub local_id: [u8; 250],
    pub formats: u16,
}

/// `XAppCaptureScreenshotFormatFlag::SDR`: the PNG is 8-bit sRGB, HDR pictures included.
pub const FORMAT_SDR: u16 = 1;

/// The local time as `20261215-163811`.
fn stamp() -> String {
    // SAFETY: `time` takes a null pointer; `localtime_r` fills the zeroed `tm` it is given.
    let tm = unsafe {
        let secs = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&secs, &mut tm);
        tm
    };
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// A file in `folder` for a photo taken at `stamp` that does not exist yet: a second one in the
/// same second is `-2`, and so on.
pub fn free_photo(folder: &Path, stamp: &str) -> PathBuf {
    let mut path = folder.join(format!("photo-{stamp}.png"));
    let mut n = 1;
    while path.symlink_metadata().is_ok() {
        n += 1;
        path = folder.join(format!("photo-{stamp}-{n}.png"));
    }
    path
}

/// The answer for the picture at `path`: its file name without the ending as the id (cut to
/// fit, always terminated), kept as SDR.
pub fn screenshot_result(path: &Path) -> ScreenshotResult {
    let mut result = ScreenshotResult {
        local_id: [0; 250],
        formats: FORMAT_SDR,
    };
    let id = path
        .file_stem()
        .map(|s| s.as_encoded_bytes())
        .unwrap_or_default();
    let n = id.len().min(result.local_id.len() - 1);
    result.local_id[..n].copy_from_slice(&id[..n]);
    result
}

/// Takes a photo into `folder` with `take`: the path written, or why not.
pub fn take_into(folder: &Path, take: CaptureSource) -> Result<PathBuf, String> {
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let path = free_photo(folder, &stamp());
    match take(&path, PHOTO_WAIT_MS) {
        0 => Ok(path),
        1 => Err(format!("no frame was shown within {PHOTO_WAIT_MS} ms")),
        e => Err(format!("the frame could not be read back or written ({e})")),
    }
}

extern "win64" fn diagnostic_screenshot(_: This) -> i32 {
    USED.note(3, "XAppCapture diagnostic screenshot (unimplemented)");
    E_NOTIMPL
}

extern "win64" fn diagnostic_clip(_: This) -> i32 {
    USED.note(4, "XAppCapture diagnostic clip (unimplemented)");
    E_NOTIMPL
}

/// `XAppCaptureTakeScreenshot(user, result)`.
extern "win64" fn take_screenshot(_: This, _user: *const c_void, result: *mut ScreenshotResult) -> i32 {
    USED.note(5, "XAppCaptureTakeScreenshot");
    if result.is_null() {
        return E_INVALIDARG;
    }
    let Some(take) = source() else {
        return E_FAIL;
    };
    match take_into(&crate::paths::photo_dir(), take) {
        Ok(path) => {
            eprintln!("nativ64: photo mode: saved {}", path.display());
            // SAFETY: the title's result structure, 252 bytes.
            unsafe { result.write_unaligned(screenshot_result(&path)) };
            S_OK
        }
        Err(why) => {
            eprintln!("nativ64: photo mode: not saved: {why}");
            E_FAIL
        }
    }
}

/// `XLaunchUri(user, uri)`: no browser or store is opened from a game.
extern "win64" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> i32 {
    SHELL_USED.note(3, "XLaunchUri");
    let uri = if uri.is_null() {
        String::new()
    } else {
        // SAFETY: the title passes a NUL-terminated string.
        unsafe { std::ffi::CStr::from_ptr(uri) }
            .to_string_lossy()
            .into_owned()
    };
    eprintln!("nativ64: XLaunchUri({uri}): not opened");
    E_NOTIMPL
}

static DEFERRAL: u8 = 0;

/// `XDisplayAcquireTimeoutDeferral(handle)`: a handle that keeps nothing (the screen never
/// sleeps under the title's control).
extern "win64" fn acquire_deferral(_: This, out: *mut *mut c_void) -> i32 {
    SHELL_USED.note(4, "XDisplayAcquireTimeoutDeferral");
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the title's out pointer.
    unsafe { *out = (&raw const DEFERRAL).cast_mut().cast() };
    S_OK
}

/// `XDisplayCloseTimeoutDeferral(handle)`.
extern "win64" fn close_deferral(_: This, _handle: *mut c_void) {
    SHELL_USED.note(5, "XDisplayCloseTimeoutDeferral");
}

const SLOTS: usize = 6;
static CAPTURE_VTBL: Table<SLOTS> = table!(SLOTS;
    diagnostic_screenshot, // 3 (0x18)
    diagnostic_clip,       // 4 (0x20)
    take_screenshot,       // 5 (0x28)
);
static CAPTURE_IIDS: [Guid; 1] = [IID];
static SHELL_VTBL: Table<SLOTS> = table!(SLOTS;
    launch_uri,       // 3 (0x18)
    acquire_deferral, // 4 (0x20)
    close_deferral,   // 5 (0x28)
);
static SHELL_IIDS: [Guid; 1] = [SHELL];

/// The capture or shell object for `QueryApiImpl`, while an engine takes pictures.
pub fn query(api: &Guid, iid: &Guid) -> Option<*mut c_void> {
    source()?;
    if *api == PROVIDER && *iid == IID {
        Some(new_object(&CAPTURE_VTBL, &CAPTURE_IIDS))
    } else if *api == SHELL && *iid == SHELL {
        Some(new_object(&SHELL_VTBL, &SHELL_IIDS))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xgameruntime::{method, QueryApiImpl, E_API_NOT_FOUND};

    type Take = extern "win64" fn(This, *const c_void, *mut ScreenshotResult) -> i32;
    type Acquire = extern "win64" fn(This, *mut *mut c_void) -> i32;
    type Close = extern "win64" fn(This, *mut c_void);

    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn query_api(api: &Guid, iid: &Guid) -> (i32, *mut c_void) {
        let mut out = std::ptr::null_mut();
        // SAFETY: valid ids and out pointer.
        let hr = unsafe { QueryApiImpl(api, iid, &mut out) };
        (hr, out)
    }

    fn folder(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nativ64-photo-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn refused_without_an_engine() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_capture_source(None);
        assert_eq!(query_api(&PROVIDER, &IID), (E_API_NOT_FOUND, std::ptr::null_mut()));
        assert_eq!(query_api(&SHELL, &SHELL), (E_API_NOT_FOUND, std::ptr::null_mut()));
    }

    #[test]
    fn a_photo_is_answered_once_written() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        fn writes(path: &Path, wait: u32) -> i32 {
            assert_eq!(wait, PHOTO_WAIT_MS);
            std::fs::write(path, b"png").unwrap();
            0
        }
        set_capture_source(Some(writes));
        let (hr, obj) = query_api(&PROVIDER, &IID);
        assert_eq!(hr, S_OK);
        // SAFETY: slot 5's signature.
        let take: Take = unsafe { method(obj, 5) };
        assert_eq!(take(obj, std::ptr::null(), std::ptr::null_mut()), E_INVALIDARG);
        let d = folder("ok");
        let path = take_into(&d, writes).unwrap();
        assert!(path.starts_with(&d) && path.exists());
        let name = path.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with("photo-") && name.ends_with(".png") && name.len() == "photo-20261215-163811.png".len());
        std::fs::remove_dir_all(&d).unwrap();
        set_capture_source(None);
    }

    #[test]
    fn a_photo_not_taken_is_an_error() {
        let d = folder("late");
        let late: CaptureSource = |_, _| 1;
        assert!(take_into(&d, late).unwrap_err().contains("5000 ms"));
        let broken: CaptureSource = |_, _| -2;
        assert!(take_into(&d, broken).unwrap_err().contains("(-2)"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_shell_table_covers_its_deferral_slots() {
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_capture_source(Some(|_, _| 0));
        let (hr, obj) = query_api(&SHELL, &SHELL);
        assert_eq!(hr, S_OK);
        // SAFETY: slots 4 and 5's signatures.
        let (acquire, close): (Acquire, Close) = unsafe { (method(obj, 4), method(obj, 5)) };
        let mut handle = std::ptr::null_mut();
        assert_eq!(acquire(obj, &mut handle), S_OK);
        assert!(!handle.is_null());
        close(obj, handle);
        assert_eq!(acquire(obj, std::ptr::null_mut()), E_POINTER);
        set_capture_source(None);
    }

    /// The title reads the id as a C string and the formats at 0xFA, as `XAppCapture.h` lays
    /// them out.
    #[test]
    fn the_result_is_laid_out_as_the_title_reads_it() {
        assert_eq!(size_of::<ScreenshotResult>(), 252);
        assert_eq!(std::mem::offset_of!(ScreenshotResult, formats), 250);
        let r = screenshot_result(Path::new("/p/photo-20261215-163811.png"));
        let id = std::ffi::CStr::from_bytes_until_nul(&r.local_id).unwrap();
        assert_eq!(id.to_bytes(), b"photo-20261215-163811");
        assert_eq!(r.formats, FORMAT_SDR);
        let long = screenshot_result(Path::new(&format!("/p/{}.png", "p".repeat(400))));
        assert_eq!((long.local_id[248], long.local_id[249]), (b'p', 0));
    }

    #[test]
    fn photos_of_one_second_keep_their_own_files() {
        let d = folder("same");
        std::fs::create_dir_all(&d).unwrap();
        let mut names = Vec::new();
        for _ in 0..3 {
            let p = free_photo(&d, "20261215-163811");
            std::fs::write(&p, b"").unwrap();
            names.push(p.file_name().unwrap().to_str().unwrap().to_owned());
        }
        assert_eq!(
            names,
            [
                "photo-20261215-163811.png",
                "photo-20261215-163811-2.png",
                "photo-20261215-163811-3.png"
            ]
        );
        std::fs::remove_dir_all(&d).unwrap();
    }
}
