//! The game save provider of the game runtime (`XGameSave*`), served from `QueryApiImpl`: the one
//! offline user's containers of named blobs, kept on the host under
//! [`crate::paths::game_save_dir`] (beside the title's write directory, never in its install
//! directory or a cache).
//!
//! On disk a provider is a folder per user and service configuration id. Each container is one
//! file holding its exact name, its display name, a table of blob names and sizes, then the
//! blob bytes. Submitting an update writes the whole new container to a temporary file beside
//! the old one, flushes it to the disk, renames it over the old one and flushes the folder, so
//! the container is the old version or the new one, never a mix; an update that fails or is
//! closed without being submitted changes nothing. A container's file name is its name escaped
//! so that case survives a case-insensitive file system (`A` is `^a`, other bytes outside
//! `a-z 0-9 _ -` are `%XX`), cut into 200-byte folder levels when long; the name inside the file
//! is checked against it. There is no cloud copy, so nothing ever needs a sync.
//!
//! Every call does its disk work at once on the calling thread. The async forms then complete
//! through [`crate::xasync`] as `XUserAddAsync` does: the block's completion callback is queued
//! on its queue's completion port (run when the title dispatches a manual port, on a thread of
//! ours otherwise), and the result functions take the result from the block. Blob names handed
//! back in `XGameSaveBlob`s point at strings we keep for the life of the process, so a read
//! needs room for the blob array and the data only.
//!
//! Slot order and interface ids come from another loader's tables; the meaning of each method,
//! the name rules, the limits and the error codes from the public GDK documentation; no code is
//! shared. Each slot logs its first use, and every failure is logged (the first 64). No Wine
//! oracle exists.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod larp_import;

use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};
use std::ffi::{c_char, c_void, CStr, CString};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::com::Guid;
use crate::xasync::{
    self, AsyncBlock, ProviderData, E_INVALIDARG, E_NOT_SUFFICIENT_BUFFER, OP_BEGIN, OP_CLEANUP,
    OP_GET_RESULT,
};
use crate::xgameruntime::{new_object, table, Table, S_OK};

pub type HRESULT = i32;

/// The game save provider's API id (older titles also ask with it as the interface).
pub const PROVIDER: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);
/// The interface this title asks for; same slots, same arguments.
pub const IID: Guid = Guid::new(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);

// The documented errors.
pub const E_GS_INVALID_CONTAINER_NAME: HRESULT = 0x8083_0001u32 as i32;
pub const E_GS_NO_ACCESS: HRESULT = 0x8083_0002u32 as i32;
pub const E_GS_OUT_OF_LOCAL_STORAGE: HRESULT = 0x8083_0003u32 as i32;
pub const E_GS_UPDATE_TOO_BIG: HRESULT = 0x8083_0005u32 as i32;
pub const E_GS_QUOTA_EXCEEDED: HRESULT = 0x8083_0006u32 as i32;
pub const E_GS_PROVIDED_BUFFER_TOO_SMALL: HRESULT = 0x8083_0007u32 as i32;
pub const E_GS_BLOB_NOT_FOUND: HRESULT = 0x8083_0008u32 as i32;

/// What one user may keep per title (documented: 256 MB).
pub const QUOTA: u64 = 256 << 20;
/// What one update may write (documented: `GS_MAX_BLOB_SIZE`, 16 MB).
pub const MAX_UPDATE: usize = 16 << 20;
/// The documented longest container name.
const MAX_CONTAINER_NAME: usize = 256;

/// Start of a container file, with the format's version.
const MAGIC: &[u8; 8] = b"n64gsav\x01";
const SAVED: &str = "sav";
const TEMPORARY: &str = "tmp";
const LEVEL: &str = "d";
/// Longest piece of an escaped name in one file name.
const PIECE: usize = 200;

/// Held by every operation on the files, so none sees another's half-done work.
static FILES: Mutex<()> = Mutex::new(());

fn files() -> MutexGuard<'static, ()> {
    FILES.lock().unwrap_or_else(|e| e.into_inner())
}

static FIRST_USE: AtomicU32 = AtomicU32::new(0);

/// Logs the first call of `slot`, so a run shows which forms (sync, async) the title uses.
fn first_use(slot: u32, what: &str) {
    if FIRST_USE.fetch_or(1 << slot, Ordering::Relaxed) & (1 << slot) == 0 {
        eprintln!("nativ64: XGameSave {what} (slot {slot}) first used");
    }
}

static FAILURES: AtomicU32 = AtomicU32::new(0);

/// `hr`, logged when it is a failure (the first 64).
fn logged(what: &str, hr: HRESULT) -> HRESULT {
    if hr < 0 && FAILURES.fetch_add(1, Ordering::Relaxed) < 64 {
        eprintln!("nativ64: XGameSave {what}: {:#010x}", hr as u32);
    }
    hr
}

fn io_error(what: &str, path: &Path, e: &std::io::Error) -> HRESULT {
    eprintln!("nativ64: XGameSave {what} {}: {e}", path.display());
    match e.raw_os_error() {
        Some(libc::ENOSPC) | Some(libc::EDQUOT) => E_GS_OUT_OF_LOCAL_STORAGE,
        _ => E_GS_NO_ACCESS,
    }
}

/// The title's NUL-terminated string, as bytes.
fn bytes_of(s: *const c_char) -> Option<Vec<u8>> {
    // SAFETY: the title passes NULL or a NUL-terminated string.
    (!s.is_null()).then(|| unsafe { CStr::from_ptr(s) }.to_bytes().to_vec())
}

fn put<T>(out: *mut T, value: T) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a `T`.
    unsafe { out.write(value) };
    S_OK
}

// Names.

/// A valid container name as documented: an optional path part (up to and including the last
/// `/`) of letters, digits, `_` and `/`; a file part of letters, digits, `_`, `.` and `-`, not
/// empty, not ending in `.`, without `..`; 256 characters at most.
pub fn valid_container_name(name: &[u8]) -> bool {
    let (path, file) = match name.iter().rposition(|&b| b == b'/') {
        Some(i) => name.split_at(i + 1),
        None => (&[][..], name),
    };
    name.len() <= MAX_CONTAINER_NAME
        && path
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
        && !file.is_empty()
        && !file.ends_with(b".")
        && !file.windows(2).any(|w| w == b"..")
        && file
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// `name` as file-name text that keeps case on a case-insensitive file system: `a-z`, `0-9`, `_`
/// and `-` stay, `A-Z` become `^` and the lower-case letter, any other byte `%XX`. The result
/// never holds a `.` or a `/`.
fn escape(name: &[u8]) -> String {
    let mut out = String::with_capacity(name.len());
    for &b in name {
        match b {
            b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' => out.push(b as char),
            b'A'..=b'Z' => {
                out.push('^');
                out.push(b.to_ascii_lowercase() as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// The name [`escape`] made `text` from; `None` for text it never makes.
fn unescape(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len());
    let mut it = text.bytes();
    while let Some(b) = it.next() {
        match b {
            b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' => out.push(b),
            b'^' => match it.next()? {
                c @ b'a'..=b'z' => out.push(c.to_ascii_uppercase()),
                _ => return None,
            },
            b'%' => {
                let hex = [it.next()?, it.next()?];
                if !hex.iter().all(|h| matches!(h, b'0'..=b'9' | b'A'..=b'F')) {
                    return None;
                }
                out.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
            }
            _ => return None,
        }
    }
    Some(out)
}

/// The file of container `name` under a provider's folder: the escaped name in pieces of at
/// most [`PIECE`] bytes, every piece but the last a folder (`<piece>.d`), the last the file
/// (`<piece>.sav`).
fn container_path(root: &Path, name: &str) -> PathBuf {
    let text = escape(name.as_bytes());
    let pieces: Vec<&str> = text
        .as_bytes()
        .chunks(PIECE)
        .map(|c| std::str::from_utf8(c).expect("escaped text is ASCII"))
        .collect();
    let mut path = root.to_path_buf();
    for (i, piece) in pieces.iter().enumerate() {
        let kind = if i + 1 == pieces.len() { SAVED } else { LEVEL };
        path.push(format!("{piece}.{kind}"));
    }
    path
}

/// Kept copies of blob names, handed to the title in `XGameSaveBlob`s; never freed (a title has
/// a handful of blob names).
static NAMES: Mutex<Option<HashSet<&'static CStr>>> = Mutex::new(None);

fn kept_name(name: &[u8]) -> *const c_char {
    let owned = CString::new(
        name.iter()
            .copied()
            .filter(|&b| b != 0)
            .collect::<Vec<u8>>(),
    )
    .expect("NULs removed");
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let names = names.get_or_insert_with(HashSet::new);
    if let Some(kept) = names.get(owned.as_c_str()) {
        return kept.as_ptr();
    }
    let kept: &'static CStr = Box::leak(owned.into_boxed_c_str());
    names.insert(kept);
    kept.as_ptr()
}

fn c_text(s: &[u8]) -> CString {
    CString::new(s.iter().copied().filter(|&b| b != 0).collect::<Vec<u8>>()).expect("NULs removed")
}

// Container files.

/// A blob in a container file.
#[derive(Clone)]
struct Stored {
    name: Vec<u8>,
    offset: u64,
    size: u64,
}

/// A container file's table.
struct Contents {
    name: String,
    display: String,
    /// By name, in byte order.
    blobs: Vec<Stored>,
    /// Seconds since 1970 (the file's modification time).
    modified: i64,
}

impl Contents {
    fn size(&self) -> u64 {
        self.blobs.iter().map(|b| b.size).sum()
    }
}

fn bad(why: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, why.to_string())
}

/// A container file's table; `None` when the file does not exist.
fn read_contents(path: &Path) -> std::io::Result<Option<Contents>> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    contents_from_file(file).map(Some)
}

fn contents_from_file(file: File) -> std::io::Result<Contents> {
    let meta = file.metadata()?;
    let modified = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs() as i64);
    let mut r = BufReader::new(file);
    let mut read = 0u64;
    let mut take = |n: usize, r: &mut BufReader<File>| -> std::io::Result<Vec<u8>> {
        if n > 1 << 20 {
            return Err(bad("field too long"));
        }
        let mut v = vec![0; n];
        r.read_exact(&mut v)?;
        read += n as u64;
        Ok(v)
    };
    let magic = take(8, &mut r)?;
    if magic != MAGIC {
        return Err(bad("not a game save container"));
    }
    let word = |b: Vec<u8>| u32::from_le_bytes(b.try_into().expect("four bytes")) as usize;
    let n = word(take(4, &mut r)?);
    let name = String::from_utf8(take(n, &mut r)?).map_err(|_| bad("name"))?;
    let n = word(take(4, &mut r)?);
    let display = String::from_utf8_lossy(&take(n, &mut r)?).into_owned();
    let count = word(take(4, &mut r)?);
    if count > 1 << 16 {
        return Err(bad("too many blobs"));
    }
    let mut table = Vec::with_capacity(count);
    for _ in 0..count {
        let n = word(take(4, &mut r)?);
        let blob = take(n, &mut r)?;
        let size = u64::from_le_bytes(take(8, &mut r)?.try_into().expect("eight bytes"));
        table.push((blob, size));
    }
    let mut offset = read;
    let mut blobs = Vec::with_capacity(count);
    for (name, size) in table {
        blobs.push(Stored { name, offset, size });
        offset = offset.checked_add(size).ok_or_else(|| bad("size"))?;
    }
    if offset != meta.len() {
        return Err(bad("length does not match its table"));
    }
    Ok(Contents {
        name,
        display,
        blobs,
        modified,
    })
}

/// Where a blob of a new version comes from.
enum Source<'a> {
    New(&'a [u8]),
    /// `size` bytes at `offset` of the current file.
    Kept {
        offset: u64,
        size: u64,
    },
}

impl Source<'_> {
    fn size(&self) -> u64 {
        match self {
            Source::New(d) => d.len() as u64,
            Source::Kept { size, .. } => *size,
        }
    }
}

fn sync_dir(dir: &Path) -> std::io::Result<()> {
    File::open(dir)?.sync_all()
}

/// Makes the folders from `root` (which exists) down to `dir`, flushing each new one's parent.
fn make_dirs(root: &Path, dir: &Path) -> std::io::Result<()> {
    let Ok(rest) = dir.strip_prefix(root) else {
        return std::fs::create_dir_all(dir);
    };
    let mut at = root.to_path_buf();
    for part in rest.components() {
        let parent = at.clone();
        at.push(part);
        match std::fs::create_dir(&at) {
            Ok(()) => sync_dir(&parent)?,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Writes container `name` with `blobs` (sorted by name) to `path` as one step: a temporary
/// file, flushed, renamed over `path`, the folder flushed. `old` is the current file, for kept
/// blobs. On failure the temporary file is removed and `path` is untouched.
fn commit(
    root: &Path,
    path: &Path,
    name: &str,
    display: &str,
    blobs: &[(&[u8], Source<'_>)],
    old: Option<&File>,
) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or(root);
    make_dirs(root, dir)?;
    let temporary = path.with_extension(TEMPORARY);
    let written = (|| -> std::io::Result<()> {
        let mut w = BufWriter::new(File::create(&temporary)?);
        let field = |w: &mut BufWriter<File>, s: &[u8]| -> std::io::Result<()> {
            w.write_all(&(s.len() as u32).to_le_bytes())?;
            w.write_all(s)
        };
        w.write_all(MAGIC)?;
        field(&mut w, name.as_bytes())?;
        field(&mut w, display.as_bytes())?;
        w.write_all(&(blobs.len() as u32).to_le_bytes())?;
        for (blob, source) in blobs {
            field(&mut w, blob)?;
            w.write_all(&source.size().to_le_bytes())?;
        }
        for (_, source) in blobs {
            match source {
                Source::New(data) => w.write_all(data)?,
                Source::Kept { offset, size } => {
                    let mut old = old.ok_or_else(|| bad("kept blob without a file"))?;
                    old.seek(SeekFrom::Start(*offset))?;
                    let copied = std::io::copy(&mut old.take(*size), &mut w)?;
                    if copied != *size {
                        return Err(bad("container file shorter than its table"));
                    }
                }
            }
        }
        let file = w.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        #[cfg(test)]
        if tests::fail_before_rename() {
            return Err(std::io::Error::other("test: stopped before the rename"));
        }
        Ok(())
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&temporary);
        return Err(e);
    }
    std::fs::rename(&temporary, path)?;
    sync_dir(dir)
}

/// The containers under a provider's folder (`root`), by name, with their files.
fn containers(root: &Path) -> Vec<(PathBuf, Contents)> {
    fn walk(dir: &Path, before: &str, out: &mut Vec<(PathBuf, Contents)>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let file = entry.file_name();
            let Some(file) = file.to_str() else { continue };
            let Some((piece, kind)) = file.rsplit_once('.') else {
                continue;
            };
            let path = entry.path();
            let text = format!("{before}{piece}");
            let is_dir = entry.file_type().is_ok_and(|t| t.is_dir());
            if kind == LEVEL && is_dir {
                walk(&path, &text, out);
            } else if kind == SAVED && !is_dir {
                let Some(name) = unescape(&text) else {
                    continue;
                };
                match read_contents(&path) {
                    Ok(Some(c)) if c.name.as_bytes() == name => out.push((path, c)),
                    Ok(Some(_)) => eprintln!(
                        "nativ64: XGameSave {}: names another container, skipped",
                        path.display()
                    ),
                    Ok(None) => {}
                    Err(e) => eprintln!("nativ64: XGameSave {}: {e}, skipped", path.display()),
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(root, "", &mut out);
    out.sort_by(|a, b| a.1.name.cmp(&b.1.name));
    out
}

/// Removes the temporary files a crash left under `dir`.
fn remove_leftovers(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if entry.file_type().is_ok_and(|t| t.is_dir()) {
            remove_leftovers(&path);
        } else if path.extension().is_some_and(|e| e == TEMPORARY) {
            eprintln!("nativ64: XGameSave removing unfinished {}", path.display());
            let _ = std::fs::remove_file(&path);
        }
    }
}

fn used_bytes(root: &Path) -> u64 {
    containers(root).iter().map(|(_, c)| c.size()).sum()
}

/// Bytes the host file system lets us write under `dir`; unlimited when it cannot say (a full
/// disk then shows as the write's own error).
fn disk_free(dir: &Path) -> u64 {
    let Ok(text) = CString::new(dir.as_os_str().as_encoded_bytes()) else {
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

// Handles.

/// A provider: the user's folder for one service configuration.
pub struct Provider {
    root: PathBuf,
}

/// A container handle: a name; the container exists once an update to it is submitted.
pub struct Container {
    root: PathBuf,
    name: String,
    path: PathBuf,
}

/// An update being filled in.
pub struct Update {
    root: PathBuf,
    name: String,
    path: PathBuf,
    display: Option<String>,
    /// Blob name to new data, or `None` to delete.
    changes: BTreeMap<Vec<u8>, Option<Vec<u8>>>,
    written: usize,
    submitted: bool,
}

fn give<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}

/// A handle we gave out and the title has not closed.
fn get<'a, T>(handle: *const T) -> Option<&'a T> {
    // SAFETY: handles are our boxes, alive until closed.
    unsafe { handle.as_ref() }
}

fn close<T>(handle: *mut T) {
    if !handle.is_null() {
        // SAFETY: as in `get`; closing ends the handle.
        drop(unsafe { Box::from_raw(handle) });
    }
}

/// Where providers keep their folders (tests: a temporary directory of the test's).
fn saves_root() -> Result<PathBuf, HRESULT> {
    #[cfg(test)]
    if let Some(root) = tests::root() {
        return Ok(root);
    }
    let root = crate::paths::game_save_dir();
    if crate::paths::is_under_any(&root, &crate::paths::package_dirs()) {
        eprintln!(
            "nativ64: XGameSave refuses {}: inside the title's package",
            root.display()
        );
        return Err(E_GS_NO_ACCESS);
    }
    Ok(root)
}

static OPENED: Mutex<Option<HashSet<PathBuf>>> = Mutex::new(None);

fn provider_path(base: &Path, config: Option<&[u8]>) -> PathBuf {
    // `~` is never in escaped text: no configuration id can name this folder.
    let folder = match config.filter(|c| !c.is_empty()) {
        Some(c) => escape(c),
        None => "~none".to_string(),
    };
    base.join(format!("{:016X}", crate::xuser::XUID)).join(folder)
}

fn open_provider(config: Option<Vec<u8>>) -> Result<Provider, HRESULT> {
    let root = provider_path(&saves_root()?, config.as_deref());
    let _files = files();
    if let Err(e) = std::fs::create_dir_all(&root) {
        return Err(io_error("provider", &root, &e));
    }
    let first = OPENED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(root.clone());
    if first {
        eprintln!("nativ64: XGameSave provider at {}", root.display());
    }
    remove_leftovers(&root);
    Ok(Provider { root })
}

/// [`QUOTA`] (tests: a smaller one of the test's).
fn quota() -> u64 {
    #[cfg(test)]
    if let Some(q) = tests::quota() {
        return q;
    }
    QUOTA
}

fn remaining(p: &Provider) -> i64 {
    let _files = files();
    let left = quota().saturating_sub(used_bytes(&p.root));
    left.min(disk_free(&p.root)) as i64
}

fn delete_container(p: &Provider, name: &[u8]) -> HRESULT {
    if !valid_container_name(name) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    let name = String::from_utf8_lossy(name).into_owned();
    let path = container_path(&p.root, &name);
    let _files = files();
    match std::fs::remove_file(&path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return S_OK,
        Err(e) => return io_error("delete", &path, &e),
    }
    let mut dir = path.parent().map(Path::to_path_buf);
    if let Some(d) = &dir {
        let _ = sync_dir(d);
    }
    // Folder levels of a long name go when empty.
    while let Some(d) = dir.filter(|d| *d != p.root && d.starts_with(&p.root)) {
        if std::fs::remove_dir(&d).is_err() {
            break;
        }
        dir = d.parent().map(Path::to_path_buf);
    }
    eprintln!("nativ64: XGameSave deleted container {name}");
    S_OK
}

/// What a container-info callback is given.
#[repr(C)]
pub struct ContainerInfo {
    pub name: *const c_char,
    pub display_name: *const c_char,
    pub blob_count: u32,
    pub total_size: u64,
    pub last_modified: i64,
    pub needs_sync: bool,
}

/// What a blob-info callback is given.
#[repr(C)]
pub struct BlobInfo {
    pub name: *const c_char,
    pub size: u32,
}

/// A blob as a read lays it out in the title's buffer.
#[repr(C)]
pub struct Blob {
    pub info: BlobInfo,
    pub data: *mut u8,
}

const _: () = assert!(size_of::<ContainerInfo>() == 48 && size_of::<Blob>() == 24);

/// The callbacks return a C++ `bool` (in the low byte).
type ContainerCallback = extern "win64" fn(*const ContainerInfo, *mut c_void) -> u8;
type BlobCallback = extern "win64" fn(*const BlobInfo, *mut c_void) -> u8;

/// Calls `callback` for each container whose name passes `keep`, until it answers false. The
/// callback runs without our lock held (it may call us).
fn report_containers(
    p: &Provider,
    keep: impl Fn(&str) -> bool,
    context: *mut c_void,
    callback: ContainerCallback,
) {
    let found: Vec<_> = {
        let _files = files();
        containers(&p.root)
            .into_iter()
            .filter(|(_, c)| keep(&c.name))
            .map(|(_, c)| {
                let (name, display) = (c_text(c.name.as_bytes()), c_text(c.display.as_bytes()));
                (name, display, c.blobs.len() as u32, c.size(), c.modified)
            })
            .collect()
    };
    for (name, display, blob_count, total_size, last_modified) in &found {
        let info = ContainerInfo {
            name: name.as_ptr(),
            display_name: display.as_ptr(),
            blob_count: *blob_count,
            total_size: *total_size,
            last_modified: *last_modified,
            needs_sync: false,
        };
        if callback(&info, context) == 0 {
            break;
        }
    }
}

fn report_blobs(c: &Container, prefix: &[u8], context: *mut c_void, callback: BlobCallback) {
    let blobs: Vec<(CString, u32)> = {
        let _files = files();
        match read_contents(&c.path) {
            Ok(Some(contents)) if contents.name == c.name => contents
                .blobs
                .iter()
                .filter(|b| b.name.starts_with(prefix))
                .map(|b| (c_text(&b.name), b.size as u32))
                .collect(),
            _ => Vec::new(),
        }
    };
    for (name, size) in &blobs {
        let info = BlobInfo {
            name: name.as_ptr(),
            size: *size,
        };
        if callback(&info, context) == 0 {
            break;
        }
    }
}

/// The named blobs (all of them for `None`) of a container, with their kept names.
fn read_blobs(
    c: &Container,
    names: Option<Vec<Vec<u8>>>,
) -> Result<Vec<(*const c_char, Vec<u8>)>, HRESULT> {
    let _files = files();
    let contents = match read_contents(&c.path) {
        Ok(Some(contents)) if contents.name == c.name => Some(contents),
        Ok(_) => None,
        Err(e) => return Err(io_error("read", &c.path, &e)),
    };
    let Some(contents) = contents else {
        return match names {
            Some(n) if !n.is_empty() => Err(E_GS_BLOB_NOT_FOUND),
            _ => Ok(Vec::new()),
        };
    };
    let wanted: Vec<Stored> = match names {
        None => contents.blobs.clone(),
        Some(names) => names
            .iter()
            .map(|n| {
                let found = contents.blobs.iter().find(|b| b.name == *n);
                found.cloned().ok_or(E_GS_BLOB_NOT_FOUND)
            })
            .collect::<Result<_, _>>()?,
    };
    let file = File::open(&c.path).map_err(|e| io_error("read", &c.path, &e))?;
    wanted
        .iter()
        .map(|b| {
            let mut data = vec![0; b.size as usize];
            file.read_exact_at(&mut data, b.offset)
                .map_err(|e| io_error("read", &c.path, &e))?;
            Ok((kept_name(&b.name), data))
        })
        .collect()
}

/// Bytes a read of `blobs` needs: the blob array, then the data.
fn laid_out_size(blobs: &[(*const c_char, Vec<u8>)]) -> usize {
    blobs.len() * size_of::<Blob>() + blobs.iter().map(|(_, d)| d.len()).sum::<usize>()
}

/// Writes the blob array then each blob's data at `out`; the count.
///
/// # Safety
/// `out` holds [`laid_out_size`] bytes.
unsafe fn lay_out(blobs: &[(*const c_char, Vec<u8>)], out: *mut u8) -> u32 {
    let mut data = out.add(blobs.len() * size_of::<Blob>());
    for (i, (name, bytes)) in blobs.iter().enumerate() {
        data.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        out.cast::<Blob>().add(i).write_unaligned(Blob {
            info: BlobInfo {
                name: *name,
                size: bytes.len() as u32,
            },
            data,
        });
        data = data.add(bytes.len());
    }
    blobs.len() as u32
}

/// The names a title passes: `count` strings, or every blob for a NULL array.
fn names_of(names: *const *const c_char, count: u32) -> Result<Option<Vec<Vec<u8>>>, HRESULT> {
    if names.is_null() {
        return Ok(None);
    }
    // SAFETY: the title passes `count` string pointers.
    let names = unsafe { std::slice::from_raw_parts(names, count as usize) };
    names
        .iter()
        .map(|&n| bytes_of(n).ok_or(E_INVALIDARG))
        .collect::<Result<_, _>>()
        .map(Some)
}

impl Update {
    fn write(&mut self, name: Vec<u8>, data: Option<Vec<u8>>) -> HRESULT {
        if self.submitted || name.is_empty() {
            return E_INVALIDARG;
        }
        let size = data.as_ref().map_or(0, Vec::len);
        let before = match self.changes.get(&name) {
            Some(old) => {
                // Documented as one change per blob per update; the last one wins here.
                eprintln!(
                    "nativ64: XGameSave blob {} of {} changed twice in one update",
                    String::from_utf8_lossy(&name),
                    self.name
                );
                old.as_ref().map_or(0, Vec::len)
            }
            None => 0,
        };
        let written = self.written - before + size;
        if written > MAX_UPDATE {
            return E_GS_UPDATE_TOO_BIG;
        }
        self.written = written;
        self.changes.insert(name, data);
        S_OK
    }

    /// Applies the update as one new version of its container.
    fn submit(&mut self) -> HRESULT {
        if self.submitted {
            return E_INVALIDARG;
        }
        self.submitted = true;
        let _files = files();
        let current = match read_contents(&self.path) {
            Ok(Some(c)) if c.name == self.name => Some(c),
            Ok(Some(_)) => return E_GS_NO_ACCESS,
            Ok(None) => None,
            Err(e) if e.kind() == std::io::ErrorKind::InvalidData => {
                // Never written by us this way (each write is whole); kept aside, not lost.
                let aside = self.path.with_extension("broken");
                eprintln!(
                    "nativ64: XGameSave {}: {e}; moved to {}",
                    self.path.display(),
                    aside.display()
                );
                if let Err(e) = std::fs::rename(&self.path, &aside) {
                    return io_error("submit", &self.path, &e);
                }
                None
            }
            Err(e) => return io_error("submit", &self.path, &e),
        };
        let mut blobs: BTreeMap<&[u8], Source<'_>> = BTreeMap::new();
        for b in current.iter().flat_map(|c| &c.blobs) {
            let kept = Source::Kept {
                offset: b.offset,
                size: b.size,
            };
            blobs.insert(b.name.as_slice(), kept);
        }
        for (name, change) in &self.changes {
            match change {
                Some(data) => blobs.insert(name.as_slice(), Source::New(data)),
                None => blobs.remove(name.as_slice()),
            };
        }
        if self.written > MAX_UPDATE {
            return E_GS_UPDATE_TOO_BIG;
        }
        let old_size = current.as_ref().map_or(0, Contents::size);
        let new_size: u64 = blobs.values().map(Source::size).sum();
        let others = used_bytes(&self.root).saturating_sub(old_size);
        if new_size > old_size && others + new_size > quota() {
            return E_GS_QUOTA_EXCEEDED;
        }
        let dir = self.path.parent().unwrap_or(&self.root);
        let free_at = if dir.exists() { dir } else { &self.root };
        if disk_free(free_at) < new_size.saturating_add(4096) {
            return E_GS_OUT_OF_LOCAL_STORAGE;
        }
        let display = self
            .display
            .as_deref()
            .or(current.as_ref().map(|c| c.display.as_str()))
            .unwrap_or("");
        let old = match current {
            Some(_) => match File::open(&self.path) {
                Ok(f) => Some(f),
                Err(e) => return io_error("submit", &self.path, &e),
            },
            None => None,
        };
        let list: Vec<(&[u8], Source<'_>)> = blobs.into_iter().collect();
        if let Err(e) = commit(
            &self.root,
            &self.path,
            &self.name,
            display,
            &list,
            old.as_ref(),
        ) {
            return io_error("submit", &self.path, &e);
        }
        eprintln!(
            "nativ64: XGameSave saved {} ({} blobs, {new_size} bytes, {} new)",
            self.name,
            list.len(),
            self.written
        );
        S_OK
    }
}

// The provider object's methods.

type This = *mut c_void;

/// Identities of our async calls, one per result.
static INIT: u8 = 0;
static QUOTA_CALL: u8 = 0;
static DELETE: u8 = 0;
static READ: u8 = 0;
static SUBMIT: u8 = 0;

fn initialize(config: *const c_char) -> Result<*mut Provider, HRESULT> {
    open_provider(bytes_of(config)).map(give)
}

/// `XGameSaveInitializeProvider(user, configuration id, sync on demand, out)`. The one user's
/// saves; sync on demand changes nothing offline.
extern "win64" fn initialize_provider(
    _: This,
    _user: *const c_void,
    config: *const c_char,
    _sync_on_demand: u8,
    out: *mut *mut Provider,
) -> HRESULT {
    first_use(3, "InitializeProvider");
    if out.is_null() {
        return logged("InitializeProvider", E_INVALIDARG);
    }
    let hr = match initialize(config) {
        Ok(p) => put(out, p),
        Err(hr) => {
            put(out, std::ptr::null_mut());
            hr
        }
    };
    logged("InitializeProvider", hr)
}
extern "win64" fn initialize_provider_async(
    _: This,
    _user: *const c_void,
    config: *const c_char,
    _sync_on_demand: u8,
    block: *mut AsyncBlock,
) -> HRESULT {
    first_use(4, "InitializeProviderAsync");
    let (hr, result) = match initialize(config) {
        Ok(p) => (S_OK, (p as usize).to_le_bytes().to_vec()),
        Err(hr) => (logged("InitializeProviderAsync", hr), Vec::new()),
    };
    xasync::finished(block, (&raw const INIT).cast(), hr, result)
}
extern "win64" fn initialize_provider_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut *mut Provider,
) -> HRESULT {
    first_use(5, "InitializeProviderResult");
    if out.is_null() {
        return E_INVALIDARG;
    }
    let none = std::ptr::null_mut();
    let hr = xasync::XAsyncGetResult(
        block,
        (&raw const INIT).cast(),
        size_of::<*mut Provider>(),
        out.cast(),
        none,
    );
    if hr < 0 {
        put(out, std::ptr::null_mut());
    }
    hr
}
extern "win64" fn close_provider(_: This, provider: *mut Provider) {
    first_use(6, "CloseProvider");
    close(provider);
}

extern "win64" fn remaining_quota(_: This, provider: *const Provider, out: *mut i64) -> HRESULT {
    first_use(7, "GetRemainingQuota");
    match get(provider) {
        Some(p) => put(out, remaining(p)),
        None => logged("GetRemainingQuota", E_INVALIDARG),
    }
}
extern "win64" fn remaining_quota_async(
    _: This,
    provider: *const Provider,
    block: *mut AsyncBlock,
) -> HRESULT {
    first_use(8, "GetRemainingQuotaAsync");
    let (hr, result) = match get(provider) {
        Some(p) => (S_OK, remaining(p).to_le_bytes().to_vec()),
        None => (logged("GetRemainingQuotaAsync", E_INVALIDARG), Vec::new()),
    };
    xasync::finished(block, (&raw const QUOTA_CALL).cast(), hr, result)
}
extern "win64" fn remaining_quota_result(
    _: This,
    block: *mut AsyncBlock,
    out: *mut i64,
) -> HRESULT {
    first_use(9, "GetRemainingQuotaResult");
    if out.is_null() {
        return E_INVALIDARG;
    }
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const QUOTA_CALL).cast(), 8, out.cast(), none)
}

fn delete(provider: *const Provider, name: *const c_char) -> HRESULT {
    let hr = match (get(provider), bytes_of(name)) {
        (Some(p), Some(name)) => delete_container(p, &name),
        _ => E_INVALIDARG,
    };
    logged("DeleteContainer", hr)
}
extern "win64" fn delete_container_sync(
    _: This,
    provider: *const Provider,
    name: *const c_char,
) -> HRESULT {
    first_use(10, "DeleteContainer");
    delete(provider, name)
}
extern "win64" fn delete_container_async(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    block: *mut AsyncBlock,
) -> HRESULT {
    first_use(11, "DeleteContainerAsync");
    let hr = delete(provider, name);
    xasync::finished(block, (&raw const DELETE).cast(), hr, Vec::new())
}
extern "win64" fn delete_container_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    first_use(12, "DeleteContainerResult");
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const DELETE).cast(), 0, none, none.cast())
}

/// The named container's information, if it exists (a missing one is no error: the callback
/// is not called).
extern "win64" fn container_info(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    first_use(13, "GetContainerInfo");
    let (Some(p), Some(name), Some(callback)) = (get(provider), bytes_of(name), callback) else {
        return logged("GetContainerInfo", E_INVALIDARG);
    };
    if !valid_container_name(&name) {
        return logged("GetContainerInfo", E_GS_INVALID_CONTAINER_NAME);
    }
    report_containers(p, |n| n.as_bytes() == name, context, callback);
    S_OK
}
extern "win64" fn enumerate_containers(
    _: This,
    provider: *const Provider,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    first_use(14, "EnumerateContainerInfo");
    let (Some(p), Some(callback)) = (get(provider), callback) else {
        return logged("EnumerateContainerInfo", E_INVALIDARG);
    };
    report_containers(p, |_| true, context, callback);
    S_OK
}
extern "win64" fn enumerate_containers_by_name(
    _: This,
    provider: *const Provider,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<ContainerCallback>,
) -> HRESULT {
    first_use(15, "EnumerateContainerInfoByName");
    let (Some(p), Some(callback)) = (get(provider), callback) else {
        return logged("EnumerateContainerInfoByName", E_INVALIDARG);
    };
    let prefix = bytes_of(prefix).unwrap_or_default();
    report_containers(p, |n| n.as_bytes().starts_with(&prefix), context, callback);
    S_OK
}

/// A handle to a new or existing container; a new one exists once an update is submitted.
extern "win64" fn create_container(
    _: This,
    provider: *const Provider,
    name: *const c_char,
    out: *mut *mut Container,
) -> HRESULT {
    first_use(16, "CreateContainer");
    if !out.is_null() {
        put(out, std::ptr::null_mut());
    }
    let (Some(p), Some(name)) = (get(provider), bytes_of(name)) else {
        return logged("CreateContainer", E_INVALIDARG);
    };
    if !valid_container_name(&name) {
        return logged("CreateContainer", E_GS_INVALID_CONTAINER_NAME);
    }
    let name = String::from_utf8(name).expect("valid names are ASCII");
    let container = Container {
        root: p.root.clone(),
        path: container_path(&p.root, &name),
        name,
    };
    if out.is_null() {
        return logged("CreateContainer", E_INVALIDARG);
    }
    put(out, give(container))
}
extern "win64" fn close_container(_: This, container: *mut Container) {
    first_use(17, "CloseContainer");
    close(container);
}

extern "win64" fn enumerate_blobs(
    _: This,
    container: *const Container,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    first_use(18, "EnumerateBlobInfo");
    let (Some(c), Some(callback)) = (get(container), callback) else {
        return logged("EnumerateBlobInfo", E_INVALIDARG);
    };
    report_blobs(c, b"", context, callback);
    S_OK
}
extern "win64" fn enumerate_blobs_by_name(
    _: This,
    container: *const Container,
    prefix: *const c_char,
    context: *mut c_void,
    callback: Option<BlobCallback>,
) -> HRESULT {
    first_use(19, "EnumerateBlobInfoByName");
    let (Some(c), Some(callback)) = (get(container), callback) else {
        return logged("EnumerateBlobInfoByName", E_INVALIDARG);
    };
    report_blobs(c, &bytes_of(prefix).unwrap_or_default(), context, callback);
    S_OK
}

/// `XGameSaveReadBlobData(container, names, in/out count, size, blobs)`: a NULL name array reads
/// every blob; `count` comes back as the number read.
extern "win64" fn read_blob_data(
    _: This,
    container: *const Container,
    names: *const *const c_char,
    count: *mut u32,
    size: usize,
    out: *mut Blob,
) -> HRESULT {
    first_use(20, "ReadBlobData");
    let (Some(c), false) = (get(container), count.is_null()) else {
        return logged("ReadBlobData", E_INVALIDARG);
    };
    // SAFETY: checked non-null.
    let wanted = unsafe { count.read() };
    let blobs = match names_of(names, wanted).and_then(|n| read_blobs(c, n)) {
        Ok(b) => b,
        Err(hr) => return logged("ReadBlobData", hr),
    };
    let needed = laid_out_size(&blobs);
    if needed > 0 && (out.is_null() || size < needed) {
        return logged("ReadBlobData", E_GS_PROVIDED_BUFFER_TOO_SMALL);
    }
    // SAFETY: the title's buffer holds `size >= needed` bytes.
    let n = unsafe { lay_out(&blobs, out.cast()) };
    put(count, n)
}

/// A read whose result is laid out straight into the title's buffer when it takes it.
struct ReadCall {
    hr: HRESULT,
    blobs: Vec<(*const c_char, Vec<u8>)>,
}

thread_local! {
    /// Blobs laid out by the last result taken on this thread.
    static LAID_OUT: Cell<u32> = const { Cell::new(0) };
}

extern "win64" fn read_provider(op: u32, data: *const ProviderData) -> HRESULT {
    // SAFETY: valid provider data; the context is the boxed call until cleanup.
    let data = unsafe { &*data };
    let call = data.context.cast::<ReadCall>();
    match op {
        OP_BEGIN => {
            // Copied out first: completing may clean up.
            // SAFETY: as above.
            let (hr, size) = unsafe { ((*call).hr, laid_out_size(&(*call).blobs)) };
            xasync::XAsyncComplete(data.block, hr, size);
        }
        OP_GET_RESULT => {
            // SAFETY: the runtime checked that the buffer holds the result's size.
            let n = unsafe { lay_out(&(*call).blobs, data.buffer.cast()) };
            LAID_OUT.set(n);
        }
        // SAFETY: boxed in `read_blob_data_async`; nothing runs after cleanup.
        OP_CLEANUP => drop(unsafe { Box::from_raw(call) }),
        _ => {}
    }
    S_OK
}

extern "win64" fn read_blob_data_async(
    _: This,
    container: *const Container,
    names: *const *const c_char,
    count: u32,
    block: *mut AsyncBlock,
) -> HRESULT {
    first_use(21, "ReadBlobDataAsync");
    let read = match get(container) {
        Some(c) => names_of(names, count).and_then(|n| read_blobs(c, n)),
        None => Err(E_INVALIDARG),
    };
    let call = match read {
        Ok(blobs) => ReadCall { hr: S_OK, blobs },
        Err(hr) => ReadCall {
            hr: logged("ReadBlobDataAsync", hr),
            blobs: Vec::new(),
        },
    };
    let context = give(call);
    let started = xasync::begin_host(
        block,
        context.cast(),
        (&raw const READ).cast(),
        read_provider,
    );
    if started < 0 {
        // Refused before the call existed: no cleanup will come.
        close(context);
    }
    started
}

/// `XGameSaveReadBlobDataResult(block, size, blobs, out count)`; the size is the call's result
/// size. A buffer too small leaves the result for another try.
extern "win64" fn read_blob_data_result(
    _: This,
    block: *mut AsyncBlock,
    size: usize,
    out: *mut Blob,
    count: *mut u32,
) -> HRESULT {
    first_use(22, "ReadBlobDataResult");
    LAID_OUT.set(0);
    let mut used = 0;
    let id = (&raw const READ).cast();
    let hr = xasync::XAsyncGetResult(block, id, size, out.cast(), &mut used);
    if hr == E_NOT_SUFFICIENT_BUFFER {
        return logged("ReadBlobDataResult", E_GS_PROVIDED_BUFFER_TOO_SMALL);
    }
    if hr >= 0 && !count.is_null() {
        put(count, LAID_OUT.get());
    }
    hr
}

extern "win64" fn create_update(
    _: This,
    container: *const Container,
    display: *const c_char,
    out: *mut *mut Update,
) -> HRESULT {
    first_use(23, "CreateUpdate");
    let Some(c) = get(container) else {
        return logged("CreateUpdate", E_INVALIDARG);
    };
    let update = Update {
        root: c.root.clone(),
        name: c.name.clone(),
        path: c.path.clone(),
        display: bytes_of(display).map(|d| String::from_utf8_lossy(&d).into_owned()),
        changes: BTreeMap::new(),
        written: 0,
        submitted: false,
    };
    if out.is_null() {
        return logged("CreateUpdate", E_INVALIDARG);
    }
    put(out, give(update))
}
extern "win64" fn close_update(_: This, update: *mut Update) {
    first_use(24, "CloseUpdate");
    close(update);
}

/// An update handle the title is filling in (it does not share one between threads).
fn update_mut<'a>(update: *mut Update) -> Option<&'a mut Update> {
    // SAFETY: a handle we gave out and the title has not closed.
    unsafe { update.as_mut() }
}

extern "win64" fn submit_blob_write(
    _: This,
    update: *mut Update,
    name: *const c_char,
    data: *const u8,
    size: usize,
) -> HRESULT {
    first_use(25, "SubmitBlobWrite");
    let (Some(u), Some(name)) = (update_mut(update), bytes_of(name)) else {
        return logged("SubmitBlobWrite", E_INVALIDARG);
    };
    if data.is_null() && size > 0 {
        return logged("SubmitBlobWrite", E_INVALIDARG);
    }
    if size > MAX_UPDATE {
        return logged("SubmitBlobWrite", E_GS_UPDATE_TOO_BIG);
    }
    let bytes = if size == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `size` bytes; copied now, as it may free them after.
        unsafe { std::slice::from_raw_parts(data, size) }.to_vec()
    };
    logged("SubmitBlobWrite", u.write(name, Some(bytes)))
}
extern "win64" fn submit_blob_delete(_: This, update: *mut Update, name: *const c_char) -> HRESULT {
    first_use(26, "SubmitBlobDelete");
    let hr = match (update_mut(update), bytes_of(name)) {
        (Some(u), Some(name)) => u.write(name, None),
        _ => E_INVALIDARG,
    };
    logged("SubmitBlobDelete", hr)
}

// Both ABI entry points commit synchronously. Bracket the entire submit,
// including the files lock and syncs, not just the successful final rename.
fn timed_submit(
    detail: bool,
    work: impl FnOnce() -> HRESULT,
    mut event: impl FnMut(&'static str, u128),
) -> HRESULT {
    if !detail {
        return work();
    }
    let unix_us = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros()
    };
    event("begin", unix_us());
    let hr = work();
    event("end", unix_us());
    hr
}

fn submit(update: *mut Update) -> HRESULT {
    let hr = timed_submit(
        std::env::var_os("NATIV64_VKX_SLOW_FRAME_DETAIL").is_some_and(|v| v == "1"),
        || update_mut(update).map_or(E_INVALIDARG, Update::submit),
        |phase, us| eprintln!("nativ64: XGameSave submit {phase} unix_us={us} update={update:p}"),
    );
    logged("SubmitUpdate", hr)
}
extern "win64" fn submit_update(_: This, update: *mut Update) -> HRESULT {
    first_use(27, "SubmitUpdate");
    submit(update)
}
extern "win64" fn submit_update_async(
    _: This,
    update: *mut Update,
    block: *mut AsyncBlock,
) -> HRESULT {
    first_use(28, "SubmitUpdateAsync");
    let hr = submit(update);
    xasync::finished(block, (&raw const SUBMIT).cast(), hr, Vec::new())
}
extern "win64" fn submit_update_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    first_use(29, "SubmitUpdateResult");
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const SUBMIT).cast(), 0, none, none.cast())
}

const SLOTS: usize = 30;
static VTBL: Table<SLOTS> = table!(SLOTS;
    initialize_provider,          // 3
    initialize_provider_async,    // 4
    initialize_provider_result,   // 5
    close_provider,               // 6
    remaining_quota,              // 7
    remaining_quota_async,        // 8
    remaining_quota_result,       // 9
    delete_container_sync,        // 10
    delete_container_async,       // 11
    delete_container_result,      // 12
    container_info,               // 13
    enumerate_containers,         // 14
    enumerate_containers_by_name, // 15
    create_container,             // 16
    close_container,              // 17
    enumerate_blobs,              // 18
    enumerate_blobs_by_name,      // 19
    read_blob_data,               // 20
    read_blob_data_async,         // 21
    read_blob_data_result,        // 22
    create_update,                // 23
    close_update,                 // 24
    submit_blob_write,            // 25
    submit_blob_delete,           // 26
    submit_update,                // 27
    submit_update_async,          // 28
    submit_update_result,         // 29
);
static IIDS: [Guid; 2] = [IID, PROVIDER];

/// The provider's object for `QueryApiImpl`, asked for with this title's interface id or the
/// provider's own.
pub fn query(api: &Guid, iid: &Guid) -> Option<*mut c_void> {
    (*api == PROVIDER && (*iid == IID || *iid == PROVIDER)).then(|| new_object(&VTBL, &IIDS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::com::{release, ComObject};
    use crate::xgameruntime::{method, QueryApiImpl};
    use std::cell::RefCell;
    use std::sync::atomic::AtomicU64;

    thread_local! {
        static ROOT: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
        static FAIL_COMMIT: Cell<bool> = const { Cell::new(false) };
        static QUOTA_LIMIT: Cell<Option<u64>> = const { Cell::new(None) };
    }

    #[test]
    fn detail_brackets_even_a_failed_submit() {
        let events = RefCell::new(Vec::new());
        for detail in [false, true] {
            let hr = timed_submit(
                detail,
                || {
                    events.borrow_mut().push("work");
                    E_INVALIDARG
                },
                |phase, us| {
                    assert!(us > 0);
                    events.borrow_mut().push(phase);
                },
            );
            assert_eq!(hr, E_INVALIDARG);
        }
        assert_eq!(*events.borrow(), ["work", "begin", "work", "end"]);
    }

    pub(super) fn quota() -> Option<u64> {
        QUOTA_LIMIT.get()
    }

    pub(super) fn root() -> Option<PathBuf> {
        ROOT.with_borrow(|r| r.clone())
    }
    pub(super) fn fail_before_rename() -> bool {
        FAIL_COMMIT.get()
    }

    /// A fresh temporary save root for this thread, removed when dropped.
    struct TempRoot(PathBuf);
    impl TempRoot {
        fn new() -> TempRoot {
            static N: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "nativ64-xgamesave-{}-{}",
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).unwrap();
            ROOT.set(Some(dir.clone()));
            TempRoot(dir)
        }
    }
    impl Drop for TempRoot {
        fn drop(&mut self) {
            ROOT.set(None);
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn block() -> AsyncBlock {
        AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }
    }

    /// The object as the title gets it.
    fn object() -> *mut c_void {
        let mut obj = std::ptr::null_mut();
        // SAFETY: valid GUIDs and out pointer.
        assert_eq!(unsafe { QueryApiImpl(&PROVIDER, &IID, &mut obj) }, S_OK);
        assert!(!obj.is_null());
        obj
    }
    fn drop_object(o: *mut c_void) {
        // SAFETY: one reference from `object`.
        unsafe { release(o as *mut ComObject<Table<SLOTS>, ()>) };
    }

    type Prov = *mut Provider;
    type Cont = *mut Container;
    type Upd = *mut Update;
    type Np = *const c_void;

    /// The slots, typed as the title calls them.
    struct Api(*mut c_void);
    #[allow(clippy::type_complexity)]
    impl Api {
        fn m<F: Copy>(&self, slot: usize) -> F {
            // SAFETY: each caller names the slot's real signature.
            unsafe { method(self.0, slot) }
        }
        fn init(&self, config: &CStr) -> Prov {
            let f: extern "win64" fn(This, Np, *const c_char, u8, *mut Prov) -> HRESULT = self.m(3);
            let mut p = std::ptr::null_mut();
            assert_eq!(
                f(self.0, std::ptr::null(), config.as_ptr(), 0, &mut p),
                S_OK
            );
            assert!(!p.is_null());
            p
        }
        fn close_provider(&self, p: Prov) {
            let f: extern "win64" fn(This, Prov) = self.m(6);
            f(self.0, p)
        }
        fn quota(&self, p: Prov) -> i64 {
            let f: extern "win64" fn(This, Prov, *mut i64) -> HRESULT = self.m(7);
            let mut q = -1;
            assert_eq!(f(self.0, p, &mut q), S_OK);
            q
        }
        fn container(&self, p: Prov, name: &CStr) -> Result<Cont, HRESULT> {
            let f: extern "win64" fn(This, Prov, *const c_char, *mut Cont) -> HRESULT = self.m(16);
            let mut c = std::ptr::dangling_mut();
            match f(self.0, p, name.as_ptr(), &mut c) {
                S_OK => Ok(c),
                hr => {
                    assert!(c.is_null());
                    Err(hr)
                }
            }
        }
        fn close_container(&self, c: Cont) {
            let f: extern "win64" fn(This, Cont) = self.m(17);
            f(self.0, c)
        }
        fn update(&self, c: Cont, display: &CStr) -> Upd {
            let f: extern "win64" fn(This, Cont, *const c_char, *mut Upd) -> HRESULT = self.m(23);
            let mut u = std::ptr::null_mut();
            assert_eq!(f(self.0, c, display.as_ptr(), &mut u), S_OK);
            u
        }
        fn write(&self, u: Upd, name: &CStr, data: &[u8]) -> HRESULT {
            let f: extern "win64" fn(This, Upd, *const c_char, *const u8, usize) -> HRESULT =
                self.m(25);
            f(self.0, u, name.as_ptr(), data.as_ptr(), data.len())
        }
        fn delete_blob(&self, u: Upd, name: &CStr) -> HRESULT {
            let f: extern "win64" fn(This, Upd, *const c_char) -> HRESULT = self.m(26);
            f(self.0, u, name.as_ptr())
        }
        fn submit(&self, u: Upd) -> HRESULT {
            let f: extern "win64" fn(This, Upd) -> HRESULT = self.m(27);
            f(self.0, u)
        }
        fn close_update(&self, u: Upd) {
            let f: extern "win64" fn(This, Upd) = self.m(24);
            f(self.0, u)
        }
        /// One update writing (`Some`) or deleting (`None`) blobs, submitted (sync) and closed.
        fn save(&self, c: Cont, display: &CStr, changes: &[(&CStr, Option<&[u8]>)]) -> HRESULT {
            let u = self.update(c, display);
            for (name, data) in changes {
                let hr = match data {
                    Some(d) => self.write(u, name, d),
                    None => self.delete_blob(u, name),
                };
                assert_eq!(hr, S_OK);
            }
            let hr = self.submit(u);
            self.close_update(u);
            hr
        }
        /// Every container: (name, display, blob count, total size).
        fn containers(&self, p: Prov) -> Vec<(String, String, u32, u64)> {
            extern "win64" fn each(info: *const ContainerInfo, context: *mut c_void) -> u8 {
                // SAFETY: valid for the call; the context is the test's vector.
                unsafe {
                    let info = &*info;
                    let out = &mut *(context as *mut Vec<(String, String, u32, u64)>);
                    let s = |p| CStr::from_ptr(p).to_string_lossy().into_owned();
                    out.push((
                        s(info.name),
                        s(info.display_name),
                        info.blob_count,
                        info.total_size,
                    ));
                    assert!(info.last_modified > 0 && !info.needs_sync);
                }
                1
            }
            let f: extern "win64" fn(
                This,
                Prov,
                *mut c_void,
                Option<ContainerCallback>,
            ) -> HRESULT = self.m(14);
            let mut out = Vec::new();
            assert_eq!(f(self.0, p, (&raw mut out).cast(), Some(each)), S_OK);
            out
        }
        /// The blobs (name, size) of a container, all or by prefix.
        fn blobs(&self, c: Cont, prefix: Option<&CStr>) -> Vec<(String, u32)> {
            extern "win64" fn each(info: *const BlobInfo, context: *mut c_void) -> u8 {
                // SAFETY: as above.
                unsafe {
                    let out = &mut *(context as *mut Vec<(String, u32)>);
                    let name = CStr::from_ptr((*info).name).to_string_lossy().into_owned();
                    out.push((name, (*info).size));
                }
                1
            }
            let mut out = Vec::new();
            let ctx = (&raw mut out).cast();
            let hr = match prefix {
                None => {
                    let f: extern "win64" fn(
                        This,
                        Cont,
                        *mut c_void,
                        Option<BlobCallback>,
                    ) -> HRESULT = self.m(18);
                    f(self.0, c, ctx, Some(each))
                }
                Some(prefix) => {
                    let f: extern "win64" fn(
                        This,
                        Cont,
                        *const c_char,
                        *mut c_void,
                        Option<BlobCallback>,
                    ) -> HRESULT = self.m(19);
                    f(self.0, c, prefix.as_ptr(), ctx, Some(each))
                }
            };
            assert_eq!(hr, S_OK);
            out
        }
        /// A sync read of the named blobs (all for `None`) with a buffer of exactly the size
        /// the blob array and data need.
        fn read(
            &self,
            c: Cont,
            names: Option<&[&CStr]>,
        ) -> Result<Vec<(String, Vec<u8>)>, HRESULT> {
            let f: extern "win64" fn(
                This,
                Cont,
                *const *const c_char,
                *mut u32,
                usize,
                *mut Blob,
            ) -> HRESULT = self.m(20);
            let ptrs: Vec<*const c_char> =
                names.unwrap_or(&[]).iter().map(|n| n.as_ptr()).collect();
            let list = if names.is_some() {
                ptrs.as_ptr()
            } else {
                std::ptr::null()
            };
            let sizes = self.blobs(c, None);
            let size: usize = match names {
                None => sizes.iter().map(|(_, s)| 24 + *s as usize).sum(),
                Some(names) => names
                    .iter()
                    .map(|n| {
                        let s = sizes.iter().find(|(b, _)| b.as_bytes() == n.to_bytes());
                        24 + s.map_or(0, |(_, s)| *s as usize)
                    })
                    .sum(),
            };
            let mut buf = vec![0u64; size.div_ceil(8) + 1];
            let mut count = ptrs.len() as u32;
            let hr = f(self.0, c, list, &mut count, size, buf.as_mut_ptr().cast());
            if hr != S_OK {
                return Err(hr);
            }
            // SAFETY: laid out by the read.
            Ok(unsafe { blobs_in(buf.as_ptr().cast(), count) })
        }
    }

    /// The blobs a read laid out at `out`.
    unsafe fn blobs_in(out: *const Blob, count: u32) -> Vec<(String, Vec<u8>)> {
        (0..count as usize)
            .map(|i| {
                let b = out.add(i).read_unaligned();
                let name = CStr::from_ptr(b.info.name).to_string_lossy().into_owned();
                let data = std::slice::from_raw_parts(b.data, b.info.size as usize).to_vec();
                (name, data)
            })
            .collect()
    }

    fn owned(v: &[(&str, &[u8])]) -> Vec<(String, Vec<u8>)> {
        v.iter().map(|(n, d)| (n.to_string(), d.to_vec())).collect()
    }

    #[test]
    fn the_provider_answers_both_interface_ids() {
        assert!(query(&PROVIDER, &IID).is_some_and(|o| {
            drop_object(o);
            true
        }));
        assert!(query(&PROVIDER, &PROVIDER).is_some_and(|o| {
            drop_object(o);
            true
        }));
        assert!(query(&PROVIDER, &crate::xasync::PROVIDER).is_none());
        assert!(query(&IID, &IID).is_none());
    }

    #[test]
    fn a_save_goes_through_every_step() {
        static CALLED: AtomicU32 = AtomicU32::new(0);
        extern "win64" fn done(_: *mut AsyncBlock) {
            CALLED.fetch_add(1, Ordering::SeqCst);
        }
        let _root = TempRoot::new();
        let o = object();
        let api = Api(o);

        // Initialize, async, on a manual queue: the callback waits for the title's dispatch.
        let mut queue = std::ptr::null();
        assert_eq!(xasync::XTaskQueueCreate(0, 0, &mut queue), S_OK);
        let mut b = block();
        b.queue = queue;
        b.callback = Some(done);
        let init: extern "win64" fn(This, Np, *const c_char, u8, *mut AsyncBlock) -> HRESULT =
            api.m(4);
        let scid = c"00000000-0000-0000-0000-00006e0a1d4b";
        assert_eq!(init(o, std::ptr::null(), scid.as_ptr(), 0, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, false), S_OK);
        assert_eq!(CALLED.load(Ordering::SeqCst), 0);
        assert!(xasync::XTaskQueueDispatch(queue, 1, 0));
        assert_eq!(CALLED.load(Ordering::SeqCst), 1);
        let result: extern "win64" fn(This, *mut AsyncBlock, *mut Prov) -> HRESULT = api.m(5);
        let mut p = std::ptr::null_mut();
        assert_eq!(result(o, &mut b, &mut p), S_OK);
        assert!(!p.is_null());
        xasync::XTaskQueueCloseHandle(queue);
        assert_eq!(api.quota(p), QUOTA as i64);

        // A container with two blobs.
        let c = api.container(p, c"Slot1").unwrap();
        assert!(api.containers(p).is_empty(), "not there before a submit");
        assert!(api.blobs(c, None).is_empty());
        assert_eq!(
            api.save(
                c,
                c"Autosave",
                &[(c"world", Some(b"WORLD")), (c"player", Some(b"PLAYER-1"))]
            ),
            S_OK
        );
        assert_eq!(
            api.containers(p),
            vec![("Slot1".into(), "Autosave".into(), 2, 13)]
        );
        let info: extern "win64" fn(
            This,
            Prov,
            *const c_char,
            *mut c_void,
            Option<ContainerCallback>,
        ) -> HRESULT = api.m(13);
        extern "win64" fn count(_: *const ContainerInfo, context: *mut c_void) -> u8 {
            // SAFETY: the test's counter.
            unsafe { *(context as *mut u32) += 1 };
            1
        }
        let mut n = 0u32;
        let ctx = (&raw mut n).cast();
        assert_eq!(info(o, p, c"Slot1".as_ptr(), ctx, Some(count)), S_OK);
        assert_eq!(info(o, p, c"Slot2".as_ptr(), ctx, Some(count)), S_OK);
        assert_eq!(n, 1, "a missing container is not reported");
        assert_eq!(
            api.blobs(c, None),
            vec![("player".into(), 8), ("world".into(), 5)]
        );
        assert_eq!(api.blobs(c, Some(c"wo")), vec![("world".into(), 5)]);

        // Read back, sync: all, some, a missing one, too small a buffer.
        let both = owned(&[("player", b"PLAYER-1"), ("world", b"WORLD")]);
        assert_eq!(api.read(c, None).unwrap(), both);
        assert_eq!(
            api.read(c, Some(&[c"world"])).unwrap(),
            owned(&[("world", b"WORLD")])
        );
        assert_eq!(
            api.read(c, Some(&[c"world", c"nope"])),
            Err(E_GS_BLOB_NOT_FOUND)
        );
        let sync_read: extern "win64" fn(
            This,
            Cont,
            *const *const c_char,
            *mut u32,
            usize,
            *mut Blob,
        ) -> HRESULT = api.m(20);
        let mut small = [0u64; 4];
        let mut k = 0;
        assert_eq!(
            sync_read(
                o,
                c,
                std::ptr::null(),
                &mut k,
                32,
                small.as_mut_ptr().cast()
            ),
            E_GS_PROVIDED_BUFFER_TOO_SMALL
        );

        // Read back, async: the size comes from the block; a small buffer can be retried.
        let read_async: extern "win64" fn(
            This,
            Cont,
            *const *const c_char,
            u32,
            *mut AsyncBlock,
        ) -> HRESULT = api.m(21);
        let read_result: extern "win64" fn(
            This,
            *mut AsyncBlock,
            usize,
            *mut Blob,
            *mut u32,
        ) -> HRESULT = api.m(22);
        let mut b = block();
        assert_eq!(read_async(o, c, std::ptr::null(), 0, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut size = 0;
        assert_eq!(xasync::XAsyncGetResultSize(&mut b, &mut size), S_OK);
        assert_eq!(size, 2 * 24 + 13);
        let mut buf = vec![0u64; size.div_ceil(8)];
        let mut got = 0;
        let out: *mut Blob = buf.as_mut_ptr().cast();
        assert_eq!(
            read_result(o, &mut b, size - 1, out, &mut got),
            E_GS_PROVIDED_BUFFER_TOO_SMALL
        );
        assert_eq!(read_result(o, &mut b, size, out, &mut got), S_OK);
        assert_eq!(got, 2);
        // SAFETY: laid out by the result.
        assert_eq!(unsafe { blobs_in(out, got) }, both);
        let names = [c"player".as_ptr()];
        let mut b = block();
        assert_eq!(read_async(o, c, names.as_ptr(), 1, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(read_result(o, &mut b, size, out, &mut got), S_OK);
        // SAFETY: as above.
        assert_eq!(
            unsafe { blobs_in(out, got) },
            owned(&[("player", b"PLAYER-1")])
        );
        let missing = [c"nope".as_ptr()];
        let mut b = block();
        assert_eq!(read_async(o, c, missing.as_ptr(), 1, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), E_GS_BLOB_NOT_FOUND);
        assert_eq!(
            read_result(o, &mut b, size, out, &mut got),
            E_GS_BLOB_NOT_FOUND
        );

        // An update deleting one blob and rewriting the other, submitted async.
        let u = api.update(c, c"Chapter 2");
        assert_eq!(api.delete_blob(u, c"player"), S_OK);
        assert_eq!(api.write(u, c"world", b"WORLD-2"), S_OK);
        let submit: extern "win64" fn(This, Upd, *mut AsyncBlock) -> HRESULT = api.m(28);
        let submitted: extern "win64" fn(This, *mut AsyncBlock) -> HRESULT = api.m(29);
        let mut b = block();
        assert_eq!(submit(o, u, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(submitted(o, &mut b), S_OK);
        assert_eq!(api.submit(u), E_INVALIDARG, "a submitted update is used up");
        api.close_update(u);
        assert_eq!(api.read(c, None).unwrap(), owned(&[("world", b"WORLD-2")]));
        assert_eq!(
            api.containers(p),
            vec![("Slot1".into(), "Chapter 2".into(), 1, 7)]
        );

        // Quota, sync and async.
        assert_eq!(api.quota(p), QUOTA as i64 - 7);
        let quota_async: extern "win64" fn(This, Prov, *mut AsyncBlock) -> HRESULT = api.m(8);
        let quota_result: extern "win64" fn(This, *mut AsyncBlock, *mut i64) -> HRESULT = api.m(9);
        let mut b = block();
        assert_eq!(quota_async(o, p, &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        let mut q = 0;
        assert_eq!(quota_result(o, &mut b, &mut q), S_OK);
        assert_eq!(q, QUOTA as i64 - 7);

        // Delete, async, then sync (a missing container is no error).
        let delete_async: extern "win64" fn(This, Prov, *const c_char, *mut AsyncBlock) -> HRESULT =
            api.m(11);
        let deleted: extern "win64" fn(This, *mut AsyncBlock) -> HRESULT = api.m(12);
        let mut b = block();
        assert_eq!(delete_async(o, p, c"Slot1".as_ptr(), &mut b), S_OK);
        assert_eq!(xasync::XAsyncGetStatus(&mut b, true), S_OK);
        assert_eq!(deleted(o, &mut b), S_OK);
        assert!(api.containers(p).is_empty());
        assert!(api.blobs(c, None).is_empty());
        assert_eq!(api.read(c, Some(&[c"world"])), Err(E_GS_BLOB_NOT_FOUND));
        let delete: extern "win64" fn(This, Prov, *const c_char) -> HRESULT = api.m(10);
        assert_eq!(delete(o, p, c"Slot1".as_ptr()), S_OK);
        assert_eq!(api.quota(p), QUOTA as i64);

        api.close_container(c);
        api.close_provider(p);
        drop_object(o);
    }

    #[test]
    fn a_failed_or_abandoned_update_leaves_the_previous_version() {
        let root = TempRoot::new();
        let api = Api(object());
        let p = api.init(c"cfg");
        let c = api.container(p, c"Slot").unwrap();
        assert_eq!(
            api.save(c, c"one", &[(c"a", Some(b"old a")), (c"b", Some(b"old b"))]),
            S_OK
        );
        let before = owned(&[("a", b"old a"), ("b", b"old b")]);

        // Closed without a submit.
        let u = api.update(c, c"two");
        assert_eq!(api.write(u, c"a", b"new a"), S_OK);
        assert_eq!(api.delete_blob(u, c"b"), S_OK);
        api.close_update(u);
        assert_eq!(api.read(c, None).unwrap(), before);

        // Too big: refused at the write that crosses the limit, and the rest still applies
        // nothing until submitted.
        let u = api.update(c, c"two");
        let big = vec![7u8; MAX_UPDATE / 2 + 1];
        assert_eq!(api.write(u, c"x", &big), S_OK);
        assert_eq!(api.write(u, c"y", &big), E_GS_UPDATE_TOO_BIG);
        api.close_update(u);
        assert_eq!(api.read(c, None).unwrap(), before);

        // The disk work fails after the new version is written, before it replaces the old.
        let u = api.update(c, c"two");
        assert_eq!(api.write(u, c"a", b"new a"), S_OK);
        assert_eq!(api.delete_blob(u, c"b"), S_OK);
        FAIL_COMMIT.set(true);
        assert_eq!(api.submit(u), E_GS_NO_ACCESS);
        FAIL_COMMIT.set(false);
        api.close_update(u);
        assert_eq!(api.read(c, None).unwrap(), before);
        assert_eq!(api.containers(p)[0].1, "one");

        // What a crash would leave (a half-written temporary file) is ignored, then removed by
        // the next provider.
        let dir = root
            .0
            .join(format!("{:016X}", crate::xuser::XUID))
            .join("cfg");
        let left = dir.join("^slot.tmp");
        std::fs::write(&left, b"half a save").unwrap();
        assert_eq!(api.read(c, None).unwrap(), before);
        assert_eq!(api.containers(p).len(), 1);
        let p2 = api.init(c"cfg");
        assert!(!left.exists());
        api.close_provider(p2);

        // A submit that succeeds afterwards replaces the whole version.
        assert_eq!(
            api.save(c, c"two", &[(c"a", Some(b"new a")), (c"b", None)]),
            S_OK
        );
        assert_eq!(api.read(c, None).unwrap(), owned(&[("a", b"new a")]));
        api.close_container(c);
        api.close_provider(p);
        drop_object(api.0);
    }

    #[test]
    fn names_differing_only_in_case_stay_distinct() {
        let _root = TempRoot::new();
        let api = Api(object());
        let p = api.init(c"cfg");
        let names = [c"Slot", c"slot", c"SLOT", c"dir/Slot.v-1", c"Dir/slot.v-1"];
        for (i, name) in names.iter().enumerate() {
            let c = api.container(p, name).unwrap();
            let data = [i as u8; 3];
            assert_eq!(
                api.save(c, c"", &[(c"Blob", Some(&data)), (c"blob", Some(b"lower"))]),
                S_OK
            );
            api.close_container(c);
        }
        let mut listed: Vec<String> = api.containers(p).into_iter().map(|c| c.0).collect();
        listed.sort();
        let mut expected: Vec<String> = names.iter().map(|n| n.to_str().unwrap().into()).collect();
        expected.sort();
        assert_eq!(listed, expected);
        for (i, name) in names.iter().enumerate() {
            let c = api.container(p, name).unwrap();
            assert_eq!(
                api.read(c, None).unwrap(),
                owned(&[("Blob", &[i as u8; 3]), ("blob", b"lower")])
            );
            api.close_container(c);
        }
        api.close_provider(p);
        drop_object(api.0);
    }

    #[test]
    fn a_long_name_is_kept_in_folder_levels() {
        let _root = TempRoot::new();
        let api = Api(object());
        let p = api.init(c"cfg");
        let long: String = "AbC/".repeat(63) + "Last";
        assert_eq!(long.len(), 256);
        let name = CString::new(long.clone()).unwrap();
        let c = api.container(p, &name).unwrap();
        assert_eq!(api.save(c, c"long", &[(c"x", Some(b"1"))]), S_OK);
        assert_eq!(api.containers(p), vec![(long.clone(), "long".into(), 1, 1)]);
        assert_eq!(api.read(c, None).unwrap(), owned(&[("x", b"1")]));
        let delete: extern "win64" fn(This, Prov, *const c_char) -> HRESULT = api.m(10);
        assert_eq!(delete(api.0, p, name.as_ptr()), S_OK);
        assert!(api.containers(p).is_empty());
        api.close_container(c);
        api.close_provider(p);
        drop_object(api.0);
    }

    #[test]
    fn invalid_container_names_are_refused() {
        let _root = TempRoot::new();
        let api = Api(object());
        let p = api.init(c"cfg");
        let too_long = CString::new("a".repeat(257)).unwrap();
        let bad: [&CStr; 9] = [
            c"",
            c"a..b",
            c"ends.",
            c"has space",
            c"dir/",
            c"dot.dir/file",
            c"semi;colon",
            c"tilde~",
            &too_long,
        ];
        let info: extern "win64" fn(
            This,
            Prov,
            *const c_char,
            *mut c_void,
            Option<ContainerCallback>,
        ) -> HRESULT = api.m(13);
        extern "win64" fn never(_: *const ContainerInfo, _: *mut c_void) -> u8 {
            panic!("no container to report")
        }
        let delete: extern "win64" fn(This, Prov, *const c_char) -> HRESULT = api.m(10);
        for name in bad {
            assert_eq!(
                api.container(p, name),
                Err(E_GS_INVALID_CONTAINER_NAME),
                "{name:?}"
            );
            let np = std::ptr::null_mut();
            assert_eq!(
                info(api.0, p, name.as_ptr(), np, Some(never)),
                E_GS_INVALID_CONTAINER_NAME
            );
            assert_eq!(delete(api.0, p, name.as_ptr()), E_GS_INVALID_CONTAINER_NAME);
        }
        let ok = CString::new("a".repeat(256)).unwrap();
        for name in [c"a", c"/a", c"a/b/c_d.e-f", c".hidden", &ok] {
            let c = api.container(p, name).unwrap();
            api.close_container(c);
        }
        let f: extern "win64" fn(This, Prov, *const c_char, *mut Cont) -> HRESULT = api.m(16);
        assert_eq!(
            f(
                api.0,
                std::ptr::null_mut(),
                c"a".as_ptr(),
                &mut std::ptr::null_mut()
            ),
            E_INVALIDARG
        );
        api.close_provider(p);
        drop_object(api.0);
    }

    #[test]
    fn a_second_provider_on_the_same_folder_sees_committed_data() {
        let _root = TempRoot::new();
        let api = Api(object());
        let first = api.init(c"cfg");
        let c1 = api.container(first, c"Shared").unwrap();
        assert_eq!(api.save(c1, c"first", &[(c"a", Some(b"from first"))]), S_OK);

        let other = Api(object());
        let second = other.init(c"cfg");
        assert_eq!(
            other.containers(second),
            vec![("Shared".into(), "first".into(), 1, 10)]
        );
        let c2 = other.container(second, c"Shared").unwrap();
        assert_eq!(
            other.read(c2, None).unwrap(),
            owned(&[("a", b"from first")])
        );
        assert_eq!(
            other.save(c2, c"second", &[(c"b", Some(b"from second"))]),
            S_OK
        );
        // The first provider, still open, reads the second's commit.
        assert_eq!(
            api.read(c1, None).unwrap(),
            owned(&[("a", b"from first"), ("b", b"from second")])
        );
        assert_eq!(api.quota(first), QUOTA as i64 - 21);
        // Another configuration id is another folder.
        let third = api.init(c"other-scid");
        assert!(api.containers(third).is_empty());

        for (a, p, c) in [(&api, first, c1), (&other, second, c2)] {
            a.close_container(c);
            a.close_provider(p);
        }
        api.close_provider(third);
        drop_object(api.0);
        drop_object(other.0);
    }

    #[test]
    fn the_quota_is_enforced() {
        let _root = TempRoot::new();
        let limit = 64 << 10;
        QUOTA_LIMIT.set(Some(limit));
        let api = Api(object());
        let p = api.init(c"cfg");
        assert_eq!(api.quota(p), limit as i64);
        // Four containers of 16 KiB fill it exactly; one more byte does not fit, while
        // rewriting a blob at the same size, or smaller, does.
        let chunk = vec![1u8; 16 << 10];
        for i in 0..4 {
            let c = api
                .container(p, &CString::new(format!("c{i}")).unwrap())
                .unwrap();
            assert_eq!(api.save(c, c"", &[(c"x", Some(&chunk))]), S_OK, "{i}");
            api.close_container(c);
        }
        assert_eq!(api.quota(p), 0);
        let c = api.container(p, c"extra").unwrap();
        assert_eq!(api.save(c, c"", &[(c"x", Some(b"1"))]), E_GS_QUOTA_EXCEEDED);
        assert!(api.read(c, None).unwrap().is_empty());
        api.close_container(c);
        let c = api.container(p, c"c0").unwrap();
        assert_eq!(api.save(c, c"", &[(c"x", Some(&chunk))]), S_OK);
        assert_eq!(api.save(c, c"", &[(c"x", Some(&chunk[..100]))]), S_OK);
        assert_eq!(api.save(c, c"", &[(c"x", None)]), S_OK);
        assert_eq!(api.quota(p), 16 << 10);
        api.close_container(c);
        api.close_provider(p);
        drop_object(api.0);
        QUOTA_LIMIT.set(None);
    }

    /// The launcher's save editor (launcher/nativ64_launcher/save_copy.py `encode`) writes
    /// containers itself; its test asserts it produces these same bytes.
    const LAUNCHER_VECTOR: &str = "6e36346773617601080000004142434430303037080000004142434430303037020000000e000000\
536176652047616d652044617461040000000000000010000000536176652047616d65204865616465720200000000000000\
415341560600";

    #[test]
    fn the_launcher_save_encoder_matches_the_runner() {
        let root = TempRoot::new();
        let path = container_path(&root.0, "ABCD0007");
        assert_eq!(path, root.0.join("^a^b^c^d0007.sav"));
        let blobs: [(&[u8], Source<'_>); 2] = [
            (b"Save Game Data", Source::New(b"ASAV")),
            (b"Save Game Header", Source::New(b"\x06\x00")),
        ];
        commit(&root.0, &path, "ABCD0007", "ABCD0007", &blobs, None).unwrap();
        let written = std::fs::read(&path).unwrap();
        let hex: String = written.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, LAUNCHER_VECTOR);
        let c = read_contents(&path).unwrap().unwrap();
        assert_eq!((c.name.as_str(), c.display.as_str()), ("ABCD0007", "ABCD0007"));
        let sizes: Vec<(&[u8], u64)> = c.blobs.iter().map(|b| (&b.name[..], b.size)).collect();
        assert_eq!(sizes, [(&b"Save Game Data"[..], 4), (&b"Save Game Header"[..], 2)]);
    }

    #[test]
    fn escaped_names_round_trip() {
        for name in [&b"Slot"[..], b"slot", b"a/B.c-d_e", b"\xff%^~", b""] {
            let text = escape(name);
            assert!(!text.contains(['.', '/', '~']));
            assert_eq!(unescape(&text).unwrap(), name);
        }
        assert_ne!(escape(b"Slot"), escape(b"slot"));
        assert_ne!(
            escape(b"Slot").to_ascii_lowercase(),
            escape(b"slot").to_ascii_lowercase()
        );
        for odd in ["A", "^A", "%2f", "%2", "a.b"] {
            assert!(unescape(odd).is_none(), "{odd}");
        }
    }

    #[test]
    fn a_damaged_container_file_is_set_aside_not_overwritten() {
        let root = TempRoot::new();
        let api = Api(object());
        let p = api.init(c"cfg");
        let dir = root
            .0
            .join(format!("{:016X}", crate::xuser::XUID))
            .join("cfg");
        std::fs::write(dir.join("^slot.sav"), b"n64gsav\x01garbage").unwrap();
        assert!(api.containers(p).is_empty());
        let c = api.container(p, c"Slot").unwrap();
        assert_eq!(api.read(c, None), Err(E_GS_NO_ACCESS));
        assert_eq!(api.save(c, c"", &[(c"a", Some(b"fresh"))]), S_OK);
        assert_eq!(api.read(c, None).unwrap(), owned(&[("a", b"fresh")]));
        assert!(dir.join("^slot.broken").exists());
        api.close_container(c);
        api.close_provider(p);
        drop_object(api.0);
    }
}
