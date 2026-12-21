//! An optional store on disk of inflated zlib reads (`NATIV64_STORAGE_INFLATE_STORE`), filled by
//! the runs themselves. A run that finds a read in the store copies the stored bytes instead of
//! reading the packed bytes and inflating them; a read it had to inflate goes to a write-behind
//! queue, and a writer thread adds it to the store.
//!
//! * `NATIV64_STORAGE_INFLATE_STORE`: unset, empty, `0` or `off` turns the store off. Nothing is
//!   read, written or created, and the read path is the path without a store. `1` or `on` turns
//!   it on. An absolute folder also turns it on, in that folder.
//! * `NATIV64_STORAGE_INFLATE_STORE_DIR`: the folder, an absolute path. Unset: the store is
//!   `$XDG_CACHE_HOME/nativ64/inflated-reads` (an absolute `XDG_CACHE_HOME` only), else
//!   `~/.cache/nativ64/inflated-reads`. A folder below a package directory is refused: the game
//!   folder is never written.
//! * `NATIV64_STORAGE_INFLATE_STORE_MAX_GB`: the store's size cap in GiB, [`DEFAULT_MAX_GIB`] when
//!   unset. `0` reads the store and writes nothing.
//! * `NATIV64_STORAGE_INFLATE_STORE_OPEN_FILES`: how many segment files the lookups keep open,
//!   [`OPEN_LIMIT`] when unset. The others are closed and opened again when a read needs them.
//!
//! **Which reads.** The same reads as the RAM cache ([`super::inflate_cache`]): zlib reads without
//! BCPack from regular files opened read-only below a package directory. The title's package files
//! (`.ttpf`, `RDS5` header) start with a table whose low 24 bits times 256 are chunk offsets, but
//! it lists only part of a file's chunks (49 entries against 1,402 zlib streams in
//! `ttdb_graphics.ttpf`), and the title's reads carry their own sizes. So the store keeps what the
//! title actually read, keyed as the title read it.
//!
//! **Write-behind.** A read that missed the RAM cache and the store, once inflated, is copied into
//! a queue of at most [`QUEUE_LIMIT`] bytes. The storage worker never waits: when the queue is full
//! the read is dropped and counted, and a later run that misses it queues it again. A key already
//! queued, or written and not yet visible, is not queued twice. One writer thread, at the lowest CPU
//! priority and the idle I/O class, appends each read to an unfinished segment (`<name>.seg.tmp`)
//! of its package file, without syncing each entry. It finishes a segment (index, trailer, sync,
//! rename, folder sync) once it holds [`SEGMENT_LIMIT`] bytes, [`FLUSH_AFTER`] after its first
//! entry, and when the run ends cleanly (`nativ64::before_exit`). A finished segment serves the
//! same run's next lookups at once. A crash or a kill loses the unfinished segments only; the next
//! run's writer removes them. Writing stops for the rest of the run, with one log line, when the
//! store would pass its cap or leave less than [`FREE_RESERVE`] free on its file system.
//!
//! **One writer per store.** The writer holds an exclusive lock on `<store>/.lock`. A second run
//! on the same store reads it and writes nothing. At its start the writer removes unfinished
//! segments and segments whose package file changed, went away or that do not check out. When it
//! has been idle for [`COMPACT_IDLE`], it merges a package file's segments into one once there are
//! [`COMPACT_AT`] of them.
//!
//! **Format.** One segment per package file and write, `<identity hash>-<time>-<pid>-<n>.seg`:
//! * a header: magic `N64INFS1`, version, header length, the package file's identity (device,
//!   inode, size, modification and change time in nanoseconds), its path, and a CRC-32 of the
//!   header;
//! * the inflated bytes of each read, one after the other;
//! * the index, 32 bytes a read: offset, source size, destination size, position, length and the
//!   CRC-32 of the bytes;
//! * a 32-byte trailer: index position, entry count, the index's CRC-32 and magic `N64INFE1`.
//!
//! A segment whose header, index or trailer does not check out is not used. A read checks its
//! bytes' CRC-32 before it serves them, and serves nothing when the bytes are short or differ. A
//! segment serves a read only when the open file's identity equals the header's, so a package file
//! that changed is never served from it. The key is the RAM cache's, so the same limit applies: a
//! rewrite of the same size inside one tick of the file clock is not seen.
//!
//! **Order at run time.** The RAM cache first, then the store, then the file read and inflate. A
//! store hit also goes into the RAM cache. Every path writes the same bytes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use super::inflate_cache::Key;

/// The variable that turns the store on.
pub const ENV: &str = "NATIV64_STORAGE_INFLATE_STORE";
/// The variable that names the store's folder.
pub const DIR_ENV: &str = "NATIV64_STORAGE_INFLATE_STORE_DIR";
/// The variable that sets the store's size cap in GiB.
pub const MAX_ENV: &str = "NATIV64_STORAGE_INFLATE_STORE_MAX_GB";
/// The store's folder below the cache folder.
pub const FOLDER: &str = "nativ64/inflated-reads";
/// The size cap without [`MAX_ENV`].
pub const DEFAULT_MAX_GIB: u64 = 200;
/// The write-behind queue's bound in bytes.
pub const QUEUE_LIMIT: u64 = 256 << 20;
/// A segment is finished once it holds this many bytes of data.
pub const SEGMENT_LIMIT: u64 = 1 << 30;
/// A segment is finished this long after its first entry.
pub const FLUSH_AFTER: Duration = Duration::from_secs(60);
/// Writing stops before the store's file system has less than this free.
pub const FREE_RESERVE: u64 = 10 << 30;
/// A package file's segments are merged once there are this many.
pub const COMPACT_AT: usize = 8;
/// Merging waits until the writer has had nothing to write for this long.
pub const COMPACT_IDLE: Duration = Duration::from_secs(30);
/// At a clean exit, the writer gets this long to finish its segments.
pub const EXIT_WAIT: Duration = Duration::from_secs(10);
/// The most segment files the lookups keep open at once, without [`OPEN_ENV`]. A full store has
/// hundreds of segments, and a run that kept them all open reached the session's open-file limit
/// (often 1024): the driver then failed too.
pub const OPEN_LIMIT: usize = 64;
/// Overrides [`OPEN_LIMIT`]: a whole number, at least [`OPEN_MIN`]. The run lowers it to a quarter
/// of its open-file limit.
pub const OPEN_ENV: &str = "NATIV64_STORAGE_INFLATE_STORE_OPEN_FILES";
pub const OPEN_MIN: usize = 8;
const SEGMENT_EXT: &str = "seg";
const LOCK: &str = ".lock";

const MAGIC: &[u8; 8] = b"N64INFS1";
const END_MAGIC: &[u8; 8] = b"N64INFE1";
const VERSION: u32 = 1;
/// Magic, version, header length, identity, path length.
const HEADER_FIXED: usize = 8 + 4 + 4 + ID_BYTES + 4;
const ID_BYTES: usize = 8 * 3 + 16 * 2;
const ENTRY_BYTES: usize = 32;
const TRAILER_BYTES: usize = 32;

/// What identifies a package file's contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    /// Always 0 since 1.8.5. A file's st_dev is not stable across boots (btrfs gives each mounted
    /// subvolume an anonymous device number in mount order), so a reboot made a 1.8.0 store look
    /// stale and the run removed it (issue 50). 1.8.0 segments hold st_dev here: [`Store::open`]
    /// rewrites the ones that still match their file ([`forget_dev`]).
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

/// What identifies a read within one file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ReadKey {
    pub offset: u64,
    pub source_size: u32,
    pub destination_size: u32,
}

impl FileId {
    pub fn of(k: &Key) -> FileId {
        FileId {
            dev: 0,
            ino: k.ino,
            size: k.file_size,
            mtime_ns: k.mtime_ns,
            ctime_ns: k.ctime_ns,
        }
    }

    fn to_bytes(self) -> [u8; ID_BYTES] {
        let mut b = [0u8; ID_BYTES];
        b[0..8].copy_from_slice(&self.dev.to_le_bytes());
        b[8..16].copy_from_slice(&self.ino.to_le_bytes());
        b[16..24].copy_from_slice(&self.size.to_le_bytes());
        b[24..40].copy_from_slice(&self.mtime_ns.to_le_bytes());
        b[40..56].copy_from_slice(&self.ctime_ns.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8]) -> FileId {
        let u = |r: std::ops::Range<usize>| u64::from_le_bytes(b[r].try_into().unwrap());
        let i = |r: std::ops::Range<usize>| i128::from_le_bytes(b[r].try_into().unwrap());
        FileId {
            dev: u(0..8),
            ino: u(8..16),
            size: u(16..24),
            mtime_ns: i(24..40),
            ctime_ns: i(40..56),
        }
    }

    /// The first part of a segment's name (FNV-1a of the identity).
    fn hash(self) -> u64 {
        self.to_bytes()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            })
    }
}

impl ReadKey {
    pub fn of(k: &Key) -> ReadKey {
        ReadKey {
            offset: k.offset,
            source_size: k.source_size,
            destination_size: k.destination_size,
        }
    }
}

fn crc(data: &[u8]) -> u32 {
    libdeflater::crc32(data)
}

// ------------------------------------------------------------------ segments

#[derive(Clone, Copy, Debug)]
struct Entry {
    read: ReadKey,
    pos: u64,
    len: u32,
    crc: u32,
}

/// A segment that checked out: its open file and path, the package file it serves and its index.
struct Segment {
    file: File,
    path: PathBuf,
    id: FileId,
    source: PathBuf,
    entries: Vec<Entry>,
}

fn le_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn le_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// Opens the segment at `path` and checks its header, index and trailer.
fn read_segment(path: &Path) -> Result<Segment, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let short = || "short".to_string();
    let mut fixed = [0u8; HEADER_FIXED];
    file.read_exact_at(&mut fixed, 0).map_err(|_| short())?;
    if &fixed[0..8] != MAGIC || le_u32(&fixed, 8) != VERSION {
        return Err("not a segment of this version".into());
    }
    let header_len = u64::from(le_u32(&fixed, 12));
    let path_len = le_u32(&fixed, HEADER_FIXED - 4) as usize;
    if header_len != (HEADER_FIXED + path_len + 4) as u64 || header_len + TRAILER_BYTES as u64 > len
    {
        return Err("bad header length".into());
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact_at(&mut header, 0).map_err(|_| short())?;
    let body = header.len() - 4;
    if crc(&header[..body]) != le_u32(&header, body) {
        return Err("header checksum".into());
    }
    let id = FileId::from_bytes(&header[16..16 + ID_BYTES]);
    let source = PathBuf::from(
        <std::ffi::OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(&header[HEADER_FIXED..body]),
    );
    let mut trailer = [0u8; TRAILER_BYTES];
    file.read_exact_at(&mut trailer, len - TRAILER_BYTES as u64)
        .map_err(|_| short())?;
    if &trailer[24..32] != END_MAGIC {
        return Err("no trailer".into());
    }
    let (index_pos, count) = (le_u64(&trailer, 0), le_u64(&trailer, 8));
    let index_len = count.checked_mul(ENTRY_BYTES as u64).ok_or("bad count")?;
    if index_pos < header_len
        || index_pos.checked_add(index_len) != Some(len - TRAILER_BYTES as u64)
    {
        return Err("bad index position".into());
    }
    let mut index = vec![0u8; index_len as usize];
    file.read_exact_at(&mut index, index_pos)
        .map_err(|_| short())?;
    if crc(&index) != le_u32(&trailer, 16) {
        return Err("index checksum".into());
    }
    let entries = index
        .chunks_exact(ENTRY_BYTES)
        .map(|e| Entry {
            read: ReadKey {
                offset: le_u64(e, 0),
                source_size: le_u32(e, 8),
                destination_size: le_u32(e, 12),
            },
            pos: le_u64(e, 16),
            len: le_u32(e, 24),
            crc: le_u32(e, 28),
        })
        .collect::<Vec<_>>();
    if entries.iter().any(|e| {
        e.pos < header_len
            || e.pos + u64::from(e.len) > index_pos
            || e.len > e.read.destination_size
    }) {
        return Err("an entry lies outside the data".into());
    }
    Ok(Segment {
        file,
        path: path.to_path_buf(),
        id,
        source,
        entries,
    })
}

/// Writes one segment: `<final>.tmp` first, renamed to `final` once synced.
struct SegmentWriter {
    out: BufWriter<File>,
    tmp: PathBuf,
    target: PathBuf,
    pos: u64,
    entries: Vec<Entry>,
}

impl SegmentWriter {
    fn create(target: PathBuf, id: FileId, source: &Path) -> std::io::Result<SegmentWriter> {
        use std::os::unix::ffi::OsStrExt;
        let mut tmp = target.clone().into_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let path = source.as_os_str().as_bytes();
        let mut header = Vec::with_capacity(HEADER_FIXED + path.len() + 4);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.extend_from_slice(&((HEADER_FIXED + path.len() + 4) as u32).to_le_bytes());
        header.extend_from_slice(&id.to_bytes());
        header.extend_from_slice(&(path.len() as u32).to_le_bytes());
        header.extend_from_slice(path);
        let c = crc(&header);
        header.extend_from_slice(&c.to_le_bytes());
        let mut out = BufWriter::with_capacity(256 << 10, file);
        out.write_all(&header)?;
        Ok(SegmentWriter {
            out,
            tmp,
            target,
            pos: header.len() as u64,
            entries: Vec::new(),
        })
    }

    fn add(&mut self, read: ReadKey, data: &[u8]) -> std::io::Result<()> {
        self.out.write_all(data)?;
        self.entries.push(Entry {
            read,
            pos: self.pos,
            len: data.len() as u32,
            crc: crc(data),
        });
        self.pos += data.len() as u64;
        Ok(())
    }

    /// The bytes written so far.
    fn data_bytes(&self) -> u64 {
        self.pos
    }

    /// Writes the index and the trailer, syncs and renames. Returns the segment's size, its path
    /// and its entries.
    fn finish(mut self) -> std::io::Result<(u64, PathBuf, Vec<Entry>)> {
        let mut index = Vec::with_capacity(self.entries.len() * ENTRY_BYTES);
        for e in &self.entries {
            index.extend_from_slice(&e.read.offset.to_le_bytes());
            index.extend_from_slice(&e.read.source_size.to_le_bytes());
            index.extend_from_slice(&e.read.destination_size.to_le_bytes());
            index.extend_from_slice(&e.pos.to_le_bytes());
            index.extend_from_slice(&e.len.to_le_bytes());
            index.extend_from_slice(&e.crc.to_le_bytes());
        }
        let mut trailer = [0u8; TRAILER_BYTES];
        trailer[0..8].copy_from_slice(&self.pos.to_le_bytes());
        trailer[8..16].copy_from_slice(&(self.entries.len() as u64).to_le_bytes());
        trailer[16..20].copy_from_slice(&crc(&index).to_le_bytes());
        trailer[24..32].copy_from_slice(END_MAGIC);
        self.out.write_all(&index)?;
        self.out.write_all(&trailer)?;
        let file = self.out.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        std::fs::rename(&self.tmp, &self.target)?;
        Ok((
            self.pos + (index.len() + TRAILER_BYTES) as u64,
            self.target,
            self.entries,
        ))
    }

    /// Removes the unfinished file.
    fn abandon(self) {
        let _ = std::fs::remove_file(&self.tmp);
    }
}

/// The segment files of `dir`, by the identity hash their name starts with.
fn segment_names(dir: &Path) -> HashMap<u64, Vec<PathBuf>> {
    let mut out: HashMap<u64, Vec<PathBuf>> = HashMap::new();
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()) != Some(SEGMENT_EXT) {
            continue;
        }
        let hash = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.split('-').next())
            .and_then(|h| u64::from_str_radix(h, 16).ok());
        if let Some(h) = hash {
            out.entry(h).or_default().push(path);
        }
    }
    for v in out.values_mut() {
        v.sort();
    }
    out
}

/// Rewrites the 1.8.0 segment at `path` (identity with st_dev) to the identity without it and
/// renames it to that identity's hash. Returns the new path.
fn set_dev(path: &Path, dev: u64) -> std::io::Result<PathBuf> {
    let f = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
    let mut fixed = [0u8; HEADER_FIXED];
    f.read_exact_at(&mut fixed, 0)?;
    let mut header = vec![0u8; le_u32(&fixed, 12) as usize];
    f.read_exact_at(&mut header, 0)?;
    let body = header.len() - 4;
    header[16..24].copy_from_slice(&dev.to_le_bytes());
    let sum = crc(&header[..body]);
    header[body..].copy_from_slice(&sum.to_le_bytes());
    f.write_all_at(&header, 0)?;
    f.sync_data()?;
    let id = FileId::from_bytes(&header[16..16 + ID_BYTES]);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let rest = name.split_once('-').map_or(name, |(_, r)| r);
    let to = path.with_file_name(format!("{:016x}-{rest}", id.hash()));
    std::fs::rename(path, &to)?;
    Ok(to)
}

/// Moves the 1.8.0 segments of `names` (identity with st_dev) to the identity without it, when
/// their package file is unchanged. Others stay for [`Store::maintain`] to judge. Returns how
/// many moved.
fn forget_dev(names: &mut HashMap<u64, Vec<PathBuf>>) -> usize {
    let mut ids: HashMap<PathBuf, Option<FileId>> = HashMap::new();
    let mut moved = Vec::new();
    for (&h, paths) in names.iter() {
        for p in paths {
            let Ok(s) = read_segment(p) else { continue };
            if s.id.dev == 0 {
                continue;
            }
            let now = *ids
                .entry(s.source.clone())
                .or_insert_with(|| open_identity(&s.source));
            if now == Some(FileId { dev: 0, ..s.id }) {
                drop(s);
                match set_dev(p, 0) {
                    Ok(to) => moved.push((h, p.clone(), to)),
                    Err(e) => eprintln!("nativ64: inflate store: {} kept as is: {e}", p.display()),
                }
            }
        }
    }
    for (h, from, to) in &moved {
        if let Some(v) = names.get_mut(h) {
            v.retain(|p| p != from);
        }
        let id = read_segment(to).map(|s| s.id.hash());
        names.entry(id.unwrap_or(*h)).or_default().push(to.clone());
    }
    names.retain(|_, v| !v.is_empty());
    if !moved.is_empty() {
        eprintln!(
            "nativ64: inflate store: {} segments from 1.8.0 no longer name the disk's device number",
            moved.len()
        );
    }
    moved.len()
}

/// The segments of `id` among `names` that check out and serve `id`.
fn segments_of(names: &HashMap<u64, Vec<PathBuf>>, id: FileId) -> Vec<Segment> {
    names
        .get(&id.hash())
        .into_iter()
        .flatten()
        .filter_map(|p| match read_segment(p) {
            Ok(s) if s.id == id => Some(s),
            Ok(_) => None,
            Err(e) => {
                eprintln!("nativ64: inflate store: {} not used: {e}", p.display());
                None
            }
        })
        .collect()
}

// ------------------------------------------------------------------ the run's side

/// A segment the lookups read. Its file is opened when a read needs it and kept among the
/// store's [`OPEN_LIMIT`] most recently used.
struct SegFile {
    /// Names this segment in the store's open files.
    uid: u64,
    path: PathBuf,
    /// The segment's file identity, so a path that names another file by now is not read.
    dev: u64,
    ino: u64,
}

/// One package file's stored reads.
#[derive(Default)]
struct Loaded {
    files: Vec<Arc<SegFile>>,
    map: HashMap<ReadKey, (u32, Entry)>,
}

/// How the writer behaves. [`WriterConfig::with_max`] gives the run's values.
pub struct WriterConfig {
    pub queue_limit: u64,
    pub segment_limit: u64,
    pub flush_after: Duration,
    /// The store's size cap in bytes.
    pub max_bytes: u64,
    pub free_reserve: u64,
    /// Free bytes on the file system of a folder ([`free_space`]).
    pub free: Box<dyn Fn(&Path) -> Option<u64> + Send + Sync>,
    pub compact_at: usize,
    pub compact_idle: Duration,
}

impl WriterConfig {
    pub fn with_max(max_bytes: u64) -> WriterConfig {
        WriterConfig {
            queue_limit: QUEUE_LIMIT,
            segment_limit: SEGMENT_LIMIT,
            flush_after: FLUSH_AFTER,
            max_bytes,
            free_reserve: FREE_RESERVE,
            free: Box::new(free_space),
            compact_at: COMPACT_AT,
            compact_idle: COMPACT_IDLE,
        }
    }
}

/// Why the writer stopped writing (`Writer::stop`).
const RUNNING: u8 = 0;
const STOP_SPACE: u8 = 1;
const STOP_CAP: u8 = 2;
const STOP_ERROR: u8 = 3;

fn stop_words(stop: u8) -> &'static str {
    match stop {
        STOP_SPACE => "less than the reserve free on the disk",
        STOP_CAP => "the store reached its size cap",
        STOP_ERROR => "a write failed",
        _ => "",
    }
}

struct Job {
    key: Key,
    path: PathBuf,
    data: Arc<[u8]>,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    bytes: u64,
    /// Keys queued, or written into a segment that is not finished yet.
    pending: HashSet<Key>,
    closing: bool,
    ended: bool,
}

struct Writer {
    cfg: WriterConfig,
    q: Mutex<Queue>,
    work: Condvar,
    ended: Condvar,
    stop: AtomicU8,
    started: AtomicBool,
    /// Holds `<store>/.lock` while the store lives.
    _lock: File,
}

pub struct Store {
    dir: PathBuf,
    names: Mutex<HashMap<u64, Vec<PathBuf>>>,
    loaded: Mutex<HashMap<FileId, Arc<Loaded>>>,
    /// Open segment files by [`SegFile::uid`], least recently used first.
    open: Mutex<VecDeque<(u64, Arc<File>)>>,
    open_limit: usize,
    next_uid: AtomicU64,
    /// Lookups that opened a segment file again after it was closed for the limit.
    reopened: AtomicU64,
    /// The store holds at least one segment.
    any: AtomicBool,
    /// The finished segments' size on disk.
    store_bytes: AtomicU64,
    writer: Option<Writer>,
    hits: AtomicU64,
    misses: AtomicU64,
    hit_bytes: AtomicU64,
    /// Entries whose bytes were short or did not match their checksum.
    bad: AtomicU64,
    written: AtomicU64,
    written_bytes: AtomicU64,
    dropped: AtomicU64,
    dropped_bytes: AtomicU64,
}

/// The exclusive lock on `<dir>/.lock`, or None when another process holds it.
fn lock_store(dir: &Path) -> Option<File> {
    use std::os::fd::AsRawFd;
    let f = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(LOCK))
        .ok()?;
    // SAFETY: flock on a descriptor we hold open.
    (unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0).then_some(f)
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lowers the calling thread to nice 19 and the idle I/O class. Says once if either is refused.
fn lower_writer_priority() {
    // SAFETY: both calls only change the calling thread's own scheduling.
    let (nice, io) = unsafe {
        let tid = libc::gettid();
        let nice = libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, 19) == 0;
        const IOPRIO_WHO_PROCESS: libc::c_long = 1;
        const IOPRIO_CLASS_IDLE: libc::c_long = 3;
        let io = libc::syscall(
            libc::SYS_ioprio_set,
            IOPRIO_WHO_PROCESS,
            libc::c_long::from(tid),
            IOPRIO_CLASS_IDLE << 13,
        ) == 0;
        (nice, io)
    };
    if !nice || !io {
        eprintln!(
            "nativ64: inflate store: the writer keeps {}{}",
            if nice { "" } else { "its CPU priority" },
            if io {
                ""
            } else if nice {
                "its I/O priority"
            } else {
                " and its I/O priority"
            }
        );
    }
}

/// A segment the writer is filling.
struct OpenSeg {
    w: SegmentWriter,
    id: FileId,
    since: Instant,
    keys: Vec<Key>,
}

impl Store {
    /// The store in `dir`, created if missing. With `writer`, the run writes the reads it inflates
    /// ([`Store::offer`]) once [`Store::start_writer`] started the writer, unless another process
    /// holds the store's lock.
    pub fn open(dir: &Path, writer: Option<WriterConfig>) -> std::io::Result<Store> {
        std::fs::create_dir_all(dir)?;
        let mut names = segment_names(dir);
        let bytes = names
            .values()
            .flatten()
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum();
        let writer = writer.and_then(|cfg| match lock_store(dir) {
            Some(f) => Some(Writer {
                cfg,
                q: Mutex::new(Queue::default()),
                work: Condvar::new(),
                ended: Condvar::new(),
                stop: AtomicU8::new(RUNNING),
                started: AtomicBool::new(false),
                _lock: f,
            }),
            None => {
                eprintln!(
                    "nativ64: inflate store: another run writes {}: this run only reads it",
                    dir.display()
                );
                None
            }
        });
        // Only the run that holds the lock changes the files.
        if writer.is_some() {
            forget_dev(&mut names);
        }
        Ok(Store {
            dir: dir.to_path_buf(),
            any: AtomicBool::new(!names.is_empty()),
            names: Mutex::new(names),
            loaded: Mutex::new(HashMap::new()),
            open: Mutex::new(VecDeque::new()),
            open_limit: OPEN_LIMIT,
            next_uid: AtomicU64::new(0),
            reopened: AtomicU64::new(0),
            store_bytes: AtomicU64::new(bytes),
            writer,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            bad: AtomicU64::new(0),
            written: AtomicU64::new(0),
            written_bytes: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            dropped_bytes: AtomicU64::new(0),
        })
    }

    /// Starts the writer thread. False when the store has no writer or it started already.
    pub fn start_writer(self: &Arc<Self>) -> bool {
        let Some(w) = &self.writer else { return false };
        if w.started.swap(true, Relaxed) {
            return false;
        }
        let me = self.clone();
        let spawned = std::thread::Builder::new()
            .name("nativ64-inflate-store".into())
            .spawn(move || me.run_writer());
        if let Err(e) = spawned {
            eprintln!(
                "nativ64: inflate store: no writer thread ({e}): this run only reads the store"
            );
            w.stop.store(STOP_ERROR, Relaxed);
            let mut q = lock(&w.q);
            q.ended = true;
            q.jobs.clear();
            q.pending.clear();
            q.bytes = 0;
            return false;
        }
        true
    }

    /// Whether [`Store::offer`] may still queue reads.
    pub fn writes(&self) -> bool {
        self.writer
            .as_ref()
            .is_some_and(|w| w.stop.load(Relaxed) == RUNNING)
    }

    /// The loaded reads of `id`, read from its segments the first time. Takes `loaded`, then `names`.
    fn loaded_in(&self, map: &mut HashMap<FileId, Arc<Loaded>>, id: FileId) -> Arc<Loaded> {
        map.entry(id)
            .or_insert_with(|| {
                let names = lock(&self.names).clone();
                let mut l = Loaded::default();
                for s in segments_of(&names, id) {
                    let n = l.files.len() as u32;
                    for e in s.entries {
                        l.map.entry(e.read).or_insert((n, e));
                    }
                    if let Some(f) = self.seg_file(s.file, s.path) {
                        l.files.push(f);
                    }
                }
                Arc::new(l)
            })
            .clone()
    }

    /// Registers an opened segment for the lookups and keeps its file among the open ones.
    fn seg_file(&self, file: File, path: PathBuf) -> Option<Arc<SegFile>> {
        use std::os::unix::fs::MetadataExt;
        let m = file.metadata().ok()?;
        let seg = Arc::new(SegFile {
            uid: self.next_uid.fetch_add(1, Relaxed),
            path,
            dev: m.dev(),
            ino: m.ino(),
        });
        self.keep_open(seg.uid, Arc::new(file));
        Some(seg)
    }

    fn keep_open(&self, uid: u64, f: Arc<File>) {
        let mut o = lock(&self.open);
        o.retain(|(u, _)| *u != uid);
        o.push_back((uid, f));
        while o.len() > self.open_limit {
            o.pop_front();
        }
    }

    /// The open file of `seg`, reopened by its path when it was closed. None when the path is
    /// gone or names another file now (a merge replaced the segment).
    fn file_of(&self, seg: &SegFile) -> Option<Arc<File>> {
        use std::os::unix::fs::MetadataExt;
        {
            let mut o = lock(&self.open);
            if let Some(i) = o.iter().position(|(u, _)| *u == seg.uid) {
                let hit = o.remove(i)?;
                let f = hit.1.clone();
                o.push_back(hit);
                return Some(f);
            }
        }
        let f = File::open(&seg.path).ok()?;
        let m = f.metadata().ok()?;
        if (m.dev(), m.ino()) != (seg.dev, seg.ino) {
            return None;
        }
        self.reopened.fetch_add(1, Relaxed);
        let f = Arc::new(f);
        self.keep_open(seg.uid, f.clone());
        Some(f)
    }

    /// The most segment files kept open (at least one).
    pub fn with_open_limit(mut self, n: usize) -> Store {
        self.open_limit = n.max(1);
        self
    }

    pub fn open_limit(&self) -> usize {
        self.open_limit
    }

    fn loaded(&self, id: FileId) -> Arc<Loaded> {
        let mut g = lock(&self.loaded);
        self.loaded_in(&mut g, id)
    }

    /// The stored bytes of `key`, checked, or None. A lookup counts as a hit or a miss.
    pub fn get(&self, key: &Key) -> Option<Arc<[u8]>> {
        let found = self.fetch(key);
        match &found {
            Some(d) => {
                self.hits.fetch_add(1, Relaxed);
                self.hit_bytes.fetch_add(d.len() as u64, Relaxed);
            }
            None => {
                self.misses.fetch_add(1, Relaxed);
            }
        }
        found
    }

    fn fetch(&self, key: &Key) -> Option<Arc<[u8]>> {
        if !self.any.load(Relaxed) {
            return None;
        }
        let loaded = self.loaded(FileId::of(key));
        let &(n, e) = loaded.map.get(&ReadKey::of(key))?;
        let file = self.file_of(&loaded.files[n as usize])?;
        let mut data: Arc<[u8]> = vec![0u8; e.len as usize].into();
        let buf = Arc::get_mut(&mut data)?;
        if file.read_exact_at(buf, e.pos).is_err() || crc(buf) != e.crc {
            if self.bad.fetch_add(1, Relaxed) == 0 {
                eprintln!(
                    "nativ64: inflate store: an entry in {} is short or damaged: inflating instead",
                    self.dir.display()
                );
            }
            return None;
        }
        Some(data)
    }

    /// Queues the inflated bytes of a read that missed, for the writer. Never waits for the
    /// writer: a full queue drops the read and counts it. `fd`: the read's open file, for its path.
    pub fn offer(&self, fd: i32, key: &Key, data: &Arc<[u8]>) {
        let Some(w) = &self.writer else { return };
        if w.stop.load(Relaxed) != RUNNING {
            return;
        }
        let len = data.len() as u64;
        let fits = |q: &Queue| {
            !q.closing && !q.pending.contains(key) && q.bytes + len <= w.cfg.queue_limit
        };
        {
            let q = lock(&w.q);
            if q.closing || q.pending.contains(key) {
                return;
            }
            if !fits(&q) {
                drop(q);
                self.dropped.fetch_add(1, Relaxed);
                self.dropped_bytes.fetch_add(len, Relaxed);
                return;
            }
        }
        let Ok(path) = std::fs::read_link(format!("/proc/self/fd/{fd}")) else {
            return;
        };
        let mut q = lock(&w.q);
        if !fits(&q) {
            return;
        }
        q.pending.insert(*key);
        q.bytes += len;
        q.jobs.push_back(Job {
            key: *key,
            path,
            data: data.clone(),
        });
        drop(q);
        w.work.notify_one();
    }

    /// Asks the writer to finish its segments and end, and waits up to `wait` for it. True when
    /// it ended (or there is none).
    pub fn flush(&self, wait: Duration) -> bool {
        let Some(w) = &self.writer else { return true };
        if !w.started.load(Relaxed) {
            return true;
        }
        let deadline = Instant::now() + wait;
        let mut q = lock(&w.q);
        q.closing = true;
        w.work.notify_all();
        while !q.ended {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            q = w
                .ended
                .wait_timeout(q, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    // -------------------------------------------------------------- the writer thread

    fn run_writer(self: Arc<Self>) {
        let w = self.writer.as_ref().expect("a writer");
        lower_writer_priority();
        self.maintain();
        let mut open: HashMap<FileId, OpenSeg> = HashMap::new();
        let mut idle_since = Instant::now();
        let mut tried: HashSet<u64> = HashSet::new();
        loop {
            enum Next {
                Job(Job),
                Tick,
                Close,
            }
            let next = {
                let mut q = lock(&w.q);
                if let Some(j) = q.jobs.pop_front() {
                    q.bytes -= j.data.len() as u64;
                    Next::Job(j)
                } else if q.closing {
                    Next::Close
                } else {
                    let due = open
                        .values()
                        .map(|o| {
                            (o.since + w.cfg.flush_after).saturating_duration_since(Instant::now())
                        })
                        .min()
                        .unwrap_or(Duration::from_secs(1))
                        .min(Duration::from_secs(1));
                    let (q, _) = w
                        .work
                        .wait_timeout(q, due)
                        .unwrap_or_else(|e| e.into_inner());
                    if q.jobs.is_empty() && !q.closing {
                        Next::Tick
                    } else {
                        continue;
                    }
                }
            };
            match next {
                Next::Job(j) => {
                    idle_since = Instant::now();
                    self.write_job(w, &mut open, j);
                }
                Next::Tick => {}
                Next::Close => {
                    for (_, o) in open.drain() {
                        self.finalize(w, o);
                    }
                    let (n, b, d) = (
                        self.written.load(Relaxed),
                        self.written_bytes.load(Relaxed),
                        self.dropped.load(Relaxed),
                    );
                    eprintln!(
                        "nativ64: inflate store: this run wrote {n} reads ({} MiB), dropped {d} (queue full)",
                        b >> 20
                    );
                    let mut q = lock(&w.q);
                    q.ended = true;
                    w.ended.notify_all();
                    return;
                }
            }
            let due: Vec<FileId> = open
                .values()
                .filter(|o| o.since.elapsed() >= w.cfg.flush_after)
                .map(|o| o.id)
                .collect();
            for id in due {
                let o = open.remove(&id).unwrap();
                self.finalize(w, o);
            }
            if open.is_empty()
                && w.stop.load(Relaxed) == RUNNING
                && idle_since.elapsed() >= w.cfg.compact_idle
                && self.compact_one(w, &mut tried)
            {
                idle_since = Instant::now();
            }
        }
    }

    /// Stops writing for the rest of the run, says why once, and empties the queue.
    fn stop_writing(&self, w: &Writer, why: u8) {
        if w.stop
            .compare_exchange(RUNNING, why, Relaxed, Relaxed)
            .is_ok()
        {
            eprintln!(
                "nativ64: inflate store: writing stopped for this run: {} ({} MiB in the store, cap {} MiB)",
                stop_words(why),
                self.store_bytes.load(Relaxed) >> 20,
                w.cfg.max_bytes >> 20
            );
        }
        let mut q = lock(&w.q);
        let jobs = std::mem::take(&mut q.jobs);
        q.bytes = 0;
        for j in &jobs {
            q.pending.remove(&j.key);
        }
    }

    fn unpend(&self, w: &Writer, keys: &[Key]) {
        let mut q = lock(&w.q);
        for k in keys {
            q.pending.remove(k);
        }
    }

    fn next_name(&self, id: FileId) -> PathBuf {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        self.dir.join(format!(
            "{:016x}-{stamp:x}-{}-{}.{SEGMENT_EXT}",
            id.hash(),
            std::process::id(),
            SERIAL.fetch_add(1, Relaxed)
        ))
    }

    fn write_job(&self, w: &Writer, open: &mut HashMap<FileId, OpenSeg>, j: Job) {
        if w.stop.load(Relaxed) != RUNNING {
            self.unpend(w, &[j.key]);
            return;
        }
        let len = j.data.len() as u64;
        let unfinished: u64 = open.values().map(|o| o.w.data_bytes()).sum();
        let after = self.store_bytes.load(Relaxed)
            + unfinished
            + len
            + (ENTRY_BYTES + TRAILER_BYTES) as u64;
        let why = if after > w.cfg.max_bytes {
            Some(STOP_CAP)
        } else if (w.cfg.free)(&self.dir)
            .is_some_and(|f| f < w.cfg.free_reserve.saturating_add(len))
        {
            Some(STOP_SPACE)
        } else {
            None
        };
        if let Some(why) = why {
            self.unpend(w, &[j.key]);
            self.stop_writing(w, why);
            return;
        }
        let id = FileId::of(&j.key);
        if !open.contains_key(&id) {
            match SegmentWriter::create(self.next_name(id), id, &j.path) {
                Ok(sw) => {
                    open.insert(
                        id,
                        OpenSeg {
                            w: sw,
                            id,
                            since: Instant::now(),
                            keys: Vec::new(),
                        },
                    );
                }
                Err(e) => {
                    eprintln!("nativ64: inflate store: {}: {e}", self.dir.display());
                    self.unpend(w, &[j.key]);
                    self.stop_writing(w, STOP_ERROR);
                    return;
                }
            }
        }
        let o = open.get_mut(&id).unwrap();
        if let Err(e) = o.w.add(ReadKey::of(&j.key), &j.data) {
            eprintln!("nativ64: inflate store: {}: {e}", self.dir.display());
            let o = open.remove(&id).unwrap();
            self.unpend(w, &o.keys);
            self.unpend(w, &[j.key]);
            o.w.abandon();
            self.stop_writing(w, STOP_ERROR);
            return;
        }
        o.keys.push(j.key);
        if o.w.data_bytes() >= w.cfg.segment_limit {
            let o = open.remove(&id).unwrap();
            self.finalize(w, o);
        }
    }

    /// Finishes a segment and makes its reads visible to this run's lookups.
    fn finalize(&self, w: &Writer, o: OpenSeg) {
        let OpenSeg {
            w: seg, id, keys, ..
        } = o;
        match seg.finish() {
            Ok((size, path, entries)) => {
                sync_dir(&self.dir);
                let n = entries.len() as u64;
                let bytes: u64 = entries.iter().map(|e| u64::from(e.len)).sum();
                match File::open(&path) {
                    Ok(f) => self.publish(id, vec![(f, path, entries)], &[], size),
                    Err(e) => eprintln!("nativ64: inflate store: {}: {e}", path.display()),
                }
                self.written.fetch_add(n, Relaxed);
                self.written_bytes.fetch_add(bytes, Relaxed);
            }
            Err(e) => {
                eprintln!("nativ64: inflate store: {}: {e}", self.dir.display());
                self.stop_writing(w, STOP_ERROR);
            }
        }
        self.unpend(w, &keys);
    }

    /// Adds finished segments of `id` to the lookups, or with `replace` non-empty, puts them in
    /// place of the segments named there (a merge). `size`: the bytes added on disk.
    fn publish(
        &self,
        id: FileId,
        add: Vec<(File, PathBuf, Vec<Entry>)>,
        replace: &[PathBuf],
        size: u64,
    ) {
        let mut g = lock(&self.loaded);
        let mut next = Loaded::default();
        if let Some(cur) = g.get(&id).filter(|_| !replace.is_empty()) {
            // The replaced segments are removed next: close them now.
            let gone: HashSet<u64> = cur
                .files
                .iter()
                .filter(|f| replace.contains(&f.path))
                .map(|f| f.uid)
                .collect();
            lock(&self.open).retain(|(u, _)| !gone.contains(u));
        }
        if replace.is_empty() {
            let cur = self.loaded_in(&mut g, id);
            next.files = cur.files.clone();
            next.map = cur.map.clone();
        }
        {
            let mut names = lock(&self.names);
            let list = names.entry(id.hash()).or_default();
            list.retain(|p| !replace.contains(p));
            for (file, path, entries) in add {
                let Some(seg) = self.seg_file(file, path.clone()) else {
                    continue;
                };
                let n = next.files.len() as u32;
                for e in entries {
                    next.map.entry(e.read).or_insert((n, e));
                }
                next.files.push(seg);
                list.push(path);
            }
        }
        g.insert(id, Arc::new(next));
        self.store_bytes.fetch_add(size, Relaxed);
        self.any.store(true, Relaxed);
    }

    /// At the writer's start: removes unfinished segments and segments that can never serve.
    fn maintain(&self) {
        for e in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            if e.file_name()
                .to_str()
                .is_some_and(|n| n.ends_with(".seg.tmp"))
            {
                let _ = std::fs::remove_file(e.path());
            }
        }
        let paths: Vec<PathBuf> = lock(&self.names).values().flatten().cloned().collect();
        let mut ids: HashMap<PathBuf, Option<FileId>> = HashMap::new();
        let mut gone = Vec::new();
        for p in paths {
            let keep = match read_segment(&p) {
                Ok(s) => {
                    *ids.entry(s.source.clone())
                        .or_insert_with(|| open_identity(&s.source))
                        == Some(s.id)
                }
                Err(_) => false,
            };
            if !keep {
                gone.push(p);
            }
        }
        if gone.is_empty() {
            return;
        }
        let mut freed = 0;
        for p in &gone {
            let len = std::fs::metadata(p).map_or(0, |m| m.len());
            if std::fs::remove_file(p).is_ok() {
                freed += len;
            }
        }
        let mut names = lock(&self.names);
        for v in names.values_mut() {
            v.retain(|p| !gone.contains(p));
        }
        names.retain(|_, v| !v.is_empty());
        self.any.store(!names.is_empty(), Relaxed);
        drop(names);
        sub_bytes(&self.store_bytes, freed);
        eprintln!(
            "nativ64: inflate store: removed {} old or damaged segments ({} MiB)",
            gone.len(),
            freed >> 20
        );
    }

    /// Merges the segments of one package file that has [`WriterConfig::compact_at`] or more.
    /// Returns true when it merged. Stops early, keeping the old segments, when the run ends.
    fn compact_one(&self, w: &Writer, tried: &mut HashSet<u64>) -> bool {
        let candidate = lock(&self.names)
            .iter()
            .find(|(h, v)| v.len() >= w.cfg.compact_at && !tried.contains(*h))
            .map(|(h, v)| (*h, v.clone()));
        let Some((hash, paths)) = candidate else {
            return false;
        };
        tried.insert(hash);
        let mut by_id: HashMap<FileId, Vec<(PathBuf, Segment)>> = HashMap::new();
        for p in paths {
            if let Ok(s) = read_segment(&p) {
                by_id.entry(s.id).or_default().push((p, s));
            }
        }
        let Some((id, segs)) = by_id.into_iter().find(|(_, v)| v.len() >= w.cfg.compact_at) else {
            return false;
        };
        let source = segs[0].1.source.clone();
        let old: u64 = segs
            .iter()
            .filter_map(|(p, _)| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum();
        if (w.cfg.free)(&self.dir).is_some_and(|f| f < w.cfg.free_reserve.saturating_add(old)) {
            return false;
        }
        let Ok(mut out) = SegmentWriter::create(self.next_name(id), id, &source) else {
            return false;
        };
        let mut seen = HashSet::new();
        for (_, s) in &segs {
            for e in &s.entries {
                if lock(&w.q).closing {
                    out.abandon();
                    return false;
                }
                let mut buf = vec![0u8; e.len as usize];
                if s.file.read_exact_at(&mut buf, e.pos).is_err()
                    || crc(&buf) != e.crc
                    || !seen.insert(e.read)
                {
                    continue;
                }
                if out.add(e.read, &buf).is_err() {
                    out.abandon();
                    return false;
                }
            }
        }
        let Ok((size, path, entries)) = out.finish() else {
            return false;
        };
        sync_dir(&self.dir);
        let Ok(f) = File::open(&path) else {
            return false;
        };
        let replaced: Vec<PathBuf> = segs.iter().map(|(p, _)| p.clone()).collect();
        self.publish(id, vec![(f, path, entries)], &replaced, size);
        for p in &replaced {
            let _ = std::fs::remove_file(p);
        }
        sub_bytes(&self.store_bytes, old);
        sync_dir(&self.dir);
        eprintln!(
            "nativ64: inflate store: merged {} segments of {} into one",
            replaced.len(),
            source.display()
        );
        true
    }

    // -------------------------------------------------------------- counts

    /// Hits and misses so far.
    pub fn counts(&self) -> (u64, u64) {
        (self.hits.load(Relaxed), self.misses.load(Relaxed))
    }

    /// The bytes of all hits so far, read from the store's files.
    pub fn hit_bytes(&self) -> u64 {
        self.hit_bytes.load(Relaxed)
    }

    /// The finished segments' size on disk.
    pub fn disk_bytes(&self) -> u64 {
        self.store_bytes.load(Relaxed)
    }

    /// The size cap, or the size on disk for a store this run does not write.
    pub fn cap_bytes(&self) -> u64 {
        self.writer
            .as_ref()
            .map_or(self.disk_bytes(), |w| w.cfg.max_bytes)
    }

    /// Reads written into finished segments, and reads dropped for a full queue.
    pub fn written_dropped(&self) -> (u64, u64) {
        (self.written.load(Relaxed), self.dropped.load(Relaxed))
    }

    /// One line for the periodic storage log.
    pub fn summary(&self) -> String {
        let (hits, misses) = self.counts();
        let mut s = format!(
            "inflate store: {} MiB on disk, hits {hits} ({} MiB), misses {misses}, written {} ({} MiB), \
             queued {} MiB, dropped {}, damaged {}, open files {} of {}, reopened {}",
            self.disk_bytes() >> 20,
            self.hit_bytes() >> 20,
            self.written.load(Relaxed),
            self.written_bytes.load(Relaxed) >> 20,
            self.writer.as_ref().map_or(0, |w| lock(&w.q).bytes) >> 20,
            self.dropped.load(Relaxed),
            self.bad.load(Relaxed),
            lock(&self.open).len(),
            self.open_limit,
            self.reopened.load(Relaxed)
        );
        match &self.writer {
            None => s += ", reading only",
            Some(w) if w.stop.load(Relaxed) != RUNNING => {
                s += &format!(", writing stopped: {}", stop_words(w.stop.load(Relaxed)))
            }
            Some(_) => {}
        }
        s
    }
}

/// Takes `n` from `a`, not below zero.
fn sub_bytes(a: &AtomicU64, n: u64) {
    let mut cur = a.load(Relaxed);
    while let Err(now) = a.compare_exchange_weak(cur, cur.saturating_sub(n), Relaxed, Relaxed) {
        cur = now;
    }
}

fn sync_dir(dir: &Path) {
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
}

/// Free bytes for an unprivileged writer on the file system of `dir`.
pub fn free_space(dir: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
    // SAFETY: `c` is a valid C string and `st` a valid out pointer.
    unsafe {
        let mut st: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut st) == 0).then(|| st.f_bavail as u64 * st.f_frsize as u64)
    }
}

/// The identity of the regular file `path`, opened read-only.
fn open_identity(path: &Path) -> Option<FileId> {
    use std::os::fd::AsRawFd;
    let f = File::open(path).ok()?;
    let k = super::inflate_cache::key_of(f.as_raw_fd(), 0, 0, 0)?;
    Some(FileId::of(&k))
}

// ------------------------------------------------------------------ settings

/// What the variables ask for.
#[derive(Debug, PartialEq, Eq)]
pub enum Setting {
    Off,
    On(PathBuf),
    /// A value that is neither a switch word nor an absolute folder, or `1` with no home.
    Invalid(String),
}

/// Reads the switch's value and the folder's. `get` reads the environment (`XDG_CACHE_HOME`,
/// `HOME`).
pub fn parse_setting(
    value: Option<&str>,
    dir: Option<&str>,
    get: impl Fn(&str) -> Option<String>,
) -> Setting {
    let v = value.map(str::trim).unwrap_or("");
    let dir = dir.map(str::trim).filter(|d| !d.is_empty());
    let on = match v {
        "" | "0" | "off" => return Setting::Off,
        "1" | "on" => None,
        _ if v.starts_with('/') => Some(PathBuf::from(v)),
        _ => return Setting::Invalid(v.into()),
    };
    match (dir, on) {
        (Some(d), _) if d.starts_with('/') => Setting::On(PathBuf::from(d)),
        (Some(d), _) => Setting::Invalid(d.into()),
        (None, Some(p)) => Setting::On(p),
        (None, None) => default_dir(get).map_or(Setting::Invalid(v.into()), Setting::On),
    }
}

/// `$XDG_CACHE_HOME/nativ64/inflated-reads` (absolute only), else under `$HOME/.cache`.
pub fn default_dir(get: impl Fn(&str) -> Option<String>) -> Option<PathBuf> {
    if let Some(x) = get("XDG_CACHE_HOME").filter(|x| x.starts_with('/')) {
        return Some(Path::new(&x).join(FOLDER));
    }
    get("HOME")
        .filter(|h| !h.trim().is_empty())
        .map(|h| Path::new(&h).join(".cache").join(FOLDER))
}

/// The size cap in bytes from [`MAX_ENV`]'s value: [`DEFAULT_MAX_GIB`] when unset or empty, Err
/// for a value that is not a whole number of GiB.
pub fn parse_max(value: Option<&str>) -> Result<u64, String> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(DEFAULT_MAX_GIB << 30),
        Some(v) => v
            .parse::<u64>()
            .ok()
            .and_then(|g| g.checked_mul(1 << 30))
            .ok_or_else(|| v.to_string()),
    }
}

/// The folder the variables name, or None with a line saying why when they are set but unusable.
/// `roots`: the package directories, which the store never lies in.
pub fn configured_dir(roots: &[PathBuf]) -> Option<PathBuf> {
    let env = |k: &str| std::env::var(k).ok();
    match parse_setting(env(ENV).as_deref(), env(DIR_ENV).as_deref(), env) {
        Setting::Off => None,
        Setting::Invalid(v) => {
            eprintln!("nativ64: {ENV}/{DIR_ENV}: {v} is not 1, off or an absolute folder: inflate store off");
            None
        }
        Setting::On(dir) if nativ64::paths::is_under_any(&dir, roots) => {
            eprintln!(
                "nativ64: {ENV}: {} is inside the game's folders, which are never written: inflate store off",
                dir.display()
            );
            None
        }
        Setting::On(dir) => Some(dir),
    }
}

/// The open-file limit from [`OPEN_ENV`]'s value: [`OPEN_LIMIT`] when unset or empty, Err for a
/// value that is not a whole number of at least [`OPEN_MIN`].
pub fn parse_open(value: Option<&str>) -> Result<usize, String> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(OPEN_LIMIT),
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= OPEN_MIN)
            .ok_or_else(|| v.to_string()),
    }
}

/// The files the store may keep open: `wanted`, lowered to a quarter of the process's open-file
/// limit `soft` (the driver and the game need the rest), never under [`OPEN_MIN`].
pub fn open_files_within(wanted: usize, soft: Option<u64>) -> usize {
    match soft {
        Some(s) => wanted.min(usize::try_from(s / 4).unwrap_or(usize::MAX)).max(OPEN_MIN),
        None => wanted,
    }
}

/// The open-file limit of the store from [`OPEN_ENV`] and the process's limit, with a line when
/// either changes it.
pub fn configured_open() -> usize {
    let wanted = parse_open(std::env::var(OPEN_ENV).ok().as_deref()).unwrap_or_else(|v| {
        eprintln!(
            "nativ64: {OPEN_ENV}={v} is not a whole number of at least {OPEN_MIN}: {OPEN_LIMIT} files"
        );
        OPEN_LIMIT
    });
    let mut rl = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
    // SAFETY: getrlimit writes one rlimit we own.
    let soft = (unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut rl) } == 0).then_some(rl.rlim_cur);
    let n = open_files_within(wanted, soft);
    if n < wanted {
        eprintln!(
            "nativ64: inflate store: keeps {n} files open, not {wanted}: the open-file limit is {}",
            soft.unwrap_or(0)
        );
    }
    n
}

/// The size cap from [`MAX_ENV`], with a line when the value is not used.
pub fn configured_max() -> u64 {
    parse_max(std::env::var(MAX_ENV).ok().as_deref()).unwrap_or_else(|v| {
        eprintln!(
            "nativ64: {MAX_ENV}={v} is not a whole number of GiB: the cap is {DEFAULT_MAX_GIB} GiB"
        );
        DEFAULT_MAX_GIB << 30
    })
}

#[cfg(not(test))]
static GLOBAL: std::sync::OnceLock<Option<Arc<Store>>> = std::sync::OnceLock::new();

/// The process's store, when the variables ask for one. Tests set theirs with [`set_for_test`].
pub fn global() -> Option<Arc<Store>> {
    #[cfg(test)]
    {
        lock(&TEST_STORE).clone()
    }
    #[cfg(not(test))]
    {
        GLOBAL
            .get_or_init(|| {
                let dir = configured_dir(super::inflate_cache::roots())?;
                let max = configured_max();
                let writer = (max > 0).then(|| WriterConfig::with_max(max));
                match Store::open(&dir, writer) {
                    Ok(s) => {
                        let s = Arc::new(s.with_open_limit(configured_open()));
                        let writes = s.start_writer();
                        if writes {
                            nativ64::before_exit::register(flush_global);
                        }
                        eprintln!(
                            "nativ64: inflate store: {} ({} MiB, cap {} GiB, up to {} files open); {}",
                            dir.display(),
                            s.disk_bytes() >> 20,
                            max >> 30,
                            s.open_limit(),
                            if writes {
                                "reads it lacks are written to it as the game plays"
                            } else {
                                "this run only reads it"
                            }
                        );
                        Some(s)
                    }
                    Err(e) => {
                        eprintln!(
                            "nativ64: inflate store: {}: {e}: inflate store off",
                            dir.display()
                        );
                        None
                    }
                }
            })
            .clone()
    }
}

/// At a clean exit: lets the writer finish its segments ([`EXIT_WAIT`] at most).
#[cfg(not(test))]
fn flush_global() {
    if let Some(Some(s)) = GLOBAL.get() {
        if !s.flush(EXIT_WAIT) {
            eprintln!("nativ64: inflate store: the writer did not finish in time: its last reads are lost");
        }
    }
}

#[cfg(test)]
static TEST_STORE: Mutex<Option<Arc<Store>>> = Mutex::new(None);

/// Sets the store [`global`] returns in tests.
#[cfg(test)]
pub fn set_for_test(store: Option<Arc<Store>>) {
    *lock(&TEST_STORE) = store;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::fd::AsRawFd;

    /// A folder of its own in the temporary directory, removed at the end.
    pub(crate) struct TempDir(pub PathBuf);

    impl TempDir {
        pub(crate) fn new(name: &str) -> TempDir {
            static N: AtomicU64 = AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "nativ64-store-{name}-{}-{}",
                std::process::id(),
                N.fetch_add(1, Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p.canonicalize().unwrap())
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A package file of zlib streams: (path, (offset, packed size) of each, plain bytes of each).
    fn package(
        dir: &Path,
        name: &str,
        salt: u8,
        count: u32,
    ) -> (PathBuf, Vec<(u64, u32)>, Vec<Vec<u8>>) {
        let path = dir.join(name);
        let (mut file, mut at, mut plain) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..count {
            let p: Vec<u8> = (0..(2000 + 1501 * i))
                .map(|k| ((k * 7 + i * 13) as u8) ^ salt)
                .collect();
            let z = miniz_oxide::deflate::compress_to_vec_zlib(&p, 6);
            // 256-byte aligned, as the title's chunks are, with filler between.
            file.resize(file.len().div_ceil(256) * 256, 0xA5);
            at.push((file.len() as u64, z.len() as u32));
            file.extend_from_slice(&z);
            plain.push(p);
        }
        std::fs::write(&path, &file).unwrap();
        (path, at, plain)
    }

    fn key(f: &File, at: (u64, u32), cap: u32) -> Key {
        super::super::inflate_cache::key_of(f.as_raw_fd(), at.0, at.1, cap).unwrap()
    }

    /// What the run's miss path writes for a read: the inflated bytes, or None for a failure.
    fn miss(f: &File, at: (u64, u32), cap: u32) -> Option<Vec<u8>> {
        let mut src = vec![0u8; at.1 as usize];
        f.read_exact_at(&mut src, at.0).ok()?;
        let mut out = vec![0u8; cap as usize];
        let n = super::super::inflate(&src, &mut out).ok()?;
        out.truncate(n);
        Some(out)
    }

    fn cfg() -> WriterConfig {
        WriterConfig {
            free: Box::new(|_| None),
            compact_idle: Duration::from_secs(3600),
            ..WriterConfig::with_max(u64::MAX)
        }
    }

    fn writing(dir: &Path, c: WriterConfig) -> Arc<Store> {
        let s = Arc::new(Store::open(dir, Some(c)).unwrap());
        assert!(s.start_writer());
        s
    }

    fn reading(dir: &Path) -> Store {
        Store::open(dir, None).unwrap()
    }

    /// Offers every read of `reads` as the run's miss path would, and returns (key, bytes).
    fn offer_all(s: &Store, f: &File, reads: &[((u64, u32), u32)]) -> Vec<(Key, Option<Vec<u8>>)> {
        reads
            .iter()
            .map(|&(at, cap)| {
                let k = key(f, at, cap);
                let m = miss(f, at, cap);
                assert!(s.get(&k).is_none());
                if let Some(d) = &m {
                    s.offer(f.as_raw_fd(), &k, &Arc::from(&d[..]));
                }
                (k, m)
            })
            .collect()
    }

    fn files(dir: &Path, ext: &str) -> Vec<PathBuf> {
        let mut v: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_str().unwrap().ends_with(ext))
            .collect();
        v.sort();
        v
    }

    fn wait_until(what: &str, mut f: impl FnMut() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !f() {
            assert!(Instant::now() < end, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn write_behind_hits_give_exactly_what_a_miss_gives_and_a_clean_exit_writes_them() {
        let game = TempDir::new("wb-game");
        let store = TempDir::new("wb-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 3, 5);
        let f = File::open(&path).unwrap();
        // Exact and roomy destinations; one read that runs past the stream's end.
        let mut reads = vec![];
        for (i, &a) in at.iter().enumerate() {
            reads.push((a, plain[i].len() as u32));
            reads.push((a, plain[i].len() as u32 + 4096));
        }
        reads.push(((at[1].0, at[1].1 + 300), plain[1].len() as u32));
        // A long flush time: only the clean exit finishes the segment.
        let s = writing(
            &store.0,
            WriterConfig {
                flush_after: Duration::from_secs(3600),
                ..cfg()
            },
        );
        let offered = offer_all(&s, &f, &reads);
        wait_until("the queue to drain", || {
            s.writer
                .as_ref()
                .map(|w| lock(&w.q).jobs.is_empty())
                .unwrap()
        });
        assert!(
            files(&store.0, ".seg").is_empty(),
            "nothing finished before the exit"
        );
        assert!(
            s.flush(Duration::from_secs(10)),
            "the exit flush ends the writer"
        );
        assert_eq!(s.written_dropped(), (11, 0));
        assert!(files(&store.0, ".seg.tmp").is_empty());
        // The same run's lookups and the next run's both serve the exact bytes.
        let next = reading(&store.0);
        for (k, m) in &offered {
            assert_eq!(s.get(k).map(|d| d.to_vec()), *m);
            assert_eq!(next.get(k).map(|d| d.to_vec()), *m);
        }
        assert!(s.summary().contains("written 11"), "{}", s.summary());
    }

    /// Issue 50: a reboot can give the game's filesystem another st_dev (btrfs subvolumes). The
    /// store must still serve, and a 1.8.0 store (st_dev in each segment) is kept, not removed.
    #[test]
    fn a_new_device_number_keeps_the_store_and_1_8_0_segments_move_to_the_new_identity() {
        let game = TempDir::new("dev-game");
        let store = TempDir::new("dev-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 5, 3);
        let (changed, at2, plain2) = package(&game.0, "b.ttpf", 6, 2);
        let f = File::open(&path).unwrap();
        let g = File::open(&changed).unwrap();
        let reads: Vec<_> = at.iter().zip(&plain).map(|(&a, p)| (a, p.len() as u32)).collect();
        let reads2: Vec<_> = at2.iter().zip(&plain2).map(|(&a, p)| (a, p.len() as u32)).collect();
        let s = writing(&store.0, cfg());
        let offered = offer_all(&s, &f, &reads);
        offer_all(&s, &g, &reads2);
        assert!(s.flush(Duration::from_secs(10)));
        drop(s);
        // As 1.8.0 wrote them: the boot's st_dev in each identity and its hash in the name.
        let before = files(&store.0, ".seg");
        assert_eq!(before.len(), 2);
        for seg in &before {
            set_dev(seg, 0x2e).unwrap();
        }
        assert!(files(&store.0, ".seg").iter().all(|p| !before.contains(p)));
        // b.ttpf changes while the game is off: its segment is stale.
        std::fs::write(&changed, b"another version").unwrap();
        // The next run, after a reboot.
        let next = writing(&store.0, cfg());
        for (k, m) in &offered {
            assert_eq!(next.get(k).map(|d| d.to_vec()), *m);
        }
        wait_until("the stale segment to go", || files(&store.0, ".seg").len() == 1);
        let kept = read_segment(&files(&store.0, ".seg")[0]).unwrap();
        assert_eq!((kept.id.dev, kept.source.clone()), (0, path.clone()));
        assert!(next.flush(Duration::from_secs(10)));
    }

    #[test]
    fn a_full_queue_drops_without_waiting_and_a_later_miss_queues_again() {
        let game = TempDir::new("full-game");
        let store = TempDir::new("full-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 4, 3);
        let f = File::open(&path).unwrap();
        // No writer thread yet: nothing drains the queue.
        let s = Arc::new(
            Store::open(
                &store.0,
                Some(WriterConfig {
                    queue_limit: plain[1].len() as u64 + 10,
                    ..cfg()
                }),
            )
            .unwrap(),
        );
        let reads: Vec<_> = at
            .iter()
            .zip(&plain)
            .map(|(&a, p)| (a, p.len() as u32))
            .collect();
        let t = Instant::now();
        let offered = offer_all(&s, &f, &reads);
        assert!(t.elapsed() < Duration::from_secs(2), "offering never waits");
        assert_eq!(s.written_dropped(), (0, 2), "stream 0 fits, 1 and 2 do not");
        assert!(s.summary().contains("dropped 2"));
        // The same key is not queued twice.
        s.offer(
            f.as_raw_fd(),
            &offered[0].0,
            &Arc::from(&offered[0].1.as_ref().unwrap()[..]),
        );
        assert_eq!(lock(&s.writer.as_ref().unwrap().q).jobs.len(), 1);
        assert!(s.start_writer());
        assert!(s.flush(Duration::from_secs(10)));
        let next = reading(&store.0);
        assert_eq!(next.get(&offered[0].0).map(|d| d.to_vec()), offered[0].1);
        assert!(
            next.get(&offered[1].0).is_none(),
            "a dropped read is not stored"
        );
        drop((next, s));
        // The next run misses it and queues it again.
        let s = writing(&store.0, cfg());
        assert!(s.get(&offered[1].0).is_none());
        s.offer(
            f.as_raw_fd(),
            &offered[1].0,
            &Arc::from(&offered[1].1.as_ref().unwrap()[..]),
        );
        assert!(s.flush(Duration::from_secs(10)));
        assert_eq!(
            reading(&store.0).get(&offered[1].0).map(|d| d.to_vec()),
            offered[1].1
        );
    }

    #[test]
    fn a_finished_segment_serves_the_next_lookup_of_the_same_run() {
        let game = TempDir::new("live-game");
        let store = TempDir::new("live-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 5, 2);
        let f = File::open(&path).unwrap();
        let s = writing(
            &store.0,
            WriterConfig {
                flush_after: Duration::from_millis(50),
                ..cfg()
            },
        );
        let offered = offer_all(&s, &f, &[(at[0], plain[0].len() as u32)]);
        wait_until("the segment to serve", || s.get(&offered[0].0).is_some());
        assert_eq!(s.get(&offered[0].0).map(|d| d.to_vec()), offered[0].1);
        assert_eq!(files(&store.0, ".seg").len(), 1);
        // Size cap reached: also finished early.
        let seg_dir = TempDir::new("live-seg");
        let big = writing(
            &seg_dir.0,
            WriterConfig {
                segment_limit: 1,
                ..cfg()
            },
        );
        let o = offer_all(&big, &f, &[(at[1], plain[1].len() as u32)]);
        wait_until("the full segment to serve", || big.get(&o[0].0).is_some());
        assert!(s.flush(Duration::from_secs(10)) && big.flush(Duration::from_secs(10)));
    }

    #[test]
    fn an_unfinished_segment_is_never_served_and_the_next_writer_removes_it() {
        let game = TempDir::new("tmp-game");
        let store = TempDir::new("tmp-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 6, 2);
        let f = File::open(&path).unwrap();
        let s = writing(
            &store.0,
            WriterConfig {
                flush_after: Duration::from_secs(3600),
                ..cfg()
            },
        );
        let offered = offer_all(&s, &f, &[(at[0], plain[0].len() as u32)]);
        wait_until("the queue to drain", || {
            s.writer
                .as_ref()
                .map(|w| lock(&w.q).jobs.is_empty())
                .unwrap()
        });
        // Its bytes reach the file once the writer's buffer is out: copy what is there as a crash would.
        wait_until("the unfinished segment", || {
            files(&store.0, ".seg.tmp").len() == 1
        });
        let tmp = files(&store.0, ".seg.tmp");
        assert!(
            s.get(&offered[0].0).is_none(),
            "not visible before it is finished"
        );
        assert!(
            reading(&store.0).get(&offered[0].0).is_none(),
            "nor to another run"
        );
        // The same key is not queued again while its segment is unfinished.
        s.offer(
            f.as_raw_fd(),
            &offered[0].0,
            &Arc::from(&offered[0].1.as_ref().unwrap()[..]),
        );
        assert!(lock(&s.writer.as_ref().unwrap().q).jobs.is_empty());
        let crashed = store.0.join("crashed.seg.tmp");
        std::fs::copy(&tmp[0], &crashed).unwrap();
        assert!(s.flush(Duration::from_secs(10)));
        drop(s);
        assert!(crashed.exists());
        let next = writing(&store.0, cfg());
        assert!(next.flush(Duration::from_secs(10)));
        assert!(
            !crashed.exists(),
            "the next writer removes a crashed run's unfinished segment"
        );
        drop(next);
        // A second run while the first writes only reads.
        let first = writing(&store.0, cfg());
        let second = Store::open(&store.0, Some(cfg())).unwrap();
        assert!(!second.writes() && second.summary().ends_with("reading only"));
        assert!(first.flush(Duration::from_secs(10)));
    }

    #[test]
    fn the_lookups_keep_few_segment_files_open_and_reopen_the_rest() {
        let game = TempDir::new("open-game");
        let store = TempDir::new("open-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 9, 5);
        let f = File::open(&path).unwrap();
        let w = writing(
            &store.0,
            WriterConfig {
                segment_limit: 1,
                ..cfg()
            },
        );
        let reads: Vec<_> = at.iter().zip(&plain).map(|(&a, p)| (a, p.len() as u32)).collect();
        let offered = offer_all(&w, &f, &reads);
        assert!(w.flush(Duration::from_secs(10)));
        drop(w);
        assert_eq!(files(&store.0, ".seg").len(), 5);

        let mut r = reading(&store.0);
        r.open_limit = 2;
        for _ in 0..2 {
            for (k, d) in &offered {
                assert_eq!(r.get(k).map(|x| x.to_vec()), *d);
                assert!(lock(&r.open).len() <= 2);
            }
        }
        // A segment whose path names another file by now is not read: inflating instead.
        let first = &offered[0].0;
        let seg = {
            let loaded = r.loaded(FileId::of(first));
            let &(n, _) = loaded.map.get(&ReadKey::of(first)).unwrap();
            loaded.files[n as usize].path.clone()
        };
        let copy = seg.with_extension("copy");
        std::fs::copy(&seg, &copy).unwrap();
        std::fs::rename(&copy, &seg).unwrap();
        lock(&r.open).clear();
        assert!(r.get(first).is_none());
        assert_eq!(r.bad.load(Relaxed), 0);
        assert_eq!(r.get(&offered[1].0).map(|x| x.to_vec()), offered[1].1);
    }

    #[test]
    fn a_torn_or_damaged_entry_is_never_served() {
        let game = TempDir::new("torn-game");
        let store = TempDir::new("torn-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 7, 3);
        let f = File::open(&path).unwrap();
        let s = writing(&store.0, cfg());
        let reads: Vec<_> = at
            .iter()
            .zip(&plain)
            .map(|(&a, p)| (a, p.len() as u32))
            .collect();
        let offered = offer_all(&s, &f, &reads);
        assert!(s.flush(Duration::from_secs(10)));
        drop(s);
        let seg = files(&store.0, ".seg").pop().unwrap();
        let good = std::fs::read(&seg).unwrap();
        let k1 = offered[1].0;
        // A flipped byte in one entry's data: that entry misses, the others still hit.
        let e = read_segment(&seg)
            .unwrap()
            .entries
            .into_iter()
            .find(|e| e.read == ReadKey::of(&k1))
            .unwrap();
        let mut bad = good.clone();
        bad[e.pos as usize + 10] ^= 0x40;
        std::fs::write(&seg, &bad).unwrap();
        let r = reading(&store.0);
        assert_eq!(r.get(&k1), None, "damaged bytes are not served");
        assert_eq!(r.get(&offered[0].0).as_deref(), Some(&plain[0][..]));
        assert!(r.summary().contains("damaged 1"));
        // Cut anywhere: the segment serves nothing.
        for cut in [
            good.len() - 1,
            good.len() - TRAILER_BYTES,
            e.pos as usize + 5,
            HEADER_FIXED,
            3,
        ] {
            std::fs::write(&seg, &good[..cut]).unwrap();
            let r = reading(&store.0);
            assert!(
                offered.iter().all(|(k, _)| r.get(k).is_none()),
                "cut at {cut}"
            );
        }
        // A damaged index: the segment is skipped, and the next writer removes it.
        let mut idx = good.clone();
        let at_index = le_u64(&good, good.len() - TRAILER_BYTES) as usize;
        idx[at_index + 3] ^= 1;
        std::fs::write(&seg, &idx).unwrap();
        assert!(read_segment(&seg).is_err());
        assert!(writing(&store.0, cfg()).flush(Duration::from_secs(10)));
        assert!(!seg.exists());
    }

    #[test]
    fn a_changed_package_file_is_not_served_and_its_segments_go() {
        let game = TempDir::new("chg-game");
        let store = TempDir::new("chg-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 8, 2);
        let f = File::open(&path).unwrap();
        let s = writing(&store.0, cfg());
        let offered = offer_all(&s, &f, &[(at[0], plain[0].len() as u32)]);
        assert!(s.flush(Duration::from_secs(10)));
        drop(s);
        let k = offered[0].0;
        assert!(reading(&store.0).get(&k).is_some());
        // Same size and inode, other bytes and another modification time.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[at[0].0 as usize + 20] ^= 0xff;
        let w = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        w.write_all_at(&bytes, 0).unwrap();
        w.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(7))
            .unwrap();
        let now = key(&f, at[0], plain[0].len() as u32);
        assert_ne!(now, k);
        let r = reading(&store.0);
        assert!(r.get(&now).is_none(), "the changed file's read is a miss");
        assert_eq!(r.counts(), (0, 1));
        // The next writer removes the old segment.
        assert_eq!(files(&store.0, ".seg").len(), 1);
        assert!(writing(&store.0, cfg()).flush(Duration::from_secs(10)));
        assert!(files(&store.0, ".seg").is_empty());
    }

    #[test]
    fn the_space_guard_and_the_cap_stop_the_writes() {
        let game = TempDir::new("cap-game");
        let (path, at, plain) = package(&game.0, "a.ttpf", 9, 3);
        let f = File::open(&path).unwrap();
        let reads: Vec<_> = at
            .iter()
            .zip(&plain)
            .map(|(&a, p)| (a, p.len() as u32))
            .collect();
        // Room for the first read only.
        let store = TempDir::new("cap-store");
        let max = (plain[0].len() + ENTRY_BYTES + TRAILER_BYTES + 10) as u64;
        let s = writing(
            &store.0,
            WriterConfig {
                max_bytes: max,
                ..cfg()
            },
        );
        let offered = offer_all(&s, &f, &reads[..2]);
        wait_until("the cap", || !s.writes());
        assert!(
            s.summary()
                .ends_with("writing stopped: the store reached its size cap"),
            "{}",
            s.summary()
        );
        offer_all(&s, &f, &reads[2..]);
        assert!(s.flush(Duration::from_secs(10)));
        let r = reading(&store.0);
        assert!(r.get(&offered[0].0).is_some());
        assert!(r.get(&offered[1].0).is_none());
        assert_eq!(s.written_dropped().0, 1);
        // Less than the reserve free: nothing is written.
        let store = TempDir::new("space-store");
        let s = writing(
            &store.0,
            WriterConfig {
                free_reserve: 10 << 30,
                free: Box::new(|_| Some(10 << 30)),
                ..cfg()
            },
        );
        offer_all(&s, &f, &reads[..1]);
        wait_until("the space guard", || !s.writes());
        assert!(
            s.summary().contains("less than the reserve free"),
            "{}",
            s.summary()
        );
        assert!(s.flush(Duration::from_secs(10)));
        assert!(files(&store.0, ".seg").is_empty() && files(&store.0, ".seg.tmp").is_empty());
        // A cap of zero (the variable's 0) is a store the run reads only: Store::open without a writer.
        assert_eq!(parse_max(Some("0")), Ok(0));
    }

    #[test]
    fn an_idle_writer_merges_a_files_segments() {
        let game = TempDir::new("merge-game");
        let store = TempDir::new("merge-store");
        let (path, at, plain) = package(&game.0, "a.ttpf", 10, 6);
        let f = File::open(&path).unwrap();
        let reads: Vec<_> = at
            .iter()
            .zip(&plain)
            .map(|(&a, p)| (a, p.len() as u32))
            .collect();
        // One segment per read.
        let s = writing(
            &store.0,
            WriterConfig {
                segment_limit: 1,
                ..cfg()
            },
        );
        let offered = offer_all(&s, &f, &reads);
        assert!(s.flush(Duration::from_secs(10)));
        drop(s);
        assert_eq!(files(&store.0, ".seg").len(), 6);
        let s = writing(
            &store.0,
            WriterConfig {
                compact_at: 3,
                compact_idle: Duration::ZERO,
                ..cfg()
            },
        );
        wait_until("the merge", || files(&store.0, ".seg").len() == 1);
        for (k, m) in &offered {
            assert_eq!(
                s.get(k).map(|d| d.to_vec()),
                *m,
                "the merged segment serves this run"
            );
        }
        assert!(s.flush(Duration::from_secs(10)));
        let r = reading(&store.0);
        assert!(offered
            .iter()
            .all(|(k, m)| r.get(k).map(|d| d.to_vec()) == *m));
        assert_eq!(
            r.disk_bytes(),
            std::fs::metadata(&files(&store.0, ".seg")[0])
                .unwrap()
                .len()
        );
    }

    #[test]
    fn the_open_file_setting() {
        assert_eq!(parse_open(None), Ok(OPEN_LIMIT));
        assert_eq!(parse_open(Some(" ")), Ok(OPEN_LIMIT));
        assert_eq!(parse_open(Some("256")), Ok(256));
        assert!(parse_open(Some("4")).is_err() && parse_open(Some("lots")).is_err());
        assert_eq!(open_files_within(256, Some(1024)), 256);
        assert_eq!(open_files_within(512, Some(1024)), 256);
        assert_eq!(open_files_within(64, Some(16)), OPEN_MIN);
        assert_eq!(open_files_within(64, None), 64);
    }

    #[test]
    fn the_settings() {
        let env = |k: &str| match k {
            "HOME" => Some("/home/somebody".to_string()),
            "XDG_CACHE_HOME" => Some("/c".to_string()),
            _ => None,
        };
        let no_xdg = |k: &str| (k == "HOME").then(|| "/home/somebody".to_string());
        assert_eq!(parse_setting(None, None, env), Setting::Off);
        for off in ["", "0", "off", " 0 "] {
            assert_eq!(
                parse_setting(Some(off), Some("/x"), env),
                Setting::Off,
                "the folder alone turns nothing on"
            );
        }
        assert_eq!(
            parse_setting(Some("1"), None, env),
            Setting::On("/c/nativ64/inflated-reads".into())
        );
        assert_eq!(
            parse_setting(Some("on"), Some(""), no_xdg),
            Setting::On("/home/somebody/.cache/nativ64/inflated-reads".into())
        );
        assert_eq!(
            parse_setting(Some("1"), Some("/big/store"), env),
            Setting::On("/big/store".into())
        );
        assert_eq!(
            parse_setting(Some("/old/form"), None, env),
            Setting::On("/old/form".into())
        );
        assert_eq!(
            parse_setting(Some("1"), Some("rel"), env),
            Setting::Invalid("rel".into())
        );
        assert_eq!(
            parse_setting(Some("store"), None, env),
            Setting::Invalid("store".into())
        );
        assert_eq!(
            parse_setting(Some("1"), None, |_| None),
            Setting::Invalid("1".into())
        );
        assert_eq!(parse_max(None), Ok(200 << 30));
        assert_eq!(parse_max(Some(" ")), Ok(200 << 30));
        assert_eq!(parse_max(Some("50")), Ok(50 << 30));
        assert_eq!(parse_max(Some("1.5")), Err("1.5".into()));
        assert_eq!(
            parse_max(Some("99999999999999")),
            Err("99999999999999".into())
        );
    }
}
