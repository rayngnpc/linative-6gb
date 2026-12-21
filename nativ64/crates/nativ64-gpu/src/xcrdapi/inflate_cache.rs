//! An optional RAM cache for inflated zlib reads (`NATIV64_STORAGE_CACHE_MB=<MiB>`).
//!
//! The title drops textures and reads the same chunks again a few seconds later. A hit skips the
//! file read and the inflate.
//!
//! * Unset, `0` or an invalid value: the cache is off. Nothing is allocated and the read path is
//!   the path without a cache.
//! * A valid value is an upper bound in MiB. The memory fills during play. The least recently
//!   used entry leaves first. Nothing is allocated ahead of use.
//! * A value above half of the machine's physical memory is lowered to that half.
//! * The bound counts the bytes of each entry and an estimate of its bookkeeping (see
//!   [`ENTRY_BOOKKEEPING`]). It does not count the allocator's fragmentation or the buffers of
//!   reads that are in flight. A cgroup limit is not read.
//! * An entry larger than the bound is not stored. Room is made before an entry goes in, so the
//!   stored bytes never pass the bound.
//! * Only reads of regular files opened read-only below a package directory take part. A memory
//!   source, a failed read and a write handle never do.
//! * The key holds the file's device, inode, size, modification time and change time (both in
//!   nanoseconds), the read's offset and both sizes. A file that changes through any write
//!   changes its size, modification time or change time, so the old key misses. Not excluded: a
//!   rewrite of the same size inside one tick of the kernel's file clock, when nothing queried the
//!   file's times in between.
//! * One mutex guards the order and the byte count. It is held for a lookup, an insert and the
//!   removal of entries. The inflate, the file read and the copies of the bytes run outside it.
//!   Removed buffers are freed after the unlock.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

/// The name of the variable that sets the bound. Tests do not read it.
#[cfg(not(test))]
const ENV: &str = "NATIV64_STORAGE_CACHE_MB";

/// The bound is at most this part of the machine's physical memory (1 / divisor). The rest stays
/// for the title, the staging memory and the system.
const PHYSICAL_SHARE_DIVISOR: u64 = 2;

/// The bound in MiB that tests use for the process's cache. Tests do not read the variable, so
/// their result does not depend on the order in which they run.
#[cfg(test)]
const TEST_LIMIT_MB: u64 = 64;

/// What identifies a read's inflated bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub dev: u64,
    pub ino: u64,
    pub file_size: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
    pub offset: u64,
    pub source_size: u32,
    /// The size of the destination buffer. A smaller buffer fails a read, so it is part of the key.
    pub destination_size: u32,
}

/// Bytes of an allocation that the allocator adds to the requested size (header and rounding).
const ALLOCATOR_OVERHEAD: usize = 16;

/// Bookkeeping bytes counted for each entry. The sum has three parts.
/// * The LRU node: the key, the shared buffer's pointer and length, and two links.
/// * The shared buffer's header: the strong and the weak count.
/// * The hash map's slot: a key reference, the node pointer and a control byte. The factor 2
///   covers the map's spare slots.
///
/// The node and the buffer are two allocations, so the allocator's overhead counts twice.
const ENTRY_BOOKKEEPING: u64 = (std::mem::size_of::<Key>()
    + std::mem::size_of::<Arc<[u8]>>()
    + 2 * std::mem::size_of::<usize>()
    + 2 * std::mem::size_of::<usize>()
    + 2 * (2 * std::mem::size_of::<usize>() + 1)
    + 2 * ALLOCATOR_OVERHEAD) as u64;

struct State {
    lru: lru::LruCache<Key, Arc<[u8]>>,
    /// The cost of all entries.
    bytes: u64,
}

pub struct InflateCache {
    limit: u64,
    state: Mutex<State>,
    hits: AtomicU64,
    misses: AtomicU64,
    /// The bytes of all hits.
    hit_bytes: AtomicU64,
    /// A copy of `State::bytes` that the log reads without the lock.
    bytes: AtomicU64,
}

fn cost(data: &[u8]) -> u64 {
    data.len() as u64 + ENTRY_BOOKKEEPING
}

impl InflateCache {
    pub fn new(limit: u64) -> InflateCache {
        InflateCache {
            limit,
            state: Mutex::new(State {
                lru: lru::LruCache::unbounded(),
                bytes: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // A panic under the lock cannot leave the state half changed, so the state stays usable.
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The cached bytes of `key`, now the most recently used, or None.
    pub fn get(&self, key: &Key) -> Option<Arc<[u8]>> {
        let hit = self.lock().lru.get(key).cloned();
        match &hit {
            Some(data) => {
                self.hits.fetch_add(1, Relaxed);
                self.hit_bytes.fetch_add(data.len() as u64, Relaxed);
            }
            None => {
                self.misses.fetch_add(1, Relaxed);
            }
        }
        hit
    }

    /// Stores `data` for `key`. The least recently used entries leave first, until the new entry
    /// fits. An entry that cannot fit in the limit is not stored.
    pub fn put(&self, key: Key, data: Arc<[u8]>) {
        let c = cost(&data);
        if c > self.limit {
            return;
        }
        let mut removed = Vec::new();
        {
            let mut s = self.lock();
            if let Some(old) = s.lru.pop(&key) {
                s.bytes -= cost(&old);
                removed.push(old);
            }
            while s.bytes + c > self.limit {
                match s.lru.pop_lru() {
                    Some((_, old)) => {
                        s.bytes -= cost(&old);
                        removed.push(old);
                    }
                    None => break,
                }
            }
            s.lru.put(key, data);
            s.bytes += c;
            self.bytes.store(s.bytes, Relaxed);
        }
        drop(removed);
    }

    /// Hits and misses so far.
    pub fn counts(&self) -> (u64, u64) {
        (self.hits.load(Relaxed), self.misses.load(Relaxed))
    }

    /// The bound in bytes.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// The bytes of all hits so far.
    pub fn hit_bytes(&self) -> u64 {
        self.hit_bytes.load(Relaxed)
    }

    /// The counted bytes of all entries.
    pub fn bytes(&self) -> u64 {
        self.bytes.load(Relaxed)
    }

    /// The number of entries.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock().lru.len()
    }

    /// One line for the periodic storage log.
    pub fn summary(&self) -> String {
        let (hits, misses) = self.counts();
        format!(
            "inflate cache: {} MiB used of {} MiB, hits {hits}, misses {misses}",
            self.bytes() >> 20,
            self.limit >> 20
        )
    }
}

/// What the value of the variable asks for.
#[derive(Debug, PartialEq, Eq)]
pub enum Setting {
    Off,
    /// The text of the value, which is not a number of MiB that fits in 64 bits of bytes.
    Invalid(String),
    On {
        bytes: u64,
        lowered: bool,
    },
}

/// Reads the value of `NATIV64_STORAGE_CACHE_MB`. `physical` is the machine's physical memory in
/// bytes, when known. A bound above `physical / PHYSICAL_SHARE_DIVISOR` is lowered to it.
pub fn parse_setting(value: Option<&str>, physical: Option<u64>) -> Setting {
    let Some(value) = value.map(str::trim) else {
        return Setting::Off;
    };
    let Ok(mib) = value.parse::<u64>() else {
        return Setting::Invalid(value.to_string());
    };
    if mib == 0 {
        return Setting::Off;
    }
    let Some(bytes) = mib.checked_mul(1 << 20) else {
        return Setting::Invalid(value.to_string());
    };
    match physical.map(|p| p / PHYSICAL_SHARE_DIVISOR) {
        Some(most) if bytes > most => Setting::On {
            bytes: most,
            lowered: true,
        },
        _ => Setting::On {
            bytes,
            lowered: false,
        },
    }
}

/// The machine's physical memory in bytes.
fn physical_memory() -> Option<u64> {
    // SAFETY: `sysconf` reads a system constant.
    let (pages, size) = unsafe {
        (
            libc::sysconf(libc::_SC_PHYS_PAGES),
            libc::sysconf(libc::_SC_PAGE_SIZE),
        )
    };
    u64::try_from(pages)
        .ok()?
        .checked_mul(u64::try_from(size).ok()?)
        .filter(|&b| b > 0)
}

/// The bound in bytes that the process asks for, with one log line when the value is not used as
/// given. Tests use a fixed bound.
fn configured_limit() -> Option<u64> {
    #[cfg(test)]
    {
        Some(TEST_LIMIT_MB << 20)
    }
    #[cfg(not(test))]
    {
        match parse_setting(std::env::var(ENV).ok().as_deref(), physical_memory()) {
            Setting::Off => None,
            Setting::Invalid(v) => {
                eprintln!("nativ64: {ENV}={v} is not a number of MiB that fits: inflate cache off");
                None
            }
            Setting::On { bytes, lowered } => {
                if lowered {
                    eprintln!(
                        "nativ64: {ENV} is above half of the physical memory: lowered to {} MiB",
                        bytes >> 20
                    );
                }
                Some(bytes)
            }
        }
    }
}

/// The process's cache, when `NATIV64_STORAGE_CACHE_MB` asks for one.
pub fn global() -> Option<&'static InflateCache> {
    static CACHE: OnceLock<Option<InflateCache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let limit = configured_limit()?;
            eprintln!("nativ64: inflate cache: limit {} MiB", limit >> 20);
            Some(InflateCache::new(limit))
        })
        .as_ref()
}

/// The key of a read from the open file `fd`, when the file may be cached. The file is a regular
/// file, opened read-only, below one of `roots`.
pub fn file_key(
    fd: i32,
    roots: &[std::path::PathBuf],
    offset: u64,
    source_size: u32,
    destination_size: u32,
) -> Option<Key> {
    if !below(fd, roots) {
        return None;
    }
    key_of(fd, offset, source_size, destination_size)
}

/// The key of a read from `fd`, when `fd` is a regular file opened read-only.
pub(super) fn key_of(fd: i32, offset: u64, source_size: u32, destination_size: u32) -> Option<Key> {
    // SAFETY: both calls only query a descriptor that the caller holds open.
    unsafe {
        let mut st: libc::stat = std::mem::zeroed();
        if fd < 0 || libc::fstat(fd, &mut st) != 0 || st.st_mode & libc::S_IFMT != libc::S_IFREG {
            return None;
        }
        if libc::fcntl(fd, libc::F_GETFL) & libc::O_ACCMODE != libc::O_RDONLY {
            return None;
        }
        let ns = |s: i64, n: i64| i128::from(s) * 1_000_000_000 + i128::from(n);
        Some(Key {
            dev: st.st_dev,
            ino: st.st_ino,
            file_size: st.st_size as u64,
            mtime_ns: ns(st.st_mtime, st.st_mtime_nsec),
            ctime_ns: ns(st.st_ctime, st.st_ctime_nsec),
            offset,
            source_size,
            destination_size,
        })
    }
}

/// True when the file behind `fd` lies below one of `roots`.
fn below(fd: i32, roots: &[std::path::PathBuf]) -> bool {
    std::fs::read_link(format!("/proc/self/fd/{fd}"))
        .is_ok_and(|p| roots.iter().any(|r| p.starts_with(r)))
}

/// The directories whose files may be cached. The directories are resolved, because the link of
/// a descriptor names the resolved path. Tests use the temporary directory.
pub fn roots() -> &'static [std::path::PathBuf] {
    static ROOTS: OnceLock<Vec<std::path::PathBuf>> = OnceLock::new();
    ROOTS.get_or_init(|| {
        #[cfg(test)]
        let dirs = vec![std::env::temp_dir()];
        #[cfg(not(test))]
        let dirs = nativ64::paths::package_dirs();
        dirs.into_iter()
            .map(|d| d.canonicalize().unwrap_or(d))
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(i: u64) -> Key {
        Key {
            dev: 1,
            ino: 2,
            file_size: 3,
            mtime_ns: 4,
            ctime_ns: 5,
            offset: i,
            source_size: 6,
            destination_size: 7,
        }
    }

    #[test]
    fn eviction_keeps_the_bound_and_the_order() {
        let entry = 1000u64;
        let c = InflateCache::new(3 * (entry + ENTRY_BOOKKEEPING));
        for i in 0..3 {
            c.put(key(i), vec![i as u8; entry as usize].into());
        }
        assert!(c.get(&key(0)).is_some()); // 0 is now the most recently used
        c.put(key(3), vec![3; entry as usize].into());
        assert!(
            c.get(&key(1)).is_none(),
            "the least recently used goes first"
        );
        assert!(c.get(&key(0)).is_some() && c.get(&key(2)).is_some() && c.get(&key(3)).is_some());
        assert_eq!(c.bytes(), 3 * (entry + ENTRY_BOOKKEEPING));
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn an_entry_larger_than_the_bound_is_not_stored_and_nothing_leaves() {
        let c = InflateCache::new(10_000);
        c.put(key(1), vec![1; 100].into());
        c.put(key(2), vec![0; 10_000].into()); // with its bookkeeping, larger than the bound
        assert!(c.get(&key(2)).is_none());
        assert!(c.get(&key(1)).is_some(), "the refused entry evicts nothing");
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn a_new_value_for_a_key_replaces_the_old_one_and_the_count_stays_exact() {
        let c = InflateCache::new(10_000);
        c.put(key(1), vec![1; 100].into());
        c.put(key(1), vec![2; 300].into());
        assert_eq!(c.len(), 1);
        assert_eq!(c.bytes(), 300 + ENTRY_BOOKKEEPING);
        assert_eq!(&c.get(&key(1)).unwrap()[..3], &[2, 2, 2]);
    }

    #[test]
    fn the_stored_bytes_never_pass_the_bound() {
        let c = InflateCache::new(5_000);
        for i in 0..50 {
            c.put(key(i), vec![0; 100 + 37 * (i as usize % 7)].into());
            assert!(c.bytes() <= 5_000);
        }
    }

    #[test]
    fn the_summary_names_use_limit_hits_and_misses() {
        let c = InflateCache::new(8 << 20);
        c.put(key(1), vec![0; 2 << 20].into());
        assert!(c.get(&key(1)).is_some());
        assert!(c.get(&key(2)).is_none());
        assert_eq!(
            c.summary(),
            "inflate cache: 2 MiB used of 8 MiB, hits 1, misses 1"
        );
        assert_eq!((c.limit(), c.hit_bytes()), (8 << 20, 2 << 20), "a hit counts its bytes, a miss none");
    }

    #[test]
    fn the_setting_from_the_variable() {
        const GIB: u64 = 1 << 30;
        assert_eq!(parse_setting(None, Some(16 * GIB)), Setting::Off);
        assert_eq!(parse_setting(Some("0"), Some(16 * GIB)), Setting::Off);
        assert_eq!(parse_setting(Some(" 0 "), None), Setting::Off);
        assert_eq!(
            parse_setting(Some("abc"), None),
            Setting::Invalid("abc".into())
        );
        assert_eq!(
            parse_setting(Some(""), None),
            Setting::Invalid(String::new())
        );
        assert_eq!(
            parse_setting(Some("-5"), None),
            Setting::Invalid("-5".into())
        );
        assert_eq!(
            parse_setting(Some("1.5"), None),
            Setting::Invalid("1.5".into())
        );
        assert!(matches!(
            parse_setting(Some("18446744073709551615"), None),
            Setting::Invalid(_)
        ));
        assert_eq!(
            parse_setting(Some("4096"), Some(16 * GIB)),
            Setting::On {
                bytes: 4 * GIB,
                lowered: false
            }
        );
        assert_eq!(
            parse_setting(Some("4096"), None),
            Setting::On {
                bytes: 4 * GIB,
                lowered: false
            }
        );
        // Half of 16 GiB is the most.
        assert_eq!(
            parse_setting(Some("8192"), Some(16 * GIB)),
            Setting::On {
                bytes: 8 * GIB,
                lowered: false
            }
        );
        assert_eq!(
            parse_setting(Some("8193"), Some(16 * GIB)),
            Setting::On {
                bytes: 8 * GIB,
                lowered: true
            }
        );
        assert_eq!(
            parse_setting(Some("99999999"), Some(16 * GIB)),
            Setting::On {
                bytes: 8 * GIB,
                lowered: true
            }
        );
    }

    #[test]
    fn the_machine_reports_its_memory() {
        assert!(physical_memory().is_some_and(|b| b >= 1 << 20));
    }

    #[test]
    fn many_threads_keep_the_bound() {
        let c = Arc::new(InflateCache::new(64 * 1024));
        let hs: Vec<_> = (0..8u64)
            .map(|t| {
                let c = c.clone();
                std::thread::spawn(move || {
                    for i in 0..500u64 {
                        let k = key(t * 1000 + i % 50);
                        if c.get(&k).is_none() {
                            c.put(k, vec![t as u8; 700].into());
                        }
                        assert!(c.bytes() <= 64 * 1024);
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert!(c.bytes() <= 64 * 1024);
    }

    /// A file in the temporary directory, opened read-only.
    fn open_temp(name: &str, content: &[u8]) -> (std::path::PathBuf, std::fs::File) {
        let path =
            std::env::temp_dir().join(format!("nativ64-key-{name}-{}.bin", std::process::id()));
        std::fs::write(&path, content).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        (path, file)
    }

    #[test]
    fn a_changed_file_has_another_key() {
        use std::os::fd::AsRawFd;
        let (path, file) = open_temp("changed", b"0123456789");
        let before = key_of(file.as_raw_fd(), 0, 4, 8).unwrap();
        assert_eq!(
            key_of(file.as_raw_fd(), 0, 4, 8),
            Some(before),
            "the key is stable"
        );
        // The same size and the same inode: only the modification time moves.
        let writer = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        std::io::Write::write_all(&mut &writer, b"9876543210").unwrap();
        writer
            .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(3))
            .unwrap();
        let after = key_of(file.as_raw_fd(), 0, 4, 8).unwrap();
        assert_eq!((after.ino, after.file_size), (before.ino, before.file_size));
        assert_ne!(after, before, "a rewrite changes the key");
        // Another size changes the key too.
        std::fs::write(&path, b"short").unwrap();
        assert_ne!(
            key_of(file.as_raw_fd(), 0, 4, 8).unwrap().file_size,
            before.file_size
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn only_regular_read_only_files_below_a_root_have_a_key() {
        use std::os::fd::AsRawFd;
        let (path, file) = open_temp("scope", b"abc");
        let here = [std::env::temp_dir().canonicalize().unwrap()];
        assert!(file_key(file.as_raw_fd(), &here, 0, 3, 3).is_some());
        assert!(file_key(
            file.as_raw_fd(),
            &[std::path::PathBuf::from("/nonexistent-root")],
            0,
            3,
            3
        )
        .is_none());
        assert!(file_key(file.as_raw_fd(), &[], 0, 3, 3).is_none());
        let rw = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        assert!(
            file_key(rw.as_raw_fd(), &here, 0, 3, 3).is_none(),
            "a write handle is not cached"
        );
        assert!(file_key(-1, &here, 0, 3, 3).is_none());
        let dir = std::fs::File::open(std::env::temp_dir()).unwrap();
        assert!(
            file_key(dir.as_raw_fd(), &here, 0, 3, 3).is_none(),
            "a directory is not a file"
        );
        std::fs::remove_file(path).unwrap();
    }
}
