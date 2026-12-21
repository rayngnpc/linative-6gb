//! `api-ms-win-core-memory`: `VirtualAlloc`/`VirtualFree`/`VirtualProtect`/`VirtualQuery` on
//! `mmap`/`mprotect`/`munmap`, with a table of every allocation the title (and `xmem.dll`, which
//! allocates through [`alloc`]) made.
//!
//! * An allocation is a reservation: one anonymous `PROT_NONE` mapping placed at a 64 KiB
//!   boundary. The table keeps, per 4 KiB page, `0` (reserved) or the committed Windows
//!   protection. Committing is `mprotect`; decommitting maps fresh `PROT_NONE` pages over the
//!   range (so a later commit reads zeros); releasing unmaps the whole allocation.
//! * An allocation made by [`alloc_counted`] (XMem's title memory) has its committed pages
//!   counted as they change ([`counted_committed`]).
//! * Errors follow Windows: `ERROR_INVALID_PARAMETER` (87) for a bad size, type or protection,
//!   `ERROR_INVALID_ADDRESS` (487) for an address outside the allocation it names, or free /
//!   uncommitted memory where committed memory is required, `ERROR_NOT_ENOUGH_MEMORY` (8) when no
//!   address range is left, `ERROR_BAD_LENGTH` (24) for a short `MEMORY_BASIC_INFORMATION`,
//!   `ERROR_INVALID_HANDLE` (6) for a process other than the current one (`-1`).
//! * Memory the table does not know (the loaded images, the host's own mappings) is read from
//!   `/proc/self/maps` by `VirtualQuery`/`VirtualProtect`: reported committed and private, its
//!   protection taken from the mapping's permissions.
//!
//! shortcut: `PAGE_GUARD` is recorded and reported but not enforced; `MEM_RESET`,
//! `MEM_WRITE_WATCH`, `MEM_PHYSICAL`, large pages and placeholders are refused as invalid types;
//! `MEM_TOP_DOWN` is accepted and ignored; `VirtualAlloc` addresses start at 1 TiB, out of the way
//! of graphics memory (4 GiB to 1 TiB).

use crate::api_ms_win_core_errorhandling::set_last_error;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Mutex, MutexGuard};

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x1_0000;
pub const MEM_PRIVATE: u32 = 0x2_0000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_TOP_DOWN: u32 = 0x10_0000;
/// With `MEM_RELEASE` and a size: gives the pages back but keeps the range reserved.
pub const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
const ERROR_BAD_LENGTH: u32 = 24;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NOACCESS: u32 = 998;
const ERROR_INVALID_ADDRESS: u32 = 487;

const PAGE: usize = 4096;
const GRANULARITY: usize = 64 << 10;
/// Highest user-mode address.
const MAX_ADDRESS: usize = 0x7FFF_FFFE_FFFF;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_GUARD: u32 = 0x100;
const PAGE_NOCACHE: u32 = 0x200;
const PAGE_WRITECOMBINE: u32 = 0x400;
/// `sizeof(MEMORY_BASIC_INFORMATION)` on x64.
const MBI_SIZE: usize = 48;
/// The process handle meaning "this process".
const CURRENT_PROCESS: usize = usize::MAX;

/// Where an allocation without an address may land: the first free aligned spot in `lo..=hi`.
#[derive(Clone, Copy)]
pub struct Placement {
    pub lo: usize,
    pub hi: usize,
    pub align: usize,
}

/// Default range of `VirtualAlloc` without an address.
const DEFAULT_PLACEMENT: Placement = Placement {
    lo: 1 << 40,
    hi: MAX_ADDRESS,
    align: GRANULARITY,
};

mod tracked_range;
pub use tracked_range::{replace_range_if, track_range, TrackedRange};
/// Invalidate retained versions before replacing pages outside the reservation table.
pub fn replacing_range(at: usize, len: usize) {
    let mut t = table();
    if let Some(b) = find(&t, at) {
        tracked_range::invalidate(t.regions.get_mut(&b).unwrap(), at, len);
    }
}

struct Region {
    tracks: Vec<std::sync::Weak<tracked_range::Identity>>,
    size: usize,
    alloc_protect: u32,
    /// Per page: 0 reserved, else the committed Windows protection.
    pages: Vec<u16>,
    /// Whether its committed pages are in [`COUNTED`] ([`alloc_counted`]).
    counted: bool,
}

/// Bytes of the committed pages of the counted allocations ([`alloc_counted`]): kept as their
/// pages change, under the table's lock, so reading it costs nothing.
static COUNTED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many of `pages` are committed.
fn committed_pages(pages: &[u16]) -> usize {
    pages.iter().filter(|&&p| p != 0).count()
}

/// Takes `pages` committed pages of a counted allocation off [`COUNTED`].
fn uncount(pages: usize) {
    COUNTED.fetch_sub(pages * PAGE, std::sync::atomic::Ordering::Relaxed);
}

/// Bytes committed in the counted allocations ([`alloc_counted`]), whoever committed or
/// decommitted them (`VirtualAlloc`/`VirtualFree` of the title included): what XMem reports as
/// the title's own memory. A released allocation counts nothing from its release on, and an
/// allocation made later at its base counts only if it is counted itself.
pub fn counted_committed() -> usize {
    COUNTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The committed bytes of the counted allocation that starts exactly at `base`; `None` when
/// none starts there or it is not counted. Its cost follows the allocation's size.
pub fn counted_allocation(base: usize) -> Option<usize> {
    let t = table();
    let r = t.regions.get(&base).filter(|r| r.counted)?;
    Some(committed_pages(&r.pages) * PAGE)
}

struct Table {
    regions: BTreeMap<usize, Region>,
    /// Where the next address search of each `Placement::lo` starts.
    cursors: BTreeMap<usize, usize>,
}

fn table() -> MutexGuard<'static, Table> {
    static T: Mutex<Table> = Mutex::new(Table {
        regions: BTreeMap::new(),
        cursors: BTreeMap::new(),
    });
    T.lock().unwrap_or_else(|e| e.into_inner())
}

/// Ranges the GPU backend must forget (see [`take_gpu_changes`]).
static CHANGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// Whether anything watches [`CHANGES`]: nothing is recorded before the first `watch`.
static WATCHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Starts recording the ranges that are decommitted, released, remapped or replaced, for
/// [`take_gpu_changes`]. Idempotent; the GPU backend calls it when it is made.
pub fn watch_gpu_changes() {
    WATCHED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Records that the memory at `addr..addr + len` changed under whatever the GPU imported
/// (a no-op until [`watch_gpu_changes`]). Also used by owners of memory outside the table.
pub fn note_change(addr: usize, len: usize) {
    if len != 0 && WATCHED.load(std::sync::atomic::Ordering::Relaxed) {
        CHANGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((addr, len));
    }
}

/// The `(address, length)` ranges recorded since the last call; empty (and cheap) mostly.
pub fn take_gpu_changes() -> Vec<(usize, usize)> {
    if !WATCHED.load(std::sync::atomic::Ordering::Relaxed) {
        return Vec::new();
    }
    std::mem::take(&mut *CHANGES.lock().unwrap_or_else(|e| e.into_inner()))
}

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

/// Windows protection to host protection bits.
fn host_prot(protect: u32) -> libc::c_int {
    match protect & 0xff {
        0x02 => libc::PROT_READ,
        0x04 | 0x08 => libc::PROT_READ | libc::PROT_WRITE,
        0x10 => libc::PROT_EXEC,
        0x20 => libc::PROT_READ | libc::PROT_EXEC,
        0x40 | 0x80 => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        _ => libc::PROT_NONE,
    }
}

/// Windows protection from host permissions (`rwx`).
fn win_prot(r: bool, w: bool, x: bool) -> u32 {
    match (r, w, x) {
        (false, false, false) => PAGE_NOACCESS,
        (true, false, false) => 0x02,
        (_, true, false) => 0x04,
        (false, false, true) => 0x10,
        (true, false, true) => 0x20,
        (_, true, true) => 0x40,
    }
}

/// A protection constant: one base value, plus at most the guard/no-cache/write-combine modifiers
/// (not on `PAGE_NOACCESS`, and not several at once).
fn valid_protect(p: u32) -> bool {
    let base = p & 0xff;
    let modifiers = p & !0xff;
    if !matches!(base, 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x80) {
        return false;
    }
    if modifiers & !(PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE) != 0
        || modifiers.count_ones() > 1
    {
        return false;
    }
    !(base == PAGE_NOACCESS && modifiers != 0)
}

/// Logs a protection refused for its graphics bits (0x800-0x40000; the console takes them on
/// graphics memory), rate-limited: the first 8, then every power of two.
fn note_graphics_refusal(call: &str, protect: u32) {
    if protect & 0x7_f800 == 0 {
        return;
    }
    static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        eprintln!(
            "nativ64: {call} refused protection {protect:#x} for its graphics bits (error 87; \
             {n} such refusals)"
        );
    }
}

/// `(address, length)` of a range whose mappings this module just made or removed.
pub type MapHook = fn(usize, usize);

static MAP_HOOK: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Sets (or with `None` removes) the hook told after every mapping this module makes or removes
/// (a new allocation's reservation, a decommit or placeholder that puts fresh inaccessible pages
/// in place, a release), with its range, before the call that made it returns: for a host
/// component that keeps facts about mappings, such as which are registered with a userfaultfd
/// (a new mapping is not). Commits and protection changes keep their mappings and are not told.
/// It may run with this module's lock held: it must not call back into it.
pub fn set_map_hook(hook: Option<MapHook>) {
    MAP_HOOK.store(
        hook.map_or(std::ptr::null_mut(), |h| h as *mut ()),
        std::sync::atomic::Ordering::Release,
    );
}

/// `(address, length)` of a range a decommit just left reserved, with fresh inaccessible pages
/// in place of what was there.
pub type DecommitHook = fn(usize, usize);

static DECOMMIT_HOOK: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Sets (or with `None` removes) the hook told after every decommit that succeeded
/// (`VirtualFree(MEM_DECOMMIT)` by the title or by the host, such as XMem's unmapping of physical
/// pages, and the `MEM_PRESERVE_PLACEHOLDER` split, which gives its range fresh reserved pages
/// too), with the range decommitted, before the call returns and with this module's lock let go.
/// A later commit of the range reads zeros, and the mapping there is new: for a host component
/// that keeps facts about the bytes or the mappings of title memory. Commits are not told.
pub fn set_decommit_hook(hook: Option<DecommitHook>) {
    DECOMMIT_HOOK.store(
        hook.map_or(std::ptr::null_mut(), |h| h as *mut ()),
        std::sync::atomic::Ordering::Release,
    );
}

/// Tells the decommit hook of `[at, at + len)`.
fn decommitted(at: usize, len: usize) {
    let p = DECOMMIT_HOOK.load(std::sync::atomic::Ordering::Acquire);
    if !p.is_null() && len != 0 {
        // SAFETY: only `set_decommit_hook` stores here, and only a `DecommitHook` or null.
        unsafe { std::mem::transmute::<*mut (), DecommitHook>(p)(at, len) };
    }
}

/// Tells the map hook of `[at, at + len)`.
fn mapped(at: usize, len: usize) {
    let p = MAP_HOOK.load(std::sync::atomic::Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: only `set_map_hook` stores here, and only a `MapHook` or null.
        unsafe { std::mem::transmute::<*mut (), MapHook>(p)(at, len) };
    }
}

fn mmap_fixed_reserve(at: usize, size: usize, flags: libc::c_int) -> bool {
    // SAFETY: an anonymous mapping; MAP_FIXED_NOREPLACE never replaces an existing one, and the
    // plain MAP_FIXED callers own the range through the table.
    let p = unsafe {
        libc::mmap(
            at as *mut c_void,
            size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | flags,
            -1,
            0,
        )
    };
    if p as usize == at {
        mapped(at, size);
        return true;
    }
    if p != libc::MAP_FAILED {
        // SAFETY: undoes the mapping a kernel without MAP_FIXED_NOREPLACE put elsewhere.
        unsafe { libc::munmap(p, size) };
    }
    false
}

/// Maps `size` inaccessible bytes at the first free aligned spot of `pl` after the range cursor.
fn place(t: &mut Table, size: usize, pl: Placement) -> Option<usize> {
    let align = pl.align.max(GRANULARITY);
    let step = align;
    let mut at = align_up(
        t.cursors.get(&pl.lo).copied().unwrap_or(0).max(pl.lo),
        align,
    );
    while at.checked_add(size).is_some_and(|e| e - 1 <= pl.hi) {
        if mmap_fixed_reserve(at, size, libc::MAP_FIXED_NOREPLACE) {
            t.cursors.insert(pl.lo, align_up(at + size, GRANULARITY));
            return Some(at);
        }
        at = align_up(at + step, align);
    }
    None
}

/// The allocation containing `addr`: its base.
fn find(t: &Table, addr: usize) -> Option<usize> {
    let (&base, r) = t.regions.range(..=addr).next_back()?;
    (addr < base + r.size).then_some(base)
}

/// Allocation core shared by `VirtualAlloc` and `XMemVirtualAlloc`. `kind` holds `MEM_RESERVE`
/// and/or `MEM_COMMIT` (`MEM_TOP_DOWN` is ignored); `placement` steers an allocation without an
/// address. Returns the address, or the Windows error code.
pub fn alloc(
    base: usize,
    size: usize,
    kind: u32,
    protect: u32,
    placement: Option<Placement>,
) -> Result<usize, u32> {
    alloc_with(base, size, kind, protect, placement, false)
}

/// [`alloc`], and a new allocation it makes is counted: its committed pages are in
/// [`counted_committed`] for as long as it lives (XMem's title memory). A commit inside an
/// existing allocation is counted if that allocation is.
pub fn alloc_counted(
    base: usize,
    size: usize,
    kind: u32,
    protect: u32,
    placement: Option<Placement>,
) -> Result<usize, u32> {
    alloc_with(base, size, kind, protect, placement, true)
}

fn alloc_with(
    base: usize,
    size: usize,
    kind: u32,
    protect: u32,
    placement: Option<Placement>,
    counted: bool,
) -> Result<usize, u32> {
    let kind = kind & !MEM_TOP_DOWN;
    if kind & !(MEM_COMMIT | MEM_RESERVE) != 0 || kind == 0 || size == 0 {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if size > MAX_ADDRESS || base > MAX_ADDRESS || base.checked_add(size).is_none() {
        return Err(ERROR_INVALID_PARAMETER);
    }
    let protect = if protect == 0 && kind & MEM_COMMIT == 0 {
        PAGE_NOACCESS
    } else {
        protect
    };
    if !valid_protect(protect) {
        note_graphics_refusal("VirtualAlloc", protect);
        return Err(ERROR_INVALID_PARAMETER);
    }
    let mut t = table();
    if base != 0 && kind & MEM_RESERVE == 0 {
        // Commit inside an existing reservation.
        let start = base & !(PAGE - 1);
        let end = align_up(base + size, PAGE);
        let r = find(&t, start).ok_or(ERROR_INVALID_ADDRESS)?;
        let region = t.regions.get_mut(&r).unwrap();
        if end > r + region.size {
            return Err(ERROR_INVALID_ADDRESS);
        }
        // SAFETY: the range lies in a mapping the table owns.
        if unsafe { libc::mprotect(start as *mut c_void, end - start, host_prot(protect)) } != 0 {
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        let pages = &mut region.pages[(start - r) / PAGE..(end - r) / PAGE];
        if region.counted {
            // Only the pages not committed yet are new.
            let fresh = pages.len() - committed_pages(pages);
            COUNTED.fetch_add(fresh * PAGE, std::sync::atomic::Ordering::Relaxed);
        }
        pages.fill(protect as u16);
        return Ok(start);
    }
    let (at, len) = if base != 0 {
        let at = base & !(GRANULARITY - 1);
        (at, align_up(base + size, PAGE) - at)
    } else {
        let len = align_up(size, PAGE);
        let at = place(&mut t, len, placement.unwrap_or(DEFAULT_PLACEMENT))
            .ok_or(ERROR_NOT_ENOUGH_MEMORY)?;
        (at, len)
    };
    if base != 0 {
        let overlaps = t
            .regions
            .range(..at + len)
            .next_back()
            .is_some_and(|(&b, r)| b + r.size > at);
        if overlaps || !mmap_fixed_reserve(at, len, libc::MAP_FIXED_NOREPLACE) {
            return Err(ERROR_INVALID_ADDRESS);
        }
    }
    let mut region = Region {
        tracks: vec![],
        size: len,
        alloc_protect: protect,
        pages: vec![0; len / PAGE],
        counted,
    };
    if kind & MEM_COMMIT != 0 {
        // SAFETY: the mapping was just made.
        if unsafe { libc::mprotect(at as *mut c_void, len, host_prot(protect)) } != 0 {
            unsafe { libc::munmap(at as *mut c_void, len) };
            mapped(at, len);
            return Err(ERROR_NOT_ENOUGH_MEMORY);
        }
        region.pages.fill(protect as u16);
        if counted {
            COUNTED.fetch_add(len, std::sync::atomic::Ordering::Relaxed);
        }
    }
    t.regions.insert(at, region);
    Ok(at)
}

/// `MEM_RESERVE | MEM_REPLACE_PLACEHOLDER`: turns the placeholder `base..base+size` (an
/// allocation of exactly that size, all pages reserved) into an ordinary reservation.
pub fn replace_placeholder(base: usize, size: usize, protect: u32) -> Result<usize, u32> {
    let mut t = table();
    let r = t.regions.get_mut(&base).ok_or(ERROR_INVALID_ADDRESS)?;
    if r.size != align_up(size, PAGE) || r.pages.iter().any(|&p| p != 0) {
        return Err(ERROR_INVALID_ADDRESS);
    }
    r.alloc_protect = if valid_protect(protect) {
        protect
    } else {
        PAGE_NOACCESS
    };
    drop(t);
    note_change(base, size);
    Ok(base)
}

/// Records that `addr..addr+len` (inside one allocation) now holds memory mapped over it by the
/// caller (`protect` pages, as `MEM_COMMIT` would), so `VirtualQuery` reports it committed.
///
/// A counted allocation stops being counted ([`alloc_counted`]): the memory mapped is the
/// caller's (XMem's physical pages, counted apart), and the table keeps no mark of which pages
/// were mapped rather than committed.
// shortcut: the private pages it had committed are no longer counted either; on the console a
// title maps physical pages into placeholders and mappable reservations, which hold none.
pub fn mark_mapped(addr: usize, len: usize, protect: u32) -> Result<(), u32> {
    let mut t = table();
    let b = find(&t, addr).ok_or(ERROR_INVALID_ADDRESS)?;
    let region = t.regions.get_mut(&b).unwrap();
    let end = addr + len;
    if !addr.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) || end > b + region.size {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if region.counted {
        uncount(committed_pages(&region.pages));
        region.counted = false;
    }
    tracked_range::invalidate(region, addr, len);
    region.pages[(addr - b) / PAGE..(end - b) / PAGE].fill(protect as u16);
    drop(t);
    note_change(addr, len);
    Ok(())
}

/// Size of the allocation that starts exactly at `base`, if there is one.
pub fn allocation_size(base: usize) -> Option<usize> {
    table().regions.get(&base).map(|r| r.size)
}

/// `MEM_RELEASE`: unmaps the allocation that starts exactly at `base`.
pub fn release(base: usize) -> Result<(), u32> {
    let mut t = table();
    let mut r = t.regions.remove(&base).ok_or(ERROR_INVALID_ADDRESS)?;
    if r.counted {
        uncount(committed_pages(&r.pages));
    }
    let len = r.size;
    tracked_range::invalidate(&mut r, base, len);
    // SAFETY: the whole mapping `alloc` made.
    unsafe { libc::munmap(base as *mut c_void, r.size) };
    drop(t);
    mapped(base, r.size);
    note_change(base, r.size);
    Ok(())
}

/// `VirtualFree` core.
pub fn free(addr: usize, size: usize, kind: u32) -> Result<(), u32> {
    match kind {
        MEM_RELEASE => {
            if size != 0 {
                return Err(ERROR_INVALID_PARAMETER);
            }
            release(addr)
        }
        _ if kind == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER && size != 0 => placeholder(addr, size),
        MEM_DECOMMIT => {
            let mut t = table();
            let b = find(&t, addr).ok_or(ERROR_INVALID_ADDRESS)?;
            let (start, end) = if size == 0 {
                if addr != b {
                    return Err(ERROR_INVALID_PARAMETER);
                }
                (b, b + t.regions[&b].size)
            } else {
                let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
                (addr & !(PAGE - 1), align_up(end, PAGE))
            };
            let region = t.regions.get_mut(&b).unwrap();
            if end > b + region.size {
                return Err(ERROR_INVALID_ADDRESS);
            }
            if !mmap_fixed_reserve(start, end - start, libc::MAP_FIXED) {
                return Err(ERROR_NOT_ENOUGH_MEMORY);
            }
            let pages = &mut region.pages[(start - b) / PAGE..(end - b) / PAGE];
            if region.counted {
                uncount(committed_pages(pages));
            }
            pages.fill(0);
            tracked_range::invalidate(region, start, end - start);
            drop(t);
            note_change(start, end - start);
            decommitted(start, end - start);
            Ok(())
        }
        _ => Err(ERROR_INVALID_PARAMETER),
    }
}

/// `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER`: the range becomes an allocation of its own (a
/// placeholder: reserved pages, released later by its base) and the rest of the allocation it
/// was in is split around it.
fn placeholder(addr: usize, size: usize) -> Result<(), u32> {
    let mut t = table();
    let b = find(&t, addr).ok_or(ERROR_INVALID_ADDRESS)?;
    let end = addr.checked_add(size).ok_or(ERROR_INVALID_PARAMETER)?;
    if !addr.is_multiple_of(PAGE) || !end.is_multiple_of(PAGE) {
        return Err(ERROR_INVALID_PARAMETER);
    }
    if end > b + t.regions[&b].size {
        return Err(ERROR_INVALID_ADDRESS);
    }
    if !mmap_fixed_reserve(addr, size, libc::MAP_FIXED) {
        return Err(ERROR_NOT_ENOUGH_MEMORY);
    }
    let mut head = t.regions.remove(&b).unwrap();
    // The placeholder's pages are reserved again, and the placeholder is not counted; the head
    // and tail stay as counted as the allocation was.
    if head.counted {
        uncount(committed_pages(&head.pages[(addr - b) / PAGE..(end - b) / PAGE]));
    }
    tracked_range::invalidate(&mut head, addr, size);
    let mut tail_tracks = vec![];
    head.tracks.retain(|w| {
        if w.upgrade().is_some_and(|t| t.start >= end) {
            tail_tracks.push(w.clone());
            false
        } else {
            true
        }
    });
    let alloc_protect = head.alloc_protect;
    let counted = head.counted;
    let mut tail = head.pages.split_off((end - b) / PAGE);
    head.pages.truncate((end - b) / PAGE);
    head.pages.truncate((addr - b) / PAGE);
    if !head.pages.is_empty() {
        head.size = head.pages.len() * PAGE;
        t.regions.insert(b, head);
    }
    t.regions.insert(
        addr,
        Region {
            tracks: Vec::new(),
            size,
            alloc_protect,
            pages: vec![0; size / PAGE],
            counted: false,
        },
    );
    if !tail.is_empty() {
        t.regions.insert(
            end,
            Region {
                tracks: tail_tracks,
                size: tail.len() * PAGE,
                alloc_protect,
                pages: std::mem::take(&mut tail),
                counted,
            },
        );
    }
    drop(t);
    note_change(addr, size);
    decommitted(addr, size);
    Ok(())
}

/// The run of committed, accessible pages of an allocation of the table around `addr`:
/// `start..end` (page aligned). None when `addr` is not in an allocation of the table or its
/// page is reserved or `PAGE_NOACCESS`. What the GPU backend imports.
pub fn committed_run(addr: usize) -> Option<(usize, usize)> {
    let t = table();
    let b = find(&t, addr & !(PAGE - 1))?;
    let r = &t.regions[&b];
    let usable = |p: u16| p != 0 && p & 0xff != PAGE_NOACCESS as u16;
    let i = (addr - b) / PAGE;
    if !usable(r.pages[i]) {
        return None;
    }
    let first = r.pages[..i]
        .iter()
        .rposition(|&p| !usable(p))
        .map_or(0, |k| k + 1);
    let last = r.pages[i..]
        .iter()
        .position(|&p| !usable(p))
        .map_or(r.pages.len(), |k| i + k);
    Some((b + first * PAGE, b + last * PAGE))
}

/// Whether every page of `addr..addr + size` is committed and accessible, in one allocation of
/// the table: the cost follows the size of the range, not of the allocation (unlike
/// [`committed_run`]).
pub fn is_committed(addr: usize, size: usize) -> bool {
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    let t = table();
    let Some(b) = find(&t, addr & !(PAGE - 1)) else {
        return false;
    };
    let r = &t.regions[&b];
    let (first, last) = ((addr - b) / PAGE, (end - b).div_ceil(PAGE));
    last <= r.pages.len()
        && r.pages[first..last]
            .iter()
            .all(|&p| p != 0 && p & 0xff != PAGE_NOACCESS as u16)
}

/// One host mapping from `/proc/self/maps`: start, end, readable, writable, executable.
fn host_mapping(addr: usize) -> Option<(usize, usize, bool, bool, bool)> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines().find_map(|l| {
        let mut f = l.split_whitespace();
        let (s, e) = f.next()?.split_once('-')?;
        let (s, e) = (
            usize::from_str_radix(s, 16).ok()?,
            usize::from_str_radix(e, 16).ok()?,
        );
        let p = f.next()?.as_bytes();
        (s <= addr && addr < e).then(|| (s, e, p[0] == b'r', p[1] == b'w', p[2] == b'x'))
    })
}

/// The start of the next host mapping above `addr`, if any.
fn next_host_mapping(addr: usize) -> Option<usize> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines()
        .filter_map(|l| usize::from_str_radix(l.split('-').next()?, 16).ok())
        .filter(|&s| s > addr)
        .min()
}

/// `VirtualProtect` core: the previous protection of the first page.
pub fn protect(addr: usize, size: usize, new: u32) -> Result<u32, u32> {
    if size == 0 || !valid_protect(new) {
        note_graphics_refusal("VirtualProtect", new);
        return Err(ERROR_INVALID_PARAMETER);
    }
    let start = addr & !(PAGE - 1);
    let end = addr
        .checked_add(size)
        .map(|e| align_up(e, PAGE))
        .ok_or(ERROR_INVALID_PARAMETER)?;
    let mut t = table();
    if let Some(b) = find(&t, start) {
        let region = t.regions.get_mut(&b).unwrap();
        if end > b + region.size {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let pages = &mut region.pages[(start - b) / PAGE..(end - b) / PAGE];
        if pages.contains(&0) {
            return Err(ERROR_INVALID_ADDRESS);
        }
        // SAFETY: the range lies in a mapping the table owns.
        if unsafe { libc::mprotect(start as *mut c_void, end - start, host_prot(new)) } != 0 {
            return Err(ERROR_INVALID_ADDRESS);
        }
        let old = pages[0] as u32;
        pages.fill(new as u16);
        return Ok(old);
    }
    let (_, e, r, w, x) = host_mapping(start).ok_or(ERROR_INVALID_ADDRESS)?;
    if end > e {
        return Err(ERROR_INVALID_ADDRESS);
    }
    // SAFETY: a mapping of this process; the caller asked for the change.
    if unsafe { libc::mprotect(start as *mut c_void, end - start, host_prot(new)) } != 0 {
        return Err(ERROR_INVALID_ADDRESS);
    }
    Ok(win_prot(r, w, x))
}

/// What `VirtualQuery` reports about an address (the fields of `MEMORY_BASIC_INFORMATION`).
#[derive(Debug, PartialEq, Eq)]
pub struct Info {
    pub base: usize,
    pub allocation_base: usize,
    pub allocation_protect: u32,
    pub size: usize,
    pub state: u32,
    pub protect: u32,
    pub kind: u32,
}

/// [`query`] of memory in the allocation table only (`VirtualAlloc`, XMem): `None` for host
/// memory and free addresses.
pub fn query_table(addr: usize) -> Option<Info> {
    query_table_until(addr, usize::MAX)
}

/// [`query_table`] for a caller that looks no further than `end`: the run is counted up to
/// the page holding `end - 1` at most (one page at least), so the cost follows
/// `end - addr` rather than the size of the run.
pub fn query_table_until(addr: usize, end: usize) -> Option<Info> {
    let page = addr & !(PAGE - 1);
    if addr > MAX_ADDRESS || find(&table(), page).is_none() {
        return None;
    }
    query_until(addr, end).ok()
}

pub fn query(addr: usize) -> Result<Info, u32> {
    query_until(addr, usize::MAX)
}

/// How many entries `pages` starts with that equal its first, counting no further than `max`
/// (in blocks a compiler can vectorize).
fn run_length(pages: &[u16], max: usize) -> usize {
    const BLOCK: usize = 64;
    let pages = &pages[..pages.len().min(max)];
    let Some(&first) = pages.first() else {
        return 0;
    };
    let mut n = 0;
    for block in pages.as_chunks::<BLOCK>().0 {
        if block.iter().fold(0, |acc, &p| acc | (p ^ first)) != 0 {
            break;
        }
        n += BLOCK;
    }
    n + pages[n..].iter().take_while(|&&p| p == first).count()
}

/// [`query`], with the run of an allocation of the table counted no further than the page
/// holding `end - 1` (one page at least). Other memory is reported as by `query`.
pub fn query_until(addr: usize, end: usize) -> Result<Info, u32> {
    if addr > MAX_ADDRESS {
        return Err(ERROR_INVALID_PARAMETER);
    }
    #[cfg(feature = "foreign-memory")]
    if let Some(mut i) = FOREIGN.get().and_then(|m| (m.query)(addr)) {
        let limit = end.saturating_sub(i.base).div_ceil(PAGE).max(1) * PAGE;
        i.size = i.size.min(limit);
        return Ok(i);
    }
    let page = addr & !(PAGE - 1);
    let t = table();
    if let Some(b) = find(&t, page) {
        let r = &t.regions[&b];
        let i = (page - b) / PAGE;
        let first = r.pages[i];
        let max = end.saturating_sub(page).div_ceil(PAGE).max(1);
        let run = run_length(&r.pages[i..], max);
        return Ok(Info {
            base: page,
            allocation_base: b,
            allocation_protect: r.alloc_protect,
            size: run * PAGE,
            state: if first == 0 { MEM_RESERVE } else { MEM_COMMIT },
            protect: first as u32,
            kind: MEM_PRIVATE,
        });
    }
    // Free as far as the next allocation of the table or mapping of the host.
    let next_table = t.regions.range(page..).next().map(|(&b, _)| b);
    let next_host = next_host_mapping(page);
    drop(t);
    if let Some((s, e, r, w, x)) = host_mapping(page) {
        return Ok(Info {
            base: page,
            allocation_base: s,
            allocation_protect: win_prot(r, w, x),
            size: e - page,
            state: MEM_COMMIT,
            protect: win_prot(r, w, x),
            kind: MEM_PRIVATE,
        });
    }
    let end = [next_table, next_host, Some(MAX_ADDRESS + 1)]
        .into_iter()
        .flatten()
        .min()
        .unwrap();
    Ok(Info {
        base: page,
        allocation_base: 0,
        allocation_protect: 0,
        size: end - page,
        state: MEM_FREE,
        protect: PAGE_NOACCESS,
        kind: 0,
    })
}

fn current(process: usize) -> bool {
    if process == CURRENT_PROCESS {
        true
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        false
    }
}

fn fail(e: u32) -> i32 {
    set_last_error(e);
    0
}

unsafe fn virtual_alloc(addr: usize, size: usize, kind: u32, protect: u32) -> *mut c_void {
    protected(addr, size, protect, false);
    match alloc(addr, size, kind, protect, None) {
        Ok(a) => {
            protected(a, size, protect, true);
            a as *mut c_void
        }
        Err(e) => {
            set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// `(address, size, protection, done)` of a title's `VirtualAlloc` / `VirtualAllocEx` or
/// `VirtualProtect` / `VirtualProtectEx`: with `done` false before the call (the address as
/// given, 0 for an allocation anywhere), with `done` true after one that succeeded (the start
/// it returned, or was given), the size and protection as asked.
pub type ProtectHook = fn(usize, usize, u32, bool);

static PROTECT_HOOK: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Sets (or with `None` removes) the hook told before every `VirtualAlloc`, `VirtualAllocEx`,
/// `VirtualProtect` and `VirtualProtectEx` of this process the title calls, and after each one
/// that succeeds, with the protection it asked for, with this module's lock let go: for a host
/// component that keeps facts about the protection of title memory by address, or changes it
/// itself (and must put its own pages right before the title's change). Not told of
/// allocations made by the host itself (`alloc`, `protect`; XMem's have its page observer).
pub fn set_protect_hook(hook: Option<ProtectHook>) {
    PROTECT_HOOK.store(
        hook.map_or(std::ptr::null_mut(), |h| h as *mut ()),
        std::sync::atomic::Ordering::Release,
    );
}

/// Tells the protect hook of `[at, at + len)` asked with `protect`, before the call or after it.
fn protected(at: usize, len: usize, protect: u32, done: bool) {
    let p = PROTECT_HOOK.load(std::sync::atomic::Ordering::Acquire);
    if !p.is_null() {
        // SAFETY: only `set_protect_hook` stores here, and only a `ProtectHook` or null.
        unsafe { std::mem::transmute::<*mut (), ProtectHook>(p)(at, len, protect, done) };
    }
}

/// `(address, size, kind)` of a title's `VirtualFree` / `VirtualFreeEx`, as asked.
pub type FreeHook = fn(usize, usize, u32);

static FREE_HOOK: std::sync::atomic::AtomicPtr<()> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// Sets (or with `None` removes) the hook told of every `VirtualFree` and `VirtualFreeEx` of
/// this process the title calls, before the memory goes (the address may be another
/// allocation's right after), with the call's arguments, whether the call then succeeds or not:
/// for a renderer that keeps facts about title memory by address. Not told of frees made by the
/// host itself (`free`, `release`; XMem's default allocator has its page observer).
pub fn set_free_hook(hook: Option<FreeHook>) {
    FREE_HOOK.store(
        hook.map_or(std::ptr::null_mut(), |h| h as *mut ()),
        std::sync::atomic::Ordering::Release,
    );
}

fn free_hook() -> Option<FreeHook> {
    let p = FREE_HOOK.load(std::sync::atomic::Ordering::Acquire);
    // SAFETY: only `set_free_hook` stores here, and only a `FreeHook` or null.
    (!p.is_null()).then(|| unsafe { std::mem::transmute::<*mut (), FreeHook>(p) })
}

/// Another memory manager's answers for the title's `VirtualFree` and `VirtualProtect` on the
/// addresses it owns (the `foreign-memory` feature): `None` is "not mine", and the call goes on
/// as usual. A refusal (`Some(Err(()))`) has set the last error itself.
#[cfg(feature = "foreign-memory")]
pub struct ForeignMemory {
    /// `(address, size, kind)` of `VirtualFree`.
    pub free: fn(usize, usize, u32) -> Option<Result<(), ()>>,
    /// `(address, size, protection)` of `VirtualProtect`: the old protection.
    pub protect: fn(usize, usize, u32) -> Option<Result<u32, ()>>,
    /// The address of `VirtualQuery` (and of every host [`query`]): what is there.
    pub query: fn(usize) -> Option<Info>,
}

#[cfg(feature = "foreign-memory")]
static FOREIGN: std::sync::OnceLock<&'static ForeignMemory> = std::sync::OnceLock::new();

/// Makes `VirtualFree` and `VirtualProtect` ask `m` first, for good (the manager's memory lives as
/// long as the process). False when another one is already set.
#[cfg(feature = "foreign-memory")]
pub fn set_foreign_memory(m: &'static ForeignMemory) -> bool {
    FOREIGN.set(m).is_ok()
}

unsafe fn virtual_free(addr: usize, size: usize, kind: u32) -> i32 {
    #[cfg(feature = "foreign-memory")]
    if let Some(r) = FOREIGN.get().and_then(|m| (m.free)(addr, size, kind)) {
        return r.is_ok() as i32;
    }
    if let Some(h) = free_hook() {
        h(addr, size, kind);
    }
    match free(addr, size, kind) {
        Ok(()) => 1,
        Err(e) => fail(e),
    }
}

unsafe fn virtual_protect(addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
    if old.is_null() {
        return fail(ERROR_NOACCESS);
    }
    #[cfg(feature = "foreign-memory")]
    if let Some(r) = FOREIGN.get().and_then(|m| (m.protect)(addr, size, new)) {
        return match r {
            Ok(o) => {
                old.write_unaligned(o);
                1
            }
            Err(()) => 0,
        };
    }
    protected(addr, size, new, false);
    match protect(addr, size, new) {
        Ok(o) => {
            old.write_unaligned(o);
            protected(addr, size, new, true);
            1
        }
        Err(e) => fail(e),
    }
}

unsafe fn virtual_query(addr: usize, out: *mut u8, length: usize) -> usize {
    if length < MBI_SIZE {
        set_last_error(ERROR_BAD_LENGTH);
        return 0;
    }
    match query(addr) {
        Ok(i) => {
            let mut b = [0u8; MBI_SIZE];
            b[0..8].copy_from_slice(&i.base.to_le_bytes());
            b[8..16].copy_from_slice(&i.allocation_base.to_le_bytes());
            b[16..20].copy_from_slice(&i.allocation_protect.to_le_bytes());
            b[24..32].copy_from_slice(&i.size.to_le_bytes());
            b[32..36].copy_from_slice(&i.state.to_le_bytes());
            b[36..40].copy_from_slice(&i.protect.to_le_bytes());
            b[40..44].copy_from_slice(&i.kind.to_le_bytes());
            std::ptr::copy_nonoverlapping(b.as_ptr(), out, MBI_SIZE);
            MBI_SIZE
        }
        Err(e) => {
            set_last_error(e);
            0
        }
    }
}

crate::win32! {
    module "api-ms-win-core-memory" => "kernel32";
    Native fn VirtualAlloc(addr: usize, size: usize, kind: u32, protect: u32) -> *mut c_void {
        virtual_alloc(addr, size, kind, protect)
    }
    Native fn VirtualAllocEx(process: usize, addr: usize, size: usize, kind: u32, protect: u32) -> *mut c_void {
        if !current(process) {
            return std::ptr::null_mut();
        }
        virtual_alloc(addr, size, kind, protect)
    }
    Native fn VirtualFree(addr: usize, size: usize, kind: u32) -> i32 {
        virtual_free(addr, size, kind)
    }
    Native fn VirtualFreeEx(process: usize, addr: usize, size: usize, kind: u32) -> i32 {
        if !current(process) {
            return 0;
        }
        virtual_free(addr, size, kind)
    }
    Native fn VirtualProtect(addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
        virtual_protect(addr, size, new, old)
    }
    Native fn VirtualProtectEx(process: usize, addr: usize, size: usize, new: u32, old: *mut u32) -> i32 {
        if !current(process) {
            return 0;
        }
        virtual_protect(addr, size, new, old)
    }
    Native fn VirtualQuery(addr: usize, out: *mut u8, length: usize) -> usize {
        virtual_query(addr, out, length)
    }
    Native fn VirtualQueryEx(process: usize, addr: usize, out: *mut u8, length: usize) -> usize {
        if !current(process) {
            return 0;
        }
        virtual_query(addr, out, length)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api_ms_win_core_errorhandling::GetLastError;

    const RW: u32 = 0x04;
    const RO: u32 = 0x02;

    fn err() -> u32 {
        unsafe { GetLastError() }
    }

    fn mbi(addr: usize) -> [u8; MBI_SIZE] {
        let mut b = [0u8; MBI_SIZE];
        assert_eq!(
            unsafe { VirtualQuery(addr, b.as_mut_ptr(), MBI_SIZE) },
            MBI_SIZE
        );
        b
    }

    fn u32_at(b: &[u8], o: usize) -> u32 {
        u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
    }

    fn usize_at(b: &[u8], o: usize) -> usize {
        usize::from_le_bytes(b[o..o + 8].try_into().unwrap())
    }

    #[test]
    fn the_free_hook_hears_the_titles_frees_before_they_happen() {
        static HEARD: std::sync::Mutex<Vec<(usize, usize, u32, bool)>> =
            std::sync::Mutex::new(Vec::new());
        fn hear(at: usize, size: usize, kind: u32) {
            // Whether the memory is still there when the hook is told.
            let there = query_table(at).is_some();
            HEARD.lock().unwrap().push((at, size, kind, there));
        }
        set_free_hook(Some(hear));
        let ours = |p: usize| {
            HEARD
                .lock()
                .unwrap()
                .iter()
                .filter(|h| h.0 >= p && h.0 < p + 0x20000)
                .copied()
                .collect::<Vec<_>>()
        };
        unsafe {
            let p = VirtualAlloc(0, 0x20000, MEM_RESERVE | MEM_COMMIT, RW) as usize;
            let q = VirtualAlloc(0, 0x1000, MEM_COMMIT, RW) as usize;
            assert!(p != 0 && q != 0);
            assert_eq!(VirtualFree(p + 0x1000, 0x1000, MEM_DECOMMIT), 1);
            assert_eq!(VirtualFreeEx(usize::MAX, p, 0, MEM_RELEASE), 1);
            // A call that fails is told too, with its arguments.
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 0);
            // The host's own frees are not.
            release(q).unwrap();
            assert!(ours(q).iter().all(|h| h.0 != q));
            assert_eq!(
                ours(p),
                [
                    (p + 0x1000, 0x1000, MEM_DECOMMIT, true),
                    (p, 0, MEM_RELEASE, true),
                    (p, 0, MEM_RELEASE, false)
                ]
            );
        }
        set_free_hook(None);
    }

    /// The decommit hook hears each decommit that succeeded (and a placeholder split), after
    /// it: the range is reserved by then. Not a release, a commit or a failed call.
    #[test]
    fn the_protect_hook_hears_the_titles_allocations_and_protections_that_succeed() {
        static HEARD: std::sync::Mutex<Vec<(usize, usize, u32, u32)>> = std::sync::Mutex::new(Vec::new());
        static BEFORE: std::sync::Mutex<Vec<(usize, usize, u32, u32)>> = std::sync::Mutex::new(Vec::new());
        fn hear(at: usize, size: usize, protect: u32, done: bool) {
            // The protection of the range's first page when the hook is told.
            let now = query_table(at).map_or(u32::MAX, |i| i.protect);
            if done { &HEARD } else { &BEFORE }.lock().unwrap().push((at, size, protect, now));
        }
        set_protect_hook(Some(hear));
        let ours = |p: usize| {
            HEARD
                .lock()
                .unwrap()
                .iter()
                .filter(|h| h.0 >= p && h.0 < p + 0x40000)
                .copied()
                .collect::<Vec<_>>()
        };
        unsafe {
            let p = VirtualAlloc(0, 0x40000, MEM_RESERVE, PAGE_NOACCESS) as usize;
            assert_ne!(p, 0);
            assert_eq!(VirtualAlloc(p + 0x1000, 0x2000, MEM_COMMIT, RW) as usize, p + 0x1000);
            let mut old = 0;
            assert_eq!(VirtualProtect(p + 0x1800, 0x100, 0x02, &mut old), 1);
            // Refused: not committed, and an invalid protection; not told.
            assert_eq!(VirtualProtect(p + 0x10000, 0x1000, RW, &mut old), 0);
            assert_eq!(VirtualProtect(p + 0x1000, 0x1000, 0x1004, &mut old), 0);
            // The host's own calls are not told.
            protect(p + 0x1000, 0x1000, RW).unwrap();
            assert_eq!(
                ours(p),
                [
                    (p, 0x40000, PAGE_NOACCESS, 0),
                    (p + 0x1000, 0x2000, RW, RW),
                    (p + 0x1800, 0x100, 0x02, 0x02),
                ]
            );
            // Before each call, refused or not, with the protection still the old one.
            let before: Vec<_> = BEFORE.lock().unwrap().iter().filter(|h| h.0 >= p && h.0 < p + 0x40000).copied().collect();
            assert_eq!(
                before,
                [
                    (p + 0x1000, 0x2000, RW, 0),
                    (p + 0x1800, 0x100, 0x02, RW),
                    (p + 0x10000, 0x1000, RW, 0),
                    (p + 0x1000, 0x1000, 0x1004, 0x02),
                ]
            );
            release(p).unwrap();
        }
        set_protect_hook(None);
    }

    #[test]
    fn the_decommit_hook_hears_decommits_after_they_happen() {
        static HEARD: std::sync::Mutex<Vec<(usize, usize, u32)>> = std::sync::Mutex::new(Vec::new());
        fn hear(at: usize, size: usize) {
            // The state of the range's first page when the hook is told.
            let state = query_table(at).map_or(0, |i| i.state);
            HEARD.lock().unwrap().push((at, size, state));
        }
        set_decommit_hook(Some(hear));
        let ours = |p: usize| {
            HEARD
                .lock()
                .unwrap()
                .iter()
                .filter(|h| h.0 >= p && h.0 < p + 0x40000)
                .copied()
                .collect::<Vec<_>>()
        };
        unsafe {
            let p = VirtualAlloc(0, 0x40000, MEM_RESERVE | MEM_COMMIT, RW) as usize;
            assert_ne!(p, 0);
            assert_eq!(VirtualFree(p + 0x1000, 0x2000, MEM_DECOMMIT), 1);
            assert_eq!(VirtualAlloc(p + 0x1000, 0x1000, MEM_COMMIT, RW) as usize, p + 0x1000);
            // Outside the allocation: fails, not told.
            assert_eq!(VirtualFree(p + 0x30000, 0x20000, MEM_DECOMMIT), 0);
            assert_eq!(free(p + 0x20000, 0x10000, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), Ok(()));
            assert_eq!(VirtualFree(p, 0, MEM_DECOMMIT), 1);
            assert_eq!(
                ours(p),
                [
                    (p + 0x1000, 0x2000, MEM_RESERVE),
                    (p + 0x20000, 0x10000, MEM_RESERVE),
                    (p, 0x20000, MEM_RESERVE)
                ]
            );
            release(p + 0x30000).unwrap();
            release(p + 0x20000).unwrap();
            release(p).unwrap();
            assert_eq!(ours(p).len(), 3, "a release is not told");
        }
        set_decommit_hook(None);
    }

    #[test]
    fn reserve_commit_decommit_release() {
        unsafe {
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE, RW) as usize;
            assert_ne!(p, 0);
            assert_eq!(p % GRANULARITY, 0);
            let b = mbi(p);
            assert_eq!(usize_at(&b, 8), p);
            assert_eq!(usize_at(&b, 24), 0x10000);
            assert_eq!(u32_at(&b, 32), MEM_RESERVE);
            assert_eq!(u32_at(&b, 36), 0);
            assert_eq!(u32_at(&b, 40), MEM_PRIVATE);
            assert_eq!(VirtualAlloc(p, 0x1000, MEM_COMMIT, RW) as usize, p);
            (p as *mut u8).write(9);
            let b = mbi(p);
            assert_eq!(
                (usize_at(&b, 24), u32_at(&b, 32), u32_at(&b, 36)),
                (0x1000, MEM_COMMIT, RW)
            );
            let b = mbi(p + 0x1000);
            assert_eq!((usize_at(&b, 24), u32_at(&b, 32)), (0xf000, MEM_RESERVE));
            // decommit forgets the contents
            assert_eq!(VirtualFree(p, 0x1000, MEM_DECOMMIT), 1);
            assert_eq!(u32_at(&mbi(p), 32), MEM_RESERVE);
            assert_eq!(VirtualAlloc(p, 0x1000, MEM_COMMIT, RW) as usize, p);
            assert_eq!((p as *const u8).read(), 0);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
            assert_eq!(u32_at(&mbi(p), 32), MEM_FREE);
        }
    }

    #[test]
    fn alloc_errors() {
        unsafe {
            assert!(VirtualAlloc(0, 0, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, 0, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT | 0x4, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT, 0).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT, RW | RO).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, 0x1000, MEM_COMMIT, PAGE_GUARD).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert!(VirtualAlloc(0, usize::MAX / 2, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            // commit outside any reservation
            assert!(VirtualAlloc(0x7000_0000_0000, 0x1000, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // commit past the end of the reservation
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE, RW) as usize;
            assert!(VirtualAlloc(p + 0xf000, 0x2000, MEM_COMMIT, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // reserving over an existing reservation
            assert!(VirtualAlloc(p, 0x1000, MEM_RESERVE, RW).is_null());
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // reserve at an address: rounded down to the granularity
            // The spot comes from a throwaway reservation: a hard-coded one can sit inside
            // what a sanitizer reserves for itself (ThreadSanitizer's shadow), where it fails.
            let spot = VirtualAlloc(0, 0x2_0000, MEM_RESERVE, RW) as usize;
            assert_eq!(VirtualFree(spot, 0, MEM_RELEASE), 1);
            let q = VirtualAlloc(spot + 0x3000, 0x1000, MEM_RESERVE | MEM_COMMIT, RW) as usize;
            assert_eq!(q, spot);
            assert_eq!(VirtualFree(q, 0, MEM_RELEASE), 1);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn free_errors() {
        unsafe {
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE | MEM_COMMIT, RW) as usize;
            assert_eq!(VirtualFree(p, 0x10000, 0), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p, 0, MEM_FREE), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE | MEM_DECOMMIT), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p, 1, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            // release needs the allocation base
            assert_eq!(VirtualFree(p + 0x1000, 0, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // decommit with size 0 needs the base too
            assert_eq!(VirtualFree(p + 0x1000, 0, MEM_DECOMMIT), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualFree(p + 0xf000, 0x2000, MEM_DECOMMIT), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(VirtualFree(p, 0x10000, MEM_DECOMMIT), 1);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
            // double release, unknown address
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            // wrong process
            assert_eq!(VirtualFreeEx(0, p, 0, MEM_RELEASE), 0);
            assert_eq!(err(), ERROR_INVALID_HANDLE);
        }
    }

    #[test]
    fn committed_runs_and_recorded_changes() {
        watch_gpu_changes();
        let a = alloc(0, 0x10000, MEM_RESERVE, 0x04, None).unwrap();
        assert_eq!(committed_run(a), None);
        alloc(a + 0x1000, 0x3000, MEM_COMMIT, 0x04, None).unwrap();
        assert_eq!(committed_run(a + 0x2000), Some((a + 0x1000, a + 0x4000)));
        assert_eq!(committed_run(a), None);
        assert_eq!(committed_run(a + 0x4000), None);
        assert!(is_committed(a + 0x1800, 0x2000));
        assert!(!is_committed(a + 0x1800, 0x2900));
        assert!(!is_committed(a, 0x1000));
        free(a + 0x2000, 0x1000, MEM_DECOMMIT).unwrap();
        assert_eq!(committed_run(a + 0x1000), Some((a + 0x1000, a + 0x2000)));
        let ch = take_gpu_changes();
        assert!(ch.contains(&(a + 0x2000, 0x1000)), "{ch:x?}");
        release(a).unwrap();
        assert!(take_gpu_changes().contains(&(a, 0x10000)));
    }

    #[test]
    fn protect_and_errors() {
        unsafe {
            let p = VirtualAlloc(0, 0x10000, MEM_RESERVE, RW) as usize;
            let mut old = 0u32;
            // not committed
            assert_eq!(VirtualProtect(p, 0x1000, RO, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(
                VirtualAlloc(p, 0x1000, MEM_COMMIT, PAGE_NOACCESS) as usize,
                p
            );
            assert_eq!(VirtualProtect(p, 0xfffc, RO, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(VirtualProtect(p, 0x1000, RO, &mut old), 1);
            assert_eq!(old, PAGE_NOACCESS);
            assert_eq!(VirtualProtect(p, 0x1000, RW, &mut old), 1);
            assert_eq!(old, RO);
            (p as *mut u8).write(1);
            assert_eq!(u32_at(&mbi(p), 36), RW);
            assert_eq!(VirtualProtect(p, 0x1000, RW, std::ptr::null_mut()), 0);
            assert_eq!(err(), ERROR_NOACCESS);
            assert_eq!(VirtualProtect(p, 0, RW, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualProtect(p, 0x1000, 0, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualProtect(0x10000, 0x1000, RW, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_ADDRESS);
            assert_eq!(VirtualProtectEx(5, p, 0x1000, RW, &mut old), 0);
            assert_eq!(err(), ERROR_INVALID_HANDLE);
            assert_eq!(VirtualFree(p, 0, MEM_RELEASE), 1);
        }
    }

    #[test]
    fn query_errors_and_host_memory() {
        unsafe {
            let mut b = [0u8; MBI_SIZE];
            assert_eq!(VirtualQuery(0x1000, b.as_mut_ptr(), MBI_SIZE - 1), 0);
            assert_eq!(err(), ERROR_BAD_LENGTH);
            assert_eq!(VirtualQuery(usize::MAX, b.as_mut_ptr(), MBI_SIZE), 0);
            assert_eq!(err(), ERROR_INVALID_PARAMETER);
            assert_eq!(VirtualQueryEx(0, 0x1000, b.as_mut_ptr(), MBI_SIZE), 0);
            assert_eq!(err(), ERROR_INVALID_HANDLE);
            // page zero is free, with its extent
            let f = mbi(0);
            assert_eq!(u32_at(&f, 32), MEM_FREE);
            assert_eq!(u32_at(&f, 36), PAGE_NOACCESS);
            // a host mapping (this test's stack) reads as committed read-write
            let x = 5u8;
            let h = mbi(&x as *const u8 as usize);
            assert_eq!(u32_at(&h, 32), MEM_COMMIT);
            assert_eq!(u32_at(&h, 36), RW);
        }
    }

    #[test]
    fn placement_and_sharing_with_xmem_style_callers() {
        let pl = Placement {
            lo: 1 << 33,
            hi: (1 << 36) - 1,
            align: 2 << 20,
        };
        let p = alloc(0, 3 << 20, MEM_RESERVE | MEM_COMMIT, RW, Some(pl)).unwrap();
        assert!((1 << 33..1 << 36).contains(&p));
        assert_eq!(p % (2 << 20), 0);
        assert_eq!(query(p).unwrap().size, 3 << 20);
        // the generic API frees it
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
        assert!(release(p).is_err());
    }

    /// The counted allocations' committed bytes follow commits, decommits, releases, the reuse of
    /// a base, placeholder splits and mapped memory; uncounted allocations add nothing. (No other
    /// test of this crate makes a counted allocation, so the total moves only with this one.)
    #[test]
    fn counted_allocations_count_their_committed_pages() {
        const SIZE: usize = 16 * GRANULARITY;
        let total = counted_committed;
        let start = total();
        // Reserved only: nothing.
        let p = alloc_counted(0, SIZE, MEM_RESERVE, RW, None).unwrap();
        assert_eq!((total() - start, counted_allocation(p)), (0, Some(0)));
        // Committed: up by what was committed; committed again: not twice.
        alloc(p + PAGE, 3 * PAGE, MEM_COMMIT, RW, None).unwrap();
        assert_eq!(total() - start, 3 * PAGE);
        alloc(p, 5 * PAGE, MEM_COMMIT, RW, None).unwrap();
        assert_eq!((total() - start, counted_allocation(p)), (5 * PAGE, Some(5 * PAGE)));
        // Through the title's VirtualAlloc too.
        assert_eq!(unsafe { VirtualAlloc(p + GRANULARITY, GRANULARITY, MEM_COMMIT, RW) } as usize, p + GRANULARITY);
        assert_eq!(total() - start, 5 * PAGE + GRANULARITY);
        // Decommitted, in part (a range half committed) and through the title's VirtualFree.
        free(p + 4 * PAGE, 2 * PAGE, MEM_DECOMMIT).unwrap();
        assert_eq!(total() - start, 4 * PAGE + GRANULARITY);
        assert_eq!(unsafe { VirtualFree(p + GRANULARITY, GRANULARITY, MEM_DECOMMIT) }, 1);
        assert_eq!(total() - start, 4 * PAGE);
        // Released: nothing left of it.
        assert_eq!(unsafe { VirtualFree(p, 0, MEM_RELEASE) }, 1);
        assert_eq!((total() - start, counted_allocation(p)), (0, None));

        // Its base taken again by an uncounted allocation: not counted, nor is its commit.
        let q = alloc(p, SIZE, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
        assert_eq!((q, total() - start, counted_allocation(q)), (p, 0, None));
        release(q).unwrap();
        // And by a counted one, committed whole at once: counted once.
        let q = alloc_counted(p, SIZE, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
        assert_eq!((q, total() - start), (p, SIZE));
        decommit_whole_then_release(q);
        assert_eq!(total() - start, 0);

        // A placeholder split off a counted allocation: its committed pages are no longer
        // counted, the placeholder is not counted, the head and tail still are.
        let p = alloc_counted(0, SIZE, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
        free(p + GRANULARITY, 2 * GRANULARITY, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER).unwrap();
        assert_eq!(total() - start, SIZE - 2 * GRANULARITY);
        assert_eq!(counted_allocation(p), Some(GRANULARITY));
        assert_eq!(counted_allocation(p + GRANULARITY), None);
        assert_eq!(counted_allocation(p + 3 * GRANULARITY), Some(SIZE - 3 * GRANULARITY));
        // The placeholder committed (as a replaced one may be): still not counted.
        replace_placeholder(p + GRANULARITY, 2 * GRANULARITY, RW).unwrap();
        alloc(p + GRANULARITY, GRANULARITY, MEM_COMMIT, RW, None).unwrap();
        assert_eq!(total() - start, SIZE - 2 * GRANULARITY);
        // The tail decommitted, then released; the head released.
        free(p + 3 * GRANULARITY, PAGE, MEM_DECOMMIT).unwrap();
        assert_eq!(total() - start, SIZE - 2 * GRANULARITY - PAGE);
        release(p + 3 * GRANULARITY).unwrap();
        assert_eq!(total() - start, GRANULARITY);
        release(p + GRANULARITY).unwrap();
        release(p).unwrap();
        assert_eq!(total() - start, 0);

        // Memory mapped into a counted allocation: it is counted no more, committed pages and
        // all, and its later decommit and release take nothing off again.
        let p = alloc_counted(0, SIZE, MEM_RESERVE, RW, None).unwrap();
        alloc(p, 2 * PAGE, MEM_COMMIT, RW, None).unwrap();
        assert_eq!(total() - start, 2 * PAGE);
        mark_mapped(p + GRANULARITY, GRANULARITY, RW).unwrap();
        assert_eq!((total() - start, counted_allocation(p)), (0, None));
        free(p, 0, MEM_DECOMMIT).unwrap();
        release(p).unwrap();
        assert_eq!(total() - start, 0);

        // An uncounted allocation adds nothing.
        let u = alloc(0, SIZE, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
        assert_eq!((total() - start, counted_allocation(u)), (0, None));
        release(u).unwrap();
    }

    /// `MEM_DECOMMIT` of a whole allocation (size 0), then its release.
    fn decommit_whole_then_release(base: usize) {
        free(base, 0, MEM_DECOMMIT).unwrap();
        assert_eq!(counted_allocation(base), Some(0));
        release(base).unwrap();
    }

    /// Timing of `query` in a 13 GiB reservation committed as one run (XMem's, all of it
    /// mapped): at the start, in the middle, and near the end. In a release build:
    /// `cargo test --release -p nativ64 --lib -- --ignored --exact api_ms_win_core_memory::tests::query_timing_in_a_large_region --nocapture`
    #[test]
    #[ignore]
    fn query_timing_in_a_large_region() {
        const SIZE: usize = 13 << 30;
        const ROUNDS: u32 = 200;
        let pl = Placement {
            lo: 1 << 32,
            hi: (1 << 40) - 1,
            align: GRANULARITY,
        };
        let p = alloc(0, SIZE, MEM_RESERVE, RW, Some(pl)).unwrap();
        mark_mapped(p, SIZE, RW).unwrap();
        for (what, at) in [
            ("start", p),
            ("middle", p + SIZE / 2),
            ("last 64 KiB", p + SIZE - GRANULARITY),
        ] {
            let start = std::time::Instant::now();
            for _ in 0..ROUNDS {
                assert_eq!(query(at).unwrap().size, p + SIZE - at);
            }
            eprintln!(
                "query timing: {what}: {:?} per call",
                start.elapsed() / ROUNDS
            );
        }
        let start = std::time::Instant::now();
        for _ in 0..ROUNDS {
            let i = query_table_until(p, p + (256 << 10)).unwrap();
            assert_eq!(i.size, 256 << 10);
        }
        eprintln!(
            "query timing: start, looking 256 KiB ahead (query_table_until): {:?} per call",
            start.elapsed() / ROUNDS
        );
        release(p).unwrap();
    }

    #[test]
    fn bounded_queries_and_runs_agree_with_query() {
        let p = alloc(0, 300 * PAGE, MEM_RESERVE, RW, None).unwrap();
        // runs of 1, 2, 63, 64, 65 and 105 pages
        let mut at = p;
        for (n, prot) in [(1, RW), (2, RO), (63, RW), (64, RO), (65, RW)] {
            assert_eq!(alloc(at, n * PAGE, MEM_COMMIT, prot, None), Ok(at));
            at += n * PAGE;
        }
        for page in (0..300).map(|k| p + k * PAGE) {
            let full = query(page).unwrap();
            let run_end = full.base + full.size;
            assert_eq!(query_table(page + 5), Some(query(page + 5).unwrap()));
            for end in [
                page,
                page + 1,
                page + PAGE,
                page + 70 * PAGE + 3,
                run_end,
                usize::MAX,
            ] {
                let i = query_until(page + 7, end).unwrap();
                let pages = end.saturating_sub(page).div_ceil(PAGE).max(1);
                let expected = full.size.min(pages * PAGE);
                assert_eq!(
                    i,
                    Info {
                        size: expected,
                        ..query(page).unwrap()
                    },
                    "at {:#x}, end {end:#x}",
                    page - p
                );
                assert_eq!(query_table_until(page, end), Some(i));
            }
        }
        assert_eq!(run_length(&[], 5), 0);
        assert_eq!(run_length(&[3; 200], 130), 130);
        assert_eq!(run_length(&[3; 200], usize::MAX), 200);
        let mut v = vec![3u16; 200];
        v[129] = 4;
        assert_eq!(run_length(&v, usize::MAX), 129);
        assert_eq!(run_length(&v[129..], usize::MAX), 1);
        assert_eq!(query_table_until(0x1000, usize::MAX), None);
        release(p).unwrap();
    }
}
