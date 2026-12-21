//! `xmem.dll`: the console's memory manager. Graphics memory is ordinary host memory here (GPU
//! addresses are CPU addresses), so XMem flags only steer where an allocation lands.
//!
//! Physical pages (`XMemAllocatePhysicalPages`, as the title calls it: `(attributes, SIZE_T
//! *count, ULONG_PTR *pages) -> BOOL`, `count` in and out, 64 KiB pages) are slots of one
//! `memfd` pool: the page "frame number" handed out is the slot index in the file, which later
//! mapping calls can `mmap` over any address. The file is sparse and grows on demand; freed
//! slots are reused. At most `MAX_PHYSICAL_PAGES` pages are outstanding. The attributes are
//! recorded by no one: all pages are the same ordinary host memory.
//!
//! A [`PageObserver`] (one per process, optional) is told when mappings change, when pool pages
//! are written through the file and when XMem allocates or frees, for a renderer that reads
//! title memory in place. Without one, nothing here behaves differently.

use nativ64::api_ms_win_core_memory::Placement;
use nativ64::console::Model;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{OnceLock, RwLock};

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
/// A reservation that is a placeholder (split and replaced later, physical pages mapped in).
const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
/// 2 MiB pages (alignment); with `PAGES_64K_BIT`, 64 KiB pages.
const PAGES_2M: u32 = 0x2000_0000;
const PAGES_64K_BIT: u32 = 0x40_0000;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// `XMemAlloc` attributes: alignment as log2 (5 bits at 24), bit 33 asks for a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
const MIB: usize = 1 << 20;
/// Host protection constants (the console adds GPU bits above 0x1ff, dropped here).
const HOST_PROTECTION: u32 = 0x1ff;
/// Our block header: the raw pointer and the size, just below the pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for 32-bit memory; else from
/// 4 GiB (kept for 32-bit requests) up to 46 down to 40 bits from the field at bit 12, or 40 bits
/// without one: the console keeps title memory there, and ray-tracing structures must be.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field as usize,
        _ => return (0x1000_0000, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// `XMemVirtualAlloc` without its log line, for Rust callers (hook code): the page observer
/// hears of it as of the title's calls ([`PageObserver::reserved`], [`PageObserver::allocated`],
/// and the on-demand pair when asked for). On failure the thread's last error is set and the
/// result is null. What it reserves is not the title's own memory ([`TitleMemory`]).
pub fn virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    reserve(base, size, kind, flags, protect, false)
}

/// [`virtual_alloc`] of the title (its `XMemVirtualAlloc`, and XMem's allocators on its behalf):
/// a new reservation that is not a placeholder is the title's own memory, its committed pages
/// counted ([`TitleMemory`]).
fn title_virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    reserve(base, size, kind, flags, protect, true)
}

fn reserve(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    title: bool,
) -> *mut c_void {
    let (lo, hi) = address_range(flags);
    let align = if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
        2 * MIB
    } else {
        64 << 10
    };
    // The allocation table lives in `nativ64` so `VirtualFree`/`VirtualQuery` see these blocks.
    let asked = protect;
    let protect = match protect & HOST_PROTECTION {
        0 => 0x01,
        p => p,
    };
    if kind & (MEM_COMMIT | MEM_RESERVE | MEM_REPLACE_PLACEHOLDER) == MEM_COMMIT && !base.is_null() {
        count_recommitted(base as usize, size);
    }
    let observer = observer();
    // A reservation at an address of our choice that the observer commits page by page as the
    // title uses it: reserved only (and so reserved, as a null base with `MEM_COMMIT` alone
    // would be).
    let on_demand = base.is_null()
        && kind & MEM_REPLACE_PLACEHOLDER == 0
        && observer.is_some_and(|o| o.commit_on_demand(kind, flags, asked));
    let host_kind = if on_demand {
        MEM_RESERVE
    } else {
        kind & (MEM_COMMIT | MEM_RESERVE)
    };
    let result = if kind & MEM_REPLACE_PLACEHOLDER != 0 {
        // Replaces a placeholder `VirtualFree(.., MEM_PRESERVE_PLACEHOLDER)` made (the memory is
        // mapped later by physical page, so the range stays reserved).
        nativ64::api_ms_win_core_memory::replace_placeholder(base as usize, size, protect)
    } else {
        let alloc = if title && kind & MEM_RESERVE_PLACEHOLDER == 0 {
            nativ64::api_ms_win_core_memory::alloc_counted
        } else {
            nativ64::api_ms_win_core_memory::alloc
        };
        alloc(
            base as usize,
            size,
            host_kind,
            protect,
            Some(Placement { lo, hi, align }),
        )
    };
    match result {
        Ok(a) => {
            if let Some(o) = observer {
                // A placeholder replaced is at the title's address too (its base is not null).
                let title_placed = !base.is_null() || kind & MEM_REPLACE_PLACEHOLDER != 0;
                o.reserved(a, size, kind, flags, asked, title_placed);
                let committed = host_kind & MEM_COMMIT != 0 && kind & MEM_REPLACE_PLACEHOLDER == 0;
                o.allocated(a, size, committed, asked);
                if on_demand {
                    o.reserved_on_demand(a, size, protect);
                }
            }
            a as *mut c_void
        }
        Err(e) => {
            nativ64::api_ms_win_core_errorhandling::set_last_error(e);
            std::ptr::null_mut()
        }
    }
}

/// Bytes `XMemVirtualAlloc(MEM_COMMIT)` was asked to commit that were committed already, since
/// the start (a renderer that watches writes must not take that commit for fresh memory).
static RECOMMITTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`RECOMMITTED`]: bytes committed again by `XMemVirtualAlloc`, since the start.
pub fn recommitted_bytes() -> u64 {
    RECOMMITTED.load(Ordering::Relaxed)
}

/// Adds the committed bytes of `[base, base + size)` (about to be committed) to [`RECOMMITTED`].
fn count_recommitted(base: usize, size: usize) {
    let end = base.saturating_add(size).next_multiple_of(PAGE_SIZE);
    let mut at = base & !(PAGE_SIZE - 1);
    let mut committed = 0;
    while at < end {
        let Some(i) = nativ64::api_ms_win_core_memory::query_table_until(at, end) else {
            break;
        };
        let run = (i.base + i.size).min(end) - at;
        if i.state == MEM_COMMIT {
            committed += run;
        }
        at += run;
    }
    if committed != 0 {
        RECOMMITTED.fetch_add(committed as u64, Ordering::Relaxed);
    }
}

/// `XMEM_WORKING_SET_STATISTICS`: 120 bytes on the console. Ours long wrote only the first
/// [`OLD_STATISTICS_SIZE`] (through the kernel pool figures) and still does unless
/// `NATIV64_XMEM_STATS_FULL=1`.
#[repr(C)]
#[derive(Default)]
pub struct WorkingSet {
    title_limit: usize,
    title_used: usize,
    tools_limit: usize,
    tools_used: usize,
    stack_used: u32,
    physical_pages: u32,
    gpu_optimal_limit: usize,
    gpu_optimal_used: usize,
    tools_gpu_optimal_limit: usize,
    tools_gpu_optimal_used: usize,
    kernel_pool_used: u32,
    kernel_pool_limit: u32,
    /// +0x50: memory DirectStorage holds (0 here).
    direct_storage_used: u32,
    /// +0x54: the frame-preserve buffer (0 here).
    frame_preserve_size: u32,
    /// +0x58: the highest `title_used` reported so far.
    title_used_peak: usize,
    /// +0x60, +0x64: page table sizes (0 here).
    gpu_page_table_size: u32,
    cpu_page_table_size: u32,
    reserved: [usize; 2],
}

/// XMem flag of a reservation that physical pages may be mapped into.
const XMEM_MAPPABLE: u64 = 0x20;
/// `XMemAllocatePhysicalPages` flag: pages in runs of 32 (2 MiB clusters).
const CLUSTERS_2M: u64 = 0x2000_0000;

/// Reservations the title made with 2 MiB pages and the mappable flag, base to size (never
/// taken out: for diagnostics only).
static MAPPABLE_2M: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Logs each new kind of title `XMemVirtualAlloc` call once (at most 64 kinds), naming what
/// ours does differently from the console: 2 MiB-page mappable reservations (the console maps
/// 2 MiB per page array entry there, ours 64 KiB), placeholders (the console's are 2 MiB
/// aligned and a replace may commit), 32-bit graphics memory (the console's range is 2-4 GiB,
/// ours starts at 256 MiB), graphics protection bits (ours drops them).
fn note_virtual_alloc(base: usize, size: usize, kind: u32, flags: u64, protect: u32, got: usize) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> =
        std::sync::Mutex::new(None);
    let two_mb = kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M;
    if two_mb && flags & XMEM_MAPPABLE != 0 && got != 0 {
        MAPPABLE_2M
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(got, size);
    }
    let key = (kind as u64) << 32 ^ (flags & 0xffff_ffff) ^ (protect as u64) << 40;
    first_of_kind(&SEEN, key, || {
        let mut notes = Vec::new();
        if two_mb && flags & XMEM_MAPPABLE != 0 {
            notes.push("2 MiB-page mappable reservation");
        }
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            notes.push("replaces a placeholder");
        }
        if kind & MEM_RESERVE_PLACEHOLDER != 0 {
            notes.push("reserves a placeholder (the console's are 2 MiB aligned)");
        }
        if flags & ADDRESS_32BIT != 0 {
            notes.push("32-bit address");
        }
        if protect & 0x7_f800 != 0 {
            notes.push("graphics protection bits dropped");
        }
        if protect & 0x600 != 0 {
            notes.push("cache bits dropped");
        }
        format!(
            "nativ64: XMemVirtualAlloc kind {kind:#x} flags {flags:#x} protect {protect:#x}, \
             first {size:#x} bytes at {base:#x}: {got:#x}{}{}",
            if notes.is_empty() { "" } else { "; " },
            notes.join(", ")
        )
    });
}

/// Logs each new kind of `XMemAllocatePhysicalPages` flags once (the cluster flag is not
/// honoured: pages are handed out without a 2 MiB grouping).
fn note_physical_attributes(attributes: u64, count: usize) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> =
        std::sync::Mutex::new(None);
    first_of_kind(&SEEN, attributes & 0xffff_ffff, || {
        format!(
            "nativ64: XMemAllocatePhysicalPages flags {attributes:#x}, first {count} pages{}",
            if attributes & CLUSTERS_2M != 0 {
                "; 2 MiB clusters asked for, not grouped by ours"
            } else {
                ""
            }
        )
    });
}

/// Counts map calls into a 2 MiB-page mappable reservation: the console maps 2 MiB per page
/// array entry there, ours 64 KiB, so such a call leaves most of the range unmapped.
fn note_map_into_2m(address: usize, n: usize, mapping: bool) {
    let inside = {
        let ranges = MAPPABLE_2M.lock().unwrap_or_else(|e| e.into_inner());
        ranges
            .range(..=address)
            .next_back()
            .is_some_and(|(&b, &len)| address < b + len)
    };
    if !inside {
        return;
    }
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let k = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    if logged(k, 8) {
        eprintln!(
            "nativ64: physical pages {} at {address:#x} in a 2 MiB-page reservation ({n} \
             entries): the console takes each entry as a 2 MiB cluster, ours as 64 KiB ({k} \
             calls)",
            if mapping { "mapped" } else { "unmapped" }
        );
    }
}

/// The bytes of [`WorkingSet`] ours wrote before the whole structure was known.
const OLD_STATISTICS_SIZE: usize = 80;
const _: () = assert!(size_of::<WorkingSet>() == 120);

/// `NATIV64_XMEM_STATS_FULL=1`: `XMemGetWorkingSetStatistics` writes the whole 120-byte
/// structure (the peak of the title's use filled in, the other new fields 0) instead of its
/// first 80 bytes, which left the title's last 40 as they were (read once).
fn full_statistics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("NATIV64_XMEM_STATS_FULL").is_ok_and(|v| v.trim() == "1");
        if on {
            eprintln!(
                "nativ64: NATIV64_XMEM_STATS_FULL=1: XMemGetWorkingSetStatistics writes all 120 \
                 bytes"
            );
        }
        on
    })
}

/// What `XMemGetWorkingSetStatistics` reports as the title's use (`title_used`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UsedFigure {
    /// The title's own memory ([`TitleMemory`]): the default.
    Title,
    /// The process's resident size, `NATIV64_XMEM_USED=process`: what ours long reported, with
    /// the host's memory in it (the GPU layers, the driver, larp, the shader caches, ours).
    Process,
}

/// The figure `NATIV64_XMEM_USED` asks for: `process`, or the title's own memory (unset,
/// `title`, or any other value).
fn used_figure_of(value: Option<&str>) -> UsedFigure {
    match value.map(str::trim) {
        Some("process") => UsedFigure::Process,
        _ => UsedFigure::Title,
    }
}

/// [`used_figure_of`] the environment, read once and said when it is not the default.
fn used_figure() -> UsedFigure {
    static FIGURE: OnceLock<UsedFigure> = OnceLock::new();
    *FIGURE.get_or_init(|| {
        let value = std::env::var("NATIV64_XMEM_USED").ok();
        let figure = used_figure_of(value.as_deref());
        match value.as_deref().map(str::trim) {
            Some("process") => eprintln!(
                "nativ64: NATIV64_XMEM_USED=process: XMemGetWorkingSetStatistics reports the \
                 process's resident size as the title's use"
            ),
            None | Some("title") => {}
            Some(other) => eprintln!(
                "nativ64: NATIV64_XMEM_USED={other:?} is not `process` or `title`: \
                 XMemGetWorkingSetStatistics reports the title's own memory"
            ),
        }
        figure
    })
}

/// The title's own memory, what `XMemGetWorkingSetStatistics` reports as its use by default
/// (the process's resident size has the host's memory in it: 27 GB against the 13.5 GB limit
/// in one of upstream larp's runs, and a title that budgets its streaming from the figure
/// believes it is far over its limit).
// shortcut: memory the title gets from the host directly (kernel32 `VirtualAlloc`, the heap
// functions, the C runtime's `malloc`) is not counted; nor are the reservations hook code makes
// through [`virtual_alloc`] (larp's pager arena), what the title's own `XMemAlloc` hooks hand
// out unless they take it from XMem, the private pages of a reservation physical pages were
// mapped into (`mark_mapped` stops counting it), or a heap block's padding and header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TitleMemory {
    /// Committed bytes of the title's `XMemVirtualAlloc` reservations and of XMem's own for its
    /// `XMemAllocDefault` blocks (placeholders not; released ones count nothing), as the
    /// allocation table keeps them (`nativ64::api_ms_win_core_memory::counted_committed`).
    reservations: usize,
    /// Bytes of the `XMemAllocDefault` blocks on the host heap ([`HEAP_BYTES`]).
    heap: usize,
    /// Bytes of the physical pages allocated and not freed (the pool's pages in use).
    physical: usize,
}

impl TitleMemory {
    /// The figures now: three reads, none of them a walk.
    fn now() -> TitleMemory {
        TitleMemory {
            reservations: nativ64::api_ms_win_core_memory::counted_committed(),
            heap: HEAP_BYTES.load(Ordering::Relaxed),
            physical: pool_read().in_use * PHYSICAL_PAGE,
        }
    }

    fn total(&self) -> usize {
        self.reservations + self.heap + self.physical
    }
}

/// The process's resident size (`/proc/self/statm`), 0 if unreadable.
fn process_resident() -> usize {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
        .unwrap_or(0)
        * PAGE_SIZE
}

/// The highest `title_used` reported to the title so far (of the figure [`used_figure`] picks).
static PEAK_USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether the `n`th event of a kind is logged: the first `first`, then every power of two.
fn logged(n: u64, first: u64) -> bool {
    n <= first || n.is_power_of_two()
}

/// Logs `line()` the first time `key` is seen, for at most 64 keys of each `seen` set.
fn first_of_kind(
    seen: &std::sync::Mutex<Option<std::collections::HashSet<u64>>>,
    key: u64,
    line: impl FnOnce() -> String,
) {
    let mut set = seen.lock().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(Default::default);
    if set.len() < 64 && set.insert(key) {
        eprintln!("{}", line());
    }
}

const PAGE_SIZE: usize = 4096;
/// Bytes handed back to the system by `XMemTransferMemory`, out of the title's memory: the run's
/// console model's (`nativ64::console`), Series X 13.5 GiB (10 GiB of it GPU-optimal), Series S
/// 7,776 MiB, all standard.
static TRANSFERRED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// What `XMemGetWorkingSetStatistics` reports for `model` with `transferred` bytes handed to
/// the system and `used` bytes in use (the peak follows it).
fn working_set(model: Model, transferred: usize, used: usize) -> WorkingSet {
    let (gpu_optimal, standard) = model.budget();
    WorkingSet {
        title_limit: gpu_optimal + standard - transferred,
        title_used: used,
        gpu_optimal_limit: gpu_optimal,
        title_used_peak: PEAK_USED.fetch_max(used, Ordering::Relaxed).max(used),
        ..Default::default()
    }
}

/// Writes `w` to the title's structure: whole, or its first [`OLD_STATISTICS_SIZE`] bytes.
///
/// # Safety
/// `out` points at a structure of the size written.
unsafe fn write_statistics(out: *mut WorkingSet, w: &WorkingSet, full: bool) {
    let len = if full {
        size_of::<WorkingSet>()
    } else {
        OLD_STATISTICS_SIZE
    };
    out.cast::<u8>()
        .copy_from_nonoverlapping((w as *const WorkingSet).cast::<u8>(), len);
}

/// The bytes handed to the system after a transfer of `size` more, or `None` when that is
/// more than `model`'s standard memory.
fn transferred_after(model: Model, transferred: usize, size: usize) -> Option<usize> {
    transferred
        .checked_add(size)
        .filter(|&t| t <= model.budget().1)
}

/// Size of a physical page of the console's allocator.
pub(crate) const PHYSICAL_PAGE: usize = 64 << 10;
/// Most pages outstanding at once (16 GiB of address space in the pool file, sparse).
const MAX_PHYSICAL_PAGES: usize = 1 << 18;

#[derive(Default)]
struct PhysicalPool {
    /// The memfd, created on first use.
    fd: Option<libc::c_int>,
    /// Pages the file spans (slots ever handed out).
    spanned: usize,
    /// How slots are handed out ([`contiguous_handout`]), fixed when the file is made.
    contiguous: bool,
    /// The old handout: freed slots, taken back last freed first.
    free: Vec<usize>,
    /// The contiguous handout: the runs of free slots, start to length (the part of the file
    /// never handed out is one of them), and the same runs as (length, start) for best fit.
    runs: std::collections::BTreeMap<usize, usize>,
    by_len: std::collections::BTreeSet<(usize, usize)>,
    /// The slot after the last one handed out: an allocation that fits there continues it.
    cursor: usize,
    in_use: usize,
    pins: std::collections::HashMap<usize, usize>,
    retired_pins: usize,
    verified:
        std::collections::HashMap<(usize, usize), nativ64::api_ms_win_core_memory::TrackedRange>,
    tracking: bool,
    retained: std::collections::HashMap<
        (usize, usize),
        (
            nativ64::api_ms_win_core_memory::TrackedRange,
            std::sync::Weak<PinnedRange>,
        ),
    >,
    /// Slots handed out and not freed.
    live: std::collections::HashSet<usize>,
    /// Reverse table: host address of each 64 KiB page that views a pool slot (filled by the map
    /// calls and `alias_pages`, cleared on remap, unmap and free).
    views: std::collections::HashMap<usize, usize>,
    /// `views` by slot: `(slot, address)` for each of its entries, so a slot's views are one
    /// range ([`views_of`]).
    viewers: std::collections::BTreeSet<(usize, usize)>,
}

mod pinned;
mod vma;
pub use pinned::{on_pin_retirement, pin_backing, track_private, PinnedRange, PrivateRange};

static POOL: OnceLock<RwLock<PhysicalPool>> = OnceLock::new();

/// The pool. Calls that change it take it for writing; storage writes and lookups share it.
fn pool() -> &'static RwLock<PhysicalPool> {
    POOL.get_or_init(Default::default)
}

/// Whether anything has used this XMem's physical page pool in this process (a runner that
/// gives XMem to another memory manager checks that this one never started).
pub fn started() -> bool {
    POOL.get().is_some()
}

fn pool_read() -> std::sync::RwLockReadGuard<'static, PhysicalPool> {
    pool().read().unwrap_or_else(|e| e.into_inner())
}

fn pool_write() -> std::sync::RwLockWriteGuard<'static, PhysicalPool> {
    pool().write().unwrap_or_else(|e| e.into_inner())
}

/// Each 64 KiB address of `[from, to)` that views a physical page now, with the page's pool
/// slot, pushed on `out` in address order. False, with nothing pushed, when the pool's lock
/// would block (a mapping call holds it, or waits for it): a caller that holds a lock of its
/// own does not wait here.
pub fn mapped_pages(from: usize, to: usize, out: &mut Vec<(usize, usize)>) -> bool {
    let p = match pool().try_read() {
        Ok(p) => p,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    if from >= to || p.views.is_empty() {
        return true;
    }
    let first = from.next_multiple_of(PHYSICAL_PAGE);
    let pages = (to - first.min(to)).div_ceil(PHYSICAL_PAGE);
    if pages <= p.views.len() {
        // A short range: look each page up.
        out.extend(
            (0..pages)
                .map(|i| first + i * PHYSICAL_PAGE)
                .filter_map(|a| p.views.get(&a).map(|&s| (a, s))),
        );
    } else {
        let start = out.len();
        out.extend(
            p.views
                .iter()
                .filter(|&(&a, _)| from <= a && a < to)
                .map(|(&a, &s)| (a, s)),
        );
        out[start..].sort_unstable();
    }
    true
}

/// The addresses that view `slot`, in address order.
fn views_of(p: &PhysicalPool, slot: usize) -> impl Iterator<Item = usize> + '_ {
    p.viewers
        .range((slot, 0)..=(slot, usize::MAX))
        .map(|&(_, address)| address)
}

/// What the pool does to title memory, for a renderer that reads it in place. Every method
/// defaults to nothing. None is called with the pool's lock held, so an observer may call
/// back into this module (and must not call one while holding a lock that a caller of this
/// module holds while mapping).
pub trait PageObserver: Sync {
    /// `ranges` (address, length) are about to show other memory: other physical pages, or
    /// fresh zeros. Opens one change, which exactly one [`remapped`](Self::remapped) on the
    /// same thread closes, even if the change fails part way. Every call of
    /// `XMemMapPhysicalPages`, `XMemMapPhysicalPagesScatter` (per address),
    /// `XMemFreePhysicalPages` (the views of the freed pages, possibly none), [`alias_pages`]
    /// and [`unmap_pages`] is one change.
    fn remapping(&self, _ranges: &[(usize, usize)]) {}
    /// The change is over. `ranges` are those of `remapping`, plus any view of a freed page
    /// made by another thread in between (a title freeing pages it maps at the same time);
    /// none if the call failed before it changed anything (an unknown page number, a source
    /// that is no physical page, an address outside a reservation).
    fn remapped(&self, _ranges: &[(usize, usize)]) {}
    /// `[at, at + len)` now views the pool file from byte `offset` on (one call per run of
    /// consecutive pages), after the `remapped` of its change.
    fn viewed(&self, _at: usize, _len: usize, _offset: u64) {}
    /// `[at, at + len)` now shows fresh zero memory of its own (an unmapped tile:
    /// [`unmap_pages`], or a view of a page `XMemFreePhysicalPages` freed), after the
    /// `remapped` of its change. Its bytes changed and no page table saw a write; the address
    /// stays readable and writable.
    fn zeroed(&self, _at: usize, _len: usize) {}
    /// Bytes were written to pool pages through the file (storage requests), not through
    /// memory, and show at `[at, at + len)`: one call per address that views them.
    fn written(&self, _at: usize, _len: usize) {}
    /// `XMemVirtualAlloc` (or XMem's own default allocator) reserved `[at, at + len)`, or
    /// committed it if `committed`. `protect` is the protection asked for, with the console's
    /// bits above the host's (0x200 uncached, 0x400 write-combined, the GPU's from 0x800), which
    /// the allocation table does not keep.
    fn allocated(&self, _at: usize, _len: usize, _committed: bool, _protect: u32) {}
    /// XMem's default allocator is about to release `[at, at + len)`.
    fn freeing(&self, _at: usize, _len: usize) {}
    /// XMem's default allocator made `[at, at + len)` (told to [`allocated`](Self::allocated)
    /// just before) a reservation of its own for one `XMemAllocDefault` block: private memory
    /// that nothing else is placed in and that no physical page is shown in, until the block's
    /// [`freeing`](Self::freeing).
    fn private_block(&self, _at: usize, _len: usize) {}
    /// [`virtual_alloc`] (the title's `XMemVirtualAlloc`, a Rust caller's, or XMem's default
    /// allocator's) made `[at, at + len)`, told just before [`allocated`](Self::allocated) and
    /// in the order of the calls. `kind`, `flags` and `protect` are as the caller passed them,
    /// the console's page bits and protection bits included. `title_placed`: the caller gave
    /// the address (a commit inside a reservation, a placeholder replaced), not the host.
    fn reserved(
        &self,
        _at: usize,
        _len: usize,
        _kind: u32,
        _flags: u64,
        _protect: u32,
        _title_placed: bool,
    ) {
    }
    /// Asked before a [`virtual_alloc`] with no address is made, with its arguments as the
    /// caller passed them: true has the range reserved and not committed, whatever `kind`
    /// asks, for the observer to commit as it is used; then
    /// [`reserved_on_demand`](Self::reserved_on_demand) follows the reservation's
    /// [`allocated`](Self::allocated).
    fn commit_on_demand(&self, _kind: u32, _flags: u64, _protect: u32) -> bool {
        false
    }
    /// `[at, at + len)` was reserved for [`commit_on_demand`](Self::commit_on_demand); its pages
    /// are to be committed with the host protection `host_protect` (the asked protection
    /// without the console's bits, or no access, 0x01, when none is left).
    fn reserved_on_demand(&self, _at: usize, _len: usize, _host_protect: u32) {}
}

static OBSERVER: OnceLock<&'static dyn PageObserver> = OnceLock::new();

/// Sets the process's page observer; false (and the first one stays) if one is set already.
pub fn set_observer(observer: &'static dyn PageObserver) -> bool {
    OBSERVER.set(observer).is_ok()
}

fn observer() -> Option<&'static dyn PageObserver> {
    OBSERVER.get().copied()
}

/// One change of mappings as the observer sees it: `remapping` when made, `remapped` and then
/// the new views and zeros when dropped. Made before the pool lock is taken and dropped after
/// it is let go (declared before the guard, so it drops after it). Records nothing without an
/// observer.
struct Change {
    observer: Option<&'static dyn PageObserver>,
    ranges: Vec<(usize, usize)>,
    views: Vec<(usize, usize, u64)>,
    zeros: Vec<(usize, usize)>,
}

impl Change {
    fn new(ranges: &[(usize, usize)]) -> Change {
        let observer = observer();
        let mut c = Change {
            observer,
            ranges: Vec::new(),
            views: Vec::new(),
            zeros: Vec::new(),
        };
        if let Some(o) = observer {
            o.remapping(ranges);
            c.ranges = ranges.to_vec();
        }
        c
    }

    /// `[at, at + len)` changed too, if no range of the change holds it already.
    fn changed(&mut self, at: usize, len: usize) {
        if self.observer.is_some()
            && !self
                .ranges
                .iter()
                .any(|&(a, l)| a <= at && at + len <= a + l)
        {
            self.ranges.push((at, len));
        }
    }

    /// `[at, at + len)` now views the pool from `offset`; joined to the previous view when it
    /// continues it in memory and in the file.
    fn view(&mut self, at: usize, len: usize, offset: u64) {
        if self.observer.is_none() {
            return;
        }
        match self.views.last_mut() {
            Some((a, l, o)) if *a + *l == at && *o + *l as u64 == offset => *l += len,
            _ => self.views.push((at, len, offset)),
        }
    }

    /// `[at, at + len)` now shows fresh zeros; joined to the previous run when it continues it.
    fn zeroed(&mut self, at: usize, len: usize) {
        if self.observer.is_none() {
            return;
        }
        match self.zeros.last_mut() {
            Some((a, l)) if *a + *l == at => *l += len,
            _ => self.zeros.push((at, len)),
        }
    }

    /// The call fails before it changed anything: `remapped` names no range. (Told as a change,
    /// an observer that watches writes would register the range again and forget its views,
    /// which takes the marks of writes made through the mapping that stays.)
    fn nothing_changed(&mut self) {
        self.ranges.clear();
        self.views.clear();
        self.zeros.clear();
    }
}

impl Drop for Change {
    fn drop(&mut self) {
        if let Some(o) = self.observer {
            o.remapped(&self.ranges);
            for &(at, len, offset) in &self.views {
                o.viewed(at, len, offset);
            }
            for &(at, len) in &self.zeros {
                o.zeroed(at, len);
            }
        }
    }
}

/// The page number the title sees for a pool slot: a count of 4 KiB frames, so a multiple of 16
/// (titles keep it shifted right by 4), and never 0 (0 means "unmap" to the scatter call).
fn page_number(slot: usize) -> usize {
    (slot + 1) * (PHYSICAL_PAGE >> 12)
}

/// The pool slot of a page number, if that page is allocated.
fn live_slot(p: &PhysicalPool, number: usize) -> Option<usize> {
    let frames = PHYSICAL_PAGE >> 12;
    (number.is_multiple_of(frames) && number >= frames)
        .then(|| number / frames - 1)
        .filter(|s| p.live.contains(s))
}

/// Write a storage request through the pool, even if the title has not mapped its pages yet.
/// The pool stays read-locked until the write finishes, so a destination cannot be freed and
/// reused under it; lookups ([`is_aliased`], [`is_pool_backed`]) and other writes go on
/// meanwhile. The cost follows the request and the views of its pages, not the whole pool.
/// Public for tests of a page observer (DirectStorage's page destinations come here).
pub fn write_pages(
    numbers: &[usize],
    mut offset: usize,
    mut data: &[u8],
) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let invalid = || Error::from(ErrorKind::InvalidInput);
    if offset >= PHYSICAL_PAGE
        || numbers.len()
            != offset
                .checked_add(data.len())
                .ok_or_else(invalid)?
                .div_ceil(PHYSICAL_PAGE)
    {
        return Err(invalid());
    }
    let p = pool_read();
    let slots: Vec<_> = numbers
        .iter()
        .map(|&n| live_slot(&p, n))
        .collect::<Option<_>>()
        .ok_or_else(invalid)?;
    let fd = p.fd.ok_or_else(invalid)?;
    // (slot, offset in it, bytes): what each slot got, for the observer.
    let mut spans = Vec::new();
    for &slot in &slots {
        let size = data.len().min(PHYSICAL_PAGE - offset);
        if observer().is_some() {
            spans.push((slot, offset, size));
        }
        let mut written = 0;
        while written < size {
            // SAFETY: fd is held by the locked pool; data is readable for this chunk.
            let n = unsafe {
                libc::pwrite(
                    fd,
                    data[written..].as_ptr().cast(),
                    size - written,
                    (slot * PHYSICAL_PAGE + offset + written) as libc::off_t,
                )
            };
            if n < 0 {
                let err = Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(ErrorKind::WriteZero.into());
            }
            written += n as usize;
        }
        data = &data[size..];
        offset = 0;
    }
    // Writes to the file are visible to all views but do not set soft-dirty bits in them: each
    // view of a written slot is noted once.
    let mut changed = slots.clone();
    changed.sort_unstable();
    changed.dedup();
    for &slot in &changed {
        for base in views_of(&p, slot) {
            nativ64::api_ms_win_core_memory::note_change(base, PHYSICAL_PAGE);
        }
    }
    let Some(o) = observer() else { return Ok(()) };
    let mut shown = Vec::new();
    for &(slot, at, len) in &spans {
        for base in views_of(&p, slot) {
            shown.push((base + at, len));
        }
    }
    drop(p);
    for (at, len) in shown {
        o.written(at, len);
    }
    Ok(())
}

/// Maps `pages` (numbers) consecutively from `address` over what is there; no pages unmaps `n`
/// pages. `address` must lie in one VirtualAlloc/XMem reservation.
fn map_physical(address: *mut c_void, n: usize, pages: *const usize) -> bool {
    let base = address as usize;
    let Some(len) = n.checked_mul(PHYSICAL_PAGE) else {
        return false;
    };
    if n == 0 || !base.is_multiple_of(PHYSICAL_PAGE) {
        return false;
    }
    let mut change = Change::new(&[(base, len)]);
    let api = nativ64::api_ms_win_core_memory::free;
    if pages.is_null() {
        let mut p = pool_write();
        forget_views(&mut p, base, n);
        drop(p);
        return api(base, len, 0x4000).is_ok();
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    let mut p = pool_write();
    let mut slots = Vec::with_capacity(n);
    for &number in numbers {
        match live_slot(&p, number) {
            Some(s) => slots.push(s),
            None => {
                change.nothing_changed();
                return false;
            }
        }
    }
    let Some(fd) = p.fd else {
        change.nothing_changed();
        return false;
    };
    // Inside one reservation, and reported committed from now on.
    let protect = view_protect(base);
    if nativ64::api_ms_win_core_memory::mark_mapped(base, len, protect).is_err() {
        change.nothing_changed();
        return false;
    }
    forget_views(&mut p, base, n);
    for (i, &s) in slots.iter().enumerate() {
        add_view(&mut p, base + i * PHYSICAL_PAGE, s);
    }
    let mut i = 0;
    while i < n {
        let run = 1 + slots[i + 1..]
            .iter()
            .zip(1..)
            .take_while(|&(s, k)| *s == slots[i] + k)
            .count();
        // SAFETY: replaces pages of a reservation the table owns with a view of the pool file.
        let m = unsafe {
            libc::mmap(
                (base + i * PHYSICAL_PAGE) as *mut c_void,
                run * PHYSICAL_PAGE,
                host_prot(protect),
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                (slots[i] * PHYSICAL_PAGE) as libc::off_t,
            )
        };
        if m == libc::MAP_FAILED {
            return false;
        }
        change.view(
            base + i * PHYSICAL_PAGE,
            run * PHYSICAL_PAGE,
            (slots[i] * PHYSICAL_PAGE) as u64,
        );
        i += run;
    }
    true
}

/// Protection a new view at `base` takes: the reservation's, or read/write. (Its run is not
/// needed: the query looks at one page.)
fn view_protect(base: usize) -> u32 {
    match nativ64::api_ms_win_core_memory::query_until(base, base + 1) {
        Ok(i) if i.allocation_protect != 0x01 && i.allocation_protect != 0 => i.allocation_protect,
        _ => 0x04,
    }
}

/// Drops the reverse-table entries of `n` pages from `base`.
fn forget_views(p: &mut PhysicalPool, base: usize, n: usize) {
    if p.tracking {
        nativ64::api_ms_win_core_memory::replacing_range(base, n * PHYSICAL_PAGE);
        p.verified
            .retain(|&(a, len), _| a >= base + n * PHYSICAL_PAGE || a + len <= base);
    }

    for i in 0..n {
        let address = base + i * PHYSICAL_PAGE;
        if let Some(s) = p.views.remove(&address) {
            p.viewers.remove(&(s, address));
        }
    }
}

/// Records that the page at `address` views `slot`.
fn add_view(p: &mut PhysicalPool, address: usize, slot: usize) {
    // a view replaced without `forget_views` first: no longer one of the old slot's
    if let Some(old) = p.views.insert(address, slot) {
        p.viewers.remove(&(old, address));
    }
    p.viewers.insert((slot, address));
}

/// Whether a physical page viewed in `start..end` is also viewed at another address (an
/// alias made by `alias_pages` or a second map): writes through the other address do not
/// show in a per-mapping write watch of this one.
pub fn is_aliased(start: usize, end: usize) -> bool {
    let p = pool_read();
    if p.viewers.is_empty() {
        return false;
    }
    let first = start & !(PHYSICAL_PAGE - 1);
    (first..end).step_by(PHYSICAL_PAGE).any(|a| {
        p.views
            .get(&a)
            .is_some_and(|&s| views_of(&p, s).nth(1).is_some())
    })
}

/// Makes the `pages` pages at `dst` a second view of the physical pages that `src` views, so
/// writes through either show in both. All or nothing: false when `dst` is misaligned, or a
/// source page is not one of our physical pages (or `dst` lies outside a reservation).
pub fn alias_pages(dst: usize, src: &[usize]) -> bool {
    let n = src.len();
    let Some(len) = n.checked_mul(PHYSICAL_PAGE) else {
        return false;
    };
    if n == 0 || !dst.is_multiple_of(PHYSICAL_PAGE) {
        return false;
    }
    let mut change = Change::new(&[(dst, len)]);
    let mut p = pool_write();
    let Some(fd) = p.fd else {
        change.nothing_changed();
        return false;
    };
    let mut slots = Vec::with_capacity(n);
    for &a in src {
        match p.views.get(&a) {
            Some(&s) if p.live.contains(&s) => slots.push(s),
            _ => {
                change.nothing_changed();
                return false;
            }
        }
    }
    let protect = view_protect(dst);
    if nativ64::api_ms_win_core_memory::mark_mapped(dst, len, protect).is_err() {
        change.nothing_changed();
        return false;
    }
    forget_views(&mut p, dst, n);
    for (i, &s) in slots.iter().enumerate() {
        // SAFETY: replaces pages of a reservation the table owns with a view of the pool file.
        let m = unsafe {
            libc::mmap(
                (dst + i * PHYSICAL_PAGE) as *mut c_void,
                PHYSICAL_PAGE,
                host_prot(protect),
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                (s * PHYSICAL_PAGE) as libc::off_t,
            )
        };
        if m == libc::MAP_FAILED {
            return false;
        }
        add_view(&mut p, dst + i * PHYSICAL_PAGE, s);
        change.view(
            dst + i * PHYSICAL_PAGE,
            PHYSICAL_PAGE,
            (s * PHYSICAL_PAGE) as u64,
        );
    }
    true
}

/// Gives `pages` pages from `dst` fresh zero memory (an unmapped tile reads zero).
pub fn unmap_pages(dst: usize, pages: usize) -> bool {
    let Some(len) = pages.checked_mul(PHYSICAL_PAGE) else {
        return false;
    };
    if pages == 0 || !dst.is_multiple_of(PHYSICAL_PAGE) {
        return false;
    }
    let mut change = Change::new(&[(dst, len)]);
    let protect = view_protect(dst);
    if nativ64::api_ms_win_core_memory::mark_mapped(dst, len, protect).is_err() {
        change.nothing_changed();
        return false;
    }
    let mut p = pool_write();
    forget_views(&mut p, dst, pages);
    // SAFETY: replaces pages of a reservation the table owns with fresh anonymous memory.
    let m = unsafe {
        libc::mmap(
            dst as *mut c_void,
            len,
            host_prot(protect),
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    if m == libc::MAP_FAILED {
        return false;
    }
    change.zeroed(dst, len);
    true
}

/// Windows protection to host protection bits (the console's extra bits dropped).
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

/// Whether `address` lies in a 64 KiB page that views the pool file (shared memory: a host
/// access, or a driver pinning it for a host-pointer import, populates every page it touches).
pub fn is_pool_backed(address: usize) -> bool {
    let p = pool_read();
    p.views.contains_key(&(address & !(PHYSICAL_PAGE - 1)))
}

/// The pool file's descriptor (once the first page was allocated) and the most bytes it spans:
/// physical page `n` (a page number from `XMemAllocatePhysicalPages`) is at byte
/// `(n / 16 - 1) * 64 KiB`, the offsets [`PageObserver::viewed`] gives. For a renderer that
/// maps the pool itself; the descriptor stays owned here.
pub fn pool_file() -> Option<(libc::c_int, u64)> {
    let p = pool_read();
    p.fd.map(|fd| (fd, (MAX_PHYSICAL_PAGES * PHYSICAL_PAGE) as u64))
}

/// The pool: bytes of the pages the title holds, and bytes the memfd really holds (`st_blocks`,
/// holes excluded). The second stays above the first only while freed pages are not punched.
pub fn pool_usage() -> (u64, u64) {
    let p = pool_read();
    let held = (p.in_use * PHYSICAL_PAGE) as u64;
    let Some(fd) = p.fd else { return (held, 0) };
    // SAFETY: fstat on the pool's own descriptor into a zeroed struct.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::fstat(fd, &mut st) } == 0;
    (held, if ok { st.st_blocks as u64 * 512 } else { 0 })
}

/// Whether allocations take runs of consecutive pool slots, in ascending order
/// (`NATIV64_POOL_CONTIGUOUS`, on unless `0`), or the old handout: freed slots last freed first,
/// one at a time, then fresh ones. Views of consecutive slots at consecutive addresses are one
/// mapping for the kernel (one VMA), whatever map call made them; scattered slots are a VMA
/// each.
fn contiguous_handout() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_POOL_CONTIGUOUS").is_none_or(|v| v != "0"))
}

/// Adds the free run `[start, start + len)` (not touching another run).
fn insert_run(p: &mut PhysicalPool, start: usize, len: usize) {
    if len != 0 {
        p.runs.insert(start, len);
        p.by_len.insert((len, start));
    }
}

/// Takes `[start, start + len)` out of the free run that holds it.
fn take_from_run(p: &mut PhysicalPool, start: usize, len: usize) {
    let (&at, &run) = p.runs.range(..=start).next_back().expect("a free run");
    debug_assert!(start + len <= at + run);
    p.runs.remove(&at);
    p.by_len.remove(&(run, at));
    insert_run(p, at, start - at);
    insert_run(p, start + len, at + run - start - len);
}

/// Gives `slot` back to the free runs, joined to the runs on either side.
fn free_slot(p: &mut PhysicalPool, slot: usize) {
    if !p.contiguous {
        p.free.push(slot);
        return;
    }
    let (mut start, mut len) = (slot, 1);
    if let Some((&at, &run)) = p.runs.range(..slot).next_back() {
        if at + run == slot {
            p.runs.remove(&at);
            p.by_len.remove(&(run, at));
            (start, len) = (at, run + 1);
        }
    }
    if let Some(run) = p.runs.remove(&(slot + 1)) {
        p.by_len.remove(&(run, slot + 1));
        len += run;
    }
    insert_run(p, start, len);
}

/// Where `n` slots come from (start, length), lowest first: right after the last allocation if
/// it fits there, else the smallest free run that holds them all, else the longest runs.
fn plan_runs(p: &PhysicalPool, n: usize) -> Vec<(usize, usize)> {
    if let Some((&at, &run)) = p.runs.range(..=p.cursor).next_back() {
        if at + run >= p.cursor + n {
            return vec![(p.cursor, n)];
        }
    }
    if let Some(&(_, at)) = p.by_len.range((n, 0)..).next() {
        return vec![(at, n)];
    }
    let mut pieces = Vec::new();
    let mut left = n;
    for &(run, at) in p.by_len.iter().rev() {
        let take = run.min(left);
        pieces.push((at, take));
        left -= take;
        if left == 0 {
            break;
        }
    }
    pieces.sort_unstable();
    pieces
}

/// Takes `n` page frame numbers from the pool (all or none); `None` when there is no room or the
/// file cannot grow.
fn take_physical_pages(n: usize) -> Option<Vec<usize>> {
    let mut p = pool_write();
    if n == 0 || n > MAX_PHYSICAL_PAGES - p.in_use - p.retired_pins {
        return None;
    }
    if p.fd.is_none() {
        // SAFETY: plain syscall with a NUL-terminated name.
        let fd = unsafe { libc::memfd_create(c"nativ64-xmem".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return None;
        }
        p.fd = Some(fd);
        p.contiguous = contiguous_handout();
        if p.contiguous {
            insert_run(&mut p, 0, MAX_PHYSICAL_PAGES);
        }
    }
    if p.contiguous {
        // (`in_use + n <= MAX_PHYSICAL_PAGES`: the free runs hold `n` slots)
        let pieces = plan_runs(&p, n);
        let end = pieces.iter().map(|&(at, len)| at + len).max()?;
        if end > p.spanned {
            // SAFETY: grows the pool file; the new tail reads as zeros.
            let size = (end * PHYSICAL_PAGE) as libc::off_t;
            if unsafe { libc::ftruncate(p.fd.unwrap(), size) } != 0 {
                return None;
            }
            p.spanned = end;
        }
        for &(at, len) in &pieces {
            take_from_run(&mut p, at, len);
        }
        let pages: Vec<usize> = pieces.iter().flat_map(|&(at, len)| at..at + len).collect();
        p.cursor = pages[n - 1] + 1;
        p.in_use += n;
        p.live.extend(pages.iter().copied());
        return Some(pages);
    }
    let fresh = n.saturating_sub(p.free.len());
    if fresh > 0 {
        let end = (p.spanned + fresh) * PHYSICAL_PAGE;
        // SAFETY: grows the pool file; the new tail reads as zeros.
        if unsafe { libc::ftruncate(p.fd.unwrap(), end as libc::off_t) } != 0 {
            return None;
        }
    }
    let mut pages = Vec::with_capacity(n);
    for _ in 0..n {
        pages.push(match p.free.pop() {
            Some(f) => f,
            None => {
                p.spanned += 1;
                p.spanned - 1
            }
        });
    }
    p.in_use += n;
    p.live.extend(pages.iter().copied());
    Some(pages)
}

/// Attribute bits `XMemAlloc` callers pass: 0-13 object type, 14-15 page size (0: 4 KiB,
/// 1: 64 KiB, 2: 2 MiB), 16-23 the allocator id the title's hooks are keyed on, 24-28 log2 of
/// the alignment, 29-32 the memory type (0 cacheable heap; 1-6 and 10-12 graphics; 7-9
/// physical), 33 a 32-bit address.
///
/// Ours long read bits 14-15 as "the GPU class": `XMemAllocDefault` sends a block with 2 MiB
/// pages to graphics-reachable reservations and every other one, graphics memory types
/// included, to the host heap (`default_alloc`). Only the names were corrected.
const PAGE_SIZE_MASK: u64 = 0xc000;
const PAGE_SIZE_2M: u64 = 0x8000;
const MEMORY_TYPE_SHIFT: u64 = 29;
/// Attributes of the memory the D3D device takes for committed resources, as the title's hooks
/// see them (allocator id 0x80, 2 MiB pages).
pub const GPU_ALLOC_ATTRIBUTES: u64 = 0x0080_0000 | PAGE_SIZE_2M;

/// The title's `__XMemAllocationHooks__` export: `{ alloc(size, attributes) -> ptr,
/// free(ptr, attributes), .. }`. Zero until the base registers it.
static HOOKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title's heap (`malloc`, and the default `XMemAlloc`) is glibc's, whose mmap threshold
/// grows to 32 MiB as big blocks are freed: later big blocks then come from the arenas and a
/// free leaves them in the process. Fixed thresholds (which also stop the growth) make every
/// block of 1 MiB or more its own mapping, `munmap`ped by `free`, and the arenas' free tops
/// trimmed from 8 MiB.
pub fn return_big_blocks_to_the_host() {
    const M_TRIM_THRESHOLD: libc::c_int = -1;
    const M_MMAP_THRESHOLD: libc::c_int = -3;
    // SAFETY: plain glibc tunables.
    unsafe {
        libc::mallopt(M_MMAP_THRESHOLD, 1 << 20);
        libc::mallopt(M_TRIM_THRESHOLD, 8 << 20);
    }
}

/// Registers the address of the title's `__XMemAllocationHooks__` table; `XMemAlloc` and
/// `XMemFree` go through its functions from then on.
pub fn set_allocation_hooks(table: usize) {
    HOOKS.store(table, Ordering::Release);
    return_big_blocks_to_the_host();
}

/// `XMemAlloc`: through the title's allocation hook when it has one, else the default allocator.
pub fn alloc(size: usize, attributes: u64) -> *mut c_void {
    alloc_with(
        HOOKS.load(Ordering::Acquire) as *const usize,
        size,
        attributes,
    )
}

fn alloc_with(table: *const usize, size: usize, attributes: u64) -> *mut c_void {
    // SAFETY: the base registered the address of the export table of the mapped title.
    let hook = (!table.is_null())
        .then(|| unsafe { table.read() })
        .filter(|&f| f != 0);
    match hook {
        Some(f) => {
            // SAFETY: the table's first entry is the title's `void *(size, attributes)`.
            let f: unsafe extern "win64" fn(usize, u64) -> *mut c_void =
                unsafe { std::mem::transmute(f) };
            unsafe { f(size, attributes) }
        }
        None => default_alloc(size, attributes),
    }
}

/// `XMemFree`: through the title's free hook when it has one, else the default allocator.
pub fn free(address: *mut c_void, attributes: u64) {
    free_with(
        HOOKS.load(Ordering::Acquire) as *const usize,
        address,
        attributes,
    )
}

fn free_with(table: *const usize, address: *mut c_void, attributes: u64) {
    // SAFETY: as in `alloc`.
    let hook = (!table.is_null())
        .then(|| unsafe { table.add(1).read() })
        .filter(|&f| f != 0);
    match hook {
        Some(f) => {
            // SAFETY: the table's second entry is the title's `void (ptr, attributes)`.
            let f: unsafe extern "win64" fn(*mut c_void, u64) = unsafe { std::mem::transmute(f) };
            unsafe { f(address, attributes) }
        }
        None => default_free(address, attributes),
    }
}

/// Graphics-class memory: 64 KiB (or 2 MiB) aligned, where GPU addresses can reach it.
fn gpu_alloc(size: usize, attributes: u64) -> *mut c_void {
    let align_log2 = attributes >> ALIGNMENT_SHIFT & 0x1f;
    let kind = MEM_RESERVE | MEM_COMMIT | if align_log2 >= 21 { PAGES_2M } else { 0 };
    title_virtual_alloc(std::ptr::null_mut(), size, kind, 3, 0x04)
}

/// Logs each new kind of `XMemAllocDefault` attributes once (page size, memory type, 32-bit,
/// allocator id; at most 64 kinds) with the way ours places it.
fn note_default_attributes(size: usize, attributes: u64) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> =
        std::sync::Mutex::new(None);
    let page_size = attributes >> 14 & 3;
    let memory_type = attributes >> MEMORY_TYPE_SHIFT & 0xf;
    let allocator = attributes >> 16 & 0xff;
    let key = attributes & (PAGE_SIZE_MASK | 0xff << 16 | 0xf << MEMORY_TYPE_SHIFT | ALLOC_32BIT);
    first_of_kind(&SEEN, key, || {
        let placed = if attributes & PAGE_SIZE_MASK == PAGE_SIZE_2M {
            "graphics-reachable reservation"
        } else if attributes & ALLOC_32BIT != 0 {
            "32-bit reservation"
        } else {
            "host heap (a reservation of its own from 1 MiB)"
        };
        format!(
            "nativ64: XMemAllocDefault attributes {attributes:#x} (page size {}, memory type \
             {memory_type}{}, allocator {allocator:#x}, 32-bit {}), first {size} bytes: {placed}",
            ["4K", "64K", "2M", "3?"][page_size as usize],
            match memory_type {
                0 => " heap",
                1..=6 | 10..=12 => " graphics",
                7..=9 => " physical",
                _ => "",
            },
            attributes & ALLOC_32BIT != 0,
        )
    });
}

fn default_alloc(size: usize, attributes: u64) -> *mut c_void {
    note_default_attributes(size, attributes);
    if attributes & PAGE_SIZE_MASK == PAGE_SIZE_2M {
        return gpu_alloc(size, attributes);
    }
    if attributes & ALLOC_32BIT != 0 {
        return title_virtual_alloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            3 | ADDRESS_32BIT,
            0x04,
        );
    }
    let align = (1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f)).max(16);
    let mut raw = std::ptr::null_mut();
    let Some(total) = size.checked_add(HEADER) else {
        return std::ptr::null_mut();
    };
    if let Some(user) = own_reservation(size, align) {
        return user;
    }
    // SAFETY: the alignment is a power of two and a multiple of a pointer's size.
    if unsafe { libc::posix_memalign(&mut raw, align, total + align) } != 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: `raw` holds `total + align` bytes; the user pointer, `align` bytes in, keeps
    // the header below it inside the block.
    let user = unsafe {
        let user = (raw as *mut u8).add(align);
        (user.sub(HEADER) as *mut [usize; 2]).write([raw as usize, size]);
        user as *mut c_void
    };
    HEAP_BYTES.fetch_add(size, Ordering::Relaxed);
    user
}

/// Bytes of the `XMemAllocDefault` blocks on the host heap not freed yet (the others are
/// counted reservations).
static HEAP_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn default_free(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    if attributes & PAGE_SIZE_MASK == PAGE_SIZE_2M || attributes & ALLOC_32BIT != 0 {
        if let Some(o) = observer() {
            let at = address as usize;
            if let Some(len) = nativ64::api_ms_win_core_memory::allocation_size(at) {
                o.freeing(at, len);
            }
        }
        let _ = nativ64::api_ms_win_core_memory::release(address as usize);
        return;
    }
    // SAFETY: the address came from `default_alloc`, which wrote the header.
    unsafe {
        let [raw, size] = (address as *const u8)
            .sub(HEADER)
            .cast::<[usize; 2]>()
            .read();
        if raw & OWN != 0 {
            let base = raw & !OWN;
            if let (Some(o), Some(len)) = (
                observer(),
                nativ64::api_ms_win_core_memory::allocation_size(base),
            ) {
                o.freeing(base, len);
            }
            let _ = nativ64::api_ms_win_core_memory::release(base);
            return;
        }
        HEAP_BYTES.fetch_sub(size, Ordering::Relaxed);
        libc::free(raw as *mut c_void);
    }
}

/// The least size of an `XMemAllocDefault` block that is a reservation of its own
/// ([`own_reservation`]).
const OWN_LEAST: usize = MIB;
/// The bit of a block header's first word that says its block is a reservation of its own
/// (whose base it holds, 64 KiB aligned); a heap block's is its `posix_memalign` pointer,
/// 16-byte aligned at least.
const OWN: usize = 1;

/// Whether `XMemAllocDefault` blocks of [`OWN_LEAST`] or more are reservations of their own
/// ([`own_reservation`]); `NATIV64_XMEM_OWN_LARGE=0` keeps them on the host heap, as before.
/// Read once.
fn own_large() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_XMEM_OWN_LARGE").is_none_or(|v| v != "0"))
}

/// A block of `size` bytes, aligned to `align`, of [`OWN_LEAST`] or more, as a reservation of
/// its own in the allocation table (committed read-write, where other 64-bit XMem memory
/// lands: from 4 GiB, below 2^40), told to the page observer as any XMem allocation is: a
/// renderer that watches title memory for writes can then ask the kernel which pages the
/// title wrote instead of copying the block whole (the heap's own mappings are watched by no
/// one). The header below the pointer handed out holds the base, tagged with [`OWN`];
/// `default_free` releases it. `None`: smaller, an alignment above 2 MiB, the switch off, or
/// no room (the heap then).
fn own_reservation(size: usize, align: usize) -> Option<*mut c_void> {
    if size < OWN_LEAST || align > 2 * MIB || !own_large() {
        return None;
    }
    let len = size.checked_add(align)?.next_multiple_of(PAGE_SIZE);
    // (Reservations start at 64 KiB, or 2 MiB with the page flag: `align` past the start
    // keeps the user pointer aligned and the header inside.)
    let kind = MEM_RESERVE | MEM_COMMIT | if align > 64 << 10 { PAGES_2M } else { 0 };
    let base = title_virtual_alloc(std::ptr::null_mut(), len, kind, 0, 0x04);
    if base.is_null() {
        return None;
    }
    if let Some(o) = observer() {
        o.private_block(base as usize, len);
    }
    // SAFETY: `len` bytes committed read-write from `base`; the header lies below `user`, at or
    // past `base` (align is 16 at least).
    unsafe {
        let user = (base as *mut u8).add(align);
        (user.sub(HEADER) as *mut [usize; 2]).write([base as usize | OWN, size]);
        Some(user as *mut c_void)
    }
}

nativ64::win32! {
    module "xmem";

    // `*count` pages are allocated into `pages` (all or none); on failure `*count` is 0.
    Native fn XMemAllocatePhysicalPages(attributes: u64, count: *mut usize, pages: *mut usize) -> i32 {
        note_physical_attributes(attributes, if count.is_null() { 0 } else { *count });
        if count.is_null() || pages.is_null() || *count == 0 {
            nativ64::api_ms_win_core_errorhandling::set_last_error(87); // ERROR_INVALID_PARAMETER
            return 0;
        }
        match take_physical_pages(*count) {
            Some(v) => {
                for (i, slot) in v.iter().enumerate() {
                    pages.add(i).write(page_number(*slot));
                }
                1
            }
            None => {
                *count = 0;
                nativ64::api_ms_win_core_errorhandling::set_last_error(8); // ERROR_NOT_ENOUGH_MEMORY
                0
            }
        }
    }

    // Frees pages by number: the file range is punched out (the memory goes back to the host)
    // and the views still mapped become fresh zero memory of their own, which no longer
    // reaches the file; the GPU backend is told, to drop what it imported over them.
    Native fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> i32 {
        if pages.is_null() {
            return 0;
        }
        let numbers = std::slice::from_raw_parts(pages, n);
        // The views that become zeros, looked up first for the observer (only with one).
        let ranges: Vec<(usize, usize)> = if observer().is_some() {
            let p = pool_read();
            let mut slots = std::collections::HashSet::new();
            numbers
                .iter()
                .filter_map(|&number| live_slot(&p, number))
                .filter(|&s| slots.insert(s))
                .flat_map(|s| views_of(&p, s))
                .map(|a| (a, PHYSICAL_PAGE))
                .collect()
        } else {
            Vec::new()
        };
        let mut change = Change::new(&ranges);
        let mut p = pool_write();
        let mut retired = false;
        let mut status = 1;
        'pages: for &number in numbers {
            let Some(slot) = live_slot(&p, number) else { continue };
            let views: Vec<usize> = views_of(&p, slot).collect();
            for a in views {
                if p.tracking {
                    let replaced = match pinned::detach_current(&p, a, slot) {
                        Ok(replaced) => replaced,
                        Err(_) => { status = 0; break 'pages; }
                    };
                    p.views.remove(&a);
                    p.viewers.remove(&(slot, a));
                    p.verified.retain(|&(base, len), _| a >= base + len || a + PHYSICAL_PAGE <= base);
                    if replaced {
                        change.changed(a, PHYSICAL_PAGE);
                        change.zeroed(a, PHYSICAL_PAGE);
                        nativ64::api_ms_win_core_memory::note_change(a, PHYSICAL_PAGE);
                    }
                    continue;
                }
                change.changed(a, PHYSICAL_PAGE);
                p.views.remove(&a);
                p.viewers.remove(&(slot, a));
                let protect = view_protect(a);
                let m = libc::mmap(
                    a as *mut c_void,
                    PHYSICAL_PAGE,
                    host_prot(protect),
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                );
                if m != libc::MAP_FAILED {
                    change.zeroed(a, PHYSICAL_PAGE);
                }
                nativ64::api_ms_win_core_memory::note_change(a, PHYSICAL_PAGE);
            }
            p.live.remove(&slot);
            p.in_use -= 1;
            if p.pins.contains_key(&slot) {
                p.retired_pins += 1;
                retired = true;
            } else {
                pinned::reclaim(&mut p, slot);
            }
        }
        drop(p);
        if retired { pinned::retired(); }
        status
    }

    // Maps `n` consecutive pages at `address`, in place of what is there; null `pages` unmaps.
    // Returns `address`, or null (unknown page, address outside a reservation).
    Native fn XMemMapPhysicalPages(address: *mut c_void, n: usize, pages: *const usize) -> *mut c_void {
        note_map_into_2m(address as usize, n, !pages.is_null());
        if map_physical(address, n, pages) {
            address
        } else {
            nativ64::api_ms_win_core_errorhandling::set_last_error(87); // ERROR_INVALID_PARAMETER
            std::ptr::null_mut()
        }
    }

    // One page at each address; null `pages` or a page number 0 unmaps that address.
    Native fn XMemMapPhysicalPagesScatter(addresses: *const *mut c_void, n: usize, pages: *const usize) -> i32 {
        if addresses.is_null() {
            return 0;
        }
        if n > 0 {
            note_map_into_2m(addresses.read() as usize, n, !pages.is_null());
        }
        for i in 0..n {
            let address = addresses.add(i).read();
            let page = if pages.is_null() || pages.add(i).read() == 0 {
                std::ptr::null()
            } else {
                pages.add(i)
            };
            if !map_physical(address, 1, page) {
                return 0;
            }
        }
        1
    }

    // shortcut: every field is filled whatever `which` asks for; use is not split by bandwidth
    // class (GPU-optimal use reads 0).
    Native fn XMemGetWorkingSetStatistics(which: u32, out: *mut WorkingSet) -> i32 {
        if out.is_null() {
            return 0;
        }
        let figure = used_figure();
        let own = (figure == UsedFigure::Title).then(TitleMemory::now);
        let used = own.map_or_else(process_resident, |own| own.total());
        let w = working_set(
            nativ64::console::current(),
            TRANSFERRED.load(Ordering::Relaxed),
            used,
        );
        let full = full_statistics();
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if logged(n, 1) {
            let of = match own {
                Some(own) => format!(
                    "the title's own memory: reservations {} MiB, heap blocks {} MiB, physical \
                     pages {} MiB",
                    own.reservations >> 20,
                    own.heap >> 20,
                    own.physical >> 20
                ),
                None => "the process's resident size, NATIV64_XMEM_USED=process".into(),
            };
            eprintln!(
                "nativ64: XMemGetWorkingSetStatistics({which:#x}): {} of 120 bytes written, limit \
                 {} MiB, used {} MiB ({of}) ({n} calls)",
                if full { 120 } else { OLD_STATISTICS_SIZE },
                w.title_limit >> 20,
                w.title_used >> 20
            );
        }
        write_statistics(out, &w, full);
        1
    }

    // Hands title memory (standard, in 2 MiB pages) to the system; kind 0 is the only transfer a
    // retail console has (the others involve tools memory).
    Native fn XMemTransferMemory(kind: u32, size: usize) -> i32 {
        if size == 0 {
            return 1;
        }
        let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
            return 0;
        };
        let model = nativ64::console::current();
        (kind == 0
            && TRANSFERRED
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |t| transferred_after(model, t, size))
                .is_ok()) as i32
    }

    Native fn XMemVirtualAlloc(base: *mut c_void, size: usize, kind: u32, flags: u64, protect: u32) -> *mut c_void {
        let a = title_virtual_alloc(base, size, kind, flags, protect);
        note_virtual_alloc(base as usize, size, kind, flags, protect, a as usize);
        a
    }

    Native fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
        default_alloc(size, attributes)
    }

    Native fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
        default_free(address, attributes)
    }

    // The title's `__XMemAllocationHooks__` export is consulted (see `set_allocation_hooks`).
    Native fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
        alloc(size, attributes)
    }

    Native fn XMemFree(address: *mut c_void, attributes: u64) {
        free(address, attributes)
    }

    // A retail console has no tools memory.
    Native fn XMemIsToolsMemAvailable() -> i32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const RW: u32 = 0x04;

    #[test]
    fn graphics_memory_lands_at_or_above_4gib() {
        let p = unsafe {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * MIB,
                MEM_RESERVE | MEM_COMMIT,
                3,
                RW,
            )
        };
        assert!(!p.is_null());
        assert!(p as usize >= 1 << 32 && (p as usize) < 1 << 40);
        unsafe { (p as *mut u8).add(3 * MIB - 1).write(7) };
    }

    #[test]
    fn two_mib_pages_are_aligned() {
        let p = unsafe {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                MIB,
                MEM_RESERVE | MEM_COMMIT | PAGES_2M,
                3,
                RW,
            )
        };
        assert!(!p.is_null());
        assert_eq!(p as usize % (2 * MIB), 0);
    }

    #[test]
    fn reserve_then_commit() {
        let p = unsafe { XMemVirtualAlloc(std::ptr::null_mut(), 1 << 20, MEM_RESERVE, 3, RW) };
        assert!(!p.is_null());
        let q = unsafe { XMemVirtualAlloc(p, 4096, MEM_COMMIT, 3, RW) };
        assert_eq!(q, p);
        unsafe { (p as *mut u8).write(1) };
        assert!(unsafe { XMemVirtualAlloc(std::ptr::null_mut(), 0, MEM_RESERVE, 3, RW) }.is_null());
    }

    /// Default blocks of 1 MiB or more are reservations of their own (from 4 GiB, below 2^40),
    /// aligned as asked, with the header inside; smaller ones stay on the heap; a free releases
    /// the reservation.
    #[test]
    fn large_default_blocks_are_reservations_of_their_own() {
        let size = MIB + 17;
        for (field, align) in [(0u64, 16usize), (16, 64 << 10), (21, 2 * MIB)] {
            let attributes = field << ALIGNMENT_SHIFT;
            let p = unsafe { XMemAllocDefault(size, attributes) };
            assert!(!p.is_null(), "field {field}");
            assert_eq!(p as usize % align, 0, "field {field}");
            let i = nativ64::api_ms_win_core_memory::query_table(p as usize).expect("in the table");
            let base = i.allocation_base;
            let len = nativ64::api_ms_win_core_memory::allocation_size(base).unwrap();
            assert!(base >= 1 << 32 && base + len <= 1 << 40, "field {field}: {base:#x}");
            assert!(p as usize - HEADER >= base && p as usize + size <= base + len, "field {field}");
            unsafe {
                (p as *mut u8).write(0xab);
                (p as *mut u8).add(size - 1).write(0xcd);
                XMemFreeDefault(p, attributes);
            }
            assert!(nativ64::api_ms_win_core_memory::query_table(base).is_none(), "field {field}: released");
        }
        let small = unsafe { XMemAllocDefault(MIB - 64, 0) };
        assert!(!small.is_null());
        assert!(nativ64::api_ms_win_core_memory::query_table(small as usize).is_none(), "on the heap");
        unsafe { XMemFreeDefault(small, 0) };
        // An alignment above 2 MiB stays on the heap.
        let wide = unsafe { XMemAllocDefault(2 * MIB, 22 << ALIGNMENT_SHIFT) };
        assert!(!wide.is_null() && wide as usize % (4 * MIB) == 0);
        assert!(nativ64::api_ms_win_core_memory::query_table(wide as usize).is_none());
        unsafe { XMemFreeDefault(wide, 22 << ALIGNMENT_SHIFT) };
    }

    #[test]
    fn alloc_32bit_below_4gib_and_free() {
        let p = unsafe { XMemAllocDefault(64 << 10, ALLOC_32BIT) };
        assert!(!p.is_null() && (p as usize) < 1 << 32);
        unsafe { (p as *mut u8).write(1) };
        unsafe { XMemFreeDefault(p, ALLOC_32BIT) };
    }

    #[test]
    fn physical_pages_are_distinct_slots() {
        let mut n = 5usize;
        let mut pages = [0usize; 5];
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0x380, &mut n, pages.as_mut_ptr()) },
            1
        );
        assert_eq!(n, 5);
        let mut sorted = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 5);
        let mut m = 2usize;
        let mut more = [0usize; 2];
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut m, more.as_mut_ptr()) },
            1
        );
        assert!(more.iter().all(|p| !pages.contains(p)));
    }

    #[test]
    fn physical_pages_errors() {
        let mut pages = [0usize; 1];
        let mut n = 1usize;
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, std::ptr::null_mut(), pages.as_mut_ptr()) },
            0
        );
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut n, std::ptr::null_mut()) },
            0
        );
        let mut zero = 0usize;
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut zero, pages.as_mut_ptr()) },
            0
        );
        // more than the pool allows: refused, count reset, nothing taken
        let mut huge = MAX_PHYSICAL_PAGES + 1;
        assert_eq!(
            unsafe { XMemAllocatePhysicalPages(0, &mut huge, pages.as_mut_ptr()) },
            0
        );
        assert_eq!(huge, 0);
    }

    #[test]
    fn placeholders_split_then_map_physical_pages() {
        unsafe {
            let base =
                XMemVirtualAlloc(std::ptr::null_mut(), 4 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
            assert!(!base.is_null());
            let b = base as usize;
            // split into placeholders, then replace the first one as the title does
            let kind = MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | PAGES_2M | 0x40_0000;
            assert_eq!(
                nativ64::api_ms_win_core_memory::free(b, PHYSICAL_PAGE, 0x8002),
                Ok(())
            );
            assert_eq!(XMemVirtualAlloc(base, PHYSICAL_PAGE, kind, 3, RW), base);
            // a range that is not exactly one placeholder cannot be replaced
            assert!(XMemVirtualAlloc(base, 2 * PHYSICAL_PAGE, kind, 3, RW).is_null());
            let mut n = 2usize;
            let mut pages = [0usize; 2];
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
            assert!(pages.iter().all(|p| p % 16 == 0 && *p != 0));
            assert_eq!(XMemMapPhysicalPages(base, 1, pages.as_ptr()), base);
            let next = (b + PHYSICAL_PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(next, 1, pages.as_ptr().add(1)), next);
            // a run spanning two allocations is refused
            assert!(XMemMapPhysicalPages(base, 2, pages.as_ptr()).is_null());
            (b as *mut u8).write(5);
            ((b + PHYSICAL_PAGE) as *mut u8).write(6);
            // the same pages seen at a second address alias
            let second = XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
            assert_eq!(
                XMemMapPhysicalPages(second, 1, pages.as_ptr().add(1)),
                second
            );
            assert_eq!((second as *const u8).read(), 6);
            // errors: unknown page, address outside any reservation, unmapped address
            let unknown = page_number(MAX_PHYSICAL_PAGES);
            assert!(XMemMapPhysicalPages(base, 1, &unknown).is_null());
            assert!(
                XMemMapPhysicalPages(0x7000_0000_0000 as *mut c_void, 1, pages.as_ptr()).is_null()
            );
            assert!(XMemMapPhysicalPages(null_mut_misaligned(), 1, pages.as_ptr()).is_null());
            // scatter, with a 0 page unmapping
            let at = [base, (b + PHYSICAL_PAGE) as *mut c_void];
            assert_eq!(
                XMemMapPhysicalPagesScatter(at.as_ptr(), 2, [pages[1], 0].as_ptr()),
                1
            );
            assert_eq!((b as *const u8).read(), 6);
            assert_eq!(
                XMemMapPhysicalPagesScatter(std::ptr::null(), 1, pages.as_ptr()),
                0
            );
            assert_eq!(XMemMapPhysicalPages(base, 1, std::ptr::null()), base);
            // free: numbers of no live page are skipped (as a second free is; freeing these
            // twice here could free the pages another test was given in between), null fails
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
            let never = [unknown, page_number(MAX_PHYSICAL_PAGES + 1)];
            assert_eq!(XMemFreePhysicalPages(2, never.as_ptr()), 1);
            assert_eq!(XMemFreePhysicalPages(1, std::ptr::null()), 0);
            assert!(XMemMapPhysicalPages(base, 1, pages.as_ptr()).is_null());
        }
    }

    /// A reserved region of `n` pages, and `m` physical pages mapped at its start.
    unsafe fn region_with_pages(n: usize, m: usize) -> (usize, Vec<usize>) {
        let base = XMemVirtualAlloc(std::ptr::null_mut(), n * PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
        assert!(!base.is_null());
        let mut count = m;
        let mut pages = vec![0usize; m];
        assert_eq!(
            XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
            1
        );
        assert_eq!(XMemMapPhysicalPages(base, m, pages.as_ptr()), base);
        (base as usize, pages)
    }

    /// True when the pool file holds data in the slot's range (`SEEK_DATA`), whatever other
    /// tests do with other slots.
    fn slot_has_data(number: usize) -> bool {
        let p = pool_read();
        let slot = live_slot(&p, number).expect("live slot");
        let at = (slot * PHYSICAL_PAGE) as libc::off_t;
        // SAFETY: plain lseek on the pool's own descriptor.
        let data = unsafe { libc::lseek(p.fd.unwrap(), at, libc::SEEK_DATA) };
        data >= 0 && data < at + PHYSICAL_PAGE as libc::off_t
    }

    #[test]
    fn freed_physical_pages_leave_the_file_and_their_views_become_private_zeros() {
        unsafe {
            let (base, pages) = region_with_pages(4, 4);
            std::ptr::write_bytes(base as *mut u8, 0xab, 4 * PHYSICAL_PAGE);
            assert!(pages.iter().all(|&n| slot_has_data(n)));
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
            assert!(!is_pool_backed(base) && !is_pool_backed(base + PHYSICAL_PAGE));
            assert!(is_pool_backed(base + 2 * PHYSICAL_PAGE));
            assert_eq!((base as *const u8).read(), 0, "a freed view reads zero");
            assert_eq!(((base + 2 * PHYSICAL_PAGE) as *const u8).read(), 0xab);
            assert!(slot_has_data(pages[2]) && slot_has_data(pages[3]));
            // a write through a freed view stays private: it never reaches the file, and a
            // slot taken again starts empty
            std::ptr::write_bytes(base as *mut u8, 0xcd, 2 * PHYSICAL_PAGE);
            let mut again = 2usize;
            let mut more = [0usize; 2];
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut again, more.as_mut_ptr()),
                1
            );
            assert!(
                more.iter().all(|&n| !slot_has_data(n)),
                "reused slots start empty"
            );
            XMemFreePhysicalPages(2, more.as_ptr());
            XMemFreePhysicalPages(2, pages[2..].as_ptr());
        }
    }

    #[test]
    fn alias_pages_share_memory_and_unmap_reads_zero() {
        unsafe {
            let (pool, _pages) = region_with_pages(2, 2);
            let dst = XMemVirtualAlloc(std::ptr::null_mut(), 6 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW)
                as usize;
            // write through the pool, read at the destination and back
            (pool as *mut u8).write(11);
            ((pool + PHYSICAL_PAGE) as *mut u8).write(22);
            assert!(alias_pages(dst, &[pool, pool + PHYSICAL_PAGE]));
            assert_eq!((dst as *const u8).read(), 11);
            assert_eq!(((dst + PHYSICAL_PAGE) as *const u8).read(), 22);
            (dst as *mut u8).add(1).write(33);
            assert_eq!((pool as *const u8).add(1).read(), 33);
            // one page repeated
            let rep = dst + 2 * PHYSICAL_PAGE;
            assert!(alias_pages(rep, &[pool; 3]));
            for i in 0..3 {
                assert_eq!(((rep + i * PHYSICAL_PAGE) as *const u8).read(), 11);
            }
            ((rep + PHYSICAL_PAGE) as *mut u8).write(44);
            assert_eq!((pool as *const u8).read(), 44);
            assert_eq!((dst as *const u8).read(), 44);
            // unmapped reads zero, and no longer writes through
            assert!(unmap_pages(dst, 1));
            assert_eq!((dst as *const u8).read(), 0);
            (dst as *mut u8).write(9);
            assert_eq!((pool as *const u8).read(), 44);
            // not physical memory, misaligned, empty: nothing changes
            let plain =
                XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW) as usize;
            assert!(!alias_pages(dst, &[plain]));
            assert!(!alias_pages(dst, &[pool, plain]));
            assert_eq!((dst as *const u8).read(), 9);
            assert!(!alias_pages(dst + 1, &[pool]));
            assert!(!alias_pages(dst, &[]));
        }
    }

    #[test]
    fn remapping_the_pool_updates_the_reverse_table() {
        unsafe {
            let (pool, pages) = region_with_pages(2, 2);
            let dst =
                XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW) as usize;
            (pool as *mut u8).write(1);
            // the pool address now views the second physical page
            assert_eq!(
                XMemMapPhysicalPages(pool as *mut c_void, 1, pages.as_ptr().add(1)),
                pool as *mut c_void
            );
            (pool as *mut u8).write(2);
            assert!(alias_pages(dst, &[pool]));
            assert_eq!((dst as *const u8).read(), 2);
            // unmapped, then freed: no longer a source
            assert_eq!(
                XMemMapPhysicalPages(pool as *mut c_void, 1, std::ptr::null()),
                pool as *mut c_void
            );
            assert!(!alias_pages(dst, &[pool]));
            let (pool2, pages2) = region_with_pages(1, 1);
            assert!(alias_pages(dst, &[pool2]));
            assert_eq!(XMemFreePhysicalPages(1, pages2.as_ptr()), 1);
            assert!(!alias_pages(dst, &[pool2]));
        }
    }

    /// What the observer saw, in order (all tests' events: each test looks at its own addresses).
    #[derive(Debug, Clone, PartialEq)]
    enum Seen {
        Remapping(Vec<(usize, usize)>),
        Remapped(Vec<(usize, usize)>),
        Viewed(usize, usize, u64),
        Written(usize, usize),
        Allocated(usize, usize, bool, u32),
        Freeing(usize, usize),
        Zeroed(usize, usize),
        Reserved(usize, usize, u32, u64, u32, bool),
        ReservedOnDemand(usize, usize, u32),
    }

    struct Recorder(Mutex<Vec<Seen>>);

    impl Recorder {
        fn push(&self, s: Seen) {
            self.0.lock().unwrap_or_else(|e| e.into_inner()).push(s);
        }
    }

    impl PageObserver for Recorder {
        fn remapping(&self, ranges: &[(usize, usize)]) {
            self.push(Seen::Remapping(ranges.to_vec()));
        }
        fn remapped(&self, ranges: &[(usize, usize)]) {
            self.push(Seen::Remapped(ranges.to_vec()));
        }
        fn viewed(&self, at: usize, len: usize, offset: u64) {
            self.push(Seen::Viewed(at, len, offset));
        }
        fn written(&self, at: usize, len: usize) {
            self.push(Seen::Written(at, len));
        }
        fn allocated(&self, at: usize, len: usize, committed: bool, protect: u32) {
            self.push(Seen::Allocated(at, len, committed, protect));
        }
        fn freeing(&self, at: usize, len: usize) {
            self.push(Seen::Freeing(at, len));
        }
        fn zeroed(&self, at: usize, len: usize) {
            self.push(Seen::Zeroed(at, len));
        }
        fn reserved(
            &self,
            at: usize,
            len: usize,
            kind: u32,
            flags: u64,
            protect: u32,
            title_placed: bool,
        ) {
            self.push(Seen::Reserved(at, len, kind, flags, protect, title_placed));
        }
        // The write-combined heap's labels, as larp's `wcdemand` asks for them (no other test
        // uses them), with or without `MEM_RESERVE`.
        fn commit_on_demand(&self, kind: u32, flags: u64, protect: u32) -> bool {
            (kind | MEM_RESERVE, flags, protect) == WC_HEAP
        }
        fn reserved_on_demand(&self, at: usize, len: usize, host_protect: u32) {
            self.push(Seen::ReservedOnDemand(at, len, host_protect));
        }
    }

    static RECORDER: Recorder = Recorder(Mutex::new(Vec::new()));

    fn recording() {
        // Set once per process; later calls find it set.
        let _ = set_observer(&RECORDER);
        assert!(observer().is_some());
    }

    /// The events that touch `[lo, hi)`, in order, without the reservations' labels.
    fn seen_in(lo: usize, hi: usize) -> Vec<Seen> {
        all_seen_in(lo, hi)
            .into_iter()
            .filter(|s| !matches!(s, Seen::Reserved(..) | Seen::ReservedOnDemand(..)))
            .collect()
    }

    /// The events that touch `[lo, hi)`, in order, the reservations' labels included.
    fn all_seen_in(lo: usize, hi: usize) -> Vec<Seen> {
        let inside = |a: usize, l: usize| a < hi && lo < a + l;
        RECORDER
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|s| match s {
                Seen::Remapping(r) | Seen::Remapped(r) => r.iter().any(|&(a, l)| inside(a, l)),
                Seen::Viewed(a, l, _)
                | Seen::Written(a, l)
                | Seen::Allocated(a, l, _, _)
                | Seen::Freeing(a, l)
                | Seen::Zeroed(a, l)
                | Seen::Reserved(a, l, ..)
                | Seen::ReservedOnDemand(a, l, _) => inside(*a, *l),
            })
            .cloned()
            .collect()
    }

    /// `viewed` events (and nothing else) as (address, file offset) per page.
    fn per_page(seen: &[Seen]) -> Vec<(usize, u64)> {
        let mut out = Vec::new();
        for s in seen {
            let Seen::Viewed(at, len, offset) = *s else {
                panic!("not a view: {s:?}")
            };
            for k in 0..len / PHYSICAL_PAGE {
                out.push((at + k * PHYSICAL_PAGE, offset + (k * PHYSICAL_PAGE) as u64));
            }
        }
        out
    }

    /// The pool file offset of a page number.
    fn file_offset(number: usize) -> u64 {
        ((number / (PHYSICAL_PAGE >> 12) - 1) * PHYSICAL_PAGE) as u64
    }

    #[test]
    fn observer_sees_maps_and_unmaps_with_their_views() {
        recording();
        unsafe {
            let base =
                XMemVirtualAlloc(std::ptr::null_mut(), 3 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW);
            let b = base as usize;
            let mut n = 3usize;
            let mut pages = [0usize; 3];
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
            assert_eq!(XMemMapPhysicalPages(base, 3, pages.as_ptr()), base);
            let seen = seen_in(b, b + 3 * PHYSICAL_PAGE);
            let range = vec![(b, 3 * PHYSICAL_PAGE)];
            assert_eq!(seen[0], Seen::Allocated(b, 3 * PHYSICAL_PAGE, false, RW));
            assert_eq!(seen[1], Seen::Remapping(range.clone()));
            assert_eq!(seen[2], Seen::Remapped(range.clone()));
            // the views follow, page by page in file offsets (runs of consecutive slots joined)
            let expected: Vec<_> = (0..3)
                .map(|i| (b + i * PHYSICAL_PAGE, file_offset(pages[i])))
                .collect();
            assert_eq!(per_page(&seen[3..]), expected);
            // unmapping: a change without views
            let before = seen_in(b, b + 3 * PHYSICAL_PAGE).len();
            assert_eq!(XMemMapPhysicalPages(base, 3, std::ptr::null()), base);
            assert_eq!(
                seen_in(b, b + 3 * PHYSICAL_PAGE)[before..],
                [Seen::Remapping(range.clone()), Seen::Remapped(range)]
            );
            // scatter: one change per address
            let at = [(b + PHYSICAL_PAGE) as *mut c_void];
            assert_eq!(
                XMemMapPhysicalPagesScatter(at.as_ptr(), 1, pages.as_ptr()),
                1
            );
            let one = vec![(b + PHYSICAL_PAGE, PHYSICAL_PAGE)];
            assert_eq!(
                seen_in(b, b + 3 * PHYSICAL_PAGE)[before + 2..],
                [
                    Seen::Remapping(one.clone()),
                    Seen::Remapped(one),
                    Seen::Viewed(b + PHYSICAL_PAGE, PHYSICAL_PAGE, file_offset(pages[0]))
                ]
            );
            XMemFreePhysicalPages(3, pages.as_ptr());
        }
    }

    #[test]
    fn observer_sees_aliases_unmaps_and_frees() {
        recording();
        unsafe {
            let (pool_at, pages) = region_with_pages(2, 2);
            let dst = XMemVirtualAlloc(std::ptr::null_mut(), 3 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW)
                as usize;
            // the two pool pages, then the first again
            assert!(alias_pages(
                dst,
                &[pool_at, pool_at + PHYSICAL_PAGE, pool_at]
            ));
            let seen = seen_in(dst, dst + 3 * PHYSICAL_PAGE);
            let range = vec![(dst, 3 * PHYSICAL_PAGE)];
            assert_eq!(
                seen[1..3],
                [Seen::Remapping(range.clone()), Seen::Remapped(range)]
            );
            let (o0, o1) = (file_offset(pages[0]), file_offset(pages[1]));
            assert_eq!(
                per_page(&seen[3..]),
                [
                    (dst, o0),
                    (dst + PHYSICAL_PAGE, o1),
                    (dst + 2 * PHYSICAL_PAGE, o0)
                ]
            );
            // unmap the middle page
            let mid = vec![(dst + PHYSICAL_PAGE, PHYSICAL_PAGE)];
            let before = seen_in(dst, dst + 3 * PHYSICAL_PAGE).len();
            assert!(unmap_pages(dst + PHYSICAL_PAGE, 1));
            assert_eq!(
                seen_in(dst, dst + 3 * PHYSICAL_PAGE)[before..],
                [
                    Seen::Remapping(mid.clone()),
                    Seen::Remapped(mid),
                    Seen::Zeroed(dst + PHYSICAL_PAGE, PHYSICAL_PAGE)
                ]
            );
            // freeing page 0 turns its three views (pool, dst, dst + 2) into zeros: one change
            assert_eq!(XMemFreePhysicalPages(1, pages.as_ptr()), 1);
            let all = RECORDER.0.lock().unwrap().clone();
            let opened = all
                .iter()
                .rev()
                .find_map(|s| match s {
                    Seen::Remapping(r) if r.contains(&(pool_at, PHYSICAL_PAGE)) => Some(r.clone()),
                    _ => None,
                })
                .expect("the free opened a change");
            let mut opened_sorted = opened.clone();
            opened_sorted.sort_unstable();
            assert_eq!(
                opened_sorted,
                vec![
                    (pool_at, PHYSICAL_PAGE),
                    (dst, PHYSICAL_PAGE),
                    (dst + 2 * PHYSICAL_PAGE, PHYSICAL_PAGE)
                ]
            );
            assert!(all.contains(&Seen::Remapped(opened)));
            // and each of them shows zeros now
            for at in [pool_at, dst, dst + 2 * PHYSICAL_PAGE] {
                assert!(all.contains(&Seen::Zeroed(at, PHYSICAL_PAGE)), "{at:#x}");
            }
            XMemFreePhysicalPages(1, pages[1..].as_ptr());
        }
    }

    /// A map call that fails before it changed anything closes its change with no range: the
    /// mapping that stays is not told as changed (an observer that watches writes would take
    /// its marks), and no view or zeros follow.
    #[test]
    fn a_change_that_fails_before_changing_anything_names_no_range() {
        recording();
        unsafe {
            let (pool_at, pages) = region_with_pages(1, 1);
            let dst =
                XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW) as usize;
            assert!(alias_pages(dst, &[pool_at]));
            let one = vec![(dst, PHYSICAL_PAGE)];
            let plain =
                XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW) as usize;
            let before = seen_in(dst, dst + PHYSICAL_PAGE).len();
            // a source that is no physical page; an unknown page number
            assert!(!alias_pages(dst, &[plain]));
            let unknown = page_number(MAX_PHYSICAL_PAGES - 1);
            assert!(XMemMapPhysicalPages(dst as *mut c_void, 1, &unknown).is_null());
            assert_eq!(
                seen_in(dst, dst + PHYSICAL_PAGE)[before..],
                [Seen::Remapping(one.clone()), Seen::Remapping(one)],
                "a failed change named the range when it closed"
            );
            // still the view it was, in the reverse table too
            assert!(is_pool_backed(dst));
            (pool_at as *mut u8).write(5);
            assert_eq!((dst as *const u8).read(), 5);
            XMemFreePhysicalPages(1, pages.as_ptr());
        }
    }

    #[test]
    fn observer_sees_file_writes_at_every_view() {
        recording();
        unsafe {
            let (pool_at, pages) = region_with_pages(2, 2);
            let dst =
                XMemVirtualAlloc(std::ptr::null_mut(), PHYSICAL_PAGE, MEM_RESERVE, 3, RW) as usize;
            assert!(alias_pages(dst, &[pool_at + PHYSICAL_PAGE]));
            // 30 bytes from 10 before the end of page 0: 10 in page 0, 20 in page 1
            let data = [7u8; 30];
            write_pages(&pages, PHYSICAL_PAGE - 10, &data).unwrap();
            let mut got: Vec<_> = seen_in(pool_at, pool_at + 2 * PHYSICAL_PAGE)
                .into_iter()
                .chain(seen_in(dst, dst + PHYSICAL_PAGE))
                .filter(|s| matches!(s, Seen::Written(..)))
                .collect();
            got.sort_by_key(|s| match s {
                Seen::Written(a, _) => *a,
                _ => 0,
            });
            assert_eq!(
                got,
                vec![
                    Seen::Written(pool_at + PHYSICAL_PAGE - 10, 10),
                    Seen::Written(pool_at + PHYSICAL_PAGE, 20),
                    Seen::Written(dst, 20),
                ]
            );
            assert_eq!(((pool_at + PHYSICAL_PAGE - 1) as *const u8).read(), 7);
            assert_eq!(((dst + 19) as *const u8).read(), 7);
            XMemFreePhysicalPages(2, pages.as_ptr());
        }
    }

    #[test]
    fn file_writes_follow_remaps_and_unmaps() {
        recording();
        unsafe {
            let (at, pages) = region_with_pages(2, 2);
            let written_at = |lo: usize| {
                seen_in(lo, lo + PHYSICAL_PAGE)
                    .into_iter()
                    .filter(|s| matches!(s, Seen::Written(..)))
                    .count()
            };
            // both addresses view the second page: a write to the first shows nowhere
            assert_eq!(
                XMemMapPhysicalPages(at as *mut c_void, 1, pages.as_ptr().add(1)),
                at as *mut c_void
            );
            write_pages(&pages[..1], 0, &[1u8; 8]).unwrap();
            assert_eq!((written_at(at), written_at(at + PHYSICAL_PAGE)), (0, 0));
            assert!(is_aliased(at, at + 1));
            write_pages(&pages[1..], 0, &[2u8; 8]).unwrap();
            assert_eq!((written_at(at), written_at(at + PHYSICAL_PAGE)), (1, 1));
            // unmapped: the second address alone
            assert!(unmap_pages(at, 1));
            assert!(!is_aliased(at + PHYSICAL_PAGE, at + 2 * PHYSICAL_PAGE));
            write_pages(&pages[1..], 8, &[3u8; 8]).unwrap();
            assert_eq!((written_at(at), written_at(at + PHYSICAL_PAGE)), (1, 2));
            assert_eq!(((at + PHYSICAL_PAGE + 8) as *const u8).read(), 3);
            XMemFreePhysicalPages(2, pages.as_ptr());
            assert!(!is_pool_backed(at + PHYSICAL_PAGE));
        }
    }

    /// The VMAs of `/proc/self/maps` that overlap `[lo, hi)`.
    fn vmas_in(lo: usize, hi: usize) -> usize {
        std::fs::read_to_string("/proc/self/maps")
            .unwrap()
            .lines()
            .filter_map(|l| {
                let (s, e) = l.split_whitespace().next()?.split_once('-')?;
                Some((
                    usize::from_str_radix(s, 16).ok()?,
                    usize::from_str_radix(e, 16).ok()?,
                ))
            })
            .filter(|&(s, e)| s < hi && lo < e)
            .count()
    }

    /// The pool's tables agree: each view in both directions, on a live slot; with the
    /// contiguous handout, free runs joined, disjoint from live slots, indexed by length, and
    /// adding up with the live slots to the whole pool.
    fn check_pool() {
        let p = pool_read();
        assert_eq!(p.viewers.len(), p.views.len());
        for (&a, &s) in &p.views {
            assert!(p.viewers.contains(&(s, a)) && p.live.contains(&s));
        }
        assert_eq!(p.live.len(), p.in_use);
        if !p.contiguous {
            assert_eq!(p.free.len() + p.in_use, p.spanned);
            return;
        }
        assert_eq!(p.by_len.len(), p.runs.len());
        let mut end = None;
        let mut free = 0;
        for (&at, &len) in &p.runs {
            assert!(len > 0 && p.by_len.contains(&(len, at)));
            assert!(end.is_none_or(|e| e < at), "runs not joined at {at}");
            assert!((at..at + len).all(|s| !p.live.contains(&s)));
            end = Some(at + len);
            free += len;
        }
        assert_eq!(free + p.in_use, MAX_PHYSICAL_PAGES);
    }

    #[test]
    fn free_runs_join_and_allocations_take_runs() {
        let mut p = PhysicalPool {
            contiguous: true,
            ..Default::default()
        };
        insert_run(&mut p, 0, 100);
        let take = |p: &mut PhysicalPool, n: usize| {
            let pieces = plan_runs(p, n);
            for &(at, len) in &pieces {
                take_from_run(p, at, len);
            }
            let pages: Vec<usize> = pieces.iter().flat_map(|&(a, l)| a..a + l).collect();
            p.cursor = pages[n - 1] + 1;
            pages
        };
        assert_eq!(take(&mut p, 10), (0..10).collect::<Vec<_>>());
        // single pages continue the previous allocation
        assert_eq!(take(&mut p, 1), [10]);
        assert_eq!(take(&mut p, 1), [11]);
        assert_eq!(take(&mut p, 30), (12..42).collect::<Vec<_>>());
        // freed in a scattered order, the pages join into one run again
        for s in [3, 7, 4, 6, 5] {
            free_slot(&mut p, s);
        }
        assert_eq!(p.runs.get(&3), Some(&5));
        // the smallest run that holds them (3..8), not the rest of the file (42..)
        p.cursor = 99;
        assert_eq!(take(&mut p, 4), [3, 4, 5, 6]);
        assert_eq!(p.runs.get(&7), Some(&1));
        // a request no run holds: the longest runs, lowest first
        for s in 42..100 {
            take_from_run(&mut p, s, 1);
        }
        for s in [20, 21, 22, 30, 31] {
            free_slot(&mut p, s);
        }
        assert_eq!(take(&mut p, 5), [20, 21, 22, 30, 31]);
        assert_eq!(p.runs.iter().collect::<Vec<_>>(), [(&7, &1)]);
        assert_eq!(p.by_len.iter().collect::<Vec<_>>(), [&(1, 7)]);
    }

    #[test]
    fn a_block_of_pages_maps_as_one_vma_also_after_churn() {
        const N: usize = 300;
        unsafe {
            let (base, pages) = region_with_pages(N, N);
            let fresh = vmas_in(base, base + N * PHYSICAL_PAGE);
            // freed in a scattered order and taken again
            let order: Vec<usize> = (0..N).map(|i| i * 7 % N).collect();
            for &i in &order {
                assert_eq!(XMemFreePhysicalPages(1, &pages[i]), 1);
            }
            let mut count = N;
            let mut again = vec![0usize; N];
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut count, again.as_mut_ptr()),
                1
            );
            let b = base as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(b, N, again.as_ptr()), b);
            let churned = vmas_in(base, base + N * PHYSICAL_PAGE);
            // a second view of all of them, page by page
            let dst = XMemVirtualAlloc(std::ptr::null_mut(), N * PHYSICAL_PAGE, MEM_RESERVE, 3, RW)
                as usize;
            let src: Vec<usize> = (0..N).map(|i| base + i * PHYSICAL_PAGE).collect();
            assert!(alias_pages(dst, &src));
            let aliased = vmas_in(dst, dst + N * PHYSICAL_PAGE);
            eprintln!(
                "VMAs of {N} pages: fresh {fresh}, after churn {churned}, aliased {aliased} \
                 (contiguous handout: {})",
                pool_read().contiguous
            );
            if pool_read().contiguous {
                assert_eq!((fresh, churned, aliased), (1, 1, 1));
            } else {
                assert!(churned > 1);
            }
            check_pool();
            XMemFreePhysicalPages(N, again.as_ptr());
        }
    }

    #[test]
    fn churn_keeps_contents_and_the_index() {
        const N: usize = 40;
        unsafe {
            let (a, pages) = region_with_pages(N, N);
            for i in 0..N {
                std::ptr::write_bytes((a + i * PHYSICAL_PAGE) as *mut u8, i as u8 + 1, 64);
            }
            let b = XMemVirtualAlloc(std::ptr::null_mut(), 10 * PHYSICAL_PAGE, MEM_RESERVE, 3, RW)
                as usize;
            let src: Vec<usize> = (0..10).map(|i| a + i * PHYSICAL_PAGE).collect();
            assert!(alias_pages(b, &src));
            // every third page freed, one at a time, then as many taken and mapped elsewhere
            let freed: Vec<usize> = (0..N).step_by(3).collect();
            for &i in freed.iter().rev() {
                assert_eq!(XMemFreePhysicalPages(1, &pages[i]), 1);
            }
            check_pool();
            let (c, more) = region_with_pages(freed.len(), freed.len());
            for k in 0..freed.len() {
                assert_eq!(((c + k * PHYSICAL_PAGE) as *const u8).read(), 0, "reused slot");
            }
            write_pages(&more[..1], 0, &[0xee; 8]).unwrap();
            assert_eq!((c as *const u8).read(), 0xee);
            for i in 0..N {
                let at = a + i * PHYSICAL_PAGE;
                let gone = i % 3 == 0;
                let expected = if gone { 0 } else { i as u8 + 1 };
                assert_eq!((at as *const u8).read(), expected, "page {i}");
                assert_eq!(is_pool_backed(at), !gone, "page {i}");
                if i < 10 {
                    let alias = b + i * PHYSICAL_PAGE;
                    assert_eq!((alias as *const u8).read(), expected, "alias {i}");
                    assert_eq!(is_aliased(alias, alias + 1), !gone, "alias {i}");
                }
            }
            check_pool();
            let kept: Vec<usize> = (0..N).filter(|i| i % 3 != 0).map(|i| pages[i]).collect();
            assert_eq!(XMemFreePhysicalPages(kept.len(), kept.as_ptr()), 1);
            assert_eq!(XMemFreePhysicalPages(more.len(), more.as_ptr()), 1);
            assert!(!is_pool_backed(b + PHYSICAL_PAGE) && !is_pool_backed(c));
            check_pool();
        }
    }

    #[test]
    fn observer_sees_xmem_allocations_and_frees() {
        recording();
        let attrs = GPU_ALLOC_ATTRIBUTES | 16 << ALIGNMENT_SHIFT;
        let p = alloc_with(std::ptr::null(), 3 * MIB, attrs) as usize;
        assert_ne!(p, 0);
        free_with(std::ptr::null(), p as *mut c_void, attrs);
        assert_eq!(
            seen_in(p, p + 3 * MIB),
            [Seen::Allocated(p, 3 * MIB, true, RW), Seen::Freeing(p, 3 * MIB)]
        );
    }

    #[test]
    fn observer_sees_the_protection_asked_with_the_consoles_bits() {
        recording();
        // The title's write-combined GPU memory: 0x2404 (0x400 write-combined, 0x2000 the GPU's).
        let p = unsafe {
            XMemVirtualAlloc(std::ptr::null_mut(), MIB, MEM_RESERVE | MEM_COMMIT, 3, 0x2404)
        } as usize;
        assert_ne!(p, 0);
        // (The last event there: other tests may have used the addresses before.)
        assert_eq!(
            seen_in(p, p + MIB).last(),
            Some(&Seen::Allocated(p, MIB, true, 0x2404))
        );
        // The table keeps the host's protection only.
        let i = nativ64::api_ms_win_core_memory::query_table(p).unwrap();
        assert_eq!(i.protect & !0x1ff, 0);
        nativ64::api_ms_win_core_memory::release(p).unwrap();
    }

    #[test]
    fn a_change_without_an_observer_records_nothing() {
        let mut c = Change {
            observer: None,
            ranges: Vec::new(),
            views: Vec::new(),
            zeros: Vec::new(),
        };
        c.changed(0x10000, PHYSICAL_PAGE);
        c.view(0x10000, PHYSICAL_PAGE, 0);
        c.zeroed(0x10000, PHYSICAL_PAGE);
        assert!(c.ranges.is_empty() && c.views.is_empty() && c.zeros.is_empty());
    }

    fn null_mut_misaligned() -> *mut c_void {
        0x1234 as *mut c_void
    }

    /// Timing of storage writes with a title-sized pool: 200,000 pages (12.2 GiB) mapped, then
    /// 256 KiB requests over a window of 64 of them, without and with an observer. Alone in its
    /// process (it holds most of the pool), in a release build:
    /// `cargo test --release -p nativ64-gpu --lib -- --ignored --exact xmem::tests::write_pages_timing_with_many_views --nocapture`
    #[test]
    #[ignore]
    fn write_pages_timing_with_many_views() {
        const VIEWS: usize = 200_000;
        const ROUNDS: usize = 400;
        let time = |what: &str, f: &mut dyn FnMut(usize)| {
            let start = std::time::Instant::now();
            for i in 0..ROUNDS {
                f(i);
            }
            let each = start.elapsed() / ROUNDS as u32;
            eprintln!("write_pages timing: {what}: {each:?} per call");
        };
        unsafe {
            let (base, pages) = region_with_pages(VIEWS, VIEWS);
            let data = vec![0x5au8; 4 * PHYSICAL_PAGE];
            let mut request = |i: usize| {
                let first = i % 16 * 4;
                write_pages(&pages[first..first + 4], 0, &data).unwrap();
            };
            // the window's pool pages exist from here on
            for i in 0..16 {
                request(i);
            }
            time("256 KiB, no observer", &mut request);
            recording();
            time("256 KiB, with an observer", &mut request);
            assert_eq!(((base + 63 * PHYSICAL_PAGE) as *const u8).read(), 0x5a);
            let mut one = |i: usize| {
                write_pages(&pages[i % 64..i % 64 + 1], 100, &data[..4096]).unwrap();
            };
            time("4 KiB, with an observer", &mut one);
            eprintln!(
                "write_pages timing: the {VIEWS} views are {} VMAs",
                vmas_in(base, base + VIEWS * PHYSICAL_PAGE)
            );
            let start = std::time::Instant::now();
            for _ in 0..ROUNDS {
                let mut count = 64usize;
                let mut more = [0usize; 64];
                assert_eq!(XMemAllocatePhysicalPages(0, &mut count, more.as_mut_ptr()), 1);
                assert_eq!(XMemFreePhysicalPages(64, more.as_ptr()), 1);
            }
            eprintln!(
                "write_pages timing: allocating and freeing 64 pages: {:?} per call",
                start.elapsed() / ROUNDS as u32
            );
            let start = std::time::Instant::now();
            assert_eq!(XMemFreePhysicalPages(16, pages[VIEWS - 16..].as_ptr()), 1);
            eprintln!(
                "write_pages timing: freeing 16 mapped pages: {:?}",
                start.elapsed()
            );
        }
    }

    #[test]
    fn working_set_and_transfer() {
        unsafe {
            assert_eq!(XMemGetWorkingSetStatistics(0, std::ptr::null_mut()), 0);
            let mut w = WorkingSet::default();
            assert_eq!(XMemGetWorkingSetStatistics(0, &mut w), 1);
            // (The use is the title's own memory, which tests running beside this one move:
            // `title_used_*` check it alone in a process.)
            assert!(w.title_limit > w.gpu_optimal_limit);
            assert_eq!(XMemTransferMemory(0, 0), 1);
            assert_eq!(XMemTransferMemory(1, 4096), 0);
            assert_eq!(XMemTransferMemory(0, usize::MAX), 0);
            assert_eq!(XMemTransferMemory(0, 4096), 1);
            assert_eq!(XMemTransferMemory(0, 16 << 30), 0);
        }
    }

    /// `title_used` as `XMemGetWorkingSetStatistics` reports it, and the peak (written with
    /// `NATIV64_XMEM_STATS_FULL=1`, as the title-use children run).
    fn title_used() -> (usize, usize) {
        let mut w = WorkingSet::default();
        // SAFETY: a structure of the full size.
        assert_eq!(unsafe { XMemGetWorkingSetStatistics(0, &mut w) }, 1);
        (w.title_used, w.title_used_peak)
    }

    /// The scenario [`title_used_child`] runs.
    const TITLE_USED_CHILD: &str = "NATIV64_TEST_TITLE_USED_CHILD";

    /// Runs [`title_used_child`] with `scenario`, alone in a process of its own (no other test
    /// moves the totals there), with `env` set; its standard error.
    fn run_title_used_child(scenario: &str, env: &[(&str, &str)]) -> String {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "xmem::tests::title_used_child",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(TITLE_USED_CHILD, scenario)
            .env("NATIV64_XMEM_STATS_FULL", "1")
            .env_remove("NATIV64_XMEM_USED")
            .envs(env.iter().copied())
            .output()
            .unwrap();
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(out.status.success(), "{scenario}: {stdout}{stderr}");
        assert!(stdout.contains("1 passed"), "{scenario}: the child ran no test: {stdout}");
        assert!(stderr.contains(&format!("title use scenario {scenario} done")), "{stderr}");
        stderr.into_owned()
    }

    /// The title-use scenarios, each run alone by its test below (skipped in a run of all the
    /// tests, where others would move the totals).
    #[test]
    #[ignore = "run alone in a child process by the title_used_* tests"]
    fn title_used_child() {
        let Ok(scenario) = std::env::var(TITLE_USED_CHILD) else {
            return;
        };
        let (start, _) = title_used();
        let used = || title_used().0 - start;
        let api = |at: usize, len: usize, kind: u32| nativ64::api_ms_win_core_memory::free(at, len, kind);
        const DECOMMIT: u32 = 0x4000;
        // SAFETY: XMem calls on memory of this scenario's own.
        unsafe {
            match scenario.as_str() {
                "reservations" => {
                    // Reserved: nothing; committed: up; committed again: not twice.
                    let p = XMemVirtualAlloc(std::ptr::null_mut(), 4 * MIB, MEM_RESERVE, 3, RW);
                    assert!(!p.is_null());
                    let b = p as usize;
                    assert_eq!(used(), 0);
                    assert_eq!(XMemVirtualAlloc(p, MIB, MEM_COMMIT, 3, RW), p);
                    assert_eq!(used(), MIB);
                    assert_eq!(XMemVirtualAlloc(p, 2 * MIB, MEM_COMMIT, 3, RW), p);
                    assert_eq!(used(), 2 * MIB);
                    // Decommitted (as the title's VirtualFree does), then released: down.
                    api(b + MIB, MIB, DECOMMIT).unwrap();
                    assert_eq!(used(), MIB);
                    nativ64::api_ms_win_core_memory::release(b).unwrap();
                    assert_eq!(used(), 0);
                    // Committed whole, released, and the base taken again with 1 MiB committed:
                    // the 1 MiB only, not the old reservation's 4 MiB too.
                    let q = XMemVirtualAlloc(p, 4 * MIB, MEM_RESERVE | MEM_COMMIT, 3, RW);
                    assert_eq!((q, used()), (p, 4 * MIB));
                    nativ64::api_ms_win_core_memory::release(b).unwrap();
                    assert_eq!(used(), 0);
                    assert_eq!(XMemVirtualAlloc(p, 4 * MIB, MEM_RESERVE, 3, RW), p);
                    assert_eq!(XMemVirtualAlloc(p, MIB, MEM_COMMIT, 3, RW), p);
                    assert_eq!(used(), MIB);
                    nativ64::api_ms_win_core_memory::release(b).unwrap();
                    // Taken again by the host (kernel32 `VirtualAlloc`): not the title's.
                    nativ64::api_ms_win_core_memory::alloc(b, 4 * MIB, MEM_RESERVE | MEM_COMMIT, RW, None).unwrap();
                    assert_eq!(used(), 0);
                    nativ64::api_ms_win_core_memory::release(b).unwrap();
                    // Hook code's reservations are not the title's either.
                    let h = virtual_alloc(std::ptr::null_mut(), MIB, MEM_RESERVE | MEM_COMMIT, 3, RW);
                    assert!(!h.is_null());
                    assert_eq!(used(), 0);
                    nativ64::api_ms_win_core_memory::release(h as usize).unwrap();
                    // The peak is the highest figure reported: the 4 MiB.
                    assert_eq!(title_used(), (start, start + 4 * MIB));
                }
                "placeholders" => {
                    // A placeholder reservation, replaced and committed: nothing.
                    let p = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PHYSICAL_PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, 3, RW);
                    assert!(!p.is_null());
                    let b = p as usize;
                    api(b, PHYSICAL_PAGE, 0x8002).unwrap();
                    assert_eq!(XMemVirtualAlloc(p, PHYSICAL_PAGE, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER, 3, RW), p);
                    assert_eq!(XMemVirtualAlloc(p, PHYSICAL_PAGE, MEM_COMMIT, 3, RW), p);
                    assert_eq!(used(), 0);
                    // A plain reservation committed whole, a placeholder split off it as the
                    // title does: the placeholder's pages no longer count.
                    let r = XMemVirtualAlloc(std::ptr::null_mut(), 4 * PHYSICAL_PAGE, MEM_RESERVE | MEM_COMMIT, 3, RW);
                    let rb = r as usize;
                    assert_eq!(used(), 4 * PHYSICAL_PAGE);
                    api(rb + PHYSICAL_PAGE, PHYSICAL_PAGE, 0x8002).unwrap();
                    assert_eq!(used(), 3 * PHYSICAL_PAGE);
                    // Physical pages count once, mapped or not; the reservation they are mapped
                    // into no longer counts (its pages are theirs).
                    let mut n = 2usize;
                    let mut pages = [0usize; 2];
                    assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
                    assert_eq!(used(), 5 * PHYSICAL_PAGE);
                    let q = XMemVirtualAlloc(std::ptr::null_mut(), 2 * PHYSICAL_PAGE, MEM_RESERVE, 3 | XMEM_MAPPABLE, RW);
                    assert_eq!(XMemMapPhysicalPages(q, 2, pages.as_ptr()), q);
                    let tail = (rb + 2 * PHYSICAL_PAGE) as *mut c_void;
                    assert_eq!(XMemMapPhysicalPages(tail, 1, pages.as_ptr()), tail);
                    assert_eq!(used(), 3 * PHYSICAL_PAGE, "the head and the pages");
                    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
                    assert_eq!(used(), PHYSICAL_PAGE, "the head");
                    for at in [b, b + PHYSICAL_PAGE, rb, rb + PHYSICAL_PAGE, rb + 2 * PHYSICAL_PAGE, q as usize] {
                        nativ64::api_ms_win_core_memory::release(at).unwrap();
                    }
                    assert_eq!(used(), 0);
                }
                "default" => {
                    // A heap block: its size.
                    let small = XMemAllocDefault(1000, 0);
                    assert!(!small.is_null());
                    assert_eq!(used(), 1000);
                    XMemFreeDefault(small, 0);
                    assert_eq!(used(), 0);
                    // A block of its own reservation, 32-bit and 2 MiB-page blocks: their
                    // reservations, committed whole.
                    for (size, attributes) in [(MIB + 17, 0u64), (64 << 10, ALLOC_32BIT), (3 * MIB, PAGE_SIZE_2M | 21 << ALIGNMENT_SHIFT)] {
                        let p = XMemAllocDefault(size, attributes);
                        assert!(!p.is_null());
                        let base = nativ64::api_ms_win_core_memory::query_table(p as usize).unwrap().allocation_base;
                        let len = nativ64::api_ms_win_core_memory::allocation_size(base).unwrap();
                        assert!(len >= size);
                        assert_eq!(nativ64::api_ms_win_core_memory::counted_allocation(base), Some(len));
                        assert_eq!(used(), len, "{attributes:#x}");
                        XMemFreeDefault(p, attributes);
                        assert_eq!(used(), 0, "{attributes:#x}");
                    }
                    // `XMemAlloc` without the title's hooks is the default allocator.
                    let p = XMemAlloc(4096, 0);
                    assert_eq!(used(), 4096);
                    XMemFree(p, 0);
                    assert_eq!(used(), 0);
                }
                "physical" => {
                    // Three pages; two freed; one of them freed again with the third.
                    let mut n = 3usize;
                    let mut pages = [0usize; 3];
                    assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
                    assert_eq!(used(), 3 * PHYSICAL_PAGE);
                    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
                    assert_eq!(used(), PHYSICAL_PAGE);
                    assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr().add(1)), 1);
                    assert_eq!(used(), 0);
                    // A refused allocation takes nothing.
                    let mut huge = MAX_PHYSICAL_PAGES + 1;
                    assert_eq!(XMemAllocatePhysicalPages(0, &mut huge, pages.as_mut_ptr()), 0);
                    assert_eq!(used(), 0);
                }
                "process" => {
                    // The process's resident size, not the title's own memory.
                    let before = process_resident();
                    let (reported, _) = title_used();
                    let after = process_resident();
                    assert!(reported >= before.min(after) && reported <= before.max(after) + (16 << 20), "{reported} {before} {after}");
                    let p = XMemAllocDefault(4096, 0);
                    assert!(TitleMemory::now().total() < reported, "the title's own figure is a few KiB here");
                    XMemFreeDefault(p, 0);
                }
                other => panic!("unknown scenario {other}"),
            }
        }
        eprintln!("title use scenario {scenario} done");
    }

    /// The title's reservations count what is committed of them, as it is committed, decommitted
    /// and released, and a base taken again is counted once; hook code's do not count.
    #[test]
    fn title_used_follows_the_titles_reservations() {
        let err = run_title_used_child("reservations", &[]);
        assert!(err.contains("used 0 MiB (the title's own memory: reservations 0 MiB, heap blocks 0 MiB, physical pages 0 MiB) (1 calls)"), "{err}");
    }

    /// Placeholders do not count, nor do the pages of a reservation physical pages are mapped
    /// into; the physical pages count once.
    #[test]
    fn title_used_leaves_out_placeholders() {
        run_title_used_child("placeholders", &[]);
    }

    /// `XMemAllocDefault` blocks count while they are held.
    #[test]
    fn title_used_counts_default_blocks() {
        run_title_used_child("default", &[]);
    }

    /// Physical pages count while they are held, a page freed twice once.
    #[test]
    fn title_used_counts_physical_pages() {
        run_title_used_child("physical", &[]);
    }

    /// `NATIV64_XMEM_USED=process` reports the process's resident size, and says so.
    #[test]
    fn title_used_is_the_process_with_the_switch() {
        let err = run_title_used_child("process", &[("NATIV64_XMEM_USED", "process")]);
        assert!(err.contains("nativ64: NATIV64_XMEM_USED=process: XMemGetWorkingSetStatistics reports"), "{err}");
        assert!(err.contains("(the process's resident size, NATIV64_XMEM_USED=process) (1 calls)"), "{err}");
        assert_eq!(used_figure_of(Some("process")), UsedFigure::Process);
        assert_eq!(used_figure_of(Some(" process\n")), UsedFigure::Process);
        for title in [None, Some("title"), Some(""), Some("rss")] {
            assert_eq!(used_figure_of(title), UsedFigure::Title, "{title:?}");
        }
    }

    #[test]
    fn statistics_are_written_whole_only_with_the_switch() {
        let w = working_set(Model::SeriesX, 0, 7 << 20);
        let mut buf = [0xaau8; 120];
        let word = |b: &[u8; 120], at: usize| usize::from_le_bytes(b[at..at + 8].try_into().unwrap());
        // SAFETY: 120 bytes; the copy is bytewise.
        unsafe { write_statistics(buf.as_mut_ptr().cast(), &w, false) };
        assert_eq!(word(&buf, 8), 7 << 20);
        assert!(buf[80..].iter().all(|&b| b == 0xaa), "the old 80 bytes only");
        // SAFETY: as above.
        unsafe { write_statistics(buf.as_mut_ptr().cast(), &w, true) };
        assert_eq!(&buf[0x50..0x58], &[0; 8], "storage and frame-preserve sizes");
        assert!(word(&buf, 0x58) >= 7 << 20, "the peak");
        assert!(buf[0x60..].iter().all(|&b| b == 0), "page tables and the reserved words");
        assert!(logged(1, 1) && logged(2, 1) && !logged(3, 1) && logged(8, 8) && !logged(9, 8));
    }

    #[test]
    fn mappable_2m_reservations_are_noted() {
        // SAFETY: a plain reservation, released at the end.
        unsafe {
            let a = XMemVirtualAlloc(std::ptr::null_mut(), 4 * MIB, MEM_RESERVE | PAGES_2M, 1 | XMEM_MAPPABLE, 0x04);
            assert!(!a.is_null());
            let at = a as usize;
            assert_eq!(MAPPABLE_2M.lock().unwrap().get(&at), Some(&(4 * MIB)));
            note_map_into_2m(at + 2 * MIB, 1, true);
            let _ = nativ64::api_ms_win_core_memory::release(at);
        }
    }

    #[test]
    fn title_memory_follows_the_console_model() {
        // Series X, as before the switch: 13.5 GiB, 10 of it GPU-optimal, 3.5 GiB to transfer
        let x = working_set(Model::SeriesX, 0, 5);
        assert_eq!((x.title_limit, x.gpu_optimal_limit, x.title_used), (13 << 30 | 1 << 29, 10 << 30, 5));
        assert_eq!(working_set(Model::SeriesX, 2 << 20, 0).title_limit, (13 << 30 | 1 << 29) - (2 << 20));
        assert_eq!(transferred_after(Model::SeriesX, 0, 7 << 29), Some(7 << 29));
        assert_eq!(transferred_after(Model::SeriesX, 2 << 20, 7 << 29), None);
        // Series S: 7,776 MiB, all standard, all of it can be transferred
        let s = working_set(Model::SeriesS, 0, 0);
        assert_eq!((s.title_limit, s.gpu_optimal_limit), (7_776 << 20, 0));
        assert_eq!(working_set(Model::SeriesS, 7_776 << 20, 0).title_limit, 0);
        assert_eq!(transferred_after(Model::SeriesS, 0, 7_776 << 20), Some(7_776 << 20));
        assert_eq!(transferred_after(Model::SeriesS, 2 << 20, 7_776 << 20), None);
        assert_eq!(transferred_after(Model::SeriesS, usize::MAX, 1), None);
    }

    unsafe extern "win64" fn test_alloc(size: usize, attributes: u64) -> *mut c_void {
        // marks the call: the size and the attributes end up in the returned "address"
        (size ^ attributes as usize) as *mut c_void
    }

    unsafe extern "win64" fn test_free(address: *mut c_void, _attributes: u64) {
        FREED.store(address as usize, Ordering::SeqCst);
    }

    static FREED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    #[test]
    fn title_hooks_see_alloc_and_free() {
        let table = [
            test_alloc as *const () as usize,
            test_free as *const () as usize,
        ];
        let attrs = GPU_ALLOC_ATTRIBUTES | 16 << ALIGNMENT_SHIFT;
        let p = alloc_with(table.as_ptr(), 0x1000, attrs);
        assert_eq!(p as usize, 0x1000 ^ attrs as usize);
        free_with(table.as_ptr(), 0x1234 as *mut c_void, attrs);
        assert_eq!(FREED.load(Ordering::SeqCst), 0x1234);
    }

    #[test]
    fn gpu_class_memory_is_graphics_memory_without_hooks() {
        let attrs = GPU_ALLOC_ATTRIBUTES | 16 << ALIGNMENT_SHIFT;
        let p = alloc_with(std::ptr::null(), 3 * MIB, attrs);
        assert!(!p.is_null());
        assert!(p as usize >= 1 << 32 && (p as usize) < 1 << 40);
        assert_eq!(p as usize % (64 << 10), 0);
        unsafe { (p as *mut u8).add(3 * MIB - 1).write(7) };
        free_with(std::ptr::null(), p, attrs);
    }

    #[test]
    fn alloc_honours_alignment() {
        let attrs = 12u64 << ALIGNMENT_SHIFT;
        let p = unsafe { XMemAlloc(100, attrs) };
        assert!(!p.is_null());
        assert_eq!(p as usize % 4096, 0);
        unsafe { XMemFree(p, attrs) };
        assert_eq!(unsafe { XMemIsToolsMemAvailable() }, 0);
    }

    /// The alias pool's labels (kind, flags, protection), as larp's `regions` knows them.
    const ALIAS_POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);
    /// The write-combined heap's.
    const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);
    /// A graphics heap's: flags 0x27 (32-bit), 64 KiB pages, committed.
    const GRAPHICS_HEAP: (u32, u64, u32) = (0x2040_3000, 0x27, 0x2404);

    /// The `reserved` events of `[at, at + len)`, as (kind, flags, protection, title placed).
    fn labels_of(at: usize, len: usize) -> Vec<(u32, u64, u32, bool)> {
        all_seen_in(at, at + len)
            .into_iter()
            .filter_map(|s| match s {
                Seen::Reserved(a, l, kind, flags, protect, placed) if (a, l) == (at, len) => {
                    Some((kind, flags, protect, placed))
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn observer_hears_the_labels_unchanged() {
        recording();
        for (kind, flags, protect) in [ALIAS_POOL, WC_HEAP, GRAPHICS_HEAP] {
            let len = 4 * PHYSICAL_PAGE;
            let at = unsafe { XMemVirtualAlloc(std::ptr::null_mut(), len, kind, flags, protect) };
            assert!(!at.is_null(), "{kind:#x} {flags:#x} {protect:#x}");
            let at = at as usize;
            assert_eq!(labels_of(at, len), [(kind, flags, protect, false)]);
            if flags & ADDRESS_32BIT != 0 {
                assert!(at + len <= 1 << 32);
            }
            nativ64::api_ms_win_core_memory::release(at).unwrap();
        }
    }

    #[test]
    fn title_placed_for_an_address_and_a_replaced_placeholder() {
        recording();
        let (kind, flags, protect) = ALIAS_POOL;
        let len = 2 * PHYSICAL_PAGE;
        let p = virtual_alloc(std::ptr::null_mut(), len, kind, flags, protect);
        assert!(!p.is_null());
        // a placeholder of 64 KiB pages replaced in place: the range stays reserved
        let replace = kind | MEM_REPLACE_PLACEHOLDER;
        assert_eq!(virtual_alloc(p, len, replace, flags, protect), p);
        // a commit at the title's address
        let commit = MEM_COMMIT;
        assert_eq!(virtual_alloc(p, len, commit, flags, RW), p);
        assert_eq!(
            labels_of(p as usize, len),
            [
                (kind, flags, protect, false),
                (replace, flags, protect, true),
                (commit, flags, RW, true),
            ]
        );
        nativ64::api_ms_win_core_memory::release(p as usize).unwrap();
    }

    #[test]
    fn commit_on_demand_leaves_the_range_reserved() {
        recording();
        let (kind, flags, protect) = WC_HEAP;
        let len = 4 * PHYSICAL_PAGE;
        let at = virtual_alloc(std::ptr::null_mut(), len, kind, flags, protect) as usize;
        assert_ne!(at, 0);
        // 2 MiB pages: aligned as asked
        assert!(at.is_multiple_of(2 * MIB));
        let info = nativ64::api_ms_win_core_memory::query_table_until(at, at + len).unwrap();
        assert_eq!((info.base, info.size, info.state), (at, len, MEM_RESERVE));
        assert_eq!(
            all_seen_in(at, at + len),
            [
                Seen::Reserved(at, len, kind, flags, protect, false),
                Seen::Allocated(at, len, false, protect),
                Seen::ReservedOnDemand(at, len, RW),
            ]
        );
        nativ64::api_ms_win_core_memory::release(at).unwrap();
        // a commit with the same labels at an address is not asked about (the observer would
        // say yes): committed as asked
        let base = virtual_alloc(std::ptr::null_mut(), len, MEM_RESERVE, flags, RW);
        assert!(!base.is_null());
        let commit = kind & !MEM_RESERVE;
        assert_eq!(virtual_alloc(base, len, commit, flags, protect), base);
        let b = base as usize;
        let info = nativ64::api_ms_win_core_memory::query_table_until(b, b + len).unwrap();
        assert_eq!(info.state, MEM_COMMIT);
        assert!(
            !all_seen_in(b, b + len)
                .iter()
                .any(|s| matches!(s, Seen::ReservedOnDemand(..)))
        );
        nativ64::api_ms_win_core_memory::release(b).unwrap();
    }

    #[test]
    fn reserved_comes_before_allocated() {
        recording();
        let len = PHYSICAL_PAGE;
        let at = virtual_alloc(
            std::ptr::null_mut(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            3,
            0x2404,
        );
        assert!(!at.is_null());
        let at = at as usize;
        assert_eq!(
            all_seen_in(at, at + len),
            [
                Seen::Reserved(at, len, MEM_RESERVE | MEM_COMMIT, 3, 0x2404, false),
                Seen::Allocated(at, len, true, 0x2404),
            ]
        );
        nativ64::api_ms_win_core_memory::release(at).unwrap();
    }

    /// [`mapped_pages`], tried until the pool is free of other tests' mapping calls.
    fn mapped(from: usize, to: usize) -> Vec<(usize, usize)> {
        for _ in 0..10_000 {
            let mut out = vec![(0, 0)];
            if mapped_pages(from, to, &mut out) {
                // what was there stays
                assert_eq!(out[0], (0, 0));
                return out.split_off(1);
            }
            std::thread::yield_now();
        }
        panic!("the pool stayed locked");
    }

    #[test]
    fn mapped_pages_lists_addresses_and_slots() {
        unsafe {
            let (b, pages) = region_with_pages(4, 4);
            assert!(unmap_pages(b + PHYSICAL_PAGE, 1));
            let slots: Vec<usize> = pages
                .iter()
                .map(|&n| n / (PHYSICAL_PAGE >> 12) - 1)
                .collect();
            let end = b + 4 * PHYSICAL_PAGE;
            assert_eq!(
                mapped(b, end),
                [
                    (b, slots[0]),
                    (b + 2 * PHYSICAL_PAGE, slots[2]),
                    (b + 3 * PHYSICAL_PAGE, slots[3])
                ]
            );
            // a page that starts before `from` is not listed; `to` is not included
            assert_eq!(
                mapped(b + 1, b + 3 * PHYSICAL_PAGE),
                [(b + 2 * PHYSICAL_PAGE, slots[2])]
            );
            // a range wider than the pool's views: the other way of looking, same answer
            let wide = mapped(b.saturating_sub(1 << 40), end);
            assert!(wide.is_sorted());
            assert_eq!(
                wide.iter()
                    .filter(|&&(a, _)| a >= b)
                    .copied()
                    .collect::<Vec<_>>(),
                mapped(b, end)
            );
            assert!(mapped(end, b).is_empty());
            // while a mapping call holds the pool: false, nothing pushed
            let held = pool_write();
            let mut out = Vec::new();
            assert!(!mapped_pages(b, end, &mut out));
            assert!(out.is_empty());
            drop(held);
            XMemFreePhysicalPages(4, pages.as_ptr());
            assert!(mapped(b, end).is_empty());
        }
    }
}
