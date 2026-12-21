//! `XCRDAPI.dll`: the console's DirectStorage. One export, `DStorageGetFactory`, returns the
//! factory; files, queues and status arrays hang off it as COM objects (`nativ64::com`).
//!
//! Slot orders and the request layout are the console's (they differ from the desktop SDK in
//! places). Factory: 3 (unused here), 4 OpenFile, 5 CreateStatusArray, 6 (CPU affinity, unused),
//! 7 SetDebugFlags, 8 SetStagingBufferSize, 9 (unused), 10 CreateQueue, 11..15 unused. File: 3
//! Close, 4 GetFileInformation. Status array: 3 IsComplete, 4 GetHResult. Queue: 3
//! EnqueueRequest, 4 EnqueueStatus, 5 EnqueueSignal, 6 Submit, 7 CancelRequestsWithTag, 8 Close,
//! 9 GetErrorEvent, 10 RetrieveErrorRecord, 11 Query, 12 EnqueueSetEvent (slot 12 follows the
//! desktop SDK's later interface; unconfirmed on the console).
//!
//! Behaviour: `Submit` hands the queued commands to the queue's own thread and returns; the
//! thread runs each submitted batch in order, one after the other, so status entries, signals,
//! events and the error event come in the order the title queued them, after `Submit` has
//! returned (`NATIV64_STORAGE_ASYNC=0`: `Submit` runs them on the calling thread before it
//! returns). Commands not submitted yet can be cancelled; `Close` drops them and waits for the
//! submitted ones. A read holds its file object until it has run. A read copies a memory
//! source or `pread`s a file into the destination address; a status entry gets the first
//! failure since the previous entry of its batch (or `S_OK`) and is pending from its enqueue;
//! an event command sets the event. A failed read also goes in the queue's error record and
//! signals the queue's error event.
//!
//! Options bit 0 (zlib): the source is read into a scratch buffer and inflated with libdeflate
//! into the destination, which `destination_size` bounds (the request has no separate
//! uncompressed size). A zlib-wrapped stream (valid header) and a raw deflate stream are both
//! accepted, and the first of each kind seen is logged. Output larger than the destination fails
//! with `ERROR_INSUFFICIENT_BUFFER`, corrupt or truncated data with `ERROR_INVALID_DATA`.
//!
//! Page destinations (bit 21): `destination` points at the title's list of page numbers, and
//! the read scatters its bytes to those pages. Which version of the list counts is unknown, so
//! `NATIV64_STORAGE_PAGES` picks it ([`page_mode`]): `read` (the default) reads the list in
//! title memory when the read runs, `submit` uses a copy taken at `Submit`, `enqueue` a copy
//! taken at `EnqueueRequest`. All three versions are kept whatever the mode ([`PageList`]).
//! [`page_list_counts`] counts the requests, the lists that differ between each pair of
//! versions, the lists on the enqueuing thread's stack, and the reads that ran without a
//! `Submit` copy. The first eight of each kind are printed with their first page numbers.
//!
//! BCPack (options bits 1..4: the BC format number) is unpacked by a decoder another crate
//! registers ([`set_bc_decoder`]: the decoder is GPL code and lives in the renderer's tree);
//! the console's order is zlib first, into `intermediate_size` bytes, then BCPack into
//! `destination_size`. With no decoder registered such a request fails with `E_NOTIMPL` and
//! its destination keeps whatever it held, as every one did until 2026-11-29: the title's
//! packed textures were never loaded. [`bc_counts`] counts both. A batch's BCPack reads of
//! files are unpacked ahead of their turn on several threads ([`unpack_ahead`],
//! `NATIV64_STORAGE_UNPACK_THREADS`, 4 unless set): unpacking is most of such a read's time
//! and they waited one behind the other for it. Each is still written, counted and listed at
//! its turn, by the queue's thread. [`storage_times`] says how long batches took from their
//! `Submit` and what unpacking cost.
//!
//! A renderer can own the destination of a read ([`set_destination_hooks`]): asked at the
//! enqueue of each read with an address destination, it says whether the range is the title's
//! (written as always, between the `kernel_write` calls), its own memory (written with nothing
//! announced) or no memory to write (the request fails with `E_INVALIDARG`), and keeps a token
//! with the request that it gets back once the read has run, before any later command of its
//! queue. A read into the renderer's own memory that never runs (cancelled, dropped by `Close`
//! or the queue's last release, enqueued on a closed queue) hands its token back once as failed,
//! with no lock of the queue held, so the renderer stops waiting for its bytes; a token of any
//! other place is dropped unrun with nothing said. [`destination_in_flight`] says whether an
//! enqueued read not yet run or dropped writes a range.
//!
//! Not done (TODO, all fail the request with `E_NOTIMPL`): the further transforms (bits 5..20), physical page sources (bit 23),
//! and GPU buffer/texture destinations. Page destinations (bit 21) scatter raw or inflated bytes
//! to the title's 64 KiB XMem pages. Fences: `EnqueueSignal` records
//! the fence and value ([`signals`]) but signals nothing, as no `ID3D12Fence` exists yet. The
//! error record is written as failure count, first failure HRESULT, command type, then the
//! request name (64 bytes) and a copy of the request; the real layout is unconfirmed.
//! Object IIDs other than the factory's are unknown: creation honours the IID asked for.

use nativ64::com::{
    release, ComObject, Guid, IUnknownVtbl, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL, E_POINTER,
    HRESULT, S_OK,
};
use nativ64::handles::{close_handle, create_event, reset_event, set_event, Handle};
use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub const E_PENDING: HRESULT = 0x8000_000Au32 as i32;
const ERROR_FILE_NOT_FOUND: HRESULT = 0x8007_0002u32 as i32;
const ERROR_PATH_NOT_FOUND: HRESULT = 0x8007_0003u32 as i32;
const ERROR_ACCESS_DENIED: HRESULT = 0x8007_0005u32 as i32;
const ERROR_GEN_FAILURE: HRESULT = 0x8007_001Fu32 as i32;
const ERROR_HANDLE_EOF: HRESULT = 0x8007_0026u32 as i32;
const ERROR_INSUFFICIENT_BUFFER: HRESULT = 0x8007_007Au32 as i32;
const ERROR_INVALID_HANDLE: HRESULT = 0x8007_0006u32 as i32;
const ERROR_INVALID_DATA: HRESULT = 0x8007_000Du32 as i32;

/// `{62959d11-d45f-4884-a0a3-f7862ea243ae}`: the console's factory interface.
pub const IID_FACTORY_X: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
/// `{6924ea0c-c3cd-4826-b10a-f64f4ed927c1}`: the desktop `IDStorageFactory`.
pub const IID_FACTORY: Guid = Guid::new(
    0x6924_ea0c,
    0xc3cd,
    0x4826,
    [0xb1, 0x0a, 0xf6, 0x4f, 0x4e, 0xd9, 0x27, 0xc1],
);
static FACTORY_IIDS: [Guid; 2] = [IID_FACTORY_X, IID_FACTORY];

// Request options (the console's layout).
const OPT_ZLIB: u64 = 1;
const OPT_BCPACK: u64 = 0x1e; // BCPack format (bits 1..4)
const OPT_TRANSFORMS: u64 = 0xffff << 5;
const OPT_PAGE_DESTINATION: u64 = 1 << 21;
const OPT_MEMORY_SOURCE: u64 = 1 << 22;
const OPT_PHYSICAL_SOURCE: u64 = 1 << 23;

/// `DSTORAGE_REQUEST` as the console's title builds it (0x48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Request {
    pub options: u64,
    /// A destination address (page numbers with `OPT_PAGE_DESTINATION`).
    pub destination: *mut c_void,
    pub page_offset: u64,
    pub destination_size: u32,
    /// A file object, or with `OPT_MEMORY_SOURCE` an address.
    pub source: *const c_void,
    pub offset: u64,
    pub source_size: u32,
    pub intermediate_size: u32,
    /// Matched by `CancelRequestsWithTag`.
    pub tag: u64,
    pub name: *const c_char,
}

/// The queue description (`DSTORAGE_QUEUE_DESC`, console layout).
#[repr(C)]
pub struct QueueDesc {
    pub source_type: u64,
    pub capacity: u16,
    pub priority: i8,
    pub name: *const c_char,
    pub unknown: u64,
}

// ------------------------------------------------------------------ HRESULT helper

fn from_errno(e: i32) -> HRESULT {
    match e {
        libc::ENOENT => ERROR_FILE_NOT_FOUND,
        libc::ENOTDIR => ERROR_PATH_NOT_FOUND,
        libc::EACCES | libc::EPERM => ERROR_ACCESS_DENIED,
        libc::EBADF => ERROR_INVALID_HANDLE,
        _ => ERROR_GEN_FAILURE,
    }
}

fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

// ------------------------------------------------------------------ status array

type StatusObj = ComObject<StatusVtbl, Vec<AtomicI32>>;

#[repr(C)]
pub struct StatusVtbl {
    unknown: IUnknownVtbl<StatusVtbl, Vec<AtomicI32>>,
    is_complete: unsafe extern "win64" fn(*mut StatusObj, u32) -> i32,
    get_hresult: unsafe extern "win64" fn(*mut StatusObj, u32) -> HRESULT,
}

unsafe extern "win64" fn status_hresult(this: *mut StatusObj, i: u32) -> HRESULT {
    let entries: &Vec<AtomicI32> = &(*this).data;
    entries
        .get(i as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

unsafe extern "win64" fn status_is_complete(this: *mut StatusObj, i: u32) -> i32 {
    i32::from(status_hresult(this, i) != E_PENDING)
}

static STATUS_VTBL: StatusVtbl = StatusVtbl {
    unknown: IUnknownVtbl::new(),
    is_complete: status_is_complete,
    get_hresult: status_hresult,
};

// ------------------------------------------------------------------ file

/// The descriptor, `-1` once closed.
pub struct FileState {
    fd: AtomicI32,
}

impl Drop for FileState {
    fn drop(&mut self) {
        let fd = self.fd.swap(-1, Ordering::AcqRel);
        if fd >= 0 {
            // SAFETY: we own the descriptor.
            drop(unsafe { OwnedFd::from_raw_fd(fd) });
        }
    }
}

type FileObj = ComObject<FileVtbl, FileState>;

#[repr(C)]
pub struct FileVtbl {
    unknown: IUnknownVtbl<FileVtbl, FileState>,
    close: unsafe extern "win64" fn(*mut FileObj),
    get_file_information: unsafe extern "win64" fn(*mut FileObj, *mut u8) -> HRESULT,
}

unsafe extern "win64" fn file_close(this: *mut FileObj) {
    let fd = (*this).data.fd.swap(-1, Ordering::AcqRel);
    if fd >= 0 {
        drop(OwnedFd::from_raw_fd(fd));
    }
}

/// Fills a `BY_HANDLE_FILE_INFORMATION` (52 bytes): normal attributes, the size, one link.
unsafe extern "win64" fn file_information(this: *mut FileObj, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let fd = (*this).data.fd.load(Ordering::Acquire);
    let mut st: libc::stat = std::mem::zeroed();
    if fd < 0 || libc::fstat(fd, &mut st) != 0 {
        return ERROR_INVALID_HANDLE;
    }
    let mut info = [0u8; 52];
    info[0..4].copy_from_slice(&0x80u32.to_le_bytes());
    let size = st.st_size as u64;
    info[36..40].copy_from_slice(&((size >> 32) as u32).to_le_bytes());
    info[40..44].copy_from_slice(&(size as u32).to_le_bytes());
    info[44..48].copy_from_slice(&1u32.to_le_bytes());
    std::ptr::copy_nonoverlapping(info.as_ptr(), out, info.len());
    S_OK
}

static FILE_VTBL: FileVtbl = FileVtbl {
    unknown: IUnknownVtbl::new(),
    close: file_close,
    get_file_information: file_information,
};

// ------------------------------------------------------------------ queue

/// Which copy of a page destination's list the read writes to (`NATIV64_STORAGE_PAGES`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PageMode {
    /// `read` (the default): the list as it is in title memory when the read runs.
    #[default]
    Read,
    /// `submit`: the list as it was when `Submit` handed the read over.
    Submit,
    /// `enqueue`: the list as it was at `EnqueueRequest`.
    Enqueue,
}

impl PageMode {
    pub fn name(self) -> &'static str {
        match self {
            PageMode::Read => "read",
            PageMode::Submit => "submit",
            PageMode::Enqueue => "enqueue",
        }
    }

    fn parse(v: &str) -> Option<PageMode> {
        [PageMode::Read, PageMode::Submit, PageMode::Enqueue]
            .into_iter()
            .find(|m| m.name() == v)
    }
}

/// `NATIV64_STORAGE_PAGES`, read once: `read` (default), `submit` or `enqueue`. An unknown
/// value means the default, said once.
pub fn page_mode() -> PageMode {
    static MODE: OnceLock<PageMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let Some(v) = std::env::var_os("NATIV64_STORAGE_PAGES") else {
            return PageMode::default();
        };
        let v = v.to_string_lossy();
        PageMode::parse(&v).unwrap_or_else(|| {
            eprintln!(
                "nativ64: NATIV64_STORAGE_PAGES={v:?} is not read, submit or enqueue; using {}",
                PageMode::default().name()
            );
            PageMode::default()
        })
    })
}

/// A page destination's list of page numbers as it was at the enqueue, at `Submit`, and when
/// the read ran.
struct PageList {
    /// One page number for each 64 KiB page the request may write ([`page_count`]).
    at_enqueue: Vec<usize>,
    /// Taken by `Submit`; `None` if the read ran without one.
    at_submit: Option<Vec<usize>>,
    /// The pages the read named, read in place just before it wrote them (as many as it
    /// wrote); `None` if the read failed before.
    at_read: Option<Vec<usize>>,
    /// Whether the list lay inside the enqueuing thread's stack (its TEB's bounds).
    on_stack: bool,
}

// Indexes into [`PAGE_LISTS`].
const PL_RUN: usize = 0;
const PL_ENQUEUE_SUBMIT: usize = 1;
const PL_SUBMIT_READ: usize = 2;
const PL_ENQUEUE_READ: usize = 3;
const PL_ON_STACK: usize = 4;
const PL_NO_SUBMIT: usize = 5;
const PL_ENQUEUED: usize = 6;

/// Since the start, indexed by the `PL_` constants: page-destination requests run; lists that
/// differ between the enqueue and `Submit`, `Submit` and the read, the enqueue and the read;
/// lists on the enqueuing thread's stack; reads run without a `Submit` copy; page-destination
/// requests enqueued (with a renderer that owns the pager none should come).
static PAGE_LISTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`PAGE_LISTS`] and the mode, for a periodic line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageListCounts {
    pub mode: PageMode,
    pub requests: u64,
    pub enqueue_submit: u64,
    pub submit_read: u64,
    pub enqueue_read: u64,
    pub on_stack: u64,
    pub no_submit: u64,
    /// Page-destination requests enqueued (counted whether or not they ran).
    pub enqueued: u64,
}

pub fn page_list_counts() -> PageListCounts {
    let n = |i: usize| PAGE_LISTS[i].load(Ordering::Relaxed);
    PageListCounts {
        mode: page_mode(),
        requests: n(PL_RUN),
        enqueue_submit: n(PL_ENQUEUE_SUBMIT),
        submit_read: n(PL_SUBMIT_READ),
        enqueue_read: n(PL_ENQUEUE_READ),
        on_stack: n(PL_ON_STACK),
        no_submit: n(PL_NO_SUBMIT),
        enqueued: n(PL_ENQUEUED),
    }
}

/// The first four page numbers of a list, in hex (`none` without the list).
fn first_pages(list: Option<&[usize]>) -> String {
    let Some(l) = list else {
        return "none".into();
    };
    let mut s: Vec<String> = l.iter().take(4).map(|p| format!("{p:#x}")).collect();
    if l.len() > 4 {
        s.push("…".into());
    }
    format!("[{}]", s.join(" "))
}

/// Whether two lists differ in the pages both name (a read names only those it wrote, the
/// prefix of the longer list).
fn differ(a: &[usize], b: &[usize]) -> bool {
    let n = a.len().min(b.len());
    a[..n] != b[..n]
}

/// The calling thread's stack as its TEB records it (`StackLimit`, `StackBase`), if the thread
/// has one (a title thread: GS holds its TEB; a host thread has none).
fn stack_bounds() -> Option<(usize, usize)> {
    const ARCH_GET_GS: libc::c_int = 0x1004;
    let mut teb: usize = 0;
    // SAFETY: arch_prctl writes the GS base into `teb`.
    if unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut teb as *mut usize) } != 0 || teb == 0 {
        return None;
    }
    // SAFETY: GS of a title thread is its TEB, whose NT_TIB holds StackBase at 8 and
    // StackLimit at 0x10.
    let (base, limit) = unsafe { (*((teb + 8) as *const usize), *((teb + 0x10) as *const usize)) };
    (limit < base).then_some((limit, base))
}

impl PageList {
    /// The list of a page-destination request, read now (one page number for each 64 KiB page
    /// the read may write, [`page_count`]).
    unsafe fn now(r: &Request) -> Vec<usize> {
        std::slice::from_raw_parts(r.destination.cast::<usize>(), page_count(r)).to_vec()
    }

    /// At the enqueue: the first copy, and whether the list is on the calling thread's stack.
    unsafe fn at_enqueue(r: &Request) -> Option<PageList> {
        if r.options & OPT_PAGE_DESTINATION == 0 || r.destination.is_null() {
            return None;
        }
        let pages = PageList::now(r);
        let at = r.destination as usize;
        let end = at + pages.len() * size_of::<usize>();
        let on_stack = stack_bounds().is_some_and(|(lo, hi)| lo <= at && end <= hi);
        Some(PageList {
            at_enqueue: pages,
            at_submit: None,
            at_read: None,
            on_stack,
        })
    }

    /// The copy the read writes to in `mode` (for `read`, the caller reads the list in place).
    /// `submit` without a `Submit` copy falls back to the list in place.
    fn copy_for(&self, mode: PageMode) -> Option<&[usize]> {
        match mode {
            PageMode::Read => None,
            PageMode::Submit => self.at_submit.as_deref(),
            PageMode::Enqueue => Some(&self.at_enqueue),
        }
    }

    /// After the read: counts the request and how its three copies compare; the first few of
    /// each kind are said.
    fn account(&self, r: &Request, mode: PageMode) {
        let count = |i: usize| PAGE_LISTS[i].fetch_add(1, Ordering::Relaxed) + 1;
        let request = count(PL_RUN);
        let read = self.at_read.as_deref();
        let submit = self.at_submit.as_deref();
        let kinds = [
            (PL_ENQUEUE_SUBMIT, submit.is_some_and(|s| s != self.at_enqueue.as_slice()), "enqueue→submit"),
            (PL_SUBMIT_READ, submit.zip(read).is_some_and(|(s, d)| differ(s, d)), "submit→read"),
            (PL_ENQUEUE_READ, read.is_some_and(|d| differ(&self.at_enqueue, d)), "enqueue→read"),
            (PL_ON_STACK, self.on_stack, "on the enqueuing thread's stack"),
            (PL_NO_SUBMIT, submit.is_none(), "no Submit copy"),
        ];
        let mut said = Vec::new();
        let mut say = false;
        for (i, hit, what) in kinds {
            if hit {
                let n = count(i);
                say |= n <= 8;
                said.push(format!("{what} #{n}"));
            }
        }
        if !say {
            return;
        }
        let used = match (mode, submit) {
            (PageMode::Read, _) => "the list in place at the read",
            (PageMode::Submit, Some(_)) => "the Submit copy",
            (PageMode::Submit, None) => "the list in place at the read (no Submit copy)",
            (PageMode::Enqueue, _) => "the enqueue copy",
        };
        eprintln!(
            "nativ64: DirectStorage page list at {:#x} ({} pages; {}): enqueue {}, submit {}, read {}; the read \
             used {} (request {request})",
            r.destination as usize,
            self.at_enqueue.len(),
            said.join(", "),
            first_pages(Some(&self.at_enqueue)),
            first_pages(submit),
            first_pages(read),
            used,
        );
    }
}

/// The 64 KiB pages a page-destination request may write: from `page_offset`, `source_size`
/// bytes, or up to `destination_size` when inflated (the output size is known only then).
fn page_count(r: &Request) -> usize {
    use crate::xmem::PHYSICAL_PAGE;
    let offset = (r.page_offset as usize) & (PHYSICAL_PAGE - 1);
    let bytes = if r.options & OPT_ZLIB != 0 {
        r.destination_size as usize
    } else {
        (r.source_size as usize).min(r.destination_size as usize)
    };
    (offset + bytes).div_ceil(PHYSICAL_PAGE)
}

// ------------------------------------------------------------------ destination hooks

mod destinations;
mod inflate_cache;
pub mod inflate_store;

/// The inflate cache's line for the periodic storage log, when the cache is on.
pub fn inflate_cache_summary() -> Option<String> {
    inflate_cache::global().map(|c| c.summary())
}

/// The inflate store's line for the periodic storage log, when the store is on.
pub fn inflate_store_summary() -> Option<String> {
    inflate_store::global().map(|s| s.summary())
}

/// Where a read's address destination lies, as the destination hook says at its enqueue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Title memory: written between the `kernel_write` calls, as without hooks.
    Title,
    /// The renderer's own memory: written with nothing announced.
    Own,
    /// No memory to write: the request fails with `E_INVALIDARG`.
    Refused,
}

/// What the hook keeps with a request from its enqueue to its end. If the request never runs,
/// a `Place::Own` read calls `ended` with `ok` false even without a token; other tokens are dropped.
pub type Kept = Box<dyn std::any::Any + Send>;

pub struct DestinationHooks {
    /// At EnqueueRequest, for a request without OPT_PAGE_DESTINATION: where `[at, at + len)` lies.
    pub enqueue: fn(at: usize, len: usize) -> (Place, Option<Kept>),
    /// After the request ran (or failed), on the queue's thread, before any later command of its queue.
    /// Also, with `ok` false, for a `Place::Own` read dropped unrun (cancelled, dropped by `Close`
    /// or the queue's last release, enqueued on a closed queue): on the thread that dropped it,
    /// with no lock of the queue held. Once for each read either way: a read that has run, or
    /// was submitted and is still to run, cannot be dropped. Calling Close on the running
    /// queue here only requests closure: the hook cannot use its own return as a drain
    /// fence. An ordinary Close outside the batch waits before destinations may be freed.
    pub ended: fn(kept: Option<Kept>, ok: bool),
}

static DESTINATION_HOOKS: OnceLock<DestinationHooks> = OnceLock::new();

// ------------------------------------------------------------------ page hooks

/// A request's tag from the host that owns the title's physical pages (for the vkx renderer: the
/// streamed texture a read belongs to), taken at EnqueueRequest on the enqueuing thread. Opaque
/// here: carried unchanged to [`PageHooks::write`] and [`PageHooks::completed`].
pub type RequestTag = [u64; 12];

/// What a read did, for [`PageHooks::completed`].
pub struct Completed<'a> {
    pub tag: Option<&'a RequestTag>,
    /// The source file's descriptor, or -1 for a memory source.
    pub file_fd: i32,
    pub file_offset: u64,
    pub destination_size: u32,
    /// An address destination, or 0 for a page destination.
    pub destination: usize,
    /// A page destination's page numbers as the read used them (empty for an address).
    pub pages: &'a [usize],
    pub page_offset: u32,
    pub hresult: HRESULT,
}

/// A host whose memory manager owns the title's physical pages (not this crate's XMem) takes
/// page-destination reads: each read's bytes go to [`write`](Self::write) instead of this
/// crate's page pool. Without these hooks nothing changes.
/// A request's destination as EnqueueRequest saw it, for [`PageHooks::tag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Enqueued {
    /// Page numbers (`OPT_PAGE_DESTINATION`): `destination` is the address of the title's page
    /// list, `page_offset` the offset in its first page. Otherwise `destination` is an address.
    pub page_destination: bool,
    pub destination: usize,
    pub page_offset: u64,
    pub destination_size: u32,
}

pub struct PageHooks {
    /// At EnqueueRequest, on the enqueuing thread: the request's tag, if it has one. A read the
    /// title splits into several requests is enqueued in order; the host places each by its
    /// destination (where it lies in the enclosing read).
    pub tag: fn(&Enqueued) -> Option<RequestTag>,
    /// Writes a page-destination read's bytes: `pages` one page number for each 64 KiB the
    /// bytes cover from `offset` in the first. On the queue's thread, before anything later of
    /// its queue. An error fails the read.
    pub write: fn(pages: &[usize], offset: usize, data: &[u8], tag: Option<&RequestTag>) -> Result<(), HRESULT>,
    /// After each read ran or failed (also an address destination), on the queue's thread,
    /// before anything later of its queue.
    pub completed: fn(&Completed),
    /// A tagged read to an address destination, once its bytes are in title memory: the host
    /// takes them as it takes a page read's (the vkx renderer stages a streamed texture's
    /// texels from them). On the queue's thread, before [`completed`](Self::completed).
    pub stage: fn(data: &[u8], tag: &RequestTag),
}

/// Tagged reads by destination and packing, since the start: (page, plain), (page, packed),
/// (address, plain), (address, packed). Packed: zlib or BCPack.
static TAGGED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`TAGGED`]'s counts.
pub fn tagged_reads() -> [u64; 4] {
    std::array::from_fn(|i| TAGGED[i].load(Ordering::Relaxed))
}

static PAGE_HOOKS: OnceLock<PageHooks> = OnceLock::new();

/// Sets the page hooks, once for the process: false if they were set already.
pub fn set_page_hooks(hooks: PageHooks) -> bool {
    PAGE_HOOKS.set(hooks).is_ok()
}

#[cfg(test)]
thread_local! {
    /// A test's page hooks for its own thread, in place of the process's (tests share it).
    static TEST_PAGE_HOOKS: std::cell::Cell<Option<&'static PageHooks>> = const { std::cell::Cell::new(None) };
}

fn page_hooks() -> Option<&'static PageHooks> {
    #[cfg(test)]
    if let Some(h) = TEST_PAGE_HOOKS.with(|t| t.get()) {
        return Some(h);
    }
    PAGE_HOOKS.get()
}

/// Sets the destination hooks, once for the process: false if they were set already. A read
/// enqueued before keeps the behaviour of no hooks (its destination is the title's).
pub fn set_destination_hooks(hooks: DestinationHooks) -> bool {
    DESTINATION_HOOKS.set(hooks).is_ok()
}

/// The address ranges of the reads enqueued and not yet run or dropped.
static IN_FLIGHT: std::sync::LazyLock<Mutex<destinations::Destinations>> =
    std::sync::LazyLock::new(Default::default);

fn in_flight() -> std::sync::MutexGuard<'static, destinations::Destinations> {
    IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether a read enqueued and not yet run, cancelled or dropped by its queue's close writes
/// title memory in `[at, at + len)` by address (not a page destination). Takes only the
/// index's own lock, held for a lookup: a pager may ask under its own lock.
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    in_flight().meets(at, len)
}

/// A read's entry in the in-flight index, removed when it is dropped: after the read has run,
/// or with the read when it is cancelled or its queue closed.
struct InFlight((usize, usize));

impl InFlight {
    fn add(range: (usize, usize)) -> InFlight {
        in_flight().add(Some(range));
        InFlight(range)
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        in_flight().remove(Some(self.0));
    }
}

/// A consumed callback may already have changed renderer state. Never retry it, and
/// never let it unwind into a title COM call or out of the queue thread.
fn guarded<T>(what: &str, f: impl FnOnce() -> T) -> Option<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(result) => Some(result),
        Err(_) => {
            use std::io::Write;
            let _ = writeln!(std::io::stderr(), "nativ64: DirectStorage {what} panicked");
            None
        }
    }
}

/// One enqueue-time COM reference, including when a batch unwinds.
struct Reference<V: 'static, T: 'static>(*mut ComObject<V, T>);

impl<V, T> Reference<V, T> {
    unsafe fn retain(object: *mut ComObject<V, T>) -> Self {
        nativ64::com::add_ref(object);
        Self(object)
    }
}

impl<V, T> Drop for Reference<V, T> {
    fn drop(&mut self) {
        // SAFETY: retain acquired this reference; it is released exactly here.
        unsafe { release(self.0) };
    }
}

/// Drop runs without the queue lock. The callback goes first, while both the range
/// and the source file are still live. Taking `callback` commits to one invocation.
#[derive(Default)]
struct Held {
    place: Option<Place>,
    /// The request's tag ([`PageHooks::tag`]), when page hooks are set.
    tag: Option<RequestTag>,
    callback: Option<Option<Kept>>,
    _in_flight: Option<InFlight>,
    _file: Option<Reference<FileVtbl, FileState>>,
}

impl Held {
    unsafe fn at_enqueue(r: &Request) -> Held {
        let mut held = Held::default();
        held._file = source_file(r).map(|f| Reference::retain(f));
        if let Some(h) = page_hooks() {
            let e = Enqueued {
                page_destination: r.options & OPT_PAGE_DESTINATION != 0,
                destination: r.destination as usize,
                page_offset: r.page_offset,
                destination_size: r.destination_size,
            };
            held.tag = guarded("page tag", || (h.tag)(&e)).flatten();
        }
        if r.options & OPT_PAGE_DESTINATION != 0 {
            PAGE_LISTS[PL_ENQUEUED].fetch_add(1, Ordering::Relaxed);
            return held;
        }
        let range = (r.destination as usize, r.destination_size as usize);
        held._in_flight = Some(InFlight::add(range));
        if let Some(h) = DESTINATION_HOOKS.get() {
            if let Some((place, token)) = guarded("destination enqueue", || (h.enqueue)(range.0, range.1)) {
                held.place = Some(place);
                held.callback = Some(token);
            } else {
                // No placement answer: neither write the range nor invent a token.
                held.place = Some(Place::Refused);
            }
        }
        held
    }

    fn place(&self) -> Place {
        self.place.unwrap_or(Place::Title)
    }

    fn ended(mut self, ok: bool) -> Result<(), HRESULT> {
        if let Some(token) = self.callback.take() {
            guarded("destination ended", || (DESTINATION_HOOKS.get().unwrap().ended)(token, ok))
                .ok_or(ERROR_GEN_FAILURE)?;
        }
        Ok(())
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(token) = self.callback.take() {
            guarded("destination discard", || {
                if self.place == Some(Place::Own) {
                    (DESTINATION_HOOKS.get().unwrap().ended)(token, false);
                } else {
                    // The renderer also implements the token's destructor.
                    drop(token);
                }
            });
        }
    }
}

// Most commands are reads. Keep requests inline instead of allocating each read separately.
#[expect(clippy::large_enum_variant)]
enum Command {
    /// A read: the request, its name, a page destination's list, what it holds until its end.
    Read(Request, String, Option<PageList>, Held),
    Status(Reference<StatusVtbl, Vec<AtomicI32>>, u32),
    Signal(usize, u64),
    Event(Handle),
}
// SAFETY: the pointers name title memory and our own objects, valid until the title has seen the
// commands complete.
unsafe impl Send for Command {}

/// The first failure of a queue since the record was last retrieved.
#[derive(Clone)]
struct Failure {
    hresult: HRESULT,
    command_type: u32,
    name: String,
    request: Option<Request>,
}
unsafe impl Send for Failure {}

#[derive(Default)]
struct QueueInner {
    pending: Vec<Command>,
    closed: bool,
    failures: u32,
    first: Option<Failure>,
    signals: Vec<(usize, u64)>,
}

#[derive(Default)]
pub struct QueueState {
    inner: Mutex<QueueInner>,
    error_event: AtomicUsize,
    /// `Submit` hands the commands to [`worker`](Self::worker) (see [`asynchronous`]).
    asynchronous: bool,
    /// A test's decoder for this queue's BCPack reads, in place of the registered one (one
    /// test wants none registered, and the tests share the process).
    #[cfg(test)]
    decoder: Option<BcDecode>,
    #[cfg(test)]
    detached: Option<tests::Gate>,
    #[cfg(test)]
    closing: Option<std::sync::mpsc::Sender<()>>,
    /// Which copy of a page list a read writes to ([`page_mode`]).
    pages: PageMode,
    /// Independent of the COM object's lifetime: retirement follows the batch's Release.
    work: Arc<Worker>,
    /// Whether the worker thread could be started. On failure Submit runs inline.
    worker_started: OnceLock<bool>,
}

impl Drop for QueueState {
    fn drop(&mut self) {
        // Released without `Close`: what was not submitted is dropped as `Close` drops it.
        let pending = std::mem::take(&mut self.inner.get_mut().unwrap_or_else(|e| e.into_inner()).pending);
        drop(pending);
        if self.worker_started.get() == Some(&true) {
            self.work.lock().ended = true;
            self.work.changed.notify_all();
        }
        let h = *self.error_event.get_mut();
        if h != 0 {
            close_handle(h);
        }
    }
}

/// Whether `Submit` returns at once and a thread of the queue runs the commands, in order
/// (`NATIV64_STORAGE_ASYNC`, on unless `0`), or `Submit` runs them before it returns.
fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("NATIV64_STORAGE_ASYNC").is_none_or(|v| v != "0"))
}

/// The submitted batches of one queue, which its thread runs one after the other.
#[derive(Default)]
struct Worker {
    state: Mutex<WorkerState>,
    // Dropped only when the worker thread and the queue have both let go of Worker.
    #[cfg(test)]
    lifetime: OnceLock<std::sync::mpsc::Sender<()>>,
    /// A batch came, a batch finished, or the queue is gone.
    changed: Condvar,
}

#[derive(Default)]
struct WorkerState {
    /// Each with the time of its `Submit`.
    batches: VecDeque<(std::time::Instant, Vec<Command>)>,
    /// Detached but not yet retired, including handoff and inline execution.
    outstanding: usize,
    /// The queue object is gone: the thread ends (no batch can be left, each holds a
    /// reference to the queue).
    ended: bool,
}

impl Worker {
    fn lock(&self) -> std::sync::MutexGuard<'_, WorkerState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The thread: each batch holds a reference to the queue, dropped once it has run, so
    /// the queue is never touched between batches.
    fn run(self: Arc<Self>, q: usize) {
        loop {
            let batch = {
                let mut s = self.lock();
                loop {
                    if let Some(b) = s.batches.pop_front() {
                        break b;
                    }
                    if s.ended {
                        return;
                    }
                    s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner());
                }
            };
            let (submitted, batch) = batch;
            // SAFETY: the batch's reference keeps the queue alive until the release.
            unsafe {
                run(q as Q, batch);
                release::<QueueVtbl, QueueState>(q as Q);
            }
            batch_done(submitted);
            self.retire();
        }
    }

    fn retire(&self) {
        let mut s = self.lock();
        s.outstanding -= 1;
        if s.outstanding == 0 {
            self.changed.notify_all();
        }
    }
}

/// Runs first on a queue's worker thread. With `low`, it lowers the thread to the title's
/// lowest priority (`NATIV64_STORAGE_LOW_PRIORITY`) and never raises it. Without `low`, it makes
/// no system call. The unpack threads of a batch inherit the value from this thread. When the
/// call fails, this logs one line and the thread keeps its priority.
fn prepare_worker_thread(low: bool) {
    if !low {
        return;
    }
    if let Err(errno) = nativ64::handles::lower_current_thread_to_lowest() {
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!("nativ64: storage low priority refused (errno {errno}); the storage threads keep their priority");
        }
    }
}

/// The queue's worker, started on first use; `None` for a synchronous queue or when no thread
/// could be started.
unsafe fn worker(q: Q) -> Option<Arc<Worker>> {
    let st = &(*q).data;
    if !st.asynchronous {
        return None;
    }
    st.worker_started.get_or_init(|| {
        let thread = st.work.clone();
        let at = q as usize;
        std::thread::Builder::new()
            .name("nativ64-storage".into())
            .spawn(move || {
                prepare_worker_thread(nativ64::handles::storage_low_priority());
                thread.run(at)
            })
            .is_ok()
    }).then(|| st.work.clone())
}

/// Returns once all detached batches, inline or asynchronous, have retired.
unsafe fn wait_idle(q: Q) {
    let st = &(*q).data;
    let work = &st.work;
    let mut s = work.lock();
    while s.outstanding != 0 {
        #[cfg(test)]
        if let Some(entered) = &st.closing {
            let _ = entered.send(());
        }
        s = work.changed.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

type QueueObj = ComObject<QueueVtbl, QueueState>;
type Q = *mut QueueObj;

#[repr(C)]
pub struct QueueVtbl {
    unknown: IUnknownVtbl<QueueVtbl, QueueState>,
    enqueue_request: unsafe extern "win64" fn(Q, *const Request),
    enqueue_status: unsafe extern "win64" fn(Q, *mut StatusObj, u32),
    enqueue_signal: unsafe extern "win64" fn(Q, *mut c_void, u64),
    submit: unsafe extern "win64" fn(Q),
    cancel_requests_with_tag: unsafe extern "win64" fn(Q, u64, u64),
    close: unsafe extern "win64" fn(Q),
    get_error_event: unsafe extern "win64" fn(Q) -> Handle,
    retrieve_error_record: unsafe extern "win64" fn(Q, *mut u8),
    query: unsafe extern "win64" fn(Q, *mut c_void),
    enqueue_set_event: unsafe extern "win64" fn(Q, Handle),
}

fn lock(q: &QueueState) -> std::sync::MutexGuard<'_, QueueInner> {
    q.inner.lock().unwrap_or_else(|e| e.into_inner())
}

unsafe fn text(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

/// The file object a read takes its bytes from, if it reads a file.
fn source_file(r: &Request) -> Option<*mut FileObj> {
    (r.options & (OPT_MEMORY_SOURCE | OPT_PHYSICAL_SOURCE) == 0 && !r.source.is_null())
        .then_some(r.source as *mut FileObj)
}

unsafe fn push(q: Q, c: Command) {
    let mut g = lock(&(*q).data);
    if g.closed {
        drop(g);
        drop(c);
        return;
    }
    g.pending.push(c);
}

unsafe extern "win64" fn q_enqueue_request(q: Q, r: *const Request) {
    if let Some(r) = r.as_ref() {
        let name = text(r.name);
        // The page numbers as they are now (one of three copies, see `PageMode`).
        let pages = PageList::at_enqueue(r);
        // Where an address destination lies, and its entry in the in-flight index.
        let held = Held::at_enqueue(r);
        push(q, Command::Read(*r, name, pages, held));
    }
}

unsafe extern "win64" fn q_enqueue_status(q: Q, a: *mut StatusObj, index: u32) {
    let Some(entry) = a.as_ref().and_then(|a| a.data.get(index as usize)) else {
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    push(q, Command::Status(Reference::retain(a), index));
}

unsafe extern "win64" fn q_enqueue_signal(q: Q, fence: *mut c_void, value: u64) {
    push(q, Command::Signal(fence as usize, value));
}

unsafe extern "win64" fn q_enqueue_set_event(q: Q, event: Handle) {
    push(q, Command::Event(event));
}

/// Fills `dst` from the request's source: a memory address, or the file at `r.offset`.
unsafe fn read_source(r: &Request, dst: &mut [u8]) -> Result<(), HRESULT> {
    let len = dst.len();
    if r.options & OPT_MEMORY_SOURCE != 0 {
        std::ptr::copy(r.source as *const u8, dst.as_mut_ptr(), len);
        return Ok(());
    }
    let fd = (*(r.source as *const FileObj))
        .data
        .fd
        .load(Ordering::Acquire);
    if fd < 0 {
        return Err(ERROR_INVALID_HANDLE);
    }
    let mut done = 0usize;
    while done < len {
        let n = libc::pread(
            fd,
            dst.as_mut_ptr().add(done) as *mut c_void,
            len - done,
            (r.offset + done as u64) as libc::off_t,
        );
        if n < 0 {
            if errno() == libc::EINTR {
                continue;
            }
            if errno() == libc::EFAULT {
                nativ64::kernel_write::faulted(dst.as_ptr() as usize + done, len - done);
            }
            return Err(from_errno(errno()));
        }
        if n == 0 {
            return Err(ERROR_HANDLE_EOF);
        }
        done += n as usize;
    }
    FILE_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    Ok(())
}

/// Bytes read from files by [`read_source`] since the start (a cache hit reads none).
static FILE_BYTES: AtomicU64 = AtomicU64::new(0);

/// What the storage read since the start, for the HUD: bytes from files, and the inflate cache's
/// bound, use, hits, misses and bytes served (all zero when the cache is off).
///
/// With the inflate store on ([`inflate_store`]), its hits count as cache hits and their bytes
/// as hit bytes and as file bytes (they are read from the store's files); the misses are the
/// reads that neither the RAM cache nor the store held. Without the RAM cache, the bound is the
/// store's size cap and the use its size on disk, so the HUD's cache row shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReadCounts {
    pub file_bytes: u64,
    pub cache_limit: u64,
    pub cache_used: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_hit_bytes: u64,
}

/// The running counts of [`ReadCounts`].
pub fn read_counts() -> ReadCounts {
    let mut c = ReadCounts { file_bytes: FILE_BYTES.load(Ordering::Relaxed), ..ReadCounts::default() };
    if let Some(cache) = inflate_cache::global() {
        (c.cache_hits, c.cache_misses) = cache.counts();
        c.cache_limit = cache.limit();
        c.cache_used = cache.bytes();
        c.cache_hit_bytes = cache.hit_bytes();
    }
    if let Some(store) = inflate_store::global() {
        add_store_counts(&mut c, store.counts(), store.hit_bytes(), (store.disk_bytes(), store.cap_bytes()));
    }
    c
}

/// Folds the inflate store's hits, misses, hit bytes, size on disk and cap into `c` (see
/// [`ReadCounts`]). The store is asked only after the RAM cache missed, so its misses are the
/// reads neither held.
fn add_store_counts(c: &mut ReadCounts, (hits, misses): (u64, u64), hit_bytes: u64, (disk, cap): (u64, u64)) {
    c.cache_hits += hits;
    c.cache_misses = misses;
    c.cache_hit_bytes += hit_bytes;
    c.file_bytes += hit_bytes;
    if c.cache_limit == 0 {
        c.cache_limit = cap.max(disk).max(1);
        c.cache_used = disk;
    }
}

/// True when `data` starts with a valid zlib header (deflate method, 32 KiB window at most,
/// header check divisible by 31, no preset dictionary).
fn has_zlib_header(data: &[u8]) -> bool {
    match data {
        [cmf, flg, ..] => {
            cmf & 0x0f == 8 && cmf >> 4 <= 7 && flg & 0x20 == 0 && {
                (u32::from(*cmf) << 8 | u32::from(*flg)) % 31 == 0
            }
        }
        _ => false,
    }
}

/// Largest scratch buffer a thread keeps between calls (4 MiB). A larger output uses a buffer that
/// is freed after the call. The bound keeps the memory of each worker thread small.
const INFLATE_SCRATCH_KEEP: usize = 4 << 20;

thread_local! {
    /// The libdeflate decompressor of this thread. It is freed with the thread.
    static DECOMPRESSOR: std::cell::RefCell<libdeflater::Decompressor> =
        std::cell::RefCell::new(libdeflater::Decompressor::new());
    /// Output buffer of [`inflate`]. libdeflate overwrites bytes past the decoded end inside the
    /// output buffer, so it never decodes into title memory directly.
    static INFLATE_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Inflates `src` into `dst` and returns the output size. A zlib-wrapped stream is detected by its
/// header; anything else is raw deflate (a stream that fails as zlib is retried raw, and the
/// zlib error stands if the retry fails). Output beyond `dst` is `ERROR_INSUFFICIENT_BUFFER`;
/// corrupt or truncated data is `ERROR_INVALID_DATA`. Bytes after the end of the stream are
/// ignored. `dst` is written only up to the decoded size.
fn inflate(src: &[u8], dst: &mut [u8]) -> Result<usize, HRESULT> {
    use libdeflater::DecompressionError;
    static LOGGED: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
    let zlib = has_zlib_header(src);
    let decode = |d: &mut libdeflater::Decompressor, out: &mut [u8]| {
        let mut res = if zlib { d.zlib_decompress(src, out) } else { d.deflate_decompress(src, out) };
        let mut wrapped = zlib;
        if zlib && res.is_err() {
            if let Ok(n) = d.deflate_decompress(src, out) {
                res = Ok(n);
                wrapped = false;
            }
        }
        (res, wrapped)
    };
    let (res, wrapped) = DECOMPRESSOR.with(|d| {
        let d = &mut *d.borrow_mut();
        if dst.len() > INFLATE_SCRATCH_KEEP {
            let mut big = vec![0u8; dst.len()];
            let (res, wrapped) = decode(d, &mut big);
            if let Ok(n) = res {
                dst[..n].copy_from_slice(&big[..n]);
            }
            return (res, wrapped);
        }
        INFLATE_SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            if s.len() < dst.len() {
                s.resize(dst.len(), 0);
            }
            let (res, wrapped) = decode(d, &mut s[..dst.len()]);
            if let Ok(n) = res {
                dst[..n].copy_from_slice(&s[..n]);
            }
            (res, wrapped)
        })
    });
    match res {
        Ok(n) => {
            LOGGED[usize::from(wrapped)].call_once(|| {
                eprintln!(
                    "nativ64: DirectStorage compressed data is {}",
                    if wrapped {
                        "zlib-wrapped"
                    } else {
                        "raw deflate"
                    }
                );
            });
            Ok(n)
        }
        Err(DecompressionError::InsufficientSpace) => Err(ERROR_INSUFFICIENT_BUFFER),
        Err(DecompressionError::BadData) => Err(ERROR_INVALID_DATA),
    }
}

/// Unpacks BCPack data of BC format `bc` into `out` (exactly its length): false if the data
/// is not valid. See [`set_bc_decoder`].
pub type BcDecode = fn(bc: u8, source: &[u8], out: &mut [u8]) -> bool;

static BC_DECODER: std::sync::OnceLock<BcDecode> = std::sync::OnceLock::new();

/// Registers the BCPack decoder (once; later calls change nothing). Without one, requests
/// with a BC format in their options fail with `E_NOTIMPL`.
pub fn set_bc_decoder(decode: BcDecode) {
    let _ = BC_DECODER.set(decode);
}

/// Whether a BCPack decoder is registered.
pub fn has_bc_decoder() -> bool {
    BC_DECODER.get().is_some()
}

/// BCPack requests since the start: unpacked, their bytes, refused for want of a decoder,
/// and failed as invalid data.
static BC_COUNTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// See [`BC_COUNTS`].
pub fn bc_counts() -> [u64; 4] {
    BC_COUNTS.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed))
}

static BC_LOG: std::sync::OnceLock<Mutex<std::io::LineWriter<std::fs::File>>> = std::sync::OnceLock::new();

/// Starts a list of the BCPack requests in the file at `path` (once; later calls change
/// nothing), one line each, tab-separated: number, BC format, options, the source file (`-`
/// for a memory source), its offset, bytes read, bytes between, bytes out, the page offset,
/// the tag, `ok` or `failed`, the request's name. With it a texture the title read can be
/// unpacked again from the title's files outside a run.
pub fn set_bc_log(path: &std::path::Path) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let _ = BC_LOG.set(Mutex::new(std::io::LineWriter::new(file)));
    Ok(())
}

/// One line of [`set_bc_log`]'s list.
///
/// # Safety
/// `r` is a request being run: its source is a file object unless the memory option is set,
/// and its name is null or a C string.
unsafe fn bc_log(r: &Request, n: u64, done: bool) {
    use std::io::Write;
    let Some(log) = BC_LOG.get() else { return };
    let source = if r.options & OPT_MEMORY_SOURCE != 0 || r.source.is_null() {
        "-".to_owned()
    } else {
        let fd = (*(r.source as *const FileObj)).data.fd.load(Ordering::Acquire);
        std::fs::read_link(format!("/proc/self/fd/{fd}"))
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "?".to_owned())
    };
    let name = if r.name.is_null() {
        std::borrow::Cow::Borrowed("")
    } else {
        std::ffi::CStr::from_ptr(r.name).to_string_lossy()
    };
    let mut log = log.lock().unwrap_or_else(|e| e.into_inner());
    let _ = writeln!(
        log,
        "{n}\t{}\t{:#x}\t{source}\t{}\t{}\t{}\t{}\t{}\t{:#x}\t{}\t{name}",
        (r.options & OPT_BCPACK) >> 1,
        r.options,
        r.offset,
        r.source_size,
        r.intermediate_size,
        r.destination_size,
        r.page_offset,
        r.tag,
        if done { "ok" } else { "failed" },
    );
}

/// Counts a BCPack request (`done`: unpacked), and says so at the first, the fourth and every
/// power of two after: a refused or failed one leaves a texture with whatever its memory held.
fn bc_count(done: bool, r: &Request) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = if done {
        BC_COUNTS[1].fetch_add(u64::from(r.destination_size), Relaxed);
        BC_COUNTS[0].fetch_add(1, Relaxed) + 1
    } else if BC_DECODER.get().is_none() {
        BC_COUNTS[2].fetch_add(1, Relaxed) + 1
    } else {
        BC_COUNTS[3].fetch_add(1, Relaxed) + 1
    };
    // SAFETY: called for a request being run (`execute`).
    unsafe { bc_log(r, n, done) };
    if n <= 4 || n.is_power_of_two() {
        let [ok, bytes, refused, failed] = bc_counts();
        eprintln!(
            "nativ64: DirectStorage BCPack requests since the start: {ok} unpacked ({} MB), {refused} refused (no decoder), {failed} failed as invalid data; this one: options {:#x}, {} bytes read, {} between, {} out",
            bytes >> 20,
            r.options,
            r.source_size,
            r.intermediate_size,
            r.destination_size
        );
    }
}

/// A BCPack request's bytes, or its failure and whether the decoder refused the data (such a
/// request is counted as failed; a read or an inflate that failed is not counted).
type Unpacked = Result<Vec<u8>, (HRESULT, bool)>;

/// The bytes a BCPack request writes, from the bytes it read: inflated first into
/// `intermediate_size` bytes if the zlib option is set (the console's order), then unpacked
/// into `destination_size` bytes. Counts nothing ([`bc_counted`]).
fn unpacked(r: &Request, bc: u8, decode: BcDecode, source: Vec<u8>) -> Unpacked {
    let packed = if r.options & OPT_ZLIB != 0 {
        let mut packed = vec![0u8; r.intermediate_size as usize];
        let written = inflate(&source, &mut packed).map_err(|hr| (hr, false))?;
        packed.truncate(written);
        packed
    } else {
        source
    };
    let mut out = vec![0u8; r.destination_size as usize];
    // A panic is a failed decode, including on an ahead thread: keep the failure
    // in the read's slot instead of retrying the decoder or unwinding past its status.
    if guarded("BCPack decoder", || decode(bc, &packed, &mut out)) == Some(true) {
        Ok(out)
    } else {
        Err((ERROR_INVALID_DATA, true))
    }
}

/// Reads a BCPack request's source and unpacks it ([`unpacked`]).
///
/// # Safety
/// `r`'s source is a file object or readable memory of `source_size` bytes.
unsafe fn read_unpacked(r: &Request, bc: u8, decode: BcDecode) -> Unpacked {
    let started = std::time::Instant::now();
    let mut source = vec![0u8; r.source_size as usize];
    read_source(r, &mut source).map_err(|hr| (hr, false))?;
    let out = unpacked(r, bc, decode, source);
    UNPACK_TIMES[0].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

/// Counts and lists a BCPack request by how its unpacking went, at its turn in the batch, and
/// gives its bytes or failure.
fn bc_counted(r: &Request, bytes: Unpacked) -> Result<Vec<u8>, HRESULT> {
    match bytes {
        Ok(bytes) => {
            bc_count(true, r);
            Ok(bytes)
        }
        Err((hr, refused)) => {
            if refused {
                bc_count(false, r);
            }
            Err(hr)
        }
    }
}

/// Microseconds since the start: reading and unpacking BCPack requests, summed over the
/// threads that did it; of the queues' threads waiting for requests unpacked ahead; then the
/// requests unpacked ahead of their turn and the groups they were unpacked in.
static UNPACK_TIMES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Batches run by the queues' threads since the start, the microseconds from each one's
/// `Submit` to its last command summed, and the longest; then the same three since the last
/// call of [`storage_times`].
static BATCH_TIMES: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A batch submitted at `submitted` has run.
fn batch_done(submitted: std::time::Instant) {
    use std::sync::atomic::Ordering::Relaxed;
    let us = submitted.elapsed().as_micros() as u64;
    for at in [0, 3] {
        BATCH_TIMES[at].fetch_add(1, Relaxed);
        BATCH_TIMES[at + 1].fetch_add(us, Relaxed);
        BATCH_TIMES[at + 2].fetch_max(us, Relaxed);
    }
}

/// How long the title waits for what it reads, and what unpacking costs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageTimes {
    /// Batches the queues' threads ran since the start, the microseconds from `Submit` to
    /// the batch's last command summed over them, and the longest.
    pub batches: [u64; 3],
    /// The same since the call before.
    pub lately: [u64; 3],
    /// Microseconds of reading and unpacking BCPack requests, over all threads.
    pub unpack_us: u64,
    /// Microseconds the queues' threads waited for requests unpacked ahead of their turn.
    pub ahead_wait_us: u64,
    /// Requests unpacked ahead of their turn, and the groups they came in.
    pub ahead: [u64; 2],
    /// Threads a group is unpacked on ([`unpack_threads`]).
    pub threads: usize,
}

/// See [`StorageTimes`]. Each call starts the `lately` figures again.
pub fn storage_times() -> StorageTimes {
    use std::sync::atomic::Ordering::Relaxed;
    let b = |i: usize| BATCH_TIMES[i].load(Relaxed);
    let u = |i: usize| UNPACK_TIMES[i].load(Relaxed);
    StorageTimes {
        batches: [b(0), b(1), b(2)],
        lately: [3, 4, 5].map(|i| BATCH_TIMES[i].swap(0, Relaxed)),
        unpack_us: u(0),
        ahead_wait_us: u(1),
        ahead: [u(2), u(3)],
        threads: unpack_threads(),
    }
}

/// On how many threads a batch's BCPack requests are unpacked ahead of their turn
/// (`NATIV64_STORAGE_UNPACK_THREADS`, 1 to 16; 4 unless set; 1: none ahead, each is unpacked
/// by the queue's thread at its turn, as before). Unpacking is most of a packed read's time
/// (a 4 MiB BC7 texture: 100 ms of one thread), and a batch's requests waited one behind the
/// other for it.
fn unpack_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("NATIV64_STORAGE_UNPACK_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(4, |n| n.clamp(1, 16))
    })
}

/// Source and destination bytes of the requests one group unpacks ahead, at most (what it
/// holds in memory at once), and the fewest destination bytes worth starting threads for.
const AHEAD_BYTES: usize = 96 << 20;
const AHEAD_LEAST: usize = 128 << 10;

/// The BC format and decoder of a read that can be unpacked ahead of its turn: a BCPack read
/// of a file, which nothing a command before it does can change. (A memory source may be what
/// an earlier read of the batch writes.)
fn ahead_kind(r: &Request) -> Option<u8> {
    if r.options & (OPT_TRANSFORMS | OPT_PHYSICAL_SOURCE | OPT_MEMORY_SOURCE) != 0 {
        return None;
    }
    let bc = ((r.options & OPT_BCPACK) >> 1) as u8;
    (bc != 0 && !r.destination.is_null() && !r.source.is_null()).then_some(bc)
}

/// A request handed to a thread that unpacks ahead.
struct Job(usize, Request, u8, BcDecode);
// SAFETY: the thread reads the request's file (its descriptor, with `pread`) and nothing else
// the request points at; the batch holds the file object until the read's turn.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// Unpacks the BCPack file reads of `cmds` from `from` on ahead of their turn with `decode`,
/// on `threads` threads (this one among them), as many as [`AHEAD_BYTES`] allow, and puts
/// each one's bytes or failure in `ahead` at its command's place. Nothing is written,
/// counted or listed: the queue's thread does that at each read's turn. Does nothing for a
/// lone request or a group too small to be worth its threads.
///
/// # Safety
/// The reads of `cmds` are a batch being run (each holds its file object).
unsafe fn unpack_ahead(
    cmds: &[Option<Command>],
    from: usize,
    ahead: &mut [Option<Unpacked>],
    decode: BcDecode,
    threads: usize,
) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    if threads < 2 {
        return;
    }
    let (mut jobs, mut held, mut out) = (Vec::new(), 0usize, 0usize);
    for (at, c) in cmds.iter().enumerate().skip(from) {
        let Some(Command::Read(r, _, _, destination)) = c else { continue };
        let Some(bc) = ahead_kind(r) else { continue };
        if ahead[at].is_some() || destination.place() == Place::Refused {
            continue;
        }
        let bytes = r.source_size as usize + r.intermediate_size as usize + r.destination_size as usize;
        if !jobs.is_empty() && held + bytes > AHEAD_BYTES {
            break;
        }
        held += bytes;
        out += r.destination_size as usize;
        jobs.push(Job(at, *r, bc, decode));
    }
    if jobs.len() < 2 || out < AHEAD_LEAST {
        return;
    }
    let started = std::time::Instant::now();
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        while let Some(Job(at, r, bc, decode)) = jobs.get(next.fetch_add(1, Relaxed)) {
            // SAFETY: a file read of the batch (`ahead_kind`), see `Job`.
            done.push((*at, unsafe { read_unpacked(r, *bc, *decode) }));
        }
        done
    };
    let done: Vec<(usize, Unpacked)> = std::thread::scope(|s| {
        let others: Vec<_> = (1..threads.min(jobs.len()))
            .filter_map(|_| std::thread::Builder::new().name("nativ64-unpack".into()).spawn_scoped(s, work).ok())
            .collect();
        let mut done = work();
        for t in others {
            // If that thread panicked, unpack what it had taken at its turn.
            if let Ok(d) = t.join() {
                done.extend(d);
            }
        }
        done
    });
    UNPACK_TIMES[1].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    UNPACK_TIMES[2].fetch_add(done.len() as u64, Relaxed);
    UNPACK_TIMES[3].fetch_add(1, Relaxed);
    for (at, bytes) in done {
        ahead[at] = Some(bytes);
    }
}

/// Runs one read: memory or file source into the destination address, inflated when the zlib
/// option is set. The request carries no uncompressed size, so `destination_size` is the limit
/// and the inflated size may be smaller. A page destination writes the pages its list names:
/// in `PageMode::Read` the list in title memory now, as many entries as the bytes cover;
/// otherwise the copy `mode` picks from `list`. The list in place is kept in `list.at_read`.
/// `decode`: the BCPack decoder, if there is one. `ahead`: a BCPack read's bytes or failure,
/// if it was unpacked ahead of its turn ([`unpack_ahead`]). `place`: where an address
/// destination lies ([`Place`], `Title` without hooks).
unsafe fn execute(
    r: &Request,
    list: Option<&mut PageList>,
    mode: PageMode,
    decode: Option<BcDecode>,
    ahead: Option<Unpacked>,
    place: Place,
    tag: Option<&RequestTag>,
) -> Result<(), HRESULT> {
    if place == Place::Refused {
        // No memory to write: nothing is read.
        return Err(E_INVALIDARG);
    }
    if r.options & (OPT_TRANSFORMS | OPT_PHYSICAL_SOURCE) != 0 {
        // TODO: transforms and physical sources.
        return Err(E_NOTIMPL);
    }
    let bc = ((r.options & OPT_BCPACK) >> 1) as u8;
    let unpack = if bc == 0 {
        None
    } else {
        match decode {
            Some(decode) => Some(decode),
            None => {
                bc_count(false, r);
                return Err(E_NOTIMPL);
            }
        }
    };
    if r.destination.is_null() || r.source.is_null() {
        return Err(E_INVALIDARG);
    }
    let len = r.source_size as usize;
    let slot = if bc == 0 { CacheSlot::lookup(r) } else { None };
    if tag.is_some() {
        let page = usize::from(r.options & OPT_PAGE_DESTINATION == 0) * 2;
        let packed = usize::from(r.options & OPT_ZLIB != 0 || bc != 0);
        TAGGED[page + packed].fetch_add(1, Ordering::Relaxed);
    }
    if r.options & OPT_PAGE_DESTINATION != 0 {
        use crate::xmem::{write_pages, PHYSICAL_PAGE};
        let cap = r.destination_size as usize;
        if r.options & OPT_ZLIB == 0 && bc == 0 && len > cap {
            return Err(ERROR_INSUFFICIENT_BUFFER);
        }
        let bytes: std::borrow::Cow<[u8]> =
            if let Some(hit) = slot.as_ref().and_then(|s| s.hit.as_deref()) {
                hit.into()
            } else if let Some(decode) = unpack {
                bc_counted(r, ahead.unwrap_or_else(|| read_unpacked(r, bc, decode)))?.into()
            } else {
                let mut bytes = vec![0u8; len];
                read_source(r, &mut bytes)?;
                if r.options & OPT_ZLIB != 0 {
                    let mut out = vec![0u8; cap];
                    let written = inflate(&bytes, &mut out)?;
                    out.truncate(written);
                    bytes = out;
                    if let Some(slot) = &slot {
                        slot.store(&bytes);
                    }
                }
                bytes.into()
            };
        if bytes.is_empty() {
            return Ok(());
        }
        let offset = (r.page_offset as usize) & (PHYSICAL_PAGE - 1);
        let count = (offset + bytes.len()).div_ceil(PHYSICAL_PAGE);
        // The title supplies one XMem page number per physical destination page; read in
        // place now, as before copies were taken (`destination` is not null, checked above).
        let in_place = std::slice::from_raw_parts(r.destination.cast::<usize>(), count);
        let pages: &[usize] = match list {
            None => in_place,
            Some(l) => {
                l.at_read = Some(in_place.to_vec());
                let l = &*l;
                match l.copy_for(mode) {
                    None => l.at_read.as_deref().unwrap_or(in_place),
                    Some(copy) => match copy.get(..count) {
                        Some(p) => p,
                        None => return Err(E_INVALIDARG),
                    },
                }
            }
        };
        if let Some(h) = page_hooks() {
            return guarded("page write", || (h.write)(pages, offset, &bytes, tag)).unwrap_or(Err(ERROR_GEN_FAILURE));
        }
        return write_pages(pages, offset, &bytes).map_err(|e| {
            if e.kind() == std::io::ErrorKind::InvalidInput {
                E_INVALIDARG
            } else {
                ERROR_GEN_FAILURE
            }
        });
    }
    // The destination is title memory, written by the kernel (`pread`) or by us (inflate, a
    // memory source): bracketed for a hook that guards it (`nativ64::kernel_write`). Memory
    // the renderer owns is written with nothing announced.
    let write = |at: usize, len: usize, f: &mut dyn FnMut() -> Result<(), HRESULT>| match place {
        Place::Own => f(),
        _ => nativ64::kernel_write::around(at, len, f),
    };
    let at = r.destination as usize;
    // A tagged read's bytes, now in title memory, go to the host as a page read's do.
    let stage = |written: usize| {
        if let (Some(t), Some(h)) = (tag, page_hooks()) {
            if written > 0 {
                let bytes = std::slice::from_raw_parts(at as *const u8, written);
                guarded("address stage", || (h.stage)(bytes, t));
            }
        }
    };
    if let Some(decode) = unpack {
        let out = bc_counted(r, ahead.unwrap_or_else(|| read_unpacked(r, bc, decode)))?;
        write(at, out.len(), &mut || {
            std::ptr::copy_nonoverlapping(out.as_ptr(), at as *mut u8, out.len());
            Ok(())
        })?;
        stage(out.len());
        return Ok(());
    }
    if r.options & OPT_ZLIB != 0 {
        let cap = r.destination_size as usize;
        if let Some(hit) = slot.as_ref().and_then(|s| s.hit.as_deref()) {
            // The same bracket and the same bytes as a miss writes.
            write(at, cap, &mut || {
                std::ptr::copy_nonoverlapping(hit.as_ptr(), at as *mut u8, hit.len());
                Ok(())
            })?;
            stage(hit.len());
            return Ok(());
        }
        let mut scratch = vec![0u8; len];
        read_source(r, &mut scratch)?;
        let mut inflated = 0;
        if let Some(slot) = &slot {
            // The cache's copy does not come from the destination. Renderer memory can be slow to read.
            let mut out = vec![0u8; cap];
            write(at, cap, &mut || {
                inflated = inflate(&scratch, &mut out)?;
                std::ptr::copy_nonoverlapping(out.as_ptr(), at as *mut u8, inflated);
                Ok(())
            })?;
            slot.store(&out[..inflated]);
        } else {
            write(at, cap, &mut || {
                inflated = inflate(&scratch, std::slice::from_raw_parts_mut(at as *mut u8, cap))?;
                Ok(())
            })?;
        }
        stage(inflated);
        return Ok(());
    }
    if len > r.destination_size as usize {
        return Err(ERROR_INSUFFICIENT_BUFFER);
    }
    write(at, len, &mut || {
        read_source(r, std::slice::from_raw_parts_mut(at as *mut u8, len))
    })?;
    stage(len);
    Ok(())
}

/// The inflate cache's and the inflate store's part of one zlib read from a file: the read's key,
/// the file, and the inflated bytes when the RAM cache or the store holds them.
struct CacheSlot {
    cache: Option<&'static inflate_cache::InflateCache>,
    store: Option<Arc<inflate_store::Store>>,
    key: inflate_cache::Key,
    fd: i32,
    hit: Option<Arc<[u8]>>,
}

impl CacheSlot {
    /// The slot of `r`, or None when both the cache and the store are off or do not take this
    /// read. Only a zlib read from a file that they may hold takes part. The RAM cache is asked
    /// first, then the store; a store hit goes into the RAM cache. Each lookup counts as a hit or
    /// a miss.
    unsafe fn lookup(r: &Request) -> Option<CacheSlot> {
        if r.options & OPT_ZLIB == 0 || r.options & OPT_MEMORY_SOURCE != 0 || r.source.is_null() {
            return None;
        }
        let cache = inflate_cache::global();
        let store = inflate_store::global();
        if cache.is_none() && store.is_none() {
            return None;
        }
        let fd = (*(r.source as *const FileObj))
            .data
            .fd
            .load(Ordering::Acquire);
        let key = inflate_cache::file_key(
            fd,
            inflate_cache::roots(),
            r.offset,
            r.source_size,
            r.destination_size,
        )?;
        let mut hit = cache.and_then(|c| c.get(&key));
        if hit.is_none() {
            if let Some(s) = &store {
                hit = s.get(&key);
                if let (Some(c), Some(h)) = (cache, &hit) {
                    if !h.is_empty() {
                        c.put(key, h.clone());
                    }
                }
            }
        }
        Some(CacheSlot { cache, store, key, fd, hit })
    }

    /// After a read inflated its bytes: stores them in the RAM cache and queues them for the
    /// inflate store's writer. One copy serves both; it runs outside the cache's lock.
    fn store(&self, inflated: &[u8]) {
        let to_cache = self.cache.filter(|_| !inflated.is_empty());
        let to_store = self.store.as_ref().filter(|s| s.writes());
        if to_cache.is_none() && to_store.is_none() {
            return;
        }
        let shared: Arc<[u8]> = Arc::from(inflated);
        if let Some(c) = to_cache {
            c.put(self.key, shared.clone());
        }
        if let Some(s) = to_store {
            s.offer(self.fd, &self.key, &shared);
        }
    }
}

/// Tells the page hooks what a read did ([`PageHooks::completed`]).
unsafe fn completed(h: &PageHooks, r: &Request, list: Option<&PageList>, held: &Held, result: Result<(), HRESULT>) {
    let page = r.options & OPT_PAGE_DESTINATION != 0;
    let file_fd = held._file.as_ref().map_or(-1, |f| (*f.0).data.fd.load(Ordering::Acquire));
    let c = Completed {
        tag: held.tag.as_ref(),
        file_fd,
        file_offset: r.offset,
        destination_size: r.destination_size,
        destination: if page { 0 } else { r.destination as usize },
        pages: if page { list.and_then(|l| l.at_read.as_deref()).unwrap_or(&[]) } else { &[] },
        page_offset: (r.page_offset as u32) & (crate::xmem::PHYSICAL_PAGE as u32 - 1),
        hresult: result.err().unwrap_or(S_OK),
    };
    guarded("page completed", || (h.completed)(&c));
}

unsafe fn record_failure(q: &QueueState, f: Failure) {
    let first = {
        let mut g = lock(q);
        g.failures += 1;
        if g.first.is_none() {
            g.first = Some(f);
            true
        } else {
            false
        }
    };
    if first {
        let h = q.error_event.load(Ordering::Acquire);
        if h != 0 {
            set_event(h);
        }
    }
}

/// Hands the queued commands to the queue's worker (or runs them, for a synchronous queue).
/// Each read's page list is copied now, before the reads can run.
unsafe extern "win64" fn q_submit(q: Q) {
    let st = &(*q).data;
    let mut cmds = {
        let mut g = lock(st);
        if g.pending.is_empty() {
            return;
        }
        // Close must see either the pending commands or the outstanding batch.
        st.work.lock().outstanding += 1;
        std::mem::take(&mut g.pending)
    };
    #[cfg(test)]
    if let Some(gate) = &(*q).data.detached {
        gate.pause();
    }
    for c in &mut cmds {
        if let Command::Read(r, _, Some(l), _) = c {
            if l.at_submit.is_none() {
                l.at_submit = Some(PageList::now(r));
            }
        }
    }
    match worker(q) {
        Some(w) => {
            // The batch's reference to the queue, dropped by the worker once it has run.
            nativ64::com::add_ref::<QueueVtbl, QueueState>(q);
            w.lock().batches.push_back((std::time::Instant::now(), cmds));
            w.changed.notify_all();
        }
        None => {
            // A callback may release the title's last reference before we retire.
            let _batch_ref = Reference::retain(q);
            run(q, cmds);
            // Another inline batch may be blocked on this Submit's caller. Only
            // ordinary Close waits for the entire queue to drain.
            st.work.retire();
        }
    }
}

// A callback may submit inline on another queue (or this one) before calling Close.
// Defer to the outermost frame for that queue; never borrow TLS across a hook.
struct RunningBatch {
    queue: Q,
    close: Option<Vec<Command>>,
}

thread_local! {
    static RUNNING: std::cell::RefCell<Vec<RunningBatch>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs submitted commands in order: reads, then status entries, signals and events as they
/// come. A status entry gets the first failure since the previous entry of the batch.
///
/// BCPack reads of files are unpacked ahead of their turn, several at once
/// ([`unpack_ahead`]); each is still written, counted and listed at its turn.
unsafe fn run(q: Q, cmds: Vec<Command>) {
    RUNNING.with_borrow_mut(|stack| stack.push(RunningBatch { queue: q, close: None }));
    // An unexpected panic outside a completion hook discards unrun commands via
    // their owners. The caller still releases the batch reference and retires it.
    guarded("submitted batch", || run_commands(q, cmds));
    let pending = RUNNING.with_borrow_mut(|s| s.last_mut().unwrap().close.take());
    // Discard outside the original callback, still under the batch's lifetime and marker:
    // even a discarded token can reenter Close. No more pending work can be admitted.
    drop(pending);
    RUNNING.with_borrow_mut(|s| s.pop());
}

unsafe fn run_commands(q: Q, cmds: Vec<Command>) {
    let mut first_failure: Option<HRESULT> = None;
    let mut cmds: Vec<Option<Command>> = cmds.into_iter().map(Some).collect();
    let mut ahead: Vec<Option<Unpacked>> = Vec::new();
    ahead.resize_with(cmds.len(), || None);
    let decode = BC_DECODER.get().copied();
    #[cfg(test)]
    let decode = (*q).data.decoder.or(decode);
    for at in 0..cmds.len() {
        if let Some(decode) = decode {
            if ahead[at].is_none()
                && matches!(&cmds[at], Some(Command::Read(r, _, _, held))
                    if held.place() != Place::Refused && ahead_kind(r).is_some())
            {
                unpack_ahead(&cmds, at, &mut ahead, decode, unpack_threads());
            }
        }
        let Some(c) = cmds[at].take() else { continue };
        match c {
            Command::Read(r, name, mut list, held) => {
                let mode = (*q).data.pages;
                let result = execute(&r, list.as_mut(), mode, decode, ahead[at].take(), held.place(), held.tag.as_ref());
                if let Some(h) = page_hooks() {
                    completed(h, &r, list.as_ref(), &held, result);
                }
                // The renderer hears of its read before anything later of the queue runs (a
                // status entry, an event) and before the range leaves the in-flight index.
                let completion = held.ended(result.is_ok());
                if let Some(l) = &list {
                    l.account(&r, mode);
                }
                if let Err(hr) = result.and(completion) {
                    first_failure.get_or_insert(hr);
                    record_failure(
                        &(*q).data,
                        Failure {
                            hresult: hr,
                            command_type: 0,
                            name,
                            request: Some(r),
                        },
                    );
                }
            }
            Command::Status(a, i) => {
                let entries = &(*a.0).data;
                if let Some(e) = entries.get(i as usize) {
                    e.store(first_failure.take().unwrap_or(S_OK), Ordering::Release);
                }
            }
            Command::Signal(fence, value) => {
                // TODO: signal the ID3D12Fence once fences exist.
                lock(&(*q).data).signals.push((fence, value));
            }
            Command::Event(h) => {
                set_event(h);
            }
        }
    }
}

/// Drops the commands not yet submitted whose tag matches `tag & mask == value`; status
/// entries are left to the title's own bookkeeping. Submitted commands run. A dropped read
/// into the renderer's memory ends failed (when dropped) once the queue's lock is let go.
unsafe extern "win64" fn q_cancel(q: Q, mask: u64, value: u64) {
    let mut g = lock(&(*q).data);
    let mut kept = Vec::new();
    let mut dropped = Vec::new();
    for c in std::mem::take(&mut g.pending) {
        match &c {
            Command::Read(r, ..) if r.tag & mask == value => dropped.push(c),
            _ => kept.push(c),
        }
    }
    g.pending = kept;
    drop(g);
    drop(dropped);
}

/// Drops what was not submitted (a read into the renderer's memory ends failed, once the
/// queue's lock is let go), and returns once what was submitted has run (it writes title
/// memory).
unsafe extern "win64" fn q_close(q: Q) {
    let mut g = lock(&(*q).data);
    g.closed = true;
    let pending = std::mem::take(&mut g.pending);
    drop(g);
    let immediate = RUNNING.with_borrow_mut(|stack| {
        if let Some(owner) = stack.iter_mut().find(|b| b.queue == q) {
            owner.close.get_or_insert_with(Vec::new).extend(pending);
            None
        } else {
            Some(pending)
        }
    });
    if let Some(pending) = immediate {
        // Discard can call ended(false) and release the title's last reference.
        let _close_ref = Reference::retain(q);
        drop(pending);
        wait_idle(q);
    }
}

unsafe extern "win64" fn q_error_event(q: Q) -> Handle {
    let st = &(*q).data;
    let h = st.error_event.load(Ordering::Acquire);
    if h != 0 {
        return h;
    }
    let fresh = create_event(None, true, lock(st).first.is_some());
    match st
        .error_event
        .compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire)
    {
        Ok(_) => fresh,
        Err(existing) => {
            close_handle(fresh);
            existing
        }
    }
}

/// Size of the error record written by `RetrieveErrorRecord`.
pub const ERROR_RECORD_SIZE: usize = 80 + size_of::<Request>();

unsafe extern "win64" fn q_error_record(q: Q, out: *mut u8) {
    if out.is_null() {
        return;
    }
    let (failures, first) = {
        let mut g = lock(&(*q).data);
        (std::mem::take(&mut g.failures), g.first.take())
    };
    let mut rec = [0u8; ERROR_RECORD_SIZE];
    rec[0..4].copy_from_slice(&failures.to_le_bytes());
    if let Some(f) = first {
        rec[4..8].copy_from_slice(&f.hresult.to_le_bytes());
        rec[8..12].copy_from_slice(&f.command_type.to_le_bytes());
        let n = f.name.len().min(63);
        rec[12..12 + n].copy_from_slice(&f.name.as_bytes()[..n]);
        if let Some(r) = f.request {
            std::ptr::copy_nonoverlapping(
                &r as *const Request as *const u8,
                rec[80..].as_mut_ptr(),
                size_of::<Request>(),
            );
        }
    }
    std::ptr::copy_nonoverlapping(rec.as_ptr(), out, rec.len());
    let h = (*q).data.error_event.load(Ordering::Acquire);
    if h != 0 {
        reset_event(h);
    }
}

unsafe extern "win64" fn q_query(_q: Q, _info: *mut c_void) {
    // TODO: DSTORAGE_QUEUE_INFO (layout unconfirmed); nothing is written.
}

static QUEUE_VTBL: QueueVtbl = QueueVtbl {
    unknown: IUnknownVtbl::new(),
    enqueue_request: q_enqueue_request,
    enqueue_status: q_enqueue_status,
    enqueue_signal: q_enqueue_signal,
    submit: q_submit,
    cancel_requests_with_tag: q_cancel,
    close: q_close,
    get_error_event: q_error_event,
    retrieve_error_record: q_error_record,
    query: q_query,
    enqueue_set_event: q_enqueue_set_event,
};

/// The fences and values recorded by `EnqueueSignal` and run through `Submit` (diagnostics).
///
/// # Safety
/// `q` is a live queue object.
pub unsafe fn signals(q: *mut c_void) -> Vec<(usize, u64)> {
    lock(&(*(q as Q)).data).signals.clone()
}

// ------------------------------------------------------------------ factory

type FactoryObj = ComObject<FactoryVtbl, ()>;
type F = *mut FactoryObj;
type Out = *mut *mut c_void;

#[repr(C)]
pub struct FactoryVtbl {
    unknown: IUnknownVtbl<FactoryVtbl, ()>,
    unused3: unsafe extern "win64" fn(F) -> HRESULT,
    open_file: unsafe extern "win64" fn(F, *const u16, *const Guid, Out) -> HRESULT,
    create_status_array:
        unsafe extern "win64" fn(F, u32, *const c_char, *const Guid, Out) -> HRESULT,
    unused6: unsafe extern "win64" fn(F) -> HRESULT,
    set_debug_flags: unsafe extern "win64" fn(F, u32),
    set_staging_buffer_size: unsafe extern "win64" fn(F, u32) -> HRESULT,
    unused9: unsafe extern "win64" fn(F) -> HRESULT,
    create_queue: unsafe extern "win64" fn(F, *const QueueDesc, *const Guid, Out) -> HRESULT,
    unused11: unsafe extern "win64" fn(F) -> HRESULT,
    unused12: unsafe extern "win64" fn(F) -> HRESULT,
    unused13: unsafe extern "win64" fn(F) -> HRESULT,
    unused14: unsafe extern "win64" fn(F) -> HRESULT,
    unused15: unsafe extern "win64" fn(F) -> HRESULT,
}

unsafe extern "win64" fn f_unused(_: F) -> HRESULT {
    E_NOTIMPL
}

/// The IID list of a new object: the one asked for (so `QueryInterface` agrees with creation).
fn iids_for(iid: *const Guid) -> &'static [Guid] {
    if iid.is_null() {
        &[]
    } else {
        // SAFETY: non-null, a GUID from the title. A few bytes leak per object.
        Box::leak(Box::new([unsafe { *iid }]))
    }
}

unsafe fn put<V: 'static, T: 'static>(out: Out, obj: *mut ComObject<V, T>) -> HRESULT {
    *out = obj as *mut c_void;
    S_OK
}

unsafe extern "win64" fn f_open_file(
    _: F,
    path: *const u16,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let Some(p) = nativ64::handles::name_w(path) else {
        return E_INVALIDARG;
    };
    let host = nativ64::paths::map_read_path(&p);
    let Ok(c) = std::ffi::CString::new(host.as_os_str().as_encoded_bytes()) else {
        return E_INVALIDARG;
    };
    let fd = libc::open(c.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
    if fd < 0 {
        return from_errno(errno());
    }
    let obj = FileObj::create(
        &FILE_VTBL,
        iids_for(iid),
        FileState {
            fd: AtomicI32::new(fd),
        },
    );
    put(out, obj)
}

unsafe extern "win64" fn f_status_array(
    _: F,
    capacity: u32,
    _name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    put(out, StatusObj::create(&STATUS_VTBL, iids_for(iid), entries))
}

unsafe extern "win64" fn f_set_debug_flags(_: F, _flags: u32) {}

unsafe extern "win64" fn f_set_staging(_: F, _size: u32) -> HRESULT {
    S_OK
}

unsafe extern "win64" fn f_create_queue(
    _: F,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let mut state = QueueState::default();
    state.asynchronous = asynchronous();
    state.pages = page_mode();
    put(out, QueueObj::create(&QUEUE_VTBL, iids_for(iid), state))
}

static FACTORY_VTBL: FactoryVtbl = FactoryVtbl {
    unknown: IUnknownVtbl::new(),
    unused3: f_unused,
    open_file: f_open_file,
    create_status_array: f_status_array,
    unused6: f_unused,
    set_debug_flags: f_set_debug_flags,
    set_staging_buffer_size: f_set_staging,
    unused9: f_unused,
    create_queue: f_create_queue,
    unused11: f_unused,
    unused12: f_unused,
    unused13: f_unused,
    unused14: f_unused,
    unused15: f_unused,
};

static FACTORY: OnceLock<usize> = OnceLock::new();

/// The singleton factory; the process keeps its first reference.
fn factory() -> F {
    *FACTORY.get_or_init(|| FactoryObj::create(&FACTORY_VTBL, &FACTORY_IIDS, ()) as usize) as F
}

nativ64::win32! {
    module "xcrdapi";

    Native fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
        if out.is_null() {
            return E_POINTER;
        }
        *out = std::ptr::null_mut();
        if iid.is_null() {
            return E_POINTER;
        }
        // The factory answers for its own IIDs only (not for IUnknown on this entry point).
        if !FACTORY_IIDS.contains(&*iid) {
            return E_NOINTERFACE;
        }
        nativ64::com::query_interface::<FactoryVtbl, ()>(factory(), iid, out as *mut F)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The nice value of the thread that runs `f`, read from that thread.
    fn nice_after(f: impl FnOnce() + Send) -> i32 {
        std::thread::scope(|s| {
            s.spawn(|| {
                f();
                // SAFETY: a query of the calling thread; errno is cleared first because -1 is a value.
                unsafe {
                    *libc::__errno_location() = 0;
                    libc::getpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t)
                }
            })
            .join()
            .unwrap()
        })
    }

    #[test]
    fn worker_thread_with_low_priority_takes_the_lowest_nice() {
        let want = nativ64::handles::nice_for(-2, &nativ64::handles::limits());
        assert_eq!(nice_after(|| prepare_worker_thread(true)), want);
    }

    #[test]
    fn worker_thread_with_low_priority_keeps_a_higher_inherited_nice() {
        let nice = nice_after(|| {
            // SAFETY: the calling thread's own tid.
            unsafe { libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, 19) };
            assert_eq!(nativ64::handles::lower_current_thread_to_lowest(), Ok(19));
            prepare_worker_thread(true);
        });
        assert_eq!(nice, 19);
    }

    #[test]
    fn worker_thread_without_low_priority_keeps_its_nice() {
        let own = nice_after(|| {});
        assert_eq!(nice_after(|| prepare_worker_thread(false)), own);
    }

    use std::sync::mpsc::{channel, Receiver, Sender};
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(5);

    pub(super) struct Gate {
        entered: Sender<()>,
        latch: Arc<(Mutex<bool>, Condvar)>,
    }

    struct GateGuard {
        latch: Arc<(Mutex<bool>, Condvar)>,
        work: std::sync::Weak<Worker>,
    }

    impl Gate {
        unsafe fn new(q: Q) -> (Self, Receiver<()>, GateGuard) {
            let (entered, entry) = channel();
            let latch = Arc::default();
            let guard = GateGuard { latch: Arc::clone(&latch), work: Arc::downgrade(&(*q).data.work) };
            (Self { entered, latch }, entry, guard)
        }

        pub(super) fn pause(&self) {
            let (open, changed) = &*self.latch;
            let _ = self.entered.send(());
            drop(changed.wait_while(open.lock().unwrap(), |open| !*open).unwrap());
        }
    }

    impl GateGuard {
        fn open(&self) {
            let (open, changed) = &*self.latch;
            *open.lock().unwrap() = true;
            changed.notify_all();
        }
    }

    impl Drop for GateGuard {
        fn drop(&mut self) {
            // An assertion can unwind at any observer handshake. Explicitly open, then
            // drain, even on that path. Nothing on the worker side guesses a deadline.
            self.open();
            if let Some(work) = self.work.upgrade() {
                let (s, _) = work.changed.wait_timeout_while(work.lock(), TIMEOUT, |s| s.outstanding != 0)
                    .unwrap_or_else(|e| e.into_inner());
                // On an actual hang the tests keep all pointed-to storage alive. Do
                // not turn a failed observer assertion into a double-panic abort.
                if !std::thread::panicking() {
                    assert_eq!(s.outstanding, 0, "gated queue did not drain");
                }
            }
        }
    }

    // Both notifications are from inside the COM call or after it returned, not from
    // the thread about to call Close.
    unsafe fn observe_close(q: Q) -> Receiver<()> {
        let (entered, entry) = channel();
        (*q).data.closing = Some(entered);
        entry
    }

    unsafe fn start_close(q: Q) -> Receiver<()> {
        let (returned, done) = channel();
        let q = q as usize;
        std::thread::spawn(move || {
            q_close(q as Q);
            let _ = returned.send(());
        });
        done
    }

    unsafe fn close_while_gated(q: Q, entry: Receiver<()>, resume: GateGuard) {
        let done = start_close(q);
        entry.recv_timeout(TIMEOUT).expect("Close did not reach the retirement wait");
        assert!(matches!(done.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty)));
        resume.open();
        done.recv_timeout(TIMEOUT).expect("Close did not return after opening the gate");
    }

    unsafe fn vt<V>(o: *mut c_void) -> &'static V {
        &**(o as *const &V)
    }

    /// `Submit`, then waits until the queue's worker has run what it was given.
    unsafe fn submit(q: Q) {
        (vt::<QueueVtbl>(q as *mut c_void).submit)(q);
        wait_idle(q);
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    struct Env {
        factory: F,
        queue: Q,
        status: *mut StatusObj,
    }

    unsafe fn env() -> Env {
        let mut f: *mut c_void = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&IID_FACTORY_X, &mut f), S_OK);
        let factory = f as F;
        let desc = QueueDesc {
            source_type: 0,
            capacity: 64,
            priority: 0,
            name: std::ptr::null(),
            unknown: 1,
        };
        let mut q = std::ptr::null_mut();
        assert_eq!(
            (vt::<FactoryVtbl>(f).create_queue)(factory, &desc, std::ptr::null(), &mut q),
            S_OK
        );
        let mut s = std::ptr::null_mut();
        assert_eq!(
            (vt::<FactoryVtbl>(f).create_status_array)(
                factory,
                4,
                std::ptr::null(),
                std::ptr::null(),
                &mut s
            ),
            S_OK
        );
        Env {
            factory,
            queue: q as Q,
            status: s as *mut StatusObj,
        }
    }

    fn request(
        dst: &mut [u8],
        source: *const c_void,
        options: u64,
        offset: u64,
        size: u32,
    ) -> Request {
        Request {
            options,
            destination: dst.as_mut_ptr() as *mut c_void,
            page_offset: 0,
            destination_size: dst.len() as u32,
            source,
            offset,
            source_size: size,
            intermediate_size: 0,
            tag: 7,
            name: c"test".as_ptr(),
        }
    }

    #[test]
    fn factory_singleton_and_refs() {
        unsafe {
            let mut a: *mut c_void = std::ptr::null_mut();
            let mut b: *mut c_void = std::ptr::null_mut();
            assert_eq!(DStorageGetFactory(&IID_FACTORY, &mut a), S_OK);
            assert_eq!(DStorageGetFactory(&IID_FACTORY_X, &mut b), S_OK);
            assert_eq!(a, b);
            let bad = Guid::new(1, 2, 3, [4; 8]);
            assert_eq!(DStorageGetFactory(&bad, &mut b), E_NOINTERFACE);
            assert!(b.is_null());
            assert_eq!(
                DStorageGetFactory(&IID_FACTORY, std::ptr::null_mut()),
                E_POINTER
            );
            let before = (*(a as F)).ref_count();
            let v = vt::<FactoryVtbl>(a);
            assert_eq!((v.unknown.add_ref)(a as F), before + 1);
            assert_eq!((v.unknown.release)(a as F), before);
            assert_eq!((v.unused3)(a as F), E_NOTIMPL);
            assert_eq!((v.set_staging_buffer_size)(a as F, 32 << 20), S_OK);
            (v.set_debug_flags)(a as F, 1);
            (v.unknown.release)(a as F);
        }
    }

    #[test]
    fn memory_and_file_requests_complete() {
        unsafe {
            let e = env();
            let fv = vt::<FactoryVtbl>(e.factory as *mut c_void);
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);

            let path = std::env::temp_dir().join(format!("nativ64-ds-{}.bin", std::process::id()));
            let data: Vec<u8> = (0..=255u8).cycle().take(5000).collect();
            std::fs::write(&path, &data).unwrap();
            let mut file = std::ptr::null_mut();
            let w = wide(path.to_str().unwrap());
            assert_eq!(
                (fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file),
                S_OK
            );
            let fobj = file as *mut FileObj;
            let mut info = [0u8; 52];
            assert_eq!(
                (vt::<FileVtbl>(file).get_file_information)(fobj, info.as_mut_ptr()),
                S_OK
            );
            assert_eq!(u32::from_le_bytes(info[40..44].try_into().unwrap()), 5000);

            let src = *b"hello memory";
            let mut m = [0u8; 16];
            let mut f = [0u8; 100];
            let r1 = request(
                &mut m,
                src.as_ptr() as *const c_void,
                OPT_MEMORY_SOURCE,
                0,
                12,
            );
            let r2 = request(&mut f, file as *const c_void, 0, 4000, 100);
            (qv.enqueue_request)(e.queue, &r1);
            (qv.enqueue_request)(e.queue, &r2);
            (qv.enqueue_status)(e.queue, e.status, 2);
            assert_eq!((sv.is_complete)(e.status, 2), 0);
            assert_eq!((sv.get_hresult)(e.status, 2), E_PENDING);
            assert_eq!((*e.status).ref_count(), 2);
            submit(e.queue);
            assert_eq!((sv.is_complete)(e.status, 2), 1);
            assert_eq!((sv.get_hresult)(e.status, 2), S_OK);
            assert_eq!((sv.get_hresult)(e.status, 9), E_INVALIDARG);
            assert_eq!((*e.status).ref_count(), 1);
            assert_eq!(&m[..12], b"hello memory");
            assert_eq!(&f[..], &data[4000..4100]);

            // A read past the end of the file fails the next status entry.
            let mut big = [0u8; 200];
            let r3 = request(&mut big, file as *const c_void, 0, 4950, 200);
            (qv.enqueue_request)(e.queue, &r3);
            (qv.enqueue_status)(e.queue, e.status, 3);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 3), ERROR_HANDLE_EOF);

            // Signals are recorded; events are set.
            let ev = create_event(None, true, false);
            (qv.enqueue_signal)(e.queue, 0x1000 as *mut c_void, 5);
            (qv.enqueue_set_event)(e.queue, ev);
            submit(e.queue);
            assert_eq!(signals(e.queue as *mut c_void), vec![(0x1000, 5)]);
            assert_eq!(nativ64::handles::wait(&[ev], false, 0), 0);
            close_handle(ev);

            // Closed files fail; cancel drops by tag.
            (vt::<FileVtbl>(file).close)(fobj);
            (qv.enqueue_request)(e.queue, &r2);
            (qv.cancel_requests_with_tag)(e.queue, u64::MAX, 7);
            (qv.enqueue_status)(e.queue, e.status, 0);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), S_OK);
            (qv.enqueue_request)(e.queue, &r2);
            (qv.enqueue_status)(e.queue, e.status, 1);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 1), ERROR_INVALID_HANDLE);

            // Close discards what is queued, releasing the status reference.
            (qv.enqueue_status)(e.queue, e.status, 0);
            (qv.close)(e.queue);
            assert_eq!((*e.status).ref_count(), 1);

            assert_eq!((vt::<FileVtbl>(file).unknown.release)(fobj), 0);
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((sv.unknown.release)(e.status), 0);
            std::fs::remove_file(path).unwrap();
        }
    }

    /// A BCPack request's bytes: inflated first into `intermediate_size` bytes when the zlib
    /// option is set, then handed to the decoder with the BC format of options bits 1..4, which
    /// fills `destination_size` bytes; data the decoder refuses is `ERROR_INVALID_DATA`.
    #[test]
    fn bcpack_is_inflated_then_unpacked() {
        // A stand-in decoder: each byte of the source twice, plus the format number.
        fn double(bc: u8, source: &[u8], out: &mut [u8]) -> bool {
            if out.len() != 2 * source.len() {
                return false;
            }
            for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(source) {
                o.fill(s.wrapping_add(bc));
            }
            true
        }
        let log = std::env::temp_dir().join(format!("nativ64-bc-log-{}.tsv", std::process::id()));
        set_bc_log(&log).unwrap();
        let packed: Vec<u8> = (0..64u8).collect();
        let zipped = miniz_oxide::deflate::compress_to_vec_zlib(&packed, 6);
        let mut dst = vec![0u8; 128];
        let mut r = request(&mut dst, std::ptr::null(), OPT_ZLIB | 7 << 1, 0, zipped.len() as u32);
        r.intermediate_size = 64;
        let out = bc_counted(&r, unpacked(&r, 7, double, zipped.clone())).unwrap();
        assert_eq!(out.len(), 128);
        assert_eq!(&out[..4], &[7, 7, 8, 8]);
        // Without the zlib option the source is the packed data itself.
        let mut r = request(&mut dst, std::ptr::null(), 3 << 1, 0, 64);
        assert_eq!(bc_counted(&r, unpacked(&r, 3, double, packed.clone())).unwrap()[126], 63 + 3);
        // The decoder refuses: invalid data.
        r.destination_size = 100;
        assert_eq!(bc_counted(&r, unpacked(&r, 3, double, packed)).unwrap_err(), ERROR_INVALID_DATA);
        // An inflate that fails is the request's failure, and no line of the list.
        let mut r = request(&mut dst, std::ptr::null(), OPT_ZLIB | 5 << 1, 0, 4);
        r.intermediate_size = 64;
        assert_eq!(unpacked(&r, 5, double, vec![0xff; 4]).unwrap_err(), (ERROR_INVALID_DATA, false));
        assert_eq!(bc_counted(&r, Err((ERROR_INVALID_DATA, false))).unwrap_err(), ERROR_INVALID_DATA);
        // Each request has its line in the list: format, sizes, verdict.
        let listed = std::fs::read_to_string(&log).unwrap();
        std::fs::remove_file(&log).unwrap();
        let line = |format: &str, verdict: &str| {
            listed.lines().any(|l| {
                let f: Vec<&str> = l.split('\t').collect();
                f.len() == 12 && f[1] == format && f[3] == "-" && f[10] == verdict
            })
        };
        assert!(line("7", "ok") && line("3", "ok") && line("3", "failed"), "{listed}");
        assert!(!listed.lines().any(|l| l.split('\t').nth(1) == Some("5")), "{listed}");
    }

    /// A batch whose BCPack reads were unpacked ahead writes each read's bytes to its own
    /// destination, and a status entry still gets the first failure of the reads before it
    /// alone.
    #[test]
    fn a_batch_unpacked_ahead_writes_and_reports_as_one_run_in_order() {
        fn double(bc: u8, source: &[u8], out: &mut [u8]) -> bool {
            if out.len() != 2 * source.len() || source.first() == Some(&0xee) {
                return false;
            }
            for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(source) {
                o.fill(s.wrapping_add(bc));
            }
            true
        }
        const PIECE: usize = 48 << 10;
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = false;
            (*e.queue).data.decoder = Some(double);
            let fv = vt::<FactoryVtbl>(e.factory as *mut c_void);
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let path = std::env::temp_dir().join(format!("nativ64-ds-ahead-run-{}.bin", std::process::id()));
            let mut data = Vec::new();
            for k in 0..5u8 {
                data.extend(std::iter::repeat_n(if k == 2 { 0xee } else { 10 + k }, PIECE));
            }
            std::fs::write(&path, &data).unwrap();
            let mut file = std::ptr::null_mut();
            let w = wide(path.to_str().unwrap());
            assert_eq!((fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file), S_OK);
            let before = storage_times().ahead;
            let mut dst: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; 2 * PIECE]).collect();
            // Reads 0, 1 and 2 (refused), a status entry, reads 3 and 4, a status entry.
            for (k, d) in dst.iter_mut().enumerate() {
                let r = request(d, file, 7 << 1, (k * PIECE) as u64, PIECE as u32);
                (qv.enqueue_request)(e.queue, &r);
                if k == 2 || k == 4 {
                    (qv.enqueue_status)(e.queue, e.status, (k / 2 - 1) as u32);
                }
            }
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), ERROR_INVALID_DATA);
            assert_eq!((sv.get_hresult)(e.status, 1), S_OK);
            for k in [0usize, 1, 3, 4] {
                assert!(dst[k].iter().all(|&b| b == 10 + k as u8 + 7), "read {k}");
            }
            assert!(dst[2].iter().all(|&b| b == 0), "the refused read wrote nothing");
            let after = storage_times().ahead;
            assert!(after[0] >= before[0] + 5 && after[1] > before[1], "{before:?} {after:?}");
            (vt::<FileVtbl>(file).close)(file as *mut FileObj);
            std::fs::remove_file(path).unwrap();
        }
    }

    /// A batch's BCPack reads of files are unpacked ahead of their turn on several threads,
    /// each one's bytes at its own command's place; a memory source, a read without a BC
    /// format and the other commands are left for their turn; data the decoder refuses is that
    /// read's failure alone. A lone request, one thread, or too few bytes: nothing ahead.
    #[test]
    fn bcpack_file_reads_are_unpacked_ahead_in_their_places() {
        // A stand-in decoder: each source byte twice, plus the format; refuses a source of 0xee.
        fn double(bc: u8, source: &[u8], out: &mut [u8]) -> bool {
            if out.len() != 2 * source.len() || source.first() == Some(&0xee) {
                return false;
            }
            for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(source) {
                o.fill(s.wrapping_add(bc));
            }
            true
        }
        const PIECE: usize = 16 << 10;
        unsafe {
            let e = env();
            let fv = vt::<FactoryVtbl>(e.factory as *mut c_void);
            let path = std::env::temp_dir().join(format!("nativ64-ds-ahead-{}.bin", std::process::id()));
            // Piece k holds the byte k; piece 5 is the one the decoder refuses.
            let mut data = Vec::new();
            for k in 0..12u8 {
                data.extend(std::iter::repeat_n(if k == 5 { 0xee } else { k }, PIECE));
            }
            std::fs::write(&path, &data).unwrap();
            let mut file = std::ptr::null_mut();
            let w = wide(path.to_str().unwrap());
            assert_eq!((fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file), S_OK);
            let mut dst = vec![0u8; 2 * PIECE];
            let read = |k: usize, options: u64, source: *const c_void, dst: &mut [u8]| {
                Some(Command::Read(
                    request(dst, source, options, (k * PIECE) as u64, PIECE as u32),
                    String::new(),
                    None,
                    Held::default(),
                ))
            };
            let memory = vec![9u8; PIECE];
            let mut cmds: Vec<Option<Command>> = Vec::new();
            for k in 0..12usize {
                cmds.push(read(k, ((1 + k as u64 % 7) << 1) | OPT_PAGE_DESTINATION, file, &mut dst));
                if k == 3 {
                    // Between them: an event, a plain read, a BCPack read of memory.
                    cmds.push(Some(Command::Event(0)));
                    cmds.push(read(0, 0, file, &mut dst));
                    cmds.push(read(0, OPT_MEMORY_SOURCE | 7 << 1, memory.as_ptr().cast(), &mut dst));
                }
            }
            let places = |ahead: &[Option<Unpacked>]| -> Vec<usize> {
                ahead.iter().enumerate().filter(|(_, a)| a.is_some()).map(|(at, _)| at).collect()
            };
            let mut ahead: Vec<Option<Unpacked>> = Vec::new();
            ahead.resize_with(cmds.len(), || None);
            // One thread: as before, nothing ahead. From the last read on: a lone request.
            unpack_ahead(&cmds, 0, &mut ahead, double, 1);
            unpack_ahead(&cmds, cmds.len() - 1, &mut ahead, double, 4);
            assert_eq!(places(&ahead), [0usize; 0]);
            // From the third command on: every BCPack file read from there, none before.
            unpack_ahead(&cmds, 2, &mut ahead, double, 4);
            assert_eq!(places(&ahead), [2, 3, 7, 8, 9, 10, 11, 12, 13, 14]);
            for (at, k) in [(2usize, 2u8), (3, 3), (7, 4), (9, 6), (14, 11)] {
                let bc = 1 + k % 7;
                let out = ahead[at].as_ref().unwrap().as_ref().unwrap();
                assert_eq!(out.len(), 2 * PIECE, "piece {k}");
                assert!(out.iter().all(|&b| b == k + bc), "piece {k} at command {at}");
            }
            assert_eq!(ahead[8], Some(Err((ERROR_INVALID_DATA, true))), "the refused piece");
            // Starting earlier can pick up more jobs, but a completed slot (even a
            // failure) must never be rescheduled or overwritten.
            ahead[8] = Some(Err((ERROR_GEN_FAILURE, false)));
            unpack_ahead(&cmds, 0, &mut ahead, double, 4);
            assert_eq!(ahead[8], Some(Err((ERROR_GEN_FAILURE, false))));
            // Too few bytes to be worth threads: nothing ahead.
            let small: Vec<Option<Command>> =
                (0..2).map(|k| read(k, (7 << 1) | OPT_PAGE_DESTINATION, file, &mut dst[..2 * 1024])).collect();
            let small: Vec<Option<Command>> = small
                .into_iter()
                .map(|c| match c {
                    Some(Command::Read(mut r, n, l, h)) => {
                        r.source_size = 1024;
                        Some(Command::Read(r, n, l, h))
                    }
                    c => c,
                })
                .collect();
            let mut none: Vec<Option<Unpacked>> = vec![None, None];
            unpack_ahead(&small, 0, &mut none, double, 4);
            assert_eq!(places(&none), [0usize; 0]);
            let times = storage_times();
            assert!(times.ahead[0] >= 10 && times.ahead[1] >= 1 && times.unpack_us > 0, "{times:?}");
            (vt::<FileVtbl>(file).close)(file as *mut FileObj);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn missing_file_and_unsupported_bcpack() {
        unsafe {
            let e = env();
            let fv = vt::<FactoryVtbl>(e.factory as *mut c_void);
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let mut file: *mut c_void = std::ptr::dangling_mut::<c_void>();
            let w = wide("/nonexistent-nativ64/none.bin");
            assert_eq!(
                (fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file),
                ERROR_FILE_NOT_FOUND
            );
            assert!(file.is_null());

            let ev = (qv.get_error_event)(e.queue);
            assert_ne!(nativ64::handles::wait(&[ev], false, 0), 0);
            let src = [0u8; 8];
            let mut d = [0u8; 8];
            let r = request(
                &mut d,
                src.as_ptr() as *const c_void,
                OPT_MEMORY_SOURCE | 2,
                0,
                8,
            );
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_status)(e.queue, e.status, 0);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), E_NOTIMPL);
            assert_eq!(nativ64::handles::wait(&[ev], false, 0), 0);
            let mut rec = [0u8; ERROR_RECORD_SIZE];
            (qv.retrieve_error_record)(e.queue, rec.as_mut_ptr());
            assert_eq!(u32::from_le_bytes(rec[0..4].try_into().unwrap()), 1);
            assert_eq!(i32::from_le_bytes(rec[4..8].try_into().unwrap()), E_NOTIMPL);
            assert_eq!(&rec[12..16], b"test");
            assert_ne!(nativ64::handles::wait(&[ev], false, 0), 0);

            // Destination too small.
            let mut tiny = [0u8; 4];
            let r = request(
                &mut tiny,
                src.as_ptr() as *const c_void,
                OPT_MEMORY_SOURCE,
                0,
                8,
            );
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_status)(e.queue, e.status, 1);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 1), ERROR_INSUFFICIENT_BUFFER);
        }
    }

    /// Submits one request followed by a status entry and returns that entry's HRESULT.
    unsafe fn run_one(r: &Request) -> HRESULT {
        let e = env();
        let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
        let sv = vt::<StatusVtbl>(e.status as *mut c_void);
        (qv.enqueue_request)(e.queue, r);
        (qv.enqueue_status)(e.queue, e.status, 0);
        submit(e.queue);
        (sv.get_hresult)(e.status, 0)
    }

    fn kernel_write_hook(at: usize, len: usize, done: bool) {
        if let Some(p) = placement(at) {
            p.writes.lock().unwrap().push((at, len, done));
            if !done {
                p.pause(at, &p.write_gate);
            }
        }
    }

    #[test]
    fn destination_writes_are_bracketed_by_the_kernel_write_hook() {
        nativ64::kernel_write::set_hook(Some(kernel_write_hook));
        unsafe {
            // memory source, plain
            let src = *b"bracketed";
            let mut m = [0u8; 32];
            let watch_m = placed(&m, Place::Title, None);
            let r = request(&mut m, src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 9);
            assert_eq!(run_one(&r), S_OK);
            let at = m.as_ptr() as usize;
            assert_eq!(*watch_m.writes.lock().unwrap(), vec![(at, 9, false), (at, 9, true)]);
            assert_eq!(&m[..9], b"bracketed");
            // file source (`pread` into the destination)
            let path =
                std::env::temp_dir().join(format!("nativ64-ds-kw-{}.bin", std::process::id()));
            std::fs::write(&path, [5u8; 64]).unwrap();
            let e = env();
            let mut file = std::ptr::null_mut();
            let w = wide(path.to_str().unwrap());
            let fv = vt::<FactoryVtbl>(e.factory as *mut c_void);
            assert_eq!(
                (fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file),
                S_OK
            );
            let mut f = [0u8; 48];
            let watch_f = placed(&f, Place::Title, None);
            let r = request(&mut f, file as *const c_void, 0, 8, 40);
            assert_eq!(run_one(&r), S_OK);
            let at = f.as_ptr() as usize;
            assert_eq!(*watch_f.writes.lock().unwrap(), vec![(at, 40, false), (at, 40, true)]);
            assert!(f[..40].iter().all(|&b| b == 5));
            // zlib: the whole destination may be written
            let data = [3u8; 100];
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
            let mut z = [0u8; 128];
            let watch_z = placed(&z, Place::Title, None);
            let r = request(
                &mut z,
                packed.as_ptr().cast(),
                OPT_MEMORY_SOURCE | OPT_ZLIB,
                0,
                packed.len() as u32,
            );
            assert_eq!(run_one(&r), S_OK);
            let at = z.as_ptr() as usize;
            assert_eq!(*watch_z.writes.lock().unwrap(), vec![(at, 128, false), (at, 128, true)]);
            // a failing read is bracketed too (past the end of the file)
            let mut g = [0u8; 200];
            let watch_g = placed(&g, Place::Title, None);
            let r = request(&mut g, file as *const c_void, 0, 0, 200);
            assert_eq!(run_one(&r), ERROR_HANDLE_EOF);
            let at = g.as_ptr() as usize;
            assert_eq!(*watch_g.writes.lock().unwrap(), vec![(at, 200, false), (at, 200, true)]);
            (vt::<FileVtbl>(file).unknown.release)(file as *mut FileObj);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn submit_returns_at_once_and_batches_complete_in_order() {
        let _serial = serial();
        nativ64::kernel_write::set_hook(Some(kernel_write_hook));
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = true;
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let src = b"first second";
            let dst = Box::leak(Box::new([0u8; 16]));
            let watch = placed(dst, Place::Title, None);
            let (a, b) = dst.split_at_mut(8);
            let closing = observe_close(e.queue);
            let held = a.as_ptr() as usize;
            let (entered, resume) = gate(e.queue, &watch.write_gate);
            let ra = request(a, src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 5);
            let rb = request(b, src[6..].as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 6);
            let ev = create_event(None, true, false);
            (qv.enqueue_request)(e.queue, &ra);
            (qv.enqueue_status)(e.queue, e.status, 0);
            (qv.submit)(e.queue);
            (qv.enqueue_request)(e.queue, &rb);
            (qv.enqueue_status)(e.queue, e.status, 1);
            (qv.enqueue_set_event)(e.queue, ev);
            (qv.submit)(e.queue);
            // the worker waits in the first write: both submits came back, nothing is done
            entered.recv_timeout(TIMEOUT).expect("worker did not enter the write hook");
            assert_eq!((sv.get_hresult)(e.status, 0), E_PENDING);
            assert_eq!((sv.get_hresult)(e.status, 1), E_PENDING);
            assert_ne!(nativ64::handles::wait(&[ev], false, 0), 0);
            assert_eq!(b, [0; 8]);
            // the queue's reference of each batch (the second waits behind the first)
            assert_eq!((*e.queue).ref_count(), 3);
            // close waits for both batches
            close_while_gated(e.queue, closing, resume);
            assert_eq!(&a[..5], b"first");
            assert_eq!(&b[..6], b"second");
            assert_eq!((sv.get_hresult)(e.status, 0), S_OK);
            assert_eq!((sv.get_hresult)(e.status, 1), S_OK);
            assert_eq!(nativ64::handles::wait(&[ev], false, 0), 0);
            let at_b = b.as_ptr() as usize;
            let order = watch.writes.lock().unwrap().clone();
            assert_eq!(
                order,
                [
                    (held, 5, false),
                    (held, 5, true),
                    (at_b, 6, false),
                    (at_b, 6, true)
                ]
            );
            drop(watch);
            drop(Box::from_raw(dst));
            close_handle(ev);
            assert_eq!((*e.queue).ref_count(), 1);
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((sv.unknown.release)(e.status), 0);
        }
    }

    #[test]
    fn a_synchronous_queue_runs_its_commands_in_submit() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = false;
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let src = *b"inline";
            let mut d = [0u8; 6];
            let r = request(&mut d, src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 6);
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_status)(e.queue, e.status, 0);
            (qv.submit)(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), S_OK);
            assert_eq!(&d, b"inline");
            assert!((*e.queue).data.worker_started.get().is_none());
            assert_eq!((qv.unknown.release)(e.queue), 0);
        }
    }

    #[test]
    fn a_read_keeps_its_file_until_it_has_run() {
        unsafe {
            let e = env();
            let fv = vt::<FactoryVtbl>(e.factory as *mut c_void);
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let path =
                std::env::temp_dir().join(format!("nativ64-ds-ref-{}.bin", std::process::id()));
            std::fs::write(&path, b"kept open").unwrap();
            let mut file = std::ptr::null_mut();
            let w = wide(path.to_str().unwrap());
            assert_eq!(
                (fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file),
                S_OK
            );
            let fobj = file as *mut FileObj;
            let mut d = [0u8; 9];
            let r = request(&mut d, file as *const c_void, 0, 0, 9);
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_status)(e.queue, e.status, 0);
            assert_eq!((*fobj).ref_count(), 2);
            // the title lets go of the file before the read has run
            assert_eq!((vt::<FileVtbl>(file).unknown.release)(fobj), 1);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), S_OK);
            assert_eq!(&d, b"kept open");
            // a cancelled read, and one dropped by close, let go of the file too
            assert_eq!(
                (fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file),
                S_OK
            );
            let fobj = file as *mut FileObj;
            let r = request(&mut d, file as *const c_void, 0, 0, 9);
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_request)(e.queue, &r);
            assert_eq!((*fobj).ref_count(), 3);
            (qv.cancel_requests_with_tag)(e.queue, u64::MAX, 7);
            assert_eq!((*fobj).ref_count(), 1);
            (qv.enqueue_request)(e.queue, &r);
            (qv.close)(e.queue);
            assert_eq!((*fobj).ref_count(), 1);
            assert_eq!((vt::<FileVtbl>(file).unknown.release)(fobj), 0);
            std::fs::remove_file(path).unwrap();
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((sv.unknown.release)(e.status), 0);
        }
    }

    #[test]
    fn zlib_to_unmapped_pages_is_visible_when_mapped() {
        use crate::xmem::*;
        let _serial = serial();
        let bytes = *b"page boundary";
        let packed = miniz_oxide::deflate::compress_to_vec_zlib(&bytes, 6);
        unsafe {
            let mut pages = [0usize; 2];
            let mut count = 2;
            assert_eq!(
                XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()),
                1
            );
            pages.reverse();
            let mut r = request(
                &mut [],
                packed.as_ptr().cast(),
                OPT_MEMORY_SOURCE | OPT_PAGE_DESTINATION | OPT_ZLIB,
                0,
                packed.len() as u32,
            );
            r.destination_size = 64;
            r.destination = pages.as_mut_ptr().cast();
            r.page_offset = (PHYSICAL_PAGE - 4) as u64;
            assert_eq!(run_one(&r), S_OK);
            let base = XMemVirtualAlloc(std::ptr::null_mut(), 2 * PHYSICAL_PAGE, 0x2000, 3, 4);
            assert!(!base.is_null());
            assert_eq!(XMemMapPhysicalPages(base, 2, pages.as_ptr()), base);
            let dst = std::slice::from_raw_parts(
                base.cast::<u8>().add(PHYSICAL_PAGE - 5),
                bytes.len() + 2,
            );
            assert_eq!(dst[0], 0);
            assert_eq!(&dst[1..1 + bytes.len()], &bytes);
            assert_eq!(dst[bytes.len() + 1], 0);
            assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
            nativ64::api_ms_win_core_memory::release(base as usize).unwrap();
        }
    }

    /// The process's inflate cache. Tests give it a fixed bound and do not read the variable.
    fn cache_on() -> &'static inflate_cache::InflateCache {
        inflate_cache::global().expect("the inflate cache is on in tests")
    }

    /// A file of zlib streams; returns the open file object, the streams' (offset, size) and
    /// their plain bytes.
    unsafe fn zlib_file(
        e: &Env,
        name: &str,
        salt: u8,
    ) -> (
        *mut c_void,
        Vec<(u64, u32)>,
        Vec<Vec<u8>>,
        std::path::PathBuf,
    ) {
        let path =
            std::env::temp_dir().join(format!("nativ64-cache-{name}-{}.bin", std::process::id()));
        let (mut file, mut at, mut plain) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..4u32 {
            let p: Vec<u8> = (0..(3000 + 997 * i))
                .map(|k| ((k * 31 + i) as u8) ^ salt)
                .collect();
            let z = miniz_oxide::deflate::compress_to_vec_zlib(&p, 6);
            at.push((file.len() as u64, z.len() as u32));
            file.extend_from_slice(&z);
            plain.push(p);
        }
        std::fs::write(&path, &file).unwrap();
        let mut f = std::ptr::null_mut();
        let w = wide(path.to_str().unwrap());
        assert_eq!(
            (vt::<FactoryVtbl>(e.factory as *mut c_void).open_file)(
                e.factory,
                w.as_ptr(),
                std::ptr::null(),
                &mut f
            ),
            S_OK
        );
        (f, at, plain, path)
    }

    /// Reads stream `i` of `file` to an address and returns the destination and the result.
    unsafe fn read_zlib(
        e: &Env,
        file: *mut c_void,
        at: (u64, u32),
        cap: usize,
    ) -> (Vec<u8>, HRESULT) {
        let mut dst = vec![0xEEu8; cap];
        let r = request(&mut dst, file, OPT_ZLIB, at.0, at.1);
        let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
        (qv.enqueue_request)(e.queue, &r);
        (qv.enqueue_status)(e.queue, e.status, 0);
        submit(e.queue);
        (
            dst,
            (vt::<StatusVtbl>(e.status as *mut c_void).get_hresult)(e.status, 0),
        )
    }

    #[test]
    fn inflate_cache_hit_writes_what_a_miss_writes_to_an_address() {
        let _serial = serial();
        let cache = cache_on();
        unsafe {
            let e = env();
            let (file, at, plain, path) = zlib_file(&e, "address", 0);
            for (i, &a) in at.iter().enumerate() {
                let cap = plain[i].len() + 100;
                let (h0, _) = cache.counts();
                let miss = read_zlib(&e, file, a, cap);
                let hit = read_zlib(&e, file, a, cap);
                let (h1, _) = cache.counts();
                assert_eq!(miss, hit, "stream {i}");
                assert_eq!(miss.1, S_OK);
                assert_eq!(&miss.0[..plain[i].len()], &plain[i][..]);
                assert!(
                    miss.0[plain[i].len()..].iter().all(|&b| b == 0xEE),
                    "nothing past the end"
                );
                assert!(h1 > h0, "the second read is a hit");
            }
            // A buffer too small fails with the same code. A failed read is not stored.
            let small = read_zlib(&e, file, at[0], 10);
            assert_eq!(small.1, ERROR_INSUFFICIENT_BUFFER);
            // A file rewritten in place with the same size and another modification time is a miss
            // and gives the new bytes.
            let first = read_zlib(&e, file, at[1], plain[1].len());
            let (h0, m0) = cache.counts();
            let again = read_zlib(&e, file, at[1], plain[1].len());
            assert_eq!(first.0, plain[1]);
            assert_eq!(again.0, plain[1]);
            assert_eq!(
                cache.counts(),
                (h0 + 1, m0),
                "the old bytes are served while the file is unchanged"
            );
            // Another stream of the same packed size takes the place of stream 1.
            let (plain2, z2) = (0..plain[1].len())
                .find_map(|k| {
                    let mut p = plain[1].clone();
                    p[k] ^= 0xff;
                    let z = miniz_oxide::deflate::compress_to_vec_zlib(&p, 6);
                    (z.len() as u32 == at[1].1).then_some((p, z))
                })
                .expect("a stream of the same packed size");
            let rewrite = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            std::os::unix::fs::FileExt::write_all_at(&rewrite, &z2, at[1].0).unwrap();
            assert_ne!(plain2, plain[1]);
            rewrite
                .set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5))
                .unwrap();
            let (out, hr) = read_zlib(&e, file, at[1], plain[1].len());
            let (h1, m1) = cache.counts();
            assert_eq!(hr, S_OK);
            assert_eq!(out, plain2);
            assert_eq!((h1, m1), (h0 + 1, m0 + 1), "a changed file is a miss");
            (vt::<FileVtbl>(file).close)(file as *mut FileObj);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn read_counts_count_file_bytes_and_cache_hits() {
        let _serial = serial();
        let cache = cache_on();
        unsafe {
            let e = env();
            let (file, at, plain, path) = zlib_file(&e, "counts", 5);
            let before = read_counts();
            let (_, hr) = read_zlib(&e, file, at[2], plain[2].len());
            assert_eq!(hr, S_OK);
            let miss = read_counts();
            assert!(miss.file_bytes - before.file_bytes >= u64::from(at[2].1), "a miss reads the file");
            let (_, hr) = read_zlib(&e, file, at[2], plain[2].len());
            assert_eq!(hr, S_OK);
            let hit = read_counts();
            assert!(hit.cache_hits > miss.cache_hits);
            assert!(hit.cache_hit_bytes - miss.cache_hit_bytes >= plain[2].len() as u64, "a hit counts its bytes");
            assert_eq!(hit.cache_limit, cache.limit());
            (vt::<FileVtbl>(file).close)(file as *mut FileObj);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn inflate_cache_hit_writes_what_a_miss_writes_to_pages() {
        use crate::xmem::PHYSICAL_PAGE;
        let _serial = serial();
        cache_on();
        unsafe {
            let e = env();
            let (file, at, plain, path) = zlib_file(&e, "pages", 3);
            let (mut pages, base) = pages_shown(2);
            let mut shown = Vec::new();
            for _ in 0..2 {
                std::ptr::write_bytes(base, 0, 2 * PHYSICAL_PAGE);
                let mut r = request(
                    &mut [],
                    file,
                    OPT_ZLIB | OPT_PAGE_DESTINATION,
                    at[3].0,
                    at[3].1,
                );
                r.destination = pages.as_mut_ptr().cast();
                r.destination_size = (2 * PHYSICAL_PAGE) as u32;
                r.page_offset = (PHYSICAL_PAGE - 1000) as u64;
                let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
                (qv.enqueue_request)(e.queue, &r);
                (qv.enqueue_status)(e.queue, e.status, 0);
                submit(e.queue);
                assert_eq!(
                    (vt::<StatusVtbl>(e.status as *mut c_void).get_hresult)(e.status, 0),
                    S_OK
                );
                shown.push(std::slice::from_raw_parts(base, 2 * PHYSICAL_PAGE).to_vec());
            }
            assert_eq!(shown[0], shown[1]);
            assert_eq!(
                &shown[0][PHYSICAL_PAGE - 1000..PHYSICAL_PAGE - 1000 + plain[3].len()],
                &plain[3][..]
            );
            free_shown(&pages, base);
            (vt::<FileVtbl>(file).close)(file as *mut FileObj);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn inflate_cache_serves_several_queues_at_once() {
        let _serial = serial();
        cache_on();
        let path = unsafe {
            let e = env();
            let (file, _, _, path) = zlib_file(&e, "queues", 9);
            (vt::<FileVtbl>(file).close)(file as *mut FileObj);
            path
        };
        let hs: Vec<_> = (0..4)
            .map(|_| {
                let path = path.clone();
                std::thread::spawn(move || unsafe {
                    let e = env();
                    let mut f = std::ptr::null_mut();
                    let w = wide(path.to_str().unwrap());
                    assert_eq!(
                        (vt::<FactoryVtbl>(e.factory as *mut c_void).open_file)(
                            e.factory,
                            w.as_ptr(),
                            std::ptr::null(),
                            &mut f
                        ),
                        S_OK
                    );
                    let data = std::fs::read(&path).unwrap();
                    let mut at = 0usize;
                    for i in 0..4u32 {
                        let p: Vec<u8> = (0..(3000 + 997 * i))
                            .map(|k| ((k * 31 + i) as u8) ^ 9)
                            .collect();
                        let len = miniz_oxide::deflate::compress_to_vec_zlib(&p, 6).len();
                        for _ in 0..20 {
                            let (out, hr) = read_zlib(&e, f, (at as u64, len as u32), p.len());
                            assert_eq!(hr, S_OK);
                            assert_eq!(out, p);
                        }
                        at += len;
                    }
                    assert_eq!(at, data.len());
                    (vt::<FileVtbl>(f).close)(f as *mut FileObj);
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        std::fs::remove_file(path).unwrap();
    }

    /// Sets the process's inflate store for one test and takes it away at the end.
    struct StoreOn;

    impl StoreOn {
        fn new(store: inflate_store::Store) -> StoreOn {
            StoreOn::shared(Arc::new(store))
        }

        fn shared(store: Arc<inflate_store::Store>) -> StoreOn {
            inflate_store::set_for_test(Some(store));
            StoreOn
        }
    }

    impl Drop for StoreOn {
        fn drop(&mut self) {
            inflate_store::set_for_test(None);
        }
    }

    /// A store folder of its own, removed at the end.
    fn store_dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("nativ64-xstore-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Fills a store in `dir` with the reads of `path` at `reads`, as a run's misses would, and
    /// lets its writer finish.
    fn fill_store(dir: &std::path::Path, path: &std::path::Path, reads: &[((u64, u32), u32)]) -> u64 {
        use std::os::fd::AsRawFd;
        let f = std::fs::File::open(path).unwrap();
        let cfg = inflate_store::WriterConfig {
            free: Box::new(|_| None),
            ..inflate_store::WriterConfig::with_max(u64::MAX)
        };
        let s = Arc::new(inflate_store::Store::open(dir, Some(cfg)).unwrap());
        assert!(s.start_writer());
        for &(at, cap) in reads {
            let k = inflate_cache::key_of(f.as_raw_fd(), at.0, at.1, cap).unwrap();
            let mut src = vec![0u8; at.1 as usize];
            std::os::unix::fs::FileExt::read_exact_at(&f, &mut src, at.0).unwrap();
            let mut out = vec![0u8; cap as usize];
            if let Ok(n) = inflate(&src, &mut out) {
                s.offer(f.as_raw_fd(), &k, &Arc::from(&out[..n]));
            }
        }
        assert!(s.flush(std::time::Duration::from_secs(10)));
        s.written_dropped().0
    }

    fn writer_cfg() -> inflate_store::WriterConfig {
        inflate_store::WriterConfig { free: Box::new(|_| None), ..inflate_store::WriterConfig::with_max(u64::MAX) }
    }

    #[test]
    fn inflate_store_hit_writes_what_a_miss_writes_to_an_address() {
        let _serial = serial();
        unsafe {
            let e = env();
            // Two files with the same bytes: the store serves one, the other shows the miss path.
            let (served, at, plain, served_path) = zlib_file(&e, "store-served", 11);
            let (plainfile, at2, _, plain_path) = zlib_file(&e, "store-plain", 11);
            assert_eq!(at, at2);
            let dir = store_dir("address");
            // Caps no other read used, so the RAM cache holds none of them.
            let reads: Vec<_> = at
                .iter()
                .zip(&plain)
                .flat_map(|(&a, p)| [(a, p.len() as u32 + 7), (a, p.len() as u32 + 7000)])
                .chain([(at[3], 50)])
                .collect();
            assert_eq!(fill_store(&dir, &served_path, &reads), 8);
            let _on = StoreOn::new(inflate_store::Store::open(&dir, None).unwrap());
            let store = inflate_store::global().unwrap();
            for &(a, cap) in &reads {
                let (h0, _) = store.counts();
                let hit = read_zlib(&e, served, a, cap as usize);
                let (h1, _) = store.counts();
                let miss = read_zlib(&e, plainfile, a, cap as usize);
                assert_eq!(hit, miss, "read at {} cap {cap}", a.0);
                if hit.1 == S_OK {
                    assert_eq!(h1, h0 + 1, "a store hit");
                }
            }
            for f in [served, plainfile] {
                (vt::<FileVtbl>(f).close)(f as *mut FileObj);
            }
            for p in [served_path, plain_path] {
                std::fs::remove_file(p).unwrap();
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn a_runs_misses_go_to_the_inflate_stores_writer() {
        let _serial = serial();
        unsafe {
            let e = env();
            let (file, at, plain, path) = zlib_file(&e, "store-writes", 13);
            let dir = store_dir("writes");
            let store = Arc::new(inflate_store::Store::open(&dir, Some(writer_cfg())).unwrap());
            assert!(store.start_writer());
            let _on = StoreOn::shared(store.clone());
            let mut keys = Vec::new();
            for (&a, p) in at.iter().zip(&plain) {
                let cap = p.len() + 13;
                let (out, hr) = read_zlib(&e, file, a, cap);
                assert_eq!(hr, S_OK);
                assert_eq!(&out[..p.len()], &p[..]);
                use std::os::fd::AsRawFd;
                let f = std::fs::File::open(&path).unwrap();
                keys.push((inflate_cache::key_of(f.as_raw_fd(), a.0, a.1, cap as u32).unwrap(), p.clone()));
            }
            assert!(store.flush(std::time::Duration::from_secs(10)));
            let next = inflate_store::Store::open(&dir, None).unwrap();
            for (k, p) in &keys {
                assert_eq!(next.get(k).as_deref(), Some(&p[..]), "the next run is served what this one inflated");
            }
            (vt::<FileVtbl>(file).close)(file as *mut FileObj);
            std::fs::remove_file(path).unwrap();
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn inflate_store_hit_writes_what_a_miss_writes_to_pages() {
        use crate::xmem::PHYSICAL_PAGE;
        let _serial = serial();
        unsafe {
            let e = env();
            let (served, at, plain, served_path) = zlib_file(&e, "store-pages", 12);
            let (plainfile, _, _, plain_path) = zlib_file(&e, "store-pages-plain", 12);
            let dir = store_dir("pages");
            let cap = (2 * PHYSICAL_PAGE) as u32;
            assert_eq!(fill_store(&dir, &served_path, &[(at[3], cap)]), 1);
            let _on = StoreOn::new(inflate_store::Store::open(&dir, None).unwrap());
            let (mut pages, base) = pages_shown(2);
            let mut shown = Vec::new();
            for f in [served, plainfile] {
                std::ptr::write_bytes(base, 0x33, 2 * PHYSICAL_PAGE);
                let mut r = request(&mut [], f, OPT_ZLIB | OPT_PAGE_DESTINATION, at[3].0, at[3].1);
                r.destination = pages.as_mut_ptr().cast();
                r.destination_size = cap;
                r.page_offset = (PHYSICAL_PAGE - 1000) as u64;
                assert_eq!(run_one(&r), S_OK);
                shown.push(std::slice::from_raw_parts(base, 2 * PHYSICAL_PAGE).to_vec());
            }
            assert_eq!(inflate_store::global().unwrap().counts(), (1, 1));
            assert_eq!(shown[0], shown[1]);
            assert_eq!(&shown[0][PHYSICAL_PAGE - 1000..PHYSICAL_PAGE - 1000 + plain[3].len()], &plain[3][..]);
            free_shown(&pages, base);
            for f in [served, plainfile] {
                (vt::<FileVtbl>(f).close)(f as *mut FileObj);
            }
            for p in [served_path, plain_path] {
                std::fs::remove_file(p).unwrap();
            }
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn store_counts_fold_into_the_huds_read_counts() {
        let mut c = ReadCounts { file_bytes: 100, cache_hits: 2, cache_misses: 5, cache_hit_bytes: 10, ..ReadCounts::default() };
        c.cache_limit = 1000;
        c.cache_used = 400;
        let mut both = c;
        add_store_counts(&mut both, (3, 2), 300, (9999, 20000));
        assert_eq!(
            both,
            ReadCounts { file_bytes: 400, cache_limit: 1000, cache_used: 400, cache_hits: 5, cache_misses: 2, cache_hit_bytes: 310 },
            "the RAM cache's bound stays; misses are the reads neither held"
        );
        let mut alone = ReadCounts { file_bytes: 100, ..ReadCounts::default() };
        add_store_counts(&mut alone, (3, 2), 300, (9999, 20000));
        assert_eq!(
            alone,
            ReadCounts { file_bytes: 400, cache_limit: 20000, cache_used: 9999, cache_hits: 3, cache_misses: 2, cache_hit_bytes: 300 },
            "the store's cap is the bound"
        );
        let mut empty = ReadCounts::default();
        add_store_counts(&mut empty, (0, 4), 0, (0, 0));
        assert_eq!((empty.cache_limit, empty.cache_misses), (1, 4), "an empty store still shows its row");
    }

    /// Serializes the tests that read the page-list counters exactly or change shared page mappings.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// How the page-list counters moved since `before`: requests, enqueue→submit,
    /// submit→read, enqueue→read, on a stack, without a Submit copy.
    fn moved(before: PageListCounts) -> [u64; 6] {
        let a = page_list_counts();
        [
            a.requests - before.requests,
            a.enqueue_submit - before.enqueue_submit,
            a.submit_read - before.submit_read,
            a.enqueue_read - before.enqueue_read,
            a.on_stack - before.on_stack,
            a.no_submit - before.no_submit,
        ]
    }

    /// `n` physical pages (their numbers) and a reservation that shows them, for looking at
    /// what a page-destination read wrote.
    unsafe fn pages_shown(n: usize) -> (Vec<usize>, *mut u8) {
        use crate::xmem::*;
        let mut pages = vec![0usize; n];
        let mut count = n;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        let base = XMemVirtualAlloc(std::ptr::null_mut(), n * PHYSICAL_PAGE, 0x2000, 3, 4);
        assert!(!base.is_null());
        assert_eq!(XMemMapPhysicalPages(base, n, pages.as_ptr()), base);
        (pages, base.cast())
    }

    unsafe fn free_shown(pages: &[usize], base: *mut u8) {
        use crate::xmem::*;
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        nativ64::api_ms_win_core_memory::release(base as usize).unwrap();
    }

    const SRC: &[u8; 14] = b"three versions";

    /// Which of the shown pages hold [`SRC`] at offset 100 (the others must be all zeros).
    unsafe fn landed(base: *mut u8, n: usize) -> Vec<bool> {
        use crate::xmem::PHYSICAL_PAGE;
        (0..n)
            .map(|i| {
                let at = std::slice::from_raw_parts(base.add(i * PHYSICAL_PAGE + 100), SRC.len());
                assert!(at == SRC || at.iter().all(|&b| b == 0), "page {i} holds other bytes");
                at == SRC
            })
            .collect()
    }

    /// A one-page read of [`SRC`] to the page `list` names, at offset 100.
    fn page_request(list: &mut [usize]) -> Request {
        let mut r = request(&mut [], SRC.as_ptr().cast(), OPT_MEMORY_SOURCE | OPT_PAGE_DESTINATION, 0, SRC.len() as u32);
        r.destination = list.as_mut_ptr().cast();
        r.destination_size = crate::xmem::PHYSICAL_PAGE as u32;
        r.page_offset = 100;
        r
    }

    /// A page-destination read whose list names page 0 at the enqueue, page 1 at `Submit` and
    /// page 2 when the read runs (a gated read ahead of it holds the queue's thread after
    /// `Submit`). Returns which pages got the bytes, and how the counters moved.
    unsafe fn three_versions(mode: PageMode) -> (Vec<bool>, [u64; 6]) {
        nativ64::kernel_write::set_hook(Some(kernel_write_hook));
        let (pages, base) = pages_shown(3);
        let e = env();
        (*e.queue).data.asynchronous = true;
        (*e.queue).data.pages = mode;
        let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
        let sv = vt::<StatusVtbl>(e.status as *mut c_void);
        let list = Box::leak(Box::new([pages[0]]));
        let r = page_request(list);
        let hsrc = &[1u8; 4];
        let held = Box::leak(Box::new([0u8; 4]));
        let h = request(held, hsrc.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 4);
        let before = page_list_counts();
        let watch = placed(held, Place::Title, None);
        let (entered, resume) = gate(e.queue, &watch.write_gate);
        (qv.enqueue_request)(e.queue, &h);
        (qv.enqueue_request)(e.queue, &r);
        (qv.enqueue_status)(e.queue, e.status, 0);
        // The title fills the list after the enqueue, then reuses it after Submit.
        std::ptr::write_volatile(&mut list[0], pages[1]);
        (qv.submit)(e.queue);
        entered.recv_timeout(TIMEOUT).expect("worker did not enter the write hook");
        std::ptr::write_volatile(&mut list[0], pages[2]);
        drop(resume);
        assert_eq!((sv.get_hresult)(e.status, 0), S_OK);
        assert_eq!(held, hsrc);
        let got = landed(base, 3);
        let counts = moved(before);
        assert_eq!((qv.unknown.release)(e.queue), 0);
        assert_eq!((sv.unknown.release)(e.status), 0);
        drop(watch);
        drop(Box::from_raw(held));
        drop(Box::from_raw(list));
        free_shown(&pages, base);
        (got, counts)
    }

    /// With page hooks (the vkx renderer's memory manager owns the pages): a page-destination
    /// read's bytes go to the hook, not this crate's pool, with the tag taken at the enqueue; a
    /// tagged address read is written to title memory and then handed to the stage hook, before
    /// its completion; every read is reported done with its tag; a refused write fails the read.
    /// Page 1234 is in no pool: the default path would fail it.
    #[test]
    fn page_hooks_take_page_reads_with_their_tag_and_hear_every_read() {
        let _serial = serial();
        static LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());
        static REFUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        fn tag(_: &Enqueued) -> Option<RequestTag> {
            Some([0x7a; 12])
        }
        fn write(pages: &[usize], offset: usize, data: &[u8], tag: Option<&RequestTag>) -> Result<(), HRESULT> {
            LOG.lock().unwrap().push(format!(
                "write {pages:?} at {offset}: {:?} tag {:?}",
                String::from_utf8_lossy(data),
                tag.map(|t| t[0])
            ));
            if REFUSE.load(Ordering::Relaxed) { Err(E_INVALIDARG) } else { Ok(()) }
        }
        fn completed(c: &Completed) {
            LOG.lock().unwrap().push(format!(
                "done pages {:?} page_offset {} destination {} size {} fd {} tag {:?} hr {:#x}",
                c.pages,
                c.page_offset,
                (c.destination != 0) as u8,
                c.destination_size,
                c.file_fd,
                c.tag.map(|t| t[11]),
                c.hresult
            ));
        }
        fn stage(data: &[u8], tag: &RequestTag) {
            LOG.lock().unwrap().push(format!("stage {data:?} tag {}", tag[0]));
        }
        static HOOKS: PageHooks = PageHooks { tag, write, completed, stage };
        TEST_PAGE_HOOKS.with(|t| t.set(Some(&HOOKS)));
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = false;
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let mut list = [1234usize];
            let r = page_request(&mut list);
            let mut dst = [0u8; 4];
            let src = [9u8; 4];
            let a = request(&mut dst, src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 4);
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_request)(e.queue, &a);
            (qv.enqueue_status)(e.queue, e.status, 0);
            (qv.submit)(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), S_OK);
            assert_eq!(dst, src, "an address read is written as before");
            REFUSE.store(true, Ordering::Relaxed);
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_status)(e.queue, e.status, 1);
            (qv.submit)(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 1), E_INVALIDARG, "a refused page write fails its read");
            REFUSE.store(false, Ordering::Relaxed);
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((sv.unknown.release)(e.status), 0);
        }
        TEST_PAGE_HOOKS.with(|t| t.set(None));
        let tagged = tagged_reads();
        assert!(tagged[0] >= 2 && tagged[2] >= 1, "tagged reads counted by destination: {tagged:?}");
        let log = std::mem::take(&mut *LOG.lock().unwrap());
        assert_eq!(
            log,
            [
                "write [1234] at 100: \"three versions\" tag Some(122)",
                "done pages [1234] page_offset 100 destination 0 size 65536 fd -1 tag Some(122) hr 0x0",
                "stage [9, 9, 9, 9] tag 122",
                "done pages [] page_offset 0 destination 1 size 4 fd -1 tag Some(122) hr 0x0",
                "write [1234] at 100: \"three versions\" tag Some(122)",
                "done pages [1234] page_offset 100 destination 0 size 65536 fd -1 tag Some(122) hr 0x80070057",
            ]
        );
    }

    #[test]
    fn the_page_mode_defaults_to_read_and_parses_its_names() {
        assert_eq!(PageMode::default(), PageMode::Read);
        assert_eq!(QueueState::default().pages, PageMode::Read);
        for m in [PageMode::Read, PageMode::Submit, PageMode::Enqueue] {
            assert_eq!(PageMode::parse(m.name()), Some(m));
        }
        assert_eq!(PageMode::parse("Submit"), None);
        assert_eq!(PageMode::parse(""), None);
    }

    /// The default: the list as it is in title memory when the read runs.
    #[test]
    fn the_default_mode_writes_the_pages_the_list_names_when_the_read_runs() {
        let _serial = serial();
        let (got, _) = unsafe { three_versions(PageMode::default()) };
        assert_eq!(got, [false, false, true], "not the page named when the read ran");
    }

    /// `submit`: the list as copied by `Submit`, though it changed before the read ran.
    #[test]
    fn submit_mode_writes_the_pages_named_at_submit() {
        let _serial = serial();
        let (got, _) = unsafe { three_versions(PageMode::Submit) };
        assert_eq!(got, [false, true, false], "not the page named at Submit");
    }

    /// `enqueue`: the list as copied by `EnqueueRequest`, though it changed after.
    #[test]
    fn a_page_list_changed_after_the_enqueue_writes_the_pages_named_at_the_enqueue() {
        let _serial = serial();
        let (got, _) = unsafe { three_versions(PageMode::Enqueue) };
        assert_eq!(got, [true, false, false], "not the page named at the enqueue");
    }

    /// Every pair of versions that differs is counted, whatever the mode; an unchanged list
    /// counts as a request only.
    #[test]
    fn the_page_list_counters_compare_the_three_versions() {
        let _serial = serial();
        for mode in [PageMode::Read, PageMode::Submit, PageMode::Enqueue] {
            let (_, counts) = unsafe { three_versions(mode) };
            assert_eq!(counts, [1, 1, 1, 1, 0, 0], "{mode:?}");
        }
        unsafe {
            let (pages, base) = pages_shown(1);
            let mut list = [pages[0]];
            let r = page_request(&mut list);
            let before = page_list_counts();
            assert_eq!(run_one(&r), S_OK);
            assert_eq!(moved(before), [1, 0, 0, 0, 0, 0], "an unchanged list");
            assert_eq!(landed(base, 1), [true]);
            free_shown(&pages, base);
        }
        // Only enqueue→submit (changed before Submit): the read sees the Submit version.
        unsafe {
            let (pages, base) = pages_shown(2);
            let e = env();
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let mut list = [pages[0]];
            let r = page_request(&mut list);
            let before = page_list_counts();
            (qv.enqueue_request)(e.queue, &r);
            std::ptr::write_volatile(&mut list[0], pages[1]);
            submit(e.queue);
            assert_eq!(moved(before), [1, 1, 0, 1, 0, 0]);
            assert_eq!(landed(base, 2), [false, true]);
            assert_eq!((qv.unknown.release)(e.queue), 0);
            free_shown(&pages, base);
        }
    }

    /// A read run without `Submit` has no Submit copy: counted as such, no panic, and
    /// `submit` mode falls back to the list in place.
    #[test]
    fn a_read_run_without_submit_is_counted_and_uses_the_list_in_place() {
        let _serial = serial();
        for (mode, want) in [
            (PageMode::Read, [false, true]),
            (PageMode::Submit, [false, true]),
            (PageMode::Enqueue, [true, false]),
        ] {
            unsafe {
                let (pages, base) = pages_shown(2);
                let e = env();
                (*e.queue).data.pages = mode;
                let mut list = [pages[0]];
                let r = page_request(&mut list);
                let l = PageList::at_enqueue(&r);
                assert!(l.is_some());
                std::ptr::write_volatile(&mut list[0], pages[1]);
                let before = page_list_counts();
                run(e.queue, vec![Command::Read(r, "no submit".into(), l, Held::default())]);
                assert_eq!(moved(before), [1, 0, 0, 1, 0, 1], "{mode:?}");
                assert_eq!(landed(base, 2), want, "{mode:?}");
                assert_eq!((vt::<QueueVtbl>(e.queue as *mut c_void).unknown.release)(e.queue), 0);
                free_shown(&pages, base);
            }
        }
    }

    /// A list on the enqueuing thread's stack (its TEB's bounds, through GS) is counted as such;
    /// a host thread has no TEB, and its lists are not.
    #[test]
    fn a_page_list_on_the_enqueuing_threads_stack_is_counted() {
        use crate::xmem::*;
        assert_eq!(stack_bounds(), None, "a host thread has no TEB");
        let _serial = serial();
        unsafe {
            let (pages, base) = pages_shown(2);
            let [first, second] = [pages[0], pages[1]];
            let e = env();
            let q = e.queue as usize;
            let before = page_list_counts();
            std::thread::spawn(move || {
                // A stand-in TEB (NT_TIB: StackBase at 8, StackLimit at 0x10) around this
                // thread's stack, in GS as on a title thread.
                let mut list = [first, second];
                let here = list.as_ptr() as usize;
                let tib: Box<[usize; 8]> = Box::new([0, here + (1 << 20), here - (1 << 20), 0, 0, 0, 0, 0]);
                const ARCH_SET_GS: libc::c_int = 0x1001;
                assert_eq!(libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, tib.as_ptr() as usize), 0);
                assert_eq!(stack_bounds(), Some((here - (1 << 20), here + (1 << 20))));
                let src = [7u8; 16];
                let mut r = request(&mut [], src.as_ptr().cast(), OPT_MEMORY_SOURCE | OPT_PAGE_DESTINATION, 0, 16);
                r.destination = list.as_mut_ptr().cast();
                r.destination_size = (2 * PHYSICAL_PAGE) as u32;
                r.page_offset = (PHYSICAL_PAGE - 8) as u64;
                let q = q as Q;
                (vt::<QueueVtbl>(q as *mut c_void).enqueue_request)(q, &r);
                assert_eq!(libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, 0usize), 0);
                submit(q);
                drop(tib);
            })
            .join()
            .unwrap();
            assert_eq!(moved(before), [1, 0, 0, 0, 1, 0], "the list on the stack was not counted");
            let shown = std::slice::from_raw_parts(base.add(PHYSICAL_PAGE - 8), 16);
            assert_eq!(shown, &[7u8; 16], "the read across both pages");
            assert_eq!((vt::<QueueVtbl>(e.queue as *mut c_void).unknown.release)(e.queue), 0);
            free_shown(&pages, base);
        }
    }

    // ------------------------------------------------------------ destination hooks

    /// A range a test placed ([`placed`]): what the tests' destination hook answers for a
    /// destination that starts in it, the status entry its token looks at in `ended`, and the
    /// queue whose lock `ended` checks (0: none).
    #[derive(Default)]
    struct Recorder {
        ended: Mutex<Vec<(usize, bool, HRESULT, std::thread::ThreadId)>>,
        dropped: Mutex<Vec<usize>>,
        locked: Mutex<Vec<(usize, bool)>>,
        writes: Mutex<Vec<(usize, usize, bool)>>,
        write_gate: OnceLock<Gate>,
        end_gate: OnceLock<Gate>,
        on_end: OnceLock<Box<dyn Fn() + Send + Sync>>,
        panic_at: Mutex<Option<PanicAt>>,
    }

    struct Placed {
        at: usize,
        len: usize,
        place: Place,
        status: Option<(usize, u32)>,
        queue: usize,
        record: Recorder,
    }

    impl std::ops::Deref for Placed {
        type Target = Recorder;
        fn deref(&self) -> &Recorder {
            &self.record
        }
    }

    impl Placed {
        fn on_end(&self, action: impl Fn() + Send + Sync + 'static) {
            assert!(self.on_end.set(Box::new(action)).is_ok());
        }

        fn ends(&self) -> Vec<(usize, bool)> {
            self.ended.lock().unwrap().iter().map(|e| (e.0, e.1)).collect()
        }

        fn pause(&self, at: usize, gate: &OnceLock<Gate>) {
            if at == self.at {
                if let Some(gate) = gate.get() {
                    gate.pause();
                }
            }
        }
    }

    unsafe fn gate(q: Q, slot: &OnceLock<Gate>) -> (Receiver<()>, GateGuard) {
        // A failed worker start would run Submit (and this hook) on the observer.
        // Explicit inline tests instead submit on a separate thread.
        if (*q).data.asynchronous {
            assert!(worker(q).is_some(), "cannot arm an async hook gate without a worker");
        }
        let (gate, entry, resume) = Gate::new(q);
        assert!(slot.set(gate).is_ok());
        (entry, resume)
    }

    #[test]
    fn async_hook_gate_rejects_inline_fallback_before_arming() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = true;
            // Same cached result as a failed spawn, without exhausting OS threads.
            (*e.queue).data.worker_started.set(false).unwrap();
            let slot = OnceLock::new();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| gate(e.queue, &slot)));
            assert!(result.is_err(), "observer could park in its own Submit");
            assert!(slot.get().is_none());
            assert_eq!(release(e.queue), 0);
            assert_eq!(release(e.status), 0);
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PanicAt {
        Enqueue,
        End,
        Drop,
    }

    // Only dispatch is global. A token records to its placement even after the
    // same address is registered again.
    static PLACES: Mutex<Vec<Arc<Placed>>> = Mutex::new(Vec::new());

    fn placement(at: usize) -> Option<Arc<Placed>> {
        PLACES.lock().unwrap().iter().find(|p| (p.at..p.at + p.len).contains(&at)).cloned()
    }

    struct Token {
        at: usize,
        placed: Arc<Placed>,
    }

    impl Drop for Token {
        fn drop(&mut self) {
            self.placed.dropped.lock().unwrap().push(self.at);
            let panic_at = *self.placed.panic_at.lock().unwrap();
            assert!(panic_at != Some(PanicAt::Drop), "injected token drop panic");
        }
    }

    // A tokenless callback carries no destination identity. Only the synchronous
    // tokenless test opts its own thread into this hook behavior.
    thread_local! {
        static TOKENLESS: std::cell::RefCell<Option<Vec<bool>>> = const { std::cell::RefCell::new(None) };
    }

    fn test_enqueue(at: usize, _len: usize) -> (Place, Option<Kept>) {
        if TOKENLESS.with_borrow(Option::is_some) {
            return (Place::Own, None);
        }
        let Some(p) = placement(at) else { return (Place::Title, None) };
        let panic_at = *p.panic_at.lock().unwrap();
        assert!(panic_at != Some(PanicAt::Enqueue), "injected enqueue panic");
        (p.place, Some(Box::new(Token { at, placed: p })))
    }

    fn test_ended(kept: Option<Kept>, ok: bool) {
        let Some(kept) = kept else {
            TOKENLESS.with_borrow_mut(|log| {
                if let Some(log) = log { log.push(ok); }
            });
            return;
        };
        let token = kept.downcast::<Token>().expect("the tests' token");
        let p = &token.placed;
        let entry = p.status.map_or(S_OK, |(s, i)| unsafe { status_hresult(s as *mut StatusObj, i) });
        if p.queue != 0 {
            // SAFETY: only callers that keep a queue reference use placed_on.
            let inner = unsafe { &(*(p.queue as Q)).data.inner };
            let held = matches!(inner.try_lock(), Err(std::sync::TryLockError::WouldBlock));
            p.locked.lock().unwrap().push((token.at, held));
        }
        if let Some(action) = p.on_end.get() {
            action();
        }
        p.pause(token.at, &p.end_gate);
        p.ended.lock().unwrap().push((token.at, ok, entry, std::thread::current().id()));
        let panic_at = *p.panic_at.lock().unwrap();
        assert!(panic_at != Some(PanicAt::End), "injected ended panic");
    }

    struct Registration(Arc<Placed>);

    impl std::ops::Deref for Registration {
        type Target = Placed;
        fn deref(&self) -> &Placed {
            &self.0
        }
    }

    impl Drop for Registration {
        fn drop(&mut self) {
            PLACES.lock().unwrap().retain(|p| !Arc::ptr_eq(p, &self.0));
        }
    }

    fn placed(dst: &[u8], place: Place, status: Option<(*mut StatusObj, u32)>) -> Registration {
        placed_with(dst, place, status, 0)
    }

    fn placed_on(dst: &[u8], place: Place, queue: Q) -> Registration {
        placed_with(dst, place, None, queue as usize)
    }

    fn placed_with(dst: &[u8], place: Place, status: Option<(*mut StatusObj, u32)>, queue: usize) -> Registration {
        let _ = set_destination_hooks(DestinationHooks { enqueue: test_enqueue, ended: test_ended });
        let p = Arc::new(Placed {
            at: dst.as_ptr() as usize,
            len: dst.len().max(1),
            place,
            status: status.map(|(s, i)| (s as usize, i)),
            queue,
            record: Recorder::default(),
        });
        PLACES.lock().unwrap().push(p.clone());
        Registration(p)
    }

    /// `Own`: the bytes land and the kernel-write hook hears nothing of them; `Title`: the
    /// write is bracketed as without hooks. Both tokens come back to `ended` with `ok`.
    #[test]
    fn an_own_destination_is_written_with_nothing_announced() {
        nativ64::kernel_write::set_hook(Some(kernel_write_hook));
        unsafe {
            let mut own = vec![0u8; 64];
            let mut title = vec![0u8; 16];
            let own_log = placed(&own, Place::Own, None);
            let title_log = placed(&title, Place::Title, None);
            let src = *b"renderer's own";
            let r = request(&mut own[..16], src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 14);
            assert_eq!(run_one(&r), S_OK);
            assert_eq!(&own[..14], b"renderer's own");
            // zlib into the renderer's memory: inflated in place, nothing announced either
            let data = [4u8; 40];
            let packed = miniz_oxide::deflate::compress_to_vec_zlib(&data, 6);
            let r = request(&mut own[16..], packed.as_ptr().cast(), OPT_MEMORY_SOURCE | OPT_ZLIB, 0, packed.len() as u32);
            assert_eq!(run_one(&r), S_OK);
            assert_eq!(&own[16..56], &data);
            assert_eq!(*own_log.writes.lock().unwrap(), vec![]);
            let at = own.as_ptr() as usize;
            let ended = own_log.ends();
            assert_eq!(ended, [(at, true), (at + 16, true)]);
            assert_eq!(*own_log.dropped.lock().unwrap(), [at, at + 16]);

            let r = request(&mut title, src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 5);
            assert_eq!(run_one(&r), S_OK);
            assert_eq!(&title[..5], b"rende");
            let at = title.as_ptr() as usize;
            assert_eq!(*title_log.writes.lock().unwrap(), vec![(at, 5, false), (at, 5, true)]);
            assert_eq!(title_log.ends(), [(at, true)]);
        }
    }

    /// `Refused`: nothing is read or written, the request fails with `E_INVALIDARG` in its
    /// status entry and the error record, and `ended` hears `ok` false.
    #[test]
    fn a_refused_destination_fails_the_request_and_its_status_entry() {
        nativ64::kernel_write::set_hook(Some(kernel_write_hook));
        unsafe {
            let mut d = vec![0u8; 8];
            let record = placed(&d, Place::Refused, None);
            let e = env();
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let src = [9u8; 8];
            let r = request(&mut d, src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 8);
            (qv.enqueue_request)(e.queue, &r);
            (qv.enqueue_status)(e.queue, e.status, 0);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), E_INVALIDARG);
            let mut rec = [0u8; ERROR_RECORD_SIZE];
            (qv.retrieve_error_record)(e.queue, rec.as_mut_ptr());
            assert_eq!(i32::from_le_bytes(rec[4..8].try_into().unwrap()), E_INVALIDARG);
            assert_eq!(d, [0u8; 8]);
            assert_eq!(*record.writes.lock().unwrap(), vec![]);
            let at = d.as_ptr() as usize;
            assert_eq!(record.ends(), [(at, false)]);
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((sv.unknown.release)(e.status), 0);
        }
    }

    /// `ended` runs on the queue's thread after its read and before the status entry after
    /// that read is written (it sees the entry still pending), with `ok` as the read went.
    #[test]
    fn ended_runs_before_the_status_entry_after_its_read() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = true;
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let mut d = [0u8; 64];
            let first = placed(&d[..32], Place::Title, Some((e.status, 0)));
            let second = placed(&d[32..], Place::Own, Some((e.status, 1)));
            let src = *b"before the status";
            let ra = request(&mut d[..32], src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 17);
            // too big for its destination: fails
            let rb = request(&mut d[32..40], src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 17);
            (qv.enqueue_request)(e.queue, &ra);
            (qv.enqueue_status)(e.queue, e.status, 0);
            (qv.enqueue_request)(e.queue, &rb);
            (qv.enqueue_status)(e.queue, e.status, 1);
            submit(e.queue);
            assert_eq!((sv.get_hresult)(e.status, 0), S_OK);
            assert_eq!((sv.get_hresult)(e.status, 1), ERROR_INSUFFICIENT_BUFFER);
            assert_eq!(&d[..17], b"before the status");
            let at = d.as_ptr() as usize;
            let ended = [first.ended.lock().unwrap().clone(), second.ended.lock().unwrap().clone()].concat();
            let seen: Vec<_> = ended.iter().map(|e| (e.0, e.1, e.2)).collect();
            assert_eq!(seen, [(at, true, E_PENDING), (at + 32, false, E_PENDING)]);
            let here = std::thread::current().id();
            assert!(ended.iter().all(|e| e.3 != here), "on the queue's thread");
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((sv.unknown.release)(e.status), 0);
        }
    }

    fn close_waits_for_a_detached_batch(asynchronous: bool) {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = asynchronous;
            let (gate, detached, resume) = Gate::new(e.queue);
            (*e.queue).data.detached = Some(gate);
            let closing = observe_close(e.queue);
            // Keep the write target live even on a timeout with a stuck thread.
            let dst = Box::leak(Box::new([0u8; 1]));
            let own = placed(dst, Place::Own, None);
            let r = request(dst, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1);
            q_enqueue_request(e.queue, &r);
            let q = e.queue as usize;
            let (submitted, submit_done) = channel();
            std::thread::spawn(move || {
                q_submit(q as Q);
                let _ = submitted.send(());
            });
            detached.recv_timeout(TIMEOUT).expect("Submit did not detach the batch");
            close_while_gated(e.queue, closing, resume);
            assert_eq!(own.ends(), [(dst.as_ptr() as usize, true)]);
            assert_eq!(dst, b"x");
            submit_done.recv_timeout(TIMEOUT).expect("Submit did not return");
            drop(own);
            drop(Box::from_raw(dst));
            assert_eq!(release(e.queue), 0);
            assert_eq!(release(e.status), 0);
        }
    }

    #[test]
    fn close_waits_for_a_detached_batch_inline() {
        close_waits_for_a_detached_batch(false);
    }

    #[test]
    fn close_waits_for_a_detached_batch_on_worker() {
        close_waits_for_a_detached_batch(true);
    }

    /// A read into the renderer's own memory dropped unrun (cancelled, dropped by `Close`,
    /// enqueued on a closed queue) ends once with `ok` false, on the thread that dropped it,
    /// with the queue's lock not held; its token is dropped once and nothing is written.
    #[test]
    fn an_own_read_dropped_unrun_ends_once_failed() {
        unsafe {
            let e = env();
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let mut d = vec![0u8; 96];
            let record = placed_on(&d, Place::Own, e.queue);
            let src = [3u8; 32];
            let at = d.as_ptr() as usize;
            let cancelled = request(&mut d[..32], src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32);
            let closed = request(&mut d[32..64], src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32);
            let late = request(&mut d[64..], src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32);
            (qv.enqueue_request)(e.queue, &cancelled);
            assert_eq!(*record.dropped.lock().unwrap(), [0usize; 0]);
            assert!(record.ends().is_empty());
            (qv.cancel_requests_with_tag)(e.queue, u64::MAX, 7);
            assert_eq!(record.ends(), [(at, false)], "cancelled");
            assert_eq!(*record.dropped.lock().unwrap(), [at]);
            assert!(!destination_in_flight(at, 32));
            (qv.enqueue_request)(e.queue, &closed);
            (qv.close)(e.queue);
            assert_eq!(record.ends(), [(at, false), (at + 32, false)], "dropped by Close");
            assert_eq!(*record.dropped.lock().unwrap(), [at, at + 32]);
            (qv.enqueue_request)(e.queue, &late);
            assert_eq!(record.ends(), [(at, false), (at + 32, false), (at + 64, false)], "on a closed queue");
            assert_eq!(*record.dropped.lock().unwrap(), [at, at + 32, at + 64]);
            assert!(!destination_in_flight(at, 96));
            let here = std::thread::current().id();
            assert!(record.ended.lock().unwrap().iter().all(|e| e.3 == here), "on the dropping thread");
            assert_eq!(*record.locked.lock().unwrap(), [(at, false), (at + 32, false), (at + 64, false)], "no queue lock held");
            // Cancel and Close again: nothing ends twice.
            (qv.cancel_requests_with_tag)(e.queue, u64::MAX, 7);
            (qv.close)(e.queue);
            assert_eq!(record.ended.lock().unwrap().len(), 3);
            assert_eq!(d, [0u8; 96], "nothing ran");
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((vt::<StatusVtbl>(e.status as *mut c_void).unknown.release)(e.status), 0);
        }
    }

    #[test]
    fn enqueue_panic_refuses_the_destination_and_token_drop_panic_releases_the_file() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = false;
            let mut d = [0u8; 1];
            let record = placed(&d, Place::Title, None);
            *record.panic_at.lock().unwrap() = Some(PanicAt::Enqueue);
            q_enqueue_request(e.queue, &request(&mut d, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1));
            q_enqueue_status(e.queue, e.status, 0);
            q_submit(e.queue);
            assert_eq!(status_hresult(e.status, 0), E_INVALIDARG);
            assert_eq!(d, [0]);

            *record.panic_at.lock().unwrap() = Some(PanicAt::Drop);
            let f = FileObj::create(&FILE_VTBL, &[], FileState { fd: AtomicI32::new(-1) });
            q_enqueue_request(e.queue, &request(&mut d, f.cast(), 0, 0, 1));
            q_close(e.queue);
            assert_eq!(release(f), 0);
            assert_eq!(release(e.status), 0);
            assert_eq!(release(e.queue), 0);
        }
    }

    #[test]
    fn decoder_panic_completes_status_and_event_without_retry() {
        use std::os::fd::IntoRawFd;
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        fn decode(bc: u8, _: &[u8], _: &mut [u8]) -> bool {
            if bc == 7 {
                CALLS.fetch_add(1, Ordering::Relaxed);
                panic!("injected decoder panic");
            }
            true
        }
        for ahead in [false, true] {
            unsafe {
                let e = env();
                (*e.queue).data.asynchronous = true;
                (*e.queue).data.decoder = Some(decode);
                let fd = std::fs::File::open("/dev/zero").unwrap().into_raw_fd();
                let file = FileObj::create(&FILE_VTBL, &[], FileState { fd: AtomicI32::new(fd) });
                // Two eligible file reads reaching AHEAD_LEAST, or two ordinary memory reads.
                let (src, options) = if ahead { (file.cast_const().cast(), 0) } else { (b"x".as_ptr().cast(), OPT_MEMORY_SOURCE) };
                let mut dst = vec![0u8; AHEAD_LEAST];
                let (a, b) = dst.split_at_mut(AHEAD_LEAST / 2);
                let ev = create_event(None, true, false);
                let before = CALLS.load(Ordering::Relaxed);
                q_enqueue_request(e.queue, &request(a, src, options | 7 << 1, 0, 1));
                q_enqueue_status(e.queue, e.status, 0);
                q_enqueue_set_event(e.queue, ev);
                q_enqueue_request(e.queue, &request(b, src, options | 6 << 1, 0, 1));
                q_enqueue_status(e.queue, e.status, 1);
                q_submit(e.queue);
                q_close(e.queue);
                assert_eq!(status_hresult(e.status, 0), ERROR_INVALID_DATA);
                assert_eq!(nativ64::handles::wait(&[ev], false, 0), 0);
                assert_eq!(status_hresult(e.status, 1), S_OK);
                assert_eq!(CALLS.load(Ordering::Relaxed) - before, 1);
                close_handle(ev);
                assert_eq!(release(file), 0);
                assert_eq!(release(e.status), 0);
                assert_eq!(release(e.queue), 0);
            }
        }
    }

    #[test]
    fn nested_inline_submits_do_not_wait_on_each_others_outer_batch() {
        unsafe {
            let queues = [env(), env()];
            // All pointers stay valid even if the bounded observer detects a deadlock.
            let dst = Box::leak(Box::new([0u8; 4]));
            let mut guards = Vec::new();
            let mut placements = Vec::new();
            let (finished, done) = channel();
            let read = |d: &mut [u8]| request(d, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1);
            for (i, e) in queues.iter().enumerate() {
                (*e.queue).data.asynchronous = false;
                let q = e.queue as usize;
                let other = queues[1 - i].queue as usize;
                let outer = placed(&dst[i..i + 1], Place::Own, None);
                let inner = placed(&dst[i + 2..i + 3], Place::Own, None);
                let (hold, entered, resume) = Gate::new(e.queue);
                outer.on_end(move || {
                    hold.pause();
                    q_submit(other as Q);
                });
                inner.on_end(move || q_close(q as Q));
                q_enqueue_request(e.queue, &read(&mut dst[i..i + 1]));
                let finished = finished.clone();
                std::thread::spawn(move || {
                    q_submit(q as Q);
                    let _ = finished.send(());
                });
                entered.recv_timeout(TIMEOUT).expect("outer batch did not enter ended");
                q_enqueue_request(e.queue, &read(&mut dst[i + 2..i + 3]));
                q_enqueue_status(e.queue, e.status, 0);
                placements.push((outer, inner));
                guards.push(resume);
            }
            // A -> B and B -> A. Both outer batches are outstanding; each nested
            // submit must retire just its own batch, not drain the opposite queue.
            for guard in &guards { guard.open(); }
            for _ in &queues { done.recv_timeout(TIMEOUT).expect("nested Submit deadlocked"); }
            drop(guards);
            for (e, (outer, inner)) in queues.into_iter().zip(placements) {
                assert_eq!(outer.ends(), [(outer.at, true)]);
                assert_eq!(inner.ends(), [(inner.at, true)]);
                assert_eq!(status_hresult(e.status, 0), S_OK);
                assert_eq!(release(e.queue), 0);
                assert_eq!(release(e.status), 0);
            }
            assert_eq!(dst, b"xxxx");
            drop(Box::from_raw(dst));
        }
    }

    #[test]
    fn close_outlives_last_external_release_in_pending_ended() {
        unsafe {
            let e = env();
            let lifetime = Arc::downgrade(&(*e.queue).data.work);
            let mut dst = [0];
            let own = placed(&dst, Place::Own, None);
            let q = e.queue as usize;
            let (released, count) = channel();
            own.on_end(move || {
                let q = q as Q;
                // If Close forgot its pin, do not invalidate q before its wait.
                let left = ((*q).ref_count() > 1).then(|| release(q));
                released.send(left).unwrap();
            });
            q_enqueue_request(e.queue, &request(&mut dst, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1));
            q_close(e.queue); // no submitted batch to keep the queue alive
            let left = count.recv_timeout(TIMEOUT).unwrap();
            if left.is_none() {
                release(e.queue); // hook kept the title reference in the regression case
            }
            assert_eq!(left, Some(1), "ordinary Close must own a queue reference");
            assert_eq!(own.ends(), [(own.at, false)]);
            assert_eq!(dst, [0]);
            assert!(lifetime.upgrade().is_none(), "queue still live after Close");
            assert_eq!(release(e.status), 0);
        }
    }

    #[test]
    fn inline_batch_outlives_last_external_release_in_ended() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = false;
            let lifetime = Arc::downgrade(&(*e.queue).data.work);
            let q = e.queue as usize;
            let mut dst = [0; 2];
            let first = placed(&dst[..1], Place::Own, None);
            let (released, count) = channel();
            first.on_end(move || {
                let q = q as Q;
                q_close(q);
                // Make a missing batch reference a test failure, not a use-after-free.
                let left = ((*q).ref_count() > 1).then(|| release(q));
                released.send(left).unwrap();
            });
            for d in dst.chunks_mut(1) {
                q_enqueue_request(e.queue, &request(d, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1));
            }
            q_enqueue_status(e.queue, e.status, 0);
            q_submit(e.queue);
            let left = count.recv_timeout(TIMEOUT).unwrap();
            if left.is_none() {
                release(e.queue); // hook kept the title reference in the regression case
            }
            assert_eq!(left, Some(1), "inline Submit must own its batch reference");
            assert_eq!(dst, *b"xx");
            assert_eq!(status_hresult(e.status, 0), S_OK);
            assert!(lifetime.upgrade().is_none(), "queue still live after Submit");
            assert_eq!(release(e.status), 0);
        }
    }

    #[test]
    fn refused_read_does_not_restart_the_ahead_decoder() {
        use std::os::fd::IntoRawFd;
        static CALLS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
        fn decode(bc: u8, _: &[u8], _: &mut [u8]) -> bool {
            let calls = CALLS[usize::from(bc - 1)].fetch_add(1, Ordering::Relaxed);
            if bc == 3 && calls == 0 { panic!("P fails only on its first decode"); }
            true
        }
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = false;
            (*e.queue).data.decoder = Some(decode);
            let fd = std::fs::File::open("/dev/zero").unwrap().into_raw_fd();
            let file = FileObj::create(&FILE_VTBL, &[], FileState { fd: AtomicI32::new(fd) });
            // A, refused R, panicking P, B: the first pass fills slots A, P, B.
            // Separate status entries keep R's failure from masking P's result.
            let mut dst = vec![0; 4 * AHEAD_LEAST];
            let _refused = placed(&dst[AHEAD_LEAST..2 * AHEAD_LEAST], Place::Refused, None);
            for (i, d) in dst.chunks_mut(AHEAD_LEAST).enumerate() {
                let bc = i as u64 + 1;
                q_enqueue_request(e.queue, &request(d, file.cast(), bc << 1, 0, 1));
                q_enqueue_status(e.queue, e.status, i as u32);
            }
            q_submit(e.queue);
            let calls = CALLS.each_ref().map(|n| n.load(Ordering::Relaxed));
            assert_eq!(calls, [1, 0, 1, 1]);
            let statuses = [0, 1, 2, 3].map(|i| status_hresult(e.status, i));
            assert_eq!(statuses, [S_OK, E_INVALIDARG, ERROR_INVALID_DATA, S_OK]);
            assert_eq!(release(file), 0);
            assert_eq!(release(e.queue), 0);
            assert_eq!(release(e.status), 0);
        }
    }

    fn reentrant_close(asynchronous: bool) {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = asynchronous;
            let closing = observe_close(e.queue);
            let dst = Box::leak(Box::new([0u8; 3]));
            let first = placed(&dst[..1], Place::Own, None);
            let rest = placed(&dst[1..], Place::Own, None);
            let at = dst.as_ptr() as usize;
            let (returned, reentered) = channel();
            let q = e.queue as usize;
            first.on_end(move || {
                q_close(q as Q);
                let _ = returned.send(());
            });
            let (in_hook, resume_hook) = gate(e.queue, &first.end_gate);
            let (detach, detached, resume_submit) = Gate::new(e.queue);
            (*e.queue).data.detached = Some(detach);
            let read = |d: &mut [u8]| request(d, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1);
            q_enqueue_request(e.queue, &read(&mut dst[..1]));
            q_enqueue_request(e.queue, &read(&mut dst[1..2]));
            let q = e.queue as usize;
            let (returned, submitted) = channel();
            std::thread::spawn(move || {
                q_submit(q as Q);
                let _ = returned.send(());
            });
            detached.recv_timeout(TIMEOUT).unwrap();
            q_enqueue_request(e.queue, &read(&mut dst[2..]));
            resume_submit.open();
            reentered.recv_timeout(TIMEOUT).expect("Close waited on its own callback");
            in_hook.recv_timeout(TIMEOUT).unwrap();
            assert!(rest.ends().is_empty(), "the hook requested close; it did not perform the discard");
            close_while_gated(e.queue, closing, resume_hook);
            submitted.recv_timeout(TIMEOUT).unwrap();
            let mut ends = rest.ends();
            ends.sort_unstable();
            assert_eq!(ends, [(at + 1, true), (at + 2, false)]);
            assert_eq!(dst, b"xx\0");
            drop((first, rest));
            drop(Box::from_raw(dst));
            assert_eq!(release(e.queue), 0);
            assert_eq!(release(e.status), 0);
        }
    }

    #[test]
    fn reentrant_close_inline() { reentrant_close(false); }

    #[test]
    fn reentrant_close_on_worker() { reentrant_close(true); }

    #[test]
    fn completion_panic_fails_the_status_and_error_record_after_copy() {
        unsafe {
            let e = env();
            let mut dst = [0];
            let own = placed(&dst, Place::Own, None);
            *own.panic_at.lock().unwrap() = Some(PanicAt::End);
            q_enqueue_request(e.queue, &request(&mut dst, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1));
            q_enqueue_status(e.queue, e.status, 0);
            submit(e.queue);
            assert_eq!(dst, *b"x");
            assert_eq!(own.ends(), [(dst.as_ptr() as usize, true)], "no retry after partial completion");
            assert_eq!(status_hresult(e.status, 0), ERROR_GEN_FAILURE);
            let mut rec = [0; ERROR_RECORD_SIZE];
            q_error_record(e.queue, rec.as_mut_ptr());
            assert_eq!(u32::from_le_bytes(rec[..4].try_into().unwrap()), 1);
            assert_eq!(i32::from_le_bytes(rec[4..8].try_into().unwrap()), ERROR_GEN_FAILURE);
            assert_eq!(release(e.queue), 0);
            assert_eq!(release(e.status), 0);
        }
    }

    #[test]
    fn abandoning_a_gate_drains_before_observer_cleanup_returns() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = true;
            let dst = Box::leak(Box::new([0u8; 2]));
            let first = placed(&dst[..1], Place::Own, None);
            let second = placed(&dst[1..], Place::Own, None);
            let (entered, abandoned) = gate(e.queue, &first.end_gate);
            let (later, resume) = gate(e.queue, &second.end_gate);
            for d in dst.chunks_mut(1) {
                q_enqueue_request(e.queue, &request(d, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1));
            }
            q_enqueue_status(e.queue, e.status, 0);
            q_submit(e.queue);
            entered.recv_timeout(TIMEOUT).unwrap();
            let (finished, cleanup) = channel();
            let status = e.status as usize;
            std::thread::spawn(move || {
                // Same Drop path as an early assertion/observer timeout.
                drop(abandoned);
                let _ = finished.send(status_hresult(status as *mut StatusObj, 0));
            });
            later.recv_timeout(TIMEOUT).expect("cleanup did not open the abandoned gate");
            let early = cleanup.recv_timeout(Duration::from_millis(100));
            resume.open();
            assert_eq!(early, Err(std::sync::mpsc::RecvTimeoutError::Timeout));
            assert_eq!(cleanup.recv_timeout(TIMEOUT).unwrap(), S_OK);
            assert_eq!(release(e.status), 0);
            assert_eq!(release(e.queue), 0);
            drop((first, second));
            drop(Box::from_raw(dst));
        }
    }

    #[test]
    fn tokenless_own_reads_end_once_on_submit_and_cancel() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = false;
            let _ = set_destination_hooks(DestinationHooks { enqueue: test_enqueue, ended: test_ended });
            TOKENLESS.set(Some(Vec::new()));
            let mut d = [0; 1];
            let r = request(&mut d, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1);
            q_enqueue_request(e.queue, &r);
            q_submit(e.queue);
            q_enqueue_request(e.queue, &r);
            q_cancel(e.queue, u64::MAX, 7);
            q_close(e.queue);
            assert_eq!(TOKENLESS.take().unwrap(), [true, false]);
            assert_eq!(release(e.queue), 0);
            assert_eq!(release(e.status), 0);
        }
    }

    fn panicking_ended(submitted: bool) {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = true;
            let f = FileObj::create(&FILE_VTBL, &[], FileState { fd: AtomicI32::new(-1) });
            let dst = Box::leak(Box::new([0u8; 2]));
            let first = placed(&dst[..1], Place::Own, None);
            let second = placed(&dst[1..], Place::Own, None);
            let at = dst.as_ptr() as usize;
            *first.panic_at.lock().unwrap() = Some(PanicAt::End);
            for d in dst.chunks_mut(1) {
                q_enqueue_request(e.queue, &request(d, f.cast(), 0, 0, 1));
            }
            q_enqueue_status(e.queue, e.status, 0);
            assert_eq!((*f).ref_count(), 3);
            if submitted {
                q_submit(e.queue);
            }
            start_close(e.queue).recv_timeout(TIMEOUT).expect("Close stuck after hook panic");
            // The closed file fails both reads when submitted. The first hook ran
            // partially; retrying it or skipping the second hook would be wrong.
            assert_eq!(first.ends(), [(at, false)]);
            assert_eq!(second.ends(), [(at + 1, false)]);
            assert!(!destination_in_flight(at, 2));
            assert_eq!(status_hresult(e.status, 0), if submitted { ERROR_INVALID_HANDLE } else { E_PENDING });
            assert_eq!(release(f), 0);
            assert_eq!(release(e.status), 0);
            assert_eq!(release(e.queue), 0);
            drop((first, second));
            drop(Box::from_raw(dst));
        }
    }

    #[test]
    fn pending_ended_panic_does_not_skip_discard() {
        panicking_ended(false);
    }

    #[test]
    fn worker_ended_panic_does_not_skip_batch_retirement() {
        panicking_ended(true);
    }

    /// `Close` with several reads into the renderer's memory pending (a status entry and a
    /// read of the title's between them): each ends once failed, the status array's reference
    /// is let go; a queue released without `Close` does the same for what it still held.
    #[test]
    fn close_and_last_release_end_each_pending_own_read_once_failed() {
        unsafe {
            let e = env();
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let sv = vt::<StatusVtbl>(e.status as *mut c_void);
            let mut d = vec![0u8; 128];
            let own_log = placed(&d[..96], Place::Own, None);
            let src = [5u8; 32];
            let at = d.as_ptr() as usize;
            let reads: Vec<_> = (0..4)
                .map(|i| request(&mut d[i * 32..(i + 1) * 32], src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32))
                .collect();
            (qv.enqueue_request)(e.queue, &reads[0]);
            (qv.enqueue_status)(e.queue, e.status, 0);
            (qv.enqueue_request)(e.queue, &reads[3]); // the title's: no token
            (qv.enqueue_request)(e.queue, &reads[1]);
            (qv.enqueue_request)(e.queue, &reads[2]);
            (qv.close)(e.queue);
            assert_eq!(own_log.ends(), [(at, false), (at + 32, false), (at + 64, false)]);
            assert_eq!(*own_log.dropped.lock().unwrap(), [at, at + 32, at + 64]);
            assert!(!destination_in_flight(at, 128));
            assert_eq!(d, [0u8; 128], "nothing ran");
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((sv.unknown.release)(e.status), 0, "Close let go of the status entry's reference");

            // Released with reads pending and no Close.
            let e = env();
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            (qv.enqueue_request)(e.queue, &reads[0]);
            (qv.enqueue_status)(e.queue, e.status, 1);
            (qv.enqueue_request)(e.queue, &reads[1]);
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!(own_log.ends(), [(at, false), (at + 32, false), (at + 64, false), (at, false), (at + 32, false)]);
            assert!(!destination_in_flight(at, 128));
            assert_eq!((vt::<StatusVtbl>(e.status as *mut c_void).unknown.release)(e.status), 0);
        }
    }

    #[test]
    fn reusing_a_destination_starts_a_fresh_callback_record() {
        unsafe {
            let e = env();
            let mut d = [0u8; 1];
            let old = placed(&d, Place::Own, None);
            let r = request(&mut d, b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1);
            q_enqueue_request(e.queue, &r);
            drop(old);
            let fresh = placed(&d, Place::Own, None);
            // Even a late callback for the old placement must not enter the new log.
            q_close(e.queue);
            assert!(fresh.ends().is_empty());
            assert!(fresh.dropped.lock().unwrap().is_empty());
            q_enqueue_request(e.queue, &r);
            assert_eq!(fresh.ends(), [(d.as_ptr() as usize, false)]);
            assert_eq!(release(e.queue), 0);
            assert_eq!(release(e.status), 0);
        }
    }

    #[test]
    fn worker_final_release_ends_the_pending_read_and_exits() {
        unsafe {
            let e = env();
            (*e.queue).data.asynchronous = true;
            let (alive, exited) = channel();
            let work = &(*e.queue).data.work;
            assert!(work.lifetime.set(alive).is_ok());
            let dst = Box::leak(Box::new([0u8; 2]));
            // Neither token refers back to the queue being destroyed.
            let own = placed(dst, Place::Own, None);
            let (entered, resume) = gate(e.queue, &own.end_gate);
            let at = dst.as_ptr() as usize;
            q_enqueue_request(e.queue, &request(&mut dst[..1], b"x".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1));
            q_submit(e.queue);
            entered.recv_timeout(TIMEOUT).expect("worker did not enter ended");
            q_enqueue_request(e.queue, &request(&mut dst[1..], b"y".as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 1));
            q_enqueue_status(e.queue, e.status, 0);
            assert_eq!(release(e.queue), 1); // only the worker owns the queue now
            resume.open();
            assert_eq!(exited.recv_timeout(TIMEOUT), Err(std::sync::mpsc::RecvTimeoutError::Disconnected));
            let worker = own.ended.lock().unwrap()[0].3;
            assert_ne!(worker, std::thread::current().id());
            assert_eq!(*own.ended.lock().unwrap(), [(at, true, S_OK, worker), (at + 1, false, S_OK, worker)]);
            assert_eq!(*own.dropped.lock().unwrap(), [at, at + 1]);
            assert!(!destination_in_flight(at, 2));
            assert_eq!(dst, b"x\0");
            assert_eq!(release(e.status), 0);
            drop(own);
            drop(Box::from_raw(dst));
        }
    }

    /// Tokens of other places (the title's memory, refused) keep their contract: dropped
    /// unrun, once, with nothing said to `ended`.
    #[test]
    fn other_tokens_dropped_unrun_drop_without_ended() {
        unsafe {
            let e = env();
            let qv = vt::<QueueVtbl>(e.queue as *mut c_void);
            let mut d = vec![0u8; 128];
            let title_log = placed(&d[..64], Place::Title, None);
            let refused = placed(&d[64..], Place::Refused, None);
            let src = [3u8; 32];
            let at = d.as_ptr() as usize;
            let r = |d: &mut [u8]| request(d, src.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32);
            let (title_a, title_b) = (r(&mut d[..32]), r(&mut d[32..64]));
            let (refused_a, refused_b) = (r(&mut d[64..96]), r(&mut d[96..]));
            (qv.enqueue_request)(e.queue, &title_a);
            (qv.enqueue_request)(e.queue, &refused_a);
            (qv.cancel_requests_with_tag)(e.queue, u64::MAX, 7);
            assert_eq!(*title_log.dropped.lock().unwrap(), [at]);
            assert_eq!(*refused.dropped.lock().unwrap(), [at + 64]);
            (qv.enqueue_request)(e.queue, &title_b);
            (qv.enqueue_request)(e.queue, &refused_b);
            (qv.close)(e.queue);
            assert_eq!(*title_log.dropped.lock().unwrap(), [at, at + 32]);
            assert_eq!(*refused.dropped.lock().unwrap(), [at + 64, at + 96]);
            (qv.enqueue_request)(e.queue, &title_a);
            assert_eq!(*title_log.dropped.lock().unwrap(), [at, at + 32, at]);
            assert_eq!(*refused.dropped.lock().unwrap(), [at + 64, at + 96]);
            assert!(title_log.ends().is_empty() && refused.ends().is_empty());
            assert_eq!(d, [0u8; 128], "nothing ran");
            assert_eq!((qv.unknown.release)(e.queue), 0);
            assert_eq!((vt::<StatusVtbl>(e.status as *mut c_void).unknown.release)(e.status), 0);
        }
    }

    /// A read into the renderer's memory that was submitted, or whose `ended` has begun,
    /// when the cancel and the close come: it ends once, as it ran; only the read still
    /// pending then ends failed, once.
    #[test]
    fn a_submitted_own_read_ends_once_whatever_cancel_and_close_do() {
        nativ64::kernel_write::set_hook(Some(kernel_write_hook));
        const SRC: &[u8; 32] = &[8; 32];
        for gate_ended in [false, true] {
            unsafe {
                let e = env();
                (*e.queue).data.asynchronous = true;
                let closing = observe_close(e.queue);
                // On timeout a worker may still be using these destinations.
                let title = Box::leak(Box::new([0u8; 32]));
                let d = Box::leak(Box::new([0u8; 64]));
                let watch = placed(title, Place::Title, None);
                let own = placed(d, Place::Own, None);
                let at = d.as_ptr() as usize;
                let read = |dst: &mut [u8]| request(dst, SRC.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32);
                let (entered, resume) = if gate_ended {
                    gate(e.queue, &own.end_gate) // the submitted Own read has already run
                } else {
                    q_enqueue_request(e.queue, &read(title)); // still ahead of the Own read
                    gate(e.queue, &watch.write_gate)
                };
                q_enqueue_request(e.queue, &read(&mut d[..32]));
                q_submit(e.queue);
                entered.recv_timeout(TIMEOUT).expect("worker did not reach the gate");
                q_enqueue_request(e.queue, &read(&mut d[32..]));
                q_cancel(e.queue, u64::MAX, 7);
                assert_eq!(own.ends(), [(at + 32, false)], "only the pending read");
                close_while_gated(e.queue, closing, resume);
                assert_eq!(own.ends(), [(at + 32, false), (at, true)]);
                assert_eq!(*own.dropped.lock().unwrap(), [at + 32, at]);
                assert_eq!(&d[..32], SRC);
                assert_eq!(&d[32..], &[0; 32]);
                assert_eq!(release(e.queue), 0);
                assert_eq!(release(e.status), 0);
                drop((watch, own));
                drop(Box::from_raw(title));
                drop(Box::from_raw(d));
            }
        }
    }

    /// larp's `cancelling_a_queue_leaves_an_overlapping_running_read_protected`: a range is in
    /// flight from its read's enqueue until the read has run, its queue was closed or the read
    /// cancelled; another queue's running read of the same range keeps it in flight.
    #[test]
    fn destination_in_flight_over_enqueue_run_cancel_and_close() {
        let _serial = serial();
        nativ64::kernel_write::set_hook(Some(kernel_write_hook));
        unsafe {
            let (a, b) = (env(), env());
            (*a.queue).data.asynchronous = true;
            let (qa, qb) = (vt::<QueueVtbl>(a.queue as *mut c_void), vt::<QueueVtbl>(b.queue as *mut c_void));
            let bytes = Box::leak(Box::new([0u8; 96]));
            let source = &[1u8; 32];
            let at = bytes.as_ptr() as usize;
            let r = request(&mut bytes[..32], source.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32);
            let r64 = request(&mut bytes[64..], source.as_ptr().cast(), OPT_MEMORY_SOURCE, 0, 32);
            assert!(!destination_in_flight(at, 96));
            (qa.enqueue_request)(a.queue, &r);
            (qb.enqueue_request)(b.queue, &r);
            (qb.enqueue_request)(b.queue, &r64);
            assert!(destination_in_flight(at + 64, 32));
            assert!(!destination_in_flight(at + 32, 32), "between the two");
            // a's read runs and waits in its write
            let watch = placed(bytes, Place::Title, None);
            let (entered, resume) = gate(a.queue, &watch.write_gate);
            (qa.submit)(a.queue);
            entered.recv_timeout(TIMEOUT).expect("worker did not enter the write hook");
            assert!(destination_in_flight(at, 32));
            (qb.close)(b.queue);
            assert!(!destination_in_flight(at + 64, 32));
            assert!(destination_in_flight(at + 31, 1), "a's running read");
            drop(resume);
            assert!(!destination_in_flight(at, 32));
            assert_eq!(&bytes[..32], source);
            // cancelled
            (qa.enqueue_request)(a.queue, &r);
            assert!(destination_in_flight(at, 1));
            (qa.cancel_requests_with_tag)(a.queue, u64::MAX, 7);
            assert!(!destination_in_flight(at, 96));
            // a page destination is not indexed
            let mut list = [0usize; 1];
            let p = page_request(&mut list);
            (qa.enqueue_request)(a.queue, &p);
            assert!(!destination_in_flight(list.as_ptr() as usize, 8));
            (qa.close)(a.queue);
            drop(watch);
            drop(Box::from_raw(bytes));
            for e in [a, b] {
                assert_eq!((vt::<QueueVtbl>(e.queue as *mut c_void).unknown.release)(e.queue), 0);
                assert_eq!((vt::<StatusVtbl>(e.status as *mut c_void).unknown.release)(e.status), 0);
            }
        }
    }

    /// Page destinations are served as without hooks (the hook is not asked) and counted at
    /// their enqueue.
    #[test]
    fn page_destinations_are_served_and_counted_at_the_enqueue() {
        let _serial = serial();
        unsafe {
            let (pages, base) = pages_shown(1);
            let mut list = [pages[0]];
            // were the hook asked, the read would be refused
            let record = placed(std::slice::from_raw_parts(list.as_ptr().cast::<u8>(), 8), Place::Refused, None);
            let r = page_request(&mut list);
            let before = page_list_counts();
            assert_eq!(run_one(&r), S_OK);
            assert_eq!(landed(base, 1), [true]);
            let after = page_list_counts();
            assert_eq!((after.enqueued - before.enqueued, after.requests - before.requests), (1, 1));
            assert!(record.dropped.lock().unwrap().is_empty());
            free_shown(&pages, base);
        }
    }

    /// The same contract as [`inflate`], decoded with miniz_oxide: an independent reference.
    fn reference_inflate(src: &[u8], dst: &mut [u8]) -> Result<usize, HRESULT> {
        use miniz_oxide::inflate::{decompress_slice_iter_to_slice, TINFLStatus};
        let zlib = has_zlib_header(src);
        let run = |dst: &mut [u8], wrapped: bool| {
            decompress_slice_iter_to_slice(dst, std::iter::once(src), wrapped, false)
        };
        let mut res = run(dst, zlib);
        if zlib && res.is_err() {
            if let Ok(n) = run(dst, false) {
                res = Ok(n);
            }
        }
        match res {
            Ok(n) => Ok(n),
            Err(TINFLStatus::HasMoreOutput) => Err(ERROR_INSUFFICIENT_BUFFER),
            Err(_) => Err(ERROR_INVALID_DATA),
        }
    }

    #[test]
    fn inflate_matches_the_reference_decoder() {
        use miniz_oxide::deflate::{compress_to_vec, compress_to_vec_zlib};
        const FILL: u8 = 0xA5;
        let sizes = [0usize, 1, 7, 300, 4096, 100_000, INFLATE_SCRATCH_KEEP + 12_345];
        for size in sizes {
            let data: Vec<u8> =
                (0..size as u32).map(|i| ((i * 7) % 251) as u8 ^ ((i >> 9) as u8)).collect();
            let zlib = compress_to_vec_zlib(&data, 6);
            let raw = compress_to_vec(&data, 6);
            let mut trailing = zlib.clone();
            trailing.extend_from_slice(&[1, 2, 3, 4]);
            let mut cases: Vec<(&str, Vec<u8>)> = vec![
                ("zlib", zlib.clone()),
                ("raw", raw.clone()),
                ("trailing", trailing),
                ("truncated zlib", zlib[..zlib.len() / 2].to_vec()),
                ("truncated raw", raw[..raw.len() / 2].to_vec()),
                ("empty", Vec::new()),
                ("one byte", vec![0x78]),
            ];
            let mut bad = zlib.clone();
            let last = bad.len() - 1;
            bad[last] ^= 0xFF;
            cases.push(("bad checksum", bad));
            for (name, src) in &cases {
                for room in [0usize, 1, size.saturating_sub(1), size, size + 64] {
                    let mut a = vec![FILL; room];
                    let mut b = vec![FILL; room];
                    let got = inflate(src, &mut a);
                    let want = reference_inflate(src, &mut b);
                    // A truncated stream with too little room fails for two reasons. The decoders
                    // report the one they meet first, so only the failure itself is compared.
                    if name.starts_with("truncated") && room < size {
                        assert!(got.is_err() && want.is_err(), "{name}, size {size}, room {room}");
                        continue;
                    }
                    assert_eq!(got, want, "{name}, size {size}, room {room}");
                    if let Ok(n) = got {
                        assert_eq!(a[..n], data[..n], "{name}, size {size}");
                        assert!(a[n..].iter().all(|&x| x == FILL), "{name}: write past the end");
                    }
                }
            }
        }
    }

    #[test]
    fn zlib_requests_inflate() {
        let _serial = serial(); // the inflate cache's counters are exact in its own tests
        use miniz_oxide::deflate::{compress_to_vec, compress_to_vec_zlib};
        unsafe {
            let data: Vec<u8> = (0..30000u32).map(|i| (i / 7 % 251) as u8).collect();
            let wrapped = compress_to_vec_zlib(&data, 6);
            let raw = compress_to_vec(&data, 6);
            assert!(has_zlib_header(&wrapped));
            assert!(!has_zlib_header(&raw));

            // Memory sources, wrapped and raw; a larger destination is fine.
            for packed in [&wrapped, &raw] {
                let mut out = vec![0u8; data.len() + 100];
                let r = request(
                    &mut out,
                    packed.as_ptr() as *const c_void,
                    OPT_MEMORY_SOURCE | OPT_ZLIB,
                    0,
                    packed.len() as u32,
                );
                assert_eq!(run_one(&r), S_OK);
                assert_eq!(&out[..data.len()], &data[..]);
            }

            // File source at an offset, wrapped and raw.
            let path =
                std::env::temp_dir().join(format!("nativ64-ds-z-{}.bin", std::process::id()));
            let mut blob = vec![0xAAu8; 64];
            blob.extend_from_slice(&wrapped);
            let raw_at = blob.len() as u64;
            blob.extend_from_slice(&raw);
            std::fs::write(&path, &blob).unwrap();
            let e = env();
            let fv = vt::<FactoryVtbl>(e.factory as *mut c_void);
            let mut file = std::ptr::null_mut();
            let w = wide(path.to_str().unwrap());
            assert_eq!(
                (fv.open_file)(e.factory, w.as_ptr(), std::ptr::null(), &mut file),
                S_OK
            );
            for (off, len) in [(64u64, wrapped.len()), (raw_at, raw.len())] {
                let mut out = vec![0u8; data.len()];
                let r = request(&mut out, file as *const c_void, OPT_ZLIB, off, len as u32);
                assert_eq!(run_one(&r), S_OK);
                assert_eq!(out, data);
            }
            std::fs::remove_file(path).unwrap();

            // Destination too small, in both forms.
            for packed in [&wrapped, &raw] {
                let mut out = vec![0u8; data.len() - 1];
                let r = request(
                    &mut out,
                    packed.as_ptr() as *const c_void,
                    OPT_MEMORY_SOURCE | OPT_ZLIB,
                    0,
                    packed.len() as u32,
                );
                assert_eq!(run_one(&r), ERROR_INSUFFICIENT_BUFFER);
            }

            // Corrupt and truncated input.
            let mut bad = wrapped.clone();
            let mid = bad.len() / 2;
            bad[mid..mid + 8].fill(0xFF);
            let cut = &wrapped[..wrapped.len() / 2];
            let junk = [0xFFu8; 32];
            for packed in [&bad[..], cut, &junk[..]] {
                let mut out = vec![0u8; data.len()];
                let r = request(
                    &mut out,
                    packed.as_ptr() as *const c_void,
                    OPT_MEMORY_SOURCE | OPT_ZLIB,
                    0,
                    packed.len() as u32,
                );
                assert_eq!(run_one(&r), ERROR_INVALID_DATA);
            }
        }
    }

    #[test]
    fn registered() {
        assert!(nativ64_lookup().is_some());
    }

    fn nativ64_lookup() -> Option<&'static nativ64::Export> {
        crate::lookup("XCRDAPI.dll", "DStorageGetFactory")
    }
}
