//! The storage bridge (`vkx.h` 0.5): with vkx selected, nativ64-gpu's DirectStorage
//! (`xcrdapi`) writes page-destination reads into vkx's memory manager instead of its own page
//! pool (which never starts), carries each read's streamed-texture tag from its EnqueueRequest
//! to vkx, and brackets every host write into title memory by address (DirectStorage address
//! destinations, ReadFile, fread: nativ64's `kernel_write`) with vkx's GPU memory side.
//! [`install`] sets all of it, and DirectStorage's BCPack decoder ([`unpack_bc`]); without it
//! nothing of nativ64 changes.

use std::cell::RefCell;
use std::ffi::{CString, c_char, c_void};

use nativ64_gpu::xcrdapi::{Completed, Enqueued, PageHooks, RequestTag};

/// `VkxStreamTag` of `vkx.h`: 72 bytes, carried in nativ64-gpu's 96-byte [`RequestTag`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamTag {
    pub texture_ptr: u64,
    pub handle_ptr: u64,
    pub backing_gpu_va: u64,
    pub backing_raw_va: u64,
    pub first_dest_page_array: u64,
    pub dest_offset: u32,
    pub read_bytes: u32,
    pub chunk_offset: u32,
    pub texture_generation: u32,
    pub layout_index: u16,
    pub slot_index: u16,
    pub slice_index: u16,
    pub group_first: u8,
    pub group_last: u8,
    pub target_rank: u8,
    pub is_block_path: u8,
    pub is_catalog_read: u8,
    pub reserved: [u8; 3],
}
const _: () =
    assert!(size_of::<StreamTag>() == 72 && size_of::<StreamTag>() <= size_of::<RequestTag>());

#[repr(C)]
struct Completion {
    struct_size: u32,
    tag: *const StreamTag,
    file_path: *const c_char,
    file_offset: u64,
    dest_size: u32,
    dest_va: u64,
    frames: *const u64,
    frame_count: u64,
    page_offset: u32,
    hresult: i32,
}

/// `VkxStorageStats` of `vkx.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    struct_size: u32,
    pub page_writes: u64,
    pub pages_written: u64,
    pub bytes_written: u64,
    pub tagged_writes: u64,
    pub lease_failures: u64,
    pub generation_failures: u64,
    pub host_writes: u64,
    pub completions: u64,
    pub tagged_completions: u64,
    pub via_gpu_memory: u64,
    /// `vkx.h` 0.14: tagged texel reads that went to the texture manager's staging (detiled into
    /// the texture's image, not written to pages), those already resident, and the flushes of
    /// their detiles before a completion.
    pub staged_writes: u64,
    pub staged_skips: u64,
    pub staged_flushes: u64,
    /// `vkx.h` 0.20: tagged texel page writes the staging declined (they went to pages, where
    /// no mip of the texture completes), and the address-destination texel reads offered to the
    /// staging: staged, already resident, declined.
    pub staged_declined: u64,
    pub address_staged: u64,
    pub address_skips: u64,
    pub address_declined: u64,
}

/// `VkxTextureStats` of `vkx.h` (0.20): the streamed texture manager's counters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureStats {
    struct_size: u32,
    pub live_textures: u64,
    pub populated_textures: u64,
    pub staging_chunks: u64,
    pub staging_bytes: u64,
    pub staging_waits: u64,
    pub skipped_resident: u64,
    pub skipped_dead: u64,
    pub upload_batches: u64,
    pub detiled_subresources: u64,
    pub detiled_bytes: u64,
    pub multi_chunk_mips: u64,
    pub rank_up_swaps: u64,
    pub rank_down_swaps: u64,
    pub publish_calls: u64,
    pub publish_null: u64,
    pub deferred_upgrades: u64,
    pub copies_into_streamed: u64,
    /// `vkx.h` 0.22: `skipped_dead` split.
    pub skipped_dead_detached: u64,
    pub skipped_dead_replaced: u64,
}

unsafe extern "C" {
    fn vkx_storage_set_thread_tag(tag: *const StreamTag);
    fn vkx_storage_thread_tag(out: *mut StreamTag) -> i32;
    fn vkx_storage_write_pages(
        frames: *const u64,
        count: u64,
        offset: u32,
        data: *const c_void,
        bytes: u64,
        tag: *const StreamTag,
    ) -> i32;
    fn vkx_storage_host_write_begin(va: u64, bytes: u64) -> u64;
    fn vkx_storage_host_write_end(token: u64, written: i32);
    fn vkx_storage_completed(c: *const Completion);
    fn vkx_storage_stats(out: *mut Stats) -> i32;
    fn vkx_storage_stage_texels(data: *const c_void, bytes: u64, tag: *const StreamTag) -> i32;
    fn vkx_texture_stats(out: *mut TextureStats) -> i32;
    fn vkx_hud_storage(input: *const HudStorage) -> i32;
}

/// `VkxHudStorage` (`vkx.h` 0.50): the file reads for the HUD's STORAGE rows, running counts.
/// The inflate store's hits count as cache hits and file bytes (`xcrdapi::ReadCounts`); fields of
/// its own would need a new vkx ABI minor.
#[repr(C)]
#[derive(Default)]
struct HudStorage {
    struct_size: u32,
    file_bytes: u64,
    cache_limit: u64,
    cache_used: u64,
    cache_hits: u64,
    cache_misses: u64,
    cache_hit_bytes: u64,
}

const _: () = assert!(size_of::<HudStorage>() == 56, "VkxHudStorage is 56 bytes");

/// The vkx ABI minor that has `vkx_hud_storage`.
const HUD_STORAGE_ABI: u32 = 50;

/// Pushes the storage's read counts to the HUD at most every 250 ms, from a completing read: an
/// idle storage pushes nothing, and the HUD's rate falls to zero by itself.
fn push_hud_storage() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    static NEXT_MS: AtomicU64 = AtomicU64::new(0);
    static ABI: OnceLock<bool> = OnceLock::new();
    if !*ABI.get_or_init(|| crate::abi_version().1 >= HUD_STORAGE_ABI) {
        return;
    }
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let next = NEXT_MS.load(Ordering::Relaxed);
    if now < next || NEXT_MS.compare_exchange(next, now + 250, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let c = nativ64_gpu::xcrdapi::read_counts();
    let s = HudStorage {
        struct_size: size_of::<HudStorage>() as u32,
        file_bytes: c.file_bytes,
        cache_limit: c.cache_limit,
        cache_used: c.cache_used,
        cache_hits: c.cache_hits,
        cache_misses: c.cache_misses,
        cache_hit_bytes: c.cache_hit_bytes,
    };
    // SAFETY: `s` is a `VkxHudStorage` with its size set; vkx copies it.
    unsafe { vkx_hud_storage(&s) };
}

const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const ERROR_GEN_FAILURE: i32 = 0x8007_001Fu32 as i32;

fn to_request_tag(t: &StreamTag) -> RequestTag {
    let mut out = [0u64; 12];
    // SAFETY: a 72-byte plain struct copied into 96 bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (t as *const StreamTag).cast::<u8>(),
            out.as_mut_ptr().cast(),
            72,
        )
    };
    out
}

fn from_request_tag(t: &RequestTag) -> StreamTag {
    let mut out = StreamTag::default();
    // SAFETY: the first 72 bytes of a tag made by `to_request_tag`.
    unsafe {
        std::ptr::copy_nonoverlapping(
            t.as_ptr().cast::<u8>(),
            (&mut out as *mut StreamTag).cast(),
            72,
        )
    };
    out
}

/// The calling thread's current tag (the stream observation hooks set it around the title's
/// EnqueueRequest); `None` clears it.
pub fn set_thread_tag(tag: Option<&StreamTag>) {
    // SAFETY: a valid tag or null.
    unsafe { vkx_storage_set_thread_tag(tag.map_or(std::ptr::null(), |t| t as *const StreamTag)) }
}

/// nativ64-gpu's [`PageHooks::tag`]: the calling thread's tag, placed in its read. The title's
/// ReadInto of a texture splits into several EnqueueRequests under one tag; each carries where
/// it lies in the read (`chunk_offset`) and the thread's tag moves on to the next, as their
/// DirectStorage does (host/platform/storage/dstorage.cpp, EnqueueRequest). Without it every
/// chunk is placed at the read's first byte: the wrong texels in the coarse mips, and the
/// finest mip, which several chunks carry, never complete.
fn thread_tag(e: &Enqueued) -> Option<RequestTag> {
    let mut t = StreamTag::default();
    // SAFETY: `t` is a `VkxStreamTag`.
    if unsafe { vkx_storage_thread_tag(&mut t) } != 1 {
        return None;
    }
    if t.texture_ptr == 0 || t.is_catalog_read != 0 || e.destination_size == 0 {
        return Some(to_request_tag(&t));
    }
    let (this, next, placed) = place_chunk(&t, e);
    if !placed {
        note_misplaced(&t, e);
    }
    // SAFETY: `next` is a `VkxStreamTag`.
    unsafe { vkx_storage_set_thread_tag(&next) };
    Some(to_request_tag(&this))
}

/// Chunks placed by their destination, and those whose place did not match the running sum of
/// the sizes before them (placed by the destination all the same; their DirectStorage stops).
static CHUNKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`CHUNKS`]' counts.
fn chunk_counts() -> [u64; 2] {
    std::array::from_fn(|i| CHUNKS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The first misplaced chunk, said once.
fn note_misplaced(t: &StreamTag, e: &Enqueued) {
    if CHUNKS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        eprintln!(
            "nativ64-vkx: a texture read's chunk is not where the sizes before it end (texture {:#x}, \
             destination {:#x}, page offset {:#x}, running {}, read base {:#x}); placed by its destination",
            t.texture_ptr,
            e.destination,
            e.page_offset,
            t.chunk_offset,
            t.backing_raw_va + u64::from(t.dest_offset)
        );
    }
}

/// One request of a texture read: its tag (with `chunk_offset`), the thread's tag for the next
/// request, and whether its place matched the running sum. A page destination's place: page
/// lists step 8 bytes a 64 KiB page from the first request's, plus the page offset less the
/// read's offset in its first page; an address: its distance from the read's base.
fn place_chunk(t: &StreamTag, e: &Enqueued) -> (StreamTag, StreamTag, bool) {
    const PAGE: u64 = 0x10000;
    let mut this = *t;
    let mut next = *t;
    let mut placed = true;
    CHUNKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if t.backing_raw_va != 0 {
        let read_base = t.backing_raw_va + u64::from(t.dest_offset);
        let running = u64::from(t.chunk_offset);
        let at = if !e.page_destination {
            let d = e.destination as u64;
            d.checked_sub(read_base)
        } else if t.first_dest_page_array == 0 {
            next.first_dest_page_array = e.destination as u64;
            placed = e.page_offset & (PAGE - 1) == read_base & (PAGE - 1);
            Some(0)
        } else {
            let first = t.first_dest_page_array;
            let cur = e.destination as u64;
            cur.checked_sub(first)
                .filter(|d| d % 8 == 0)
                .and_then(|d| (d / 8 * PAGE + (e.page_offset & (PAGE - 1))).checked_sub(read_base & (PAGE - 1)))
        };
        match at.filter(|&a| a <= u64::from(u32::MAX)) {
            Some(a) => {
                placed &= a == running;
                this.chunk_offset = a as u32;
            }
            None => placed = false,
        }
    }
    next.chunk_offset = this.chunk_offset.wrapping_add(e.destination_size);
    (this, next, placed)
}

pub(crate) fn write(
    pages: &[usize],
    offset: usize,
    data: &[u8],
    tag: Option<&RequestTag>,
) -> Result<(), i32> {
    let frames: Vec<u64> = pages.iter().map(|&p| p as u64).collect();
    let tag = tag.map(from_request_tag);
    // SAFETY: the slices live across the call; the tag is null or a `VkxStreamTag`.
    let r = unsafe {
        vkx_storage_write_pages(
            frames.as_ptr(),
            frames.len() as u64,
            offset as u32,
            data.as_ptr().cast(),
            data.len() as u64,
            tag.as_ref()
                .map_or(std::ptr::null(), |t| t as *const StreamTag),
        )
    };
    match r {
        0 => Ok(()),
        -2 => Err(ERROR_GEN_FAILURE),
        _ => Err(E_INVALIDARG),
    }
}

/// nativ64-gpu's [`PageHooks::stage`]: a tagged address read's bytes, already in title memory,
/// to vkx's texture staging, as a page read's go (their DirectStorage stages every tagged texel
/// read; a mip whose bytes only reach title memory never completes in vkx's image).
fn stage(data: &[u8], tag: &RequestTag) {
    let tag = from_request_tag(tag);
    // SAFETY: the slice lives across the call; `tag` is a `VkxStreamTag`.
    unsafe { vkx_storage_stage_texels(data.as_ptr().cast(), data.len() as u64, &tag) };
}

/// The path of an open descriptor, through `/proc/self/fd`.
fn path_of(fd: i32) -> Option<CString> {
    let p = std::fs::read_link(format!("/proc/self/fd/{fd}")).ok()?;
    CString::new(p.into_os_string().into_encoded_bytes()).ok()
}

fn completed(c: &Completed) {
    let tag = c.tag.map(from_request_tag);
    let path = (c.file_fd >= 0).then(|| path_of(c.file_fd)).flatten();
    let frames: Vec<u64> = c.pages.iter().map(|&p| p as u64).collect();
    let info = Completion {
        struct_size: size_of::<Completion>() as u32,
        tag: tag
            .as_ref()
            .map_or(std::ptr::null(), |t| t as *const StreamTag),
        file_path: path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
        file_offset: c.file_offset,
        dest_size: c.destination_size,
        dest_va: c.destination as u64,
        frames: if frames.is_empty() {
            std::ptr::null()
        } else {
            frames.as_ptr()
        },
        frame_count: frames.len() as u64,
        page_offset: c.page_offset,
        hresult: c.hresult,
    };
    // SAFETY: `info` and what it points at live across the call.
    unsafe { vkx_storage_completed(&info) }
    if tag.is_some() {
        note_first_staged();
    }
    note_every_ten_seconds();
    push_hud_storage();
}

/// The streamed texture reads' line every 10 s while reads complete: how the tagged reads went
/// (by destination and packing), what the staging did with them, and the texture manager's
/// counters. A mip only completes in vkx's image from a staged read (or a GPU copy).
fn note_every_ten_seconds() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let next = NEXT.load(Ordering::Relaxed);
    if now < next || NEXT.compare_exchange(next, now + 10, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    if next == 0 {
        return; // the first completion starts the clock
    }
    eprintln!("{}", summary(&stats(), texture_stats().as_ref(), nativ64_gpu::xcrdapi::tagged_reads()));
    if let Some(line) = nativ64_gpu::xcrdapi::inflate_cache_summary() {
        eprintln!("nativ64-vkx: {line}");
    }
    if let Some(line) = nativ64_gpu::xcrdapi::inflate_store_summary() {
        eprintln!("nativ64-vkx: {line}");
    }
}

/// [`note_every_ten_seconds`]'s line.
fn summary(s: &Stats, t: Option<&TextureStats>, tagged: [u64; 4]) -> String {
    let mut line = format!(
        "nativ64-vkx: texture reads: tagged page {} ({} packed), address {} ({} packed); pages: staged {}, \
         resident {}, declined {}; addresses: staged {}, resident {}, declined {}",
        tagged[0] + tagged[1],
        tagged[1],
        tagged[2] + tagged[3],
        tagged[3],
        s.staged_writes,
        s.staged_skips,
        s.staged_declined,
        s.address_staged,
        s.address_skips,
        s.address_declined
    );
    let chunks = chunk_counts();
    line += &format!(", chunks: {} placed ({} off the running sum)", chunks[0], chunks[1]);
    if let Some(t) = t {
        line += &format!(
            "; manager: {} live ({} with an image), {} chunks ({} MiB, {} waits), skipped {} resident, {} \
             detached, {} replaced, {} uploads, {} mips detiled ({} MiB, {} from several chunks), rank {} up \
             {} down, publishes {} ({} null, {} upgraded later), {} copies in",
            t.live_textures,
            t.populated_textures,
            t.staging_chunks,
            t.staging_bytes >> 20,
            t.staging_waits,
            t.skipped_resident,
            t.skipped_dead_detached,
            t.skipped_dead_replaced,
            t.upload_batches,
            t.detiled_subresources,
            t.detiled_bytes >> 20,
            t.multi_chunk_mips,
            t.rank_up_swaps,
            t.rank_down_swaps,
            t.publish_calls,
            t.publish_null,
            t.deferred_upgrades,
            t.copies_into_streamed
        );
    }
    line
}

/// The streamed texture manager's counters, once vkx has started.
pub fn texture_stats() -> Option<TextureStats> {
    let mut t = TextureStats {
        struct_size: size_of::<TextureStats>() as u32,
        ..TextureStats::default()
    };
    // SAFETY: `t` is a `VkxTextureStats` with its size set.
    (unsafe { vkx_texture_stats(&mut t) } == 0).then_some(t)
}

/// Says once in the log that texel reads reach vkx's texture staging.
fn note_first_staged() {
    static NOTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if NOTED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let s = stats();
    if s.staged_writes + s.staged_skips > 0 && !NOTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "nativ64-vkx: DirectStorage texel reads go to vkx's texture staging ({} staged, {} already \
             resident, {} detile flushes, {} tagged completions so far)",
            s.staged_writes, s.staged_skips, s.staged_flushes, s.tagged_completions
        );
    }
}

thread_local! {
    /// Open host writes of this thread: (at, len, token), innermost last.
    static OPEN: RefCell<Vec<(usize, usize, u64)>> = const { RefCell::new(Vec::new()) };
}

/// nativ64's `kernel_write` hook: `(at, len, false)` before a host write into title memory,
/// `(at, len, true)` after it, on the same thread.
pub(crate) fn kernel_write(at: usize, len: usize, done: bool) {
    if !done {
        // SAFETY: plain values.
        let token = unsafe { vkx_storage_host_write_begin(at as u64, len as u64) };
        OPEN.with_borrow_mut(|o| o.push((at, len, token)));
        return;
    }
    let token = OPEN.with_borrow_mut(|o| {
        let i = o.iter().rposition(|&(a, l, _)| (a, l) == (at, len))?;
        Some(o.remove(i).2)
    });
    if let Some(token) = token {
        // The hook does not say whether bytes landed: count them written (the GPU copy is safe).
        // SAFETY: a token from begin on this thread.
        unsafe { vkx_storage_host_write_end(token, 1) }
    }
}

/// DirectStorage's BCPack decoder: [`crate::bcpack`] (from larp) with its built-in tables, as larp
/// registers it. A vkx run does not start larp, so without this every BCPack read was refused
/// ("no decoder") and the title's packed textures stayed empty.
fn unpack_bc(bc: u8, source: &[u8], out: &mut [u8]) -> bool {
    use crate::bcpack::{Tables, decode};
    static TABLES: std::sync::OnceLock<Option<Tables>> = std::sync::OnceLock::new();
    let tables = TABLES.get_or_init(|| match Tables::builtin() {
        Ok(t) => Some(t),
        Err(e) => {
            eprintln!("nativ64-vkx: no BCPack tables, packed textures are not loaded: {}", e.0);
            None
        }
    });
    tables.as_ref().is_some_and(|t| decode(bc, source, out, t).is_ok())
}

/// Gives nativ64-gpu's DirectStorage vkx's page writer, tags and completions and the BCPack
/// decoder, and nativ64's host writes into title memory vkx's brackets. Once for the process;
/// false if page hooks were already set.
pub fn install() -> bool {
    nativ64_gpu::xcrdapi::set_bc_decoder(unpack_bc);
    let set = nativ64_gpu::xcrdapi::set_page_hooks(PageHooks {
        tag: thread_tag,
        write,
        completed,
        stage,
    });
    nativ64::kernel_write::set_hook(Some(kernel_write));
    set
}

/// The bridge's counters.
pub fn stats() -> Stats {
    let mut s = Stats {
        struct_size: size_of::<Stats>() as u32,
        ..Stats::default()
    };
    // SAFETY: `s` is a `VkxStorageStats` with its size set.
    unsafe { vkx_storage_stats(&mut s) };
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use nativ64_gpu::xcrdapi::{QueueDesc, Request};

    const CHILD: &str = "storage::tests::child_reads_land_in_vkx_frames";

    fn read_tag(raw: u64, dest_offset: u32) -> StreamTag {
        StreamTag { texture_ptr: 0x1000, backing_raw_va: raw, dest_offset, ..StreamTag::default() }
    }

    /// A ReadInto split into page requests (the title's page list advanced 8 bytes a page): each
    /// chunk is placed where it lies in the read, and the next tag carries the running sum.
    #[test]
    fn page_chunks_of_one_read_are_placed_by_their_page_list() {
        // The read starts 0x3000 into a 64 KiB page: its base is 0x...3000.
        let t0 = read_tag(0x1_0000_0000, 0x3000);
        let e0 = Enqueued { page_destination: true, destination: 0x5000, page_offset: 0x3000, destination_size: 0x10000 };
        let (this, next, ok) = place_chunk(&t0, &e0);
        assert!(ok);
        assert_eq!((this.chunk_offset, next.chunk_offset, next.first_dest_page_array), (0, 0x10000, 0x5000));
        // The second chunk: its page list one entry on, at offset 0x3000 of that page.
        let e1 = Enqueued { page_destination: true, destination: 0x5008, page_offset: 0x3000, destination_size: 0x8000 };
        let (this, next, ok) = place_chunk(&next, &e1);
        assert!(ok);
        assert_eq!((this.chunk_offset, next.chunk_offset), (0x10000, 0x18000));
        // The third at 0xb000 of the same page (0x18000 into the read).
        let e2 = Enqueued { page_destination: true, destination: 0x5008, page_offset: 0xb000, destination_size: 0x100 };
        let (this, _, ok) = place_chunk(&next, &e2);
        assert!(ok);
        assert_eq!(this.chunk_offset, 0x18000);
        // Every chunk's layout offset differs: the bytes no longer all land on the first.
        assert_eq!(this.dest_offset + this.chunk_offset, 0x1b000);
    }

    /// Address chunks are placed by their distance from the read's base; a chunk off the running
    /// sum is still placed by its destination, and said.
    #[test]
    fn address_chunks_are_placed_by_their_address_and_a_gap_is_said() {
        let t0 = read_tag(0x2000_0000, 0x100);
        let e0 = Enqueued { page_destination: false, destination: 0x2000_0100, page_offset: 0, destination_size: 0x400 };
        let (this, next, ok) = place_chunk(&t0, &e0);
        assert!(ok && this.chunk_offset == 0 && next.chunk_offset == 0x400);
        let e1 = Enqueued { page_destination: false, destination: 0x2000_0900, page_offset: 0, destination_size: 0x400 };
        let (this, next, ok) = place_chunk(&next, &e1);
        assert!(!ok, "0x800 into the read, not 0x400");
        assert_eq!((this.chunk_offset, next.chunk_offset), (0x800, 0xc00));
        // No raw base: the running sum, as their DirectStorage does.
        let t = read_tag(0, 0);
        let (this, next, ok) = place_chunk(&StreamTag { chunk_offset: 0x40, ..t }, &e1);
        assert!(ok && this.chunk_offset == 0x40 && next.chunk_offset == 0x440);
    }

    #[test]
    fn the_ten_second_line_says_where_texel_reads_went() {
        let s = Stats {
            staged_writes: 7,
            staged_skips: 2,
            staged_declined: 1,
            address_staged: 4,
            address_skips: 0,
            address_declined: 3,
            ..Stats::default()
        };
        let line = summary(&s, None, [5, 4, 6, 1]);
        assert!(
            line.starts_with(
                "nativ64-vkx: texture reads: tagged page 9 (4 packed), address 7 (1 packed); pages: staged 7, \
                 resident 2, declined 1; addresses: staged 4, resident 0, declined 3, chunks: "
            ),
            "{line}"
        );
        let t = TextureStats { live_textures: 10, upload_batches: 3, detiled_bytes: 5 << 20, ..TextureStats::default() };
        let line = summary(&s, Some(&t), [0; 4]);
        assert!(line.contains("; manager: 10 live (0 with an image), 0 chunks (0 MiB, 0 waits), skipped 0 resident, 0 detached, 0 replaced, 3 uploads, 0 mips detiled (5 MiB"), "{line}");
    }

    #[test]
    fn the_bcpack_decoder_has_its_tables_and_refuses_junk() {
        let mut out = [0u8; 64];
        assert!(!unpack_bc(1, &[0xff; 7], &mut out));
        assert!(!unpack_bc(99, &[0; 64], &mut out));
    }
    const PAGE: usize = 0x10000;

    /// In a child process (selection is for the process): a DirectStorage page read, tagged at its
    /// enqueue, lands in the frames of vkx's memory manager and is seen through the title's view of
    /// them; nativ64-gpu's own XMem never starts; the completion carries the tag; a read to a
    /// frame vkx never handed out fails its request.
    #[test]
    fn directstorage_page_reads_land_in_vkx_frames_with_their_tag() {
        let (status, text) = crate::run_child(CHILD);
        assert!(status.success() && text.contains("child ran"), "{text}");
    }

    type VirtualAlloc = unsafe extern "win64" fn(usize, u64, u32, u64, u32) -> *mut u8;
    type AllocPhys = unsafe extern "win64" fn(u64, *mut u64, *mut u64) -> i32;
    type MapPhys = unsafe extern "win64" fn(*mut u8, u64, *const u64) -> *mut u8;
    type GetFactory = unsafe extern "win64" fn(*const nativ64::com::Guid, *mut *mut c_void) -> i32;

    /// Slot `i` of a COM object's vtable.
    unsafe fn slot<T: Copy>(obj: *mut c_void, i: usize) -> T {
        // SAFETY: the caller passes a live COM object whose vtable has slot `i` of type `T`.
        unsafe {
            let vt = *(obj as *const *const usize);
            std::mem::transmute_copy(&*vt.add(i))
        }
    }

    #[test]
    #[ignore = "runs in a child process"]
    fn child_reads_land_in_vkx_frames() {
        if !crate::is_child(CHILD) {
            return;
        }
        // SAFETY: single-threaded child; Submit runs inline.
        unsafe { std::env::set_var("NATIV64_STORAGE_ASYNC", "0") };
        crate::memory::start(&crate::memory::Config {
            title_budget: "stock".into(),
            trace_vm: false,
        })
        .unwrap();
        assert!(install());
        // A vkx run has larp's BCPack decoder without starting larp.
        assert!(nativ64_gpu::xcrdapi::has_bc_decoder());
        let imp = |m: &str, n: &str| crate::lookup(m, n).unwrap().addr as usize;
        unsafe {
            let valloc: VirtualAlloc = std::mem::transmute(imp("xmem.dll", "XMemVirtualAlloc"));
            let aphys: AllocPhys =
                std::mem::transmute(imp("xmem.dll", "XMemAllocatePhysicalPages"));
            let mphys: MapPhys = std::mem::transmute(imp("xmem.dll", "XMemMapPhysicalPages"));
            let view = valloc(0, 2 * PAGE as u64, 0x2040_2000, 0x21, 0x4);
            let mut frames = [0u64; 2];
            let mut n = 2u64;
            assert_ne!(aphys(0x180, &mut n, frames.as_mut_ptr()), 0);
            assert_eq!(mphys(view, 2, frames.as_ptr()), view);

            let get: GetFactory = std::mem::transmute(
                nativ64_gpu::lookup("xcrdapi.dll", "DStorageGetFactory")
                    .unwrap()
                    .addr,
            );
            let mut f = std::ptr::null_mut();
            assert_eq!(get(&nativ64_gpu::xcrdapi::IID_FACTORY_X, &mut f), 0);
            let desc = QueueDesc {
                source_type: 0,
                capacity: 16,
                priority: 0,
                name: std::ptr::null(),
                unknown: 1,
            };
            let mut q = std::ptr::null_mut();
            let create_queue: unsafe extern "win64" fn(
                *mut c_void,
                *const QueueDesc,
                *const u8,
                *mut *mut c_void,
            ) -> i32 = slot(f, 10);
            assert_eq!(create_queue(f, &desc, std::ptr::null(), &mut q), 0);
            let mut st = std::ptr::null_mut();
            let create_status: unsafe extern "win64" fn(
                *mut c_void,
                u32,
                *const c_char,
                *const u8,
                *mut *mut c_void,
            ) -> i32 = slot(f, 5);
            assert_eq!(
                create_status(f, 4, std::ptr::null(), std::ptr::null(), &mut st),
                0
            );
            let enqueue: unsafe extern "win64" fn(*mut c_void, *const Request) = slot(q, 3);
            let enqueue_status: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32) =
                slot(q, 4);
            let submit: unsafe extern "win64" fn(*mut c_void) = slot(q, 6);
            let hresult: unsafe extern "win64" fn(*mut c_void, u32) -> i32 = slot(st, 4);

            // 70,000 bytes from offset 0x9000 of frame 0: both frames.
            let src: Vec<u8> = (0..70_000u32).map(|i| (i * 13 + 5) as u8).collect();
            let mut list = [frames[0] as usize, frames[1] as usize];
            let read = |list: &mut [usize]| Request {
                options: (1 << 21) | (1 << 22), // page destination, memory source
                destination: list.as_mut_ptr().cast(),
                page_offset: 0x9000,
                destination_size: (2 * PAGE) as u32,
                source: src.as_ptr().cast(),
                offset: 0,
                source_size: src.len() as u32,
                intermediate_size: 0,
                tag: 0,
                name: std::ptr::null(),
            };
            let tag = StreamTag {
                texture_ptr: 0x5000,
                layout_index: 3,
                slot_index: 9,
                ..Default::default()
            };
            set_thread_tag(Some(&tag));
            enqueue(q, &read(&mut list));
            set_thread_tag(None);
            enqueue_status(q, st, 0);
            submit(q);
            assert_eq!(hresult(st, 0), 0, "the read failed");
            let seen = std::slice::from_raw_parts(view.add(0x9000), src.len());
            assert!(
                seen == src.as_slice(),
                "the bytes are not in the title's view of the frames"
            );
            assert_eq!(*view.add(0x8fff), 0);
            let s = stats();
            assert_eq!(
                (
                    s.page_writes,
                    s.pages_written,
                    s.bytes_written,
                    s.tagged_writes
                ),
                (1, 2, 70_000, 1)
            );
            assert_eq!(
                (s.completions, s.tagged_completions, s.via_gpu_memory),
                (1, 1, 0)
            );

            // A frame vkx never handed out: the request fails, nothing written.
            let mut bad = [0x7ff_ff0usize, frames[1] as usize];
            enqueue(q, &read(&mut bad));
            enqueue_status(q, st, 1);
            submit(q);
            assert_eq!(hresult(st, 1), E_INVALIDARG);
            assert_eq!(stats().lease_failures, 1);
            assert!(
                !nativ64_gpu::xmem::started(),
                "nativ64-gpu's XMem must not start under vkx"
            );
        }
        eprintln!("child ran");
    }
}
