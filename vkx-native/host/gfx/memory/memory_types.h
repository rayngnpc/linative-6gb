// Internal POD, queue, and bookkeeping record types for GpuMemory.

#pragma once

#include "diag/diag.h"
#include "gfx/memory/alias_page_history.h"
#include "gfx/memory/host_staging_pool.h"
#include "gfx/memory/memory_sync.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace host::gfx::memory {

using host::mem::Region;

inline constexpr uint8_t kPoolFreed = 1, kPoolFreedQueued = 2, kPoolPunching = 4;

// Single-word packed exact-byte filled coverage for FrameInfo::fill_cov_packed:
//   bit  63     : kFillCovOverflowBit (1 = disjoint intervals live in Impl::fill_cov_overflow[f]; take state_mu)
//   bits 34..62 : gen & 0x1fffffffu (29-bit generation tag)
//   bits 17..33 : hi in [0, 65536]
//   bits  0..16 : lo in [0, 65536]
// 0ull represents empty (lo=0, hi=0, overflow=0), valid even when gen == 0.
inline constexpr uint64_t kFillCovOverflowBit = 1ull << 63;
inline constexpr uint32_t kFillCovGenMask = 0x1fffffffu;
inline constexpr uint32_t kFillCovCoordMask = 0x1ffffu;

inline constexpr uint64_t pack_fill_cov(uint32_t gen, uint32_t lo, uint32_t hi, bool overflow = false) noexcept {
    return (overflow ? kFillCovOverflowBit : 0ull) | (static_cast<uint64_t>(gen & kFillCovGenMask) << 34) |
           (static_cast<uint64_t>(hi & kFillCovCoordMask) << 17) | static_cast<uint64_t>(lo & kFillCovCoordMask);
}
inline constexpr uint32_t fill_cov_lo(uint64_t packed) noexcept {
    return static_cast<uint32_t>(packed & kFillCovCoordMask);
}
inline constexpr uint32_t fill_cov_hi(uint64_t packed) noexcept {
    return static_cast<uint32_t>((packed >> 17) & kFillCovCoordMask);
}
inline constexpr uint32_t fill_cov_gen29(uint64_t packed) noexcept {
    return static_cast<uint32_t>((packed >> 34) & kFillCovGenMask);
}
inline constexpr bool fill_cov_is_overflow(uint64_t packed) noexcept {
    return (packed & kFillCovOverflowBit) != 0;
}

struct FrameInfo {
    uint32_t vram = 0;      // video-memory page + 1, 0: none
    AtomicMask16 valid;     // 4 KiB pages whose video-memory copy equals the frame file
    uint16_t map_count = 0; // CPU-side mappings of the frame (any region)
    uint32_t video = 0;     // mirror pages this frame is bound to (applied or pending)
    uint16_t gpu_auth_subpages = 0;
    uint16_t host_write_depth[16] = {};
    uint16_t host_write_exposed = 0;
    uint16_t gpu_writers = 0;   // reasons the GPU may write it: video-only binds, copy-tier slot 2 GPU-writable
                                // resources, and card_writes claims
    uint16_t grant = 0;         // 4 KiB pages the CPU was granted read access to by a served fault
    uint16_t grant_rw = 0;      // ... and write access
    uint16_t host_writers = 0;  // storage writes by address in flight (host_write_begin)
    uint16_t cpu_view_maps = 0; // mappings in an arena CPU view: 0 while bound in the alias = an op-2 payload
    uint32_t other_writable_cpu_maps = 0, pending_writable_maps = 0, pending_ro_maps = 0;
    uint32_t detile_prepared = 0;
    uint64_t pool_va = 0, pool_lease_gen = 0;
    uint16_t pool_maps = 0;        // mappings in the page pool
    uint16_t pins = 0;             // storage writes through the resolver in flight
    uint16_t snapshot_readers = 0; // off-lock snapshot readers currently reading this frame's view bytes
    uint16_t copy_back_leases = 0; // active CopyBackLease count with recorded/in-flight GPU copy-back into frame file
    uint16_t filled_unbacked = 0;  // 4 KiB pages storage filled while the frame had no card copy (copied at its bind)
    uint16_t retained_clean_mask = 0; // 4 KiB subpages proven equal between frame file and idle `vram` while unbound
    uint8_t retained_pool_armed =
        0; // 1 while permanent page-pool WP is armed for VRAM equality tracking (bound/retained)
    uint32_t retained_clean_vram = 0; // exact `vram` allocation ID `retained_clean_mask` belongs to
    uint32_t retained_clean_gen = 0;  // exact `gen` lifetime `retained_clean_mask` belongs to
    uint32_t alias_binds = 0;         // pages of the arena alias it is bound to
    // 16-bit mask of 4 KiB subpages with queued copies (`copies`/`direct_copies`); excludes
    // `owned_copies` (already detached from `m.view`; card pages stay live via `video > 0` / writer pins /
    // `pending_free_pages`).
    uint16_t upload_pending = 0;
    uint16_t inflight_mask = 0;          // 16-bit union of 4 KiB subpages in unharvested upload ring slots (R5)
    uint16_t staged_inflight_mask = 0;   // 16-bit union of 4 KiB subpages in unharvested immutable-staged ring slots
    uint16_t ever_uploaded_mask = 0;     // 16-bit union of subpages uploaded in the current bind lifetime
    bool upload_writer_conflict = false; // a writer encountered unfinished live DMA during this frame lifetime
    uint8_t upload_recycle_heat = 0;     // saturating count of writer conflicts / overlapping refills on this frame
    uint8_t bind_upload_cycles = 0;      // saturating count of bind->upload->unbind cycles on this frame
    uint8_t idle_queued = 0;             // in block_idle[bi]
    uint32_t idle_pos = UINT32_MAX;      // O(1) index inside block_idle[(vram - 1) / pages_per_block]
    uint8_t gpu_dirty = 0;      // the GPU may have written its card page since the frame file was last brought level
    uint8_t fill_origin = 0;    // bit 0: pages_filled, bit 1: host_write_end (cleared on unmap/unbind)
    uint8_t host_write_src = 0; // HostWriteSource of the latest host_write_end on this frame
    uint8_t pool_freed = 0;     // kPoolFreed / kPoolFreedQueued / kPoolPunching (dead_pool_reclaim.cpp)
    uint8_t event_write_active =
        0; // saturating count (0..255) of active event_write_begin windows (m.view ahead of VRAM)
    bool frame_file_busy() const noexcept { return (pool_freed & kPoolPunching) != 0; }
    uint16_t card_claim = 0; // 4 KiB pages card_writes named (together one of its gpu_writers): the card's
                             // bytes are the truth for them, until storage refills them or the frame leaves
                             // the card. The frame's other pages stay the CPU's, under the ordinary rules.
    // The whole frame is the card's to write (a GPU-written resource or a video-only bind), not single pages of it.
    bool card_owns_whole() const { return gpu_writers > (card_claim ? 1u : 0u); }
    bool card_owns(uint16_t bit) const { return card_owns_whole() || (card_claim & bit); }
    bool host_only = false;
    uint16_t released = 0; // its card page dropped after a detile (release_detiled): still bound, unbacked
    uint16_t tier2_placed =
        0;                // M9/M18: active Tier 2 WC BAR1 placed mappings over this 64 KiB frame (must be 0 to alias)
    uint64_t fill_ns = 0; // when storage last reported bytes filled into it (CLOCK_MONOTONIC)
    uint64_t upload_value = 0;       // timeline value of the last submitted copy touching this frame
    uint64_t dest_upload_value = 0;  // timeline value of the last submitted copy writing this frame's current VRAM page
    uint64_t vram_epoch = 0;         // flush count when its card page was allocated (older: visible to earlier readers)
    uint16_t gpu_exposed_mask = 0;   // 4 KiB subpages ever GPU-exposed on this frame's current VRAM page
    uint16_t rebound_clean_mask = 0; // retained-clean subpages preserved on the latest 0 -> 1 rebind
    uint16_t rebound_exposed_mask = 0;         // subpages uploaded via flush_copies() while rebound_at_epoch is active
    uint64_t unbound_epoch = UINT64_MAX;       // flush_epoch when video dropped 1 -> 0 while keeping idle VRAM
    uint64_t rebound_stale_epoch = UINT64_MAX; // unbound_epoch snapshot captured on latest 0 -> 1 rebind
    uint64_t rebound_at_epoch = UINT64_MAX;    // flush_epoch of latest 0 -> 1 rebind (rebound_stale_epoch valid here)
    uint64_t idle_epoch = 0;         // bind_epoch when this frame entered block_idle (safe to free immediately once
                                     // idle_epoch < retired_bind_epoch)
    uint32_t gen = 0;                // +1 each time the frame becomes mapped again after being mapped nowhere
    uint32_t video_snapshot_seq = 0; // +1 on every non-video mutation/fill/invalidation (guards VideoPublishSnapshot)
    uint32_t pool_alloc_epoch = 0;   // +1 on every non-pool CPU map or GPU bind (changes even while pool_maps == 1)
    uint64_t live_tick = 0;          // monotonic tick stamped on every note_frame_live_locked (guards rec.f == 0 race)
    uint32_t pin_gen = 0;            // gen when the oldest pin in flight was taken
    std::atomic<uint64_t> fill_cov_packed{0}; // single-word atomic packed filled coverage (see pack_fill_cov)
};

// Lock-free bounded MPMC ring (Vyukov) for (CPU VA, bytes, live_tick) frees the game's free paths publish under its
// page-pool lock: no allocation, no lock, never waits; full drops the record (only a missed reclamation).
struct PoolFreeRing {
    static constexpr size_t kCap = 8192;
    struct Cell {
        std::atomic<uint64_t> seq{0};
        uint64_t va = 0, bytes = 0, tick = 0;
    };
    std::unique_ptr<Cell[]> cells{new Cell[kCap]};
    std::atomic<uint64_t> head{0}, tail{0};
    PoolFreeRing() {
        for (size_t i = 0; i < kCap; ++i)
            cells[i].seq.store(i, std::memory_order_relaxed);
    }
    bool push(uint64_t va, uint64_t bytes, uint64_t tick) noexcept {
        uint64_t pos = tail.load(std::memory_order_relaxed);
        for (;;) {
            Cell& c = cells[pos % kCap];
            const int64_t d = int64_t(c.seq.load(std::memory_order_acquire)) - int64_t(pos);
            if (d == 0) {
                if (tail.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    c.va = va;
                    c.bytes = bytes;
                    c.tick = tick;
                    c.seq.store(pos + 1, std::memory_order_release);
                    return true;
                }
            } else if (d < 0) {
                return false;
            } else {
                pos = tail.load(std::memory_order_relaxed);
            }
        }
    }
    bool pop(uint64_t& va, uint64_t& bytes, uint64_t& tick) noexcept {
        uint64_t pos = head.load(std::memory_order_relaxed);
        for (;;) {
            Cell& c = cells[pos % kCap];
            const int64_t d = int64_t(c.seq.load(std::memory_order_acquire)) - int64_t(pos + 1);
            if (d == 0) {
                if (head.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
                    va = c.va;
                    bytes = c.bytes;
                    tick = c.tick;
                    c.seq.store(pos + kCap, std::memory_order_release);
                    return true;
                }
            } else if (d < 0) {
                return false;
            } else {
                pos = head.load(std::memory_order_relaxed);
            }
        }
    }
    size_t size_approx() const noexcept {
        const uint64_t t = tail.load(std::memory_order_acquire);
        const uint64_t h = head.load(std::memory_order_acquire);
        return t > h ? static_cast<size_t>(t - h) : 0;
    }
    bool empty() const noexcept { return head.load(std::memory_order_acquire) == tail.load(std::memory_order_acquire); }
};

struct RegionState;

struct PlacedAllocFailure {
    const char* reason = "none";
    VkResult vk_result = VK_SUCCESS;
    int os_error = 0;
};

// Mapped card memory placed directly at guest VA via VK_EXT_map_memory_placed (FrameArena A..E, Slot 2).
// For FrameArena (A..E, 185 MiB), [va, va + commit_prefix_size) (Range A, or A+B without range_c_shadow) and
// [commit_suffix_va, commit_suffix_va + commit_suffix_size) (Range E GPU-RO suffix including RangeE_Sub390 per M2)
// stay on cached memfd; CPU commits copy directly into `twin_map` (OPAQUE_FD twin mapping of the same VRAM payload).
struct PlacedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceMemory twin_memory = VK_NULL_HANDLE; // OPAQUE_FD import of `memory` for host-internal WC twin mapping
    VkBuffer twin_buffer = VK_NULL_HANDLE;       // only if driver requires DEDICATED_ONLY on OPAQUE_FD
    uint8_t* twin_map = nullptr;                 // vkMapMemory(twin_memory) covering the entire buffer
    uint64_t device_address = 0;
    uint64_t va = 0, size = 0;
    uint64_t alloc_gen = 0; // monotonic demand-span allocation identity (prevents release+recommit ABA)
    bool mapped = false;
    bool whole_pool = false;  // a pool placed whole: it stands in for its copy on the card, outside the BAR share
    bool host_placed = false; // W-pool: sits where vkMapMemory put the memory (Backing::External), not a placed map
    bool is_sysmem = false; // Vulkan-native WB-cached system RAM (demand Slot 2 VRAM-OOM fallback or unified host buf)
    // Unified/llvmpipe/RADV/Windows imported buffer state owned by this PlacedBuffer.
    bool is_unified_import = false;
    bool unified_alias_is_view = false; // true: os::unmap_view; false: os::unmap_runs
    void* unified_alias_map = nullptr;
    uint64_t unified_alias_bytes = 0;
    std::vector<uint64_t> unified_held_frames;
    uint64_t commit_prefix_size = 0;
    uint32_t commit_prefix_count = 0; // leading ae_regions kept on cached memfd (1 = A only, 2 = A+B, 3 = A+B+C)
    uint64_t commit_suffix_va = 0;
    uint64_t commit_suffix_size = 0;
    bool suffix_rings_carved = false; // true once carve_ae_tier3_suffix installed wait-free suffix rings
    uint64_t direct_suffix_wb_va = 0; // separate WB CPU RAM buffer for Range E suffix on Direct Live ReBAR
    uint64_t direct_suffix_wb_size = 0;
    uint64_t direct_suffix_ae_offset = 0; // byte offset inside `buffer` where Range E suffix begins
    const char* pool = "";
    std::vector<uint32_t> placed_frames; // M18: frame indices whose tier2_placed count this map incremented
};

struct CommittedBufferObj {
    uint64_t gpu_va = 0;
    uint64_t va_stride = 0;
    void* cpu_ptr = nullptr;
    uint64_t bytes = 0;
    GpuMemory::CommittedBufferHeap heap = GpuMemory::CommittedBufferHeap::Readback;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t device_address = 0;
    bool from_host_heap = false;
    bool device_range = false;
    bool game_range = false;
};

// Exact-byte CPU publication state for one 64 KiB page of a copied region (Steps 3–4).
struct PublishedSlice {
    uint32_t lo = 0;                    // exact byte offset within 64 KiB page [0, 65536)
    uint32_t hi = 0;                    // exact byte end within 64 KiB page (lo < hi <= 65536)
    uint32_t frame = 0;                 // mapped frame index when published
    uint32_t frame_gen = 0;             // frames[frame].gen when published
    uint64_t seq = 0;                   // monotonic event sequence number
    uint64_t caller_pc = 0;             // return PC (identifies resource family)
    const char* origin_label = nullptr; // static family label (e.g. "fragment", "bvh"), or nullptr
    EventSource source = EventSource::PlacedChunks;
    bool cleared = false;          // Step 5: caller family cleared by Step 4 compare (0 changed-after-event)
    bool retired = false;          // retired since last flush (purged right after flush scan)
    std::vector<uint8_t> snapshot; // populated ONLY when event_compare == true
};

// A scan-detected never-named byte run within a 64 KiB page, kept within the current allocation lifetime
// so we can distinguish mid-constructor writes (published by a later event in the same lifetime) from truly
// unnamed writes.
struct PendingUnnamed {
    uint32_t lo = 0;
    uint32_t hi = 0;
    uint32_t frame = 0;
    uint32_t frame_gen = 0;
    bool declared = false;
};

struct PageEventState {
    uint64_t retire_seq[kSubs] = {};       // highest retirement seq per 4 KiB subpage
    uint64_t host_write_seq[kSubs] = {};   // latest host_write_end seq per 4 KiB subpage (for retired vs reused)
    uint64_t virtual_pc[kSubs] = {};       // latest live virtual-chunk caller PC (0 if none / retired / phys)
    uint64_t virtual_seq[kSubs] = {};      // seq of virtual_pc[s]
    const char* virtual_label[kSubs] = {}; // static family label for virtual_pc[s], or nullptr
    std::vector<PublishedSlice> slices;
    std::vector<PendingUnnamed> pending_unnamed;
};

// Bounded MPSC retirement queue for stream.release_subpages (runs under the guest page-pool lock).
// Normal callers (`retire_event_range_lockfree`) pass `record_overflow = false` and fall back to acquiring state_mu
// to drain + apply inline when full (100% lossless, zero dropped retirements). Raw overflow latching remains for
// test coverage of the consumer's hard-stop invariant if an unhandled overflow ever occurs.
struct LockFreeRetireQueue {
    static constexpr size_t kCap = 65536;
    static constexpr size_t kMask = kCap - 1;
    struct Slot {
        std::atomic<uint64_t> ready_seq{0};
        uint64_t cpu_va = 0;
        uint64_t bytes = 0;
    };
    std::unique_ptr<Slot[]> slots;
    std::atomic<uint64_t> tail{0};
    std::atomic<uint64_t> head{0};
    std::atomic<uint64_t> overflows{0};
    std::atomic<uint64_t> inline_fallbacks{0};
    std::atomic<uint64_t> peak_depth{0};
    std::atomic<uint64_t> high_water_hits{0};
    std::atomic<bool> high_water_armed{true};

    void init() {
        slots = std::make_unique<Slot[]>(kCap);
        tail.store(0, std::memory_order_relaxed);
        head.store(0, std::memory_order_relaxed);
        overflows.store(0, std::memory_order_relaxed);
        inline_fallbacks.store(0, std::memory_order_relaxed);
        peak_depth.store(0, std::memory_order_relaxed);
        high_water_hits.store(0, std::memory_order_relaxed);
        high_water_armed.store(true, std::memory_order_relaxed);
    }

    bool push(uint64_t cpu_va, uint64_t bytes, uint64_t seq, bool record_overflow = true) noexcept {
        if (!slots || !bytes)
            return true;
        if (!seq)
            seq = 1;
        // Reserve a ticket only while capacity remains (B01): never advance tail past kCap so a rejected push cannot
        // leave an empty slot that strands the consumer.
        uint64_t pos = tail.load(std::memory_order_relaxed);
        uint64_t depth = 0;
        for (;;) {
            const uint64_t cur_head = head.load(std::memory_order_acquire);
            if (pos < cur_head) {
                pos = tail.load(std::memory_order_relaxed);
                continue;
            }
            if (pos - cur_head >= kCap) {
                if (record_overflow)
                    overflows.fetch_add(1, std::memory_order_release);
                return false;
            }
            if (tail.compare_exchange_weak(pos, pos + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                depth = pos + 1 - cur_head;
                break;
            }
        }
        uint64_t prev_peak = peak_depth.load(std::memory_order_relaxed);
        while (depth > prev_peak && !peak_depth.compare_exchange_weak(prev_peak, depth, std::memory_order_relaxed)) {
        }
        if (__builtin_expect(depth >= kCap / 2, 0)) {
            if (high_water_armed.exchange(false, std::memory_order_acq_rel)) {
                high_water_hits.fetch_add(1, std::memory_order_relaxed);
                DIAG(mem_retire_queue_high_water, "depth=%llu cap=%zu peak=%llu",
                     static_cast<unsigned long long>(depth), kCap,
                     static_cast<unsigned long long>(std::max(depth, prev_peak)));
            }
        }
        Slot& s = slots[pos & kMask];
        s.cpu_va = cpu_va;
        s.bytes = bytes;
        s.ready_seq.store(seq, std::memory_order_release);
        return true;
    }
};

struct DeferredEventCopy {
    RegionState* rs = nullptr;
    uint32_t page = 0;
    uint32_t frame = 0;
    uint32_t frame_gen = 0;
    uint32_t offset = 0;
    uint32_t bytes = 0;
    uint64_t seq = 0;
    UploadSource source = current_upload_source;
    UploadReason reason = current_upload_reason;
};

struct EventFamilyStats {
    const char* origin_label = nullptr;
    uint64_t published_spans = 0;
    uint64_t published_bytes = 0;
    uint64_t scan_same_life_bytes = 0;
    uint64_t scan_same_life_ranges = 0;
    uint64_t scan_after_event_bytes = 0;
    uint64_t scan_after_event_ranges = 0;
};

struct UnnamedRangeStat {
    uint64_t end = 0;
    uint64_t hits = 0;
    uint64_t total_bytes = 0;
    uint64_t alias_va = 0;
    const char* pool = "";
    bool declared = false;
};

struct RegionState {
    uint32_t slot = 0; // index in the state table (reused after the region's retirement)
    uint64_t region_id = 0;
    std::atomic<uint64_t> map_gen{0};
    Region* region = nullptr;
    uint64_t base = 0, size = 0, npages = 0;
    Classification cls;
    // Checking off, for the stop report: how often the scan for CPU writes sent each 4 KiB page up again (counted to
    // 255), and the pages in all. A page written again and again is data the game changes as it runs, not data it
    // loaded once.
    std::vector<uint8_t> async_page_writes;
    // The write census (Options::write_census): the exact byte intervals of this region the card was told of (a
    // resource created over them, a view at an address), merged: lo -> hi.
    std::map<uint64_t, uint64_t> declared;
    uint64_t async_writes = 0;
    void note_async_write(uint64_t va);
    uint8_t ae_role = 0;      // 1..5 for ranges A..E, 0 otherwise
    bool cpu_rw = false;      // CPU-writable mapping: its pages are guard targets
    bool reserved = false;    // pages arrive by XMemMapPhysicalPages (else committed with the region)
    bool pool_placed = false; // the whole region is one buffer in the card's CPU-visible memory (`placed`)
    bool pool_demand = false; // the resource heap demand-backed: a PROT_NONE reservation, chunks in `demand_chunks`
    std::atomic<bool> heap_unclassified{
        false}; // XMemAllocDefault block: host::mem sets its heap word after on_region_created
    std::atomic<bool> dead{false};
    // Pages bound here whose frame's card page release_detiled dropped: resolve restores them, and reads this one count
    // instead of every page's frame while it is 0.
    std::atomic<uint32_t> released_pages{0};
    std::vector<uint32_t> frames; // frame index at each 64 KiB page, as the CPU side mapped it
    uint64_t mapped = 0;
    std::unordered_map<uint64_t, bool> protect_override; // pages the game re-protected: page -> CPU-writable now
    bool writable(uint64_t page) const {
        auto it = protect_override.find(page);
        return it == protect_override.end() ? cpu_rw : it->second;
    }
    uint64_t mirror_bind_gen = 0;           // incremented on every alias binding mutation
    std::vector<AliasPageHistory> alias_history; // empty unless GPU resource history was requested
    std::vector<uint32_t> bound;            // frame index bound at each page, 0: none
    std::vector<uint32_t> bound_gen;        // per-page binding generation (bumped only on that page's bind/unbind)
    std::vector<uint16_t> cover;            // live raw resources per 4 KiB page
    std::vector<uint16_t> tex_source_cover; // arena alias: live kTextureSource resources per 4 KiB page
    AtomicBitset view_cover;                // 4 KiB pages a bare address view has covered (lock-free)
    // arena pairing
    RegionState* alias = nullptr;    // CPU view: its alias
    RegionState* cpu_view = nullptr; // alias: its CPU view
    // arena_cpu_view only: bitset of pages currently counted in Impl::arena_cpu_only_pages (mutated under state_mu).
    std::vector<uint64_t> arena_cpu_only_bits;
    bool is_arena_cpu_only_counted(uint64_t page) const noexcept {
        const size_t w = static_cast<size_t>(page >> 6);
        return w < arena_cpu_only_bits.size() && ((arena_cpu_only_bits[w] >> (page & 63)) & 1ull) != 0;
    }
    void set_arena_cpu_only_counted(uint64_t page, bool on) noexcept {
        const size_t w = static_cast<size_t>(page >> 6);
        if (w >= arena_cpu_only_bits.size())
            return;
        const uint64_t mask = 1ull << (page & 63);
        if (on)
            arena_cpu_only_bits[w] |= mask;
        else
            arena_cpu_only_bits[w] &= ~mask;
    }
    // Shared: Tier 2 placed (unified A-E), Tier 3 mirror (alloc 0x80), or Tier 4 host import
    std::atomic<PlacedBuffer*> placed{nullptr};
    // pool_demand: per 64 MiB chunk (GpuMemory::kDemandChunkBytes), the placed buffer holding it (null: not on the
    // card); the chunks of one span share it. Read without a lock by resolve; written under state_mu.
    std::unique_ptr<std::atomic<PlacedBuffer*>[]> demand_chunks;
    uint32_t demand_chunk_count = 0;
    std::vector<uint8_t> demand_seeded;            // chunks whose frame-file bytes went in at their first commit
    std::vector<uint8_t> demand_cpu_only;          // 0: none, 1: live CPU-only anonymous RAM (0 VRAM, P5), 2: draining
    std::vector<uint32_t> demand_cpu_only_readers; // active off-lock detile snapshot readers per chunk (state_mu)
    std::vector<uint64_t> demand_cpu_only_gen; // per-chunk commit/release generation (prevents release+recommit ABA)
    std::unordered_map<uint64_t, uint64_t> demand_cpu_only_spans; // start VA -> bytes
    struct DemandCpuOnlyExtent {
        uint64_t end = 0;       // exclusive end VA (key in map is start VA)
        uint64_t alloc_gen = 0; // monotonic per-allocation identity (bumped on every commit/publish)
    };
    // Exact live (non-retired) CPU-only sub-extents under `state_mu`: sorted, disjoint [start, end) -> {end, gen}.
    std::map<uint64_t, DemandCpuOnlyExtent> demand_cpu_only_live_extents;
    uint64_t next_demand_cpu_only_alloc_gen = 1;
    uint64_t next_demand_gpu_alloc_gen = 1;
    bool demand_closing = false;         // set true before teardown waits so concurrent commits reject cleanly
    uint64_t demand_gen = 0;             // unique demand-region identity generation (state_mu)
    std::vector<uint32_t> demand_frames; // M18: the frames marked tier2_placed while the reservation stands

    static inline uint64_t mix_demand_gen(uint64_t h, uint64_t v) noexcept {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
    }
    uint64_t hash_demand_cpu_only_chunk_gens_locked(uint64_t c0, uint64_t c1) const noexcept;
    bool demand_cpu_only_live_coverage_locked(uint64_t va, uint64_t bytes,
                                              uint64_t* out_extent_gen = nullptr) const noexcept;
    void demand_cpu_only_erase_live_range_locked(uint64_t va, uint64_t bytes);
    uint64_t demand_cpu_only_insert_live_range_locked(uint64_t va, uint64_t bytes);
    // The placed buffer behind va: the whole-pool or A..E buffer, else va's demand chunk (null: neither).
    PlacedBuffer* placed_at(uint64_t va) const noexcept {
        if (PlacedBuffer* pb = placed.load(std::memory_order_acquire))
            return pb;
        if (__builtin_expect(demand_chunks != nullptr, 0)) {
            const uint64_t c = (va - base) / (64ull << 20);
            if (c < demand_chunk_count)
                return demand_chunks[c].load(std::memory_order_acquire);
        }
        return nullptr;
    }
    // copy-tier video region: 64 KiB pages holding part of a shared resource; resolve checks the overrides there
    std::unique_ptr<std::atomic<uint16_t>[]> shared_pages;
    std::unordered_map<uint32_t, unsigned> tex_view_cover;
    AtomicBitset raw_gpu_cover;
    void init_raw_gpu_cover() { raw_gpu_cover.init(npages); }
    bool raw_gpu_cover_contains(uint64_t p) const noexcept { return raw_gpu_cover.contains(p); }
    bool raw_gpu_cover_all(uint64_t p0, uint64_t p1) const noexcept { return raw_gpu_cover.all(p0, p1); }
    void raw_gpu_cover_set(uint64_t p) noexcept { raw_gpu_cover.set(p); }
    void raw_gpu_cover_clear(uint64_t p) noexcept { raw_gpu_cover.clear(p); }
    void init_view_cover() { view_cover.init(npages * kSubs); }
    struct DetachingPage {
        uint32_t frame = 0, gen = 0;
    };
    std::map<uint64_t, DetachingPage> detaching;
    std::vector<std::unique_ptr<PageEventState>> event_pages;
};

struct VideoOnlyBuffer {
    uint64_t va = 0;
    uint64_t bytes = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t device_address = 0;
};

struct Resource {
    uint64_t owner = 0;
    bool span = false;
    uint64_t bytes = 0;
    uint32_t access = 0;
    RegionState* state = nullptr;
    PlacedBuffer* placed = nullptr;
    bool owns_placed = false;
    std::unique_ptr<VideoOnlyBuffer> video_only_buf;
    std::vector<uint32_t> written;
};

struct Block {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
};

struct CardPage {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t offset = 0;
};

struct OwnedStagingCopy {
    CardPage destination;
    uint32_t frame, generation, offset;
    std::vector<uint8_t> data;
    UploadSource source = current_upload_source;
    UploadReason reason = current_upload_reason;
    bool quiet = false;
    RawViewCaller raw_caller = current_raw_view_caller;
    bool is_poison = false;
    bool has_explicit_dst_off = false;
    uint64_t poison_slice_seq = 0;
};

struct PendingCopy {
    uint32_t frame;
    uint32_t offset;
    uint32_t bytes;
    bool quiet = false; // prepare_detile_source quiet restore: upload to VRAM without firing the change listener
    UploadSource source = current_upload_source;
    uint32_t frame_gen = 0; // frames[frame].gen when queued (non-zero checks reuse at submit/retire)
    uint64_t event_seq = 0; // non-zero for exact-byte event publications (KC-05)
    UploadReason reason = current_upload_reason;
    bool contested = false; // writer arrived while still queued: prefer immutable staging snapshot on flush_copies()
    // Remainder of a 4 KiB subpage outside a sub-4 KiB host_write_end span: queued so pre-write or concurrent direct
    // CPU writes are never lost, while later non-overlapping sub-4 KiB host writes on the
    // same subpage may clip it without triggering copy_flush.
    bool subpage_residual = false;
    RawViewCaller raw_caller = current_raw_view_caller;
};

// Re-evaluate the guard level of some 4 KiB pages of one CPU mapping of a frame.
struct GuardOp {
    uint64_t va;    // the 64 KiB page's address in that mapping
    uint32_t frame; // the frame expected there
    uint16_t mask;  // which 4 KiB pages
};

struct HostWriteFrame {
    uint32_t frame = 0;
    uint16_t mask = 0;
    uint32_t lo = 0;  // exact start byte offset within the 64 KiB frame
    uint32_t hi = 0;  // exact end byte offset within the 64 KiB frame (lo < hi <= kPage)
    uint32_t gen = 0; // frames[frame].gen at host_write_begin (guards filled-span recording on close)
};

struct HostWrite {                      // one storage write by address in flight
    std::vector<HostWriteFrame> frames; // frame, 4 KiB subpage mask, exact [lo, hi) byte span
    uint64_t va = 0, bytes = 0;
    HostWriteSource src = HostWriteSource::Other;
    bool elided_pending = false; // true if host_write_begin elided/clipped an unsubmitted PendingCopy
    bool guard_pinned = false;   // --checking: 4 KiB pages in [va, va+bytes) pinned against PROT_READ re-arm
};

struct LiveUploadEntry {
    uint32_t frame = 0;
    uint16_t mask = 0;
    uint8_t cause = static_cast<uint8_t>(kCopyWaitCauseMixed);
};

struct RingSlot {
    UploadBytes upload_bytes_by_source{};
    UploadReasonBytes upload_bytes_by_reason{};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t staging_used = 0; // live immutable bytes staged in this unharvested submission
    VkQueryPool queries = VK_NULL_HANDLE;
    uint64_t value = 0; // timeline value the submission signals (0: never used)
    uint64_t bytes = 0;
    bool harvested = true;
    std::vector<LiveUploadEntry> uploaded_masks; // (frame, 4 KiB subpage mask, cause) read live from frame file
    std::vector<std::pair<uint32_t, uint16_t>>
        staged_masks; // (frame, 4 KiB subpage mask) read from immutable upload slices
};

struct Deferred {
    uint64_t value;                                              // run once this queue's timeline reaches it
    std::vector<std::pair<VkSemaphore, uint64_t>> reader_values; // ... and every reader timeline reaches its value
    uint64_t ticket = 0;                                         // ... and submission_completed() reaches it
    std::function<void()> fn;
};

// ---------------------------------------------------------------- storage resolver
class FrameResolver final : public host::storage::PhysicalPageResolver {
  public:
    explicit FrameResolver(GpuMemory::Impl& impl) : impl_(impl) {}
    ~FrameResolver() override;
    uint8_t* map_writable_page(uint64_t page_number) override;
    uint8_t* map_writable_page(uint64_t page_number, uint32_t offset_in_page, uint32_t length) override;
    size_t map_writable_pages_batch(const host::storage::PageResolveReq* reqs, uint8_t** out_ptrs,
                                    size_t count) override;

  private:
    uint8_t* map_writable_page_impl(uint64_t page_number, uint32_t offset_in_page, uint32_t length,
                                    bool already_pinned);
    GpuMemory::Impl& impl_;
};

// Immutable 64 KiB publish-time snapshot of a video-event-managed plane page (`event_wrote`), backed by one
// HostStagingSlabPool page (StagingClient::VideoSnapshot). Pinned by DetileReadLease::State so GPU detiles read the
// completed frame N with zero memcpy in resolve_detile_pages_batch, zero VRAM mirror DMA, and zero race against Bink
// decoding frame N+1 into m.view. Always dropped off state_mu.
struct VideoPublishSnapshot {
    std::shared_ptr<HostStagingSlabPool> pool;
    uint32_t slab = UINT32_MAX;
    uint32_t page = 0;
    uint8_t* host_ptr = nullptr;
    VkDeviceAddress bda = 0;
    uint32_t frame_gen = 0;
    uint32_t frame_seq = 0;
    uint64_t publish_seq = 0;
    uint32_t publish_crc = 0;
    bool has_publish_crc = false;

    VideoPublishSnapshot() = default;
    ~VideoPublishSnapshot() {
        if (pool && slab != UINT32_MAX)
            pool->free_page(StagingClient::VideoSnapshot, slab, page);
    }
    VideoPublishSnapshot(const VideoPublishSnapshot&) = delete;
    VideoPublishSnapshot& operator=(const VideoPublishSnapshot&) = delete;
};

// ---------------------------------------------------------------- Impl helper record types
struct DiscardRunResult {
    size_t frames = 0;
    size_t calls = 0;
};

struct FrameCopyEdit {
    uint32_t frame = 0;
    const RegionState* rs = nullptr;
    uint64_t page_idx = 0;
    uint32_t wlo = 0;
    uint32_t whi = 0;
};

struct DeviceSpanEntry {
    uint64_t dev_lo = 0;
    uint64_t size = 0;
    uint64_t guest_lo = 0;
    uint8_t priority = 0; // 0=committed, 1=external, 2=states, 3=live (matches legacy precedence)
};

struct ExternalBufferEntry {
    uint64_t va = 0;
    uint64_t bytes = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t device_address = 0;
};

struct ExternalPoolSnapshot {
    std::vector<ExternalBufferEntry> buffers;
    std::vector<std::pair<uint64_t, uint64_t>> pool_ranges;
};

struct RetiredVaQueue {
    host::os::CheckedMutex mu; // leaf mutex: ranks below both committed_mu and state_mu
    std::atomic<bool> alive{true};
    std::vector<std::pair<uint64_t, uint64_t>> spans HOST_GUARDED_BY(mu);
};

struct DeferredSeed {
    uint32_t frame, sub;
    bool quiet;
    UploadSource source = current_upload_source;
    UploadReason reason = current_upload_reason;
    RawViewCaller raw_caller = current_raw_view_caller;
};

struct ViolationSiteKey {
    uint64_t writer = 0;
    const char* pool = "";
    Violation::Kind kind = Violation::Kind::LiveResource;
    bool read = false;
    bool operator==(const ViolationSiteKey& o) const {
        return writer == o.writer && kind == o.kind && read == o.read &&
               (pool == o.pool || (pool && o.pool && std::strcmp(pool, o.pool) == 0));
    }
};

struct ViolationSiteKeyHash {
    size_t operator()(const ViolationSiteKey& k) const {
        uint64_t h = k.writer * 0x9e3779b97f4a7c15ull;
        h ^= (static_cast<uint64_t>(k.kind) << 1) | static_cast<uint64_t>(k.read);
        if (k.pool)
            for (const char* p = k.pool; *p; ++p)
                h = (h ^ static_cast<uint8_t>(*p)) * 1099511628211ull;
        return static_cast<size_t>(h);
    }
};

struct ViolationSite {
    Violation first;
    uint64_t last_address = 0;
    uint64_t count = 0;
    uint64_t suppressed = 0;
    bool suppression_queued = false;
};

struct FillInterval {
    uint32_t lo = 0;
    uint32_t hi = 0;
};

struct RecentArenaUnmap {
    uint32_t f = 0, epoch = 0;
    uint64_t ns = 0;
    uint64_t tick = 0;
};

struct DeadPoolEntry {
    uint32_t f = 0, epoch = 0;
    uint64_t queued_ns = 0;
};

// Detached reclaim payloads released strictly outside `Impl::mu` so closure/RegionState
// teardown never runs Vulkan frees or munmap while holding `Impl::mu`.
struct ReclaimPayloads {
    std::vector<std::function<void()>> retired_fns;
    std::vector<RegionState*> retired_regions;
    std::vector<std::shared_ptr<VideoPublishSnapshot>> video_snapshots;
    std::vector<std::shared_ptr<ArenaHeap::Block>> retired_arena_blocks;
    bool empty() const noexcept {
        return retired_fns.empty() && retired_regions.empty() && video_snapshots.empty() &&
               retired_arena_blocks.empty();
    }
    void absorb(ReclaimPayloads& other);
    void release();
    ~ReclaimPayloads() {
        if (!empty())
            release();
    }
};

struct RawViewBucket {
    uint64_t bytes = 0;
    uint64_t copies = 0;
};

struct FlushListenerStat {
    const char* name = "unnamed";
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> cb_ns{0};
    std::atomic<uint64_t> max_cb_ns{0};
    std::atomic<uint64_t> prep_ns{0};
    std::atomic<uint64_t> items{0};
};

} // namespace host::gfx::memory
