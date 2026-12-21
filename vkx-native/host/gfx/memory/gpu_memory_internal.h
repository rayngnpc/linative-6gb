// Internal state and subsystem boundaries for GpuMemory:
//   memory_sync.h         — Synchronization, atomic bitset, and thread-local scope-tag primitives
//   memory_types.h        — Internal POD, lock-free queue, and bookkeeping record types
//   memory_diag.cpp       — Out-of-line cold helpers, telemetry, filled-span coverage, external-pool & reclaim helpers
//   address_directory.cpp — Lock-free Guest-VA -> VkBuffer/BDA directory
//   arena_heap.cpp        — Non-sparse per-chunk / subpage ArenaHeap backing for streaming-arena commits
//   tier_placement.cpp    — Placed ReBAR & FrameArena host-twin placement, Range C shadow, direct uploads
//   vram_residency.cpp    — VRAM budget pressure & eviction, write guard & readbacks
//   event_publish.cpp     — Exact-byte event publication & retirement
//   frame_coherence.cpp   — Detile & CopyBack leases, CPU writer admission, host writes, card_writes, exclusive
//   textures gpu_memory.cpp        — Device lifecycle, GpuObserver hooks, resource/view/address lookup APIs & stats

#pragma once

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "gfx/memory/memory_sync.h"
#include "gfx/memory/memory_type_pick.h"
#include "gfx/memory/memory_types.h"

#include "gfx/memory/card_memory.h"
#include "gfx/memory/gpu_wait.h"
#include "gfx/memory/image_heap.h"
#include "gfx/memory/memory_fit.h"
#include "gfx/memory/memcpy_worker_pool.h"
#include "gfx/memory/write_guard.h"
#include "loader/import_registry.h"
#include "os/self.h"
#include "os/thread.h"
#include "os/vm.h"
#include "threads/guest_thread.h"

#include <bit>
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <unordered_set>

namespace host::gfx::memory {

using host::mem::Backing;
using host::mem::CpuAccess;
using host::mem::FrameRun;
using host::mem::Region;

// A mirror page's pending entry with this bit is an internal VRAM residency transition (`release_detiled` unbind or
// `prepare_detile_source` quiet restore from the host's own frame file): no change notification because the game's
// bytes did not change.
constexpr uint32_t kQuietUnbind = 0x80000000u;
constexpr uint64_t kTableBase = host::mem::kLowWindowBase;
constexpr uint64_t kTableEnd = host::mem::kCpuWindowEnd;
constexpr uint32_t kMaxStates = 1u << 20;
// A table entry: slot + 1, and kPermanent when the region's record is never deleted (video and shared rows, the only
// ones resolve reads without the lock), so a lookup paused at any point still reads a whole record.
constexpr uint32_t kPermanent = 1u << 31;
constexpr uint32_t kSlotMask = kPermanent - 1;
inline bool permanent_row(Row r) {
    return r == Row::VideoOnly || r == Row::Shared;
}

constexpr VkBufferUsageFlags kMirrorUsage =
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

inline VkBufferUsageFlags mirror_usage_for(const Options& opt) noexcept {
    return opt.enable_rt_build_inputs
               ? (kMirrorUsage | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
               : kMirrorUsage;
}

[[noreturn]] __attribute__((format(printf, 1, 2))) void stop(const char* fmt, ...);
[[noreturn]] __attribute__((format(printf, 2, 3))) void stop_why(const char* why, const char* fmt, ...);

template <typename T> T* reserve_array(uint64_t count) {
    void* p = os::map_zeroed(count * sizeof(T));
    if (!p)
        stop("reservation of %llu bookkeeping bytes failed", static_cast<unsigned long long>(count * sizeof(T)));
    return static_cast<T*>(p);
}

struct DetileSnapshotArena;
struct GpuMemory::Impl {
    // Nested-type aliases for POD/record types extracted to memory_types.h (keeps `Impl::X` references intact).
    using DiscardRunResult = memory::DiscardRunResult;
    using FrameCopyEdit = memory::FrameCopyEdit;
    using DeviceSpanEntry = memory::DeviceSpanEntry;
    using ExternalBufferEntry = memory::ExternalBufferEntry;
    using ExternalPoolSnapshot = memory::ExternalPoolSnapshot;
    using RetiredVaQueue = memory::RetiredVaQueue;
    using DeferredSeed = memory::DeferredSeed;
    using ViolationSiteKey = memory::ViolationSiteKey;
    using ViolationSiteKeyHash = memory::ViolationSiteKeyHash;
    using ViolationSite = memory::ViolationSite;
    using FillInterval = memory::FillInterval;
    using RecentArenaUnmap = memory::RecentArenaUnmap;
    using DeadPoolEntry = memory::DeadPoolEntry;
    using ReclaimPayloads = memory::ReclaimPayloads;
    using RawViewBucket = memory::RawViewBucket;
    using FlushListenerStat = memory::FlushListenerStat;

    DeviceContext ctx;
    VkQueue mem_queue = VK_NULL_HANDLE; // dedicated GpuMemory VkQueue from ctx.mem_queue (null: Submitter::queue_)
    mutable CardMemory card; // every Vulkan allocation of this component and of the graphics layer (locks itself)
    ImageHeap images{card};  // the graphics layer's suballocated images
    ArenaHeap arena_heap;    // streaming-arena per-chunk / per-subpage-page mapped buffers (P4)
    void defer_destroy_locked(std::function<void()> fn) HOST_REQUIRES(state_mu);
    Options opt;
    std::atomic<bool> ready{false};
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_ptr_props = nullptr;
    uint64_t min_host_ptr_alignment = 4096; // VM-04: VkPhysicalDeviceExternalMemoryHostPropertiesEXT
    uint64_t device_min_host_ptr_alignment = 4096;
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint32_t device_local_type = UINT32_MAX;
    uint32_t device_local_heap = UINT32_MAX;
    // Discrete placement capabilities (unified path parameterized by bar_cap, M4)
    bool unified_memory = false;
    bool has_placed = false;
    bool has_memory_priority = false;
    bool has_memory_budget = false;
    uint32_t rebar_type = UINT32_MAX;
    uint32_t rebar_heap = UINT32_MAX;
    bool small_bar_host = false; // keep the aperture for renderer tables; place bulk data in coherent host memory
    uint32_t placed_wb_sysmem_type = UINT32_MAX; // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, !DEVICE_LOCAL
    uint32_t export_types = 0;                   // memoryTypeBits of an exportable (OPAQUE_FD) buffer
    TwinTypes twin_types{};                      // frame arena types, from export_types (issue 30)
    uint64_t bar_cap = 0;
    uint64_t bar_used HOST_GUARDED_BY(state_mu) = 0;
    bool bar_cap_explicit = false; // M21: true when opt.bar_budget_bytes / env / test override pins bar_cap
    PFN_vkMapMemory2 map_memory2 = nullptr;
    PFN_vkUnmapMemory2 unmap_memory2 = nullptr;
    PFN_vkGetMemoryFdKHR get_memory_fd = nullptr;
    std::vector<OwnedStagingCopy> owned_copies HOST_GUARDED_BY(state_mu);
    std::string tier_summary_locked() const HOST_REQUIRES(state_mu);
    void pages_detached(Region& region, uint64_t va, uint64_t bytes);
    std::function<void(uint64_t)> tier_handoff_hook_for_test HOST_GUARDED_BY(state_mu);

    RegionState* ae_regions[5] HOST_GUARDED_BY(state_mu) = {};
    PlacedBuffer* ae_placed HOST_GUARDED_BY(state_mu) = nullptr;
    std::vector<PlacedBuffer*> active_placed HOST_GUARDED_BY(state_mu);
    std::vector<PlacedBuffer*> deferred_ae_unmaps HOST_GUARDED_BY(state_mu);
    // Commit-contract verifier (--checking ONLY): 4 KiB page VA -> writer RIP for pages mutated since last commit,
    // and per-page committed shadow bytes so partial-page commits verify uncovered offsets on the same 4 KiB page.
    std::unordered_map<uint64_t, uint64_t> guard_uncommitted_writes HOST_GUARDED_BY(state_mu);
    std::unordered_map<uint64_t, std::array<uint8_t, kSub>> guard_committed_pages HOST_GUARDED_BY(state_mu);
    // Active host_write_begin/try_host_write_begin pin count per 4 KiB page (--checking ONLY): prevents concurrent
    // note_guard_committed_locked from re-arming PROT_READ on a page while kernel io_uring reads are in flight.
    std::unordered_map<uint64_t, uint32_t> guard_host_write_pins HOST_GUARDED_BY(state_mu);
    void drain_guard_faults_locked() HOST_REQUIRES(state_mu);
    void note_guard_committed_locked(uint64_t va, uint64_t bytes) HOST_REQUIRES(state_mu);
    void check_guard_uncommitted_locked(uint64_t lo, uint64_t hi, const char* pool) HOST_REQUIRES(state_mu);
    void forget_guard_committed_pages_locked(uint64_t lo, uint64_t hi) HOST_REQUIRES(state_mu);
    void disarm_guard_range_locked(uint64_t va, uint64_t bytes) HOST_REQUIRES(state_mu);
    uint64_t verify_commit_contract_locked() HOST_REQUIRES(state_mu);
    bool timestamps = false;
    bool host_query_reset = false; // true on transfer-only mem_queue when Vulkan 1.2 hostQueryReset is enabled
    GpuMemory::SubmissionListener submission_listener HOST_GUARDED_BY(upload_mu);
    std::atomic<bool> flush_stutter_active{false};
    std::atomic<uint64_t> flush_stutter_threshold_ns{2'000'000ull};
    GpuMemory::FlushStutterListener flush_stutter_listener HOST_GUARDED_BY(state_mu);
    GpuMemory::BudgetTrimListener budget_trim_listener HOST_GUARDED_BY(state_mu);
    bool card_budget_pressure HOST_GUARDED_BY(state_mu) = false; // hysteresis latch under state_mu
    std::atomic<bool> card_budget_pressure_hint{false};          // lock-free hint for off-lock Phase-1 queries
    std::atomic<bool> vram_budget_is_live{false}; // lock-free mirror of opt.vram_budget_bytes == kLiveVramBudget
    uint64_t card_budget_deficit HOST_GUARDED_BY(state_mu) = 0; // bytes over target after watch_card_locked()
    // The pressure response by events: each part waits until something it could free can have appeared.
    std::atomic<uint64_t> freeable_gen{1}, layer_freeable_gen{1};
    uint64_t pressure_seen_gen HOST_GUARDED_BY(state_mu) = 0;
    uint64_t pressure_seen_target HOST_GUARDED_BY(state_mu) = 0;
    uint64_t pressure_deficit HOST_GUARDED_BY(state_mu) = 0;
    uint64_t trim_seen_gen HOST_GUARDED_BY(state_mu) = 0;
    uint64_t trim_retry_ns HOST_GUARDED_BY(state_mu) = 0;
    uint64_t trim_seen_slabs HOST_GUARDED_BY(state_mu) = 0;
    bool trim_in_progress HOST_GUARDED_BY(state_mu) = false;
    StateCondVar trim_done_cv;
    void note_freeable() { freeable_gen.fetch_add(1, std::memory_order_relaxed); }
    uint64_t freeable_now() const { return freeable_gen.load(std::memory_order_acquire) + images.emptied(); }

    StateCondVar detile_cv;
    std::function<uint64_t(uint64_t)> wait_q0;
    std::atomic<bool> waiter_installed{false};
    std::unordered_multimap<uint32_t, uint64_t> submitted_leases;
    std::shared_ptr<DetileSnapshotArena> detile_snapshots HOST_GUARDED_BY(state_mu);
    std::unordered_map<uint32_t, std::shared_ptr<VideoPublishSnapshot>> video_snapshots HOST_GUARDED_BY(state_mu);
    void release_detile_snapshots();
    void erase_video_snapshot_locked(uint32_t f,
                                     std::vector<std::shared_ptr<VideoPublishSnapshot>>* out_dropped = nullptr)
        HOST_REQUIRES(state_mu);
    void clear_video_snapshots_locked(std::vector<std::shared_ptr<VideoPublishSnapshot>>* out_dropped = nullptr)
        HOST_REQUIRES(state_mu);

    // The one owner of host-visible staging slabs (detile snapshots, streamed textures, copy-back, video
    // snapshots).
    std::shared_ptr<HostStagingSlabPool> staging_pool;
    DiscardRunResult punch_frame_runs_unlocked(std::span<std::pair<uint32_t, uint32_t>> reserved);
    std::atomic<uint64_t> detile_prepared_waits{0};
    std::atomic<uint64_t> detile_q0_waits{0};
    std::atomic<uint64_t> host_write_detile_waits{0};
    std::atomic<uint64_t> host_write_copy_flushes{0};
    std::atomic<uint64_t> host_write_lock_waits{0};
    std::atomic<uint64_t> host_write_lock_retries{0};
    std::atomic<uint64_t> host_write_lock_retry_hits{0};
    std::atomic<uint64_t> host_write_lock_retry_ns{0};
    std::atomic<bool> write_guard_atomic{false};
    bool host_write_range_touches_table(uint64_t va, uint64_t bytes) const noexcept;
    uint64_t host_write_begin_impl(GpuMemory& owner, uint64_t va, uint64_t bytes, HostWriteSource src, bool nonblocking,
                                   bool* would_block);
    bool wait_detile_writer(StateLock& lk, uint32_t f, uint64_t& observed) HOST_REQUIRES(state_mu);
    bool has_active_detile_lease_locked(uint32_t f) const HOST_REQUIRES(state_mu);
    std::function<void(host::mem::WritableAdmission&)> make_pre_map_writable_hook();
    VkBuffer zero_buffer = VK_NULL_HANDLE;
    VkDeviceMemory zero_memory = VK_NULL_HANDLE;
    VkDeviceAddress zero_page_bda = 0;
    VkDeviceAddress zero_page();
    // Acyclic total lock hierarchy (NEVER acquire a lower-numbered rank while holding a higher-numbered rank):
    //   Rank 0 (External): host::mem::State::mu
    //   Rank 1: state_mu (+ detile_cv, snapshot_cv)
    //   Rank 2: staging_mu
    //   Rank 3: upload_mu
    //   Rank 4 (Leaves): unpin_mu, CardMemory::mu_, ImageHeap::mu_, HostStagingSlabPool slab_mu
    //   Off-lock only: desc_mu, vkAllocateMemory, vkBindBufferMemory,
    //                  vkMapMemory, vkUnmapMemory, retain_backing, unpin_frames.
    mutable InstrumentedMutex state_mu;
    // Versioned flat sorted reverse index (device_address -> guest_va) for GpuMemory::find_guest_for_device().
    mutable host::os::CheckedSharedMutex device_index_mu;
    mutable std::vector<DeviceSpanEntry> device_spans HOST_GUARDED_BY(device_index_mu);
    mutable uint64_t device_spans_max_size HOST_GUARDED_BY(device_index_mu) = 0;
    mutable uint64_t device_index_built_gen HOST_GUARDED_BY(device_index_mu) = 0;
    std::atomic<uint64_t> device_index_gen{1};
    void note_device_span_change() noexcept { device_index_gen.fetch_add(1, std::memory_order_release); }
    mutable host::os::CheckedMutex staging_mu;
    mutable host::os::CheckedMutex upload_mu;
    mutable host::os::CheckedMutex unpin_mu;
    std::vector<uint64_t> pending_unpin_frames HOST_GUARDED_BY(unpin_mu);
    std::atomic<bool> has_pending_unpin_frames{false};
    void enqueue_pending_unpins(std::span<const uint64_t> ids);
    void drain_pending_unpins_unlocked();
    std::atomic<uint64_t> next_region_id{1};
    StateCondVar snapshot_cv;
    // lookup: 64 KiB granule -> state slot + 1, over the three windows (read without the lock by resolve)
    std::atomic<uint32_t>* table = nullptr;
    RegionState** states = nullptr; // never freed while running: resolve may still hold one
    uint32_t nstates HOST_GUARDED_BY(state_mu) = 0;
    // Active lock-free query readers holding a RegionState* outside state_mu; delete_record() defers deletion while >
    // 0.
    mutable std::atomic<uint64_t> lockfree_query_readers{0};
    struct LockfreeQueryGuard {
        const GpuMemory::Impl* impl;
        explicit LockfreeQueryGuard(const GpuMemory::Impl& m) noexcept : impl(&m) {
            // seq_cst pairs with set_table(rs, 0) (seq_cst) + delete_record's load(seq_cst) (Dekker fence).
            impl->lockfree_query_readers.fetch_add(1, std::memory_order_seq_cst);
        }
        ~LockfreeQueryGuard() noexcept { release(); }
        void release() noexcept {
            if (impl) {
                impl->lockfree_query_readers.fetch_sub(1, std::memory_order_release);
                impl = nullptr;
            }
        }
        LockfreeQueryGuard(const LockfreeQueryGuard&) = delete;
        LockfreeQueryGuard& operator=(const LockfreeQueryGuard&) = delete;
    };
    static bool region_skips_host_write(const RegionState* rs) noexcept {
        if (!rs || rs->dead.load(std::memory_order_acquire))
            return true;
        if (rs->heap_unclassified.load(std::memory_order_acquire))
            return false;
        if (rs->cls.arena_cpu_view)
            return false;
        return rs->frames.empty() || (rs->cls.row == Row::NotGpu && !rs->reserved) || rs->cls.row == Row::CpuHeap ||
               (rs->cls.row == Row::Shared && rs->ae_role == 0) || rs->cls.arena_alias;
    }
    uint64_t arena_alias_bound_pages HOST_GUARDED_BY(state_mu) =
        0; // live 64 KiB pages bound in arena_alias (op=0 + op=2), O(1) under state_mu
    uint64_t arena_cpu_only_pages HOST_GUARDED_BY(state_mu) =
        0; // live 64 KiB CPU-only (op=1) pages mapped in arena_cpu_view
    void dec_arena_cpu_only_pages_locked(uint64_t va, uint32_t detail) noexcept HOST_REQUIRES(state_mu);
    void note_arena_cpu_view_mapped_locked(RegionState* rs, uint64_t page) noexcept HOST_REQUIRES(state_mu);
    void note_arena_cpu_view_unmapped_locked(RegionState* rs, uint64_t page) noexcept HOST_REQUIRES(state_mu);
    void update_arena_alias_bound_locked(RegionState* rs, uint64_t page, uint32_t old, uint32_t f) noexcept
        HOST_REQUIRES(state_mu);
    void set_bound_locked(RegionState* rs, uint64_t page, uint32_t f, uint64_t submit_seq,
                          AliasPageHistory::Event clear = AliasPageHistory::Event::Unbind) noexcept HOST_REQUIRES(state_mu) {
        const uint32_t old = rs->bound[page];
        if (rs->cls.arena_alias && (old != 0) != (f != 0))
            update_arena_alias_bound_locked(rs, page, old, f);
        if (old != f && page < rs->bound_gen.size()) {
            ++rs->bound_gen[page];
            if (!rs->alias_history.empty()) rs->alias_history[page].record(old, f, submit_seq, clear);
        }
        __atomic_store_n(&rs->bound[page], f, __ATOMIC_RELEASE);
    }
    uint32_t bump_frame_gen_locked(uint32_t f) noexcept HOST_REQUIRES(state_mu) {
        const uint32_t next = frames[f].gen + 1u;
        __atomic_store_n(&frames[f].gen, next, __ATOMIC_RELEASE);
        return next;
    }
    uint16_t inc_cpu_view_maps_locked(uint32_t f) noexcept HOST_REQUIRES(state_mu) {
        const uint16_t next = static_cast<uint16_t>(frames[f].cpu_view_maps + 1u);
        __atomic_store_n(&frames[f].cpu_view_maps, next, __ATOMIC_RELEASE);
        return next;
    }
    uint16_t dec_cpu_view_maps_locked(uint32_t f) noexcept HOST_REQUIRES(state_mu) {
        const uint16_t next = static_cast<uint16_t>(frames[f].cpu_view_maps - 1u);
        __atomic_store_n(&frames[f].cpu_view_maps, next, __ATOMIC_RELEASE);
        return next;
    }
    FrameInfo* frames = nullptr;
    uint64_t* primary_va = nullptr; // one CPU-writable mapping per frame
    std::unordered_multimap<uint32_t, uint64_t> extra_va HOST_GUARDED_BY(state_mu); // the others
    std::vector<RegionState*> arena_views HOST_GUARDED_BY(state_mu); // unpaired arena CPU views, newest last

    // video memory
    uint64_t block_bytes = 0;
    uint32_t pages_per_block = 0;
    // External non-sparse buffers owned by the graphics layer (host-planned RT-pool buffers) and committed RT-pool
    // VA ranges, published together in one immutable snapshot (read wait-free by resolve()).
    std::atomic<const ExternalPoolSnapshot*> ext_pool_snapshot{nullptr};
    std::atomic<uint64_t> ext_pool_min_va{UINT64_MAX};
    std::atomic<uint64_t> ext_pool_max_va{0};
    std::vector<std::unique_ptr<const ExternalPoolSnapshot>> ext_pool_snapshot_history HOST_GUARDED_BY(state_mu);
    std::map<uint64_t, ExternalBufferEntry> external_buffers HOST_GUARDED_BY(state_mu);
    std::vector<std::pair<uint64_t, uint64_t>> committed_pool_ranges HOST_GUARDED_BY(state_mu);
    void publish_ext_pool_snapshot_locked() HOST_REQUIRES(state_mu);
    enum class ExtPoolLookup : uint8_t { Miss = 0, HitBuffer = 1, UnplannedPoolVa = 2 };
    [[gnu::noinline]] ExtPoolLookup lookup_external_pool_slow(uint64_t va, uint64_t length,
                                                              GpuSpan& out) const noexcept;
    bool lookup_external_buffer_slow(uint64_t va, uint64_t length, GpuSpan& out) const noexcept;
    bool lookup_external_buffer(uint64_t va, uint64_t length, GpuSpan& out) const noexcept {
        if (__builtin_expect(va < ext_pool_min_va.load(std::memory_order_acquire) ||
                                 va >= ext_pool_max_va.load(std::memory_order_acquire),
                             1))
            return false;
        return lookup_external_buffer_slow(va, length, out);
    }
    bool is_committed_pool_va_slow(uint64_t va) const noexcept;
    bool is_committed_pool_va(uint64_t va) const noexcept {
        if (__builtin_expect(va < ext_pool_min_va.load(std::memory_order_acquire) ||
                                 va >= ext_pool_max_va.load(std::memory_order_acquire),
                             1))
            return false;
        return is_committed_pool_va_slow(va);
    }
    [[noreturn]] [[gnu::noinline]] static void stop_unplanned_pool_va(const char* op, uint64_t va, uint64_t bytes);

    // frame file view
    uint8_t* view = nullptr;
    bool census = false;

    // pending work
    std::vector<PendingCopy> copies HOST_GUARDED_BY(state_mu);
    std::vector<uint32_t> pending_free_pages HOST_GUARDED_BY(state_mu);
    std::vector<std::function<void()>> pending_destroy HOST_GUARDED_BY(state_mu);
    std::vector<GuardOp> deferred_guard_ops HOST_GUARDED_BY(state_mu);
    void take_deferred_guard_ops_locked(std::vector<GuardOp>& out) HOST_REQUIRES(state_mu);
    std::function<uint64_t()> submission_enqueued HOST_GUARDED_BY(state_mu);
    std::function<uint64_t()> submission_completed HOST_GUARDED_BY(state_mu);
    std::vector<Deferred> deferred HOST_GUARDED_BY(upload_mu);
    uint64_t retired_bind_epoch HOST_GUARDED_BY(state_mu) =
        0; // all frames with idle_epoch < retired_bind_epoch are GPU-unreferenced
    std::vector<std::pair<uint32_t, uint32_t>>
        rearm HOST_GUARDED_BY(state_mu); // (frame, 4 KiB page) faulted while copied
    std::vector<RegionState*>
        dying HOST_GUARDED_BY(state_mu); // released video regions: mirror destroyed after their unbinds execute
    std::vector<uint32_t>
        granted HOST_GUARDED_BY(state_mu); // frames GPU-writable whose CPU access was granted until the next flush
    std::vector<uint64_t>
        lease_pending HOST_GUARDED_BY(state_mu); // frame ids whose storage lease ends with the upload of this flush
    std::vector<uint64_t>
        to_unpin HOST_GUARDED_BY(state_mu); // leases whose upload has executed: unpinned outside the lock
    std::vector<uint32_t> free_slots HOST_GUARDED_BY(state_mu);
    std::unordered_multimap<uint32_t, std::pair<RegionState*, uint32_t>>
        binds_of HOST_GUARDED_BY(state_mu); // frame -> mirror pages
    AddressDirectory directory;             // lock-free GPU address -> StorageObject directory (buffers/design.md §1)
    HostHeap host_heap;                     // Pool 0 + READBACK committed buffers (buffers/design.md §2, §8 P2)
    uint32_t host_cached_type = UINT32_MAX;
    bool has_placed_ext = false;
    mutable host::os::CheckedMutex committed_mu;
    std::unordered_set<CommittedBufferObj*> committed_buffers HOST_GUARDED_BY(committed_mu);
    // Synthetic GPU VAs for DEFAULT/UPLOAD committed buffers: strictly below host::mem::kGpuWindowBase
    // (0x0010'0000'0000 = 64 GiB) and above HostHeap's window (host::mem::kHostHeapWindowBase..kHostHeapWindowEnd =
    // 44..48 GiB), strictly < 2^40 and disjoint from every XMem window. Recycled only after GPU retirement.
    static constexpr uint64_t kCommittedVaBase = 0x000C'0000'0000ull;
    static constexpr uint64_t kCommittedVaEnd = 0x0010'0000'0000ull;
    static_assert(host::mem::kHostHeapWindowEnd <= kCommittedVaBase);
    static_assert(kCommittedVaEnd <= host::mem::kGpuWindowBase && kCommittedVaEnd <= (1ull << 40));
    std::map<uint64_t, uint64_t> committed_va_free HOST_GUARDED_BY(committed_mu){
        {kCommittedVaBase, kCommittedVaEnd - kCommittedVaBase}};
    std::shared_ptr<RetiredVaQueue>
        retired_committed_vas HOST_GUARDED_BY(committed_mu) = std::make_shared<RetiredVaQueue>();
    uint64_t alloc_committed_va_locked(uint64_t stride) HOST_REQUIRES(committed_mu);
    void free_committed_va_locked(uint64_t va, uint64_t stride) HOST_REQUIRES(committed_mu);
    uint64_t flush_epoch HOST_GUARDED_BY(state_mu) = 0;
    bool overwrites_visible HOST_GUARDED_BY(state_mu) = false; // queued copies overwrite bytes earlier readers may hold
    void clear_rebind_readiness_locked(uint32_t f) noexcept HOST_REQUIRES(state_mu);
    void reset_frame_readiness_locked(uint32_t f) HOST_REQUIRES(state_mu);
    // Single owner for marking frame subpages as GPU-written/GPU-exposed.
    void mark_frame_gpu_written_locked(uint32_t f, uint16_t mask = 0xffffu) HOST_REQUIRES(state_mu);
    std::vector<Reader> readers HOST_GUARDED_BY(state_mu);
    std::vector<VkSemaphore> reader_timelines HOST_GUARDED_BY(upload_mu);
    std::vector<std::pair<VkSemaphore, uint64_t>> snapshot_reader_done_unlocked() const;
    size_t printed HOST_GUARDED_BY(state_mu) = 0; // violations already printed
    std::array<std::atomic<uint64_t>, Stats::kHostWriteSources> host_writes_fast_skipped{};
    std::unordered_map<uint64_t, HostWrite> host_writes;
    uint64_t next_token HOST_GUARDED_BY(state_mu) = 1;
    // Synchronous read-back of a frame from the card (dedicated VkCommandPool owned strictly by `state_mu`).
    VkCommandPool readback_pool = VK_NULL_HANDLE;
    VkCommandBuffer readback_cmd = VK_NULL_HANDLE;
    VkFence readback_fence = VK_NULL_HANDLE;
    VkBuffer readback_buf = VK_NULL_HANDLE;
    VkDeviceMemory readback_mem = VK_NULL_HANDLE;
    uint8_t* readback_ptr = nullptr;
    bool readback_failed HOST_GUARDED_BY(state_mu) =
        false; // latched under `state_mu` if readback_cmd/readback_fence timed out or failed in flight

    // resources
    std::multimap<uint64_t, Resource>
        live HOST_GUARDED_BY(state_mu); // by base: several where placed resources alias (decided 2026-11-24)

    // submission
    VkSemaphore timeline = VK_NULL_HANDLE;
    uint64_t submitted HOST_GUARDED_BY(upload_mu) = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    std::deque<RingSlot> ring;

    Stats st{};
    std::vector<Violation> violations HOST_GUARDED_BY(state_mu);
    static constexpr uint64_t kMaxViolationsPerSite = 4;
    static constexpr size_t kMaxRetainedViolations = 4096;
    std::unordered_map<ViolationSiteKey, ViolationSite, ViolationSiteKeyHash> violation_sites HOST_GUARDED_BY(state_mu);
    std::vector<Violation> pending_suppressions HOST_GUARDED_BY(state_mu);
    mutable host::os::CheckedMutex desc_mu;
    std::unordered_map<uint64_t, std::string> code_desc_cache HOST_GUARDED_BY(desc_mu);
    std::string describe_code_cached(uint64_t pc);
    void record_violation_locked(const Violation& v) HOST_REQUIRES(state_mu);
    UnmapListener unmap_listener HOST_GUARDED_BY(state_mu);
    GpuMemory::HangReporter hang_reporter HOST_GUARDED_BY(state_mu); // set once at start, before any flush
    void report_hang(const char* what) HOST_EXCLUDES(state_mu) {
        GpuMemory::HangReporter fn;
        {
            StateLockGuard lk(state_mu);
            fn = hang_reporter;
        }
        if (fn)
            fn(what);
    }
    std::atomic<uint64_t> unmap_seq{1};
    std::atomic<uint64_t> unmap_drained_seq{1};
    std::atomic<uint32_t> async_unmap_pending_count{0};
    uint64_t unmap_inflight_drains HOST_GUARDED_BY(state_mu) = 0;
    uint64_t unmap_pending_drain_max_seq HOST_GUARDED_BY(state_mu) = 1;
    std::vector<UnmapRange>
        pending_unmaps HOST_GUARDED_BY(state_mu); // game ranges no longer mapped, for the next flush
    std::unique_ptr<FrameResolver> resolver;

    // ------------------------------------------------------------ helpers
    uint64_t frame_at_racy(uint64_t va) const { // for the fault handler: frame | generation << 32, no lock
        RegionState* rs = lookup(va);
        uint32_t f = rs && !rs->frames.empty() ? rs->frames[(va - rs->base) / kPage] : 0;
        return f | (static_cast<uint64_t>(f ? frames[f].gen : 0) << 32);
    }
    // The regions host::mem placed outside its windows (Backing::External: the W-pool), which table[] cannot cover.
    std::array<std::atomic<RegionState*>, host::mem::kMaxExternalRegions> external_states{};
    RegionState* lookup(uint64_t va) const {
        if (va < kTableBase || va >= kTableEnd) [[unlikely]] {
            for (const auto& e : external_states)
                if (RegionState* rs = e.load(std::memory_order_acquire); rs && va - rs->base < rs->size)
                    return rs;
            return nullptr;
        }
        uint32_t s = table[(va - kTableBase) / kPage].load(std::memory_order_seq_cst) & kSlotMask;
        return s ? states[s - 1] : nullptr;
    }
    void set_table(RegionState* st, uint32_t value);
    uint64_t completed() const;
    uint32_t find_type(uint32_t bits, VkMemoryPropertyFlags want) const;

    std::vector<uint64_t> shutdown_unpins HOST_GUARDED_BY(state_mu);
    std::function<void()> detile_resolve_hook_for_test HOST_GUARDED_BY(state_mu);
    bool detile_resolve_hook_every_attempt HOST_GUARDED_BY(state_mu) = false;
    std::function<void()> copy_back_hook_for_test HOST_GUARDED_BY(state_mu);
    std::function<void(uint8_t*, uint32_t)> detile_snapshot_hook_for_test HOST_GUARDED_BY(state_mu);
    std::function<void(size_t chunk_end, size_t total)> detile_snapshot_chunk_hook_for_test HOST_GUARDED_BY(state_mu);
    MemcpyWorkerPool memcpy_pool;

    void sync_range_c_spot_check() const noexcept;
    // Unified/llvmpipe/RADV host-buffer binding helper (host-pointer or /dev/udmabuf dma-buf; never used on discrete
    // GPUs with placed ReBAR).
    enum class UnifiedImportMode : uint8_t { Unknown = 0, HostPointer, DmaBuf };
    UnifiedImportMode unified_import_mode = UnifiedImportMode::Unknown;
    bool has_dmabuf_ext = false;
    bool dmabuf_dedicated_only = false;
    PFN_vkGetMemoryFdPropertiesKHR get_mem_fd_props = nullptr;
    int udmabuf_fd = -1;
    uint32_t udmabuf_runs = 0;
    void init_unified_import_mode();
    void shutdown_unified_import();
    int make_unified_dmabuf_runs(const std::vector<os::SectionRun>& runs, uint64_t va, uint64_t size) const;
    PlacedBuffer* bind_unified_host_span_locked(uint64_t va, uint64_t size, StorageKind kind, bool in_frame_arena,
                                                RegionState* rs, StateLock* unlock_for_retain = nullptr)
        HOST_REQUIRES(state_mu);
    PlacedBuffer* bind_unified_host_buffer_locked(RegionState* rs, StateLock* unlock_for_retain = nullptr)
        HOST_REQUIRES(state_mu);
    void teardown_resource_locked(uint64_t va, Resource&& res) HOST_REQUIRES(state_mu);
    bool lookup_copy_back_source_locked(uint64_t va, uint64_t bytes, VkBuffer& out_buf,
                                        uint64_t& out_off) const noexcept HOST_REQUIRES(state_mu);
    std::atomic<DiagObserver*> diag_observer{nullptr};
    void diag_map(uint64_t guest_va, uint64_t bytes, uint64_t dev_va, const char* purpose = nullptr) const noexcept {
        DiagObserver* obs = diag_observer.load(std::memory_order_acquire);
        if (!obs || !dev_va || !bytes)
            return;
        if (dev_va != guest_va)
            obs->on_map_device(dev_va, bytes, purpose);
        if (guest_va)
            obs->on_map_guest(guest_va, bytes, dev_va, purpose);
    }
    void diag_unmap_guest(uint64_t guest_va, uint64_t bytes, uint64_t dev_va) const noexcept {
        DiagObserver* obs = diag_observer.load(std::memory_order_acquire);
        if (obs && guest_va)
            obs->on_unmap_guest(guest_va, bytes, dev_va);
    }
    void diag_unmap_device(uint64_t dev_va, uint64_t bytes, uint64_t guest_va = 0) const noexcept {
        DiagObserver* obs = diag_observer.load(std::memory_order_acquire);
        if (obs && dev_va && dev_va != guest_va)
            obs->on_unmap_device(dev_va, bytes);
    }

    // ---- tier_placement.cpp: FrameArena A..E by direct memcpy commit, Slot 2 placed pool
    uint64_t current_bar_cap_locked() const HOST_REQUIRES(state_mu);
    void remap_memfd_range(RegionState* rs, uint64_t lo, uint64_t hi);
    void seed_placed_from_view(RegionState* rs, uint64_t lo, uint64_t hi);
    void seed_twin_from_view(RegionState* rs, uint8_t* twin_base, uint64_t frame_base, uint64_t lo, uint64_t hi);
    void copy_back_placed_locked(RegionState* rs, PlacedBuffer* pb, uint64_t lo, uint64_t hi) HOST_REQUIRES(state_mu);
    void assert_m9_placed(RegionState* rs, uint64_t lo, uint64_t hi, const char* what);
    void mark_placed_frames_locked(RegionState* rs, PlacedBuffer* pb, uint64_t lo, uint64_t hi) HOST_REQUIRES(state_mu);
    bool alloc_vram_buffer_locked(uint64_t size, uint32_t mem_type, VkBuffer& out_buf, VkDeviceMemory& out_mem,
                                  uint64_t& out_addr, PlacedAllocFailure* out_fail = nullptr,
                                  bool export_opaque_fd = false, bool* out_dedicated = nullptr,
                                  uint64_t* out_alloc_size = nullptr) HOST_REQUIRES(state_mu);
    PlacedBuffer* allocate_placed_locked(uint64_t va, uint64_t size, const char* pool, bool use_sysmem = false,
                                         PlacedAllocFailure* out_fail = nullptr, bool want_twin_map = false)
        HOST_REQUIRES(state_mu);
    PlacedBuffer* allocate_placed_pool_locked(uint64_t va, uint64_t size, const char* pool,
                                              PlacedAllocFailure* out_fail = nullptr) HOST_REQUIRES(state_mu);
    bool place_region_locked(RegionState* rs) HOST_REQUIRES(state_mu);
    void copy_frame_data_locked(RegionState* rs, uint64_t lo, uint64_t hi) HOST_REQUIRES(state_mu);
    // ---- demand_placement.cpp: demand-backed slot 2 (GpuMemory::commit_demand_span)
    bool demand_resource_heap HOST_GUARDED_BY(state_mu) =
        false; // set_demand_resource_heap: the next resource heap is demand-backed
    bool force_demand_for_test HOST_GUARDED_BY(state_mu) =
        false; // tests: allow demand Slot 2 reservation on llvmpipe/unified devices
    bool prefer_wpool_before_demand HOST_GUARDED_BY(state_mu) =
        false; // try W-pool first; on refusal, fall back to demand_resource_heap
    RegionState* demand_rs HOST_GUARDED_BY(state_mu) = nullptr; // the live demand-backed heap
    uint64_t next_demand_gen HOST_GUARDED_BY(state_mu) = 1; // monotonic generation stamped onto each demand RegionState
    RegionState* slot2_primary_rs HOST_GUARDED_BY(state_mu) =
        nullptr;                    // primary Slot 2 region owning AddressDirectory's slot2 container
    Slot2Checking slot2_checking{}; // --checking-only Slot 2 free-while-in-flight verifier
    bool reserve_demand_region_locked(RegionState* rs) HOST_REQUIRES(state_mu);
    void reserve_inaccessible(RegionState* rs, uint64_t lo, uint64_t hi);
    void release_demand_spans_locked(RegionState* rs, bool now, StateLock* lk = nullptr) HOST_REQUIRES(state_mu);
    void teardown_demand_region_locked(RegionState* rs, uint64_t lo, uint64_t hi, bool releasing,
                                       StateLock* lk = nullptr) HOST_REQUIRES(state_mu);
    // Exercise the copy-tier or W-pool refusal fallback path in tests on a machine with a full-sized BAR.
    static inline thread_local bool disable_pool_placement_for_test = false;
    static inline thread_local bool force_wpool_refusal_for_test = false;
    bool can_place_pool(uint64_t size) const HOST_REQUIRES(state_mu);
    // W-pool (Windows discrete GPU without VK_EXT_map_memory_placed)
    static constexpr uint64_t kMaxWholePoolAllocation = 4088ull << 20; // RTX 5090, NVIDIA 617.42 single-alloc cap
    static constexpr uint64_t kMaxWpoolVaEnd = 1ull << 40;
    static constexpr uint64_t kMaxUserVaEnd = 1ull << 47;
    bool can_place_wpool(uint64_t size, uint64_t align) const HOST_REQUIRES(state_mu);
    static bool map_whole_pool(VkDevice device, CardMemory& card, uint32_t type, VkBufferUsageFlags usage,
                               uint64_t size, uint64_t align, PlacedBuffer& out, std::string& why,
                               bool require_below_40bit = true);
    static void set_pending_wpool_for_test(GpuMemory& gm, PlacedBuffer* pb);
    PlacedBuffer* pending_wpool HOST_GUARDED_BY(state_mu) =
        nullptr; // placed by place_region, taken by the region's on_region_created
    PlacedBuffer* pending_ae_placeholder HOST_GUARDED_BY(state_mu) =
        nullptr; // placed by place_placeholder, taken by try_place_ae_locked
    void free_pending_ae_placeholder_locked() noexcept HOST_REQUIRES(state_mu);
    bool can_use_direct_frame_arena_locked() const noexcept HOST_REQUIRES(state_mu) {
        return !unified_memory && !has_placed && rebar_type != UINT32_MAX && rebar_heap != UINT32_MAX &&
               current_bar_cap_locked() > 0;
    }
    void attach_wpool_locked(RegionState* rs) HOST_REQUIRES(state_mu);
    bool unmap_host_placed_locked(PlacedBuffer* pb) HOST_REQUIRES(state_mu);
    void unmap_placed_locked(PlacedBuffer* pb, bool restore_memfd, RegionState* rs) HOST_REQUIRES(state_mu);
    void destroy_placed_later(PlacedBuffer* pb) HOST_REQUIRES(state_mu);
    void free_placed_now(PlacedBuffer* pb) HOST_REQUIRES(state_mu);

    // Lock-free direct memcpy commit state for FrameArena A..E (P3):
    static constexpr size_t kMaxFrameSuffixRings = 4;
    static constexpr size_t kMaxFrameArenaCheckRings = 8; // up to 8 rings x 4 slots = 32-bit mask
    static constexpr size_t kMaxFrameSuffixRingSlots = 4;
    static constexpr size_t kMaxFrameSuffixCheckQueues = 8;
    static constexpr size_t kMaxSub390PrimaryPools = 32;
    static constexpr size_t kMaxFrameSuffixFixedReaders = 64;
    static constexpr uint64_t kFrameSuffixDirectMaxBytes = 64ull << 10;
    struct FixedSuffixReaderSlot {
        std::atomic<uint64_t> seq{0}; // seqlock (odd while rewriting lo/hi)
        std::atomic<uint64_t> lo{0};
        std::atomic<uint64_t> hi{0};
        std::atomic<uint32_t> pending{0};
        std::atomic<uint64_t> reader_serial[kMaxFrameSuffixCheckQueues]{};
    };
    std::atomic<uint64_t> frame_arena_base{0};
    std::atomic<uint64_t> frame_arena_end{0};
    std::atomic<uint64_t> frame_arena_size{0};
    std::atomic<uint64_t> frame_arena_dev_lo{0}, frame_arena_dev_hi{0};
    // Backed unified `ae_placed` VkBuffer device-address range (0 when unplaced or synthetic check-only test layout).
    std::atomic<uint64_t> frame_arena_backed_dev_lo{0}, frame_arena_backed_dev_hi{0};
    std::atomic<GpuMemory::FrameArenaChangedFn> frame_arena_changed_fn{nullptr};
    std::atomic<void*> frame_arena_changed_ctx{nullptr};
    void notify_frame_arena_changed() const noexcept {
        if (const auto fn = frame_arena_changed_fn.load(std::memory_order_acquire))
            fn(frame_arena_changed_ctx.load(std::memory_order_relaxed));
    }
    // Cache-line-isolated read-mostly FrameArena prefix/suffix bounds & metadata (hotly read by every
    // publish_event_bytes/ExplicitWriteback miss and hit; kept strictly off the per-thread writer/counter lines).
    alignas(64) std::atomic<uint64_t> frame_suffix_lo{0};
    std::atomic<uint64_t> frame_suffix_hi{0};
    std::atomic<uint8_t*> frame_suffix_dst_base{nullptr};
    std::atomic<uint32_t> frame_suffix_ring_count{0};
    std::atomic<bool> frame_suffix_check_enabled{false};
    std::atomic<uint64_t> frame_prefix_lo{0}, frame_prefix_hi{0};
    std::atomic<uint8_t*> frame_arena_twin{nullptr};
    std::atomic<uint64_t> frame_range_c_base{0}, frame_range_cde_bytes{0};
    std::atomic<uint64_t> frame_suffix_dev_lo{0}, frame_suffix_dev_hi{0};
    Tier3SuffixRing frame_suffix_rings[kMaxFrameSuffixRings]{};

    // Inline fast overlap check against the read-mostly Range E suffix bounds (avoids out-of-line call on ~97%
    // ExplicitWriteback misses targeting live WC BAR1 Range D / Pool 1).
    bool frame_suffix_may_overlap_fast(uint64_t va, uint64_t bytes) const noexcept {
        const uint64_t slo = frame_suffix_lo.load(std::memory_order_acquire);
        if (!slo)
            return false;
        const uint64_t shi = frame_suffix_hi.load(std::memory_order_relaxed);
        const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
        return va < shi && end > slo;
    }

    // Per-thread-sharded Dekker writer guard + commit stat counters (32 cache-line-isolated stripes eliminate
    // cross-core LOCK XADD cache-line bouncing across the 5 gfxSubrender threads while preserving exact Dekker
    // drain semantics against teardown/re-carve/checking reconfiguration).
    static constexpr size_t kFrameCommitStripes = 32;
    struct alignas(64) FrameCommitStripe {
        mutable std::atomic<uint32_t> writers{0};
        std::atomic<uint64_t> prefix_bytes{0};
        std::atomic<uint64_t> prefix_calls{0};
        std::atomic<uint64_t> suffix_bytes{0};
        std::atomic<uint64_t> suffix_calls{0};
    };
    alignas(64) FrameCommitStripe frame_commit_stripes[kFrameCommitStripes]{};

    static uint32_t frame_commit_stripe_index() noexcept {
        static std::atomic<uint32_t> next_stripe{0};
        thread_local const uint32_t stripe =
            next_stripe.fetch_add(1u, std::memory_order_relaxed) & static_cast<uint32_t>(kFrameCommitStripes - 1u);
        return stripe;
    }
    uint32_t enter_frame_commit_writer() const noexcept {
        const uint32_t s = frame_commit_stripe_index();
        frame_commit_stripes[s].writers.fetch_add(1u, std::memory_order_seq_cst);
        return s;
    }
    void leave_frame_commit_writer(uint32_t stripe) const noexcept {
        frame_commit_stripes[stripe].writers.fetch_sub(1u, std::memory_order_release);
    }
    void drain_frame_commit_writers() const noexcept {
        for (size_t i = 0; i < kFrameCommitStripes; ++i) {
            while (frame_commit_stripes[i].writers.load(std::memory_order_seq_cst) != 0u)
                __builtin_ia32_pause();
        }
    }
    struct FrameCommitWriterGuard {
        const Impl& impl;
        uint32_t stripe = 0;
        bool active = true;
        explicit FrameCommitWriterGuard(const Impl& m) noexcept : impl(m), stripe(m.enter_frame_commit_writer()) {}
        ~FrameCommitWriterGuard() noexcept {
            if (active)
                impl.leave_frame_commit_writer(stripe);
        }
        void release() noexcept {
            if (active) {
                impl.leave_frame_commit_writer(stripe);
                active = false;
            }
        }
        FrameCommitWriterGuard(const FrameCommitWriterGuard&) = delete;
        FrameCommitWriterGuard& operator=(const FrameCommitWriterGuard&) = delete;
    };
    void add_frame_commit_prefix_stats(uint32_t stripe, uint64_t bytes) noexcept {
        frame_commit_stripes[stripe].prefix_bytes.fetch_add(bytes, std::memory_order_relaxed);
        frame_commit_stripes[stripe].prefix_calls.fetch_add(1u, std::memory_order_relaxed);
    }
    void add_frame_commit_suffix_stats(uint32_t stripe, uint64_t bytes) noexcept {
        frame_commit_stripes[stripe].suffix_bytes.fetch_add(bytes, std::memory_order_relaxed);
        frame_commit_stripes[stripe].suffix_calls.fetch_add(1u, std::memory_order_relaxed);
    }
    struct FrameCommitStatsTotals {
        uint64_t prefix_bytes = 0;
        uint64_t prefix_calls = 0;
        uint64_t suffix_bytes = 0;
        uint64_t suffix_calls = 0;
    };
    FrameCommitStatsTotals sum_frame_commit_stats_locked() const noexcept HOST_REQUIRES(state_mu) {
        FrameCommitStatsTotals t{frame_commit_prefix_bytes_retired, frame_commit_prefix_calls_retired,
                                 frame_commit_suffix_bytes_retired, frame_commit_suffix_calls_retired};
        for (const auto& s : frame_commit_stripes) {
            t.prefix_bytes += s.prefix_bytes.load(std::memory_order_relaxed);
            t.prefix_calls += s.prefix_calls.load(std::memory_order_relaxed);
            t.suffix_bytes += s.suffix_bytes.load(std::memory_order_relaxed);
            t.suffix_calls += s.suffix_calls.load(std::memory_order_relaxed);
        }
        return t;
    }
    void retire_frame_commit_stats_locked() noexcept HOST_REQUIRES(state_mu) {
        for (auto& s : frame_commit_stripes) {
            frame_commit_prefix_bytes_retired += s.prefix_bytes.exchange(0u, std::memory_order_relaxed);
            frame_commit_prefix_calls_retired += s.prefix_calls.exchange(0u, std::memory_order_relaxed);
            frame_commit_suffix_bytes_retired += s.suffix_bytes.exchange(0u, std::memory_order_relaxed);
            frame_commit_suffix_calls_retired += s.suffix_calls.exchange(0u, std::memory_order_relaxed);
        }
    }

    uint64_t frame_commit_prefix_bytes_retired HOST_GUARDED_BY(state_mu) = 0;
    uint64_t frame_commit_prefix_calls_retired HOST_GUARDED_BY(state_mu) = 0;
    uint64_t frame_commit_suffix_bytes_retired HOST_GUARDED_BY(state_mu) = 0;
    uint64_t frame_commit_suffix_calls_retired HOST_GUARDED_BY(state_mu) = 0;
    // Checking-mode FrameArena Range A prefix, Range D/E + Sub390 ring-wrap & Range E suffix verification (inert off).
    std::atomic<uint64_t> frame_prefix_commit_seq{0}; // seqlock (bumped before/after prefix twin memcpy when checking)
    std::atomic<uint32_t> frame_prefix_active_commits{0};
    std::atomic<uint64_t> frame_prefix_spot_checks{0};
    std::atomic<uint64_t> frame_prefix_spot_mismatches{0};
    std::atomic<uint64_t> frame_prefix_sample_counter{0};
    std::atomic<uint64_t> frame_prefix_sample_mask{63u};
    std::atomic<uint64_t> frame_prefix_sweep_cursor{0};
    std::atomic<bool> frame_prefix_commit_hook_armed{false};
    std::function<void()> frame_prefix_commit_hook_for_test;
    // Targeted memory watchpoint (GFX_MEM_WATCH): zero-overhead single relaxed atomic check when mem_watch_count == 0.
    static constexpr size_t kMemWatchKindCount = static_cast<size_t>(MemWatchKind::Count);
    static constexpr uint64_t kMemWatchDefaultBudgetPerKind = 256u;
    std::atomic<uint32_t> mem_watch_count{0};
    std::atomic<uint64_t> mem_watch_lo{UINT64_MAX};
    std::atomic<uint64_t> mem_watch_hi{0};
    MemWatchRange mem_watch_ranges[kMaxMemWatchRanges]{};
    std::atomic<uint64_t> mem_watch_hits[kMemWatchKindCount]{};
    std::atomic<uint64_t> mem_watch_suppressed[kMemWatchKindCount]{};
    std::atomic<uint64_t> mem_watch_budget_per_kind{kMemWatchDefaultBudgetPerKind};
    std::atomic<uint64_t> frame_suffix_commit_seq{0}; // monotonic commit counter (incremented after twin memcpy)
    std::atomic<uint32_t> frame_suffix_active_commits{0};
    std::atomic<uint64_t> frame_sub390_check_lo{0}, frame_sub390_check_hi{0};
    Sub390PrimaryPoolDesc frame_sub390_pools[kMaxSub390PrimaryPools]{};
    uint32_t frame_sub390_pool_bit_off[kMaxSub390PrimaryPools]{};
    std::unique_ptr<std::atomic<uint64_t>[]> frame_sub390_slot_published;
    uint32_t frame_sub390_slot_published_words = 0;
    struct Sub390PendingMismatch {
        uint32_t pool = UINT32_MAX;
        uint32_t slot = 0;
        uint64_t hash = 0;
        uint64_t sweep_epoch = 0;
    };
    static constexpr size_t kMaxSub390PendingMismatches = 32;
    Sub390PendingMismatch frame_sub390_pending_mm[kMaxSub390PendingMismatches]{};
    uint64_t frame_sub390_sweep_epoch = 0;
    std::atomic<uint32_t> frame_sub390_pool_count{0};
    Tier3SuffixRing frame_check_rings[kMaxFrameArenaCheckRings]{};
    std::atomic<uint32_t> frame_check_rings_active_mask{0};
    std::atomic<uint64_t> frame_check_rings_lo{0}, frame_check_rings_hi{0};
    std::atomic<uint64_t> frame_suffix_spot_checks{0};
    std::atomic<uint64_t> frame_suffix_spot_mismatches{0};
    std::atomic<uint64_t> frame_suffix_ring_wrap_checks{0};
    std::atomic<uint64_t> frame_suffix_ring_wrap_hazards{0};
    std::atomic<uint64_t> frame_suffix_ring_cross_reads{0};
    std::atomic<uint64_t> frame_sub390_sweep_checks{0};
    std::atomic<uint64_t> frame_sub390_sweep_mismatches{0};
    std::atomic<bool> frame_sub390_sweep_active{false};
    std::atomic<uint32_t> frame_sub390_sweep_pool_cursor{0};
    std::atomic<uint32_t> frame_sub390_sweep_slot_cursor{0};
    std::atomic<uint64_t> frame_suffix_fixed_hazard_checks{0};
    std::atomic<uint64_t> frame_suffix_fixed_hazards{0};
    std::atomic<uint64_t> frame_suffix_gpu_write_checks{0};
    std::atomic<uint64_t> frame_suffix_gpu_write_violations{0};
    // Bits 0..62 are exact fixed-reader VA spans; bit 63 is a conservative overflow envelope when all 63 are live.
    static constexpr size_t kMaxFrameSuffixFixedExactSlots = 63;
    static constexpr uint64_t kFrameSuffixFixedOverflowBit = 1ull << 63;
    FixedSuffixReaderSlot frame_suffix_fixed_readers[kMaxFrameSuffixFixedReaders]{};
    std::atomic<uint32_t> frame_suffix_fixed_reader_count{0};
    uint32_t frame_suffix_fixed_reader_cursor HOST_GUARDED_BY(frame_suffix_fixed_reader_mu) = 0;
    std::atomic<uint32_t> frame_suffix_fixed_overflow_pending{0};
    std::atomic<uint64_t> frame_suffix_fixed_overflow_lo{UINT64_MAX};
    std::atomic<uint64_t> frame_suffix_fixed_overflow_hi{0};
    std::atomic<uint64_t> frame_suffix_fixed_overflow_serial[kMaxFrameSuffixCheckQueues]{};
    std::atomic<uint64_t> frame_suffix_fixed_completed_cache[kMaxFrameSuffixCheckQueues]{};
    host::os::CheckedMutex frame_suffix_fixed_reader_mu;
    std::atomic<uint32_t> frame_suffix_ring_pending[kMaxFrameArenaCheckRings][kMaxFrameSuffixRingSlots]{};
    std::atomic<uint64_t> frame_suffix_ring_reader_serial[kMaxFrameArenaCheckRings][kMaxFrameSuffixRingSlots]
                                                         [kMaxFrameSuffixCheckQueues]{};
    std::atomic<uint64_t> frame_suffix_ring_checked_serial[kMaxFrameArenaCheckRings][kMaxFrameSuffixRingSlots]
                                                          [kMaxFrameSuffixCheckQueues]{};
    // Per ring: rotations seen and the current slot (gfxRangePool_RotateRings). Per slot: the ring's rotation count and
    // current slot when the slot's last reader was queued, which tell a reuse race from a cross-frame read
    // (ring_hazard_kind.h).
    std::atomic<uint64_t> frame_ring_rot_gen[kMaxFrameArenaCheckRings]{};
    std::atomic<uint32_t> frame_ring_cur_slot[kMaxFrameArenaCheckRings]{};
    std::atomic<uint64_t> frame_suffix_ring_reader_gen[kMaxFrameArenaCheckRings][kMaxFrameSuffixRingSlots]{};
    std::atomic<uint32_t> frame_suffix_ring_reader_cur[kMaxFrameArenaCheckRings][kMaxFrameSuffixRingSlots]{};
    mutable host::os::CheckedMutex frame_suffix_ring_reader_info_mu;
    mutable GpuMemory::FrameArenaRingReaderInfo
        frame_suffix_ring_reader_info[kMaxFrameArenaCheckRings][kMaxFrameSuffixRingSlots] HOST_GUARDED_BY(
            frame_suffix_ring_reader_info_mu){};
    // 1-slot GPU-scratch ring (Range D Pool 4) generation list.
    struct Pool4GenSlot {
        uint64_t gen = 0;
        uint32_t pending = 0;
        uint64_t reader_serial[kMaxFrameSuffixCheckQueues]{};
        uint64_t checked_serial[kMaxFrameSuffixCheckQueues]{};
    };
    std::atomic<uint64_t> pool4_rot_gen{1};
    std::vector<Pool4GenSlot> pool4_gens HOST_GUARDED_BY(pool4_gen_mu);
    host::os::CheckedMutex pool4_gen_mu;
    std::atomic<VkSemaphore> frame_suffix_reader_sems[kMaxFrameSuffixCheckQueues]{};
    std::atomic<uint32_t> frame_suffix_reader_sem_count{0};
    uint64_t pending_frame_suffix_va HOST_GUARDED_BY(state_mu) = 0;
    Tier3SuffixRing pending_frame_rings[kMaxFrameSuffixRings] HOST_GUARDED_BY(state_mu){};
    uint32_t pending_frame_ring_count HOST_GUARDED_BY(state_mu) = 0;
    bool commit_frame_arena_suffix_lockfree(uint64_t va, uint64_t bytes, uint64_t caller_pc) noexcept;
    void commit_frame_arena_suffix_synced(uint64_t va, uint64_t bytes) noexcept;
    void clear_frame_arena_commit_locked() noexcept HOST_REQUIRES(state_mu);
    void clear_frame_arena_checking_locked() noexcept HOST_REQUIRES(state_mu);
    void reset_frame_arena_fixed_reader_serials_locked() noexcept HOST_REQUIRES(frame_suffix_fixed_reader_mu);
    bool apply_frame_arena_suffix_locked(uint64_t suffix_va, bool from_live_vram) HOST_REQUIRES(state_mu);
    void install_frame_check_ring_locked(FrameArenaCheckRingId id, uint64_t base, uint64_t stride,
                                         uint32_t count) noexcept HOST_REQUIRES(state_mu);
    void sync_frame_check_rings_locked() noexcept HOST_REQUIRES(state_mu);
    void mark_sub390_slots_published(uint64_t lo, uint64_t hi) noexcept;
    void reset_pool4_gens_locked() noexcept HOST_REQUIRES(state_mu);
    bool check_frame_arena_ring_wrap_in_writer(uint32_t ring_idx, uint32_t slot_idx, uint64_t va, uint64_t bytes,
                                               uint64_t caller_pc) noexcept;
    void check_frame_arena_fixed_hazard_in_writer(uint64_t va, uint64_t bytes, uint64_t caller_pc) noexcept;
    void verify_frame_arena_prefix_span_impl(uint64_t va, uint64_t bytes, const char* op,
                                             bool filter_freelist_head) noexcept;
    bool mem_watch_overlaps_guest_locked_free(uint64_t va, uint64_t bytes, uint64_t& out_hit_va,
                                              uint64_t& out_hit_end) const noexcept;
    void emit_mem_watch_hit_impl(MemWatchKind kind, uint64_t va, uint64_t bytes, int32_t queue, uint64_t serial,
                                 uint32_t rec, const char* op, const char* pso, uint64_t caller_pc,
                                 const void* sample_ptr, bool allow_probe_guest) noexcept;
    static void frame_prefix_spot_check_cb(void* ctx, uint64_t guest_va, size_t bytes) noexcept;

    void unmark_placed_frames_locked(RegionState* rs, PlacedBuffer* pb, uint64_t lo, uint64_t hi)
        HOST_REQUIRES(state_mu);
    void try_place_ae_locked() HOST_REQUIRES(state_mu);
    void teardown_ae_placed_locked(RegionState* target, uint64_t drop_lo, uint64_t drop_hi) HOST_REQUIRES(state_mu);
    void drain_deferred_ae_unmaps_locked(bool force_all) HOST_REQUIRES(state_mu);
    void teardown_region_placements_locked(RegionState* rs, uint64_t lo, uint64_t hi, bool releasing,
                                           StateLock* lk = nullptr) HOST_REQUIRES(state_mu);
    std::function<void()> card_writes_hook_for_test HOST_GUARDED_BY(state_mu);
    // Exact per-frame storage-filled byte coverage within each 64 KiB frame (out-of-line in memory_diag.cpp).
    std::unordered_map<uint32_t, std::vector<FillInterval>> fill_cov_overflow HOST_GUARDED_BY(state_mu);
    void record_filled_span_locked(uint32_t f, uint32_t off, uint32_t len, uint32_t gen) HOST_REQUIRES(state_mu);
    void clear_filled_span_locked(uint32_t f, uint32_t off, uint32_t len, uint32_t gen) HOST_REQUIRES(state_mu);
    uint32_t filled_bytes_from_locked(uint32_t f, uint32_t off, uint32_t gen) const HOST_REQUIRES(state_mu);
    void clear_filled_coverage_locked(uint32_t f) HOST_REQUIRES(state_mu);
    void subtract_filled_span_locked(uint32_t f, uint32_t rlo, uint32_t rhi, uint32_t gen) HOST_REQUIRES(state_mu);
    uint64_t filled_run_locked(uint64_t va, uint64_t max_bytes, const std::function<bool(uint64_t)>& stop_at) const
        HOST_REQUIRES(state_mu);
    uint64_t filled_run_unlocked(uint64_t va, uint64_t max_bytes, const std::function<bool(uint64_t)>& stop_at) const;
    // ---- Exact-byte event publication and retirement
    LockFreeRetireQueue retire_queue;
    void drain_event_retirements_locked() HOST_REQUIRES(state_mu);

    // ---- vram_residency.cpp: Tier 1 VRAM pages/budget, reverse map, write guard, frame lifetime
    bool vram_evicting HOST_GUARDED_BY(state_mu) = false;
    static constexpr uint64_t kHeadroomTrigger = 256ull << 20, kHeadroomTarget = 512ull << 20;
    uint64_t reported_paged HOST_GUARDED_BY(state_mu) = 0;   // the paged-out bound last reported
    uint64_t reported_gtt_short HOST_GUARDED_BY(state_mu) = 0; // the amdgpu GTT shortfall last reported (steering only)
    uint64_t reported_over_ns HOST_GUARDED_BY(state_mu) = 0; // when over budget was last reported
    uint64_t sized_for HOST_GUARDED_BY(state_mu) = 0;        // the budget the page pool was sized for (0: not told)
    uint64_t reported_squeezed_ns HOST_GUARDED_BY(state_mu) = 0;
    uint64_t logged_pool HOST_GUARDED_BY(state_mu) = 0;    // the page-pool size memory.pool_steer last reported
    uint64_t logged_pool_ns HOST_GUARDED_BY(state_mu) = 0; // when
    std::atomic<uint64_t> host_memory_logged_ns{0}; // when metrics.gpu_memory was last written (host_memory_due)
    uint64_t post_trim_target_free_seq HOST_GUARDED_BY(state_mu) =
        0; // defer live-budget tighten until driver sample covers post-trim frees
    uint64_t post_trim_deadline_ns HOST_GUARDED_BY(state_mu) = 0;
    DynamicBudgetController live_budget_controller HOST_GUARDED_BY(state_mu);
    // Whether the session's video memory fit (memory_fit.h): memory.fit lines for the launcher's Setup Auto.
    MemoryFitTracker memory_fit HOST_GUARDED_BY(state_mu);
    void log_memory_fit_summary_locked(const char* when) HOST_REQUIRES(state_mu);
    mutable host::os::CheckedMutex live_budget_mu;
    DynamicBudgetStats live_budget_snapshot HOST_GUARDED_BY(live_budget_mu){};
    void publish_live_budget_stats_locked() HOST_REQUIRES(state_mu);
    void log_pool_steer_locked(const char* cause, uint64_t driver_usage, uint64_t driver_budget) HOST_REQUIRES(state_mu);
    LiveVramSample build_live_vram_sample_locked(const CardMemory::Ledger& l, uint64_t paged, bool pressure) const
        HOST_REQUIRES(state_mu);
    void tighten_live_budget_for_oom_locked(uint64_t deficit_bytes) HOST_REQUIRES(state_mu);
    void arm_post_trim_deferral_locked(uint64_t target_free_seq, uint64_t now) noexcept HOST_REQUIRES(state_mu);
    void watch_card_locked(StateLock& lk, const CardMemory::Ledger* pre_ledger = nullptr,
                           const CardMemory::Ledger* post_ledger = nullptr, bool already_released_empty = false,
                           uint64_t pre_release_free_seq = 0, bool already_trimmed_pressure = false)
        HOST_REQUIRES(state_mu);
    bool vram_budget_thresholds(uint64_t& trigger_bytes, uint64_t& target_bytes,
                                const CardMemory::HeapSample* heap_override = nullptr) const HOST_REQUIRES(state_mu);
    bool make_room_locked(StateLock* lk, uint64_t need_bytes, bool for_tier1_page = false,
                          uint64_t* out_freed_bytes = nullptr) HOST_REQUIRES(state_mu);
    void note_oom_retry_result_locked(uint64_t need_bytes, uint64_t freed_bytes, VkResult retry_result,
                                      bool for_tier1_page = false) HOST_REQUIRES(state_mu);
    void emit_vram_oom_diag_locked(const char* what, const char* outcome, uint64_t req_bytes, const char* reason,
                                   VkResult vk_result, uint64_t freed_bytes = 0) const HOST_REQUIRES(state_mu);
    void add_va(uint32_t f, uint64_t va) HOST_REQUIRES(state_mu);
    void remove_va(uint32_t f, uint64_t va) HOST_REQUIRES(state_mu);
    template <typename F> void each_va(uint32_t f, F fn) const HOST_REQUIRES(state_mu) {
        if (!primary_va[f])
            return;
        fn(primary_va[f]);
        if (frames[f].map_count <= 1 || extra_va.empty())
            return;
        auto [lo, hi] = extra_va.equal_range(f);
        for (auto it = lo; it != hi; ++it)
            fn(it->second);
    }
    void trace(const char* fmt, ...) __attribute__((format(printf, 2, 3)));
    // Options::reclaim_dead_pool_ram (dead_pool_reclaim.cpp).
    PoolFreeRing pool_free_ring;
    std::atomic<uint64_t> pool_free_dropped{0};
    std::atomic<uint64_t> dead_pool_live_tick{0};
    std::unordered_map<uint64_t, RecentArenaUnmap> pool_freed_offs HOST_GUARDED_BY(state_mu);    // freed, not unmapped
    std::unordered_map<uint64_t, RecentArenaUnmap> pool_recent_unmaps HOST_GUARDED_BY(state_mu); // unmapped, not freed
    std::deque<DeadPoolEntry> dead_pool_queue HOST_GUARDED_BY(state_mu);
    std::atomic<uint64_t> dead_pool_min_age_ns{2'000'000'000ull};
    std::function<void()>
        dead_pool_punch_hook HOST_GUARDED_BY(state_mu); // test hook invoked between Phase 1 unlock and fallocate()
    // Background dead-pool hole-punch worker (dead_pool_mu is a leaf lock).
    mutable host::os::CheckedMutex dead_pool_mu;
    std::condition_variable dead_pool_cv;
    std::condition_variable dead_pool_done_cv;
    os::JoinableThread dead_pool_thread HOST_GUARDED_BY(dead_pool_mu);
    bool dead_pool_running HOST_GUARDED_BY(dead_pool_mu) = false;
    bool dead_pool_stop HOST_GUARDED_BY(dead_pool_mu) = false;
    bool dead_pool_shutdown HOST_GUARDED_BY(dead_pool_mu) = false;
    bool dead_pool_wake HOST_GUARDED_BY(dead_pool_mu) = false;
    bool dead_pool_inflight HOST_GUARDED_BY(dead_pool_mu) = false;
    std::atomic<uint32_t> dead_pool_pid{0};
    std::atomic<uint64_t> dead_pool_queued_count{0};
    std::atomic<uint64_t> dead_pool_last_wake_ns{0};
    void start_dead_pool_worker();
    void stop_dead_pool_worker();
    void dead_pool_worker_loop();
    void schedule_dead_pool_reclaim_unlocked(bool force = false);
    void dead_pool_atfork_prepare();
    void dead_pool_atfork_parent();
    void dead_pool_atfork_child();
    void drain_pool_free_provenance_locked() HOST_REQUIRES(state_mu);
    void note_arena_page_released_locked(uint64_t arena_off, uint32_t f) HOST_REQUIRES(state_mu);
    void note_arena_page_mapped_locked(uint64_t arena_off) HOST_REQUIRES(state_mu);
    void note_frame_live_locked(uint32_t f) HOST_REQUIRES(state_mu);
    void mark_pool_freed_locked(uint32_t f) HOST_REQUIRES(state_mu);
    void clear_pool_freed_locked(uint32_t f) HOST_REQUIRES(state_mu);
    bool dead_pool_idle_locked(uint32_t f) const HOST_REQUIRES(state_mu);
    void maybe_queue_dead_pool_frame_locked(uint32_t f) HOST_REQUIRES(state_mu);
    bool take_aged_dead_pool_frames_locked(std::vector<DeadPoolEntry>& out) HOST_REQUIRES(state_mu);
    void reclaim_dead_pool_frames_unlocked(std::vector<DeadPoolEntry>& entries);
    void reclaim_aged_dead_pool_frames_unlocked();
    std::atomic<uint64_t> copy_back_pool_live_bytes_atomic{0};
    void frame_check_dead(uint32_t f) HOST_REQUIRES(state_mu);
    void unmap_page(RegionState* rs, uint64_t page, std::vector<GuardOp>& ops, bool releasing_region = false)
        HOST_REQUIRES(state_mu);
    bool append_reader_waits(std::vector<VkSemaphore>& wsem, std::vector<uint64_t>& wval,
                             std::vector<VkPipelineStageFlags>& wstage, VkPipelineStageFlags stage) const
        HOST_REQUIRES(state_mu);
    ReclaimPayloads* active_reclaim_payloads HOST_GUARDED_BY(state_mu) = nullptr;
    ReclaimPayloads pending_offlock_reclaim HOST_GUARDED_BY(state_mu); // drained off-lock
    std::atomic<bool> has_pending_offlock_reclaim{false};
    void queue_video_snapshot_drop_locked(std::shared_ptr<VideoPublishSnapshot> snap,
                                          std::vector<std::shared_ptr<VideoPublishSnapshot>>* out_dropped = nullptr)
        HOST_REQUIRES(state_mu);
    void drain_pending_offlock_reclaim_unlocked();
    void reclaim(ReclaimPayloads* out_offlock = nullptr, std::optional<uint64_t> done_override = std::nullopt,
                 const CardMemory::HeapSample* heap_override = nullptr,
                 const std::vector<std::pair<VkSemaphore, uint64_t>>* reader_done_override = nullptr)
        HOST_REQUIRES(state_mu);
    std::function<void()> delete_record(RegionState* rs);
    void retire(uint64_t value, std::function<void()> fn, uint64_t min_ticket = 0) HOST_REQUIRES(state_mu, upload_mu);
    void drain_faults(std::vector<GuardOp>& ops) HOST_REQUIRES(state_mu);
    void release_leases();
    void print_new_violations();

    // ---- Memory diagnostic telemetry (opt-in via Options::trace_memory_diag; zero overhead when off; memory_diag.cpp)
    std::atomic<bool> trace_memory_diag_atomic{false};
    RawViewBucket raw_view_by_class[static_cast<size_t>(RawViewClass::Count)] HOST_GUARDED_BY(state_mu){};
    RawViewBucket raw_view_by_caller[static_cast<size_t>(RawViewCaller::Count)] HOST_GUARDED_BY(state_mu){};
    RawViewClass classify_raw_view_frame_locked(uint32_t f) const noexcept HOST_REQUIRES(state_mu);
    void record_raw_view_upload_locked(uint32_t f, uint64_t bytes, RawViewCaller caller) noexcept
        HOST_REQUIRES(state_mu);
    MemoryDiagStats::VramPagesByOwner compute_vram_pages_by_owner_locked() const HOST_REQUIRES(state_mu);
    uint64_t filled_run_locked_timed(uint64_t va, uint64_t max_bytes,
                                     const std::function<bool(uint64_t)>& stop_at) const;
    mutable FlushListenerStat flush_listener_stats[static_cast<size_t>(FlushListenerId::Count)]{
        {"unmap"},
        {"change"},
        {"budget_trim"},
    };
    void record_flush_listener(FlushListenerId id, uint64_t cb_ns, uint64_t prep_ns = 0,
                               uint64_t items = 0) const noexcept;
};

// Checking-mode invariant verifier: emits mem_gpu_virtual_subpage if a GPU address into the streaming arena alias
// covers a 64 KiB page whose guest mem_arena_page_table entry is live CPU-only (op=1, bit 62 == 1 && bit 63 == 0).
void check_arena_gpu_virtual_subpage_cold(const RegionState* rs, uint64_t va, uint64_t length,
                                          const char* caller) noexcept;

} // namespace host::gfx::memory
