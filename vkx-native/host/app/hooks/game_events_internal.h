#pragma once
// Private shared state, lock-free tables, and internal helpers for the split game_events*.cpp modules.
// Keep private to native/host/app/src/; public API lives in game_events.h.

#include "game_events.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace host::app {

extern "C" {
extern const uint64_t* host_ge_placed_cpu_base_ptr;
extern const uint64_t* host_ge_placed_gpu_base_ptr;
}

// Internal cross-TU lifecycle helpers also forward-declared by runlog.cpp / test_game_events.cpp.
bool game_events_asset_trace_enabled() noexcept;

namespace ge {

// Wait-free bounded MPSC ring for stream.release_subpages diagnostic log records (S03).
// The guest callback pushes raw integers with zero formatting or locks; a consumer outside the guest lock drains and
// formats lines into `game_event_log`.
struct ReleaseLogRing {
    static constexpr size_t kCap = 256;
    static constexpr size_t kMask = kCap - 1;
    struct Entry {
        std::atomic<uint64_t> ready{0};
        uint64_t caller_pc = 0;
        uint64_t cpu_va = 0;
        uint64_t pages_4k = 0;
    };
    Entry slots[kCap];
    std::atomic<uint64_t> tail{0};
    std::atomic<uint64_t> head{0};
    std::atomic<uint64_t> dropped{0};

    void push(uint64_t caller_pc, uint64_t cpu_va, uint64_t pages_4k) noexcept {
        uint64_t pos = tail.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t cur_head = head.load(std::memory_order_acquire);
            if (pos - cur_head >= kCap) {
                dropped.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (tail.compare_exchange_weak(pos, pos + 1, std::memory_order_acq_rel, std::memory_order_relaxed))
                break;
        }
        Entry& e = slots[pos & kMask];
        e.caller_pc = caller_pc;
        e.cpu_va = cpu_va;
        e.pages_4k = pages_4k;
        e.ready.store(1, std::memory_order_release);
    }

    bool pending() const noexcept {
        return head.load(std::memory_order_relaxed) != tail.load(std::memory_order_acquire);
    }

    void reset() noexcept {
        for (Entry& e : slots)
            e.ready.store(0, std::memory_order_relaxed);
        tail.store(0, std::memory_order_relaxed);
        head.store(0, std::memory_order_relaxed);
        dropped.store(0, std::memory_order_relaxed);
    }
};

// Lock-free fixed-size open-addressed caller table. Runs on arbitrary guest threads including inside the guest
// page-pool lock (stream.release_subpages): zero mutexes, zero heap allocations, never blocks.
struct CallerTable {
    static constexpr size_t kSlots = 256;
    struct Slot {
        std::atomic<uint64_t> pc{0};
        std::atomic<uint64_t> calls{0};
        std::atomic<uint64_t> spans{0};
        std::atomic<uint64_t> bytes{0};
        std::atomic<uint64_t> full_fallback_calls{0};
        std::atomic<uint64_t> full_fallback_bytes{0};
    };
    Slot slots[kSlots];
    std::atomic<uint64_t> overflow_calls{0};
    std::atomic<uint64_t> overflow_spans{0};
    std::atomic<uint64_t> overflow_bytes{0};
    std::atomic<uint64_t> overflow_full_fallback_calls{0};
    std::atomic<uint64_t> overflow_full_fallback_bytes{0};

    void record(uint64_t pc, uint64_t spans, uint64_t bytes, bool full_fallback = false) noexcept {
        if (!pc)
            pc = 1; // keep 0 reserved as empty sentinel
        size_t idx = (pc * 0x9e3779b97f4a7c15ull) >> 56;
        for (size_t probe = 0; probe < kSlots; ++probe) {
            Slot& s = slots[(idx + probe) & (kSlots - 1)];
            uint64_t cur = s.pc.load(std::memory_order_acquire);
            if (cur == pc) {
                s.calls.fetch_add(1, std::memory_order_relaxed);
                s.spans.fetch_add(spans, std::memory_order_relaxed);
                s.bytes.fetch_add(bytes, std::memory_order_relaxed);
                if (full_fallback) {
                    s.full_fallback_calls.fetch_add(1, std::memory_order_relaxed);
                    s.full_fallback_bytes.fetch_add(bytes, std::memory_order_relaxed);
                }
                return;
            }
            if (cur == 0) {
                uint64_t expected = 0;
                if (s.pc.compare_exchange_strong(expected, pc, std::memory_order_acq_rel, std::memory_order_acquire) ||
                    expected == pc) {
                    s.calls.fetch_add(1, std::memory_order_relaxed);
                    s.spans.fetch_add(spans, std::memory_order_relaxed);
                    s.bytes.fetch_add(bytes, std::memory_order_relaxed);
                    if (full_fallback) {
                        s.full_fallback_calls.fetch_add(1, std::memory_order_relaxed);
                        s.full_fallback_bytes.fetch_add(bytes, std::memory_order_relaxed);
                    }
                    return;
                }
            }
        }
        overflow_calls.fetch_add(1, std::memory_order_relaxed);
        overflow_spans.fetch_add(spans, std::memory_order_relaxed);
        overflow_bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (full_fallback) {
            overflow_full_fallback_calls.fetch_add(1, std::memory_order_relaxed);
            overflow_full_fallback_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }
    }

    void reset() noexcept {
        for (Slot& s : slots) {
            s.pc.store(0, std::memory_order_relaxed);
            s.calls.store(0, std::memory_order_relaxed);
            s.spans.store(0, std::memory_order_relaxed);
            s.bytes.store(0, std::memory_order_relaxed);
            s.full_fallback_calls.store(0, std::memory_order_relaxed);
            s.full_fallback_bytes.store(0, std::memory_order_relaxed);
        }
        overflow_calls.store(0, std::memory_order_relaxed);
        overflow_spans.store(0, std::memory_order_relaxed);
        overflow_bytes.store(0, std::memory_order_relaxed);
        overflow_full_fallback_calls.store(0, std::memory_order_relaxed);
        overflow_full_fallback_bytes.store(0, std::memory_order_relaxed);
    }

    std::vector<GameEventCallerStat> snapshot() const {
        std::vector<GameEventCallerStat> out;
        for (const Slot& s : slots) {
            const uint64_t pc = s.pc.load(std::memory_order_acquire);
            const uint64_t calls = s.calls.load(std::memory_order_relaxed);
            if (pc && calls) {
                out.push_back({pc == 1 ? 0 : pc, calls, s.spans.load(std::memory_order_relaxed),
                               s.bytes.load(std::memory_order_relaxed),
                               s.full_fallback_calls.load(std::memory_order_relaxed),
                               s.full_fallback_bytes.load(std::memory_order_relaxed)});
            }
        }
        std::sort(out.begin(), out.end(), [](const GameEventCallerStat& a, const GameEventCallerStat& b) {
            return a.bytes != b.bytes ? a.bytes > b.bytes : a.calls > b.calls;
        });
        return out;
    }
};

// Checking-mode tracker for active non-read-only grcTexture_MapCpu records keyed by mapped CPU VA.
// Zero overhead when checking is off (single predicted-not-taken atomic load in unmap/on_frame; map patch is not
// applied at all when checking is off).
struct CpuMapTracker {
    static constexpr uint64_t kUnclosedWarnFrames = 2;

    struct ActiveEntry {
        uint64_t caller_pc = 0;
        uint64_t map_frame = 0;
    };
    struct CallerInfo {
        uint64_t maps = 0;
        uint64_t outstanding = 0;
        uint64_t max_age_frames = 0;
        bool warned = false;
    };

    std::atomic<bool> enabled{false};
    std::atomic<uint64_t> current_frame{0};
    std::atomic<uint64_t> active_count{0};
    mutable std::mutex mu;
    std::unordered_map<uint64_t, std::vector<ActiveEntry>> active;
    std::unordered_map<uint64_t, CallerInfo> callers;

    void on_map(uint64_t base_va, uint64_t caller_pc) noexcept {
        if (__builtin_expect(!enabled.load(std::memory_order_relaxed), 1) || !base_va)
            return;
        const uint64_t frame = current_frame.load(std::memory_order_acquire);
        std::lock_guard lk(mu);
        active[base_va].push_back({caller_pc, frame});
        CallerInfo& ci = callers[caller_pc];
        ++ci.maps;
        ++ci.outstanding;
        active_count.fetch_add(1, std::memory_order_release);
    }

    void on_unmap(uint64_t base_va) noexcept {
        if (__builtin_expect(!enabled.load(std::memory_order_relaxed), 1) || !base_va)
            return;
        if (active_count.load(std::memory_order_acquire) == 0)
            return;
        const uint64_t frame = current_frame.load(std::memory_order_acquire);
        std::lock_guard lk(mu);
        const auto it = active.find(base_va);
        if (it == active.end() || it->second.empty())
            return;
        const ActiveEntry e = it->second.front();
        it->second.erase(it->second.begin());
        if (it->second.empty())
            active.erase(it);
        const uint64_t age = frame > e.map_frame ? (frame - e.map_frame) : 0;
        if (const auto cit = callers.find(e.caller_pc); cit != callers.end()) {
            if (age > cit->second.max_age_frames)
                cit->second.max_age_frames = age;
            if (cit->second.outstanding > 0)
                --cit->second.outstanding;
        }
        active_count.fetch_sub(1, std::memory_order_release);
    }

    void on_frame(uint64_t frame) noexcept;
    void reset() noexcept;
    std::vector<CpuMapOutstandingStat> snapshot(uint64_t& out_total) const;
};

struct State {
    std::atomic<bool> placed_applied{false};
    std::atomic<bool> release_applied{false};
    std::atomic<bool> mip_applied{false};
    std::atomic<bool> writeback_applied{false};
    static constexpr uint32_t kSub390AllWritersMask = (1u << 2) - 1u;
    std::atomic<uint32_t> sub390_writers_mask{0};
    std::atomic<bool> sw_decode_multi_applied{false};
    std::atomic<bool> sw_decode_single_applied{false};
    std::atomic<bool> cpu_map_unmap_applied{false};
    std::atomic<bool> cpu_map_track_applied{false};
    std::atomic<bool> map_data_applied{false};
    std::atomic<bool> map_types_applied{false};
    std::atomic<bool> meta_data_applied{false};
    std::atomic<bool> small_slab_applied{false};

    std::atomic<uint64_t> placed_calls{0};
    std::atomic<uint64_t> placed_calls_with_phys{0};
    std::atomic<uint64_t> placed_phys_spans{0};
    std::atomic<uint64_t> placed_phys_bytes{0};
    std::atomic<uint64_t> placed_virt_spans{0};
    std::atomic<uint64_t> placed_virt_bytes{0};

    std::atomic<uint64_t> release_calls{0};
    std::atomic<uint64_t> release_pages_4k{0};
    std::atomic<uint64_t> release_bytes{0};

    std::atomic<uint64_t> mip_calls{0};
    std::atomic<uint64_t> mip_backing_swaps{0};
    std::atomic<uint64_t> mip_status_only{0};
    std::atomic<uint64_t> mip_bytes{0};
    std::atomic<uint64_t> mip_swap_bytes{0};
    std::atomic<uint64_t> mip_status_bytes{0};

    std::atomic<uint64_t> writeback_calls{0};
    std::atomic<uint64_t> writeback_zero_size{0};
    std::atomic<uint64_t> writeback_bytes{0};

    std::atomic<uint64_t> sw_decode_calls{0};
    std::atomic<uint64_t> sw_decode_bytes{0};

    std::atomic<uint64_t> cpu_map_unmap_calls{0};
    std::atomic<uint64_t> cpu_map_unmap_bytes{0};
    std::atomic<uint64_t> cpu_map_unmap_full_fallback_calls{0};
    std::atomic<uint64_t> cpu_map_unmap_full_fallback_bytes{0};
    std::atomic<uint64_t> cpu_map_unmap_non_arena_skipped{0};

    std::atomic<uint64_t> map_data_held{0};       // placed_chunks calls whose spans waited for the fixups
    std::atomic<uint64_t> map_data_late_flush{0}; // held spans flushed by the next placed_chunks (fixups not reached)
    std::atomic<uint64_t> small_slab_calls{0};
    std::atomic<uint64_t> small_slab_bytes{0};

    std::atomic<void*> sink_ctx{nullptr};
    std::atomic<void (*)(void*, const GameEventSpan*, size_t, host::gfx::memory::EventTrackPolicy, const char*,
                         uint64_t, uint64_t) noexcept>
        sink_placed{nullptr};
    std::atomic<void (*)(void*, const GameEventSpan*, size_t, const char*, uint64_t, uint64_t) noexcept> sink_virtual{
        nullptr};
    std::atomic<void (*)(void*, uint64_t, uint64_t, uint64_t, uint64_t) noexcept> sink_writeback{nullptr};
    std::atomic<bool> sink_writeback_needs_seq{true};
    std::atomic<decltype(GameEventSink::commit_frame_arena_spans)> sink_commit_frame_arena_spans{nullptr};
    std::atomic<void (*)(void*, uint64_t, uint64_t, uint64_t) noexcept> sink_retire{nullptr};
    std::atomic<void (*)(void*, uint64_t, uint64_t, uint64_t, uint64_t) noexcept> sink_observe_release_gpu{nullptr};
    std::atomic<decltype(GameEventSink::free_mip_block)> sink_free_mip_block{nullptr};
    std::atomic<decltype(GameEventSink::pool_free)> sink_pool_free{nullptr};
    std::atomic<decltype(GameEventSink::place_arena_chunk)> sink_place_arena_chunk{nullptr};
    std::atomic<decltype(GameEventSink::pool0_alloc)> sink_pool0_alloc{nullptr};
    std::atomic<decltype(GameEventSink::pool0_free)> sink_pool0_free{nullptr};
    std::atomic<decltype(GameEventSink::host_heap_contains)> sink_host_heap_contains{nullptr};
    std::atomic<uint64_t> pool0_get_pool{0};
    std::atomic<uint64_t> pool0_free_via_vtable{0};
    std::atomic<uint64_t> pool_free_calls{0}, pool_free_bytes{0};
    std::atomic<void (*)(void*, uint64_t, uint64_t, uint64_t, uint8_t, uint8_t) noexcept> sink_observe_mip_residency{
        nullptr};
    std::atomic<decltype(GameEventSink::observe_mip_residency_tex)> sink_observe_mip_residency_tex{nullptr};
    std::atomic<decltype(GameEventSink::observe_range_e_layout)> sink_observe_range_e_layout{nullptr};
    std::atomic<decltype(GameEventSink::allocate_direct_frame_arena_suffix)> sink_allocate_direct_frame_arena_suffix{
        nullptr};
    std::atomic<decltype(GameEventSink::observe_sub390_layout)> sink_observe_sub390_layout{nullptr};
    std::atomic<decltype(GameEventSink::observe_frame_arena_check_ring)> sink_observe_frame_arena_check_ring{nullptr};
    std::atomic<decltype(GameEventSink::observe_frame_arena_ring_rotate)> sink_observe_frame_arena_ring_rotate{nullptr};
    std::atomic<decltype(GameEventSink::note_persistent_desc_free)> sink_note_persistent_desc_free{nullptr};

    CallerTable placed_callers;
    CallerTable release_callers;
    CallerTable writeback_callers;
    CallerTable sw_decode_callers;
    CallerTable cpu_map_unmap_callers;
    CpuMapTracker cpu_map_tracker;

    std::atomic<GameEventLogFn> logger{nullptr};
    std::atomic<uint64_t> log_limit{0};
    std::atomic<bool> log_env_read{false};
    std::atomic<uint64_t> log_count_placed{0};
    std::atomic<uint64_t> log_count_release{0};
    std::atomic<uint64_t> log_count_mip{0};
    std::atomic<uint64_t> log_count_writeback{0};
    std::atomic<uint64_t> log_count_sw_decode{0};
    std::atomic<uint64_t> log_count_cpu_map_unmap{0};

    ReleaseLogRing release_logs;
    std::mutex release_log_drain_mu;

    // Shared CLOCK_MONOTONIC origin (seeded by runlog_init; lazily initialized in standalone tests).
    std::atomic<uint64_t> clock_t0_ns{0};

    // Opt-in asset-offset tracing (VKX_TRACE_ASSET_OFFSETS): 0 = unread, 1 = disabled, 2 = enabled.
    // Env var accepts comma-separated hex file offsets, with optional relative witness probe syntax:
    //   `offset` or `offset+probe` (e.g. `0x12340000+0x1000, 56780000`).
    static constexpr size_t kMaxWatchedOffsets = 64;
    static constexpr size_t kAssetWatchCap = 64;
    struct WatchedAssetOffset {
        uint64_t file_offset = 0;
        uint64_t probe_offset = 0;
        bool has_probe = false;
    };
    struct AssetWatchEntry {
        uint64_t dest_va = 0;
        uint64_t dest_size = 0;
        uint64_t file_offset = 0;
        uint64_t probe_offset = 0;
        bool has_probe = false;
        uint64_t enqueue_us = 0;
        uint64_t gen = 0;
    };
    std::atomic<int> asset_trace_state{0};
    std::atomic<size_t> asset_watched_count{0};
    WatchedAssetOffset asset_watched_offsets[kMaxWatchedOffsets]{};
    std::mutex asset_trace_mu;
    std::atomic<uint64_t> asset_watch_seq{0};
    AssetWatchEntry asset_watch_ring[kAssetWatchCap]{};
};

// Guest placement map layout (0x1450f75c0):
//   +0x00 uint8_t virtual_count (V)
//   +0x01 uint8_t physical_count (P)
//   +0x10 ChunkEntry entries[V + P], each 24 bytes: { uint64_t src_base, uint64_t placed_va, uint64_t bytes }
struct GuestChunkEntry {
    uint64_t src_base;
    uint64_t placed_va;
    uint64_t bytes;
};

struct PlacedCaller {
    uint32_t rva;
    uint8_t before[12];
    host::gfx::memory::EventTrackPolicy policy;
    const char* family;
    bool require_map_data_fixup = false;       // promote kKeep -> kUntrack once stream.map_data_post_fixup is bound
    bool skip_bvh_rehydrate_host_only = false; // promote kKeep -> HostOnly only when skip_sw_bvh_rehydrate is enabled
};

enum class PostFixupKind : uint8_t {
    None = 0,
    MapData = 1,
    MapTypes = 2,
    MetaData = 3,
};

struct HeldPlaced {
    bool pending = false;
    PostFixupKind kind = PostFixupKind::None;
    uint32_t n = 0;
    uint64_t caller_pc = 0;
    PlacedCallerClass cls;
    GameEventSpan spans[256];
};

enum class ArenaVaDir : uint8_t { CpuToGpu, GpuToCpu };

extern State g_state;
extern std::atomic<bool> g_checking_mode;
extern std::atomic<bool> g_skip_sw_bvh_rehydrate;
extern std::atomic<uint64_t> g_direct_suffix_wb_va;
extern std::atomic<uint64_t> g_direct_suffix_wb_size;

inline State& state() noexcept {
    return g_state;
}

uint64_t elapsed_us() noexcept;
uint64_t event_log_limit() noexcept;
size_t placed_caller_count() noexcept;

inline bool want_log(std::atomic<uint64_t>& counter) noexcept {
    const uint64_t lim = event_log_limit();
    if (!lim)
        return false;
    if (lim == UINT64_MAX)
        return true;
    return counter.fetch_add(1, std::memory_order_relaxed) < lim;
}

// Wait-free variant for stream.release_subpages (never takes the configuration's lock under the guest page-pool lock).
inline bool want_release_log_lockfree() noexcept {
    if (!g_state.log_env_read.load(std::memory_order_acquire))
        return false;
    const uint64_t lim = g_state.log_limit.load(std::memory_order_relaxed);
    if (!lim)
        return false;
    if (lim == UINT64_MAX)
        return true;
    return g_state.log_count_release.fetch_add(1, std::memory_order_relaxed) < lim;
}

void trace_placed_chunks_asset_matches(const GameEventSpan* virt_spans, uint32_t n_virt,
                                       const GameEventSpan* phys_spans, uint32_t n_phys, uint64_t return_pc,
                                       uint32_t v_count, uint32_t p_count, uint64_t phys_bytes,
                                       uint64_t now_us) noexcept;

void writeback_tls_reset_stats() noexcept;
void writeback_tls_merge_stats(GameEventStats& s);
void reset_direct_suffix_state() noexcept;

// Shared wait-free streaming-arena VA translator using the bound arena base globals:
//   - CpuToGpu: when `strict` is true (stream.release_subpages), returns 0 if unbound or `va < cbase`; when false
//     (stream.mip_residency), leaves already-GPU addresses untouched and translates CPU-range ones.
//   - GpuToCpu: requires `expected_src_base != 0` and `src_size != 0`, validates `[expected_src_base, +src_size)` and
//     `gbase == expected_src_base`, and returns 0 on mismatch or overflow.
inline uint64_t translate_arena_va_lockfree(uint64_t va, ArenaVaDir dir, bool strict, uint64_t expected_src_base = 0,
                                            uint64_t src_size = 0) noexcept {
    if (!va)
        return 0;
    const uint64_t fallback = (dir == ArenaVaDir::CpuToGpu && !strict) ? va : 0;
    const uint64_t* cptr = host_ge_placed_cpu_base_ptr;
    const uint64_t* gptr = host_ge_placed_gpu_base_ptr;
    if (!cptr || !gptr)
        return fallback;
    const uint64_t cbase = __atomic_load_n(cptr, __ATOMIC_RELAXED);
    const uint64_t gbase = __atomic_load_n(gptr, __ATOMIC_RELAXED);
    if (!cbase || !gbase)
        return fallback;
    if (dir == ArenaVaDir::GpuToCpu) {
        if (!expected_src_base || !src_size || gbase != expected_src_base)
            return 0;
        if (va < expected_src_base || (va - expected_src_base) >= src_size)
            return 0;
        const uint64_t off = va - gbase;
        return off <= UINT64_MAX - cbase ? (cbase + off) : 0;
    }
    if (cbase == gbase)
        return va;
    if (strict) {
        if (va < cbase)
            return 0;
        const uint64_t off = va - cbase;
        return off <= UINT64_MAX - gbase ? (gbase + off) : 0;
    }
    const bool in_cpu = (cbase < gbase) ? (va >= cbase && va < gbase) : (va >= cbase);
    if (!in_cpu)
        return va;
    const uint64_t off = va - cbase;
    return off <= UINT64_MAX - gbase ? (gbase + off) : 0;
}

} // namespace ge
} // namespace host::app
