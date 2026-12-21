// Host-owned slot 2 resource heap allocator (slot2_demand.h).

#include "slot2_demand.h"

#include "diag/diag.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using GuestGetPoolFn = void*(__attribute__((ms_abi)) *)(uint8_t allocator_idx, uint8_t pool_idx);
using GuestPoolAllocFn = void*(__attribute__((ms_abi)) *)(void* pool, uint64_t size, uint64_t align);
using GuestPoolFreeSlotFn = void(__attribute__((ms_abi)) *)(void* pool, void* ptr);
using GuestAllocThunkFn = void*(__attribute__((ms_abi)) *)(uint64_t size, uint64_t align);
using GuestPool2CtorFn = void*(__attribute__((ms_abi)) *)(void* self, uint64_t capacity, uint64_t base,
                                                          uint32_t record_count, void* records);
using GuestFreeOutputFn = void(__attribute__((ms_abi)) *)(uint64_t va);
using GuestIsRegisteredFn = uint8_t(__attribute__((ms_abi)) *)(void* alloc);
using GuestUnregisterFn = void(__attribute__((ms_abi)) *)(void* alloc);
using GuestDeletingDtorFn = void*(__attribute__((ms_abi)) *)(void* self, uint32_t delete_flag);
using GuestPipelineCacheAllocFn = uint64_t(__attribute__((ms_abi)) *)(uint64_t size, uint64_t align);
using GuestAllocResourceMemFn = uint64_t(__attribute__((ms_abi)) *)(uint8_t mem_kind, uint8_t pool_selector,
                                                                    uint64_t size, uint64_t align);

constexpr uint64_t kChunk = host::app::kSlot2DemandChunkBytes;

// Guest sysMemPool2Allocator layout (0x145b1a7d0, size 0xa0):
//   +0x20: base (uint64_t)
//   +0x30: capacity (uint64_t)
//   +0x38: extents (sysMemExtentAllocator, 0x60 B):
//     +0x58 (extents+0x20): allocated_bytes — read by unhooked slot 12 GetMemoryUsed (0x1450e4f70)
//     +0x60 (extents+0x28): end_offset      — slot 14 GetMemoryAvailable (0x14078aff0) returns [self+0x60]-[self+0x58]
//     +0x70 (extents+0x38): high_bytes      — mirrored for diagnostics
// Unhooked slot 6 AssertHasSpareRecords (0x14221a690) reads spare_head (+0x4c) and records (+0x40), which we never
// touch so sysMemExtentAllocator_Init's initial spare list stays intact forever.
constexpr uint64_t kBase = 0x20;
constexpr uint64_t kCapacity = 0x30;
constexpr uint64_t kState = 0x38;
constexpr uint64_t kAllocatedBytes = kState + 0x20;
constexpr uint64_t kEndOffset = kState + 0x28;
constexpr uint64_t kHighBytes = kState + 0x38;

struct Game {
    // grcGpuHeap_CreatePool2Subheap (0x145b1a6e0) globals and callees:
    uint64_t* current_bytes = nullptr;    // g_GfxPool2SubheapCurrentBytes (0x14a943970)
    uint64_t* subheap_carve_va = nullptr; // g_GfxPool2SubheapCarve (0x1475a47e8)
    void** subheap = nullptr;             // gfx_pool2_subheap (0x148420808)
    void** subheap_records = nullptr;     // g_GfxPool2SubheapRecords (0x1475a47f0)
    GuestGetPoolFn get_pool = nullptr;
    GuestPoolAllocFn pool_alloc = nullptr;
    GuestAllocThunkFn alloc_thunk = nullptr;
    GuestPool2CtorFn subheap_ctor = nullptr;
    GuestFreeOutputFn free_output = nullptr;
    GuestIsRegisteredFn is_registered = nullptr;
    GuestUnregisterFn unregister = nullptr;
    // CPU-only call-site stub targets:
    GuestPipelineCacheAllocFn pipeline_cache_alloc = nullptr;
    GuestAllocResourceMemFn alloc_resource_mem = nullptr;
    GuestPipelineCacheAllocFn shadow_alias_alloc = nullptr;
} g_game;

enum class ChunkKind : uint8_t {
    Free,
    GpuSmall,
    CpuOnlySmall,
    LargeGpu,
    LargeCpu,
    Carve,
};

struct FreeExtent {
    uint64_t off = 0;
    uint64_t len = 0;
};

struct Chunk {
    ChunkKind kind = ChunkKind::Free;
    bool suballocated = false; // true for root CpuOnlySmall (publish/invalidate_cpu_only_sub)
    uint32_t live_count = 0;   // live allocations in this small chunk (low + permanent high)
    uint32_t span_chunks = 0;  // span length in chunks on the first chunk of a LargeGpu/LargeCpu/Carve span
    uint64_t commit_bytes = 0; // exact backing bytes passed to commit / commit_cpu_only
    uint64_t max_free = 0;     // max FreeExtent::len in free_extents (for O(1) skip & largest_free)
    std::vector<FreeExtent> free_extents;
};

enum class AllocKind : uint8_t { Small, Large, Carve };

struct LiveAlloc {
    uint64_t bytes = 0;       // exact arena bytes consumed (returned by GetSize for non-permanent allocs)
    uint32_t chunk_begin = 0; // first chunk index (chunked mode)
    uint32_t chunk_count = 0; // chunk count (chunked mode: 1 for Small, >=1 for Large/Carve)
    AllocKind kind = AllocKind::Small;
    bool permanent = false; // from slot2_alloc_high: ignored by slot2_free, released only on subheap teardown
    bool cpu_only = false;  // backed by CPU-only RAM (zero VRAM)
    bool cpu_sub = false;   // root CpuOnlySmall (uses publish/invalidate_cpu_only_sub)
};

uint64_t align_up(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1) & ~(a - 1);
}

uint64_t read_guest_u64(const void* self, uint64_t off) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, static_cast<const uint8_t*>(self) + off, sizeof(v));
    return v;
}

void store_guest_u64(void* self, uint64_t off, uint64_t v) noexcept {
    static_assert(std::atomic_ref<uint64_t>::is_always_lock_free);
    std::atomic_ref<uint64_t>(*reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(self) + off))
        .store(v, std::memory_order_release);
}

void recompute_max_free(const std::vector<FreeExtent>& exts, uint64_t& max_free) noexcept {
    uint64_t m = 0;
    for (const FreeExtent& e : exts)
        if (e.len > m)
            m = e.len;
    max_free = m;
}

void take_extent(std::vector<FreeExtent>& exts, size_t idx, uint64_t at, uint64_t consumed,
                 uint64_t* max_free) noexcept {
    const uint64_t f_off = exts[idx].off;
    const uint64_t f_len = exts[idx].len;
    const uint64_t f_end = f_off + f_len;
    const uint64_t a_end = at + consumed;
    const bool has_left = at > f_off;
    const bool has_right = a_end < f_end;
    if (has_left && has_right) {
        exts[idx] = {f_off, at - f_off};
        exts.insert(exts.begin() + ptrdiff_t(idx + 1), {a_end, f_end - a_end});
    } else if (has_left) {
        exts[idx] = {f_off, at - f_off};
    } else if (has_right) {
        exts[idx] = {a_end, f_end - a_end};
    } else {
        exts.erase(exts.begin() + ptrdiff_t(idx));
    }
    if (max_free && f_len == *max_free)
        recompute_max_free(exts, *max_free);
}

void return_extent(std::vector<FreeExtent>& exts, uint64_t off, uint64_t len, uint64_t* max_free) {
    auto pos = std::lower_bound(exts.begin(), exts.end(), off,
                                [](const FreeExtent& e, uint64_t target) { return e.off < target; });
    auto cur = exts.insert(pos, {off, len});
    if (cur != exts.begin()) {
        auto prev = std::prev(cur);
        if (prev->off + prev->len == cur->off) {
            prev->len += cur->len;
            cur = exts.erase(cur);
            cur = prev;
        }
    }
    if (std::next(cur) != exts.end()) {
        auto next = std::next(cur);
        if (cur->off + cur->len == next->off) {
            cur->len += next->len;
            exts.erase(next);
        }
    }
    if (max_free && cur->len > *max_free)
        *max_free = cur->len;
}

struct Slot2Arena {
    void* self = nullptr;
    uint64_t base = 0;
    uint64_t capacity = 0;
    bool is_root = false;
    bool chunked = false;
    uint64_t low_allocated_bytes = 0;
    uint64_t high_allocated_bytes = 0;
    uint64_t largest_free_cache = 0;
    bool largest_free_dirty = true;
    std::vector<Chunk> chunks;         // used when chunked == true
    std::vector<FreeExtent> flat_free; // used when chunked == false
    std::unordered_map<uint64_t, LiveAlloc> live;

    uint64_t chunk_len(uint32_t ci) const noexcept {
        const uint64_t off = uint64_t(ci) * kChunk;
        return std::min(kChunk, capacity - off);
    }

    // Mirror exact used/available bounds into guest sysMemExtentAllocator (+0x58 / +0x60).
    // Conservation invariant: low_allocated_bytes + high_allocated_bytes + total_free_bytes == capacity, so:
    //   end_offset = capacity - high_allocated_bytes >= low_allocated_bytes, and
    //   GetMemoryAvailable = end_offset - low_allocated_bytes == total_free_bytes >= largest_free.
    // Whenever largest_free > 0, GetMemoryAvailable >= largest_free > 0, so GetFragmentationPercent (0x14078afa0)
    // can never divide by zero. Each mutation updates only one of low_allocated_bytes or high_allocated_bytes, so a
    // concurrent lock-free reader of +0x58/+0x60 observes a consistent pre- or post-mutation pair.
    void sync_guest_fields() const noexcept {
        const uint64_t end_off = capacity >= high_allocated_bytes ? capacity - high_allocated_bytes : 0;
        const uint64_t used = std::min(low_allocated_bytes, end_off);
        store_guest_u64(self, kEndOffset, end_off);
        store_guest_u64(self, kAllocatedBytes, used);
        store_guest_u64(self, kHighBytes, high_allocated_bytes);
    }

    uint64_t largest_free(bool bvh_subheap_cpu_only) noexcept {
        if (!largest_free_dirty)
            return largest_free_cache;
        uint64_t best = 0;
        if (!chunked) {
            for (const FreeExtent& e : flat_free)
                if (e.len > best)
                    best = e.len;
        } else {
            const ChunkKind match_kind =
                (!is_root && bvh_subheap_cpu_only) ? ChunkKind::CpuOnlySmall : ChunkKind::GpuSmall;
            uint64_t run_bytes = 0;
            for (uint32_t ci = 0; ci < chunks.size(); ++ci) {
                const Chunk& ck = chunks[ci];
                if (ck.kind == ChunkKind::Free) {
                    run_bytes += chunk_len(ci);
                    if (run_bytes > best)
                        best = run_bytes;
                } else {
                    run_bytes = 0;
                    if (ck.kind == match_kind && ck.max_free > best)
                        best = ck.max_free;
                }
            }
        }
        largest_free_cache = best;
        largest_free_dirty = false;
        return best;
    }
};

struct State {
    std::mutex mu; // g_MemPool2Lock is taken only by our 5 hooked vtable slots, so g.mu gives full mutual exclusion
    host::app::Slot2DemandBacking backing;
    int heap = 0; // 0: not asked yet; 1: demand-backed [base, base + bytes); -1: non-demand (unchunked Slot2Arena)
    uint64_t base = 0;
    uint64_t bytes = 0;
    void* root = nullptr; // mem_pool2_allocator
    std::unordered_map<void*, Slot2Arena> arenas;
    std::map<uint64_t, uint64_t> carves; // live root carves: va -> span_bytes
    host::app::Slot2DemandStats st;
} g;

thread_local bool t_pipeline_cache = false;   // inside gfxPipelineCache_Load+0xdf3
thread_local bool t_texture_cpu_only = false; // inside grcTexture_CreateWithMemory / shadow depth alias family allocs

[[noreturn]] __attribute__((format(printf, 1, 2))) void slot2_stop(const char* fmt, ...) {
    char reason[600], quoted[700];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(reason, sizeof reason, fmt, ap);
    va_end(ap);
    DIAG_STOP(host_stop, 134, "component=slot2_demand text=%s", diag::quote(quoted, sizeof quoted, reason));
}

// Under g.mu: whether the heap is demand-backed (asked once: the heap is created before its allocator is built).
bool demand_heap() {
    if (g.heap == 0) {
        if (!g.backing.heap)
            slot2_stop("the slot-2 allocator ran before the demand-backed heap's backing was set");
        uint64_t base = 0, bytes = 0;
        g.heap = g.backing.heap(g.backing.ctx, &base, &bytes) ? 1 : -1;
        if (g.heap == 1) {
            if (!bytes || base % 0x10000)
                slot2_stop("demand-backed heap 0x%llx (+0x%llx) is not 64 KiB pages",
                           static_cast<unsigned long long>(base), static_cast<unsigned long long>(bytes));
            g.base = base;
            g.bytes = bytes;
        }
    }
    return g.heap == 1;
}

uint64_t global_chunk_commit_bytes(uint64_t va, uint32_t chunk_count) noexcept {
    const uint64_t end = std::min(g.base + g.bytes, va + uint64_t(chunk_count) * kChunk);
    return end > va ? end - va : 0;
}

bool commit(uint64_t va, uint64_t bytes, bool is_cpu_only, bool suballocated = false) {
    if (is_cpu_only && g.backing.commit_cpu_only) {
        if (!g.backing.commit_cpu_only(g.backing.ctx, va, bytes, suballocated))
            return false;
        g.st.cpu_only_live_bytes += bytes;
        g.st.cpu_only_peak_bytes = std::max(g.st.cpu_only_peak_bytes, g.st.cpu_only_live_bytes);
        return true;
    }
    return g.backing.commit(g.backing.ctx, va, bytes);
}

void release(uint64_t va, uint64_t bytes, bool is_cpu_only) {
    if (is_cpu_only && g.backing.release_cpu_only) {
        g.backing.release_cpu_only(g.backing.ctx, va);
        g.st.cpu_only_live_bytes = g.st.cpu_only_live_bytes >= bytes ? g.st.cpu_only_live_bytes - bytes : 0;
    } else {
        g.backing.release(g.backing.ctx, va);
    }
}

void release_arena_backing(Slot2Arena& a) {
    if (!a.chunked)
        return;
    for (uint32_t c = 0; c < a.chunks.size();) {
        const Chunk& ck = a.chunks[c];
        if (ck.kind == ChunkKind::GpuSmall || ck.kind == ChunkKind::CpuOnlySmall) {
            release(a.base + uint64_t(c) * kChunk, ck.commit_bytes, ck.kind == ChunkKind::CpuOnlySmall);
            ++c;
        } else if (ck.kind == ChunkKind::LargeGpu || ck.kind == ChunkKind::LargeCpu) {
            const uint32_t n = ck.span_chunks ? ck.span_chunks : 1u;
            release(a.base + uint64_t(c) * kChunk, ck.commit_bytes, ck.kind == ChunkKind::LargeCpu);
            c += n;
        } else {
            ++c;
        }
    }
}

// Release and erase any non-root Slot2Arena lying inside [carve_va, carve_va + carve_bytes).
// Returns total live sub-heap allocations that were torn down.
size_t teardown_sub_arenas_in_range(uint64_t carve_va, uint64_t carve_bytes) {
    size_t sub_allocs = 0;
    for (auto it = g.arenas.begin(); it != g.arenas.end();) {
        Slot2Arena& a = it->second;
        if (!a.is_root && a.base >= carve_va && a.base < carve_va + carve_bytes) {
            sub_allocs += a.live.size();
            release_arena_backing(a);
            it = g.arenas.erase(it);
        } else {
            ++it;
        }
    }
    return sub_allocs;
}

void teardown_sub_arena_by_ptr(void* self) {
    std::lock_guard lk(g.mu);
    const auto it = g.arenas.find(self);
    if (it != g.arenas.end() && !it->second.is_root) {
        release_arena_backing(it->second);
        g.arenas.erase(it);
    }
}

// Lazily look up or initialize the Slot2Arena owning guest allocator `self`.
Slot2Arena& get_or_init_arena(void* self, bool demand) {
    const uint64_t ibase = read_guest_u64(self, kBase);
    const uint64_t icap = read_guest_u64(self, kCapacity);

    if (const auto it = g.arenas.find(self); it != g.arenas.end()) {
        Slot2Arena& a = it->second;
        if (a.is_root) {
            if ((demand && ibase != g.base) || a.base != ibase || a.capacity != icap)
                slot2_stop("the slot-2 heap's allocator moved to 0x%llx (+0x%llx, expected 0x%llx +0x%llx)",
                           static_cast<unsigned long long>(ibase), static_cast<unsigned long long>(icap),
                           static_cast<unsigned long long>(a.base), static_cast<unsigned long long>(a.capacity));
            return a;
        }
        if (a.base == ibase && a.capacity == icap && a.chunked == demand)
            return a;
        if (!a.live.empty())
            slot2_stop(
                "slot-2 sub-allocator %p moved from 0x%llx (+0x%llx) to 0x%llx (+0x%llx) with %zu live allocations",
                self, static_cast<unsigned long long>(a.base), static_cast<unsigned long long>(a.capacity),
                static_cast<unsigned long long>(ibase), static_cast<unsigned long long>(icap), a.live.size());
        // Empty non-root sub-allocator reconstructed in-place at the same address with a different carve range.
        release_arena_backing(a);
        g.arenas.erase(it);
    }

    bool root = false;
    if (demand) {
        if (!g.root && ibase == g.base)
            g.root = self;
        if (self == g.root) {
            if (ibase != g.base)
                slot2_stop("the slot-2 heap's allocator moved to 0x%llx (heap 0x%llx)",
                           static_cast<unsigned long long>(ibase), static_cast<unsigned long long>(g.base));
            if (icap > g.bytes)
                slot2_stop("the slot-2 heap's capacity 0x%llx exceeds demand heap 0x%llx",
                           static_cast<unsigned long long>(icap), static_cast<unsigned long long>(g.bytes));
            root = true;
        } else {
            const auto cit = g.carves.upper_bound(ibase);
            if (cit == g.carves.begin() || ibase >= std::prev(cit)->first + std::prev(cit)->second)
                slot2_stop("slot-2 allocator %p with base 0x%llx is neither the heap's (0x%llx) nor on a carve from it",
                           self, static_cast<unsigned long long>(ibase), static_cast<unsigned long long>(g.base));
            const auto [cva, cbytes] = *std::prev(cit);
            if ((ibase - g.base) % kChunk != 0)
                slot2_stop("slot-2 sub-allocator at 0x%llx does not start a chunk",
                           static_cast<unsigned long long>(ibase));
            if (icap > (cva + cbytes) - ibase)
                slot2_stop("slot-2 sub-allocator 0x%llx (+0x%llx) exceeds its carve 0x%llx (+0x%llx)",
                           static_cast<unsigned long long>(ibase), static_cast<unsigned long long>(icap),
                           static_cast<unsigned long long>(cva), static_cast<unsigned long long>(cbytes));
            root = false;
        }
    } else {
        if (!g.root)
            g.root = self;
        root = (self == g.root);
    }

    Slot2Arena& a = g.arenas[self];
    a.self = self;
    a.base = ibase;
    a.capacity = icap;
    a.is_root = root;
    a.chunked = demand;
    if (demand) {
        a.chunks.resize((icap + kChunk - 1) / kChunk);
    } else if (icap > 0) {
        a.flat_free.push_back({0, icap});
    }
    a.sync_guest_fields();
    return a;
}

void reset_chunk_free(Chunk& ck) noexcept {
    ck.kind = ChunkKind::Free;
    ck.suballocated = false;
    ck.live_count = 0;
    ck.span_chunks = 0;
    ck.commit_bytes = 0;
    ck.max_free = 0;
    ck.free_extents.clear();
}

void free_root_carve_entry(Slot2Arena& root_arena, std::unordered_map<uint64_t, LiveAlloc>::iterator it) {
    const uint64_t va = it->first;
    const LiveAlloc a = it->second;
    g.carves.erase(va);
    root_arena.live.erase(it);
    root_arena.low_allocated_bytes -= a.bytes;
    if (root_arena.chunked) {
        for (uint32_t c = a.chunk_begin; c < a.chunk_begin + a.chunk_count; ++c)
            reset_chunk_free(root_arena.chunks[c]);
    } else {
        return_extent(root_arena.flat_free, va - root_arena.base, a.bytes, nullptr);
    }
    root_arena.largest_free_dirty = true;
    root_arena.sync_guest_fields();
}

bool commit_new_small_chunk(Slot2Arena& arena, uint32_t ci, ChunkKind want_kind, bool is_cpu_only, bool suballocated) {
    const uint64_t cva = arena.base + uint64_t(ci) * kChunk;
    const uint64_t cbytes = global_chunk_commit_bytes(cva, 1);
    if (!commit(cva, cbytes, is_cpu_only, suballocated))
        return false;
    Chunk& ck = arena.chunks[ci];
    const uint64_t clen = arena.chunk_len(ci);
    ck.kind = want_kind;
    ck.suballocated = suballocated;
    ck.live_count = 0;
    ck.span_chunks = 0;
    ck.commit_bytes = cbytes;
    ck.max_free = clen;
    ck.free_extents.assign(1, {0, clen});
    return true;
}

uint64_t finish_small_chunked(Slot2Arena& arena, uint32_t ci, size_t ext_idx, uint64_t at, uint64_t consumed,
                              bool created_new_chunk, bool permanent, bool is_cpu_only, bool suballocated) {
    Chunk& ck = arena.chunks[ci];
    const uint64_t cva = arena.base + uint64_t(ci) * kChunk;
    const uint64_t va = cva + at;
    if (suballocated && g.backing.publish_cpu_only_sub &&
        !g.backing.publish_cpu_only_sub(g.backing.ctx, va, consumed)) {
        if (created_new_chunk) {
            const uint64_t cbytes = ck.commit_bytes;
            reset_chunk_free(ck);
            release(cva, cbytes, /*is_cpu_only=*/true);
        }
        return 0;
    }

    take_extent(ck.free_extents, ext_idx, at, consumed, &ck.max_free);
    ++ck.live_count;
    const LiveAlloc alloc{consumed, ci, 1u, AllocKind::Small, permanent, is_cpu_only, suballocated};
    if (!arena.live.emplace(va, alloc).second)
        slot2_stop("slot-2 allocation 0x%llx is live already", static_cast<unsigned long long>(va));
    if (permanent)
        arena.high_allocated_bytes += consumed;
    else
        arena.low_allocated_bytes += consumed;
    arena.largest_free_dirty = true;
    if (is_cpu_only)
        ++g.st.cpu_only_allocations;
    arena.sync_guest_fields();
    return va;
}

uint64_t commit_large_span(Slot2Arena& arena, uint32_t c0, uint32_t count, bool carve, bool permanent,
                           bool is_cpu_only) {
    const uint64_t va = arena.base + uint64_t(c0) * kChunk;
    const uint64_t span_end = std::min(arena.capacity, uint64_t(c0 + count) * kChunk);
    const uint64_t span_bytes = span_end - uint64_t(c0) * kChunk;
    uint64_t commit_bytes = 0;
    if (!carve) {
        commit_bytes = global_chunk_commit_bytes(va, count);
        if (!commit(va, commit_bytes, is_cpu_only, /*suballocated=*/false))
            return 0;
    }

    const ChunkKind kind = carve ? ChunkKind::Carve : (is_cpu_only ? ChunkKind::LargeCpu : ChunkKind::LargeGpu);
    for (uint32_t c = c0; c < c0 + count; ++c) {
        reset_chunk_free(arena.chunks[c]);
        arena.chunks[c].kind = kind;
        arena.chunks[c].span_chunks = (c == c0) ? count : 0u;
        arena.chunks[c].commit_bytes = (c == c0) ? commit_bytes : 0ull;
    }

    const LiveAlloc alloc{
        span_bytes, c0, count, carve ? AllocKind::Carve : AllocKind::Large, permanent, is_cpu_only, /*cpu_sub=*/false};
    if (!arena.live.emplace(va, alloc).second)
        slot2_stop("slot-2 allocation 0x%llx is live already", static_cast<unsigned long long>(va));
    if (permanent)
        arena.high_allocated_bytes += span_bytes;
    else
        arena.low_allocated_bytes += span_bytes;
    arena.largest_free_dirty = true;
    if (carve) {
        ++g.st.carves;
        g.carves[va] = span_bytes;
    } else {
        ++g.st.large_allocations;
        if (is_cpu_only)
            ++g.st.cpu_only_allocations;
    }
    arena.sync_guest_fields();
    return va;
}

uint64_t alloc_small_low_chunked(Slot2Arena& arena, uint64_t need, uint64_t align, bool is_cpu_only,
                                 bool suballocated) {
    const ChunkKind want_kind = is_cpu_only ? ChunkKind::CpuOnlySmall : ChunkKind::GpuSmall;

    uint32_t best_ci = UINT32_MAX;
    size_t best_ext = SIZE_MAX;
    uint64_t best_aligned = 0;
    uint64_t best_waste = UINT64_MAX;
    for (uint32_t ci = 0; ci < arena.chunks.size(); ++ci) {
        const Chunk& ck = arena.chunks[ci];
        if (ck.kind != want_kind || ck.max_free < need)
            continue;
        for (size_t ei = 0; ei < ck.free_extents.size(); ++ei) {
            const uint64_t f_off = ck.free_extents[ei].off;
            const uint64_t f_len = ck.free_extents[ei].len;
            if (f_len < need)
                continue;
            const uint64_t aligned = align_up(f_off, align);
            if (aligned < f_off)
                continue;
            const uint64_t pad = aligned - f_off;
            if (pad <= f_len && need <= f_len - pad) {
                const uint64_t waste = f_len - need;
                if (waste < best_waste) {
                    best_waste = waste;
                    best_ci = ci;
                    best_ext = ei;
                    best_aligned = aligned;
                }
            }
        }
    }

    bool created_new_chunk = false;
    if (best_ci == UINT32_MAX) {
        for (uint32_t ci = 0; ci < arena.chunks.size(); ++ci) {
            if (arena.chunks[ci].kind == ChunkKind::Free && arena.chunk_len(ci) >= need) {
                best_ci = ci;
                break;
            }
        }
        if (best_ci == UINT32_MAX || !commit_new_small_chunk(arena, best_ci, want_kind, is_cpu_only, suballocated))
            return 0;
        best_ext = 0;
        best_aligned = 0;
        created_new_chunk = true;
    }

    return finish_small_chunked(arena, best_ci, best_ext, best_aligned, need, created_new_chunk, /*permanent=*/false,
                                is_cpu_only, suballocated);
}

uint64_t alloc_large_low_chunked(Slot2Arena& arena, uint64_t need, uint64_t align, bool carve, bool is_cpu_only) {
    const uint64_t chunk_align = std::max(align, kChunk);
    const uint64_t need_chunks_u64 = (need + kChunk - 1) / kChunk;
    if (need_chunks_u64 == 0 || need_chunks_u64 > arena.chunks.size())
        return 0;
    const uint32_t need_chunks = static_cast<uint32_t>(need_chunks_u64);
    const uint32_t num_chunks = static_cast<uint32_t>(arena.chunks.size());

    // Best-fit contiguous run of Free chunks.
    uint32_t best_c = UINT32_MAX;
    uint32_t best_waste = UINT32_MAX;
    uint32_t i = 0;
    while (i < num_chunks) {
        if (arena.chunks[i].kind != ChunkKind::Free) {
            ++i;
            continue;
        }
        const uint32_t run_start = i;
        while (i < num_chunks && arena.chunks[i].kind == ChunkKind::Free)
            ++i;
        const uint32_t run_end = i;
        uint32_t c = run_start;
        // Align chunk offsets relative to arena.base (matching stock sysMemExtentAllocator and GpuMemory's
        // base-relative 64 MiB chunks) so any 64 KiB-aligned demand heap base works cleanly.
        while (c < run_end && ((uint64_t(c) * kChunk) % chunk_align) != 0)
            ++c;
        if (c + need_chunks <= run_end) {
            const uint64_t span_end = std::min(arena.capacity, uint64_t(c + need_chunks) * kChunk);
            const uint64_t span_bytes = span_end - uint64_t(c) * kChunk;
            if (span_bytes >= need) {
                const uint32_t waste = (run_end - run_start) - need_chunks;
                if (waste < best_waste) {
                    best_waste = waste;
                    best_c = c;
                }
            }
        }
    }
    if (best_c == UINT32_MAX)
        return 0;
    return commit_large_span(arena, best_c, need_chunks, carve, /*permanent=*/false, is_cpu_only);
}

uint64_t alloc_small_high_chunked(Slot2Arena& arena, uint64_t size, uint64_t align, bool is_cpu_only,
                                  bool suballocated) {
    const ChunkKind want_kind = is_cpu_only ? ChunkKind::CpuOnlySmall : ChunkKind::GpuSmall;

    // Scan from highest chunk downward so permanent high-end allocations stay at the top of the heap
    // without pinning low-end chunks in VRAM, and without ever crossing or padding across chunk boundaries.
    uint32_t chosen_ci = UINT32_MAX;
    size_t chosen_ext = SIZE_MAX;
    uint64_t chosen_at = 0;
    uint64_t chosen_end = 0;
    bool need_new_chunk = false;

    for (uint32_t rev = static_cast<uint32_t>(arena.chunks.size()); rev > 0; --rev) {
        const uint32_t ci = rev - 1;
        const Chunk& ck = arena.chunks[ci];
        if (ck.kind == want_kind) {
            if (ck.max_free < size)
                continue;
            for (size_t er = ck.free_extents.size(); er > 0; --er) {
                const size_t ei = er - 1;
                const uint64_t f_off = ck.free_extents[ei].off;
                const uint64_t f_len = ck.free_extents[ei].len;
                const uint64_t f_end = f_off + f_len;
                if (f_end < size)
                    continue;
                const uint64_t at = (f_end - size) & ~(align - 1);
                if (at >= f_off) {
                    chosen_ci = ci;
                    chosen_ext = ei;
                    chosen_at = at;
                    chosen_end = f_end;
                    need_new_chunk = false;
                    break;
                }
            }
            if (chosen_ci != UINT32_MAX)
                break;
        } else if (ck.kind == ChunkKind::Free) {
            const uint64_t clen = arena.chunk_len(ci);
            if (clen >= size) {
                chosen_ci = ci;
                chosen_ext = 0;
                chosen_at = (clen - size) & ~(align - 1);
                chosen_end = clen;
                need_new_chunk = true;
                break;
            }
        }
    }
    if (chosen_ci == UINT32_MAX)
        return 0;
    if (need_new_chunk && !commit_new_small_chunk(arena, chosen_ci, want_kind, is_cpu_only, suballocated))
        return 0;

    return finish_small_chunked(arena, chosen_ci, chosen_ext, chosen_at, chosen_end - chosen_at, need_new_chunk,
                                /*permanent=*/true, is_cpu_only, suballocated);
}

uint64_t alloc_large_high_chunked(Slot2Arena& arena, uint64_t size, uint64_t align, bool is_cpu_only) {
    const uint64_t chunk_align = std::max(align, kChunk);
    const uint64_t need_chunks_u64 = (size + kChunk - 1) / kChunk;
    if (need_chunks_u64 == 0 || need_chunks_u64 > arena.chunks.size())
        return 0;
    const uint32_t need_chunks = static_cast<uint32_t>(need_chunks_u64);
    const uint32_t num_chunks = static_cast<uint32_t>(arena.chunks.size());

    uint32_t chosen_c = UINT32_MAX;
    for (uint32_t rev = num_chunks - need_chunks + 1; rev > 0; --rev) {
        const uint32_t c = rev - 1;
        if (((uint64_t(c) * kChunk) % chunk_align) != 0)
            continue;
        bool all_free = true;
        for (uint32_t k = 0; k < need_chunks; ++k) {
            if (arena.chunks[c + k].kind != ChunkKind::Free) {
                all_free = false;
                break;
            }
        }
        if (!all_free)
            continue;
        const uint64_t span_end = std::min(arena.capacity, uint64_t(c + need_chunks) * kChunk);
        const uint64_t span_bytes = span_end - uint64_t(c) * kChunk;
        if (span_bytes >= size) {
            chosen_c = c;
            break;
        }
    }
    if (chosen_c == UINT32_MAX)
        return 0;
    return commit_large_span(arena, chosen_c, need_chunks, /*carve=*/false, /*permanent=*/true, is_cpu_only);
}

uint64_t alloc_low_flat(Slot2Arena& arena, uint64_t need, uint64_t align, bool carve) {
    size_t best_ext = SIZE_MAX;
    uint64_t best_aligned = 0;
    uint64_t best_waste = UINT64_MAX;
    for (size_t ei = 0; ei < arena.flat_free.size(); ++ei) {
        const uint64_t f_off = arena.flat_free[ei].off;
        const uint64_t f_len = arena.flat_free[ei].len;
        if (f_len < need)
            continue;
        const uint64_t aligned = align_up(f_off, align);
        if (aligned < f_off)
            continue;
        const uint64_t pad = aligned - f_off;
        if (pad <= f_len && need <= f_len - pad) {
            const uint64_t waste = f_len - need;
            if (waste < best_waste) {
                best_waste = waste;
                best_ext = ei;
                best_aligned = aligned;
            }
        }
    }
    if (best_ext == SIZE_MAX)
        return 0;

    take_extent(arena.flat_free, best_ext, best_aligned, need, nullptr);
    const uint64_t va = arena.base + best_aligned;
    const LiveAlloc alloc{need,
                          0,
                          0,
                          carve ? AllocKind::Carve : AllocKind::Small,
                          /*permanent=*/false,
                          /*cpu_only=*/false,
                          /*cpu_sub=*/false};
    if (!arena.live.emplace(va, alloc).second)
        slot2_stop("slot-2 flat allocation 0x%llx is live already", static_cast<unsigned long long>(va));
    arena.low_allocated_bytes += need;
    arena.largest_free_dirty = true;
    if (carve) {
        ++g.st.carves;
        g.carves[va] = need;
    }
    arena.sync_guest_fields();
    return va;
}

uint64_t alloc_high_flat(Slot2Arena& arena, uint64_t size, uint64_t align) {
    for (size_t er = arena.flat_free.size(); er > 0; --er) {
        const size_t ei = er - 1;
        const uint64_t f_off = arena.flat_free[ei].off;
        const uint64_t f_len = arena.flat_free[ei].len;
        const uint64_t f_end = f_off + f_len;
        if (f_end < size)
            continue;
        const uint64_t at = (f_end - size) & ~(align - 1);
        if (at >= f_off) {
            const uint64_t consumed = f_end - at;
            take_extent(arena.flat_free, ei, at, consumed, nullptr);
            const uint64_t va = arena.base + at;
            const LiveAlloc alloc{consumed,         0, 0, AllocKind::Small, /*permanent=*/true, /*cpu_only=*/false,
                                  /*cpu_sub=*/false};
            if (!arena.live.emplace(va, alloc).second)
                slot2_stop("slot-2 flat high-end allocation 0x%llx is live already",
                           static_cast<unsigned long long>(va));
            arena.high_allocated_bytes += consumed;
            arena.largest_free_dirty = true;
            arena.sync_guest_fields();
            return va;
        }
    }
    return 0;
}

} // namespace

extern "C" {
uint64_t host_slot2_pipeline_cache_resume = 0;   // after `mov [rsi+0x50], rax` in gfxPipelineCache_Load (0x14248ee67)
uint64_t host_slot2_texture_tiled_resume = 0;    // after `call grcGpuHeap_AllocResourceMemory` at 0x14193df3c
uint64_t host_slot2_texture_placed_resume = 0;   // after `call grcGpuHeap_AllocResourceMemory` at 0x14193e248
uint64_t host_slot2_shadow_alias_resume = 0;     // after `call j_grcGpuHeap_AllocPool2` at 0x140f7da34
uint64_t host_slot2_shadow_alias_alt_resume = 0; // after `call j_grcGpuHeap_AllocPool2` at 0x14327d418
void host_slot2_pipeline_cache_stub();
void host_slot2_texture_tiled_stub();
void host_slot2_texture_placed_stub();
void host_slot2_shadow_alias_stub();
void host_slot2_shadow_alias_alt_stub();

// From host_slot2_pipeline_cache_stub, in place of `call grcGpuHeap_AllocPool2` (rcx = code bytes, rdx = 0x100).
__attribute__((ms_abi)) uint64_t host_slot2_on_pipeline_cache_alloc(uint64_t size, uint64_t align) {
    t_pipeline_cache = true;
    const uint64_t va = g_game.pipeline_cache_alloc(size, align);
    t_pipeline_cache = false;
    return va;
}

// From host_slot2_texture_{tiled,placed}_stub, in place of `call grcGpuHeap_AllocResourceMemory`.
__attribute__((ms_abi)) uint64_t host_slot2_on_texture_alloc(uint8_t mem_kind, uint8_t pool_selector, uint64_t size,
                                                             uint64_t align) {
    const bool prev = t_texture_cpu_only;
    t_texture_cpu_only = true;
    const uint64_t va = g_game.alloc_resource_mem(mem_kind, pool_selector, size, align);
    t_texture_cpu_only = prev;
    return va;
}

// From host_slot2_shadow_alias{,_alt}_stub, in place of `call j_grcGpuHeap_AllocPool2`.
__attribute__((ms_abi)) uint64_t host_slot2_on_shadow_alias_alloc(uint64_t size, uint64_t align) {
    const bool prev = t_texture_cpu_only;
    t_texture_cpu_only = true;
    const uint64_t va = g_game.shadow_alias_alloc(size, align);
    t_texture_cpu_only = prev;
    return va;
}
}

namespace host::app {
namespace {

// Internal helper for grcGpuHeap_CreatePool2Subheap (0x145b1a6e0): carves an unbacked whole-chunk span directly on
// root mem_pool2_allocator with 0x100 alignment (matching gfxBvh_AllocRequiredOutput -> grcGpuHeap_AllocPool2).
uint64_t slot2_alloc_carve(void* root_self, uint64_t size) {
    constexpr uint64_t kCarveAlign = 0x100;
    if (size == 0 || size > UINT64_MAX - (kCarveAlign - 1))
        return 0;
    const uint64_t need = align_up(size, kCarveAlign);

    std::lock_guard lk(g.mu);
    const bool demand = demand_heap();
    Slot2Arena& arena = get_or_init_arena(root_self, demand);
    if (!arena.is_root)
        slot2_stop("grcGpuHeap_CreatePool2Subheap: pool 2 allocator %p is not the slot-2 root", root_self);
    if (!g.carves.empty())
        slot2_stop("grcGpuHeap_CreatePool2Subheap: previous carve was not freed before carving 0x%llx bytes",
                   static_cast<unsigned long long>(size));
    if (need > arena.capacity)
        return 0;
    if (!demand)
        return alloc_low_flat(arena, need, kCarveAlign, /*carve=*/true);
    return alloc_large_low_chunked(arena, need, kCarveAlign, /*carve=*/true, /*is_cpu_only=*/false);
}

// Whole-function replacement for grcGpuHeap_CreatePool2Subheap (0x145b1a6e0, 238 B).
// Fixes both stock RAGE bugs on RT mode switch:
//   1. Destroys & nulls *gfx_pool2_subheap (and tears down its Slot2Arena) BEFORE freeing *g_GfxPool2SubheapCarve via
//      j_gfxBvh_FreeOutput, so gfxBvh_FreeOutput routes the free to mem_pool2_allocator instead of misrouting it to
//      offset 0 of the old sub-heap (which leaked 250-700 MiB of slot-2 guest VA per RT mode switch).
//   2. Frees the previous 0x51000-byte *g_GfxPool2SubheapRecords back to Pool 0 (matching gfxPipelineRecords_ReleaseAll
//      0x142483975..0x142483985) instead of leaking it on every switch.
__attribute__((ms_abi)) void slot2_create_subheap(uint64_t bytes) {
    if (*g_game.current_bytes == bytes)
        return;

    // 1. Destroy old gfx_pool2_subheap and null its global pointer first.
    if (void* old_subheap = *g_game.subheap) {
        *g_game.subheap = nullptr;
        teardown_sub_arena_by_ptr(old_subheap);
        if (g_game.is_registered(old_subheap) != 0)
            g_game.unregister(old_subheap);
        auto* const* vtbl = *reinterpret_cast<void* const* const*>(old_subheap);
        reinterpret_cast<GuestDeletingDtorFn>(vtbl[8])(old_subheap, 1u);
    }

    // 2. Free the previous 0x51000-byte extent metadata block back to Pool 0 (fixes stock leak).
    if (void* old_records = *g_game.subheap_records) {
        *g_game.subheap_records = nullptr;
        if (void* pool0 = g_game.get_pool(0, 0)) {
            auto* const* vtbl = *reinterpret_cast<void* const* const*>(pool0);
            reinterpret_cast<GuestPoolFreeSlotFn>(vtbl[2])(pool0, old_records);
        }
    }

    // 3. Free the previous carve now that *gfx_pool2_subheap is null (routes cleanly to mem_pool2_allocator).
    if (const uint64_t old_carve = *g_game.subheap_carve_va) {
        *g_game.subheap_carve_va = 0;
        g_game.free_output(old_carve);
    }

    // 4. Carve the new sub-heap span directly on root mem_pool2_allocator (zero backing; sub-heap commits its chunks).
    void* pool2 = g_game.get_pool(0, 2);
    if (!pool2)
        slot2_stop("grcGpuHeap_CreatePool2Subheap: sysMemAllocator_GetPool(0, 2) returned null");
    const uint64_t new_carve = slot2_alloc_carve(pool2, bytes);
    if (!new_carve)
        slot2_stop("grcGpuHeap_CreatePool2Subheap: failed to carve 0x%llx bytes from slot-2 heap",
                   static_cast<unsigned long long>(bytes));
    *g_game.subheap_carve_va = new_carve;

    // 5. Allocate the 0x51000-byte extent record block from Pool 0 (0x145b1a72a..0x145b1a753).
    void* pool0 = g_game.get_pool(0, 0);
    void* new_records = g_game.pool_alloc(pool0, 0x51000ull, 0x10ull);
    *g_game.subheap_records = new_records;

    // 6. Allocate and construct the 0xa0-byte sysMemPool2Allocator over [new_carve, new_carve + bytes).
    void* new_subheap = g_game.alloc_thunk(0xa0ull, 8ull);
    if (new_subheap)
        g_game.subheap_ctor(new_subheap, bytes, new_carve, 0x4000u, new_records);
    *g_game.subheap = new_subheap;
    *g_game.current_bytes = bytes;
}

// vtable 0x1461883a0 slot 0 (0x14221a620).
__attribute__((ms_abi)) uint64_t slot2_alloc_low(void* self, uint64_t size, uint64_t align) {
    size += size == 0;
    align = align ? align : 0x10;
    // 0x1410ca6e0..0x1410ca6e9 (read): sub_1410ca6d0 normalizes align < 5 to 4 before rounding/allocating.
    if (align < 5)
        align = 4;
    if ((align & (align - 1)) != 0 || size > UINT64_MAX - (align - 1))
        slot2_stop("slot-2 Allocate(size=0x%llx, align=0x%llx) has unsupported non-power-of-two or overflowing align",
                   static_cast<unsigned long long>(size), static_cast<unsigned long long>(align));
    const uint64_t need = align_up(size, align);

    std::lock_guard lk(g.mu);
    const bool demand = demand_heap();
    Slot2Arena& arena = get_or_init_arena(self, demand);
    const bool root = arena.is_root;
    // Call-site TLS classification flags apply only to root mem_pool2_allocator; wrappers restore prior values on exit.
    const bool pcache = root && std::exchange(t_pipeline_cache, false);
    const bool tex_cpu = root && !pcache && std::exchange(t_texture_cpu_only, false);

    if (need > arena.capacity)
        return 0;
    if (!demand)
        return alloc_low_flat(arena, need, align, /*carve=*/false);

    const bool is_cpu_only = (!root && g.backing.bvh_subheap_cpu_only) || pcache || tex_cpu;
    if (pcache || (tex_cpu && need >= kChunk) || need > kChunk || align > kChunk)
        return alloc_large_low_chunked(arena, need, align, /*carve=*/false, is_cpu_only);
    return alloc_small_low_chunked(arena, need, align, is_cpu_only, /*suballocated=*/root && tex_cpu);
}

// vtable 0x1461883a0 slot 39 (0x14221a6e0).
__attribute__((ms_abi)) uint64_t slot2_alloc_high(void* self, uint64_t size, uint64_t align) {
    size += size == 0;
    if (!align || (align & (align - 1)) != 0)
        slot2_stop("slot-2 AllocateHigh(size=0x%llx, align=0x%llx) has unsupported zero or non-power-of-two align",
                   static_cast<unsigned long long>(size), static_cast<unsigned long long>(align));

    std::lock_guard lk(g.mu);
    const bool demand = demand_heap();
    Slot2Arena& arena = get_or_init_arena(self, demand);
    const bool root = arena.is_root;
    const bool pcache = root && std::exchange(t_pipeline_cache, false);
    const bool tex_cpu = root && !pcache && std::exchange(t_texture_cpu_only, false);

    if (size > arena.capacity)
        return 0;
    if (!demand)
        return alloc_high_flat(arena, size, align);

    const bool is_cpu_only = (!root && g.backing.bvh_subheap_cpu_only) || pcache || tex_cpu;
    if (pcache || (tex_cpu && size >= kChunk) || size > kChunk || align > kChunk)
        return alloc_large_high_chunked(arena, size, align, is_cpu_only);
    return alloc_small_high_chunked(arena, size, align, is_cpu_only, /*suballocated=*/root && tex_cpu);
}

// vtable 0x1461883a0 slot 2 (0x1453ea000).
__attribute__((ms_abi)) void slot2_free(void* self, uint64_t va) {
    if (!va)
        return;
    const uint64_t caller_pc = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    std::lock_guard lk(g.mu);
    const auto ait = g.arenas.find(self);
    if (ait == g.arenas.end())
        return;
    Slot2Arena& arena = ait->second;
    const auto it = arena.live.find(va);
    // Stock sysMemExtentAllocator_Free ignores unknown addresses and permanent high-end allocations.
    if (it == arena.live.end() || it->second.permanent)
        return;

    const LiveAlloc a = it->second;
    if (__builtin_expect(g.backing.on_free != nullptr, 0)) {
        if (!a.cpu_only && a.kind != AllocKind::Carve && a.bytes > 0)
            g.backing.on_free(g.backing.ctx, va, a.bytes, caller_pc);
    }

    if (a.kind == AllocKind::Carve) {
        teardown_sub_arenas_in_range(va, a.bytes);
        free_root_carve_entry(arena, it);
        return;
    }

    arena.live.erase(it);
    arena.low_allocated_bytes -= a.bytes;
    if (!arena.chunked) {
        return_extent(arena.flat_free, va - arena.base, a.bytes, nullptr);
    } else if (a.kind == AllocKind::Small) {
        Chunk& ck = arena.chunks[a.chunk_begin];
        const uint64_t cva = arena.base + uint64_t(a.chunk_begin) * kChunk;
        if (--ck.live_count == 0) {
            const uint64_t cbytes = ck.commit_bytes;
            const bool is_cpu = (ck.kind == ChunkKind::CpuOnlySmall);
            reset_chunk_free(ck);
            release(cva, cbytes, is_cpu);
        } else {
            // Drain active detile snapshot readers and emit pending_unmaps BEFORE returning the extent for reuse.
            if (a.cpu_sub && g.backing.invalidate_cpu_only_sub)
                g.backing.invalidate_cpu_only_sub(g.backing.ctx, va, a.bytes);
            return_extent(ck.free_extents, va - cva, a.bytes, &ck.max_free);
        }
    } else {
        const uint64_t cbytes = arena.chunks[a.chunk_begin].commit_bytes;
        for (uint32_t c = a.chunk_begin; c < a.chunk_begin + a.chunk_count; ++c)
            reset_chunk_free(arena.chunks[c]);
        release(va, cbytes, a.cpu_only);
    }
    arena.largest_free_dirty = true;
    arena.sync_guest_fields();
}

// vtable 0x1461883a0 slot 9 (0x145092470).
__attribute__((ms_abi)) uint64_t slot2_get_size(void* self, uint64_t va) {
    if (!va)
        return 0;
    std::lock_guard lk(g.mu);
    const auto ait = g.arenas.find(self);
    if (ait == g.arenas.end())
        return 0;
    const auto it = ait->second.live.find(va);
    if (it == ait->second.live.end() || it->second.permanent)
        return 0;
    return it->second.bytes;
}

// vtable 0x1461883a0 slot 16 (0x144ee2960, sole direct caller CRtBvhBuilder_CanAllocateBlas 0x144ee28e0,
// plus virtual caller sysMemAllocator_GetFragmentationPercent 0x14078afa0).
__attribute__((ms_abi)) uint64_t slot2_largest_free(void* self) {
    std::lock_guard lk(g.mu);
    const bool demand = demand_heap();
    Slot2Arena& arena = get_or_init_arena(self, demand);
    return arena.largest_free(g.backing.bvh_subheap_cpu_only);
}

template <typename T> bool bind_target(const PatchSite& p, const char* name, T& out, std::string& err) {
    uint64_t at = 0;
    if (!p.target(name, at, err))
        return false;
    out = reinterpret_cast<T>(at);
    return true;
}

} // namespace

namespace {
std::atomic<bool> g_requested{false}; // unconfigured (tests): the stock heap
} // namespace

void slot2_demand_configure(bool requested) noexcept {
    g_requested.store(requested, std::memory_order_relaxed);
}

bool slot2_demand_requested() noexcept {
    return g_requested.load(std::memory_order_relaxed);
}

void slot2_demand_set_backing(const Slot2DemandBacking& backing) {
    std::lock_guard lk(g.mu);
    g.backing = backing;
}

Slot2DemandStats slot2_demand_stats() {
    std::unique_lock lk(g.mu, std::try_to_lock);
    if (!lk.owns_lock()) {
        Slot2DemandStats s{};
        s.lock_held = true;
        return s;
    }
    Slot2DemandStats s = g.st;
    uint64_t live = 0;
    for (const auto& [ptr, arena] : g.arenas)
        live += arena.live.size();
    s.live_allocations = live;
    return s;
}

void* slot2_demand_alloc_low_entry() {
    return reinterpret_cast<void*>(&slot2_alloc_low);
}
void* slot2_demand_alloc_high_entry() {
    return reinterpret_cast<void*>(&slot2_alloc_high);
}
void* slot2_demand_free_entry() {
    return reinterpret_cast<void*>(&slot2_free);
}
void* slot2_demand_get_size_entry() {
    return reinterpret_cast<void*>(&slot2_get_size);
}
void* slot2_demand_largest_free_entry() {
    return reinterpret_cast<void*>(&slot2_largest_free);
}
void* slot2_demand_create_subheap_entry() {
    return reinterpret_cast<void*>(&slot2_create_subheap);
}
void* slot2_demand_pipeline_cache_entry() {
    return reinterpret_cast<void*>(&host_slot2_pipeline_cache_stub);
}
void* slot2_demand_texture_tiled_entry() {
    return reinterpret_cast<void*>(&host_slot2_texture_tiled_stub);
}
void* slot2_demand_texture_placed_entry() {
    return reinterpret_cast<void*>(&host_slot2_texture_placed_stub);
}
void* slot2_demand_shadow_alias_entry() {
    return reinterpret_cast<void*>(&host_slot2_shadow_alias_stub);
}
void* slot2_demand_shadow_alias_alt_entry() {
    return reinterpret_cast<void*>(&host_slot2_shadow_alias_alt_stub);
}

bool slot2_demand_on_create_subheap_applied(const PatchSite& p, std::string& err) {
    return bind_target(p, "current_bytes", g_game.current_bytes, err) &&
           bind_target(p, "subheap_carve_va", g_game.subheap_carve_va, err) &&
           bind_target(p, "subheap", g_game.subheap, err) &&
           bind_target(p, "subheap_records", g_game.subheap_records, err) &&
           bind_target(p, "get_pool", g_game.get_pool, err) && bind_target(p, "pool_alloc", g_game.pool_alloc, err) &&
           bind_target(p, "alloc_thunk", g_game.alloc_thunk, err) &&
           bind_target(p, "subheap_ctor", g_game.subheap_ctor, err) &&
           bind_target(p, "free_output", g_game.free_output, err) &&
           bind_target(p, "is_registered", g_game.is_registered, err) &&
           bind_target(p, "unregister", g_game.unregister, err);
}
bool slot2_demand_on_pipeline_cache_applied(const PatchSite& p, std::string& err) {
    if (!bind_target(p, "alloc_pool2", g_game.pipeline_cache_alloc, err))
        return false;
    host_slot2_pipeline_cache_resume = p.resume;
    return true;
}
bool slot2_demand_on_texture_tiled_applied(const PatchSite& p, std::string& err) {
    if (!bind_target(p, "alloc_resource_mem", g_game.alloc_resource_mem, err))
        return false;
    host_slot2_texture_tiled_resume = p.resume;
    return true;
}
bool slot2_demand_on_texture_placed_applied(const PatchSite& p, std::string& err) {
    if (!bind_target(p, "alloc_resource_mem", g_game.alloc_resource_mem, err))
        return false;
    host_slot2_texture_placed_resume = p.resume;
    return true;
}
bool slot2_demand_on_shadow_alias_applied(const PatchSite& p, std::string& err) {
    if (!bind_target(p, "alloc_pool2", g_game.shadow_alias_alloc, err))
        return false;
    host_slot2_shadow_alias_resume = p.resume;
    return true;
}
bool slot2_demand_on_shadow_alias_alt_applied(const PatchSite& p, std::string& err) {
    if (!bind_target(p, "alloc_pool2", g_game.shadow_alias_alloc, err))
        return false;
    host_slot2_shadow_alias_alt_resume = p.resume;
    return true;
}

void slot2_demand_bind_for_test(const Slot2DemandGameForTest& game) {
    std::lock_guard lk(g.mu);
    g_game.current_bytes = reinterpret_cast<uint64_t*>(game.current_bytes);
    g_game.subheap_carve_va = reinterpret_cast<uint64_t*>(game.subheap_carve_va);
    g_game.subheap = reinterpret_cast<void**>(game.subheap);
    g_game.subheap_records = reinterpret_cast<void**>(game.subheap_records);
    g_game.get_pool = reinterpret_cast<GuestGetPoolFn>(game.get_pool);
    g_game.pool_alloc = reinterpret_cast<GuestPoolAllocFn>(game.pool_alloc);
    g_game.alloc_thunk = reinterpret_cast<GuestAllocThunkFn>(game.alloc_thunk);
    g_game.subheap_ctor = reinterpret_cast<GuestPool2CtorFn>(game.subheap_ctor);
    g_game.free_output = reinterpret_cast<GuestFreeOutputFn>(game.free_output);
    g_game.is_registered = reinterpret_cast<GuestIsRegisteredFn>(game.is_registered);
    g_game.unregister = reinterpret_cast<GuestUnregisterFn>(game.unregister);
    g_game.pipeline_cache_alloc = reinterpret_cast<GuestPipelineCacheAllocFn>(game.pipeline_cache_alloc);
    g_game.alloc_resource_mem = reinterpret_cast<GuestAllocResourceMemFn>(game.alloc_resource_mem);
    g_game.shadow_alias_alloc = reinterpret_cast<GuestPipelineCacheAllocFn>(game.shadow_alias_alloc);
    host_slot2_pipeline_cache_resume = game.pipeline_cache_resume;
    host_slot2_texture_tiled_resume = game.texture_tiled_resume;
    host_slot2_texture_placed_resume = game.texture_placed_resume;
    host_slot2_shadow_alias_resume = game.shadow_alias_resume;
    host_slot2_shadow_alias_alt_resume = game.shadow_alias_alt_resume;
    g.heap = 0;
    g.base = g.bytes = 0;
    g.root = nullptr;
    g.arenas.clear();
    g.carves.clear();
    g.st = {};
}

} // namespace host::app
