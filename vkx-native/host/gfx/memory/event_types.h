#pragma once
// Shared exact-byte event types and single monotonic lifetime sequence allocator (B02, S02).
// Kept free of Vulkan/GPU dependencies so app adapters, GPU memory, and CPU-only unit tests share one value type
// and one sequence clock without casts or duplicate counters.

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace host::gfx::memory {

// Origin of an exact-byte CPU publication event.
enum class EventSource : uint8_t {
    PlacedChunks = 0,      // stream.placed_chunks: physical chunks after constructor fixups
    ExplicitWriteback = 1, // graphics.explicit_writeback: general clwb span helper
    VideoDecode = 2,       // video decoder completion (Bink2Scarlett.dll)
    VirtualPlaced = 3,     // stream.placed_chunks: virtual chunks (read-only attribution for op-0 subpages)
};
const char* event_source_name(EventSource);

// Caller category for host_write_begin/end (diagnostic attribution of no_event_host_write).
enum class HostWriteSource : uint8_t {
    Other = 0,         // graphics map/unmap, retile readback, or test callers
    DStorage = 1,      // DirectStorage address-based (non-physical-page) destination write
    Win32ReadFile = 2, // Win32 ReadFile / kernel buffer write
    Count = 3,
};

// Placement policy supplied by the guest event adapter for each publication.
enum class EventTrackPolicy : uint8_t {
    KeepTracked = 0,    // default GPU-committed streaming span
    UntrackCleared = 1, // cleared post-placement span (same explicit commit path as KeepTracked)
    HostOnly = 2,       // CPU-only streamed data (e.g. tex_dict, SW-BVH): skip VRAM upload
};

struct EventPublishSpan {
    uint64_t cpu_va = 0;
    uint64_t bytes = 0;
};

// Exact byte span for batched lock-free FrameArena twin commits (`GpuMemory::commit_frame_arena_spans_lockfree`).
struct FrameArenaSpan {
    uint64_t va = 0;
    uint64_t bytes = 0;
};

// Half-open guest VA interval [lo, hi) watched by GFX_MEM_WATCH (zero-overhead when unused).
struct MemWatchRange {
    uint64_t lo = 0;
    uint64_t hi = 0;
};
inline constexpr size_t kMaxMemWatchRanges = 4;

enum class MemWatchKind : uint8_t {
    Commit = 0,
    Bind = 1,
    Unmap = 2,
    RingRotate = 3,
    Mismatch = 4,
    Count = 5,
};

inline const char* mem_watch_kind_name(MemWatchKind kind) noexcept {
    switch (kind) {
    case MemWatchKind::Commit:
        return "commit";
    case MemWatchKind::Bind:
        return "bind";
    case MemWatchKind::Unmap:
        return "unmap";
    case MemWatchKind::RingRotate:
        return "ring_rotate";
    case MemWatchKind::Mismatch:
        return "mismatch";
    case MemWatchKind::Count:
        break;
    }
    return "unknown";
}

// Multi-slot ring inside Range E's carved GPU-read-only suffix (Pool 2 / Pool 3 triple-buffered per-frame clwb rings
// laid out by grcGpuHeap_LayoutRangesDE 0x140cc8170 and rotated by 0x1426784b0, read). Rings with >= 3 slots are
// ring-disjoint from in-flight GPU work and commit wait-free.
struct Tier3SuffixRing {
    uint64_t base = 0;
    uint64_t stride = 0;
    uint32_t count = 0;
};

// Checking-mode IDs for FrameArena rings tracked for GPU-reader wrap hazards under --checking:
//  - RangeEPool1..RangeDPool5: Range D/E pools 1..5 laid out by grcGpuHeap_LayoutRangesDE (0x140cc8170) and rotated by
//    gfxRangePool_RotateRings (0x1426784b0). Pool 0 is an external CPU-only allocation outside FrameArena (skipped).
//  - RangeDPool4 is a 1-slot GPU-only intra-frame scratch pool (zero CPU writes across all 7 allocation sites);
//    because Frame N is legitimately still in flight when gfxRangePool_RotateRings runs for Frame N+1, Pool 4 checks
//    the prior rotation's snapshot (Frame N-1, guaranteed retired by grcGpuSubmit_RetireOlderFrame 0x142474740).
//  - Sub390MeshVb / Sub390MeshIb: Sub390 Pool 6 2-bank vertex/index arenas rotated by
//    gfxSub390Pool6_RotateMeshArenaBanks (0x1403d0d80).
enum class FrameArenaCheckRingId : uint8_t {
    RangeEPool1 = 0,  // 2-slot, live ReBAR VRAM (Range E prefix)
    RangeEPool2 = 1,  // 3-slot, carved WB suffix (wait-free)
    RangeEPool3 = 2,  // 3-slot, carved WB suffix (wait-free)
    RangeDPool4 = 3,  // 1-slot, live ReBAR VRAM (Range D, GPU-only intra-frame scratch; 1-frame-lagged retire check)
    RangeDPool5 = 4,  // 2-slot, live ReBAR VRAM (Range D)
    Sub390MeshVb = 5, // 2-bank, Range E Sub390 Pool 6 vertex arena (aligned to 0x1c)
    Sub390MeshIb = 6, // 2-bank, Range E Sub390 Pool 6 index arena (aligned to 2)
    Count = 7,
};

inline const char* frame_arena_check_ring_name(FrameArenaCheckRingId id) noexcept {
    switch (id) {
    case FrameArenaCheckRingId::RangeEPool1:
        return "pool1";
    case FrameArenaCheckRingId::RangeEPool2:
        return "pool2";
    case FrameArenaCheckRingId::RangeEPool3:
        return "pool3";
    case FrameArenaCheckRingId::RangeDPool4:
        return "pool4";
    case FrameArenaCheckRingId::RangeDPool5:
        return "pool5";
    case FrameArenaCheckRingId::Sub390MeshVb:
        return "sub390_p6_vb";
    case FrameArenaCheckRingId::Sub390MeshIb:
        return "sub390_p6_ib";
    case FrameArenaCheckRingId::Count:
        break;
    }
    return "unknown";
}

// Checking-mode descriptor for one Range E Sub390 primary atMemoryPool (0x140cc0f80 / gfxSub390Pool):
// retired slots carry intrusive CPU freelist links written by gfxSub390_RetireFrameSlots (0x145244e6d), while
// live slots have `(used_flags[slot] & 1) != 0` and must match the VRAM twin byte-for-byte.
struct Sub390PrimaryPoolDesc {
    uint64_t slot_base = 0;
    uint32_t element_size = 0;
    uint32_t element_count = 0;
    const uint8_t* used_flags = nullptr;
};

// Single process-wide monotonic lifetime sequence allocator shared by every producer (stream.placed_chunks,
// stream.release_subpages under the guest lock, graphics.explicit_writeback, and video decode edges).
// Strictly wait-free (single atomic fetch_add).
inline uint64_t next_event_seq() noexcept {
    static std::atomic<uint64_t> g_event_seq{1};
    return g_event_seq.fetch_add(1, std::memory_order_acq_rel);
}

} // namespace host::gfx::memory
