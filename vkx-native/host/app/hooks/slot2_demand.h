#pragma once
// Host-owned slot 2 resource heap allocator (demand_slot2, default ON; --exp demand_slot2=false disables): a single
// C++ Slot2Arena per guest sysMemPool2Allocator instance (mem_pool2_allocator 0x1471c2808 and gfx_pool2_subheap
// 0x148420808) replaces the five mutating/querying entries of vtable 0x1461883a0 (slots 0, 2, 9, 16 and 39).
//
// In demand-backed mode (GpuMemory::set_demand_resource_heap), the 3,840 MiB heap is divided into 64 MiB chunks with
// explicit ownership (Free, GpuSmall, CpuOnlySmall, LargeGpu, LargeCpu, Carve):
//   - small allocations (<= 64 MiB) stay inside a single matching-class chunk (GPU vs CPU-only never share a chunk);
//   - large allocations (> 64 MiB, > 64 MiB align, pipeline cache blobs, >= 64 MiB textures) take contiguous Free
//     chunks committed as a single span;
//   - BVH sub-heap carves (memory.slot2_demand_carve) reserve whole chunks on root with zero backing; the sub-heap's
//     own Slot2Arena commits/releases 64 MiB chunks inside the carve, and freeing/replacing a carve tears down its
//     sub-arena cleanly;
//   - chunks are committed before returning their first allocation and released when their last allocation frees.
//
// In non-demand mode (e.g. W-pool ReBAR single allocation), the same Slot2Arena runs unchunked over [0, capacity) with
// zero dependency on RAGE's sysMemExtentAllocator or g_MemPool2Lock. On every mutation, exact low_allocated_bytes and
// effective_end_offset are mirrored to guest [self+0x58] and [self+0x60] so unhooked slots 12 (GetMemoryUsed) and 14
// (GetMemoryAvailable, used by GetFragmentationPercent) stay exact and never divide by zero.

#include "patch_site.h"

#include <cstdint>
#include <string>

namespace host::app {

inline constexpr uint64_t kSlot2DemandHeapBytes = 0xf0000000ull; // 3,840 MiB = 60 x 64 MiB, below the 4 GiB extent
inline constexpr uint64_t kSlot2DemandChunkBytes = 64ull << 20;  // GpuMemory::kDemandChunkBytes

// Whether the slot 2 heap is demand-backed (the launch configuration's demand_slot2, on by default): set once at
// start-up, before the host patches are chosen.
void slot2_demand_configure(bool requested) noexcept;
bool slot2_demand_requested() noexcept;

// Where the heap's spans go (GpuMemory). `heap` gives the demand-backed heap's range, or false when there is none
// (non-demand mode, e.g. W-pool ReBAR: the host-owned Slot2Arena then runs unchunked over [0, capacity) with no
// commit/release callbacks).
struct Slot2DemandBacking {
    void* ctx = nullptr;
    bool (*heap)(void* ctx, uint64_t* base, uint64_t* bytes) = nullptr;
    bool (*commit)(void* ctx, uint64_t va, uint64_t bytes) = nullptr;
    void (*release)(void* ctx, uint64_t va) = nullptr;
    // CPU-only Slot 2 spans (BVH sub-heap gfx_pool2_subheap under native Vulkan RT + gfxPipelineCache_Load shader code
    // section + placed texture/shadow backing) live in anonymous system RAM with zero VRAM backing. If null (unit tests
    // without GPU memory), falls back to commit/release. `bvh_subheap_cpu_only` gates gfx_pool2_subheap (sole
    // allocator: gfxBvh_AllocateOutput(false)) on native Vulkan RT where guest VAs are CPU-side lookup keys for
    // VkAccelerationStructureKHR.
    bool (*commit_cpu_only)(void* ctx, uint64_t va, uint64_t bytes, bool suballocated) = nullptr;
    void (*release_cpu_only)(void* ctx, uint64_t va) = nullptr;
    // Publishes a live CPU-only sub-allocation [va, va + bytes) inside a suballocated CPU-only chunk so detile
    // admission and Slot-70 is_backing_mapped() track exact live extents with per-allocation identity.
    bool (*publish_cpu_only_sub)(void* ctx, uint64_t va, uint64_t bytes) = nullptr;
    // Atomically retires [va, va + bytes) from live sub-extents, drains active detile readers on the covering chunk(s),
    // and emits a pending_unmaps extent before a freed CPU-only sub-allocation returns to the free list for reuse.
    void (*invalidate_cpu_only_sub)(void* ctx, uint64_t va, uint64_t bytes) = nullptr;
    bool bvh_subheap_cpu_only = true;
    // Checking-only hook called on every individual non-permanent, non-CPU-only Slot 2 free (before the span returns
    // to the extent allocator or releases any 64 MiB chunk). Zero overhead when --checking is off.
    void (*on_free)(void* ctx, uint64_t va, uint64_t bytes, uint64_t caller_pc) = nullptr;
};
// Before any guest code runs.
void slot2_demand_set_backing(const Slot2DemandBacking& backing);

struct Slot2DemandStats {
    uint64_t live_allocations = 0;
    uint64_t large_allocations = 0;    // cumulative: allocations given whole chunks of their own
    uint64_t carves = 0;               // cumulative: sub-heap carves (backed only by the sub-heap's own allocations)
    uint64_t cpu_only_allocations = 0; // cumulative: allocations routed CPU-only (BVH sub-heap + pipeline cache + tex)
    uint64_t cpu_only_live_bytes = 0;  // live chunk bytes backed by anonymous system RAM (zero VRAM)
    uint64_t cpu_only_peak_bytes = 0;  // peak chunk bytes backed by anonymous system RAM
    bool lock_held = false;            // true when slot2_demand_stats() could not take g.mu (e.g. inside slot2_stop)
};
Slot2DemandStats slot2_demand_stats();

// Named code patch functions (view.cpp): the vtable hooks and grcGpuHeap_CreatePool2Subheap replace whole functions;
// the CPU-only call-site stubs resume after their sites.
void* slot2_demand_alloc_low_entry();
void* slot2_demand_alloc_high_entry();
void* slot2_demand_free_entry();
void* slot2_demand_get_size_entry();
void* slot2_demand_largest_free_entry();
void* slot2_demand_create_subheap_entry();
void* slot2_demand_pipeline_cache_entry();
void* slot2_demand_texture_tiled_entry();
void* slot2_demand_texture_placed_entry();
void* slot2_demand_shadow_alias_entry();
void* slot2_demand_shadow_alias_alt_entry();
bool slot2_demand_on_create_subheap_applied(const PatchSite& p, std::string& err);
bool slot2_demand_on_pipeline_cache_applied(const PatchSite& p, std::string& err);
bool slot2_demand_on_texture_tiled_applied(const PatchSite& p, std::string& err);
bool slot2_demand_on_texture_placed_applied(const PatchSite& p, std::string& err);
bool slot2_demand_on_shadow_alias_applied(const PatchSite& p, std::string& err);
bool slot2_demand_on_shadow_alias_alt_applied(const PatchSite& p, std::string& err);

// Tests: the guest targets the patches bind, and a fresh allocator state (the backing is kept).
struct Slot2DemandGameForTest {
    // grcGpuHeap_CreatePool2Subheap (0x145b1a6e0) globals and callees:
    uint64_t current_bytes = 0, subheap_carve_va = 0, subheap = 0, subheap_records = 0;
    uint64_t get_pool = 0, pool_alloc = 0, alloc_thunk = 0, subheap_ctor = 0, free_output = 0, is_registered = 0,
             unregister = 0;
    // CPU-only call-site stubs:
    uint64_t pipeline_cache_alloc = 0, alloc_resource_mem = 0, shadow_alias_alloc = 0;
    uint64_t pipeline_cache_resume = 0, texture_tiled_resume = 0, texture_placed_resume = 0, shadow_alias_resume = 0,
             shadow_alias_alt_resume = 0;
};
void slot2_demand_bind_for_test(const Slot2DemandGameForTest& game);

} // namespace host::app
