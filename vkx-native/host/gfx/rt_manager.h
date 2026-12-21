#pragma once

// Host owner of native Vulkan ray tracing acceleration structures (BLAS/TLAS), address generations,
// compaction/clone copies, admission-order binding, BLAS pinning for live TLASes, GPU-ordered per-TLAS
// native-address slots, owned compaction queries, and fence-deferred retirement.
// Active whenever the device negotiated VK_KHR_acceleration_structure + VK_KHR_ray_query.
// extensions.

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gfx/memory/card_memory.h"
#include "gfx/rt_tlas_table.h"
#include "gfx/vk_config.h"

namespace host::gfx {

namespace memory {
class GpuMemory;
struct UnmapIntervalIndex;
} // namespace memory

// Host-side copy of one D3D12_RAYTRACING_GEOMETRY_DESC captured at command-list record time.
struct RtTriangleGeomDesc {
    uint64_t transform3x4_va = 0;
    uint32_t index_format = 0;  // DXGI_FORMAT: 57 = R16_UINT, 42 = R32_UINT, 53 = RAGE meshlet, 0 = none
    uint32_t vertex_format = 0; // DXGI_FORMAT: 6 = R32G32B32_FLOAT, 16 = RAGE quantized, etc.
    uint32_t index_count = 0;
    uint32_t vertex_count = 0;
    uint64_t index_buffer_va = 0;
    uint64_t vertex_start_va = 0;
    uint64_t vertex_stride = 0;
};

struct RtAabbGeomDesc {
    uint64_t aabb_count = 0;
    uint64_t aabb_start_va = 0;
    uint64_t aabb_stride = 0;
};

// Exact readable byte extent for a strided D3D12/Vulkan AABB array (`VkAabbPositionsKHR` = 24 bytes):
// `(count - 1) * stride + 24` (with `stride = 24` when 0), checked against uint64 overflow. Never charges trailing
// inter-element stride padding past the final 24-byte AABB, which may lie beyond the end of the guest mapping.
inline bool rt_aabb_array_bytes(uint64_t aabb_count, uint64_t aabb_stride, uint64_t& out_bytes) noexcept {
    if (aabb_count == 0u) {
        out_bytes = 0;
        return true;
    }
    constexpr uint64_t kAabbBytes = 24ull;
    const uint64_t stride = aabb_stride ? aabb_stride : kAabbBytes;
    if (aabb_count - 1ull > (UINT64_MAX - kAabbBytes) / stride)
        return false;
    out_bytes = (aabb_count - 1ull) * stride + kAabbBytes;
    return true;
}

struct RtGeomDesc {
    uint32_t type = 0;  // 0 = TRIANGLES, 1 = AABBS
    uint32_t flags = 0; // D3D12_RAYTRACING_GEOMETRY_FLAGS (bit 0 = OPAQUE, bit 1 = NO_DUPLICATE_ANYHIT)
    RtTriangleGeomDesc tri{};
    RtAabbGeomDesc aabb{};
};

struct RtBuildDesc {
    uint64_t dest_va = 0;
    uint64_t source_va = 0;
    uint32_t inputs_type = 0;  // 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL
    uint32_t inputs_flags = 0; // bit 0 ALLOW_UPDATE, bit 1 ALLOW_COMPACTION, bit 5 PERFORM_UPDATE
    uint32_t num_descs = 0;
    uint32_t descs_layout = 0; // 0 = ELEMENTS_ARRAY, 1 = ARRAY_OF_POINTERS
    uint64_t instances_va = 0; // TOP_LEVEL only (GPU VA of 64-byte D3D12_RAYTRACING_INSTANCE_DESC[])
    std::vector<RtGeomDesc> geoms;
    bool is_rebuild_from_geometry = false; // rebuilt from supplied geometry descriptors during guest unpack
    // Exact guest byte footprint (prebuild result size for builds, held size for updates, serialized header size for
    // rehydrates); 0 only when the caller genuinely cannot know the extent (point eviction at dest_va only).
    uint64_t dest_size = 0;
    // Optional synthetic COMPACTED_SIZE postbuild qword written in GPU command-buffer order after the native BLAS
    // build batch completes when the guest XboxBvhBuilder dispatch was elided.
    uint64_t postbuild_compact_va = 0;
    uint64_t postbuild_compact_value = 0;
};

struct RtCopyDesc {
    uint64_t dest_va = 0;
    uint64_t src_va = 0;
    uint32_t mode = 0; // 0 = CLONE, 1 = COMPACT
    uint64_t dest_size = 0;
};

// D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO the host answers for build inputs (RtManager::prebuild_sizes).
// Every field is a multiple of 256 bytes (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT); result and scratch
// are at least 256, and the update scratch is 0 unless the inputs ALLOW_UPDATE.
struct RtPrebuildSizes {
    uint64_t result_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t update_scratch_bytes = 0;
};

// Exact extent of a RAGE meshlet index buffer (DXGI_FORMAT_R16_TYPELESS = 53), decoded from its 12-byte header
// (w0 = count_flags with clusters = w0 & 0x1ffff, w1 = triangles, w2 = uint16 vertex_refs):
//   payload_bytes = 12 + clusters * 16 + triangles * 4 + vertex_refs * 2
//   exact_bytes   = align_up(payload_bytes, 4)  (4-byte dword loads in 26711/26729/26731 and rt_unpack_rage.comp)
// Reads the 12-byte header from guest memory (streaming arena alias mirror or CPU-readable region), validates counts
// against `requested_prims`, and verifies the mapped range/pages cover `exact_bytes`. Never clamps or guesses.
struct RageMeshletIbInfo {
    uint32_t count_flags = 0;
    uint32_t clusters = 0;
    uint32_t triangles = 0;
    uint32_t vertex_refs = 0;
    uint64_t payload_bytes = 0;
    uint64_t exact_bytes = 0;
    // Set when the probe fails because the header was readable and all three words were zero. The game can refit a
    // BLAS whose geometry still names an index buffer it has already cleared (issue 23: putting on a diving suit
    // while carrying a bag). The BLAS batch then builds that geometry with no triangles instead of stopping.
    bool zero_header = false;
    // Set when the header sits on a streaming-arena page that is not bound. Public issue 17: a character refit
    // named an index buffer whose page had been unbound some 112,000 frames earlier. A refit keeps the topology of
    // its source build, so the BLAS batch builds that geometry empty on refits; a fresh build still stops.
    bool unbound_alias = false;
    // Set when the header is readable but the payload it declares runs into a streaming-arena page that is not
    // bound. Public issue 23 on 1.7.0: the same character refit read a stale header (clusters=65537,
    // triangles=536805376, 3.2 GB of payload) whose range crossed a page the game had unbound. Like an unbound
    // header, this builds empty on refits and still stops a fresh build.
    bool unbound_payload = false;
    // Set when the header is readable but cannot describe this geometry: non-zero words that leave a count at zero,
    // fewer triangles than the descriptor asks for, or a payload past the end of its range. Public issue 17 on
    // 1.7.5: the same character refit read a header of garbage (triangles=4294954812) on a bound page. Like the
    // unbound forms, this builds empty on refits and still stops a fresh build.
    bool implausible_header = false;
};
// True when a readable RAGE meshlet IB header is entirely zero: cleared memory, not a corrupt header.
constexpr bool rage_meshlet_header_is_zero(uint32_t w0, uint32_t triangles, uint32_t vertex_refs) noexcept {
    return w0 == 0u && triangles == 0u && vertex_refs == 0u;
}
// Whether a meshlet geometry whose probe failed may be built with no triangles instead of stopping: an all-zero
// header on any build, or on a refit (D3D12 PERFORM_UPDATE) an unbound streaming page under the header or its
// payload, or a header that cannot describe the geometry.
constexpr bool rage_meshlet_ib_build_empty(const RageMeshletIbInfo& failed, bool want_update) noexcept {
    return failed.zero_header ||
           ((failed.unbound_alias || failed.unbound_payload || failed.implausible_header) && want_update);
}
bool probe_rage_meshlet_ib(memory::GpuMemory& gm, uint64_t ib_va, uint32_t requested_prims, RageMeshletIbInfo& out,
                           std::string& why);

// Recording-owned RT operation payload (captured at D3D12 record time, carried by Recording::Segment, and admitted
// into RtManager in exact queue submission order; never mutates device-wide state at Close()).
struct RtOpPayload {
    enum class Kind : uint8_t { Build, Copy } kind = Kind::Build;
    RtBuildDesc build{};
    RtCopyDesc copy{};

    static RtOpPayload make_build(RtBuildDesc d) {
        RtOpPayload p;
        p.kind = Kind::Build;
        p.build = std::move(d);
        return p;
    }
    static RtOpPayload make_rebuild_from_geometry(RtBuildDesc d) {
        d.is_rebuild_from_geometry = true;
        d.inputs_type = 1u;
        return make_build(std::move(d));
    }
    static RtOpPayload make_copy(RtCopyDesc d) {
        RtOpPayload p;
        p.kind = Kind::Copy;
        p.copy = d;
        return p;
    }
};

enum class RtOpError : uint8_t {
    None = 0,
    NotReady,
    UnsupportedVertexFormat,
    UnsupportedIndexFormat,
    UnsupportedGeometryType,
    UnmappedInput,
    MissingBlas,
    TlasTableFull,
    AllocationFailed,
};

struct RtOpResult {
    bool ok = true;
    RtOpError error = RtOpError::None;
    std::string why;

    static RtOpResult success() { return {}; }
    static RtOpResult fail(RtOpError e, std::string msg) { return {false, e, std::move(msg)}; }
};

class RtManager {
  public:
    RtManager() = default;
    ~RtManager();
    RtManager(const RtManager&) = delete;
    RtManager& operator=(const RtManager&) = delete;

    bool init(VkPhysicalDevice phys, VkDevice device, memory::CardMemory& card, std::function<uint64_t()> submitted,
              std::function<uint64_t()> completed, std::string& why, bool allow_position_fetch = false,
              const RtConfig& config = {},
              VkPipelineStageFlags2 graphics_shader_stages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
              bool rt_maintenance1 = false);
    void shutdown();
    bool ready() const noexcept { return ready_; }
    bool check_invariants_enabled() const noexcept { return check_invariants_; }
    uint32_t tlas_check_interval() const noexcept { return tlas_check_interval_; }

    bool elide_sw_bvh() const noexcept { return ready_; }
    // SW-BVH rehydration elision (always active when ready_ unless toggled in unit tests): skips XboxBvhBuilder.dll
    // GPU rehydration dispatches and copy-back by synthesizing the CPU-read XboxBvh4Header unpacked bit directly.
    // RtManager is the single source of truth for effective skip_sw_bvh_rehydrate state; register an observer before
    // init() to keep external consumers (e.g. game_events) synchronized across init(), toggle, failure, and shutdown().
    using SkipSwBvhRehydrateObserver = void (*)(bool effective) noexcept;
    static void set_skip_sw_bvh_rehydrate_observer(SkipSwBvhRehydrateObserver cb) noexcept;
    void set_skip_sw_bvh_rehydrate(bool enable) noexcept;
    bool skip_sw_bvh_rehydrate() const noexcept {
        return ready_ && skip_sw_bvh_rehydrate_.load(std::memory_order_acquire);
    }
    void count_sw_bvh_wrapper_elision(uint64_t tlas, uint64_t blas, uint64_t refit, uint64_t copy, uint64_t postbuild,
                                      uint64_t rehydrate = 0) noexcept;

    // Guest-facing acceleration-structure sizes (the game's GetRaytracingAccelerationStructurePrebuildInfo) for D3D12
    // build inputs (inputs_type 0 = TOP_LEVEL over `num_instances` instances, 1 = BOTTOM_LEVEL over `geoms`):
    // vkGetAccelerationStructureBuildSizesKHR over the geometry and build flags the native build gives them
    // (tlas_vk_build_flags / blas_vk_build_flags and the triangle shapes of record_blas_batch_locked; a BLAS with no
    // geometry sizes as one empty triangle geometry). Every indexed triangle geometry sizes as UINT32, so the R16
    // stand-in the game passes for RAGE meshlet indices (53 -> 57 in gfxBvh_FillGeometryDescs 0x140075641 and
    // gfxBvhBuilder_GetPrebuildInfoFromGeometry 0x144ee2aaa) sizes exactly like the meshlet build it records later.
    // PERFORM_UPDATE is ignored. Reads only state fixed at init(): any thread, no lock. Returns nullptr, or why the
    // native build cannot take the inputs (`out` zeroed).
    const char* prebuild_sizes(uint32_t inputs_type, uint32_t inputs_flags, uint32_t num_instances,
                               std::span<const RtGeomDesc> geoms, RtPrebuildSizes& out) const;

    struct AdmitTimings {
        uint64_t lock_ns = 0;
        uint64_t reap_ns = 0;
        uint64_t slab_alloc_ns = 0;
        uint64_t blas_ns = 0;
        uint64_t tlas_ns = 0;
        uint64_t copy_ns = 0;
        uint32_t spare_hits = 0;
        uint32_t sync_allocs = 0;
    };

    // Admit and record Vulkan commands for one admitted segment's RT operations in exact submission order.
    // All transient buffers, AS object pins, TLAS table snapshot leases, and compaction query leases are bound to
    // `on_complete` (invoked strictly after GPU completion of this submission); GPU-detected missing required BLASes
    // are checked in `pre_fence` (before the fence signals the guest) and delivered to `on_async_error`.
    // `compute_family`: `cmd` belongs to a dedicated compute-only queue family, so its barriers
    // name no graphics stage (that queue runs none; other queues' work is ordered by timeline semaphores).
    RtOpResult admit_ops(VkCommandBuffer cmd, const RtOpPayload* ops, size_t op_count, memory::GpuMemory& gm,
                         uint64_t submit_ticket, std::vector<std::function<void()>>& on_complete,
                         std::vector<std::function<void()>>& pre_fence,
                         std::function<void(const RtOpResult&)> on_async_error = {},
                         bool* out_published_table = nullptr, AdmitTimings* out_timings = nullptr,
                         bool* out_in_place_as_update = nullptr, bool compute_family = false,
                         uint64_t admission_unmap_seq = 0);
    RtOpResult admit_ops(VkCommandBuffer cmd, const std::vector<RtOpPayload>& ops, memory::GpuMemory& gm,
                         uint64_t submit_ticket, std::vector<std::function<void()>>& on_complete,
                         std::vector<std::function<void()>>& pre_fence,
                         std::function<void(const RtOpResult&)> on_async_error = {},
                         bool* out_published_table = nullptr, AdmitTimings* out_timings = nullptr,
                         bool* out_in_place_as_update = nullptr, bool compute_family = false,
                         uint64_t admission_unmap_seq = 0) {
        return admit_ops(cmd, ops.data(), ops.size(), gm, submit_ticket, on_complete, pre_fence,
                         std::move(on_async_error), out_published_table, out_timings, out_in_place_as_update,
                         compute_family, admission_unmap_seq);
    }

    // Called when a guest VA range [lo, hi) is unmapped/released: removes any live native BLAS/TLAS/slot in [lo, hi)
    // from the guest-VA binding tables, queues GPU-ordered slot clears if any TLAS slot changed, and defers
    // destruction of each removed AS until every live TLAS pinning it and every in-flight submission referencing it
    // have completed.
    void on_va_range_freed(uint64_t lo, uint64_t hi);
    // Batched variant of on_va_range_freed for multi-range unmap flushes: lock-free VA-bounds fast-reject, single
    // mutex_ hold, single-pass BLAS/TLAS/slot eviction, O(log |ib_cache_| + k_evicted) VA-indexed IB-cache eviction,
    // and single VA-bounds refresh. Accepts arbitrary [lo, hi) half-open pairs (unconditional seq = UINT64_MAX;
    // fast-paths already-sorted disjoint spans with zero copies or allocations).
    void on_va_ranges_freed_batch(std::span<const std::pair<uint64_t, uint64_t>> ranges);
    // Sequence-bearing batched unmap invalidation sharing `vk_init.cpp`'s pre-built `UnmapIntervalIndex`:
    // entries published AFTER `unmap_seq` (`created_unmap_seq >= unmap_seq`) are spared from older unmaps,
    // with zero duplicate sorting and O(log N) max-sequence range queries.
    void on_va_ranges_freed_index(const memory::UnmapIntervalIndex& index);
    // Lock-free hint: false only when a consistent seqlock snapshot proves zero live BLAS/TLAS/IB-cache VAs.
    bool may_have_tracked_vas_lockfree() const noexcept;

    // Destroy every retired AS / buffer whose retire_serial <= completed_serial. Called from retire_queue_through().
    void reap(uint64_t completed_serial);

    // CPU-side O(1) resolution/allocation of the persistent 8-byte GPU-ordered native-address slot for an owned
    // guest TLAS allocation (called from CreateShaderResourceView dim 11). Returns the canonical 48-bit Vulkan device
    // address of the slot, or 0 if RtManager is not ready or the slot table is exhausted.
    uint64_t resolve_or_alloc_tlas_slot(uint64_t guest_va, uint64_t guest_size = 256, uint64_t unmap_seq = 0);
    // Query existing slot BDA / last published native AS address for a guest TLAS VA (tests & diagnostics).
    uint64_t tlas_slot_address(uint64_t guest_va) const;
    uint64_t tlas_slot_native_addr(uint64_t guest_va) const;
    uint32_t live_tlas_slot_count() const;
    // The TLAS slot buffer's device address and size (0, 0 before init): the native binding ABI's set 3 binding 5
    // spans it from its first byte (native_binding_abi.h tlas_element_of_slot_bda).
    void tlas_slot_buffer_range(uint64_t& out_address, uint64_t& out_size) const;

    // True when an unmap removed a live TLAS slot that must be zeroed via GPU-ordered vkCmdUpdateBuffer on the next
    // submission (kept under the existing name for vk_submit_batch.cpp / vk_submit_completion.cpp compatibility).
    bool needs_tlas_publish() const noexcept {
        return pending_tlas_table_publish_atomic_.load(std::memory_order_acquire);
    }
    RtOpResult flush_pending_tlas_publish(VkCommandBuffer cmd, uint64_t submit_ticket,
                                          std::vector<std::function<void()>>& on_complete,
                                          bool* out_published_table = nullptr, bool compute_family = false);

    struct Stats {
        uint64_t sw_bvh_tlas_elided = 0, sw_bvh_blas_elided = 0, sw_bvh_refits_elided = 0, sw_bvh_copies_elided = 0,
                 sw_bvh_postbuild_synthesized = 0, sw_bvh_rehydrate_elided = 0;
        uint64_t live_blases = 0;
        uint64_t live_tlases = 0;
        uint64_t retired_pending = 0;
        uint64_t retired_destroyed = 0;
        uint64_t builds = 0;
        uint64_t updates = 0;
        uint64_t rebuilds_from_geometry = 0;
        uint64_t copies = 0;
        uint64_t tlas_publishes = 0;
        uint64_t tlas_slots_live = 0;
        uint64_t tlas_pinned_blases = 0;
        uint64_t compact_queries_invalidated = 0;
        uint64_t compact_fallback_full_size = 0;
        uint64_t missing_blas_instances = 0;
        uint64_t as_slabs_live = 0;
        uint64_t as_slab_bytes = 0;
        uint64_t as_slab_used_bytes = 0; // of as_slab_bytes, in slices (live ASes and reusable_blas_pool_)
        uint64_t blas_pool_entries = 0, blas_pool_bytes = 0; // reusable_blas_pool_
        uint64_t blas_pool_evictions = 0; // oldest pooled handles destroyed to admit newer ones (LRU)
        uint64_t transient_dev_slabs_live = 0;
        uint64_t transient_dev_slab_bytes = 0;
        uint64_t transient_host_slabs_live = 0;
        uint64_t transient_host_slab_bytes = 0;
        uint64_t transient_leases = 0;
        uint64_t vk_allocs = 0;
        uint64_t vk_frees = 0;
        uint64_t overlap_evictions = 0;
        uint64_t blas_map_uploads = 0;
        uint64_t blas_map_reuses = 0;
        uint64_t spare_slab_hits = 0;
        uint64_t sync_slab_allocs = 0;
        uint64_t blas_build_batches = 0;
        uint64_t tlas_build_batches = 0;
        uint64_t copy_batches = 0;
        uint64_t unpack_batches = 0;
        uint64_t unpack_dispatches = 0;
        uint64_t blas_build_size_cache_hits = 0;
        uint64_t blas_build_size_cache_misses = 0;
        uint64_t tlas_build_size_cache_hits = 0;
        uint64_t tlas_build_size_cache_misses = 0;
        uint64_t compact_queries_harvested = 0;
        uint64_t blas_in_place_updates = 0;
        uint64_t blas_pingpong_reuses = 0;
        uint64_t unpack_ib_cache_hits = 0;
        uint64_t unpack_coalesced_batches = 0;
        uint64_t blas_fast_build_promoted = 0;     // ALLOW_UPDATE BLAS promoted to PREFER_FAST_BUILD
        uint64_t tlas_narrow_publish_barriers = 0; // narrowed TLAS publish barriers
        // Checking-mode structural invariant counters (all 0 when !check_invariants_).
        uint64_t inv_checks_run = 0;
        uint64_t inv_tlas_samples = 0;
        uint64_t inv_refit_topology_mismatch = 0;
        uint64_t inv_dangling_blas_ref = 0;
        uint64_t inv_nonfinite_transform = 0;
        uint64_t inv_evicted_blas_in_tlas = 0;
        uint64_t inv_total_violations() const noexcept {
            return inv_refit_topology_mismatch + inv_dangling_blas_ref + inv_nonfinite_transform +
                   inv_evicted_blas_in_tlas;
        }
        bool operator==(const Stats&) const = default;
    };
    Stats stats() const;
    // VRAM-scaled RT acceleration-structure & IB-cache pool caps (auto-computed in init() from CardMemory's
    // device-local heap size so 16-32 GiB discrete GPUs avoid thrashing a tiny 256-entry BLAS pool or 4-entry TLAS
    // pool while <=8 GiB / llvmpipe keep the compact baseline).
    struct PoolCaps {
        size_t blas_max_entries = 256;
        VkDeviceSize blas_max_bytes = 64ull << 20;
        size_t tlas_max_entries = 8;
        VkDeviceSize tlas_max_bytes = 32ull << 20;
        VkDeviceSize ib_cache_max_bytes = 64ull << 20;
    };
    static constexpr PoolCaps compute_pool_caps(uint64_t device_heap_bytes) noexcept {
        constexpr uint64_t kGiB = 1ull << 30;
        if (device_heap_bytes >= 24ull * kGiB)
            return {2048, 256ull << 20, 16, 64ull << 20, 256ull << 20};
        if (device_heap_bytes >= 12ull * kGiB)
            return {1024, 128ull << 20, 12, 48ull << 20, 128ull << 20};
        if (device_heap_bytes >= 8ull * kGiB)
            return {512, 64ull << 20, 8, 32ull << 20, 64ull << 20};
        return {256, 64ull << 20, 8, 32ull << 20, 64ull << 20};
    }
    PoolCaps pool_caps() const noexcept;
    // How many of the oldest pooled sizes (`pooled_sizes`, oldest first, summing to `pooled_bytes`) a retiree of
    // `incoming` bytes evicts to fit under both caps (the pool's LRU policy).
    static size_t blas_pool_evictions_to_fit(const VkDeviceSize* pooled_sizes, size_t pooled_count,
                                             VkDeviceSize pooled_bytes, VkDeviceSize incoming, size_t max_entries,
                                             VkDeviceSize max_bytes) noexcept;
    // Tests: the reusable BLAS pool's caps (entries, bytes); returns nothing, takes effect at the next retirement.
    void set_blas_pool_caps_for_test(size_t max_entries, VkDeviceSize max_bytes);
    Stats stats_lockfree() const noexcept;
    std::string format_stats() const;
    std::string format_stats_lockfree() const;
    void wait_prewarm_idle_for_test();
    void set_prewarm_hook_for_test(std::function<void()> hook);
    // Tests: install a stale BlasSnapshot containing an overlap-evicted BLAS entry so the next TLAS build proves
    // Invariant 3 detects stale snapshot mappings and rebuilds cleanly without Vulkan validation errors.
    bool inject_stale_blas_snapshot_for_test(uint64_t evicted_guest_va);
    size_t ib_cache_size_for_test() const;
    std::pair<uint64_t, uint64_t> ib_va_bounds_for_test() const;
    uint64_t va_gen(uint64_t guest_va) const;
    uint64_t native_addr(uint64_t guest_va) const;
    RtOpResult consume_last_async_error();

    static constexpr uint32_t kCompactQueries = 1024;
    static constexpr VkDeviceSize kAsSlabBytes = 16ull << 20;
    static constexpr size_t kTargetSpareAsSlabs = 3;
    static constexpr VkDeviceSize kAsSliceAlign = 256;
    static constexpr VkDeviceSize kDevTransientSlabBytes = 16ull << 20;
    static constexpr size_t kTargetSpareDevTransientSlabs = 3;
    static constexpr VkDeviceSize kDevTransientMaxIdleBytes = 64ull << 20;
    static constexpr VkDeviceSize kHostTransientSlabBytes = 2ull << 20;
    static constexpr VkDeviceSize kHostTransientMaxIdleBytes = 16ull << 20;

  private:
    struct GpuBuf {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        VkDeviceAddress address = 0;
        VkDeviceSize size = 0;
    };

    struct FreeSpan {
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
    };

    struct AsSlab {
        uint64_t id = 0;
        GpuBuf buf{};
        VkDeviceSize used_bytes = 0;
        bool oversized = false;
        std::vector<FreeSpan> free_spans;
    };

    struct AsSlice {
        uint64_t slab_id = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceSize size = 0;
        VkDeviceAddress address = 0;
    };

    struct TransientSlab {
        uint64_t id = 0;
        GpuBuf buf{};
        VkDeviceSize cursor = 0;
        uint32_t in_flight = 0;
        bool oversized = false;
    };

    struct TransientSlice {
        uint64_t slab_id = 0;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        VkDeviceAddress address = 0;
        uint8_t* map = nullptr;
        VkDeviceSize size = 0;
    };

    struct TouchedTransient {
        bool host_visible = false;
        uint64_t slab_id = 0;
    };

    struct BlasMapEntry {
        uint64_t guest_va;
        uint64_t native_addr;
        uint64_t gen;
    };
    static_assert(sizeof(BlasMapEntry) == 24);

    struct NativeAsObj;
    // Leaf-locked pool of immutable BLAS map buffers so BLAS mutations recycle GPU buffers without steady-state
    // vkAllocateMemory churn while unchanged snapshots reuse the same GPU buffer with zero memcpy (P1-03).
    struct BlasMapPool {
        std::mutex mu;
        bool closed = false;
        memory::CardMemory* card = nullptr;
        VkDevice device = VK_NULL_HANDLE;
        std::vector<GpuBuf> free_bufs;

        bool acquire(VkDeviceSize min_bytes, GpuBuf& out) {
            std::lock_guard lk(mu);
            const VkDeviceSize max_accept = std::max<VkDeviceSize>(min_bytes * 4, 65536);
            size_t best = free_bufs.size();
            for (size_t i = 0; i < free_bufs.size(); ++i) {
                if (free_bufs[i].size >= min_bytes && free_bufs[i].size <= max_accept) {
                    if (best == free_bufs.size() || free_bufs[i].size < free_bufs[best].size)
                        best = i;
                }
            }
            if (best < free_bufs.size()) {
                out = free_bufs[best];
                free_bufs[best] = free_bufs.back();
                free_bufs.pop_back();
                return true;
            }
            return false;
        }

        void recycle(GpuBuf b) {
            if (!b.buffer && !b.memory)
                return;
            {
                std::lock_guard lk(mu);
                if (!closed && free_bufs.size() < 8) {
                    free_bufs.push_back(b);
                    return;
                }
            }
            if (card)
                card->free_async(b.memory, b.buffer);
            else if (device && b.buffer)
                vkDestroyBuffer(device, b.buffer, nullptr);
        }
    };

    // Immutable BLAS address snapshot shared across TLAS builds until `blases_` mutates (P1-03).
    // Owns its persistent GPU-readable `map_buf` (uploaded once on creation, recycled into `pool` or freed via
    // `card->free_async` when the last snapshot reference drops after GPU completion).
    struct BlasSnapshot {
        std::vector<std::shared_ptr<NativeAsObj>> objs;
        GpuBuf map_buf{};
        std::shared_ptr<BlasMapPool> pool;

        ~BlasSnapshot() {
            if (map_buf.buffer || map_buf.memory) {
                if (pool)
                    pool->recycle(map_buf);
                map_buf = {};
            }
        }
    };

    struct BlasGeomGuestMeta {
        uint32_t vertex_count = 0;
        uint32_t guest_vertex_format = 0;
        uint32_t guest_index_format = 0;
    };

    struct BlasGeomSignature {
        VkGeometryTypeKHR geometry_type = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        VkGeometryFlagsKHR flags = 0;
        VkFormat vertex_format = VK_FORMAT_UNDEFINED;
        uint32_t max_vertex = 0;
        uint32_t vertex_count = 0;
        uint32_t guest_vertex_format = 0;
        uint32_t guest_index_format = 0;
        VkIndexType index_type = VK_INDEX_TYPE_NONE_KHR;
        bool has_transform = false;
        uint32_t max_primitive_count = 0;
        bool operator==(const BlasGeomSignature&) const = default;
    };

    struct BlasBuildSignature {
        VkBuildAccelerationStructureFlagsKHR build_flags = 0;
        std::vector<BlasGeomSignature> geoms;
        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    };

    struct NativeAsObj {
        uint64_t obj_id = 0;
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        AsSlice storage{};
        VkDeviceSize as_create_size =
            0; // exact asci.size passed to vkCreateAccelerationStructureKHR (differs from build_sig after compaction)
        VkDeviceAddress device_addr = 0;
        uint64_t guest_va = 0;
        uint32_t tlas_slot = UINT32_MAX; // persistent index in tlas_slots_ (tlas_slot_buf_)
        uint64_t guest_size = 0;
        uint64_t gen = 0;
        uint64_t created_unmap_seq = 0;
        uint64_t last_use_ticket = 0;
        bool is_tlas = false;
        bool in_tlases_map = false;
        bool allow_update = false;
        bool allow_compaction = false;
        bool evicted_from_map = false;
        bool overlap_evicted = false;
        uint32_t tlas_inst_count = 0;
        VkBuildAccelerationStructureFlagsKHR tlas_build_flags = 0;
        std::shared_ptr<const BlasBuildSignature> build_sig;
        uint32_t compact_query = UINT32_MAX;
        uint64_t compact_query_gen = 0;
        uint64_t compact_ready_serial = UINT64_MAX;
        VkDeviceSize cached_compacted_size =
            0; // harvested before slot recycling so completed BLASes never lose compaction
        // For TLASes: retains either the whole candidate snapshot while the build is in flight, or the pruned
        // referenced BLAS set after pre_fence completes.
        std::shared_ptr<const BlasSnapshot> pinned_snapshot;
        std::vector<std::shared_ptr<NativeAsObj>> pinned_blases;
    };

    struct RetiredResource {
        uint64_t retire_serial = 0;
        VkAccelerationStructureKHR as = VK_NULL_HANDLE;
        AsSlice slice{};
        bool pool_on_reap = false;
        VkDeviceAddress device_addr = 0;
        VkDeviceSize as_size = 0;
        bool is_tlas = false;
    };

    struct TlasSlotMeta {
        uint64_t guest_va = 0;
        uint64_t guest_size = 0;
        uint64_t created_unmap_seq = 0;
        uint64_t native_as_addr = 0;
        uint64_t min_reuse_serial = 0;
        bool allocated = false;
        bool pending_clear = false;
    };

    struct CompactQuerySlot {
        uint64_t owner_obj_id = 0;
        uint64_t gen = 0;
        std::weak_ptr<NativeAsObj> owner;
        uint64_t submit_ticket = 0;
        uint32_t in_flight_leases = 0;
    };

    struct AtomicStats {
        std::atomic<uint64_t> sw_bvh_tlas_elided{0}, sw_bvh_blas_elided{0}, sw_bvh_refits_elided{0},
            sw_bvh_copies_elided{0}, sw_bvh_postbuild_synthesized{0}, sw_bvh_rehydrate_elided{0};
        std::atomic<uint64_t> live_blases{0};
        std::atomic<uint64_t> live_tlases{0};
        std::atomic<uint64_t> retired_pending{0};
        std::atomic<uint64_t> retired_destroyed{0};
        std::atomic<uint64_t> builds{0};
        std::atomic<uint64_t> updates{0};
        std::atomic<uint64_t> rebuilds_from_geometry{0};
        std::atomic<uint64_t> copies{0};
        std::atomic<uint64_t> tlas_publishes{0};
        std::atomic<uint64_t> tlas_slots_live{0};
        std::atomic<uint64_t> tlas_pinned_blases{0};
        std::atomic<uint64_t> compact_queries_invalidated{0};
        std::atomic<uint64_t> compact_fallback_full_size{0};
        std::atomic<uint64_t> missing_blas_instances{0};
        std::atomic<uint64_t> as_slabs_live{0};
        std::atomic<uint64_t> as_slab_bytes{0};
        std::atomic<uint64_t> as_slab_used_bytes{0};
        std::atomic<uint64_t> blas_pool_entries{0};
        std::atomic<uint64_t> blas_pool_bytes{0};
        std::atomic<uint64_t> blas_pool_evictions{0};
        std::atomic<uint64_t> transient_dev_slabs_live{0};
        std::atomic<uint64_t> transient_dev_slab_bytes{0};
        std::atomic<uint64_t> transient_host_slabs_live{0};
        std::atomic<uint64_t> transient_host_slab_bytes{0};
        std::atomic<uint64_t> transient_leases{0};
        std::atomic<uint64_t> vk_allocs{0};
        std::atomic<uint64_t> vk_frees{0};
        std::atomic<uint64_t> overlap_evictions{0};
        std::atomic<uint64_t> blas_map_uploads{0};
        std::atomic<uint64_t> blas_map_reuses{0};
        std::atomic<uint64_t> spare_slab_hits{0};
        std::atomic<uint64_t> sync_slab_allocs{0};
        std::atomic<uint64_t> blas_build_batches{0};
        std::atomic<uint64_t> tlas_build_batches{0};
        std::atomic<uint64_t> copy_batches{0};
        std::atomic<uint64_t> unpack_batches{0};
        std::atomic<uint64_t> unpack_dispatches{0};
        std::atomic<uint64_t> blas_build_size_cache_hits{0};
        std::atomic<uint64_t> blas_build_size_cache_misses{0};
        std::atomic<uint64_t> tlas_build_size_cache_hits{0};
        std::atomic<uint64_t> tlas_build_size_cache_misses{0};
        std::atomic<uint64_t> compact_queries_harvested{0};
        std::atomic<uint64_t> blas_in_place_updates{0};
        std::atomic<uint64_t> blas_pingpong_reuses{0};
        std::atomic<uint64_t> unpack_ib_cache_hits{0};
        std::atomic<uint64_t> unpack_coalesced_batches{0};
        std::atomic<uint64_t> blas_fast_build_promoted{0};
        std::atomic<uint64_t> tlas_narrow_publish_barriers{0};
        std::atomic<uint64_t> inv_checks_run{0};
        std::atomic<uint64_t> inv_tlas_samples{0};
        std::atomic<uint64_t> inv_refit_topology_mismatch{0};
        std::atomic<uint64_t> inv_dangling_blas_ref{0};
        std::atomic<uint64_t> inv_nonfinite_transform{0};
        std::atomic<uint64_t> inv_evicted_blas_in_tlas{0};

        Stats snapshot() const noexcept;
        void reset_live_gauges_locked() noexcept;
    };

    // Seqlock-guarded [min_va, max_va] bounding box over all live BLAS/TLAS keys (empty => min_va > max_va).
    struct VaBounds {
        std::atomic<uint64_t> seq{0};
        std::atomic<uint64_t> min_va{UINT64_MAX};
        std::atomic<uint64_t> max_va{0};
    };

    bool alloc_buf(VkDeviceSize bytes, VkBufferUsageFlags usage, bool host_visible, bool prefer_device_local,
                   GpuBuf& out, const char* label);
    void destroy_buf_now(GpuBuf& b);
    void refresh_va_bounds_locked() noexcept;
    void expand_va_bounds_locked(uint64_t lo_va, uint64_t hi_va) noexcept;
    struct VaBoundsScope {
        RtManager& self;
        uint64_t expand_min = UINT64_MAX;
        uint64_t expand_max = 0;
        bool need_full_refresh = false;
        void expand(uint64_t va, uint64_t bytes) noexcept {
            if (!va)
                return;
            if (va < expand_min)
                expand_min = va;
            const uint64_t len = bytes ? bytes : 1ull;
            const uint64_t end_va = (va <= UINT64_MAX - len) ? (va + len - 1ull) : UINT64_MAX;
            if (end_va > expand_max)
                expand_max = end_va;
        }
        ~VaBoundsScope() {
            if (need_full_refresh)
                self.refresh_va_bounds_locked();
            else if (expand_min <= expand_max)
                self.expand_va_bounds_locked(expand_min, expand_max);
        }
    };
    bool read_va_bounds_lockfree(uint64_t& lo_bound, uint64_t& hi_bound) const noexcept;
    bool
    va_bounds_disjoint_batch_lockfree(std::span<const std::pair<uint64_t, uint64_t>> sorted_disjoint) const noexcept;
    bool va_bounds_disjoint_index_lockfree(const memory::UnmapIntervalIndex& index) const noexcept;
    void start_prewarm_worker();
    void stop_prewarm_worker();
    void request_prewarm_async(bool want_as, bool want_dev, bool want_host);
    void prewarm_worker_loop();
    void reap_locked(uint64_t completed_serial);
    bool alloc_as_slice_locked(VkDeviceSize bytes, AsSlice& out);
    void free_as_slice_locked(AsSlice& slice);
    bool alloc_transient_locked(VkDeviceSize bytes, VkDeviceSize align, bool host_visible,
                                std::vector<TouchedTransient>& touched, TransientSlice& out, const char* label);
    // Resolves a GPU-owned RT build input (HostHeap, FrameArena, Slot 2, arena, VRAM) directly with zero copy, or
    // stages a readable Row::CpuHeap guest input into a host-visible transient slab slice owned by `touched`.
    uint64_t resolve_or_stage_build_input_locked(memory::GpuMemory& gm, uint64_t va, uint64_t bytes, VkDeviceSize align,
                                                 std::vector<TouchedTransient>& touched, const char* label);
    void release_transient_slabs_locked(const std::vector<TouchedTransient>& touched);
    void destroy_retired_now_locked(RetiredResource& r);
    void schedule_retire_locked(VkAccelerationStructureKHR as, AsSlice slice, uint64_t serial, bool pool_on_reap,
                                VkDeviceAddress device_addr, VkDeviceSize as_size, bool is_tlas);
    std::shared_ptr<NativeAsObj> make_as_obj_locked();
    void retire_as_obj_on_last_ref(NativeAsObj* obj);
    template <typename OnEvict>
    bool evict_overlapping_as_locked(std::map<uint64_t, std::shared_ptr<NativeAsObj>>& map, uint64_t dest_va,
                                     uint64_t dest_size, std::vector<std::shared_ptr<NativeAsObj>>& displaced,
                                     OnEvict&& on_evict);
    void evict_overlapping_blases_locked(uint64_t dest_va, uint64_t dest_size,
                                         std::vector<std::shared_ptr<NativeAsObj>>& displaced);
    void evict_overlapping_tlases_locked(uint64_t dest_va, uint64_t dest_size,
                                         std::vector<std::shared_ptr<NativeAsObj>>& displaced);
    static constexpr VkDeviceSize tlas_slot_offset(uint32_t idx) noexcept {
        return VkDeviceSize(kRtTlasSlotBaseOffset) + VkDeviceSize(idx) * kRtTlasSlotAlignment;
    }
    uint64_t tlas_slot_bda_locked(uint32_t idx) const noexcept {
        return (tlas_slot_buf_.address && idx < kRtTlasMaxSlots) ? (tlas_slot_buf_.address + tlas_slot_offset(idx))
                                                                 : 0ull;
    }
    bool has_free_tlas_slot_locked(uint64_t completed_serial) const noexcept;
    bool alloc_or_get_tlas_slot_locked(uint64_t guest_va, uint64_t guest_size, uint64_t unmap_seq, uint32_t& out_slot,
                                       bool replace_size = false);
    void evict_overlapping_tlas_slots_locked(uint64_t dest_va, uint64_t dest_size,
                                             std::vector<uint32_t>& cleared_slots);
    RtOpResult flush_pending_slot_clears_locked(VkCommandBuffer cmd, uint64_t submit_ticket,
                                                std::vector<std::function<void()>>& on_complete,
                                                bool* out_gpu_recorded = nullptr, bool compute_family = false);

    RtOpResult record_blas_batch_locked(VkCommandBuffer cmd, const RtOpPayload* ops, size_t count,
                                        memory::GpuMemory& gm, uint64_t submit_ticket, uint64_t batch_unmap_seq,
                                        std::vector<std::function<void()>>& on_complete,
                                        std::vector<TouchedTransient>& touched, bool* out_in_place_as_update = nullptr);
    RtOpResult record_tlas_batch_locked(VkCommandBuffer cmd, const RtOpPayload* ops, size_t count,
                                        memory::GpuMemory& gm, uint64_t submit_ticket, uint64_t batch_unmap_seq,
                                        std::vector<std::function<void()>>& on_complete,
                                        std::vector<std::function<void()>>& pre_fence,
                                        const std::function<void(const RtOpResult&)>& on_async_error,
                                        std::vector<TouchedTransient>& touched, bool* out_published_table,
                                        bool compute_family = false);
    RtOpResult record_copy_batch_locked(VkCommandBuffer cmd, const RtOpPayload* ops, size_t count,
                                        uint64_t submit_ticket, uint64_t batch_unmap_seq,
                                        std::vector<std::function<void()>>& on_complete);
    VkPipelineStageFlags2 tlas_publish_dst_stages_locked(bool compute_family) const noexcept;

    enum class InvKind : uint8_t {
        RefitTopologyMismatch,
        DanglingBlasRef,
        NonfiniteTransform,
        EvictedBlasInTlas,
    };
    enum class EvictReason : uint8_t {
        Unmapped = 0,
        OverlapEvicted = 1,
    };
    void report_invariant_violation(InvKind kind, uint64_t va, const char* detail) noexcept;
    void record_evicted_blas_va_locked(uint64_t va, EvictReason reason);
    const char* lookup_evicted_blas_reason_locked(uint64_t va) const noexcept;
    const char* active_handle_conflict_locked(VkAccelerationStructureKHR handle,
                                              bool include_blases_and_snapshot) const noexcept;
    bool verify_blas_snapshot_locked(uint64_t tlas_va, std::string& detail) const;

    bool ready_ = false;
    bool check_invariants_ = false;
    uint32_t tlas_check_interval_ = 16;
    uint64_t tlas_check_seq_ = 0;
    std::atomic<bool> skip_sw_bvh_rehydrate_{false};
    bool rt_maintenance1_ = false;
    bool shutting_down_ = false;
    bool allow_position_fetch_ = false;
    bool no_update_compaction_ = false;
    VkPipelineStageFlags2 graphics_shader_stages_ =
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    memory::CardMemory* card_ = nullptr;
    std::function<uint64_t()> submitted_;
    std::function<uint64_t()> completed_;
    VkDeviceSize scratch_align_ = 256;

    PFN_vkCreateAccelerationStructureKHR fn_create_as_ = nullptr;
    PFN_vkDestroyAccelerationStructureKHR fn_destroy_as_ = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR fn_get_as_addr_ = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR fn_get_build_sizes_ = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR fn_cmd_build_as_ = nullptr;
    PFN_vkCmdCopyAccelerationStructureKHR fn_cmd_copy_as_ = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR fn_cmd_write_props_ = nullptr;

    VkPipelineLayout patch_layout_ = VK_NULL_HANDLE;
    VkPipeline patch_pipe_ = VK_NULL_HANDLE;
    VkPipeline patch_check_pipe_ = VK_NULL_HANDLE;
    VkPipelineLayout unpack_layout_ = VK_NULL_HANDLE;
    VkPipeline unpack_pipe_ = VK_NULL_HANDLE;
    VkPipelineLayout coalesced_unpack_layout_ = VK_NULL_HANDLE;
    VkPipeline coalesced_unpack_pipe_ = VK_NULL_HANDLE;

    // Persistent GPU-ordered native-address slot buffer (kRtTlasMaxSlots x 8 B starting at kRtTlasSlotBaseOffset).
    GpuBuf tlas_slot_buf_{};
    std::array<TlasSlotMeta, kRtTlasMaxSlots> tlas_slots_{};
    std::map<uint64_t, uint32_t> tlas_va_to_slot_;
    uint32_t tlas_slot_scan_cursor_ = 0;
    std::vector<uint32_t> pending_tlas_slot_clears_;
    bool pending_tlas_table_publish_ = false;
    std::atomic<bool> pending_tlas_table_publish_atomic_{false};
    std::vector<std::shared_ptr<NativeAsObj>> pending_unmap_tlas_pins_;

    uint64_t next_slab_id_ = 1;
    std::vector<AsSlab> as_slabs_;
    std::vector<TransientSlab> dev_transient_slabs_;
    std::vector<TransientSlab> host_transient_slabs_;

    // Background async slab pre-warmer: allocates spare 16 MiB AS / 16 MiB dev-transient / 2 MiB host-transient
    // slabs completely outside `mutex_` and off `submit_worker_thread_`.
    // Strict lock order: mutex_ -> prewarm_mu_ (prewarm_worker_loop never acquires mutex_).
    std::mutex prewarm_mu_;
    std::condition_variable prewarm_cv_;
    std::thread prewarm_thread_;
    uint32_t prewarm_pid_ = 0;
    bool prewarm_stop_ = false;
    bool prewarm_active_ = false;
    bool prewarm_want_as_ = false;
    bool prewarm_want_dev_ = false;
    bool prewarm_want_host_ = false;

    struct UnpackRagePush {
        uint64_t src_addr;
        uint64_t dst_addr;
        uint32_t count;
        uint32_t mode_flags;
    };
    static_assert(sizeof(UnpackRagePush) == 24);

    struct CoalescedUnpackEntry {
        uint64_t src_addr;
        uint64_t dst_addr;
        uint32_t count;
        uint32_t mode_flags;
        uint32_t first_thread;
        uint32_t _pad;
    };
    static_assert(sizeof(CoalescedUnpackEntry) == 32);

    struct CoalescedUnpackPush {
        uint64_t table_addr;
        uint32_t entry_count;
        uint32_t _pad;
    };
    static_assert(sizeof(CoalescedUnpackPush) == 16);

    struct IbCacheKey {
        uint64_t guest_ib_va = 0;
        uint32_t prims = 0;
        uint32_t mode_flags = 0;
        bool operator==(const IbCacheKey&) const = default;
    };
    struct IbCacheKeyHash {
        size_t operator()(const IbCacheKey& k) const noexcept {
            uint64_t h = k.guest_ib_va * 11400714819323198485ull;
            h ^= (uint64_t(k.prims) << 32) | k.mode_flags;
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdull;
            return size_t(h ^ (h >> 33));
        }
    };
    struct IbCacheValue {
        VkDeviceAddress cached_addr = 0;
        uint64_t exact_bytes = 0;
        uint64_t created_unmap_seq = 0;
    };
    struct IbCacheVaEntry {
        IbCacheKey key{};
        uint64_t span = 1;
        uint64_t end_va = 0;
        uint64_t created_unmap_seq = 0;
    };
    // Lockstep hash + VA-ordered index for static unpacked meshlet IBs: O(1) lookup/bounds, O(log N + k_evicted)
    // range invalidation across arbitrary/overlapping IB byte spans and duplicate-VA keys.
    class IbCacheIndex {
      public:
        using Map = std::unordered_map<IbCacheKey, IbCacheValue, IbCacheKeyHash>;
        using VaMap = std::multimap<uint64_t, IbCacheVaEntry>;
        using iterator = Map::iterator;
        using const_iterator = Map::const_iterator;
        using va_iterator = VaMap::iterator;

        iterator find(const IbCacheKey& k) { return map_.find(k); }
        const_iterator find(const IbCacheKey& k) const { return map_.find(k); }
        iterator begin() noexcept { return map_.begin(); }
        iterator end() noexcept { return map_.end(); }
        const_iterator begin() const noexcept { return map_.begin(); }
        const_iterator end() const noexcept { return map_.end(); }
        bool empty() const noexcept { return map_.empty(); }
        size_t size() const noexcept { return map_.size(); }

        std::pair<iterator, bool> emplace(const IbCacheKey& key, const IbCacheValue& val) {
            auto [it, inserted] = map_.emplace(key, val);
            if (!inserted)
                return {it, false};
            const uint64_t span = val.exact_bytes ? val.exact_bytes : 1ull;
            const uint64_t end_va =
                (key.guest_ib_va <= UINT64_MAX - span) ? (key.guest_ib_va + span - 1ull) : UINT64_MAX;
            by_va_.emplace(key.guest_ib_va, IbCacheVaEntry{key, span, end_va, val.created_unmap_seq});
            ++end_va_counts_[end_va];
            ++span_counts_[span];
            return {it, true};
        }

        va_iterator erase_va_iter(va_iterator it) {
            const IbCacheVaEntry& e = it->second;
            map_.erase(e.key);
            if (auto eit = end_va_counts_.find(e.end_va); eit != end_va_counts_.end()) {
                if (--eit->second == 0u)
                    end_va_counts_.erase(eit);
            }
            if (auto sit = span_counts_.find(e.span); sit != span_counts_.end()) {
                if (--sit->second == 0u)
                    span_counts_.erase(sit);
            }
            return by_va_.erase(it);
        }

        void clear() noexcept {
            map_.clear();
            by_va_.clear();
            end_va_counts_.clear();
            span_counts_.clear();
        }

        VaMap& by_va() noexcept { return by_va_; }
        const VaMap& by_va() const noexcept { return by_va_; }
        uint64_t min_va() const noexcept { return by_va_.empty() ? UINT64_MAX : by_va_.begin()->first; }
        uint64_t max_va() const noexcept { return end_va_counts_.empty() ? 0ull : end_va_counts_.rbegin()->first; }
        uint64_t max_span() const noexcept { return span_counts_.empty() ? 1ull : span_counts_.rbegin()->first; }

      private:
        Map map_;
        VaMap by_va_;
        std::map<uint64_t, uint32_t> end_va_counts_;
        std::map<uint64_t, uint32_t> span_counts_;
    };

    // GFX_RT_FAST_REFIT=1: pool of retired ALLOW_UPDATE BLAS handles+storage for zero-churn reuse.
    // Entries are pushed when a NativeAsObj reaches refcount 0 (no TLAS or in-flight ref), popped on refit.
    struct ReusableBlasEntry {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        AsSlice storage{};
        VkDeviceAddress device_addr = 0;
        VkDeviceSize as_size = 0;
        uint64_t last_use_ticket = 0;
    };
    // The pool is least-recently-retired first out: a retiree that would exceed either cap destroys the oldest
    // entries until it fits, so handles no refit asks for again do not keep AS slabs from being returned.
    // Caps auto-scale in init() via compute_pool_caps(card_->device_heap_size()).
    static constexpr size_t kMaxReusableBlasEntries = 256;
    static constexpr VkDeviceSize kMaxReusableBlasBytes = 64ull << 20;
    size_t blas_pool_max_entries_ = kMaxReusableBlasEntries;
    VkDeviceSize blas_pool_max_bytes_ = kMaxReusableBlasBytes;

    struct PreparedBlas {
        uint64_t dest_va = 0;
        uint64_t dest_size = 0;
        uint64_t src_va = 0;
        uint32_t geom_offset = 0;
        uint32_t geom_count = 0;
        bool has_src = false;
        bool do_update = false;
        bool is_rebuild_from_geometry = false;
        VkAccelerationStructureBuildGeometryInfoKHR bgi{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        std::shared_ptr<NativeAsObj> dst_obj;
        std::shared_ptr<NativeAsObj> src_obj;
    };

    std::vector<GpuBuf> spare_as_bufs_;
    std::vector<GpuBuf> spare_dev_transient_bufs_;
    std::atomic<size_t> spare_as_count_{0};
    std::atomic<size_t> spare_dev_transient_count_{0};
    std::optional<GpuBuf> spare_host_transient_buf_;
    std::function<void()> prewarm_hook_for_test_;
    // Pool of retired ALLOW_UPDATE BLAS handles for zero-churn refit/build reuse:
    // std::list preserves O(1) LRU eviction from front(), while reusable_blas_by_size_ gives O(1) exact-size lookup
    // (newest match at back of each bucket) without scanning up to 2048 entries of unrelated sizes.
    using ReusableBlasList = std::list<ReusableBlasEntry>;
    ReusableBlasList reusable_blas_pool_; // oldest retiree at front(), newest at back()
    std::unordered_map<VkDeviceSize, std::vector<ReusableBlasList::iterator>> reusable_blas_by_size_;
    std::vector<VkDeviceSize> scratch_pool_sizes_; // destroy_retired_now_locked's view of reusable_tlas_pool_'s sizes
    VkDeviceSize reusable_blas_pool_bytes_ = 0;
    void push_reusable_blas_locked(const ReusableBlasEntry& re);
    void pop_oldest_reusable_blas_locked();
    bool pop_matching_reusable_blas_locked(VkDeviceSize want_size, uint64_t cached_done, uint64_t dest_va,
                                           ReusableBlasEntry& out);
    // Pool of retired TLAS handles (auto-scaled in init() so >=5 live TLASes never thrash a 4-entry cap).
    static constexpr size_t kTlasPoolMaxEntries = 8;
    static constexpr VkDeviceSize kTlasPoolMaxBytes = 32ull << 20;
    size_t tlas_pool_max_entries_ = kTlasPoolMaxEntries;
    VkDeviceSize tlas_pool_max_bytes_ = kTlasPoolMaxBytes;
    std::vector<ReusableBlasEntry> reusable_tlas_pool_;
    VkDeviceSize reusable_tlas_pool_bytes_ = 0;
    // Host-owned 0-geometry empty BLAS referenced by unresolved non-zero guest TLAS instances so a BLAS appearing or
    // disappearing between a TLAS build and MODE_UPDATE transitions degenerate<->non-degenerate (active<->active)
    // instead of violating Vulkan's 0<->non-0 inactive-instance update prohibition.
    VkAccelerationStructureKHR empty_blas_handle_ = VK_NULL_HANDLE;
    AsSlice empty_blas_storage_{};
    uint64_t empty_blas_addr_ = 0;
    VkDeviceSize empty_blas_scratch_bytes_ = 0;
    bool empty_blas_built_ = false;
    bool ensure_empty_blas_handle_locked();
    // Takes `re` out of the pool's byte/entry accounting (the caller removes it from reusable_blas_pool_).
    void unpool_blas_locked(const ReusableBlasEntry& re);
    // Persistent slab + O(1) hash / O(log N) VA-indexed cache for static ifmt=53 unpacked IBs (auto-scaled in init()).
    static constexpr VkDeviceSize kMaxIbCacheBytes = 64ull << 20;
    VkDeviceSize ib_cache_max_bytes_ = kMaxIbCacheBytes;
    GpuBuf ib_cache_slab_{};
    VkDeviceSize ib_cache_cursor_ = 0;
    VkDeviceSize ib_cache_total_bytes_ = 0;
    IbCacheIndex ib_cache_;
    uint64_t ib_va_min_ = UINT64_MAX;
    uint64_t ib_va_max_ = 0;
    std::vector<GpuBuf> ib_cache_old_slabs_;
    AdmitTimings* active_admit_timings_ = nullptr; // valid only while holding mutex_ inside admit_ops()
    // Stages the command buffer being recorded can name (admit_ops' `compute_family`); all outside admit_ops().
    VkPipelineStageFlags2 cmd_stages_ = ~VkPipelineStageFlags2{0};

    // Reusable scratch buffers for record_blas_batch_locked() (accessed strictly under mutex_; cleared after each
    // batch flush while retaining capacity to eliminate per-op heap allocation churn on hot BLAS update loops).
    struct UnpackDedupKey {
        VkDeviceAddress src = 0;
        uint32_t count = 0;
        uint32_t mode = 0;
        bool operator==(const UnpackDedupKey&) const = default;
    };
    struct UnpackDedupKeyHash {
        size_t operator()(const UnpackDedupKey& k) const noexcept {
            uint64_t h = k.src * 0x9e3779b97f4a7c15ull;
            h ^= (uint64_t(k.count) << 32) | uint64_t(k.mode);
            h ^= h >> 30;
            h *= 0xbf58476d1ce4e5b9ull;
            h ^= h >> 27;
            return static_cast<size_t>(h);
        }
    };
    std::vector<PreparedBlas> blas_scratch_batch_;
    std::vector<VkAccelerationStructureGeometryKHR> blas_scratch_geoms_;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> blas_scratch_ranges_;
    std::vector<BlasGeomGuestMeta> blas_scratch_guest_meta_;
    std::vector<uint32_t> blas_scratch_max_prims_;
    std::vector<UnpackRagePush> blas_scratch_unpacks_;
    std::unordered_map<UnpackDedupKey, VkDeviceAddress, UnpackDedupKeyHash> blas_scratch_unpack_dedup_;
    std::vector<std::pair<uint64_t, uint64_t>> blas_scratch_dest_ranges_; // sorted disjoint (dest_va, dest_size)
    std::vector<uint64_t> blas_scratch_src_vas_;                          // sorted active batch src_vas
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> blas_scratch_bgis_;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> blas_scratch_p_ranges_;
    std::vector<std::shared_ptr<NativeAsObj>> blas_scratch_displaced_;
    std::vector<std::pair<uint32_t, VkAccelerationStructureKHR>> blas_scratch_compact_writes_;
    std::vector<VkAccelerationStructureKHR> blas_scratch_run_handles_;

    VkQueryPool compact_pool_ = VK_NULL_HANDLE;
    CompactQuerySlot compact_slots_[kCompactQueries]{};
    uint32_t compact_cursor_ = 0;
    std::unordered_map<uint64_t, VkAccelerationStructureBuildSizesInfoKHR> tlas_build_size_cache_;

    mutable std::mutex mutex_;
    uint64_t next_as_obj_id_ = 1;
    std::unordered_map<uint64_t, uint64_t> va_gen_;
    std::map<uint64_t, std::shared_ptr<NativeAsObj>> blases_;
    // Contiguous guest-VA-sorted mirror of live `blases_` entries (`device_addr != 0`) kept in sync under `mutex_`.
    // Eliminates O(N) red-black tree pointer chasing during TLAS `BlasSnapshot` rebuilds without adding extra
    // `shared_ptr` refcounts (each `blas_flat_ptrs_[i]` points to the stable `std::map` node's `mapped_type`).
    std::vector<BlasMapEntry> blas_flat_entries_;
    std::vector<const std::shared_ptr<NativeAsObj>*> blas_flat_ptrs_;
    bool blas_flat_dirty_ = false;
    bool blas_snapshot_dirty_ = false;
    void upsert_blas_flat_locked(uint64_t va, const std::shared_ptr<NativeAsObj>& map_slot);
    void erase_blas_flat_va_locked(uint64_t va) noexcept;
    void rebuild_blas_flat_locked();
    void mark_blas_snapshot_mutated_locked(bool evicted_any) noexcept;
    void prune_or_detach_blas_snapshot_locked(std::span<const uint64_t> evicted_vas, bool bulk_evict,
                                              std::vector<std::shared_ptr<NativeAsObj>>& dropped_out,
                                              std::shared_ptr<const BlasSnapshot>& dropped_snap_out) noexcept;
    std::shared_ptr<BlasMapPool> blas_map_pool_;
    std::shared_ptr<const BlasSnapshot> blas_snapshot_;
    // Detached BlasSnapshots / replaced NativeAsObj refs collected under `mutex_` and destroyed after `mutex_` unlocks
    // (avoiding self-deadlock if dropping the last NativeAsObj ref calls `retire_as_obj_on_last_ref()`).
    std::vector<std::shared_ptr<const BlasSnapshot>> deferred_dropped_snaps_;
    std::vector<std::shared_ptr<NativeAsObj>> deferred_dropped_objs_;
    static constexpr size_t kMaxEvictedBlasVaHistory = 4096;
    std::unordered_map<uint64_t, EvictReason> evicted_blas_va_state_;
    std::deque<uint64_t> evicted_blas_va_order_;
    std::map<uint64_t, std::shared_ptr<NativeAsObj>> tlases_;
    std::deque<RetiredResource> retired_;
    // Lock-free lower bound on retired_ serials (UINT64_MAX when retired_ is empty) so gfx_completion's reap()
    // skips mutex_ on the common path instead of blocking behind submit_worker's admit_ops().
    std::atomic<uint64_t> min_retired_serial_{UINT64_MAX};
    RtOpResult last_async_error_{};
    VaBounds va_bounds_{};
    AtomicStats stats_{};
};

} // namespace host::gfx
