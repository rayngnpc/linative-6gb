#pragma once

#include "diag/diag.h"
#include "gfx/rt_manager.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <time.h>
#include <utility>

#include "gfx/memory/gpu_memory.h"
#include "mem/xmem.h"
#include "os/clock.h"

namespace host::gfx::rt_detail {

inline uint64_t now_rt_ns() noexcept {
    return os::mono_ns();
}

inline constexpr VkBufferUsageFlags kAsSlabUsage =
    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
inline constexpr VkBufferUsageFlags kDevTransientUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
inline constexpr VkBufferUsageFlags kHostTransientUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
inline constexpr VkBufferUsageFlags kTlasSlotBufUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

inline VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize a) noexcept {
    return a > 1 ? ((v + a - 1) & ~(a - 1)) : v;
}

inline VkBuildAccelerationStructureFlagsKHR d3d12_to_vk_build_flags(uint32_t f) noexcept {
    VkBuildAccelerationStructureFlagsKHR out = 0;
    if (f & 0x1u)
        out |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (f & 0x2u)
        out |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    if (f & 0x4u)
        out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (f & 0x8u)
        out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (f & 0x10u)
        out |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
    return out;
}

// DIAGNOSTIC (perf-frametime): GFX_RT_UPDATABLE_PREF selects the build preference of ALLOW_UPDATE BLASes.
//   unset/0: vkx default (PREFER_FAST_BUILD forced); 1: the game's own flags; 2: PREFER_FAST_TRACE forced.
inline int rt_updatable_pref_mode() noexcept {
    static const int mode = [] {
        const char* v = std::getenv("GFX_RT_UPDATABLE_PREF");
        return (v && v[0] >= '0' && v[0] <= '2') ? int(v[0] - '0') : 0;
    }();
    return mode;
}

// DIAGNOSTIC (perf-frametime): what the game asks of the native BLAS path (printed with GFX_DIAG_PERIODIC=1).
struct RtDiagCounters {
    std::atomic<uint64_t> blas_ops{0}, upd_req{0}, upd_done{0}, upd_fell_back{0}, rebuild_existing{0};
    std::atomic<uint64_t> au_ops{0}, au_fast_trace{0}, au_fast_build{0}, st_ops{0}, st_fast_trace{0}, st_fast_build{0};
    std::atomic<uint64_t> st_compact{0}, geoms{0}, geoms_opaque{0}, geoms_aabb{0};
};
inline RtDiagCounters& rt_diag() noexcept {
    static RtDiagCounters c;
    return c;
}

// Build flags of a native BLAS: the D3D12 flags, ALLOW_DATA_ACCESS while position fetch is on, and ALLOW_UPDATE BLASes
// (skinned meshes refit every frame) built PREFER_FAST_BUILD instead of PREFER_FAST_TRACE, for both the initial build
// and every refit so blas_sig_matches() stays exact.
// `pref_mode` is rt_updatable_pref_mode(): 0 forces PREFER_FAST_BUILD, 1 keeps the game's own preference bits, 2 forces
// PREFER_FAST_TRACE.
inline VkBuildAccelerationStructureFlagsKHR blas_vk_build_flags(uint32_t inputs_flags, bool position_fetch,
                                                               bool no_update_compaction = false,
                                                               int pref_mode = rt_updatable_pref_mode()) noexcept {
    VkBuildAccelerationStructureFlagsKHR out = d3d12_to_vk_build_flags(inputs_flags);
    if (position_fetch)
        out |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_KHR;
    if ((out & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0) {
        if (no_update_compaction)
            out &= ~VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        if (pref_mode == 2) {
            out &= ~VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
            out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        } else if (pref_mode == 0) {
            out &= ~VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            out |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        }
    }
    return out;
}

// The memory type a host-visible RT buffer moves to when its device-local allocation fails: the first type the
// buffer allows that is HOST_VISIBLE | HOST_COHERENT and not DEVICE_LOCAL, so it lands in system RAM instead of
// stopping the run (public issue 20: "BLAS map allocation failed" on a 12 GB card). UINT32_MAX when there is none or
// the failed type was not device-local.
inline uint32_t rt_sysmem_fallback_type(const VkPhysicalDeviceMemoryProperties& mem, uint32_t type_bits,
                                        uint32_t failed_type) noexcept {
    if (failed_type >= mem.memoryTypeCount ||
        !(mem.memoryTypes[failed_type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        return UINT32_MAX;
    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mem.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags f = mem.memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) && (f & hv) == hv && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return i;
    }
    return UINT32_MAX;
}

// Build flags of a native TLAS (rebuilt every frame): prefer fast trace over fast build so RayQuery traversal
// (>5 ms/frame across 0x48/0x49/0x4f) gets higher-quality BVHs for minimal extra TLAS build cost.
inline VkBuildAccelerationStructureFlagsKHR tlas_vk_build_flags(uint32_t inputs_flags) noexcept {
    return (d3d12_to_vk_build_flags(inputs_flags) & ~VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR) |
           VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
}

struct PatchPush {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint64_t map_addr;
    uint64_t miss_addr;
    uint64_t empty_blas_addr;
    uint32_t inst_count;
    uint32_t map_count;
};
static_assert(sizeof(PatchPush) == 48);

struct PatchMissLog {
    uint32_t miss_count;
    uint32_t first_inst_idx;
    uint64_t first_blas_va;
};
static_assert(sizeof(PatchMissLog) == 16);

struct PatchCheckMissLog {
    PatchMissLog base{};
    uint32_t dangling_count = 0;
    uint32_t first_dangling_inst_idx = 0;
    uint64_t first_dangling_blas_va = 0;
    uint32_t nonfinite_count = 0;
    uint32_t first_nonfinite_inst_idx = 0;
    uint64_t first_nonfinite_blas_va = 0;
    uint32_t first_nonfinite_word = 0;
    uint32_t first_nonfinite_elem = 0;
};
static_assert(sizeof(PatchCheckMissLog) == 56);

inline constexpr VkPipelineStageFlags2 kRtBuildInputSrcStages =
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;

inline constexpr VkPipelineStageFlags2 kRtAsConsumerStages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                                                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;

// Feature-gated helpers so AS_COPY_BIT_KHR is included when VK_KHR_ray_tracing_maintenance1 is enabled and omitted
// on non-maint1 / llvmpipe devices (VUID-VkMemoryBarrier2-srcStageMask-03929).
inline constexpr VkPipelineStageFlags2 rt_build_input_src_stages(bool rt_maint1) noexcept {
    return kRtBuildInputSrcStages |
           (rt_maint1 ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR : VkPipelineStageFlags2{0});
}

inline constexpr VkPipelineStageFlags2 rt_as_consumer_stages(bool rt_maint1) noexcept {
    return kRtAsConsumerStages |
           (rt_maint1 ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR : VkPipelineStageFlags2{0});
}

inline bool va_ranges_overlap(uint64_t lo_a, uint64_t sz_a, uint64_t lo_b, uint64_t sz_b) noexcept {
    if (lo_a == lo_b)
        return true;
    const uint64_t span_a = sz_a ? sz_a : 1ull;
    const uint64_t span_b = sz_b ? sz_b : 1ull;
    return (lo_a < lo_b) ? (span_a > lo_b - lo_a) : (span_b > lo_a - lo_b);
}

template <typename Map>
inline auto overlapping_va_range(Map& map, uint64_t dest_va, uint64_t dest_size) noexcept
    -> std::pair<decltype(map.begin()), decltype(map.begin())> {
    auto entry_size = [](const auto& it) noexcept -> uint64_t { return it->second ? it->second->guest_size : 0ull; };
    auto first = map.lower_bound(dest_va);
    if (first != map.begin()) {
        auto prev = std::prev(first);
        if (va_ranges_overlap(prev->first, entry_size(prev), dest_va, dest_size))
            first = prev;
    }
    auto last = first;
    while (last != map.end() && va_ranges_overlap(last->first, entry_size(last), dest_va, dest_size))
        ++last;
    return {first, last};
}

inline void emit_mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                             VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

inline std::string format_hex(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "0x%llx", static_cast<unsigned long long>(v));
    return buf;
}

inline void stat_add_locked(std::atomic<uint64_t>& c, uint64_t delta) noexcept {
    c.store(c.load(std::memory_order_relaxed) + delta, std::memory_order_relaxed);
}

inline void stat_sub_locked(std::atomic<uint64_t>& c, uint64_t delta) noexcept {
    const uint64_t cur = c.load(std::memory_order_relaxed);
    c.store(cur >= delta ? cur - delta : 0, std::memory_order_relaxed);
}

inline void stat_set_locked(std::atomic<uint64_t>& c, uint64_t value) noexcept {
    c.store(value, std::memory_order_relaxed);
}

inline auto first_range_ending_after(std::span<const std::pair<uint64_t, uint64_t>> sorted_disjoint,
                                     uint64_t key) noexcept {
    return std::lower_bound(sorted_disjoint.begin(), sorted_disjoint.end(), key,
                            [](const std::pair<uint64_t, uint64_t>& r, uint64_t k) { return r.second <= k; });
}

inline bool is_readable_cpu_heap_span(memory::GpuMemory& gm, uint64_t va, uint64_t bytes) {
    if (!va || !bytes || bytes > UINT64_MAX - va)
        return false;
    const memory::Classification cls = gm.classification_of(va);
    if (cls.row != memory::Row::CpuHeap)
        return false;
    const uint64_t rem = gm.bytes_to_range_end(va);
    if (rem == UINT64_MAX || rem < bytes)
        return false;
    bool readable = false;
    bool is_reserved = false;
    host::mem::with_region(va, [&](const host::mem::Region& r) {
        if (va >= r.base && bytes <= r.base + r.size - va && r.backing != host::mem::Backing::Placeholder &&
            r.vis.cpu != host::mem::CpuAccess::None) {
            readable = true;
            is_reserved = (r.backing == host::mem::Backing::Reserved);
        }
    });
    if (readable && is_reserved) {
        const uint64_t p0 = va & ~(host::mem::kPageSize - 1ull);
        const uint64_t p1 = (va + bytes - 1ull) & ~(host::mem::kPageSize - 1ull);
        for (uint64_t p = p0; p <= p1; p += host::mem::kPageSize) {
            if (host::mem::frame_at(p) == 0)
                return false;
        }
    }
    return readable;
}

inline bool can_resolve_or_stage_build_input(memory::GpuMemory& gm, uint64_t va, uint64_t bytes) {
    if (!va || !bytes || bytes > UINT64_MAX - va)
        return false;
    if (gm.try_device_address(va, bytes) != 0)
        return true;
    return is_readable_cpu_heap_span(gm, va, bytes);
}

} // namespace host::gfx::rt_detail
