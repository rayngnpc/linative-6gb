#include "gfx/rt_manager.h"
#include "gfx/rt_manager_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "gfx/gfx_abi.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/memory/unmap_ranges.h"

namespace host::gfx {

using namespace rt_detail;

namespace {

static const uint32_t kPatchInstancesSpv[] = {
#include "rt_patch_instances_comp.inc"
};

static const uint32_t kPatchInstancesCheckSpv[] = {
#include "rt_patch_instances_check_comp.inc"
};

static const uint32_t kUnpackRageSpv[] = {
#include "rt_unpack_rage_comp.inc"
};

static const uint32_t kCoalescedUnpackRageSpv[] = {
#include "rt_unpack_rage_coalesced_comp.inc"
};

std::atomic<RtManager::SkipSwBvhRehydrateObserver> g_skip_sw_bvh_rehydrate_observer{nullptr};

void notify_skip_sw_bvh_rehydrate(bool effective) noexcept {
    if (const auto cb = g_skip_sw_bvh_rehydrate_observer.load(std::memory_order_acquire))
        cb(effective);
}

} // namespace

void RtManager::set_skip_sw_bvh_rehydrate_observer(SkipSwBvhRehydrateObserver cb) noexcept {
    g_skip_sw_bvh_rehydrate_observer.store(cb, std::memory_order_release);
}

void RtManager::set_skip_sw_bvh_rehydrate(bool enable) noexcept {
    skip_sw_bvh_rehydrate_.store(enable, std::memory_order_release);
    notify_skip_sw_bvh_rehydrate(skip_sw_bvh_rehydrate());
}

void RtManager::count_sw_bvh_wrapper_elision(uint64_t tlas, uint64_t blas, uint64_t refit, uint64_t copy,
                                             uint64_t postbuild, uint64_t rehydrate) noexcept {
    if (tlas)
        stats_.sw_bvh_tlas_elided.fetch_add(tlas, std::memory_order_relaxed);
    if (blas)
        stats_.sw_bvh_blas_elided.fetch_add(blas, std::memory_order_relaxed);
    if (refit)
        stats_.sw_bvh_refits_elided.fetch_add(refit, std::memory_order_relaxed);
    if (copy)
        stats_.sw_bvh_copies_elided.fetch_add(copy, std::memory_order_relaxed);
    if (postbuild)
        stats_.sw_bvh_postbuild_synthesized.fetch_add(postbuild, std::memory_order_relaxed);
    if (rehydrate)
        stats_.sw_bvh_rehydrate_elided.fetch_add(rehydrate, std::memory_order_relaxed);
}

RtManager::Stats RtManager::AtomicStats::snapshot() const noexcept {
    Stats s{};
    s.sw_bvh_tlas_elided = sw_bvh_tlas_elided.load(std::memory_order_relaxed);
    s.sw_bvh_blas_elided = sw_bvh_blas_elided.load(std::memory_order_relaxed);
    s.sw_bvh_refits_elided = sw_bvh_refits_elided.load(std::memory_order_relaxed);
    s.sw_bvh_copies_elided = sw_bvh_copies_elided.load(std::memory_order_relaxed);
    s.sw_bvh_postbuild_synthesized = sw_bvh_postbuild_synthesized.load(std::memory_order_relaxed);
    s.sw_bvh_rehydrate_elided = sw_bvh_rehydrate_elided.load(std::memory_order_relaxed);
    s.live_blases = live_blases.load(std::memory_order_relaxed);
    s.live_tlases = live_tlases.load(std::memory_order_relaxed);
    s.retired_pending = retired_pending.load(std::memory_order_relaxed);
    s.retired_destroyed = retired_destroyed.load(std::memory_order_relaxed);
    s.builds = builds.load(std::memory_order_relaxed);
    s.updates = updates.load(std::memory_order_relaxed);
    s.rebuilds_from_geometry = rebuilds_from_geometry.load(std::memory_order_relaxed);
    s.copies = copies.load(std::memory_order_relaxed);
    s.tlas_publishes = tlas_publishes.load(std::memory_order_relaxed);
    s.tlas_slots_live = tlas_slots_live.load(std::memory_order_relaxed);
    s.tlas_pinned_blases = tlas_pinned_blases.load(std::memory_order_relaxed);
    s.compact_queries_invalidated = compact_queries_invalidated.load(std::memory_order_relaxed);
    s.compact_fallback_full_size = compact_fallback_full_size.load(std::memory_order_relaxed);
    s.missing_blas_instances = missing_blas_instances.load(std::memory_order_relaxed);
    s.as_slabs_live = as_slabs_live.load(std::memory_order_relaxed);
    s.as_slab_bytes = as_slab_bytes.load(std::memory_order_relaxed);
    s.as_slab_used_bytes = as_slab_used_bytes.load(std::memory_order_relaxed);
    s.blas_pool_entries = blas_pool_entries.load(std::memory_order_relaxed);
    s.blas_pool_bytes = blas_pool_bytes.load(std::memory_order_relaxed);
    s.blas_pool_evictions = blas_pool_evictions.load(std::memory_order_relaxed);
    s.transient_dev_slabs_live = transient_dev_slabs_live.load(std::memory_order_relaxed);
    s.transient_dev_slab_bytes = transient_dev_slab_bytes.load(std::memory_order_relaxed);
    s.transient_host_slabs_live = transient_host_slabs_live.load(std::memory_order_relaxed);
    s.transient_host_slab_bytes = transient_host_slab_bytes.load(std::memory_order_relaxed);
    s.transient_leases = transient_leases.load(std::memory_order_relaxed);
    s.vk_allocs = vk_allocs.load(std::memory_order_relaxed);
    s.vk_frees = vk_frees.load(std::memory_order_relaxed);
    s.overlap_evictions = overlap_evictions.load(std::memory_order_relaxed);
    s.blas_map_uploads = blas_map_uploads.load(std::memory_order_relaxed);
    s.blas_map_reuses = blas_map_reuses.load(std::memory_order_relaxed);
    s.spare_slab_hits = spare_slab_hits.load(std::memory_order_relaxed);
    s.sync_slab_allocs = sync_slab_allocs.load(std::memory_order_relaxed);
    s.blas_build_batches = blas_build_batches.load(std::memory_order_relaxed);
    s.tlas_build_batches = tlas_build_batches.load(std::memory_order_relaxed);
    s.copy_batches = copy_batches.load(std::memory_order_relaxed);
    s.unpack_batches = unpack_batches.load(std::memory_order_relaxed);
    s.unpack_dispatches = unpack_dispatches.load(std::memory_order_relaxed);
    s.blas_build_size_cache_hits = blas_build_size_cache_hits.load(std::memory_order_relaxed);
    s.blas_build_size_cache_misses = blas_build_size_cache_misses.load(std::memory_order_relaxed);
    s.tlas_build_size_cache_hits = tlas_build_size_cache_hits.load(std::memory_order_relaxed);
    s.tlas_build_size_cache_misses = tlas_build_size_cache_misses.load(std::memory_order_relaxed);
    s.compact_queries_harvested = compact_queries_harvested.load(std::memory_order_relaxed);
    s.blas_in_place_updates = blas_in_place_updates.load(std::memory_order_relaxed);
    s.blas_pingpong_reuses = blas_pingpong_reuses.load(std::memory_order_relaxed);
    s.unpack_ib_cache_hits = unpack_ib_cache_hits.load(std::memory_order_relaxed);
    s.unpack_coalesced_batches = unpack_coalesced_batches.load(std::memory_order_relaxed);
    s.blas_fast_build_promoted = blas_fast_build_promoted.load(std::memory_order_relaxed);
    s.tlas_narrow_publish_barriers = tlas_narrow_publish_barriers.load(std::memory_order_relaxed);
    s.inv_checks_run = inv_checks_run.load(std::memory_order_relaxed);
    s.inv_tlas_samples = inv_tlas_samples.load(std::memory_order_relaxed);
    s.inv_refit_topology_mismatch = inv_refit_topology_mismatch.load(std::memory_order_relaxed);
    s.inv_dangling_blas_ref = inv_dangling_blas_ref.load(std::memory_order_relaxed);
    s.inv_nonfinite_transform = inv_nonfinite_transform.load(std::memory_order_relaxed);
    s.inv_evicted_blas_in_tlas = inv_evicted_blas_in_tlas.load(std::memory_order_relaxed);
    return s;
}

void RtManager::AtomicStats::reset_live_gauges_locked() noexcept {
    stat_set_locked(live_blases, 0);
    stat_set_locked(live_tlases, 0);
    stat_set_locked(tlas_pinned_blases, 0);
    stat_set_locked(retired_pending, 0);
    stat_set_locked(tlas_slots_live, 0);
    stat_set_locked(as_slabs_live, 0);
    stat_set_locked(as_slab_bytes, 0);
    stat_set_locked(as_slab_used_bytes, 0);
    stat_set_locked(blas_pool_entries, 0);
    stat_set_locked(blas_pool_bytes, 0);
    stat_set_locked(transient_dev_slabs_live, 0);
    stat_set_locked(transient_dev_slab_bytes, 0);
    stat_set_locked(transient_host_slabs_live, 0);
    stat_set_locked(transient_host_slab_bytes, 0);
    stat_set_locked(transient_leases, 0);
}

void RtManager::refresh_va_bounds_locked() noexcept {
    uint64_t min_va = UINT64_MAX;
    uint64_t max_va = 0;
    auto add_span = [&](uint64_t va, uint64_t bytes) noexcept {
        if (!va)
            return;
        min_va = std::min(min_va, va);
        const uint64_t len = bytes ? bytes : 1ull;
        const uint64_t end_va = (va <= UINT64_MAX - len) ? (va + len - 1ull) : UINT64_MAX;
        max_va = std::max(max_va, end_va);
    };
    for (const auto& [va, obj] : blases_)
        add_span(va, obj ? obj->guest_size : 1ull);
    for (const auto& [va, obj] : tlases_)
        add_span(va, obj ? obj->guest_size : 1ull);
    for (const auto& [va, slot_idx] : tlas_va_to_slot_)
        add_span(va, slot_idx < kRtTlasMaxSlots ? tlas_slots_[slot_idx].guest_size : 1ull);
    if (!ib_cache_.empty()) {
        const uint64_t ib_lo = ib_cache_.min_va();
        const uint64_t ib_hi = ib_cache_.max_va();
        if (ib_lo)
            min_va = std::min(min_va, ib_lo);
        if (ib_hi)
            max_va = std::max(max_va, ib_hi);
    }
    if (va_bounds_.min_va.load(std::memory_order_relaxed) == min_va &&
        va_bounds_.max_va.load(std::memory_order_relaxed) == max_va) {
        return;
    }
    const uint64_t seq = va_bounds_.seq.load(std::memory_order_relaxed);
    va_bounds_.seq.store(seq + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    va_bounds_.min_va.store(min_va, std::memory_order_relaxed);
    va_bounds_.max_va.store(max_va, std::memory_order_relaxed);
    va_bounds_.seq.store(seq + 2, std::memory_order_release);
}

void RtManager::expand_va_bounds_locked(uint64_t lo_va, uint64_t hi_va) noexcept {
    const uint64_t cur_min = va_bounds_.min_va.load(std::memory_order_relaxed);
    const uint64_t cur_max = va_bounds_.max_va.load(std::memory_order_relaxed);
    const uint64_t next_min = std::min(cur_min, lo_va);
    const uint64_t next_max = std::max(cur_max, hi_va);
    if (__builtin_expect(next_min == cur_min && next_max == cur_max, 1))
        return;
    const uint64_t seq = va_bounds_.seq.load(std::memory_order_relaxed);
    va_bounds_.seq.store(seq + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    va_bounds_.min_va.store(next_min, std::memory_order_relaxed);
    va_bounds_.max_va.store(next_max, std::memory_order_relaxed);
    va_bounds_.seq.store(seq + 2, std::memory_order_release);
}

bool RtManager::read_va_bounds_lockfree(uint64_t& lo_bound, uint64_t& hi_bound) const noexcept {
    const uint64_t s1 = va_bounds_.seq.load(std::memory_order_acquire);
    if ((s1 & 1u) != 0u)
        return false;
    lo_bound = va_bounds_.min_va.load(std::memory_order_relaxed);
    hi_bound = va_bounds_.max_va.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    return va_bounds_.seq.load(std::memory_order_relaxed) == s1;
}

bool RtManager::may_have_tracked_vas_lockfree() const noexcept {
    uint64_t lo_bound = 0, hi_bound = 0;
    if (!read_va_bounds_lockfree(lo_bound, hi_bound))
        return true;
    return lo_bound <= hi_bound;
}

bool RtManager::va_bounds_disjoint_batch_lockfree(
    std::span<const std::pair<uint64_t, uint64_t>> sorted_disjoint) const noexcept {
    if (sorted_disjoint.empty())
        return true;
    uint64_t lo_bound = 0, hi_bound = 0;
    if (!read_va_bounds_lockfree(lo_bound, hi_bound))
        return false;
    if (lo_bound > hi_bound)
        return true;
    if (sorted_disjoint.back().second <= lo_bound || sorted_disjoint.front().first > hi_bound)
        return true;
    if (sorted_disjoint.size() == 1)
        return false;
    auto it = first_range_ending_after(sorted_disjoint, lo_bound);
    return it == sorted_disjoint.end() || it->first > hi_bound;
}

bool RtManager::va_bounds_disjoint_index_lockfree(const memory::UnmapIntervalIndex& index) const noexcept {
    if (index.spans.empty())
        return true;
    uint64_t lo_bound = 0, hi_bound = 0;
    if (!read_va_bounds_lockfree(lo_bound, hi_bound))
        return false;
    if (lo_bound > hi_bound)
        return true;
    if (index.spans.back().hi < lo_bound || index.spans.front().va > hi_bound)
        return true;
    if (index.spans.size() == 1u)
        return false;
    auto it = std::lower_bound(index.spans.begin(), index.spans.end(), lo_bound,
                               [](const memory::CoalescedUnmapSpan& sp, uint64_t key) noexcept { return sp.hi < key; });
    return it == index.spans.end() || it->va > hi_bound;
}

bool RtManager::ensure_empty_blas_handle_locked() {
    if (empty_blas_handle_ != VK_NULL_HANDLE)
        return true;
    VkAccelerationStructureBuildGeometryInfoKHR ebgi{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    ebgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    ebgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    ebgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    ebgi.geometryCount = 0;
    ebgi.pGeometries = nullptr;
    VkAccelerationStructureBuildSizesInfoKHR esizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    fn_get_build_sizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &ebgi, nullptr, &esizes);
    if (!alloc_as_slice_locked(std::max<VkDeviceSize>(esizes.accelerationStructureSize, 256), empty_blas_storage_))
        return false;
    VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.buffer = empty_blas_storage_.buffer;
    asci.offset = empty_blas_storage_.offset;
    asci.size = esizes.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (fn_create_as_(device_, &asci, nullptr, &empty_blas_handle_) != VK_SUCCESS) {
        free_as_slice_locked(empty_blas_storage_);
        empty_blas_storage_ = {};
        return false;
    }
    VkAccelerationStructureDeviceAddressInfoKHR dai{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    dai.accelerationStructure = empty_blas_handle_;
    empty_blas_addr_ = fn_get_as_addr_(device_, &dai);
    empty_blas_scratch_bytes_ = std::max<VkDeviceSize>(esizes.buildScratchSize, 256);
    empty_blas_built_ = false;
    return empty_blas_addr_ != 0;
}

RtManager::~RtManager() {
    shutdown();
}

bool RtManager::init(VkPhysicalDevice phys, VkDevice device, memory::CardMemory& card,
                     std::function<uint64_t()> submitted, std::function<uint64_t()> completed, std::string& why,
                     bool allow_position_fetch, const RtConfig& config, VkPipelineStageFlags2 graphics_shader_stages,
                     bool rt_maintenance1) {
    phys_ = phys;
    device_ = device;
    card_ = &card;
    submitted_ = std::move(submitted);
    completed_ = std::move(completed);
    shutting_down_ = false;
    allow_position_fetch_ = allow_position_fetch;
    no_update_compaction_ = config.no_update_compaction;
    if (!phys_ || !device_) {
        why = "RtManager: null Vulkan physical or logical device";
        return false;
    }
    rt_maintenance1_ = rt_maintenance1;
    graphics_shader_stages_ = graphics_shader_stages
                                  ? graphics_shader_stages
                                  : (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);

#define LOAD_RT(dst, name)                                                                                             \
    dst = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device_, #name));                                           \
    if (!dst) {                                                                                                        \
        why = std::string("missing RT device function ") + #name;                                                      \
        shutdown();                                                                                                    \
        return false;                                                                                                  \
    }
    LOAD_RT(fn_create_as_, vkCreateAccelerationStructureKHR);
    LOAD_RT(fn_destroy_as_, vkDestroyAccelerationStructureKHR);
    LOAD_RT(fn_get_as_addr_, vkGetAccelerationStructureDeviceAddressKHR);
    LOAD_RT(fn_get_build_sizes_, vkGetAccelerationStructureBuildSizesKHR);
    LOAD_RT(fn_cmd_build_as_, vkCmdBuildAccelerationStructuresKHR);
    LOAD_RT(fn_cmd_copy_as_, vkCmdCopyAccelerationStructureKHR);
    LOAD_RT(fn_cmd_write_props_, vkCmdWriteAccelerationStructuresPropertiesKHR);
#undef LOAD_RT

    VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &as_props};
    vkGetPhysicalDeviceProperties2(phys_, &p2);
    scratch_align_ = std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 256);

    // Instance-patcher compute pipeline (0 descriptor sets, 40-byte push constants, pure BDA).
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PatchPush)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device_, &plci, nullptr, &patch_layout_) != VK_SUCCESS) {
        why = "RtManager: vkCreatePipelineLayout failed";
        shutdown();
        return false;
    }
    {
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &sg;
        vkGetPhysicalDeviceProperties2(phys_, &p2);
        constexpr VkSubgroupFeatureFlags kNeedSg = VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        if ((sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 || (sg.supportedOperations & kNeedSg) != kNeedSg) {
            why = "RtManager: compute subgroup ballot/arithmetic required for rt_patch_instances.comp";
            shutdown();
            return false;
        }
    }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kPatchInstancesSpv);
    smci.pCode = kPatchInstancesSpv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &smci, nullptr, &sm) != VK_SUCCESS) {
        why = "RtManager: vkCreateShaderModule failed";
        shutdown();
        return false;
    }
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  nullptr,
                  0,
                  VK_SHADER_STAGE_COMPUTE_BIT,
                  sm,
                  "main",
                  nullptr};
    cpci.layout = patch_layout_;
    const VkResult pr = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &patch_pipe_);
    vkDestroyShaderModule(device_, sm, nullptr);
    if (pr != VK_SUCCESS) {
        why = "RtManager: vkCreateComputePipelines failed";
        shutdown();
        return false;
    }

    // RAGE custom geometry unpack compute pipeline (ifmt=53 meshlet IB, vfmt=16 quantized VB; pure BDA).
    {
        VkPushConstantRange upcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(UnpackRagePush)};
        VkPipelineLayoutCreateInfo uplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        uplci.pushConstantRangeCount = 1;
        uplci.pPushConstantRanges = &upcr;
        if (vkCreatePipelineLayout(device_, &uplci, nullptr, &unpack_layout_) != VK_SUCCESS) {
            why = "RtManager: unpack vkCreatePipelineLayout failed";
            shutdown();
            return false;
        }
        VkShaderModuleCreateInfo usmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        usmci.codeSize = sizeof(kUnpackRageSpv);
        usmci.pCode = kUnpackRageSpv;
        VkShaderModule usm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &usmci, nullptr, &usm) != VK_SUCCESS) {
            why = "RtManager: unpack vkCreateShaderModule failed";
            shutdown();
            return false;
        }
        VkComputePipelineCreateInfo ucpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ucpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                       nullptr,
                       0,
                       VK_SHADER_STAGE_COMPUTE_BIT,
                       usm,
                       "main",
                       nullptr};
        ucpci.layout = unpack_layout_;
        const VkResult upr = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ucpci, nullptr, &unpack_pipe_);
        vkDestroyShaderModule(device_, usm, nullptr);
        if (upr != VK_SUCCESS) {
            why = "RtManager: unpack vkCreateComputePipelines failed";
            shutdown();
            return false;
        }
    }

    // Persistent GPU-ordered native-address slot buffer (kRtTlasMaxSlots x 8 B starting at kRtTlasSlotBaseOffset).
    const VkDeviceSize slot_buf_bytes =
        align_up(VkDeviceSize(kRtTlasSlotBaseOffset) + VkDeviceSize(kRtTlasMaxSlots) * kRtTlasSlotAlignment, 256ull);
    if (!alloc_buf(slot_buf_bytes, kTlasSlotBufUsage, /*host_visible=*/true, /*prefer_device_local=*/true,
                   tlas_slot_buf_, "RT native TLAS slot table")) {
        why = "RtManager: native TLAS slot buffer allocation failed";
        shutdown();
        return false;
    }
    std::memset(tlas_slot_buf_.map, 0, size_t(tlas_slot_buf_.size));
    for (auto& s : tlas_slots_)
        s = {};
    tlas_va_to_slot_.clear();
    tlas_slot_scan_cursor_ = 0;
    pending_tlas_slot_clears_.clear();
    pending_tlas_table_publish_ = false;
    pending_tlas_table_publish_atomic_.store(false, std::memory_order_release);

    // Compaction size query pool (host-reset enabled by VkDeviceContext).
    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    qpci.queryCount = kCompactQueries;
    if (vkCreateQueryPool(device_, &qpci, nullptr, &compact_pool_) != VK_SUCCESS) {
        why = "RtManager: compaction query pool creation failed";
        shutdown();
        return false;
    }
    vkResetQueryPool(device_, compact_pool_, 0, kCompactQueries);
    for (auto& cs : compact_slots_)
        cs = {};

    refresh_va_bounds_locked();
    skip_sw_bvh_rehydrate_.store(true, std::memory_order_release);
    check_invariants_ = config.check_invariants;
    tlas_check_interval_ = std::max<uint32_t>(config.tlas_check_interval, 1u);
    tlas_check_seq_ = 0;

    if (check_invariants_) {
        VkShaderModuleCreateInfo csmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        csmci.codeSize = sizeof(kPatchInstancesCheckSpv);
        csmci.pCode = kPatchInstancesCheckSpv;
        VkShaderModule csm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &csmci, nullptr, &csm) != VK_SUCCESS) {
            why = "RtManager: checking patch vkCreateShaderModule failed";
            shutdown();
            return false;
        }
        VkComputePipelineCreateInfo ccpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ccpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                       nullptr,
                       0,
                       VK_SHADER_STAGE_COMPUTE_BIT,
                       csm,
                       "main",
                       nullptr};
        ccpci.layout = patch_layout_;
        const VkResult cpr = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ccpci, nullptr, &patch_check_pipe_);
        vkDestroyShaderModule(device_, csm, nullptr);
        if (cpr != VK_SUCCESS) {
            why = "RtManager: checking patch vkCreateComputePipelines failed";
            shutdown();
            return false;
        }
    }

    {
        VkPushConstantRange cupcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CoalescedUnpackPush)};
        VkPipelineLayoutCreateInfo cuplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        cuplci.pushConstantRangeCount = 1;
        cuplci.pPushConstantRanges = &cupcr;
        if (vkCreatePipelineLayout(device_, &cuplci, nullptr, &coalesced_unpack_layout_) != VK_SUCCESS) {
            why = "RtManager: coalesced unpack vkCreatePipelineLayout failed";
            shutdown();
            return false;
        }
        VkShaderModuleCreateInfo cusmci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        cusmci.codeSize = sizeof(kCoalescedUnpackRageSpv);
        cusmci.pCode = kCoalescedUnpackRageSpv;
        VkShaderModule cusm = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &cusmci, nullptr, &cusm) != VK_SUCCESS) {
            why = "RtManager: coalesced unpack vkCreateShaderModule failed";
            shutdown();
            return false;
        }
        VkComputePipelineCreateInfo cucpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cucpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        nullptr,
                        0,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        cusm,
                        "main",
                        nullptr};
        cucpci.layout = coalesced_unpack_layout_;
        const VkResult cupr =
            vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cucpci, nullptr, &coalesced_unpack_pipe_);
        vkDestroyShaderModule(device_, cusm, nullptr);
        if (cupr != VK_SUCCESS) {
            why = "RtManager: coalesced unpack vkCreateComputePipelines failed";
            shutdown();
            return false;
        }
    }

    const PoolCaps caps = compute_pool_caps(card_->device_heap_size());
    blas_pool_max_entries_ = caps.blas_max_entries;
    blas_pool_max_bytes_ = caps.blas_max_bytes;
    tlas_pool_max_entries_ = caps.tlas_max_entries;
    tlas_pool_max_bytes_ = caps.tlas_max_bytes;
    ib_cache_max_bytes_ = caps.ib_cache_max_bytes;

    ready_ = true;
    notify_skip_sw_bvh_rehydrate(skip_sw_bvh_rehydrate());
    start_prewarm_worker();
    request_prewarm_async(/*want_as=*/true, /*want_dev=*/true, /*want_host=*/true);
    return true;
}

void RtManager::shutdown() {
    stop_prewarm_worker();
    std::vector<std::shared_ptr<NativeAsObj>> drop_objs;
    {
        std::lock_guard lk(mutex_);
        ready_ = false;
        skip_sw_bvh_rehydrate_.store(false, std::memory_order_release);
        check_invariants_ = false;
        tlas_check_interval_ = 16;
        tlas_check_seq_ = 0;
        shutting_down_ = true;
        for (auto& b : spare_as_bufs_)
            destroy_buf_now(b);
        spare_as_bufs_.clear();
        spare_as_count_.store(0, std::memory_order_relaxed);
        for (auto& b : spare_dev_transient_bufs_)
            destroy_buf_now(b);
        spare_dev_transient_bufs_.clear();
        spare_dev_transient_count_.store(0, std::memory_order_relaxed);
        blas_scratch_batch_.clear();
        blas_scratch_geoms_.clear();
        blas_scratch_ranges_.clear();
        blas_scratch_guest_meta_.clear();
        blas_scratch_max_prims_.clear();
        blas_scratch_unpacks_.clear();
        blas_scratch_unpack_dedup_.clear();
        blas_scratch_dest_ranges_.clear();
        blas_scratch_src_vas_.clear();
        blas_scratch_bgis_.clear();
        blas_scratch_p_ranges_.clear();
        blas_scratch_displaced_.clear();
        blas_scratch_compact_writes_.clear();
        blas_scratch_run_handles_.clear();
        if (spare_host_transient_buf_.has_value()) {
            destroy_buf_now(*spare_host_transient_buf_);
            spare_host_transient_buf_.reset();
        }
        // Destroy all live AS handles first (before freeing their backing slabs), clearing handles so deleters no-op.
        auto clear_snap = [&](std::shared_ptr<const BlasSnapshot>& snap) {
            if (!snap)
                return;
            for (const auto& pb : snap->objs) {
                if (pb) {
                    if (pb->handle)
                        fn_destroy_as_(device_, pb->handle, nullptr);
                    pb->handle = VK_NULL_HANDLE;
                    pb->storage = {};
                }
            }
            snap.reset();
        };
        auto clear_obj = [&](std::shared_ptr<NativeAsObj>& obj) {
            if (!obj)
                return;
            for (auto& pb : obj->pinned_blases) {
                if (pb) {
                    if (pb->handle)
                        fn_destroy_as_(device_, pb->handle, nullptr);
                    pb->handle = VK_NULL_HANDLE;
                    pb->storage = {};
                    for (auto& nested : pb->pinned_blases) {
                        if (nested) {
                            if (nested->handle)
                                fn_destroy_as_(device_, nested->handle, nullptr);
                            nested->handle = VK_NULL_HANDLE;
                            nested->storage = {};
                        }
                    }
                    pb->pinned_blases.clear();
                }
            }
            obj->pinned_blases.clear();
            clear_snap(obj->pinned_snapshot);
            if (obj->handle)
                fn_destroy_as_(device_, obj->handle, nullptr);
            obj->handle = VK_NULL_HANDLE;
            obj->storage = {};
            drop_objs.push_back(std::move(obj));
        };
        for (auto& obj : pending_unmap_tlas_pins_)
            clear_obj(obj);
        pending_unmap_tlas_pins_.clear();
        for (auto& snap : deferred_dropped_snaps_)
            clear_snap(snap);
        deferred_dropped_snaps_.clear();
        for (auto& obj : deferred_dropped_objs_)
            clear_obj(obj);
        deferred_dropped_objs_.clear();
        clear_snap(blas_snapshot_);
        blas_snapshot_dirty_ = false;
        blas_flat_entries_.clear();
        blas_flat_ptrs_.clear();
        blas_flat_dirty_ = false;
        evicted_blas_va_state_.clear();
        evicted_blas_va_order_.clear();
        for (auto& [va, obj] : tlases_) {
            if (obj)
                obj->in_tlases_map = false;
            clear_obj(obj);
        }
        tlases_.clear();
        for (auto& [va, obj] : blases_)
            clear_obj(obj);
        blases_.clear();
        for (auto& r : retired_) {
            if (r.as)
                fn_destroy_as_(device_, r.as, nullptr);
            r = {};
            stat_add_locked(stats_.retired_destroyed, 1);
        }
        retired_.clear();
        min_retired_serial_.store(UINT64_MAX, std::memory_order_release);
        for (auto& re : reusable_blas_pool_) {
            unpool_blas_locked(re);
            if (re.handle)
                fn_destroy_as_(device_, re.handle, nullptr);
            free_as_slice_locked(re.storage);
        }
        reusable_blas_pool_.clear();
        reusable_blas_by_size_.clear();
        for (auto& re : reusable_tlas_pool_) {
            if (re.handle)
                fn_destroy_as_(device_, re.handle, nullptr);
            free_as_slice_locked(re.storage);
        }
        reusable_tlas_pool_.clear();
        reusable_tlas_pool_bytes_ = 0;
        if (empty_blas_handle_) {
            fn_destroy_as_(device_, empty_blas_handle_, nullptr);
            empty_blas_handle_ = VK_NULL_HANDLE;
            free_as_slice_locked(empty_blas_storage_);
            empty_blas_storage_ = {};
            empty_blas_addr_ = 0;
            empty_blas_scratch_bytes_ = 0;
            empty_blas_built_ = false;
        }
        for (auto& slab : as_slabs_)
            destroy_buf_now(slab.buf);
        as_slabs_.clear();
        for (auto& slab : dev_transient_slabs_)
            destroy_buf_now(slab.buf);
        dev_transient_slabs_.clear();
        for (auto& slab : host_transient_slabs_)
            destroy_buf_now(slab.buf);
        host_transient_slabs_.clear();
        if (blas_map_pool_) {
            std::vector<GpuBuf> map_bufs;
            {
                std::lock_guard plk(blas_map_pool_->mu);
                blas_map_pool_->closed = true;
                map_bufs.swap(blas_map_pool_->free_bufs);
            }
            for (auto& mb : map_bufs)
                destroy_buf_now(mb);
            blas_map_pool_.reset();
        }
        for (auto& cs : compact_slots_)
            cs = {};
        tlas_build_size_cache_.clear();
        if (compact_pool_) {
            vkDestroyQueryPool(device_, compact_pool_, nullptr);
            compact_pool_ = VK_NULL_HANDLE;
        }
        if (tlas_slot_buf_.buffer || tlas_slot_buf_.memory)
            destroy_buf_now(tlas_slot_buf_);
        for (auto& s : tlas_slots_)
            s = {};
        tlas_va_to_slot_.clear();
        tlas_slot_scan_cursor_ = 0;
        pending_tlas_slot_clears_.clear();
        pending_tlas_table_publish_ = false;
        pending_tlas_table_publish_atomic_.store(false, std::memory_order_release);
        if (coalesced_unpack_pipe_) {
            vkDestroyPipeline(device_, coalesced_unpack_pipe_, nullptr);
            coalesced_unpack_pipe_ = VK_NULL_HANDLE;
        }
        if (coalesced_unpack_layout_) {
            vkDestroyPipelineLayout(device_, coalesced_unpack_layout_, nullptr);
            coalesced_unpack_layout_ = VK_NULL_HANDLE;
        }
        ib_cache_.clear();
        ib_va_min_ = UINT64_MAX;
        ib_va_max_ = 0;
        ib_cache_total_bytes_ = 0;
        if (ib_cache_slab_.buffer)
            destroy_buf_now(ib_cache_slab_);
        for (auto& old : ib_cache_old_slabs_)
            destroy_buf_now(old);
        ib_cache_old_slabs_.clear();
        ib_cache_cursor_ = 0;
        if (unpack_pipe_) {
            vkDestroyPipeline(device_, unpack_pipe_, nullptr);
            unpack_pipe_ = VK_NULL_HANDLE;
        }
        if (unpack_layout_) {
            vkDestroyPipelineLayout(device_, unpack_layout_, nullptr);
            unpack_layout_ = VK_NULL_HANDLE;
        }
        if (patch_check_pipe_) {
            vkDestroyPipeline(device_, patch_check_pipe_, nullptr);
            patch_check_pipe_ = VK_NULL_HANDLE;
        }
        if (patch_pipe_) {
            vkDestroyPipeline(device_, patch_pipe_, nullptr);
            patch_pipe_ = VK_NULL_HANDLE;
        }
        if (patch_layout_) {
            vkDestroyPipelineLayout(device_, patch_layout_, nullptr);
            patch_layout_ = VK_NULL_HANDLE;
        }
        device_ = VK_NULL_HANDLE;
        card_ = nullptr;
        rt_maintenance1_ = false;
        graphics_shader_stages_ = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        stats_.reset_live_gauges_locked();
        refresh_va_bounds_locked();
    }
    drop_objs.clear();
    notify_skip_sw_bvh_rehydrate(false);
}

RtManager::Stats RtManager::stats() const {
    std::lock_guard lk(mutex_);
    Stats s = stats_.snapshot();
    // Independently recompute live container gauges under mutex_ so locked stats() cross-checks the O(1) delta
    // counters read by stats_lockfree().
    s.live_blases = blases_.size();
    s.live_tlases = tlases_.size();
    s.tlas_slots_live = tlas_va_to_slot_.size();
    s.tlas_pinned_blases = 0;
    for (const auto& [va, obj] : tlases_)
        if (obj)
            s.tlas_pinned_blases += obj->pinned_blases.size();
    s.retired_pending = retired_.size();
    s.as_slabs_live = as_slabs_.size();
    s.as_slab_bytes = 0;
    s.as_slab_used_bytes = 0;
    for (const auto& sl : as_slabs_) {
        s.as_slab_bytes += sl.buf.size;
        s.as_slab_used_bytes += sl.used_bytes;
    }
    s.blas_pool_entries = reusable_blas_pool_.size();
    s.blas_pool_bytes = reusable_blas_pool_bytes_;
    s.transient_dev_slabs_live = dev_transient_slabs_.size();
    s.transient_dev_slab_bytes = 0;
    s.transient_leases = 0;
    for (const auto& sl : dev_transient_slabs_) {
        s.transient_dev_slab_bytes += sl.buf.size;
        s.transient_leases += sl.in_flight;
    }
    s.transient_host_slabs_live = host_transient_slabs_.size();
    s.transient_host_slab_bytes = 0;
    for (const auto& sl : host_transient_slabs_) {
        s.transient_host_slab_bytes += sl.buf.size;
        s.transient_leases += sl.in_flight;
    }
    return s;
}

RtManager::Stats RtManager::stats_lockfree() const noexcept {
    return stats_.snapshot();
}

std::string format_rt_manager_stats(const RtManager::Stats& s) {
    char buf[1280];
    std::snprintf(
        buf, sizeof buf,
        "RtManager: blas=%llu tlas=%llu(pin=%llu) retired=%llu/%llu builds=%llu upd=%llu rehyd=%llu copies=%llu "
        "batches(b=%llu t=%llu c=%llu u=%llu) tlas_pub=%llu blas_map(up=%llu reuse=%llu) overlap_ev=%llu "
        "slabs(as=%llu/%lluMiB used=%lluMiB pool=%llu/%lluMiB pool_evict=%llu dev=%llu/%lluMiB host=%llu/%lluKiB "
        "leases=%llu spare=%llu sync=%llu) "
        "vk_alloc=%llu vk_free=%llu size_cache(hit=%llu miss=%llu) "
        "unpack_dispatches=%llu fast_refit(in_place=%llu pingpong=%llu ib_cache=%llu coalesced=%llu fast_build=%llu "
        "narrow_pub=%llu)",
        static_cast<unsigned long long>(s.live_blases), static_cast<unsigned long long>(s.live_tlases),
        static_cast<unsigned long long>(s.tlas_pinned_blases), static_cast<unsigned long long>(s.retired_pending),
        static_cast<unsigned long long>(s.retired_destroyed), static_cast<unsigned long long>(s.builds),
        static_cast<unsigned long long>(s.updates), static_cast<unsigned long long>(s.rebuilds_from_geometry),
        static_cast<unsigned long long>(s.copies), static_cast<unsigned long long>(s.blas_build_batches),
        static_cast<unsigned long long>(s.tlas_build_batches), static_cast<unsigned long long>(s.copy_batches),
        static_cast<unsigned long long>(s.unpack_batches), static_cast<unsigned long long>(s.tlas_publishes),
        static_cast<unsigned long long>(s.blas_map_uploads), static_cast<unsigned long long>(s.blas_map_reuses),
        static_cast<unsigned long long>(s.overlap_evictions), static_cast<unsigned long long>(s.as_slabs_live),
        static_cast<unsigned long long>(s.as_slab_bytes >> 20),
        static_cast<unsigned long long>(s.as_slab_used_bytes >> 20),
        static_cast<unsigned long long>(s.blas_pool_entries), static_cast<unsigned long long>(s.blas_pool_bytes >> 20),
        static_cast<unsigned long long>(s.blas_pool_evictions),
        static_cast<unsigned long long>(s.transient_dev_slabs_live),
        static_cast<unsigned long long>(s.transient_dev_slab_bytes >> 20),
        static_cast<unsigned long long>(s.transient_host_slabs_live),
        static_cast<unsigned long long>(s.transient_host_slab_bytes >> 10),
        static_cast<unsigned long long>(s.transient_leases), static_cast<unsigned long long>(s.spare_slab_hits),
        static_cast<unsigned long long>(s.sync_slab_allocs), static_cast<unsigned long long>(s.vk_allocs),
        static_cast<unsigned long long>(s.vk_frees), static_cast<unsigned long long>(s.blas_build_size_cache_hits),
        static_cast<unsigned long long>(s.blas_build_size_cache_misses),
        static_cast<unsigned long long>(s.unpack_dispatches), static_cast<unsigned long long>(s.blas_in_place_updates),
        static_cast<unsigned long long>(s.blas_pingpong_reuses),
        static_cast<unsigned long long>(s.unpack_ib_cache_hits),
        static_cast<unsigned long long>(s.unpack_coalesced_batches),
        static_cast<unsigned long long>(s.blas_fast_build_promoted),
        static_cast<unsigned long long>(s.tlas_narrow_publish_barriers));
    std::string out(buf);
    out += " sw_bvh_wrap(tlas=" + std::to_string(s.sw_bvh_tlas_elided) +
           " blas=" + std::to_string(s.sw_bvh_blas_elided) + " refit=" + std::to_string(s.sw_bvh_refits_elided) +
           " copy=" + std::to_string(s.sw_bvh_copies_elided) + " pb=" + std::to_string(s.sw_bvh_postbuild_synthesized) +
           " rehyd=" + std::to_string(s.sw_bvh_rehydrate_elided) + ")";
    const uint64_t inv_violations = s.inv_total_violations();
    if (s.inv_checks_run != 0 || inv_violations != 0) {
        out += " rt_invariants(checks=" + std::to_string(s.inv_checks_run) +
               " tlas_samples=" + std::to_string(s.inv_tlas_samples) + " violations=" + std::to_string(inv_violations) +
               " refit_mismatch=" + std::to_string(s.inv_refit_topology_mismatch) +
               " dangling_blas=" + std::to_string(s.inv_dangling_blas_ref) +
               " nonfinite_xform=" + std::to_string(s.inv_nonfinite_transform) +
               " evicted_in_tlas=" + std::to_string(s.inv_evicted_blas_in_tlas) + ")";
    }
    return out;
}

RtManager::Stats rt_manager_stats_lockfree(const RtManager& rt) noexcept {
    return rt.stats_lockfree();
}

std::string format_rt_diag() {
    const RtDiagCounters& d = rt_diag();
    const auto v = [](const std::atomic<uint64_t>& a) { return static_cast<unsigned long long>(a.load(std::memory_order_relaxed)); };
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "rtdiag: pref_mode=%d blas_ops=%llu upd_req=%llu upd_done=%llu upd_fell_back=%llu rebuild_existing=%llu "
                  "updatable(ops=%llu game_fast_trace=%llu game_fast_build=%llu) "
                  "static(ops=%llu game_fast_trace=%llu game_fast_build=%llu compact=%llu) "
                  "geoms=%llu opaque=%llu aabb=%llu",
                  rt_updatable_pref_mode(), v(d.blas_ops), v(d.upd_req), v(d.upd_done), v(d.upd_fell_back),
                  v(d.rebuild_existing), v(d.au_ops), v(d.au_fast_trace), v(d.au_fast_build), v(d.st_ops),
                  v(d.st_fast_trace), v(d.st_fast_build), v(d.st_compact), v(d.geoms), v(d.geoms_opaque), v(d.geoms_aabb));
    return buf;
}

std::string format_rt_manager_stats_lockfree(const RtManager& rt) {
    return rt.format_stats_lockfree();
}

std::string RtManager::format_stats() const {
    return format_rt_manager_stats(stats());
}

std::string RtManager::format_stats_lockfree() const {
    return format_rt_manager_stats(stats_lockfree());
}

uint64_t RtManager::va_gen(uint64_t guest_va) const {
    std::lock_guard lk(mutex_);
    auto it = va_gen_.find(guest_va);
    return it != va_gen_.end() ? it->second : 0;
}

uint64_t RtManager::native_addr(uint64_t guest_va) const {
    std::lock_guard lk(mutex_);
    if (auto it = tlases_.find(guest_va); it != tlases_.end() && it->second)
        return it->second->device_addr;
    if (auto it = blases_.find(guest_va); it != blases_.end() && it->second)
        return it->second->device_addr;
    return 0;
}

uint64_t RtManager::resolve_or_alloc_tlas_slot(uint64_t guest_va, uint64_t guest_size, uint64_t unmap_seq) {
    if (!guest_va)
        return 0;
    std::lock_guard lk(mutex_);
    if (!ready_ || !tlas_slot_buf_.address)
        return 0;
    uint32_t slot = UINT32_MAX;
    if (!alloc_or_get_tlas_slot_locked(guest_va, guest_size, unmap_seq, slot))
        return 0;
    return tlas_slot_bda_locked(slot);
}

uint64_t RtManager::tlas_slot_address(uint64_t guest_va) const {
    std::lock_guard lk(mutex_);
    auto it = tlas_va_to_slot_.find(guest_va);
    if (it == tlas_va_to_slot_.end())
        return 0;
    return tlas_slot_bda_locked(it->second);
}

uint64_t RtManager::tlas_slot_native_addr(uint64_t guest_va) const {
    std::lock_guard lk(mutex_);
    auto it = tlas_va_to_slot_.find(guest_va);
    if (it == tlas_va_to_slot_.end() || it->second >= kRtTlasMaxSlots)
        return 0;
    return tlas_slots_[it->second].native_as_addr;
}

void RtManager::tlas_slot_buffer_range(uint64_t& out_address, uint64_t& out_size) const {
    std::lock_guard lk(mutex_);
    out_address = tlas_slot_buf_.address;
    out_size = tlas_slot_buf_.address ? uint64_t(tlas_slot_buf_.size) : 0u;
}

uint32_t RtManager::live_tlas_slot_count() const {
    std::lock_guard lk(mutex_);
    return uint32_t(tlas_va_to_slot_.size());
}

RtOpResult RtManager::consume_last_async_error() {
    std::lock_guard lk(mutex_);
    RtOpResult r = std::move(last_async_error_);
    last_async_error_ = RtOpResult::success();
    return r;
}

void RtManager::report_invariant_violation(InvKind kind, uint64_t va, const char* detail) noexcept {
    char quoted[512];
    const char* qd = diag::quote(quoted, sizeof quoted, detail ? detail : "");
    switch (kind) {
    case InvKind::RefitTopologyMismatch:
        stats_.inv_refit_topology_mismatch.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_rt_invariant_violation, "kind=refit_topology_mismatch va=%#llx detail=%s",
             static_cast<unsigned long long>(va), qd);
        break;
    case InvKind::DanglingBlasRef:
        stats_.inv_dangling_blas_ref.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_rt_invariant_violation, "kind=dangling_blas_ref va=%#llx detail=%s",
             static_cast<unsigned long long>(va), qd);
        break;
    case InvKind::NonfiniteTransform:
        stats_.inv_nonfinite_transform.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_rt_invariant_violation, "kind=nonfinite_transform va=%#llx detail=%s",
             static_cast<unsigned long long>(va), qd);
        break;
    case InvKind::EvictedBlasInTlas:
        stats_.inv_evicted_blas_in_tlas.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_rt_invariant_violation, "kind=evicted_blas_in_tlas va=%#llx detail=%s",
             static_cast<unsigned long long>(va), qd);
        break;
    }
}

void RtManager::record_evicted_blas_va_locked(uint64_t va, EvictReason reason) {
    if (!va)
        return;
    auto it = evicted_blas_va_state_.find(va);
    if (it != evicted_blas_va_state_.end()) {
        it->second = reason;
        return;
    }
    while (evicted_blas_va_order_.size() >= kMaxEvictedBlasVaHistory) {
        const uint64_t old_va = evicted_blas_va_order_.front();
        evicted_blas_va_order_.pop_front();
        evicted_blas_va_state_.erase(old_va);
    }
    evicted_blas_va_order_.push_back(va);
    evicted_blas_va_state_.emplace(va, reason);
}

const char* RtManager::lookup_evicted_blas_reason_locked(uint64_t va) const noexcept {
    const auto it = evicted_blas_va_state_.find(va);
    if (it == evicted_blas_va_state_.end())
        return "unknown";
    return it->second == EvictReason::OverlapEvicted ? "overlap_evicted" : "retired_unmapped";
}

const char* RtManager::active_handle_conflict_locked(VkAccelerationStructureKHR handle,
                                                     bool include_blases_and_snapshot) const noexcept {
    if (handle == VK_NULL_HANDLE)
        return nullptr;
    if (include_blases_and_snapshot) {
        for (const auto& [va, obj] : blases_) {
            if (obj && obj->handle == handle)
                return "live_blas";
        }
        if (blas_snapshot_) {
            for (const auto& obj : blas_snapshot_->objs) {
                if (obj && obj->handle == handle)
                    return "blas_snapshot";
            }
        }
    }
    for (const auto& [va, obj] : tlases_) {
        if (!obj)
            continue;
        if (obj->handle == handle)
            return "live_tlas";
        for (const auto& pb : obj->pinned_blases) {
            if (pb && pb->handle == handle)
                return "tlas_pinned_blas";
        }
        if (obj->pinned_snapshot) {
            for (const auto& pb : obj->pinned_snapshot->objs) {
                if (pb && pb->handle == handle)
                    return "tlas_pinned_snapshot";
            }
        }
    }
    for (const auto& obj : pending_unmap_tlas_pins_) {
        if (!obj)
            continue;
        if (obj->handle == handle)
            return "pending_unmap_tlas";
        for (const auto& pb : obj->pinned_blases) {
            if (pb && pb->handle == handle)
                return "pending_unmap_tlas_blas";
        }
        if (obj->pinned_snapshot) {
            for (const auto& pb : obj->pinned_snapshot->objs) {
                if (pb && pb->handle == handle)
                    return "pending_unmap_tlas_snapshot";
            }
        }
    }
    for (const auto& r : retired_) {
        if (r.as == handle)
            return "retired_pending";
    }
    return nullptr;
}

bool RtManager::verify_blas_snapshot_locked(uint64_t tlas_va, std::string& detail) const {
    if (!blas_snapshot_)
        return true;
    size_t live_count = 0;
    for (const auto& [va, obj] : blases_) {
        if (obj && obj->device_addr)
            ++live_count;
    }
    std::vector<VkAccelerationStructureKHR> pooled_handles;
    pooled_handles.reserve(reusable_blas_pool_.size());
    for (const auto& re : reusable_blas_pool_)
        pooled_handles.push_back(re.handle);
    std::sort(pooled_handles.begin(), pooled_handles.end());

    std::vector<VkAccelerationStructureKHR> retired_handles;
    retired_handles.reserve(retired_.size());
    for (const auto& r : retired_)
        if (r.as != VK_NULL_HANDLE)
            retired_handles.push_back(r.as);
    std::sort(retired_handles.begin(), retired_handles.end());

    for (const auto& obj : blas_snapshot_->objs) {
        if (!obj) {
            detail = "tlas=" + format_hex(tlas_va) + " null_obj_in_blas_snapshot";
            return false;
        }
        if (obj->evicted_from_map || obj->overlap_evicted) {
            detail = "tlas=" + format_hex(tlas_va) + " blas_va=" + format_hex(obj->guest_va) +
                     (obj->overlap_evicted ? " reason=overlap_evicted_in_snapshot" : " reason=evicted_in_snapshot");
            return false;
        }
        if (obj->handle == VK_NULL_HANDLE || obj->device_addr == 0) {
            detail = "tlas=" + format_hex(tlas_va) + " blas_va=" + format_hex(obj->guest_va) +
                     " reason=retired_handle_in_snapshot";
            return false;
        }
        const auto it = blases_.find(obj->guest_va);
        if (it == blases_.end() || it->second.get() != obj.get()) {
            detail = "tlas=" + format_hex(tlas_va) + " blas_va=" + format_hex(obj->guest_va) +
                     " reason=stale_mapping_in_snapshot";
            return false;
        }
        if (std::binary_search(pooled_handles.begin(), pooled_handles.end(), obj->handle)) {
            detail = "tlas=" + format_hex(tlas_va) + " blas_va=" + format_hex(obj->guest_va) +
                     " reason=pooled_handle_in_snapshot";
            return false;
        }
        if (std::binary_search(retired_handles.begin(), retired_handles.end(), obj->handle)) {
            detail = "tlas=" + format_hex(tlas_va) + " blas_va=" + format_hex(obj->guest_va) +
                     " reason=retired_queue_handle_in_snapshot";
            return false;
        }
    }
    if (blas_snapshot_->objs.size() != live_count) {
        detail = "tlas=" + format_hex(tlas_va) + " snapshot_count=" + std::to_string(blas_snapshot_->objs.size()) +
                 " live_count=" + std::to_string(live_count);
        return false;
    }
    return true;
}

bool RtManager::inject_stale_blas_snapshot_for_test(uint64_t evicted_guest_va) {
    std::lock_guard lk(mutex_);
    if (!ready_)
        return false;
    auto stale = std::make_shared<BlasSnapshot>();
    auto fake_evicted = std::make_shared<NativeAsObj>();
    fake_evicted->guest_va = evicted_guest_va;
    fake_evicted->evicted_from_map = true;
    fake_evicted->overlap_evicted = true;
    stale->objs.push_back(std::move(fake_evicted));
    blas_snapshot_ = std::move(stale);
    blas_snapshot_dirty_ = false;
    return true;
}

size_t RtManager::ib_cache_size_for_test() const {
    std::lock_guard lk(mutex_);
    return ib_cache_.size();
}

std::pair<uint64_t, uint64_t> RtManager::ib_va_bounds_for_test() const {
    std::lock_guard lk(mutex_);
    return {ib_va_min_, ib_va_max_};
}

void RtManager::upsert_blas_flat_locked(uint64_t va, const std::shared_ptr<NativeAsObj>& map_slot) {
    if (blas_flat_dirty_ || !map_slot || !map_slot->device_addr)
        return;
    const BlasMapEntry entry{va, map_slot->device_addr, map_slot->gen};
    auto it = std::lower_bound(blas_flat_entries_.begin(), blas_flat_entries_.end(), va,
                               [](const BlasMapEntry& e, uint64_t key) noexcept { return e.guest_va < key; });
    const size_t idx = static_cast<size_t>(it - blas_flat_entries_.begin());
    if (it != blas_flat_entries_.end() && it->guest_va == va) {
        *it = entry;
        blas_flat_ptrs_[idx] = &map_slot;
    } else {
        blas_flat_entries_.insert(it, entry);
        blas_flat_ptrs_.insert(blas_flat_ptrs_.begin() + static_cast<ptrdiff_t>(idx), &map_slot);
    }
}

void RtManager::erase_blas_flat_va_locked(uint64_t va) noexcept {
    if (blas_flat_dirty_)
        return;
    auto it = std::lower_bound(blas_flat_entries_.begin(), blas_flat_entries_.end(), va,
                               [](const BlasMapEntry& e, uint64_t key) noexcept { return e.guest_va < key; });
    if (it != blas_flat_entries_.end() && it->guest_va == va) {
        const size_t idx = static_cast<size_t>(it - blas_flat_entries_.begin());
        blas_flat_entries_.erase(it);
        blas_flat_ptrs_.erase(blas_flat_ptrs_.begin() + static_cast<ptrdiff_t>(idx));
    }
}

void RtManager::rebuild_blas_flat_locked() {
    blas_flat_entries_.clear();
    blas_flat_ptrs_.clear();
    blas_flat_entries_.reserve(blases_.size());
    blas_flat_ptrs_.reserve(blases_.size());
    for (const auto& [va, obj] : blases_) {
        if (obj && obj->device_addr) {
            blas_flat_entries_.push_back({va, obj->device_addr, obj->gen});
            blas_flat_ptrs_.push_back(&obj);
        }
    }
    blas_flat_dirty_ = false;
}

void RtManager::mark_blas_snapshot_mutated_locked(bool /*evicted_any*/) noexcept {
    // Evicted/displaced BLAS entries have already been pruned in place from `blas_snapshot_->objs` when unshared,
    // so keeping an unshared snapshot alive with `blas_snapshot_dirty_ = true` avoids dropping/re-pinning all
    // surviving shared_ptrs and recycles `map_buf` in place on the next TLAS build.
    if (blas_snapshot_ && blas_snapshot_.use_count() == 1) {
        blas_snapshot_dirty_ = true;
    } else {
        if (blas_snapshot_)
            deferred_dropped_snaps_.push_back(std::move(blas_snapshot_));
        blas_snapshot_dirty_ = false;
    }
}

} // namespace host::gfx
