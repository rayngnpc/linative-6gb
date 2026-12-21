#include <fcntl.h>
#include <time.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

#include "gfx/desc/pipeline_desc.h"
#include "gfx/memory/gpu_wait.h"
#include "gfx/runtime_invariants.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "gfx/xg_layout.h"
#include "threads/guest_thread.h"

#include "gfx/vk_submit_internal.h"

namespace host::gfx {

namespace vk_submit_detail {
thread_local FixupRecBreakdown tls_fixup_rec_breakdown{};
thread_local RtManager::AdmitTimings tls_rt_admit_timings{};

void classify_pending_direct_uploads(const vk_detail::PendingDirectImageUpload* uploads, size_t count,
                                     uint64_t du_cutoff, const uint64_t* sorted_parked_cutoffs,
                                     size_t parked_cutoff_count, std::vector<uint8_t>& out_actions) {
    out_actions.assign(count, 0u);
    if (count == 0)
        return;
    if (parked_cutoff_count == 0) {
        for (size_t i = 0; i < count; ++i) {
            if (uploads[i].enqueue_seq > du_cutoff)
                out_actions[i] = 3u;
        }
        return;
    }

    struct SubresKey {
        const Image* image = nullptr;
        uint32_t mip = 0;
        uint32_t layer = 0;
        bool operator==(const SubresKey& o) const noexcept = default;
    };
    struct SubresKeyHash {
        size_t operator()(const SubresKey& k) const noexcept {
            size_t h = reinterpret_cast<uintptr_t>(k.image) * 0x9E3779B97F4A7C15ull;
            h ^= (size_t(k.mip) << 16) ^ size_t(k.layer);
            return h ^ (h >> 33);
        }
    };
    struct GroupEntry {
        size_t index = 0;
        size_t bucket = 0;
    };
    struct SubresGroup {
        size_t first_idx = 0;
        size_t min_bucket = 0;
        size_t max_bucket = 0;
        std::vector<GroupEntry> entries; // populated lazily only when group has >= 2 entries
    };

    auto region_covers = [](const VkBufferImageCopy& big, const VkBufferImageCopy& small) noexcept {
        return small.imageOffset.x >= big.imageOffset.x && small.imageOffset.y >= big.imageOffset.y &&
               small.imageOffset.z >= big.imageOffset.z &&
               uint64_t(small.imageOffset.x) + small.imageExtent.width <=
                   uint64_t(big.imageOffset.x) + big.imageExtent.width &&
               uint64_t(small.imageOffset.y) + small.imageExtent.height <=
                   uint64_t(big.imageOffset.y) + big.imageExtent.height &&
               uint64_t(small.imageOffset.z) + small.imageExtent.depth <=
                   uint64_t(big.imageOffset.z) + big.imageExtent.depth;
    };

    const uint64_t* const pc_begin = sorted_parked_cutoffs;
    const uint64_t* const pc_end = sorted_parked_cutoffs + parked_cutoff_count;

    std::unordered_map<SubresKey, SubresGroup, SubresKeyHash> groups;
    groups.reserve(std::min<size_t>(count, 256u));

    for (size_t i = 0; i < count; ++i) {
        const auto& cur = uploads[i];
        if (cur.enqueue_seq > du_cutoff) {
            out_actions[i] = 3u;
            continue;
        }
        const size_t bucket = size_t(std::lower_bound(pc_begin, pc_end, cur.enqueue_seq) - pc_begin);
        const SubresKey key{cur.image, cur.region.imageSubresource.mipLevel,
                            cur.region.imageSubresource.baseArrayLayer};
        auto [it, inserted] = groups.emplace(key, SubresGroup{i, bucket, bucket, {}});
        if (!inserted) {
            SubresGroup& g = it->second;
            if (g.entries.empty())
                g.entries.push_back({g.first_idx, g.min_bucket});
            g.entries.push_back({i, bucket});
            if (bucket < g.min_bucket)
                g.min_bucket = bucket;
            if (bucket > g.max_bucket)
                g.max_bucket = bucket;
        }
    }

    std::vector<VkBufferImageCopy> maximal_higher;
    for (auto& [key, g] : groups) {
        (void)key;
        if (g.min_bucket == g.max_bucket)
            continue; // singleton or all entries in the same cutoff interval -> no parked conflict
        // Sort by bucket descending so every strictly higher bucket's maximal covering rects are known in O(1) for
        // common uniform/full-frame uploads and O(M) for partial-rect Pareto frontiers.
        std::sort(g.entries.begin(), g.entries.end(),
                  [](const GroupEntry& a, const GroupEntry& b) noexcept { return a.bucket > b.bucket; });
        maximal_higher.clear();
        bool has_higher_bucket = false;
        size_t pos = 0;
        while (pos < g.entries.size()) {
            const size_t cur_b = g.entries[pos].bucket;
            size_t end = pos + 1;
            while (end < g.entries.size() && g.entries[end].bucket == cur_b)
                ++end;
            for (size_t k = pos; k < end; ++k) {
                const size_t idx = g.entries[k].index;
                if (has_higher_bucket) {
                    bool covered = false;
                    for (const VkBufferImageCopy& m : maximal_higher) {
                        if (region_covers(m, uploads[idx].region)) {
                            covered = true;
                            break;
                        }
                    }
                    out_actions[idx] = covered ? 1u : 2u;
                } else if (g.min_bucket < cur_b) {
                    out_actions[idx] = 2u;
                }
            }
            for (size_t k = pos; k < end; ++k) {
                const VkBufferImageCopy& reg = uploads[g.entries[k].index].region;
                bool dominated = false;
                for (const VkBufferImageCopy& m : maximal_higher) {
                    if (region_covers(m, reg)) {
                        dominated = true;
                        break;
                    }
                }
                if (!dominated) {
                    size_t w = 0;
                    for (size_t m = 0; m < maximal_higher.size(); ++m) {
                        if (!region_covers(reg, maximal_higher[m])) {
                            if (w != m)
                                maximal_higher[w] = maximal_higher[m];
                            ++w;
                        }
                    }
                    maximal_higher.resize(w);
                    maximal_higher.push_back(reg);
                }
            }
            has_higher_bucket = true;
            pos = end;
        }
    }
}
} // namespace vk_submit_detail

using namespace vk_submit_detail;

namespace {

struct PreparedRebindBatch {
    VkDeviceContext* owner = nullptr;
    const void* src_data = nullptr;
    size_t src_size = 0;
    std::vector<uint32_t> slot_indices;
    std::vector<uint8_t> keep_rebind;
    std::vector<size_t> kept_order;
    std::vector<VkBufferCopy> copies;
    void* slab = nullptr; // VkDeviceContext::TexStagingSlab*, owned until consumed by record_fixup_cb_locked
    VkBuffer stg_buf = VK_NULL_HANDLE;
    uint64_t emitted_rebinds = 0;
    uint64_t coalesced_rebinds = 0;
    uint64_t dedup_probes = 0;
    bool batched_copy = false;
};

thread_local PreparedRebindBatch tls_prepared_rebinds{};

// B4 (tight_indirect_barriers): Narrowed stage/access masks for image-only fixup barriers (UNDEFINED ->
// GENERAL image-init transitions, and CPU-detile image uploads) on universal queue q0. Drops
// VK_ACCESS_2_MEMORY_READ_BIT (avoiding TIC/TSC descriptor-cache invalidation) and omits INDIRECT_COMMAND_READ / HOST /
// AS_BUILD accesses. `kImageOnlyAllStages` retains `ALL_GRAPHICS_BIT` for callers in `vk_submit_batch.cpp` that strip
// graphics via `~ALL_GRAPHICS_BIT` on compute-only queues; q0-only sites in this TU use `kImageOnlyNarrowStages` to
// exclude `DRAW_INDIRECT` (FE WFI) and `VERTEX_INPUT` / `INDEX_INPUT`.
constexpr VkPipelineStageFlags2 kImageOnlyAllStages = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
                                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
constexpr VkPipelineStageFlags2 kImageOnlyNarrowStages =
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
constexpr VkAccessFlags2 kImageOnlyAllWrite = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                                              VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                              VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
constexpr VkAccessFlags2 kImageOnlyAllReadWrite =
    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
    VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

void q0_image_barrier_masks(bool conservative, VkPipelineStageFlags2& stages, VkAccessFlags2& write,
                            VkAccessFlags2& rw) noexcept {
    if (__builtin_expect(conservative, 0)) {
        stages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        write = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        rw = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        return;
    }
    stages = kImageOnlyNarrowStages;
    write = kImageOnlyAllWrite;
    rw = kImageOnlyAllReadWrite;
}
} // namespace

void VkDeviceContext::fixup_image_barrier_masks(VkPipelineStageFlags2& stages, VkAccessFlags2& write,
                                                VkAccessFlags2& rw) const noexcept {
    if (__builtin_expect(conservative_barriers(), 0)) {
        stages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        write = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        rw = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        return;
    }
    stages = kImageOnlyAllStages;
    write = kImageOnlyAllWrite;
    rw = kImageOnlyAllReadWrite;
}

VkCommandBuffer VkDeviceContext::record_fixup_cb_locked(
    uint64_t q0_serial, const std::vector<VkImageMemoryBarrier2>& init_barriers, const std::vector<Image*>& stale,
    PreparedFixup& prepared, const std::vector<PendingDescriptorRebind>& rebinds, Retire& entry,
    const std::vector<Image*>* init_depth_clears, std::vector<memory::ArenaHeap::PendingGpuWrite>* arena_writes,
    std::vector<DescriptorHeapStore::PendingGpuBufferNull>* buffer_nulls) {
    ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
    const bool track = stutter_log_active();
    const size_t depth_clear_count = init_depth_clears ? init_depth_clears->size() : 0u;
    FixupRecBreakdown bd{};
    bd.init_count = uint32_t(init_barriers.size() + depth_clear_count);
    uint64_t t0 = track ? now_monotonic_ns() : 0;
    const size_t add_rel = stale.size() + prepared.direct_uploads.size() + rebinds.size() * 2;
    if (add_rel)
        entry.release_objects.reserve(entry.release_objects.size() + add_rel);
    if (!rebinds.empty())
        entry.rebind_indices.reserve(entry.rebind_indices.size() + rebinds.size());
    VkCommandBuffer fix = take_fixup_buffer_locked(q0_serial);
    if (!fix)
        stop_loudly("submit_worker: vkAllocateCommandBuffers failed for fixup", 0);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(fix, &bi);
    if (q0_serial == UINT64_MAX)
        debug_labels_.begin(fix, "fixup");
    else
        debug_labels_.begin(fix, "fixup v%llu", (unsigned long long)q0_serial);
    if (uint64_t frame = 0; __builtin_expect(fixup_ts_pool_ && frame_profile_armed(frame), 0)) {
        entry.fixup_ts = alloc_submit_ts_pair_locked();
        entry.fixup_frame = frame;
        entry.fixup_converted = uint32_t(stale.size());
        entry.fixup_laid_out = uint32_t(init_barriers.size() + depth_clear_count);
        vkCmdResetQueryPool(fix, fixup_ts_pool_, entry.fixup_ts, 2);
        // Bottom of pipe at both ends, as every profile row (vk_translate.cpp, kProfileStamp).
        vkCmdWriteTimestamp2(fix, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, entry.fixup_ts);
    }
    if (track) {
        const uint64_t now = now_monotonic_ns();
        bd.cb_ns = now - t0;
        t0 = now;
    }
    if (arena_writes && !arena_writes->empty()) {
        // GPU-ordered overwrites of already-committed or retired ArenaHeap subpages:
        // must execute BEFORE detiles/init/rebinds in this fixup CB so same-batch detiles and subsequent
        // draws/dispatches/RT builds read the updated ArenaHeap bytes without ever blocking guest CPU threads.
        // Large writes or backlogs are split across bounded staging slices (<= 16 MiB default) so pooled staging
        // slabs never grow unbounded, while preserving inter-wave TRANSFER_WRITE -> TRANSFER_WRITE barriers for
        // overlapping destination ranges across slice boundaries.
        uint64_t remaining_bytes = 0;
        for (const auto& w : *arena_writes) {
            if (!w.block() || !w.block()->buffer || w.len == 0)
                continue;
            remaining_bytes += w.len;
        }
        if (remaining_bytes > 0) {
            constexpr uint64_t kDefaultArenaSliceBytes = 16ull << 20;
            const uint64_t test_cap = arena_write_staging_slice_bytes_for_test_.load(std::memory_order_acquire);
            const uint64_t slice_cap = (test_cap >= 16ull) ? test_cap : kDefaultArenaSliceBytes;

            struct StagingSlabsGuard {
                VkDeviceContext* ctx = nullptr;
                std::vector<TexStagingSlab*> slabs;
                ~StagingSlabsGuard() {
                    if (!ctx)
                        return;
                    for (TexStagingSlab* s : slabs)
                        ctx->release_tex_staging(s);
                }
            } slabs_guard{this, {}};

            VkMemoryBarrier2 pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            if (__builtin_expect(config_.diag.conservative_barriers, 0)) {
                pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
                pre.srcAccessMask =
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
            } else {
                pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                                   VK_PIPELINE_STAGE_2_HOST_BIT;
                pre.srcAccessMask =
                    VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
                if (caps_.native_rt) {
                    pre.srcStageMask |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                    if (caps_.native_rt_maintenance1)
                        pre.srcStageMask |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
                    pre.srcAccessMask |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                }
            }
            pre.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            pre.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &pre;
            vkCmdPipelineBarrier2(fix, &dep);

            struct BufWave {
                VkBuffer src = VK_NULL_HANDLE;
                VkBuffer dst = VK_NULL_HANDLE;
                std::vector<VkBufferCopy> regions;
            };
            std::vector<BufWave> wave;
            auto flush_wave = [&](bool inter_barrier) {
                for (const BufWave& bw : wave) {
                    if (!bw.regions.empty())
                        vkCmdCopyBuffer(fix, bw.src, bw.dst, uint32_t(bw.regions.size()), bw.regions.data());
                }
                wave.clear();
                if (inter_barrier) {
                    VkMemoryBarrier2 mid{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mid.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    mid.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    mid.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    mid.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    dep.pMemoryBarriers = &mid;
                    vkCmdPipelineBarrier2(fix, &dep);
                }
            };

            VkBuffer cur_stg_buf = VK_NULL_HANDLE;
            uint64_t cur_stg_off = 0;
            uint8_t* cur_stg_map = nullptr;
            uint64_t cur_slice_cap = 0;
            uint64_t cur_slice_used = 0;

            std::vector<memory::ArenaHeap::PendingGpuWrite> pinned;
            pinned.reserve(arena_writes->size());
            for (auto& w : *arena_writes) {
                if (!w.block() || !w.block()->buffer || w.len == 0)
                    continue;
                const VkBuffer dst_buf = w.block()->buffer;
                const uint8_t* src_bytes = w.data();
                uint64_t pos = 0;
                while (pos < w.len) {
                    if (cur_slice_used == cur_slice_cap) {
                        const uint64_t req_bytes = std::min<uint64_t>(remaining_bytes, slice_cap);
                        TexStagingSlab* slab =
                            acquire_tex_staging(req_bytes, 16, cur_stg_buf, cur_stg_off, cur_stg_map);
                        slabs_guard.slabs.push_back(slab);
                        cur_slice_cap = req_bytes;
                        cur_slice_used = 0;
                        arena_write_staging_slices_.fetch_add(1, std::memory_order_relaxed);
                    }
                    const uint64_t chunk = std::min<uint64_t>(w.len - pos, cur_slice_cap - cur_slice_used);
                    std::memcpy(cur_stg_map + cur_slice_used, src_bytes + pos, chunk);
                    const uint64_t dst_lo = w.offset + pos;
                    const uint64_t dst_hi = dst_lo + chunk;
                    bool overlaps_wave = false;
                    for (const BufWave& bw : wave) {
                        if (bw.dst != dst_buf)
                            continue;
                        for (const VkBufferCopy& r : bw.regions) {
                            if (dst_lo < r.dstOffset + r.size && dst_hi > r.dstOffset) {
                                overlaps_wave = true;
                                break;
                            }
                        }
                        if (overlaps_wave)
                            break;
                    }
                    if (overlaps_wave)
                        flush_wave(/*inter_barrier=*/true);
                    BufWave* target = nullptr;
                    for (BufWave& bw : wave) {
                        if (bw.src == cur_stg_buf && bw.dst == dst_buf) {
                            target = &bw;
                            break;
                        }
                    }
                    if (!target) {
                        wave.push_back({cur_stg_buf, dst_buf, {}});
                        target = &wave.back();
                    }
                    const VkDeviceSize src_pos = cur_stg_off + cur_slice_used;
                    if (!target->regions.empty() &&
                        target->regions.back().srcOffset + target->regions.back().size == src_pos &&
                        target->regions.back().dstOffset + target->regions.back().size == dst_lo) {
                        target->regions.back().size += chunk;
                    } else {
                        target->regions.push_back({src_pos, dst_lo, chunk});
                    }
                    cur_slice_used += chunk;
                    pos += chunk;
                    remaining_bytes -= chunk;
                }
                w.drop_payload_keep_pin();
                pinned.push_back(std::move(w));
            }
            flush_wave(/*inter_barrier=*/false);

            VkMemoryBarrier2 post{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            post.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            post.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            if (__builtin_expect(config_.diag.conservative_barriers, 0)) {
                post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                post.dstAccessMask =
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT;
            } else {
                post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
                post.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
                                     VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                                     VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                                     VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;
                if (caps_.native_rt) {
                    post.dstStageMask |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                    if (caps_.native_rt_maintenance1)
                        post.dstStageMask |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
                    post.dstAccessMask |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                          VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                }
            }
            dep.pMemoryBarriers = &post;
            vkCmdPipelineBarrier2(fix, &dep);

            auto held = std::make_shared<std::vector<memory::ArenaHeap::PendingGpuWrite>>(std::move(pinned));
            auto held_slabs = std::make_shared<std::vector<TexStagingSlab*>>(std::move(slabs_guard.slabs));
            slabs_guard.ctx = nullptr;
            entry.callbacks.push_back([this, held_slabs = std::move(held_slabs), held = std::move(held)]() mutable {
                held.reset();
                for (TexStagingSlab* s : *held_slabs)
                    release_tex_staging(s);
            });
        }
        arena_writes->clear();
    }
    if (!init_barriers.empty() || depth_clear_count > 0) {
        bool has_aliased = depth_clear_count > 0;
        for (const VkImageMemoryBarrier2& b : init_barriers) {
            if (b.srcAccessMask != 0) {
                has_aliased = true;
                break;
            }
        }
        VkPipelineStageFlags2 img_stages = 0;
        VkAccessFlags2 img_write = 0, img_rw = 0;
        q0_image_barrier_masks(conservative_barriers(), img_stages, img_write, img_rw);
        VkMemoryBarrier2 alias_mem{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        alias_mem.srcStageMask = img_stages;
        alias_mem.srcAccessMask = img_write;
        alias_mem.dstStageMask = img_stages;
        alias_mem.dstAccessMask = img_rw;
        auto emit_alias_mem = [&]() {
            VkDependencyInfo mem_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            mem_dep.memoryBarrierCount = 1;
            mem_dep.pMemoryBarriers = &alias_mem;
            vkCmdPipelineBarrier2(fix, &mem_dep);
        };
        if (!init_barriers.empty()) {
            // Separate preceding memory barrier required by Vulkan Sync2 before UNDEFINED -> GENERAL layout
            // transitions on aliased peer memory.
            if (has_aliased)
                emit_alias_mem();
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = uint32_t(init_barriers.size());
            dep.pImageMemoryBarriers = init_barriers.data();
            vkCmdPipelineBarrier2(fix, &dep);
        }
        if (depth_clear_count > 0) {
            // Emit a separate preceding memory barrier before depth-clear UNDEFINED -> TRANSFER_DST transitions so
            // both prior aliased peer writes and any overlapping `init_barriers` transitions are sequenced first.
            emit_alias_mem();
            std::vector<VkImageMemoryBarrier2> pre_clear;
            std::vector<VkImageMemoryBarrier2> post_clear;
            pre_clear.reserve(depth_clear_count);
            post_clear.reserve(depth_clear_count);
            for (Image* img : *init_depth_clears) {
                pre_clear.push_back(layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_UNDEFINED,
                                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, img_stages, img_write,
                                                   VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
                post_clear.push_back(layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                                    VK_ACCESS_2_TRANSFER_WRITE_BIT, img_stages, img_rw));
            }
            VkDependencyInfo pre_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            pre_dep.imageMemoryBarrierCount = uint32_t(pre_clear.size());
            pre_dep.pImageMemoryBarriers = pre_clear.data();
            vkCmdPipelineBarrier2(fix, &pre_dep);
            const VkClearDepthStencilValue cdv{1.0f, 0u};
            for (Image* img : *init_depth_clears) {
                VkImageSubresourceRange sr{img->aspects, 0u, std::max(1u, img->mips), 0u, std::max(1u, img->layers)};
                vkCmdClearDepthStencilImage(fix, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cdv, 1u, &sr);
            }
            VkDependencyInfo post_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            post_dep.imageMemoryBarrierCount = uint32_t(post_clear.size());
            post_dep.pImageMemoryBarriers = post_clear.data();
            vkCmdPipelineBarrier2(fix, &post_dep);
        }
    }
    if (track) {
        const uint64_t now = now_monotonic_ns();
        bd.init_ns = now - t0;
        t0 = now;
    }
    if (!stale.empty()) {
        uint32_t detile_ts = UINT32_MAX;
        if (__builtin_expect(entry.fixup_ts != UINT32_MAX, 0)) {
            detile_ts = alloc_submit_ts_pair_locked();
            vkCmdResetQueryPool(fix, fixup_ts_pool_, detile_ts, 2);
            vkCmdWriteTimestamp2(fix, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, detile_ts);
        }
        const uint32_t gpu_detile_imgs =
            uint32_t(prepared.gpu_batches[0].set.size() + prepared.gpu_batches[1].set.size());
        const uint32_t cpu_refresh_imgs = uint32_t(prepared.cpu_refresh.size());
        for (Image* img : stale)
            entry.release_objects.push_back(img);
        for (Image* img : prepared.cpu_refresh)
            refresh_guest_image_locked(img, fix, entry);
        if (prepared.has_gpu_detile())
            record_prepared_detile_locked(prepared, fix, entry, q0_serial);
        if (!prepared.cpu_write_gens.empty()) {
            for (const auto& [img, wg] : prepared.cpu_write_gens)
                Image::atomic_max_u64(img->cpu_upload_done_gen, wg);
            prepared.cpu_write_gens.clear();
        }
        if (__builtin_expect(detile_ts != UINT32_MAX, 0)) {
            vkCmdWriteTimestamp2(fix, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, detile_ts + 1);
            Retire::SubmitProfileSpan sp{};
            sp.kind = Recording::kProfileDetile;
            sp.ts_begin = detile_ts;
            sp.frame = entry.fixup_frame;
            sp.op_idx = 1;
            sp.dim0 = gpu_detile_imgs;
            sp.dim1 = cpu_refresh_imgs;
            sp.dim2 = uint32_t(stale.size());
            entry.submit_profile_spans.push_back(sp);
        }
    }
    if (!prepared.direct_uploads.empty()) {
        VkPipelineStageFlags2 img_stages = 0;
        VkAccessFlags2 img_write = 0, img_rw = 0;
        q0_image_barrier_masks(conservative_barriers(), img_stages, img_write, img_rw);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = img_stages;
        mb.srcAccessMask = img_write;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(fix, &dep); // earlier reads/writes of the old pixels finish first
        entry.release_slabs.reserve(entry.release_slabs.size() + prepared.direct_uploads.size());
        uint64_t recorded = 0;
        for (size_t ui = 0; ui < prepared.direct_uploads.size(); ++ui) {
            PendingDirectImageUpload& up = prepared.direct_uploads[ui];
            if (!up.image || !up.image->image || !up.buffer)
                continue;
            // If a later upload in the same fixup batch completely overwrites the exact same subresource & extent,
            // skip the shadowed copy (still retiring its slab/image) so SyncVal never sees a back-to-back WAW hazard.
            bool shadowed = false;
            bool need_waw_barrier = false;
            for (size_t uj = ui + 1; uj < prepared.direct_uploads.size(); ++uj) {
                const PendingDirectImageUpload& later = prepared.direct_uploads[uj];
                if (later.image == up.image &&
                    later.region.imageSubresource.mipLevel == up.region.imageSubresource.mipLevel &&
                    later.region.imageSubresource.baseArrayLayer == up.region.imageSubresource.baseArrayLayer) {
                    if (later.region.imageOffset.x == up.region.imageOffset.x &&
                        later.region.imageOffset.y == up.region.imageOffset.y &&
                        later.region.imageOffset.z == up.region.imageOffset.z &&
                        later.region.imageExtent.width == up.region.imageExtent.width &&
                        later.region.imageExtent.height == up.region.imageExtent.height &&
                        later.region.imageExtent.depth == up.region.imageExtent.depth) {
                        shadowed = true;
                        break;
                    }
                    need_waw_barrier = true;
                }
            }
            if (!shadowed) {
                vkCmdCopyBufferToImage(fix, up.buffer, up.image->image, VK_IMAGE_LAYOUT_GENERAL, 1, &up.region);
                ++recorded;
                if (need_waw_barrier) {
                    VkMemoryBarrier2 waw{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    waw.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    waw.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    waw.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    waw.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    VkDependencyInfo wdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    wdep.memoryBarrierCount = 1;
                    wdep.pMemoryBarriers = &waw;
                    vkCmdPipelineBarrier2(fix, &wdep);
                }
            }
            entry.release_objects.push_back(up.image);
            if (up.slab)
                entry.release_slabs.push_back(up.slab);
            up.handed_to_retire = true;
        }
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = img_stages;
        mb.dstAccessMask = img_rw;
        vkCmdPipelineBarrier2(fix, &dep);
        if (recorded)
            direct_image_uploads_.fetch_add(recorded, std::memory_order_relaxed);
    }
    if (track) {
        const uint64_t now = now_monotonic_ns();
        bd.detile_ns = now - t0;
        t0 = now;
    }
    if (!rebinds.empty()) {
        // Order descriptor-heap updates after any earlier reads of the old descriptor, host writes, and this fixup's
        // detiles, then make the updated descriptor bytes visible to every subsequent draw/dispatch and future host
        // access. Coalesce duplicate entries for the same slot within this batch in O(N), while always retaining
        // old_image and image and pairing every begin_rebind with end_rebind on fixup retirement.
        // Dedup, sorting, staging-slab acquisition, memcpy, and VkBufferCopy coalescing run ahead of q0_submit_mutex_
        // in flush_and_prepare_fixups().
        const uint32_t stride = heaps_.image_stride();
        uint64_t emitted_rebinds = 0;
        uint64_t coalesced_rebinds = 0;
        uint64_t dedup_probes = 0;
        TexStagingSlab* slab = nullptr;
        VkBuffer stg_buf = VK_NULL_HANDLE;
        bool batched_copy = false;

        for (const PendingDescriptorRebind& rb : rebinds) {
            if (rb.is_publish)
                entry.publish_indices.push_back(rb.index);
            else
                entry.rebind_indices.push_back(rb.index);
            if (rb.image)
                entry.release_objects.push_back(rb.image);
            if (rb.old_image)
                entry.release_objects.push_back(rb.old_image);
        }

        const bool have_prepared_rebinds = tls_prepared_rebinds.owner == this &&
                                           tls_prepared_rebinds.src_data == rebinds.data() &&
                                           tls_prepared_rebinds.src_size == rebinds.size();
        if (have_prepared_rebinds) {
            tls_prepared_rebinds.owner = nullptr;
            emitted_rebinds = tls_prepared_rebinds.emitted_rebinds;
            coalesced_rebinds = tls_prepared_rebinds.coalesced_rebinds;
            dedup_probes = tls_prepared_rebinds.dedup_probes;
            batched_copy = tls_prepared_rebinds.batched_copy;
            slab = static_cast<TexStagingSlab*>(tls_prepared_rebinds.slab);
            tls_prepared_rebinds.slab = nullptr;
            stg_buf = tls_prepared_rebinds.stg_buf;
        } else {
            // Direct-caller fallback: reuse flat TLS scratch vectors (zero per-batch heap churn).
            tls_prepared_rebinds.slot_indices.clear();
            tls_prepared_rebinds.slot_indices.reserve(rebinds.size());
            for (const PendingDescriptorRebind& rb : rebinds) {
                if (rb.bytes.size() != stride || (rb.bytes.size() & 3u) != 0)
                    stop_loudly("record_fixup_cb: descriptor rebind byte size mismatch", rb.bytes.size());
                tls_prepared_rebinds.slot_indices.push_back(rb.index);
            }
            mark_last_rebind_per_slot(tls_prepared_rebinds.slot_indices.data(),
                                      tls_prepared_rebinds.slot_indices.size(), tls_prepared_rebinds.keep_rebind,
                                      &dedup_probes);
            tls_prepared_rebinds.kept_order.clear();
            tls_prepared_rebinds.kept_order.reserve(rebinds.size());
            for (size_t i = 0; i < rebinds.size(); ++i) {
                if (tls_prepared_rebinds.keep_rebind[i]) {
                    tls_prepared_rebinds.kept_order.push_back(i);
                    ++emitted_rebinds;
                } else {
                    ++coalesced_rebinds;
                }
            }
            constexpr size_t kBatchedCopyThreshold = 8;
            if (tls_prepared_rebinds.kept_order.size() > kBatchedCopyThreshold) {
                batched_copy = true;
                std::sort(tls_prepared_rebinds.kept_order.begin(), tls_prepared_rebinds.kept_order.end(),
                          [&](size_t a, size_t b) { return rebinds[a].index < rebinds[b].index; });
                const uint64_t total_bytes = uint64_t(tls_prepared_rebinds.kept_order.size()) * stride;
                uint64_t stg_off = 0;
                uint8_t* stg_map = nullptr;
                slab = acquire_tex_staging(total_bytes, 16, stg_buf, stg_off, stg_map);
                tls_prepared_rebinds.copies.clear();
                tls_prepared_rebinds.copies.reserve(tls_prepared_rebinds.kept_order.size());
                uint64_t cur_off = 0;
                for (size_t idx : tls_prepared_rebinds.kept_order) {
                    const PendingDescriptorRebind& rb = rebinds[idx];
                    std::memcpy(stg_map + cur_off, rb.bytes.data(), stride);
                    const VkDeviceSize dst_off = VkDeviceSize(rb.index) * stride;
                    if (!tls_prepared_rebinds.copies.empty() &&
                        tls_prepared_rebinds.copies.back().srcOffset + tls_prepared_rebinds.copies.back().size ==
                            stg_off + cur_off &&
                        tls_prepared_rebinds.copies.back().dstOffset + tls_prepared_rebinds.copies.back().size ==
                            dst_off) {
                        tls_prepared_rebinds.copies.back().size += stride;
                    } else {
                        tls_prepared_rebinds.copies.push_back({stg_off + cur_off, dst_off, stride});
                    }
                    cur_off += stride;
                }
            }
        }
        bd.rebind_count = uint32_t(emitted_rebinds);
        if (emitted_rebinds > 0) {
            VkMemoryBarrier2 pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            if (__builtin_expect(config_.diag.conservative_barriers, 0)) {
                pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
                pre.srcAccessMask =
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
            } else {
                // Order descriptor-heap updates after prior shader reads of the old descriptor (execution dependency
                // for WAR, no MEMORY_READ needed), prior transfer writes, and host writes to the heap or staging slab.
                pre.srcStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
                pre.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
            }
            pre.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            pre.dstAccessMask = batched_copy ? (VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT)
                                             : VK_ACCESS_2_TRANSFER_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &pre;
            vkCmdPipelineBarrier2(fix, &dep);

            if (!batched_copy) {
                for (size_t idx : tls_prepared_rebinds.kept_order) {
                    const PendingDescriptorRebind& rb = rebinds[idx];
                    vkCmdUpdateBuffer(fix, heaps_.resource_buffer(), VkDeviceSize(rb.index) * stride, rb.bytes.size(),
                                      rb.bytes.data());
                }
            } else {
                entry.callbacks.push_back([this, slab] { release_tex_staging(slab); });
                vkCmdCopyBuffer(fix, stg_buf, heaps_.resource_buffer(), uint32_t(tls_prepared_rebinds.copies.size()),
                                tls_prepared_rebinds.copies.data());
            }

            VkMemoryBarrier2 post{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            post.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            post.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            if (__builtin_expect(config_.diag.conservative_barriers, 0)) {
                post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
                post.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                                     VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
            } else {
                // Make updated resource-heap descriptors visible to shader resource-heap reads (without global
                // ALL_COMMANDS or non-shader MEMORY_READ) and to future host reads/writes of the mapped heap.
                post.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                    VK_PIPELINE_STAGE_2_HOST_BIT;
                post.dstAccessMask = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT | VK_ACCESS_2_SHADER_READ_BIT |
                                     VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
            }
            dep.pMemoryBarriers = &post;
            vkCmdPipelineBarrier2(fix, &dep);
        } else if (slab) {
            release_tex_staging(slab);
        }
        {
            std::lock_guard<std::mutex> sl(stats_mutex_);
            ++stats_.fixup_rebind_batches;
            stats_.fixup_rebinds_total += emitted_rebinds;
            stats_.fixup_rebinds_max = std::max(stats_.fixup_rebinds_max, emitted_rebinds);
            stats_.fixup_rebinds_coalesced += coalesced_rebinds;
            stats_.fixup_rebind_dedup_probes += dedup_probes;
        }
    }
    if (buffer_nulls && !buffer_nulls->empty()) {
        std::vector<VkBufferCopy> copies;
        copies.reserve(buffer_nulls->size());
        std::vector<NativeBufferView*> owners;
        owners.reserve(buffer_nulls->size());
        for (const auto& bn : *buffer_nulls) {
            copies.push_back({bn.src_offset, bn.dst_offset, bn.size});
            if (bn.owner)
                owners.push_back(static_cast<NativeBufferView*>(bn.owner));
        }
        heaps_.record_gpu_buffer_nulls(fix, copies, config_.diag.conservative_barriers);
        buffer_nulls->clear();
        if (!owners.empty()) {
            entry.callbacks.push_back([owners = std::move(owners)]() {
                for (NativeBufferView* v : owners)
                    v->release_slot();
            });
        }
    }
    if (track) {
        const uint64_t now = now_monotonic_ns();
        bd.rebind_ns = now - t0;
        t0 = now;
    }
    if (entry.fixup_ts != UINT32_MAX)
        vkCmdWriteTimestamp2(fix, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, fixup_ts_pool_, entry.fixup_ts + 1);
    debug_labels_.end(fix);
    vkEndCommandBuffer(fix);
    if (track) {
        bd.end_ns = now_monotonic_ns() - t0;
        tls_fixup_rec_breakdown = bd;
    }
    return fix;
}

void mark_last_rebind_per_slot(const uint32_t* indices, size_t count, std::vector<uint8_t>& keep, uint64_t* probes) {
    keep.assign(count, 0);
    if (count == 0)
        return;
    if (count == 1) {
        keep[0] = 1;
        if (probes)
            *probes += 1;
        return;
    }
    size_t cap = 8;
    while (cap < count * 2)
        cap <<= 1;
    std::vector<uint32_t> table(cap, UINT32_MAX);
    const size_t mask = cap - 1;
    bool seen_max = false;
    uint64_t p = 0;
    for (size_t i = count; i-- > 0;) {
        const uint32_t key = indices[i];
        if (__builtin_expect(key == UINT32_MAX, 0)) {
            ++p;
            if (!seen_max) {
                seen_max = true;
                keep[i] = 1;
            }
            continue;
        }
        size_t pos = (size_t(key) * 2654435761ull) & mask;
        for (;;) {
            ++p;
            const uint32_t cur = table[pos];
            if (cur == UINT32_MAX) {
                table[pos] = key;
                keep[i] = 1;
                break;
            }
            if (cur == key) {
                keep[i] = 0;
                break;
            }
            pos = (pos + 1) & mask;
        }
    }
    if (probes)
        *probes += p;
}

VkCommandBuffer VkDeviceContext::take_fixup_buffer_locked(uint64_t serial, uint32_t vk_q, bool force_universal,
                                                         bool force_compute) {
    // A command buffer runs only on a queue of its pool's family: a compute queue's own RT ops stay on that queue
    // instead of leaving the lane for q0 (submit_family_batch) around every native AS build, copy or table publish.
    // Submit-time universal-only work (e.g. NGX DLSS evaluations) passes `force_universal = true` so its CB allocates
    // from the universal pool while still retiring against `(vk_q, serial)`.
    // gate 77: force_compute: a compute-pool buffer retiring against (vk_q, serial) of a queue-0 batch (an M-b fork,
    // always joined before that batch's completion signal)
    const bool compute = !force_universal && dedicated_compute() && (vk_q != 0 || force_compute);
    std::vector<FixupBuffer>& fixups = compute ? submit_bufs_.compute_fixups : submit_bufs_.fixups;
    size_t& fixup_cursor = compute ? submit_bufs_.compute_fixup_cursor : submit_bufs_.fixup_cursor;
    uint64_t done[kMaxQueues] = {};
    for (uint32_t q = 0; q < vk_queue_count_; ++q)
        done[q] = q_completed_[q].load(std::memory_order_acquire);
    const size_t n = fixups.size();
    auto try_take_ring = [&]() -> VkCommandBuffer {
        for (size_t step = 0; step < n; ++step) {
            const size_t idx = (fixup_cursor + step) % n;
            auto& f = fixups[idx];
            if (f.serial <= done[f.queue]) {
                vkResetCommandBuffer(f.cmd, 0);
                f.serial = serial;
                f.queue = vk_q;
                fixup_cursor = (idx + 1) % n;
                return f.cmd;
            }
        }
        return VK_NULL_HANDLE;
    };
    if (n > 0) {
        if (VkCommandBuffer cb = try_take_ring())
            return cb;
        for (uint32_t q = 0; q < vk_queue_count_; ++q) {
            uint64_t cur = 0;
            if (timelines_[q] && vkGetSemaphoreCounterValue(device_, timelines_[q], &cur) == VK_SUCCESS)
                done[q] = std::max(done[q], cur);
        }
        if (VkCommandBuffer cb = try_take_ring())
            return cb;
    }
    // All existing fixup CBs are genuinely still in flight on the GPU: grow dynamically without blocking on
    // vkWaitSemaphores. Amortize vkAllocateCommandBuffers in small batches up to 256 CBs.
    const uint32_t grow = (n < 256) ? 16u : 1u;
    VkCommandBuffer fresh[16]{};
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = compute ? submit_bufs_.compute_submit_pool : submit_bufs_.submit_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = grow;
    if (vkAllocateCommandBuffers(device_, &ai, fresh) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    const size_t base = fixups.size();
    fixups.reserve(base + grow);
    fixups.push_back(FixupBuffer{fresh[0], serial, vk_q});
    for (uint32_t i = 1; i < grow; ++i)
        fixups.push_back(FixupBuffer{fresh[i], 0, 0});
    fixup_cursor = (base + 1) % fixups.size();
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        stats_.fixup_buffers += grow;
    }
    return fresh[0];
}

void VkDeviceContext::flush_and_prepare_fixups(AdmittedBatch& batch, Retire& entry) {
    ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
    // Memory flush & stale/descriptor image setup (strictly before any CB in this batch executes).
    batch.flush_start_ns = now_monotonic_ns();
    flushing_vk_queue_.store(batch.vk_q, std::memory_order_release);
    // Collect views before flushing so the returned timeline point covers this batch's first layout transitions.
    FixupPlan& fixup = batch.fixup;
    const uint64_t batch_submit_seq = batch.item ? batch.item->submit_seq : 0;
    const bool drain_image_fixups = (batch.vk_q == 0) || batch.batch_may_read_images || batch.has_unknown_image_write ||
                                    !submit_bufs_.scratch_init.empty();
    if (drain_image_fixups) {
        std::lock_guard<std::mutex> sl(stale_mutex_);
        fixup.to_init.swap(pending_init_);
        // Stage 3G-3: Increment writer_submit_active BEFORE releasing stale_mutex_ so concurrent first-Map
        // cannot slip between popping pending_init_ and publishing last_writer_q_serial[0].
        for (Image* img : fixup.to_init) {
            fixup.mark_active_writer(img);
            if (img->has_aliased_backing() && batch_submit_seq)
                Image::atomic_max_u64(pending_writers_.aliased_writer_enqueued_seq, batch_submit_seq);
        }
    }
    // Ordered submit-path notification drain runs on the two CPU->GPU happens-before edges:
    //   1. Enqueue edge (scan_fresh): no notification pass has begun since ExecuteCommandLists() sampled
    //      scans_at_enqueue after its seq_cst fence.
    //   2. CPU-signalled Slot-74 wait edge (scan_cpu_wait): a CPU thread wrote new data and then released a
    //      CPU-written wait cell (e.g. gfx_gpu_flag_cell) after enqueue.
    // A GPU-only Slot-74 wait (resolved via lane_park_.marker_writers, e.g. slot 72 sync_obj[+0x50]) orders card work
    // after card work only; any CPU write before the producer's enqueue was covered by the producer's drain, and any
    // CPU write before this submission's enqueue is covered by scan_fresh.
    // Prepare card-write destinations ahead of the primary notification drain so any queued unmaps/changes settle in
    // one pass.
    if (!batch.card_writes.empty())
        gpu_memory_.prepare_card_write_destinations(batch.card_writes);
    const bool scan_cpu_wait = batch.resolved_cpu_waits > 0;
    const bool scan_fresh = cpu_write_scans_started_.load(std::memory_order_acquire) <= batch.item->scans_at_enqueue;
    batch.has_gpu_only_wait = batch.resolved_waits > 0 && batch.resolved_cpu_waits == 0;
    batch.scan_reason_mask = (scan_fresh ? 1u : 0u) | (scan_cpu_wait ? 2u : 0u);
    batch.scan = batch.scan_reason_mask != 0;
    if (batch.scan)
        cpu_write_scans_started_.fetch_add(1, std::memory_order_acq_rel);
    {
        TL_ZONE_B(submit, "memory notifications", flush);
        drain_submit_memory_notifications(gpu_memory_);
        batch.mem_sync = {};
    }
    uint64_t arena_cutoff = batch.item ? batch.item->arena_write_cutoff : UINT64_MAX;
    if (scan_cpu_wait)
        arena_cutoff = std::max(arena_cutoff, gpu_memory_.arena_heap().mark_submit_epoch());
    if (__builtin_expect(gpu_memory_.arena_heap().has_pending_gpu_writes(), 0))
        gpu_memory_.arena_heap().take_pending_gpu_writes(fixup.arena_writes, arena_cutoff);
    if (!fixup.arena_writes.empty())
        fixup.has_arena_writes = true;
    // Only q0 drains deferred buffer-descriptor null tombstones so async compute queues (q1..q4) never spawn
    // standalone q0 fixups behind in-flight graphics batches solely to zero freed descriptor slots.
    if (batch.vk_q == 0)
        fixup_take_buffer_nulls(fixup); // M3: timeline-held nulls (GFX_FIXUP_NULL_DEFER), else vkx's own drain
    if (!fixup.buffer_nulls.empty())
        fixup.has_buffer_nulls = true;
    if (__builtin_expect(placed_census_enabled(), 0))
        placed_census_.poll_pressure_snapshots(*this);

    // Detect whether a peer async compute queue currently has an unwaited, still-in-flight image-reading batch.
    // When true on a non-empty q0 batch (or always on an async compute queue vk_q != 0), defer background
    // StreamedTextureManager reclamation and non-destructive in-place streamed mip-swap rebinds (`image != nullptr &&
    // old_image != nullptr && wait_semaphore != VK_NULL_HANDLE`, where the slot already points to a live pinned
    // texture). This prevents q1/q2 from spawning standalone q0 fixups behind in-flight graphics work and prevents q0
    // from stalling behind q1/q2 via `append_fixup_async_reader_waits_locked` solely to apply a background mip upgrade
    // during an async-compute overlap window.
    bool has_inflight_peer_image_reader = false;
    if (batch.vk_q == 0 && vk_queue_count_ > 1 && !batch.segs.empty()) {
        for (uint32_t qi = 1; qi < vk_queue_count_; ++qi) {
            const uint64_t reader_s = frontiers_.last_image_reader_serial[qi];
            if (reader_s == 0)
                continue;
            const uint64_t covered = std::max(frontiers_.last_waited_peer[0][qi], batch.sync_cell_peer_serial[qi]);
            if (reader_s > covered && reader_s > q_completed_[qi].load(std::memory_order_acquire)) {
                has_inflight_peer_image_reader = true;
                break;
            }
        }
    }
    if (batch.vk_q == 0 && !has_inflight_peer_image_reader && streamed_textures_ &&
        streamed_textures_->has_pending_reclaim())
        streamed_textures_->reclaim_completed();

    const uint64_t du_cutoff = batch.item ? batch.item->direct_upload_cutoff : UINT64_MAX;
    const uint64_t rb_cutoff = batch.item ? batch.item->rebind_cutoff : UINT64_MAX;
    uint64_t min_active_rb_cutoff = rb_cutoff;
    std::vector<uint64_t> parked_cutoffs;
    if (du_cutoff != UINT64_MAX || rb_cutoff != UINT64_MAX) {
        for (uint32_t lane = 0; lane < kLogicalLanes; ++lane) {
            for (const ParkedItem& p : lane_park_.parked[lane]) {
                if (&p == batch.item || p.kind != ParkedItem::Kind::Execute || p.rec_idx != 0 || p.seg_idx != 0)
                    continue;
                if (du_cutoff != UINT64_MAX && p.direct_upload_cutoff < du_cutoff)
                    parked_cutoffs.push_back(p.direct_upload_cutoff);
                if (rb_cutoff != UINT64_MAX && p.rebind_cutoff < min_active_rb_cutoff)
                    min_active_rb_cutoff = p.rebind_cutoff;
            }
        }
        if (parked_cutoffs.size() > 1) {
            std::sort(parked_cutoffs.begin(), parked_cutoffs.end());
            parked_cutoffs.erase(std::unique(parked_cutoffs.begin(), parked_cutoffs.end()), parked_cutoffs.end());
        }
    }

    std::vector<PendingDirectImageUpload> direct_uploads;
    std::vector<std::pair<Image*, uint64_t>> captured_cpu_write_gens;
    bool any_post_flush_aliased = false;
    if (drain_image_fixups) {
        std::lock_guard<std::mutex> sl(stale_mutex_);
        fixup.stale.swap(stale_);
        // Never allow a destructive NULL rebind (detach / full evict) enqueued AFTER this Execute (or an earlier
        // parked Execute) to blank a live descriptor slot ahead of an already-enqueued frame that may sample it.
        // Also defer non-destructive in-place async streamed mip swaps on vk_q != 0 and on q0 batches overlapping
        // in-flight async image readers (subject to a bounded cap so reclamation never starves), preserving strict
        // per-slot FIFO order via `held_indices`.
        constexpr size_t kMaxDeferredStreamedRebinds = 1024u;
        const bool defer_async_streamed_rebinds =
            (batch.vk_q != 0) ||
            (has_inflight_peer_image_reader && pending_rebinds_.size() < kMaxDeferredStreamedRebinds);
        auto is_deferred_rebind = [&](const PendingDescriptorRebind& rb) noexcept {
            if (min_active_rb_cutoff != UINT64_MAX && rb.image == nullptr && rb.enqueue_seq > min_active_rb_cutoff)
                return true;
            if (defer_async_streamed_rebinds && !rb.is_publish && rb.image != nullptr && rb.old_image != nullptr &&
                rb.wait_semaphore != VK_NULL_HANDLE)
                return true;
            return false;
        };
        bool any_deferred_rebind = false;
        if (min_active_rb_cutoff != UINT64_MAX || defer_async_streamed_rebinds) {
            for (const PendingDescriptorRebind& rb : pending_rebinds_) {
                if (is_deferred_rebind(rb)) {
                    any_deferred_rebind = true;
                    break;
                }
            }
        }
        if (!any_deferred_rebind) {
            fixup.rebinds.swap(pending_rebinds_);
        } else {
            std::unordered_set<uint32_t> held_indices;
            size_t keep = 0;
            for (size_t i = 0; i < pending_rebinds_.size(); ++i) {
                PendingDescriptorRebind& rb = pending_rebinds_[i];
                const bool hold = is_deferred_rebind(rb) || held_indices.count(rb.index) != 0;
                if (hold) {
                    held_indices.insert(rb.index);
                    if (keep != i)
                        pending_rebinds_[keep] = std::move(rb);
                    ++keep;
                } else {
                    fixup.rebinds.push_back(std::move(rb));
                }
            }
            pending_rebinds_.resize(keep);
        }
        if (du_cutoff == UINT64_MAX) {
            direct_uploads.swap(pending_direct_uploads_);
        } else if (!pending_direct_uploads_.empty()) {
            // Evaluate each subresource against every parked Execute cutoff (`< du_cutoff`) in O(N log P):
            // - An entry sealed for a parked Execute (`<= pc`) that has a newer entry (`pc < seq <= du_cutoff`) for
            //   the same subresource stays queued for that parked Execute (never stolen by a peer lane).
            // - The newer entry (`> pc`) is cloned (retaining image + staging slab) into `direct_uploads` so the
            //   admitted peer batch sees its fresh pixels immediately, while remaining queued so consumers after the
            //   parked Execute restore the newer snapshot cleanly.
            std::vector<uint8_t> actions;
            classify_pending_direct_uploads(pending_direct_uploads_.data(), pending_direct_uploads_.size(), du_cutoff,
                                            parked_cutoffs.data(), parked_cutoffs.size(), actions);
            size_t keep = 0;
            for (size_t i = 0; i < pending_direct_uploads_.size(); ++i) {
                PendingDirectImageUpload& cur = pending_direct_uploads_[i];
                const uint8_t act = actions[i];
                if (act == 3u || act == 1u) {
                    if (keep != i)
                        pending_direct_uploads_[keep] = cur;
                    ++keep;
                } else if (act == 2u) {
                    PendingDirectImageUpload clone = cur;
                    if (clone.image)
                        clone.image->retain();
                    if (clone.slab)
                        retain_tex_staging(clone.slab);
                    direct_uploads.push_back(clone);
                    if (keep != i)
                        pending_direct_uploads_[keep] = cur;
                    ++keep;
                } else {
                    direct_uploads.push_back(cur);
                }
            }
            pending_direct_uploads_.resize(keep);
        }
        // If an image has BOTH a sealed direct upload for this Execute (<= du_cutoff) AND a newer post-Execute
        // mark_stale (> du_cutoff), keep the post-Execute stale entry in `stale_` for its own later Execute so this
        // Execute runs only its sealed snapshot and never suppresses or prematurely consumes the newer partial write.
        if (du_cutoff != UINT64_MAX && !direct_uploads.empty() && !fixup.stale.empty()) {
            size_t keep_stale = 0;
            for (size_t i = 0; i < fixup.stale.size(); ++i) {
                Image* img = fixup.stale[i];
                bool has_sealed_upload = false;
                for (const PendingDirectImageUpload& up : direct_uploads) {
                    if (up.image == img) {
                        has_sealed_upload = true;
                        break;
                    }
                }
                if (has_sealed_upload && img->last_stale_seq.load(std::memory_order_acquire) > du_cutoff) {
                    stale_.push_back(img);
                } else {
                    if (keep_stale != i)
                        fixup.stale[keep_stale] = img;
                    ++keep_stale;
                }
            }
            fixup.stale.resize(keep_stale);
        }
        for (Image* img : fixup.stale) {
            fixup.mark_active_writer(img);
            if (img->has_aliased_backing())
                any_post_flush_aliased = true;
        }
        for (const PendingDirectImageUpload& up : direct_uploads) {
            if (up.image) {
                fixup.mark_active_writer(up.image);
                if (up.image->has_aliased_backing())
                    any_post_flush_aliased = true;
            }
        }
        for (const PendingDescriptorRebind& rb : fixup.rebinds) {
            if (rb.image && !rb.image->initialized.load(std::memory_order_acquire)) {
                fixup.mark_active_writer(rb.image);
                if (rb.image->has_aliased_backing())
                    any_post_flush_aliased = true;
            }
        }
        if (any_post_flush_aliased && batch_submit_seq)
            Image::atomic_max_u64(pending_writers_.aliased_writer_enqueued_seq, batch_submit_seq);
        auto has_newer_direct_upload = [&](const Image* img) noexcept {
            const uint64_t stale_seq = img->last_stale_seq.load(std::memory_order_acquire);
            for (const PendingDirectImageUpload& up : direct_uploads)
                if (up.image == img && up.enqueue_seq >= stale_seq)
                    return true;
            return false;
        };
        // Capture dirty_mip_mask, clear stale, and decide direct-upload precedence under stale_mutex_ so a concurrent
        // mark_stale cannot have its newly set dirty bits drained before its last_stale_seq is published.
        fixup.stale_work.reserve(fixup.stale.size());
        for (Image* img : fixup.stale) {
            const uint64_t wg = img->cpu_write_gen.load(std::memory_order_acquire);
            const bool pending_cpu_write = wg > img->cpu_upload_done_gen.load(std::memory_order_acquire);
            img->stale.store(false, std::memory_order_release);
            const uint32_t mask = img->dirty_mip_mask.exchange(0, std::memory_order_acq_rel);
            if (mask && !has_newer_direct_upload(img)) {
                fixup.stale_work.emplace_back(img, mask);
                if (pending_cpu_write)
                    captured_cpu_write_gens.emplace_back(img, wg);
            } else if (pending_cpu_write) {
                Image::atomic_max_u64(img->cpu_upload_done_gen, wg);
            }
        }
    }
    if (__builtin_expect(placed_census_enabled(), 0)) {
        for (Image* img : fixup.stale)
            placed_census_.on_stale_change(img->image_id, false);
    }
    if (!fixup.stale_work.empty()) {
        const uint64_t prepare_start = now_monotonic_ns();
        fixup.prepared = prepare_fixup_detiles(fixup.stale_work);
        fixup.prepare_ns = now_monotonic_ns() - prepare_start;
    }
    if (!captured_cpu_write_gens.empty())
        fixup.prepared.cpu_write_gens = std::move(captured_cpu_write_gens);
    if (!direct_uploads.empty()) {
        fixup.prepared.ctx = this;
        fixup.prepared.direct_uploads = std::move(direct_uploads);
    }
    // Only run a second submit-notification drain when post-drain work in this batch could actually have queued new
    // notifications or pulled in images created after the primary drain, avoiding redundant has_pending_work() lock
    // probes on ordinary batches.
    const bool check_second_flush =
        any_post_flush_aliased || !fixup.prepared.cpu_refresh.empty() || !fixup.rebinds.empty();
    if (fixup.prepared.needs_flush || (check_second_flush && gpu_memory_.has_pending_work())) {
        TL_ZONE_B(submit, "memory notifications", flush);
        drain_submit_memory_notifications(gpu_memory_);
    }
    if (__builtin_expect(gpu_memory_.arena_heap().has_pending_gpu_writes(), 0))
        gpu_memory_.arena_heap().take_pending_gpu_writes(fixup.arena_writes, arena_cutoff);
    if (!fixup.arena_writes.empty())
        fixup.has_arena_writes = true;
    // Only q0 drains deferred buffer-descriptor null tombstones so async compute queues (q1..q4) never spawn
    // standalone q0 fixups behind in-flight graphics batches solely to zero freed descriptor slots.
    if (batch.vk_q == 0)
        fixup_take_buffer_nulls(fixup); // M3: timeline-held nulls (GFX_FIXUP_NULL_DEFER), else vkx's own drain
    if (!fixup.buffer_nulls.empty())
        fixup.has_buffer_nulls = true;
    flushing_vk_queue_.store(UINT32_MAX, std::memory_order_release);
    const uint64_t flush_end_ns = now_monotonic_ns();
    batch.flush_ns = flush_end_ns - batch.flush_start_ns - fixup.prepare_ns;
    batch.sub_fixup_cb_ns = fixup.prepare_ns;

    // P0-03: Any image with physically aliased backing (rt_pool_shared_memory / aliased) MUST order its first-use
    // UNDEFINED -> GENERAL transition after prior image-stage accesses to the shared memory and wait on prior async
    // queues, because UNDEFINED -> GENERAL may discard/write backing memory.
    const uint64_t init_gen = init_mark_gen_;
    const size_t init_reserve = fixup.to_init.size() + fixup.stale.size() + fixup.prepared.direct_uploads.size() +
                                fixup.rebinds.size() + submit_bufs_.scratch_init.size();
    if (init_reserve)
        fixup.init_barriers.reserve(init_reserve);
    VkPipelineStageFlags2 img_stages = 0;
    VkAccessFlags2 img_write = 0, img_rw = 0;
    q0_image_barrier_masks(conservative_barriers(), img_stages, img_write, img_rw);
    auto push_init_barrier = [&](Image* img, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
        const bool aliased_backing = img->has_aliased_backing();
        if (aliased_backing) {
            fixup.has_aliased_init = true;
            if (!img->rt_pool_is_placed_alias && (!img->rt_pool_planned || img->rt_pool_overlaps_buffer))
                fixup.has_aliased_buffer_init = true;
            ++fixup.aliased_init_count;
        }
        if (img->published_to_gpu.load(std::memory_order_acquire))
            fixup.has_published_init = true;
        if (img->rt_pool_is_placed_alias && img->rt_pool_shared_memory && (img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) &&
            (img->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
            fixup.init_depth_clears.push_back(img);
            return;
        }
        const VkPipelineStageFlags2 src_stage = aliased_backing ? img_stages : VK_PIPELINE_STAGE_2_NONE;
        const VkAccessFlags2 src_access = aliased_backing ? img_write : 0;
        fixup.init_barriers.push_back(layout_barrier(img->image, img->aspects, VK_IMAGE_LAYOUT_UNDEFINED,
                                                     VK_IMAGE_LAYOUT_GENERAL, src_stage, src_access, dst_stage,
                                                     dst_access));
    };
    const size_t first_use_init_count = submit_bufs_.scratch_init.size();
    const bool cons_barriers = conservative_barriers();
    const VkPipelineStageFlags2 detile_dst_stages =
        cons_barriers ? img_stages : (VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    const VkAccessFlags2 detile_dst_access =
        cons_barriers ? img_rw : (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    for (Image* img : fixup.to_init) {
        if (!img->initialized && img->init_mark_gen != init_gen) {
            img->init_mark_gen = init_gen;
            submit_bufs_.scratch_init.push_back(img);
            push_init_barrier(img, img_stages, img_rw);
        }
        entry.release_objects.push_back(img);
    }
    for (Image* img : fixup.stale) {
        if (!img->initialized && img->init_mark_gen != init_gen) {
            img->init_mark_gen = init_gen;
            submit_bufs_.scratch_init.push_back(img);
            push_init_barrier(img, detile_dst_stages, detile_dst_access);
        }
    }
    for (const PendingDirectImageUpload& up : fixup.prepared.direct_uploads) {
        if (up.image && !up.image->initialized && up.image->init_mark_gen != init_gen) {
            up.image->init_mark_gen = init_gen;
            submit_bufs_.scratch_init.push_back(up.image);
            push_init_barrier(up.image, detile_dst_stages, detile_dst_access);
        }
    }
    for (const PendingDescriptorRebind& rb : fixup.rebinds) {
        if (rb.image && !rb.image->initialized && rb.image->init_mark_gen != init_gen) {
            rb.image->init_mark_gen = init_gen;
            submit_bufs_.scratch_init.push_back(rb.image);
            push_init_barrier(rb.image, img_stages, img_rw);
        }
    }
    // Any remaining first_use images from recordings (deduped in O(1) via init_mark_gen):
    // Streamed-managed images defer their UNDEFINED -> GENERAL check/claim into QueueCommit +
    // streamed_image_order_mutex_ so StreamedTextureManager and gfx_submit can never both emit UNDEFINED -> GENERAL.
    for (size_t i = 0; i < first_use_init_count; ++i) {
        Image* img = submit_bufs_.scratch_init[i];
        if (__builtin_expect(img->streamed_managed, 0))
            fixup.streamed_init_candidates.push_back(img);
        else
            push_init_barrier(img, img_stages, img_rw);
    }

    // Prepare coalesced descriptor-rebind staging payloads OFF q0_submit_mutex_ so record_fixup_cb_locked() holds
    // q0_submit_mutex_ only for Vulkan command recording.
    if (tls_prepared_rebinds.slab) {
        tls_prepared_rebinds.owner->release_tex_staging(static_cast<TexStagingSlab*>(tls_prepared_rebinds.slab));
        tls_prepared_rebinds.slab = nullptr;
    }
    tls_prepared_rebinds.owner = nullptr;
    if (!fixup.rebinds.empty()) {
        const uint32_t stride = heaps_.image_stride();
        tls_prepared_rebinds.slot_indices.clear();
        tls_prepared_rebinds.slot_indices.reserve(fixup.rebinds.size());
        for (const PendingDescriptorRebind& rb : fixup.rebinds) {
            if (rb.bytes.size() != stride || (rb.bytes.size() & 3u) != 0)
                stop_loudly("record_fixup_cb: descriptor rebind byte size mismatch", rb.bytes.size());
            tls_prepared_rebinds.slot_indices.push_back(rb.index);
        }
        tls_prepared_rebinds.dedup_probes = 0;
        mark_last_rebind_per_slot(tls_prepared_rebinds.slot_indices.data(), tls_prepared_rebinds.slot_indices.size(),
                                  tls_prepared_rebinds.keep_rebind, &tls_prepared_rebinds.dedup_probes);
        tls_prepared_rebinds.kept_order.clear();
        tls_prepared_rebinds.kept_order.reserve(fixup.rebinds.size());
        tls_prepared_rebinds.emitted_rebinds = 0;
        tls_prepared_rebinds.coalesced_rebinds = 0;
        fixup.rebind_waits.clear();
        fixup.rebind_waits_prepared = true;
        for (size_t i = 0; i < fixup.rebinds.size(); ++i) {
            if (tls_prepared_rebinds.keep_rebind[i]) {
                tls_prepared_rebinds.kept_order.push_back(i);
                ++tls_prepared_rebinds.emitted_rebinds;
                const PendingDescriptorRebind& rb = fixup.rebinds[i];
                if (rb.wait_semaphore != VK_NULL_HANDLE && rb.wait_value > 0)
                    fixup.rebind_waits.emplace_back(rb.wait_semaphore, rb.wait_value);
            } else {
                ++tls_prepared_rebinds.coalesced_rebinds;
            }
        }
        constexpr size_t kBatchedCopyThreshold = 8;
        tls_prepared_rebinds.batched_copy = tls_prepared_rebinds.kept_order.size() > kBatchedCopyThreshold;
        tls_prepared_rebinds.stg_buf = VK_NULL_HANDLE;
        if (tls_prepared_rebinds.batched_copy) {
            std::sort(tls_prepared_rebinds.kept_order.begin(), tls_prepared_rebinds.kept_order.end(),
                      [&](size_t a, size_t b) { return fixup.rebinds[a].index < fixup.rebinds[b].index; });
            const uint64_t total_bytes = uint64_t(tls_prepared_rebinds.kept_order.size()) * stride;
            uint64_t stg_off = 0;
            uint8_t* stg_map = nullptr;
            tls_prepared_rebinds.slab =
                acquire_tex_staging(total_bytes, 16, tls_prepared_rebinds.stg_buf, stg_off, stg_map);
            tls_prepared_rebinds.copies.clear();
            tls_prepared_rebinds.copies.reserve(tls_prepared_rebinds.kept_order.size());
            uint64_t cur_off = 0;
            for (size_t idx : tls_prepared_rebinds.kept_order) {
                const PendingDescriptorRebind& rb = fixup.rebinds[idx];
                std::memcpy(stg_map + cur_off, rb.bytes.data(), stride);
                const VkDeviceSize dst_off = VkDeviceSize(rb.index) * stride;
                if (!tls_prepared_rebinds.copies.empty() &&
                    tls_prepared_rebinds.copies.back().srcOffset + tls_prepared_rebinds.copies.back().size ==
                        stg_off + cur_off &&
                    tls_prepared_rebinds.copies.back().dstOffset + tls_prepared_rebinds.copies.back().size == dst_off) {
                    tls_prepared_rebinds.copies.back().size += stride;
                } else {
                    tls_prepared_rebinds.copies.push_back({stg_off + cur_off, dst_off, stride});
                }
                cur_off += stride;
            }
        }
        tls_prepared_rebinds.owner = this;
        tls_prepared_rebinds.src_data = fixup.rebinds.data();
        tls_prepared_rebinds.src_size = fixup.rebinds.size();
    }

    // P1-04: Classify stale detile destinations into exclusive brand-new first-detile vs already-visible/aliased
    // mutations so pure brand-new exclusive batches skip conservative q1..q4 async-reader waits.
    for (const auto& [img, mask] : fixup.stale_work) {
        (void)mask;
        if (img->has_aliased_backing()) {
            fixup.has_aliased_stale = true;
            if (!img->rt_pool_is_placed_alias && (!img->rt_pool_planned || img->rt_pool_overlaps_buffer))
                fixup.has_aliased_buffer_stale = true;
        }
        const bool exclusive_first_detile = img->newly_created_unpublished.load(std::memory_order_acquire) &&
                                            !img->published_to_gpu.load(std::memory_order_acquire) &&
                                            !img->initialized.load(std::memory_order_acquire) &&
                                            !img->has_aliased_backing();
        if (!exclusive_first_detile)
            fixup.has_visible_redetile = true;
    }
    for (const PendingDirectImageUpload& up : fixup.prepared.direct_uploads) {
        if (!up.image)
            continue;
        if (up.image->has_aliased_backing()) {
            fixup.has_aliased_stale = true;
            if (!up.image->rt_pool_is_placed_alias && (!up.image->rt_pool_planned || up.image->rt_pool_overlaps_buffer))
                fixup.has_aliased_buffer_stale = true;
        }
        const bool exclusive_first = up.image->newly_created_unpublished.load(std::memory_order_acquire) &&
                                     !up.image->published_to_gpu.load(std::memory_order_acquire) &&
                                     !up.image->initialized.load(std::memory_order_acquire) &&
                                     !up.image->has_aliased_backing();
        if (!exclusive_first)
            fixup.has_visible_redetile = true;
    }
    if (!fixup.prepared.cpu_refresh.empty()) {
        ++cpu_refresh_waits_;
        for (uint32_t q = 0; q < vk_queue_count_; ++q)
            wait_queue_serial(q, q_submitted_[q].load(std::memory_order_acquire));
    }
    if (__builtin_expect(batch.track_stutter, 0))
        batch.post_flush_plan_ns = now_monotonic_ns() - flush_end_ns;
}

VkDeviceContext::TexStagingSlab* VkDeviceContext::acquire_tex_staging(uint64_t bytes, uint64_t align, VkBuffer& out_buf,
                                                                      uint64_t& out_offset, uint8_t*& out_map,
                                                                      bool allow_fail) {
    if (allow_fail) {
        uint32_t armed = direct_upload_staging_fail_after_.load(std::memory_order_acquire);
        while (armed > 0) {
            if (direct_upload_staging_fail_after_.compare_exchange_weak(armed, armed - 1, std::memory_order_acq_rel,
                                                                        std::memory_order_acquire)) {
                if (armed == 1)
                    return nullptr;
                break;
            }
        }
    }
    constexpr uint64_t kDefaultSlabBytes = 16ull << 20; // holds a full 3840x2160 3-plane Bink frame (12.7 MiB)
    const uint64_t a = std::max<uint64_t>(16, align);
    {
        std::lock_guard<std::mutex> lock(tex_staging_.mutex);
        // Prefer an active slab with tail space (packs multiple refreshes from one submission), else an idle slab.
        TexStagingSlab* idle_hit = nullptr;
        for (TexStagingSlab* s : tex_staging_.slabs) {
            const uint64_t off = (s->cursor + a - 1) & ~(a - 1);
            if (off + bytes <= s->capacity) {
                if (s->in_flight > 0) {
                    s->cursor = off + bytes;
                    ++s->in_flight;
                    out_buf = s->buffer;
                    out_offset = off;
                    out_map = s->map + off;
                    tex_staging_.reuses.fetch_add(1, std::memory_order_relaxed);
                    return s;
                }
                if (!idle_hit || s->capacity < idle_hit->capacity)
                    idle_hit = s;
            }
        }
        if (idle_hit) {
            idle_hit->cursor = bytes;
            idle_hit->in_flight = 1;
            out_buf = idle_hit->buffer;
            out_offset = 0;
            out_map = idle_hit->map;
            tex_staging_.reuses.fetch_add(1, std::memory_order_relaxed);
            return idle_hit;
        }
    }
    const uint64_t cap = std::max<uint64_t>(kDefaultSlabBytes, (bytes + 0xffffull) & ~0xffffull);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = cap;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT; // also depth copy & SS-10 split-span indirect gather
    auto* s = new TexStagingSlab();
    s->capacity = cap;
    gpu_memory_.card().share_between_queues(bci);
    if (vkCreateBuffer(device_, &bci, nullptr, &s->buffer) != VK_SUCCESS) {
        delete s;
        if (allow_fail)
            return nullptr;
        stop_loudly("out of memory for a texture upload staging slab", 0);
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, s->buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits,
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* raw_map = nullptr;
    const bool mem_allocated = ai.memoryTypeIndex != UINT32_MAX &&
                               gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &s->memory) == VK_SUCCESS;
    if (!mem_allocated || vkBindBufferMemory(device_, s->buffer, s->memory, 0) != VK_SUCCESS ||
        vkMapMemory(device_, s->memory, 0, cap, 0, &raw_map) != VK_SUCCESS) {
        vkDestroyBuffer(device_, s->buffer, nullptr);
        if (mem_allocated)
            gpu_memory_.card().free(s->memory);
        delete s;
        if (allow_fail)
            return nullptr;
        stop_loudly("out of memory for a texture upload staging slab", 0);
    }
    s->map = static_cast<uint8_t*>(raw_map);
    s->cursor = bytes;
    s->in_flight = 1;
    {
        std::lock_guard<std::mutex> lock(tex_staging_.mutex);
        tex_staging_.slabs.push_back(s);
        tex_staging_.pooled_bytes += cap;
    }
    tex_staging_.allocs.fetch_add(1, std::memory_order_relaxed);
    out_buf = s->buffer;
    out_offset = 0;
    out_map = s->map;
    return s;
}

uint64_t VkDeviceContext::tex_staging_in_flight_for_test() noexcept {
    std::lock_guard<std::mutex> lock(tex_staging_.mutex);
    uint64_t total = 0;
    for (const TexStagingSlab* s : tex_staging_.slabs)
        total += s->in_flight;
    return total;
}

void VkDeviceContext::retain_tex_staging(TexStagingSlab* slab) {
    if (!slab)
        return;
    std::lock_guard<std::mutex> lock(tex_staging_.mutex);
    ++slab->in_flight;
}

void VkDeviceContext::release_tex_staging(TexStagingSlab* slab) {
    constexpr uint64_t kMaxPooledBytes = 64ull << 20; // keep up to 64 MiB (4 x 16 MiB slabs) persistently mapped
    bool destroy_now = false;
    {
        std::lock_guard<std::mutex> lock(tex_staging_.mutex);
        if (--slab->in_flight == 0) {
            slab->cursor = 0;
            if (tex_staging_.pooled_bytes > kMaxPooledBytes) {
                tex_staging_.slabs.erase(std::remove(tex_staging_.slabs.begin(), tex_staging_.slabs.end(), slab),
                                         tex_staging_.slabs.end());
                tex_staging_.pooled_bytes -= slab->capacity;
                destroy_now = true;
            }
        }
    }
    if (destroy_now) {
        if (slab->map)
            vkUnmapMemory(device_, slab->memory);
        vkDestroyBuffer(device_, slab->buffer, nullptr);
        gpu_memory_.card().free(slab->memory);
        delete slab;
    }
}

void VkDeviceContext::destroy_tex_staging_pool() {
    std::vector<TexStagingSlab*> dead;
    {
        std::lock_guard<std::mutex> lock(tex_staging_.mutex);
        dead.swap(tex_staging_.slabs);
        tex_staging_.pooled_bytes = 0;
    }
    for (TexStagingSlab* s : dead) {
        if (s->map)
            vkUnmapMemory(device_, s->memory);
        if (s->buffer)
            vkDestroyBuffer(device_, s->buffer, nullptr);
        if (s->memory)
            gpu_memory_.card().free(s->memory);
        delete s;
    }
}

void VkDeviceContext::refresh_guest_image_locked(Image* img, VkCommandBuffer cmd, Retire& entry) {
    if (__builtin_expect(!vk_format_holds_dxgi_bytes(img->format, img->dxgi_format), 0)) {
        char buf[280];
        std::snprintf(buf, sizeof buf,
                      "cpu detile of a stand-in image at 0x%llx (DXGI format %u held in VkFormat %d): raw bpe "
                      "conversion is not built",
                      static_cast<unsigned long long>(img->guest_va), img->dxgi_format, int(img->format));
        stop_loudly_reason("gfx", "standin_detile", buf, 0);
    }
    if (img->samples > 1) {
        char buf[240];
        std::snprintf(buf, sizeof buf,
                      "a tiled upload into a multisampled texture at 0x%llx (format %u, %ux%u, %u samples): its layout "
                      "on the console is unknown (q24) and the layer never reads or writes its bytes raw",
                      static_cast<unsigned long long>(img->guest_va), img->dxgi_format, img->width, img->height,
                      img->samples);
        stop_loudly(buf, 0);
    }
    const memory::Classification cls = gpu_memory_.classification_of(img->guest_va);
    if (cls.row == memory::Row::NotGpu) { // the arena's GPU alias and video-only memory: detiled_on_gpu
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "a texture over game memory no device range holds (in %s): at 0x%llx, DXGI format %u, %ux%ux%u, "
                      "%u layers, %u mips, layout 0x%x, dimension "
                      "%u, flags 0x%x, %llu bytes",
                      cls.pool, static_cast<unsigned long long>(img->guest_va), img->dxgi_format, img->width,
                      img->height, img->depth, img->layers, img->mips, img->xg_desc.layout, img->xg_desc.dimension,
                      img->xg_desc.flags, static_cast<unsigned long long>(img->guest_bytes));
        stop_loudly(buf, 0);
    }
    if (img->first_mip)
        stop_loudly("a texture whose view names only its lower mips, over memory detiled on the CPU: not built", 0);
    const FormatMetrics fm = format_metrics(img->dxgi_format);
    if (!fm.bytes_per_element)
        stop_loudly("detiling a texture whose format XG does not verify", 0);
    void* comp = nullptr;
    if (host_XGCreateTextureComputer(&img->xg_desc, &comp) != kS_OK || !comp)
        stop_loudly("XGCreateTextureComputer refused a texture over game memory", 0);
    const bool volume = img->type == VK_IMAGE_TYPE_3D;
    const uint32_t layers = volume ? 1 : img->layers;
    const uint64_t sub_align = std::max<uint64_t>(
        16, std::max<uint64_t>(fm.bytes_per_element, phys_props_.limits.optimalBufferCopyOffsetAlignment));
    struct Sub {
        uint32_t index, pitch, slice_pitch;
        uint64_t offset;
    };
    std::vector<VkBufferImageCopy> regions;
    std::vector<Sub> subs;
    uint64_t total = 0;
    for (uint32_t l = 0; l < layers; ++l)
        for (uint32_t m = 0; m < img->mips; ++m) {
            const uint32_t w = std::max(1u, img->width >> m), h = std::max(1u, img->height >> m);
            const uint32_t d = volume ? std::max(1u, img->depth >> m) : 1u;
            const uint32_t bw = (w + fm.block_width - 1) / fm.block_width,
                           bh = (h + fm.block_height - 1) / fm.block_height;
            const uint32_t pitch = bw * fm.bytes_per_element;
            subs.push_back({l * img->mips + m, pitch, pitch * bh, total});
            VkBufferImageCopy r{};
            r.bufferOffset = total;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, 1};
            r.imageExtent = {w, h, d};
            regions.push_back(r);
            total = (total + uint64_t(pitch) * bh * d + sub_align - 1) & ~(sub_align - 1);
        }
    VkBuffer buf = VK_NULL_HANDLE;
    uint64_t base_off = 0;
    uint8_t* map = nullptr;
    TexStagingSlab* slab = acquire_tex_staging(total, sub_align, buf, base_off, map);
    for (VkBufferImageCopy& r : regions)
        r.bufferOffset += base_off;
    auto* vt = *static_cast<void* const* const*>(comp);
    using CopyFrom = int32_t(GFX_MS_ABI*)(void*, void*, uint32_t, uint32_t, uint32_t, const void*, uint32_t, uint32_t);
    for (const Sub& u : subs) {
        const int32_t hr = reinterpret_cast<CopyFrom>(vt[9])(
            comp, map + u.offset, 0, u.index, 0, reinterpret_cast<const void*>(img->guest_va), u.pitch, u.slice_pitch);
        if (hr != kS_OK) {
            reinterpret_cast<uint32_t(GFX_MS_ABI*)(void*)>(vt[1])(comp);
            char buf[224];
            std::snprintf(buf, sizeof buf,
                          "cpu detile: XG CopyFromSubresource failed (hr=0x%08x) for texture at 0x%llx (DXGI %u, "
                          "subresource %u)",
                          static_cast<uint32_t>(hr), static_cast<unsigned long long>(img->guest_va), img->dxgi_format,
                          u.index);
            stop_loudly(buf, 0);
        }
    }
    reinterpret_cast<uint32_t(GFX_MS_ABI*)(void*)>(vt[1])(comp);
    VkPipelineStageFlags2 img_stages = 0;
    VkAccessFlags2 img_write = 0, img_rw = 0;
    q0_image_barrier_masks(conservative_barriers(), img_stages, img_write, img_rw);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = img_stages;
    mb.srcAccessMask = img_write;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep); // earlier reads of the old pixels finish first
    vkCmdCopyBufferToImage(cmd, buf, img->image, VK_IMAGE_LAYOUT_GENERAL, uint32_t(regions.size()), regions.data());
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = img_stages;
    mb.dstAccessMask = img_rw;
    vkCmdPipelineBarrier2(cmd, &dep);
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++stats_.texture_refreshes;
    }
    entry.release_slabs.push_back(slab);
}

bool VkDeviceContext::enqueue_direct_image_upload(Image* img, const void* src_bytes, uint32_t width, uint32_t height,
                                                  uint32_t pitch, uint64_t bytes) {
    const vk_detail::DirectImageUploadRequest req{img, src_bytes, width, height, pitch, bytes};
    return enqueue_direct_image_uploads(&req, 1);
}

uint64_t VkDeviceContext::mark_direct_upload_epoch() noexcept {
    const uint64_t cur = direct_upload_seq_.load(std::memory_order_acquire);
    const uint64_t sealed = direct_upload_sealed_seq_.load(std::memory_order_acquire);
    if (__builtin_expect(cur == sealed, 1))
        return sealed;
    std::lock_guard<std::mutex> lock(stale_mutex_);
    const uint64_t latest = direct_upload_seq_.load(std::memory_order_acquire);
    direct_upload_sealed_seq_.store(latest, std::memory_order_release);
    return latest;
}

bool VkDeviceContext::enqueue_direct_image_uploads(const vk_detail::DirectImageUploadRequest* reqs, size_t count) {
    if (!reqs || count == 0 || device_lost())
        return false;

    struct ValidatedUpload {
        Image* img = nullptr;
        const uint8_t* src = nullptr;
        uint32_t bpe = 0;
        uint32_t copy_w = 0;
        uint32_t copy_h = 0;
        uint32_t copy_d = 1;
        uint32_t mip = 0;
        uint32_t layer = 0;
        uint64_t row_bytes = 0;
        uint64_t eff_pitch = 0;
        uint64_t eff_slice_pitch = 0;
        bool flat_copy = false;
        uint64_t staged_bytes = 0;
        uint64_t sub_align = 16;
    };
    std::vector<ValidatedUpload> plan;
    plan.reserve(count);

    // Pass 1: validate every plane before allocating any staging slab or mutating pending_direct_uploads_ (S12).
    for (size_t i = 0; i < count; ++i) {
        const vk_detail::DirectImageUploadRequest& r = reqs[i];
        Image* img = r.image;
        if (!img || !img->image || !r.src_bytes || !r.bytes)
            return false;
        if (img->samples > 1 || (img->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0 ||
            (img->type != VK_IMAGE_TYPE_2D && img->type != VK_IMAGE_TYPE_3D))
            return false;
        if (r.mip >= std::max(1u, img->mips))
            return false;
        if (img->type == VK_IMAGE_TYPE_3D ? (r.layer != 0) : (r.layer >= std::max(1u, img->layers)))
            return false;
        if (__builtin_expect(!vk_format_holds_dxgi_bytes(img->format, img->dxgi_format), 0)) {
            char buf[280];
            std::snprintf(buf, sizeof buf,
                          "direct image upload into a stand-in image at 0x%llx (DXGI format %u held in VkFormat %d): "
                          "raw bpe conversion is not built",
                          static_cast<unsigned long long>(img->guest_va), img->dxgi_format, int(img->format));
            stop_loudly_reason("gfx", "standin_direct_upload", buf, 0);
        }
        const FormatMetrics fm = format_metrics(img->dxgi_format);
        if (fm.is_bc || fm.bytes_per_element == 0)
            return false;
        const uint32_t bpe = fm.bytes_per_element;
        const uint32_t mip_w = std::max(1u, img->width >> r.mip);
        const uint32_t mip_h = std::max(1u, img->height >> r.mip);
        const uint32_t mip_d = (img->type == VK_IMAGE_TYPE_3D) ? std::max(1u, img->depth >> r.mip) : 1u;
        const uint32_t copy_w = r.width ? std::min(r.width, mip_w) : mip_w;
        const uint32_t copy_h = r.height ? std::min(r.height, mip_h) : mip_h;
        const uint32_t copy_d = (img->type == VK_IMAGE_TYPE_3D) ? (r.depth ? std::min(r.depth, mip_d) : mip_d) : 1u;
        if (!copy_w || !copy_h || !copy_d)
            return false;
        const uint64_t row_bytes = uint64_t(copy_w) * bpe;
        const uint64_t eff_pitch = r.pitch ? uint64_t(r.pitch) : row_bytes;
        if (eff_pitch < row_bytes)
            return false;
        const uint64_t min_slice_bytes = (copy_h > 1 ? uint64_t(copy_h - 1) * eff_pitch : 0) + row_bytes;
        const uint64_t eff_slice_pitch =
            (copy_d > 1) ? (r.slice_pitch ? uint64_t(r.slice_pitch) : eff_pitch * copy_h) : min_slice_bytes;
        if (copy_d > 1 && eff_slice_pitch < min_slice_bytes)
            return false;
        const uint64_t min_src_bytes = (copy_d > 1 ? uint64_t(copy_d - 1) * eff_slice_pitch : 0) + min_slice_bytes;
        if (r.bytes < min_src_bytes)
            return false;

        const bool flat_copy = (copy_d == 1)
                                   ? ((eff_pitch == row_bytes) || ((eff_pitch % bpe) == 0))
                                   : (((eff_pitch % bpe) == 0) && ((eff_slice_pitch % eff_pitch) == 0) &&
                                      (eff_pitch / bpe <= UINT32_MAX) && (eff_slice_pitch / eff_pitch <= UINT32_MAX));
        const uint64_t staged_bytes = flat_copy ? min_src_bytes : (row_bytes * copy_h * copy_d);
        const uint64_t sub_align =
            std::max<uint64_t>(16, std::max<uint64_t>(bpe, phys_props_.limits.optimalBufferCopyOffsetAlignment));
        plan.push_back(ValidatedUpload{img, static_cast<const uint8_t*>(r.src_bytes), bpe, copy_w, copy_h, copy_d,
                                       r.mip, r.layer, row_bytes, eff_pitch, eff_slice_pitch, flat_copy, staged_bytes,
                                       sub_align});
    }

    // Pass 2: stage every plane into pooled TexStagingSlabs; roll back cleanly if any slab acquisition fails.
    std::vector<PendingDirectImageUpload> staged;
    staged.reserve(count);
    auto rollback_staged = [&]() {
        for (PendingDirectImageUpload& u : staged) {
            if (u.slab)
                release_tex_staging(u.slab);
            if (u.image)
                u.image->release();
        }
        staged.clear();
    };
    for (const ValidatedUpload& v : plan) {
        VkBuffer stg_buf = VK_NULL_HANDLE;
        uint64_t stg_off = 0;
        uint8_t* stg_map = nullptr;
        TexStagingSlab* slab =
            acquire_tex_staging(v.staged_bytes, v.sub_align, stg_buf, stg_off, stg_map, /*allow_fail=*/true);
        if (!slab || !stg_map || stg_buf == VK_NULL_HANDLE) {
            if (slab)
                release_tex_staging(slab);
            rollback_staged();
            return false;
        }
        if (v.flat_copy) {
            std::memcpy(stg_map, v.src, static_cast<size_t>(v.staged_bytes));
        } else {
            for (uint32_t z = 0; z < v.copy_d; ++z) {
                const uint8_t* src_slice = v.src + uint64_t(z) * v.eff_slice_pitch;
                uint8_t* dst_slice = stg_map + uint64_t(z) * v.copy_h * v.row_bytes;
                for (uint32_t y = 0; y < v.copy_h; ++y)
                    std::memcpy(dst_slice + uint64_t(y) * v.row_bytes, src_slice + uint64_t(y) * v.eff_pitch,
                                static_cast<size_t>(v.row_bytes));
            }
        }

        VkBufferImageCopy region{};
        region.bufferOffset = stg_off;
        region.bufferRowLength = (v.flat_copy && v.eff_pitch != v.row_bytes) ? uint32_t(v.eff_pitch / v.bpe) : 0u;
        region.bufferImageHeight = (v.copy_d > 1 && v.flat_copy && v.eff_slice_pitch != v.eff_pitch * v.copy_h)
                                       ? uint32_t(v.eff_slice_pitch / v.eff_pitch)
                                       : 0u;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, v.mip, v.layer, 1};
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {v.copy_w, v.copy_h, v.copy_d};

        v.img->retain();
        staged.push_back(PendingDirectImageUpload{v.img, slab, stg_buf, region, false});
    }

    // Pass 3: commit the entire frame's planes atomically under one stale_mutex_ acquisition.
    std::vector<PendingDirectImageUpload> replaced;
    {
        std::lock_guard<std::mutex> lock(stale_mutex_);
        if (device_lost()) {
            rollback_staged();
            return false;
        }
        const uint64_t sealed = direct_upload_sealed_seq_.load(std::memory_order_acquire);
        for (PendingDirectImageUpload& next : staged) {
            next.enqueue_seq = direct_upload_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
            // Remove earlier unsealed uploads completely covered by `next` and always append `next` at the tail so
            // mixed-extent uploads (e.g. full -> partial -> full) strictly preserve enqueue order.
            const auto& nr = next.region;
            size_t keep = 0;
            for (size_t i = 0; i < pending_direct_uploads_.size(); ++i) {
                PendingDirectImageUpload& cur = pending_direct_uploads_[i];
                const auto& cr = cur.region;
                const bool superseded = cur.enqueue_seq > sealed && cur.image == next.image &&
                                        cr.imageSubresource.mipLevel == nr.imageSubresource.mipLevel &&
                                        cr.imageSubresource.baseArrayLayer == nr.imageSubresource.baseArrayLayer &&
                                        cr.imageOffset.x >= nr.imageOffset.x && cr.imageOffset.y >= nr.imageOffset.y &&
                                        cr.imageOffset.z >= nr.imageOffset.z &&
                                        uint64_t(cr.imageOffset.x) + cr.imageExtent.width <=
                                            uint64_t(nr.imageOffset.x) + nr.imageExtent.width &&
                                        uint64_t(cr.imageOffset.y) + cr.imageExtent.height <=
                                            uint64_t(nr.imageOffset.y) + nr.imageExtent.height &&
                                        uint64_t(cr.imageOffset.z) + cr.imageExtent.depth <=
                                            uint64_t(nr.imageOffset.z) + nr.imageExtent.depth;
                if (superseded) {
                    replaced.push_back(cur);
                } else {
                    if (keep != i)
                        pending_direct_uploads_[keep] = cur;
                    ++keep;
                }
            }
            pending_direct_uploads_.resize(keep);
            pending_direct_uploads_.push_back(next);
        }
    }
    for (PendingDirectImageUpload& old : replaced) {
        if (old.slab)
            release_tex_staging(old.slab);
        if (old.image)
            old.image->release();
    }
    return true;
}

bool VkDeviceContext::enqueue_direct_linear_texture_upload(Image* img, const void* src_bytes, uint64_t bytes) {
    if (!img || !img->image || !src_bytes || !bytes || device_lost())
        return false;
    if (img->samples > 1 || (img->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0 ||
        (img->type != VK_IMAGE_TYPE_2D && img->type != VK_IMAGE_TYPE_3D))
        return false;
    if (img->mips != 1 || img->layers != 1)
        return false;
    if (img->xg_desc.layout != kXgLayoutLinear && img->xg_desc.layout != kXgLayoutRowMajor)
        return false;
    if (__builtin_expect(!vk_format_holds_dxgi_bytes(img->format, img->dxgi_format), 0)) {
        char buf[280];
        std::snprintf(buf, sizeof buf,
                      "direct linear upload into a stand-in image at 0x%llx (DXGI format %u held in VkFormat %d): raw "
                      "bpe conversion is not built",
                      static_cast<unsigned long long>(img->guest_va), img->dxgi_format, int(img->format));
        stop_loudly_reason("gfx", "standin_direct_upload", buf, 0);
    }
    const FormatMetrics fm = format_metrics(img->dxgi_format);
    if (fm.is_bc || fm.bytes_per_element == 0)
        return false;

    std::vector<XgSubresourceAddressing> subs;
    xg_subresource_addressing(img->xg_desc, subs);
    if (subs.size() != 1 || !subs[0].linear)
        return false;
    const XgSubresourceAddressing& a = subs[0];
    if (a.base >= bytes || a.z_stride > UINT32_MAX)
        return false;

    vk_detail::DirectImageUploadRequest req{};
    req.image = img;
    req.src_bytes = static_cast<const uint8_t*>(src_bytes) + a.base;
    req.width = img->width;
    req.height = img->height;
    req.pitch = a.row_pitch;
    req.bytes = bytes - a.base;
    req.depth = (img->type == VK_IMAGE_TYPE_3D) ? img->depth : 1u;
    req.slice_pitch = static_cast<uint32_t>(a.z_stride);
    req.mip = 0;
    req.layer = 0;
    return enqueue_direct_image_uploads(&req, 1);
}

void VkDeviceContext::note_direct_uploads_submitted_locked(const std::vector<PendingDirectImageUpload>& uploads,
                                                           uint64_t q0_serial) noexcept {
    for (const PendingDirectImageUpload& up : uploads) {
        if (!up.image)
            continue;
        up.image->published_to_gpu.store(true, std::memory_order_release);
        up.image->newly_created_unpublished.store(false, std::memory_order_release);
        stamp_image_writer_frontier(up.image, 0, q0_serial, true);
    }
}

void VkDeviceContext::discard_unsubmitted_direct_uploads(std::vector<PendingDirectImageUpload>& uploads) noexcept {
    for (PendingDirectImageUpload& up : uploads) {
        if (up.handed_to_retire)
            continue;
        if (up.slab) {
            release_tex_staging(up.slab);
            up.slab = nullptr;
        }
        if (up.image) {
            up.image->release();
            up.image = nullptr;
        }
    }
    uploads.clear();
}

} // namespace host::gfx
