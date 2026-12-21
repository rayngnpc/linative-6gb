#include "gfx/rt_manager.h"
#include "gfx/rt_manager_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <optional>
#include <unordered_map>

#include "diag/diag.h"
#include "gfx/gfx_abi.h"
#include "gfx/memory/gpu_memory.h"

namespace host::gfx {

using namespace rt_detail;

RtOpResult RtManager::admit_ops(VkCommandBuffer cmd, const RtOpPayload* ops, size_t op_count, memory::GpuMemory& gm,
                                uint64_t submit_ticket, std::vector<std::function<void()>>& on_complete,
                                std::vector<std::function<void()>>& pre_fence,
                                std::function<void(const RtOpResult&)> on_async_error, bool* out_published_table,
                                AdmitTimings* out_timings, bool* out_in_place_as_update, bool compute_family,
                                uint64_t admission_unmap_seq) {
    if (out_published_table)
        *out_published_table = false;
    if (out_timings)
        *out_timings = {};
    if (out_in_place_as_update)
        *out_in_place_as_update = false;

    // Destroy any detached BlasSnapshots / displaced NativeAsObj refs strictly AFTER `mutex_` unlocks.
    std::vector<std::shared_ptr<const BlasSnapshot>> deferred_snaps_to_drop;
    std::vector<std::shared_ptr<NativeAsObj>> deferred_objs_to_drop;

    const uint64_t tl0 = out_timings ? now_rt_ns() : 0;
    std::lock_guard lk(mutex_);
    struct DeferredDropDrain {
        RtManager& self;
        std::vector<std::shared_ptr<const BlasSnapshot>>& snaps_out;
        std::vector<std::shared_ptr<NativeAsObj>>& objs_out;
        ~DeferredDropDrain() {
            if (!self.deferred_dropped_snaps_.empty())
                snaps_out.swap(self.deferred_dropped_snaps_);
            if (!self.deferred_dropped_objs_.empty())
                objs_out.swap(self.deferred_dropped_objs_);
        }
    } deferred_drop_drain{*this, deferred_snaps_to_drop, deferred_objs_to_drop};
    if (out_timings)
        out_timings->lock_ns = now_rt_ns() - tl0;
    if (!ready_)
        return RtOpResult::fail(RtOpError::NotReady, "RtManager: admit_ops called while not ready");

    struct TimingScope {
        AdmitTimings*& slot;
        explicit TimingScope(AdmitTimings*& s, AdmitTimings* v) : slot(s) { slot = v; }
        ~TimingScope() { slot = nullptr; }
    } timing_scope(active_admit_timings_, out_timings);
    struct StageScope {
        VkPipelineStageFlags2& stages;
        StageScope(VkPipelineStageFlags2& s, bool compute) : stages(s) {
            stages = compute ? ~VkPipelineStageFlags2{VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT} : ~VkPipelineStageFlags2{0};
        }
        ~StageScope() { stages = ~VkPipelineStageFlags2{0}; }
    } stage_scope(cmd_stages_, compute_family);

    // Proactively reap already-completed retired AS slices before allocating new storage so free spans are reused.
    if (!retired_.empty() && completed_) {
        const uint64_t tr0 = out_timings ? now_rt_ns() : 0;
        reap_locked(completed_());
        if (out_timings)
            out_timings->reap_ns += now_rt_ns() - tr0;
    }

    std::vector<TouchedTransient> touched_slabs;
    auto bind_leases_to_completion = [&]() {
        if (!touched_slabs.empty() || !retired_.empty()) {
            on_complete.push_back([this, touched = std::move(touched_slabs)]() {
                const uint64_t done = completed_ ? completed_() : 0;
                const bool need_reap = completed_ && min_retired_serial_.load(std::memory_order_acquire) <= done;
                if (touched.empty() && !need_reap)
                    return;
                std::lock_guard lk2(mutex_);
                if (!ready_)
                    return;
                if (need_reap)
                    reap_locked(done);
                if (!touched.empty())
                    release_transient_slabs_locked(touched);
            });
            touched_slabs.clear();
        }
    };

    const uint64_t batch_unmap_seq = admission_unmap_seq ? admission_unmap_seq : gm.unmap_seq();
    bool published_table = false;
    bool in_place_as_update = false;
    for (size_t i = 0; i < op_count;) {
        const RtOpPayload& op = ops[i];
        const uint64_t op0 = out_timings ? now_rt_ns() : 0;
        RtOpResult r = RtOpResult::success();
        size_t j = i + 1;
        if (op.kind == RtOpPayload::Kind::Copy) {
            while (j < op_count && ops[j].kind == RtOpPayload::Kind::Copy)
                ++j;
            r = record_copy_batch_locked(cmd, ops + i, j - i, submit_ticket, batch_unmap_seq, on_complete);
            if (out_timings)
                out_timings->copy_ns += now_rt_ns() - op0;
        } else if (op.build.inputs_type == 1u) {
            while (j < op_count && ops[j].kind == RtOpPayload::Kind::Build && ops[j].build.inputs_type == 1u)
                ++j;
            bool batch_in_place = false;
            r = record_blas_batch_locked(cmd, ops + i, j - i, gm, submit_ticket, batch_unmap_seq, on_complete,
                                         touched_slabs, &batch_in_place);
            in_place_as_update |= batch_in_place;
            if (out_timings)
                out_timings->blas_ns += now_rt_ns() - op0;
        } else if (op.build.inputs_type == 0u) {
            while (j < op_count && ops[j].kind == RtOpPayload::Kind::Build && ops[j].build.inputs_type == 0u)
                ++j;
            bool batch_pub = false;
            r = record_tlas_batch_locked(cmd, ops + i, j - i, gm, submit_ticket, batch_unmap_seq, on_complete,
                                         pre_fence, on_async_error, touched_slabs, &batch_pub, compute_family);
            published_table |= batch_pub;
            if (out_timings)
                out_timings->tlas_ns += now_rt_ns() - op0;
        } else {
            r = RtOpResult::fail(RtOpError::UnsupportedGeometryType,
                                 "RtManager: unsupported acceleration structure inputs_type=" +
                                     std::to_string(op.build.inputs_type));
        }
        if (!r.ok) {
            if (out_published_table)
                *out_published_table = published_table;
            if (out_in_place_as_update)
                *out_in_place_as_update = in_place_as_update;
            bind_leases_to_completion();
            return r;
        }
        i = j;
    }
    if (pending_tlas_table_publish_) {
        bool flush_pub = false;
        RtOpResult pub = flush_pending_slot_clears_locked(cmd, submit_ticket, on_complete, &flush_pub, compute_family);
        published_table |= flush_pub;
        if (!pub.ok) {
            if (out_published_table)
                *out_published_table = published_table;
            if (out_in_place_as_update)
                *out_in_place_as_update = in_place_as_update;
            bind_leases_to_completion();
            return pub;
        }
    }
    if (out_published_table)
        *out_published_table = published_table;
    if (out_in_place_as_update)
        *out_in_place_as_update = in_place_as_update;
    bind_leases_to_completion();
    return RtOpResult::success();
}

RtOpResult RtManager::record_tlas_batch_locked(VkCommandBuffer cmd, const RtOpPayload* ops, size_t count,
                                               memory::GpuMemory& gm, uint64_t submit_ticket, uint64_t batch_unmap_seq,
                                               std::vector<std::function<void()>>& on_complete,
                                               std::vector<std::function<void()>>& pre_fence,
                                               const std::function<void(const RtOpResult&)>& on_async_error,
                                               std::vector<TouchedTransient>& touched, bool* out_published_table,
                                               bool compute_family) {
    if (out_published_table)
        *out_published_table = false;

    struct PreparedTlas {
        uint64_t dest_va = 0;
        uint64_t dest_size = 0;
        uint32_t slot_idx = UINT32_MAX;
        uint64_t native_as_addr = 0;
        VkAccelerationStructureGeometryKHR vg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        VkAccelerationStructureBuildRangeInfoKHR ri{};
        VkAccelerationStructureBuildGeometryInfoKHR bgi{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        std::shared_ptr<NativeAsObj> dst_obj;
        std::vector<std::shared_ptr<NativeAsObj>> displaced;
        std::shared_ptr<const BlasSnapshot> pinned_snapshot;
        uint8_t* miss_map = nullptr;
        size_t used_words = 0;
        size_t map_count = 0;
        bool check_sampled = false;
    };

    struct BatchPatch {
        PatchPush pc{};
        VkBuffer dev_miss_buffer = VK_NULL_HANDLE;
        VkDeviceSize dev_miss_offset = 0;
        VkBuffer host_miss_buffer = VK_NULL_HANDLE;
        VkDeviceSize host_miss_offset = 0;
        VkDeviceSize miss_bytes = 0;
        bool check = false;
    };

    std::vector<PreparedTlas> batch;
    batch.reserve(count);
    std::vector<BatchPatch> batch_patches;
    std::vector<uint32_t> batch_cleared_slots;
    bool published_any = false;
    VaBoundsScope va_bounds_scope{*this};

    auto flush_batch = [&]() -> RtOpResult {
        if (batch.empty())
            return RtOpResult::success();
        const bool had_patches = !batch_patches.empty();
        if (had_patches) {
            for (const auto& bp : batch_patches)
                vkCmdFillBuffer(cmd, bp.dev_miss_buffer, bp.dev_miss_offset, bp.miss_bytes, 0u);
            emit_mem_barrier(cmd, kRtBuildInputSrcStages & cmd_stages_, VK_ACCESS_2_MEMORY_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                 VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                 VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
            VkPipeline bound_pipe = VK_NULL_HANDLE;
            for (const auto& bp : batch_patches) {
                const VkPipeline want_pipe = bp.check ? patch_check_pipe_ : patch_pipe_;
                if (want_pipe != bound_pipe) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, want_pipe);
                    bound_pipe = want_pipe;
                }
                vkCmdPushConstants(cmd, patch_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bp.pc), &bp.pc);
                vkCmdDispatch(cmd, (bp.pc.inst_count + 63u) / 64u, 1, 1);
            }
            emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COPY_BIT,
                             VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                                 VK_ACCESS_2_TRANSFER_READ_BIT);
            for (const auto& bp : batch_patches) {
                const VkBufferCopy copy{bp.dev_miss_offset, bp.host_miss_offset, bp.miss_bytes};
                vkCmdCopyBuffer(cmd, bp.dev_miss_buffer, bp.host_miss_buffer, 1, &copy);
            }
        }
        if (!empty_blas_built_ && empty_blas_handle_ != VK_NULL_HANDLE) {
            TransientSlice empty_scratch{};
            if (!alloc_transient_locked(empty_blas_scratch_bytes_, scratch_align_, false, touched, empty_scratch,
                                        "RT empty BLAS scratch")) {
                return RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: empty BLAS scratch allocation failed");
            }
            VkAccelerationStructureBuildGeometryInfoKHR ebgi{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            ebgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            ebgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            ebgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            ebgi.dstAccelerationStructure = empty_blas_handle_;
            ebgi.geometryCount = 0;
            ebgi.pGeometries = nullptr;
            ebgi.scratchData.deviceAddress = empty_scratch.address;
            VkAccelerationStructureBuildRangeInfoKHR dummy_range{};
            const VkAccelerationStructureBuildRangeInfoKHR* p_dummy = &dummy_range;
            fn_cmd_build_as_(cmd, 1, &ebgi, &p_dummy);
            emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                             VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
            empty_blas_built_ = true;
        }

        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> bgis;
        std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> p_ranges;
        bgis.reserve(batch.size());
        p_ranges.reserve(batch.size());
        for (auto& e : batch) {
            e.bgi.pGeometries = &e.vg;
            bgis.push_back(e.bgi);
            p_ranges.push_back(&e.ri);
        }
        fn_cmd_build_as_(cmd, uint32_t(bgis.size()), bgis.data(), p_ranges.data());
        stat_add_locked(stats_.tlas_build_batches, 1);

        std::vector<std::shared_ptr<NativeAsObj>> pins;
        pins.reserve(batch.size() * 2);
        for (auto& e : batch) {
            if (e.miss_map) {
                // S04 + P1-03 off-lock BLAS pruning: inspect miss_buf and build the pruned `kept` vector OUTSIDE
                // mutex_, taking mutex_ only for the short critical section that swaps `obj->pinned_blases` and updates
                // `last_use_ticket` on the kept BLASes, then drop the snapshot and any unreferenced refs outside
                // mutex_.
                const uint64_t tlas_va = e.dest_va;
                const bool check_sampled = e.check_sampled;
                std::weak_ptr<NativeAsObj> weak_tlas = e.dst_obj;
                pre_fence.push_back([this, miss_map = e.miss_map, used_words = e.used_words, map_count = e.map_count,
                                     tlas_va, submit_ticket, check_sampled, weak_tlas,
                                     snap = std::move(e.pinned_snapshot), cb = on_async_error]() mutable {
                    PatchCheckMissLog cml{};
                    if (check_sampled)
                        std::memcpy(&cml, miss_map, sizeof(cml));
                    else
                        std::memcpy(&cml.base, miss_map, sizeof(cml.base));
                    const PatchMissLog& ml = cml.base;
                    const size_t miss_hdr_bytes = check_sampled ? sizeof(PatchCheckMissLog) : sizeof(PatchMissLog);
                    std::vector<std::shared_ptr<NativeAsObj>> kept;
                    if (used_words > 0 && snap && snap->objs.size() == map_count) {
                        std::vector<uint32_t> bits(used_words, 0u);
                        std::memcpy(bits.data(), miss_map + miss_hdr_bytes, used_words * sizeof(uint32_t));
                        for (size_t wi = 0; wi < used_words; ++wi) {
                            uint32_t word = bits[wi];
                            while (word) {
                                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(word));
                                word &= (word - 1u);
                                const size_t idx = (wi << 5u) + bit;
                                if (idx < map_count)
                                    kept.push_back(snap->objs[idx]);
                            }
                        }
                    }
                    std::shared_ptr<const BlasSnapshot> dropped_snap;
                    std::vector<std::shared_ptr<NativeAsObj>> old_pinned;
                    const char* dangling_state = "unknown";
                    uint64_t bad_pinned_blas_va = 0;
                    {
                        std::lock_guard lk(mutex_);
                        if (check_sampled) {
                            for (const auto& blas : kept) {
                                if (!blas || blas->handle == VK_NULL_HANDLE || blas->device_addr == 0) {
                                    bad_pinned_blas_va = blas ? blas->guest_va : 0ull;
                                    break;
                                }
                            }
                            if (cml.dangling_count > 0)
                                dangling_state = lookup_evicted_blas_reason_locked(cml.first_dangling_blas_va);
                        }
                        if (auto obj = weak_tlas.lock()) {
                            if (obj->pinned_snapshot == snap) {
                                for (const auto& blas : kept)
                                    blas->last_use_ticket = std::max(blas->last_use_ticket, submit_ticket);
                                const size_t old_n = obj->pinned_blases.size();
                                const size_t new_n = kept.size();
                                old_pinned = std::move(obj->pinned_blases);
                                obj->pinned_blases = std::move(kept);
                                dropped_snap = std::move(obj->pinned_snapshot);
                                if (obj->in_tlases_map) {
                                    if (new_n >= old_n)
                                        stat_add_locked(stats_.tlas_pinned_blases, new_n - old_n);
                                    else
                                        stat_sub_locked(stats_.tlas_pinned_blases, old_n - new_n);
                                }
                            }
                        }
                    }
                    kept.clear();
                    old_pinned.clear();
                    dropped_snap.reset();
                    snap.reset();
                    if (check_sampled) {
                        if (bad_pinned_blas_va != 0) {
                            char dbuf[160];
                            std::snprintf(dbuf, sizeof dbuf, "pinned_blas_destroyed blas_va=0x%llx",
                                          static_cast<unsigned long long>(bad_pinned_blas_va));
                            report_invariant_violation(InvKind::EvictedBlasInTlas, tlas_va, dbuf);
                        }
                        if (cml.dangling_count > 0) {
                            char dbuf[192];
                            std::snprintf(dbuf, sizeof dbuf, "count=%u inst=%u blas_va=0x%llx state=%s",
                                          cml.dangling_count, cml.first_dangling_inst_idx,
                                          static_cast<unsigned long long>(cml.first_dangling_blas_va), dangling_state);
                            report_invariant_violation(InvKind::DanglingBlasRef, tlas_va, dbuf);
                        }
                        if (cml.nonfinite_count > 0) {
                            char dbuf[192];
                            std::snprintf(dbuf, sizeof dbuf, "count=%u inst=%u blas_va=0x%llx elem=%u bits=0x%08x",
                                          cml.nonfinite_count, cml.first_nonfinite_inst_idx,
                                          static_cast<unsigned long long>(cml.first_nonfinite_blas_va),
                                          cml.first_nonfinite_elem, cml.first_nonfinite_word);
                            report_invariant_violation(InvKind::NonfiniteTransform, tlas_va, dbuf);
                        }
                    }
                    if (ml.miss_count > 0) {
                        RtOpResult err = RtOpResult::fail(
                            RtOpError::MissingBlas,
                            "RtManager: TLAS " + format_hex(tlas_va) + " had " + std::to_string(ml.miss_count) +
                                " active instance(s) referencing unresolved BLAS VA (first: instance " +
                                std::to_string(ml.first_inst_idx) + ", blas_va=" + format_hex(ml.first_blas_va) + ")");
                        {
                            std::lock_guard lk(mutex_);
                            stat_add_locked(stats_.missing_blas_instances, ml.miss_count);
                            if (last_async_error_.ok)
                                last_async_error_ = err;
                        }
                        if (cb)
                            cb(err);
                    }
                });
            }
            pins.push_back(std::move(e.dst_obj));
            for (auto& d : e.displaced)
                if (d)
                    pins.push_back(std::move(d));
        }

        std::vector<std::pair<uint32_t, uint64_t>> slot_writes;
        slot_writes.reserve(batch.size());
        for (const auto& e : batch) {
            if (e.slot_idx < kRtTlasMaxSlots)
                slot_writes.emplace_back(e.slot_idx, e.native_as_addr);
        }
        std::vector<uint32_t> cleared_slots = std::move(batch_cleared_slots);
        batch_cleared_slots.clear();
        std::vector<std::shared_ptr<NativeAsObj>> unmap_pins;
        if (cmd && !pending_tlas_slot_clears_.empty()) {
            for (uint32_t s : pending_tlas_slot_clears_)
                cleared_slots.push_back(s);
            pending_tlas_slot_clears_.clear();
            unmap_pins.swap(pending_unmap_tlas_pins_);
            pending_tlas_table_publish_ = false;
            pending_tlas_table_publish_atomic_.store(false, std::memory_order_release);
        } else if (cmd && !pending_unmap_tlas_pins_.empty()) {
            unmap_pins.swap(pending_unmap_tlas_pins_);
            pending_tlas_table_publish_ = false;
            pending_tlas_table_publish_atomic_.store(false, std::memory_order_release);
        }

        const uint64_t built_count = batch.size();
        batch.clear();
        batch_patches.clear();

        if (cmd && tlas_slot_buf_.buffer && (!slot_writes.empty() || !cleared_slots.empty())) {
            // Order any preceding TLAS build, prior transfer updates to tlas_slot_buf_ (WAW), and prior shader reads
            // of the native TLAS slots (WAR) before writing updated 8-byte native AS addresses.
            emit_mem_barrier(cmd,
                             tlas_publish_dst_stages_locked(compute_family) |
                                 VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                                 VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            // Deduplicate cleared_slots against slot_writes (a slot freshly published in this flush must not also be
            // zero-cleared without an intervening barrier) and against duplicate clear requests.
            std::vector<uint32_t> unique_clears;
            unique_clears.reserve(cleared_slots.size());
            for (uint32_t sidx : cleared_slots) {
                if (sidx >= kRtTlasMaxSlots)
                    continue;
                bool overwritten = false;
                for (const auto& [widx, _] : slot_writes) {
                    if (widx == sidx) {
                        overwritten = true;
                        break;
                    }
                }
                if (overwritten)
                    continue;
                if (std::find(unique_clears.begin(), unique_clears.end(), sidx) == unique_clears.end())
                    unique_clears.push_back(sidx);
            }
            for (const auto& [sidx, as_addr] : slot_writes) {
                vkCmdUpdateBuffer(cmd, tlas_slot_buf_.buffer, tlas_slot_offset(sidx), sizeof(as_addr), &as_addr);
            }
            const uint64_t zero = 0ull;
            for (uint32_t sidx : unique_clears) {
                vkCmdUpdateBuffer(cmd, tlas_slot_buf_.buffer, tlas_slot_offset(sidx), sizeof(zero), &zero);
            }
            published_any = true;
            stat_add_locked(stats_.tlas_publishes, 1);
        }

        on_complete.push_back([this, submit_ticket, pins = std::move(pins), upins = std::move(unmap_pins),
                               cleared = std::move(cleared_slots)]() mutable {
            pins.clear();
            upins.clear();
            if (cleared.empty())
                return;
            std::lock_guard lk(mutex_);
            if (!ready_)
                return;
            for (uint32_t sidx : cleared) {
                if (sidx < kRtTlasMaxSlots) {
                    auto& m = tlas_slots_[sidx];
                    m.pending_clear = false;
                    m.min_reuse_serial = std::max(m.min_reuse_serial, submit_ticket);
                }
            }
        });

        // Make built TLASes, GPU-ordered 8-byte native slot writes, and copied miss-log readbacks visible.
        const VkPipelineStageFlags2 as_dst =
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            (rt_maintenance1_ ? VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR : VkPipelineStageFlags2{0});
        const VkPipelineStageFlags2 host_dst_stage =
            had_patches ? VK_PIPELINE_STAGE_2_HOST_BIT : VkPipelineStageFlags2{0};
        const VkAccessFlags2 host_dst_access = had_patches ? VK_ACCESS_2_HOST_READ_BIT : VkAccessFlags2{0};
        emit_mem_barrier(
            cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            tlas_publish_dst_stages_locked(compute_family) | as_dst | host_dst_stage,
            VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT | host_dst_access);
        stat_add_locked(stats_.tlas_narrow_publish_barriers, 1);

        stat_add_locked(stats_.builds, built_count);
        return RtOpResult::success();
    };

    for (size_t oi = 0; oi < count; ++oi) {
        const RtBuildDesc& desc = ops[oi].build;
        if (!desc.dest_va) {
            RtOpResult fr = flush_batch();
            if (out_published_table)
                *out_published_table = published_any;
            if (!fr.ok)
                return fr;
            return RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: TLAS build with null dest_va");
        }

        auto fail_after_flush = [&](RtOpResult err) {
            RtOpResult fr = flush_batch();
            if (out_published_table)
                *out_published_table = published_any;
            return fr.ok ? err : fr;
        };

        if (!batch.empty()) {
            const bool want_upd = (desc.inputs_flags & 0x20u) != 0u;
            const uint64_t check_src_va = desc.source_va ? desc.source_va : desc.dest_va;
            bool conflict = false;
            for (const auto& p : batch) {
                if (va_ranges_overlap(p.dest_va, p.dest_size, desc.dest_va, desc.dest_size) ||
                    (want_upd && va_ranges_overlap(p.dest_va, p.dest_size, check_src_va, 1ull))) {
                    conflict = true;
                    break;
                }
            }
            if (conflict) {
                RtOpResult fr = flush_batch();
                if (!fr.ok) {
                    if (out_published_table)
                        *out_published_table = published_any;
                    return fr;
                }
            }
        }

        // Check native TLAS slot availability BEFORE mutating state or building if this adds a net-new TLAS slot.
        {
            const uint64_t done = completed_ ? completed_() : 0;
            if (!tlas_va_to_slot_.contains(desc.dest_va) && !has_free_tlas_slot_locked(done)) {
                return fail_after_flush(
                    RtOpResult::fail(RtOpError::TlasTableFull,
                                     "RtManager: live native TLAS slots (" + std::to_string(tlas_va_to_slot_.size()) +
                                         ") exhausted capacity (" + std::to_string(kRtTlasMaxSlots) + ") adding " +
                                         format_hex(desc.dest_va)));
            }
        }

        const uint32_t inst_count = desc.num_descs;
        uint64_t src_inst_dev = 0;
        VkDeviceAddress native_inst_addr = 0;
        VkDeviceAddress miss_addr = 0;
        std::shared_ptr<const BlasSnapshot> pinned_snapshot;
        uint8_t* miss_map = nullptr;
        size_t used_words = 0;
        size_t map_count = 0;
        bool check_sampled = false;
        std::optional<BatchPatch> op_patch;
        if (inst_count > 0) {
            if (!desc.instances_va || desc.descs_layout != 0u) {
                return fail_after_flush(RtOpResult::fail(
                    RtOpError::UnmappedInput,
                    "RtManager: TLAS build with invalid instances_va=" + format_hex(desc.instances_va) +
                        " layout=" + std::to_string(desc.descs_layout)));
            }
            const uint64_t inst_bytes = uint64_t(inst_count) * 64ull;
            src_inst_dev = resolve_or_stage_build_input_locked(gm, desc.instances_va, inst_bytes, 16, touched,
                                                               "RT TLAS instances staging");
            if (!src_inst_dev) {
                return fail_after_flush(
                    RtOpResult::fail(RtOpError::UnmappedInput, "RtManager: unmapped TLAS instance buffer at " +
                                                                   format_hex(desc.instances_va) +
                                                                   " (bytes=" + std::to_string(inst_bytes) + ")"));
            }

            // Invariant 3 (checking mode): verify any cached BlasSnapshot contains zero overlap-evicted/stale BLAS
            // entries before handing it to this TLAS build batch; rebuild cleanly on mismatch.
            if (__builtin_expect(check_invariants_ && blas_snapshot_ && !blas_snapshot_dirty_, 0)) {
                stats_.inv_checks_run.fetch_add(1, std::memory_order_relaxed);
                std::string snap_detail;
                if (!verify_blas_snapshot_locked(desc.dest_va, snap_detail)) {
                    report_invariant_violation(InvKind::EvictedBlasInTlas, desc.dest_va, snap_detail.c_str());
                    if (blas_snapshot_)
                        deferred_dropped_snaps_.push_back(std::move(blas_snapshot_));
                    blas_snapshot_dirty_ = false;
                }
            }

            // Build or in-place refresh the immutable, sorted address map from the contiguous `blas_flat_entries_`
            // mirror (single memcpy, zero std::map RB-tree pointer chasing). GPU patch bit i pins `objs[i]`.
            if (!blas_snapshot_ || blas_snapshot_dirty_) {
                if (blas_flat_dirty_)
                    rebuild_blas_flat_locked();
                const size_t flat_n = blas_flat_entries_.size();
                const VkDeviceSize need_bytes = std::max<VkDeviceSize>(flat_n * sizeof(BlasMapEntry), 64);
                if (blas_snapshot_ && blas_snapshot_.use_count() == 1 && blas_snapshot_->map_buf.map != nullptr &&
                    blas_snapshot_->map_buf.size >= need_bytes) {
                    // Unshared snapshot (no in-flight GPU TLAS patch reads `map_buf`): update in-place!
                    auto* snap = const_cast<BlasSnapshot*>(blas_snapshot_.get());
                    if (flat_n > 0)
                        std::memcpy(snap->map_buf.map, blas_flat_entries_.data(), flat_n * sizeof(BlasMapEntry));
                    if (snap->objs.size() == flat_n) {
                        for (size_t fi = 0; fi < flat_n; ++fi) {
                            const auto& want = *blas_flat_ptrs_[fi];
                            if (snap->objs[fi].get() != want.get()) {
                                if (snap->objs[fi])
                                    deferred_dropped_objs_.push_back(std::move(snap->objs[fi]));
                                snap->objs[fi] = want;
                            }
                        }
                    } else {
                        // Sorted two-pointer merge: move unchanged `shared_ptr`s (zero atomic refcount traffic) and
                        // only copy newly inserted BLASes. Any leftover old entries are deferred outside `mutex_`.
                        std::vector<std::shared_ptr<NativeAsObj>> merged;
                        merged.reserve(flat_n);
                        size_t si = 0;
                        const size_t sn = snap->objs.size();
                        for (size_t fi = 0; fi < flat_n; ++fi) {
                            const auto& want = *blas_flat_ptrs_[fi];
                            const uint64_t want_va = blas_flat_entries_[fi].guest_va;
                            while (si < sn && (!snap->objs[si] || snap->objs[si]->guest_va < want_va)) {
                                if (snap->objs[si])
                                    deferred_dropped_objs_.push_back(std::move(snap->objs[si]));
                                ++si;
                            }
                            if (si < sn && snap->objs[si].get() == want.get()) {
                                merged.push_back(std::move(snap->objs[si]));
                                ++si;
                            } else {
                                merged.push_back(want);
                            }
                        }
                        while (si < sn) {
                            if (snap->objs[si])
                                deferred_dropped_objs_.push_back(std::move(snap->objs[si]));
                            ++si;
                        }
                        snap->objs.swap(merged);
                    }
                    blas_snapshot_dirty_ = false;
                    stat_add_locked(stats_.blas_map_uploads, 1);
                } else {
                    auto built = std::make_shared<BlasSnapshot>();
                    if (!blas_map_pool_) {
                        blas_map_pool_ = std::make_shared<BlasMapPool>();
                        blas_map_pool_->card = card_;
                        blas_map_pool_->device = device_;
                    }
                    if (!blas_map_pool_->acquire(need_bytes, built->map_buf)) {
                        VkDeviceSize alloc_bytes = 4096;
                        while (alloc_bytes < need_bytes && alloc_bytes < (1ull << 30))
                            alloc_bytes <<= 1;
                        if (alloc_bytes < need_bytes)
                            alloc_bytes = need_bytes;
                        if (!alloc_buf(alloc_bytes,
                                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                       /*host_visible=*/true, /*prefer_device_local=*/true, built->map_buf,
                                       "RT immutable BLAS map"))
                            return fail_after_flush(
                                RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: BLAS map allocation failed"));
                    }
                    built->pool = blas_map_pool_;
                    if (flat_n > 0)
                        std::memcpy(built->map_buf.map, blas_flat_entries_.data(), flat_n * sizeof(BlasMapEntry));
                    built->objs.reserve(flat_n);
                    for (size_t fi = 0; fi < flat_n; ++fi)
                        built->objs.push_back(*blas_flat_ptrs_[fi]);
                    stat_add_locked(stats_.blas_map_uploads, 1);
                    if (blas_snapshot_)
                        deferred_dropped_snaps_.push_back(std::move(blas_snapshot_));
                    blas_snapshot_ = std::move(built);
                    blas_snapshot_dirty_ = false;
                }
            } else {
                stat_add_locked(stats_.blas_map_reuses, 1);
            }
            pinned_snapshot = blas_snapshot_;
            map_count = pinned_snapshot->objs.size();
            used_words = (map_count + 31u) / 32u;

            if (__builtin_expect(check_invariants_ && patch_check_pipe_ != VK_NULL_HANDLE, 0)) {
                const uint64_t seq = tlas_check_seq_++;
                if ((seq % tlas_check_interval_) == 0) {
                    check_sampled = true;
                    stats_.inv_checks_run.fetch_add(1, std::memory_order_relaxed);
                    stats_.inv_tlas_samples.fetch_add(1, std::memory_order_relaxed);
                }
            }

            // Run MissLog atomics in device-local VRAM (zero PCIe atomic RMW round-trips), then DMA-copy the small
            // log + used_bits bitmap to a host-visible staging slice for post-fence CPU readback & BLAS pruning.
            TransientSlice dev_miss_buf{};
            TransientSlice host_miss_buf{};
            const size_t miss_hdr_bytes = check_sampled ? sizeof(PatchCheckMissLog) : sizeof(PatchMissLog);
            const VkDeviceSize miss_bytes = miss_hdr_bytes + used_words * sizeof(uint32_t);
            if (!alloc_transient_locked(miss_bytes, 16, /*host_visible=*/false, touched, dev_miss_buf,
                                        "RT patch miss log (dev)") ||
                !alloc_transient_locked(miss_bytes, 16, /*host_visible=*/true, touched, host_miss_buf,
                                        "RT patch miss log (host)")) {
                return fail_after_flush(
                    RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: miss log allocation failed"));
            }
            miss_map = host_miss_buf.map;
            miss_addr = dev_miss_buf.address;

            TransientSlice dst_inst_buf{};
            if (!alloc_transient_locked(inst_bytes, 16, false, touched, dst_inst_buf, "RT native instances"))
                return fail_after_flush(RtOpResult::fail(RtOpError::AllocationFailed,
                                                         "RtManager: native instance buffer allocation failed"));
            native_inst_addr = dst_inst_buf.address;

            if (!ensure_empty_blas_handle_locked())
                return fail_after_flush(
                    RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: empty BLAS allocation failed"));
            op_patch = BatchPatch{
                PatchPush{src_inst_dev, native_inst_addr, pinned_snapshot->map_buf.address, miss_addr, empty_blas_addr_,
                          inst_count, uint32_t(map_count)},
                dev_miss_buf.buffer,
                dev_miss_buf.offset,
                host_miss_buf.buffer,
                host_miss_buf.offset,
                miss_bytes,
                check_sampled,
            };
        }

        VkAccelerationStructureGeometryKHR vg{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        vg.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        vg.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        vg.geometry.instances.arrayOfPointers = VK_FALSE;
        vg.geometry.instances.data.deviceAddress = native_inst_addr;

        VkAccelerationStructureBuildGeometryInfoKHR bgi{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        bgi.flags = tlas_vk_build_flags(desc.inputs_flags);
        const bool want_update = (desc.inputs_flags & 0x20u) != 0u;
        const uint64_t src_va = desc.source_va ? desc.source_va : desc.dest_va;
        std::shared_ptr<NativeAsObj> src_tlas_obj;
        if (want_update) {
            if (auto tit = tlases_.find(src_va); tit != tlases_.end())
                src_tlas_obj = tit->second;
        }
        const bool do_tlas_update = want_update && src_tlas_obj && src_tlas_obj->is_tlas &&
                                    src_tlas_obj->allow_update && src_tlas_obj->handle &&
                                    src_tlas_obj->tlas_inst_count == inst_count &&
                                    src_tlas_obj->tlas_build_flags == bgi.flags;
        if (!do_tlas_update)
            src_tlas_obj.reset();
        bgi.mode = do_tlas_update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                  : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        if (do_tlas_update)
            bgi.srcAccelerationStructure = src_tlas_obj->handle;
        bgi.geometryCount = 1;
        bgi.pGeometries = &vg;

        VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
        const uint64_t tlas_size_key = (uint64_t(bgi.flags) << 32) | uint64_t(inst_count);
        if (auto sit = tlas_build_size_cache_.find(tlas_size_key); sit != tlas_build_size_cache_.end()) {
            sizes = sit->second;
            stat_add_locked(stats_.tlas_build_size_cache_hits, 1);
        } else {
            fn_get_build_sizes_(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &inst_count, &sizes);
            if (tlas_build_size_cache_.size() >= 512)
                tlas_build_size_cache_.clear();
            tlas_build_size_cache_.emplace(tlas_size_key, sizes);
            stat_add_locked(stats_.tlas_build_size_cache_misses, 1);
        }

        const VkDeviceSize scratch_need = do_tlas_update ? sizes.updateScratchSize : sizes.buildScratchSize;
        TransientSlice scratch{};
        if (!alloc_transient_locked(scratch_need, scratch_align_, false, touched, scratch, "TLAS scratch"))
            return fail_after_flush(
                RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: TLAS scratch allocation failed"));

        auto dst_obj = make_as_obj_locked();
        dst_obj->guest_va = desc.dest_va;
        dst_obj->guest_size = desc.dest_size;
        dst_obj->gen = ++va_gen_[desc.dest_va];
        dst_obj->created_unmap_seq = batch_unmap_seq;
        dst_obj->last_use_ticket = submit_ticket;
        dst_obj->is_tlas = true;
        dst_obj->allow_update = (bgi.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0;
        dst_obj->tlas_inst_count = inst_count;
        dst_obj->tlas_build_flags = bgi.flags;
        dst_obj->pinned_snapshot = pinned_snapshot;

        // Reuse an already-retired TLAS handle+slice of identical size to eliminate per-frame
        // vkCreateAccelerationStructureKHR / vkDestroyAccelerationStructureKHR churn.
        bool tlas_pool_hit = false;
        if (completed_ && !reusable_tlas_pool_.empty()) {
            const uint64_t done = completed_();
            const VkDeviceSize want_size = sizes.accelerationStructureSize;
            for (size_t pi = reusable_tlas_pool_.size(); pi-- > 0;) {
                const auto& re = reusable_tlas_pool_[pi];
                if (re.as_size == want_size && re.storage.size >= want_size && done >= re.last_use_ticket) {
                    bool reuse_ok = true;
                    if (__builtin_expect(check_invariants_, 0)) {
                        stats_.inv_checks_run.fetch_add(1, std::memory_order_relaxed);
                        if (const char* conflict =
                                active_handle_conflict_locked(re.handle,
                                                              /*include_blases_and_snapshot=*/false)) {
                            const std::string detail = std::string("tlas_pool_reuse conflict=") + conflict;
                            report_invariant_violation(InvKind::EvictedBlasInTlas, desc.dest_va, detail.c_str());
                            reuse_ok = false;
                        }
                    }
                    if (!reuse_ok)
                        continue;
                    dst_obj->handle = re.handle;
                    dst_obj->storage = re.storage;
                    dst_obj->as_create_size = re.as_size;
                    dst_obj->device_addr = re.device_addr;
                    reusable_tlas_pool_bytes_ -= re.storage.size;
                    reusable_tlas_pool_.erase(reusable_tlas_pool_.begin() + ptrdiff_t(pi));
                    tlas_pool_hit = true;
                    break;
                }
            }
        }
        if (!tlas_pool_hit) {
            if (!alloc_as_slice_locked(sizes.accelerationStructureSize, dst_obj->storage))
                return fail_after_flush(
                    RtOpResult::fail(RtOpError::AllocationFailed, "RtManager: TLAS storage allocation failed"));
            VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            asci.buffer = dst_obj->storage.buffer;
            asci.offset = dst_obj->storage.offset;
            asci.size = sizes.accelerationStructureSize;
            asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            if (fn_create_as_(device_, &asci, nullptr, &dst_obj->handle) != VK_SUCCESS) {
                free_as_slice_locked(dst_obj->storage);
                return fail_after_flush(RtOpResult::fail(RtOpError::AllocationFailed,
                                                         "RtManager: vkCreateAccelerationStructureKHR(TLAS) failed"));
            }
            dst_obj->as_create_size = asci.size;
            VkAccelerationStructureDeviceAddressInfoKHR dai{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            dai.accelerationStructure = dst_obj->handle;
            dst_obj->device_addr = fn_get_as_addr_(device_, &dai);
        }

        bgi.dstAccelerationStructure = dst_obj->handle;
        bgi.scratchData.deviceAddress = scratch.address;

        std::vector<std::shared_ptr<NativeAsObj>> displaced;
        if (src_tlas_obj)
            displaced.push_back(std::move(src_tlas_obj));
        evict_overlapping_tlases_locked(desc.dest_va, desc.dest_size, displaced);
        evict_overlapping_tlas_slots_locked(desc.dest_va, desc.dest_size, batch_cleared_slots);
        uint32_t slot_idx = UINT32_MAX;
        if (!alloc_or_get_tlas_slot_locked(desc.dest_va, desc.dest_size, batch_unmap_seq, slot_idx,
                                           /*replace_size=*/true)) {
            return fail_after_flush(
                RtOpResult::fail(RtOpError::TlasTableFull,
                                 "RtManager: native TLAS slot allocation failed for " + format_hex(desc.dest_va)));
        }
        dst_obj->tlas_slot = slot_idx;
        tlas_slots_[slot_idx].native_as_addr = dst_obj->device_addr;
        dst_obj->in_tlases_map = true;
        tlases_[desc.dest_va] = dst_obj;
        stat_set_locked(stats_.live_tlases, tlases_.size());
        va_bounds_scope.expand(desc.dest_va, dst_obj->guest_size);

        if (op_patch.has_value())
            batch_patches.push_back(*op_patch);

        PreparedTlas pt{};
        pt.dest_va = desc.dest_va;
        pt.dest_size = desc.dest_size;
        pt.slot_idx = slot_idx;
        pt.native_as_addr = dst_obj->device_addr;
        pt.vg = vg;
        pt.ri.primitiveCount = inst_count;
        pt.bgi = bgi;
        pt.dst_obj = std::move(dst_obj);
        pt.displaced = std::move(displaced);
        pt.pinned_snapshot = std::move(pinned_snapshot);
        pt.miss_map = miss_map;
        pt.used_words = used_words;
        pt.map_count = map_count;
        pt.check_sampled = check_sampled;
        batch.push_back(std::move(pt));
    }

    RtOpResult fr = flush_batch();
    if (out_published_table)
        *out_published_table = published_any;
    return fr;
}

VkPipelineStageFlags2 RtManager::tlas_publish_dst_stages_locked(bool compute_family) const noexcept {
    if (compute_family)
        return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | graphics_shader_stages_;
}

bool RtManager::has_free_tlas_slot_locked(uint64_t completed_serial) const noexcept {
    for (uint32_t i = 0; i < kRtTlasMaxSlots; ++i) {
        const auto& s = tlas_slots_[i];
        if (!s.allocated && !s.pending_clear && s.min_reuse_serial <= completed_serial)
            return true;
    }
    return false;
}

bool RtManager::alloc_or_get_tlas_slot_locked(uint64_t guest_va, uint64_t guest_size, uint64_t unmap_seq,
                                              uint32_t& out_slot, bool replace_size) {
    if (auto it = tlas_va_to_slot_.find(guest_va); it != tlas_va_to_slot_.end()) {
        out_slot = it->second;
        if (out_slot < kRtTlasMaxSlots) {
            auto& meta = tlas_slots_[out_slot];
            if (replace_size && guest_size > 0)
                meta.guest_size = guest_size;
            else if (guest_size > meta.guest_size)
                meta.guest_size = guest_size;
            if (unmap_seq > meta.created_unmap_seq)
                meta.created_unmap_seq = unmap_seq;
        }
        return true;
    }
    const uint64_t done = completed_ ? completed_() : 0;
    uint32_t chosen = UINT32_MAX;
    for (uint32_t i = 0; i < kRtTlasMaxSlots; ++i) {
        const uint32_t idx = (tlas_slot_scan_cursor_ + i) % kRtTlasMaxSlots;
        const auto& s = tlas_slots_[idx];
        if (!s.allocated && !s.pending_clear && s.min_reuse_serial <= done) {
            chosen = idx;
            break;
        }
    }
    if (chosen == UINT32_MAX)
        return false;
    tlas_slot_scan_cursor_ = (chosen + 1u) % kRtTlasMaxSlots;
    auto& meta = tlas_slots_[chosen];
    meta = {};
    meta.guest_va = guest_va;
    meta.guest_size = guest_size ? guest_size : 256ull;
    meta.created_unmap_seq = unmap_seq;
    meta.allocated = true;
    tlas_va_to_slot_.emplace(guest_va, chosen);
    stat_set_locked(stats_.tlas_slots_live, tlas_va_to_slot_.size());
    expand_va_bounds_locked(guest_va, meta.guest_size);
    out_slot = chosen;
    return true;
}

void RtManager::evict_overlapping_tlas_slots_locked(uint64_t dest_va, uint64_t dest_size,
                                                    std::vector<uint32_t>& cleared_slots) {
    if (tlas_va_to_slot_.empty())
        return;
    auto span_of = [&](const auto& it) noexcept -> uint64_t {
        const uint32_t s = it->second;
        return (s < kRtTlasMaxSlots && tlas_slots_[s].guest_size) ? tlas_slots_[s].guest_size : 1ull;
    };
    auto first = tlas_va_to_slot_.lower_bound(dest_va);
    if (first != tlas_va_to_slot_.begin()) {
        auto prev = std::prev(first);
        if (va_ranges_overlap(prev->first, span_of(prev), dest_va, dest_size))
            first = prev;
    }
    auto it = first;
    while (it != tlas_va_to_slot_.end() && va_ranges_overlap(it->first, span_of(it), dest_va, dest_size)) {
        if (it->first == dest_va) {
            ++it; // Same-VA rebuild reuses the persistent native slot in place.
            continue;
        }
        const uint32_t sidx = it->second;
        if (sidx < kRtTlasMaxSlots) {
            auto& meta = tlas_slots_[sidx];
            meta.allocated = false;
            meta.pending_clear = true;
            meta.native_as_addr = 0;
            meta.guest_va = 0;
            meta.guest_size = 0;
            cleared_slots.push_back(sidx);
        }
        it = tlas_va_to_slot_.erase(it);
    }
    stat_set_locked(stats_.tlas_slots_live, tlas_va_to_slot_.size());
}

RtOpResult RtManager::flush_pending_slot_clears_locked(VkCommandBuffer cmd, uint64_t submit_ticket,
                                                       std::vector<std::function<void()>>& on_complete,
                                                       bool* out_gpu_recorded, bool compute_family) {
    if (out_gpu_recorded)
        *out_gpu_recorded = false;
    if (!pending_tlas_table_publish_)
        return RtOpResult::success();
    if (!cmd || !tlas_slot_buf_.buffer)
        return RtOpResult::success();

    std::vector<uint32_t> clears;
    clears.swap(pending_tlas_slot_clears_);
    std::vector<std::shared_ptr<NativeAsObj>> unmap_pins;
    unmap_pins.swap(pending_unmap_tlas_pins_);
    pending_tlas_table_publish_ = false;
    pending_tlas_table_publish_atomic_.store(false, std::memory_order_release);

    if (!clears.empty()) {
        emit_mem_barrier(cmd,
                         tlas_publish_dst_stages_locked(compute_family) |
                             VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const uint64_t zero = 0ull;
        for (uint32_t sidx : clears) {
            if (sidx < kRtTlasMaxSlots)
                vkCmdUpdateBuffer(cmd, tlas_slot_buf_.buffer, tlas_slot_offset(sidx), sizeof(zero), &zero);
        }
        emit_mem_barrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         tlas_publish_dst_stages_locked(compute_family),
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT);
        stat_add_locked(stats_.tlas_narrow_publish_barriers, 1);
        stat_add_locked(stats_.tlas_publishes, 1);
        if (out_gpu_recorded)
            *out_gpu_recorded = true;
    }

    if (!unmap_pins.empty() || !clears.empty()) {
        on_complete.push_back(
            [this, submit_ticket, pins = std::move(unmap_pins), cleared = std::move(clears)]() mutable {
                pins.clear();
                if (cleared.empty())
                    return;
                std::lock_guard lk(mutex_);
                if (!ready_)
                    return;
                for (uint32_t sidx : cleared) {
                    if (sidx < kRtTlasMaxSlots) {
                        auto& m = tlas_slots_[sidx];
                        m.pending_clear = false;
                        m.min_reuse_serial = std::max(m.min_reuse_serial, submit_ticket);
                    }
                }
            });
    }
    return RtOpResult::success();
}

RtOpResult RtManager::flush_pending_tlas_publish(VkCommandBuffer cmd, uint64_t submit_ticket,
                                                 std::vector<std::function<void()>>& on_complete,
                                                 bool* out_published_table, bool compute_family) {
    if (out_published_table)
        *out_published_table = false;
    std::lock_guard lk(mutex_);
    if (!ready_ || !pending_tlas_table_publish_)
        return RtOpResult::success();
    return flush_pending_slot_clears_locked(cmd, submit_ticket, on_complete, out_published_table, compute_family);
}

} // namespace host::gfx
