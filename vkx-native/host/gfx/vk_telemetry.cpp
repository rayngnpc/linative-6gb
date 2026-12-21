#include "gfx/vk_backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace host::gfx {

void VkDeviceContext::cmd_copy_memory_indirect(VkCommandBuffer cmd, VkDeviceAddress copy_buffer_addr,
                                               uint32_t copy_count, uint32_t stride, VkAddressCopyFlagsKHR src_flags,
                                               VkAddressCopyFlagsKHR dst_flags) const noexcept {
    if (!copy_count)
        return;
    if (procs_.cmd_copy_memory_indirect_khr) {
        VkCopyMemoryIndirectInfoKHR info{VK_STRUCTURE_TYPE_COPY_MEMORY_INDIRECT_INFO_KHR};
        info.srcCopyFlags = src_flags;
        info.dstCopyFlags = dst_flags;
        info.copyCount = copy_count;
        info.copyAddressRange.address = copy_buffer_addr;
        info.copyAddressRange.size = uint64_t(copy_count) * uint64_t(stride);
        info.copyAddressRange.stride = stride;
        procs_.cmd_copy_memory_indirect_khr(cmd, &info);
    } else if (procs_.cmd_copy_memory_indirect_nv) {
        procs_.cmd_copy_memory_indirect_nv(cmd, copy_buffer_addr, copy_count, stride);
    }
}

VkDeviceContext::BarrierTelemetry VkDeviceContext::barrier_telemetry() const noexcept {
    return {close_stats_.barriers_narrow.load(std::memory_order_relaxed),
            close_stats_.barriers_full.load(std::memory_order_relaxed),
            close_stats_.barriers_coalesced.load(std::memory_order_relaxed),
            close_stats_.barriers_uav_narrow.load(std::memory_order_relaxed),
            close_stats_.barriers_state_narrow.load(std::memory_order_relaxed),
            close_stats_.barriers_prod_narrow.load(std::memory_order_relaxed),
            close_stats_.barriers_seg_entry_narrow.load(std::memory_order_relaxed),
            close_stats_.barriers_seg_entry_skipped.load(std::memory_order_relaxed),
            close_stats_.clears_fused.load(std::memory_order_relaxed),
            close_stats_.barriers_indirect_narrow.load(std::memory_order_relaxed),
            close_stats_.alias_handoff_undef.load(std::memory_order_relaxed),
            close_stats_.dont_care_loads.load(std::memory_order_relaxed)};
}

void VkDeviceContext::record_barrier_telemetry(uint64_t narrow, uint64_t full, uint64_t coalesced, uint64_t uav_narrow,
                                               uint64_t state_narrow, uint64_t prod_narrow, uint64_t seg_entry_narrow,
                                               uint64_t seg_entry_skipped, uint64_t clears_fused,
                                               uint64_t indirect_narrow, uint64_t alias_handoff_undef,
                                               uint64_t dont_care_loads) noexcept {
    if (narrow)
        close_stats_.barriers_narrow.fetch_add(narrow, std::memory_order_relaxed);
    if (full)
        close_stats_.barriers_full.fetch_add(full, std::memory_order_relaxed);
    if (coalesced)
        close_stats_.barriers_coalesced.fetch_add(coalesced, std::memory_order_relaxed);
    if (uav_narrow)
        close_stats_.barriers_uav_narrow.fetch_add(uav_narrow, std::memory_order_relaxed);
    if (state_narrow)
        close_stats_.barriers_state_narrow.fetch_add(state_narrow, std::memory_order_relaxed);
    if (prod_narrow)
        close_stats_.barriers_prod_narrow.fetch_add(prod_narrow, std::memory_order_relaxed);
    if (seg_entry_narrow)
        close_stats_.barriers_seg_entry_narrow.fetch_add(seg_entry_narrow, std::memory_order_relaxed);
    if (seg_entry_skipped)
        close_stats_.barriers_seg_entry_skipped.fetch_add(seg_entry_skipped, std::memory_order_relaxed);
    if (clears_fused)
        close_stats_.clears_fused.fetch_add(clears_fused, std::memory_order_relaxed);
    if (indirect_narrow)
        close_stats_.barriers_indirect_narrow.fetch_add(indirect_narrow, std::memory_order_relaxed);
    if (alias_handoff_undef)
        close_stats_.alias_handoff_undef.fetch_add(alias_handoff_undef, std::memory_order_relaxed);
    if (dont_care_loads)
        close_stats_.dont_care_loads.fetch_add(dont_care_loads, std::memory_order_relaxed);
    finish_translate_use_tracking();
}

VkDeviceContext::ComputeInstancingStats VkDeviceContext::compute_instancing_stats() const noexcept {
    auto load_r = [&](ComputeInstancingReject r) noexcept {
        return cs_inst_.reject[static_cast<size_t>(r)].load(std::memory_order_relaxed);
    };
    const auto program = load_r(ComputeInstancingReject::Program);
    const auto singleton = load_r(ComputeInstancingReject::Singleton);
    return {cs_inst_.runs.load(std::memory_order_relaxed),
            cs_inst_.folded.load(std::memory_order_relaxed),
            cs_inst_.variants.load(std::memory_order_relaxed),
            load_r(ComputeInstancingReject::Env),
            load_r(ComputeInstancingReject::Twin),
            load_r(ComputeInstancingReject::Shape) + program,
            load_r(ComputeInstancingReject::Short) + singleton,
            load_r(ComputeInstancingReject::Pipe),
            load_r(ComputeInstancingReject::Arena),
            program,
            singleton};
}

void VkDeviceContext::reset_compute_instancing_stats_for_test() noexcept {
    cs_inst_.runs.store(0, std::memory_order_relaxed);
    cs_inst_.folded.store(0, std::memory_order_relaxed);
    cs_inst_.variants.store(0, std::memory_order_relaxed);
    for (auto& a : cs_inst_.reject)
        a.store(0, std::memory_order_relaxed);
    cs_inst_.stats_logged.store(false, std::memory_order_relaxed);
}

VkDeviceContext::MultiDrawMeshStats VkDeviceContext::multi_draw_mesh_stats() const noexcept {
    return {ms_multidraw_.runs_folded.load(std::memory_order_relaxed),
            ms_multidraw_.draws_folded.load(std::memory_order_relaxed),
            ms_multidraw_.singletons.load(std::memory_order_relaxed),
            ms_multidraw_.indirect_noncontig.load(std::memory_order_relaxed),
            ms_multidraw_.variants_built.load(std::memory_order_relaxed)};
}

void VkDeviceContext::reset_multi_draw_mesh_stats_for_test() noexcept {
    ms_multidraw_.runs_folded.store(0, std::memory_order_relaxed);
    ms_multidraw_.draws_folded.store(0, std::memory_order_relaxed);
    ms_multidraw_.singletons.store(0, std::memory_order_relaxed);
    ms_multidraw_.indirect_noncontig.store(0, std::memory_order_relaxed);
    ms_multidraw_.variants_built.store(0, std::memory_order_relaxed);
    ms_multidraw_.stats_logged.store(false, std::memory_order_relaxed);
}

BarrierCensus VkDeviceContext::barrier_census() const noexcept {
    return {barrier_census_.legacy_uav_null.load(std::memory_order_relaxed),
            barrier_census_.legacy_uav_buffer.load(std::memory_order_relaxed),
            barrier_census_.legacy_uav_image.load(std::memory_order_relaxed),
            barrier_census_.legacy_uav_other.load(std::memory_order_relaxed),
            barrier_census_.legacy_trans_buffer.load(std::memory_order_relaxed),
            barrier_census_.legacy_trans_image.load(std::memory_order_relaxed),
            barrier_census_.legacy_aliasing.load(std::memory_order_relaxed),
            barrier_census_.enhanced_global.load(std::memory_order_relaxed),
            barrier_census_.enhanced_buffer.load(std::memory_order_relaxed),
            barrier_census_.enhanced_texture.load(std::memory_order_relaxed),
            barrier_census_.buf_span_resolved.load(std::memory_order_relaxed),
            barrier_census_.buf_span_unresolved.load(std::memory_order_relaxed),
            barrier_census_.enh_buf_span_resolved.load(std::memory_order_relaxed),
            barrier_census_.enh_ind_elided.load(std::memory_order_relaxed),
            barrier_census_.enh_ind_fb_global.load(std::memory_order_relaxed),
            barrier_census_.enh_ind_fb_unknown.load(std::memory_order_relaxed),
            barrier_census_.enh_ind_fb_overlap.load(std::memory_order_relaxed),
            barrier_census_.enh_ind_fb_access.load(std::memory_order_relaxed),
            barrier_census_.full_alias_discard.load(std::memory_order_relaxed),
            barrier_census_.full_unclass.load(std::memory_order_relaxed),
            barrier_census_.full_global.load(std::memory_order_relaxed),
            barrier_census_.full_close.load(std::memory_order_relaxed),
            barrier_census_.alias_handoff_narrow.load(std::memory_order_relaxed),
            barrier_census_.uav_barriers_total.load(std::memory_order_relaxed),
            barrier_census_.uav_barriers_elided.load(std::memory_order_relaxed),
            barrier_census_.uav_barriers_deferred.load(std::memory_order_relaxed),
            barrier_census_.uav_barriers_close_elided.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_state.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_unk.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_ovf.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_unb.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_dir.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_gs.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_nonrc.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_buf.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_img.load(std::memory_order_relaxed),
            barrier_census_.uav_rej_conflict.load(std::memory_order_relaxed)};
}

std::string VkDeviceContext::format_enhanced_barrier_summary_lockfree() const {
    const BarrierCensus bc = barrier_census();
    if (!bc.enhanced_buffer && !bc.enh_ind_elided && !bc.enh_ind_fb_global && !bc.enh_ind_fb_unknown &&
        !bc.enh_ind_fb_overlap && !bc.enh_ind_fb_access && !bc.full_alias_discard && !bc.full_unclass &&
        !bc.full_global && !bc.full_close && !bc.alias_handoff_narrow && !bc.uav_barriers_total &&
        !bc.uav_barriers_elided && !bc.uav_barriers_deferred && !bc.uav_barriers_close_elided)
        return {};
    char buf[768];
    std::snprintf(
        buf, sizeof buf,
        "barrier_enh_indirect: enh_buf=%llu span_res=%llu ind_elided=%llu "
        "fb(global=%llu unknown=%llu overlap=%llu access=%llu) "
        "full(alias_discard=%llu unclass=%llu global=%llu close=%llu) alias_narrow=%llu "
        "uav_barriers: total=%llu elided=%llu deferred=%llu close_elided=%llu "
        "rej(state=%llu unk=%llu ovf=%llu unb=%llu dir=%llu gs=%llu nonrc=%llu buf=%llu img=%llu conflict=%llu)",
        static_cast<unsigned long long>(bc.enhanced_buffer), static_cast<unsigned long long>(bc.enh_buf_span_resolved),
        static_cast<unsigned long long>(bc.enh_ind_elided), static_cast<unsigned long long>(bc.enh_ind_fb_global),
        static_cast<unsigned long long>(bc.enh_ind_fb_unknown), static_cast<unsigned long long>(bc.enh_ind_fb_overlap),
        static_cast<unsigned long long>(bc.enh_ind_fb_access), static_cast<unsigned long long>(bc.full_alias_discard),
        static_cast<unsigned long long>(bc.full_unclass), static_cast<unsigned long long>(bc.full_global),
        static_cast<unsigned long long>(bc.full_close), static_cast<unsigned long long>(bc.alias_handoff_narrow),
        static_cast<unsigned long long>(bc.uav_barriers_total), static_cast<unsigned long long>(bc.uav_barriers_elided),
        static_cast<unsigned long long>(bc.uav_barriers_deferred),
        static_cast<unsigned long long>(bc.uav_barriers_close_elided),
        static_cast<unsigned long long>(bc.uav_rej_state), static_cast<unsigned long long>(bc.uav_rej_unk),
        static_cast<unsigned long long>(bc.uav_rej_ovf), static_cast<unsigned long long>(bc.uav_rej_unb),
        static_cast<unsigned long long>(bc.uav_rej_dir), static_cast<unsigned long long>(bc.uav_rej_gs),
        static_cast<unsigned long long>(bc.uav_rej_nonrc), static_cast<unsigned long long>(bc.uav_rej_buf),
        static_cast<unsigned long long>(bc.uav_rej_img), static_cast<unsigned long long>(bc.uav_rej_conflict));
    return buf;
}

void VkDeviceContext::record_barrier_census(const BarrierCensus& c) noexcept {
    bool any = false;
    if (c.legacy_uav_null) {
        barrier_census_.legacy_uav_null.fetch_add(c.legacy_uav_null, std::memory_order_relaxed);
        any = true;
    }
    if (c.legacy_uav_buffer) {
        barrier_census_.legacy_uav_buffer.fetch_add(c.legacy_uav_buffer, std::memory_order_relaxed);
        any = true;
    }
    if (c.legacy_uav_image) {
        barrier_census_.legacy_uav_image.fetch_add(c.legacy_uav_image, std::memory_order_relaxed);
        any = true;
    }
    if (c.legacy_uav_other) {
        barrier_census_.legacy_uav_other.fetch_add(c.legacy_uav_other, std::memory_order_relaxed);
        any = true;
    }
    if (c.legacy_transition_buffer) {
        barrier_census_.legacy_trans_buffer.fetch_add(c.legacy_transition_buffer, std::memory_order_relaxed);
        any = true;
    }
    if (c.legacy_transition_image) {
        barrier_census_.legacy_trans_image.fetch_add(c.legacy_transition_image, std::memory_order_relaxed);
        any = true;
    }
    if (c.legacy_aliasing) {
        barrier_census_.legacy_aliasing.fetch_add(c.legacy_aliasing, std::memory_order_relaxed);
        any = true;
    }
    if (c.enhanced_global) {
        barrier_census_.enhanced_global.fetch_add(c.enhanced_global, std::memory_order_relaxed);
        any = true;
    }
    if (c.enhanced_buffer) {
        barrier_census_.enhanced_buffer.fetch_add(c.enhanced_buffer, std::memory_order_relaxed);
        any = true;
    }
    if (c.enhanced_texture) {
        barrier_census_.enhanced_texture.fetch_add(c.enhanced_texture, std::memory_order_relaxed);
        any = true;
    }
    if (c.buffer_span_resolved) {
        barrier_census_.buf_span_resolved.fetch_add(c.buffer_span_resolved, std::memory_order_relaxed);
        any = true;
    }
    if (c.buffer_span_unresolved) {
        barrier_census_.buf_span_unresolved.fetch_add(c.buffer_span_unresolved, std::memory_order_relaxed);
        any = true;
    }
    if (c.enh_buf_span_resolved) {
        barrier_census_.enh_buf_span_resolved.fetch_add(c.enh_buf_span_resolved, std::memory_order_relaxed);
        any = true;
    }
    if (c.enh_ind_elided) {
        barrier_census_.enh_ind_elided.fetch_add(c.enh_ind_elided, std::memory_order_relaxed);
        any = true;
    }
    if (c.enh_ind_fb_global) {
        barrier_census_.enh_ind_fb_global.fetch_add(c.enh_ind_fb_global, std::memory_order_relaxed);
        any = true;
    }
    if (c.enh_ind_fb_unknown) {
        barrier_census_.enh_ind_fb_unknown.fetch_add(c.enh_ind_fb_unknown, std::memory_order_relaxed);
        any = true;
    }
    if (c.enh_ind_fb_overlap) {
        barrier_census_.enh_ind_fb_overlap.fetch_add(c.enh_ind_fb_overlap, std::memory_order_relaxed);
        any = true;
    }
    if (c.enh_ind_fb_access) {
        barrier_census_.enh_ind_fb_access.fetch_add(c.enh_ind_fb_access, std::memory_order_relaxed);
        any = true;
    }
    if (c.full_alias_discard) {
        barrier_census_.full_alias_discard.fetch_add(c.full_alias_discard, std::memory_order_relaxed);
        any = true;
    }
    if (c.full_unclass) {
        barrier_census_.full_unclass.fetch_add(c.full_unclass, std::memory_order_relaxed);
        any = true;
    }
    if (c.full_global) {
        barrier_census_.full_global.fetch_add(c.full_global, std::memory_order_relaxed);
        any = true;
    }
    if (c.full_close) {
        barrier_census_.full_close.fetch_add(c.full_close, std::memory_order_relaxed);
        any = true;
    }
    if (c.alias_handoff_narrow) {
        barrier_census_.alias_handoff_narrow.fetch_add(c.alias_handoff_narrow, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_barriers_total) {
        barrier_census_.uav_barriers_total.fetch_add(c.uav_barriers_total, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_barriers_elided) {
        barrier_census_.uav_barriers_elided.fetch_add(c.uav_barriers_elided, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_barriers_deferred) {
        barrier_census_.uav_barriers_deferred.fetch_add(c.uav_barriers_deferred, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_barriers_close_elided) {
        barrier_census_.uav_barriers_close_elided.fetch_add(c.uav_barriers_close_elided, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_state) {
        barrier_census_.uav_rej_state.fetch_add(c.uav_rej_state, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_unk) {
        barrier_census_.uav_rej_unk.fetch_add(c.uav_rej_unk, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_ovf) {
        barrier_census_.uav_rej_ovf.fetch_add(c.uav_rej_ovf, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_unb) {
        barrier_census_.uav_rej_unb.fetch_add(c.uav_rej_unb, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_dir) {
        barrier_census_.uav_rej_dir.fetch_add(c.uav_rej_dir, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_gs) {
        barrier_census_.uav_rej_gs.fetch_add(c.uav_rej_gs, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_nonrc) {
        barrier_census_.uav_rej_nonrc.fetch_add(c.uav_rej_nonrc, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_buf) {
        barrier_census_.uav_rej_buf.fetch_add(c.uav_rej_buf, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_img) {
        barrier_census_.uav_rej_img.fetch_add(c.uav_rej_img, std::memory_order_relaxed);
        any = true;
    }
    if (c.uav_rej_conflict) {
        barrier_census_.uav_rej_conflict.fetch_add(c.uav_rej_conflict, std::memory_order_relaxed);
        any = true;
    }
    if (any)
        barrier_census_.dirty.store(true, std::memory_order_release);
}

void VkDeviceContext::sync_barrier_census_into_submit_stats() noexcept {
    if (!barrier_census_.dirty.exchange(false, std::memory_order_acq_rel))
        return;
    std::lock_guard<std::mutex> lock(stats_mutex_);
    stats_.barrier_census = barrier_census();
}

} // namespace host::gfx
