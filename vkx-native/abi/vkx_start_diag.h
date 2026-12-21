#pragma once

#include "app/host_config.h"
#include "gfx/vk_pipeline_types.h"
#include "vkx.h"

#include <algorithm>
#include <cstdio>

namespace vkx {
inline bool apply_start_diagnostics(const VkxStartConfig& start, host::gfx::VkBackendConfig& vk,
                                    host::app::TranslatorConfig& translator) {
    if (start.struct_size >= offsetof(VkxStartConfig, checking) + sizeof(start.checking) && start.checking) {
        // vkx_start uses the convenience memory options, not an explicit memory::Options.
        vk.memory_write_guard = true;
        vk.fault.compact = true;
        translator.sampler_faults = true;
    }
    if (start.struct_size >= offsetof(VkxStartConfig, breadcrumbs) + sizeof(start.breadcrumbs)) {
        using host::gfx::BreadcrumbMode;
        vk.diag.breadcrumb_mode = start.breadcrumbs == VKX_BREADCRUMBS_FULL ? BreadcrumbMode::Full
                                : start.breadcrumbs == VKX_BREADCRUMBS_OFF  ? BreadcrumbMode::Off
                                                                            : BreadcrumbMode::List;
    }
    if (start.struct_size >= offsetof(VkxStartConfig, capture_watch) + sizeof(start.capture_watch) &&
        start.capture_dir && start.capture_dir[0]) {
        host::gfx::FrameCaptureConfig& fc = vk.capture;
        fc.dir = start.capture_dir;
        fc.frame_spec.clear(); // F7 unless a range is requested
        fc.raw_mode = 2;       // stats and previews, no raw dumps
        if (start.capture_watch && start.capture_watch[0] && fc.parse_watch(start.capture_watch))
            fc.watch_draws = true;
        vk.capture_hotkey = true;
    }
    if (start.struct_size < offsetof(VkxStartConfig, diagnostics) + sizeof(start.diagnostics))
        return true;
    if (start.struct_size >= offsetof(VkxStartConfig, profile_lazy) + sizeof(start.profile_lazy)) {
        if (start.reflex > 2 || start.fg_pacing > 1 || start.custom_compute_only > 1 ||
            start.rt_pool_lookback > 8 || start.profile_lazy > 1)
            return false;
        using host::gfx::LowLatencyMode;
        vk.display.low_latency = start.reflex == 1 ? LowLatencyMode::Off
                                 : start.reflex == 2 ? LowLatencyMode::Boost : LowLatencyMode::On;
        vk.display.fg_pacing = start.fg_pacing != 0;
        translator.custom_compute_only = start.custom_compute_only != 0;
        vk.perf.rt_pool_lookback = start.rt_pool_lookback;
        vk.perf.profile_lazy = start.profile_lazy != 0;
    }
    const auto& d = start.diagnostics;
    vk.fault.history = d.fault_history != 0;
    vk.fault.checkpoints = d.fault_checkpoints != 0;
    vk.enable_sync_validation = d.sync_validation != 0;
    vk.log_probes = d.log_probes != 0;
    vk.performance_history = (d.recording_flags & 0x100000u) != 0;
    if (d.recording_flags & ~0xfffffffu)
        return false;
    vk.continue_past_alias = (d.recording_flags & 0x8000000u) != 0;
    vk.diag.rt_pool_no_alias = (d.recording_flags & 0x4000000u) != 0;
    if (start.struct_size >= offsetof(VkxStartConfig, rt_pool_isolate) + sizeof(start.rt_pool_isolate))
        vk.diag.rt_pool_isolate = start.rt_pool_isolate;
    vk.diag.draw_reemit = d.recording_flags & 0x7ffu;
    vk.diag.late_draw_reset = (d.recording_flags & 0x800u) != 0;
    if (vk.diag.late_draw_reset && vk.diag.draw_reemit != 0x7ffu)
        return false;
    vk.diag.proven_paths = (d.recording_flags & 0x2000000u) != 0;
    vk.diag.compute_reemit = (d.recording_flags & 0x200000u) != 0 || vk.diag.proven_paths;
    vk.diag.no_compute_batch = (d.recording_flags & 0x1000u) != 0; // independent: the re-emit covers batched runs
    vk.diag.null_table_zero_span = (d.recording_flags & 0x400000u) != 0 || vk.diag.proven_paths;
    vk.fault.nv_diagnostics = (d.recording_flags & 0x800000u) != 0;
    vk.diag.push_history = (d.recording_flags & 0x1000000u) != 0;
    vk.diag.indirect_sentinel = (d.recording_flags & 0x2000u) != 0;
    vk.diag.indirect_guard = (d.recording_flags & 0x4000u) != 0;
    vk.diag.descriptor_guard = (d.recording_flags & 0x8000u) != 0;
    vk.diag.heap_watch = (d.recording_flags & 0x10000u) != 0;
    vk.rt.no_update_compaction = (d.recording_flags & 0x20000u) != 0;
    translator.loop_guard = (d.recording_flags & 0x40000u) != 0;
    if (d.recording_flags & 0x80000u) {
        translator.sampler_faults = true;
        vk.stop_on_sampler_fault = true;
    }
    if (start.struct_size >= offsetof(VkxStartConfig, no_batch_shader) + sizeof(start.no_batch_shader))
        vk.diag.no_batch_shader = start.no_batch_shader;
    auto& fc = vk.capture;
    if (!d.frame_count && !d.shader_count)
        return true;
    // Never let an invalid filter turn into an unrestricted capture.
    if (fc.dir.empty() || d.shader_count > 8 || d.packet_limit > 4 ||
        d.frame_count > (d.shader_count ? 900u : 60u))
        return false;
    if (d.frame_count) {
        fc.frame_spec = (d.busy_relative ? "busy+" : "") + std::to_string(d.first_frame) + "-" +
                        std::to_string(uint64_t(d.first_frame) + d.frame_count - 1);
    }
    if (d.shader_count) {
        for (uint32_t i = 0; i < d.shader_count; ++i) {
            const auto h = d.shader_hashes[i];
            if (!h || fc.matches_focus_hash(h))
                return false;
            fc.focus_shaders.push_back(h);
        }
        fc.focus_shader = fc.focus_shaders.front();
        fc.packet_max_dispatches = std::max(1u, d.packet_limit);
        fc.dispatch_packet = true;
        fc.capture_images = false;
        fc.watch_draws = false;
        fc.watch_w = fc.watch_h = 0;
    }
    return true;
}
} // namespace vkx
