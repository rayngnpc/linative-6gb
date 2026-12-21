// The graphics layer's side of the card-feature check at stop (feature_check.h): each feature's chances and uses as
// counted where the game's calls arrive, and the stop report's Reflex and VRR lines.

#include <cinttypes>
#include <cstdio>
#include <string>
#include <vector>

#include "gfx/vk_backend.h"
#include "gfx/vk_present_state.h"

namespace host::gfx {

namespace {

const char* low_latency_mode_name(LowLatencyMode m) noexcept {
    return m == LowLatencyMode::On ? "on" : m == LowLatencyMode::Boost ? "boost" : "off";
}
uint64_t load(const std::atomic<uint64_t>& a) noexcept {
    return a.load(std::memory_order_relaxed);
}

} // namespace

FeatureRunInputs VkDeviceContext::feature_run_inputs() const {
    FeatureRunInputs in{};
    const uint64_t upscaler = load(feature_use_.upscaler_dispatches);
    const uint64_t rr_evals = dlss_rr_eval_count();
    in.sr = {config_.dlss_sr_mode != DlssSrMode::Off, upscaler, dlss_sr_eval_count() + rr_evals};
    in.rr = {config_.dlss_sr_mode != DlssSrMode::Off && config_.dlss_rr, upscaler, rr_evals};
    in.fg = {config_.dlss_fg_mode != DlssFgMode::Off, load(feature_use_.fg_eligible_frames),
             load(feature_use_.fg_generating_frames)};
    in.nr = {config_.dlss_nr, load(feature_use_.nr_chances), dlss_nr_eval_count()};
    in.reflex = {low_latency_.enabled(), low_latency_.presents_attached(), low_latency_.sleeps()};
    in.world_frames = rt_stats_lockfree().tlas_build_batches;
    return in;
}

std::vector<std::string> VkDeviceContext::format_feature_stop_lines() const {
    const FeatureRunInputs in = feature_run_inputs();
    std::vector<std::string> lines;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "feature chances (ran/eligible): sr=%" PRIu64 "/%" PRIu64 " rr=%" PRIu64 "/%" PRIu64 " fg=%" PRIu64
                  "/%" PRIu64 " nr=%" PRIu64 "/%" PRIu64 " reflex=%" PRIu64 "/%" PRIu64 "; world frames %" PRIu64,
                  in.sr.ran, in.sr.eligible, in.rr.ran, in.rr.eligible, in.fg.ran, in.fg.eligible, in.nr.ran,
                  in.nr.eligible, in.reflex.ran, in.reflex.eligible, in.world_frames);
    lines.emplace_back(buf);
    std::snprintf(buf, sizeof buf,
                  "reflex: mode=%s enabled=%d game_markers=%d presents=%" PRIu64 " sleeps=%" PRIu64 " markers=%" PRIu64,
                  low_latency_mode_name(config_.display.low_latency), int(low_latency_.enabled()),
                  int(low_latency_.game_markers_active()), low_latency_.presents_attached(), low_latency_.sleeps(),
                  low_latency_.markers());
    lines.emplace_back(buf);
    std::snprintf(buf, sizeof buf, "vrr: detected=%d (the host does not turn VRR on)", int(swapchain_is_vrr()));
    lines.emplace_back(buf);
    return lines;
}

} // namespace host::gfx
