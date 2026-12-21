#pragma once

// GPU hardware counters through the NVIDIA Nsight Perf SDK, opt-in and never a link-time dependency: the SDK's
// libnvperf_grfx_host.so is dlopened from NvPerfRequest::dir (GFX_NVPERF_DIR; default: the SDK under local/third-party
// this build was configured with) only when VkBackendConfig::nvperf (GFX_NVPERF) asks for counters. Off (the default)
// costs nothing: no library, no thread, no extension; range mode adds one predictable branch per recorded segment
// (VkDeviceContext::open_segment_marks).
//
//   GFX_NVPERF=periodic[:m1,m2,...]  device-wide counters sampled every GFX_NVPERF_INTERVAL_US (default 1000) by the
//                     GPU's own timer, whatever runs on it. The "gfx.nvperf" thread decodes them every ~10 ms (never
//                     on a queue or a game thread) into timeline Counter records (channel counter, site
//                     "nvperf.<metric>", value = metric x 1000, arg = 1000), stamped on the timeline clock through the
//                     latest GPU calibration (tl::gpu_calib: the sampler's clock is the Vulkan device clock, ns). Turn
//                     the channel on (VKX_TIMELINE=default,counter) to keep them.
//   GFX_NVPERF=range:<frame spec>  per-range metrics of the frames the spec selects (diag/frame_spec.h: N, A-B,
//                     busy+A-B), one profiler pass per frame: each recorded segment has a pass-local ordinal
//                     instead of a recording id that changes on each replay. Rows go to
//                     <run>/gpu/nvperf/ranges.tsv (v1: pass frame range <metric>...; columns by name). Needs
//                     GFX_VK_QUEUES=1 (VkBackendConfig::device.vk_queue_count). Perturbing only in the selected frames.
//   GFX_NVPERF_METRICS=m1,...  the metric set of either mode (periodic: it must schedule in one pass).
//
// A missing library, no permission (ERR_NVGPUCTRPERM), an unsupported GPU or a failed call is a registered
// gpu.nvperf_* event and the run continues without counters.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "diag/frame_spec.h"
#include "gfx/vk_config.h"

namespace host::gfx {

// Per-range attribution metadata recorded strictly when GFX_NVPERF=range is active (zero overhead when off) and
// written to <run>/gpu/nvperf/ranges_meta.tsv for the profiled frame(s) so `native/runs nvperf` can join each
// `p<pass>#<ordinal>` range to its PIX/pass labels, draw/dispatch/RT counts, and top shaders.
struct NvPerfShaderUse {
    uint64_t hash = 0; // stage FNV-1a hash (matches hash_to_pid.json / programs.tsv)
    uint8_t stage = 0; // NvPerfRangeMeta::kStage*
    uint32_t count = 0;
};

struct NvPerfRangeMeta {
    static constexpr uint8_t kStageCs = 0;
    static constexpr uint8_t kStagePs = 1;
    static constexpr uint8_t kStageMs = 2;
    static constexpr uint8_t kStageVs = 3;
    static constexpr uint8_t kStageGs = 4;

    std::string range_name;
    uint32_t rec_id = 0;
    uint32_t seg_idx = 0;
    uint32_t draws = 0;
    uint32_t dispatches = 0;        // Guest work, including every member of an instanced run.
    uint32_t folded_dispatches = 0; // Launches saved by compute dispatch instancing.
    uint32_t rt_ops = 0;
    std::vector<std::string> pix_labels;
    std::vector<NvPerfShaderUse> shaders;

    void note_shader(uint64_t hash, uint8_t stage, uint32_t n = 1);
    void note_label(std::string_view label);
};

std::string nvperf_range_meta_header();
std::string format_nvperf_range_meta_row(uint64_t pass, uint64_t frame, uint32_t queue, const NvPerfRangeMeta& meta);

// What the session does with the queue: run a job on the thread that owns it (memory::Submitter: queue calls are
// externally synchronized), asynchronously or waiting for it.
struct NvPerfQueue {
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    uint32_t queue_count = 1; // the device's queues the layer submits to
    std::function<void(std::function<void(VkQueue)>)> post, run;
};

// Only accessed during counter collection. Parallel recording can straddle frame boundaries.
class NvPerfRangeNames {
  public:
    std::string next(uint64_t frame, uint16_t pass);
  private:
    std::mutex mutex_;
    std::map<uint64_t, std::map<uint16_t, uint32_t>> counters_;
};

class NvPerf {
  public:
    NvPerf();
    ~NvPerf();
    NvPerf(const NvPerf&) = delete;
    NvPerf& operator=(const NvPerf&) = delete;

    // Before vkCreateInstance: takes the request and loads the library when it asks for counters (events say why
    // not). wanted(): a mode is on and the library loaded.
    void configure(const NvPerfRequest& request);
    bool wanted() const noexcept;
    // Instance and device extensions the requested mode needs (none when not wanted).
    void add_instance_extensions(uint32_t api_version, std::vector<const char*>& exts);
    void add_device_extensions(VkInstance instance, VkPhysicalDevice phys, std::vector<const char*>& exts);
    // After vkCreateDevice: starts the periodic sampler and its thread, or the range profiler's session.
    void start(VkInstance instance, VkPhysicalDevice phys, VkDevice device, const NvPerfQueue& queue);
    // Range mode with a session: recorded segments carry ranges.
    bool ranges() const noexcept { return ranges_; }
    // True only while range mode has an active pass/collection window (predictable false when off or outside window).
    bool range_recording_active() const noexcept { return ranges_ && range_active_.load(std::memory_order_relaxed); }
    NvPerfRangeNames range_names;
    void push_range(VkCommandBuffer cb, const char* name) const;
    void pop_range(VkCommandBuffer cb) const;
    // Submit side: posts metadata for segments submitted during an active range window onto the queue's thread so it
    // aligns strictly with BeginPass/EndPass and writes ranges_meta.tsv off the queue thread.
    void note_submitted_ranges(std::vector<std::shared_ptr<const NvPerfRangeMeta>> metas, uint32_t queue) const;
    // Each present, frame numbered as the frame about to be recorded (frame_capture's numbering): range passes begin
    // and end here (posted to the queue's thread).
    void on_present(uint64_t next_frame, uint64_t busy_base);
    // Before vkDestroyDevice: ends the session and the thread; a gpu.nvperf event with the totals.
    void stop();

    struct Stats {
        uint64_t samples = 0;           // periodic samples decoded
        uint64_t records = 0;           // Counter records written
        uint64_t merged = 0;            // samples the decoder merged (interval too short for the GPU)
        uint64_t overflow_restarts = 0; // the GPU record buffer filled: sampling restarted, the gap lost
        uint64_t lost_no_clock = 0;     // samples dropped for want of a GPU calibration
        uint64_t passes = 0;            // range passes decoded
        uint64_t rows = 0;              // ranges.tsv rows
    };
    Stats stats() const;
    const NvPerfRequest& request() const noexcept { return request_; }
    // Tests: each periodic sample as it is written (tsc on the timeline clock; values x 1000, in metric order), set
    // before start().
    using SampleHook = std::function<void(uint64_t tsc, const std::vector<int64_t>& values)>;
    void set_sample_hook_for_test(SampleHook hook) { sample_hook_ = std::move(hook); }
    struct Impl; // vk_nvperf_sdk.cpp (built only with the SDK)

  private:
    NvPerfRequest request_;
    SampleHook sample_hook_;
    std::unique_ptr<Impl> impl_;
    bool ranges_ = false;
    std::atomic<bool> range_active_{false};
};

// The default periodic and range metric sets (vk_nvperf.cpp).
const std::vector<std::string>& nvperf_default_metrics(NvPerfRequest::Mode mode);
// The request GFX_NVPERF, GFX_NVPERF_METRICS, GFX_NVPERF_INTERVAL_US and GFX_NVPERF_DIR spell (each may be null). An
// unreadable value is a gpu.nvperf_failed event (op=config) and the mode off.
NvPerfRequest parse_nvperf_request(const char* mode, const char* metrics, const char* interval_us, const char* dir);
// Where libnvperf_grfx_host.so is looked for when NvPerfRequest::dir is empty (the SDK this build was configured with).
const char* nvperf_default_dir() noexcept;

} // namespace host::gfx
