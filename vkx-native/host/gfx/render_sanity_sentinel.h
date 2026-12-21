#pragma once

// Checking-mode render-target and DLSS-input numerical sanity sentinel (no golden frames).
//
// Detects silent GPU correctness failures (NaN/Inf pixels from shader miscompiles or missed barriers,
// uniform/all-magenta presented frames, flat DLSS depth buffers, and exploding DLSS motion vectors)
// automatically during `--checking` runs without requiring reference screenshots.
//
// Zero overhead when off (`--no-checking`):
//   - Every hook gates on a single relaxed atomic load (`enabled()`), false by default.
//   - Zero staging buffers, zero worker threads, and zero mutexes are touched while disabled.
//   - Staging buffers and the background analysis thread are created lazily on the first periodic
//     checking-mode capture and freed cleanly in `shutdown()` before `vkDestroyDevice`.
//
// Lock ordering:
//   - `mu_` is strictly a leaf mutex (never held across Vulkan calls, CardMemory allocations,
//     pixel scanning, or `DIAG(...)` emission).

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

#include "dlss_input_dump.h"

namespace host::gfx {

class VkDeviceContext;
class Image;
struct DlssEvaluateDesc;

// Bytes per pixel copied by `vkCmdCopyImageToBuffer` for formats supported by the sanity sentinel (0 if unsupported).
uint32_t sanity_color_format_bpp(VkFormat fmt) noexcept;
uint32_t sanity_depth_format_bpp(VkFormat fmt) noexcept;
uint32_t sanity_mv_format_bpp(VkFormat fmt) noexcept;
bool sanity_format_is_float(VkFormat fmt) noexcept;
VkImageAspectFlags sanity_depth_copy_aspect(VkFormat fmt) noexcept;

struct ColorSanityReport {
    uint64_t pixels_checked = 0;
    uint64_t nan_pixels = 0;
    uint64_t inf_pixels = 0;
    uint64_t nan_inf_pixels = 0;
    uint64_t nan_channels = 0;
    uint64_t inf_channels = 0;
    uint64_t magenta_pixels = 0;
    uint64_t chroma_spike_pixels = 0;
    uint64_t fp16_sat_pixels = 0;
    bool constant_frame = false;
    bool all_black = false;
    bool all_magenta = false;
    float first_rgb[3] = {0.0f, 0.0f, 0.0f};
    float peak_hdr_rgb[3] = {0.0f, 0.0f, 0.0f};
};

struct DepthSanityReport {
    uint64_t pixels_checked = 0;
    uint64_t nan_pixels = 0;
    uint64_t inf_pixels = 0;
    uint64_t nan_inf_pixels = 0;
    float min_depth = 0.0f;
    float max_depth = 0.0f;
    bool flat_depth = false;
};

struct MvSanityReport {
    uint64_t pixels_checked = 0;
    uint64_t nan_pixels = 0;
    uint64_t inf_pixels = 0;
    uint64_t nan_inf_pixels = 0;
    uint64_t nan_channels = 0;
    uint64_t inf_channels = 0;
    uint64_t exploding_pixels = 0;
    float max_abs_mv = 0.0f;
    float threshold = 0.0f;
    bool exploding_mv = false;
};

// Pure CPU pixel analyzers (shared by GPU readback worker and unit tests).
ColorSanityReport analyze_color_sanity(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels,
                                       size_t bytes) noexcept;
DepthSanityReport analyze_depth_sanity(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels,
                                       size_t bytes) noexcept;
MvSanityReport analyze_mv_sanity(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                                 float mv_scale_x = 1.0f, float mv_scale_y = 1.0f) noexcept;

struct RenderSanityStats {
    uint64_t color_checks = 0;
    uint64_t dlss_checks = 0;
    uint64_t nan_inf_events = 0;
    uint64_t nan_pixels_total = 0;
    uint64_t inf_pixels_total = 0;
    uint64_t nan_channels_total = 0;
    uint64_t inf_channels_total = 0;
    uint64_t constant_frame_warnings = 0;
    uint64_t all_magenta_warnings = 0;
    uint64_t hdr_chroma_spike_warnings = 0;
    uint64_t hdr_fp16_sat_warnings = 0;
    uint64_t flat_depth_warnings = 0;
    uint64_t exploding_mv_warnings = 0;
    uint64_t allocated_staging_bytes = 0;
};

class RenderSanitySentinel {
  public:
    static constexpr uint64_t kDefaultWarmupPresents = 60;
    static constexpr uint64_t kDefaultIntervalPresents = 300;
    static constexpr uint32_t kColorSlots = 2;
    static constexpr uint32_t kDlssSlots = 2;

    RenderSanitySentinel() = default;
    ~RenderSanitySentinel();
    RenderSanitySentinel(const RenderSanitySentinel&) = delete;
    RenderSanitySentinel& operator=(const RenderSanitySentinel&) = delete;

    // Fast-path relaxed atomic gate (single branch when `--no-checking`).
    bool enabled() const noexcept { return __builtin_expect(enabled_.load(std::memory_order_relaxed), 0); }

    // Bound once at VkDeviceContext::initialize(); allocates nothing until the first periodic check runs.
    void configure(VkDeviceContext* ctx, bool enabled, uint64_t warmup_presents = kDefaultWarmupPresents,
                   uint64_t interval_presents = kDefaultIntervalPresents) noexcept;

    // Tests: override enabled/cadence and optionally reset counters without tearing down the device.
    void configure_for_test(bool enabled, uint64_t warmup_presents = 1, uint64_t interval_presents = 1,
                            bool reset_stats = true) noexcept;
    void reset_stats_for_test() noexcept;

    // Joins any lazily-started worker thread and destroys all lazily-allocated staging buffers.
    void shutdown();

    // Waits until every completed GPU capture queued for analysis has finished (zero sleeps; for tests & shutdown).
    void wait_idle();

    // Returns true if `frame` (1-based present or DLSS evaluation index) falls on the periodic sampling cadence.
    bool should_check_frame(uint64_t frame) const noexcept;

    // Present hook (`vk_present.cpp`): if enabled and `present_frame` is due, lazily allocates/reuses a staging buffer
    // and records `vkCmdCopyImageToBuffer` (plus host-visibility barriers) for `src` (in VK_IMAGE_LAYOUT_GENERAL).
    // Returns slot index to pass to `on_color_copy_completed()` on retirement (or `cancel_color_slot()` if
    // unsubmitted), or `UINT32_MAX` when skipped.
    uint32_t try_record_present_color(VkCommandBuffer cmd, uint64_t present_frame, const Image* src, int32_t src_x0,
                                      int32_t src_y0, int32_t src_x1, int32_t src_y1, bool emit_src_barrier);
    void on_color_copy_completed(uint32_t slot_idx);
    void cancel_color_slot(uint32_t slot_idx) noexcept;

    // DLSS hook (`vk_dlss.cpp`): if enabled and the DLSS evaluation index is due, lazily allocates/reuses a combined
    // staging buffer and records copies of `op.color`, `op.depth`, and `op.motion_vectors` (in VK_IMAGE_LAYOUT_GENERAL,
    // restored cleanly with full SyncVal barriers before NGX runs).
    // Caller attaches `slot_idx` to the owning `Recording`:
    //   - `on_dlss_recording_retired(slot_idx)` on GPU retirement (`vk_submit_completion.cpp`)
    //   - `release_dlss_recording(slot_idx)` on `Recording::on_reset` (including unsubmitted resets)
    uint32_t try_record_dlss_inputs(VkCommandBuffer cmd, uint64_t present_frame, const DlssEvaluateDesc& op);
    void on_dlss_recording_retired(uint32_t slot_idx);

    // F7 developer capture (NATIV64_VKX_CAPTURE, trigger_capture_burst): the next two DLSS evaluations' colour, depth
    // and motion vector inputs (a consecutive pair, for reprojection checks: tools/vkx_mv_reproject) are copied like a
    // checking-mode sample and written to `dir` as pictures plus raw dumps (dlss_input_dump.h) by the worker thread.
    // One pair per press; checking mode is not needed. Costs one relaxed load per evaluation while nothing is armed.
    void arm_dlss_input_dump(const std::string& dir) noexcept;
    bool dlss_input_dump_armed() const noexcept {
        return __builtin_expect(dump_remaining_.load(std::memory_order_relaxed) != 0, 0);
    }
    // Records the copies when armed (one of the pair); slot handling as try_record_dlss_inputs. `rr`: Ray Reconstruction.
    uint32_t try_record_dlss_input_dump(VkCommandBuffer cmd, uint64_t present_frame, const DlssEvaluateDesc& op,
                                        bool rr);
    void release_dlss_recording(uint32_t slot_idx) noexcept;

    RenderSanityStats stats() const noexcept;

  private:
    struct StagingBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* map = nullptr;
        uint64_t capacity = 0;
    };

    struct ColorSlot {
        StagingBuffer buf;
        bool in_use = false;
        uint64_t frame = 0;
        VkFormat format = VK_FORMAT_UNDEFINED;
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t bytes = 0;
    };

    struct DlssSlot {
        StagingBuffer buf;
        bool in_use = false;
        bool recording_alive = false;
        bool analyzed = false;
        bool pending_analysis = false;
        uint64_t frame = 0;

        bool has_color = false;
        uint64_t color_offset = 0;
        uint64_t color_bytes = 0;
        VkFormat color_fmt = VK_FORMAT_UNDEFINED;
        uint32_t color_w = 0;
        uint32_t color_h = 0;

        bool has_depth = false;
        uint64_t depth_offset = 0;
        uint64_t depth_bytes = 0;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        uint32_t depth_w = 0;
        uint32_t depth_h = 0;

        bool has_mv = false;
        uint64_t mv_offset = 0;
        uint64_t mv_bytes = 0;
        VkFormat mv_fmt = VK_FORMAT_UNDEFINED;
        uint32_t mv_w = 0;
        uint32_t mv_h = 0;
        float mv_scale_x = 1.0f;
        float mv_scale_y = 1.0f;

        // F7 dump (arm_dlss_input_dump): written instead of analysed
        bool dump = false;
        std::string dump_dir;
        dlss_dump::Meta meta;
        uint32_t color_bpp = 0, depth_bpp = 0, mv_bpp = 0;
    };

    struct Job {
        enum class Kind : uint8_t { Color, Dlss } kind = Kind::Color;
        uint32_t slot = 0;
    };

    uint32_t record_dlss_copies(VkCommandBuffer cmd, uint64_t present_frame, const DlssEvaluateDesc& op,
                                const std::string* dump_dir, bool rr, const dlss_dump::Meta* pair);
    void write_dlss_dump(uint32_t slot_idx);
    bool ensure_staging_buffer(StagingBuffer& sb, uint64_t bytes);
    void free_staging_buffer(StagingBuffer& sb) noexcept;
    void enqueue_job_locked(Job job);
    void worker_loop();
    void process_color_slot(uint32_t slot_idx);
    void process_dlss_slot(uint32_t slot_idx);
    void emit_color_report(const char* target_name, uint64_t frame, VkFormat fmt, uint32_t width, uint32_t height,
                           const ColorSanityReport& rep, bool warn_degenerate);
    void emit_depth_report(uint64_t frame, VkFormat fmt, uint32_t width, uint32_t height, const DepthSanityReport& rep);
    void emit_mv_report(uint64_t frame, VkFormat fmt, uint32_t width, uint32_t height, const MvSanityReport& rep);

    VkDeviceContext* ctx_ = nullptr;
    uint32_t owner_pid_ = 0;
    std::atomic<bool> enabled_{false};
    std::atomic<uint64_t> warmup_presents_{kDefaultWarmupPresents};
    std::atomic<uint64_t> interval_presents_{kDefaultIntervalPresents};
    std::atomic<uint64_t> dlss_eval_count_{0};
    static constexpr uint32_t kDumpFrames = 2; // a consecutive pair per press
    std::atomic<uint32_t> dump_remaining_{0};
    std::string dump_dir_;           // guarded by mu_
    uint64_t dump_pair_id_ = 0;      // guarded by mu_: presses so far
    uint64_t dump_pair_first_ = 0;   // guarded by mu_: frame of the pair's first evaluation

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    ColorSlot color_slots_[kColorSlots]{};
    DlssSlot dlss_slots_[kDlssSlots]{};
    std::deque<Job> queue_;
    uint32_t active_jobs_ = 0;
    bool stopping_ = false;
    std::thread worker_;

    std::atomic<uint64_t> color_checks_{0};
    std::atomic<uint64_t> dlss_checks_{0};
    std::atomic<uint64_t> nan_inf_events_{0};
    std::atomic<uint64_t> nan_pixels_total_{0};
    std::atomic<uint64_t> inf_pixels_total_{0};
    std::atomic<uint64_t> nan_channels_total_{0};
    std::atomic<uint64_t> inf_channels_total_{0};
    std::atomic<uint64_t> constant_frame_warnings_{0};
    std::atomic<uint64_t> all_magenta_warnings_{0};
    std::atomic<uint64_t> hdr_chroma_spike_warnings_{0};
    std::atomic<uint64_t> hdr_fp16_sat_warnings_{0};
    std::atomic<uint64_t> flat_depth_warnings_{0};
    std::atomic<uint64_t> exploding_mv_warnings_{0};
    std::atomic<uint64_t> allocated_staging_bytes_{0};
};

} // namespace host::gfx
