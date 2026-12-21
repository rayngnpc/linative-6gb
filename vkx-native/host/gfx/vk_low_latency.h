#pragma once

// NVIDIA Reflex support via VK_NV_low_latency2 (vkd3d-proton / dxvk-nvapi semantics; DisplayConfig::low_latency
// defaults to On):
//
// - Enabled only when DisplayConfig::low_latency != Off and the device advertises VK_NV_low_latency2.
// - Chains VkSwapchainLatencyCreateInfoNV onto VkSwapchainCreateInfoKHR and re-applies vkSetLatencySleepModeNV on
//   every swapchain recreation.
// - Sleeps at the game's simulation origin (WaitFrameEventX type 0) via vkLatencySleepNV + timeline semaphore wait
//   (never holding the internal mutex across the wait), then stamps SIMULATION_START + INPUT_SAMPLE.
// - Correlates PresentX submissions with strictly monotonic presentIDs (>= 1) via VkLatencySubmissionPresentIdNV
//   and RENDERSUBMIT / PRESENT markers.
// - Tags DLSS Frame Generation / MFG interpolated frames with OUT_OF_BAND_RENDERSUBMIT / OUT_OF_BAND_PRESENT markers
//   sharing the owning real frame's presentID so Reflex never confuses generated frames with simulation frames.

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

#include "gfx/vk_config.h"
#include "memory/submitter.h"

namespace host::gfx {

struct LowLatencyOps {
    void* user = nullptr;
    VkResult (*set_sleep_mode)(void* user, VkSwapchainKHR sc, const VkLatencySleepModeInfoNV* info) = nullptr;
    VkResult (*latency_sleep)(void* user, VkSwapchainKHR sc, const VkLatencySleepInfoNV* info) = nullptr;
    VkResult (*wait_sleep_semaphore)(void* user, VkSemaphore sem, uint64_t value, uint64_t timeout_ns) = nullptr;
    void (*set_marker)(void* user, VkSwapchainKHR sc, const VkSetLatencyMarkerInfoNV* info) = nullptr;
    void (*get_timings)(void* user, VkSwapchainKHR sc, VkGetLatencyMarkerInfoNV* info) = nullptr;
    VkResult (*create_timeline_semaphore)(void* user, VkSemaphore* out) = nullptr;
    void (*destroy_semaphore)(void* user, VkSemaphore sem) = nullptr;
};

struct LowLatencyTimingSummary {
    bool valid = false;
    uint64_t present_id = 0;
    uint64_t sim_to_gpu_end_us = 0;
    uint64_t input_to_gpu_end_us = 0;
};

class LowLatencyNv {
  public:
    static constexpr uint64_t kSleepWaitTimeoutNs = 100'000'000ull; // 100 ms upper bound so a driver hiccup never hangs

    // Adds VK_NV_low_latency2 (and VK_KHR_present_id when VK_KHR_present_id2 is not already enabled) to device_exts
    // and chains VkPhysicalDevicePresentIdFeaturesKHR onto features_pnext when requested and supported (call after
    // enabled_ is snapshotted so PipelineBinaryStore's device_enable_hash_ is never affected).
    bool enable_device(VkPhysicalDevice phys, LowLatencyMode mode, std::vector<const char*>& device_exts,
                       void*& features_pnext, bool present_id2_enabled);
    static bool enable_device(VkPhysicalDevice phys, LowLatencyMode mode, std::vector<const char*>& device_exts);

    void init(VkDevice device, LowLatencyMode mode, bool ext_enabled);
    void init_with_ops(LowLatencyOps ops, LowLatencyMode mode, bool ext_enabled);
    void shutdown();

    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    // DIAGNOSTIC (perf-frametime): turns a deferred Reflex on once its time has come (present thread, every present).
    void poll_deferred_enable(uint64_t now_us);
    bool present_id_khr_enabled() const noexcept { return present_id_khr_enabled_; }
    // Lock-free fast check: true iff Reflex is enabled AND currently attached to a live swapchain.
    bool active() const noexcept { return active_.load(std::memory_order_acquire); }
    // True once the game's frame-trace hook (0x140a1c290) has driven real game-thread Reflex markers.
    bool game_markers_active() const noexcept { return game_markers_active_.load(std::memory_order_acquire); }
    LowLatencyMode mode() const noexcept { return mode_; }
    // For the stop report and its feature check: real presents made while driving a swapchain, latency sleeps that
    // vkLatencySleepNV accepted, and markers set.
    uint64_t presents_attached() const noexcept { return presents_attached_.load(std::memory_order_relaxed); }
    uint64_t sleeps() const noexcept { return sleeps_.load(std::memory_order_relaxed); }
    uint64_t markers() const noexcept { return markers_.load(std::memory_order_relaxed); }

    // Chains VkSwapchainLatencyCreateInfoNV onto VkSwapchainCreateInfoKHR when enabled.
    const void* chain_swapchain_create(VkSwapchainLatencyCreateInfoNV& storage, const void* next) const noexcept;

    // Binds the newly created swapchain and applies vkSetLatencySleepModeNV. Passing min_interval_us == 0 preserves
    // the active frame-rate cap across swapchain recreation.
    void attach_swapchain(VkSwapchainKHR swapchain, uint32_t min_interval_us = 0);
    void detach_swapchain();

    // Called from the game's frame-origin wait (WaitFrameEventX type 0) on the simulation thread.
    // Sleeps via vkLatencySleepNV, allocates a monotonic presentID, and marks SIMULATION_START + INPUT_SAMPLE.
    uint64_t on_frame_origin(uint32_t min_interval_us);

    // True game-thread Reflex markers driven by gfxFrameTrace_Mark (0x140a1c290) + GameInput polling.
    // Correlates pipelined Main (frame N+1) and Render (frame N) threads using presentID = game_frame_id + 1.
    // Returns true when vkLatencySleepNV ran (or had already run) for `game_frame_id`; false if skipped (e.g.
    // swapchain or sleep semaphore temporarily null during swapchain recreation) so callers can fall back.
    bool on_game_pace_wait(uint64_t game_frame_id, uint32_t min_interval_us);
    void on_game_sim_start(uint64_t game_frame_id);
    void on_game_input_sample();
    void on_game_sim_end(uint64_t game_frame_id);
    void on_game_render_begin(uint64_t game_frame_id);
    void on_game_render_end(uint64_t game_frame_id);

    // Called around actual q0 render queue submissions (vkQueueSubmit2): ends simulation on the first submit of the
    // frame (if not already ended), stamps RENDERSUBMIT_START (when game-thread render markers aren't active), and
    // returns the frame's presentID for VkLatencySubmissionPresentIdNV.
    uint64_t begin_render_submit();
    void end_render_submit(uint64_t present_id);
    // Reserves the q0 render submission's presentID in FIFO order on gfx_submit (strictly before PresentX can claim
    // it) without emitting RENDERSUBMIT_START yet; sets `needs_markers = true` when fallback (non-game-thread)
    // RENDERSUBMIT_START/END markers must be emitted around vkQueueSubmit2.
    uint64_t reserve_render_submit_id(bool& needs_markers);
    // Populates a Submitter::SubmitHook for a q0 render submission: reserves the ID in FIFO order now and chains
    // VkLatencySubmissionPresentIdNV + deduplicated fallback RENDERSUBMIT_START/END inside Submitter::loop().
    void attach_submit_hook(memory::Submitter::SubmitHook& hook);

    // Called at PresentX entry to claim the presentID for this real frame (matching game_frame_id + 1 when provided
    // and game-thread markers are active, otherwise the active sim/render frame or a fresh monotonic ID).
    // Strictly increasing across all calls so VkPresentId(2)KHR never sees duplicate or regressing IDs.
    uint64_t begin_present_frame(uint64_t game_frame_id = ~0ull);

    // Marks RENDERSUBMIT_START/END (or OUT_OF_BAND_RENDERSUBMIT_START/END for DLSS-FG generated frames) around the
    // PresentX vkQueueSubmit2. Skips duplicate real-frame RENDERSUBMIT markers when game-thread render markers already
    // bracketed this present_id. Returns true iff begin_present_submit emitted a START marker that end_present_submit
    // should close.
    bool begin_present_submit(uint64_t present_id, bool out_of_band);
    void end_present_submit(uint64_t present_id, bool out_of_band);

    // Chains VkLatencySubmissionPresentIdNV onto VkSubmitInfo2::pNext when enabled and present_id != 0.
    // Enforces monotonic non-decreasing presentID on the queue per VK_NV_low_latency2 revision 3 rules.
    const void* chain_submission_id(VkLatencySubmissionPresentIdNV& storage, uint64_t present_id,
                                    const void* next) const noexcept;

    // Marker helpers (no-op when disabled or present_id == 0).
    void mark(uint64_t present_id, VkLatencyMarkerNV marker);

    // Queries the latest completed frame timing report from vkGetLatencyTimingsNV.
    LowLatencyTimingSummary latest_timing();

  private:
    struct GameFrameIdEntry {
        uint64_t game_frame_id = ~0ull;
        uint64_t present_id = 0;
        bool render_marked = false;
    };
    static constexpr size_t kMaxClosedGameIds = 16;
    static constexpr size_t kGameFrameMapSize = 16;

    bool apply_sleep_mode_locked(uint32_t min_interval_us);
    void mark_locked(uint64_t present_id, VkLatencyMarkerNV marker);
    uint64_t resolve_game_frame_id_locked(uint64_t game_frame_id, bool create_if_missing);
    void mark_game_frame_render_locked(uint64_t present_id) noexcept;
    bool was_game_frame_render_marked_locked(uint64_t present_id) const noexcept;
    void push_closed_game_id_locked(uint64_t present_id);
    void prune_closed_game_ids_locked() noexcept;

    mutable std::mutex mu_;
    std::condition_variable sleep_cv_;
    LowLatencyOps ops_{};
    VkDevice device_ = VK_NULL_HANDLE;
    PFN_vkSetLatencySleepModeNV pfn_set_sleep_mode_ = nullptr;
    PFN_vkLatencySleepNV pfn_latency_sleep_ = nullptr;
    PFN_vkSetLatencyMarkerNV pfn_set_marker_ = nullptr;
    PFN_vkGetLatencyTimingsNV pfn_get_timings_ = nullptr;

    std::atomic<bool> enabled_{false};
    // DIAGNOSTIC (perf-frametime): GFX_LOW_LATENCY_DEFER_S=<s> keeps Reflex dormant (exactly as off: no sleeps, no
    // markers, no sleep mode) until <s> seconds into the run; the swapchain is still created latency-capable.
    std::atomic<bool> capable_{false};
    std::atomic<bool> deferred_{false};
    double defer_s_ = 0.0;
    bool present_id_khr_enabled_ = false;
    bool unavailable_logged_ = false;
    VkPhysicalDevicePresentIdFeaturesKHR present_id_feat_{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR};
    std::atomic<bool> active_{false};
    LowLatencyMode mode_ = LowLatencyMode::Off;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkSemaphore sleep_semaphore_ = VK_NULL_HANDLE;
    uint64_t sleep_value_ = 0;
    uint32_t sleep_waiters_ = 0;
    uint32_t min_interval_us_ = 0;

    uint64_t next_present_id_ = 1;
    uint64_t last_presented_id_ = 0;                     // enforces strictly increasing IDs for VkPresentId(2)KHR
    mutable std::atomic<uint64_t> last_submitted_id_{0}; // enforces non-decreasing VkLatencySubmissionPresentIdNV
    mutable std::atomic<bool> clamp_warned_{false};      // one-shot diagnostic if chain_submission_id clamps
    uint64_t pending_sim_id_ = 0; // non-zero from frame origin or first render submit until claimed by PresentX
    bool sim_ended_ = false;      // true once SIMULATION_END has been stamped for pending_sim_id_
    std::atomic<bool> game_markers_active_{false};
    std::atomic<uint64_t> presents_attached_{0};
    std::atomic<uint64_t> sleeps_{0};
    std::atomic<uint64_t> markers_{0};
    uint64_t game_id_base_ = 0;               // monotonic offset so game_frame_id + 1 never regresses after boot
    uint64_t max_seen_game_frame_id_ = ~0ull; // highest game_frame_id mapped so menu presents can advance base cleanly
    uint64_t last_game_sleep_frame_id_ = ~0ull; // deduplicates vkLatencySleepNV to once per game_frame_id
    uint64_t active_game_sim_id_ = 0;           // latest game-thread SIMULATION_START presentID
    uint64_t sim_open_id_ = 0;                  // currently open game-thread SIMULATION_START (0 when closed)
    uint64_t last_input_sampled_id_ = 0;        // deduplicates INPUT_SAMPLE to once per simulation frame
    uint64_t active_game_render_id_ = 0;        // latest render-thread RENDERSUBMIT_START presentID
    uint64_t render_open_id_ = 0;               // currently open render-thread RENDERSUBMIT_START (0 when closed)
    uint64_t last_game_render_marked_id_ = 0;   // most recent ID bracketed by on_game_render_begin/end
    std::deque<uint64_t> closed_game_ids_;      // bounded FIFO of closed game render IDs awaiting PresentX
    GameFrameIdEntry game_frame_map_[kGameFrameMapSize]{};
    size_t game_frame_map_cursor_ = 0;
};

} // namespace host::gfx
