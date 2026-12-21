#pragma once

// Private swapchain, WSI, display-ring, present-worker, and present test-hook state for VkDeviceContext
// (pimpl behind `present_`). Included only by present / swapchain / init / perf-hud translation units.

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "gfx/interface_plane_draw.h"
#include "gfx/perf_hud_draw.h"
#include "gfx/ui_draw.h"
#include "gfx/present_diag.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_present_timing.h"
#include "gfx/vk_swapchain_maint.h"

namespace host::gfx {

struct VkDeviceContext::PresentState {
    static constexpr uint32_t kDisplaySlots = 6;

    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapchain_format = VK_FORMAT_B8G8R8A8_UNORM;
    VkColorSpaceKHR swapchain_color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    bool swapchain_colorspace_ext = false;
    bool hdr_metadata_ext = false;
    std::atomic<bool> surface_supports_hdr10{false};
    int surface_hdr10_said = -1; // the last surface_supports_hdr10 said (gpu.present_info what=surface), -1: none yet
    bool swapchain_want_hdr10 = false;
    std::atomic<bool> display_hdr_enabled{false};
    std::atomic<float> display_sdr_white_nits{203.0f};
    std::atomic<float> display_hdr_max_nits{1000.0f};
    VkExtent2D target_extent{};
    VkCommandPool display_pool = VK_NULL_HANDLE; // present_family_ pool owned exclusively by gfx_present
    bool swapchain_transfer_src = false;
    std::atomic<bool> swapchain_is_fifo{
        true}; // effective swapchain mode (FIFO / FIFO_LATEST_READY vs MAILBOX/IMMEDIATE)
    std::vector<VkImage> swapchain_images;
    std::vector<VkSemaphore> present_done; // one per swapchain image
    std::vector<VkPresentModeKHR> swapchain_supported_modes;
    VkImage offscreen_image = VK_NULL_HANDLE;
    VkDeviceMemory offscreen_memory = VK_NULL_HANDLE;
    bool offscreen_initialized = false;
    VkDeviceContext::PresentOverlay overlay; // guarded by config_mutex
    VkDeviceContext::PresentHudSource hud;   // guarded by config_mutex
    std::atomic<bool> hud_ever_used{false};  // set once when a non-empty HUD source is registered
    PerfHudDraw perf_hud_draw;               // owned by gfx_submit
    UiDraw ui_draw;                          // owned by gfx_submit
    InterfacePlaneDraw interface_plane_draw; // owned by gfx_submit
    // Only q0 writes or samples this image. Each burst holds it until its
    // final reader retires; the display queue sees only finished ring images.
    std::shared_ptr<Recording::FgImage> interface_snapshot;
    std::mutex retired_hud_images_mutex;
    // Bare VkImage handles whose memory/views were retired asynchronously while HUD views may still reference the old
    // handle values; destroyed once perf_hud_draw.drop_views() runs on an idle q0 or at shutdown (prevents handle ABA).
    std::vector<VkImage> retired_hud_images;
    std::atomic<uint64_t> generated_presented{0};
    vk_detail::PerfHudCounts perf_hud_counts;
    std::atomic<uint64_t> display_refresh_ns{0};

    // Host-owned output ring: gfx_submit writes finished frames on q0; gfx_present copies to swapchain/offscreen;
    // gfx_completion frees slots when present_timeline_ retires.
    mutable std::mutex ring_mutex;
    std::condition_variable ring_cv;
    vk_detail::PresentRingSlot ring[kMaxPresentRingSlots]{};
    uint32_t ring_capacity = 0; // initialized on first reserve; guarded by ring_mutex
    std::vector<uint32_t> free_ring_slots;
    uint64_t last_q0_serial = 0; // owned by gfx_submit
    uint64_t last_peer_serial[kMaxQueues]{};
    vk_detail::DisplaySlot display_slots[kDisplaySlots]{};
    uint32_t display_cursor = 0;
    std::deque<std::pair<uint64_t, uint32_t>> pending_hidden_releases;
    bool fg_burst_metered = false;
    GeneratedFrameClock fg_clock; // gfx_present only
    bool fg_pacing_logged = false;
    mutable std::mutex enqueue_mutex;
    std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::condition_variable drained_cv;
    std::deque<vk_detail::DisplayItem> queue;
    bool worker_busy = false;
    std::atomic<bool> stop_worker{false};
    std::thread worker_thread;
    std::atomic<uint32_t> worker_tid{0};
    mutable std::mutex config_mutex;

    // Run-log diagnostics (present_diag.h), owned by gfx_present: skipped presents and the picture sample.
    PresentSkipLog skip_log;
    struct PictureSampler {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* map = nullptr;
        bool unavailable = false; // the buffer could not be made: no samples this run
        uint64_t accepted = 0;    // real frames that reached the display stage
        int last_lit = -1;        // the last sample's verdict (-1: none yet)
        struct Pending {
            bool on = false;
            uint64_t frame = 0;
            VkFormat format = VK_FORMAT_UNDEFINED;
            uint32_t width = 0, height = 0;
            PresentSkip skipping = PresentSkip::none;
        } pending[kDisplaySlots];
    } picture;

    const char* surface_maint_ext = nullptr;
    SwapchainMaintenance swapchain_maint;
    PresentTiming timing;
    bool timing_ok = false;
    bool fifo_latest_ready_ok = false;
    bool fifo = true;
    std::atomic<bool> display_known{false};
    uint32_t surface_generation = 0;
    VkExtent2D swapchain_extent{};
    uint32_t last_vp_src_w = 0, last_vp_src_h = 0;
    float last_vp_x0 = 0.0f, last_vp_y0 = 0.0f, last_vp_w = 0.0f, last_vp_h = 0.0f;
    vk_detail::PresentFeedback feedback;       // guarded by config_mutex
    std::function<void(uint64_t)> unaimed_cb;  // guarded by config_mutex
    vk_detail::PresentIdMapEntry id_map[32]{}; // owned by gfx_present
    uint32_t id_map_cursor = 0;

    // Test hooks & readback state.
    // Tests: reuse the source immediately after the first generated draw,
    // before recording the other slots of the same present (gfx_submit only).
    std::function<void(VkCommandBuffer)> test_reuse_interface;
    std::function<void()> test_after_acquire;
    VkResult test_present_result = VK_SUCCESS;
    std::function<void()> test_submit_hook;                                         // guarded by config_mutex
    std::function<void()> test_inflight_wait_hook;                                  // guarded by config_mutex
    std::function<void()> test_recreate_wait_hook;                                  // guarded by config_mutex
    bool test_metering_probe = false;                                               // guarded by config_mutex
    bool test_fg_abort_before_g1 = false;                                           // guarded by config_mutex
    std::function<void(const vk_detail::PresentMeteringProbe&)> test_metering_hook; // guarded by config_mutex
    std::mutex run_now_hook_mutex;
    std::function<void()> test_run_now_submit_hook; // under run_now_hook_mutex
    std::function<void()> test_run_now_wait_hook;   // under run_now_hook_mutex
    std::atomic<bool> auto_readback{false};
    mutable std::mutex readback_mutex;
    PresentedImageReadback last_readback{};
};

} // namespace host::gfx
