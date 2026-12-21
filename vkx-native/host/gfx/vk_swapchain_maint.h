#pragma once

// VK_KHR_swapchain_maintenance1 / VK_EXT_swapchain_maintenance1 support for the host's swapchain:
//
// 1. Present fences (VkSwapchainPresentFenceInfoKHR): every vkQueuePresentKHR attaches a fence so we know exactly when
//    the presentation engine has finished reading the wait semaphore and any superseded swapchain. Retired swapchains
//    and their semaphores are freed as soon as their pending present fences signal (instead of accumulating until
//    shutdown), and per-image semaphores wait for their previous present fence before being re-signaled.
//    If vkQueuePresentKHR itself returns an error (e.g. VK_ERROR_OUT_OF_DATE_KHR), the driver is not required to signal
//    that fence: we keep that fence and its swapchain untracked until shutdown (after vkDeviceWaitIdle), never hanging
//    and never freeing in-use handles.
//
// 2. Seamless present-mode switching (VkSwapchainPresentModesCreateInfoKHR + VkSwapchainPresentModeInfoKHR): when the
//    surface reports FIFO and MAILBOX/IMMEDIATE as compatible at the chosen image count, toggling present_fifo_
//    switches present mode on the next vkQueuePresentKHR with zero swapchain recreation stall.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "gfx/vk_config.h"

namespace host::gfx {

inline constexpr uint32_t kDxgiColorSpaceHdr10St2084 = 0xcu; // DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020

VkPresentModeKHR select_swapchain_present_mode(const std::vector<VkPresentModeKHR>& supported, bool timed_fifo,
                                               VsyncMode vsync, bool allow_fifo_latest_ready = false) noexcept;

inline constexpr bool is_fifo_present_mode(VkPresentModeKHR mode) noexcept {
    return mode == VK_PRESENT_MODE_FIFO_KHR || mode == VK_PRESENT_MODE_FIFO_LATEST_READY_KHR;
}

VkSurfaceFormatKHR select_swapchain_surface_format(const std::vector<VkSurfaceFormatKHR>& formats,
                                                   bool want_hdr10) noexcept;

bool surface_has_hdr10_st2084(const std::vector<VkSurfaceFormatKHR>& formats) noexcept;

// Decides whether the swapchain should request VK_COLOR_SPACE_HDR10_ST2084_EXT for a frame.
// The game only calls XDisplayTryEnableHdrMode at startup (0x142481d68, 0x145a38971): once it outputs
// ST2084 PQ, keep an HDR10 swapchain while the surface still advertises HDR10_ST2084 and HDR is not
// forced Off (so Wayland wp_color_management_v1 can tone-map PQ -> SDR if the monitor leaves HDR mid-run).
bool should_request_hdr10_swapchain(uint32_t req_color_space, HdrMode hdr_mode, bool surface_supports_hdr10) noexcept;

// Emits gpu.hdr_pq_to_sdr once per mismatch transition when ST2084 PQ game output is presented onto a
// non-HDR10 swapchain. Returns true while mismatch is active.
bool check_hdr_pq_to_sdr_mismatch(uint32_t req_color_space, VkColorSpaceKHR swapchain_color_space,
                                  bool& active_mismatch) noexcept;

// Selects pixel dimensions for opt-in native display mode EXE patches: prefers the live swapchain/window
// physical pixel size when available, falling back to the configured window size.
VkExtent2D resolve_native_display_extent(uint32_t configured_w, uint32_t configured_h,
                                         VkExtent2D actual_extent) noexcept;

// Emits gpu.native_display_mismatch once per distinct mismatched swapchain extent when native display mode
// was patched at boot and the live swapchain pixel size diverges. Returns true while mismatch is active.
bool check_native_display_extent_mismatch(VkExtent2D patched_extent, VkExtent2D swapchain_extent,
                                          VkExtent2D& last_reported_mismatch) noexcept;

struct DisplayHdrState {
    bool supported = false;
    float min_nits = 0.0f;
    float max_nits = 100.0f;
    float max_full_frame_nits = 100.0f;
    float paper_white_nits = 203.0f;
};

VkHdrMetadataEXT make_hdr10_metadata(float max_luminance, float max_fall) noexcept;
VkHdrMetadataEXT make_default_hdr10_metadata() noexcept;

struct PresentRect {
    int32_t x0 = 0;
    int32_t y0 = 0;
    int32_t x1 = 0;
    int32_t y1 = 0;
};

// Fits `src_w x src_h` centered inside `[dst_x0, dst_x1) x [dst_y0, dst_y1)` preserving aspect ratio
// (pillarbox/letterbox). Returns the original destination rect unchanged when aspect ratios match within 1 px.
PresentRect fit_aspect_rect(int32_t src_w, int32_t src_h, int32_t dst_x0, int32_t dst_y0, int32_t dst_x1,
                            int32_t dst_y1) noexcept;

struct SwapchainMaintOps {
    void* user = nullptr;
    VkResult (*create_fence)(void* user, VkFence* out) = nullptr;
    void (*destroy_fence)(void* user, VkFence fence) = nullptr;
    VkResult (*get_fence_status)(void* user, VkFence fence) = nullptr;
    VkResult (*wait_fence)(void* user, VkFence fence, uint64_t timeout_ns) = nullptr;
    VkResult (*reset_fence)(void* user, VkFence fence) = nullptr;
    void (*destroy_semaphore)(void* user, VkSemaphore sem) = nullptr;
    void (*destroy_swapchain)(void* user, VkSwapchainKHR sc) = nullptr;
    VkResult (*release_images)(void* user, VkSwapchainKHR sc, uint32_t image_index) = nullptr;
};

class SwapchainMaintenance {
  public:
    static constexpr size_t kMaxPooledFences = 32;
    static constexpr uint64_t kImageFenceWaitTimeoutNs = 1'000'000'000ull;

    struct Stats {
        uint64_t retired_reaped = 0;
        uint64_t mode_switches_in_place = 0;
        uint64_t fences_waited_before_reuse = 0;
        uint64_t hidden_images_released = 0;
        size_t retired_pending = 0;
        size_t active_fences = 0;
        size_t pooled_fences = 0;
    };

    // Instance extensions needed for swapchain_maintenance1 (deduplicated). Returns which surface_maintenance1 variant
    // was added (KHR preferred over EXT; nullptr when neither is available).
    static const char* add_instance_extensions(std::vector<const char*>& exts);

    // Device extension + feature chain negotiation (call after VkDeviceContext::enabled_ is snapshotted so
    // PipelineBinaryStore's device_enable_hash_ is never perturbed).
    bool enable_device(VkPhysicalDevice phys, const char* surface_maint_ext, std::vector<const char*>& device_exts,
                       void*& feature_chain);

    // Attach to a real VkDevice (default ops) or injected ops (unit tests).
    void init(VkDevice device, bool enabled);
    void init_with_ops(SwapchainMaintOps ops, bool enabled);

    bool enabled() const noexcept { return enabled_; }

    // Queries compatible present modes for `initial_mode` whose surface image-count bounds cover `min_image_count`.
    // Always returns at least `{initial_mode}` when enabled_ is true.
    std::vector<VkPresentModeKHR> query_compatible_modes(VkPhysicalDevice phys, VkSurfaceKHR surface,
                                                         VkPresentModeKHR initial_mode, uint32_t min_image_count) const;

    // Retires the previous active swapchain (moving its semaphores and in-flight fences into the retirement queue),
    // sets up tracking for the new swapchain, and immediately reaps any retired swapchains already idle.
    void on_swapchain_created(VkSwapchainKHR old_swapchain, std::vector<VkSemaphore> old_semaphores,
                              uint32_t new_image_count, VkPresentModeKHR new_mode,
                              std::vector<VkPresentModeKHR> compatible_modes);

    // Requests a switch to `desired_mode` on the active swapchain. Returns true if the mode is already active or
    // compatible and queued for in-place switching via VkSwapchainPresentModeInfoKHR; returns false if the caller must
    // recreate the swapchain instead.
    bool request_present_mode(VkPresentModeKHR desired_mode);

    // Polls all in-flight fences (active + retired), recycling signaled fences and destroying retired swapchains whose
    // fences have all completed.
    void reap();

    // Ensures any prior present that waited on `present_done_[image_index]` has finished before `vkQueueSubmit2`
    // re-signals that semaphore.
    void wait_image_semaphore_ready(uint32_t image_index);

    // Per-present helper: builds optional VkSwapchainPresentFenceInfoKHR / VkSwapchainPresentModeInfoKHR pNext nodes
    // inside `PresentAttach` (caller keeps `PresentAttach` alive until vkQueuePresentKHR returns).
    struct PresentAttach {
        VkFence fence = VK_NULL_HANDLE;
        VkSwapchainPresentFenceInfoKHR fence_info{VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR};
        VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
        bool mode_switch = false;
        VkSwapchainPresentModeInfoKHR mode_info{VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR};
    };

    const void* begin_present(PresentAttach& out, const void* next);

    // Records the outcome of a present prepared with begin_present().
    void end_present(const PresentAttach& attach, uint32_t image_index, VkResult submit_result,
                     VkResult present_result);

    // Releases an acquired swapchain image without presenting (VK_KHR/EXT_swapchain_maintenance1).
    // Used when a Wayland window is hidden/minimized so FIFO presents never hang waiting for compositor callbacks.
    // Caller must ensure the image's acquire semaphore has already been waited on and no GPU work references the image.
    bool can_release_images() const noexcept { return enabled_ && ops_.release_images != nullptr; }
    VkResult release_image(VkSwapchainKHR swapchain, uint32_t image_index);

    // Destroys every retired swapchain, active/untracked/pooled fence, and resets tracking state. Caller must ensure
    // the device is idle first (vkDeviceWaitIdle).
    void destroy_all();

    Stats stats() const noexcept;
    VkPresentModeKHR current_present_mode() const noexcept { return current_mode_; }
    bool current_present_mode_is_fifo() const noexcept { return is_fifo_present_mode(current_mode_); }
    bool has_pending_present_mode() const noexcept { return has_pending_mode_; }
    VkPresentModeKHR pending_present_mode() const noexcept { return pending_mode_; }

  private:
    struct RetiredSwapchain {
        VkSwapchainKHR swapchain = VK_NULL_HANDLE;
        std::vector<VkSemaphore> semaphores;
        std::vector<VkFence> pending_fences;
        std::vector<VkFence> untracked_fences;
        bool reapable = false;
    };

    VkFence acquire_fence();
    void recycle_signaled_fence(VkFence fence);
    void return_unsignaled_fence(VkFence fence);
    void destroy_fence_now(VkFence fence);

    SwapchainMaintOps ops_{};
    VkDevice device_ = VK_NULL_HANDLE;
    bool enabled_ = false;
    VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR features_{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR};

    // Active swapchain state
    std::vector<VkFence> active_fences_;
    std::vector<VkFence> image_fences_; // indexed by swapchain image; non-owning pointer into active_fences_
    std::vector<VkFence> untracked_fences_;
    bool active_reapable_ = false;
    VkPresentModeKHR current_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    std::vector<VkPresentModeKHR> compatible_modes_;
    bool has_pending_mode_ = false;
    VkPresentModeKHR pending_mode_ = VK_PRESENT_MODE_FIFO_KHR;

    // Retired swapchains waiting for their present fences (or shutdown if !reapable)
    std::vector<RetiredSwapchain> retired_;
    std::vector<VkFence> free_fences_;

    uint64_t retired_reaped_ = 0;
    uint64_t mode_switches_in_place_ = 0;
    uint64_t fences_waited_before_reuse_ = 0;
    uint64_t hidden_images_released_ = 0;
    PFN_vkReleaseSwapchainImagesKHR release_images_fn_ = nullptr;
};

} // namespace host::gfx
