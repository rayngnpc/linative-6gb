#pragma once

// VK_EXT_present_timing on the host's swapchain (q79): each present carries an id and a "not before" time, and the
// presentation engine reports when each frame's first pixel went out. Times are CLOCK_MONOTONIC on our side (the
// pacing clock); the engine's own time domain is calibrated against it. Without the extension (llvmpipe, offscreen,
// or a surface that cannot report) nothing here is used and the swapchain behaves as before.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <vector>

#include "gfx/display_schedule.h"

namespace host::gfx {

class PresentTiming {
  public:
    // The instance extension a surface query needs; call before vkCreateInstance when windowed.
    static void add_instance_extensions(std::vector<const char*>& exts);
    // Whether this device and surface can report first-pixel-out times and take absolute targets.
    static bool supported(VkPhysicalDevice phys, VkSurfaceKHR surface);
    // The device extensions and features to enable (the returned chain head links to `next`; this object owns it).
    void enable(std::vector<const char*>& device_exts, void*& feature_chain);

    // After a swapchain made with flags() exists: function pointers, the time domain, the calibration (through the
    // device's vkGetCalibratedTimestampsKHR, which the device context loads).
    bool attach(VkDevice device, VkSwapchainKHR swapchain, PFN_vkGetCalibratedTimestampsKHR calibrated,
                VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR,
                VkPresentStageFlagsEXT supported_stages = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT,
                VkTimeDomainKHR host_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR);
    bool attached() const { return swapchain_ != VK_NULL_HANDLE; }
    void set_present_mode(VkPresentModeKHR mode) noexcept { present_mode_ = mode; }
    VkPresentModeKHR present_mode() const noexcept { return present_mode_; }
    uint32_t pending_reports() const noexcept { return pending_reports_; }
    bool is_vrr() const noexcept { return is_vrr_; }
    static constexpr uint32_t kQueueCapacity = 16;
    static constexpr VkSwapchainCreateFlagsKHR flags() {
        return VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT | VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
    }

    // Chained onto a present of `id` (from 1) not to be shown before `not_before_ns` (0: as soon as possible).
    // Automatically omits presentStageQueries when the timing queue is full or in IMMEDIATE/MAILBOX mode.
    const void* chain(uint64_t id, uint64_t not_before_ns, const void* next);
    // Called right after vkQueuePresentKHR to reconcile pending_reports_ on failure (prevents leak / saturation).
    void on_present_result(VkResult pr) noexcept;
    // Clears presentStageQueries on the active VkPresentTimingInfoEXT for a single immediate retry after
    // VK_ERROR_PRESENT_TIMING_QUEUE_FULL_EXT.
    void clear_query_for_retry() noexcept;
    // Frames whose first pixel has gone out since the last call: `shown(id, ns)`; and the display's refresh when it
    // is first known or changes: `display(timing)`.
    void drain(const std::function<void(uint64_t, uint64_t)>& shown, const std::function<void(DisplayTiming)>& display);

    // Pure helpers exposed for unit testing queue-full, present-mode gating, and domain-time conversion without a
    // live swapchain.
    static bool should_query_stage(VkPresentModeKHR mode, uint32_t pending, uint32_t capacity) noexcept {
        return mode != VK_PRESENT_MODE_IMMEDIATE_KHR && mode != VK_PRESENT_MODE_MAILBOX_KHR && pending < capacity;
    }
    static uint64_t to_domain_time(VkTimeDomainKHR td, uint64_t mono_ns, int64_t offset_ns = 0) noexcept;

    // Whether a timed present on a fixed-refresh display asks for PRESENT_AT_NEAREST_REFRESH_CYCLE. Mesa's WSI takes
    // half a refresh off the target when it is set (wsi_common_wayland.c, wsi_common_x11.c; gamescope does the same),
    // and our targets already sit three quarters of a refresh before their slot (display_schedule.cpp), so on Mesa a
    // frame ready early went out a refresh before its slot. Mesa drivers get no flag; the others keep it.
    static constexpr bool snaps_to_nearest_refresh(VkDriverId driver) noexcept {
        switch (driver) {
        case VK_DRIVER_ID_MESA_RADV:
        case VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA:
        case VK_DRIVER_ID_MESA_LLVMPIPE:
        case VK_DRIVER_ID_MESA_TURNIP:
        case VK_DRIVER_ID_MESA_V3DV:
        case VK_DRIVER_ID_MESA_PANVK:
        case VK_DRIVER_ID_MESA_VENUS:
        case VK_DRIVER_ID_MESA_DOZEN:
        case VK_DRIVER_ID_MESA_NVK:
        case VK_DRIVER_ID_IMAGINATION_OPEN_SOURCE_MESA:
        case VK_DRIVER_ID_MESA_HONEYKRISP:
        case VK_DRIVER_ID_MESA_KOSMICKRISP:
        case VK_DRIVER_ID_MESA_GFXSTREAM:
            return false;
        default:
            return true;
        }
    }
    // The flags of a present: the nearest-refresh snap only on a paced present to a fixed-refresh display, and only
    // when the driver keeps it (above); VRR scans out at the exact target.
    static constexpr VkPresentTimingInfoFlagsEXT target_flags(bool pace_target, bool is_vrr,
                                                              bool nearest_refresh) noexcept {
        return (pace_target && !is_vrr && nearest_refresh)
                   ? VkPresentTimingInfoFlagsEXT(VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT)
                   : 0u;
    }
    // Set once from the device's driver (vk_device_create.cpp) before the first present.
    void set_nearest_refresh(bool on) noexcept { nearest_refresh_ = on; }
    bool nearest_refresh() const noexcept { return nearest_refresh_; }
    void configure_domain_for_test(VkTimeDomainKHR domain, int64_t offset_ns,
                                   VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR, bool is_vrr = false) noexcept {
        domain_ = domain;
        offset_ns_ = offset_ns;
        present_mode_ = mode;
        is_vrr_ = is_vrr;
        calibrated_ok_ = true;
    }

  private:
    bool query_time_domains();
    void calibrate();
    uint64_t to_domain_time(uint64_t mono_ns) const;
    uint64_t to_monotonic(VkTimeDomainKHR td, uint64_t engine_time) const;

    VkPhysicalDevicePresentTimingFeaturesEXT timing_features_{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
    VkPhysicalDevicePresentId2FeaturesKHR id_features_{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR};

    VkDevice device_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    PFN_vkSetSwapchainPresentTimingQueueSizeEXT set_queue_size_ = nullptr;
    PFN_vkGetSwapchainTimingPropertiesEXT timing_properties_ = nullptr;
    PFN_vkGetSwapchainTimeDomainPropertiesEXT time_domains_ = nullptr;
    PFN_vkGetPastPresentationTimingEXT past_timing_ = nullptr;
    PFN_vkGetCalibratedTimestampsKHR calibrated_ = nullptr;

    VkPresentStageFlagBitsEXT query_stage_ = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
    VkPresentModeKHR present_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    VkTimeDomainKHR host_domain_ = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
    VkTimeDomainKHR domain_ = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
    uint64_t domain_id_ = 0;
    uint64_t time_domains_counter_ = UINT64_MAX;
    int64_t offset_ns_ = 0; // engine time = monotonic + offset (for non-host ns domains)
    bool calibrated_ok_ = false;
    uint64_t properties_counter_ = UINT64_MAX;
    uint64_t presents_since_calibration_ = 0;
    uint64_t presents_since_attach_ = 0;
    uint32_t pending_reports_ = 0;
    bool is_vrr_ = false;
    bool nearest_refresh_ = true;
    bool last_queried_ = false;

    // Storage for chain(), valid until the next chain() call (single-owner gfx_present).
    uint64_t chain_id_ = 0;
    VkPresentTimingInfoEXT chain_info_{VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT};
    VkPresentTimingsInfoEXT chain_infos_{VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT};
    VkPresentId2KHR chain_ids_{VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR};

    std::vector<VkPastPresentationTimingEXT> past_;
    std::vector<VkPresentStageTimeEXT> stages_;
};

} // namespace host::gfx
