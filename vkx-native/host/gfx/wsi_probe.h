// Asks the driver for a plain swapchain on `surface` through a throwaway device, before the real device exists: a Mesa
// build whose direct Wayland swapchain is broken (RADV 26.3.2-arch3.2 refuses every one with
// VK_ERROR_OUT_OF_HOST_MEMORY) is caught here, while MESA_VK_WSI_DEBUG can still change it (vk_device_create.cpp).
#pragma once

#include <vulkan/vulkan.h>

namespace host::gfx {

// The result of vkCreateSwapchainKHR for a FIFO swapchain of the surface's first listed format, the surface's minimum
// image count (at least 2) and its current extent (clamped), made on a device with one queue of `family` and only
// VK_KHR_swapchain; both are destroyed before returning. A failure before the swapchain call is returned as it is.
// About 3 ms on an RX 9070 XT, so it runs at every start rather than trusting a saved verdict that a change of
// compositor or session would make wrong.
VkResult probe_direct_swapchain(VkPhysicalDevice phys, uint32_t family, VkSurfaceKHR surface) noexcept;

// Whether the probe runs: RADV only (the one driver seen refusing), only with a window, never over a player's own
// MESA_VK_WSI_DEBUG.
constexpr bool wsi_probe_applies(VkDriverId driver, bool has_surface, bool player_set_wsi_debug) noexcept {
    return driver == VK_DRIVER_ID_MESA_RADV && has_surface && !player_set_wsi_debug;
}
// Whether a probe result means the direct path is refused: any failure but a lost device (which says nothing about
// the swapchain; the real start reports it).
constexpr bool wsi_probe_refused(VkResult probed) noexcept {
    return probed != VK_SUCCESS && probed != VK_ERROR_DEVICE_LOST;
}

} // namespace host::gfx
