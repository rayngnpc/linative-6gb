// probe_direct_swapchain (wsi_probe.h).

#include "gfx/wsi_probe.h"

#include <algorithm>
#include <vector>

namespace host::gfx {

VkResult probe_direct_swapchain(VkPhysicalDevice phys, uint32_t family, VkSurfaceKHR surface) noexcept {
    VkSurfaceCapabilitiesKHR caps{};
    if (const VkResult r = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps); r != VK_SUCCESS)
        return r;
    uint32_t nf = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &nf, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(nf);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &nf, formats.data());
    if (formats.empty())
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    const char* ext = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = &ext;
    VkDevice device = VK_NULL_HANDLE;
    if (const VkResult r = vkCreateDevice(phys, &dci, nullptr, &device); r != VK_SUCCESS)
        return r;
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX || extent.width == 0 || extent.height == 0)
        extent = {std::clamp(1280u, caps.minImageExtent.width, std::max(caps.minImageExtent.width, caps.maxImageExtent.width)),
                  std::clamp(720u, caps.minImageExtent.height, std::max(caps.minImageExtent.height, caps.maxImageExtent.height))};
    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface;
    sci.minImageCount = std::max(caps.minImageCount, 2u);
    if (caps.maxImageCount && sci.minImageCount > caps.maxImageCount)
        sci.minImageCount = caps.maxImageCount;
    sci.imageFormat = formats[0].format;
    sci.imageColorSpace = formats[0].colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR; // every surface supports FIFO
    sci.clipped = VK_TRUE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    const VkResult r = vkCreateSwapchainKHR(device, &sci, nullptr, &swapchain);
    if (swapchain)
        vkDestroySwapchainKHR(device, swapchain, nullptr);
    vkDestroyDevice(device, nullptr);
    return r;
}

} // namespace host::gfx
