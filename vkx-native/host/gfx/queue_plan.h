// Which queue families and how many queues vkx asks for, from the card's families: device creation
// (vk_device_create.cpp) and the hardware report (hardware_report.cpp) both use it.
#pragma once

#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

namespace host::gfx {

struct QueuePlan {
    uint32_t family = UINT32_MAX;          // the universal family (graphics + compute): the game's work, memory binds
    uint32_t compute_family = UINT32_MAX;  // a compute-only family for the async lanes, or none
    uint32_t transfer_family = UINT32_MAX; // a transfer-only family for memory copies (opt-in), or none
    uint32_t queue_count = 0;              // VkQueues the lanes spread over
    uint32_t family_queue_count = 0;       // queues the universal family offers
    uint32_t timestamp_bits = 0;           // the universal family's timestampValidBits
};

// The card vkx runs on: the first whose name contains `pick` (NATIV64_GPU, GFX_VK_DEVICE), else the first discrete
// GPU, that has a universal family (below).
inline bool device_wanted(const VkPhysicalDeviceProperties& p, const std::string& pick) noexcept {
    return !pick.empty() ? std::strstr(p.deviceName, pick.c_str()) != nullptr
                         : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
}

// A family vkx can run the game's work on: graphics and compute.
constexpr bool universal_family(const VkQueueFamilyProperties& f) noexcept {
    constexpr VkQueueFlags want = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    return (f.queueFlags & want) == want;
}

// The plan once universal family `u` is chosen. Async compute lanes run on a compute-only family when the device
// offers one with the same timestamp bits (one universal queue plus compute-family queues), else on extra queues of
// the universal family; the count is clamped to what the families offer and to `max_queues_cap`. Without a
// compute-only family and with >= 2 universal queues (llvmpipe), one universal queue stays free for the present
// queue. `requested` is requested_vk_queue_count(); `want_transfer` is DeviceConfig::transfer_queue_family.
inline QueuePlan plan_queues(const VkQueueFamilyProperties* qf, uint32_t nf, uint32_t u, uint32_t requested,
                             bool want_transfer, uint32_t max_queues_cap) noexcept {
    QueuePlan p;
    p.family = u;
    p.family_queue_count = qf[u].queueCount;
    p.timestamp_bits = qf[u].timestampValidBits;
    for (uint32_t j = 0; j < nf; ++j) {
        if ((qf[j].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != VK_QUEUE_COMPUTE_BIT ||
            !qf[j].timestampValidBits || qf[j].timestampValidBits != qf[u].timestampValidBits)
            continue;
        p.compute_family = j;
        break;
    }
    const uint32_t max_universal = (p.compute_family == UINT32_MAX && qf[u].queueCount >= 2u)
                                       ? std::min<uint32_t>(qf[u].queueCount - 1u, max_queues_cap)
                                       : std::min<uint32_t>(qf[u].queueCount, max_queues_cap);
    const uint32_t max_queues = p.compute_family != UINT32_MAX
                                    ? 1u + std::min(max_queues_cap - 1u, qf[p.compute_family].queueCount)
                                    : max_universal;
    p.queue_count = std::clamp<uint32_t>(requested, 1u, max_queues);
    if (p.queue_count == 1)
        p.compute_family = UINT32_MAX;
    if (want_transfer) {
        for (uint32_t j = 0; j < nf; ++j) {
            const VkQueueFlags mask = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
            if ((qf[j].queueFlags & mask) != VK_QUEUE_TRANSFER_BIT)
                continue;
            if (!qf[j].timestampValidBits || qf[j].timestampValidBits != qf[u].timestampValidBits)
                continue;
            p.transfer_family = j;
            break;
        }
    }
    return p;
}

} // namespace host::gfx
