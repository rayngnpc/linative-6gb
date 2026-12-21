// Memory type choice for vkx's buffers: only types the buffer's requirements allow.
//
// Public issue 30 (RTX 3090, NVIDIA 595.45.04): the ReBAR type was picked by property flags alone. On
// that driver the first DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT type is not in a buffer's
// memoryTypeBits, so the frame arena's first placement stopped the game ("memtype_incompatible").
//
// That first fix picked the same type on the 3090 (type 5, the card's only ReBAR type), and the game still
// stopped. The frame arena's buffer is the one buffer vkx creates exportable (OPAQUE_FD, for its second CPU
// mapping), and the spec lets memoryTypeBits differ by external handle type. On 595.45 the exportable
// buffer does not allow type 5; on 620 it does. The arena's types now come from the exportable mask, and
// with no exportable ReBAR type the arena goes to cached system memory, as on small-BAR hosts.

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace host::gfx::memory {

// The first memory type in `allowed` (a memoryTypeBits mask) that has every flag in `want` and none in
// `forbid`. Types without any flag in `avoid` come first; with none of those, the first that has them.
// UINT32_MAX when nothing fits.
inline uint32_t pick_memory_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t allowed,
                                 VkMemoryPropertyFlags want, VkMemoryPropertyFlags forbid = 0,
                                 VkMemoryPropertyFlags avoid = 0) {
    uint32_t second = UINT32_MAX;
    for (uint32_t t = 0; t < props.memoryTypeCount && t < 32; ++t) {
        if (!(allowed & (1u << t)))
            continue;
        const VkMemoryPropertyFlags f = props.memoryTypes[t].propertyFlags;
        if ((f & want) != want || (f & forbid))
            continue;
        if (!(f & avoid))
            return t;
        if (second == UINT32_MAX)
            second = t;
    }
    return second;
}

// Memory types for the frame arena, whose buffer is exportable (OPAQUE_FD) for its twin CPU mapping.
// `buffer_bits` is a plain buffer's memoryTypeBits, `export_bits` an exportable one's (same usage).
struct TwinTypes {
    uint32_t rebar = UINT32_MAX;  // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT, uncached preferred
    uint32_t sysmem = UINT32_MAX; // HOST_VISIBLE | HOST_COHERENT, !DEVICE_LOCAL, cached preferred
};

inline TwinTypes pick_twin_types(const VkPhysicalDeviceMemoryProperties& props, uint32_t buffer_bits,
                                 uint32_t export_bits) {
    constexpr VkMemoryPropertyFlags DL = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags HV = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    constexpr VkMemoryPropertyFlags HC = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags CA = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const uint32_t allowed = buffer_bits & export_bits;
    TwinTypes t;
    t.rebar = pick_memory_type(props, allowed, DL | HV | HC, 0, CA);
    t.sysmem = pick_memory_type(props, allowed, HV | HC | CA, DL);
    if (t.sysmem == UINT32_MAX)
        t.sysmem = pick_memory_type(props, allowed, HV | HC, DL);
    return t;
}

// Where the frame arena goes. Small-BAR hosts keep it in system memory; otherwise ReBAR when an exportable
// ReBAR type exists, else system memory. `type` is UINT32_MAX when neither is exportable.
struct FrameArenaPlan {
    bool sysmem = false;
    uint32_t type = UINT32_MAX;
};

inline FrameArenaPlan plan_frame_arena(const TwinTypes& t, bool small_bar_host) {
    if (!small_bar_host && t.rebar != UINT32_MAX)
        return {false, t.rebar};
    return {true, t.sysmem};
}

// A device whose memory is the system's (integrated GPUs, llvmpipe): every device-local heap has a host-cached type,
// or the device says it is integrated or a CPU.
inline bool is_unified_memory_device(const VkPhysicalDeviceProperties& props, const VkPhysicalDeviceMemoryProperties& mp) {
    bool all_dev_heaps_host_cached = true;
    for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
        if (!(mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))
            continue;
        bool has_cached = false;
        for (uint32_t t = 0; t < mp.memoryTypeCount; ++t) {
            if (mp.memoryTypes[t].heapIndex != h)
                continue;
            const auto f = mp.memoryTypes[t].propertyFlags;
            if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
                (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
                has_cached = true;
        }
        if (!has_cached)
            all_dev_heaps_host_cached = false;
    }
    // RADV APUs expose a DEVICE_LOCAL heap without HOST_CACHED even though it shares system DDR5 with GTT,
    // so treat INTEGRATED_GPU and CPU devices as unified alongside true unified heap flags (llvmpipe, Apple/Intel).
    return all_dev_heaps_host_cached || props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
           props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
}

} // namespace host::gfx::memory
