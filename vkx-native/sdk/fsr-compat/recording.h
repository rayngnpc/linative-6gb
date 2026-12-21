#pragma once
#include <vulkan/vulkan.h>

// The first four leases partition AMD's existing sets and mapped UBO. An
// overflow lease has its own pool and a suballocation in HostList scratch.
struct FsrSlot {
    uint32_t index;
    VkDescriptorPool pool;
    VkBuffer buffer;
    VkDeviceSize offset, size;
    void* mapped;
};
static_assert(sizeof(FsrSlot) == 48);
struct FsrRecording {
    const FsrSlot& slot;
    VkDeviceSize cursor = 0;
    uint32_t uses[FFX_MAX_PASS_COUNT]{};
};
inline thread_local FsrRecording* fsrRecording = nullptr;
