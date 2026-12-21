#pragma once

// Resolver for the Win64 compute SDKs, not for the title or NGX. Returns a Win64
// entry point or nullptr. The caller must never substitute a native driver pointer.
extern "C" void* vkx_sdk_vulkan_import(const char* name);

#include <vulkan/vulkan.h>
#include <mutex>
namespace host::gfx {
void* anr_proc(const char* name);
void clear_anr_objects(VkDevice device);
// Without a lock, the caller must own the queue exclusively (standalone tests).
class SdkInitQueue {
    VkQueue previous_;
    std::mutex* previous_lock_;
  public:
    explicit SdkInitQueue(VkQueue queue, std::mutex* lock = nullptr);
    SdkInitQueue(const SdkInitQueue&) = delete;
    SdkInitQueue& operator=(const SdkInitQueue&) = delete;
    ~SdkInitQueue();
};
} // namespace host::gfx
