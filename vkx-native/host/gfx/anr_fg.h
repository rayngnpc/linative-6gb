#pragma once

#include <vulkan/vulkan.h>
#include <memory>
#include <string>

namespace host::gfx {
namespace radeon {
class Params;
}
using RunAnr = int (*)(void (*)(void*, const uintptr_t*), void*, void* (*)(const char*));

// Standalone Windows NGX feature. Share the image validation, frame metadata
// and bundle lifetime with the standalone Linux feature, not its NVX layer.
class AnrFg {
  public:
    virtual ~AnrFg() = default;
    virtual uint32_t create(VkCommandBuffer, radeon::Params&, void**) = 0;
    virtual uint32_t evaluate(VkCommandBuffer, void*, radeon::Params&) = 0;
    virtual void release(void*) = 0;
    uint32_t maximum = 0;
};
std::unique_ptr<AnrFg> start_anr(RunAnr, VkInstance, VkPhysicalDevice, VkDevice, std::string&);
} // namespace host::gfx
