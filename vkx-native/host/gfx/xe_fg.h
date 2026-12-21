#pragma once
#include "gfx/ngx_dlss.h"

namespace host::gfx {
// Model execution produces an immutable list of GPU commands. All Vulkan
// work is recorded in the existing q0 command buffer and retired with FgBundle.
class XeFg {
    struct State;
    std::unique_ptr<State> state_;
    XeFg();

  public:
    ~XeFg();
    static bool installed();
    static std::shared_ptr<XeFg> create(VkPhysicalDevice, VkDevice, uint32_t, uint32_t, uint32_t, uint32_t, VkFormat,
                                        VkFormat);
    bool record(VkCommandBuffer, const DlssFgEvalParams &, std::string &);
};
} // namespace host::gfx
