#pragma once
#include "gfx/ngx_dlss.h"
#include <memory>

namespace host::gfx {
// One instance per FG bundle. Only the q0 producer updates the history index.
class MotionFg {
    VkDevice device_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptors_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    uint32_t previous_ = 0;
    uint64_t frame_ = 0;
    bool had_scene_ = false;

  public:
    ~MotionFg();
    static std::shared_ptr<MotionFg> create(VkDevice device);
    bool record(VkCommandBuffer cmd, const DlssFgEvalParams& p, const DlssImageResource history[2], std::string& error);
};
} // namespace host::gfx
