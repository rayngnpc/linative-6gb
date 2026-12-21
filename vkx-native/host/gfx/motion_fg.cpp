#include "gfx/motion_fg.h"
#include <cmath>

namespace host::gfx {
namespace {
constexpr uint32_t shader[] = {
#include "motion_fg_comp.inc"
};
struct Params {
    uint32_t x, y, w, h, rw, rh, mw, mh;
    float dx, dy;
    uint32_t reset, inverted;
};
static_assert(sizeof(Params) == 48);
} // namespace

MotionFg::~MotionFg() {
    if (pipeline_)
        vkDestroyPipeline(device_, pipeline_, nullptr);
    if (layout_)
        vkDestroyPipelineLayout(device_, layout_, nullptr);
    if (descriptors_)
        vkDestroyDescriptorSetLayout(device_, descriptors_, nullptr);
}

std::shared_ptr<MotionFg> MotionFg::create(VkDevice device) {
    auto result = std::make_shared<MotionFg>();
    result->device_ = device;
    VkDescriptorSetLayoutBinding bindings[7]{};
    for (unsigned i = 0; i < 7; ++i)
        bindings[i] = {i, i < 5 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ds.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    ds.bindingCount = 7;
    ds.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device, &ds, nullptr, &result->descriptors_) != VK_SUCCESS)
        return {};
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &result->descriptors_;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(device, &layout, nullptr, &result->layout_) != VK_SUCCESS)
        return {};
    VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module.codeSize = sizeof(shader);
    module.pCode = shader;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = result->layout_;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.pName = "main";
    if (vkCreateShaderModule(device, &module, nullptr, &ci.stage.module) != VK_SUCCESS)
        return {};
    VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &result->pipeline_);
    vkDestroyShaderModule(device, ci.stage.module, nullptr);
    return r == VK_SUCCESS ? result : nullptr;
}

bool MotionFg::record(VkCommandBuffer cmd, const DlssFgEvalParams& p, const DlssImageResource history[2],
                      std::string& error) {
    const auto& b = p.backbuffer;
    const bool scene = p.hudless.valid();
    const auto& color = scene ? p.hudless : b;
    const auto& dst = p.output_interpolated;
    const auto fits = [&](const DlssImageResource& r) {
        return r.valid() && r.width == b.width && r.height == b.height && r.format == b.format;
    };
    Params pc{p.backbuffer_subrect_x,
              p.backbuffer_subrect_y,
              p.backbuffer_subrect_w ? p.backbuffer_subrect_w : b.width,
              p.backbuffer_subrect_h ? p.backbuffer_subrect_h : b.height,
              p.depth_subrect_w,
              p.depth_subrect_h,
              p.mv_subrect_w,
              p.mv_subrect_h};
    if (!fits(b) || !fits(color) || !fits(dst) || !dst.read_write || !fits(history[0]) || !fits(history[1]) ||
        !p.depth.valid() || !p.motion_vectors.valid() || !pc.rw || !pc.rh || !pc.mw || !pc.mh ||
        pc.rw > p.depth.width || pc.rh > p.depth.height || pc.mw > p.motion_vectors.width ||
        pc.mh > p.motion_vectors.height || pc.w > b.width || pc.h > b.height || pc.x > b.width - pc.w ||
        pc.y > b.height - pc.h || !std::isfinite(p.mv_scale_x) || !std::isfinite(p.mv_scale_y)) {
        error = "motion interpolation: invalid image, rectangle or velocity scale";
        return false;
    }
    pc.dx = p.mv_scale_x * float(pc.w) / float(pc.mw);
    pc.dy = p.mv_scale_y * float(pc.h) / float(pc.mh);
    pc.reset = p.reset || !frame_ || p.backbuffer_frame_id != frame_ + 1 || had_scene_ != scene;
    pc.inverted = p.depth_inverted;
    const VkImageView views[]{history[previous_].view,    color.view,   b.view,
                              p.motion_vectors.view,      p.depth.view, dst.view,
                              history[1 - previous_].view};
    VkDescriptorImageInfo images[7]{};
    VkWriteDescriptorSet writes[7]{};
    for (unsigned i = 0; i < 7; ++i) {
        images[i] = {VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_GENERAL};
        auto& w = writes[i];
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstBinding = i;
        w.descriptorCount = 1;
        w.descriptorType = i < 5 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &images[i];
    }
    // All resources stay in GENERAL. Reuse the two history images only in q0 submit order.
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    memory.srcAccessMask = memory.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 7, writes);
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (b.width + 7) / 8, (b.height + 7) / 8, 1);
    vkCmdPipelineBarrier2(cmd, &dep);
    previous_ = 1 - previous_;
    frame_ = p.backbuffer_frame_id;
    had_scene_ = scene;
    return true;
}
} // namespace host::gfx
