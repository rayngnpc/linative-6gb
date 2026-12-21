#include "gfx/fg_cut_hold.h"

#include <cstdlib>
#include <cstring>

namespace host::gfx {
namespace {
constexpr uint32_t shader[] = {
#include "fg_cut_hold_comp.inc"
};

void all_commands(VkCommandBuffer cmd) {
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = memory.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    memory.srcAccessMask = memory.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(cmd, &dep);
}
} // namespace

bool FgCutHold::wanted() {
    const char* v = std::getenv("GFX_FG_CUT_HOLD");
    return !v || std::strcmp(v, "0") != 0;
}

FgCutHold::~FgCutHold() {
    if (pipeline_)
        vkDestroyPipeline(device_, pipeline_, nullptr);
    if (layout_)
        vkDestroyPipelineLayout(device_, layout_, nullptr);
    if (set_)
        vkDestroyDescriptorSetLayout(device_, set_, nullptr);
    if (buffer_)
        vkDestroyBuffer(device_, buffer_, nullptr);
    if (memory_)
        vkFreeMemory(device_, memory_, nullptr);
}

std::unique_ptr<FgCutHold> FgCutHold::create(VkDevice device, VkPhysicalDevice physical) {
    if (!device || !physical)
        return {};
    std::unique_ptr<FgCutHold> c(new FgCutHold);
    c->device_ = device;
    // The generator writes the word with a transfer or a shader, so the buffer allows both; the pass reads it as a
    // uniform.
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kWordBytes;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device, &bi, nullptr, &c->buffer_) != VK_SUCCESS)
        return {};
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device, c->buffer_, &req);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physical, &mp);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            type = i;
    for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; ++i)
        if (req.memoryTypeBits & (1u << i))
            type = i;
    if (type == UINT32_MAX)
        return {};
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (vkAllocateMemory(device, &ai, nullptr, &c->memory_) != VK_SUCCESS ||
        vkBindBufferMemory(device, c->buffer_, c->memory_, 0) != VK_SUCCESS)
        return {};
    c->resource_.buffer = c->buffer_;
    c->resource_.bytes = kWordBytes;

    const VkDescriptorSetLayoutBinding bindings[]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo ds{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ds.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    ds.bindingCount = 3;
    ds.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device, &ds, nullptr, &c->set_) != VK_SUCCESS)
        return {};
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Rects)};
    VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &c->set_;
    layout.pushConstantRangeCount = 1;
    layout.pPushConstantRanges = &range;
    if (vkCreatePipelineLayout(device, &layout, nullptr, &c->layout_) != VK_SUCCESS)
        return {};
    VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module.codeSize = sizeof(shader);
    module.pCode = shader;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.layout = c->layout_;
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.pName = "main";
    if (vkCreateShaderModule(device, &module, nullptr, &ci.stage.module) != VK_SUCCESS)
        return {};
    const VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &c->pipeline_);
    vkDestroyShaderModule(device, ci.stage.module, nullptr);
    return r == VK_SUCCESS ? std::move(c) : nullptr;
}

void FgCutHold::clear(VkCommandBuffer cmd) const {
    vkCmdFillBuffer(cmd, buffer_, 0, kWordBytes, 0);
    all_commands(cmd);
}

void FgCutHold::record(VkCommandBuffer cmd, VkImageView real, VkImageView generated, const Rects& rects) const {
    if (!real || !generated || rects.w <= 0 || rects.h <= 0)
        return;
    const VkDescriptorBufferInfo word{buffer_, 0, kWordBytes};
    const VkDescriptorImageInfo images[]{{VK_NULL_HANDLE, real, VK_IMAGE_LAYOUT_GENERAL},
                                         {VK_NULL_HANDLE, generated, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet writes[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].pBufferInfo = &word;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[1].pImageInfo = &images[0];
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &images[1];
    all_commands(cmd);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 3, writes);
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Rects), &rects);
    vkCmdDispatch(cmd, (uint32_t(rects.w) + 7) / 8, (uint32_t(rects.h) + 7) / 8, 1);
    all_commands(cmd);
}

} // namespace host::gfx
