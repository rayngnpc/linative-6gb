// Included after the private backend types in the staged FidelityFX Vulkan TU.
#include "recording.h"

static FfxErrorCode recordingSet(BackendContext_VK& ctx, BackendContext_VK::PipelineLayout& layout,
                                 VkDescriptorSet& set) {
    auto& frame = *fsrRecording;
    if (!frame.slot.pool) {
        const auto pass = &layout - ctx.pPipelineLayouts;
        auto use = frame.uses[pass]++;
        if (use >= MAX_PIPELINE_USAGE_PER_FRAME || frame.slot.index >= FFX_MAX_QUEUED_FRAMES)
            return FFX_ERROR_INSUFFICIENT_MEMORY;
        set = layout.descriptorSets[frame.slot.index * MAX_PIPELINE_USAGE_PER_FRAME + use];
        return FFX_OK;
    }
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = frame.slot.pool;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &layout.descriptorSetLayout;
    return ctx.vkFunctionTable.vkAllocateDescriptorSets(ctx.device, &alloc, &set) == VK_SUCCESS
               ? FFX_OK : FFX_ERROR_BACKEND_API_ERROR;
}

static FfxErrorCode recordingConstants(BackendContext_VK& ctx, const void* src, uint32_t bytes,
                                       FfxApiConstantBufferAllocation& allocation) {
    auto& frame = *fsrRecording;
    const auto& slot = frame.slot;
    // Vulkan minUniformBufferOffsetAlignment is at most 256. HostList scratch
    // and each partition of the backend's coherent allocation start aligned.
    VkDeviceSize size = slot.pool ? slot.size : ctx.uniformBufferSize / FFX_MAX_QUEUED_FRAMES;
    VkDeviceSize base = slot.pool ? slot.offset : slot.index * size;
    if ((base & 255) || frame.cursor + bytes > size) return FFX_ERROR_INSUFFICIENT_MEMORY;
    auto mapped = slot.pool ? static_cast<uint8_t*>(slot.mapped) : static_cast<uint8_t*>(ctx.uniformBufferMem) + base;
    memcpy(mapped + frame.cursor, src, bytes);
    allocation.resource.resource = slot.pool ? slot.buffer : ctx.uniformBuffer;
    allocation.handle = base + frame.cursor;
    frame.cursor += FFX_ALIGN_UP(bytes, 256);
    return FFX_OK;
}
