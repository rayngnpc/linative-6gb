// Pure rules of the command-list translator's barriers, kept apart so tests can check them without a device.
#pragma once

#include <cstdint>
#include <vulkan/vulkan_core.h>

namespace host::gfx::xlat_detail {

// Every shader stage a dependency's second scope can name.
constexpr VkPipelineStageFlags2 kAnyShaderStages =
    VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
    VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;

// The destination access of a dependency. Shaders read descriptors through the descriptor heaps (VK_EXT_descriptor_heap,
// which vkx requires), and the shader access bits do not cover those reads: without the heap bits textures flicker on
// an RTX 5080. So a dependency whose second scope holds a shader stage also names the two heap reads.
constexpr VkAccessFlags2 with_heap_reads(VkPipelineStageFlags2 dst_stages, VkAccessFlags2 dst_access) noexcept {
    if ((dst_stages & kAnyShaderStages) == 0)
        return dst_access;
    return dst_access | VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT | VK_ACCESS_2_SAMPLER_HEAP_READ_BIT_EXT;
}

// The D3D12 values discard_needs_zero_fill reads.
constexpr uint32_t kDxgiR11G11B10Float = 26u;         // DXGI_FORMAT_R11G11B10_FLOAT
constexpr uint32_t kBarrierAccessUnordered = 0x10u;   // D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
constexpr uint32_t kBarrierSyncSplit = 0x80000000u;   // D3D12_BARRIER_SYNC_SPLIT

// What discard_needs_zero_fill reads of an image barrier and its image.
struct DiscardTarget {
    uint32_t aux = 0; // CmdImageBarrier::aux: bit 0 enhanced, bit 1 DISCARD
    uint32_t access_after = 0, sync_before = 0, sync_after = 0;
    bool aliased = false; // Image::has_aliased_backing()
    uint32_t dxgi_format = 0;
    VkImageType type = VK_IMAGE_TYPE_2D;
    uint32_t mips = 1, layers = 1, samples = 1;
    VkImageUsageFlags usage = 0;
};

// Whether a discard hands this image zeros instead of undefined contents. The title discards a 2D R11G11B10 target
// that shares memory with other images, writes only some of its texels as a UAV, then samples all of them; the others
// hold whatever the memory's previous image left (coloured edges along water). Only that narrow case: an enhanced,
// non-split DISCARD to unordered access of a single-mip, single-layer, single-sample image vkx can clear.
constexpr bool discard_needs_zero_fill(const DiscardTarget& t) noexcept {
    constexpr VkImageUsageFlags kUsage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return (t.aux & 3u) == 3u && (t.access_after & kBarrierAccessUnordered) != 0u &&
           ((t.sync_before | t.sync_after) & kBarrierSyncSplit) == 0u && t.aliased &&
           t.dxgi_format == kDxgiR11G11B10Float && t.type == VK_IMAGE_TYPE_2D && t.mips == 1u && t.layers == 1u &&
           t.samples == 1u && (t.usage & kUsage) == kUsage;
}

} // namespace host::gfx::xlat_detail
