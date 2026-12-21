#include "interface_plane_draw.h"

#include <algorithm>
#include <cstring>

#include "diag/diag.h"
#include "gfx/vk_backend.h"

namespace host::gfx {
namespace {

constexpr uint32_t kVert[] = {
#include "interface_plane_vert.inc"
};
constexpr uint32_t kFrag[] = {
#include "interface_plane_frag.inc"
};

struct Push {
    float area[4]; // clip space
    float uv[4];
    float tap[2];
    uint32_t encoding;
    float white;
    uint32_t generating;
};
static_assert(sizeof(Push) == 52);

VkImageMemoryBarrier2 barrier(VkImage image, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 src_stage,
                              VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = src_stage;
    b.srcAccessMask = src_access;
    b.dstStageMask = dst_stage;
    b.dstAccessMask = dst_access;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return b;
}

void apply(VkCommandBuffer cmd, const VkImageMemoryBarrier2* b, uint32_t count) {
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = count;
    dep.pImageMemoryBarriers = b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

void InterfacePlaneDraw::skipped(Skip reason, uint32_t format, uint32_t usage, const char* text) {
    constexpr const char* names[] = {"uninitialized", "empty_destination", "not_sampled", "no_view", "no_unorm_view",
                                     "pipeline", "target_view"};
    const uint32_t bit = uint32_t(reason);
    if (said_ & (1u << bit))
        return;
    said_ |= 1u << bit;
    char quoted[256];
    DIAG_ALWAYS(gpu_interface_plane_skipped, "reason=%s format=%u usage=0x%x text=%s", names[bit], format, usage,
                diag::quote(quoted, sizeof quoted, text));
}

VkImageView InterfacePlaneDraw::source_view(VkDeviceContext& ctx, Image& image, bool has_area) {
    if (!image.initialized.load(std::memory_order_acquire)) {
        skipped(Skip::Uninitialized, image.format, image.usage);
        return VK_NULL_HANDLE;
    }
    if (!has_area) {
        skipped(Skip::EmptyDestination, image.format, image.usage);
        return VK_NULL_HANDLE;
    }
    // Stock: DXGI 28 (RGBA8 UNORM), set at 0x145eb1d26 and read at 0x145eb2622. With an sRGB resource
    // the same encoded samples must reach the shader: unpremultiply before decoding, not afterwards.
    ViewKey key;
    key.format = unorm_view_format(image.format);
    constexpr auto required = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if (!(image.usage & VK_IMAGE_USAGE_SAMPLED_BIT) || (ctx.format_features(key.format) & required) != required) {
        skipped(Skip::NotSampled, image.format, image.usage, "requires sampled usage and linear filtering");
        return VK_NULL_HANDLE;
    }
    std::string why;
    ImageView* v = ctx.get_view(&image, key, why);
    const VkImageView view = v ? ctx.ensure_image_view(v, &why) : VK_NULL_HANDLE;
    if (!view)
        skipped(key.format == image.format ? Skip::NoView : Skip::NoUnorm, image.format, image.usage, why.c_str());
    return view;
}

void InterfacePlaneDraw::note(uint32_t width, uint32_t height, uint32_t format, uint32_t colour_space,
                              const int32_t src[4], const VkRect2D& area, uint32_t target_w, uint32_t target_h) {
    const uint32_t now[10] = {width,
                              height,
                              format,
                              colour_space,
                              uint32_t(src[0]) ^ (uint32_t(src[1]) << 16) ^ (uint32_t(src[2]) << 8) ^
                                  (uint32_t(src[3]) << 24),
                              uint32_t(area.offset.x),
                              uint32_t(area.offset.y),
                              area.extent.width,
                              area.extent.height,
                              target_w ^ (target_h << 16)};
    if (std::memcmp(now, noted_, sizeof now) == 0)
        return;
    std::memcpy(noted_, now, sizeof now);
    DIAG(gpu_interface_plane, "size=%ux%u format=%u colour_space=0x%x src=%d,%d,%d,%d dst=%d,%d,%ux%u target=%ux%u",
         width, height, format, colour_space, src[0], src[1], src[2], src[3], area.offset.x, area.offset.y,
         area.extent.width, area.extent.height, target_w, target_h);
}

void InterfacePlaneDraw::fail(const char* operation, int code) {
    DIAG(gpu_vk_error, "operation=%s code=%d", operation, code);
    skipped(Skip::Pipeline, 0, 0, operation);
}

bool InterfacePlaneDraw::create_layout(VkDeviceContext& ctx) {
    if (layout_failed_)
        return false;
    if (layout_)
        return true;
    const VkDevice dev = ctx.device();
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.0f;
    VkResult r = vkCreateSampler(dev, &si, nullptr, &sampler_);
    if (r == VK_SUCCESS) {
        const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                                   VK_SHADER_STAGE_FRAGMENT_BIT, &sampler_};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
        dl.bindingCount = 1;
        dl.pBindings = &binding;
        r = vkCreateDescriptorSetLayout(dev, &dl, nullptr, &set_layout_);
    }
    if (r == VK_SUCCESS) {
        const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        r = vkCreatePipelineLayout(dev, &pl, nullptr, &layout_);
    }
    if (r != VK_SUCCESS) {
        layout_failed_ = true;
        fail("interface_plane_layout", int(r));
    }
    return r == VK_SUCCESS;
}

VkPipeline InterfacePlaneDraw::pipeline(VkDeviceContext& ctx, VkFormat format) {
    for (const auto& [f, p] : pipelines_)
        if (f == format)
            return p;
    if (!create_layout(ctx))
        return VK_NULL_HANDLE;
    const VkDevice dev = ctx.device();
    VkShaderModule modules[2] = {};
    const std::pair<const uint32_t*, size_t> code[2] = {{kVert, sizeof kVert}, {kFrag, sizeof kFrag}};
    VkResult r = VK_SUCCESS;
    for (int i = 0; i < 2 && r == VK_SUCCESS; ++i) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = code[i].second;
        mi.pCode = code[i].first;
        r = vkCreateShaderModule(dev, &mi, nullptr, &modules[i]);
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (r == VK_SUCCESS) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = modules[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = modules[1];
        stages[0].pName = stages[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        // Its colours already weighted by its alpha, over the picture; the picture's own alpha is left alone.
        VkPipelineColorBlendAttachmentState blend{};
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend.colorBlendOp = VK_BLEND_OP_ADD;
        blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend.alphaBlendOp = VK_BLEND_OP_ADD;
        blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
        VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        cb.attachmentCount = 1;
        cb.pAttachments = &blend;
        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dsi.dynamicStateCount = 2;
        dsi.pDynamicStates = dyn;
        VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &format;
        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.pVertexInputState = &vi;
        ci.pInputAssemblyState = &ia;
        ci.pViewportState = &vp;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pColorBlendState = &cb;
        ci.pDynamicState = &dsi;
        ci.layout = layout_;
        r = vkCreateGraphicsPipelines(dev, ctx.pipeline_cache(), 1, &ci, nullptr, &pipe);
    }
    for (VkShaderModule m : modules)
        if (m)
            vkDestroyShaderModule(dev, m, nullptr);
    if (r != VK_SUCCESS) {
        fail("interface_plane_pipeline", int(r));
        // Do not poison other ring formats (e.g. after an HDR toggle).
        pipe = VK_NULL_HANDLE;
    }
    pipelines_.emplace_back(format, pipe);
    return pipe;
}

bool InterfacePlaneDraw::record(VkDeviceContext& ctx, VkCommandBuffer cmd, const PerfHudTarget& target,
                                VkImageView target_view, VkImageLayout from, VkPipelineStageFlags2 from_stage,
                                VkAccessFlags2 from_access, const InterfacePlane& plane) {
    VkRect2D area = plane.area;
    const bool placed = area.offset.x >= 0 && area.offset.y >= 0 && uint32_t(area.offset.x) < target.width &&
                        uint32_t(area.offset.y) < target.height && area.extent.width > 0 && area.extent.height > 0;
    if (placed) {
        area.extent.width = std::min(area.extent.width, target.width - uint32_t(area.offset.x));
        area.extent.height = std::min(area.extent.height, target.height - uint32_t(area.offset.y));
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    if (!placed)
        skipped(Skip::EmptyDestination, target.format, 0);
    else if (!target_view)
        skipped(Skip::TargetView, target.format, 0, "no colour view of the output ring image");
    else if (!plane.view)
        skipped(Skip::NoView, 0, 0);
    else {
        pipe = pipeline(ctx, target.format);
        if (!pipe)
            skipped(Skip::Pipeline, target.format, 0, "no interface pipeline for the output ring");
    }
    if (!pipe) {
        if (from != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            const VkImageMemoryBarrier2 to_transfer =
                barrier(target.image, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, from_stage, from_access,
                        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            apply(cmd, &to_transfer, 1);
        }
        return false;
    }

    // The title wrote its plane before presenting it; the picture is under it.
    const VkImageMemoryBarrier2 pre[2] = {
        barrier(plane.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
        barrier(target.image, from, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, from_stage, from_access,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
    };
    apply(cmd, pre, 2);
    VkRenderingAttachmentInfo colour{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    colour.imageView = target_view;
    colour.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colour.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    colour.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = area;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &colour;
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    const VkViewport viewport{0.0f, 0.0f, float(target.width), float(target.height), 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &area);
    Push push{};
    const float x0 = float(plane.area.offset.x), y0 = float(plane.area.offset.y);
    const float w = float(plane.area.extent.width), h = float(plane.area.extent.height);
    push.area[0] = x0 * 2.0f / float(target.width) - 1.0f;
    push.area[1] = y0 * 2.0f / float(target.height) - 1.0f;
    push.area[2] = (x0 + w) * 2.0f / float(target.width) - 1.0f;
    push.area[3] = (y0 + h) * 2.0f / float(target.height) - 1.0f;
    std::memcpy(push.uv, plane.uv, sizeof push.uv);
    // A target pixel in the plane's uv; tapped around only where that covers more than a texel (it is shrunk).
    const float pixel_u = (plane.uv[2] - plane.uv[0]) / w, pixel_v = (plane.uv[3] - plane.uv[1]) / h;
    const bool shrunk = pixel_u * float(plane.width) > 1.001f || pixel_v * float(plane.height) > 1.001f;
    push.tap[0] = shrunk ? 0.25f * pixel_u : 0.0f;
    push.tap[1] = shrunk ? 0.25f * pixel_v : 0.0f;
    push.encoding = uint32_t(target.encoding);
    push.white = target.white;
    push.generating = plane.generating;
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
    const VkDescriptorImageInfo image{VK_NULL_HANDLE, plane.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &image;
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &write);
    vkCmdDraw(cmd, 4, 1, 0, 0);
    vkCmdEndRendering(cmd);
    const VkImageMemoryBarrier2 post =
        barrier(target.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    apply(cmd, &post, 1);
    return true;
}

void InterfacePlaneDraw::destroy(VkDeviceContext& ctx) {
    const VkDevice dev = ctx.device();
    for (const auto& [format, p] : pipelines_)
        if (p)
            vkDestroyPipeline(dev, p, nullptr);
    pipelines_.clear();
    layout_failed_ = false;
    if (layout_)
        vkDestroyPipelineLayout(dev, layout_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    if (sampler_)
        vkDestroySampler(dev, sampler_, nullptr);
    layout_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
}

} // namespace host::gfx
