#include "perf_hud_draw.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "diag/diag.h"
#include "gfx/vk_backend.h"

namespace host::gfx {
namespace {

constexpr uint32_t kVert[] = {
#include "perf_hud_vert.inc"
};
constexpr uint32_t kFrag[] = {
#include "perf_hud_frag.inc"
};

struct Push {
    float to_clip[2];
    uint32_t encoding;
    float white;
};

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

void apply(VkCommandBuffer cmd, const VkImageMemoryBarrier2& b) {
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

PerfHudTarget perf_hud_target(VkImage image, VkFormat format, VkColorSpaceKHR colour_space, uint32_t width,
                              uint32_t height, float paper_white_nits) {
    PerfHudTarget t;
    t.image = image;
    t.format = format;
    t.width = width;
    t.height = height;
    const float paper = std::clamp(paper_white_nits, 80.0f, 500.0f);
    if (colour_space == VK_COLOR_SPACE_HDR10_ST2084_EXT) {
        t.encoding = PerfHudEncoding::Pq;
        t.white = paper / 10000.0f;
    } else if (colour_space == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) {
        t.encoding = PerfHudEncoding::Linear;
        t.white = paper / 80.0f; // scRGB: 1.0 is 80 nits
    } else if (format == VK_FORMAT_B8G8R8A8_SRGB || format == VK_FORMAT_R8G8B8A8_SRGB) {
        t.encoding = PerfHudEncoding::Linear; // the format encodes what is written to it
    }
    return t;
}

void PerfHudDraw::fail(const char* operation, int code) {
    if (!failed_)
        DIAG(gpu_vk_error, "operation=%s code=%d", operation, code);
    failed_ = true;
}

bool PerfHudDraw::ensure(VkDeviceContext& ctx, Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage) {
    if (b.size >= bytes)
        return true;
    const VkDevice dev = ctx.device();
    if (b.buffer) {
        vkDestroyBuffer(dev, b.buffer, nullptr);
        vkFreeMemory(dev, b.memory, nullptr);
        b = {};
    }
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = std::max<VkDeviceSize>(bytes, 64 * 1024);
    bi.usage = usage;
    VkResult r = vkCreateBuffer(dev, &bi, nullptr, &b.buffer);
    if (r == VK_SUCCESS) {
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, b.buffer, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.find_memory_type_public(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        r = ai.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT
                                             : vkAllocateMemory(dev, &ai, nullptr, &b.memory);
        if (r == VK_SUCCESS)
            r = vkBindBufferMemory(dev, b.buffer, b.memory, 0);
        if (r == VK_SUCCESS)
            r = vkMapMemory(dev, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped);
    }
    if (r != VK_SUCCESS) {
        if (b.memory)
            vkFreeMemory(dev, b.memory, nullptr);
        if (b.buffer)
            vkDestroyBuffer(dev, b.buffer, nullptr);
        b = {};
        fail("perf_hud_buffer", int(r));
        return false;
    }
    b.size = bi.size;
    return true;
}

bool PerfHudDraw::create_layout(VkDeviceContext& ctx) {
    if (layout_)
        return true;
    // The atlas, and the host's picture.
    const VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    dl.bindingCount = 2;
    dl.pBindings = bindings;
    VkResult r = vkCreateDescriptorSetLayout(ctx.device(), &dl, nullptr, &set_layout_);
    if (r == VK_SUCCESS) {
        const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &set_layout_;
        pl.pushConstantRangeCount = 1;
        pl.pPushConstantRanges = &range;
        r = vkCreatePipelineLayout(ctx.device(), &pl, nullptr, &layout_);
    }
    if (r != VK_SUCCESS)
        fail("perf_hud_layout", int(r));
    return r == VK_SUCCESS;
}

VkPipeline PerfHudDraw::pipeline(VkDeviceContext& ctx, VkFormat format) {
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
        // One PerfHudQuad per instance.
        const VkVertexInputBindingDescription bind{0, sizeof(PerfHudQuad), VK_VERTEX_INPUT_RATE_INSTANCE};
        const VkVertexInputAttributeDescription attrs[4] = {
            {0, 0, VK_FORMAT_R16G16_SINT, offsetof(PerfHudQuad, x)},
            {1, 0, VK_FORMAT_R16G16_UINT, offsetof(PerfHudQuad, w)},
            {2, 0, VK_FORMAT_R16G16_UINT, offsetof(PerfHudQuad, u)},
            {3, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(PerfHudQuad, r)},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 4;
        vi.pVertexAttributeDescriptions = attrs;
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
        // Straight alpha over the picture; the picture's own alpha is left alone.
        VkPipelineColorBlendAttachmentState blend{};
        blend.blendEnable = VK_TRUE;
        blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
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
        fail("perf_hud_pipeline", int(r));
        return VK_NULL_HANDLE;
    }
    pipelines_.emplace_back(format, pipe);
    return pipe;
}

// The atlas as an R8 image, made on first use; its bytes go up in the first command buffer that draws from it.
PerfHudDraw::Atlas* PerfHudDraw::atlas(VkDeviceContext& ctx, const HudAtlas& source) {
    Atlas* a = nullptr;
    for (Atlas& slot : atlases_) {
        if (slot.source == &source)
            return slot.view ? &slot : nullptr;
        if (!slot.source && !a)
            a = &slot;
    }
    if (!a)
        return nullptr;
    a->source = &source;
    const VkDevice dev = ctx.device();
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8_UNORM;
    ici.extent = {source.width, source.height, 1};
    ici.mipLevels = ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkResult r = vkCreateImage(dev, &ici, nullptr, &a->image);
    if (r == VK_SUCCESS) {
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, a->image, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.find_memory_type_public(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        r = ai.memoryTypeIndex == UINT32_MAX
                ? VK_ERROR_FEATURE_NOT_PRESENT
                : ctx.gpu_memory().card().allocate(memory::MemClass::Internal, ai, &a->memory);
        if (r == VK_SUCCESS)
            r = vkBindImageMemory(dev, a->image, a->memory, 0);
    }
    if (r == VK_SUCCESS) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = a->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        r = vkCreateImageView(dev, &vi, nullptr, &a->view);
    }
    const VkDeviceSize bytes = VkDeviceSize(source.width) * source.height;
    if (r == VK_SUCCESS && ensure(ctx, a->staging, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        std::memcpy(a->staging.mapped, source.coverage, size_t(bytes));
    else if (r != VK_SUCCESS)
        fail("perf_hud_atlas", int(r));
    return a->view && a->staging.buffer ? a : nullptr;
}

VkImageView PerfHudDraw::view(VkDeviceContext& ctx, const PerfHudTarget& target) {
    for (const auto& [image, v] : views_)
        if (image == target.image)
            return v;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = target.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = target.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    if (const VkResult r = vkCreateImageView(ctx.device(), &vi, nullptr, &v); r != VK_SUCCESS) {
        fail("perf_hud_target_view", int(r));
        return VK_NULL_HANDLE;
    }
    views_.emplace_back(target.image, v);
    return v;
}

void PerfHudDraw::free_picture(VkDevice dev, Picture& p) {
    if (p.view)
        vkDestroyImageView(dev, p.view, nullptr);
    if (p.image)
        vkDestroyImage(dev, p.image, nullptr);
    if (p.memory)
        vkFreeMemory(dev, p.memory, nullptr);
    p = {};
}

// An RGBA8 image of width x height for the host's picture; the one of another size is retired.
bool PerfHudDraw::picture_image(VkDeviceContext& ctx, uint32_t width, uint32_t height) {
    if (picture_.image && picture_.width == width && picture_.height == height)
        return true;
    const VkDevice dev = ctx.device();
    if (picture_.image) {
        picture_.retire_in = kSlots + 2;
        retired_.push_back(picture_);
        picture_ = {};
    }
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {width, height, 1};
    ici.mipLevels = ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkResult r = vkCreateImage(dev, &ici, nullptr, &picture_.image);
    if (r == VK_SUCCESS) {
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, picture_.image, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.find_memory_type_public(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        r = ai.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT
                                             : vkAllocateMemory(dev, &ai, nullptr, &picture_.memory);
        if (r == VK_SUCCESS)
            r = vkBindImageMemory(dev, picture_.image, picture_.memory, 0);
    }
    if (r == VK_SUCCESS) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = picture_.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        r = vkCreateImageView(dev, &vi, nullptr, &picture_.view);
    }
    if (r != VK_SUCCESS) {
        free_picture(dev, picture_);
        // Not fatal for the HUD: the picture is left out.
        if (!picture_failed_said_)
            DIAG(gpu_vk_error, "operation=host_picture_image code=%d", int(r));
        picture_failed_said_ = true;
        return false;
    }
    picture_.width = width;
    picture_.height = height;
    return true;
}

bool PerfHudDraw::prepare(VkDeviceContext& ctx, uint32_t slot, std::span<const PerfHudQuad> quads,
                          const HudAtlas* source, const HostPicture* picture) {
    if (slot >= kSlots)
        return false;
    Prepared& p = prepared_[slot];
    p = {};
    // Retired pictures go once no present can still read them.
    for (auto it = retired_.begin(); it != retired_.end();) {
        if (--it->retire_in == 0) {
            free_picture(ctx.device(), *it);
            it = retired_.erase(it);
        } else {
            ++it;
        }
    }
    if (failed_)
        return false;
    if (!source)
        quads = {};
    Atlas* a = source && !quads.empty() ? atlas(ctx, *source) : nullptr;
    if (!a)
        quads = {};
    // The picture as the first quad, under the others, placed in the target set_target_size gave.
    bool with_picture = false;
    if (picture && picture->rgba && picture_image(ctx, picture->width, picture->height)) {
        with_picture = true;
        if (!picture_.written || picture_.generation != picture->generation) {
            const VkDeviceSize bytes = VkDeviceSize(picture->width) * picture->height * 4;
            if (ensure(ctx, picture_staging_[slot], bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
                std::memcpy(picture_staging_[slot].mapped, picture->rgba, size_t(bytes));
                picture_.generation = picture->generation;
                p.upload = true;
            } else {
                with_picture = picture_.written; // the last pixels, if any
            }
        }
    }
    if (!with_picture && quads.empty())
        return false;
    scratch_.clear();
    if (with_picture) {
        const float w = float(picture_target_w_), h = float(picture_target_h_);
        PerfHudQuad q;
        const float x = std::round(picture->placement[0] * w), y = std::round(picture->placement[1] * h);
        q.x = int16_t(std::clamp(x, -16384.0f, 16383.0f));
        q.y = int16_t(std::clamp(y, -16384.0f, 16383.0f));
        q.w = uint16_t(std::clamp(std::round(picture->placement[2] * w), 1.0f, 32767.0f));
        q.h = uint16_t(std::clamp(std::round(picture->placement[3] * h), 1.0f, 32767.0f));
        q.u = 0xfffe;
        q.r = q.g = q.b = 255;
        q.a = 255;
        scratch_.push_back(q);
    }
    scratch_.insert(scratch_.end(), quads.begin(), quads.end());
    quads = scratch_;
    if (!ensure(ctx, instances_[slot], quads.size_bytes(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT))
        return false;
    std::memcpy(instances_[slot].mapped, quads.data(), quads.size_bytes());
    p.picture = with_picture;
    int x0 = INT32_MAX, y0 = INT32_MAX, x1 = 0, y1 = 0;
    for (const PerfHudQuad& q : quads) {
        x0 = std::min(x0, int(q.x)), y0 = std::min(y0, int(q.y));
        x1 = std::max(x1, q.x + int(q.w)), y1 = std::max(y1, q.y + int(q.h));
    }
    x0 = std::max(x0, 0), y0 = std::max(y0, 0);
    if (x1 <= x0 || y1 <= y0)
        return false;
    p.area = {{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
    p.atlas = a;
    p.quads = uint32_t(quads.size());
    return true;
}

void PerfHudDraw::set_target_size(uint32_t width, uint32_t height) {
    picture_target_w_ = width;
    picture_target_h_ = height;
}

void PerfHudDraw::record(VkDeviceContext& ctx, VkCommandBuffer cmd, const PerfHudTarget& target, uint32_t slot) {
    if (slot >= kSlots || failed_ || !prepared_[slot].quads)
        return;
    const Prepared& p = prepared_[slot];
    // The part of the quads' bounds the target holds (a picture that shrank since they were laid out).
    VkRect2D area = p.area;
    if (uint32_t(area.offset.x) >= target.width || uint32_t(area.offset.y) >= target.height)
        return;
    area.extent.width = std::min(area.extent.width, target.width - uint32_t(area.offset.x));
    area.extent.height = std::min(area.extent.height, target.height - uint32_t(area.offset.y));
    const VkPipeline pipe = pipeline(ctx, target.format);
    const VkImageView target_view = pipe ? view(ctx, target) : VK_NULL_HANDLE;
    if (!target_view)
        return;

    if (p.picture && p.upload) {
        apply(cmd, barrier(picture_.image,
                           picture_.written ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {picture_.width, picture_.height, 1};
        vkCmdCopyBufferToImage(cmd, picture_staging_[slot].buffer, picture_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &region);
        apply(cmd, barrier(picture_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT));
        picture_.written = true;
        prepared_[slot].upload = false;
    }
    if (p.atlas && !p.atlas->uploaded) {
        Atlas& a = *p.atlas;
        apply(cmd, barrier(a.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {a.source->width, a.source->height, 1};
        vkCmdCopyBufferToImage(cmd, a.staging.buffer, a.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        apply(cmd, barrier(a.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT));
        a.uploaded = true;
    }
    const VkImageView atlas_view = p.atlas ? p.atlas->view : picture_.view;
    const VkImageView picture_view = p.picture && picture_.view ? picture_.view : atlas_view;

    apply(cmd, barrier(target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT));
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
    const Push push{{2.0f / float(target.width), 2.0f / float(target.height)}, uint32_t(target.encoding), target.white};
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
    const VkDescriptorImageInfo images[2] = {
        {VK_NULL_HANDLE, atlas_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, picture_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    VkWriteDescriptorSet writes[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[i].pImageInfo = &images[i];
    }
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 2, writes);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &instances_[slot].buffer, &offset);
    vkCmdDraw(cmd, 4, p.quads, 0, 0);
    vkCmdEndRendering(cmd);
    apply(cmd, barrier(target.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
}

void PerfHudDraw::drop_views(VkDevice device) {
    for (const auto& [image, v] : views_)
        vkDestroyImageView(device, v, nullptr);
    views_.clear();
}

void PerfHudDraw::destroy(VkDeviceContext& ctx) {
    const VkDevice dev = ctx.device();
    drop_views(dev);
    auto free_buffer = [&](Buffer& b) {
        if (b.buffer) {
            vkDestroyBuffer(dev, b.buffer, nullptr);
            vkFreeMemory(dev, b.memory, nullptr);
        }
        b = {};
    };
    for (Buffer& b : instances_)
        free_buffer(b);
    free_picture(dev, picture_);
    for (Picture& r : retired_)
        free_picture(dev, r);
    retired_.clear();
    for (Buffer& b : picture_staging_)
        free_buffer(b);
    for (Atlas& a : atlases_) {
        if (a.view)
            vkDestroyImageView(dev, a.view, nullptr);
        if (a.image)
            vkDestroyImage(dev, a.image, nullptr);
        if (a.memory)
            ctx.gpu_memory().card().free(a.memory);
        free_buffer(a.staging);
        a = {};
    }
    for (const auto& [format, p] : pipelines_)
        vkDestroyPipeline(dev, p, nullptr);
    pipelines_.clear();
    if (layout_)
        vkDestroyPipelineLayout(dev, layout_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    layout_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    for (Prepared& p : prepared_)
        p = {};
}

} // namespace host::gfx
