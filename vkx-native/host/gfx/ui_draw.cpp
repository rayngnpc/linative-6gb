#include "ui_draw.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "diag/diag.h"
#include "gfx/vk_backend.h"

namespace host::gfx {
namespace {

constexpr uint32_t kVert[] = {
#include "ui_vert.inc"
};
constexpr uint32_t kFrag[] = {
#include "ui_frag.inc"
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

void UiDraw::fail(const char* operation, int code) {
    if (!failed_)
        DIAG(gpu_vk_error, "operation=%s code=%d", operation, code);
    failed_ = true;
}

bool UiDraw::ensure(VkDeviceContext& ctx, Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage) {
    if (b.size >= bytes)
        return true;
    const VkDevice dev = ctx.device();
    if (b.buffer) {
        vkDestroyBuffer(dev, b.buffer, nullptr);
        vkFreeMemory(dev, b.memory, nullptr);
        b = {};
    }
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    // Room to grow: a menu that opens a page does not make a new buffer each frame.
    bi.size = std::max<VkDeviceSize>(bytes + bytes / 2, 64 * 1024);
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
        fail("ui_buffer", int(r));
        return false;
    }
    b.size = bi.size;
    return true;
}

bool UiDraw::create_layout(VkDeviceContext& ctx) {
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
    if (r != VK_SUCCESS)
        fail("ui_layout", int(r));
    return r == VK_SUCCESS;
}

VkPipeline UiDraw::pipeline(VkDeviceContext& ctx, VkFormat format) {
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
        const VkVertexInputBindingDescription bind{0, sizeof(UiVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        const VkVertexInputAttributeDescription attrs[3] = {
            {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(UiVertex, x)},
            {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(UiVertex, u)},
            {2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(UiVertex, colour)},
        };
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 3;
        vi.pVertexAttributeDescriptions = attrs;
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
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
        fail("ui_pipeline", int(r));
        return VK_NULL_HANDLE;
    }
    pipelines_.emplace_back(format, pipe);
    return pipe;
}

void UiDraw::free_texture(VkDevice dev, Texture& t) {
    if (t.view)
        vkDestroyImageView(dev, t.view, nullptr);
    if (t.image)
        vkDestroyImage(dev, t.image, nullptr);
    if (t.memory)
        vkFreeMemory(dev, t.memory, nullptr);
    t = {};
}

// The card's image for a frame's texture: made on first use, made again (the old one retired) at a new size.
UiDraw::Texture* UiDraw::texture(VkDeviceContext& ctx, const UiTexture& t) {
    Texture* have = nullptr;
    for (Texture* x : textures_)
        if (x->id == t.id)
            have = x;
    if (have && have->width == t.width && have->height == t.height)
        return have;
    const VkDevice dev = ctx.device();
    if (have) {
        have->retire_in = kSlots + 2;
        retired_.push_back(have);
        textures_.erase(std::find(textures_.begin(), textures_.end(), have));
    }
    auto* n = new Texture;
    n->id = t.id;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {t.width, t.height, 1};
    ici.mipLevels = ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkResult r = vkCreateImage(dev, &ici, nullptr, &n->image);
    if (r == VK_SUCCESS) {
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, n->image, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = ctx.find_memory_type_public(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        r = ai.memoryTypeIndex == UINT32_MAX ? VK_ERROR_FEATURE_NOT_PRESENT
                                             : vkAllocateMemory(dev, &ai, nullptr, &n->memory);
        if (r == VK_SUCCESS)
            r = vkBindImageMemory(dev, n->image, n->memory, 0);
    }
    if (r == VK_SUCCESS) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = n->image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8G8B8A8_UNORM;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        r = vkCreateImageView(dev, &vi, nullptr, &n->view);
    }
    if (r != VK_SUCCESS) {
        free_texture(dev, *n);
        delete n;
        fail("ui_texture", int(r));
        return nullptr;
    }
    n->width = t.width;
    n->height = t.height;
    textures_.push_back(n);
    return n;
}

bool UiDraw::prepare(VkDeviceContext& ctx, uint32_t slot, const UiFrame& frame) {
    if (slot >= kSlots)
        return false;
    Prepared& p = prepared_[slot];
    p.cmds.clear();
    p.uploads.clear();
    p.ready = false;
    const VkDevice dev = ctx.device();
    for (auto it = retired_.begin(); it != retired_.end();) {
        if (--(*it)->retire_in == 0) {
            free_texture(dev, **it);
            delete *it;
            it = retired_.erase(it);
        } else {
            ++it;
        }
    }
    // Textures the frame no longer has go once no present can still read them.
    for (auto it = textures_.begin(); it != textures_.end();) {
        const bool alive = std::any_of(frame.textures.begin(), frame.textures.end(),
                                       [&](const UiTexture& t) { return t.id == (*it)->id; });
        if (alive) {
            ++it;
        } else {
            (*it)->retire_in = kSlots + 2;
            retired_.push_back(*it);
            it = textures_.erase(it);
        }
    }
    if (failed_ || frame.cmds.empty() || frame.vertices.empty() || frame.indices.empty())
        return false;
    // New pixels go up from the slot's staging buffer.
    VkDeviceSize staged = 0;
    std::vector<std::pair<Texture*, const UiTexture*>> wanted;
    for (const UiTexture& t : frame.textures) {
        if (!t.rgba || !t.width || !t.height || t.width > 8192 || t.height > 8192)
            continue;
        Texture* g = texture(ctx, t);
        if (!g)
            return false;
        if (!g->written || g->generation != t.generation) {
            wanted.emplace_back(g, &t);
            staged += VkDeviceSize(t.width) * t.height * 4;
        }
    }
    if (staged && !ensure(ctx, staging_[slot], staged, VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        return false;
    VkDeviceSize at = 0;
    for (auto [g, t] : wanted) {
        const VkDeviceSize bytes = VkDeviceSize(t->width) * t->height * 4;
        std::memcpy(static_cast<uint8_t*>(staging_[slot].mapped) + at, t->rgba, size_t(bytes));
        p.uploads.push_back({g, at});
        g->generation = t->generation;
        at += bytes;
    }
    const VkDeviceSize vbytes = frame.vertices.size() * sizeof(UiVertex);
    const VkDeviceSize ibytes = frame.indices.size() * sizeof(uint32_t);
    if (!ensure(ctx, vertices_[slot], vbytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) ||
        !ensure(ctx, indices_[slot], ibytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
        return false;
    std::memcpy(vertices_[slot].mapped, frame.vertices.data(), size_t(vbytes));
    std::memcpy(indices_[slot].mapped, frame.indices.data(), size_t(ibytes));
    p.cmds = frame.cmds;
    p.ready = true;
    return true;
}

void UiDraw::record(VkDeviceContext& ctx, VkCommandBuffer cmd, const PerfHudTarget& target, VkImageView view,
                    uint32_t slot) {
    if (slot >= kSlots || failed_ || !prepared_[slot].ready || !view)
        return;
    Prepared& p = prepared_[slot];
    const VkPipeline pipe = pipeline(ctx, target.format);
    if (!pipe)
        return;
    for (const Upload& u : p.uploads) {
        Texture& t = *u.texture;
        apply(cmd, barrier(t.image, t.written ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
        VkBufferImageCopy region{};
        region.bufferOffset = u.offset;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {t.width, t.height, 1};
        vkCmdCopyBufferToImage(cmd, staging_[slot].buffer, t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        apply(cmd, barrier(t.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT));
        t.written = true;
    }
    p.uploads.clear();

    apply(cmd, barrier(target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT));
    VkRenderingAttachmentInfo colour{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    colour.imageView = view;
    colour.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colour.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    colour.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, {target.width, target.height}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &colour;
    vkCmdBeginRendering(cmd, &ri);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    const VkViewport viewport{0.0f, 0.0f, float(target.width), float(target.height), 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    const Push push{{2.0f / float(target.width), 2.0f / float(target.height)}, uint32_t(target.encoding), target.white};
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices_[slot].buffer, &offset);
    vkCmdBindIndexBuffer(cmd, indices_[slot].buffer, 0, VK_INDEX_TYPE_UINT32);
    uint32_t bound = UINT32_MAX;
    for (const UiDrawCmd& c : p.cmds) {
        const float x0 = std::clamp(c.clip[0], 0.0f, float(target.width));
        const float y0 = std::clamp(c.clip[1], 0.0f, float(target.height));
        const float x1 = std::clamp(c.clip[2], 0.0f, float(target.width));
        const float y1 = std::clamp(c.clip[3], 0.0f, float(target.height));
        if (x1 <= x0 || y1 <= y0 || !c.index_count)
            continue;
        if (c.texture != bound) {
            const Texture* t = nullptr;
            for (const Texture* x : textures_)
                if (x->id == c.texture && x->written)
                    t = x;
            if (!t)
                continue;
            const VkDescriptorImageInfo image{VK_NULL_HANDLE, t->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &image;
            vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_, 0, 1, &w);
            bound = c.texture;
        }
        const VkRect2D scissor{{int32_t(x0), int32_t(y0)},
                               {uint32_t(std::ceil(x1) - std::floor(x0)), uint32_t(std::ceil(y1) - std::floor(y0))}};
        VkRect2D s = scissor;
        s.extent.width = std::min(s.extent.width, target.width - uint32_t(s.offset.x));
        s.extent.height = std::min(s.extent.height, target.height - uint32_t(s.offset.y));
        vkCmdSetScissor(cmd, 0, 1, &s);
        vkCmdDrawIndexed(cmd, c.index_count, 1, c.first_index, c.vertex_offset, 0);
    }
    vkCmdEndRendering(cmd);
    apply(cmd, barrier(target.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
}

void UiDraw::destroy(VkDeviceContext& ctx) {
    const VkDevice dev = ctx.device();
    auto free_buffer = [&](Buffer& b) {
        if (b.buffer) {
            vkDestroyBuffer(dev, b.buffer, nullptr);
            vkFreeMemory(dev, b.memory, nullptr);
        }
        b = {};
    };
    for (uint32_t i = 0; i < kSlots; ++i) {
        free_buffer(vertices_[i]);
        free_buffer(indices_[i]);
        free_buffer(staging_[i]);
        prepared_[i] = {};
    }
    for (Texture* t : textures_) {
        free_texture(dev, *t);
        delete t;
    }
    for (Texture* t : retired_) {
        free_texture(dev, *t);
        delete t;
    }
    textures_.clear();
    retired_.clear();
    for (const auto& [format, p] : pipelines_)
        vkDestroyPipeline(dev, p, nullptr);
    pipelines_.clear();
    if (layout_)
        vkDestroyPipelineLayout(dev, layout_, nullptr);
    if (set_layout_)
        vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    if (sampler_)
        vkDestroySampler(dev, sampler_, nullptr);
    layout_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    failed_ = false;
}

} // namespace host::gfx
