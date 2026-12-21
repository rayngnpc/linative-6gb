// One-way colour twins for tiled-lighting depth-stencil UAVs (#24560 CS_GenerateMaterialMasks and #24561
// CS_MaterialTilesInitial): lazy twin allocation on first dispatch, the one-way R16_UINT -> D24_UNORM_S8_UINT
// converting pass pipeline, and stop-report counters for twins and native depth copy/upscale lowering.
// The flushes themselves are recorded in vk_translate_ops_twins.cpp.

#include "diag/diag.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>

#include "gfx/storage_twin.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "vk_translate_internal.h"

namespace host::gfx {

namespace {

std::atomic<uint64_t> g_twin_dispatches{0};
std::atomic<uint64_t> g_twin_c2d_copies{0};
std::atomic<uint64_t> g_twin_texels{0};
std::atomic<uint64_t> g_depth_copy_native_lowered{0};
std::atomic<uint64_t> g_depth_copy_native_fallback[size_t(DepthCopyFallbackReason::Count)]{};
std::atomic<uint64_t> g_depth_copy_native_not_attempted{0};
std::atomic<uint64_t> g_depth_copy_native_texels{0};
std::atomic<uint64_t> g_depth_upscale_native_lowered{0};
std::atomic<uint64_t> g_depth_upscale_native_fallback[size_t(DepthCopyFallbackReason::Count)]{};
std::atomic<uint64_t> g_depth_upscale_native_not_attempted{0};
std::atomic<uint64_t> g_depth_upscale_native_texels{0};
std::atomic<uint64_t> g_twin_flush[size_t(TwinFlush::kCount)]{};
std::atomic<uint64_t> g_twin_flush_op[256]{};
std::atomic<uint64_t> g_twin_convert_compiles{0};

constexpr const char* kDepthCopyFallbackNames[size_t(DepthCopyFallbackReason::Count)] = {
    "precondition", "binder_layout", "table_bounds", "srv_desc",     "uav_not_twin",  "cbv_desc",
    "image_format", "view_mismatch", "extent",       "layer_bounds", "self_or_alias",
};

// twin_convert.{vert,frag}: fullscreen triangle converting the R16_UNORM twin (read as R16_UINT at heap index pushed
// at byte 0) into a stand-in D24_UNORM_S8_UINT depth plane without touching stencil.
constexpr uint32_t kConvertVert[] = {
#include "twin_convert_vert.inc"
};
constexpr uint32_t kConvertToDepth[] = {
#include "twin_convert_to_depth_frag.inc"
};

} // namespace

VkPipeline VkDeviceContext::twin_convert_pipeline(VkFormat target) {
    std::lock_guard<std::mutex> lock(twin_.programs_mutex);
    for (const TwinConvertPipeline& p : twin_.pipelines)
        if (p.target == target)
            return p.pipeline;
    auto module = [&](const uint32_t* words, size_t bytes) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes;
        mi.pCode = words;
        VkShaderModule m = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &mi, nullptr, &m) != VK_SUCCESS)
            stop_loudly("the depth twin's converting pass: its shader module", 0);
        return m;
    };
    const VkShaderModule vs = module(kConvertVert, sizeof kConvertVert);
    const VkShaderModule fs = module(kConvertToDepth, sizeof kConvertToDepth);
    VkDescriptorSetAndBindingMappingEXT map{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT};
    map.bindingCount = 1;
    map.resourceMask = VK_SPIRV_RESOURCE_TYPE_SAMPLED_IMAGE_BIT_EXT;
    map.source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    map.sourceData.constantOffset.heapArrayStride = heaps_.image_stride();
    VkShaderDescriptorSetAndBindingMappingInfoEXT mapping{
        VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT};
    mapping.mappingCount = 1;
    mapping.pMappings = &map;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pNext = &mapping;
    stages[0].pName = stages[1].pName = "main";
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dsi.dynamicStateCount = 2;
    dsi.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.depthAttachmentFormat = ri.stencilAttachmentFormat = target;
    VkPipelineCreateFlags2CreateInfo f2{VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, &ri};
    f2.flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &f2};
    ci.stageCount = 2;
    ci.pStages = stages;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dsi;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, pipeline_cache_, 1, &ci, nullptr, &pipe) != VK_SUCCESS)
        stop_loudly("the depth twin's converting pass: its pipeline", 0);
    vkDestroyShaderModule(device_, vs, nullptr);
    vkDestroyShaderModule(device_, fs, nullptr);
    twin_.pipelines.push_back({target, pipe});
    g_twin_convert_compiles.fetch_add(1, std::memory_order_relaxed);
    return pipe;
}

void prebuild_twin_convert_pipelines(VkDeviceContext& ctx) {
    if (!ctx.device() || !ctx.physical_device())
        return;
    // Prebuild the R16_UINT -> D24_UNORM_S8_UINT converting pass ahead of play whenever the device supports
    // D24_UNORM_S8_UINT depth-stencil attachments (required on stand-in GPUs like RTX 5080 and clean on llvmpipe).
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.physical_device(), VK_FORMAT_D24_UNORM_S8_UINT, &fp);
    if ((fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0)
        (void)ctx.twin_convert_pipeline(VK_FORMAT_D24_UNORM_S8_UINT);
}

uint64_t twin_convert_pipeline_compiles_for_test() noexcept {
    return g_twin_convert_compiles.load(std::memory_order_relaxed);
}

void count_twin_dispatch() noexcept {
    g_twin_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void count_twin_copy(uint32_t views, uint64_t texels) noexcept {
    g_twin_c2d_copies.fetch_add(views, std::memory_order_relaxed);
    g_twin_texels.fetch_add(texels, std::memory_order_relaxed);
}

const char* depth_copy_fallback_reason_name(DepthCopyFallbackReason reason) noexcept {
    const size_t idx = size_t(reason);
    return idx < size_t(DepthCopyFallbackReason::Count) ? kDepthCopyFallbackNames[idx] : "unknown";
}

void count_depth_copy_native_lowered(uint64_t texels) noexcept {
    g_depth_copy_native_lowered.fetch_add(1, std::memory_order_relaxed);
    g_depth_copy_native_texels.fetch_add(texels, std::memory_order_relaxed);
}

void count_depth_copy_native_fallback(DepthCopyFallbackReason reason) noexcept {
    const size_t idx = size_t(reason);
    if (idx < size_t(DepthCopyFallbackReason::Count))
        g_depth_copy_native_fallback[idx].fetch_add(1, std::memory_order_relaxed);
}

void count_depth_copy_native_not_attempted() noexcept {
    g_depth_copy_native_not_attempted.fetch_add(1, std::memory_order_relaxed);
}

void read_depth_copy_native_counters_for_test(uint64_t out[4]) noexcept {
    uint64_t total_fallback = 0;
    for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i)
        total_fallback += g_depth_copy_native_fallback[i].load(std::memory_order_relaxed);
    out[0] = g_depth_copy_native_lowered.load(std::memory_order_relaxed);
    out[1] = total_fallback;
    out[2] = g_depth_copy_native_texels.load(std::memory_order_relaxed);
    out[3] = g_depth_copy_native_not_attempted.load(std::memory_order_relaxed);
}

void read_depth_copy_native_fallback_reasons_for_test(uint64_t out[size_t(DepthCopyFallbackReason::Count)]) noexcept {
    for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i)
        out[i] = g_depth_copy_native_fallback[i].load(std::memory_order_relaxed);
}

void count_depth_upscale_native_lowered(uint64_t texels) noexcept {
    g_depth_upscale_native_lowered.fetch_add(1, std::memory_order_relaxed);
    g_depth_upscale_native_texels.fetch_add(texels, std::memory_order_relaxed);
}

void count_depth_upscale_native_fallback(DepthCopyFallbackReason reason) noexcept {
    const size_t idx = size_t(reason);
    if (idx < size_t(DepthCopyFallbackReason::Count))
        g_depth_upscale_native_fallback[idx].fetch_add(1, std::memory_order_relaxed);
}

void count_depth_upscale_native_not_attempted() noexcept {
    g_depth_upscale_native_not_attempted.fetch_add(1, std::memory_order_relaxed);
}

void read_depth_upscale_native_counters_for_test(uint64_t out[4]) noexcept {
    uint64_t total_fallback = 0;
    for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i)
        total_fallback += g_depth_upscale_native_fallback[i].load(std::memory_order_relaxed);
    out[0] = g_depth_upscale_native_lowered.load(std::memory_order_relaxed);
    out[1] = total_fallback;
    out[2] = g_depth_upscale_native_texels.load(std::memory_order_relaxed);
    out[3] = g_depth_upscale_native_not_attempted.load(std::memory_order_relaxed);
}

void read_depth_upscale_native_fallback_reasons_for_test(
    uint64_t out[size_t(DepthCopyFallbackReason::Count)]) noexcept {
    for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i)
        out[i] = g_depth_upscale_native_fallback[i].load(std::memory_order_relaxed);
}

void count_twin_flush(TwinFlush why, uint64_t twins, uint8_t op) noexcept {
    if (!twins || why >= TwinFlush::kCount)
        return;
    g_twin_flush[size_t(why)].fetch_add(twins, std::memory_order_relaxed);
    if (why == TwinFlush::kOp)
        g_twin_flush_op[op].fetch_add(twins, std::memory_order_relaxed);
}

void read_twin_flush_counters_for_test(uint64_t out[size_t(TwinFlush::kCount)]) noexcept {
    for (size_t i = 0; i < size_t(TwinFlush::kCount); ++i)
        out[i] = g_twin_flush[i].load(std::memory_order_relaxed);
}

void read_twin_counters_for_test(uint64_t out[3]) noexcept {
    out[0] = g_twin_dispatches.load(std::memory_order_relaxed);
    out[1] = g_twin_c2d_copies.load(std::memory_order_relaxed);
    out[2] = g_twin_texels.load(std::memory_order_relaxed);
}

std::string VkDeviceContext::depth_storage_report() const {
    const uint32_t twins = twin_.storage_twins.load(std::memory_order_relaxed);
    const uint64_t native_lowered = g_depth_copy_native_lowered.load(std::memory_order_relaxed);
    uint64_t fallback_by_reason[size_t(DepthCopyFallbackReason::Count)]{};
    uint64_t native_fallback = 0;
    for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i) {
        fallback_by_reason[i] = g_depth_copy_native_fallback[i].load(std::memory_order_relaxed);
        native_fallback += fallback_by_reason[i];
    }
    const uint64_t native_not_attempted = g_depth_copy_native_not_attempted.load(std::memory_order_relaxed);
    const uint64_t native_texels = g_depth_copy_native_texels.load(std::memory_order_relaxed);
    const uint64_t upscale_lowered = g_depth_upscale_native_lowered.load(std::memory_order_relaxed);
    uint64_t upscale_fallback_by_reason[size_t(DepthCopyFallbackReason::Count)]{};
    uint64_t upscale_fallback = 0;
    for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i) {
        upscale_fallback_by_reason[i] = g_depth_upscale_native_fallback[i].load(std::memory_order_relaxed);
        upscale_fallback += upscale_fallback_by_reason[i];
    }
    const uint64_t upscale_not_attempted = g_depth_upscale_native_not_attempted.load(std::memory_order_relaxed);
    const uint64_t upscale_texels = g_depth_upscale_native_texels.load(std::memory_order_relaxed);
    if (!twins && !native_lowered && !native_fallback && !native_not_attempted && !upscale_lowered &&
        !upscale_fallback && !upscale_not_attempted)
        return {};
    std::string out;
    char line[280];
    if (twins) {
        const uint64_t dispatches = g_twin_dispatches.load(std::memory_order_relaxed);
        const uint64_t c2d = g_twin_c2d_copies.load(std::memory_order_relaxed);
        const uint64_t texels = g_twin_texels.load(std::memory_order_relaxed);
        std::snprintf(line, sizeof line,
                      "  depth storage: %u one-way colour twins made; %llu tiled-lighting dispatches, %llu c2d "
                      "flushes (%llu texels)\n",
                      twins, static_cast<unsigned long long>(dispatches), static_cast<unsigned long long>(c2d),
                      static_cast<unsigned long long>(texels));
        out += line;
        static constexpr const char* kNames[] = {"close",    "segment", "sync_point", "draw",     "dispatch",
                                                 "image_op", "barrier", "op",         "capacity", "capture"};
        static_assert(std::size(kNames) == size_t(TwinFlush::kCount));
        std::snprintf(line, sizeof line, "  depth storage: flushes recorded at:");
        out += line;
        for (size_t i = 0; i < size_t(TwinFlush::kCount); ++i)
            if (const uint64_t n = g_twin_flush[i].load(std::memory_order_relaxed)) {
                std::snprintf(line, sizeof line, " %s=%llu", kNames[i], static_cast<unsigned long long>(n));
                out += line;
            }
        std::pair<uint64_t, uint32_t> ops[256];
        for (uint32_t i = 0; i < 256; ++i)
            ops[i] = {g_twin_flush_op[i].load(std::memory_order_relaxed), i};
        std::partial_sort(ops, ops + 4, ops + 256, [](const auto& a, const auto& b) { return a.first > b.first; });
        for (uint32_t i = 0; i < 4 && ops[i].first; ++i) {
            std::snprintf(line, sizeof line, "%s op%u=%llu", i ? "," : " (host ops:", ops[i].second,
                          static_cast<unsigned long long>(ops[i].first));
            out += line;
        }
        if (ops[0].first)
            out += ")";
        out += "\n";
    }
    if (native_lowered || native_fallback || native_not_attempted) {
        std::snprintf(line, sizeof line,
                      "  depth copy native: depth_copy_native_lowered=%llu depth_copy_native_fallback=%llu "
                      "depth_copy_native_not_attempted=%llu (%llu texels)",
                      static_cast<unsigned long long>(native_lowered), static_cast<unsigned long long>(native_fallback),
                      static_cast<unsigned long long>(native_not_attempted),
                      static_cast<unsigned long long>(native_texels));
        out += line;
        if (native_fallback) {
            bool first = true;
            for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i) {
                if (!fallback_by_reason[i])
                    continue;
                std::snprintf(line, sizeof line, "%s%s=%llu", first ? " [fallback: " : " ", kDepthCopyFallbackNames[i],
                              static_cast<unsigned long long>(fallback_by_reason[i]));
                out += line;
                first = false;
            }
            if (!first)
                out += "]";
        }
        out += "\n";
    }
    if (upscale_lowered || upscale_fallback || upscale_not_attempted) {
        std::snprintf(
            line, sizeof line,
            "  depth upscale native: depth_upscale_native_lowered=%llu depth_upscale_native_fallback=%llu "
            "depth_upscale_native_not_attempted=%llu (%llu texels)",
            static_cast<unsigned long long>(upscale_lowered), static_cast<unsigned long long>(upscale_fallback),
            static_cast<unsigned long long>(upscale_not_attempted), static_cast<unsigned long long>(upscale_texels));
        out += line;
        if (upscale_fallback) {
            bool first = true;
            for (size_t i = 0; i < size_t(DepthCopyFallbackReason::Count); ++i) {
                if (!upscale_fallback_by_reason[i])
                    continue;
                std::snprintf(line, sizeof line, "%s%s=%llu", first ? " [fallback: " : " ", kDepthCopyFallbackNames[i],
                              static_cast<unsigned long long>(upscale_fallback_by_reason[i]));
                out += line;
                first = false;
            }
            if (!first)
                out += "]";
        }
        out += "\n";
    }
    const ZeroFillLoweringStats zf = zero_fill_lowering_stats();
    if (zf.lowered_fills || zf.lowered_noops || zf.fallbacks) {
        std::snprintf(line, sizeof line,
                      "  zero fill native: lowered_fills=%llu lowered_noops=%llu lowered_bytes=%llu fallbacks=%llu",
                      static_cast<unsigned long long>(zf.lowered_fills),
                      static_cast<unsigned long long>(zf.lowered_noops),
                      static_cast<unsigned long long>(zf.lowered_bytes), static_cast<unsigned long long>(zf.fallbacks));
        out += line;
        if (zf.fallbacks) {
            std::snprintf(
                line, sizeof line,
                " [fallback: pre=%llu layout=%llu table=%llu desc=%llu split=%llu ovf=%llu align=%llu backing=%llu]",
                static_cast<unsigned long long>(zf.fb_precondition),
                static_cast<unsigned long long>(zf.fb_binder_or_layout),
                static_cast<unsigned long long>(zf.fb_table_or_witness),
                static_cast<unsigned long long>(zf.fb_descriptor), static_cast<unsigned long long>(zf.fb_split_span),
                static_cast<unsigned long long>(zf.fb_index_overflow), static_cast<unsigned long long>(zf.fb_alignment),
                static_cast<unsigned long long>(zf.fb_backing_span));
            out += line;
        }
        out += "\n";
    }
    return out;
}

ImageView* VkDeviceContext::twin_view(ImageView* depth_view) {
    if (ImageView* t = depth_view->twin.load(std::memory_order_acquire))
        return t;
    Image* img = depth_view->image;
    ImageView* cv = nullptr;
    {
        std::lock_guard<std::mutex> lock(img->views_mutex);
        if (ImageView* t = depth_view->twin.load(std::memory_order_relaxed))
            return t;
        Image* twin = storage_twin(img, depth_view->key.aspect);
        ViewKey ck = depth_view->key;
        ck.format = twin->format;
        ck.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        std::string why;
        cv = get_view(twin, ck, why);
        if (!cv)
            stop_loudly(("the view of a depth image's colour twin: " + why).c_str(), 0);
        VkImageViewUsageCreateInfo uci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        uci.usage = VK_IMAGE_USAGE_STORAGE_BIT;
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, &uci};
        vci.image = twin->image;
        vci.viewType = ck.type;
        vci.format = ck.format;
        vci.subresourceRange = {ck.aspect, ck.base_mip, ck.mip_count, ck.base_layer, ck.layer_count};
        twin->check_heap_access();
        const uint32_t h = depth_view->heap_storage.load(std::memory_order_acquire);
        if (heaps_.recycled(h))
            publish_recycled_image_slot(h, twin, vci, true);
        else
            heaps_.set_image(h, vci, true);
        depth_view->twin.store(cv, std::memory_order_release);
    }
    return cv;
}

Image* VkDeviceContext::storage_twin(Image* img, VkImageAspectFlags plane) {
    Image*& held = plane == VK_IMAGE_ASPECT_STENCIL_BIT ? img->stencil_twin : img->storage_twin;
    if (held)
        return held;
    // Supported single-mip, single-layer 2D depth-stencil storage twins:
    //   - DXGI 118 (D16_UNORM_S8_UINT) tiled lighting (#24560/#24561):
    //       depth plane   -> R16_UNORM (direct copy on native D16_UNORM_S8_UINT; converting draw on D24_UNORM_S8_UINT)
    //       stencil plane -> R8_UINT   (direct VK_KHR_maintenance8 copy on STENCIL_BIT)
    //   - DXGI 19 (R32G8X24_TYPELESS / D32_SFLOAT_S8_UINT) prepass stencil culling (#18775 PS_Prepass_StencilCulling):
    //       depth plane   -> R32_FLOAT (direct 0-ULP VK_KHR_maintenance8 copy on DEPTH_BIT)
    uint32_t dxgi = 0;
    bool converts = false;
    if (img->type == VK_IMAGE_TYPE_2D && img->samples == 1 && img->mips == 1 && img->layers == 1) {
        if (img->dxgi_format == 118) {
            if (plane == VK_IMAGE_ASPECT_STENCIL_BIT &&
                (img->format == VK_FORMAT_D16_UNORM_S8_UINT || img->format == VK_FORMAT_D24_UNORM_S8_UINT)) {
                dxgi = 62; // R8_UINT
            } else if (plane == VK_IMAGE_ASPECT_DEPTH_BIT) {
                if (img->format == VK_FORMAT_D16_UNORM_S8_UINT)
                    dxgi = 56; // R16_UNORM
                else if (img->format == VK_FORMAT_D24_UNORM_S8_UINT)
                    dxgi = 56, converts = true;
            }
        } else if (img->dxgi_format == 19 && plane == VK_IMAGE_ASPECT_DEPTH_BIT &&
                   img->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            dxgi = 41; // R32_FLOAT
        }
    }
    if (!dxgi || !caps_.copies_depth_and_colour) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "a dispatch names the storage (UAV) view of the %s plane of a %ux%ux%u (mips=%u) depth-stencil "
                      "of DXGI format %u (VkFormat %d, %u samples): %s",
                      plane == VK_IMAGE_ASPECT_STENCIL_BIT ? "stencil" : "depth", img->width, img->height, img->layers,
                      img->mips, img->dxgi_format, int(img->format), img->samples,
                      !caps_.copies_depth_and_colour
                          ? "the device lacks VK_KHR_maintenance8's depth-to-colour copies"
                          : "colour twins support only 2D 1-mip 1-layer DXGI 118 or DXGI 19 (D32S8 depth)");
        stop_loudly(buf, 0);
    }
    D3D12ResourceDesc cd{};
    cd.dimension = 3;
    cd.width = img->width;
    cd.height = img->height;
    cd.depth_or_array_size = 1;
    cd.mip_levels = 1;
    cd.format = dxgi;
    cd.sample_desc = {1, 0};
    cd.flags = 4; // unordered access only (one-way twin is never rendered into as a colour target)
    std::string why;
    Image* c = create_image(cd, why);
    if (!c)
        stop_loudly(("the colour twin of a depth image with unordered access: " + why).c_str(), 0);
    needs_initialisation(c);
    c->twin_of = img;
    c->twin_plane = plane;
    c->twin_converts = converts;
    held = c;
    twin_.storage_twins.fetch_add(1, std::memory_order_relaxed);
    return c;
}

void VkDeviceContext::note_twin_program(const void* pso, const ImageView* depth_view) {
    const Image* depth = depth_view->image;
    {
        std::lock_guard<std::mutex> lock(twin_.programs_mutex);
        const std::pair<const void*, const Image*> key{pso, depth};
        if (std::find(twin_.programs.begin(), twin_.programs.end(), key) != twin_.programs.end())
            return;
        twin_.programs.push_back(key);
    }
    char qp[256];
    DIAG(gpu_depth_storage,
         "pipeline=%s plane=%s w=%u h=%u layers=%u va=%#llx dxgi=%u base_mip=%u mip_count=%u base_layer=%u "
         "layer_count=%u srvs=\"-\"",
         diag::quote(qp, sizeof qp, describe_pipeline(pso).c_str()),
         depth_view->key.aspect == VK_IMAGE_ASPECT_STENCIL_BIT ? "stencil" : "depth", depth->width, depth->height,
         depth->layers, static_cast<unsigned long long>(depth->guest_va), depth->dxgi_format, depth_view->key.base_mip,
         depth_view->key.mip_count, depth_view->key.base_layer, depth_view->key.layer_count);
}

[[noreturn]] void VkDeviceContext::stop_uav_twin_changed(const uint32_t* word7, uint32_t closed_index,
                                                         uint32_t live_index) {
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "a table's unordered-access slot at %p named storage view %u when its dispatch was closed "
                  "and names %u at submission, and one of them is a depth image's: the twin flush was decided at Close",
                  static_cast<const void*>(word7), closed_index, live_index);
    stop_loudly(buf, 0);
}

} // namespace host::gfx
