#include "gfx/vk_backend.h"

#include "diag/diag.h"

#include <algorithm>

namespace host::gfx {

namespace {

constexpr uint32_t kRtLocalShadowUnpackCompSpv[] = {
#include "rt_local_shadow_unpack_comp.inc"
};
constexpr uint32_t kRtLocalShadowTileScanCompSpv[] = {
#include "rt_local_shadow_tile_scan_comp.inc"
};
constexpr uint32_t kRtLocalShadowResolveCompSpv[] = {
#include "rt_local_shadow_resolve_comp.inc"
};

struct RtLocalShadowUnpackPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
};
static_assert(sizeof(RtLocalShadowUnpackPushConstants) == 8);

struct RtLocalShadowTileScanPushConstants {
    uint32_t tile_w = 0;
    uint32_t tile_h = 0;
    uint32_t max_slots = 0;
};
static_assert(sizeof(RtLocalShadowTileScanPushConstants) == 12);

struct RtLocalShadowResolvePushConstants {
    uint32_t prim_pitch = 0;
    uint32_t sec_pitch = 0;
    uint32_t dst_pitch = 0;
    uint32_t dst_w = 0;
    uint32_t dst_h = 0;
    uint32_t max_slots = 0;
};
static_assert(sizeof(RtLocalShadowResolvePushConstants) == 24);

} // namespace

void VkDeviceContext::destroy_rt_local_shadow_unpack_resources() {
    std::lock_guard<std::mutex> lock(rt_local_shadow_unpack_mutex_);
    auto destroy_pipe = [&](VkPipeline& p) {
        if (p != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    auto destroy_layout = [&](VkPipelineLayout& l) {
        if (l != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, l, nullptr);
            l = VK_NULL_HANDLE;
        }
    };
    auto destroy_dsl = [&](VkDescriptorSetLayout& d) {
        if (d != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(device_, d, nullptr);
            d = VK_NULL_HANDLE;
        }
    };
    auto destroy_pool = [&](VkDescriptorPool& p) {
        if (p != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device_, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    auto destroy_buf = [&](VkBuffer& b, VkDeviceMemory& m) {
        if (b != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, b, nullptr);
            b = VK_NULL_HANDLE;
        }
        if (m != VK_NULL_HANDLE) {
            gpu_memory_.card().free(m);
            m = VK_NULL_HANDLE;
        }
    };

    destroy_pipe(rt_local_shadow_unpack_pipeline_);
    destroy_layout(rt_local_shadow_unpack_layout_);
    destroy_pool(rt_local_shadow_unpack_pool_);
    destroy_dsl(rt_local_shadow_unpack_dsl_);
    for (auto& s : rt_local_shadow_unpack_sets_)
        s = VK_NULL_HANDLE;
    rt_local_shadow_unpack_set_cursor_ = 0;

    destroy_pipe(rt_local_shadow_scan_pipeline_);
    destroy_layout(rt_local_shadow_scan_layout_);
    destroy_pipe(rt_local_shadow_resolve_pipeline_);
    destroy_layout(rt_local_shadow_resolve_layout_);
    destroy_pool(rt_local_shadow_composite_pool_);
    destroy_dsl(rt_local_shadow_scan_dsl_);
    destroy_dsl(rt_local_shadow_resolve_dsl_);
    for (auto& s : rt_local_shadow_scan_sets_)
        s = VK_NULL_HANDLE;
    for (auto& s : rt_local_shadow_resolve_sets_)
        s = VK_NULL_HANDLE;
    rt_local_shadow_composite_set_cursor_ = 0;

    destroy_buf(rt_local_shadow_counters_buf_, rt_local_shadow_counters_mem_);
    destroy_buf(rt_local_shadow_worklist_buf_, rt_local_shadow_worklist_mem_);
    rt_local_shadow_worklist_cap_ = 0;
    rt_local_shadow_unpack_fail_logged_ = false;
}

bool VkDeviceContext::ensure_rt_local_shadow_unpack_pipeline_locked() {
    if (rt_local_shadow_unpack_pipeline_ != VK_NULL_HANDLE)
        return true;
    if (device_ == VK_NULL_HANDLE)
        return false;

    auto cleanup_locked = [&]() {
        if (rt_local_shadow_unpack_pipeline_) {
            vkDestroyPipeline(device_, rt_local_shadow_unpack_pipeline_, nullptr);
            rt_local_shadow_unpack_pipeline_ = VK_NULL_HANDLE;
        }
        if (rt_local_shadow_unpack_layout_) {
            vkDestroyPipelineLayout(device_, rt_local_shadow_unpack_layout_, nullptr);
            rt_local_shadow_unpack_layout_ = VK_NULL_HANDLE;
        }
        if (rt_local_shadow_unpack_pool_) {
            vkDestroyDescriptorPool(device_, rt_local_shadow_unpack_pool_, nullptr);
            rt_local_shadow_unpack_pool_ = VK_NULL_HANDLE;
        }
        if (rt_local_shadow_unpack_dsl_) {
            vkDestroyDescriptorSetLayout(device_, rt_local_shadow_unpack_dsl_, nullptr);
            rt_local_shadow_unpack_dsl_ = VK_NULL_HANDLE;
        }
        for (auto& s : rt_local_shadow_unpack_sets_)
            s = VK_NULL_HANDLE;
        rt_local_shadow_unpack_set_cursor_ = 0;
    };

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = 2;
    dsl_ci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &rt_local_shadow_unpack_dsl_) != VK_SUCCESS) {
        cleanup_locked();
        return false;
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = sizeof(RtLocalShadowUnpackPushConstants);

    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &rt_local_shadow_unpack_dsl_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pc_range;
    if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &rt_local_shadow_unpack_layout_) != VK_SUCCESS) {
        cleanup_locked();
        return false;
    }

    VkDescriptorPoolSize pool_sizes[2]{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[0].descriptorCount = kRtLocalShadowUnpackDescRing;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[1].descriptorCount = kRtLocalShadowUnpackDescRing;

    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kRtLocalShadowUnpackDescRing;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device_, &pool_ci, nullptr, &rt_local_shadow_unpack_pool_) != VK_SUCCESS) {
        cleanup_locked();
        return false;
    }

    VkDescriptorSetLayout set_layouts[kRtLocalShadowUnpackDescRing];
    for (uint32_t i = 0; i < kRtLocalShadowUnpackDescRing; ++i)
        set_layouts[i] = rt_local_shadow_unpack_dsl_;

    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = rt_local_shadow_unpack_pool_;
    ds_ai.descriptorSetCount = kRtLocalShadowUnpackDescRing;
    ds_ai.pSetLayouts = set_layouts;
    if (vkAllocateDescriptorSets(device_, &ds_ai, rt_local_shadow_unpack_sets_) != VK_SUCCESS) {
        cleanup_locked();
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm_ci.codeSize = sizeof(kRtLocalShadowUnpackCompSpv);
    sm_ci.pCode = kRtLocalShadowUnpackCompSpv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        cleanup_locked();
        return false;
    }

    VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = mod;
    cp_ci.stage.pName = "main";
    cp_ci.layout = rt_local_shadow_unpack_layout_;
    const VkResult res =
        vkCreateComputePipelines(device_, pipeline_cache_, 1, &cp_ci, nullptr, &rt_local_shadow_unpack_pipeline_);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        cleanup_locked();
        return false;
    }
    return true;
}

bool VkDeviceContext::ensure_rt_local_shadow_composite_pipelines_locked(uint32_t max_slots) {
    if (device_ == VK_NULL_HANDLE || max_slots == 0)
        return false;

    auto create_dev_buf = [&](VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& out_buf,
                              VkDeviceMemory& out_mem) -> bool {
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = bytes;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device_, &bci, nullptr, &out_buf) != VK_SUCCESS)
            return false;
        VkMemoryRequirements mr{};
        vkGetBufferMemoryRequirements(device_, out_buf, &mr);
        const uint32_t mtype = find_memory_type_public(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mtype == UINT32_MAX) {
            vkDestroyBuffer(device_, out_buf, nullptr);
            out_buf = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mtype;
        if (gpu_memory_.card().allocate(memory::MemClass::Internal, mai, &out_mem) != VK_SUCCESS ||
            vkBindBufferMemory(device_, out_buf, out_mem, 0) != VK_SUCCESS) {
            vkDestroyBuffer(device_, out_buf, nullptr);
            out_buf = VK_NULL_HANDLE;
            if (out_mem != VK_NULL_HANDLE) {
                gpu_memory_.card().free(out_mem);
                out_mem = VK_NULL_HANDLE;
            }
            return false;
        }
        return true;
    };

    if (rt_local_shadow_counters_buf_ == VK_NULL_HANDLE) {
        if (!create_dev_buf(sizeof(VkDispatchIndirectCommand),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            rt_local_shadow_counters_buf_, rt_local_shadow_counters_mem_)) {
            return false;
        }
    }

    if (rt_local_shadow_worklist_buf_ == VK_NULL_HANDLE || rt_local_shadow_worklist_cap_ < max_slots) {
        // Reserve at least 262,144 slots (4 MiB) once a full-size atlas appears so the worklist never reallocates.
        const uint32_t want_cap = (max_slots > 4096u) ? std::max(max_slots, 262144u) : std::max(max_slots, 256u);
        VkBuffer new_buf = VK_NULL_HANDLE;
        VkDeviceMemory new_mem = VK_NULL_HANDLE;
        if (!create_dev_buf(VkDeviceSize(want_cap) * 16u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, new_buf, new_mem))
            return false;
        if (rt_local_shadow_worklist_buf_ != VK_NULL_HANDLE) {
            // Only happens on test-size -> full-size growth; caller waits/drains rarely.
            vkDeviceWaitIdle(device_);
            vkDestroyBuffer(device_, rt_local_shadow_worklist_buf_, nullptr);
            gpu_memory_.card().free(rt_local_shadow_worklist_mem_);
        }
        rt_local_shadow_worklist_buf_ = new_buf;
        rt_local_shadow_worklist_mem_ = new_mem;
        rt_local_shadow_worklist_cap_ = want_cap;
    }

    if (rt_local_shadow_scan_pipeline_ != VK_NULL_HANDLE && rt_local_shadow_resolve_pipeline_ != VK_NULL_HANDLE)
        return true;

    auto make_pipe = [&](const uint32_t* spv, size_t spv_bytes, const VkDescriptorSetLayoutBinding* bindings,
                         uint32_t binding_count, uint32_t push_bytes, VkDescriptorSetLayout& out_dsl,
                         VkPipelineLayout& out_pl, VkPipeline& out_pipe) -> bool {
        VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dsl_ci.bindingCount = binding_count;
        dsl_ci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &out_dsl) != VK_SUCCESS)
            return false;

        VkPushConstantRange pc_range{};
        pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc_range.offset = 0;
        pc_range.size = push_bytes;

        VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &out_dsl;
        pl_ci.pushConstantRangeCount = 1;
        pl_ci.pPushConstantRanges = &pc_range;
        if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &out_pl) != VK_SUCCESS)
            return false;

        VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm_ci.codeSize = spv_bytes;
        sm_ci.pCode = spv;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device_, &sm_ci, nullptr, &mod) != VK_SUCCESS)
            return false;

        VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = mod;
        cp_ci.stage.pName = "main";
        cp_ci.layout = out_pl;
        const VkResult res = vkCreateComputePipelines(device_, pipeline_cache_, 1, &cp_ci, nullptr, &out_pipe);
        vkDestroyShaderModule(device_, mod, nullptr);
        return res == VK_SUCCESS;
    };

    VkDescriptorSetLayoutBinding scan_b[4]{};
    scan_b[0] = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    scan_b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    scan_b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    scan_b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    VkDescriptorSetLayoutBinding res_b[4]{};
    res_b[0] = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    res_b[1] = {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    res_b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    res_b[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};

    if (!make_pipe(kRtLocalShadowTileScanCompSpv, sizeof(kRtLocalShadowTileScanCompSpv), scan_b, 4,
                   sizeof(RtLocalShadowTileScanPushConstants), rt_local_shadow_scan_dsl_, rt_local_shadow_scan_layout_,
                   rt_local_shadow_scan_pipeline_) ||
        !make_pipe(kRtLocalShadowResolveCompSpv, sizeof(kRtLocalShadowResolveCompSpv), res_b, 4,
                   sizeof(RtLocalShadowResolvePushConstants), rt_local_shadow_resolve_dsl_,
                   rt_local_shadow_resolve_layout_, rt_local_shadow_resolve_pipeline_)) {
        return false;
    }

    VkDescriptorPoolSize pool_sizes[3]{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3u * kRtLocalShadowUnpackDescRing};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2u * kRtLocalShadowUnpackDescRing};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3u * kRtLocalShadowUnpackDescRing};

    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 2u * kRtLocalShadowUnpackDescRing;
    pool_ci.poolSizeCount = 3;
    pool_ci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device_, &pool_ci, nullptr, &rt_local_shadow_composite_pool_) != VK_SUCCESS)
        return false;

    VkDescriptorSetLayout scan_layouts[kRtLocalShadowUnpackDescRing];
    VkDescriptorSetLayout res_layouts[kRtLocalShadowUnpackDescRing];
    for (uint32_t i = 0; i < kRtLocalShadowUnpackDescRing; ++i) {
        scan_layouts[i] = rt_local_shadow_scan_dsl_;
        res_layouts[i] = rt_local_shadow_resolve_dsl_;
    }

    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = rt_local_shadow_composite_pool_;
    ds_ai.descriptorSetCount = kRtLocalShadowUnpackDescRing;
    ds_ai.pSetLayouts = scan_layouts;
    if (vkAllocateDescriptorSets(device_, &ds_ai, rt_local_shadow_scan_sets_) != VK_SUCCESS)
        return false;
    ds_ai.pSetLayouts = res_layouts;
    if (vkAllocateDescriptorSets(device_, &ds_ai, rt_local_shadow_resolve_sets_) != VK_SUCCESS)
        return false;

    return true;
}

bool VkDeviceContext::record_rt_local_shadow_unpack(VkCommandBuffer cmd, Image* src, VkImageView src_view, Image* dst,
                                                    VkImageView dst_view, Image* prim_tilemap,
                                                    VkImageView prim_tilemap_view, Image* sec_tilemap,
                                                    VkImageView sec_tilemap_view, Image* sec_atlas,
                                                    VkImageView sec_atlas_view) {
    if (!cmd || !src || !dst || src == dst || !src_view || !dst_view)
        return false;
    const uint32_t w = src->width;
    const uint32_t h = src->height;
    if (w == 0 || h == 0 || dst->width < w || dst->height < h)
        return false;

    auto fill_ib = [](VkImageMemoryBarrier2& b, VkImage img, VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a,
                      VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a) {
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = src_s;
        b.srcAccessMask = src_a;
        b.dstStageMask = dst_s;
        b.dstAccessMask = dst_a;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    };
    auto fill_bb = [](VkBufferMemoryBarrier2& b, VkBuffer buf, VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a,
                      VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a) {
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        b.srcStageMask = src_s;
        b.srcAccessMask = src_a;
        b.dstStageMask = dst_s;
        b.dstAccessMask = dst_a;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.buffer = buf;
        b.offset = 0;
        b.size = VK_WHOLE_SIZE;
    };

    constexpr VkPipelineStageFlags2 kImgSrcStages =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    constexpr VkAccessFlags2 kImgWriteAccess =
        VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    constexpr VkAccessFlags2 kImgConsumerAccess = kImgWriteAccess | VK_ACCESS_2_SHADER_READ_BIT |
                                                  VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;

    const bool do_composite = prim_tilemap && prim_tilemap_view && sec_tilemap && sec_tilemap_view && sec_atlas &&
                              sec_atlas_view && (src->width >= 8u) && (sec_atlas->width >= 8u) && (dst->width >= 8u) &&
                              (dst->height >= 8u);

    std::lock_guard<std::mutex> lock(rt_local_shadow_unpack_mutex_);
    if (do_composite) {
        const uint32_t prim_pitch = src->width / 8u;
        const uint32_t sec_pitch = sec_atlas->width / 8u;
        const uint32_t dst_pitch = dst->width / 8u;
        const uint32_t atlas_rows = dst->height / 8u;
        // Each worklist entry consumes one atlas tile and one X workgroup in the indirect resolve.
        const uint32_t max_slots = std::min(dst_pitch * atlas_rows, max_compute_work_group_count_x());
        if (max_slots > 0 && ensure_rt_local_shadow_composite_pipelines_locked(max_slots)) {
            const uint32_t ring_idx = rt_local_shadow_composite_set_cursor_++ % kRtLocalShadowUnpackDescRing;
            const VkDescriptorSet scan_set = rt_local_shadow_scan_sets_[ring_idx];
            const VkDescriptorSet res_set = rt_local_shadow_resolve_sets_[ring_idx];

            VkDescriptorImageInfo scan_ii[2]{};
            scan_ii[0] = {VK_NULL_HANDLE, prim_tilemap_view, VK_IMAGE_LAYOUT_GENERAL};
            scan_ii[1] = {VK_NULL_HANDLE, sec_tilemap_view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo scan_bi[2]{};
            scan_bi[0] = {rt_local_shadow_counters_buf_, 0, sizeof(VkDispatchIndirectCommand)};
            scan_bi[1] = {rt_local_shadow_worklist_buf_, 0, VK_WHOLE_SIZE};

            VkDescriptorImageInfo res_ii[3]{};
            res_ii[0] = {VK_NULL_HANDLE, src_view, VK_IMAGE_LAYOUT_GENERAL};
            res_ii[1] = {VK_NULL_HANDLE, sec_atlas_view, VK_IMAGE_LAYOUT_GENERAL};
            res_ii[2] = {VK_NULL_HANDLE, dst_view, VK_IMAGE_LAYOUT_GENERAL};
            VkDescriptorBufferInfo res_bi{rt_local_shadow_worklist_buf_, 0, VK_WHOLE_SIZE};

            VkWriteDescriptorSet wds[8]{};
            wds[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,     scan_set, 0,      0, 1,
                      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,       &scan_ii[0], nullptr,  nullptr};
            wds[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,     scan_set, 1,      0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,       &scan_ii[1], nullptr,  nullptr};
            wds[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scan_set,    2,      0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &scan_bi[0], nullptr};
            wds[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scan_set,    3,      0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &scan_bi[1], nullptr};
            wds[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,    res_set, 0,      0, 1,
                      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,       &res_ii[0], nullptr, nullptr};
            wds[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,    res_set, 1,      0, 1,
                      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,       &res_ii[1], nullptr, nullptr};
            wds[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,    res_set, 2,      0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,       &res_ii[2], nullptr, nullptr};
            wds[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, res_set, 3,      0, 1,
                      VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, &res_bi, nullptr};
            vkUpdateDescriptorSets(device_, 8, wds, 0, nullptr);

            // Prepare counters & worklist buffers and tile maps before sub-pass 1.
            // vkCmdUpdateBuffer executes in VK_PIPELINE_STAGE_2_CLEAR_BIT (part of TRANSFER_BIT).
            VkBufferMemoryBarrier2 pre_b[2]{};
            fill_bb(pre_b[0], rt_local_shadow_counters_buf_,
                    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            fill_bb(pre_b[1], rt_local_shadow_worklist_buf_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            VkImageMemoryBarrier2 pre_i[2]{};
            fill_ib(pre_i[0], prim_tilemap->image, kImgSrcStages, kImgWriteAccess,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            fill_ib(pre_i[1], sec_tilemap->image, kImgSrcStages, kImgWriteAccess,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.bufferMemoryBarrierCount = 2;
            dep.pBufferMemoryBarriers = pre_b;
            dep.imageMemoryBarrierCount = 2;
            dep.pImageMemoryBarriers = pre_i;
            vkCmdPipelineBarrier2(cmd, &dep);

            const VkDispatchIndirectCommand init_counters{0u, 1u, 1u};
            vkCmdUpdateBuffer(cmd, rt_local_shadow_counters_buf_, 0, sizeof(init_counters), &init_counters);

            VkBufferMemoryBarrier2 cnt_ready{};
            fill_bb(cnt_ready, rt_local_shadow_counters_buf_, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
            dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.bufferMemoryBarrierCount = 1;
            dep.pBufferMemoryBarriers = &cnt_ready;
            vkCmdPipelineBarrier2(cmd, &dep);

            // Sub-pass 1: scan tile maps and build active tile worklist.
            const uint32_t tw = prim_tilemap->width;
            const uint32_t th = prim_tilemap->height;
            const RtLocalShadowTileScanPushConstants scan_pc{tw, th, max_slots};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_local_shadow_scan_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_local_shadow_scan_layout_, 0, 1, &scan_set,
                                    0, nullptr);
            vkCmdPushConstants(cmd, rt_local_shadow_scan_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scan_pc),
                               &scan_pc);
            vkCmdDispatch(cmd, (tw + 15u) / 16u, (th + 15u) / 16u, 1u);

            // Mid barrier: counters -> indirect, worklist -> compute read, atlases -> compute read/write.
            VkBufferMemoryBarrier2 mid_b[2]{};
            fill_bb(mid_b[0], rt_local_shadow_counters_buf_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
            fill_bb(mid_b[1], rt_local_shadow_worklist_buf_, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            VkImageMemoryBarrier2 mid_i[3]{};
            fill_ib(mid_i[0], src->image, kImgSrcStages, kImgWriteAccess, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            fill_ib(mid_i[1], sec_atlas->image, kImgSrcStages, kImgWriteAccess, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            fill_ib(mid_i[2], dst->image, kImgSrcStages, kImgWriteAccess, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.bufferMemoryBarrierCount = 2;
            dep.pBufferMemoryBarriers = mid_b;
            dep.imageMemoryBarrierCount = 3;
            dep.pImageMemoryBarriers = mid_i;
            vkCmdPipelineBarrier2(cmd, &dep);

            // Sub-pass 2: indirectly unpack & composite only active 8x8 tiles.
            const RtLocalShadowResolvePushConstants res_pc{prim_pitch, sec_pitch,   dst_pitch,
                                                           dst->width, dst->height, max_slots};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_local_shadow_resolve_pipeline_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_local_shadow_resolve_layout_, 0, 1,
                                    &res_set, 0, nullptr);
            vkCmdPushConstants(cmd, rt_local_shadow_resolve_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(res_pc),
                               &res_pc);
            vkCmdDispatchIndirect(cmd, rt_local_shadow_counters_buf_, 0);

            // Post barrier: make both composited tile map and 8-bit linear atlas visible to TL_PS_* consumers.
            VkImageMemoryBarrier2 post_i[2]{};
            fill_ib(post_i[0], sec_tilemap->image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kImgSrcStages, kImgConsumerAccess);
            fill_ib(post_i[1], dst->image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    kImgSrcStages, kImgConsumerAccess);
            dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = 2;
            dep.pImageMemoryBarriers = post_i;
            vkCmdPipelineBarrier2(cmd, &dep);
            return true;
        }
    }

    if (!ensure_rt_local_shadow_unpack_pipeline_locked()) {
        if (!rt_local_shadow_unpack_fail_logged_) {
            rt_local_shadow_unpack_fail_logged_ = true;
            DIAG(gpu_rt_local_shadow_unpack_failed, "reason=pipeline_create_failed");
        }
        return false;
    }

    const VkDescriptorSet set =
        rt_local_shadow_unpack_sets_[rt_local_shadow_unpack_set_cursor_++ % kRtLocalShadowUnpackDescRing];

    VkDescriptorImageInfo ii[2]{};
    ii[0].imageView = src_view;
    ii[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    ii[1].imageView = dst_view;
    ii[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[0].pImageInfo = &ii[0];
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &ii[1];
    vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);

    VkImageMemoryBarrier2 pre[2]{};
    fill_ib(pre[0], src->image, kImgSrcStages, kImgWriteAccess, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fill_ib(pre[1], dst->image, kImgSrcStages, kImgWriteAccess, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    const RtLocalShadowUnpackPushConstants pc{w, h};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_local_shadow_unpack_pipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt_local_shadow_unpack_layout_, 0, 1, &set, 0,
                            nullptr);
    vkCmdPushConstants(cmd, rt_local_shadow_unpack_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (w + 15u) / 16u, (h + 15u) / 16u, 1u);

    VkImageMemoryBarrier2 post{};
    fill_ib(post, dst->image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            kImgSrcStages, kImgConsumerAccess);
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &post;
    vkCmdPipelineBarrier2(cmd, &dep);
    return true;
}

} // namespace host::gfx
