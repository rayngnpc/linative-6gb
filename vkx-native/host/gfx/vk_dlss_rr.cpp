#include "diag/diag.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>

#include "gfx/vk_backend.h"
#include "gfx/vk_dlss_internal.h"
#include "gfx/vk_dlss_state.h"

namespace host::gfx {

namespace {

constexpr uint32_t kDlssRrUnpackCompSpv[] = {
#include "dlss_rr_unpack_comp.inc"
};

constexpr uint32_t kDlssRrReactiveCompSpv[] = {
#include "dlss_rr_reactive_comp.inc"
};

struct RrReactivePushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    float scale = 2.0f;
    float threshold = 0.03f;
};
static_assert(sizeof(RrReactivePushConstants) == 16);

struct alignas(16) RrUnpackPushConstants {
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t hit_w = 0;
    uint32_t hit_h = 0;
    uint32_t flags = 0;
    float tan_half_fov_x = 1.0f;
    float tan_half_fov_y = 0.57735027f;
    float pad0 = 0.0f;
    float cam_right[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float cam_up[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    float cam_fwd[4] = {0.0f, 0.0f, 1.0f, 0.0f};
};
static_assert(sizeof(RrUnpackPushConstants) == 80);

bool allocate_reactive_desc_chunk(VkDevice device, VkDescriptorSetLayout dsl, VkDescriptorPool& out_pool,
                                  VkDescriptorSet out_sets[vk_detail::ReactiveDescPoolState::kChunkSize]) {
    constexpr uint32_t kN = vk_detail::ReactiveDescPoolState::kChunkSize;
    VkDescriptorPoolSize pool_sizes[2]{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[0].descriptorCount = 2u * kN;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[1].descriptorCount = 1u * kN;
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = kN;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool) != VK_SUCCESS)
        return false;
    VkDescriptorSetLayout set_layouts[kN];
    for (uint32_t i = 0; i < kN; ++i)
        set_layouts[i] = dsl;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = pool;
    ds_ai.descriptorSetCount = kN;
    ds_ai.pSetLayouts = set_layouts;
    if (vkAllocateDescriptorSets(device, &ds_ai, out_sets) != VK_SUCCESS) {
        vkDestroyDescriptorPool(device, pool, nullptr);
        return false;
    }
    out_pool = pool;
    return true;
}

} // namespace

bool VkDeviceContext::ensure_rr_image_locked(std::shared_ptr<FgImage>& ref, uint32_t w, uint32_t h, VkFormat fmt,
                                             VkImageUsageFlags usage) {
    std::shared_ptr<FgImage> cur;
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        cur = ref;
    }
    if (cur && cur->image != VK_NULL_HANDLE && cur->width == w && cur->height == h && cur->format == fmt)
        return true;
    FgImage next{};
    if (!create_fg_image_detached(next, w, h, fmt, usage, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, false))
        return false;
    auto next_ref = make_fg_image_ref(next);
    std::shared_ptr<FgImage> old;
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        old = std::move(ref);
        ref = std::move(next_ref);
    }
    return true;
}

void VkDeviceContext::destroy_rr_reactive_resources() {
    dlss_->rr_reactive_mask.reset();
    std::shared_ptr<vk_detail::ReactiveDescPoolState> desc_state;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        desc_state = std::move(dlss_->rr_reactive_desc_state);
        pipeline = std::exchange(dlss_->rr_reactive_pipeline, VK_NULL_HANDLE);
        layout = std::exchange(dlss_->rr_reactive_layout, VK_NULL_HANDLE);
        dsl = std::exchange(dlss_->rr_reactive_dsl, VK_NULL_HANDLE);
    }
    if (pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(device_, pipeline, nullptr);
    if (layout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(device_, layout, nullptr);
    if (desc_state)
        desc_state->destroy_all([this](VkDescriptorPool p) { vkDestroyDescriptorPool(device_, p, nullptr); });
    if (dsl != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device_, dsl, nullptr);
}

void VkDeviceContext::destroy_rr_resources() {
    dlss_detail::destroy_color_sanitize_pipeline(this, device_);
    destroy_rr_reactive_resources();
    dlss_->rr_diffuse_albedo.reset();
    dlss_->rr_specular_albedo.reset();
    dlss_->rr_normals_roughness.reset();
    dlss_->rr_specular_hit_dist.reset();
    dlss_->rr_color_before_transp.reset();
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        for (auto& img : dlss_->rr_captured_images)
            img.reset();
        dlss_->rr_captured_pre_transp.reset();
        dlss_->rr_capture_valid = false;
        dlss_->rr_capture_frame = 0;
        dlss_->rr_capture_seen_any = false;
        dlss_->rr_capture_has_hit_dist = false;
        dlss_->rr_pre_transp_valid = false;
        dlss_->rr_pre_transp_frame = 0;
        dlss_->rr_pre_transp_seen_any = false;
        dlss_->rr_pre_transp_src_image = VK_NULL_HANDLE;
        dlss_->rr_capture_w = 0;
        dlss_->rr_capture_h = 0;
        dlss_->rr_pre_transp_w = 0;
        dlss_->rr_pre_transp_h = 0;
    }
    if (dlss_->rr_unpack_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, dlss_->rr_unpack_pipeline, nullptr);
        dlss_->rr_unpack_pipeline = VK_NULL_HANDLE;
    }
    if (dlss_->rr_unpack_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, dlss_->rr_unpack_layout, nullptr);
        dlss_->rr_unpack_layout = VK_NULL_HANDLE;
    }
    if (dlss_->rr_unpack_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, dlss_->rr_unpack_pool, nullptr);
        dlss_->rr_unpack_pool = VK_NULL_HANDLE;
    }
    for (auto& s : dlss_->rr_unpack_sets)
        s = VK_NULL_HANDLE;
    if (dlss_->rr_unpack_dsl != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, dlss_->rr_unpack_dsl, nullptr);
        dlss_->rr_unpack_dsl = VK_NULL_HANDLE;
    }
    dlss_->rr_unpack_set_cursor = 0;
}

bool VkDeviceContext::ensure_rr_unpack_pipeline_locked() {
    if (dlss_->rr_unpack_pipeline != VK_NULL_HANDLE)
        return true;

    VkDescriptorSetLayoutBinding bindings[9]{};
    for (uint32_t i = 0; i < 5; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    for (uint32_t i = 5; i < 9; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = 9;
    dsl_ci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &dlss_->rr_unpack_dsl) != VK_SUCCESS) {
        destroy_rr_resources();
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(RrUnpackPushConstants);
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &dlss_->rr_unpack_dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &dlss_->rr_unpack_layout) != VK_SUCCESS) {
        destroy_rr_resources();
        return false;
    }

    VkDescriptorPoolSize pool_sizes[2]{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[0].descriptorCount = 5u * DlssState::kRrUnpackDescRing;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[1].descriptorCount = 4u * DlssState::kRrUnpackDescRing;
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = DlssState::kRrUnpackDescRing;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device_, &pool_ci, nullptr, &dlss_->rr_unpack_pool) != VK_SUCCESS) {
        destroy_rr_resources();
        return false;
    }

    VkDescriptorSetLayout set_layouts[DlssState::kRrUnpackDescRing];
    for (uint32_t i = 0; i < DlssState::kRrUnpackDescRing; ++i)
        set_layouts[i] = dlss_->rr_unpack_dsl;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = dlss_->rr_unpack_pool;
    ds_ai.descriptorSetCount = DlssState::kRrUnpackDescRing;
    ds_ai.pSetLayouts = set_layouts;
    if (vkAllocateDescriptorSets(device_, &ds_ai, dlss_->rr_unpack_sets) != VK_SUCCESS) {
        destroy_rr_resources();
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm_ci.codeSize = sizeof(kDlssRrUnpackCompSpv);
    sm_ci.pCode = kDlssRrUnpackCompSpv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        destroy_rr_resources();
        return false;
    }

    VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = mod;
    cp_ci.stage.pName = "main";
    cp_ci.layout = dlss_->rr_unpack_layout;
    const VkResult res =
        vkCreateComputePipelines(device_, pipeline_cache_, 1, &cp_ci, nullptr, &dlss_->rr_unpack_pipeline);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        destroy_rr_resources();
        return false;
    }
    return true;
}

bool VkDeviceContext::ensure_rr_reactive_pipeline_locked() {
    if (dlss_->rr_reactive_pipeline != VK_NULL_HANDLE)
        return true;

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet sets[DlssState::kRrUnpackDescRing]{};
    VkPipeline pipeline = VK_NULL_HANDLE;
    auto cleanup = [&]() {
        if (pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(device_, pipeline, nullptr);
        if (layout != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(device_, layout, nullptr);
        if (pool != VK_NULL_HANDLE)
            vkDestroyDescriptorPool(device_, pool, nullptr);
        if (dsl != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(device_, dsl, nullptr);
    };

    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dsl_ci.bindingCount = 3;
    dsl_ci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &dsl) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(RrReactivePushConstants);
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &layout) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    if (!allocate_reactive_desc_chunk(device_, dsl, pool, sets)) {
        cleanup();
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm_ci.codeSize = sizeof(kDlssRrReactiveCompSpv);
    sm_ci.pCode = kDlssRrReactiveCompSpv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        cleanup();
        return false;
    }

    VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = mod;
    cp_ci.stage.pName = "main";
    cp_ci.layout = layout;
    const VkResult res = vkCreateComputePipelines(device_, pipeline_cache_, 1, &cp_ci, nullptr, &pipeline);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        cleanup();
        return false;
    }
    auto desc_state = std::make_shared<vk_detail::ReactiveDescPoolState>();
    desc_state->init_initial_chunk(pool, sets);
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        dlss_->rr_reactive_dsl = dsl;
        dlss_->rr_reactive_layout = layout;
        dlss_->rr_reactive_desc_state = std::move(desc_state);
        dlss_->rr_reactive_pipeline = pipeline;
    }
    return true;
}

VkDeviceContext::DlssRrImagesForTest VkDeviceContext::dlss_rr_images_for_test() const noexcept {
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    DlssRrImagesForTest out{};
    out.diffuse_albedo = dlss_->rr_diffuse_albedo ? dlss_->rr_diffuse_albedo->image : VK_NULL_HANDLE;
    out.specular_albedo = dlss_->rr_specular_albedo ? dlss_->rr_specular_albedo->image : VK_NULL_HANDLE;
    out.normals_roughness = dlss_->rr_normals_roughness ? dlss_->rr_normals_roughness->image : VK_NULL_HANDLE;
    out.specular_hit_dist = dlss_->rr_specular_hit_dist ? dlss_->rr_specular_hit_dist->image : VK_NULL_HANDLE;
    out.reactive_mask = dlss_->rr_reactive_mask ? dlss_->rr_reactive_mask->image : VK_NULL_HANDLE;
    out.width = dlss_->rr_diffuse_albedo ? dlss_->rr_diffuse_albedo->width : 0u;
    out.height = dlss_->rr_diffuse_albedo ? dlss_->rr_diffuse_albedo->height : 0u;
    out.reactive_width = dlss_->rr_reactive_mask ? dlss_->rr_reactive_mask->width : 0u;
    out.reactive_height = dlss_->rr_reactive_mask ? dlss_->rr_reactive_mask->height : 0u;
    out.has_hit_dist = dlss_->rr_capture_has_hit_dist;
    return out;
}

bool VkDeviceContext::dlss_rr_record_capture(VkCommandBuffer cmd, const DlssRrCaptureDesc& op, VkImageView g0_view,
                                             bool g0_sw_srgb_decode, VkImageView g1_view, VkImageView g2_view,
                                             VkImageView depth_view, VkImageView hit_view, uint32_t hit_w,
                                             uint32_t hit_h, Recording::DlssRrCommit* out_commit) {
    if (!op.gbuf0_albedo || !op.gbuf1_normal_rough || !op.gbuf2_specular || !op.depth)
        return false;
    if (!g0_view || !g1_view || !g2_view || !depth_view)
        return false;
    const uint32_t w = op.gbuf0_albedo->width;
    const uint32_t h = op.gbuf0_albedo->height;
    if (w == 0 || h == 0 || op.gbuf1_normal_rough->width != w || op.gbuf1_normal_rough->height != h ||
        op.gbuf2_specular->width != w || op.gbuf2_specular->height != h || op.depth->width != w ||
        op.depth->height != h) {
        if (__builtin_expect(dlss_hook_checker_.enabled(), 0)) {
            std::lock_guard<std::mutex> dl(dlss_->mutex);
            if (dlss_sr_active_ && dlss_rr_available_ && config_.dlss_rr && dlss_->ngx_dlss.initialized()) {
                DlssRrCaptureCheckInput cin{};
                cin.gbuf0_w = w;
                cin.gbuf0_h = h;
                cin.gbuf1_w = op.gbuf1_normal_rough->width;
                cin.gbuf1_h = op.gbuf1_normal_rough->height;
                cin.gbuf2_w = op.gbuf2_specular->width;
                cin.gbuf2_h = op.gbuf2_specular->height;
                cin.depth_w = op.depth->width;
                cin.depth_h = op.depth->height;
                dlss_hook_checker_.check_rr_capture(frame_number(), cin);
            }
        }
        return false;
    }

    std::unique_lock<std::mutex> dl(dlss_->mutex);
    if (!dlss_sr_active_ || !dlss_rr_available_ || !config_.dlss_rr || !dlss_->ngx_dlss.initialized())
        return false;
    if (!ensure_rr_unpack_pipeline_locked())
        return false;

    const VkImageUsageFlags rr_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!ensure_rr_image_locked(dlss_->rr_diffuse_albedo, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rr_usage) ||
        !ensure_rr_image_locked(dlss_->rr_specular_albedo, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rr_usage) ||
        !ensure_rr_image_locked(dlss_->rr_normals_roughness, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, rr_usage) ||
        !ensure_rr_image_locked(dlss_->rr_specular_hit_dist, w, h, VK_FORMAT_R16_SFLOAT, rr_usage)) {
        return false;
    }
    auto diff_ref = dlss_->rr_diffuse_albedo;
    auto spec_ref = dlss_->rr_specular_albedo;
    auto norm_ref = dlss_->rr_normals_roughness;
    auto hit_ref = dlss_->rr_specular_hit_dist;

    const bool has_hit = (hit_view != VK_NULL_HANDLE && hit_w > 0 && hit_h > 0 && op.specular_hit_dist != nullptr);
    const VkDescriptorSet set = dlss_->rr_unpack_sets[dlss_->rr_unpack_set_cursor++ % DlssState::kRrUnpackDescRing];
    VkDescriptorImageInfo infos[9]{};
    infos[0] = {VK_NULL_HANDLE, g0_view, VK_IMAGE_LAYOUT_GENERAL};
    infos[1] = {VK_NULL_HANDLE, g1_view, VK_IMAGE_LAYOUT_GENERAL};
    infos[2] = {VK_NULL_HANDLE, g2_view, VK_IMAGE_LAYOUT_GENERAL};
    infos[3] = {VK_NULL_HANDLE, depth_view, VK_IMAGE_LAYOUT_GENERAL};
    infos[4] = {VK_NULL_HANDLE, has_hit ? hit_view : depth_view, VK_IMAGE_LAYOUT_GENERAL};
    infos[5] = {VK_NULL_HANDLE, diff_ref->view, VK_IMAGE_LAYOUT_GENERAL};
    infos[6] = {VK_NULL_HANDLE, spec_ref->view, VK_IMAGE_LAYOUT_GENERAL};
    infos[7] = {VK_NULL_HANDLE, norm_ref->view, VK_IMAGE_LAYOUT_GENERAL};
    infos[8] = {VK_NULL_HANDLE, hit_ref->view, VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[9]{};
    for (uint32_t i = 0; i < 9; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = (i < 5) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device_, 9, writes, 0, nullptr);

    using dlss_detail::fill_dlss_image_barrier;
    VkImageMemoryBarrier2 pre[9]{};
    uint32_t pre_n = 0;
    fill_dlss_image_barrier(pre[pre_n++], op.gbuf0_albedo->image, op.gbuf0_albedo->aspects,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fill_dlss_image_barrier(pre[pre_n++], op.gbuf1_normal_rough->image, op.gbuf1_normal_rough->aspects,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fill_dlss_image_barrier(pre[pre_n++], op.gbuf2_specular->image, op.gbuf2_specular->aspects,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fill_dlss_image_barrier(pre[pre_n++], op.depth->image, op.depth->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (has_hit) {
        fill_dlss_image_barrier(pre[pre_n++], op.specular_hit_dist->image, op.specular_hit_dist->aspects,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    fill_dlss_image_barrier(pre[pre_n++], diff_ref->image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    fill_dlss_image_barrier(pre[pre_n++], spec_ref->image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    fill_dlss_image_barrier(pre[pre_n++], norm_ref->image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    fill_dlss_image_barrier(pre[pre_n++], hit_ref->image, VK_IMAGE_ASPECT_COLOR_BIT,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = pre_n;
    dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    RrUnpackPushConstants pc{};
    pc.render_w = w;
    pc.render_h = h;
    pc.hit_w = has_hit ? hit_w : 0;
    pc.hit_h = has_hit ? hit_h : 0;
    if (g0_sw_srgb_decode)
        pc.flags |= 1u;
    if (has_hit) {
        pc.flags |= 2u;
        if (op.has_sr_ray_seed) {
            pc.flags |= (uint32_t(op.sr_ray_seed_x & 1u) << 3u) | (uint32_t(op.sr_ray_seed_y & 1u) << 4u);
        }
    }

    // Prefer frame-paired render-thread viewport matrices (TLS->current_viewport at DL_LIGHTING pass 0x4b) over the
    // update-thread fallback snapshot so Render running 1 frame behind Update never mixes frame N+1 matrices into frame
    // N.
    const CameraMatricesSnapshot cam = op.camera.valid ? op.camera : camera_matrices();
    auto extract_cam_basis = [](const float m[16], const float v2c[16], float r[3], float u[3], float f[3],
                                float& proj_off_x, float& proj_off_y, float& v2c_tan_x, float& v2c_tan_y) noexcept {
        const float row_t = std::fabs(m[3]) + std::fabs(m[7]) + std::fabs(m[11]);
        const float col_t = std::fabs(m[12]) + std::fabs(m[13]) + std::fabs(m[14]);
        if (row_t > col_t) {
            r[0] = m[0];
            r[1] = m[1];
            r[2] = m[2];
            u[0] = m[4];
            u[1] = m[5];
            u[2] = m[6];
            f[0] = m[8];
            f[1] = m[9];
            f[2] = m[10];
        } else {
            r[0] = m[0];
            r[1] = m[4];
            r[2] = m[8];
            u[0] = m[1];
            u[1] = m[5];
            u[2] = m[9];
            f[0] = m[2];
            f[1] = m[6];
            f[2] = m[10];
        }
        // the title builds row-vector right-handed perspective ViewToClip (`grcViewport_RebuildPerspective` 0x144fa2370:
        // v2c[11] = -1 => clip.w = -view.z, v2c[8..9] = jitter + center offset), so camera forward is `-Z_view`
        // (`-f`), not `+Z_view`. Derive forward sign and projection offsets directly from `v2c` when present so both
        // RH (`v2c[11] < 0`) and LH (`v2c[11] > 0` / col-vector `v2c[14] > 0`) projections reconstruct the exact ray.
        float w_sign = -1.0f; // the title right-handed default
        proj_off_x = 0.0f;
        proj_off_y = 0.0f;
        v2c_tan_x = 0.0f;
        v2c_tan_y = 0.0f;
        const bool v2c_has_proj =
            std::isfinite(v2c[0]) && std::isfinite(v2c[5]) && std::fabs(v2c[0]) > 1e-5f && std::fabs(v2c[5]) > 1e-5f;
        if (v2c_has_proj && std::fabs(v2c[15]) < 1e-4f) {
            const bool row_vec_proj =
                std::fabs(v2c[11]) > 0.5f && std::fabs(v2c[3]) < 1e-4f && std::fabs(v2c[7]) < 1e-4f;
            const bool col_vec_proj =
                !row_vec_proj && std::fabs(v2c[14]) > 0.5f && std::fabs(v2c[12]) < 1e-4f && std::fabs(v2c[13]) < 1e-4f;
            if (row_vec_proj) {
                w_sign = (v2c[11] < 0.0f) ? -1.0f : 1.0f;
                proj_off_x = std::isfinite(v2c[8]) ? (-w_sign * v2c[8]) : 0.0f;
                proj_off_y = std::isfinite(v2c[9]) ? (-w_sign * v2c[9]) : 0.0f;
                v2c_tan_x = 1.0f / v2c[0];
                v2c_tan_y = 1.0f / v2c[5];
            } else if (col_vec_proj) {
                w_sign = (v2c[14] < 0.0f) ? -1.0f : 1.0f;
                proj_off_x = std::isfinite(v2c[2]) ? (-w_sign * v2c[2]) : 0.0f;
                proj_off_y = std::isfinite(v2c[6]) ? (-w_sign * v2c[6]) : 0.0f;
                v2c_tan_x = 1.0f / v2c[0];
                v2c_tan_y = 1.0f / v2c[5];
            }
        }
        f[0] *= w_sign;
        f[1] *= w_sign;
        f[2] *= w_sign;
    };
    if (cam.valid) {
        float r[3], u[3], f[3];
        float proj_off_x = 0.0f, proj_off_y = 0.0f, v2c_tan_x = 0.0f, v2c_tan_y = 0.0f;
        extract_cam_basis(cam.world_to_view, cam.view_to_clip, r, u, f, proj_off_x, proj_off_y, v2c_tan_x, v2c_tan_y);
        if (__builtin_expect(dlss_hook_checker_.enabled(), 0)) {
            DlssRrCaptureCheckInput cin{};
            cin.gbuf0_w = w;
            cin.gbuf0_h = h;
            cin.gbuf1_w = op.gbuf1_normal_rough->width;
            cin.gbuf1_h = op.gbuf1_normal_rough->height;
            cin.gbuf2_w = op.gbuf2_specular->width;
            cin.gbuf2_h = op.gbuf2_specular->height;
            cin.depth_w = op.depth->width;
            cin.depth_h = op.depth->height;
            cin.has_camera = true;
            std::memcpy(cin.cam_right, r, sizeof(r));
            std::memcpy(cin.cam_up, u, sizeof(u));
            std::memcpy(cin.cam_fwd, f, sizeof(f));
            if (!std::isfinite(cam.fov_y_deg)) {
                cin.tan_half_fov_y = cam.fov_y_deg;
            } else if (cam.fov_y_deg <= 0.0f || cam.fov_y_deg >= 180.0f) {
                cin.tan_half_fov_y = -1.0f;
            } else {
                cin.tan_half_fov_y = std::tan(cam.fov_y_deg * (3.14159265358979323846f / 360.0f));
            }
            if (!std::isfinite(cam.aspect)) {
                cin.tan_half_fov_x = cam.aspect;
            } else if (cam.aspect <= 0.0f) {
                cin.tan_half_fov_x = -1.0f;
            } else {
                cin.tan_half_fov_x = cin.tan_half_fov_y * cam.aspect;
            }
            dlss_hook_checker_.check_rr_capture(frame_number(), cin);
        }
        if (cam.fov_y_deg > 1.0f && cam.fov_y_deg < 179.0f && cam.aspect > 0.1f) {
            const float r_len = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
            const float u_len = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
            const float f_len = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
            if (r_len > 1e-4f && u_len > 1e-4f && f_len > 1e-4f) {
                pc.cam_right[0] = r[0] / r_len;
                pc.cam_right[1] = r[1] / r_len;
                pc.cam_right[2] = r[2] / r_len;
                pc.cam_right[3] = proj_off_x;
                pc.cam_up[0] = u[0] / u_len;
                pc.cam_up[1] = u[1] / u_len;
                pc.cam_up[2] = u[2] / u_len;
                pc.cam_up[3] = proj_off_y;
                pc.cam_fwd[0] = f[0] / f_len;
                pc.cam_fwd[1] = f[1] / f_len;
                pc.cam_fwd[2] = f[2] / f_len;
                const float half_rad = cam.fov_y_deg * (3.14159265358979323846f / 360.0f);
                pc.tan_half_fov_y = (v2c_tan_y > 1e-5f) ? v2c_tan_y : std::tan(half_rad);
                pc.tan_half_fov_x = (v2c_tan_x > 1e-5f) ? v2c_tan_x : (pc.tan_half_fov_y * cam.aspect);
                pc.flags |= 4u;
            }
        }
    } else if (__builtin_expect(dlss_hook_checker_.enabled(), 0)) {
        DlssRrCaptureCheckInput cin{};
        cin.gbuf0_w = w;
        cin.gbuf0_h = h;
        cin.gbuf1_w = op.gbuf1_normal_rough->width;
        cin.gbuf1_h = op.gbuf1_normal_rough->height;
        cin.gbuf2_w = op.gbuf2_specular->width;
        cin.gbuf2_h = op.gbuf2_specular->height;
        cin.depth_w = op.depth->width;
        cin.depth_h = op.depth->height;
        cin.has_camera = false;
        dlss_hook_checker_.check_rr_capture(frame_number(), cin);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->rr_unpack_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->rr_unpack_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, dlss_->rr_unpack_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (w + 7u) / 8u, (h + 7u) / 8u, 1u);

    VkImageMemoryBarrier2 post[4]{};
    fill_dlss_image_barrier(post[0], diff_ref->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    fill_dlss_image_barrier(post[1], spec_ref->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    fill_dlss_image_barrier(post[2], norm_ref->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    fill_dlss_image_barrier(post[3], hit_ref->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    dep.imageMemoryBarrierCount = 4;
    dep.pImageMemoryBarriers = post;
    vkCmdPipelineBarrier2(cmd, &dep);

    if (out_commit) {
        out_commit->width = w;
        out_commit->height = h;
        out_commit->has_hit_dist = has_hit;
        out_commit->images[0] = std::move(diff_ref);
        out_commit->images[1] = std::move(spec_ref);
        out_commit->images[2] = std::move(norm_ref);
        out_commit->images[3] = std::move(hit_ref);
    }
    return true;
}

bool VkDeviceContext::dlss_rr_record_pre_transp_capture(VkCommandBuffer cmd, Image* hdr_color,
                                                        Recording::DlssRrPreTranspCommit* out_commit) {
    if (!config_.display.dlss_rr_pretransp)
        return false;
    std::unique_lock<std::mutex> dl(dlss_->mutex);
    if (!dlss_sr_active_ || !dlss_ngx_initialized())
        return false;
    if (!hdr_color || hdr_color->image == VK_NULL_HANDLE || hdr_color->width == 0 || hdr_color->height == 0 ||
        hdr_color->samples != 1 || (hdr_color->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
        if (!dlss_->rr_pre_transp_fail_logged) {
            dlss_->rr_pre_transp_fail_logged = true;
            DIAG(gpu_dlss_failed, "type=rr_pretransp_capture reason=invalid_source");
        }
        return false;
    }
    const VkImageUsageFlags pt_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        (hdr_color->format == VK_FORMAT_R16G16B16A16_SFLOAT ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
    if (!ensure_rr_image_locked(dlss_->rr_color_before_transp, hdr_color->width, hdr_color->height, hdr_color->format,
                                pt_usage)) {
        return false;
    }
    auto pt_ref = dlss_->rr_color_before_transp;
    if (!dlss_sr_active_ || !dlss_ngx_initialized() || !pt_ref || pt_ref->image == VK_NULL_HANDLE ||
        pt_ref->view == VK_NULL_HANDLE) {
        return false;
    }

    using dlss_detail::fill_dlss_image_barrier;
    VkImageMemoryBarrier2 pre[2]{};
    fill_dlss_image_barrier(pre[0], hdr_color->image, hdr_color->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    fill_dlss_image_barrier(pre[1], pt_ref->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkImageCopy copy{};
    copy.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.extent = {hdr_color->width, hdr_color->height, 1};
    vkCmdCopyImage(cmd, hdr_color->image, VK_IMAGE_LAYOUT_GENERAL, pt_ref->image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);

    VkImageMemoryBarrier2 post{};
    fill_dlss_image_barrier(post, pt_ref->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &post;
    vkCmdPipelineBarrier2(cmd, &dep);

    if (out_commit) {
        out_commit->src_image = hdr_color->image;
        out_commit->width = hdr_color->width;
        out_commit->height = hdr_color->height;
        out_commit->target = std::move(pt_ref);
    }
    return true;
}

void VkDeviceContext::dlss_rr_commit_captures_submit(const std::vector<Recording::DlssRrCommit>& commits,
                                                     uint64_t enqueue_frame) {
    if (commits.empty())
        return;
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    for (const Recording::DlssRrCommit& c : commits) {
        dlss_->rr_capture_valid = true;
        dlss_->rr_capture_frame = enqueue_frame;
        dlss_->rr_capture_seen_any = true;
        dlss_->rr_capture_has_hit_dist = c.has_hit_dist;
        dlss_->rr_capture_w = c.width;
        dlss_->rr_capture_h = c.height;
        for (size_t i = 0; i < 4; ++i)
            dlss_->rr_captured_images[i] = c.images[i];
        dlss_->rr_capture_count.fetch_add(1, std::memory_order_relaxed);
    }
}

void VkDeviceContext::dlss_rr_commit_pre_transp_captures_submit(
    const std::vector<Recording::DlssRrPreTranspCommit>& commits, uint64_t enqueue_frame) {
    if (commits.empty())
        return;
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    for (const Recording::DlssRrPreTranspCommit& c : commits) {
        dlss_->rr_pre_transp_src_image = c.src_image;
        dlss_->rr_captured_pre_transp = c.target;
        dlss_->rr_pre_transp_valid = true;
        dlss_->rr_pre_transp_frame = enqueue_frame;
        dlss_->rr_pre_transp_seen_any = true;
        dlss_->rr_pre_transp_w = c.width;
        dlss_->rr_pre_transp_h = c.height;
        dlss_->rr_pre_transp_capture_count.fetch_add(1, std::memory_order_relaxed);
    }
}

bool VkDeviceContext::DlssState::synthesize_reactive_mask_locked(
    VkDeviceContext& ctx, VkCommandBuffer cmd, Retire& entry, const DlssImageResource& post_color, uint32_t cur_rw,
    uint32_t cur_rh, const std::shared_ptr<vk_detail::FgImage>& pre_transp,
    const std::shared_ptr<vk_detail::FgImage>& reactive_dst, DlssImageResource& out_bias_mask) {
    auto& dlss = *ctx.dlss_;
    if (out_bias_mask.valid() || ctx.device_ == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE ||
        post_color.image == VK_NULL_HANDLE || post_color.view == VK_NULL_HANDLE ||
        dlss.rr_reactive_pipeline == VK_NULL_HANDLE || dlss.rr_reactive_dsl == VK_NULL_HANDLE ||
        !dlss.rr_reactive_desc_state || !reactive_dst || reactive_dst->image == VK_NULL_HANDLE ||
        reactive_dst->view == VK_NULL_HANDLE || !pre_transp || pre_transp->image == VK_NULL_HANDLE ||
        pre_transp->view == VK_NULL_HANDLE) {
        return false;
    }
    const uint32_t react_w = std::min({pre_transp->width, post_color.width, reactive_dst->width});
    const uint32_t react_h = std::min({pre_transp->height, post_color.height, reactive_dst->height});
    if (react_w < cur_rw || react_h < cur_rh)
        return false;

    const auto acq = dlss.rr_reactive_desc_state->acquire(
        [&](VkDescriptorPool& new_pool, VkDescriptorSet new_sets[vk_detail::ReactiveDescPoolState::kChunkSize]) {
            return allocate_reactive_desc_chunk(ctx.device_, dlss.rr_reactive_dsl, new_pool, new_sets);
        });
    if (acq.set == VK_NULL_HANDLE)
        return false;
    auto lease = std::make_shared<vk_detail::ReactiveDescLease>(dlss.rr_reactive_desc_state, acq.slot);

    const VkImageLayout after_layout = post_color.current_layout;
    const VkImageAspectFlags after_aspect =
        post_color.barrier_aspect_mask ? post_color.barrier_aspect_mask : post_color.subresource_range.aspectMask;
    const VkDescriptorSet rset = acq.set;
    VkDescriptorImageInfo rinfos[3]{};
    rinfos[0] = {VK_NULL_HANDLE, pre_transp->view, VK_IMAGE_LAYOUT_GENERAL};
    rinfos[1] = {VK_NULL_HANDLE, post_color.view, after_layout};
    rinfos[2] = {VK_NULL_HANDLE, reactive_dst->view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet rwrites[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        rwrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        rwrites[i].dstSet = rset;
        rwrites[i].dstBinding = i;
        rwrites[i].descriptorCount = 1;
        rwrites[i].descriptorType = (i < 2) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        rwrites[i].pImageInfo = &rinfos[i];
    }
    vkUpdateDescriptorSets(ctx.device_, 3, rwrites, 0, nullptr);

    using dlss_detail::fill_dlss_image_barrier;
    VkImageMemoryBarrier2 rpre[3]{};
    fill_dlss_image_barrier(rpre[0], pre_transp->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fill_dlss_image_barrier(rpre[1], post_color.image, after_aspect, after_layout, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    fill_dlss_image_barrier(rpre[2], reactive_dst->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    VkDependencyInfo rdep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    rdep.imageMemoryBarrierCount = 3;
    rdep.pImageMemoryBarriers = rpre;
    vkCmdPipelineBarrier2(cmd, &rdep);

    RrReactivePushConstants rpc{};
    rpc.width = react_w;
    rpc.height = react_h;
    rpc.scale = 2.0f;
    rpc.threshold = 0.03f;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss.rr_reactive_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss.rr_reactive_layout, 0, 1, &rset, 0, nullptr);
    vkCmdPushConstants(cmd, dlss.rr_reactive_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
    vkCmdDispatch(cmd, (react_w + 7u) / 8u, (react_h + 7u) / 8u, 1u);

    VkImageMemoryBarrier2 rpost{};
    fill_dlss_image_barrier(rpost, reactive_dst->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    rdep.imageMemoryBarrierCount = 1;
    rdep.pImageMemoryBarriers = &rpost;
    vkCmdPipelineBarrier2(cmd, &rdep);

    entry.callbacks.push_back([lease, pre_transp, reactive_dst]() mutable { lease->release(); });
    out_bias_mask = reactive_dst->as_dlss_resource();
    dlss.rr_synth_reactive_count.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool VkDeviceContext::DlssState::submit_record_evaluate_rr_locked(
    VkDeviceContext& ctx, VkCommandBuffer cmd, const Recording::DlssEvalOp& eval_op, uint64_t enqueue_frame,
    Retire& entry, const std::shared_ptr<vk_detail::FgImage>& rr_diff,
    const std::shared_ptr<vk_detail::FgImage>& rr_spec, const std::shared_ptr<vk_detail::FgImage>& rr_norm,
    const std::shared_ptr<vk_detail::FgImage>& rr_hit, const std::shared_ptr<vk_detail::FgImage>& rr_pt,
    const std::shared_ptr<vk_detail::FgImage>& rr_react) {
    auto& dlss = *ctx.dlss_;
    const DlssEvaluateDesc& op = eval_op.op;
    const DlssSrEvalParams& eval_params = eval_op.eval_params;
    const uint32_t cur_rw = eval_op.cur_rw;
    const uint32_t cur_rh = eval_op.cur_rh;
    const uint32_t target_w = eval_op.target_w;
    const uint32_t target_h = eval_op.target_h;

    const bool has_hit_dist = dlss.rr_capture_has_hit_dist && rr_hit && rr_hit->image != VK_NULL_HANDLE &&
                              rr_hit->width >= cur_rw && rr_hit->height >= cur_rh;
    bool has_pre_transp = ctx.config_.display.dlss_rr_pretransp && dlss.rr_pre_transp_valid && rr_pt &&
                          rr_pt->image != VK_NULL_HANDLE && dlss.rr_pre_transp_w >= cur_rw &&
                          dlss.rr_pre_transp_h >= cur_rh;
    const VkImage captured_pre_transp_src = dlss.rr_pre_transp_src_image;
    dlss.rr_capture_valid = false;
    dlss.rr_pre_transp_valid = false;
    dlss.rr_pre_transp_src_image = VK_NULL_HANDLE;
    for (auto& img : dlss.rr_captured_images)
        img.reset();
    dlss.rr_captured_pre_transp.reset();
    if (has_pre_transp && captured_pre_transp_src != eval_params.color.image) {
        has_pre_transp = false;
        dlss.rr_pre_transp_mismatch_count.fetch_add(1, std::memory_order_relaxed);
        if (!dlss.rr_pre_transp_mismatch_logged) {
            dlss.rr_pre_transp_mismatch_logged = true;
            DIAG(gpu_dlss_failed, "type=rr_pretransp_mismatch captured=%#llx eval_color=%#llx",
                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(captured_pre_transp_src)),
                 static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(eval_params.color.image)));
        }
    }

    DlssRrEvalParams rr_eval{};
    rr_eval.color = eval_params.color;
    rr_eval.depth = eval_params.depth;
    rr_eval.motion_vectors = eval_params.motion_vectors;
    rr_eval.output = eval_params.output;
    rr_eval.exposure = eval_params.exposure;
    rr_eval.bias_current_color_mask = eval_params.bias_current_color_mask;
    rr_eval.diffuse_albedo = rr_diff->as_dlss_resource();
    rr_eval.specular_albedo = rr_spec->as_dlss_resource();
    rr_eval.normals = rr_norm->as_dlss_resource();
    if (has_hit_dist)
        rr_eval.specular_hit_distance = rr_hit->as_dlss_resource();
    bool synth_reactive = false;
    uint32_t pre_transp_w = 0;
    uint32_t pre_transp_h = 0;
    if (has_pre_transp) {
        pre_transp_w = rr_pt->width;
        pre_transp_h = rr_pt->height;
        rr_eval.color_before_transparency = rr_pt->as_dlss_resource();
        rr_eval.color_after_transparency = eval_params.color;
        dlss.rr_pre_transp_bound_count.fetch_add(1, std::memory_order_relaxed);

        // Synthesize a reactive mask (BiasCurrentColorMask) from the pre/post-transparency linear HDR delta when
        // the game did not provide an explicit reactive mask (shipped Xbox game passes null for FSR reactive).
        synth_reactive = synthesize_reactive_mask_locked(ctx, cmd, entry, eval_params.color, cur_rw, cur_rh, rr_pt,
                                                         rr_react, rr_eval.bias_current_color_mask);
    }

    if (eval_op.has_camera_matrices) {
        rr_eval.has_camera_matrices = true;
        std::memcpy(rr_eval.world_to_view, eval_op.world_to_view, sizeof(rr_eval.world_to_view));
        std::memcpy(rr_eval.view_to_clip, eval_op.view_to_clip, sizeof(rr_eval.view_to_clip));
    } else {
        const CameraMatricesSnapshot cam = ctx.camera_matrices();
        if (cam.valid) {
            rr_eval.has_camera_matrices = true;
            std::memcpy(rr_eval.world_to_view, cam.world_to_view, sizeof(rr_eval.world_to_view));
            std::memcpy(rr_eval.view_to_clip, cam.view_to_clip, sizeof(rr_eval.view_to_clip));
            if (cam.has_normalized_jitter) {
                rr_eval.view_to_clip[8] -= cam.normalized_jitter[0];
                rr_eval.view_to_clip[9] -= cam.normalized_jitter[1];
            }
        }
    }

    rr_eval.render_subrect_width = cur_rw;
    rr_eval.render_subrect_height = cur_rh;
    rr_eval.jitter_offset_x = eval_params.jitter_offset_x;
    rr_eval.jitter_offset_y = eval_params.jitter_offset_y;
    rr_eval.mv_scale_x = eval_params.mv_scale_x;
    rr_eval.mv_scale_y = eval_params.mv_scale_y;
    rr_eval.pre_exposure = eval_params.pre_exposure;
    rr_eval.exposure_scale = eval_params.exposure_scale;
    rr_eval.frame_time_delta_ms = eval_params.frame_time_delta_ms;
    rr_eval.reset = eval_params.reset || dlss.rr_needs_first_eval_reset;
    rr_eval.manage_barriers = eval_params.manage_barriers;

    // Sanitize RGBA16F HDR color in-place (NaN / Inf / negative -> 0.0) AFTER reactive-mask synthesis (which has
    // its own NaN/Inf guard so sanitized pixels never look like false transparency deltas) and immediately BEFORE
    // DLSS-RR evaluation so corrupt shading pixels cannot poison DLSS-RR's temporal feedback or spatial pyramid.
    if (!dlss.test_ops && ctx.device_ != VK_NULL_HANDLE && eval_params.color.format == VK_FORMAT_R16G16B16A16_SFLOAT &&
        op.color && (op.color->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0) {
        const VkImageAspectFlags color_aspect = eval_params.color.barrier_aspect_mask
                                                    ? eval_params.color.barrier_aspect_mask
                                                    : eval_params.color.subresource_range.aspectMask;
        dlss_detail::dispatch_color_sanitize_in_place(
            &ctx, ctx.device_, cmd, eval_params.color.image, eval_params.color.view, color_aspect,
            eval_params.color.current_layout, std::min(cur_rw, eval_params.color.width),
            std::min(cur_rh, eval_params.color.height));
    }
    if (!dlss.test_ops && ctx.device_ != VK_NULL_HANDLE && has_pre_transp && rr_pt &&
        rr_pt->format == VK_FORMAT_R16G16B16A16_SFLOAT) {
        dlss_detail::dispatch_color_sanitize_in_place(&ctx, ctx.device_, cmd, rr_pt->image, rr_pt->view,
                                                      VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                                                      std::min(cur_rw, rr_pt->width), std::min(cur_rh, rr_pt->height));
    }

    std::string eval_err;
    if (!ctx.dlss_ngx_evaluate_rr(cmd, rr_eval, &eval_err)) {
        char quoted[768];
        DIAG(gpu_dlss_failed,
             "type=evaluate_rr context=%llu width=%u height=%u target_width=%u target_height=%u text=%s",
             static_cast<unsigned long long>(op.ctx_id), cur_rw, cur_rh, target_w, target_h,
             diag::quote(quoted, sizeof quoted, eval_err.c_str()));
        return false;
    }
    dlss.rr_needs_first_eval_reset = false;
    if (ctx.dlss_ngx_sr_created())
        dlss.sr_needs_first_eval_reset = true;
    entry.callbacks.push_back([rr_diff, rr_spec, rr_norm, rr_hit, rr_pt, rr_react] {});
    if (!dlss.rr_logged_first_eval) {
        dlss.rr_logged_first_eval = true;
        DIAG(gpu_dlss_status,
             "what=rr_live render=%ux%u max=%ux%u output=%ux%u rr_preset=%u spec_hit=%d pre_transp=%d reactive=%d "
             "synth_reactive=%d camera_mats=%d",
             cur_rw, cur_rh, eval_op.max_rw, eval_op.max_rh, target_w, target_h, dlss.rr_create_params.render_preset,
             int(has_hit_dist), int(has_pre_transp), int(rr_eval.bias_current_color_mask.valid()), int(synth_reactive),
             int(rr_eval.has_camera_matrices));
    }
    if (has_pre_transp && !dlss.rr_pre_transp_logged_live) {
        dlss.rr_pre_transp_logged_live = true;
        DIAG(gpu_dlss_status, "what=rr_pretransp_live w=%u h=%u synth_reactive=%d", pre_transp_w, pre_transp_h,
             int(synth_reactive));
    }
    dlss.rr_eval_count.fetch_add(1, std::memory_order_relaxed);
    if (ctx.dlss_fg_active_ || ctx.dlss_nr_active_) {
        ctx.capture_fg_inputs_submit_locked(cmd, op, enqueue_frame, entry);
    }
    return true;
}

} // namespace host::gfx
