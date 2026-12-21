#include "diag/diag.h"
#include "diag/timeline.h"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>
#include <utility>

#include "gfx/vk_backend.h"
#include "gfx/vk_dlss_internal.h"
#include "gfx/vk_dlss_state.h"

namespace host::gfx {

namespace {

constexpr uint32_t kDlssNrHdrEncodeCompSpv[] = {
#include "dlss_nr_hdr_encode_comp.inc"
};

constexpr uint32_t kDlssNrHdrDecodeCompSpv[] = {
#include "dlss_nr_hdr_decode_comp.inc"
};

struct NrHdrEncodePushConstants {
    uint32_t dst_w = 0;
    uint32_t dst_h = 0;
    int32_t src_left = 0;
    int32_t src_top = 0;
    uint32_t mode = 0;
    float peak_nits = 1000.0f;
    float black_pt = 0.0f;
    float paper_white_scale = 1.0f;
    float contrast = 1.0f;
};
static_assert(sizeof(NrHdrEncodePushConstants) == 36);

struct NrHdrDecodePushConstants {
    uint32_t dst_w = 0;
    uint32_t dst_h = 0;
    uint32_t mode = 0;
    float peak_nits = 1000.0f;
    float black_pt = 0.0f;
    float paper_white_scale = 1.0f;
    float contrast = 1.0f;
};
static_assert(sizeof(NrHdrDecodePushConstants) == 28);

} // namespace

bool VkDeviceContext::ensure_nr_hdr_pipelines_locked() {
    if (dlss_->nr_hdr_encode_pipeline != VK_NULL_HANDLE && dlss_->nr_hdr_decode_pipeline != VK_NULL_HANDLE)
        return true;
    if (device_ == VK_NULL_HANDLE)
        return false;

    auto create_compute_pipe = [&](const VkDescriptorSetLayoutBinding* bindings, uint32_t binding_count,
                                   const VkDescriptorPoolSize* pool_sizes, uint32_t pool_size_count,
                                   uint32_t push_bytes, const uint32_t* spv, size_t spv_bytes,
                                   VkDescriptorSetLayout& dsl, VkPipelineLayout& layout, VkDescriptorPool& pool,
                                   VkDescriptorSet(&sets)[32], VkPipeline& pipe) -> bool {
        VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dsl_ci.bindingCount = binding_count;
        dsl_ci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &dsl) != VK_SUCCESS)
            return false;
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &dsl;
        pl_ci.pushConstantRangeCount = 1;
        pl_ci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &layout) != VK_SUCCESS)
            return false;
        VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_ci.maxSets = 32;
        pool_ci.poolSizeCount = pool_size_count;
        pool_ci.pPoolSizes = pool_sizes;
        if (vkCreateDescriptorPool(device_, &pool_ci, nullptr, &pool) != VK_SUCCESS)
            return false;
        VkDescriptorSetLayout set_layouts[32];
        for (uint32_t i = 0; i < 32; ++i)
            set_layouts[i] = dsl;
        VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ds_ai.descriptorPool = pool;
        ds_ai.descriptorSetCount = 32;
        ds_ai.pSetLayouts = set_layouts;
        if (vkAllocateDescriptorSets(device_, &ds_ai, sets) != VK_SUCCESS)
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
        cp_ci.layout = layout;
        const VkResult r = vkCreateComputePipelines(device_, pipeline_cache_, 1, &cp_ci, nullptr, &pipe);
        vkDestroyShaderModule(device_, mod, nullptr);
        return r == VK_SUCCESS;
    };

    if (dlss_->nr_hdr_encode_pipeline == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding b[3]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 32},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64},
        };
        if (!create_compute_pipe(b, 3, ps, 2, sizeof(NrHdrEncodePushConstants), kDlssNrHdrEncodeCompSpv,
                                 sizeof(kDlssNrHdrEncodeCompSpv), dlss_->nr_hdr_encode_dsl, dlss_->nr_hdr_encode_layout,
                                 dlss_->nr_hdr_encode_pool, dlss_->nr_hdr_encode_sets, dlss_->nr_hdr_encode_pipeline)) {
            destroy_nr_resources();
            return false;
        }
    }
    if (dlss_->nr_hdr_decode_pipeline == VK_NULL_HANDLE) {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0] = {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        b[1] = {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorPoolSize ps[2] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 32},
        };
        if (!create_compute_pipe(b, 2, ps, 2, sizeof(NrHdrDecodePushConstants), kDlssNrHdrDecodeCompSpv,
                                 sizeof(kDlssNrHdrDecodeCompSpv), dlss_->nr_hdr_decode_dsl, dlss_->nr_hdr_decode_layout,
                                 dlss_->nr_hdr_decode_pool, dlss_->nr_hdr_decode_sets, dlss_->nr_hdr_decode_pipeline)) {
            destroy_nr_resources();
            return false;
        }
    }
    return true;
}

void VkDeviceContext::destroy_nr_resources() {
    auto destroy_pipe = [&](VkPipeline& pipe, VkPipelineLayout& layout, VkDescriptorPool& pool,
                            VkDescriptorSet(&sets)[32], VkDescriptorSetLayout& dsl, uint32_t& cursor) {
        if (device_ != VK_NULL_HANDLE) {
            if (pipe != VK_NULL_HANDLE)
                vkDestroyPipeline(device_, pipe, nullptr);
            if (layout != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device_, layout, nullptr);
            if (pool != VK_NULL_HANDLE)
                vkDestroyDescriptorPool(device_, pool, nullptr);
            if (dsl != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device_, dsl, nullptr);
        }
        pipe = VK_NULL_HANDLE;
        layout = VK_NULL_HANDLE;
        pool = VK_NULL_HANDLE;
        dsl = VK_NULL_HANDLE;
        for (auto& s : sets)
            s = VK_NULL_HANDLE;
        cursor = 0;
    };
    destroy_pipe(dlss_->nr_hdr_encode_pipeline, dlss_->nr_hdr_encode_layout, dlss_->nr_hdr_encode_pool,
                 dlss_->nr_hdr_encode_sets, dlss_->nr_hdr_encode_dsl, dlss_->nr_hdr_encode_set_cursor);
    destroy_pipe(dlss_->nr_hdr_decode_pipeline, dlss_->nr_hdr_decode_layout, dlss_->nr_hdr_decode_pool,
                 dlss_->nr_hdr_decode_sets, dlss_->nr_hdr_decode_dsl, dlss_->nr_hdr_decode_set_cursor);
    dlss_->nr_work_sdr.reset();
    dlss_->nr_work_ratio.reset();
    dlss_->nr_depth_copy_close.reset();
    dlss_->nr_mv_copy_close.reset();
    {
        std::lock_guard<std::mutex> gl(dlss_->nr_guidance_imgs_mutex);
        dlss_->nr_depth_copy_pub.reset();
        dlss_->nr_mv_copy_pub.reset();
    }
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        dlss_->nr_guidance = {};
        dlss_->nr_create_params = {};
        dlss_->nr_needs_first_eval_reset = true;
    }
}

bool VkDeviceContext::dlss_nr_prepare_evaluate(Image* display_buf, const DlssHudlessHdrParams* hdr,
                                               VkImageView src_view, Recording::DlssNrEvalOp& out_op) {
    out_op = {};
    if (!display_buf || display_buf->image == VK_NULL_HANDLE || display_buf->width == 0 || display_buf->height == 0 ||
        display_buf->samples != 1 || (display_buf->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
        return false;
    }
    std::unique_lock<std::mutex> dl(dlss_->mutex);
    if (!dlss_nr_active_)
        return false;

    const bool is_hdr = (hdr != nullptr && hdr->enabled);
    const bool is_srgb_fmt =
        (display_buf->format == VK_FORMAT_R8G8B8A8_SRGB || display_buf->format == VK_FORMAT_B8G8R8A8_SRGB);
    const bool needs_compute = is_hdr || is_srgb_fmt;
    if (needs_compute && src_view == VK_NULL_HANDLE)
        return false;

    D3D12Rect src_r{0, 0, int32_t(display_buf->width), int32_t(display_buf->height)};
    {
        std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
        const D3D12Rect last_rect = dlss_->last_present_src_rect;
        if (last_rect.right > last_rect.left && last_rect.bottom > last_rect.top && last_rect.left >= 0 &&
            last_rect.top >= 0 && last_rect.right <= int32_t(display_buf->width) &&
            last_rect.bottom <= int32_t(display_buf->height)) {
            src_r = last_rect;
        }
    }
    const uint32_t w = uint32_t(src_r.right - src_r.left);
    const uint32_t h = uint32_t(src_r.bottom - src_r.top);
    if (w == 0 || h == 0)
        return false;

    // Ensure RGBA16F working target (and R16F headroom ratio map for HDR/sRGB compute paths) off gfx_submit.
    const VkImageUsageFlags work_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!ensure_fg_image_ref(dlss_->nr_work_sdr, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, work_usage,
                             VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true)) {
        return false;
    }
    if (needs_compute) {
        if (!ensure_nr_hdr_pipelines_locked())
            return false;
        const VkImageUsageFlags ratio_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!ensure_fg_image_ref(dlss_->nr_work_ratio, w, h, VK_FORMAT_R16_SFLOAT, ratio_usage,
                                 VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true)) {
            return false;
        }
    }

    DlssNrCreateParams want{};
    want.width = w;
    want.height = h;
    want.scaling_ratio = 1.0f;
    want.render_preset = static_cast<int32_t>(config_.dlss_nr_render_preset);

    bool need_create = false;
    bool had_nr = false;
    {
        std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
        had_nr = dlss_ngx_nr_created();
        need_create = !had_nr || dlss_->nr_create_params.width != want.width ||
                      dlss_->nr_create_params.height != want.height ||
                      dlss_->nr_create_params.render_preset != want.render_preset;
    }
    if (need_create) {
        TL_ZONE_B(host, "dlss.create_nr", compile);
        bool create_ok = false;
        bool ran = false;
        std::string err_text;
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (had_nr)
                dlss_wait_idle();
            const uint64_t q0_idle = q_submitted_[0].load(std::memory_order_acquire);
            bool need_retry = false;
            create_ok = false;
            ran = dlss_run_now([&](VkCommandBuffer init_cmd) {
                {
                    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
                    if (dlss_ngx_nr_created()) {
                        if (q_submitted_[0].load(std::memory_order_acquire) != q0_idle) {
                            need_retry = true;
                            return;
                        }
                        dlss_ngx_destroy_nr();
                        dlss_->nr_create_params = {};
                        dlss_->nr_needs_first_eval_reset = true;
                    }
                }
                create_ok = dlss_ngx_create_nr(init_cmd, want, &err_text);
                if (!create_ok && err_text.empty())
                    err_text = dlss_ngx_last_error();
            });
            if (ran && need_retry) {
                had_nr = true;
                continue;
            }
            break;
        }
        if (!ran || !create_ok) {
            if (create_ok) {
                std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
                dlss_ngx_destroy_nr();
            }
            if (!dlss_->nr_fail_logged) {
                dlss_->nr_fail_logged = true;
                char quoted[768];
                DIAG(gpu_dlss_failed, "type=create_nr width=%u height=%u preset=%d text=%s", want.width, want.height,
                     want.render_preset,
                     diag::quote(quoted, sizeof quoted, !ran ? "submission failed" : err_text.c_str()));
            }
            return false;
        }
        {
            std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
            dlss_->nr_create_params = want;
            dlss_->nr_needs_first_eval_reset = true;
        }
        dlss_->nr_create_count.fetch_add(1, std::memory_order_relaxed);
    }

    out_op.source = display_buf;
    out_op.src_view = src_view;
    if (is_hdr)
        out_op.hdr = *hdr;
    out_op.src_rect = src_r;
    out_op.width = w;
    out_op.height = h;
    out_op.is_hdr = is_hdr;
    out_op.is_srgb_format = is_srgb_fmt;
    out_op.work_sdr = dlss_->nr_work_sdr;
    out_op.work_ratio = needs_compute ? dlss_->nr_work_ratio : nullptr;
    return true;
}

bool VkDeviceContext::dlss_nr_submit_record_evaluate(VkCommandBuffer cmd, const Recording::DlssNrEvalOp& nr_op,
                                                     uint64_t enqueue_frame, Retire& entry) {
    // Runs strictly on gfx_submit in GPU drawlist order (after PostFX_Draw, before FgHudless & CHud_Draw).
    // Acquires ONLY `dlss_->eval_mutex` and NEVER calls run_now() / wait_idle() / flush_gpu_memory().
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    if (!dlss_nr_active_ || !dlss_ngx_nr_created())
        return false;
    if (!nr_op.source || nr_op.source->image == VK_NULL_HANDLE || !nr_op.work_sdr ||
        nr_op.work_sdr->image == VK_NULL_HANDLE || nr_op.width == 0 || nr_op.height == 0) {
        return false;
    }

    const bool needs_compute = nr_op.is_hdr || nr_op.is_srgb_format;
    if (needs_compute &&
        (!nr_op.work_ratio || nr_op.work_ratio->image == VK_NULL_HANDLE || nr_op.src_view == VK_NULL_HANDLE ||
         dlss_->nr_hdr_encode_pipeline == VK_NULL_HANDLE || dlss_->nr_hdr_decode_pipeline == VK_NULL_HANDLE)) {
        return false;
    }

    using dlss_detail::fill_dlss_image_barrier;
    const float peak_nits =
        (std::isfinite(nr_op.hdr.peak_nits) && nr_op.hdr.peak_nits > 1.0f) ? nr_op.hdr.peak_nits : 1000.0f;
    const float black_pt = std::isfinite(nr_op.hdr.black_pt) ? nr_op.hdr.black_pt : 0.0f;
    const float pw_scale = (std::isfinite(nr_op.hdr.paper_white_scale) && nr_op.hdr.paper_white_scale > 0.0f)
                               ? nr_op.hdr.paper_white_scale
                               : 1.0f;
    const float contrast = (std::isfinite(nr_op.hdr.contrast) && nr_op.hdr.contrast > 0.0f) ? nr_op.hdr.contrast : 1.0f;

    // 1. Copy/encode post-tonemap pre-HUD display_buf -> dlss_->nr_work_sdr (RGBA16F display-referred sRGB [0, 1]).
    if (needs_compute) {
        const VkDescriptorSet set = dlss_->nr_hdr_encode_sets[dlss_->nr_hdr_encode_set_cursor++ % 32];
        VkDescriptorImageInfo ii[3]{};
        ii[0] = {VK_NULL_HANDLE, nr_op.src_view, VK_IMAGE_LAYOUT_GENERAL};
        ii[1] = {VK_NULL_HANDLE, nr_op.work_sdr->view, VK_IMAGE_LAYOUT_GENERAL};
        ii[2] = {VK_NULL_HANDLE, nr_op.work_ratio->view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet w[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = set;
            w[i].dstBinding = i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = (i == 0) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[i].pImageInfo = &ii[i];
        }
        vkUpdateDescriptorSets(device_, 3, w, 0, nullptr);

        VkImageMemoryBarrier2 pre[3]{};
        fill_dlss_image_barrier(pre[0], nr_op.source->image, nr_op.source->aspects,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        fill_dlss_image_barrier(pre[1], nr_op.work_sdr->image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        fill_dlss_image_barrier(pre[2], nr_op.work_ratio->image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 3;
        dep.pImageMemoryBarriers = pre;
        vkCmdPipelineBarrier2(cmd, &dep);

        NrHdrEncodePushConstants epc{};
        epc.dst_w = nr_op.width;
        epc.dst_h = nr_op.height;
        epc.src_left = nr_op.src_rect.left;
        epc.src_top = nr_op.src_rect.top;
        epc.mode = nr_op.is_hdr ? 0u : 1u;
        epc.peak_nits = peak_nits;
        epc.black_pt = black_pt;
        epc.paper_white_scale = pw_scale;
        epc.contrast = contrast;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_encode_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_encode_layout, 0, 1, &set, 0,
                                nullptr);
        vkCmdPushConstants(cmd, dlss_->nr_hdr_encode_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(epc), &epc);
        vkCmdDispatch(cmd, (nr_op.width + 7u) / 8u, (nr_op.height + 7u) / 8u, 1u);

        VkImageMemoryBarrier2 post[2]{};
        fill_dlss_image_barrier(post[0], nr_op.work_sdr->image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        fill_dlss_image_barrier(post[1], nr_op.work_ratio->image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = post;
        vkCmdPipelineBarrier2(cmd, &dep);
    } else {
        VkImageMemoryBarrier2 pre[2]{};
        fill_dlss_image_barrier(pre[0], nr_op.source->image, nr_op.source->aspects,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        fill_dlss_image_barrier(pre[1], nr_op.work_sdr->image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = pre;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkImageBlit2 region{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.srcOffsets[0] = {nr_op.src_rect.left, nr_op.src_rect.top, 0};
        region.srcOffsets[1] = {nr_op.src_rect.right, nr_op.src_rect.bottom, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstOffsets[0] = {0, 0, 0};
        region.dstOffsets[1] = {int32_t(nr_op.width), int32_t(nr_op.height), 1};
        VkBlitImageInfo2 blit{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        blit.srcImage = nr_op.source->image;
        blit.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        blit.dstImage = nr_op.work_sdr->image;
        blit.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        blit.regionCount = 1;
        blit.pRegions = &region;
        blit.filter = VK_FILTER_NEAREST;
        vkCmdBlitImage2(cmd, &blit);

        VkImageMemoryBarrier2 post{};
        fill_dlss_image_barrier(post, nr_op.work_sdr->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &post;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // 2. Evaluate DLSS 5 Neural Rendering in-place on dlss_->nr_work_sdr (RGBA16F display-referred sRGB [0, 1]),
    //    conditioned on the current frame's captured 3D depth and motion vectors when available.
    DlssNrEvalParams eval{};
    eval.color = nr_op.work_sdr->as_dlss_resource();
    eval.output = nr_op.work_sdr->as_dlss_resource();
    eval.color_subrect_w = nr_op.width;
    eval.color_subrect_h = nr_op.height;
    eval.output_subrect_w = nr_op.width;
    eval.output_subrect_h = nr_op.height;
    eval.intensity = std::clamp(config_.dlss_nr_intensity, 0.0f, 1.0f);
    eval.local_tone_strength = std::clamp(config_.dlss_nr_local_tone_strength, 0.0f, 1.0f);
    eval.local_structure_strength = std::clamp(config_.dlss_nr_local_structure_strength, 0.0f, 1.0f);
    eval.skin_structure_strength = std::clamp(config_.dlss_nr_skin_structure_strength, 0.0f, 1.0f);
    eval.use_auto_mask =
        config_.dlss_nr_auto_mask || (std::fabs(eval.skin_structure_strength - eval.local_structure_strength) > 1e-4f);
    eval.style = config_.dlss_nr_style;
    eval.scaling_ratio = 1.0f;
    eval.depth_inverted = true;
    eval.reset = dlss_->nr_needs_first_eval_reset;
    eval.manage_barriers = true;

    std::shared_ptr<FgImage> pin_depth;
    std::shared_ptr<FgImage> pin_mv;
    const bool have_guidance =
        dlss_->nr_guidance.depth && dlss_->nr_guidance.mv && dlss_->nr_guidance.depth->image != VK_NULL_HANDLE &&
        dlss_->nr_guidance.mv->image != VK_NULL_HANDLE && dlss_->nr_guidance.enqueue_frame == enqueue_frame;
    if (have_guidance) {
        pin_depth = dlss_->nr_guidance.depth;
        pin_mv = dlss_->nr_guidance.mv;
        eval.depth = pin_depth->as_dlss_resource();
        eval.motion_vectors = pin_mv->as_dlss_resource();
        eval.depth_subrect_w = dlss_->nr_guidance.render_w ? dlss_->nr_guidance.render_w : pin_depth->width;
        eval.depth_subrect_h = dlss_->nr_guidance.render_h ? dlss_->nr_guidance.render_h : pin_depth->height;
        eval.mv_subrect_w = dlss_->nr_guidance.render_w ? dlss_->nr_guidance.render_w : pin_mv->width;
        eval.mv_subrect_h = dlss_->nr_guidance.render_h ? dlss_->nr_guidance.render_h : pin_mv->height;
        eval.mv_scale_x = dlss_->nr_guidance.mv_scale_x;
        eval.mv_scale_y = dlss_->nr_guidance.mv_scale_y;
        eval.depth_inverted = dlss_->nr_guidance.depth_inverted;
        eval.reset = eval.reset || dlss_->nr_guidance.reset;
    }

    if (__builtin_expect(dlss_hook_checker_.enabled(), 0)) {
        DlssEvalCheckInput ein{};
        ein.render_w = have_guidance ? eval.depth_subrect_w : nr_op.width;
        ein.render_h = have_guidance ? eval.depth_subrect_h : nr_op.height;
        ein.output_w = nr_op.width;
        ein.output_h = nr_op.height;
        ein.color_w = nr_op.work_sdr->width;
        ein.color_h = nr_op.work_sdr->height;
        ein.output_res_w = nr_op.work_sdr->width;
        ein.output_res_h = nr_op.work_sdr->height;
        if (have_guidance) {
            ein.depth_w = pin_depth->width;
            ein.depth_h = pin_depth->height;
            ein.mv_w = pin_mv->width;
            ein.mv_h = pin_mv->height;
        }
        ein.mv_scale_x = eval.mv_scale_x;
        ein.mv_scale_y = eval.mv_scale_y;
        dlss_hook_checker_.check_eval("nr_eval", enqueue_frame, ein);
    }

    std::string eval_err;
    if (!dlss_ngx_evaluate_nr(cmd, eval, &eval_err)) {
        if (!dlss_->nr_fail_logged) {
            dlss_->nr_fail_logged = true;
            char quoted[768];
            DIAG(gpu_dlss_failed, "type=evaluate_nr width=%u height=%u hdr=%d guided=%d text=%s", nr_op.width,
                 nr_op.height, int(nr_op.is_hdr), int(have_guidance),
                 diag::quote(quoted, sizeof quoted, eval_err.c_str()));
        }
        return false;
    }

    // 3. Inverse-decode (HDR / sRGB-format only) and write the neural-rendered scene back into display_buf before
    //    FgHudless capture and CHud_Draw.
    if (needs_compute) {
        const VkDescriptorSet dset = dlss_->nr_hdr_decode_sets[dlss_->nr_hdr_decode_set_cursor++ % 32];
        VkDescriptorImageInfo dii[2]{};
        dii[0] = {VK_NULL_HANDLE, nr_op.work_sdr->view, VK_IMAGE_LAYOUT_GENERAL};
        dii[1] = {VK_NULL_HANDLE, nr_op.work_ratio->view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet dw[2]{};
        dw[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        dw[0].dstSet = dset;
        dw[0].dstBinding = 0;
        dw[0].descriptorCount = 1;
        dw[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        dw[0].pImageInfo = &dii[0];
        dw[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        dw[1].dstSet = dset;
        dw[1].dstBinding = 1;
        dw[1].descriptorCount = 1;
        dw[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        dw[1].pImageInfo = &dii[1];
        vkUpdateDescriptorSets(device_, 2, dw, 0, nullptr);

        VkImageMemoryBarrier2 pre_dec{};
        fill_dlss_image_barrier(pre_dec, nr_op.work_sdr->image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &pre_dec;
        vkCmdPipelineBarrier2(cmd, &dep);

        NrHdrDecodePushConstants dpc{};
        dpc.dst_w = nr_op.width;
        dpc.dst_h = nr_op.height;
        dpc.mode = nr_op.is_hdr ? 0u : 1u;
        dpc.peak_nits = peak_nits;
        dpc.black_pt = black_pt;
        dpc.paper_white_scale = pw_scale;
        dpc.contrast = contrast;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_decode_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_decode_layout, 0, 1, &dset, 0,
                                nullptr);
        vkCmdPushConstants(cmd, dlss_->nr_hdr_decode_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
        vkCmdDispatch(cmd, (nr_op.width + 7u) / 8u, (nr_op.height + 7u) / 8u, 1u);
    }

    VkImageMemoryBarrier2 wb_pre[2]{};
    fill_dlss_image_barrier(wb_pre[0], nr_op.work_sdr->image, VK_IMAGE_ASPECT_COLOR_BIT,
                            needs_compute ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                                          : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            needs_compute ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    fill_dlss_image_barrier(wb_pre[1], nr_op.source->image, nr_op.source->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkDependencyInfo wb_dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    wb_dep.imageMemoryBarrierCount = 2;
    wb_dep.pImageMemoryBarriers = wb_pre;
    vkCmdPipelineBarrier2(cmd, &wb_dep);

    VkImageBlit2 wb_region{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
    wb_region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    wb_region.srcOffsets[0] = {0, 0, 0};
    wb_region.srcOffsets[1] = {int32_t(nr_op.width), int32_t(nr_op.height), 1};
    wb_region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    wb_region.dstOffsets[0] = {nr_op.src_rect.left, nr_op.src_rect.top, 0};
    wb_region.dstOffsets[1] = {nr_op.src_rect.right, nr_op.src_rect.bottom, 1};
    VkBlitImageInfo2 wb_blit{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
    wb_blit.srcImage = nr_op.work_sdr->image;
    wb_blit.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    wb_blit.dstImage = nr_op.source->image;
    wb_blit.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    wb_blit.regionCount = 1;
    wb_blit.pRegions = &wb_region;
    wb_blit.filter = VK_FILTER_NEAREST;
    vkCmdBlitImage2(cmd, &wb_blit);

    VkImageMemoryBarrier2 wb_post{};
    fill_dlss_image_barrier(wb_post, nr_op.source->image, nr_op.source->aspects, VK_PIPELINE_STAGE_2_BLIT_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    wb_dep.imageMemoryBarrierCount = 1;
    wb_dep.pImageMemoryBarriers = &wb_post;
    vkCmdPipelineBarrier2(cmd, &wb_dep);

    entry.callbacks.push_back([ws = nr_op.work_sdr, wr = nr_op.work_ratio, d = pin_depth, m = pin_mv] {});
    dlss_->nr_needs_first_eval_reset = false;
    dlss_->nr_eval_count.fetch_add(1, std::memory_order_relaxed);
    if (!dlss_->nr_logged_first_eval) {
        dlss_->nr_logged_first_eval = true;
        DIAG(gpu_dlss_status,
             "what=nr_live width=%u height=%u hdr=%d srgb_fmt=%d guided=%d preset=%d intensity=%.2f tone=%.2f "
             "struct=%.2f skin=%.2f automask=%d style=%u",
             nr_op.width, nr_op.height, int(nr_op.is_hdr), int(nr_op.is_srgb_format), int(have_guidance),
             dlss_->nr_create_params.render_preset, eval.intensity, eval.local_tone_strength,
             eval.local_structure_strength, eval.skin_structure_strength, int(eval.use_auto_mask), eval.style);
    }
    return true;
}

bool VkDeviceContext::dlss_nr_run_hdr_roundtrip_for_test(VkCommandBuffer cmd, VkImageView src_view,
                                                         VkImage work_sdr_img, VkImageView work_sdr_view,
                                                         VkImage ratio_img, VkImageView ratio_view, uint32_t width,
                                                         uint32_t height, uint32_t mode,
                                                         const DlssHudlessHdrParams& hdr) {
    std::lock_guard<std::mutex> dl(dlss_->mutex);
    if (!ensure_nr_hdr_pipelines_locked())
        return false;

    const VkDescriptorSet eset = dlss_->nr_hdr_encode_sets[dlss_->nr_hdr_encode_set_cursor++ % 32];
    VkDescriptorImageInfo eii[3] = {
        {VK_NULL_HANDLE, src_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, work_sdr_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ratio_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet ew[3]{};
    for (uint32_t i = 0; i < 3; ++i) {
        ew[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        ew[i].dstSet = eset;
        ew[i].dstBinding = i;
        ew[i].descriptorCount = 1;
        ew[i].descriptorType = (i == 0) ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        ew[i].pImageInfo = &eii[i];
    }
    vkUpdateDescriptorSets(device_, 3, ew, 0, nullptr);

    NrHdrEncodePushConstants epc{};
    epc.dst_w = width;
    epc.dst_h = height;
    epc.mode = mode;
    epc.peak_nits = hdr.peak_nits;
    epc.black_pt = hdr.black_pt;
    epc.paper_white_scale = hdr.paper_white_scale;
    epc.contrast = hdr.contrast;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_encode_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_encode_layout, 0, 1, &eset, 0, nullptr);
    vkCmdPushConstants(cmd, dlss_->nr_hdr_encode_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(epc), &epc);
    vkCmdDispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1u);

    using dlss_detail::fill_dlss_image_barrier;
    VkImageMemoryBarrier2 mid[2]{};
    fill_dlss_image_barrier(mid[0], work_sdr_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    fill_dlss_image_barrier(mid[1], ratio_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = mid;
    vkCmdPipelineBarrier2(cmd, &dep);

    const VkDescriptorSet dset = dlss_->nr_hdr_decode_sets[dlss_->nr_hdr_decode_set_cursor++ % 32];
    VkDescriptorImageInfo dii[2] = {
        {VK_NULL_HANDLE, work_sdr_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ratio_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet dw[2]{};
    dw[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    dw[0].dstSet = dset;
    dw[0].dstBinding = 0;
    dw[0].descriptorCount = 1;
    dw[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    dw[0].pImageInfo = &dii[0];
    dw[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    dw[1].dstSet = dset;
    dw[1].dstBinding = 1;
    dw[1].descriptorCount = 1;
    dw[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    dw[1].pImageInfo = &dii[1];
    vkUpdateDescriptorSets(device_, 2, dw, 0, nullptr);

    NrHdrDecodePushConstants dpc{};
    dpc.dst_w = width;
    dpc.dst_h = height;
    dpc.mode = mode;
    dpc.peak_nits = hdr.peak_nits;
    dpc.black_pt = hdr.black_pt;
    dpc.paper_white_scale = hdr.paper_white_scale;
    dpc.contrast = hdr.contrast;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_decode_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->nr_hdr_decode_layout, 0, 1, &dset, 0, nullptr);
    vkCmdPushConstants(cmd, dlss_->nr_hdr_decode_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dpc), &dpc);
    vkCmdDispatch(cmd, (width + 7u) / 8u, (height + 7u) / 8u, 1u);
    return true;
}

} // namespace host::gfx
