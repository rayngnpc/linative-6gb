#include "gfx/radeon_fg.h"
#include "diag/diag.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "gfx/vk_backend.h"
#include "gfx/motion_fg.h"
#include "gfx/amd_fg.h"
#include "gfx/xe_fg.h"
#include "gfx/vk_dlss_internal.h"
#include "gfx/vk_dlss_state.h"
#include "gfx/vk_present_state.h"

namespace host::gfx {

namespace {

// Both the color blit and the pre-UI capture must cover exactly the same
// pixels. Present validates the extent again in case a resize overtook Close.
VkExtent2D picture_extent(const VkDeviceContext* owner, uint32_t tw, uint32_t th) {
    std::lock_guard lock(dlss_detail::g_dlss_aux_mutex);
    if (auto it = dlss_detail::g_fg_present_subrects.find(owner); it != dlss_detail::g_fg_present_subrects.end()) {
        const auto [w, h] = it->second;
        if (w && h && w <= tw && h <= th) return {w, h};
    }
    return {tw, th};
}

constexpr uint32_t kDlssHdrHudlessCompSpv[] = {
#include "dlss_hdr_hudless_comp.inc"
};

struct HdrHudlessPushConstants {
    uint32_t dst_w = 0;
    uint32_t dst_h = 0;
    int32_t src_left = 0;
    int32_t src_top = 0;
    int32_t src_right = 0;
    int32_t src_bottom = 0;
    float peak_nits = 1000.0f;
    float knee_ratio = 0.9f;
    float rolloff = 0.5f;
    float black_pt = 0.0f;
    float paper_white_scale = 1.0f;
    float contrast = 1.0f;
    float m[9] = {
        1.71665119f,  -0.35567078f, -0.25336628f, //
        -0.66668435f, 1.61648124f,  0.01576855f,  //
        0.01763986f,  -0.04277061f, 0.94210312f,  //
    };
    uint32_t d60_to_d65 = 1u;
};
static_assert(sizeof(HdrHudlessPushConstants) == 88);

} // namespace

void dlss_fg_note_present_subrect(const VkDeviceContext* owner, uint32_t w, uint32_t h) noexcept {
    if (!owner || w == 0 || h == 0)
        return;
    std::lock_guard<std::mutex> lk(dlss_detail::g_dlss_aux_mutex);
    dlss_detail::g_fg_present_subrects[owner] = {w, h};
}

namespace dlss_detail {

namespace {

void set_identity_mat4(float m[16]) noexcept {
    std::memset(m, 0, sizeof(float) * 16);
    m[0] = 1.0f;
    m[5] = 1.0f;
    m[10] = 1.0f;
    m[15] = 1.0f;
}

bool is_finite_mat4(const float m[16]) noexcept {
    for (int i = 0; i < 16; ++i)
        if (!std::isfinite(m[i]))
            return false;
    return true;
}

void mat4_mul_f64(const double a[16], const double b[16], double out[16]) noexcept {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[r * 4 + c] = a[r * 4 + 0] * b[0 * 4 + c] + a[r * 4 + 1] * b[1 * 4 + c] + a[r * 4 + 2] * b[2 * 4 + c] +
                             a[r * 4 + 3] * b[3 * 4 + c];
        }
    }
}

bool mat4_f64_to_f32(const double in[16], float out[16]) noexcept {
    float tmp[16];
    for (int i = 0; i < 16; ++i) {
        tmp[i] = static_cast<float>(in[i]);
        if (!std::isfinite(tmp[i]))
            return false;
    }
    std::memcpy(out, tmp, sizeof(tmp));
    return true;
}

void normalize_vec3_f64(const double in[3], float out[3], const float fallback[3]) noexcept {
    const double len2 = in[0] * in[0] + in[1] * in[1] + in[2] * in[2];
    if (!std::isfinite(len2) || len2 <= 1e-16) {
        out[0] = fallback[0];
        out[1] = fallback[1];
        out[2] = fallback[2];
        return;
    }
    const double inv_len = 1.0 / std::sqrt(len2);
    out[0] = static_cast<float>(in[0] * inv_len);
    out[1] = static_cast<float>(in[1] * inv_len);
    out[2] = static_cast<float>(in[2] * inv_len);
}

} // namespace

void strip_normalized_jitter(float view_to_clip[16], const float normalized_jitter[2],
                             bool has_normalized_jitter) noexcept {
    if (!has_normalized_jitter || !std::isfinite(normalized_jitter[0]) || !std::isfinite(normalized_jitter[1]))
        return;
    view_to_clip[8] -= normalized_jitter[0];
    view_to_clip[9] -= normalized_jitter[1];
}

bool invert_mat4_f64(const double m[16], double out[16]) noexcept {
    double aug[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(m[r * 4 + c]))
                return false;
            aug[r][c] = m[r * 4 + c];
            aug[r][4 + c] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 4; ++col) {
        int pivot_row = col;
        double max_abs = std::fabs(aug[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            const double v = std::fabs(aug[r][col]);
            if (v > max_abs) {
                max_abs = v;
                pivot_row = r;
            }
        }
        if (!std::isfinite(max_abs) || max_abs < 1e-18)
            return false;
        if (pivot_row != col) {
            for (int j = 0; j < 8; ++j)
                std::swap(aug[col][j], aug[pivot_row][j]);
        }
        const double inv_piv = 1.0 / aug[col][col];
        for (int j = 0; j < 8; ++j)
            aug[col][j] *= inv_piv;
        for (int r = 0; r < 4; ++r) {
            if (r == col)
                continue;
            const double factor = aug[r][col];
            if (factor == 0.0)
                continue;
            for (int j = 0; j < 8; ++j)
                aug[r][j] -= factor * aug[col][j];
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            if (!std::isfinite(aug[r][4 + c]))
                return false;
            out[r * 4 + c] = aug[r][4 + c];
        }
    }
    return true;
}

void derive_fg_camera_matrices(const FgCameraMatrixInput& cur, const FgCameraMatrixInput& prev, bool reset,
                               float fallback_fov_y, float fallback_aspect, float fallback_near, float fallback_far,
                               bool depth_inverted, FgDerivedCameraMatrices& out) noexcept {
    out = {};
    set_identity_mat4(out.camera_view_to_clip);
    set_identity_mat4(out.clip_to_camera_view);
    set_identity_mat4(out.clip_to_prev_clip);
    set_identity_mat4(out.prev_clip_to_clip);
    out.camera_right[0] = 1.0f;
    out.camera_up[1] = 1.0f;
    out.camera_fwd[2] = 1.0f;

    if (cur.valid && is_finite_mat4(cur.world_to_view) && is_finite_mat4(cur.view_to_clip)) {
        float cur_v2c_f32[16];
        std::memcpy(cur_v2c_f32, cur.view_to_clip, sizeof(cur_v2c_f32));
        strip_normalized_jitter(cur_v2c_f32, cur.normalized_jitter, cur.has_normalized_jitter);

        double v_cur[16], p_cur[16], v_cur_inv[16], p_cur_inv[16];
        for (int i = 0; i < 16; ++i) {
            v_cur[i] = static_cast<double>(cur.world_to_view[i]);
            p_cur[i] = static_cast<double>(cur_v2c_f32[i]);
        }
        if (invert_mat4_f64(v_cur, v_cur_inv) && invert_mat4_f64(p_cur, p_cur_inv) &&
            mat4_f64_to_f32(p_cur, out.camera_view_to_clip) && mat4_f64_to_f32(p_cur_inv, out.clip_to_camera_view)) {
            out.used_live_matrices = true;

            // Extract world-space camera pose from ViewToWorld = inv(WorldToView).
            // the title stores row-vector WorldToView (translation in row 3: [12..14]); handle column-vector too.
            const double row_t = std::fabs(v_cur[3]) + std::fabs(v_cur[7]) + std::fabs(v_cur[11]);
            const double col_t = std::fabs(v_cur[12]) + std::fabs(v_cur[13]) + std::fabs(v_cur[14]);
            double right[3], up[3], z_axis[3], pos[3];
            if (row_t > col_t + 1e-4) {
                right[0] = v_cur_inv[0];
                right[1] = v_cur_inv[4];
                right[2] = v_cur_inv[8];
                up[0] = v_cur_inv[1];
                up[1] = v_cur_inv[5];
                up[2] = v_cur_inv[9];
                z_axis[0] = v_cur_inv[2];
                z_axis[1] = v_cur_inv[6];
                z_axis[2] = v_cur_inv[10];
                pos[0] = v_cur_inv[3];
                pos[1] = v_cur_inv[7];
                pos[2] = v_cur_inv[11];
            } else {
                right[0] = v_cur_inv[0];
                right[1] = v_cur_inv[1];
                right[2] = v_cur_inv[2];
                up[0] = v_cur_inv[4];
                up[1] = v_cur_inv[5];
                up[2] = v_cur_inv[6];
                z_axis[0] = v_cur_inv[8];
                z_axis[1] = v_cur_inv[9];
                z_axis[2] = v_cur_inv[10];
                pos[0] = v_cur_inv[12];
                pos[1] = v_cur_inv[13];
                pos[2] = v_cur_inv[14];
            }
            // Right-handed perspective sets clip.w = -view.z (row-vector p[11] = -1), so forward is -Z_view.
            double w_sign = -1.0;
            if (std::fabs(p_cur[11]) > 0.5 && std::fabs(p_cur[3]) < 1e-4 && std::fabs(p_cur[7]) < 1e-4) {
                w_sign = (p_cur[11] < 0.0) ? -1.0 : 1.0;
            } else if (std::fabs(p_cur[14]) > 0.5 && std::fabs(p_cur[12]) < 1e-4 && std::fabs(p_cur[13]) < 1e-4) {
                w_sign = (p_cur[14] < 0.0) ? -1.0 : 1.0;
            }
            const double fwd[3] = {z_axis[0] * w_sign, z_axis[1] * w_sign, z_axis[2] * w_sign};
            constexpr float kDefRight[3] = {1.0f, 0.0f, 0.0f};
            constexpr float kDefUp[3] = {0.0f, 1.0f, 0.0f};
            constexpr float kDefFwd[3] = {0.0f, 0.0f, 1.0f};
            normalize_vec3_f64(right, out.camera_right, kDefRight);
            normalize_vec3_f64(up, out.camera_up, kDefUp);
            normalize_vec3_f64(fwd, out.camera_fwd, kDefFwd);
            if (std::isfinite(pos[0]) && std::isfinite(pos[1]) && std::isfinite(pos[2])) {
                out.camera_pos[0] = static_cast<float>(pos[0]);
                out.camera_pos[1] = static_cast<float>(pos[1]);
                out.camera_pos[2] = static_cast<float>(pos[2]);
            }

            if (!reset && prev.valid && is_finite_mat4(prev.world_to_view) && is_finite_mat4(prev.view_to_clip)) {
                float prev_v2c_f32[16];
                std::memcpy(prev_v2c_f32, prev.view_to_clip, sizeof(prev_v2c_f32));
                strip_normalized_jitter(prev_v2c_f32, prev.normalized_jitter, prev.has_normalized_jitter);

                double v_prev[16], p_prev[16], v_prev_inv[16], p_prev_inv[16];
                for (int i = 0; i < 16; ++i) {
                    v_prev[i] = static_cast<double>(prev.world_to_view[i]);
                    p_prev[i] = static_cast<double>(prev_v2c_f32[i]);
                }
                if (invert_mat4_f64(v_prev, v_prev_inv) && invert_mat4_f64(p_prev, p_prev_inv)) {
                    // Row-vector composition (v_out = v_in * M, computed in float64 so large world origins cancel):
                    //   clipToPrevClip = inv(P_cur) * (inv(V_cur) * V_prev) * P_prev
                    //   prevClipToClip = inv(P_prev) * (inv(V_prev) * V_cur) * P_cur
                    double v_cur_to_prev[16], tmp_c2p[16], c2p[16];
                    mat4_mul_f64(v_cur_inv, v_prev, v_cur_to_prev);
                    mat4_mul_f64(p_cur_inv, v_cur_to_prev, tmp_c2p);
                    mat4_mul_f64(tmp_c2p, p_prev, c2p);

                    double v_prev_to_cur[16], tmp_p2c[16], p2c[16];
                    mat4_mul_f64(v_prev_inv, v_cur, v_prev_to_cur);
                    mat4_mul_f64(p_prev_inv, v_prev_to_cur, tmp_p2c);
                    mat4_mul_f64(tmp_p2c, p_cur, p2c);

                    float c2p_f32[16], p2c_f32[16];
                    if (mat4_f64_to_f32(c2p, c2p_f32) && mat4_f64_to_f32(p2c, p2c_f32)) {
                        std::memcpy(out.clip_to_prev_clip, c2p_f32, sizeof(c2p_f32));
                        std::memcpy(out.prev_clip_to_clip, p2c_f32, sizeof(p2c_f32));
                        out.used_prev_matrices = true;
                    }
                }
            }
            return;
        }
    }

    // Fallback row-major row-vector perspective when live camera matrices are unavailable or degenerate.
    float fov_y = fallback_fov_y;
    float aspect = fallback_aspect;
    float near_p = fallback_near;
    float far_p = fallback_far;
    if (!std::isfinite(fov_y) || fov_y < 0.05f || fov_y > 3.0f)
        fov_y = 1.0471976f;
    if (!std::isfinite(aspect) || aspect <= 0.05f || aspect > 20.0f)
        aspect = 16.0f / 9.0f;
    normalize_fg_near_far(near_p, far_p, depth_inverted, near_p, far_p);

    const double f = 1.0 / std::tan(0.5 * static_cast<double>(fov_y));
    const double fx = f / static_cast<double>(aspect);
    const double n = static_cast<double>(near_p);
    const double fa = static_cast<double>(far_p);
    const double A = depth_inverted ? (n / (n - fa)) : (fa / (fa - n));
    const double B = depth_inverted ? ((fa * n) / (fa - n)) : (-(fa * n) / (fa - n));

    double p_fb[16]{};
    p_fb[0] = fx;
    p_fb[5] = f;
    p_fb[10] = A;
    p_fb[11] = 1.0;
    p_fb[14] = B;
    double p_fb_inv[16]{};
    if (invert_mat4_f64(p_fb, p_fb_inv)) {
        (void)mat4_f64_to_f32(p_fb, out.camera_view_to_clip);
        (void)mat4_f64_to_f32(p_fb_inv, out.clip_to_camera_view);
    }
}

} // namespace dlss_detail

void VkDeviceContext::destroy_fg_image(FgImage& img) {
    if (device_ != VK_NULL_HANDLE) {
        if (img.view != VK_NULL_HANDLE)
            vkDestroyImageView(device_, img.view, nullptr);
        if (img.image != VK_NULL_HANDLE)
            vkDestroyImage(device_, img.image, nullptr);
        if (img.memory != VK_NULL_HANDLE)
            gpu_memory_.card().free(img.memory);
    }
    img = {};
}

std::shared_ptr<VkDeviceContext::FgImage> VkDeviceContext::make_fg_image_ref(FgImage img) {
    return std::shared_ptr<FgImage>(new FgImage(img), [this](FgImage* p) {
        if (p) {
            destroy_fg_image(*p);
            delete p;
        }
    });
}

std::shared_ptr<const VkDeviceContext::FgBundle> VkDeviceContext::load_fg_bundle() const {
    std::lock_guard<std::mutex> bl(dlss_->fg_bundle_mutex);
    return dlss_->published_fg_bundle;
}

bool VkDeviceContext::ensure_fg_image_ref(std::shared_ptr<FgImage>& ref, uint32_t w, uint32_t h, VkFormat fmt,
                                          VkImageUsageFlags usage, VkImageAspectFlags view_aspect,
                                          VkImageAspectFlags barrier_aspect, bool read_write) {
    if (ref && ref->image != VK_NULL_HANDLE && ref->width == w && ref->height == h && ref->format == fmt &&
        ref->aspect == view_aspect && ref->barrier_aspect == barrier_aspect && ref->read_write == read_write) {
        return true;
    }
    FgImage next{};
    if (!create_fg_image_detached(next, w, h, fmt, usage, view_aspect, barrier_aspect, read_write))
        return false;
    ref = make_fg_image_ref(next);
    return true;
}

void VkDeviceContext::destroy_fg_hdr_hudless_resources() {
    if (dlss_->fg_hdr_hudless_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, dlss_->fg_hdr_hudless_pipeline, nullptr);
        dlss_->fg_hdr_hudless_pipeline = VK_NULL_HANDLE;
    }
    if (dlss_->fg_hdr_hudless_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, dlss_->fg_hdr_hudless_layout, nullptr);
        dlss_->fg_hdr_hudless_layout = VK_NULL_HANDLE;
    }
    if (dlss_->fg_hdr_hudless_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device_, dlss_->fg_hdr_hudless_pool, nullptr);
        dlss_->fg_hdr_hudless_pool = VK_NULL_HANDLE;
    }
    for (auto& s : dlss_->fg_hdr_hudless_sets)
        s = VK_NULL_HANDLE;
    if (dlss_->fg_hdr_hudless_dsl != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, dlss_->fg_hdr_hudless_dsl, nullptr);
        dlss_->fg_hdr_hudless_dsl = VK_NULL_HANDLE;
    }
    dlss_->fg_hdr_hudless_set_cursor = 0;
}

bool VkDeviceContext::ensure_fg_hdr_hudless_pipeline_locked() {
    if (dlss_->fg_hdr_hudless_pipeline != VK_NULL_HANDLE)
        return true;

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
    if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &dlss_->fg_hdr_hudless_dsl) != VK_SUCCESS) {
        destroy_fg_hdr_hudless_resources();
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(HdrHudlessPushConstants);
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl_ci.setLayoutCount = 1;
    pl_ci.pSetLayouts = &dlss_->fg_hdr_hudless_dsl;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &dlss_->fg_hdr_hudless_layout) != VK_SUCCESS) {
        destroy_fg_hdr_hudless_resources();
        return false;
    }

    VkDescriptorPoolSize pool_sizes[2]{};
    pool_sizes[0].type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    pool_sizes[0].descriptorCount = DlssState::kRrUnpackDescRing;
    pool_sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pool_sizes[1].descriptorCount = DlssState::kRrUnpackDescRing;
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = DlssState::kRrUnpackDescRing;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(device_, &pool_ci, nullptr, &dlss_->fg_hdr_hudless_pool) != VK_SUCCESS) {
        destroy_fg_hdr_hudless_resources();
        return false;
    }

    VkDescriptorSetLayout set_layouts[DlssState::kRrUnpackDescRing];
    for (uint32_t i = 0; i < DlssState::kRrUnpackDescRing; ++i)
        set_layouts[i] = dlss_->fg_hdr_hudless_dsl;
    VkDescriptorSetAllocateInfo ds_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ds_ai.descriptorPool = dlss_->fg_hdr_hudless_pool;
    ds_ai.descriptorSetCount = DlssState::kRrUnpackDescRing;
    ds_ai.pSetLayouts = set_layouts;
    if (vkAllocateDescriptorSets(device_, &ds_ai, dlss_->fg_hdr_hudless_sets) != VK_SUCCESS) {
        destroy_fg_hdr_hudless_resources();
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm_ci.codeSize = sizeof(kDlssHdrHudlessCompSpv);
    sm_ci.pCode = kDlssHdrHudlessCompSpv;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        destroy_fg_hdr_hudless_resources();
        return false;
    }

    VkComputePipelineCreateInfo cp_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_ci.stage.module = mod;
    cp_ci.stage.pName = "main";
    cp_ci.layout = dlss_->fg_hdr_hudless_layout;
    const VkResult res =
        vkCreateComputePipelines(device_, pipeline_cache_, 1, &cp_ci, nullptr, &dlss_->fg_hdr_hudless_pipeline);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        destroy_fg_hdr_hudless_resources();
        return false;
    }
    return true;
}

void VkDeviceContext::destroy_fg_resources() {
    {
        std::lock_guard<std::mutex> lk(dlss_detail::g_dlss_aux_mutex);
        dlss_detail::g_fg_present_subrects.erase(this);
    }
    destroy_fg_hdr_hudless_resources();
    {
        std::lock_guard<std::mutex> bl(dlss_->fg_bundle_mutex);
        dlss_->published_fg_bundle.reset();
    }
    dlss_->close_fg_bundle.reset();
    dlss_->active_fg_generation = 0;
    dlss_->fg_hudless_close.reset();
    dlss_->fg_captured_queue.clear();
    dlss_->fg_camera_queue.clear();
    dlss_->fg_prev_camera = {};
    {
        std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
        dlss_->fg_hudless_queue.clear();
        dlss_->fg_hudless_seen_any = false;
    }
    dlss_->fg_needs_reset.store(true, std::memory_order_release);
}

bool VkDeviceContext::create_fg_image_detached(FgImage& out, uint32_t w, uint32_t h, VkFormat fmt,
                                               VkImageUsageFlags usage, VkImageAspectFlags view_aspect,
                                               VkImageAspectFlags barrier_aspect, bool read_write,
                                               bool discard_on_first_use) {
    out = {};
    auto log_fail_once = [&](const char* reason) {
        if (!dlss_->fg_image_fail_logged.exchange(true, std::memory_order_acq_rel)) {
            DIAG(gpu_dlss_failed, "type=fg_image reason=%s width=%u height=%u format=%d", reason, w, h, int(fmt));
        }
    };
    if (w == 0 || h == 0 || fmt == VK_FORMAT_UNDEFINED) {
        log_fail_once("invalid_extent_or_format");
        return false;
    }

    FgImage next{};
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ici, nullptr, &next.image) != VK_SUCCESS) {
        log_fail_once("vkCreateImage");
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, next.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        gpu_memory_.card().allocate(memory::MemClass::Target, ai, &next.memory) != VK_SUCCESS) {
        destroy_fg_image(next);
        log_fail_once("allocate");
        return false;
    }
    if (vkBindImageMemory(device_, next.image, next.memory, 0) != VK_SUCCESS) {
        destroy_fg_image(next);
        log_fail_once("vkBindImageMemory");
        return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = next.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {view_aspect, 0, 1, 0, 1};
    if (vkCreateImageView(device_, &vi, nullptr, &next.view) != VK_SUCCESS) {
        destroy_fg_image(next);
        log_fail_once("vkCreateImageView");
        return false;
    }
    next.format = fmt;
    next.aspect = view_aspect;
    next.barrier_aspect = barrier_aspect;
    next.width = w;
    next.height = h;
    next.read_write = read_write;

    // A submit-worker snapshot overwrites the entire image from UNDEFINED in
    // its own command buffer. Never insert a blocking run_now into that path.
    if (discard_on_first_use) {
        out = next;
        return true;
    }
    // Initialize to VK_IMAGE_LAYOUT_GENERAL immediately so every future recording/present can assume GENERAL.
    const VkImage new_img = next.image;
    const bool ok = run_now([&](VkCommandBuffer init_cmd) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        b.srcAccessMask = 0;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = new_img;
        b.subresourceRange = {barrier_aspect, 0, 1, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(init_cmd, &dep);
    });
    if (!ok) {
        destroy_fg_image(next);
        log_fail_once("layout_init");
        return false;
    }
    out = next;
    return true;
}

bool VkDeviceContext::capture_fg_inputs_submit_locked(VkCommandBuffer cmd, const DlssEvaluateDesc& op,
                                                      uint64_t enqueue_frame, Retire& entry) {
    const VkImage p3_depth_src = // gate 79: P3's snapshot of the depth input when set
        dlss_detail::tl_p3_depth_src != VK_NULL_HANDLE ? dlss_detail::tl_p3_depth_src : (op.depth ? op.depth->image : VK_NULL_HANDLE);
    if ((!dlss_fg_active_ && !dlss_nr_active_) || !op.depth || !op.motion_vectors)
        return false;
    if (!(op.depth->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) ||
        !(op.motion_vectors->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        return false;
    }
    std::shared_ptr<const FgBundle> bundle;
    std::shared_ptr<FgImage> depth_copy;
    std::shared_ptr<FgImage> mv_copy;
    if (dlss_fg_active_) {
        bundle = load_fg_bundle();
        if (bundle && bundle->depth_copy && bundle->mv_copy) {
            depth_copy = bundle->depth_copy;
            mv_copy = bundle->mv_copy;
        }
    }
    if ((!depth_copy || !mv_copy) && dlss_nr_active_) {
        std::lock_guard<std::mutex> gl(dlss_->nr_guidance_imgs_mutex);
        depth_copy = dlss_->nr_depth_copy_pub;
        mv_copy = dlss_->nr_mv_copy_pub;
    }
    if (!depth_copy || !mv_copy)
        return false;
    const FgImage& depth_dst = *depth_copy;
    const FgImage& mv_dst = *mv_copy;
    if (depth_dst.image == VK_NULL_HANDLE || depth_dst.width != op.depth->width ||
        depth_dst.height != op.depth->height || depth_dst.format != op.depth->format ||
        mv_dst.image == VK_NULL_HANDLE || mv_dst.width != op.motion_vectors->width ||
        mv_dst.height != op.motion_vectors->height || mv_dst.format != op.motion_vectors->format) {
        return false;
    }

    // Copy the current 3D frame's depth and motion vectors right after DLSS SR/RR evaluation while they are still
    // intact (before post-processing or RT-pool aliasing overwrites them prior to DLSS-NR / PresentX).
    using dlss_detail::fill_dlss_image_barrier;
    VkImageMemoryBarrier2 pre[4]{};
    fill_dlss_image_barrier(pre[0], p3_depth_src, op.depth->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    fill_dlss_image_barrier(pre[1], op.motion_vectors->image, op.motion_vectors->aspects,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    fill_dlss_image_barrier(pre[2], depth_dst.image, depth_dst.barrier_aspect, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    fill_dlss_image_barrier(pre[3], mv_dst.image, mv_dst.barrier_aspect, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 4;
    dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkImageCopy d_copy{};
    d_copy.srcSubresource = {op.depth->aspects, 0, 0, 1};
    d_copy.dstSubresource = {depth_dst.barrier_aspect, 0, 0, 1};
    d_copy.extent = {op.depth->width, op.depth->height, 1};
    vkCmdCopyImage(cmd, p3_depth_src, VK_IMAGE_LAYOUT_GENERAL, depth_dst.image, VK_IMAGE_LAYOUT_GENERAL, 1, &d_copy);

    VkImageCopy mv_copy_r{};
    mv_copy_r.srcSubresource = {op.motion_vectors->aspects, 0, 0, 1};
    mv_copy_r.dstSubresource = {mv_dst.barrier_aspect, 0, 0, 1};
    mv_copy_r.extent = {op.motion_vectors->width, op.motion_vectors->height, 1};
    vkCmdCopyImage(cmd, op.motion_vectors->image, VK_IMAGE_LAYOUT_GENERAL, mv_dst.image, VK_IMAGE_LAYOUT_GENERAL, 1,
                   &mv_copy_r);

    VkImageMemoryBarrier2 post[2]{};
    fill_dlss_image_barrier(post[0], depth_dst.image, depth_dst.barrier_aspect, VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    fill_dlss_image_barrier(post[1], mv_dst.image, mv_dst.barrier_aspect, VK_PIPELINE_STAGE_2_COPY_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = post;
    vkCmdPipelineBarrier2(cmd, &dep);

    // Pin the captured depth/MV images (and FG bundle when present) until this q0 submission finishes.
    entry.callbacks.push_back([b = bundle, d = depth_copy, m = mv_copy] {});

    const uint32_t render_w = op.render_width ? op.render_width : op.depth->width;
    const uint32_t render_h = op.render_height ? op.render_height : op.depth->height;

    if (dlss_nr_active_) {
        dlss_->nr_guidance.depth = depth_copy;
        dlss_->nr_guidance.mv = mv_copy;
        dlss_->nr_guidance.render_w = render_w;
        dlss_->nr_guidance.render_h = render_h;
        dlss_->nr_guidance.mv_scale_x = op.mv_scale_x;
        dlss_->nr_guidance.mv_scale_y = op.mv_scale_y;
        dlss_->nr_guidance.depth_inverted = op.inverted_depth;
        dlss_->nr_guidance.reset = op.reset;
        dlss_->nr_guidance.enqueue_frame = enqueue_frame;
    }

    if (dlss_fg_active_ && bundle) {
        FgCapturedMeta meta{};
        meta.frame = enqueue_frame;
        meta.depth_img = bundle->depth_copy;
        meta.mv_img = bundle->mv_copy;
        meta.render_w = render_w;
        meta.render_h = render_h;
        meta.max_render_w = (op.max_render_width >= meta.render_w) ? op.max_render_width : meta.render_w;
        meta.max_render_h = (op.max_render_height >= meta.render_h) ? op.max_render_height : meta.render_h;
        meta.jitter_x = op.jitter_x;
        meta.jitter_y = op.jitter_y;
        meta.mv_scale_x = op.mv_scale_x;
        meta.mv_scale_y = op.mv_scale_y;
        // Preserve raw guest/FFX near/far planes in meta so checking-mode fg_eval validates them before
        // vk_present.cpp normalizes them via normalize_fg_near_far() for NGX.
        meta.delta_ms = op.frame_time_delta_ms;
        meta.meters = op.view_space_to_meters;
        meta.camera_near = op.camera_near;
        meta.camera_far = op.camera_far;
        meta.camera_fov_y = op.camera_fov_y;
        if (op.camera.valid) {
            meta.has_camera_fov_aspect = true;
            meta.camera_fov_deg = op.camera.fov_y_deg;
            meta.camera_aspect = op.camera.aspect;
        }
        meta.depth_inverted = op.inverted_depth;
        meta.mv_jittered = op.mv_jittered;
        meta.reset = op.reset;
        vk_detail::upsert_frame_entry(dlss_->fg_captured_queue, std::move(meta));

        const CameraMatricesSnapshot cam = op.camera.valid ? op.camera : camera_matrices();
        if (cam.valid && (op.camera.valid || cam.has_normalized_jitter)) {
            DlssState::FgFrameCamera fc{};
            fc.frame = enqueue_frame;
            std::memcpy(fc.world_to_view, cam.world_to_view, sizeof(fc.world_to_view));
            std::memcpy(fc.view_to_clip, cam.view_to_clip, sizeof(fc.view_to_clip));
            dlss_detail::strip_normalized_jitter(fc.view_to_clip, cam.normalized_jitter, cam.has_normalized_jitter);
            fc.valid = true;
            vk_detail::upsert_frame_entry(dlss_->fg_camera_queue, std::move(fc));
        }
    }
    return true;
}

bool VkDeviceContext::ensure_fg_bundle_locked(uint32_t tw, uint32_t th, VkColorSpaceKHR cs, uint32_t rw, uint32_t rh,
                                              const Image* depth, const Image* mv) {
    if (!dlss_fg_active_ || (!config_.motion_fg && !dlss_->ngx_dlss.initialized()) || dlss_fg_multi_frame_count_ == 0 || tw == 0 || th == 0)
        return false;
    FgBundle next = dlss_->close_fg_bundle ? *dlss_->close_fg_bundle : FgBundle{};
    bool changed = !dlss_->close_fg_bundle;

    if (depth) {
        const VkImageAspectFlags depth_view_aspect =
            (depth->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : depth->aspects;
        auto before = next.depth_copy;
        if (!ensure_fg_image_ref(next.depth_copy, depth->width, depth->height, depth->format,
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     (config_.intel_fg ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u), depth_view_aspect,
                                 depth->aspects, false)) {
            return false;
        }
        changed |= (next.depth_copy != before);
    }
    if (mv) {
        auto before = next.mv_copy;
        if (!ensure_fg_image_ref(next.mv_copy, mv->width, mv->height, mv->format,
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     (config_.intel_fg ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u),
                                 VK_IMAGE_ASPECT_COLOR_BIT, mv->aspects, false)) {
            return false;
        }
        changed |= (next.mv_copy != before);
    }

    const VkFormat fg_format =
        (cs == VK_COLOR_SPACE_HDR10_ST2084_EXT) ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    const auto [fg_w, fg_h] = picture_extent(this, tw, th);
    // Native NGX performs an internal border copy for nonzero subrect bases;
    // ANR V.B20 ignores the output base. Keep both providers in picture space
    // and add the bars once in the presenter. Other providers use ring space.
    const bool crop = (config_.anr_worker || !config_.motion_fg) && (fg_w != tw || fg_h != th);
    auto old_back = next.backbuffer;
    if (!ensure_fg_image_ref(next.backbuffer, crop ? fg_w : tw, crop ? fg_h : th, fg_format,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, false)) return false;
    changed |= next.backbuffer != old_back;
    auto old_output = next.cropped_output;
    if (!crop) {
        next.cropped_output.reset();
    } else if (!ensure_fg_image_ref(next.cropped_output, fg_w, fg_h, fg_format,
                                    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true)) {
        return false;
    }
    changed |= next.cropped_output != old_output;

    DlssFgCreateParams want{};
    want.width = fg_w;
    want.height = fg_h;
    want.backbuffer_format = fg_format;
    want.render_width = rw ? rw : fg_w;
    want.render_height = rh ? rh : fg_h;
    want.dynamic_resolution = true;

    const bool drs_fits =
        next.ready() && next.fg_params.width == want.width && next.fg_params.height == want.height &&
        next.fg_params.backbuffer_format == want.backbuffer_format &&
        next.fg_params.dynamic_resolution == want.dynamic_resolution &&
        want.render_width <= next.fg_params.render_width && want.render_height <= next.fg_params.render_height;
    if (radeon_fg_) {
        if (!drs_fits || !next.radeon) {
            std::string why;
            const bool ran = run_now([&](VkCommandBuffer cmd) {
                next.radeon = radeon_fg_->create(cmd, want, false, why);
            });
            if (!ran || !next.radeon) {
                std::fprintf(stderr, "vkx: %s creation failed: %.240s\n", config_.anr_worker ? "ANR FG" : "Radeon DLSS-G", why.c_str());
                return false;
            }
            next.fg_generation = ++dlss_->fg_handle_generation;
            next.fg_params = want;
            changed = true;
            DIAG_ALWAYS(gpu_device, "type=%s_ready output=%ux%u render=%ux%u", config_.anr_worker ? "anr_fg" : "radeon_dlssg",fg_w,fg_h,rw,rh);
        }
    } else if (config_.intel_fg) {
        if (!depth || !mv || mv->format != VK_FORMAT_R16G16_SFLOAT) return false;
        if (!drs_fits || changed || want.render_width != next.fg_params.render_width ||
            want.render_height != next.fg_params.render_height) {
            next.intel = XeFg::create(phys_,device_,rw,rh,tw,th,fg_format,depth->format);
            if (!next.intel) {
                DIAG_ALWAYS(gpu_device, "type=xefg_create_failed output=%ux%u render=%ux%u",tw,th,rw,rh);
                return false;
            }
            next.fg_generation = ++dlss_->fg_handle_generation;
            next.fg_params = want;
            changed = true;
            DIAG_ALWAYS(gpu_device, "type=xefg_ready output=%ux%u render=%ux%u",tw,th,rw,rh);
        }
    } else if (config_.amd_fg && (!drs_fits || changed)) {
        next.amd = AmdFg::create(phys_, device_, want.render_width, want.render_height, tw, th, fg_format);
        if (!next.amd) {
            DIAG_ALWAYS(gpu_device, "type=amd_fg_create_failed output=%ux%u render=%ux%u", tw, th, rw, rh);
            return false;
        }
        next.fg_generation = ++dlss_->fg_handle_generation;
        next.fg_params = want;
        changed = true;
        DIAG_ALWAYS(gpu_device, "type=amd_fg_ready output=%ux%u render=%ux%u", tw, th, rw, rh);
    } else if (config_.motion_fg && (!drs_fits || changed)) {
        next.motion = MotionFg::create(device_);
        if (!next.motion) return false;
        for (auto& image : next.history) {
            // Don't share temporal storage with the retiring bundle.
            image.reset();
            if (!ensure_fg_image_ref(image, tw, th, fg_format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                                     VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_COLOR_BIT, true)) return false;
        }
        next.fg_generation = ++dlss_->fg_handle_generation;
        next.fg_params = want;
        changed = true;
        DIAG_ALWAYS(gpu_device, "type=motion_fg_ready output=%ux%u render=%ux%u", tw, th, rw, rh);
    } else if (!drs_fits) {
        void* new_handle = nullptr;
        bool create_ok = false;
        std::string err_text;
        const bool ran = run_now([&](VkCommandBuffer init_cmd) {
            create_ok = dlss_->ngx_dlss.create_fg_handle(init_cmd, want, new_handle, &err_text);
        });
        if (!ran || !create_ok || !new_handle) {
            char quoted[768];
            DIAG(gpu_dlss_failed,
                 "type=create_fg width=%u height=%u render_width=%u render_height=%u format=%d text=%s", want.width,
                 want.height, want.render_width, want.render_height, int(want.backbuffer_format),
                 diag::quote(quoted, sizeof quoted, !ran ? "submission failed" : err_text.c_str()));
            return false;
        }
        next.fg_handle = std::shared_ptr<void>(new_handle, [this](void* h) { dlss_->ngx_dlss.release_fg_handle(h); });
        next.fg_generation = ++dlss_->fg_handle_generation;
        next.fg_params = want;
        changed = true;
        dlss_->fg_create_count.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_dlss_status, "what=fg_created output=%ux%u render=%ux%u fmt=%d multi_frame_count=%u multiplier=%ux",
             want.width, want.height, want.render_width, want.render_height, int(want.backbuffer_format),
             dlss_fg_multi_frame_count_, dlss_fg_multi_frame_count_ + 1);
    }

    if (changed) {
        auto published = std::make_shared<const FgBundle>(std::move(next));
        dlss_->close_fg_bundle = published;
        std::shared_ptr<const FgBundle> old;
        {
            std::lock_guard<std::mutex> bl(dlss_->fg_bundle_mutex);
            old = std::move(dlss_->published_fg_bundle);
            dlss_->published_fg_bundle = std::move(published);
        }
    }
    return true;
}

bool VkDeviceContext::dlss_fg_record_hudless_capture(VkCommandBuffer cmd, Image* display_buf,
                                                     const DlssHudlessHdrParams* hdr, VkImageView hdr_src_view,
                                                     D3D12Rect* out_src_rect, std::shared_ptr<FgImage>* out_target) {
    if (!config_.display.dlss_hudless)
        return false;
    std::unique_lock<std::mutex> dl(dlss_->mutex);
    if (!dlss_fg_active_ || (!config_.motion_fg && !dlss_->ngx_dlss.initialized()))
        return false;
    if (!display_buf || display_buf->image == VK_NULL_HANDLE || display_buf->width == 0 || display_buf->height == 0 ||
        display_buf->samples != 1 || (display_buf->aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0) {
        if (!dlss_->fg_hudless_fail_logged) {
            dlss_->fg_hudless_fail_logged = true;
            DIAG(gpu_dlss_failed, "type=hudless_capture reason=invalid_source");
        }
        return false;
    }

    const bool use_hdr_compute = (hdr != nullptr && hdr->enabled && hdr_src_view != VK_NULL_HANDLE);
    const VkColorSpaceKHR cur_cs = VkColorSpaceKHR(display_target_color_space_.load(std::memory_order_acquire));
    const VkFormat fg_format = (cur_cs == VK_COLOR_SPACE_HDR10_ST2084_EXT || use_hdr_compute)
                                   ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                                   : VK_FORMAT_R8G8B8A8_UNORM;
    const uint32_t dt_w = display_target_w_.load(std::memory_order_acquire);
    const uint32_t dt_h = display_target_h_.load(std::memory_order_acquire);
    const VkExtent2D target{dt_w ? dt_w : display_buf->width, dt_h ? dt_h : display_buf->height};
    const auto [tw, th] = (config_.anr_worker || !config_.motion_fg)
                              ? picture_extent(this, target.width, target.height) : target;
    const VkImageUsageFlags hudless_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        (fg_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ? VK_IMAGE_USAGE_STORAGE_BIT : 0u);
    if (!ensure_fg_image_ref(dlss_->fg_hudless_close, tw, th, fg_format, hudless_usage, VK_IMAGE_ASPECT_COLOR_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT, false)) {
        return false;
    }
    if (!dlss_fg_active_ || (!config_.motion_fg && !dlss_->ngx_dlss.initialized()) || !dlss_->fg_hudless_close ||
        dlss_->fg_hudless_close->image == VK_NULL_HANDLE || dlss_->fg_hudless_close->view == VK_NULL_HANDLE) {
        return false;
    }
    const FgImage& hudless_dst = *dlss_->fg_hudless_close;

    // Match PresentX's clamped source rect so fg_hudless_ aligns 1:1 with fg_backbuffer_.
    D3D12Rect last_rect{};
    {
        std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
        last_rect = dlss_->last_present_src_rect;
    }
    D3D12Rect src_r{0, 0, int32_t(display_buf->width), int32_t(display_buf->height)};
    if (last_rect.right > last_rect.left && last_rect.bottom > last_rect.top && last_rect.left >= 0 &&
        last_rect.top >= 0 && last_rect.right <= int32_t(display_buf->width) &&
        last_rect.bottom <= int32_t(display_buf->height)) {
        src_r = last_rect;
    }

    using dlss_detail::fill_dlss_image_barrier;
    if (use_hdr_compute) {
        if (!ensure_fg_hdr_hudless_pipeline_locked()) {
            if (!dlss_->fg_hudless_fail_logged) {
                dlss_->fg_hudless_fail_logged = true;
                DIAG(gpu_dlss_failed, "type=hudless_hdr_pipeline reason=create_failed");
            }
            return false;
        }
        const VkDescriptorSet set =
            dlss_->fg_hdr_hudless_sets[dlss_->fg_hdr_hudless_set_cursor++ % DlssState::kRrUnpackDescRing];
        VkDescriptorImageInfo ii[2]{};
        ii[0].imageView = hdr_src_view;
        ii[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        ii[1].imageView = hudless_dst.view;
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
        fill_dlss_image_barrier(pre[0], display_buf->image, display_buf->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        fill_dlss_image_barrier(pre[1], hudless_dst.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 2;
        dep.pImageMemoryBarriers = pre;
        vkCmdPipelineBarrier2(cmd, &dep);

        if (__builtin_expect(dlss_hook_checker_.enabled(), 0))
            dlss_hook_checker_.check_hudless_hdr(frame_number(), *hdr);

        HdrHudlessPushConstants pc{};
        pc.dst_w = tw;
        pc.dst_h = th;
        pc.src_left = src_r.left;
        pc.src_top = src_r.top;
        pc.src_right = src_r.right;
        pc.src_bottom = src_r.bottom;
        pc.peak_nits = (std::isfinite(hdr->peak_nits) && hdr->peak_nits > 1.0f) ? hdr->peak_nits : 1000.0f;
        pc.knee_ratio = (std::isfinite(hdr->knee_ratio) && hdr->knee_ratio > 0.0f && hdr->knee_ratio < 1.0f)
                            ? hdr->knee_ratio
                            : 0.9f;
        pc.rolloff = (std::isfinite(hdr->rolloff) && hdr->rolloff >= 0.0f) ? hdr->rolloff : 0.5f;
        pc.black_pt = std::isfinite(hdr->black_pt) ? hdr->black_pt : 0.0f;
        pc.paper_white_scale =
            (std::isfinite(hdr->paper_white_scale) && hdr->paper_white_scale > 0.0f) ? hdr->paper_white_scale : 1.0f;
        pc.contrast = (std::isfinite(hdr->contrast) && hdr->contrast > 0.0f) ? hdr->contrast : 1.0f;
        float mat_sum = 0.0f;
        for (int k = 0; k < 9; ++k)
            mat_sum += std::fabs(hdr->xyz_to_rec2020[k]);
        if (std::isfinite(mat_sum) && mat_sum > 0.1f) {
            for (int k = 0; k < 9; ++k)
                pc.m[k] = hdr->xyz_to_rec2020[k];
        }
        pc.d60_to_d65 = hdr->d60_to_d65;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->fg_hdr_hudless_pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dlss_->fg_hdr_hudless_layout, 0, 1, &set, 0,
                                nullptr);
        vkCmdPushConstants(cmd, dlss_->fg_hdr_hudless_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (tw + 7u) / 8u, (th + 7u) / 8u, 1u);

        VkImageMemoryBarrier2 post{};
        fill_dlss_image_barrier(post, hudless_dst.image, VK_IMAGE_ASPECT_COLOR_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &post;
        vkCmdPipelineBarrier2(cmd, &dep);

        if (out_src_rect)
            *out_src_rect = src_r;
        if (out_target)
            *out_target = dlss_->fg_hudless_close;
        return true;
    }

    VkImageMemoryBarrier2 pre[2]{};
    fill_dlss_image_barrier(pre[0], display_buf->image, display_buf->aspects, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    fill_dlss_image_barrier(pre[1], hudless_dst.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = pre;
    vkCmdPipelineBarrier2(cmd, &dep);

    VkImageBlit2 region{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
    region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.srcOffsets[0] = {src_r.left, src_r.top, 0};
    region.srcOffsets[1] = {src_r.right, src_r.bottom, 1};
    region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.dstOffsets[0] = {0, 0, 0};
    region.dstOffsets[1] = {int32_t(tw), int32_t(th), 1};
    VkBlitImageInfo2 blit{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
    blit.srcImage = display_buf->image;
    blit.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    blit.dstImage = hudless_dst.image;
    blit.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    blit.regionCount = 1;
    blit.pRegions = &region;
    blit.filter = (src_r.right - src_r.left == int32_t(tw) && src_r.bottom - src_r.top == int32_t(th))
                      ? VK_FILTER_NEAREST
                      : VK_FILTER_LINEAR;
    vkCmdBlitImage2(cmd, &blit);

    VkImageMemoryBarrier2 post{};
    fill_dlss_image_barrier(post, hudless_dst.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                            VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &post;
    vkCmdPipelineBarrier2(cmd, &dep);

    if (out_src_rect)
        *out_src_rect = src_r;
    if (out_target)
        *out_target = dlss_->fg_hudless_close;
    return true;
}

void VkDeviceContext::dlss_fg_commit_hudless_captures_from_batch(const std::vector<Recording*>& recs,
                                                                 const std::vector<uint32_t>& batch_uav_write_slots,
                                                                 uint64_t enqueue_frame) {
    if (!config_.display.dlss_hudless)
        return;

    size_t remaining_hudless = 0;
    for (const Recording* rec : recs)
        remaining_hudless += rec->dlss_hudless_captures.size();
    if (remaining_hudless == 0)
        return;

    const uint64_t pres_q0 = present_->last_q0_serial;
    const uint64_t worker_frame = enqueue_frame;
    std::vector<const Image*> prior_written_imgs;
    for (const Recording* rec : recs) {
        for (const Recording::DlssHudlessCapture& cap : rec->dlss_hudless_captures) {
            --remaining_hudless;
            Image* display_buf = cap.source;
            if (!display_buf)
                continue;

            // Validate in GPU submission order on gfx_submit (strictly after preceding PostFX batches/recordings and
            // strictly before the frame's queued Present executes on gfx_submit). Fail closed if display_buf has not
            // been written since the last present (or is still uninitialized).
            bool written_since_present = cap.written_in_list;
            if (!written_since_present && std::find(prior_written_imgs.begin(), prior_written_imgs.end(),
                                                    display_buf) != prior_written_imgs.end()) {
                written_since_present = true;
            }
            if (!written_since_present && display_buf->initialized.load(std::memory_order_acquire)) {
                if (display_buf->last_writer_q_serial[0].load(std::memory_order_acquire) > pres_q0) {
                    written_since_present = true;
                }
                if (!written_since_present) {
                    for (uint32_t q = 1; q < Image::kWriterMaxQueues; ++q) {
                        if (display_buf->last_writer_q_serial[q].load(std::memory_order_acquire) >
                            present_->last_peer_serial[q]) {
                            written_since_present = true;
                            break;
                        }
                    }
                }
                if (!written_since_present) {
                    std::lock_guard<std::mutex> vl(display_buf->views_mutex);
                    auto check_slot = [&](uint32_t h) noexcept -> bool {
                        if (!h)
                            return false;
                        const uint32_t bucket = h & kUavSlotHashMask;
                        if (pending_writers_.uav_slot_writer_serial[bucket][0].load(std::memory_order_acquire) >
                            pres_q0)
                            return true;
                        for (uint32_t q = 1; q < kMaxQueues; ++q) {
                            if (pending_writers_.uav_slot_writer_serial[bucket][q].load(std::memory_order_acquire) >
                                present_->last_peer_serial[q])
                                return true;
                        }
                        if (!batch_uav_write_slots.empty() &&
                            std::find(batch_uav_write_slots.begin(), batch_uav_write_slots.end(), h) !=
                                batch_uav_write_slots.end()) {
                            return true;
                        }
                        return false;
                    };
                    for (const ImageView* v : display_buf->views) {
                        if (check_slot(v->heap_storage.load(std::memory_order_acquire))) {
                            written_since_present = true;
                            break;
                        }
                        for (uint32_t eh : v->extra_heap_storage) {
                            if (check_slot(eh)) {
                                written_since_present = true;
                                break;
                            }
                        }
                        if (written_since_present)
                            break;
                    }
                }
            }
            if (!written_since_present) {
                {
                    // Invalidate this frame's capture because this recording's copy into its hudless target was
                    // already recorded on the GPU and may overwrite it with unwritten/stale contents.
                    std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
                    vk_detail::upsert_frame_entry(dlss_->fg_hudless_queue,
                                                  FgHudlessEntry{worker_frame, nullptr, {}, false});
                }
                dlss_->fg_hudless_unwritten_count.fetch_add(1, std::memory_order_relaxed);
                dlss_hook_checker_.note_drop_always("fg_hudless", "drop_hudless_unwritten", worker_frame);
                continue;
            }

            // Never acquire dlss_->mutex on gfx_submit: Close() recording threads may hold dlss_->mutex while calling
            // run_now() -> flush_gpu_memory(), which waits on gfx_submit.
            bool log_live = false;
            {
                std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
                vk_detail::upsert_frame_entry(
                    dlss_->fg_hudless_queue,
                    FgHudlessEntry{worker_frame, cap.target, cap.src_rect, cap.target != nullptr});
                dlss_->fg_hudless_seen_any = true;
                if (!dlss_->fg_hudless_logged_live) {
                    dlss_->fg_hudless_logged_live = true;
                    log_live = true;
                }
            }
            dlss_->fg_hudless_capture_count.fetch_add(1, std::memory_order_relaxed);
            if (cap.is_hdr)
                dlss_->fg_hdr_hudless_capture_count.fetch_add(1, std::memory_order_relaxed);
            if (log_live) {
                DIAG(gpu_dlss_status, "what=hudless_live hdr=%d rect=%dx%d", int(cap.is_hdr),
                     cap.src_rect.right - cap.src_rect.left, cap.src_rect.bottom - cap.src_rect.top);
            }
        }
        if (remaining_hudless == 0)
            break;
        for (const Image* img : rec->first_use)
            prior_written_imgs.push_back(img);
    }
}

VkDeviceContext::DlssFgLastEvalForTest VkDeviceContext::dlss_fg_last_eval_for_test() const noexcept {
    std::lock_guard<std::mutex> evl(dlss_->eval_mutex);
    return dlss_->fg_last_eval;
}

VkImage VkDeviceContext::fg_hudless_image_for_test(uint32_t& out_w, uint32_t& out_h, VkFormat& out_fmt) const noexcept {
    std::lock_guard<std::mutex> dl(dlss_->mutex);
    if (!dlss_->fg_hudless_close) {
        out_w = out_h = 0;
        out_fmt = VK_FORMAT_UNDEFINED;
        return VK_NULL_HANDLE;
    }
    out_w = dlss_->fg_hudless_close->width;
    out_h = dlss_->fg_hudless_close->height;
    out_fmt = dlss_->fg_hudless_close->format;
    return dlss_->fg_hudless_close->image;
}

bool VkDeviceContext::fg_hudless_valid_for_test() const noexcept {
    std::lock_guard<std::mutex> hl(dlss_->fg_hudless_state_mutex);
    for (const auto& e : dlss_->fg_hudless_queue)
        if (e.valid)
            return true;
    return false;
}

} // namespace host::gfx
