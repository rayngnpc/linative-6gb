#pragma once

// Private helpers shared across the vk_dlss*.cpp translation units.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace host::gfx {

class VkDeviceContext;

namespace dlss_detail {

extern std::mutex g_dlss_aux_mutex;
extern std::unordered_map<const VkDeviceContext*, std::pair<uint32_t, uint32_t>> g_fg_present_subrects;

bool ensure_color_sanitize_pipeline(const VkDeviceContext* owner, VkDevice dev, VkPipelineCache cache);
void destroy_color_sanitize_pipeline(const VkDeviceContext* owner, VkDevice dev) noexcept;
void dispatch_color_sanitize_in_place(const VkDeviceContext* owner, VkDevice dev, VkCommandBuffer cmd, VkImage image,
                                      VkImageView view, VkImageAspectFlags aspect, VkImageLayout layout, uint32_t w,
                                      uint32_t h) noexcept;

// Row-major, row-vector (`v_out = v_in * M`) camera matrix snapshot input for DLSS-FG matrix derivation.
struct FgCameraMatrixInput {
    bool valid = false;
    float world_to_view[16]{};
    float view_to_clip[16]{};
    float normalized_jitter[2]{};
    bool has_normalized_jitter = false;
};

// Derived row-major, row-vector matrices & camera basis for `DlssFgEvalParams` (`NVSDK_NGX_DLSSG_Opt_Eval_Params`).
struct FgDerivedCameraMatrices {
    bool used_live_matrices = false;
    bool used_prev_matrices = false;
    float camera_view_to_clip[16]{};
    float clip_to_camera_view[16]{};
    float clip_to_prev_clip[16]{};
    float prev_clip_to_clip[16]{};
    float camera_pos[3]{};
    float camera_right[3]{1.0f, 0.0f, 0.0f};
    float camera_up[3]{0.0f, 1.0f, 0.0f};
    float camera_fwd[3]{0.0f, 0.0f, 1.0f};
};

void strip_normalized_jitter(float view_to_clip[16], const float normalized_jitter[2],
                             bool has_normalized_jitter) noexcept;
bool invert_mat4_f64(const double m[16], double out[16]) noexcept;
void derive_fg_camera_matrices(const FgCameraMatrixInput& cur, const FgCameraMatrixInput& prev, bool reset,
                               float fallback_fov_y, float fallback_aspect, float fallback_near, float fallback_far,
                               bool depth_inverted, FgDerivedCameraMatrices& out) noexcept;

// gate 77 (GFX_MB_P3): set while recording a DLSS evaluate for the compute queue: graphics-only stages and accesses are
// stripped (their producers ran on queue 0 before the fork, which the fork's semaphore covers)
inline thread_local bool tl_dlss_compute_queue = false;
// gate 79 (GFX_P3_HOLE): the FG/NR depth capture copies from this snapshot of the DLSS depth input instead (the
// evaluate's own depth input is redirected to it in its eval params)
inline thread_local VkImage tl_p3_depth_src = VK_NULL_HANDLE;
inline void dlss_compute_masks(VkPipelineStageFlags2& s, VkAccessFlags2& a) noexcept {
    constexpr VkPipelineStageFlags2 keep = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |
                                           VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT |
                                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    constexpr VkAccessFlags2 drop = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;
    s &= keep;
    a &= ~drop;
    if (!s) {
        s = VK_PIPELINE_STAGE_2_NONE;
        a = 0;
    }
}
inline void fill_dlss_image_barrier(VkImageMemoryBarrier2& b, VkImage img, VkImageAspectFlags asp, VkImageLayout layout,
                                    VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a, VkPipelineStageFlags2 dst_s,
                                    VkAccessFlags2 dst_a) noexcept {
    if (__builtin_expect(tl_dlss_compute_queue, 0)) {
        dlss_compute_masks(src_s, src_a);
        dlss_compute_masks(dst_s, dst_a);
    }
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = src_s;
    b.srcAccessMask = src_a;
    b.dstStageMask = dst_s;
    b.dstAccessMask = dst_a;
    b.oldLayout = layout;
    b.newLayout = layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {asp, 0, 1, 0, 1};
}

inline void fill_dlss_image_barrier(VkImageMemoryBarrier2& b, VkImage img, VkImageAspectFlags asp,
                                    VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a, VkPipelineStageFlags2 dst_s,
                                    VkAccessFlags2 dst_a) noexcept {
    fill_dlss_image_barrier(b, img, asp, VK_IMAGE_LAYOUT_GENERAL, src_s, src_a, dst_s, dst_a);
}

} // namespace dlss_detail

} // namespace host::gfx
