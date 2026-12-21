#include "gfx/amd_fg.h"
#include <cmath>
#include <cstdio>

namespace host::gfx {
#if VKX_HAVE_AMD_FG
extern "C" unsigned vkx_ffx_create(VkPhysicalDevice, VkDevice, uint32_t, uint32_t, uint32_t, uint32_t, VkFormat,
                                   void **);
extern "C" unsigned vkx_ffx_record(void *, VkCommandBuffer, const DlssFgEvalParams *, uint32_t, bool, float, float);
extern "C" void vkx_ffx_destroy(void *);
#endif
bool AmdFg::supported() {
#if VKX_HAVE_AMD_FG
    return true;
#else
    return false;
#endif
}
AmdFg::~AmdFg() {
#if VKX_HAVE_AMD_FG
    if (handle_)
        vkx_ffx_destroy(handle_);
#endif
}
std::shared_ptr<AmdFg> AmdFg::create(VkPhysicalDevice gpu, VkDevice device, uint32_t rw, uint32_t rh, uint32_t w,
                                     uint32_t h, VkFormat fmt) {
#if VKX_HAVE_AMD_FG
    if (!gpu || !device || !rw || !rh || !w || !h || w > 16384 || h > 16384 || rw > 16384 || rh > 16384 ||
        (fmt != VK_FORMAT_R8G8B8A8_UNORM && fmt != VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
         fmt != VK_FORMAT_R16G16B16A16_SFLOAT))
        return {};
    auto fg = std::shared_ptr<AmdFg>(new AmdFg(rw, rh, w, h, fmt));
    if (!vkx_ffx_create(gpu, device, rw, rh, w, h, fmt, &fg->handle_) && fg->handle_)
        return fg;
#endif
    return {};
}
std::shared_ptr<void> AmdFg::record(VkCommandBuffer cmd, const DlssFgEvalParams &p, float ms, float meters,
                                    std::string &error) {
#if VKX_HAVE_AMD_FG
    auto fits = [&](const DlssImageResource &r) {
        return r.valid() && r.format == format_ && r.width == w_ && r.height == h_;
    };
    const auto &d = p.depth;
    const auto &m = p.motion_vectors;
    const auto &b = p.backbuffer;
    const auto &dst = p.output_interpolated;
    const bool scene = p.hudless.valid();
    const uint32_t rw = p.depth_subrect_w, rh = p.depth_subrect_h;
    if (failed_ || !cmd || !fits(b) || !fits(dst) || !dst.read_write || b.image == dst.image ||
        (scene && (!fits(p.hudless) || p.hudless.image == b.image || p.hudless.image == dst.image)) || !d.valid() ||
        !m.valid() ||
        (d.format != VK_FORMAT_R32_SFLOAT && d.format != VK_FORMAT_D32_SFLOAT &&
         d.format != VK_FORMAT_D32_SFLOAT_S8_UINT) ||
        m.format != VK_FORMAT_R16G16_SFLOAT || !rw || !rh || rw > rw_ || rh > rh_ || rw > d.width || rh > d.height ||
        rw > m.width || rh > m.height || p.mv_subrect_w != rw || p.mv_subrect_h != rh || p.mv_jittered ||
        !p.depth_inverted || p.backbuffer_subrect_x || p.backbuffer_subrect_y ||
        (p.backbuffer_subrect_w && p.backbuffer_subrect_w != w_) ||
        (p.backbuffer_subrect_h && p.backbuffer_subrect_h != h_) || p.depth_subrect_x || p.depth_subrect_y ||
        p.mv_subrect_x || p.mv_subrect_y || !std::isfinite(p.mv_scale_x) || !std::isfinite(p.mv_scale_y)) {
        error = "AMD FG: incompatible inputs, projection, or active rectangle";
        return {};
    }
    uint32_t slot = 0;
    while (slot < slots_.size() && !slots_[slot].expired())
        ++slot;
    if (slot == slots_.size()) {
        error = "AMD FG: four frames still in flight";
        return {};
    }
    auto lease = std::make_shared<uint32_t>(slot);
    slots_[slot] = lease;
    const bool reset = first_ || p.reset || p.backbuffer_frame_id != previous_ + 1 || hudless_ != scene;
    // External planes normally live in GENERAL. The SDK registers them as
    // compute-readable, including the source used for its history copy.
    auto transition = [&](bool before) {
        VkImageMemoryBarrier barriers[4]{};
        unsigned n = 0;
        for (const auto *image : {&b, &d, &m, &p.hudless}) {
            if (!image->valid())
                continue;
            auto &bar = barriers[n++];
            bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.srcAccessMask = bar.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            bar.oldLayout = before ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.newLayout = before ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
            bar.image = image->image;
            bar.subresourceRange = image->subresource_range;
            if (image->barrier_aspect_mask)
                bar.subresourceRange.aspectMask = image->barrier_aspect_mask;
        }
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = memory.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &memory,
                             0, nullptr, n, barriers);
    };
    transition(true);
    const unsigned rc = vkx_ffx_record(handle_, cmd, &p, slot, reset, std::isfinite(ms) && ms > 0 ? ms : 16.667f,
                                       std::isfinite(meters) && meters > 0 ? meters : 1.f);
    transition(false);
    if (rc) {
        failed_ = true;
        error = "AMD FG: SDK recording failed: " + std::to_string(rc);
        return {};
    }
    if (first_)
        std::fprintf(stderr, "vkx: AMD FSR frame interpolation dispatched\n");
    first_ = false;
    previous_ = p.backbuffer_frame_id;
    hudless_ = scene;
    return lease;
#else
    error = "AMD FG SDK not built";
    return {};
#endif
}
} // namespace host::gfx
