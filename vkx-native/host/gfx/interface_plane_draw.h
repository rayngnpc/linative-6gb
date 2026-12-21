#pragma once

// The interface plane on the card. Where its video settings ask for an interface of its own size (its Series S preset
// does; vkx asks at every native display size but 3840x2160, preset_overrides.h interface_plane_wanted), the title
// draws its whole interface (start screen, menus, map, HUD) into a 3840x2160 buffer and hands it to PresentX as a
// second plane, which the console's display lays over the picture. Here it is laid over the picture in the output
// ring: fitted into the picture's place keeping its aspect (both planes cover the whole screen on the console),
// blended by its alpha, its colours turned into what the ring holds. It goes on before any readback of the picture
// (dumps and screenshots hold it) and on generated frames too; frame generation sees the picture alone, so the
// interface is never interpolated.

#include <cstdint>
#include <utility>
#include <vector>

#include <vulkan/vulkan.h>

#include "perf_hud_draw.h" // PerfHudTarget: a target's encoding

namespace host::gfx {

class VkDeviceContext;
class Image;

// One present's interface plane, placed on a target.
struct InterfacePlane {
    VkImage image = VK_NULL_HANDLE;    // the title's image, in GENERAL
    VkImageView view = VK_NULL_HANDLE; // a sampled view of it
    uint32_t width = 0, height = 0;    // its image's size
    float uv[4] = {};                  // its source rectangle: u0, v0, u1, v1
    bool generating = false;           // HUD coverage is authoritative during frame generation
    VkRect2D area{};                   // where it goes, within the target
};

class InterfacePlaneDraw {
  public:
    // Read encoded values, not the hardware sRGB decode. Null on failure, diagnosed once per cause.
    VkImageView source_view(VkDeviceContext& ctx, Image& image, bool has_area);
    // Records `plane` drawn over `target` through `target_view`, a view of it with COLOR_ATTACHMENT usage. The target
    // is in `from` after writes by `from_stage`/`from_access`; it is left in TRANSFER_DST_OPTIMAL with the draw's
    // writes visible to transfers, whether or not anything was drawn. False: nothing was drawn (said once).
    bool record(VkDeviceContext& ctx, VkCommandBuffer cmd, const PerfHudTarget& target, VkImageView target_view,
                VkImageLayout from, VkPipelineStageFlags2 from_stage, VkAccessFlags2 from_access,
                const InterfacePlane& plane);
    // Says where the plane goes when that changes (gpu.interface_plane).
    void note(uint32_t width, uint32_t height, uint32_t format, uint32_t colour_space, const int32_t src[4],
              const VkRect2D& area, uint32_t target_w, uint32_t target_h);
    void destroy(VkDeviceContext& ctx);

  private:
    bool create_layout(VkDeviceContext& ctx);
    VkPipeline pipeline(VkDeviceContext& ctx, VkFormat format);
    enum class Skip { Uninitialized, EmptyDestination, NotSampled, NoView, NoUnorm, Pipeline, TargetView };
    void skipped(Skip reason, uint32_t format, uint32_t usage, const char* text = "");
    void fail(const char* operation, int code);

    bool layout_failed_ = false;
    uint32_t said_ = 0;   // the skip reasons said, one bit each
    uint32_t noted_[10] = {};
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    std::vector<std::pair<VkFormat, VkPipeline>> pipelines_;
};

} // namespace host::gfx
