#pragma once

// The host's interface on the card (vkx_ui_*, abi/vkx_ui.cpp): one frame of Dear ImGui's triangles, copied out of
// ImGui so this file needs none of it, drawn over the presented picture with each command's texture and clip.
// Colours are sRGB, straight alpha; the program turns them into what the target holds, as the performance HUD does.

#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "perf_hud_draw.h"

namespace host::gfx {

class VkDeviceContext;

struct UiVertex { // ImDrawVert's layout
    float x, y, u, v;
    uint32_t colour; // R, G, B, A bytes
};
// A texture the frame's commands name: RGBA8, sRGB, straight alpha, rows top first, width * 4 bytes each. A new
// generation uploads its pixels, which stay valid until the next frame is built.
struct UiTexture {
    uint32_t id = 0;
    uint32_t width = 0, height = 0;
    uint64_t generation = 0;
    const uint8_t* rgba = nullptr;
};
struct UiDrawCmd {
    uint32_t texture = 0;
    uint32_t first_index = 0, index_count = 0;
    int32_t vertex_offset = 0;
    float clip[4] = {}; // left, top, right, bottom in the output's pixels
};
struct UiFrame {
    uint32_t width = 0, height = 0; // the output it was laid out for
    std::vector<UiVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<UiDrawCmd> cmds;
    std::vector<UiTexture> textures; // every texture alive; one missing from it is freed
};

class UiDraw {
  public:
    static constexpr uint32_t kSlots = PerfHudDraw::kSlots;

    // Takes a frame's triangles into `slot`'s buffers, whose last use has finished. False: nothing to draw.
    bool prepare(VkDeviceContext& ctx, uint32_t slot, const UiFrame& frame);
    // Records the draw over `target` (TRANSFER_DST_OPTIMAL before and after), through `view` of it.
    void record(VkDeviceContext& ctx, VkCommandBuffer cmd, const PerfHudTarget& target, VkImageView view,
                uint32_t slot);
    void destroy(VkDeviceContext& ctx);

  private:
    struct Buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        VkDeviceSize size = 0;
    };
    struct Texture {
        uint32_t id = 0;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t width = 0, height = 0;
        uint64_t generation = 0;
        bool written = false;   // has had pixels (its layout is SHADER_READ_ONLY)
        uint32_t retire_in = 0; // for a retired one: prepares left before it is freed
    };
    struct Upload {
        Texture* texture;
        VkDeviceSize offset; // in the slot's staging buffer
    };
    struct Prepared {
        std::vector<UiDrawCmd> cmds;
        std::vector<Upload> uploads;
        bool ready = false;
    };
    bool create_layout(VkDeviceContext& ctx);
    VkPipeline pipeline(VkDeviceContext& ctx, VkFormat format);
    bool ensure(VkDeviceContext& ctx, Buffer& b, VkDeviceSize bytes, VkBufferUsageFlags usage);
    Texture* texture(VkDeviceContext& ctx, const UiTexture& t);
    void free_texture(VkDevice dev, Texture& t);
    void fail(const char* operation, int code);

    bool failed_ = false;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    std::vector<std::pair<VkFormat, VkPipeline>> pipelines_;
    std::vector<Texture*> textures_;
    std::vector<Texture*> retired_;
    Buffer vertices_[kSlots], indices_[kSlots], staging_[kSlots];
    Prepared prepared_[kSlots];
};

} // namespace host::gfx
