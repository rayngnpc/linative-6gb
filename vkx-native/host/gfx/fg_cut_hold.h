#pragma once
// Frame generation's scene-cut hold (ANR): the generator is given a 16-byte buffer as DLSSG.OutputDisableInterpolation
// and writes a non-zero word into it when it judges the frame a scene cut, where a generated frame would blend two
// unrelated pictures. After each evaluation a compute pass reads that word on the GPU and, when it is set, copies the
// rendered frame over the generated one. No CPU readback. GFX_FG_CUT_HOLD=0 turns it off.
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace host::gfx {

// NVSDK_NGX_Resource_VK holding a buffer (NVSDK_NGX_BufferInfo_VK in the union, Type 1). Same size and Type/ReadWrite
// offsets as the image form (radeon::Resource).
struct NgxBufferResource {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint32_t bytes = 0;
    uint32_t unused[9]{};
    uint32_t type = 1; // NVSDK_NGX_RESOURCE_VK_TYPE_VK_BUFFER
    bool read_write = true;
};
static_assert(sizeof(NgxBufferResource) == 56 && offsetof(NgxBufferResource, type) == 48 &&
              offsetof(NgxBufferResource, read_write) == 52);

class FgCutHold {
  public:
    static constexpr uint32_t kWordBytes = 16;
    struct Rects {
        int32_t src_x, src_y, dst_x, dst_y, w, h;
    };
    static_assert(sizeof(Rects) == 24);

    ~FgCutHold();
    FgCutHold(const FgCutHold&) = delete;
    FgCutHold& operator=(const FgCutHold&) = delete;
    // GFX_FG_CUT_HOLD unset or anything but "0".
    static bool wanted();
    // The pipeline and one word buffer (device-local; zeroed by clear()). Null when any Vulkan call fails.
    static std::unique_ptr<FgCutHold> create(VkDevice, VkPhysicalDevice);
    // Zero the word (record once before the first evaluation, on the creation command buffer).
    void clear(VkCommandBuffer) const;
    // The generator's DLSSG.OutputDisableInterpolation; stays valid while this object lives.
    const NgxBufferResource* resource() const { return &resource_; }
    // After an evaluation (its writes made visible by an all-commands barrier): when the word is set, `real` (sampled,
    // GENERAL) is copied into `generated` (storage, GENERAL, the same format) over `rects`. Ends with an all-commands
    // memory barrier.
    void record(VkCommandBuffer, VkImageView real, VkImageView generated, const Rects&) const;

  private:
    FgCutHold() = default;
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    NgxBufferResource resource_{};
};

} // namespace host::gfx
