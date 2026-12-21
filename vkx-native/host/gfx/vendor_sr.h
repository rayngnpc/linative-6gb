#pragma once
#include "gfx/ngx_dlss.h"
#include <memory>
#include <string>

namespace host::gfx::vendor_sr {
// Record on the submitter. The caller retains the session, images and views until
// retirement. No queue submission or ownership transfer occurs in record().
struct Size { uint32_t width, height; };
struct Config {
    Size capacity, output;
    bool inverted, hdr, jittered;
};

// The conversion path checks the original guest rectangles and formats before
// recording any transfers. Providers check their final view set independently.
Size active(const DlssSrEvalParams&);
bool inputs(Config, const DlssSrEvalParams&, Size);
bool supported_color(VkFormat format);

// d4r preset M, C ABI 1. Null views select transfer copies, so persistent
// descriptors never outlive a temporary guest view. Images need transfer usage.
struct MImage {
    VkImage image;
    VkImageView view;
    VkFormat format;
    VkImageLayout layout;
    VkImageAspectFlags aspect;
    uint32_t x, y;
};
struct MFrame {
    MImage color, depth, motion, output;
    float jitter[2], scale[2], offset[2];
    Size render;
    uint32_t reset, inverted, display_motion;
};
static_assert(sizeof(MImage) == 40 && sizeof(MFrame) == 208 && offsetof(MFrame, render) == 184);
struct MApi {
    uint32_t (*version)();
    const char* (*load)(VkPhysicalDevice, VkDevice, const char*, uint32_t, void**);
    uint32_t (*flags)(const void*);
    void (*release)(void*);
    const char* (*create)(void*, VkPhysicalDevice, VkDevice, uint32_t, uint32_t, uint32_t, uint32_t, void**);
    const char* (*record)(void*, VkCommandBuffer, const MFrame*);
    void (*destroy)(void*);
};

// Intel XeSS 3.0.2 Vulkan entry points use Win64 even on a native Linux host.
struct XeView {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    uint32_t width, height;
};
struct XeFrame {
    XeView color, motion, depth, exposure, responsive, output;
    float jitter[2], exposure_scale;
    uint32_t reset;
    Size input;
    uint32_t origins[6][2];
};
struct XeInit {
    Size output;
    uint32_t quality, flags, creation_mask, visible_mask;
    uint64_t external[4];
    VkPipelineCache cache;
};
static_assert(sizeof(XeView) == 48 && sizeof(XeFrame) == 360 && sizeof(XeInit) == 64);
static_assert(offsetof(XeFrame, output) == 240 && offsetof(XeFrame, origins) == 312);
struct XeApi {
    int32_t (__attribute__((ms_abi)) *create)(VkInstance, VkPhysicalDevice, VkDevice, void**);
    int32_t (__attribute__((ms_abi)) *init)(void*, const XeInit*);
    int32_t (__attribute__((ms_abi)) *velocity)(void*, float, float);
    int32_t (__attribute__((ms_abi)) *execute)(void*, VkCommandBuffer, const XeFrame*);
    int32_t (__attribute__((ms_abi)) *destroy)(void*);
};

class Session {
  public:
    virtual ~Session() = default;
    virtual bool record(VkCommandBuffer, const DlssSrEvalParams&, std::string&) = 0;
};
// Pass a device created with the dot2 feature set. Library and model stay
// private to this session and are destroyed after the last in-flight lease.
std::shared_ptr<Session> open_m(const std::string& folder, VkPhysicalDevice, VkDevice, Config, std::string&);
std::shared_ptr<Session> create_m(MApi, const std::string& model, VkPhysicalDevice, VkDevice, Config,
                                  std::shared_ptr<void> library, std::string&);
// Only call on an attached guest thread, with imports and required extensions
// verified and exclusive queue access for initialization. Inputs must be in
// SHADER_READ_ONLY_OPTIMAL; output must be GENERAL during execution.
std::shared_ptr<Session> create_xe(XeApi, VkInstance, VkPhysicalDevice, VkDevice, Config, uint32_t quality, std::string&, VkQueue exclusive_queue = VK_NULL_HANDLE, std::mutex* queue_lock = nullptr);
} // namespace host::gfx::vendor_sr
