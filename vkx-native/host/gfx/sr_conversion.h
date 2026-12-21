#pragma once
#include "gfx/vendor_sr.h"

namespace host::gfx::vendor_sr {
// Actual VkImage creation properties, not the guest DXGI format or the view
// requested by the game. A blit always interprets the image's base format.
struct Surface {
    VkFormat format{};
    VkImageUsageFlags usage{};
    bool operator==(const Surface&) const = default;
};
struct Surfaces {
    Surface color, depth, motion, output;
    bool operator==(const Surfaces&) const = default;
    bool supports(bool intel) const;
    bool supports_fsr(VkPhysicalDevice) const;
};

// One pair at most per SR context. No host descriptors are rewritten between
// submissions. The same queue orders both the scratch planes and SDK history.
class Conversion {
    struct Plane {
        VkDevice device{};
        VkDeviceMemory memory{};
        DlssImageResource resource{};
        ~Plane();
        bool create(VkPhysicalDevice, VkDevice, Size, bool output);
    } color_, output_;
    Config config_{};
    Surfaces surfaces_{};
  public:
    Conversion() = default;
    Conversion(const Conversion&) = delete;
    Conversion& operator=(const Conversion&) = delete;
    // Called once at Close. Preset M performs its own blits with null views.
    bool prepare(VkPhysicalDevice, VkDevice, Config, Surfaces, bool intel, std::string&);
    // The FSR 4 sidecar accepts the guest inputs but cannot write RGB9E5 directly.
    bool prepare_output(VkPhysicalDevice, VkDevice, Size, Surface);
    bool accepts(const DlssSrEvalParams&) const;
    // Bracket the existing GENERAL -> shader -> GENERAL barriers. No blits
    // for native RGBA16F or preset M. Only the active rectangles are copied.
    void begin(VkCommandBuffer, DlssSrEvalParams&) const;
    void finish(VkCommandBuffer, const DlssSrEvalParams& guest) const;
};
} // namespace host::gfx::vendor_sr
