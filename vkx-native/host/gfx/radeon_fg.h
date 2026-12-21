#pragma once

#include "gfx/ngx_dlss.h"

#include <filesystem>

namespace host::gfx {

class RadeonFg;

// Native Linux DLSS-G feature library, not the NGX core. Before Vulkan startup the
// launcher must point VK_ADD_LAYER_PATH at root/nvxrt and NVXRT_CACHE at root/cache.
// Never enable the layer or load the NVML compatibility library for normal NGX.
class RadeonFgRuntime final {
  public:
    static constexpr const char* layer = "VK_LAYER_NVXRT_nvx";
    static constexpr const char* extensions[] = {"VK_NVX_binary_import", "VK_NVX_image_view_handle"};
    static bool needs_scalar_mma(uint32_t amd_device_id);
    // CPU-only installation check. root must be a trusted, absolute local installation directory.
    static bool check_install(const std::filesystem::path& root, uint32_t amd_device_id, std::string& why);

    static std::shared_ptr<RadeonFgRuntime> open(const std::filesystem::path& root, const std::wstring& log_dir,
                                                 VkInstance, VkPhysicalDevice, VkDevice, PFN_vkGetInstanceProcAddr,
                                                 PFN_vkGetDeviceProcAddr, std::string& why);
    // physical: for the scene-cut hold's word buffer (fg_cut_hold.h).
    static std::shared_ptr<RadeonFgRuntime> from_anr(std::unique_ptr<class AnrFg>, VkPhysicalDevice, VkDevice,
                                                     PFN_vkCmdPipelineBarrier);
    uint32_t max_generated() const;
    // Record on the normal one-shot initialization command buffer. Submit and wait before first use.
    std::shared_ptr<RadeonFg> create(VkCommandBuffer, const DlssFgCreateParams&, bool lite, std::string& why);

  private:
    friend class RadeonFg;
    struct State;
    explicit RadeonFgRuntime(std::shared_ptr<State> state) : state_(std::move(state)) {}
    std::shared_ptr<State> state_;
};

// Keep in FgBundle until the final submission using it retires. Drop all bundles
// and the runtime before destroying VkDevice. All input/output images stay GENERAL.
class RadeonFg final {
  public:
    ~RadeonFg();
    RadeonFg(const RadeonFg&) = delete;
    RadeonFg& operator=(const RadeonFg&) = delete;
    bool record(VkCommandBuffer, const DlssFgEvalParams&, std::string& why);

  private:
    friend class RadeonFgRuntime;
    struct Feature;
    explicit RadeonFg(std::unique_ptr<Feature>);
    std::unique_ptr<Feature> feature_;
};

} // namespace host::gfx
