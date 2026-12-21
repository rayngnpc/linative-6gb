#pragma once

// Opt-in in-process NVIDIA DLSS 5 Neural Rendering (DLSSNR / NGX Feature 18) Vulkan adapter.
// Loads nvngx_dlssnr.dll in-process on Linux via host::PeLoader with an ms_abi <-> sysv_abi Vulkan/NGX bridge so
// DLSS 5 executes directly on our VkDevice and VkCommandBuffer via VK_NVX_binary_import + VK_NVX_image_view_handle
// with zero Wine or cross-process IPC overhead.
//
// Single owner for the DLSS-NR PE module, Vulkan thunk table, MSVC NVSDK_NGX_Parameter vtable, and Feature 18
// lifecycle. Never loads nvngx_dlssnr.dll unless explicitly initialized.

#include "gfx/ngx_dlss.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace host::gfx {

class NgxDlssNr {
  public:
    NgxDlssNr();
    ~NgxDlssNr();

    NgxDlssNr(const NgxDlssNr&) = delete;
    NgxDlssNr& operator=(const NgxDlssNr&) = delete;

    // Locates nvngx_dlssnr.dll from explicit_dll_path, feature_search_path, /dlss-nr, or local/third-party/dlss-nr/.
    static std::string locate_dll(const std::string& feature_search_path = {},
                                  const std::string& explicit_dll_path = {});

    // Vulkan instance and device extensions required by NGXCubinVulkan in nvngx_dlssnr.dll.
    static void required_instance_extensions(std::vector<std::string>& out);
    static void required_device_extensions(std::vector<std::string>& out);

    // Loads nvngx_dlssnr.dll and initializes its Vulkan NGX snippet on an existing Vulkan device.
    bool initialize(VkInstance instance, VkPhysicalDevice physical_device, VkDevice device,
                    const std::string& feature_search_path, const std::string& data_path,
                    std::string* out_error = nullptr, const std::string& explicit_dll_path = {});

    bool initialized() const noexcept;
    bool feature_created() const noexcept;

    DlssNrCapabilities query_capabilities() const;

    bool create_feature(VkCommandBuffer cmd, const DlssNrCreateParams& params, std::string* out_error = nullptr);
    bool evaluate(VkCommandBuffer cmd, const DlssNrEvalParams& params, std::string* out_error = nullptr);
    void destroy_feature();
    void shutdown();

    uint32_t last_ngx_result() const noexcept;
    std::string last_error() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace host::gfx
