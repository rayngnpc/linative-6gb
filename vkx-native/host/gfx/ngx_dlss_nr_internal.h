#pragma once

// Private state and helpers shared exclusively among the DLSS 5 Neural Rendering translation units
// (ngx_dlss_nr.cpp, ngx_dlss_nr_vk_bridge.cpp, ngx_dlss_nr_win32.cpp).

#if defined(__linux__) && defined(__x86_64__)

#include "gfx/ngx_dlss.h"
#include "loader/import_registry.h"

#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>
#include <string>

namespace host::gfx::nr_detail {

#define NR_MS_ABI __attribute__((ms_abi))

constexpr uintptr_t kHostNgxCoreModule = 0x10000001ull;
constexpr uintptr_t kNvapiModule = 0x10000002ull;
constexpr uintptr_t kKernel32Module = 0x10000003ull;
constexpr uintptr_t kProcessHeapSentinel = 0x10000004ull;
constexpr uintptr_t kStdInHandle = 0x10000010ull;
constexpr uintptr_t kStdOutHandle = 0x10000011ull;
constexpr uintptr_t kStdErrHandle = 0x10000012ull;

// Serialized by NgxDlssNr's mutex for lifecycle; read-only pointers during evaluate.
struct ActiveBridgeState {
    std::mutex mu;
    uint8_t* dll_base = nullptr;
    uint32_t dll_image_size = 0;
    uint32_t rsrc_rva = 0;
    uint32_t rsrc_size = 0;
    std::string dll_path;
    std::u16string dll_path_w;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    uint64_t synthetic_luid = 0;
    uint32_t gpu_arch_id = 0;
    uint32_t gpu_impl_id = 0;
    uint32_t gpu_rev_id = 0;
    uint32_t pci_vendor_id = 0;
    uint32_t pci_device_id = 0;
    host::ImportRegistry* kernel32_registry = nullptr;
};

extern ActiveBridgeState g_bridge;

using MsVkVoidFn = void(NR_MS_ABI*)();

// Defined in ngx_dlss_nr_vk_bridge.cpp
std::u16string utf8_to_utf16(const std::string& s);
std::string utf16_to_utf8(const char16_t* w, int max_chars = -1);
std::string normalize_win_path(std::string p);
uint32_t infer_nvidia_arch_from_pci(const VkPhysicalDeviceProperties& props, uint32_t& out_impl,
                                    uint32_t& out_rev) noexcept;
void* NR_MS_ABI shim_nvapi_QueryInterface(uint32_t id);
MsVkVoidFn NR_MS_ABI ms_vkGetInstanceProcAddr(VkInstance inst, const char* name);
MsVkVoidFn NR_MS_ABI ms_vkGetDeviceProcAddr(VkDevice dev, const char* name);
void load_real_vk_table(VkInstance inst, VkDevice dev);
bool has_required_nr_vk_procs() noexcept;
uint64_t query_device_luid(VkPhysicalDevice physical_device) noexcept;
void emit_nr_barriers_pre(VkCommandBuffer cmd, const DlssNrEvalParams& params);
void emit_nr_barriers_post(VkCommandBuffer cmd, const DlssNrEvalParams& params);

// Defined in ngx_dlss_nr_win32.cpp
void bind_win32_imports(host::ImportRegistry& reg);

// vkx: nvngx_dlssnr.dll through the host's PE loader (vkx.h load_module / init_module / module_export) instead of the
// shared port's PeLoader. Each import goes to reg (their Win32 thunks) first, then to the host's own.
struct NrHostModule {
    uint64_t base = 0, size = 0;
    uint32_t from_thunks = 0; // imports bound to reg's thunks
};
bool nr_host_load(const std::string& path, host::ImportRegistry& reg, NrHostModule& out, std::string& err);
void nr_host_init(const NrHostModule& m, std::string& err); // err empty: DllMain ran and returned TRUE
void* nr_export(const NrHostModule& m, const char* name);
bool nr_section(const NrHostModule& m, const char* name, uint32_t& rva, uint32_t& size);

} // namespace host::gfx::nr_detail

#endif
