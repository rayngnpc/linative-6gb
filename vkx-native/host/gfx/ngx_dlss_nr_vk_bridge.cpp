#include "gfx/ngx_dlss_nr_internal.h"

#if defined(__linux__) && defined(__x86_64__)

#include <cctype>
#include <cstring>
#include <vector>

namespace host::gfx::nr_detail {

ActiveBridgeState g_bridge;

// --------------------------------------------------------------------------- UTF-8 <-> UTF-16LE helpers

std::u16string utf8_to_utf16(const std::string& s) {
    std::u16string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        if (c < 0x80) {
            cp = c;
            ++i;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
            i += 4;
        } else {
            cp = '?';
            ++i;
        }
        if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char16_t>(cp));
        } else {
            cp -= 0x10000u;
            out.push_back(static_cast<char16_t>(0xD800u + (cp >> 10)));
            out.push_back(static_cast<char16_t>(0xDC00u + (cp & 0x3FFu)));
        }
    }
    return out;
}

std::string utf16_to_utf8(const char16_t* w, int max_chars) {
    if (!w)
        return {};
    std::string out;
    for (int i = 0; max_chars < 0 ? (w[i] != 0) : (i < max_chars); ++i) {
        uint32_t cp = static_cast<uint16_t>(w[i]);
        if (cp >= 0xD800u && cp <= 0xDBFFu && (max_chars < 0 || i + 1 < max_chars)) {
            uint32_t lo = static_cast<uint16_t>(w[i + 1]);
            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                ++i;
            }
        }
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    return out;
}

std::string normalize_win_path(std::string p) {
    for (char& c : p) {
        if (c == '\\')
            c = '/';
    }
    if (p.size() >= 2 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':')
        p.erase(0, 2);
    return p;
}

uint32_t infer_nvidia_arch_from_pci(const VkPhysicalDeviceProperties& props, uint32_t& out_impl,
                                    uint32_t& out_rev) noexcept {
    out_impl = 0;
    out_rev = 0xa1;
    if (props.vendorID != 0x10deu)
        return 0u;
    const uint32_t dev = props.deviceID;
    // NVIDIA PCI device ID ranges -> NV_GPU_ARCHITECTURE_ID (from NVAPI / Mesa):
    //   Blackwell GB20x (RTX 50-series): 0x2b00..0x2fff -> 0x1b0 (NV_GPU_ARCHITECTURE_GB200)
    //   Ada Lovelace AD10x (RTX 40):     0x2600..0x28ff -> 0x190 (NV_GPU_ARCHITECTURE_AD100)
    //   Ampere GA10x (RTX 30):           0x2200..0x25ff -> 0x170 (NV_GPU_ARCHITECTURE_GA100)
    //   Turing TU10x (RTX 20):           0x1e00..0x21ff -> 0x160 (NV_GPU_ARCHITECTURE_TU100)
    if (dev >= 0x2b00u && dev <= 0x2fffu) {
        out_impl = 0x3u;
        return 0x1b0u;
    }
    if (dev >= 0x2600u && dev <= 0x28ffu) {
        out_impl = 0x3u;
        return 0x190u;
    }
    if (dev >= 0x2200u && dev <= 0x25ffu) {
        out_impl = 0x2u;
        return 0x170u;
    }
    if (dev >= 0x1e00u && dev <= 0x21ffu) {
        out_impl = 0x2u;
        return 0x160u;
    }
    // Secondary fallback from deviceName for future Blackwell/post-Blackwell SKUs.
    if (std::strstr(props.deviceName, "RTX 50") != nullptr || std::strstr(props.deviceName, "RTX PRO") != nullptr ||
        std::strstr(props.deviceName, "Blackwell") != nullptr) {
        out_impl = 0x3u;
        return 0x1b0u;
    }
    if (std::strstr(props.deviceName, "RTX 40") != nullptr)
        return 0x190u;
    return 0x170u;
}

// --------------------------------------------------------------------------- Minimal NvAPI shim (5 queries)

namespace {

int32_t NR_MS_ABI shim_nvapi_ok0() {
    return 0;
}
int32_t NR_MS_ABI shim_nvapi_ok1(uint32_t) {
    return 0;
}

int32_t NR_MS_ABI shim_nvapi_EnumPhysicalGPUs(void** handles, uint32_t* count) {
    if (!handles || !count)
        return -5; // NVAPI_INVALID_ARGUMENT
    handles[0] = reinterpret_cast<void*>(1);
    *count = 1;
    return 0;
}

int32_t NR_MS_ABI shim_nvapi_GetLogicalGPUFromPhysicalGPU(void* phys, void** out_logical) {
    if (!phys || !out_logical)
        return -5;
    *out_logical = reinterpret_cast<void*>(1);
    return 0;
}

int32_t NR_MS_ABI shim_nvapi_GPU_GetLogicalGpuInfo(void* logical, void* info_buf) {
    if (!logical || !info_buf)
        return -5;
    // NV_LOGICAL_GPU_DATA: +0x00 version (0x10238), +0x08 LUID* pOSAdapterId (verified @ 0x18004917b).
    uint64_t* luid_ptr = *reinterpret_cast<uint64_t**>(static_cast<uint8_t*>(info_buf) + 8);
    if (luid_ptr)
        *luid_ptr = g_bridge.synthetic_luid;
    return 0;
}

int32_t NR_MS_ABI shim_nvapi_GPU_GetArchInfo(void* phys, void* arch_buf) {
    if (!phys || !arch_buf)
        return -5;
    // NV_GPU_ARCH_INFO_V2: +0x00 version (0x20010), +0x04 architecture_id, +0x08 implementation_id, +0x0c revision_id.
    auto* u32 = static_cast<uint32_t*>(arch_buf);
    u32[1] = g_bridge.gpu_arch_id;
    u32[2] = g_bridge.gpu_impl_id;
    u32[3] = g_bridge.gpu_rev_id;
    return 0;
}

// --------------------------------------------------------------------------- ms_abi -> sysv_abi Vulkan thunks

struct RealVkTable {
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2 = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 GetPhysicalDeviceImageFormatProperties2 = nullptr;

    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress = nullptr;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;

    PFN_vkCreateCuModuleNVX CreateCuModuleNVX = nullptr;
    PFN_vkDestroyCuModuleNVX DestroyCuModuleNVX = nullptr;
    PFN_vkCreateCuFunctionNVX CreateCuFunctionNVX = nullptr;
    PFN_vkDestroyCuFunctionNVX DestroyCuFunctionNVX = nullptr;
    PFN_vkCmdCuLaunchKernelNVX CmdCuLaunchKernelNVX = nullptr;
    PFN_vkGetImageViewHandleNVX GetImageViewHandleNVX = nullptr;
    PFN_vkGetImageViewHandle64NVX GetImageViewHandle64NVX = nullptr;
    PFN_vkGetImageViewAddressNVX GetImageViewAddressNVX = nullptr;

    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdClearColorImage CmdClearColorImage = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdCopyImage CmdCopyImage = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdPushDescriptorSetKHR CmdPushDescriptorSetKHR = nullptr;
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT CmdBeginDebugUtilsLabelEXT = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT CmdEndDebugUtilsLabelEXT = nullptr;
    PFN_vkSetDebugUtilsObjectNameEXT SetDebugUtilsObjectNameEXT = nullptr;
};

RealVkTable g_vk;

#define VK_THUNK(Name, Ret, Params, Args)                                                                              \
    Ret NR_MS_ABI ms_vk##Name Params {                                                                                 \
        return g_vk.Name Args;                                                                                         \
    }

VK_THUNK(EnumerateDeviceExtensionProperties, VkResult,
         (VkPhysicalDevice a, const char* b, uint32_t* c, VkExtensionProperties* d), (a, b, c, d))
VK_THUNK(GetPhysicalDeviceProperties, void, (VkPhysicalDevice a, VkPhysicalDeviceProperties* b), (a, b))
VK_THUNK(GetPhysicalDeviceMemoryProperties, void, (VkPhysicalDevice a, VkPhysicalDeviceMemoryProperties* b), (a, b))
VK_THUNK(GetPhysicalDeviceMemoryProperties2, void, (VkPhysicalDevice a, VkPhysicalDeviceMemoryProperties2* b), (a, b))
VK_THUNK(GetPhysicalDeviceImageFormatProperties2, VkResult,
         (VkPhysicalDevice a, const VkPhysicalDeviceImageFormatInfo2* b, VkImageFormatProperties2* c), (a, b, c))

void NR_MS_ABI ms_vkGetPhysicalDeviceProperties2(VkPhysicalDevice pd, VkPhysicalDeviceProperties2* p) {
    g_vk.GetPhysicalDeviceProperties2(pd, p);
    // On Linux Vulkan, VkPhysicalDeviceIDProperties::deviceLUIDValid is VK_FALSE. Synthesize a stable LUID from
    // deviceUUID so NGXCubinVulkan::GetLUIDFromDevice matches our NvAPI_GPU_GetLogicalGpuInfo LUID.
    for (auto* base = static_cast<VkBaseOutStructure*>(p ? p->pNext : nullptr); base != nullptr; base = base->pNext) {
        if (base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES) {
            auto* idp = reinterpret_cast<VkPhysicalDeviceIDProperties*>(base);
            if (idp->deviceLUIDValid == VK_FALSE) {
                uint64_t luid = 0;
                std::memcpy(&luid, idp->deviceUUID, sizeof(luid));
                if (luid == 0)
                    luid = 0x50804E5647583530ull;
                std::memcpy(idp->deviceLUID, &luid, sizeof(luid));
                idp->deviceLUIDValid = VK_TRUE;
                if (idp->deviceNodeMask == 0)
                    idp->deviceNodeMask = 1;
                g_bridge.synthetic_luid = luid;
            } else {
                uint64_t luid = 0;
                std::memcpy(&luid, idp->deviceLUID, sizeof(luid));
                g_bridge.synthetic_luid = luid;
            }
        }
    }
}

VK_THUNK(AllocateMemory, VkResult,
         (VkDevice a, const VkMemoryAllocateInfo* b, const VkAllocationCallbacks* c, VkDeviceMemory* d), (a, b, c, d))
VK_THUNK(FreeMemory, void, (VkDevice a, VkDeviceMemory b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(MapMemory, VkResult,
         (VkDevice a, VkDeviceMemory b, VkDeviceSize c, VkDeviceSize d, VkMemoryMapFlags e, void** f),
         (a, b, c, d, e, f))
VK_THUNK(UnmapMemory, void, (VkDevice a, VkDeviceMemory b), (a, b))
VK_THUNK(CreateBuffer, VkResult, (VkDevice a, const VkBufferCreateInfo* b, const VkAllocationCallbacks* c, VkBuffer* d),
         (a, b, c, d))
VK_THUNK(DestroyBuffer, void, (VkDevice a, VkBuffer b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(BindBufferMemory, VkResult, (VkDevice a, VkBuffer b, VkDeviceMemory c, VkDeviceSize d), (a, b, c, d))
VK_THUNK(GetBufferMemoryRequirements, void, (VkDevice a, VkBuffer b, VkMemoryRequirements* c), (a, b, c))
VK_THUNK(GetBufferDeviceAddress, VkDeviceAddress, (VkDevice a, const VkBufferDeviceAddressInfo* b), (a, b))
VK_THUNK(CreateImage, VkResult, (VkDevice a, const VkImageCreateInfo* b, const VkAllocationCallbacks* c, VkImage* d),
         (a, b, c, d))
VK_THUNK(DestroyImage, void, (VkDevice a, VkImage b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(BindImageMemory, VkResult, (VkDevice a, VkImage b, VkDeviceMemory c, VkDeviceSize d), (a, b, c, d))
VK_THUNK(GetImageMemoryRequirements, void, (VkDevice a, VkImage b, VkMemoryRequirements* c), (a, b, c))
VK_THUNK(CreateImageView, VkResult,
         (VkDevice a, const VkImageViewCreateInfo* b, const VkAllocationCallbacks* c, VkImageView* d), (a, b, c, d))
VK_THUNK(DestroyImageView, void, (VkDevice a, VkImageView b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(CreateSampler, VkResult,
         (VkDevice a, const VkSamplerCreateInfo* b, const VkAllocationCallbacks* c, VkSampler* d), (a, b, c, d))
VK_THUNK(DestroySampler, void, (VkDevice a, VkSampler b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(CreateQueryPool, VkResult,
         (VkDevice a, const VkQueryPoolCreateInfo* b, const VkAllocationCallbacks* c, VkQueryPool* d), (a, b, c, d))
VK_THUNK(DestroyQueryPool, void, (VkDevice a, VkQueryPool b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(GetQueryPoolResults, VkResult,
         (VkDevice a, VkQueryPool b, uint32_t c, uint32_t d, size_t e, void* f, VkDeviceSize g, VkQueryResultFlags h),
         (a, b, c, d, e, f, g, h))
VK_THUNK(CreateDescriptorSetLayout, VkResult,
         (VkDevice a, const VkDescriptorSetLayoutCreateInfo* b, const VkAllocationCallbacks* c,
          VkDescriptorSetLayout* d),
         (a, b, c, d))
VK_THUNK(DestroyDescriptorSetLayout, void, (VkDevice a, VkDescriptorSetLayout b, const VkAllocationCallbacks* c),
         (a, b, c))
VK_THUNK(CreatePipelineLayout, VkResult,
         (VkDevice a, const VkPipelineLayoutCreateInfo* b, const VkAllocationCallbacks* c, VkPipelineLayout* d),
         (a, b, c, d))
VK_THUNK(DestroyPipelineLayout, void, (VkDevice a, VkPipelineLayout b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(CreateShaderModule, VkResult,
         (VkDevice a, const VkShaderModuleCreateInfo* b, const VkAllocationCallbacks* c, VkShaderModule* d),
         (a, b, c, d))
VK_THUNK(DestroyShaderModule, void, (VkDevice a, VkShaderModule b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(CreateComputePipelines, VkResult,
         (VkDevice a, VkPipelineCache b, uint32_t c, const VkComputePipelineCreateInfo* d,
          const VkAllocationCallbacks* e, VkPipeline* f),
         (a, b, c, d, e, f))
VK_THUNK(DestroyPipeline, void, (VkDevice a, VkPipeline b, const VkAllocationCallbacks* c), (a, b, c))

VK_THUNK(CreateCuModuleNVX, VkResult,
         (VkDevice a, const VkCuModuleCreateInfoNVX* b, const VkAllocationCallbacks* c, VkCuModuleNVX* d), (a, b, c, d))
VK_THUNK(DestroyCuModuleNVX, void, (VkDevice a, VkCuModuleNVX b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(CreateCuFunctionNVX, VkResult,
         (VkDevice a, const VkCuFunctionCreateInfoNVX* b, const VkAllocationCallbacks* c, VkCuFunctionNVX* d),
         (a, b, c, d))
VK_THUNK(DestroyCuFunctionNVX, void, (VkDevice a, VkCuFunctionNVX b, const VkAllocationCallbacks* c), (a, b, c))
VK_THUNK(CmdCuLaunchKernelNVX, void, (VkCommandBuffer a, const VkCuLaunchInfoNVX* b), (a, b))
VK_THUNK(GetImageViewHandleNVX, uint32_t, (VkDevice a, const VkImageViewHandleInfoNVX* b), (a, b))
VK_THUNK(GetImageViewHandle64NVX, uint64_t, (VkDevice a, const VkImageViewHandleInfoNVX* b), (a, b))
VK_THUNK(GetImageViewAddressNVX, VkResult, (VkDevice a, VkImageView b, VkImageViewAddressPropertiesNVX* c), (a, b, c))

VK_THUNK(CmdBindPipeline, void, (VkCommandBuffer a, VkPipelineBindPoint b, VkPipeline c), (a, b, c))
VK_THUNK(CmdClearColorImage, void,
         (VkCommandBuffer a, VkImage b, VkImageLayout c, const VkClearColorValue* d, uint32_t e,
          const VkImageSubresourceRange* f),
         (a, b, c, d, e, f))
VK_THUNK(CmdCopyBuffer, void, (VkCommandBuffer a, VkBuffer b, VkBuffer c, uint32_t d, const VkBufferCopy* e),
         (a, b, c, d, e))
VK_THUNK(CmdCopyImage, void,
         (VkCommandBuffer a, VkImage b, VkImageLayout c, VkImage d, VkImageLayout e, uint32_t f, const VkImageCopy* g),
         (a, b, c, d, e, f, g))
VK_THUNK(CmdDispatch, void, (VkCommandBuffer a, uint32_t b, uint32_t c, uint32_t d), (a, b, c, d))
VK_THUNK(CmdFillBuffer, void, (VkCommandBuffer a, VkBuffer b, VkDeviceSize c, VkDeviceSize d, uint32_t e),
         (a, b, c, d, e))
VK_THUNK(CmdPipelineBarrier, void,
         (VkCommandBuffer a, VkPipelineStageFlags b, VkPipelineStageFlags c, VkDependencyFlags d, uint32_t e,
          const VkMemoryBarrier* f, uint32_t g, const VkBufferMemoryBarrier* h, uint32_t i,
          const VkImageMemoryBarrier* j),
         (a, b, c, d, e, f, g, h, i, j))
VK_THUNK(CmdPushConstants, void,
         (VkCommandBuffer a, VkPipelineLayout b, VkShaderStageFlags c, uint32_t d, uint32_t e, const void* f),
         (a, b, c, d, e, f))
VK_THUNK(CmdPushDescriptorSetKHR, void,
         (VkCommandBuffer a, VkPipelineBindPoint b, VkPipelineLayout c, uint32_t d, uint32_t e,
          const VkWriteDescriptorSet* f),
         (a, b, c, d, e, f))
VK_THUNK(CmdResetQueryPool, void, (VkCommandBuffer a, VkQueryPool b, uint32_t c, uint32_t d), (a, b, c, d))
VK_THUNK(CmdWriteTimestamp, void, (VkCommandBuffer a, VkPipelineStageFlagBits b, VkQueryPool c, uint32_t d),
         (a, b, c, d))
VK_THUNK(CmdBeginDebugUtilsLabelEXT, void, (VkCommandBuffer a, const VkDebugUtilsLabelEXT* b), (a, b))
VK_THUNK(CmdEndDebugUtilsLabelEXT, void, (VkCommandBuffer a), (a))
VK_THUNK(SetDebugUtilsObjectNameEXT, VkResult, (VkDevice a, const VkDebugUtilsObjectNameInfoEXT* b), (a, b))

#undef VK_THUNK

} // namespace

void* NR_MS_ABI shim_nvapi_QueryInterface(uint32_t id) {
    switch (id) {
    case 0x0150e828u: // NvAPI_Initialize
    case 0xd22bdd7eu: // NvAPI_Unload
        return reinterpret_cast<void*>(&shim_nvapi_ok0);
    case 0xad298d3fu: // NvAPI_InitializeEx
        return reinterpret_cast<void*>(&shim_nvapi_ok1);
    case 0xe5ac921fu: // NvAPI_EnumPhysicalGPUs
        return reinterpret_cast<void*>(&shim_nvapi_EnumPhysicalGPUs);
    case 0xadd604d1u: // NvAPI_GetLogicalGPUFromPhysicalGPU
        return reinterpret_cast<void*>(&shim_nvapi_GetLogicalGPUFromPhysicalGPU);
    case 0x842b066eu: // NvAPI_GPU_GetLogicalGpuInfo
        return reinterpret_cast<void*>(&shim_nvapi_GPU_GetLogicalGpuInfo);
    case 0xd8265d24u: // NvAPI_GPU_GetArchInfo
        return reinterpret_cast<void*>(&shim_nvapi_GPU_GetArchInfo);
    case 0x33c7358cu: // Optional NvAPI hook begin (null-checked by nvngx_dlssnr.dll @ 0x18000116f)
    case 0x593e8644u: // Optional NvAPI hook end
        return nullptr;
    default:
        return nullptr;
    }
}

MsVkVoidFn NR_MS_ABI ms_vkGetInstanceProcAddr(VkInstance inst, const char* name) {
    if (!name)
        return nullptr;
    if (std::strcmp(name, "vkGetInstanceProcAddr") == 0)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetInstanceProcAddr);
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetDeviceProcAddr);
    if (std::strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0 && g_vk.EnumerateDeviceExtensionProperties)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkEnumerateDeviceExtensionProperties);
    if (std::strcmp(name, "vkGetPhysicalDeviceProperties") == 0 && g_vk.GetPhysicalDeviceProperties)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetPhysicalDeviceProperties);
    if ((std::strcmp(name, "vkGetPhysicalDeviceProperties2") == 0 ||
         std::strcmp(name, "vkGetPhysicalDeviceProperties2KHR") == 0) &&
        g_vk.GetPhysicalDeviceProperties2)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetPhysicalDeviceProperties2);
    if (std::strcmp(name, "vkGetPhysicalDeviceMemoryProperties") == 0 && g_vk.GetPhysicalDeviceMemoryProperties)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetPhysicalDeviceMemoryProperties);
    if ((std::strcmp(name, "vkGetPhysicalDeviceMemoryProperties2") == 0 ||
         std::strcmp(name, "vkGetPhysicalDeviceMemoryProperties2KHR") == 0) &&
        g_vk.GetPhysicalDeviceMemoryProperties2)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetPhysicalDeviceMemoryProperties2);
    if ((std::strcmp(name, "vkGetPhysicalDeviceImageFormatProperties2") == 0 ||
         std::strcmp(name, "vkGetPhysicalDeviceImageFormatProperties2KHR") == 0) &&
        g_vk.GetPhysicalDeviceImageFormatProperties2)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetPhysicalDeviceImageFormatProperties2);
    if (std::strcmp(name, "vkCmdBeginDebugUtilsLabelEXT") == 0 && g_vk.CmdBeginDebugUtilsLabelEXT)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkCmdBeginDebugUtilsLabelEXT);
    if (std::strcmp(name, "vkCmdEndDebugUtilsLabelEXT") == 0 && g_vk.CmdEndDebugUtilsLabelEXT)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkCmdEndDebugUtilsLabelEXT);
    if (std::strcmp(name, "vkSetDebugUtilsObjectNameEXT") == 0 && g_vk.SetDebugUtilsObjectNameEXT)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkSetDebugUtilsObjectNameEXT);
    // Allow device-level lookup through GIPA too (some NGX paths probe via GIPA first).
    if (g_bridge.device != VK_NULL_HANDLE)
        return ms_vkGetDeviceProcAddr(g_bridge.device, name);
    (void)inst;
    return nullptr;
}

MsVkVoidFn NR_MS_ABI ms_vkGetDeviceProcAddr(VkDevice /*dev*/, const char* name) {
    if (!name)
        return nullptr;
#define MAP_VK(Sym, Field)                                                                                             \
    if (std::strcmp(name, "vk" #Sym) == 0)                                                                             \
        return g_vk.Field ? reinterpret_cast<MsVkVoidFn>(&ms_vk##Field) : nullptr;
    MAP_VK(AllocateMemory, AllocateMemory)
    MAP_VK(FreeMemory, FreeMemory)
    MAP_VK(MapMemory, MapMemory)
    MAP_VK(UnmapMemory, UnmapMemory)
    MAP_VK(CreateBuffer, CreateBuffer)
    MAP_VK(DestroyBuffer, DestroyBuffer)
    MAP_VK(BindBufferMemory, BindBufferMemory)
    MAP_VK(GetBufferMemoryRequirements, GetBufferMemoryRequirements)
    MAP_VK(GetBufferDeviceAddress, GetBufferDeviceAddress)
    MAP_VK(GetBufferDeviceAddressKHR, GetBufferDeviceAddress)
    MAP_VK(GetBufferDeviceAddressEXT, GetBufferDeviceAddress)
    MAP_VK(CreateImage, CreateImage)
    MAP_VK(DestroyImage, DestroyImage)
    MAP_VK(BindImageMemory, BindImageMemory)
    MAP_VK(GetImageMemoryRequirements, GetImageMemoryRequirements)
    MAP_VK(CreateImageView, CreateImageView)
    MAP_VK(DestroyImageView, DestroyImageView)
    MAP_VK(CreateSampler, CreateSampler)
    MAP_VK(DestroySampler, DestroySampler)
    MAP_VK(CreateQueryPool, CreateQueryPool)
    MAP_VK(DestroyQueryPool, DestroyQueryPool)
    MAP_VK(GetQueryPoolResults, GetQueryPoolResults)
    MAP_VK(CreateDescriptorSetLayout, CreateDescriptorSetLayout)
    MAP_VK(DestroyDescriptorSetLayout, DestroyDescriptorSetLayout)
    MAP_VK(CreatePipelineLayout, CreatePipelineLayout)
    MAP_VK(DestroyPipelineLayout, DestroyPipelineLayout)
    MAP_VK(CreateShaderModule, CreateShaderModule)
    MAP_VK(DestroyShaderModule, DestroyShaderModule)
    MAP_VK(CreateComputePipelines, CreateComputePipelines)
    MAP_VK(DestroyPipeline, DestroyPipeline)
    MAP_VK(CreateCuModuleNVX, CreateCuModuleNVX)
    MAP_VK(DestroyCuModuleNVX, DestroyCuModuleNVX)
    MAP_VK(CreateCuFunctionNVX, CreateCuFunctionNVX)
    MAP_VK(DestroyCuFunctionNVX, DestroyCuFunctionNVX)
    MAP_VK(CmdCuLaunchKernelNVX, CmdCuLaunchKernelNVX)
    MAP_VK(GetImageViewHandleNVX, GetImageViewHandleNVX)
    MAP_VK(GetImageViewHandle64NVX, GetImageViewHandle64NVX)
    MAP_VK(GetImageViewAddressNVX, GetImageViewAddressNVX)
    MAP_VK(CmdBindPipeline, CmdBindPipeline)
    MAP_VK(CmdClearColorImage, CmdClearColorImage)
    MAP_VK(CmdCopyBuffer, CmdCopyBuffer)
    MAP_VK(CmdCopyImage, CmdCopyImage)
    MAP_VK(CmdDispatch, CmdDispatch)
    MAP_VK(CmdFillBuffer, CmdFillBuffer)
    MAP_VK(CmdPipelineBarrier, CmdPipelineBarrier)
    MAP_VK(CmdPushConstants, CmdPushConstants)
    MAP_VK(CmdPushDescriptorSetKHR, CmdPushDescriptorSetKHR)
    MAP_VK(CmdResetQueryPool, CmdResetQueryPool)
    MAP_VK(CmdWriteTimestamp, CmdWriteTimestamp)
    MAP_VK(CmdBeginDebugUtilsLabelEXT, CmdBeginDebugUtilsLabelEXT)
    MAP_VK(CmdEndDebugUtilsLabelEXT, CmdEndDebugUtilsLabelEXT)
    MAP_VK(SetDebugUtilsObjectNameEXT, SetDebugUtilsObjectNameEXT)
#undef MAP_VK
    if (std::strcmp(name, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<MsVkVoidFn>(&ms_vkGetDeviceProcAddr);
    return nullptr;
}

void load_real_vk_table(VkInstance inst, VkDevice dev) {
    g_vk = {};
    auto gi = [&](const char* n) { return vkGetInstanceProcAddr(inst, n); };
    auto gd = [&](const char* n) { return vkGetDeviceProcAddr(dev, n); };

    g_vk.EnumerateDeviceExtensionProperties =
        reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(gi("vkEnumerateDeviceExtensionProperties"));
    g_vk.GetPhysicalDeviceProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(gi("vkGetPhysicalDeviceProperties"));
    g_vk.GetPhysicalDeviceProperties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gi("vkGetPhysicalDeviceProperties2"));
    if (!g_vk.GetPhysicalDeviceProperties2) {
        g_vk.GetPhysicalDeviceProperties2 =
            reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(gi("vkGetPhysicalDeviceProperties2KHR"));
    }
    g_vk.GetPhysicalDeviceMemoryProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(gi("vkGetPhysicalDeviceMemoryProperties"));
    g_vk.GetPhysicalDeviceMemoryProperties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties2>(gi("vkGetPhysicalDeviceMemoryProperties2"));
    g_vk.GetPhysicalDeviceImageFormatProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
        gi("vkGetPhysicalDeviceImageFormatProperties2"));

#define LOAD_D(Field) g_vk.Field = reinterpret_cast<PFN_vk##Field>(gd("vk" #Field))
    LOAD_D(AllocateMemory);
    LOAD_D(FreeMemory);
    LOAD_D(MapMemory);
    LOAD_D(UnmapMemory);
    LOAD_D(CreateBuffer);
    LOAD_D(DestroyBuffer);
    LOAD_D(BindBufferMemory);
    LOAD_D(GetBufferMemoryRequirements);
    LOAD_D(GetBufferDeviceAddress);
    if (!g_vk.GetBufferDeviceAddress)
        g_vk.GetBufferDeviceAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(gd("vkGetBufferDeviceAddressKHR"));
    if (!g_vk.GetBufferDeviceAddress)
        g_vk.GetBufferDeviceAddress = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(gd("vkGetBufferDeviceAddressEXT"));
    LOAD_D(CreateImage);
    LOAD_D(DestroyImage);
    LOAD_D(BindImageMemory);
    LOAD_D(GetImageMemoryRequirements);
    LOAD_D(CreateImageView);
    LOAD_D(DestroyImageView);
    LOAD_D(CreateSampler);
    LOAD_D(DestroySampler);
    LOAD_D(CreateQueryPool);
    LOAD_D(DestroyQueryPool);
    LOAD_D(GetQueryPoolResults);
    LOAD_D(CreateDescriptorSetLayout);
    LOAD_D(DestroyDescriptorSetLayout);
    LOAD_D(CreatePipelineLayout);
    LOAD_D(DestroyPipelineLayout);
    LOAD_D(CreateShaderModule);
    LOAD_D(DestroyShaderModule);
    LOAD_D(CreateComputePipelines);
    LOAD_D(DestroyPipeline);
    LOAD_D(CreateCuModuleNVX);
    LOAD_D(DestroyCuModuleNVX);
    LOAD_D(CreateCuFunctionNVX);
    LOAD_D(DestroyCuFunctionNVX);
    LOAD_D(CmdCuLaunchKernelNVX);
    LOAD_D(GetImageViewHandleNVX);
    LOAD_D(GetImageViewHandle64NVX);
    LOAD_D(GetImageViewAddressNVX);
    LOAD_D(CmdBindPipeline);
    LOAD_D(CmdClearColorImage);
    LOAD_D(CmdCopyBuffer);
    LOAD_D(CmdCopyImage);
    LOAD_D(CmdDispatch);
    LOAD_D(CmdFillBuffer);
    LOAD_D(CmdPipelineBarrier);
    LOAD_D(CmdPushConstants);
    LOAD_D(CmdPushDescriptorSetKHR);
    LOAD_D(CmdResetQueryPool);
    LOAD_D(CmdWriteTimestamp);
    LOAD_D(CmdBeginDebugUtilsLabelEXT);
    LOAD_D(CmdEndDebugUtilsLabelEXT);
    LOAD_D(SetDebugUtilsObjectNameEXT);
#undef LOAD_D
}

bool has_required_nr_vk_procs() noexcept {
    return g_vk.CreateCuModuleNVX && g_vk.CreateCuFunctionNVX && g_vk.CmdCuLaunchKernelNVX &&
           g_vk.GetImageViewHandle64NVX && g_vk.GetBufferDeviceAddress && g_vk.CmdPushDescriptorSetKHR;
}

uint64_t query_device_luid(VkPhysicalDevice physical_device) noexcept {
    VkPhysicalDeviceIDProperties idp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp};
    if (g_vk.GetPhysicalDeviceProperties2)
        g_vk.GetPhysicalDeviceProperties2(physical_device, &p2);
    uint64_t luid = 0;
    if (idp.deviceLUIDValid == VK_TRUE) {
        std::memcpy(&luid, idp.deviceLUID, sizeof(luid));
    } else {
        std::memcpy(&luid, idp.deviceUUID, sizeof(luid));
        if (luid == 0)
            luid = 0x50804E5647583530ull;
    }
    return luid;
}

void emit_nr_barriers_pre(VkCommandBuffer cmd, const DlssNrEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(5);
    const bool in_place = (params.color.image != VK_NULL_HANDLE && params.color.image == params.output.image);

    auto has_image = [&](VkImage img) {
        for (const auto& b : barriers) {
            if (b.image == img)
                return true;
        }
        return false;
    };

    auto add_input = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image))
            return;
        if (in_place && res.image == params.output.image)
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        b.oldLayout = res.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    add_input(params.color);
    add_input(params.depth);
    add_input(params.motion_vectors);
    add_input(params.control_mask);

    if (params.output.valid() && !has_image(params.output.image)) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = params.output.current_layout;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = params.output.image;
        b.subresourceRange = params.output.subresource_range;
        if (params.output.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = params.output.barrier_aspect_mask;
        barriers.push_back(b);
    }

    VkMemoryBarrier mem{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mem.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mem.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mem, 0,
                         nullptr, static_cast<uint32_t>(barriers.size()), barriers.empty() ? nullptr : barriers.data());
}

void emit_nr_barriers_post(VkCommandBuffer cmd, const DlssNrEvalParams& params) {
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(5);
    const bool in_place = (params.color.image != VK_NULL_HANDLE && params.color.image == params.output.image);

    auto has_image = [&](VkImage img) {
        for (const auto& b : barriers) {
            if (b.image == img)
                return true;
        }
        return false;
    };

    auto restore_input = [&](const DlssImageResource& res) {
        if (!res.valid() || has_image(res.image))
            return;
        if (in_place && res.image == params.output.image)
            return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = res.restore_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = res.image;
        b.subresourceRange = res.subresource_range;
        if (res.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = res.barrier_aspect_mask;
        barriers.push_back(b);
    };

    restore_input(params.color);
    restore_input(params.depth);
    restore_input(params.motion_vectors);
    restore_input(params.control_mask);

    if (params.output.valid() && !has_image(params.output.image)) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = params.output.restore_layout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = params.output.image;
        b.subresourceRange = params.output.subresource_range;
        if (params.output.barrier_aspect_mask != 0)
            b.subresourceRange.aspectMask = params.output.barrier_aspect_mask;
        barriers.push_back(b);
    }

    VkMemoryBarrier mem{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mem.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mem.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mem, 0,
                         nullptr, static_cast<uint32_t>(barriers.size()), barriers.empty() ? nullptr : barriers.data());
}

} // namespace host::gfx::nr_detail

#endif
