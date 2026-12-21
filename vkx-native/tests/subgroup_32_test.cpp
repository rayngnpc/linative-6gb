// Which stages ask for 32-lane subgroups (gfx/subgroup_32.h), that the fact is part of the translation cache key, and,
// on the cards present, what each one gets: RADV asks for 32 in compute and pixel stages, NVIDIA in none.
// No window and no title: a Vulkan instance only, skipped when there is none.
#include "gfx/subgroup_32.h"
#include "gfx/translation_provider.h"

#include <cstdio>
#include <vector>

using namespace host::gfx;

static int failures = 0;
static void expect(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++failures;
}

int main() {
    constexpr VkShaderStageFlags kRadvGfx10 = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                                              VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
    constexpr uint8_t kAll = kSubgroup32Compute | kSubgroup32Pixel | kSubgroup32Mesh;
    expect(subgroup_32_stages(64, 32, 64, kRadvGfx10) == kAll, "RADV GFX10+ (default 64, 32..64): compute, pixel, mesh");
    expect(subgroup_32_stages(64, 32, 64, VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT) ==
               (kSubgroup32Compute | kSubgroup32Pixel),
           "no mesh bit: compute and pixel only");
    expect(subgroup_32_stages(64, 64, 64, 0) == 0, "RADV GFX9 (64 only): none");
    expect(subgroup_32_stages(32, 32, 32, kRadvGfx10 | VK_SHADER_STAGE_ALL_GRAPHICS) == 0, "NVIDIA (32): none");
    expect(subgroup_32_stages(32, 8, 32, VK_SHADER_STAGE_COMPUTE_BIT) == 0, "a default of 32 asks for nothing");
    expect(subgroup_32_stages(64, 64, 128, kRadvGfx10) == 0, "32 below the range: none");
    expect(subgroup_32_stages(128, 8, 16, kRadvGfx10) == 0, "32 above the range: none");
    expect(subgroup_32_stages(64, 32, 64, VK_SHADER_STAGE_VERTEX_BIT) == 0, "a vertex bit is not one of ours");

    expect(subgroup_32_for(0, kSubgroup32Pixel, kAll) == 32, "a pixel translation without a size asks for 32");
    expect(subgroup_32_for(0, kSubgroup32Compute, kSubgroup32Pixel) == 0, "a stage whose bit is clear keeps 0");
    expect(subgroup_32_for(0, 0, kAll) == 0, "vertex/geometry (no bit) keep the driver's size");
    expect(subgroup_32_for(64, kSubgroup32Compute, kAll) == 64, "a translation's own size wins (convergent wave64)");
    expect(subgroup_32_for(32, kSubgroup32Mesh, 0) == 32, "a translation's own size stands on NVIDIA too");

    // ProvideCacheKey (app/translation_internal.h) holds TranslationFacts whole and compares with ==.
    TranslationFacts a, b;
    b.device_subgroup_32_stages = kAll;
    expect(!(a == b), "translations made for another subgroup fact are another cache key");
    b.device_subgroup_32_stages = 0;
    expect(a == b, "and the same fact the same key");

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        std::printf("note no Vulkan instance: device rows skipped\n");
        return failures ? 1 : 0;
    }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(inst, &n, devs.data());
    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceVulkan13Properties p13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
        VkPhysicalDeviceVulkan12Properties p12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES, &p13};
        VkPhysicalDeviceVulkan11Properties p11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &p12};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &p11};
        vkGetPhysicalDeviceProperties2(pd, &p2);
        if (p2.properties.apiVersion < VK_API_VERSION_1_3)
            continue;
        const uint8_t m = subgroup_32_stages(p11.subgroupSize, p13.minSubgroupSize, p13.maxSubgroupSize,
                                             p13.requiredSubgroupSizeStages);
        std::printf("note %s (%04x:%04x, %s): default %u, %u..%u, stages 0x%x -> asks 32 in 0x%x\n",
                    p2.properties.deviceName, p2.properties.vendorID, p2.properties.deviceID, p12.driverName,
                    p11.subgroupSize, p13.minSubgroupSize, p13.maxSubgroupSize, p13.requiredSubgroupSizeStages, m);
        if (p12.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY)
            expect(m == 0, "NVIDIA: no stage asks for a size (behaviour unchanged)");
        else if (p12.driverID == VK_DRIVER_ID_MESA_RADV && p13.minSubgroupSize <= 32)
            expect((m & (kSubgroup32Compute | kSubgroup32Pixel)) == (kSubgroup32Compute | kSubgroup32Pixel),
                   "RADV GFX10+: compute and pixel stages ask for 32");
    }
    vkDestroyInstance(inst, nullptr);
    return failures ? 1 : 0;
}
