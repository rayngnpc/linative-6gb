// FSR 3.1 upscaling is linked into libvkx.a (sdk/sr/build.py) and creates a context on a real Vulkan device.
// 1.7.1 regression: with larp gone the entry points were weak and null, and every run with FSR 3.1, FSR 4 or XeSS
// failed to start its device. The link check runs everywhere; the context is created on a GPU (lavapipe cannot build
// the upscaler's pipelines: FFX_ERROR_BACKEND_API_ERROR), and a CPU-only device skips that part.
#include "app/hooks/dlss_seam.h"
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" uint32_t larp_fsr_create(VkPhysicalDevice, VkDevice, PFN_vkGetDeviceProcAddr,
                                    const host::app::FfxCreateContextDescUpscale&, void**);
extern "C" void larp_fsr_release(void*);

int main() {
    if (!larp_fsr_create || !larp_fsr_release) {
        std::puts("FAIL: FSR 3.1 entry points not linked");
        return 1;
    }
    VkApplicationInfo info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    info.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &info;
    VkInstance instance{};
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        std::puts("SKIP: no Vulkan instance");
        return 0;
    }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    if (!n) {
        std::puts("SKIP: no Vulkan device");
        vkDestroyInstance(instance, nullptr);
        return 0;
    }
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance, &n, devices.data());
    VkPhysicalDevice physical = devices[0];
    VkPhysicalDeviceProperties props{};
    for (auto candidate : devices) {
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
            physical = candidate;
            break;
        }
    }
    vkGetPhysicalDeviceProperties(physical, &props);
    if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        std::printf("PASS: FSR 3.1 linked; context creation skipped on the CPU device %s\n", props.deviceName);
        vkDestroyInstance(instance, nullptr);
        return 0;
    }
    // Every feature the driver offers, as the game's device enables what the upscaler needs.
    // The game's device, which vk_fsr.cpp hands to the upscaler, enables these two when the driver has them.
    uint32_t en = 0;
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &en, nullptr);
    std::vector<VkExtensionProperties> available(en);
    vkEnumerateDeviceExtensionProperties(physical, nullptr, &en, available.data());
    auto has = [&](const char* name) {
        for (auto& e : available)
            if (!std::strcmp(e.extensionName, name))
                return true;
        return false;
    };
    std::vector<const char*> extensions;
    VkPhysicalDeviceDescriptorBufferFeaturesEXT db{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR deriv{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
    void* chain = nullptr;
    if (has(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
        db.pNext = chain;
        chain = &db;
    }
    if (has(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) {
        extensions.push_back(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
        deriv.pNext = chain;
        chain = &deriv;
    }
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, chain};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
    vkGetPhysicalDeviceFeatures2(physical, &features);
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> families(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(physical, &qn, families.data());
    uint32_t family = 0;
    while (family < qn && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
        ++family;
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(extensions.size());
    dci.ppEnabledExtensionNames = extensions.data();
    VkDevice device{};
    if (vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) {
        std::puts("FAIL: vkCreateDevice");
        return 1;
    }
    host::app::FfxCreateContextDescUpscale desc{};
    desc.header.type = host::app::kFfxDescTypeUpscaleCreate;
    desc.flags = 1u << 6; // dynamic resolution, as vk_fsr.cpp asks
    desc.max_render_width = 1280;
    desc.max_render_height = 720;
    desc.max_upscale_width = 1920;
    desc.max_upscale_height = 1080;
    void* context = nullptr;
    const uint32_t rc = larp_fsr_create(physical, device, vkGetDeviceProcAddr, desc, &context);
    larp_fsr_release(context);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    if (rc != 0) {
        std::printf("FAIL: larp_fsr_create on %s returned %u\n", props.deviceName, rc);
        return 1;
    }
    std::printf("PASS: FSR 3.1 context created and released on %s (%zu extensions)\n", props.deviceName, extensions.size());
    return 0;
}
