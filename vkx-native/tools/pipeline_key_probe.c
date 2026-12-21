/* vkx_pipeline_key_probe: for each discrete GPU with VK_KHR_pipeline_binary, a device with only that extension, then
 * vkGetPipelineKeyKHR(device, NULL, &key) (the global key) through call_checked, which reports the callee-saved
 * registers the call changed. Also how many bytes of the key struct the driver wrote. No vkx code. Uses the GPU.
 * NVIDIA 620.85.02 (RTX 5090) changes the low half of rbx; RADV (Mesa 26.3.2) does not. Exit 1 when a driver
 * changes a callee-saved register. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vulkan/vulkan.h>

extern uint64_t call_checked(void* fn, VkDevice dev, const void* info, void* key);
extern uint64_t rbx_after;

int main(void) {
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "vkx_pipeline_key_probe", 1, 0, 0,
                             VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app};
    VkInstance inst;
    if (vkCreateInstance(&ici, 0, &inst) != VK_SUCCESS)
        return 2;
    uint32_t n = 8;
    VkPhysicalDevice pds[8];
    vkEnumeratePhysicalDevices(inst, &n, pds);
    int broken = 0;
    for (uint32_t d = 0; d < n; ++d) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pds[d], &p);
        if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            continue;
        VkPhysicalDevicePipelineBinaryFeaturesKHR pbf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &pbf};
        vkGetPhysicalDeviceFeatures2(pds[d], &f2);
        if (!pbf.pipelineBinaries) {
            printf("%s: no pipelineBinaries\n", p.deviceName);
            continue;
        }
        float prio = 1;
        VkDeviceQueueCreateInfo q = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &prio};
        const char* ext[] = {VK_KHR_PIPELINE_BINARY_EXTENSION_NAME};
        VkPhysicalDevicePipelineBinaryFeaturesKHR on = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR, 0,
                                                        VK_TRUE};
        VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &on, 0, 1, &q, 0, 0, 1, ext};
        VkDevice dev;
        if (vkCreateDevice(pds[d], &dci, 0, &dev) != VK_SUCCESS) {
            printf("%s: no device\n", p.deviceName);
            continue;
        }
        PFN_vkGetPipelineKeyKHR fn = (PFN_vkGetPipelineKeyKHR)vkGetDeviceProcAddr(dev, "vkGetPipelineKeyKHR");
        unsigned char buf[256];
        memset(buf, 0xAA, sizeof buf);
        VkPipelineBinaryKeyKHR* key = (VkPipelineBinaryKeyKHR*)buf;
        key->sType = VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR;
        key->pNext = NULL;
        const uint64_t changed = call_checked((void*)fn, dev, NULL, key);
        int last = -1;
        for (int i = 0; i < (int)sizeof buf; ++i)
            if (buf[i] != 0xAA)
                last = i;
        /* NVIDIA packs 10.8.8.6 bits; Mesa uses Vulkan's version packing. */
        const uint32_t v = p.driverVersion;
        const int nv = p.vendorID == 0x10de;
        printf("%s (driver %u.%u.%u): keySize %u, %d of %zu key bytes written; callee-saved changed: %#llx%s",
               p.deviceName, nv ? v >> 22 : VK_API_VERSION_MAJOR(v), nv ? (v >> 14) & 0xff : VK_API_VERSION_MINOR(v),
               nv ? (v >> 6) & 0xff : VK_API_VERSION_PATCH(v), key->keySize, last + 1, sizeof(VkPipelineBinaryKeyKHR),
               (unsigned long long)changed, changed ? "" : "\n");
        if (changed) {
            printf(" (rbx 0x1111111111111111 came back %#llx)\n", (unsigned long long)rbx_after);
            broken = 1;
        }
        vkDestroyDevice(dev, 0);
    }
    vkDestroyInstance(inst, 0);
    return broken;
}
