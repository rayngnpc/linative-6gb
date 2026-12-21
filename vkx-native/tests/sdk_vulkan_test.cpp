// Exercise a Win64 caller, including a stack argument, on a CPU Vulkan device.
#include "gfx/sdk_vulkan.h"
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)
#define OK(x) CHECK((x) == VK_SUCCESS)
#define WIN __attribute__((ms_abi))
int main() {
    using Gipa = void* (WIN *)(VkInstance, const char*);
    using Gdpa = void* (WIN *)(VkDevice, const char*);
    using Create = VkResult (WIN *)(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*);
    using Fill = void (WIN *)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
    using Map = VkResult (WIN *)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags, void**);
    auto gipa = reinterpret_cast<Gipa>(vkx_sdk_vulkan_import("vkGetInstanceProcAddr"));
    CHECK(gipa && !vkx_sdk_vulkan_import(nullptr) && !vkx_sdk_vulkan_import("vkUnknown"));
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkInstance instance;
    OK(vkCreateInstance(&ci, nullptr, &instance));
    auto gdpa = reinterpret_cast<Gdpa>(gipa(instance, "vkGetDeviceProcAddr"));
    CHECK(gdpa && !gdpa(nullptr, "vkCreateBuffer"));
    uint32_t count = 0;
    OK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> devices(count);
    OK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
    VkPhysicalDevice gpu = nullptr;
    for (auto candidate : devices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU)
            gpu = candidate;
    }
    CHECK(gpu);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families.data());
    uint32_t family = 0;
    while (family < count && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
        ++family;
    CHECK(family < count);
    float priority = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice device;
    OK(vkCreateDevice(gpu, &dci, nullptr, &device));
    for (auto name : {"vkQueueSubmit", "vkQueueWaitIdle", "vkQueuePresentKHR", "vkDeviceWaitIdle",
                      "vkDestroyDevice", "vkCreateSwapchainKHR", "vkWaitSemaphores"}) {
        CHECK(!vkx_sdk_vulkan_import(name) && !gipa(instance, name) && !gdpa(device, name));
    }
    // A provider wrapping an existing device can resolve these slots but
    // cannot submit, wait for the renderer or destroy its device.
    auto anr = reinterpret_cast<Gipa>(host::gfx::anr_proc("vkGetInstanceProcAddr"));
    CHECK(anr && anr != gipa && !host::gfx::anr_proc(nullptr));
    auto lookup = reinterpret_cast<Gdpa>(anr(instance, "vkGetDeviceProcAddr"));
    CHECK(lookup && lookup != gdpa && !lookup(device, "vkQueuePresentKHR"));
    using Destroy = void (WIN *)(VkDevice, const VkAllocationCallbacks*);
    using Wait = VkResult (WIN *)(VkDevice);
    reinterpret_cast<Destroy>(lookup(device, "vkDestroyDevice"))(device, nullptr);
    CHECK(reinterpret_cast<Wait>(lookup(device, "vkDeviceWaitIdle"))(device) == VK_ERROR_FEATURE_NOT_PRESENT);
    auto create = reinterpret_cast<Create>(gdpa(device, "vkCreateBuffer"));
    auto fill = reinterpret_cast<Fill>(gdpa(device, "vkCmdFillBuffer"));
    auto map = reinterpret_cast<Map>(vkx_sdk_vulkan_import("vkMapMemory"));
    CHECK(create && fill && map && gdpa(device, "vkCmdDispatch"));
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = 64;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer;
    VkAllocationCallbacks foreign{}; // Invalid for native Vulkan. The bridge must discard it.
    OK(create(device, &bci, &foreign, &buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device, buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    constexpr auto flags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    uint32_t i = 0;
    for (; i < mem.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (mem.memoryTypes[i].propertyFlags & flags) == flags)
            break;
    CHECK(i < mem.memoryTypeCount);
    ai.memoryTypeIndex = i;
    VkDeviceMemory memory;
    OK(vkAllocateMemory(device, &ai, nullptr, &memory));
    OK(vkBindBufferMemory(device, buffer, memory, 0));
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = family;
    VkCommandPool pool;
    OK(vkCreateCommandPool(device, &pci, nullptr, &pool));
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = pool;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cmd;
    OK(vkAllocateCommandBuffers(device, &alloc, &cmd));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    OK(vkBeginCommandBuffer(cmd, &begin));
    fill(cmd, buffer, 0, 64, 0xd15ca11u);
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier,
                         0, nullptr, 0, nullptr);
    OK(vkEndCommandBuffer(cmd));
    VkQueue queue;
    vkGetDeviceQueue(device, family, 0, &queue);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    OK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
    OK(vkQueueWaitIdle(queue));
    void* data = nullptr;
    OK(map(device, memory, 0, 64, 0, &data));
    for (i = 0; i < 16; ++i)
        CHECK(static_cast<uint32_t*>(data)[i] == 0xd15ca11u);
    vkUnmapMemory(device, memory);
    vkDestroyCommandPool(device, pool, nullptr);
    VkBuffer cached{};
    OK(reinterpret_cast<Create>(lookup(device, "vkCreateBuffer"))(device, &bci, &foreign, &cached));
    host::gfx::clear_anr_objects(device); // only cached, not the SDK's buffer
    vkDestroyBuffer(device, buffer, nullptr);
    vkFreeMemory(device, memory, nullptr);
    vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::puts("PASS: Win64 Vulkan lookups, allocator isolation and 16-word readback");
}
