// Software Vulkan only. Inspect prepared commands as data, never submit the test work counts.
#include "gfx/descriptor_guard.h"
#include "gfx/native_binding_abi.h"
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace host::gfx;
void check(bool pass, const char *message) {
    if (!pass) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}
#define VK(call) check((call) == VK_SUCCESS, #call)

const std::vector<uint32_t> prep = {
#include "indirect_args_prep_comp.inc"
};
const std::vector<uint32_t> fixture = {
#include "descriptor_guard_test.inc"
};
} // namespace

int main() {
    // Low device addresses and uncommon typed buffer formats used to be
    // reported as freed images. An actual image tag always takes precedence.
    constexpr uint32_t low[8]{0x1200, 4u << 16, 8, 0x1101b22c};
    constexpr uint32_t typed[8]{0x1400, 8u << 16, 4, 0x11047fac, 7, 0, 32, 0x83000008};
    constexpr uint32_t image[8]{3, 0, 4, 0x1101b22c, 1};
    constexpr uint32_t null_slot[8]{};
    static_assert(native_abi::diagnostic_buffer_slot(low) && native_abi::diagnostic_buffer_slot(typed));
    static_assert(!native_abi::diagnostic_buffer_slot(image) && !native_abi::diagnostic_buffer_slot(null_slot));

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkInstance instance;
    VK(vkCreateInstance(&ci, nullptr, &instance));
    VkPhysicalDevice gpu;
    uint32_t n = 1;
    VK(vkEnumeratePhysicalDevices(instance, &n, &gpu));
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    check(props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && props.limits.maxPushConstantsSize >= 184,
          "select only llvmpipe with VK_DRIVER_FILES");
    float priority = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dc.queueCreateInfoCount = 1;
    dc.pQueueCreateInfos = &qi;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.maintenance4 = true;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.bufferDeviceAddress = f12.scalarBlockLayout = true;
    dc.pNext = &f12;
    VkPhysicalDeviceFeatures feat{};
    feat.shaderInt64 = feat.shaderStorageBufferArrayDynamicIndexing = feat.robustBufferAccess = true;
    dc.pEnabledFeatures = &feat;
    VkDevice dev;
    VK(vkCreateDevice(gpu, &dc, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 8192;
    bi.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buf;
    VK(vkCreateBuffer(dev, &bi, nullptr, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ma.allocationSize = req.size;
    constexpr auto target = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (; ma.memoryTypeIndex < mem.memoryTypeCount; ++ma.memoryTypeIndex)
        if ((req.memoryTypeBits & (1u << ma.memoryTypeIndex)) &&
            (mem.memoryTypes[ma.memoryTypeIndex].propertyFlags & target) == target)
            break;
    check(ma.memoryTypeIndex < mem.memoryTypeCount, "coherent memory");
    VkDeviceMemory heap;
    VK(vkAllocateMemory(dev, &ma, nullptr, &heap));
    VK(vkBindBufferMemory(dev, buf, heap, 0));
    void *map;
    VK(vkMapMemory(dev, heap, 0, VK_WHOLE_SIZE, 0, &map));
    std::memset(map, 0, bi.size);
    auto *words = static_cast<uint32_t *>(map);
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address.buffer = buf;
    const auto base = vkGetBufferDeviceAddress(dev, &address);
    check(base != 0, "buffer address");

    VkDescriptorSetLayout layouts[5]{};
    VkDescriptorSet sets[5]{};
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = 5;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &ps;
    VkDescriptorPool pool;
    VK(vkCreateDescriptorPool(dev, &pool_info, nullptr, &pool));
    for (unsigned i = 0; i < 5; ++i) {
        VkDescriptorSetLayoutBinding bindings[] = {
            {i == 2   ? 6u
             : i == 3 ? 4u
                      : 0u,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
            {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT}};
        VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dl.bindingCount = i == 2 ? 2 : i >= 3 ? 1 : 0;
        dl.pBindings = bindings;
        VK(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &layouts[i]));
    }
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = pool;
    alloc.descriptorSetCount = 5;
    alloc.pSetLayouts = layouts;
    VK(vkAllocateDescriptorSets(dev, &alloc, sets));
    auto bind = [&](uint32_t set, uint32_t binding, uint32_t elem, size_t offset, size_t size) {
        VkDescriptorBufferInfo db{buf, offset, size};
        VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wr.dstSet = sets[set];
        wr.dstBinding = binding;
        wr.dstArrayElement = elem;
        wr.descriptorCount = 1;
        wr.descriptorType = ps.type;
        wr.pBufferInfo = &db;
        vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
    };
    bind(2, 6, 0, 0, 8);
    bind(2, 7, 0, 256, 4);
    bind(2, 7, 1, 512, 4);
    bind(3, 4, 0, 768, 16);
    bind(4, 0, 0, 1024, 256);
    words[64] = 77;
    words[128] = 88;
    words[192] = 99;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 184};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &range;
    pl.setLayoutCount = 5;
    pl.pSetLayouts = layouts;
    VkPipelineLayout layout;
    VK(vkCreatePipelineLayout(dev, &pl, nullptr, &layout));
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmd_pool;
    VK(vkCreateCommandPool(dev, &cp, nullptr, &cmd_pool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandBufferCount = 1;
    ca.commandPool = cmd_pool;
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(dev, &ca, &cmd));
    auto run = [&](const std::vector<uint32_t> &code, const void *push, uint32_t bytes) {
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize = code.size() * 4;
        sm.pCode = code.data();
        VkShaderModule mod;
        VK(vkCreateShaderModule(dev, &sm, nullptr, &mod));
        VkComputePipelineCreateInfo p{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        p.layout = layout;
        p.stage = {
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main"};
        VkPipeline pipe;
        VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p, nullptr, &pipe));
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &begin));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 5, sets, 0, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, bytes, push);
        vkCmdDispatch(cmd, 1, 1, 1);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(queue));
        vkDestroyPipeline(dev, pipe, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
    };

    DescriptorGuard opt{{2, 2, 2, 2, 2, 2}, true, true};
    std::vector<uint32_t> patched;
    std::string why;
    if (!instrument_descriptors(fixture, opt, patched, why))
        check(false, why.c_str());
    check(!patched.empty(), "expected instrumentation");
    uint32_t push[46] = {1, 0};
    push[45] = 4;
    run(patched, push, sizeof push);
    check(words[0] == 88 && words[1] == 99, "valid descriptor accesses");
    for (int i = 256; i < 320; ++i)
        check(!words[i], "false positive");
    push[0] = ~0u;
    push[45] = 8;
    run(patched, push, sizeof push);
    check(words[0] == 77 && words[1] == 99, "redirect only the descriptor array index");
    check(words[272] == 1 && words[273] == ~0u && words[274] == 2 && words[275] && (words[276] || words[277]),
          "invalid index report");
    check(words[312] == 1 && words[313] == 4 && words[314] == 8 && words[315], "heap length mismatch");
    push[0] = 2;
    push[1] = 4;
    push[45] = 4;
    run(patched, push, sizeof push);
    check(words[272] == 2 && words[273] == ~0u && words[304] == 1 && words[305] == 4 && words[306] == 4,
          "exclusive limit, first sample and heap range");

    struct Push {
        uint64_t src, dst, count_va, ring;
        uint32_t stride, count, scale, width, caps[3], work_words;
        uint64_t work_cap;
        uint32_t op, mask;
    } pc{base + 2048, base + 3072, 0, 0, 12, 6, 1, 3, {65535, 65535, 65535}, 3, ~0ull, 0, 15};
    static_assert(sizeof(Push) == 80);
    const uint32_t input[][3] = {{3, 2, 1}, {~0u, 1, 1}, {1, 65536, 1}, {1, 1, ~0u}, {65535, 1, 1}, {4096, 4096, 1}};
    std::memcpy(words + 512, input, sizeof input);
    run(prep, &pc, sizeof pc);
    const uint32_t expected[][3] = {{3, 2, 1}, {}, {}, {}, {65535, 1, 1}, {4096, 4096, 1}};
    check(!std::memcmp(words + 768, expected, sizeof expected), "plain axis guard must not impose a product limit");
    pc.ring = base + 4096;
    pc.work_cap = 1ull << 22;
    run(prep, &pc, sizeof pc);
    check(words[1024] == 4 && words[768 + 15] == 0, "full sentinel still reports and caps work");
    pc.ring = 0;
    pc.stride = 0;
    pc.src = base + 1536;
    pc.count = 3;
    const uint64_t held[][2] = {{base + 2048 + 48, 2}, {base + 2048, 4}, {base + 2048 + 12, 1}};
    std::memcpy(words + 384, held, sizeof held);
    run(prep, &pc, sizeof pc);
    const uint32_t replay[][3] = {{}, {12, 2, 1}, {}};
    check(!std::memcmp(words + 768, replay, sizeof replay) && !std::memcmp(words + 512, input, sizeof input),
          "held commands use independent wave scales and never change guest arguments");
    vkDestroyCommandPool(dev, cmd_pool, nullptr);
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorPool(dev, pool, nullptr);
    for (auto dl : layouts)
        vkDestroyDescriptorSetLayout(dev, dl, nullptr);
    vkUnmapMemory(dev, heap);
    vkDestroyBuffer(dev, buf, nullptr);
    vkFreeMemory(dev, heap, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    std::puts("PASS: descriptor bounds, heap length and range, plain/held indirect and sentinel");
}
