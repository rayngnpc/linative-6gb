// The start-up probe (gfx/denormal_probe.comp, the SPIR-V the renderer embeds) on every Vulkan device present, its
// words filled and read as gfx/denormal_probe.cpp does (gfx/denormal_probe_words.h). Prints the device facts the
// translator is told (denormal flush, PackHalf2x16 rounding, the scalar shift-add carry). The probe then runs again
// through the translator's carry guard (spv_carry_guard.h), which must rewrite its four carry compares, its uaddCarry
// and its 64-bit add, leave every other word as it was, and get every carry right.
// Fails when PackHalf2x16 rounds neither to nearest nor toward zero (a dispatch that writes nothing does neither), or
// when a guarded carry is wrong. An unguarded wrong carry is the driver fault the guard is for: printed only.
// 2026-12-18: the RTX 5090 (620.85.02) and llvmpipe pack to nearest and get every carry right; the RX 9070 XT (RADV,
// Mesa 26.3.2) packs toward zero and every unguarded carry reads 1 (shift_add_carry_wrong=0xaaa), every guarded one 0.
// All three flush.
// With VK_DRIVER_FILES naming llvmpipe this runs on the CPU alone. RADV_DEBUG=shaders shows the probe's NIR and ACO.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "gfx/denormal_probe_words.h"
#include "spv_carry_guard.h"

namespace pw = host::gfx::probe_words;

namespace {
const std::vector<uint32_t> spirv = {
#include "denormal_probe_comp.inc"
};

void check(bool pass, const char* what) {
    if (!pass) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(1);
    }
}
#define VK(call) check((call) == VK_SUCCESS, #call)

// The probe's words after one dispatch of `code` on this device.
std::vector<uint32_t> run(VkPhysicalDevice gpu, const std::vector<uint32_t>& code) {
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &nq, qf.data());
    uint32_t family = 0;
    while (family < nq && !(qf[family].queueFlags & VK_QUEUE_COMPUTE_BIT))
        ++family;
    check(family < nq, "compute queue");
    float priority = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;
    // The features the renderer's device has that the probe needs: buffer addresses and 64-bit integers.
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.bufferDeviceAddress = VK_TRUE;
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
    f2.features.shaderInt64 = VK_TRUE;
    VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f2};
    dc.queueCreateInfoCount = 1;
    dc.pQueueCreateInfos = &qi;
    VkDevice dev;
    VK(vkCreateDevice(gpu, &dc, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = sizeof(uint32_t) * pw::kCount;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buf;
    VK(vkCreateBuffer(dev, &bi, nullptr, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
    VkMemoryAllocateFlagsInfo fl{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    fl.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fl};
    ma.allocationSize = req.size;
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (; ma.memoryTypeIndex < mem.memoryTypeCount; ++ma.memoryTypeIndex)
        if ((req.memoryTypeBits & (1u << ma.memoryTypeIndex)) &&
            (mem.memoryTypes[ma.memoryTypeIndex].propertyFlags & host) == host)
            break;
    check(ma.memoryTypeIndex < mem.memoryTypeCount, "host-coherent memory");
    VkDeviceMemory memory;
    VK(vkAllocateMemory(dev, &ma, nullptr, &memory));
    VK(vkBindBufferMemory(dev, buf, memory, 0));
    void* map;
    VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &map));
    uint32_t words[pw::kCount];
    pw::fill(words);
    std::memcpy(map, words, sizeof words);

    // The renderer's program layout pushes to every stage; the probe reads the first 16 bytes.
    VkPushConstantRange push_range{VK_SHADER_STAGE_ALL, 0, sizeof(pw::Push)};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &push_range;
    VkPipelineLayout pipeline_layout;
    VK(vkCreatePipelineLayout(dev, &pl, nullptr, &pipeline_layout));
    VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    sm.codeSize = code.size() * 4;
    sm.pCode = code.data();
    VkShaderModule module;
    VK(vkCreateShaderModule(dev, &sm, nullptr, &module));
    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = module;
    cp.stage.pName = "main";
    cp.layout = pipeline_layout;
    VkPipeline pipeline;
    VK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipeline));

    VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpi.queueFamilyIndex = family;
    VkCommandPool cmd_pool;
    VK(vkCreateCommandPool(dev, &cpi, nullptr, &cmd_pool));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = cmd_pool;
    ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ca.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(dev, &ca, &cmd));
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK(vkBeginCommandBuffer(cmd, &begin));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    VkBufferDeviceAddressInfo bai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bai.buffer = buf;
    const pw::Push push{vkGetBufferDeviceAddress(dev, &bai), pw::kShiftAddA, pw::kShiftAddB};
    vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof push, &push);
    vkCmdDispatch(cmd, 1, 1, 1);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr,
                         0, nullptr);
    VK(vkEndCommandBuffer(cmd));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
    VK(vkQueueWaitIdle(queue));
    std::vector<uint32_t> got(static_cast<const uint32_t*>(map), static_cast<const uint32_t*>(map) + pw::kCount);

    vkDestroyCommandPool(dev, cmd_pool, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyShaderModule(dev, module, nullptr);
    vkDestroyPipelineLayout(dev, pipeline_layout, nullptr);
    vkUnmapMemory(dev, memory);
    vkFreeMemory(dev, memory, nullptr);
    vkDestroyBuffer(dev, buf, nullptr);
    vkDestroyDevice(dev, nullptr);
    return got;
}
} // namespace

int main() {
    check(pw::shift_add_expected(52) == 0 && pw::shift_add_expected(53) == 0 && pw::shift_add_expected(46) ==
          0xe0000000u, "reference: the shift-add words");
    std::vector<uint32_t> guarded = spirv;
    xlat::ir::CarryGuardCounts n;
    xlat::ir::guard_shift_add_carry(guarded, &n);
    std::printf("carry guard over the probe: %u compares, %u uaddCarry, %u 64-bit adds rewritten; %zu -> %zu words\n",
                n.compares, n.add_carries, n.adds64, spirv.size(), guarded.size());
    check(n.compares == 4 && n.add_carries == 1 && n.adds64 == 1, "the guard finds every shift-add of the probe");
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    VkInstance instance;
    VK(vkCreateInstance(&ci, nullptr, &instance));
    uint32_t count = 0;
    VK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> gpus(count);
    VK(vkEnumeratePhysicalDevices(instance, &count, gpus.data()));
    check(count > 0, "a Vulkan device");
    int failed = 0;
    for (VkPhysicalDevice gpu : gpus) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(gpu, &props);
        if (props.apiVersion < VK_API_VERSION_1_2) {
            std::printf("%-40s skipped: Vulkan 1.2 needed\n", props.deviceName);
            continue;
        }
        const std::vector<uint32_t> w = run(gpu, spirv);
        const std::vector<uint32_t> gw = run(gpu, guarded);
        const bool flush = (w[8] & 0x7fffffffu) == 0 && (w[9] & 0x7fffffffu) == 0 && (w[10] & 0x7fffffffu) == 0;
        const pw::PackHalf pack = pw::pack_half_rounding(w[pw::kPackHalfOut]);
        const uint32_t wrong = pw::shift_add_wrong(w.data());
        std::printf("%-40s flushes_denormals=%d (%08x %08x %08x) pack_half=%08x (%s) shift_add_carry_wrong=%#x\n",
                    props.deviceName, int(flush), w[8], w[9], w[10], w[pw::kPackHalfOut],
                    pack == pw::PackHalf::nearest       ? "nearest"
                    : pack == pw::PackHalf::toward_zero ? "toward zero"
                                                        : "neither",
                    wrong);
        const uint32_t guarded_wrong = pw::shift_add_wrong(gw.data());
        bool same = true;
        for (uint32_t i = 8; i < pw::kShiftAddFirst; ++i)
            same &= w[i] == gw[i];
        std::printf("%-40s shift-add words", props.deviceName);
        for (uint32_t i = pw::kShiftAddFirst; i <= pw::kShiftAddLast; ++i)
            std::printf(" %08x", w[i]);
        std::printf("\n%-40s guarded: shift_add_carry_wrong=%#x, other words %s\n", props.deviceName, guarded_wrong,
                    same ? "unchanged" : "CHANGED");
        std::printf("%-40s guarded shift-add words", props.deviceName);
        for (uint32_t i = pw::kShiftAddFirst; i <= pw::kShiftAddLast; ++i)
            std::printf(" %08x", gw[i]);
        std::printf("\n");
        if (pack == pw::PackHalf::other)
            std::fprintf(stderr, "FAIL %s: PackHalf2x16 rounds neither to nearest nor toward zero\n", props.deviceName);
        if (guarded_wrong || !same)
            std::fprintf(stderr, "FAIL %s: the carry guard did not give the exact words\n", props.deviceName);
        failed += pack == pw::PackHalf::other || guarded_wrong != 0 || !same;
    }
    vkDestroyInstance(instance, nullptr);
    return failed ? 1 : 0;
}
