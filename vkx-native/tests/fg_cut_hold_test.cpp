// Software Vulkan only (lavapipe). The scene-cut hold copies the rendered frame over the generated one exactly when
// the generator's word is set, inside the given rectangles, and leaves the generated frame alone otherwise.
#include "gfx/fg_cut_hold.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using namespace host::gfx;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            fprintf(stderr, "FAIL %d %s\n", __LINE__, #x);                                                             \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)

int main() {
    CHECK(FgCutHold::wanted() == !(getenv("GFX_FG_CUT_HOLD") && !strcmp(getenv("GFX_FG_CUT_HOLD"), "0")));
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_4;
    VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ii.pApplicationInfo = &ai;
    VkInstance in;
    VK(vkCreateInstance(&ii, 0, &in));
    VkPhysicalDevice gpu[8], g{};
    uint32_t count = 8;
    VK(vkEnumeratePhysicalDevices(in, &count, gpu));
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(gpu[i], &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            g = gpu[i];
            break;
        }
    }
    CHECK(g);
    float priority = 1;
    VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    q.queueCount = 1;
    q.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan14Features f14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
    f14.pushDescriptor = VK_TRUE;
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &f14};
    f13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
    f.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f};
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &q;
    VkDevice d;
    VK(vkCreateDevice(g, &ci, 0, &d));
    VkQueue queue;
    vkGetDeviceQueue(d, 0, 0, &queue);
    VkCommandPoolCreateInfo poolinfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolinfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool;
    VK(vkCreateCommandPool(d, &poolinfo, 0, &pool));
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = pool;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(d, &alloc, &cmd));
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(g, &mem);
    auto allocate = [&](VkMemoryRequirements r, VkMemoryPropertyFlags fl) {
        uint32_t i = 0;
        while (i < mem.memoryTypeCount &&
               (!(r.memoryTypeBits & (1u << i)) || (mem.memoryTypes[i].propertyFlags & fl) != fl))
            ++i;
        CHECK(i < mem.memoryTypeCount);
        VkMemoryAllocateInfo a{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        a.allocationSize = r.size;
        a.memoryTypeIndex = i;
        VkDeviceMemory m;
        VK(vkAllocateMemory(d, &a, 0, &m));
        return m;
    };

    constexpr uint32_t w = 64, h = 48;
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImage images[2];
    VkImageView views[2];
    for (int i = 0; i < 2; ++i) {
        VkImageCreateInfo a{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        a.imageType = VK_IMAGE_TYPE_2D;
        a.extent = {w, h, 1};
        a.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32; // the HDR back buffer ANR gets
        a.mipLevels = a.arrayLayers = 1;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  VK_IMAGE_USAGE_STORAGE_BIT;
        VK(vkCreateImage(d, &a, 0, &images[i]));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(d, images[i], &req);
        VK(vkBindImageMemory(d, images[i], allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), 0));
        VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        v.viewType = VK_IMAGE_VIEW_TYPE_2D;
        v.image = images[i];
        v.format = a.format;
        v.subresourceRange = range;
        VK(vkCreateImageView(d, &v, 0, &views[i]));
    }
    VkBuffer buf;
    VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    b.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    b.size = w * h * 4 * 2;
    VK(vkCreateBuffer(d, &b, 0, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d, buf, &req);
    VkDeviceMemory readback = allocate(req, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VK(vkBindBufferMemory(d, buf, readback, 0));
    uint32_t* px;
    VK(vkMapMemory(d, readback, 0, b.size, 0, reinterpret_cast<void**>(&px)));

    auto cut = FgCutHold::create(d, g);
    CHECK(cut);
    const NgxBufferResource* res = cut->resource();
    CHECK(res->buffer && res->bytes == FgCutHold::kWordBytes && res->type == 1 && res->read_write);

    // The real frame: a distinct value per pixel. The generated frame: a constant.
    auto real_at = [&](uint32_t x, uint32_t y) { return 0xc0000000u | (y << 10) | x; };
    constexpr uint32_t kGenerated = 0x40000155u;
    const FgCutHold::Rects rects{4, 2, 10, 6, 40, 30}; // src (4,2), dst (10,6), 40x30
    for (const uint32_t word : {0u, 1u, 0u}) {
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                px[y * w + x] = real_at(x, y);
                px[w * h + y * w + x] = kGenerated;
            }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &begin));
        cut->clear(cmd);
        for (int i = 0; i < 2; ++i) {
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.image = images[i];
            bar.subresourceRange = range;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, 0, 0,
                                 1, &bar);
            VkBufferImageCopy reg{};
            reg.bufferOffset = i * w * h * 4;
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {w, h, 1};
            vkCmdCopyBufferToImage(cmd, buf, images[i], VK_IMAGE_LAYOUT_GENERAL, 1, &reg);
        }
        // The generator's write (a transfer here; ANR's own write method does not matter to the pass).
        if (word)
            vkCmdFillBuffer(cmd, res->buffer, 0, 4, word);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, 0, 0,
                             0);
        cut->record(cmd, views[0], views[1], rects);
        VkBufferImageCopy reg{};
        reg.bufferOffset = w * h * 4;
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, images[1], VK_IMAGE_LAYOUT_GENERAL, buf, 1, &reg);
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, 0, 0, 0);
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(queue));
        uint32_t wrong = 0, copied = 0;
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w; ++x) {
                const bool inside = x >= 10 && x < 50 && y >= 6 && y < 36;
                const uint32_t expect = word && inside ? real_at(x - 10 + 4, y - 6 + 2) : kGenerated;
                const uint32_t got = px[w * h + y * w + x];
                wrong += got != expect;
                copied += got != kGenerated;
            }
        fprintf(stderr, "word=%u copied=%u wrong=%u\n", word, copied, wrong);
        CHECK(wrong == 0);
        CHECK(copied == (word ? 40u * 30u : 0u));
    }
    printf("PASS\n");
    return 0;
}
