// Software Vulkan only. Check actual midpoint pixels and history invalidation.
#include "gfx/motion_fg.h"
#include <algorithm>
#include <cmath>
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
            fprintf(stderr, "%s\n", props.deviceName);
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
    f13.maintenance4 = VK_TRUE;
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
    std::vector<VkDeviceMemory> heaps;
    auto allocate = [&](auto r, VkMemoryPropertyFlags fl) {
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
        heaps.push_back(m);
        return m;
    };

    constexpr int ow = 96, oh = 64;
    DlssFgEvalParams p{};
    DlssImageResource history[2];
    DlssImageResource* views[] = {&p.backbuffer, &p.depth,    &p.motion_vectors, &p.output_interpolated,
                                  &history[0],   &history[1], &p.hudless};
    unsigned i = 0;
    for (auto r : views) {
        bool dst = i >= 3 && i <= 5;
        r->width = ow;
        r->height = oh;
        r->format = i == 1 ? VK_FORMAT_R32_SFLOAT : i == 2 ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
        r->read_write = dst;
        VkImageCreateInfo a{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        a.imageType = VK_IMAGE_TYPE_2D;
        a.extent = {r->width, r->height, 1};
        a.format = r->format;
        a.mipLevels = a.arrayLayers = 1;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                  (dst ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
        VK(vkCreateImage(d, &a, 0, &r->image));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(d, r->image, &req);
        VK(vkBindImageMemory(d, r->image, allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT), 0));
        VkImageViewCreateInfo v{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        v.viewType = VK_IMAGE_VIEW_TYPE_2D;
        v.image = r->image;
        v.format = r->format;
        v.subresourceRange = r->subresource_range;
        VK(vkCreateImageView(d, &v, 0, &r->view));
        ++i;
    }
    VkBuffer buf;
    VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    b.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    b.size = ow * oh * 8;
    VK(vkCreateBuffer(d, &b, 0, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d, buf, &req);
    auto readback = allocate(req, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VK(vkBindBufferMemory(d, buf, readback, 0));
    void* data;
    VK(vkMapMemory(d, readback, 0, b.size, 0, &data));

    auto motion = MotionFg::create(d);
    CHECK(motion);
    p.mv_scale_x = 1;
    p.mv_scale_y = 1;
    p.depth_subrect_w = p.mv_subrect_w = ow;
    p.depth_subrect_h = p.mv_subrect_h = oh;
    for (int frame = 0; frame < 6; frame++) {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd, &begin));
        i = 0;
        auto* raw = static_cast<uint8_t*>(data);
        // A ramp moving four pixels per frame and a static one-pixel white HUD stripe.
        // Frames 0, 2 (reset) and 4 (discontinuity) must reseed without interpolation.
        int shift = 4 * frame;
        for (int y = 0; y < oh; y++)
            for (int x = 0; x < ow; x++)
                for (int c = 0; c < 4; c++) {
                    const int at = (y * ow + x) * 4 + c;
                    int v = c == 3 ? 255 : 2 * std::max(0, x - shift);
                    raw[at] = v;
                    raw[ow * oh * 4 + at] = x == 47 ? 255 : v;
                }
        VkBufferImageCopy reg{};
        reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        reg.imageExtent = {ow, oh, 1};
        for (auto r : views) {
            if (frame && (i == 4 || i == 5)) {
                i++;
                continue;
            }
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.image = r->image;
            bar.subresourceRange = r->subresource_range;
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, 0, 0,
                                 1, &bar);
            if (i == 0 || i == 6) {
                reg.bufferOffset = i == 0 ? ow * oh * 4 : 0;
                vkCmdCopyBufferToImage(cmd, buf, r->image, VK_IMAGE_LAYOUT_GENERAL, 1, &reg);
            } else {
                VkClearColorValue c{};
                if (i == 2)
                    c.float32[0] = -4.f;
                if (i == 1)
                    c.float32[0] = .5f;
                vkCmdClearColorImage(cmd, r->image, VK_IMAGE_LAYOUT_GENERAL, &c, 1, &r->subresource_range);
            }
            i++;
        }
        p.backbuffer_frame_id = frame + 1 + (frame >= 4);
        p.reset = frame == 2;
        std::string err;
        CHECK(motion->record(cmd, p, history, err));
        reg.bufferOffset = 0;
        vkCmdCopyImageToBuffer(cmd, p.output_interpolated.image, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &reg);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, 0, 0, 0);
        VK(vkEndCommandBuffer(cmd));
        VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        sub.commandBufferCount = 1;
        sub.pCommandBuffers = &cmd;
        VK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
        VK(vkQueueWaitIdle(queue));
        int errors = 0;
        for (int y = 1; y < oh - 1; y++)
            for (int x = 25; x < ow - 5; x++)
                for (int k = 0; k < 3; k++) {
                    int expected = x == 47 ? 255 : 2 * (x - shift + (frame % 2 ? 2 : 0));
                    int actual = raw[(y * ow + x) * 4 + k];
                    if (abs(expected - actual) > 1)
                        errors++;
                }
        fprintf(stderr, "frame=%d errors=%d center=%u HUD=%u\n", frame, errors, raw[48 * 4], raw[47 * 4]);
        CHECK(errors == 0);
    }
    motion.reset();
    vkUnmapMemory(d, readback);
    vkDestroyCommandPool(d, pool, 0);
    vkDestroyBuffer(d, buf, 0);
    for (auto r : views) {
        vkDestroyImageView(d, r->view, 0);
        vkDestroyImage(d, r->image, 0);
    }
    for (auto m : heaps)
        vkFreeMemory(d, m, 0);
    vkDestroyDevice(d, 0);
    vkDestroyInstance(in, 0);
    puts("PASS");
}
