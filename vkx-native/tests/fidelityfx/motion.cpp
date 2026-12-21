// Synchronous Vulkan fixture. Run from the renderer root with one ICD selected.
#include "gfx/amd_fg.h"
#include "gfx/ngx_dlss.h"
#include "gfx/xe_fg.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <unistd.h>
#include <vector>
#include <vulkan/vulkan.h>
using namespace host::gfx;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            fprintf(stderr, "FAIL %d %s\n", __LINE__, #x);                                                             \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)
#define VK(x) CHECK((x) == VK_SUCCESS)
#if defined(VKX_TEST_XEFG)
#include "gfx/d3d12_xs.h"
#include "gfx/vk_backend.h"
#include "gfx/radeon_fg.h"
#include "hdr_present.h"
extern "C" int vkx_test_xefg(unsigned vendor) {
#else
int main(int argc, char **argv) {
    CHECK(argc == 2);
    unsigned vendor = strtoul(argv[1], 0, 0);
#endif
    VkInstance in{};
    VkDevice d{};
    VkPhysicalDevice g{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
#if defined(VKX_TEST_XEFG)
    auto *dev = host::gfx::active_device();
    if (const char* hdr = std::getenv("VKX_TEST_FG_HDR"); dev && hdr)
        return DlssLifecycleTestAccess::hdr_present(*dev, hdr);
    if (dev) {
        CHECK((dev->config().intel_fg || dev->radeon_fg_runtime() || !dev->config().motion_fg) && dev->dlss_fg_active());
        d = dev->device();
        g = dev->physical_device();
    } else
#endif
    {
        CHECK(!vendor || vendor == 0x1002 || vendor == 0x10de);
        if (vendor) {
            CHECK(access("local/native/rtx.off", F_OK) != 0 || vendor != 0x10de);
            for (auto name : {vendor == 0x1002 ? "radeon" : "rtx", "heavy"}) {
                auto path = std::string("local/native/") + name + ".lock";
                int fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
                CHECK(fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) == 0);
            }
        }
        VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        ai.apiVersion = VK_API_VERSION_1_4;
        VkInstanceCreateInfo ii{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ii.pApplicationInfo = &ai;

        VK(vkCreateInstance(&ii, 0, &in));
        VkPhysicalDevice gpu[8];
        uint32_t count = 8;
        VK(vkEnumeratePhysicalDevices(in, &count, gpu));
        for (uint32_t i = 0; i < count; i++) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(gpu[i], &props);
            if (vendor ? props.vendorID == vendor : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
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
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
#if defined(VKX_TEST_XEFG)
        VkPhysicalDeviceVulkan14Features v14{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
        f.pNext = &v13;
        v13.pNext = &v14;
        vkGetPhysicalDeviceFeatures2(g, &f);
        CHECK(f.features.robustBufferAccess && f.features.shaderStorageImageExtendedFormats && v13.robustImageAccess &&
              v13.shaderIntegerDotProduct && v14.pushDescriptor);
        f.features = {};
        f.features.robustBufferAccess = f.features.shaderStorageImageExtendedFormats = VK_TRUE;
        v13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &v14};
        v13.robustImageAccess = v13.shaderIntegerDotProduct = 1;
        v14 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
        v14.pushDescriptor = 1;
        VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f};
        ci.queueCreateInfoCount = 1;
        ci.pQueueCreateInfos = &q;
#else
        VkPhysicalDeviceDescriptorBufferFeaturesEXT db{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR deriv{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
        VkPhysicalDeviceDescriptorHeapFeaturesEXT heap{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
        f.pNext = &v12;
        v12.pNext = &v13;
        v13.pNext = vendor ? &heap : nullptr;
        heap.pNext = &deriv;
        deriv.pNext = &db;
        vkGetPhysicalDeviceFeatures2(g, &f);
        VkPhysicalDeviceFeatures base{};
        base.shaderInt16 = f.features.shaderInt16;
        base.shaderStorageImageWriteWithoutFormat = f.features.shaderStorageImageWriteWithoutFormat;
        base.shaderStorageImageExtendedFormats = f.features.shaderStorageImageExtendedFormats;
        base.shaderStorageImageReadWithoutFormat = f.features.shaderStorageImageReadWithoutFormat;
        f.features = base;
        VkPhysicalDeviceVulkan12Features need12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        need12.bufferDeviceAddress = v12.bufferDeviceAddress;
        need12.runtimeDescriptorArray = v12.runtimeDescriptorArray;
        need12.shaderInt8 = v12.shaderInt8;
        need12.shaderFloat16 = v12.shaderFloat16;
        need12.scalarBlockLayout = v12.scalarBlockLayout;
        v12 = need12;
        VkPhysicalDeviceVulkan13Features need13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, v13.pNext};
        need13.synchronization2 = v13.synchronization2;
        need13.subgroupSizeControl = v13.subgroupSizeControl;
        need13.computeFullSubgroups = v13.computeFullSubgroups;
        need13.shaderIntegerDotProduct = v13.shaderIntegerDotProduct;
        need13.maintenance4 = v13.maintenance4;
        v13 = need13;
        db = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT, nullptr, db.descriptorBuffer};
        heap = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT, &deriv, heap.descriptorHeap};
        const char *ext[] = {VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME,
                             VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME};
        VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &f};
        ci.queueCreateInfoCount = 1;
        ci.pQueueCreateInfos = &q;
        ci.enabledExtensionCount = vendor ? 3 : 0;
        ci.ppEnabledExtensionNames = ext;
#endif

        VK(vkCreateDevice(g, &ci, 0, &d));

        vkGetDeviceQueue(d, 0, 0, &queue);
        VkCommandPoolCreateInfo poolinfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolinfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;

        VK(vkCreateCommandPool(d, &poolinfo, 0, &pool));
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool = pool;
        alloc.commandBufferCount = 1;

        VK(vkAllocateCommandBuffers(d, &alloc, &cmd));
    }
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
#if defined(VKX_TEST_XEFG)
    const bool native = dev && !dev->config().motion_fg;
    const bool neural = native || (dev && dev->config().anr_worker);
    const uint32_t generated = neural ? dev->dlss_fg_multi_frame_count() : 1;
    if (neural && !native) CHECK(generated == dev->config().anr_generated);
    CHECK(generated && generated <= 5);
    const bool uhd = std::getenv("VKX_TEST_FG_4K");
    // Isolate evaluation cost at the 3440x1412 window's active picture size.
    const bool pq = neural && std::getenv("VKX_TEST_FG_PQ10");
    const uint32_t ow = pq ? 2510 : neural ? (uhd ? 3840 : 1920) : 512;
    const uint32_t oh = pq ? 1412 : neural ? (uhd ? 2160 : 1080) : 320;
    const uint32_t rw = pq ? 2560 : neural ? ow / 2 : 320, rh = pq ? 1440 : neural ? oh / 2 : 192;
#else
    constexpr uint32_t rw = 320, rh = 192, ow = 512, oh = 320, generated = 1;
    constexpr bool neural = false, pq = false;
#endif
#if defined(VKX_TEST_XEFG)
    const bool rgba8 = true;
#else
    const bool rgba8 = std::getenv("VKX_TEST_RGBA8") != nullptr;
#endif
    DlssSrEvalParams p{};
    DlssImageResource hudless{};
    std::vector<DlssImageResource*> views{&p.color, &p.depth, &p.motion_vectors, &p.output};
    if (neural) views.push_back(&hudless);
    unsigned i = 0;
    for (auto r : views) {
        bool dst = i == 3;
        r->width = (i >= 3 || !i) ? ow : rw;
        r->height = (i >= 3 || !i) ? oh : rh;
        r->format = i == 1   ? VK_FORMAT_R32_SFLOAT
                    : i == 2 ? VK_FORMAT_R16G16_SFLOAT
                    : pq     ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                    : rgba8  ? VK_FORMAT_R8G8B8A8_UNORM
                             : VK_FORMAT_R16G16B16A16_SFLOAT;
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
    b.size = ow * oh * 8 * generated;
    VK(vkCreateBuffer(d, &b, 0, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d, buf, &req);
    auto readback = allocate(req, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VK(vkBindBufferMemory(d, buf, readback, 0));
    void *data;
    VK(vkMapMemory(d, readback, 0, b.size, 0, &data));
#if defined(VKX_TEST_XEFG)
    std::shared_ptr<RadeonFg> radeon;
    std::shared_ptr<XeFg> ctx;
    void* handle = nullptr;
    if (native) {
        std::string why;
        CHECK(dev->run_now([&](VkCommandBuffer init) {
            dev->ngx_for_fg_test().create_fg_handle(init, {ow, oh, p.output.format, rw, rh, true}, handle, &why);
        }));
        if (!handle) fprintf(stderr, "DLSS-G: %s\n", why.c_str());
        CHECK(handle);
    } else if (dev && dev->radeon_fg_runtime()) {
        std::string why;
        CHECK(dev->run_now([&](VkCommandBuffer init) {
            radeon = dev->radeon_fg_runtime()->create(init, {ow, oh, p.output.format, rw, rh, true}, false, why);
        }));
        if (!radeon) fprintf(stderr, "DLSS-G: %s\n", why.c_str());
        CHECK(radeon);
    } else {
        ctx = XeFg::create(g, d, rw, rh, ow, oh, p.output.format, p.depth.format);
        CHECK(ctx);
    }
#else
    auto ctx = AmdFg::create(g, d, rw, rh, ow, oh, p.output.format);
    std::shared_ptr<void> held[4];
    CHECK(ctx);
#endif
    fprintf(stderr, "created FG\n");

    VkQueryPool queries{};
    VkPhysicalDeviceProperties props{};
    const bool timing = neural && std::getenv("VKX_TEST_FG_TIMING");
    if (timing) {
        VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        q.queryType = VK_QUERY_TYPE_TIMESTAMP;
        q.queryCount = generated * 2;
        VK(vkCreateQueryPool(d, &q, nullptr, &queries));
        vkGetPhysicalDeviceProperties(g, &props);
    }
    double elapsed = 0;
#if defined(VKX_TEST_XEFG)
    double native_error = 0, unmodified_error = 0;
#endif
    const int frames = timing ? 16 : 6;
    for (int frame = 0; frame < frames; frame++) {
        auto record_frame = [&](VkCommandBuffer cmd) -> int {
            i = 0;
            for (auto r : views) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.image = r->image;
                bar.subresourceRange = r->subresource_range;
                bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0,
                                     0, 0, 1, &bar);
                VkClearColorValue c{};
                if (i == 0) {
                    c.float32[0] = .25f;
                    c.float32[1] = .5f;
                    c.float32[2] = .75f;
                    c.float32[3] = 1.f;
                }
                if (i == 1) c.float32[0] = .5f;
                if (i == 2) c.float32[0] = -8.f / ow;
                if (i == 0 || i == 4) {
                    if (i == 0) {
                        auto pix = static_cast<_Float16*>(data);
                        for (int y = 0; y < int(oh); ++y)
                            for (int x = 0; x < int(ow); ++x) {
                                float value = 0.15f + 0.70f * ((x - 8 * frame + 512) % 128) / 127.f;
                                int at = (y * ow + x) * 4;
                                if (pq) {
                                    auto code = uint32_t(std::lround(1023 * value));
                                    static_cast<uint32_t*>(data)[at / 4] = 0xc0000000u | (code * 0x100401u);
                                } else if (rgba8) {
                                    auto* bytes = static_cast<uint8_t*>(data);
                                    for (int k = 0; k < 3; ++k)
                                        bytes[at + k] = uint8_t(std::lround(255 * value));
                                    bytes[at + 3] = 255;
                                } else {
                                    for (int k = 0; k < 3; ++k)
                                        pix[at + k] = value;
                                    pix[at + 3] = 1.f;
                                }
                            }
                    }
                    VkBufferImageCopy copy{};
                    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copy.imageExtent = {ow, oh, 1};
                    vkCmdCopyBufferToImage(cmd, buf, r->image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
                } else
                    vkCmdClearColorImage(cmd, r->image, VK_IMAGE_LAYOUT_GENERAL, &c, 1, &r->subresource_range);
                i++;
            }
            DlssFgEvalParams eval{};
            eval.backbuffer = p.color;
            eval.color_buffers_hdr = pq;
            // Exercise the no-HUD fallback as well as a distinct color copy.
            if (frame != 2) eval.hudless = hudless;
            eval.depth = p.depth;
            eval.motion_vectors = p.motion_vectors;
            eval.output_interpolated = p.output;
            eval.depth_subrect_w = eval.mv_subrect_w = rw;
            eval.depth_subrect_h = eval.mv_subrect_h = rh;
            eval.mv_scale_x = rw;
            eval.mv_scale_y = rh;
            eval.backbuffer_frame_id = frame + 1;
            eval.reset = frame == 3;
            std::string error;
            if (timing) vkCmdResetQueryPool(cmd, queries, 0, generated * 2);
            for (unsigned index = 0; index < generated; ++index) {
                eval.multi_frame_count = generated;
                eval.multi_frame_index = index + 1;
                if (timing) {
                    // Exclude the uploads and the preceding slot's readback from the interval.
                    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                         0, nullptr, 0, nullptr, 0, nullptr);
                    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, index * 2);
                }
#if defined(VKX_TEST_XEFG)
                if ((radeon || native) && frame == 0) eval.reset = true;
                if (native) {
                    // Same -8 output pixels, in the native NGX normalized convention.
                    eval.mv_scale_x = eval.mv_scale_y = 1.f;
                    if (!eval.hudless.valid()) eval.hudless = eval.backbuffer;
                }
                if (!(native   ? dev->ngx_for_fg_test().evaluate_fg(cmd, handle, eval, &error)
                      : radeon ? radeon->record(cmd, eval, error)
                               : ctx->record(cmd, eval, error))) {
                    fprintf(stderr, "FG error: %s\n", error.c_str());
                    return 2;
                }
#else
                if (frame == 4) {
                    CHECK(!ctx->record(cmd, eval, 16.67f, 1.f, error));
                    CHECK(error.find("in flight") != std::string::npos);
                }
                held[frame % 4].reset();
                held[frame % 4] = ctx->record(cmd, eval, 16.67f, 1.f, error);
                CHECK(held[frame % 4]);
#endif
                if (timing) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, index * 2 + 1);
                VkMemoryBarrier read{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                read.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
                read.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                     &read, 0, 0, 0, 0);
                VkBufferImageCopy reg{};
                reg.bufferOffset = index * ow * oh * 4;
                reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                reg.imageExtent = {ow, oh, 1};
                vkCmdCopyImageToBuffer(cmd, p.output.image, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &reg);
            }
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, 0, 0,
                                 0);
            return 0;
        };
#if defined(VKX_TEST_XEFG)
        if (dev) {
            CHECK(dev->run_now([&](VkCommandBuffer active) { CHECK(record_frame(active) == 0); }));
        } else
#endif
        {
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK(vkBeginCommandBuffer(cmd, &begin));
            CHECK(record_frame(cmd) == 0);
            VK(vkEndCommandBuffer(cmd));
            VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sub.commandBufferCount = 1;
            sub.pCommandBuffers = &cmd;
            VK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
            VK(vkQueueWaitIdle(queue));
        }
        if (timing && frame >= 4) {
            uint64_t ticks[10]{};
            VK(vkGetQueryPoolResults(d, queries, 0, generated * 2, sizeof(ticks), ticks, sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            for (unsigned j = 0; j < generated; ++j)
                elapsed += double(ticks[2 * j + 1] - ticks[2 * j]) * props.limits.timestampPeriod / 1e6;
        }
        for (unsigned index = 0; index < generated; ++index) {
            auto pix = static_cast<_Float16*>(data);
            double midpoint = 0, current = 0;
            int n = 0;
            for (int y = 32; y < int(oh) - 32; y += timing ? 64 : 1)
                for (int x = 64; x < int(ow) - 64; x++) {
                    int pos = (x - 8 * frame + 512) % 128;
                    if (pos < 16 || pos > 108) continue;
                    const auto at = (index * oh + y) * ow + x;
                    float v = pq ? (static_cast<uint32_t*>(data)[at] & 1023) / 1023.f
                              : rgba8 ? static_cast<uint8_t*>(data)[at * 4] / 255.f
                                      : float(pix[(y * ow + x) * 4]);
                    CHECK(std::isfinite(v));
                    midpoint += fabs(v - (.15 + .70 * (pos + 8. * (generated - index) / (generated + 1)) / 127.));
                    current += fabs(v - (.15 + .70 * pos / 127.));
                    ++n;
                }
            fprintf(stderr, "frame=%d index=%u/%u phase error=%.6f current error=%.6f\n", frame, index + 1, generated,
                    midpoint / n, current / n);
            const double tolerance = rgba8 ? .004 : .001;
#if defined(VKX_TEST_XEFG)
            // DLSS-G can lag the target phase after a reset. Compare its aggregate
            // phase error against copying the input, without relaxing ANR's checks.
            if (native && frame != 0 && frame != 3) {
                native_error += midpoint;
                unmodified_error += current;
                continue;
            }
#endif
            if (frame == 0 || frame == 3)
                CHECK(current / n < tolerance);
            else
                CHECK(midpoint / n < tolerance && midpoint < current * .5);
        }
    }
#if defined(VKX_TEST_XEFG)
    if (native) CHECK(native_error < unmodified_error);
#endif
    if (timing) {
        fprintf(stderr, "GPU %ux%u %ux %.4f ms/generated (%u samples)\n", ow, oh, generated + 1,
                elapsed / (generated * (frames - 4)), generated * (frames - 4));
        vkDestroyQueryPool(d, queries, nullptr);
    }
#if !defined(VKX_TEST_XEFG)
    for (auto &slot : held)
        slot.reset();
#else
    if (native) dev->ngx_for_fg_test().release_fg_handle(handle);
    radeon.reset();
#endif
    ctx.reset();
    vkUnmapMemory(d, readback);
    if (pool)
        vkDestroyCommandPool(d, pool, 0);
    vkDestroyBuffer(d, buf, 0);
    for (auto r : views) {
        vkDestroyImageView(d, r->view, 0);
        vkDestroyImage(d, r->image, 0);
    }
    for (auto m : heaps)
        vkFreeMemory(d, m, 0);
    if (in) {
        vkDestroyDevice(d, 0);
        vkDestroyInstance(in, 0);
    }
    puts("PASS");
    return 0;
}
