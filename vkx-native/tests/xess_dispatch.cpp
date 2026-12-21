#include "gfx/d3d12_xs.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_fsr.h"
// Synchronous Vulkan fixture. Run from the renderer root with one ICD selected.
#include "gfx/intel_worker.h"
#include "gfx/vendor_sr.h"
using namespace host::gfx::vendor_sr;
#include "gfx/ngx_dlss.h"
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
using ReqExt = int(__attribute__((ms_abi)) *)(VkInstance, VkPhysicalDevice, uint32_t *, const char ***);
using ReqFeatures = int(__attribute__((ms_abi)) *)(VkInstance, VkPhysicalDevice, void **);
static int dispatch_test(VkDeviceContext *, VkInstance, VkPhysicalDevice, VkDevice, VkQueue, bool hdr = true,
                         bool packed = false, bool game = false);
extern "C" int vkx_test_xess(const uintptr_t *functions, unsigned vendor) {
    XeApi api{};
    static_assert(sizeof(api) == 5 * sizeof(void *));
    memcpy(&api, functions, sizeof(api));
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
    VkInstance in;
    VK(vkCreateInstance(&ii, 0, &in));
    VkPhysicalDevice gpu[8], g{};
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
    const char **ext = nullptr;
    uint32_t n = 0;
    void *chain = nullptr;
    int rc = reinterpret_cast<ReqExt>(functions[5])(in, g, &n, &ext);
    fprintf(stderr, "XeSS device extensions rc=%d n=%u\n", rc, n);
    CHECK(rc >= 0 && n <= 12);
    for (unsigned i = 0; i < n; ++i)
        fprintf(stderr, "extension %.75s\n", ext[i]);
    rc = reinterpret_cast<ReqFeatures>(functions[6])(in, g, &chain);
    fprintf(stderr, "XeSS features rc=%d\n", rc);
    CHECK(rc >= 0 && chain);
    for (auto *h = (VkBaseOutStructure *)chain; h; h = h->pNext) {
        size_t bytes = 0;
        switch (h->sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2:
            bytes = sizeof(VkPhysicalDeviceFeatures);
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT:
            bytes = 4;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
            bytes = sizeof(VkPhysicalDeviceVulkan12Features) - 16;
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
            bytes = sizeof(VkPhysicalDeviceVulkan13Features) - 16;
            break;
        default:
            CHECK(false);
        }
        fprintf(stderr, "require sType=%d enabled:", int(h->sType));
        for (size_t i = 0; i < bytes / 4; ++i) {
            VkBool32 flag;
            memcpy(&flag, reinterpret_cast<const char *>(h) + 16 + 4 * i, 4);
            if (flag == VK_TRUE)
                fprintf(stderr, " %zu", i);
        }
        fprintf(stderr, "\n");
    }
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, chain};
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &q;
    ci.enabledExtensionCount = n;
    ci.ppEnabledExtensionNames = ext;
    VkDevice d;
    VK(vkCreateDevice(g, &ci, 0, &d));
    VkQueue queue;
    vkGetDeviceQueue(d, 0, 0, &queue);
    return dispatch_test(nullptr, in, g, d, queue);
}
static int renderer_dispatch(VkDeviceContext *dev, bool hdr) {
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(dev->physical_device(), VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, &props);
    constexpr auto required = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if ((props.optimalTilingFeatures & required) == required)
        CHECK(!dispatch_test(dev, nullptr, dev->physical_device(), dev->device(), dev->queue(), hdr, false, true));
    for (bool packed : {false, true}) {
        if (packed && dev->config().fsr < 5) break;
        CHECK(!dispatch_test(dev, nullptr, dev->physical_device(), dev->device(), dev->queue(), hdr, packed));
    }
    return 0;
}
extern "C" int vkx_test_renderer_dispatch() {
    auto *dev = host::gfx::active_device();
    CHECK(dev && dev->config().fsr);
    PerfHudStats hud{};
    dev->perf_hud_stats(hud, true);
    fprintf(stderr, "SR HUD before first dispatch: %s\n", hud.upscaler);
    CHECK(std::string_view(hud.upscaler) == sr_hud_label(dev->config().fsr, 0));
    return renderer_dispatch(dev, true);
}
extern "C" int vkx_test_d4r_dispatch(int hdr) {
    auto *dev = host::gfx::active_device();
    CHECK(dev && dev->config().fsr == 6);
    return renderer_dispatch(dev, hdr != 0);
}
// R/G are unsigned 5:6 floats, B is 5:5. The exponent bias is the same as half.
static float unpack(uint32_t value, unsigned channel) {
    unsigned mantissa = channel == 2 ? 5 : 6;
    uint16_t bits = ((value >> (11 * channel)) & ((1u << (mantissa + 5)) - 1)) << (10 - mantissa);
    _Float16 sample;
    memcpy(&sample, &bits, sizeof(bits));
    return sample;
}
static int dispatch_test(VkDeviceContext *dev, VkInstance in, VkPhysicalDevice g, VkDevice d, VkQueue queue,
                         bool hdr, bool packed, bool game) {
    VkCommandPoolCreateInfo poolinfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolinfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    if (!dev) {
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
    // Reproduce the two Radeon frame sizes that exercised native RGB9E5,
    // including the non-exact 2/3 scale after input width alignment.
    const bool four_k = game && dev->config().fsr == 5;
    const uint32_t rw = !game ? 640 : four_k ? 2560 : 1712, rh = !game ? 384 : four_k ? 1440 : 960;
    const uint32_t ow = !game ? 960 : four_k ? 3840 : 2560, oh = !game ? 576 : four_k ? 2160 : 1440;
    std::string err;
    std::mutex submit;
    std::shared_ptr<Session> ctx;
    if (!dev) {
        ctx = intel_session(in, g, d, queue, submit, {{rw, rh}, {ow, oh}, true, true, false}, 103, err);
        fprintf(stderr, "XeSS create result %s\n", ctx ? "ok" : err.c_str());
        CHECK(ctx);
    }
    DlssSrEvalParams p{};
    DlssImageResource *views[] = {&p.color, &p.depth, &p.motion_vectors, &p.output};
    Image *images[4]{};
    unsigned i = 0;
    for (auto r : views) {
        bool dst = i == 3;
        r->width = dst ? ow : rw;
        r->height = dst ? oh : rh;
        r->format = i == 1 ? VK_FORMAT_R32_SFLOAT : i == 2 ? VK_FORMAT_R16G16_SFLOAT :
                    packed ? VK_FORMAT_B10G11R11_UFLOAT_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
        if (game && dst) r->format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        if (game && i == 1) {
            r->format = VK_FORMAT_D32_SFLOAT_S8_UINT;
            r->subresource_range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        }
        r->read_write = dst;
        if (dev) {
            // Exercise vkx's held format, usage and view creation, just like
            // make_res in vk_translate_dlss_rt.cpp. Only the SDK-only probe
            // below constructs raw Vulkan resources without renderer metadata.
            D3D12ResourceDesc desc{};
            desc.dimension = 3;
            desc.width = r->width;
            desc.height = r->height;
            desc.depth_or_array_size = desc.mip_levels = desc.sample_desc.count = 1;
            desc.format = i == 1 ? 41 : i == 2 ? 34 : packed ? 26 : 10;
            desc.flags = dst ? 4 : 0;
            if (game && dst) desc.format = 67;
            if (game && i == 1) {
                desc.format = 20;
                desc.flags = 2;
            }
            auto *img = images[i] = dev->create_image(desc, err);
            if (!img) fprintf(stderr, "create_image: %s\n", err.c_str());
            CHECK(img && img->format == r->format);
            ViewKey key{};
            key.format = img->format;
            key.aspect = r->subresource_range.aspectMask;
            auto *view = dev->get_view(img, key, err);
            CHECK(view);
            r->image = img->image;
            r->view = dev->ensure_image_view(view, &err);
            r->barrier_aspect_mask = img->aspects;
            CHECK(r->valid());
            ++i;
            continue;
        }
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
    void *data;
    VK(vkMapMemory(d, readback, 0, b.size, 0, &data));
    p.mv_scale_x = rw;
    p.mv_scale_y = rh;
    p.render_subrect_width = rw;
    p.render_subrect_height = rh;
    std::weak_ptr<FsrContext> generation;
    for (int frame = 0; frame < 6; frame++) {
        p.jitter_offset_x = frame % 2 ? .25f : -.25f;
        p.reset = frame == 3;
        Recording::DlssEvalOp prepared{};
        if (dev) {
            DlssEvaluateDesc op{};
            op.ctx_id = UINT64_MAX - 1;
            op.color = images[0];
            op.depth = images[1];
            op.motion_vectors = images[2];
            op.output = images[3];
            op.hdr = hdr;
            op.render_width = op.max_render_width = rw;
            op.render_height = op.max_render_height = rh;
            op.output_width = ow;
            op.output_height = oh;
            op.camera_near = 1000.f;
            op.camera_far = .1f;
            op.camera_fov_y = 1.1f;
            op.frame_time_delta_ms = p.frame_time_delta_ms = 16.67f;
            op.jitter_x = p.jitter_offset_x;
            op.mv_scale_x = rw;
            op.mv_scale_y = rh;
            op.reset = p.reset;
            CHECK(dev->dlss_sr_prepare_evaluate(op, p, nullptr, prepared));
            CHECK(prepared.fsr);
            if (!frame) generation = prepared.fsr;
            CHECK(generation.lock() == prepared.fsr);
            if (dev->config().fsr >= 5)
                CHECK(fsr_has_external(*prepared.fsr));
            if (frame == 5)
                dev->dlss_sr_destroy_context(op.ctx_id);
        }
        vk_detail::Retire retire{};
        auto record = [&](VkCommandBuffer cmd) {
            i = 0;
            for (auto r : views) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.image = r->image;
                bar.subresourceRange = r->subresource_range;
                if (game && i == 1) bar.subresourceRange.aspectMask = r->barrier_aspect_mask;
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
                if (i == 1)
                    c.float32[0] = .5f;
                if (game && i == 1) {
                    VkClearDepthStencilValue ds{.5f, 0};
                    vkCmdClearDepthStencilImage(cmd, r->image, VK_IMAGE_LAYOUT_GENERAL, &ds, 1, &bar.subresourceRange);
                } else {
                    vkCmdClearColorImage(cmd, r->image, VK_IMAGE_LAYOUT_GENERAL, &c, 1, &r->subresource_range);
                }
                bar.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.newLayout = dev || i == 3 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &bar);
                ++i;
            }
            if (dev) {
                CHECK(dev->dlss_sr_submit_record_evaluate(cmd, prepared, frame, retire));
                if (dev->config().fsr >= 5) {
                    CHECK(fsr_has_external(*prepared.fsr));
                    CHECK(fsr_external_dispatches(*prepared.fsr) == uint64_t(frame + 1));
                }
                if (dev->config().fsr == 4)
                    CHECK(fsr_uses_model(*prepared.fsr)); // an FSR 3.1 fallback also produces good pixels
                CHECK(!retire.callbacks.empty());
                prepared.fsr.reset();
                CHECK(!generation.expired()); // frame 5 has only the GPU lease
            } else
                CHECK(ctx->record(cmd, p, err));
            VkMemoryBarrier read{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            read.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            read.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &read,
                                 0, 0, 0, 0);
            VkBufferImageCopy reg{};
            reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            reg.imageExtent = {ow, oh, 1};
            vkCmdCopyImageToBuffer(cmd, p.output.image, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &reg);
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, 0, 0,
                                 0);
        };
        if (dev) {
            CHECK(dev->run_now(record));
            PerfHudStats hud{};
            dev->perf_hud_stats(hud, true);
            CHECK(std::string_view(hud.upscaler) == sr_hud_label(dev->config().fsr, dev->config().fsr));
            if (!frame) fprintf(stderr, "SR HUD after first dispatch: %s\n", hud.upscaler);
            for (auto &f : retire.callbacks)
                f();
            CHECK(generation.expired() == (frame == 5));
        } else {
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK(vkBeginCommandBuffer(cmd, &begin));
            record(cmd);
            VK(vkEndCommandBuffer(cmd));
            VkSubmitInfo sub{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sub.commandBufferCount = 1;
            sub.pCommandBuffers = &cmd;
            VK(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE));
            VK(vkQueueWaitIdle(queue));
        }
        auto pix = static_cast<_Float16 *>(data);
        double err_sum = 0;
        unsigned total = 0;
        for (uint32_t y = 24; y < oh - 24; ++y)
            for (uint32_t x = 24; x < ow - 24; ++x)
                for (int k = 0; k < 3; ++k) {
                    float sample = packed ? unpack(static_cast<uint32_t *>(data)[y * ow + x], k)
                                          : pix[(y * ow + x) * 4 + k];
                    if (game) {
                        uint32_t bits = static_cast<uint32_t *>(data)[y * ow + x];
                        sample = std::ldexp(float((bits >> (9 * k)) & 511), int(bits >> 27) - 24);
                    }
                    CHECK(std::isfinite(sample));
                    err_sum += fabs(sample - .25f * (k + 1));
                    ++total;
                }
        fprintf(stderr, "SR frame %d MAE=%.6f format=%s\n", frame, err_sum / total, game ? "RGB9E5" : packed ? "B10G11R11" : "RGBA16F");
        CHECK(err_sum / total < .08);
    }
    ctx.reset();
    vkUnmapMemory(d, readback);
    if (pool)
        vkDestroyCommandPool(d, pool, 0);
    vkDestroyBuffer(d, buf, 0);
    if (dev) {
        for (auto *img : images) img->release();
    } else {
        for (auto r : views) {
            vkDestroyImageView(d, r->view, 0);
            vkDestroyImage(d, r->image, 0);
        }
    }
    for (auto m : heaps)
        vkFreeMemory(d, m, 0);
    if (!dev) {
        vkDestroyDevice(d, 0);
        vkDestroyInstance(in, 0);
    }
    puts("PASS");
    return 0;
}
