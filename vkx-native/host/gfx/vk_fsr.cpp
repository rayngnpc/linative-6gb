#include "gfx/vk_fsr.h"
#include "gfx/intel_worker.h"
#include "gfx/sr_conversion.h"
#include "app/hooks/dlss_seam.h"
#include "gfx/vk_recording.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <unordered_map>

namespace host::gfx {
namespace {
// Linux SR provider ABI. No vkd3d device, queues or state cross this boundary.
struct View {
    VkImage image;
    VkImageView view;
    VkFormat format;
    uint32_t width, height;
};
struct Slot {
    uint32_t index;
    VkDescriptorPool pool;
    VkBuffer buffer;
    VkDeviceSize offset, size;
    void* mapped;
};
static_assert(sizeof(View) == 32 && sizeof(Slot) == 48);
static_assert(sizeof(app::FfxCreateContextDescUpscale) == 48 && sizeof(app::FfxDispatchDescUpscale) == 432);
// sdk/sr/build.py builds the patched FidelityFX SDK's FSR 3.1 upscaler into libvkx.a (VKX_HAVE_FSR_SR): strong
// references, so the archive member is linked. Without the SDK the entry points stay weak and null, and this mode
// is rejected before entering the guest instead of leaving the FFX dispatch unhandled.
#if VKX_HAVE_FSR_SR
#define VKX_FSR_SR_LINK
#else
#define VKX_FSR_SR_LINK __attribute__((weak))
#endif
extern "C" {
VKX_FSR_SR_LINK uint32_t larp_fsr_create(VkPhysicalDevice, VkDevice, PFN_vkGetDeviceProcAddr,
                                         const app::FfxCreateContextDescUpscale&, void**);
VKX_FSR_SR_LINK void larp_fsr_release(void*);
VKX_FSR_SR_LINK uint32_t larp_fsr_eval(void*, VkCommandBuffer, const View (&)[7],
                                       const app::FfxDispatchDescUpscale&, const Slot&);
}
struct DeviceArgs {
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetDeviceProcAddr gdpa;
    const VkPhysicalDeviceFeatures2* features;
    const char* const* extensions;
    uint32_t count, api;
};
struct Config {
    uint32_t flags, render[2], output[2];
};
struct Frame {
    uint32_t render[2], output[2];
    float jitter[2], vectors[2], exposure;
    uint32_t reset, slot;
};
struct Message {
    char text[512]{};
};
// The patched SDK has four private descriptor/constant sets. A submission can
// still hold them while the next frame is being recorded. Reserve overflow
// space once on the recording thread, not in the queue submission path.
struct Overflow {
    static constexpr uint32_t count = 8;
    static constexpr VkDeviceSize slice = 64 * 1024;
    VkDevice device{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped{};
    VkDescriptorPool pools[count]{};
    ~Overflow() {
        for (auto pool : pools)
            if (pool)
                vkDestroyDescriptorPool(device, pool, nullptr);
        if (mapped)
            vkUnmapMemory(device, memory);
        if (buffer)
            vkDestroyBuffer(device, buffer, nullptr);
        if (memory)
            vkFreeMemory(device, memory, nullptr);
    }
    bool init(const DeviceArgs& args) {
        device = args.device;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = count * slice;
        info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        if (vkCreateBuffer(device, &info, nullptr, &buffer) != VK_SUCCESS)
            return false;
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buffer, &req);
        VkPhysicalDeviceMemoryProperties props;
        vkGetPhysicalDeviceMemoryProperties(args.physical, &props);
        constexpr auto flags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = req.size;
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if (!(req.memoryTypeBits & (1u << i)) || (props.memoryTypes[i].propertyFlags & flags) != flags)
                continue;
            alloc.memoryTypeIndex = i;
            if (vkAllocateMemory(device, &alloc, nullptr, &memory) == VK_SUCCESS)
                break;
        }
        if (!memory || vkBindBufferMemory(device, buffer, memory, 0) != VK_SUCCESS ||
            vkMapMemory(device, memory, 0, info.size, 0, &mapped) != VK_SUCCESS)
            return false;
        const VkDescriptorPoolSize sizes[]{{VK_DESCRIPTOR_TYPE_SAMPLER, 128},
                                           {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 512},
                                           {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 512},
                                           {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128}};
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = 64;
        pool.poolSizeCount = std::size(sizes);
        pool.pPoolSizes = sizes;
        for (auto& handle : pools)
            if (vkCreateDescriptorPool(device, &pool, nullptr, &handle) != VK_SUCCESS)
                return false;
        return true;
    }
    bool acquire(uint32_t i, Slot& slot) {
        if (i >= count || vkResetDescriptorPool(device, pools[i], 0) != VK_SUCCESS)
            return false;
        slot.pool = pools[i];
        slot.buffer = buffer;
        slot.offset = i * slice;
        slot.mapped = static_cast<uint8_t*>(mapped) + slot.offset;
        slot.size = slice;
        return true;
    }
};

struct Four {
    void* library = nullptr;
    uint32_t (*version)() = nullptr;
    uint32_t (*probe)(const DeviceArgs*, Message*) = nullptr;
    int (*create)(const DeviceArgs*, const char*, const Config*, void**, Message*) = nullptr;
    int (*dispatch)(void*, VkCommandBuffer, const View*, const Frame*, Message*) = nullptr;
    void (*destroy)(void*) = nullptr;
    ~Four() {
        if (library)
            dlclose(library);
    }
    bool open(const std::string& path) {
        if (path.empty() || path.front() != '/' || !(library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL)))
            return false;
        version = reinterpret_cast<decltype(version)>(dlsym(library, "larp_fsr4_version"));
        probe = reinterpret_cast<decltype(probe)>(dlsym(library, "larp_fsr4_probe"));
        create = reinterpret_cast<decltype(create)>(dlsym(library, "larp_fsr4_create"));
        dispatch = reinterpret_cast<decltype(dispatch)>(dlsym(library, "larp_fsr4_dispatch"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(library, "larp_fsr4_destroy"));
        return version && version() == 2 && probe && create && dispatch && destroy;
    }
};
} // namespace

struct FsrContext {
    Config config{};
    uint32_t max_width = 0, max_height = 0;
    std::shared_ptr<Four> api;
    void* sdk = nullptr;
    void* model = nullptr;
    bool use_model = false, first = true;
    vendor_sr::Surfaces surfaces{};
    std::unique_ptr<vendor_sr::Conversion> conversion;
    std::shared_ptr<vendor_sr::Session> external;
    uint32_t provider = 0;
    uint64_t external_dispatches = 0;
    bool external_failed = false, can_fallback = true;
    // Each SDK-owned slot has independent descriptor sets and a uniform-buffer
    // slice.
    static constexpr uint32_t sdk_slots = 4;
    Overflow overflow;
    std::array<std::weak_ptr<void>, sdk_slots + Overflow::count> slots;
    ~FsrContext() {
        if (model)
            api->destroy(model);
        if (sdk)
            larp_fsr_release(sdk);
    }
};
struct FsrDevice {
    DeviceArgs args{};
    VkPhysicalDeviceFeatures2 features{};
    VkPhysicalDeviceVulkan12Features v12{};
    VkPhysicalDeviceVulkan13Features v13{};
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR deriv{};
    VkPhysicalDeviceDescriptorBufferFeaturesEXT db{};
    std::array<const char*, 2> ext{};
    std::shared_ptr<Four> api;
    std::string assets;
    uint32_t provider = 0, quality = 103;
    VkQueue queue{};
    std::mutex* submit = nullptr;
    std::unordered_map<uint64_t, std::shared_ptr<FsrContext>> contexts;
};
std::shared_ptr<FsrDevice> fsr_device(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                                      const VkDeviceCreateInfo& ci, const std::string& library,
                                      const std::string& assets) {
    if (!larp_fsr_create || !larp_fsr_release || !larp_fsr_eval) {
        std::fprintf(stderr, "vkx: FSR 3.1 SDK not linked. Set Upscaler to Off.\n");
        return {};
    }
    auto d = std::make_shared<FsrDevice>();
    // Copy only the enabled feature nodes consumed by the sidecar.
    for (auto p = static_cast<const VkBaseInStructure*>(ci.pNext); p; p = p->pNext) {
        switch (p->sType) {
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2:
            d->features = *reinterpret_cast<const VkPhysicalDeviceFeatures2*>(p);
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
            d->v12 = *reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(p);
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
            d->v13 = *reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(p);
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR:
            d->deriv = *reinterpret_cast<const VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR*>(p);
            break;
        case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT:
            d->db = *reinterpret_cast<const VkPhysicalDeviceDescriptorBufferFeaturesEXT*>(p);
            break;
        default:
            break;
        }
    }
    if (!d->features.features.shaderStorageImageExtendedFormats ||
        !d->features.features.shaderStorageImageWriteWithoutFormat) {
        std::fprintf(stderr, "vkx: FSR needs extended and formatless storage image writes\n");
        return {};
    }
    uint32_t count = 0;
    for (const char* name : {VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME})
        for (uint32_t i = 0; i < ci.enabledExtensionCount; ++i)
            if (!std::strcmp(ci.ppEnabledExtensionNames[i], name)) {
                d->ext[count++] = name;
                break;
            }
    d->features.pNext = &d->v12;
    d->v12.pNext = &d->v13;
    d->v13.pNext = d->deriv.sType ? &d->deriv : nullptr;
    d->deriv.pNext = d->db.sType ? &d->db : nullptr;
    d->db.pNext = nullptr;
    d->args = {instance,     physical,      device, vkGetInstanceProcAddr, vkGetDeviceProcAddr,
               &d->features, d->ext.data(), count,  VK_API_VERSION_1_3};
    if (!library.empty()) {
        auto api = std::make_shared<Four>();
        Message msg;
        if (api->open(library) && api->probe(&d->args, &msg)) {
            d->api = std::move(api);
            d->assets = assets;
            std::fprintf(stderr, "vkx: FSR 4 probe: %.511s\n", msg.text);
        } else
            std::fprintf(stderr, "vkx: FSR 4 unavailable, using FSR 3.1: %.511s\n",
                         msg.text[0] ? msg.text : "sidecar missing or incompatible");
    }
    return d;
}
void fsr_set_external(FsrDevice& d, uint32_t provider, float scale, const std::string& folder,
                      VkQueue queue, std::mutex& submit) {
    d.provider = provider;
    d.quality = scale >= .94f ? 106 : scale >= .8f ? 104 : scale >= .63f ? 103 :
                scale >= .55f ? 102 : scale >= .42f ? 101 : 100;
    d.assets = folder;
    d.queue = queue;
    d.submit = &submit;
}
bool fsr_uses_model(const FsrContext& c) { return c.use_model; }
bool fsr_has_external(const FsrContext& c) { return bool(c.external) && !c.external_failed; }
uint64_t fsr_external_dispatches(const FsrContext& c) { return c.external_dispatches; }
void fsr_forget(FsrDevice& d, uint64_t id) { d.contexts.erase(id); }
std::shared_ptr<FsrContext> fsr_prepare(FsrDevice& d, const DlssEvaluateDesc& op) {
    const uint32_t rw = op.render_width, rh = op.render_height, ow = op.output_width, oh = op.output_height;
    if (rw < 2 || rh < 2 || rw > ow || rh > oh || ow > 16384 || oh > 16384)
        return {};
    const uint32_t flags = uint32_t(op.hdr) | (uint32_t(!op.low_res_mv) << 1) | (uint32_t(op.mv_jittered) << 2) |
                           (uint32_t(op.inverted_depth) << 3) | (uint32_t(op.infinite_depth) << 4) |
                           (uint32_t(op.auto_exposure) << 5);
    const Config cfg{flags, {rw, rh}, {ow, oh}};
    // make_res uses the held VkImage format (except an sRGB output's
    // linear storage view). Never infer transfer compatibility from the view.
    vendor_sr::Surfaces surfaces{};
    if (d.provider && op.low_res_mv) {
        auto surface = [](const Image* img, VkImageUsageFlags relevant) -> vendor_sr::Surface {
            return img ? vendor_sr::Surface{img->format, img->usage & relevant} : vendor_sr::Surface{};
        };
        constexpr auto in = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        constexpr auto out = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        surfaces = {surface(op.color, in), surface(op.depth, in), surface(op.motion_vectors, in), surface(op.output, out)};
    }
    // The FSR 4 sidecar accepts RGB9E5 as input only. RADV can keep this
    // format for output UAVs, unlike devices that widen them at creation.
    if (d.api && op.output && op.output->format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
        surfaces.output = {op.output->format, op.output->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    auto& current = d.contexts[op.ctx_id];
    // The FSR 4 sidecar needs a fixed active rectangle. Allocate the 3.1
    // fallback for the full advertised range so DRS doesn't recreate the model.
    if (current && current->config.flags == flags && current->config.output[0] == ow &&
        current->config.output[1] == oh && rw <= current->max_width && rh <= current->max_height &&
        current->surfaces == surfaces)
        return current;
    auto c = std::make_shared<FsrContext>();
    c->surfaces = surfaces;
    c->config = cfg;
    c->max_width = std::clamp(op.max_render_width, rw, ow);
    c->max_height = std::clamp(op.max_render_height, rh, oh);
    if (!c->overflow.init(d.args)) {
        std::fprintf(stderr, "vkx: FSR uniform or descriptor reserve unavailable\n");
        return {};
    }
    app::FfxCreateContextDescUpscale init{};
    init.header.type = app::kFfxDescTypeUpscaleCreate;
    init.flags = flags | (1u << 6); // FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION
    init.max_render_width = c->max_width;
    init.max_render_height = c->max_height;
    init.max_upscale_width = ow;
    init.max_upscale_height = oh;
    // Create the fallback on the recording thread, never during queue submission.
    const auto rc = larp_fsr_create(d.args.physical, d.args.device, d.args.gdpa, init, &c->sdk);
    if (rc || !c->sdk) {
        std::fprintf(stderr, "vkx: FSR 3.1 create failed: %u\n", rc);
        return {};
    }
    if (d.provider && op.low_res_mv) {
        vendor_sr::Config config{{c->max_width, c->max_height}, {ow, oh}, op.inverted_depth, op.hdr, op.mv_jittered};
        std::string why;
        c->provider = d.provider;
        c->can_fallback = surfaces.supports_fsr(d.args.physical);
        auto conversion = std::make_unique<vendor_sr::Conversion>();
        if (conversion->prepare(d.args.physical, d.args.device, config, surfaces, d.provider == 5, why)) {
            if (d.provider == 5)
                c->external = vendor_sr::intel_session(d.args.instance, d.args.physical, d.args.device,
                                                        d.queue, *d.submit, config, d.quality, why);
            else if (d.provider == 6)
                c->external = vendor_sr::open_m(d.assets, d.args.physical, d.args.device, config, why);
        }
        if (c->external)
            c->conversion = std::move(conversion);
        else {
            std::fprintf(stderr, "vkx: external SR unavailable (formats %d/%d/%d/%d usage %x/%x/%x/%x), %s: %.256s\n",
                         surfaces.color.format, surfaces.depth.format, surfaces.motion.format, surfaces.output.format,
                         surfaces.color.usage, surfaces.depth.usage, surfaces.motion.usage, surfaces.output.usage,
                         c->can_fallback ? "using FSR 3.1" : "incompatible FSR views", why.c_str());
            if (!c->can_fallback) return {};
        }
    }
    if (d.api && !(ow % 8 || oh % 8)) {
        c->api = d.api;
        Message msg;
        c->use_model = !c->api->create(&d.args, d.assets.c_str(), &cfg, &c->model, &msg) && c->model;
        if (!c->use_model) {
            std::fprintf(stderr, "vkx: FSR 4 create failed, using FSR 3.1: %.511s\n", msg.text);
        } else if (surfaces.output.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
            auto conversion = std::make_unique<vendor_sr::Conversion>();
            if (conversion->prepare_output(d.args.physical, d.args.device, {ow, oh}, surfaces.output)) {
                c->conversion = std::move(conversion);
            } else {
                c->use_model = false;
                std::fprintf(stderr, "vkx: FSR 4 RGB9E5 conversion unavailable, using FSR 3.1\n");
            }
        }
    }
    const char* provider = c->external ? (c->provider == 5 ? "XeSS" : "preset M")
                                       : (c->use_model ? "FSR 4" : "FSR 3.1");
    std::fprintf(stderr, "vkx: %s context %ux%u -> %ux%u flags=0x%x\n", provider, rw, rh, ow, oh, flags);
    current = c;
    return c;
}

std::shared_ptr<void> fsr_record(const std::shared_ptr<FsrContext>& ctx, VkCommandBuffer cmd,
                                 const DlssEvaluateDesc& op, const DlssSrEvalParams& p, bool& four, bool* external) {
    if (external) *external = false;
    auto& c = *ctx;
    uint32_t index = 0;
    while (index < c.slots.size() && !c.slots[index].expired())
        ++index;
    if (index == c.slots.size()) {
        std::fprintf(stderr, "vkx: FSR: all SDK slots are still in flight\n");
        return {};
    }
    auto eval = p;
    eval.reset |= c.first;
    auto external_record = [&] {
        std::string why;
        if (!c.external->record(cmd, eval, why)) {
            c.external_failed = true;
            c.first = true;
            std::fprintf(stderr, "vkx: %s: %.256s\n", c.can_fallback ? "switching to FSR 3.1" :
                         "external SR failed and FSR views are incompatible", why.c_str());
            return false;
        }
        if (external) *external = true;
        if (++c.external_dispatches == 1)
            std::fprintf(stderr, "vkx: %s dispatched (color=%d output=%d)\n",
                         c.provider == 5 ? "XeSS" : "preset M", p.color.format, p.output.format);
        c.first = false;
        return true;
    };
    // Preset M manages its own barriers from GENERAL. XeSS needs read-only
    // input layouts, so it records inside the same bracket as FidelityFX.
    four = false;
    if (fsr_has_external(c) && !c.conversion->accepts(p)) {
        std::fprintf(stderr, "vkx: external SR resource or rectangle does not match the prepared context\n");
        return {};
    }
    if (c.provider == 6 && fsr_has_external(c) && external_record()) return ctx;
    const bool use_xe = c.provider == 5 && fsr_has_external(c);
    if (!use_xe && !c.can_fallback) return {};
    const DlssImageResource* input[] = {&eval.color, &eval.depth, &eval.motion_vectors, &eval.exposure,
                                        &eval.bias_current_color_mask, nullptr, &eval.output};
    for (unsigned i = 0; i < 7; ++i) {
        if (!input[i] || !input[i]->image) {
            if (i < 3 || i == 6) return {};
            continue;
        }
        if (!input[i]->view) return {};
        for (unsigned j = 0; j < i; ++j)
            if (input[j] && input[j]->image == input[i]->image) return {};
    }
    // Capture the choice before dispatch: if the model fails this frame,
    // the 3.1 fallback writes the same temporary output and still needs the blit.
    const bool convert = use_xe || (c.use_model && c.conversion);
    if (convert) c.conversion->begin(cmd, eval);
    View views[7]{};
    VkImageMemoryBarrier2 barriers[7]{};
    unsigned n = 0;
    for (unsigned i = 0; i < 7; ++i) {
        if (!input[i] || !input[i]->image) continue;
        const auto& r = *input[i];
        views[i] = {r.image, r.view, r.format, r.width, r.height};
        auto& b = barriers[n++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = i == 6 ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = i == 6 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = r.image;
        b.subresourceRange = r.subresource_range;
        if (r.barrier_aspect_mask)
            b.subresourceRange.aspectMask = r.barrier_aspect_mask;
    }
    // History and scratch resources are internal to the SDK and reused in q0
    // order.
    VkMemoryBarrier2 history{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    history.srcStageMask = history.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    history.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    history.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &history;
    dep.imageMemoryBarrierCount = n;
    dep.pImageMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(cmd, &dep);
    const bool intel = use_xe && external_record();
    if (!intel && !c.can_fallback) return {};
    if (!intel && c.use_model && (op.render_width != c.config.render[0] || op.render_height != c.config.render[1])) {
        std::fprintf(stderr, "vkx: active render size changed, resetting to FSR 3.1\n");
        c.use_model = false;
        c.first = true;
    }
    if (!intel && c.use_model) {
        const Frame frame{{op.render_width, op.render_height},
                          {op.output_width, op.output_height},
                          {op.jitter_x, op.jitter_y},
                          {op.mv_scale_x, op.mv_scale_y},
                          op.pre_exposure,
                          uint32_t(op.reset || c.first),
                          index};
        Message msg;
        four = !c.api->dispatch(c.model, cmd, views, &frame, &msg);
        if (!four) {
            std::fprintf(stderr, "vkx: FSR 4 dispatch failed, resetting to FSR 3.1: %.511s\n", msg.text);
            c.use_model = false;
            c.first = true;
        }
    }
    if (!four && !intel) {
        app::FfxDispatchDescUpscale f{};
        f.header.type = app::kFfxDescTypeUpscaleDispatch;
        f.jitter_x = op.jitter_x;
        f.jitter_y = op.jitter_y;
        f.mv_scale_x = op.mv_scale_x;
        f.mv_scale_y = op.mv_scale_y;
        f.render_width = op.render_width;
        f.render_height = op.render_height;
        f.upscale_width = op.output_width;
        f.upscale_height = op.output_height;
        f.enable_sharpening = op.enable_sharpening;
        f.sharpness = op.sharpness;
        f.pre_exposure = op.pre_exposure;
        f.frame_time_delta = op.frame_time_delta_ms;
        f.reset = op.reset || c.first;
        f.camera_near = op.camera_near;
        f.camera_far = op.camera_far;
        f.camera_fov_y = op.camera_fov_y;
        f.view_space_to_meters = op.view_space_to_meters;
        Slot slot{};
        slot.index = index;
        if (index >= FsrContext::sdk_slots && !c.overflow.acquire(index - FsrContext::sdk_slots, slot))
            return {};
        const auto rc = larp_fsr_eval(c.sdk, cmd, views, f, slot);
        if (rc) {
            std::fprintf(stderr, "vkx: FSR 3.1 dispatch failed: %u\n", rc);
            return {};
        }
    }
    if (c.first)
        std::fprintf(stderr, "vkx: FSR %s dispatched\n", four ? "4" : "3.1");
    c.first = false;
    for (unsigned i = 0; i < n; ++i) {
        auto& b = barriers[i];
        std::swap(b.oldLayout, b.newLayout);
        std::swap(b.srcStageMask, b.dstStageMask);
        std::swap(b.srcAccessMask, b.dstAccessMask);
    }
    vkCmdPipelineBarrier2(cmd, &dep);
    if (convert) c.conversion->finish(cmd, p);
    // External providers do not consume an FFX descriptor slot. A shared
    // reference alone keeps the SDK and conversion images alive until retire.
    if (intel) return ctx;
    struct Lease {
        std::shared_ptr<FsrContext> owner;
    };
    auto lease = std::make_shared<Lease>(Lease{ctx});
    c.slots[index] = lease;
    return lease;
}
} // namespace host::gfx
