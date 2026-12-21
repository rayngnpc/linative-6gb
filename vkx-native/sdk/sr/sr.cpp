#include "backend/vk/ffx_vk.h"
#include "upscalers/fsr3/include/ffx_fsr3upscaler.h"
#include "upscalers/fsr3/internal/ffx_fsr3upscaler_shaderblobs.h"
#include "upscalers/include/ffx_upscale.h"
#include "recording.h"
#include <memory>
#include <mutex>

static_assert(FFX_FSR3UPSCALER_VERSION_MAJOR == 3 && FFX_FSR3UPSCALER_VERSION_MINOR == 1 &&
              FFX_FSR3UPSCALER_VERSION_PATCH == 6);
static_assert(sizeof(ffxCreateContextDescUpscale) == 48 && sizeof(ffxDispatchDescUpscale) == 432);
static_assert(offsetof(ffxDispatchDescUpscale, jitterOffset) == 0x168 &&
              offsetof(ffxDispatchDescUpscale, reset) == 0x198);
static_assert(FFX_MAX_QUEUED_FRAMES == 4); // the first four leases use backend-owned storage

struct Image {
    VkImage image;
    VkImageView view;
    VkFormat format;
    uint32_t width, height;
};
static_assert(sizeof(Image) == 32);
static thread_local const Image* recording;
VkImageView larpFsrBorrowedView(VkImage image) {
    if (recording)
        for (int i = 0; i < 7; ++i)
            if (image == recording[i].image)
                return recording[i].view;
    return VK_NULL_HANDLE;
}

struct Context {
    VkDeviceContext device{};
    FfxInterface api{};
    std::unique_ptr<void, decltype(&free)> scratch{nullptr, &free};
    alignas(8) FfxFsr3UpscalerContext core{};
    FfxResourceInternal shared[3]{};
    bool active = false;
    ~Context() {
        if (active) {
            for (auto r : shared)
                if (r.internalIndex)
                    api.fpDestroyResource(&api, r, 0);
            ffxFsr3UpscalerContextDestroy(&core);
        }
    }
};

// Track when it is safe to unwind a context whose pipeline/resource creation failed.
static thread_local Context* creating;
static thread_local decltype(FfxInterface::fpCreateBackendContext) createBackend;
static FfxErrorCode trackBackend(FfxInterface* i, FfxEffect effect, FfxEffectBindlessConfig* config,
                                 uint32_t* id) {
    auto result = createBackend(i, effect, config, id);
    creating->active = result == FFX_OK;
    return result;
}
extern "C" uint32_t larp_fsr_create(VkPhysicalDevice p, VkDevice d, PFN_vkGetDeviceProcAddr gdpa,
                                    const ffxCreateContextDescUpscale& desc, Context** out) {
    *out = nullptr;
    static std::mutex lock; // the AMD core fills a static Lanczos LUT during creation
    std::lock_guard guard(lock);
    // Rust owns even a partially initialized context. No implicit unwind
    // through ~Context on a failed intermediate SDK call.
    Context* c = *out = new (std::nothrow) Context();
    if (!c)
        return FFX_ERROR_OUT_OF_MEMORY;
    c->device = {d, p, gdpa};
    size_t bytes = ffxGetScratchMemorySizeVK(p, 1);
    c->scratch.reset(calloc(1, bytes));
    if (!c->scratch)
        return FFX_ERROR_OUT_OF_MEMORY;
    auto result = ffxGetInterfaceVK(&c->api, &c->device, c->scratch.get(), bytes, 1);
    if (result != FFX_OK)
        return result;
    FfxFsr3UpscalerContextDescription init{};
    init.maxRenderSize = desc.maxRenderSize;
    init.maxUpscaleSize = desc.maxUpscaleSize;
    init.flags = desc.flags & 0x7f; // HDR, display/jittered MV, depth, exposure, dynamic resolution
    init.backendInterface = c->api;
    createBackend = c->api.fpCreateBackendContext;
    creating = c;
    init.backendInterface.fpCreateBackendContext = trackBackend;
    result = ffxFsr3UpscalerContextCreate(&c->core, &init);
    creating = nullptr;
    if (result != FFX_OK)
        return result;
    FfxFsr3UpscalerSharedResourceDescriptions shared{};
    FFX_VALIDATE(ffxFsr3UpscalerGetSharedResourceDescriptions(&c->core, &shared));
    int i = 0;
    for (auto* desc :
         {&shared.dilatedDepth, &shared.dilatedMotionVectors, &shared.reconstructedPrevNearestDepth}) {
        FFX_VALIDATE(c->api.fpCreateResource(&c->api, desc, 0, &c->shared[i++]));
    }
    return FFX_OK;
}
extern "C" void larp_fsr_release(Context* c) { delete c; }
extern "C" uint32_t larp_fsr_eval(Context& c, VkCommandBuffer cmd, const Image (&images)[7],
                                  const ffxDispatchDescUpscale& in, const FsrSlot& slot) {
    FfxFsr3UpscalerDispatchDescription f{};
    f.commandList = ffxGetCommandListVK(cmd);
    FfxApiResource* resources[] = {&f.color,    &f.depth,    &f.motionVectors,
                                   &f.exposure, &f.reactive, &f.transparencyAndComposition,
                                   &f.output};
    for (int i = 0; i < 7; ++i) {
        auto& image = images[i];
        if (!image.image)
            continue;
        auto& r = *resources[i];
        r.resource = image.image;
        r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
        r.description.format = ffxGetSurfaceFormatVK(image.format);
        if (r.description.format == FFX_API_SURFACE_FORMAT_UNKNOWN)
            return FFX_ERROR_INVALID_ARGUMENT;
        r.description.width = image.width;
        r.description.height = image.height;
        r.description.depth = r.description.mipCount = 1;
        r.description.usage = i == 6 ? FFX_API_RESOURCE_USAGE_UAV : FFX_API_RESOURCE_USAGE_READ_ONLY;
        r.state = i == 6 ? FFX_API_RESOURCE_STATE_UNORDERED_ACCESS : FFX_API_RESOURCE_STATE_COMPUTE_READ;
    }
    f.dilatedDepth = c.api.fpGetResource(&c.api, c.shared[0]);
    f.dilatedMotionVectors = c.api.fpGetResource(&c.api, c.shared[1]);
    f.reconstructedPrevNearestDepth = c.api.fpGetResource(&c.api, c.shared[2]);
    f.jitterOffset = in.jitterOffset;
    f.motionVectorScale = in.motionVectorScale;
    f.renderSize = in.renderSize;
    f.upscaleSize = in.upscaleSize;
    f.enableSharpening = in.enableSharpening;
    f.sharpness = in.sharpness;
    f.frameTimeDelta = in.frameTimeDelta;
    f.preExposure = in.preExposure;
    f.reset = in.reset;
    f.cameraNear = in.cameraNear;
    f.cameraFar = in.cameraFar;
    f.cameraFovAngleVertical = in.cameraFovAngleVertical;
    f.viewSpaceToMetersFactor = in.viewSpaceToMetersFactor;
    static_assert(FFX_UPSCALE_FLAG_DRAW_DEBUG_VIEW == 1);
    f.flags = in.flags; // translated to core flags by sdk_dispatch_flags
    FsrRecording frame{slot};
    fsrRecording = &frame;
    recording = images;
    auto result = ffxFsr3UpscalerContextDispatch(&c.core, &f);
    recording = nullptr;
    fsrRecording = nullptr;
    return result;
}
extern "C" uint32_t larp_fsr_memory(Context& c, FfxApiEffectMemoryUsage* out) {
    return ffxFsr3UpscalerContextGetGpuMemoryUsage(&c.core, out);
}
