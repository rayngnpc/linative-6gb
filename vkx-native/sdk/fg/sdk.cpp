// Compute-only GPUOpen frame generation, isolated from the SR SDK symbols.
#include "gfx/ngx_dlss.h"
using host::gfx::DlssFgEvalParams;

#include "backend/vk/ffx_vk.h"
#include "framegeneration/fsr3/include/ffx_frameinterpolation.h"
#include "framegeneration/fsr3/include/ffx_opticalflow.h"
#include "recording.h"
#include <cstdio>
#include <memory>
void vkx_fg_begin_slot(FfxInterface *, uint32_t);
namespace {
struct Backend {
    VkDeviceContext dev{};
    FfxInterface api{};
    std::unique_ptr<void, decltype(&free)> scratch{nullptr, free};
    static inline thread_local FfxGetDeviceCapabilitiesFunc query{};
    static FfxErrorCode caps(FfxInterface *i, FfxDeviceCapabilities *c) {
        auto e = query(i, c);
        if (e == FFX_OK) {
            c->fp16Supported = false;
            c->waveLaneCountMax = c->waveLaneCountMin;
        }
        return e;
    }
    FfxErrorCode init(VkPhysicalDevice p, VkDevice d) {
        dev = {d, p, vkGetDeviceProcAddr};
        auto size = ffxGetScratchMemorySizeVK(p, 1);
        scratch.reset(calloc(1, size));
        if (!scratch)
            return FFX_ERROR_OUT_OF_MEMORY;
        auto rc = ffxGetInterfaceVK(&api, &dev, scratch.get(), size, 1);
        if (rc == FFX_OK) {
            query = api.fpGetDeviceCapabilities;
            api.fpGetDeviceCapabilities = caps;
        }
        return rc;
    }
};
struct Generator {
    Backend shared, flow, fi;
    FfxOpticalflowContext of{};
    FfxFrameInterpolationContext interpolation{};
    FfxResourceInternal img[5]{};
    uint32_t id{};
    bool shared_live = false, flow_live = false, fi_live = false;
    ~Generator() {
        if (fi_live)
            ffxFrameInterpolationContextDestroy(&interpolation);
        if (flow_live)
            ffxOpticalflowContextDestroy(&of);
        if (shared_live) {
            for (auto x : img)
                if (x.internalIndex)
                    shared.api.fpDestroyResource(&shared.api, x, id);
            shared.api.fpDestroyBackendContext(&shared.api, id);
        }
    }
};
#define TRY(x)                                                                                                         \
    do {                                                                                                               \
        auto rc = (x);                                                                                                 \
        if (rc != FFX_OK) {                                                                                            \
            fprintf(stderr, "FG error %d %x: %s\n", __LINE__, unsigned(rc), #x);                                       \
            return unsigned(rc);                                                                                       \
        }                                                                                                              \
    } while (0)
} // namespace
extern "C" unsigned vkx_ffx_create(VkPhysicalDevice p, VkDevice d, uint32_t rw, uint32_t rh, uint32_t w, uint32_t h,
                                   VkFormat fmt, void **out) {
    auto g = std::make_unique<Generator>();
    TRY(g->shared.init(p, d));
    TRY(g->flow.init(p, d));
    TRY(g->fi.init(p, d));
    auto &a = g->shared.api;
    TRY(a.fpCreateBackendContext(&a, FFX_EFFECT_SHAREDAPIBACKEND, nullptr, &g->id));
    g->shared_live = true;
    FfxOpticalflowContextDescription of{};
    of.backendInterface = g->flow.api;
    of.resolution = {w, h};
    TRY(ffxOpticalflowContextCreate(&g->of, &of));
    g->flow_live = true;
    FfxFrameInterpolationContextDescription fi{};
    fi.backendInterface = g->fi.api;
    fi.maxRenderSize = {rw, rh};
    fi.displaySize = {w, h};
    fi.flags = FFX_FRAMEINTERPOLATION_ENABLE_DEPTH_INVERTED;
    if (fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32)
        fi.flags |= FFX_FRAMEINTERPOLATION_ENABLE_HDR_COLOR_INPUT;
    fi.backBufferFormat = fi.previousInterpolationSourceFormat =
        static_cast<FfxApiSurfaceFormat>(ffxGetSurfaceFormatVK(fmt));
    TRY(ffxFrameInterpolationContextCreate(&g->interpolation, &fi));
    g->fi_live = true;
    FfxOpticalflowSharedResourceDescriptions o{};
    FfxFrameInterpolationSharedResourceDescriptions f{};
    TRY(ffxOpticalflowGetSharedResourceDescriptions(&g->of, &o));
    TRY(ffxFrameInterpolationGetSharedResourceDescriptions(&g->interpolation, &f));
    int n = 0;
    for (auto *desc : {&o.opticalFlowVector, &o.opticalFlowSCD, &f.dilatedDepth, &f.dilatedMotionVectors,
                       &f.reconstructedPrevNearestDepth}) {
        TRY(a.fpCreateResource(&a, desc, g->id, &g->img[n++]));
    }
    *out = g.release();
    return 0;
}
extern "C" void vkx_ffx_destroy(void *ptr) { delete static_cast<Generator *>(ptr); }
extern "C" unsigned vkx_ffx_record(void *ptr, VkCommandBuffer cmd, const DlssFgEvalParams *input, uint32_t index,
                                   bool reset, float ms, float meters) {
    const auto &p = *input;
    const auto rw = p.depth_subrect_w, rh = p.depth_subrect_h, w = p.backbuffer.width, h = p.backbuffer.height;
    const auto frame = p.backbuffer_frame_id;
    auto &g = *static_cast<Generator *>(ptr);
    auto &a = g.shared.api;
    auto get = [&](int i) { return a.fpGetResource(&a, g.img[i]); };
    auto image = [](VkImage img, VkFormat fmt, uint32_t width, uint32_t height, bool write = false) {
        FfxApiResource r{};
        r.resource = img;
        r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
        r.description.format = ffxGetSurfaceFormatVK(fmt);
        r.description.width = width;
        r.description.height = height;
        r.description.depth = r.description.mipCount = 1;
        r.description.usage = write ? FFX_API_RESOURCE_USAGE_UAV : FFX_API_RESOURCE_USAGE_READ_ONLY;
        r.state = write ? FFX_API_RESOURCE_STATE_UNORDERED_ACCESS : FFX_API_RESOURCE_STATE_COMPUTE_READ;
        return r;
    };
    static_assert(FFX_MAX_QUEUED_FRAMES == 4);
    vkx_fg_begin_slot(&g.fi.api, index);
    vkx_fg_begin_slot(&g.flow.api, index);
    FsrSlot slot{index};
    FsrRecording first{slot}, second{slot};
    struct Restore {
        ~Restore() { fsrRecording = nullptr; }
    } restore;
    FfxFrameInterpolationPrepareDescription prep{};
    prep.commandList = ffxGetCommandListVK(cmd);
    prep.frameID = frame;
    prep.renderSize = {rw, rh};
    prep.motionVectorScale = {p.mv_scale_x, p.mv_scale_y};
    prep.jitterOffset = {p.jitter_offset_x, p.jitter_offset_y};
    prep.frameTimeDelta = ms;
    prep.cameraNear = p.camera_far;
    prep.cameraFar = p.camera_near;
    prep.viewSpaceToMetersFactor = meters;
    prep.cameraFovAngleVertical = p.camera_fov;
    prep.depth = image(p.depth.image, p.depth.format, p.depth.width, p.depth.height);
    if (p.depth.format != VK_FORMAT_R32_SFLOAT)
        prep.depth.description.usage = FFX_API_RESOURCE_USAGE_DEPTHTARGET;
    if (p.depth.format == VK_FORMAT_D32_SFLOAT_S8_UINT)
        prep.depth.description.usage |= FFX_API_RESOURCE_USAGE_STENCILTARGET;
    prep.motionVectors =
        image(p.motion_vectors.image, p.motion_vectors.format, p.motion_vectors.width, p.motion_vectors.height);
    prep.dilatedDepth = get(2);
    prep.dilatedMotionVectors = get(3);
    prep.reconstructedPrevDepth = get(4);
    fsrRecording = &first;
    TRY(ffxFrameInterpolationPrepare(&g.interpolation, &prep));
    FfxOpticalflowDispatchDescription of{};
    of.commandList = prep.commandList;
    of.reset = reset;
    auto color = image(p.backbuffer.image, p.backbuffer.format, w, h);
    of.color = p.hudless.valid() ? image(p.hudless.image, p.hudless.format, w, h) : color;
    of.opticalFlowVector = get(0);
    of.opticalFlowSCD = get(1);
    of.backbufferTransferFunction =
        p.color_buffers_hdr ? FFX_API_BACKBUFFER_TRANSFER_FUNCTION_PQ : FFX_API_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
    of.minMaxLuminance = {0, p.color_buffers_hdr ? 1000.f : 100.f};
    fsrRecording = &second;
    TRY(ffxOpticalflowContextDispatch(&g.of, &of));
    FfxFrameInterpolationDispatchDescription fi{};
    fi.commandList = prep.commandList;
    fi.displaySize = {w, h};
    fi.renderSize = prep.renderSize;
    fi.currentBackBuffer = color;
    if (p.hudless.valid())
        fi.currentBackBuffer_HUDLess = of.color;
    fi.output = image(p.output_interpolated.image, p.output_interpolated.format, w, h, true);
    fi.interpolationRect = {0, 0, int(w), int(h)};
    fi.opticalFlowVector = get(0);
    fi.opticalFlowSceneChangeDetection = get(1);
    fi.opticalFlowBlockSize = 8;
    fi.opticalFlowScale = {1.f / w, 1.f / h};
    fi.reset = reset;
    fi.frameID = frame;
    fi.cameraNear = prep.cameraNear;
    fi.cameraFar = prep.cameraFar;
    fi.viewSpaceToMetersFactor = meters;
    fi.cameraFovAngleVertical = prep.cameraFovAngleVertical;
    fi.frameTimeDelta = prep.frameTimeDelta;
    fi.dilatedDepth = get(2);
    fi.dilatedMotionVectors = get(3);
    fi.reconstructedPrevDepth = get(4);
    fi.backBufferTransferFunction = static_cast<FfxApiBackbufferTransferFunction>(of.backbufferTransferFunction);
    fi.minMaxLuminance[1] = of.minMaxLuminance.y;
    fsrRecording = &first;
    TRY(ffxFrameInterpolationDispatch(&g.interpolation, &fi));
    return 0;
}
