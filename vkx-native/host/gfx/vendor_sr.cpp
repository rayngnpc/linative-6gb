#include "gfx/vendor_sr.h"
#include "gfx/sdk_vulkan.h"
#include <cmath>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>

namespace host::gfx::vendor_sr {
namespace {
bool valid(Config c) {
    return c.capacity.width && c.capacity.height && c.capacity.width <= c.output.width &&
           c.capacity.height <= c.output.height && c.output.width <= 16384 && c.output.height <= 16384;
}
bool fits(const DlssImageResource& r, Size s, uint32_t x, uint32_t y) {
    return r.valid() && x <= r.width && y <= r.height && s.width <= r.width - x && s.height <= r.height - y &&
           !r.subresource_range.baseMipLevel && !r.subresource_range.baseArrayLayer &&
           r.subresource_range.levelCount == 1 && r.subresource_range.layerCount == 1;
}
} // namespace
bool supported_color(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    // Some devices (e.g. RDNA 4) keep native RGB9E5 UAVs. Conversion::prepare
    // separately checks the actual usage and blit features in each direction.
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_UNORM:
        return true;
    default:
        return false;
    }
}
bool inputs(Config c, const DlssSrEvalParams& p, Size s) {
    return s.width && s.height && s.width <= c.capacity.width && s.height <= c.capacity.height &&
           fits(p.color, s, p.color_subrect_x, p.color_subrect_y) &&
           fits(p.depth, s, p.depth_subrect_x, p.depth_subrect_y) &&
           fits(p.motion_vectors, s, p.mv_subrect_x, p.mv_subrect_y) &&
           fits(p.output, c.output, p.output_subrect_x, p.output_subrect_y) && p.output.read_write &&
           p.color.image != p.output.image && p.depth.image != p.output.image && p.motion_vectors.image != p.output.image &&
           p.color.image != p.depth.image && p.color.image != p.motion_vectors.image &&
           p.depth.image != p.motion_vectors.image && p.color.subresource_range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
           p.output.subresource_range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
           p.motion_vectors.subresource_range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
           p.motion_vectors.format == VK_FORMAT_R16G16_SFLOAT &&
           ((p.depth.format == VK_FORMAT_R32_SFLOAT && p.depth.subresource_range.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) ||
            ((p.depth.format == VK_FORMAT_D32_SFLOAT || p.depth.format == VK_FORMAT_D32_SFLOAT_S8_UINT) &&
             p.depth.subresource_range.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT)) &&
           std::isfinite(p.jitter_offset_x) && std::isfinite(p.jitter_offset_y) &&
           std::isfinite(p.mv_scale_x) && std::isfinite(p.mv_scale_y) && p.mv_scale_x && p.mv_scale_y;
}
Size active(const DlssSrEvalParams& p) {
    return {p.render_subrect_width ? p.render_subrect_width : p.color.width,
            p.render_subrect_height ? p.render_subrect_height : p.color.height};
}
namespace {
MImage transfer(const DlssImageResource& r, uint32_t x, uint32_t y) {
    return {r.image, VK_NULL_HANDLE, r.format, r.current_layout, r.subresource_range.aspectMask, x, y};
}
class M final : public Session {
  public:
    MApi api{};
    std::shared_ptr<void> library;
    Config config{};
    void* model = nullptr;
    void* engine = nullptr;
    uint32_t flags = 0;
    bool first = true;
    float previous[2]{};
    ~M() override {
        if (engine) api.destroy(engine);
        if (model) api.release(model);
    }
    bool record(VkCommandBuffer cmd, const DlssSrEvalParams& p, std::string& why) override {
        const auto size = active(p);
        const bool resized = size.width != config.capacity.width || size.height != config.capacity.height;
        if (!cmd || !inputs(config, p, size) || size.width < 64 || size.height < 64 || (resized && !(flags & 2)) ||
            !supported_color(p.color.format) || !supported_color(p.output.format) ||
            p.color.current_layout != VK_IMAGE_LAYOUT_GENERAL || p.depth.current_layout != VK_IMAGE_LAYOUT_GENERAL ||
            p.motion_vectors.current_layout != VK_IMAGE_LAYOUT_GENERAL || p.output.current_layout != VK_IMAGE_LAYOUT_GENERAL) {
            why = "preset M: unsupported frame format, extent or motion scale";
            return false;
        }
        MFrame f{};
        f.color = transfer(p.color, p.color_subrect_x, p.color_subrect_y);
        f.depth = transfer(p.depth, p.depth_subrect_x, p.depth_subrect_y);
        f.motion = transfer(p.motion_vectors, p.mv_subrect_x, p.mv_subrect_y);
        f.output = transfer(p.output, p.output_subrect_x, p.output_subrect_y);
        f.render = size;
        f.reset = first || p.reset;
        f.inverted = config.inverted;
        f.jitter[0] = p.jitter_offset_x;
        f.jitter[1] = p.jitter_offset_y;
        f.scale[0] = p.mv_scale_x;
        f.scale[1] = p.mv_scale_y;
        if (config.jittered && !f.reset)
            for (int i = 0; i != 2; ++i)
                f.offset[i] = (f.jitter[i] - previous[i]) / f.scale[i];
        if (const char* error = api.record(engine, cmd, &f)) {
            why = error;
            first = true;
            return false;
        }
        first = false;
        previous[0] = f.jitter[0];
        previous[1] = f.jitter[1];
        return true;
    }
};
XeView view(const DlssImageResource& r) {
    return {r.view, r.image, r.subresource_range, r.format, r.width, r.height};
}
class Xe final : public Session {
  public:
    XeApi api{};
    Config config{};
    void* handle = nullptr;
    bool first = true;
    float vx = 0, vy = 0;
    ~Xe() override { if (handle) api.destroy(handle); }
    bool record(VkCommandBuffer cmd, const DlssSrEvalParams& p, std::string& why) override {
        auto size = active(p);
        if (!cmd || !inputs(config, p, size) || p.color.format != VK_FORMAT_R16G16B16A16_SFLOAT ||
            p.output.format != VK_FORMAT_R16G16B16A16_SFLOAT) {
            why = "XeSS: unsupported frame format, extent or motion scale";
            return false;
        }
        if (p.mv_scale_x != vx || p.mv_scale_y != vy) {
            int code = api.velocity(handle, p.mv_scale_x, p.mv_scale_y);
            if (code < 0) {
                why = "xessSetVelocityScale: " + std::to_string(code);
                return false;
            }
            vx = p.mv_scale_x;
            vy = p.mv_scale_y;
        }
        XeFrame f{};
        f.color = view(p.color);
        f.motion = view(p.motion_vectors);
        f.depth = view(p.depth);
        f.output = view(p.output);
        f.jitter[0] = p.jitter_offset_x;
        f.jitter[1] = p.jitter_offset_y;
        f.input = size;
        f.exposure_scale = 1.f;
        f.reset = first || p.reset;
        f.origins[0][0] = p.color_subrect_x;
        f.origins[0][1] = p.color_subrect_y;
        f.origins[1][0] = p.mv_subrect_x;
        f.origins[1][1] = p.mv_subrect_y;
        f.origins[2][0] = p.depth_subrect_x;
        f.origins[2][1] = p.depth_subrect_y;
        f.origins[5][0] = p.output_subrect_x;
        f.origins[5][1] = p.output_subrect_y;
        int code = api.execute(handle, cmd, &f);
        if (code < 0) {
            why = "xessVKExecute: " + std::to_string(code);
            first = true;
            return false;
        }
        first = false;
        return true;
    }
};
} // namespace

std::shared_ptr<Session> create_m(MApi api, const std::string& model, VkPhysicalDevice gpu, VkDevice dev, Config c,
                                  std::shared_ptr<void> library, std::string& why) {
    if (!gpu || !dev || !valid(c) || !api.version || !api.load || !api.flags || !api.release || !api.create ||
        !api.record || !api.destroy || api.version() != 1 || model.empty()) {
        why = "preset M: invalid device, dimensions or engine ABI";
        return {};
    }
    auto m = std::make_shared<M>();
    m->api = api;
    m->config = c;
    m->library = std::move(library);
    if (const char* error = api.load(gpu, dev, model.c_str(), 1, &m->model)) {
        why = error;
        return {};
    }
    if (!m->model || ((m->flags = api.flags(m->model)) & (8 | 16)) != 8) {
        why = "expected a dot2 preset M model";
        return {};
    }
    if (const char* error = api.create(m->model, gpu, dev, c.output.width, c.output.height,
                                       c.capacity.width, c.capacity.height, &m->engine)) {
        why = error;
        return {};
    }
    if (!m->engine) {
        why = "preset M: missing engine";
        return {};
    }
    return m;
}
std::shared_ptr<Session> open_m(const std::string& folder, VkPhysicalDevice gpu, VkDevice dev, Config c, std::string& why) {
    namespace fs = std::filesystem;
    const fs::path root(folder), model = root / (c.hdr ? "m" : "m-ldr");
    std::error_code ec;
    const char* forced = std::getenv("D4R_ENGINE_M_NETWORK");
    if ((forced && *forced && std::string_view(forced) != "dot2") || !root.is_absolute() ||
        !fs::is_regular_file(model / "model.json", ec) || !fs::is_regular_file(root / "libd4r_engine.so", ec)) {
        why = "preset M: need dot2 engine and matching model directory";
        return {};
    }
    void* lib = dlopen((root / "libd4r_engine.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!lib) { why = dlerror(); return {}; }
    std::shared_ptr<void> hold(lib, [](void* p) { dlclose(p); });
    MApi api{};
#define LOAD(member, symbol) api.member = reinterpret_cast<decltype(api.member)>(dlsym(lib, "d4r_m_" #symbol))
    LOAD(version, abi_version);
    LOAD(load, model_create);
    LOAD(flags, model_flags);
    LOAD(release, model_destroy);
    LOAD(create, upscaler_create);
    LOAD(record, upscaler_record);
    LOAD(destroy, upscaler_destroy);
#undef LOAD
    return create_m(api, model.string(), gpu, dev, c, std::move(hold), why);
}
std::shared_ptr<Session> create_xe(XeApi api, VkInstance instance, VkPhysicalDevice gpu, VkDevice dev,
                                   Config c, uint32_t quality, std::string& why, VkQueue exclusive_queue, std::mutex* queue_lock) {
    if (!instance || !gpu || !dev || !valid(c) || quality < 100 || quality > 106 ||
        !api.create || !api.init || !api.velocity || !api.execute || !api.destroy) {
        why = "XeSS: invalid device, configuration or exports";
        return {};
    }
    auto xe = std::make_shared<Xe>();
    xe->api = api;
    xe->config = c;
    SdkInitQueue exclusive(exclusive_queue, queue_lock);
    int code = api.create(instance, gpu, dev, &xe->handle);
    if (code < 0 || !xe->handle) {
        why = "xessVKCreateContext: " + std::to_string(code);
        return {};
    }
    XeInit init{};
    init.output = c.output;
    init.quality = quality;
    init.flags = 256u | (c.inverted ? 2u : 0u) | (!c.hdr ? 64u : 0u) | (c.jittered ? 128u : 0u);
    code = api.init(xe->handle, &init);
    if (code < 0) {
        why = "xessVKInit: " + std::to_string(code);
        return {};
    }
    return xe;
}
} // namespace host::gfx::vendor_sr
