// ABI fixtures only: exercise the exact arguments and teardown order, not vendor output.
#include "gfx/vendor_sr.h"
#include "gfx/sr_conversion.h"
#include <cassert>
#include <cstdio>
using namespace host::gfx;
using namespace host::gfx::vendor_sr;
namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
int model, engine, velocity_calls, destroys;
uint32_t model_flags = 10;
MFrame recorded{};
XeFrame xe{};
std::string order;
int execute_result;
const char* load(VkPhysicalDevice, VkDevice, const char* path, uint32_t dot2, void** m) {
    CHECK(dot2 == 1 && std::string_view(path) == "fixture");
    *m = &model;
    return nullptr;
}
const char* create(void* m, VkPhysicalDevice, VkDevice, uint32_t w, uint32_t h, uint32_t rw, uint32_t rh, void** e) {
    CHECK(m == &model && w == 1920 && h == 1080 && rw == 1280 && rh == 720);
    *e = &engine;
    return nullptr;
}
const char* record(void* e, VkCommandBuffer cmd, const MFrame* f) {
    CHECK(e == &engine && cmd);
    recorded = *f;
    return execute_result ? "record failed" : nullptr;
}
#define MS __attribute__((ms_abi))
int MS xe_create(VkInstance, VkPhysicalDevice, VkDevice, void** handle) { *handle = &engine; return 0; }
int MS xe_init(void* e, const XeInit* init) {
    CHECK(e == &engine && init->quality == 103 && init->flags == (256|128|2));
    CHECK(init->output.width == 1920 && init->output.height == 1080 && !init->cache);
    return 0;
}
int MS velocity(void* e, float x, float y) {
    CHECK(e == &engine && x == 1280 && y == -720);
    ++velocity_calls;
    return 0;
}
int MS execute(void* e, VkCommandBuffer cmd, const XeFrame* f) {
    CHECK(e == &engine && cmd);
    xe = *f;
    return execute_result;
}
int MS destroy(void* e) { CHECK(e == &engine); ++destroys; return 0; }
void check_surface_contracts() {
    constexpr auto fp16 = VK_FORMAT_R16G16B16A16_SFLOAT;
    constexpr auto packed = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    constexpr auto sample = VK_IMAGE_USAGE_SAMPLED_BIT, store = VK_IMAGE_USAGE_STORAGE_BIT;
    constexpr auto src = VK_IMAGE_USAGE_TRANSFER_SRC_BIT, dst = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Surfaces s{{fp16, sample}, {VK_FORMAT_R32_SFLOAT, sample}, {VK_FORMAT_R16G16_SFLOAT, sample}, {fp16, store}};
    CHECK(s.supports(true) && !s.supports(false));
    s.output.format = packed;
    CHECK(!s.supports(true)); // a storage view does not authorize a transfer
    s.output.usage |= dst;
    CHECK(s.supports(true));
    s.color.format = packed;
    CHECK(!s.supports(true));
    s.color.usage |= src;
    CHECK(s.supports(true) && !s.supports(false));
    s.motion.usage |= src;
    CHECK(!s.supports(false));
    s.depth.usage |= src;
    CHECK(s.supports(true) && s.supports(false));
    for (Surface* r : {&s.color, &s.depth, &s.motion, &s.output}) {
        auto usage = r->usage;
        r->usage &= ~(src | dst);
        CHECK(!s.supports(false));
        r->usage = usage;
    }
    s.color.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    CHECK(s.supports(true) && s.supports(false));
    s.output.format = s.color.format;
    CHECK(s.supports(true) && s.supports(false));
    // Native Radeon color, depth/stencil, motion and output from a real frame.
    Surfaces game{{fp16, src | sample}, {VK_FORMAT_D32_SFLOAT_S8_UINT, src | sample},
                  {VK_FORMAT_R16G16_SFLOAT, src | sample}, {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, dst | store}};
    CHECK(game.supports(true) && game.supports(false));
    game.output.usage = store;
    CHECK(!game.supports(true) && !game.supports(false));
    for (auto format : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32}) {
        s.color.format = s.output.format = format;
        CHECK(s.supports(true) && s.supports(false));
    }
    // make_res selects UNORM for an sRGB storage view but image blits would
    // encode an extra transfer curve. Do not treat the base format as UNORM.
    s.output.format = VK_FORMAT_R8G8B8A8_SRGB;
    CHECK(!s.supports(true) && !s.supports(false));
    s.output.format = fp16;
    s.color.format = VK_FORMAT_R32_UINT;
    CHECK(!s.supports(true) && !s.supports(false));
}
}
int main() {
    check_surface_contracts();
    auto gpu = reinterpret_cast<VkPhysicalDevice>(1);
    auto dev = reinterpret_cast<VkDevice>(2);
    auto instance = reinterpret_cast<VkInstance>(3);
    auto cmd = reinterpret_cast<VkCommandBuffer>(4);
    std::string error;
    Config config{{1280,720},{1920,1080},true,true,true};
    MApi api{[] {return 1u;}, load, [](const void*) {return model_flags;},
             [](void* m) {CHECK(m == &model); order += 'M';}, create, record,
             [](void* e) {CHECK(e == &engine); order += 'E';}};
    CHECK(!open_m("relative", gpu, dev, config, error));
    CHECK(!create_m({}, "fixture", gpu, dev, config, {}, error));
    auto m = create_m(api, "fixture", gpu, dev, config, {}, error);
    CHECK(m);
    DlssSrEvalParams p{};
    auto image = [](uintptr_t id, VkFormat fmt, bool write = false) {
        return make_dlss_image_resource(reinterpret_cast<VkImage>(id), reinterpret_cast<VkImageView>(id+100),
                                        fmt, 1920, 1080, write);
    };
    p.color = image(1, VK_FORMAT_R16G16B16A16_SFLOAT);
    p.depth = image(2, VK_FORMAT_R32_SFLOAT);
    p.motion_vectors = image(3, VK_FORMAT_R16G16_SFLOAT);
    p.output = image(4, VK_FORMAT_R16G16B16A16_SFLOAT, true);
    p.render_subrect_width = 1280;
    p.render_subrect_height = 720;
    p.mv_scale_x = 1280;
    p.mv_scale_y = -720;
    p.color_subrect_x = 16;
    p.jitter_offset_x = .25f;
    CHECK(m->record(cmd, p, error) && recorded.reset && recorded.color.x == 16 && !recorded.color.view);
    p.jitter_offset_x = -.25f;
    CHECK(m->record(cmd, p, error) && !recorded.reset && recorded.offset[0] == -.5f/1280.f);
    p.render_subrect_width = 960;
    CHECK(m->record(cmd, p, error) && recorded.render.width == 960);
    execute_result = -5;
    CHECK(!m->record(cmd, p, error));
    execute_result = 0;
    CHECK(m->record(cmd, p, error) && recorded.reset);
    auto packed = p;
    packed.color.format = packed.output.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    CHECK(m->record(cmd, packed, error));
    CHECK(recorded.color.format == packed.color.format && recorded.output.format == packed.output.format);
    CHECK(!recorded.color.view && !recorded.depth.view && !recorded.motion.view && !recorded.output.view);
    packed.depth.format = VK_FORMAT_D32_SFLOAT;
    CHECK(!m->record(cmd, packed, error));
    packed.depth.subresource_range.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    CHECK(m->record(cmd, packed, error) && recorded.depth.aspect == VK_IMAGE_ASPECT_DEPTH_BIT);
    packed.output.current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    CHECK(!m->record(cmd, packed, error));
    auto in_flight = m;
    m.reset();
    CHECK(order.empty());
    in_flight.reset();
    CHECK(order == "EM");
    model_flags = 24;
    CHECK(!create_m(api, "fixture", gpu, dev, config, {}, error) && order == "EMM");
    XeApi xa{xe_create,xe_init,velocity,execute,destroy};
    CHECK(!create_xe({}, instance, gpu, dev, config, 103, error));
    auto x = create_xe(xa, instance, gpu, dev, config, 103, error);
    packed.output.current_layout = VK_IMAGE_LAYOUT_GENERAL;
    CHECK(x && !x->record(cmd, packed, error)); // only converted views may cross the Intel ABI
    CHECK(x->record(cmd, p, error) && xe.reset && xe.input.width == 960);
    CHECK(xe.color.view == p.color.view && xe.origins[0][0] == 16 && xe.motion.image == p.motion_vectors.image);
    CHECK(x->record(cmd, p, error) && !xe.reset && velocity_calls == 1);
    execute_result = -3;
    CHECK(!x->record(cmd, p, error) && error == "xessVKExecute: -3");
    execute_result = 0;
    CHECK(x->record(cmd, p, error) && xe.reset);
    p.depth_subrect_x = UINT32_MAX;
    CHECK(!x->record(cmd, p, error));
    x.reset();
    CHECK(destroys == 1);
    std::puts("PASS: preset M and Win64 XeSS provider ABI fixtures");
}
