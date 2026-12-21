// Ported from the shared port's host/app/tests/test_ultrawide_layout.cpp by tools/port_handler_tests.py: their rule reader is
// replaced by a lookup in vkx's rules.inc, and blocks that need the title's bytes (or a group vkx does not place yet)
// are replaced by SKIP lines. Everything else is their code, unchanged.
// Offline unit & ABI tests for unified ultrawide 3D + 2D UI layout replacements
// (`native/host/app/src/ultrawide_layout.{h,cpp}`, `ultrawide_layout_stubs.S`) and stock EXE binding of all 9
// `graphics.ultrawide-*.toml` patches.

#include "vkx_rules.h"
#include "patch_site.h"
#include "test_support/check.h"
#include "ultrawide_layout.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

bool approx(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

// ------------------------------------------------------------------ 1. Config & aspect ratio
void test_config_and_aspect() {
    using namespace host::app;

    const bool pred_ok = !is_ultrawide_resolution(0u, 0u) && !is_ultrawide_resolution(1920u, 1080u) &&
                         !is_ultrawide_resolution(3840u, 2160u) && !is_ultrawide_resolution(2560u, 1600u) &&
                         is_ultrawide_resolution(2560u, 1080u) && is_ultrawide_resolution(3440u, 1440u) &&
                         is_ultrawide_resolution(5120u, 1440u);

    ultrawide_layout_configure(2560u, 1080u);
    const UltrawideLayoutConfig c2560 = ultrawide_layout_config();
    const float a2560 = ultrawide_get_display_aspect();
    const bool ok2560 = c2560.active && c2560.display_w == 2560u && c2560.display_h == 1080u &&
                        c2560.pillar_left == 320u && c2560.pillar_right == 2240u && c2560.safezone_w == 1920u &&
                        approx(c2560.ndc_x_scale, 0.75f) && approx(a2560, 2560.0f / 1080.0f);

    // Dynamic resize without re-patching .text: 2560x1080 -> 3440x1440 -> 5120x1440 -> 1920x1080.
    ultrawide_layout_configure(3440u, 1440u);
    const UltrawideLayoutConfig c3440 = ultrawide_layout_config();
    const float a3440 = ultrawide_get_display_aspect();
    const bool ok3440 = c3440.active && c3440.pillar_left == 440u && c3440.pillar_right == 3000u &&
                        c3440.safezone_w == 2560u &&
                        approx(c3440.ndc_x_scale, static_cast<float>((16.0 / 9.0) / (3440.0 / 1440.0))) &&
                        approx(a3440, 3440.0f / 1440.0f);

    ultrawide_layout_configure(5120u, 1440u);
    const UltrawideLayoutConfig c5120 = ultrawide_layout_config();
    const float a5120 = ultrawide_get_display_aspect();
    const bool ok5120 = c5120.active && c5120.pillar_left == 1280u && c5120.pillar_right == 3840u &&
                        c5120.safezone_w == 2560u && approx(c5120.ndc_x_scale, 0.5f) &&
                        approx(a5120, 5120.0f / 1440.0f);

    ultrawide_layout_configure(1920u, 1080u);
    const UltrawideLayoutConfig c1920 = ultrawide_layout_config();
    const float a1920 = ultrawide_get_display_aspect();
    const bool ok1920 = !c1920.active && c1920.pillar_left == 0u && c1920.pillar_right == 1920u &&
                        c1920.safezone_w == 1920u && approx(c1920.ndc_x_scale, 1.0f) && approx(a1920, 16.0f / 9.0f);

    // A native 16:10 size takes the tall layout: the display's own aspect, the full width as the safezone.
    ultrawide_layout_configure(2560u, 1600u);
    const UltrawideLayoutConfig c16_10 = ultrawide_layout_config();
    const bool ok16_10 = c16_10.active && c16_10.safezone_w == 2560u &&
                         approx(ultrawide_get_display_aspect(), 1.6f);
    // Non-ultrawide aspect fallback matches stock 0x14073c790 (16:10 outside the native sizes -> 16:9, 4:3 -> 4:3).
    ultrawide_layout_configure(1200u, 750u);
    const bool ok16_10_stock = !ultrawide_layout_config().active && approx(ultrawide_get_display_aspect(), 16.0f / 9.0f);
    ultrawide_layout_configure(1600u, 1200u);
    const bool ok4_3 = !ultrawide_layout_config().active && approx(ultrawide_get_display_aspect(), 4.0f / 3.0f);

    host::test::report("ultrawide_config_and_aspect_dynamic_resize",
                       pred_ok && ok2560 && ok3440 && ok5120 && ok1920 && ok16_10 && ok16_10_stock && ok4_3,
                       "16:9, 16:10, 4:3, 2560x1080, 3440x1440, 5120x1440 atomic resize & aspect");
}

// ------------------------------------------------------------------ 2. fwuiDisplayInfo_GetDisplayRect
struct FakeDisplayInfo {
    void** vtbl = nullptr;
    uint32_t w = 0;
    uint32_t h = 0;
    int32_t top_inset = 0;
    int32_t bottom_inset = 0;
};

extern "C" __attribute__((ms_abi)) uint32_t fake_di_get_w(void* self) {
    return static_cast<FakeDisplayInfo*>(self)->w;
}
extern "C" __attribute__((ms_abi)) uint32_t fake_di_get_h(void* self) {
    return static_cast<FakeDisplayInfo*>(self)->h;
}
extern "C" __attribute__((ms_abi)) void fake_di_get_size(void* self, uint32_t* ow, uint32_t* oh) {
    auto* d = static_cast<FakeDisplayInfo*>(self);
    *ow = d->w;
    *oh = d->h;
}

int g_compute_rect_calls = 0;
extern "C" __attribute__((ms_abi)) void fake_compute_display_rect(void* self, uint32_t w, uint32_t h, int32_t* l,
                                                                  int32_t* t, int32_t* r, int32_t* b) {
    ++g_compute_rect_calls;
    auto* d = static_cast<FakeDisplayInfo*>(self);
    *l = 12;
    *t = d->top_inset;
    *r = static_cast<int32_t>(w) - 12;
    *b = static_cast<int32_t>(h) - d->bottom_inset;
}

void* g_di_vtable[8] = {
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    reinterpret_cast<void*>(&fake_di_get_w),    // slot 4 (+0x20)
    reinterpret_cast<void*>(&fake_di_get_h),    // slot 5 (+0x28)
    reinterpret_cast<void*>(&fake_di_get_size), // slot 6 (+0x30)
    nullptr,
};

void test_get_display_rect() {
    using namespace host::app;
    UltrawideLayoutTestTargets t{};
    t.compute_display_rect = reinterpret_cast<uint64_t>(&fake_compute_display_rect);
    ultrawide_layout_bind_for_test(t);

    FakeDisplayInfo di{g_di_vtable, 3440u, 1440u, 8, 10};
    ultrawide_layout_configure(3440u, 1440u);
    g_compute_rect_calls = 0;

    int32_t l = -1, top = -1, r = -1, b = -1;
    ultrawide_get_display_rect(&di, &l, &top, &r, &b);
    const bool main_ok = g_compute_rect_calls == 1 && l == 440 && top == 8 && r == 3000 && b == 1430;

    // Offscreen RT with non-matching dims must NOT be clamped!
    di.w = 1024u;
    di.h = 1024u;
    ultrawide_get_display_rect(&di, &l, &top, &r, &b);
    const bool offscreen_ok = l == 12 && top == 8 && r == 1012 && b == 1014;

    // Dynamic resize to 2560x1080 immediately updates pillar bounds.
    ultrawide_layout_configure(2560u, 1080u);
    di.w = 2560u;
    di.h = 1080u;
    ultrawide_get_display_rect(&di, &l, &top, &r, &b);
    const bool resize_ok = l == 320 && top == 8 && r == 2240 && b == 1070;

    // Dynamic resize to 16:9 (1920x1080) passes stock output through untouched.
    ultrawide_layout_configure(1920u, 1080u);
    di.w = 1920u;
    di.h = 1080u;
    ultrawide_get_display_rect(&di, &l, &top, &r, &b);
    const bool stock16_9_ok = l == 12 && top == 8 && r == 1908 && b == 1070;

    host::test::report("ultrawide_get_display_rect_main_offscreen_and_resize",
                       main_ok && offscreen_ok && resize_ok && stock16_9_ok);
}

// ------------------------------------------------------------------ 3. uiSafezone_LayoutChildren
FakeDisplayInfo* g_resolved_svc = nullptr;
extern "C" __attribute__((ms_abi)) void* fake_resolve_render_service(void*) {
    return g_resolved_svc;
}

struct RecordedLayout {
    void* obj = nullptr;
    void* child = nullptr;
    float x = 0, y = 0, w = 0, h = 0;
};
std::vector<RecordedLayout> g_recorded_layouts;

struct LayoutRectCopy {
    float x, y, w, h;
};

extern "C" __attribute__((ms_abi)) void fake_bound_layout_cb(void* obj, void* child, const LayoutRectCopy* r) {
    g_recorded_layouts.push_back({obj, child, r->x, r->y, r->w, r->h});
}
extern "C" __attribute__((ms_abi)) void fake_free_layout_cb(void* child, const LayoutRectCopy* r) {
    g_recorded_layouts.push_back({nullptr, child, r->x, r->y, r->w, r->h});
}

void test_safezone_layout_children() {
    using namespace host::app;
    UltrawideLayoutTestTargets t{};
    t.resolve_render_service = reinterpret_cast<uint64_t>(&fake_resolve_render_service);
    ultrawide_layout_bind_for_test(t);

    FakeDisplayInfo di{g_di_vtable, 2560u, 1080u, 0, 0};
    g_resolved_svc = &di;

    // 4 children covering alignX = 0 (Left), 1 (Center), 2 (Right), 3 (Stretch) and alignY = 0, 1, 2, 3.
    std::array<std::array<uint8_t, 0x80>, 4> children{};
    auto init_child = [&](size_t idx, float raw_w, float raw_h, uint32_t ax, uint32_t ay) {
        auto& c = children[idx];
        std::memcpy(c.data() + 0x48, &raw_w, 4);
        std::memcpy(c.data() + 0x4c, &raw_h, 4);
        std::memcpy(c.data() + 0x60, &ax, 4);
        std::memcpy(c.data() + 0x64, &ay, 4);
    };
    init_child(0, 400.0f, 200.0f, 0u, 0u); // Left, Top
    init_child(1, 400.0f, 200.0f, 1u, 1u); // Center, Center
    init_child(2, 400.0f, 200.0f, 2u, 2u); // Right, Bottom
    init_child(3, 400.0f, 200.0f, 3u, 3u); // Stretch, Stretch

    void* child_ptrs[4] = {children[0].data(), children[1].data(), children[2].data(), children[3].data()};
    std::array<uint8_t, 0x200> panel{};
    const uint32_t count = 4u;
    void* items_ptr = child_ptrs;
    const float safe_x = 0.9f, safe_y = 0.9f;
    std::memcpy(panel.data() + 0x16c, &count, 4);
    std::memcpy(panel.data() + 0x170, &items_ptr, sizeof(items_ptr));
    std::memcpy(panel.data() + 0x1f0, &safe_x, 4);
    std::memcpy(panel.data() + 0x1f4, &safe_y, 4);

    struct Delegate {
        void* obj;
        void* fn;
    };
    int sentinel_obj = 42;
    Delegate bound_cb{&sentinel_obj, reinterpret_cast<void*>(&fake_bound_layout_cb)};
    Delegate free_cb{nullptr, reinterpret_cast<void*>(&fake_free_layout_cb)};

    // 1. 2560x1080 ultrawide -> safezone_w = 1920, h = 1080, scale = 0.5, margin_half_x = 96, margin_half_y = 54,
    //    inner_w = 1728, inner_h = 972, child scaled size = 200 x 100.
    ultrawide_layout_configure(2560u, 1080u);
    g_recorded_layouts.clear();
    ultrawide_safezone_layout_children(panel.data(), &bound_cb);
    const bool uw2560_ok = g_recorded_layouts.size() == 4 && g_recorded_layouts[0].obj == &sentinel_obj &&
                           g_recorded_layouts[0].child == children[0].data() &&
                           approx(g_recorded_layouts[0].x, 96.0f) && approx(g_recorded_layouts[0].y, 54.0f) &&
                           approx(g_recorded_layouts[0].w, 200.0f) && approx(g_recorded_layouts[0].h, 100.0f) &&
                           // Center: x = 0.5*(1920-200) = 860, y = 0.5*(1080-100) = 490
                           approx(g_recorded_layouts[1].x, 860.0f) && approx(g_recorded_layouts[1].y, 490.0f) &&
                           // Right/Bottom: x = 1920-(96+200) = 1624, y = 1080-(54+100) = 926
                           approx(g_recorded_layouts[2].x, 1624.0f) && approx(g_recorded_layouts[2].y, 926.0f) &&
                           // Stretch: x = 96, y = 54, w = 1728, h = 972
                           approx(g_recorded_layouts[3].x, 96.0f) && approx(g_recorded_layouts[3].y, 54.0f) &&
                           approx(g_recorded_layouts[3].w, 1728.0f) && approx(g_recorded_layouts[3].h, 972.0f);

    // 2. Unbound callback (cb.obj == nullptr) on 3440x1440 -> safezone_w = 2560, h = 1440, scale = 2/3.
    ultrawide_layout_configure(3440u, 1440u);
    di.w = 3440u;
    di.h = 1440u;
    g_recorded_layouts.clear();
    ultrawide_safezone_layout_children(panel.data(), &free_cb);
    const bool uw3440_ok = g_recorded_layouts.size() == 4 && g_recorded_layouts[0].obj == nullptr &&
                           approx(g_recorded_layouts[3].w, 2560.0f * 0.9f, 1e-2f) &&
                           approx(g_recorded_layouts[1].x, 0.5f * (2560.0f - 400.0f * (2.0f / 3.0f)), 1e-2f);

    // 3. Offscreen RT (1280x720) -> raw w=1280 untouched (inner_w = 1152).
    di.w = 1280u;
    di.h = 720u;
    g_recorded_layouts.clear();
    ultrawide_safezone_layout_children(panel.data(), &free_cb);
    const bool offscreen_ok = g_recorded_layouts.size() == 4 && approx(g_recorded_layouts[3].w, 1280.0f * 0.9f, 1e-2f);

    // 4. Zero children -> early return, zero callbacks.
    const uint32_t zero_count = 0u;
    std::memcpy(panel.data() + 0x16c, &zero_count, 4);
    g_recorded_layouts.clear();
    ultrawide_safezone_layout_children(panel.data(), &bound_cb);
    const bool empty_ok = g_recorded_layouts.empty();

    host::test::report("ultrawide_safezone_layout_children_align_cb_and_offscreen",
                       uw2560_ok && uw3440_ok && offscreen_ok && empty_ok);
}

// ------------------------------------------------------------------ 4. Scaleform init viewport
int g_sf_query_calls = 0;
extern "C" __attribute__((ms_abi)) void fake_sf_query(void*, uint32_t* a, uint32_t* b) {
    ++g_sf_query_calls;
    *a = 0;
    *b = 0;
}

int32_t g_sf_rect[4] = {0, 0, 0, 0};
extern "C" __attribute__((ms_abi)) void fake_sf_get_display_rect(void*, int32_t* l, int32_t* t, int32_t* r,
                                                                 int32_t* b) {
    *l = g_sf_rect[0];
    *t = g_sf_rect[1];
    *r = g_sf_rect[2];
    *b = g_sf_rect[3];
}

extern "C" __attribute__((ms_abi)) uint32_t fake_sf_switch_table(void* self) {
    auto* di = static_cast<FakeDisplayInfo*>(self);
    di->vtbl = g_di_vtable;
    return di->h;
}

void test_scaleform_init_viewport() {
    using namespace host::app;
    FakeDisplayInfo di{g_di_vtable, 3440u, 1440u, 0, 0};
    void* svc_slot = &di;

    UltrawideLayoutTestTargets t{};
    t.render_service_ptr = reinterpret_cast<uint64_t>(&svc_slot);
    t.query_render_service = reinterpret_cast<uint64_t>(&fake_sf_query);
    t.get_display_rect = reinterpret_cast<uint64_t>(&fake_sf_get_display_rect);
    ultrawide_layout_bind_for_test(t);

    auto read_f = [](const std::array<uint8_t, 0x40>& b, size_t off) {
        float v = 0;
        std::memcpy(&v, b.data() + off, 4);
        return v;
    };
    auto read_u = [](const std::array<uint8_t, 0x40>& b, size_t off) {
        uint32_t v = 0;
        std::memcpy(&v, b.data() + off, 4);
        return v;
    };

    // 1. 3440x1440 ultrawide with centered 16:9 rect [440, 0, 3000, 1440].
    ultrawide_layout_configure(3440u, 1440u);
    g_sf_rect[0] = 440;
    g_sf_rect[1] = 0;
    g_sf_rect[2] = 3000;
    g_sf_rect[3] = 1440;
    g_sf_query_calls = 0;
    std::array<uint8_t, 0x40> desc{};
    ultrawide_scaleform_init_viewport(desc.data(), 7u);
    const bool uw_ok = g_sf_query_calls == 1 && approx(read_f(desc, 0x00), 440.0f) &&
                       approx(read_f(desc, 0x04), 0.0f) && approx(read_f(desc, 0x10), 3440.0f) &&
                       approx(read_f(desc, 0x14), 1440.0f) && approx(read_f(desc, 0x18), 2560.0f) &&
                       approx(read_f(desc, 0x1c), 1440.0f) && read_u(desc, 0x20) == 7u && read_u(desc, 0x24) == 0x96u &&
                       read_u(desc, 0x28) == 3u && read_u(desc, 0x2c) == 1u && read_u(desc, 0x30) == 1u;

    // 2. Invalid/empty rect fallback -> 3840x2160, Left=0, BufferWidth=3840.
    g_sf_rect[0] = 0;
    g_sf_rect[1] = 0;
    g_sf_rect[2] = 0;
    g_sf_rect[3] = 0;
    ultrawide_scaleform_init_viewport(desc.data(), 2u);
    const bool fallback_ok = approx(read_f(desc, 0x00), 0.0f) && approx(read_f(desc, 0x10), 3840.0f) &&
                             approx(read_f(desc, 0x14), 2160.0f) && approx(read_f(desc, 0x18), 3840.0f) &&
                             read_u(desc, 0x24) == 0x96u;

    // 3. Dynamic resize to 16:9 -> stock Left=0, BufferWidth=1920.
    ultrawide_layout_configure(1920u, 1080u);
    g_sf_rect[0] = 0;
    g_sf_rect[1] = 0;
    g_sf_rect[2] = 1920;
    g_sf_rect[3] = 1080;
    ultrawide_scaleform_init_viewport(desc.data(), 3u);
    const bool ok16_9 =
        approx(read_f(desc, 0x00), 0.0f) && approx(read_f(desc, 0x10), 1920.0f) && approx(read_f(desc, 0x18), 1920.0f);

    // 4. The interface plane on a 3440x1440 display: the service is its 3840x2160 buffer, which is the buffer.
    ultrawide_layout_configure(3440u, 1440u, true);
    di.w = 3840u;
    di.h = 2160u;
    g_sf_rect[0] = 0;
    g_sf_rect[1] = 0;
    g_sf_rect[2] = 3840;
    g_sf_rect[3] = 2160;
    ultrawide_scaleform_init_viewport(desc.data(), 4u);
    const bool plane_ok = approx(read_f(desc, 0x00), 0.0f) && approx(read_f(desc, 0x04), 0.0f) &&
                          approx(read_f(desc, 0x10), 3840.0f) && approx(read_f(desc, 0x14), 2160.0f) &&
                          approx(read_f(desc, 0x18), 3840.0f) && approx(read_f(desc, 0x1c), 2160.0f);

    host::test::report("ultrawide_scaleform_init_viewport", uw_ok && fallback_ok && ok16_9 && plane_ok);

    ultrawide_layout_configure(5120u, 1440u, true);
    ultrawide_scaleform_init_viewport(desc.data(), 5u);
    host::test::report("scaleform_5120_plane", approx(read_f(desc, 0), 0.0f) && approx(read_f(desc, 0x10), 3840.0f) &&
                       approx(read_f(desc, 0x14), 2160.0f) && approx(read_f(desc, 0x18), 3840.0f));
    // The previous display-sized behaviour does not depend on the render service dimensions.
    ultrawide_layout_configure(5120u, 1440u, false);
    g_sf_rect[0] = 1280;
    g_sf_rect[2] = 3840;
    g_sf_rect[3] = 1440;
    ultrawide_scaleform_init_viewport(desc.data(), 6u);
    host::test::report("scaleform_5120_in_picture", approx(read_f(desc, 0), 1280.0f) &&
                       approx(read_f(desc, 0x10), 5120.0f) && approx(read_f(desc, 0x18), 2560.0f));
    // Height installs the real table; the stale width slot would return height.
    void* initial[6] = {nullptr, nullptr, nullptr, nullptr, reinterpret_cast<void*>(&fake_di_get_h),
                        reinterpret_cast<void*>(&fake_sf_switch_table)};
    di = {initial, 5120u, 1440u};
    ultrawide_layout_configure(5120u, 1440u, true);
    ultrawide_scaleform_init_viewport(desc.data(), 7u);
    host::test::report("scaleform_reload_vtable", di.vtbl == g_di_vtable && approx(read_f(desc, 0), 1280.0f) &&
                       approx(read_f(desc, 0x10), 5120.0f));
}

// ------------------------------------------------------------------ 5. Scaleform apply viewport & scale mode
struct FakeMovieView {
    void** vtbl = nullptr;
    int32_t vp[13]{}; // 0x34 bytes
    uint32_t cur_scale_mode = 99u;
    uint32_t set_scale_mode_val = 99u;
    int set_scale_mode_calls = 0;
    uint32_t cur_align = 99u;
    uint32_t set_align_val = 99u;
    int set_align_calls = 0;
    int set_vp_calls = 0;
};

extern "C" __attribute__((ms_abi)) void fake_mv_set_vp(void* self, const void* vp) {
    auto* mv = static_cast<FakeMovieView*>(self);
    ++mv->set_vp_calls;
    std::memcpy(mv->vp, vp, sizeof(mv->vp));
}
extern "C" __attribute__((ms_abi)) void fake_mv_set_sm(void* self, uint32_t sm) {
    auto* mv = static_cast<FakeMovieView*>(self);
    ++mv->set_scale_mode_calls;
    mv->set_scale_mode_val = sm;
    mv->cur_scale_mode = sm;
}
extern "C" __attribute__((ms_abi)) uint32_t fake_mv_get_sm(void* self) {
    return static_cast<FakeMovieView*>(self)->cur_scale_mode;
}
extern "C" __attribute__((ms_abi)) void fake_mv_set_align(void* self, uint32_t al) {
    auto* mv = static_cast<FakeMovieView*>(self);
    ++mv->set_align_calls;
    mv->set_align_val = al;
    mv->cur_align = al;
}
extern "C" __attribute__((ms_abi)) uint32_t fake_mv_get_align(void* self) {
    return static_cast<FakeMovieView*>(self)->cur_align;
}

void* g_mv_vtable[20] = {};
int g_clear_dirty_calls = 0;
uint32_t g_clear_dirty_flag = 99u;
extern "C" __attribute__((ms_abi)) void fake_clear_dirty(void*, uint32_t flag) {
    ++g_clear_dirty_calls;
    g_clear_dirty_flag = flag;
}

void test_scaleform_apply_viewport() {
    using namespace host::app;
    g_mv_vtable[12] = reinterpret_cast<void*>(&fake_mv_set_vp);    // +0x60
    g_mv_vtable[14] = reinterpret_cast<void*>(&fake_mv_set_sm);    // +0x70
    g_mv_vtable[15] = reinterpret_cast<void*>(&fake_mv_get_sm);    // +0x78
    g_mv_vtable[16] = reinterpret_cast<void*>(&fake_mv_set_align); // +0x80
    g_mv_vtable[17] = reinterpret_cast<void*>(&fake_mv_get_align); // +0x88

    FakeDisplayInfo di{g_di_vtable, 2560u, 1080u, 0, 0};
    void* svc_slot = &di;
    UltrawideLayoutTestTargets t{};
    t.render_service_ptr = reinterpret_cast<uint64_t>(&svc_slot);
    t.sf_clear_dirty = reinterpret_cast<uint64_t>(&fake_clear_dirty);
    ultrawide_layout_bind_for_test(t);

    auto make_wrapper = [](FakeMovieView* mv, float l, float top, float bw, float bh, float w, float h, uint32_t flags,
                           uint32_t sm) {
        std::array<uint8_t, 0x100> wrap{};
        std::memcpy(wrap.data() + 0x90, &l, 4);
        std::memcpy(wrap.data() + 0x94, &top, 4);
        std::memcpy(wrap.data() + 0xa0, &bw, 4);
        std::memcpy(wrap.data() + 0xa4, &bh, 4);
        std::memcpy(wrap.data() + 0xa8, &w, 4);
        std::memcpy(wrap.data() + 0xac, &h, 4);
        std::memcpy(wrap.data() + 0xc0, &mv, sizeof(mv));
        std::memcpy(wrap.data() + 0xcc, &flags, 4);
        std::memcpy(wrap.data() + 0xd8, &sm, 4);
        return wrap;
    };

    // 1. Ultrawide, bit 7 clear (queries display size 2560x1080), bit 2 clear (normalized 0..1), bit 1 set (TopLeft),
    //    SM_NoBorder (3) -> remapped to SM_ShowAll (1).
    ultrawide_layout_configure(2560u, 1080u);
    FakeMovieView mv{g_mv_vtable};
    mv.cur_scale_mode = 3u;
    mv.cur_align = 0u;
    g_clear_dirty_calls = 0;
    auto w1 = make_wrapper(&mv, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0x02u, 3u);
    ultrawide_scaleform_apply_viewport(w1.data());
    float vp_scale = 0.0f, vp_aspect = 0.0f;
    std::memcpy(&vp_scale, &mv.vp[11], 4);
    std::memcpy(&vp_aspect, &mv.vp[12], 4);
    const bool uw_norm_ok = mv.set_vp_calls == 1 && mv.vp[0] == 2560 && mv.vp[1] == 1080 && mv.vp[2] == 0 &&
                            mv.vp[3] == 0 && mv.vp[4] == 2560 && mv.vp[5] == 1080 && approx(vp_scale, 1.0f) &&
                            approx(vp_aspect, 1.0f) && mv.set_scale_mode_calls == 1 && mv.set_scale_mode_val == 1u &&
                            mv.set_align_calls == 1 && mv.set_align_val == 5u && g_clear_dirty_calls == 1 &&
                            g_clear_dirty_flag == 0u;

    // 2. Ultrawide, bit 7 set + bit 2 set (pixel coords), SM_ExactFit (2) left untouched, bit 1 clear.
    FakeMovieView mv2{g_mv_vtable};
    mv2.cur_scale_mode = 0u;
    mv2.cur_align = 0u;
    auto w2 = make_wrapper(&mv2, 440.0f, 0.0f, 3440.0f, 1440.0f, 2560.0f, 1440.0f, 0x84u, 2u);
    ultrawide_scaleform_apply_viewport(w2.data());
    const bool uw_pix_ok = mv2.vp[0] == 3440 && mv2.vp[1] == 1440 && mv2.vp[2] == 440 && mv2.vp[3] == 0 &&
                           mv2.vp[4] == 2560 && mv2.vp[5] == 1440 && mv2.set_scale_mode_val == 2u &&
                           mv2.set_align_calls == 0;

    // 3. 16:9 dynamic resize: SM_NoBorder (3) stays 3!
    ultrawide_layout_configure(1920u, 1080u);
    FakeMovieView mv3{g_mv_vtable};
    mv3.cur_scale_mode = 0u;
    auto w3 = make_wrapper(&mv3, 0.0f, 0.0f, 1920.0f, 1080.0f, 1920.0f, 1080.0f, 0x84u, 3u);
    ultrawide_scaleform_apply_viewport(w3.data());
    const bool ok16_9 = mv3.set_scale_mode_val == 3u;

    // 4. Null movie_view -> early return, no clear_dirty call.
    g_clear_dirty_calls = 0;
    auto w4 = make_wrapper(nullptr, 0, 0, 0, 0, 0, 0, 0, 3u);
    ultrawide_scaleform_apply_viewport(w4.data());
    const bool null_ok = g_clear_dirty_calls == 0;

    host::test::report("ultrawide_scaleform_apply_viewport_and_scalemode",
                       uw_norm_ok && uw_pix_ok && ok16_9 && null_ok);
}

// ------------------------------------------------------------------ 6. ui_bink_draw_movie
struct BinkHarnessState {
    float rect[4]{};
    float vp_win_x = 0.0f;
    float vp_win_w = 0.0f;
    float ortho[6]{};
    int ortho_calls = 0;
    void* prev_vp_sentinel = reinterpret_cast<void*>(0xdeadbeef12340000ull);
    std::vector<void*> set_current_vps;
    void* movie_ret = reinterpret_cast<void*>(0xfeedface00001111ull);
    uint32_t seen_movie_id = 0;
    int draw_calls = 0;
    uint8_t draw_flags = 0;
    float tl[2]{}, bl[2]{}, tr[2]{}, br[2]{};
    uint32_t draw_color = 0;
    void* draw_movie = nullptr;
} g_bink;

extern "C" __attribute__((ms_abi)) void* fake_bink_get_rect(void* out_rect, const void*) {
    std::memcpy(out_rect, g_bink.rect, sizeof(g_bink.rect));
    return out_rect;
}
extern "C" __attribute__((ms_abi)) void* fake_vp_construct(void* vp) {
    auto* p = static_cast<uint8_t*>(vp);
    std::memcpy(p + 0x718, &g_bink.vp_win_x, 4);
    std::memcpy(p + 0x720, &g_bink.vp_win_w, 4);
    return vp;
}
extern "C" __attribute__((ms_abi)) void fake_vp_ortho(void*, float l, float r, float t, float b, float zn, float zf) {
    ++g_bink.ortho_calls;
    g_bink.ortho[0] = l;
    g_bink.ortho[1] = r;
    g_bink.ortho[2] = t;
    g_bink.ortho[3] = b;
    g_bink.ortho[4] = zn;
    g_bink.ortho[5] = zf;
}
extern "C" __attribute__((ms_abi)) void* fake_vp_set_current(void* vp, uint8_t) {
    g_bink.set_current_vps.push_back(vp);
    return g_bink.prev_vp_sentinel;
}
extern "C" __attribute__((ms_abi)) void* fake_bink_get_movie(uint32_t id) {
    g_bink.seen_movie_id = id;
    return g_bink.movie_ret;
}
extern "C" __attribute__((ms_abi)) void fake_bink_draw_quad(uint8_t flags, const float* tl, const float* bl,
                                                            const float* tr, const float* br, uint32_t color,
                                                            void* movie) {
    ++g_bink.draw_calls;
    g_bink.draw_flags = flags;
    std::memcpy(g_bink.tl, tl, 8);
    std::memcpy(g_bink.bl, bl, 8);
    std::memcpy(g_bink.tr, tr, 8);
    std::memcpy(g_bink.br, br, 8);
    g_bink.draw_color = color;
    g_bink.draw_movie = movie;
}

void test_bink_draw_movie() {
    using namespace host::app;
    UltrawideLayoutTestTargets t{};
    t.bink_get_rect = reinterpret_cast<uint64_t>(&fake_bink_get_rect);
    t.grc_viewport_construct = reinterpret_cast<uint64_t>(&fake_vp_construct);
    t.grc_viewport_ortho = reinterpret_cast<uint64_t>(&fake_vp_ortho);
    t.grc_viewport_set_current = reinterpret_cast<uint64_t>(&fake_vp_set_current);
    t.bink_get_movie = reinterpret_cast<uint64_t>(&fake_bink_get_movie);
    t.bink_draw_quad = reinterpret_cast<uint64_t>(&fake_bink_draw_quad);
    ultrawide_layout_bind_for_test(t);

    auto make_cmd = [](uint32_t movie_id, float alpha, uint8_t flag90) {
        std::array<uint8_t, 0xa0> cmd{};
        std::memcpy(cmd.data() + 0x0c, &alpha, 4);
        std::memcpy(cmd.data() + 0x34, &movie_id, 4);
        cmd[0x90] = flag90;
        return cmd;
    };

    // 1. Ultrawide main display: rect=[320, 0, 1920, 1080], vp.win=[0..2560] -> Ortho expanded to [0, 2560, 0, 1080].
    ultrawide_layout_configure(2560u, 1080u);
    g_bink = {};
    g_bink.rect[0] = 320.0f;
    g_bink.rect[1] = 0.0f;
    g_bink.rect[2] = 1920.0f;
    g_bink.rect[3] = 1080.0f;
    g_bink.vp_win_x = 0.0f;
    g_bink.vp_win_w = 2560.0f;
    auto cmd1 = make_cmd(77u, 0.5f, 1u);
    ultrawide_bink_draw_movie(cmd1.data());
    const bool uw_ok = g_bink.ortho_calls == 1 && approx(g_bink.ortho[0], 0.0f) && approx(g_bink.ortho[1], 2560.0f) &&
                       approx(g_bink.ortho[2], 0.0f) && approx(g_bink.ortho[3], 1080.0f) &&
                       approx(g_bink.ortho[4], 0.0f) && approx(g_bink.ortho[5], 1.0f) &&
                       g_bink.set_current_vps.size() == 2 && g_bink.set_current_vps[1] == g_bink.prev_vp_sentinel &&
                       g_bink.draw_calls == 1 && g_bink.seen_movie_id == 77u && g_bink.draw_flags == 0x0du &&
                       g_bink.draw_color == 0x7fffffffu && approx(g_bink.tl[0], 320.0f) && approx(g_bink.tl[1], 0.0f) &&
                       approx(g_bink.bl[0], 320.0f) && approx(g_bink.bl[1], 1080.0f) && approx(g_bink.tr[0], 2240.0f) &&
                       approx(g_bink.tr[1], 0.0f) && approx(g_bink.br[0], 2240.0f) && approx(g_bink.br[1], 1080.0f) &&
                       g_bink.draw_movie == g_bink.movie_ret;

    // 2. Smaller offscreen RT (vp.win.w=1280 < right=2240) -> keeps [320, 2240] ortho untouched.
    g_bink = {};
    g_bink.rect[0] = 320.0f;
    g_bink.rect[1] = 0.0f;
    g_bink.rect[2] = 1920.0f;
    g_bink.rect[3] = 1080.0f;
    g_bink.vp_win_x = 0.0f;
    g_bink.vp_win_w = 1280.0f;
    ultrawide_bink_draw_movie(cmd1.data());
    const bool offscreen_ok =
        g_bink.ortho_calls == 1 && approx(g_bink.ortho[0], 320.0f) && approx(g_bink.ortho[1], 2240.0f);

    // 3. Null movie_obj -> skips draw_quad, STILL restores prev_vp!
    g_bink = {};
    g_bink.movie_ret = nullptr;
    g_bink.rect[0] = 0.0f;
    g_bink.rect[2] = 1920.0f;
    g_bink.rect[3] = 1080.0f;
    g_bink.vp_win_w = 2560.0f;
    ultrawide_bink_draw_movie(cmd1.data());
    const bool null_movie_ok = g_bink.draw_calls == 0 && g_bink.set_current_vps.size() == 2 &&
                               g_bink.set_current_vps[1] == g_bink.prev_vp_sentinel;

    // 4. movie_id==0 or alpha<=0 -> early return, zero calls.
    g_bink = {};
    auto cmd_zero = make_cmd(0u, 1.0f, 0u);
    auto cmd_alpha0 = make_cmd(5u, 0.0f, 0u);
    ultrawide_bink_draw_movie(cmd_zero.data());
    ultrawide_bink_draw_movie(cmd_alpha0.data());
    const bool early_ok = g_bink.ortho_calls == 0 && g_bink.set_current_vps.empty();

    host::test::report("ultrawide_bink_draw_movie_ortho_corners_and_restore",
                       uw_ok && offscreen_ok && null_movie_ok && early_ok);
}

// 6b. HUD at the screen edges: the canvas is the display's shape, so a full-screen movie's rect spans the ultrawide
//     plane. The quad is drawn 16:9, centred; 16:9 canvases, panel movies and the centred layout are unchanged.
void test_bink_movie_edges_pillarbox() {
    using namespace host::app;
    UltrawideLayoutTestTargets t{};
    t.bink_get_rect = reinterpret_cast<uint64_t>(&fake_bink_get_rect);
    t.grc_viewport_construct = reinterpret_cast<uint64_t>(&fake_vp_construct);
    t.grc_viewport_ortho = reinterpret_cast<uint64_t>(&fake_vp_ortho);
    t.grc_viewport_set_current = reinterpret_cast<uint64_t>(&fake_vp_set_current);
    t.bink_get_movie = reinterpret_cast<uint64_t>(&fake_bink_get_movie);
    t.bink_draw_quad = reinterpret_cast<uint64_t>(&fake_bink_draw_quad);
    ultrawide_layout_bind_for_test(t);
    std::array<uint8_t, 0xa0> cmd{};
    const float alpha = 1.0f;
    const uint32_t movie = 9u;
    std::memcpy(cmd.data() + 0x0c, &alpha, 4);
    std::memcpy(cmd.data() + 0x34, &movie, 4);

    // Draw a full-canvas movie on a plane_w x plane_h canvas; return the quad's x0, x1.
    auto draw = [&](float x, float w, float h, float plane_w) {
        g_bink = {};
        g_bink.rect[0] = x;
        g_bink.rect[2] = w;
        g_bink.rect[3] = h;
        g_bink.vp_win_w = plane_w;
        ultrawide_bink_draw_movie(cmd.data());
        return std::array<float, 3>{g_bink.tl[0], g_bink.tr[0], g_bink.br[1]};
    };
    bool ok = true;
    // 21:9 (3440x1440 -> plane 5160x2160): 3840 wide, centred at 660.
    ultrawide_layout_configure(3440u, 1440u, true, true, 5160u, 2160u);
    auto q = draw(0.0f, 5160.0f, 2160.0f, 5160.0f);
    ok &= approx(q[0], 660.0f) && approx(q[1], 4500.0f) && approx(q[2], 2160.0f);
    ok &= approx(g_bink.ortho[0], 0.0f) && approx(g_bink.ortho[1], 5160.0f);
    // 32:9 (5120x1440 -> plane 7680x2160): 3840 wide, centred at 1920.
    ultrawide_layout_configure(5120u, 1440u, true, true, 7680u, 2160u);
    q = draw(0.0f, 7680.0f, 2160.0f, 7680.0f);
    ok &= approx(q[0], 1920.0f) && approx(q[1], 5760.0f);
    // A movie inside a panel (narrower than the canvas) keeps its rect.
    q = draw(1000.0f, 3000.0f, 600.0f, 7680.0f);
    ok &= approx(q[0], 1000.0f) && approx(q[1], 4000.0f);
    // Centred layout on the same display: the 16:9 plane already holds the movie, nothing changes.
    ultrawide_layout_configure(3440u, 1440u, true, false);
    q = draw(0.0f, 3840.0f, 2160.0f, 3840.0f);
    ok &= approx(q[0], 0.0f) && approx(q[1], 3840.0f);
    // 16:9 display: not ultrawide, untouched.
    ultrawide_layout_configure(1920u, 1080u, true, true, 3840u, 2160u);
    q = draw(0.0f, 3840.0f, 2160.0f, 3840.0f);
    ok &= approx(q[0], 0.0f) && approx(q[1], 3840.0f);
    host::test::report("ultrawide_bink_movie_edges_pillarbox_16_9", ok);
}

// ------------------------------------------------------------------ 7. Startup splash trampoline ABI test
struct SplashStubOut {
    uint64_t rcx_out = 0;
    uint64_t rdx_out = 0;
    uint64_t r8_out = 0;
    uint64_t r9_out = 0;
    uint64_t r10_out = 0;
    uint64_t r11_out = 0;
    uint64_t rbx_out = 0;
    uint64_t r12_out = 0;
    uint64_t flags_out = 0;
    uint32_t xmm0_out = 0;
    uint32_t xmm1_out = 0;
    uint32_t xmm2_out = 0;
    uint32_t xmm3_out = 0;
    uint32_t xmm4_out = 0;
    uint32_t xmm5_out = 0;
};

extern "C" {
void __attribute__((ms_abi)) invoke_splash_stub(float* verts, SplashStubOut* out);
void test_splash_resume_label();
}

asm(R"(
    .text
    .p2align 4
    .globl invoke_splash_stub
invoke_splash_stub:
    push %rbx
    push %r12
    push %r13
    sub $0x40, %rsp
    vmovaps %xmm6, 0x20(%rsp)
    mov %rdx, %r13
    mov %rcx, %rdx
    mov $0x1122334455667788, %rbx
    mov $0x2233445566778899, %r12
    mov $0xaaaabbbbccccdddd, %rcx
    mov $0xffffffff00000000, %r8
    mov $0x33445566778899aa, %r9
    mov $0x445566778899aabb, %r10
    mov $0x5566778899aabbcc, %r11
    mov $0x3f800000, %eax
    vmovd %eax, %xmm0
    // xmm1 = {0.0f, 1.0f, +1.0f, -1.0f} (replayed to [rdx+0x28..0x37])
    xor %eax, %eax
    vmovd %eax, %xmm1
    mov $0x3f800000, %eax
    vpinsrd $1, %eax, %xmm1, %xmm1
    vpinsrd $2, %eax, %xmm1, %xmm1
    mov $0xbf800000, %eax
    vpinsrd $3, %eax, %xmm1, %xmm1
    mov $0x40000000, %eax
    vmovd %eax, %xmm2
    mov $0x40400000, %eax
    vmovd %eax, %xmm3
    mov $0x40800000, %eax
    vmovd %eax, %xmm4
    mov $0x40a00000, %eax
    vmovd %eax, %xmm5
    // xmm6 = {1.0f, 1.0f, 0, 0} (replayed to [rdx+0x40..0x47])
    mov $0x3f800000, %eax
    vmovd %eax, %xmm6
    vpinsrd $1, %eax, %xmm6, %xmm6
    // Seed arithmetic flags: CF=1, ZF=0, SF=1, OF=1 via signed overflow (0x80000000 - 1? no: 0x7fffffff + 1 sets OF=1,SF=1; stc sets CF=1)
    mov $0x7fffffff, %eax
    add $1, %eax
    stc
    jmp ultrawide_startup_splash_stub
    .globl test_splash_resume_label
test_splash_resume_label:
    pushfq
    pop %rax
    mov %rcx, 0(%r13)
    mov %rdx, 8(%r13)
    mov %r8, 16(%r13)
    mov %r9, 24(%r13)
    mov %r10, 32(%r13)
    mov %r11, 40(%r13)
    mov %rbx, 48(%r13)
    mov %r12, 56(%r13)
    mov %rax, 64(%r13)
    vmovd %xmm0, 72(%r13)
    vmovd %xmm1, 76(%r13)
    vmovd %xmm2, 80(%r13)
    vmovd %xmm3, 84(%r13)
    vmovd %xmm4, 88(%r13)
    vmovd %xmm5, 92(%r13)
    vmovaps 0x20(%rsp), %xmm6
    add $0x40, %rsp
    pop %r13
    pop %r12
    pop %rbx
    ret
)");

void test_startup_splash_stub() {
    using namespace host::app;
    UltrawideLayoutTestTargets t{};
    t.startup_splash_resume = reinterpret_cast<uint64_t>(&test_splash_resume_label);
    ultrawide_layout_bind_for_test(t);

    // 3 vertices * 6 floats (stride 0x18 = 24 bytes -> 18 floats = 72 bytes).
    auto run_case = [](uint32_t w, uint32_t h, float want_x) {
        ultrawide_layout_configure(w, h);
        alignas(16) float verts[18]{};
        verts[0] = -1.0f; // v0.x
        verts[1] = 1.0f;  // v0.y
        verts[6] = -1.0f; // v1.x
        verts[7] = -1.0f; // v1.y
        SplashStubOut out{};
        invoke_splash_stub(verts, &out);
        uint64_t v2_z_col = 0;
        std::memcpy(&v2_z_col, reinterpret_cast<uint8_t*>(verts) + 0x38, 8);
        // Expected flags mask: CF (0x1) | ZF (0x40) | SF (0x80) | OF (0x800) == CF|SF|OF (0x881).
        const uint64_t arith_flags = out.flags_out & 0x8c1ull;
        return approx(verts[0], -want_x) && approx(verts[1], 1.0f) && approx(verts[6], -want_x) &&
               approx(verts[10], 0.0f) && approx(verts[11], 1.0f) && approx(verts[12], want_x) &&
               approx(verts[13], -1.0f) && v2_z_col == 0xffffffff00000000ull && approx(verts[16], 1.0f) &&
               approx(verts[17], 1.0f) && out.rcx_out == 0xaaaabbbbccccddddull &&
               out.rdx_out == reinterpret_cast<uint64_t>(verts) && out.r8_out == 0xffffffff00000000ull &&
               out.r9_out == 0x33445566778899aaull && out.r10_out == 0x445566778899aabbull &&
               out.r11_out == 0x5566778899aabbccull && out.rbx_out == 0x1122334455667788ull &&
               out.r12_out == 0x2233445566778899ull && arith_flags == 0x881ull && out.xmm0_out == 0x3f800000u &&
               out.xmm1_out == 0u && out.xmm2_out == 0x40000000u && out.xmm3_out == 0x40400000u &&
               out.xmm4_out == 0x40800000u && out.xmm5_out == 0x40a00000u;
    };

    const bool ok2560 = run_case(2560u, 1080u, 0.75f);
    const bool ok3440 = run_case(3440u, 1440u, static_cast<float>((16.0 / 9.0) / (3440.0 / 1440.0)));
    const bool ok5120 = run_case(5120u, 1440u, 0.5f);
    const bool ok1920 = run_case(1920u, 1080u, 1.0f);

    host::test::report("ultrawide_startup_splash_stub_and_abi", ok2560 && ok3440 && ok5120 && ok1920,
                       "replays 3 stores, scales NDC X for 21:9/32:9, no-op on 16:9, preserves volatile+callee regs");
}

// ------------------------------------------------------------------ 8. Stock EXE binding of all 9 patches
void test_patches_bind_on_exe(const std::string& patches_dir, const std::string& exe_path) {
    vkx_test::skipped("test_ultrawide_layout: test_patches_bind_on_exe", "reads their rule files and binds against the title's exe (vkx_check does)");
}

} // namespace

// ------------------------------------------------------------------ HUD at the screen edges
// The canvas is the display's shape: none of the 16:9 clamps applies, even when the canvas equals the display (k = 1,
// 3440x1440 at HUD 150 %); NoBorder movies are clipped to their centred 16:9 stage.
void test_hud_edges() {
    using namespace host::app;
    FakeDisplayInfo di{g_di_vtable, 3440u, 1440u, 8, 10};
    void* svc_slot = &di;
    g_resolved_svc = &di;
    UltrawideLayoutTestTargets t{};
    t.compute_display_rect = reinterpret_cast<uint64_t>(&fake_compute_display_rect);
    t.resolve_render_service = reinterpret_cast<uint64_t>(&fake_resolve_render_service);
    t.render_service_ptr = reinterpret_cast<uint64_t>(&svc_slot);
    t.query_render_service = reinterpret_cast<uint64_t>(&fake_sf_query);
    t.get_display_rect = reinterpret_cast<uint64_t>(&fake_sf_get_display_rect);
    t.sf_clear_dirty = reinterpret_cast<uint64_t>(&fake_clear_dirty);
    ultrawide_layout_bind_for_test(t);

    ultrawide_layout_configure(3440u, 1440u, true, true, 3440u, 1440u);
    const auto cfg = ultrawide_layout_config();
    const bool cfg_ok = cfg.active && cfg.interface_plane && cfg.hud_edges && cfg.plane_w == 3440u &&
                        ultrawide_get_display_aspect() == cfg.display_aspect;
    ultrawide_layout_configure(3440u, 1440u, false, true);
    const bool needs_plane = !ultrawide_layout_config().hud_edges;
    ultrawide_layout_configure(3440u, 1440u, true, true, 3440u, 1440u);

    int32_t l = -1, top = -1, r = -1, b = -1;
    ultrawide_get_display_rect(&di, &l, &top, &r, &b);
    const bool rect_ok = l == 12 && r == 3428 && top == 8 && b == 1430;

    std::array<std::array<uint8_t, 0x80>, 1> children{};
    const float raw_w = 400.0f, raw_h = 200.0f;
    const uint32_t right = 2u;
    std::memcpy(children[0].data() + 0x48, &raw_w, 4);
    std::memcpy(children[0].data() + 0x4c, &raw_h, 4);
    std::memcpy(children[0].data() + 0x60, &right, 4);
    std::memcpy(children[0].data() + 0x64, &right, 4);
    void* child_ptrs[1] = {children[0].data()};
    std::array<uint8_t, 0x200> panel{};
    const uint32_t count = 1u;
    void* items_ptr = child_ptrs;
    const float safe = 1.0f;
    std::memcpy(panel.data() + 0x16c, &count, 4);
    std::memcpy(panel.data() + 0x170, &items_ptr, sizeof(items_ptr));
    std::memcpy(panel.data() + 0x1f0, &safe, 4);
    std::memcpy(panel.data() + 0x1f4, &safe, 4);
    struct Delegate {
        void* obj;
        void* fn;
    } free_cb{nullptr, reinterpret_cast<void*>(&fake_free_layout_cb)};
    g_recorded_layouts.clear();
    ultrawide_safezone_layout_children(panel.data(), &free_cb);
    // scale = min(3440/3840, 1440/2160) = 2/3: a right-aligned child ends at the canvas's right edge, 3440.
    const bool safezone_ok = g_recorded_layouts.size() == 1 &&
                             approx(g_recorded_layouts[0].x + g_recorded_layouts[0].w, 3440.0f, 1e-2f);

    g_sf_rect[0] = 0;
    g_sf_rect[1] = 0;
    g_sf_rect[2] = 3440;
    g_sf_rect[3] = 1440;
    std::array<uint8_t, 0x40> desc{};
    ultrawide_scaleform_init_viewport(desc.data(), 1u);
    float vp_left = -1.0f, buf_w = 0.0f;
    std::memcpy(&vp_left, desc.data(), 4);
    std::memcpy(&buf_w, desc.data() + 0x10, 4);
    const bool init_ok = approx(vp_left, 0.0f) && approx(buf_w, 3440.0f);
    ultrawide_layout_configure(3440u, 1440u, true, true, 5160u, 2160u);
    g_sf_rect[2] = 0; // no rect: the canvas is the fallback
    ultrawide_scaleform_init_viewport(desc.data(), 1u);
    float view_w = 0.0f;
    std::memcpy(&view_w, desc.data() + 0x18, 4);
    const bool fallback_ok = approx(view_w, 5160.0f);

    // Scaleform: a NoBorder movie on the 5160x2160 canvas is ShowAll with a scissor on its 3840x2160 stage.
    auto apply = [](uint32_t sm, FakeMovieView& mv) {
        std::array<uint8_t, 0x100> wrap{};
        const float zero = 0.0f, bw = 5160.0f, bh = 2160.0f;
        const uint32_t flags = 0x84u;
        void* p = &mv;
        std::memcpy(wrap.data() + 0x90, &zero, 4);
        std::memcpy(wrap.data() + 0x94, &zero, 4);
        std::memcpy(wrap.data() + 0xa0, &bw, 4);
        std::memcpy(wrap.data() + 0xa4, &bh, 4);
        std::memcpy(wrap.data() + 0xa8, &bw, 4);
        std::memcpy(wrap.data() + 0xac, &bh, 4);
        std::memcpy(wrap.data() + 0xc0, &p, sizeof(p));
        std::memcpy(wrap.data() + 0xcc, &flags, 4);
        std::memcpy(wrap.data() + 0xd8, &sm, 4);
        ultrawide_scaleform_apply_viewport(wrap.data());
    };
    FakeMovieView nb{g_mv_vtable};
    apply(3u, nb);
    const bool scissor_ok = nb.cur_scale_mode == 1u && nb.vp[6] == 660 && nb.vp[7] == 0 && nb.vp[8] == 3840 &&
                            nb.vp[9] == 2160 && (nb.vp[10] & 4) != 0;
    FakeMovieView fit{g_mv_vtable};
    apply(1u, fit);
    const bool showall_ok = fit.vp[8] == 0 && fit.vp[10] == 0;
    ultrawide_layout_configure(3440u, 1440u, true);
    FakeMovieView centred{g_mv_vtable};
    apply(3u, centred);
    const bool centred_ok = centred.cur_scale_mode == 1u && centred.vp[8] == 0 && centred.vp[10] == 0;

    // The same k = 1 inputs without edges keep the 16:9 pillarbox.
    ultrawide_layout_configure(3440u, 1440u, true, false, 3440u, 1440u);
    ultrawide_get_display_rect(&di, &l, &top, &r, &b);
    const bool regression_ok = l == 440 && r == 3000;

    host::test::report("ultrawide_hud_edges", cfg_ok && needs_plane && rect_ok && safezone_ok && init_ok &&
                                                  fallback_ok && scissor_ok && showall_ok && centred_ok &&
                                                  regression_ok);
}

int main(int argc, char** argv) {
    test_config_and_aspect();
    test_get_display_rect();
    test_safezone_layout_children();
    test_scaleform_init_viewport();
    test_scaleform_apply_viewport();
    test_hud_edges();
    test_bink_draw_movie();
    test_bink_movie_edges_pillarbox();
    test_startup_splash_stub();
    if (argc >= 2)
        test_patches_bind_on_exe(argv[1], argc >= 3 ? argv[2] : "");
    return host::test::failures() == 0 ? 0 : 1;
}
