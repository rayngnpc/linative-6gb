#include "ultrawide_layout.h"

#include "patch_site.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <xmmintrin.h>

extern "C" {
uint64_t ultrawide_startup_splash_resume = 0;
}

namespace host::app {

namespace {

// Tear-free atomic snapshot of UltrawideLayoutConfig using a seqlock with atomic fields (C++20 data-race-free).
struct AtomicConfig {
    std::atomic<uint32_t> seq{0}; // even = stable, odd = update in progress
    std::atomic<uint8_t> active{0};
    std::atomic<bool> interface_plane{false};
    std::atomic<bool> hud_edges{false};
    std::atomic<uint32_t> plane_w{3840};
    std::atomic<uint32_t> plane_h{2160};
    std::atomic<uint32_t> display_w{0};
    std::atomic<uint32_t> display_h{0};
    std::atomic<uint32_t> pillar_left{0};
    std::atomic<uint32_t> pillar_right{0};
    std::atomic<uint32_t> safezone_w{0};
    std::atomic<float> display_aspect{16.0f / 9.0f};
    std::atomic<float> ndc_x_scale{1.0f};
};

AtomicConfig g_cfg;
std::mutex g_cfg_write_mu;

// Guest ms_abi function pointer types, verified against disassembly of each replaced function.
using GetDimFn = uint32_t(__attribute__((ms_abi)) *)(void* self);
using GetPresentSizeFn = void(__attribute__((ms_abi)) *)(void* self, uint32_t* out_w, uint32_t* out_h);
using ComputeDisplayRectFn = void(__attribute__((ms_abi)) *)(void* self, uint32_t w, uint32_t h, int32_t* out_left,
                                                             int32_t* out_top, int32_t* out_right, int32_t* out_bottom);
using ResolveRenderServiceFn = void*(__attribute__((ms_abi)) *)(void* control);
using QueryRenderServiceFn = void(__attribute__((ms_abi)) *)(void* svc, uint32_t* out_a, uint32_t* out_b);
using GetDisplayRectFn = void(__attribute__((ms_abi)) *)(void* svc, int32_t* out_left, int32_t* out_top,
                                                         int32_t* out_right, int32_t* out_bottom);
using SetViewportFn = void(__attribute__((ms_abi)) *)(void* movie_view, const void* vp);
using GetU32MethodFn = uint32_t(__attribute__((ms_abi)) *)(void* movie_view);
using SetU32MethodFn = void(__attribute__((ms_abi)) *)(void* movie_view, uint32_t val);
using ClearDirtyFn = void(__attribute__((ms_abi)) *)(void* self, uint32_t flag);
using BinkGetRectFn = void*(__attribute__((ms_abi)) *)(void* out_rect, const void* rect_src);
using GrcViewportConstructFn = void*(__attribute__((ms_abi)) *)(void* vp);
using GrcViewportOrthoFn = void(__attribute__((ms_abi)) *)(void* vp, float left, float right, float top, float bottom,
                                                           float z_near, float z_far);
using GrcViewportSetCurrentFn = void*(__attribute__((ms_abi)) *)(void* vp, uint8_t update_matrices);
using BinkGetMovieFn = void*(__attribute__((ms_abi)) *)(uint32_t movie_id);
using BinkDrawQuadFn = void(__attribute__((ms_abi)) *)(uint8_t flags, const float* tl, const float* bl, const float* tr,
                                                       const float* br, uint32_t color, void* movie_obj);

// Bound targets (written once at patch apply time before any guest code runs, or via ultrawide_layout_bind_for_test).
ComputeDisplayRectFn g_compute_display_rect_fn = nullptr;
ResolveRenderServiceFn g_resolve_render_service_fn = nullptr;
void* const* g_sf_init_render_service_ptr = nullptr;
QueryRenderServiceFn g_sf_query_render_service_fn = nullptr;
GetDisplayRectFn g_sf_get_display_rect_fn = nullptr;
void* const* g_sf_apply_render_service_ptr = nullptr;
ClearDirtyFn g_sf_clear_dirty_fn = nullptr;
BinkGetRectFn g_bink_get_rect_fn = nullptr;
GrcViewportConstructFn g_grc_viewport_construct_fn = nullptr;
GrcViewportOrthoFn g_grc_viewport_ortho_fn = nullptr;
GrcViewportSetCurrentFn g_grc_viewport_set_current_fn = nullptr;
BinkGetMovieFn g_bink_get_movie_fn = nullptr;
BinkDrawQuadFn g_bink_draw_quad_fn = nullptr;

// Matches x86 `vcmpltps + vblendvps(0.5, -0.5) + vaddps + vcvttps2dq` in GFxMovieView_ApplyViewport (0x1413cbac8),
// returning 0x80000000 on NaN / out-of-range without C++ float-to-int UB.
int32_t round_half_away_to_i32(float v) noexcept {
    return _mm_cvtt_ss2si(_mm_set_ss(v + (v < 0.0f ? -0.5f : 0.5f)));
}

struct RageDelegate {
    void* obj;
    void* fn;
};

struct LayoutRect {
    float x;
    float y;
    float w;
    float h;
};

struct alignas(16) ScaleformRenderViewport {
    int32_t buffer_width;  // +0x00
    int32_t buffer_height; // +0x04
    int32_t left;          // +0x08
    int32_t top;           // +0x0c
    int32_t width;         // +0x10
    int32_t height;        // +0x14
    int32_t scissor_left;  // +0x18
    int32_t scissor_top;   // +0x1c
    int32_t scissor_w;     // +0x20
    int32_t scissor_h;     // +0x24
    int32_t flags;         // +0x28
    float scale;           // +0x2c
    float aspect_ratio;    // +0x30
};
static_assert(sizeof(ScaleformRenderViewport) == 0x40 && offsetof(ScaleformRenderViewport, aspect_ratio) == 0x30);

} // namespace

bool is_ultrawide_resolution(uint32_t width, uint32_t height) noexcept {
    if (width == 0u || height == 0u)
        return false;
    // Strictly wider than 16:9 (1.7778) with margin for rounding. 16:9 stays untouched; 3:2 and 16:10 take the tall
    // layout instead (is_native_tall).
    return (double(width) / double(height)) > 1.80;
}

void compute_ultrawide_16_9_pillarbox(uint32_t width, uint32_t height, uint32_t& out_left, uint32_t& out_right,
                                      float& out_ndc_x_scale) noexcept {
    if (!is_ultrawide_resolution(width, height)) {
        out_left = 0u;
        out_right = width;
        out_ndc_x_scale = 1.0f;
        return;
    }
    const uint32_t w_16_9 = std::min(width, static_cast<uint32_t>(std::llround(double(height) * (16.0 / 9.0))));
    out_left = (width - w_16_9) / 2u;
    out_right = out_left + w_16_9;
    out_ndc_x_scale = static_cast<float>((16.0 / 9.0) / (double(width) / double(height)));
}

void ultrawide_fit_movie_16_9(float x, float w, float h, float plane_w, float& out_x, float& out_w) noexcept {
    out_x = x;
    out_w = w;
    // Only a movie that spans the whole target width and is wider than 16:9 (a full-screen video on an ultrawide
    // canvas); a movie placed inside a panel keeps the rect its panel gave it.
    if (!(h > 0.0f) || !(plane_w > 0.0f) || w < plane_w - 1.0f)
        return;
    const float fit = h * (16.0f / 9.0f);
    if (!(w > fit + 1.0f))
        return;
    out_x = x + (w - fit) * 0.5f;
    out_w = fit;
}

void ultrawide_layout_configure(uint32_t display_w, uint32_t display_h, bool interface_plane, bool hud_edges,
                                uint32_t plane_w, uint32_t plane_h) noexcept {
    const bool active = is_ultrawide_resolution(display_w, display_h) || is_native_tall(display_w, display_h);
    uint32_t left = 0u, right = display_w;
    float ndc_x_scale = 1.0f;
    compute_ultrawide_16_9_pillarbox(display_w, display_h, left, right, ndc_x_scale);
    const float aspect =
        (display_w > 0u && display_h > 0u) ? static_cast<float>(double(display_w) / double(display_h)) : (16.0f / 9.0f);

    std::lock_guard lk(g_cfg_write_mu);
    const uint32_t s = g_cfg.seq.load(std::memory_order_relaxed);
    g_cfg.seq.store(s + 1u, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    g_cfg.active.store(active ? 1u : 0u, std::memory_order_relaxed);
    g_cfg.interface_plane.store(interface_plane, std::memory_order_relaxed);
    g_cfg.hud_edges.store(interface_plane && hud_edges, std::memory_order_relaxed);
    g_cfg.plane_w.store(plane_w, std::memory_order_relaxed);
    g_cfg.plane_h.store(plane_h, std::memory_order_relaxed);
    g_cfg.display_w.store(display_w, std::memory_order_relaxed);
    g_cfg.display_h.store(display_h, std::memory_order_relaxed);
    g_cfg.pillar_left.store(left, std::memory_order_relaxed);
    g_cfg.pillar_right.store(right, std::memory_order_relaxed);
    g_cfg.safezone_w.store(right - left, std::memory_order_relaxed);
    g_cfg.display_aspect.store(aspect, std::memory_order_relaxed);
    g_cfg.ndc_x_scale.store(ndc_x_scale, std::memory_order_relaxed);
    g_cfg.seq.store(s + 2u, std::memory_order_release);
}

UltrawideLayoutConfig ultrawide_layout_config() noexcept {
    for (;;) {
        const uint32_t s1 = g_cfg.seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u)
            continue;
        UltrawideLayoutConfig out{};
        out.active = g_cfg.active.load(std::memory_order_relaxed) != 0u;
        out.interface_plane = g_cfg.interface_plane.load(std::memory_order_relaxed);
        out.hud_edges = g_cfg.hud_edges.load(std::memory_order_relaxed);
        out.plane_w = g_cfg.plane_w.load(std::memory_order_relaxed);
        out.plane_h = g_cfg.plane_h.load(std::memory_order_relaxed);
        out.display_w = g_cfg.display_w.load(std::memory_order_relaxed);
        out.display_h = g_cfg.display_h.load(std::memory_order_relaxed);
        out.pillar_left = g_cfg.pillar_left.load(std::memory_order_relaxed);
        out.pillar_right = g_cfg.pillar_right.load(std::memory_order_relaxed);
        out.safezone_w = g_cfg.safezone_w.load(std::memory_order_relaxed);
        out.display_aspect = g_cfg.display_aspect.load(std::memory_order_relaxed);
        out.ndc_x_scale = g_cfg.ndc_x_scale.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t s2 = g_cfg.seq.load(std::memory_order_relaxed);
        if (s1 == s2)
            return out;
    }
}

void* ultrawide_aspect_ratio_entry() noexcept {
    return reinterpret_cast<void*>(&ultrawide_get_display_aspect);
}

void* ultrawide_ui_safezone_entry() noexcept {
    return reinterpret_cast<void*>(&ultrawide_get_display_rect);
}

bool ultrawide_ui_safezone_on_applied(const PatchSite& site, std::string& err) {
    uint64_t fn = 0;
    if (!site.target("compute_display_rect", fn, err))
        return false;
    g_compute_display_rect_fn = reinterpret_cast<ComputeDisplayRectFn>(fn);
    return true;
}

void* ultrawide_ui_safezone_panel_entry() noexcept {
    return reinterpret_cast<void*>(&ultrawide_safezone_layout_children);
}

bool ultrawide_ui_safezone_panel_on_applied(const PatchSite& site, std::string& err) {
    uint64_t fn = 0;
    if (!site.target("resolve_render_service", fn, err))
        return false;
    g_resolve_render_service_fn = reinterpret_cast<ResolveRenderServiceFn>(fn);
    return true;
}

void* ultrawide_scaleform_viewport_entry() noexcept {
    return reinterpret_cast<void*>(&ultrawide_scaleform_init_viewport);
}

bool ultrawide_scaleform_viewport_on_applied(const PatchSite& site, std::string& err) {
    uint64_t svc_ptr = 0, query_fn = 0, get_rect_fn = 0;
    if (!site.target("render_service_ptr", svc_ptr, err) || !site.target("query_render_service", query_fn, err) ||
        !site.target("get_display_rect", get_rect_fn, err))
        return false;
    g_sf_init_render_service_ptr = reinterpret_cast<void* const*>(svc_ptr);
    g_sf_query_render_service_fn = reinterpret_cast<QueryRenderServiceFn>(query_fn);
    g_sf_get_display_rect_fn = reinterpret_cast<GetDisplayRectFn>(get_rect_fn);
    return true;
}

void* ultrawide_scaleform_scalemode_entry() noexcept {
    return reinterpret_cast<void*>(&ultrawide_scaleform_apply_viewport);
}

bool ultrawide_scaleform_scalemode_on_applied(const PatchSite& site, std::string& err) {
    uint64_t svc_ptr = 0, clear_dirty = 0;
    if (!site.target("render_service_ptr", svc_ptr, err) || !site.target("clear_dirty", clear_dirty, err))
        return false;
    g_sf_apply_render_service_ptr = reinterpret_cast<void* const*>(svc_ptr);
    g_sf_clear_dirty_fn = reinterpret_cast<ClearDirtyFn>(clear_dirty);
    return true;
}

void* ultrawide_bink_ortho_entry() noexcept {
    return reinterpret_cast<void*>(&ultrawide_bink_draw_movie);
}

bool ultrawide_bink_ortho_on_applied(const PatchSite& site, std::string& err) {
    uint64_t get_rect = 0, vp_ctor = 0, vp_ortho = 0, vp_set_cur = 0, get_movie = 0, draw_quad = 0;
    if (!site.target("bink_get_rect", get_rect, err) || !site.target("viewport_construct", vp_ctor, err) ||
        !site.target("viewport_ortho", vp_ortho, err) || !site.target("viewport_set_current", vp_set_cur, err) ||
        !site.target("bink_get_movie", get_movie, err) || !site.target("bink_draw_quad", draw_quad, err))
        return false;
    g_bink_get_rect_fn = reinterpret_cast<BinkGetRectFn>(get_rect);
    g_grc_viewport_construct_fn = reinterpret_cast<GrcViewportConstructFn>(vp_ctor);
    g_grc_viewport_ortho_fn = reinterpret_cast<GrcViewportOrthoFn>(vp_ortho);
    g_grc_viewport_set_current_fn = reinterpret_cast<GrcViewportSetCurrentFn>(vp_set_cur);
    g_bink_get_movie_fn = reinterpret_cast<BinkGetMovieFn>(get_movie);
    g_bink_draw_quad_fn = reinterpret_cast<BinkDrawQuadFn>(draw_quad);
    return true;
}

void* ultrawide_startup_splash_entry() noexcept {
    return reinterpret_cast<void*>(&ultrawide_startup_splash_stub);
}

bool ultrawide_startup_splash_on_applied(const PatchSite& site, std::string&) {
    ultrawide_startup_splash_resume = site.resume;
    return true;
}

void ultrawide_layout_bind_for_test(const UltrawideLayoutTestTargets& t) noexcept {
    g_compute_display_rect_fn = reinterpret_cast<ComputeDisplayRectFn>(t.compute_display_rect);
    g_resolve_render_service_fn = reinterpret_cast<ResolveRenderServiceFn>(t.resolve_render_service);
    g_sf_init_render_service_ptr = reinterpret_cast<void* const*>(t.render_service_ptr);
    g_sf_query_render_service_fn = reinterpret_cast<QueryRenderServiceFn>(t.query_render_service);
    g_sf_get_display_rect_fn = reinterpret_cast<GetDisplayRectFn>(t.get_display_rect);
    g_sf_apply_render_service_ptr = reinterpret_cast<void* const*>(t.render_service_ptr);
    g_sf_clear_dirty_fn = reinterpret_cast<ClearDirtyFn>(t.sf_clear_dirty);
    g_bink_get_rect_fn = reinterpret_cast<BinkGetRectFn>(t.bink_get_rect);
    g_grc_viewport_construct_fn = reinterpret_cast<GrcViewportConstructFn>(t.grc_viewport_construct);
    g_grc_viewport_ortho_fn = reinterpret_cast<GrcViewportOrthoFn>(t.grc_viewport_ortho);
    g_grc_viewport_set_current_fn = reinterpret_cast<GrcViewportSetCurrentFn>(t.grc_viewport_set_current);
    g_bink_get_movie_fn = reinterpret_cast<BinkGetMovieFn>(t.bink_get_movie);
    g_bink_draw_quad_fn = reinterpret_cast<BinkDrawQuadFn>(t.bink_draw_quad);
    ultrawide_startup_splash_resume = t.startup_splash_resume;
}

} // namespace host::app

extern "C" {

// 1. Replaces sub_14073c790 (0x14073c790, 36 B): returns true display aspect ratio (W/H) on ultrawide, or matches
//    stock (16:9 when W/H > 1.5, else 4:3) if dynamically resized to a non-ultrawide resolution.
float __attribute__((ms_abi)) ultrawide_get_display_aspect() {
    const host::app::UltrawideLayoutConfig cfg = host::app::ultrawide_layout_config();
    if (cfg.active)
        return cfg.display_aspect;
    return (cfg.display_aspect > 1.5f) ? (16.0f / 9.0f) : (4.0f / 3.0f);
}

// 2. Replaces fwuiDisplayInfo_GetDisplayRect (0x144f21e60, 147 B): queries self->vtable[5] (H) and self->vtable[4] (W),
//    delegates to sub_144f21f20, and centers [*out_left, *out_right] to the 16:9 safezone ONLY on the main display.
//    With the HUD at the screen edges the rect stays the title's own: the canvas is the display's shape.
void __attribute__((ms_abi)) ultrawide_get_display_rect(void* self, int32_t* out_left, int32_t* out_top,
                                                        int32_t* out_right, int32_t* out_bottom) {
    using namespace host::app;
    void** vtbl = *reinterpret_cast<void***>(self);
    const uint32_t h = reinterpret_cast<GetDimFn>(vtbl[5])(self);
    vtbl = *reinterpret_cast<void***>(self);
    const uint32_t w = reinterpret_cast<GetDimFn>(vtbl[4])(self);
    g_compute_display_rect_fn(self, w, h, out_left, out_top, out_right, out_bottom);
    const UltrawideLayoutConfig cfg = ultrawide_layout_config();
    if (cfg.active && !cfg.hud_edges && w == cfg.display_w && h == cfg.display_h) {
        if (is_native_tall(w, h)) {
            if (out_top) *out_top = 0;
            if (out_bottom) *out_bottom = static_cast<int32_t>(h);
        }
        if (out_left)
            *out_left = static_cast<int32_t>(cfg.pillar_left);
        if (out_right)
            *out_right = static_cast<int32_t>(cfg.pillar_right);
    }
}

// 3. Replaces uiSafezone_LayoutChildren (0x1405c61a0, 549 B): uses 16:9 safezone width instead of raw ultrawide present
//    width on the main display so children align inside root_panel's centered 16:9 safezone without rightward shift,
//    right-edge clipping, or horizontal stretching. Matches every stock float op, alignment mode, and delegate call.
void __attribute__((ms_abi)) ultrawide_safezone_layout_children(uint8_t* self, const void* cb_ptr) {
    using namespace host::app;
    void* const svc = g_resolve_render_service_fn(self);
    void** vtbl = *reinterpret_cast<void***>(svc);
    uint32_t w = reinterpret_cast<GetDimFn>(vtbl[4])(svc);
    vtbl = *reinterpret_cast<void***>(svc);
    const uint32_t h = reinterpret_cast<GetDimFn>(vtbl[5])(svc);

    const UltrawideLayoutConfig cfg = ultrawide_layout_config();
    if (cfg.active && !cfg.hud_edges && w == cfg.display_w && h == cfg.display_h)
        w = cfg.safezone_w; // with the HUD at the screen edges children lay out against the whole canvas

    const uint32_t count = *reinterpret_cast<const uint32_t*>(self + 0x16c);
    if (count == 0u)
        return;

    const float fw = static_cast<float>(w);
    const float fh = static_cast<float>(h);
    // Exact stock reciprocals from .rdata 0x14615a600 (0x39888889) and 0x14615a604 (0x39f2b9d6).
    const float sx = fw * (1.0f / 3840.0f);
    const float sy = fh * (1.0f / 2160.0f);
    const float scale = (sx < sy) ? sx : sy;

    float safe_x = 0.0f, safe_y = 0.0f;
    std::memcpy(&safe_x, self + 0x1f0, sizeof(safe_x));
    std::memcpy(&safe_y, self + 0x1f4, sizeof(safe_y));
    const float margin_total_x = fw * (1.0f - safe_x);
    const float margin_total_y = fh * (1.0f - safe_y);
    const float margin_half_x = 0.5f * margin_total_x;
    const float margin_half_y = 0.5f * margin_total_y;
    const float inner_w = fw - margin_total_x;
    const float inner_h = fh - margin_total_y;

    const auto* cb = reinterpret_cast<const RageDelegate*>(cb_ptr);
    using BoundCbFn = void(__attribute__((ms_abi))*)(void* obj, void* child, const LayoutRect* rect);
    using FreeCbFn = void(__attribute__((ms_abi))*)(void* child, const LayoutRect* rect);

    for (uint64_t i = 0; i < count; ++i) {
        // Inline equivalent of atArray_GetPointerAt (0x1405c63d0).
        const int32_t cur_count = *reinterpret_cast<const int32_t*>(self + 0x16c);
        uint8_t* const* const items = *reinterpret_cast<uint8_t* const* const*>(self + 0x170);
        uint8_t* const child =
            (static_cast<uint64_t>(static_cast<int64_t>(cur_count)) > i) ? items[static_cast<uint32_t>(i)] : nullptr;

        const uint32_t align_x = *reinterpret_cast<const uint32_t*>(child + 0x60);
        float child_w = inner_w;
        if (align_x != 3u) {
            float raw_w = 0.0f;
            std::memcpy(&raw_w, child + 0x48, sizeof(raw_w));
            child_w = scale * raw_w;
        }
        const uint32_t align_y = *reinterpret_cast<const uint32_t*>(child + 0x64);
        float child_h = inner_h;
        if (align_y != 3u) {
            float raw_h = 0.0f;
            std::memcpy(&raw_h, child + 0x4c, sizeof(raw_h));
            child_h = scale * raw_h;
        }

        LayoutRect rect{};
        rect.w = child_w;
        rect.h = child_h;

        if (align_x == 1u) {
            rect.x = 0.5f * (fw - child_w);
        } else if (align_x == 2u) {
            rect.x = fw - (margin_half_x + child_w);
        } else {
            rect.x = margin_half_x;
        }

        if (align_y == 1u) {
            rect.y = 0.5f * (fh - child_h);
        } else if (align_y == 2u) {
            rect.y = fh - (margin_half_y + child_h);
        } else {
            rect.y = margin_half_y;
        }

        if (cb->obj)
            reinterpret_cast<BoundCbFn>(cb->fn)(cb->obj, child, &rect);
        else
            reinterpret_cast<FreeCbFn>(cb->fn)(child, &rect);
    }
}

// 4. Replaces sub_1422b1860 (0x1422b1860, 266 B): initializes Scaleform viewport descriptor with centered Left/Top
//    from fwuiDisplayInfo_GetDisplayRect and full BufferWidth = display_w on ultrawide displays, where the interface
//    is drawn at the display's size.
void __attribute__((ms_abi)) ultrawide_scaleform_init_viewport(uint8_t* out_vp, uint32_t param2) {
    using namespace host::app;
    void* const svc = *g_sf_init_render_service_ptr;
    uint32_t unused_a = 0u, unused_b = 0u;
    g_sf_query_render_service_fn(svc, &unused_a, &unused_b);

    int32_t left = 0, top = 0, right = 0, bottom = 0;
    g_sf_get_display_rect_fn(svc, &left, &top, &right, &bottom);

    const bool valid_rect = (right > left && bottom > top);
    const UltrawideLayoutConfig cfg = ultrawide_layout_config();
    // The stock fallback is 3840x2160 (.rdata 0x14615a3ec); with the HUD at the screen edges it is the canvas.
    const float fallback_w = cfg.hud_edges ? static_cast<float>(cfg.plane_w) : 3840.0f;
    const float fallback_h = cfg.hud_edges ? static_cast<float>(cfg.plane_h) : 2160.0f;
    const float view_w = valid_rect ? static_cast<float>(int64_t(right) - int64_t(left)) : fallback_w;
    const float view_h = valid_rect ? static_cast<float>(int64_t(bottom) - int64_t(top)) : fallback_h;

    bool pillarboxed = cfg.active && !cfg.hud_edges && valid_rect;
    // In-picture UI keeps the original display-sized viewport. With the plane, only widen the main display.
    if (pillarboxed && cfg.interface_plane) {
        void** vtbl = *reinterpret_cast<void***>(svc);
        const uint32_t svc_h = reinterpret_cast<GetDimFn>(vtbl[5])(svc);
        vtbl = *reinterpret_cast<void***>(svc);
        const uint32_t svc_w = reinterpret_cast<GetDimFn>(vtbl[4])(svc);
        pillarboxed = svc_w == cfg.display_w && svc_h == cfg.display_h;
    }
    const float vp_left = pillarboxed ? static_cast<float>(left) : 0.0f;
    const float vp_top = pillarboxed ? static_cast<float>(top) : 0.0f;
    const float buf_w = pillarboxed ? static_cast<float>(cfg.display_w) : view_w;

    const float zero = 0.0f;
    std::memcpy(out_vp + 0x00, &vp_left, 4);
    std::memcpy(out_vp + 0x04, &vp_top, 4);
    std::memcpy(out_vp + 0x08, &zero, 4);
    std::memcpy(out_vp + 0x0c, &zero, 4);
    std::memcpy(out_vp + 0x10, &buf_w, 4);
    std::memcpy(out_vp + 0x14, &view_h, 4);
    std::memcpy(out_vp + 0x18, &view_w, 4);
    std::memcpy(out_vp + 0x1c, &view_h, 4);
    std::memcpy(out_vp + 0x20, &param2, 4);

    const uint32_t flags = ((view_w == 0.0f && view_h == 0.0f) ? 0u : 0x80u) | 0x16u;
    std::memcpy(out_vp + 0x24, &flags, 4);
    const uint64_t mode_and_align = 0x0000000100000003ull; // +0x28 = 3 (SM_NoBorder), +0x2c = 1
    std::memcpy(out_vp + 0x28, &mode_and_align, 8);
    const uint32_t one = 1u;
    std::memcpy(out_vp + 0x30, &one, 4);
}

// 5. Replaces GFxMovieView_ApplyViewport (0x1413cba40, 423 B): builds Scaleform::Render::Viewport, calls SetViewport,
//    remaps SM_NoBorder (3) -> SM_ShowAll (1) on ultrawide so full-display 16:9 SWFs fit with pillarboxes instead of
//    cropping top/bottom, enforces TopLeft alignment when bit 1 is set, and clears dirty flags via sub_1413cbc10.
void __attribute__((ms_abi)) ultrawide_scaleform_apply_viewport(uint8_t* self) {
    using namespace host::app;
    void* movie_view = nullptr;
    std::memcpy(&movie_view, self + 0xc0, sizeof(movie_view));
    if (!movie_view)
        return;

    uint32_t flags = 0u;
    std::memcpy(&flags, self + 0xcc, sizeof(flags));
    float buf_w = 0.0f, buf_h = 0.0f;
    if ((flags & 0x80u) != 0u) {
        std::memcpy(&buf_w, self + 0xa0, 4);
        std::memcpy(&buf_h, self + 0xa4, 4);
    } else {
        void* const svc = *g_sf_apply_render_service_ptr;
        void** const svtbl = *reinterpret_cast<void***>(svc);
        uint32_t dw = 0u, dh = 0u;
        reinterpret_cast<GetPresentSizeFn>(svtbl[6])(svc, &dw, &dh);
        buf_w = static_cast<float>(dw);
        buf_h = static_cast<float>(dh);
        std::memcpy(&flags, self + 0xcc, sizeof(flags));
    }

    float left_f = 0.0f, top_f = 0.0f, width_f = 0.0f, height_f = 0.0f;
    std::memcpy(&left_f, self + 0x90, 4);
    std::memcpy(&top_f, self + 0x94, 4);
    std::memcpy(&width_f, self + 0xa8, 4);
    std::memcpy(&height_f, self + 0xac, 4);

    if ((flags & 4u) == 0u) {
        left_f *= buf_w;
        top_f *= buf_h;
        width_f *= buf_w;
        height_f *= buf_h;
    }

    uint32_t scale_mode = 0u;
    std::memcpy(&scale_mode, self + 0xd8, sizeof(scale_mode));
    const UltrawideLayoutConfig cfg = ultrawide_layout_config();
    const bool no_border = scale_mode == 3u;
    if (cfg.active && no_border)
        scale_mode = 1u;

    ScaleformRenderViewport vp{};
    vp.buffer_width = round_half_away_to_i32(buf_w);
    vp.buffer_height = round_half_away_to_i32(buf_h);
    vp.left = round_half_away_to_i32(left_f);
    vp.top = round_half_away_to_i32(top_f);
    vp.width = std::max<int32_t>(round_half_away_to_i32(width_f), 1);
    vp.height = std::max<int32_t>(round_half_away_to_i32(height_f), 1);
    vp.scale = 1.0f;
    vp.aspect_ratio = 1.0f;
    // With the HUD at the screen edges a full-canvas NoBorder movie (loading art, backgrounds) shown as ShowAll would
    // show its off-stage art beside the 16:9 stage: clip it to the centred 16:9 rect (Viewport::View_UseScissorRect).
    if (cfg.active && cfg.hud_edges && no_border) {
        const int32_t w169 = static_cast<int32_t>(int64_t(vp.height) * 16 / 9);
        if (w169 < vp.width) {
            vp.scissor_left = vp.left + (vp.width - w169) / 2;
            vp.scissor_top = vp.top;
            vp.scissor_w = w169;
            vp.scissor_h = vp.height;
            vp.flags |= 4;
        }
    }

    void** vtbl = *reinterpret_cast<void***>(movie_view);
    reinterpret_cast<SetViewportFn>(vtbl[12])(movie_view, &vp);

    vtbl = *reinterpret_cast<void***>(movie_view);
    if (reinterpret_cast<GetU32MethodFn>(vtbl[15])(movie_view) != scale_mode) {
        vtbl = *reinterpret_cast<void***>(movie_view);
        reinterpret_cast<SetU32MethodFn>(vtbl[14])(movie_view, scale_mode);
    }

    if ((self[0xcc] & 2u) != 0u) {
        vtbl = *reinterpret_cast<void***>(movie_view);
        if (reinterpret_cast<GetU32MethodFn>(vtbl[17])(movie_view) != 5u) {
            vtbl = *reinterpret_cast<void***>(movie_view);
            reinterpret_cast<SetU32MethodFn>(vtbl[16])(movie_view, 5u);
        }
    }

    g_sf_clear_dirty_fn(self, 0u);
}

// 6. Replaces ui_bink_draw_movie (0x142349bd0, 421 B): constructs grcViewport, expands orthographic horizontal bounds
//    to [vp.win.x, vp.win.x + vp.win.w] whenever the Bink quad fits within vp.win.w on ultrawide displays so 16:9
//    Bink videos render pillarboxed instead of stretched, draws the quad, and restores the previous TLS viewport.
void __attribute__((ms_abi)) ultrawide_bink_draw_movie(uint8_t* cmd) {
    using namespace host::app;
    uint32_t movie_id = 0u;
    std::memcpy(&movie_id, cmd + 0x34, sizeof(movie_id));
    if (movie_id == 0u)
        return;

    float alpha = 0.0f;
    std::memcpy(&alpha, cmd + 0x0c, sizeof(alpha));
    if (!(alpha > 0.0f))
        return;

    struct BinkRect {
        float x;
        float y;
        float w;
        float h;
    };
    BinkRect rect{};
    g_bink_get_rect_fn(&rect, cmd + 0x1c);

    // Exact grcViewport size on stack in stock 0x142349bd0: [rsp+0x70..rsp+0x7a0) = 0x730 bytes, 16-byte aligned.
    // Stock calls crt_tls_ensure before grcViewport_Construct; the Bink render thread's TLS slot 0 is already
    // initialized long before uiBinkMovieDrawCommand_Execute runs, so constructing directly is safe.
    alignas(16) uint8_t vp[0x730];
    g_grc_viewport_construct_fn(vp);

    float ortho_left = rect.x;
    float ortho_right = rect.x + rect.w;
    const float ortho_top = rect.y;
    const float ortho_bottom = rect.y + rect.h;

    const UltrawideLayoutConfig cfg = ultrawide_layout_config();
    float vp_win_x = 0.0f, vp_win_w = 0.0f;
    std::memcpy(&vp_win_x, vp + 0x718, sizeof(vp_win_x));
    std::memcpy(&vp_win_w, vp + 0x720, sizeof(vp_win_w));
    if (cfg.active) {
        if (!(ortho_right > vp_win_w)) {
            ortho_left = vp_win_x;
            ortho_right = vp_win_x + vp_win_w;
        }
    }

    g_grc_viewport_ortho_fn(vp, ortho_left, ortho_right, ortho_top, ortho_bottom, 0.0f, 1.0f);
    // grcViewport_SetCurrent (0x145003f30) runs crt_tls_ensure and returns the previous TLS viewport
    // (gs:[0x58][0]+0x12b8).
    void* const prev_vp = g_grc_viewport_set_current_fn(vp, 1u);

    // With the HUD at the screen edges the canvas is the display's shape and the display rect is no longer clamped
    // to 16:9 (ultrawide_get_display_rect), so a full-screen movie's rect spans the whole ultrawide plane and the
    // 16:9 video would stretch. Draw it at 16:9, centred: the plane is transparent beside it, as in the centred
    // layout where the whole 16:9 plane sits between the pillars.
    float qx = rect.x, qw = rect.w;
    if (cfg.active && cfg.hud_edges)
        ultrawide_fit_movie_16_9(rect.x, rect.w, rect.h, vp_win_w > 0.0f ? vp_win_w : static_cast<float>(cfg.plane_w),
                                 qx, qw);

    // Re-read movie_id from cmd+0x34 after SetCurrent, matching stock 0x142349d29.
    std::memcpy(&movie_id, cmd + 0x34, sizeof(movie_id));
    if (void* const movie_obj = g_bink_get_movie_fn(movie_id)) {
        const float x0 = qx;
        const float y0 = rect.y;
        const float x1 = qx + qw;
        const float y1 = rect.y + rect.h;
        const float tl[2] = {x0, y0};
        const float bl[2] = {x0, y1};
        const float tr[2] = {x1, y0};
        const float br[2] = {x1, y1};

        // Match x86 `vcvttss2si` (0x80000000 on NaN/overflow -> clamped to 0) without C++ float-to-int UB.
        int32_t alpha_i = _mm_cvtt_ss2si(_mm_set_ss(alpha * 255.0f));
        if (alpha_i > 255)
            alpha_i = 255;
        if (alpha_i < 0)
            alpha_i = 0;
        const uint32_t color = (static_cast<uint32_t>(alpha_i) << 24u) | 0x00ffffffu;
        const uint8_t draw_flags = static_cast<uint8_t>((cmd[0x90] << 2u) | 9u);

        g_bink_draw_quad_fn(draw_flags, tl, bl, tr, br, color, movie_obj);
    }

    g_grc_viewport_set_current_fn(prev_vp, 1u);
}

// 7. Startup splash quad NDC X adjustment called by ultrawide_startup_splash_stub (ultrawide_layout_stubs.S).
//    Vertex layout (stride 0x18 = 6 floats): v0.x at verts[0], v1.x at verts[6], v2.x at verts[12].
void __attribute__((ms_abi)) ultrawide_adjust_splash_quad(float* verts) {
    if (!verts)
        return;
    const host::app::UltrawideLayoutConfig cfg = host::app::ultrawide_layout_config();
    if (!cfg.active)
        return;
    verts[0] = -cfg.ndc_x_scale;
    verts[6] = -cfg.ndc_x_scale;
    verts[12] = cfg.ndc_x_scale;
}

} // extern "C"
