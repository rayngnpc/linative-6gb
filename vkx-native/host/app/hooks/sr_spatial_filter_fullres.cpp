#include "sr_spatial_filter_fullres.h"

#include "guest_hook.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" {
void sr_spatial_filter_tile_list_stub();
void sr_spatial_filter_dispatch_offset_stub();
void sr_fullres_denoiser_stub();
__attribute__((visibility("hidden"))) uint64_t sr_spatial_filter_ray_data_ptr = 0;
__attribute__((visibility("hidden"))) uint64_t sr_spatial_filter_render_target_ptr = 0;
__attribute__((visibility("hidden"))) uint64_t sr_spatial_filter_tile_list_resume = 0;
__attribute__((visibility("hidden"))) uint64_t sr_spatial_filter_dispatch_offset_resume = 0;
__attribute__((visibility("hidden"))) uint64_t sr_fullres_denoiser_ray_data_ptr = 0;
__attribute__((visibility("hidden"))) uint64_t sr_fullres_denoiser_render_target_ptr = 0;
__attribute__((visibility("hidden"))) uint64_t sr_fullres_denoiser_temporal_resolve1_ptr = 0;
__attribute__((visibility("hidden"))) uint64_t sr_fullres_denoiser_resume = 0;
__attribute__((visibility("hidden"))) uint8_t sr_fullres_denoiser_saved_tr1 = 0;
__attribute__((visibility("hidden"))) uint8_t sr_fullres_denoiser_override_active = 0;
}

namespace {

// Mirrors gfxSr_PrepareOpaque (0x14358df90..0x14358e150):
//   max(1, *(u16*)(*(u64*)(rt + 0x8) + 0x38) >> ((*(u8*)(rt + 0x12) >> 1) & 0xf))
uint32_t grc_rt_mip_width(const void* rt) noexcept {
    if (!rt)
        return 0;
    const auto* rt_bytes = static_cast<const uint8_t*>(rt);
    const uint8_t* tex = nullptr;
    std::memcpy(&tex, rt_bytes + 0x8, sizeof(tex));
    if (!tex)
        return 0;
    uint16_t raw_w = 0;
    std::memcpy(&raw_w, tex + 0x38, sizeof(raw_w));
    const uint32_t mip_shift = (rt_bytes[0x12] >> 1u) & 0xfu;
    const uint32_t w = static_cast<uint32_t>(raw_w) >> mip_shift;
    return w != 0u ? w : 1u;
}

bool sr_layer_is_fullres(const void* const* ray_slots, const void* const* rt_slots, size_t layer) noexcept {
    if (!ray_slots || !rt_slots)
        return false;
    const uint32_t ray_w = grc_rt_mip_width(ray_slots[layer]);
    if (ray_w == 0u)
        return false;
    const uint32_t rt_w = grc_rt_mip_width(rt_slots[layer]);
    if (rt_w == 0u)
        return false;
    return ray_w >= rt_w;
}

} // namespace

extern "C" {

__attribute__((ms_abi, visibility("hidden"), used)) uint64_t
sr_spatial_filter_select_tile_srv(const uint64_t* halfres_base, uint64_t pass_idx) noexcept {
    const auto* ray_slots = reinterpret_cast<const void* const*>(sr_spatial_filter_ray_data_ptr);
    const auto* rt_slots = reinterpret_cast<const void* const*>(sr_spatial_filter_render_target_ptr);
    const uint8_t* buf = nullptr;
    if (sr_layer_is_fullres(ray_slots, rt_slots, 0)) {
        // Full-res 16x16 tile lists live at [halfres_base - 0x40 + pass_idx * 16] (0x14876e710 / 0x14876e720).
        const auto* fullres_slot = reinterpret_cast<const uint8_t*>(halfres_base) - 0x40 + pass_idx * 16u;
        std::memcpy(&buf, fullres_slot, sizeof(buf));
    }
    if (!buf)
        std::memcpy(&buf, halfres_base + pass_idx, sizeof(buf));
    uint64_t srv = 0;
    if (buf)
        std::memcpy(&srv, buf + 0x28, sizeof(srv));
    return srv;
}

__attribute__((ms_abi, visibility("hidden"), used)) uint32_t
sr_spatial_filter_compute_dispatch_offset(uint32_t pass_idx) noexcept {
    const auto* ray_slots = reinterpret_cast<const void* const*>(sr_spatial_filter_ray_data_ptr);
    const auto* rt_slots = reinterpret_cast<const void* const*>(sr_spatial_filter_render_target_ptr);
    uint32_t offset = pass_idx << 5u;
    if (sr_layer_is_fullres(ray_slots, rt_slots, 0))
        offset += 0x40u;
    return offset;
}

__attribute__((ms_abi, visibility("hidden"), used)) void sr_fullres_denoiser_sync() noexcept {
    auto* tr1 = reinterpret_cast<uint8_t*>(sr_fullres_denoiser_temporal_resolve1_ptr);
    const auto* ray_slots = reinterpret_cast<const void* const*>(sr_fullres_denoiser_ray_data_ptr);
    const auto* rt_slots = reinterpret_cast<const void* const*>(sr_fullres_denoiser_render_target_ptr);
    if (!tr1 || !ray_slots || !rt_slots)
        return;
    bool any_fullres = false;
    for (size_t layer = 0; layer < 3; ++layer) {
        if (sr_layer_is_fullres(ray_slots, rt_slots, layer)) {
            any_fullres = true;
            break;
        }
    }
    if (any_fullres) {
        const uint8_t cur = *tr1;
        if (sr_fullres_denoiser_override_active == 0u) {
            sr_fullres_denoiser_saved_tr1 = cur;
            sr_fullres_denoiser_override_active = 1u;
        }
        if (cur != 0u)
            *tr1 = 0u;
    } else if (sr_fullres_denoiser_override_active != 0u) {
        *tr1 = sr_fullres_denoiser_saved_tr1;
        sr_fullres_denoiser_override_active = 0u;
    }
}

} // extern "C"

namespace host::app {
namespace {

// Fixed .data offsets relative to g_CStochasticReflections_HalfResTileList0 (0x14876e750):
//   -0x540 -> 0x14876e210 g_CStochasticReflections_LayerRayData[0]      (b17+0x00 width in gfxSr_PrepareOpaque)
//   -0x440 -> 0x14876e310 g_CStochasticReflections_LayerRenderTargets[0] (b17+0x30 width in gfxSr_PrepareOpaque)
constexpr uint64_t kLayerRayDataDelta = 0x540ull;
constexpr uint64_t kLayerRenderTargetDelta = 0x440ull;

bool set_targets_from_site(const PatchSite& p, std::string& err) {
    uint64_t halfres_va = 0;
    if (!p.target("halfres_tile_lists", halfres_va, err))
        return false;
    sr_spatial_filter_ray_data_ptr = halfres_va - kLayerRayDataDelta;
    sr_spatial_filter_render_target_ptr = halfres_va - kLayerRenderTargetDelta;
    return true;
}

} // namespace

void* sr_spatial_filter_tile_list_entry() {
    return reinterpret_cast<void*>(&sr_spatial_filter_tile_list_stub);
}

void* sr_spatial_filter_dispatch_offset_entry() {
    return reinterpret_cast<void*>(&sr_spatial_filter_dispatch_offset_stub);
}

bool sr_spatial_filter_on_tile_list_applied(const PatchSite& p, std::string& err) {
    if (!set_targets_from_site(p, err))
        return false;
    sr_spatial_filter_tile_list_resume = p.resume;
    return true;
}

bool sr_spatial_filter_on_dispatch_offset_applied(const PatchSite& p, std::string& err) {
    if (!set_targets_from_site(p, err))
        return false;
    sr_spatial_filter_dispatch_offset_resume = p.resume;
    return true;
}

void* sr_fullres_denoiser_entry() {
    return reinterpret_cast<void*>(&sr_fullres_denoiser_stub);
}

bool sr_fullres_denoiser_on_applied(const PatchSite& p, std::string& err) {
    uint64_t ray_data_va = 0;
    uint64_t render_targets_va = 0;
    uint64_t temporal_resolve1_va = 0;
    if (!p.target("layer_ray_data", ray_data_va, err))
        return false;
    if (!p.target("layer_render_targets", render_targets_va, err))
        return false;
    if (!p.target("temporal_resolve1", temporal_resolve1_va, err))
        return false;
    sr_fullres_denoiser_ray_data_ptr = ray_data_va;
    sr_fullres_denoiser_render_target_ptr = render_targets_va;
    sr_fullres_denoiser_temporal_resolve1_ptr = temporal_resolve1_va;
    sr_fullres_denoiser_saved_tr1 = 0;
    sr_fullres_denoiser_override_active = 0;
    sr_fullres_denoiser_resume = p.resume;
    return true;
}

} // namespace host::app
