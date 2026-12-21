#pragma once

#include "patch_site.h"

#include <cstdint>
#include <string>

extern "C" {
__attribute__((ms_abi, visibility("hidden"))) uint64_t sr_spatial_filter_select_tile_srv(const uint64_t* halfres_base,
                                                                                         uint64_t pass_idx) noexcept;
__attribute__((ms_abi, visibility("hidden"))) uint32_t
sr_spatial_filter_compute_dispatch_offset(uint32_t pass_idx) noexcept;
__attribute__((ms_abi, visibility("hidden"))) void sr_fullres_denoiser_sync() noexcept;
}

namespace host::app {

// Host hooks for graphics.sr-spatial-filter-fullres (CStochasticReflections_DenoiseSpatialFilter 0x143597640).
// Switches the tile-list SRV (0x14876e710/0x14876e720 vs 0x14876e750/0x14876e758) and indirect dispatch offset
// (0x40/0x60 vs 0x00/0x20) to full-res 16x16 tiles whenever LayerRayData[0] is full-res.
void* sr_spatial_filter_tile_list_entry();
void* sr_spatial_filter_dispatch_offset_entry();
bool sr_spatial_filter_on_tile_list_applied(const PatchSite& p, std::string& err);
bool sr_spatial_filter_on_dispatch_offset_applied(const PatchSite& p, std::string& err);

// Host hook for graphics.sr-fullres-denoiser (gfxSr_PrepareOpaque 0x14358df90).
// Forces g_CStochasticReflections_TemporalResolve1 (0x146b4df58) to 0 whenever any SR layer (0..2) allocates
// full-resolution ray data (ray_width >= render_target_width), restoring the stock loaded value when all layers
// are half-resolution.
void* sr_fullres_denoiser_entry();
bool sr_fullres_denoiser_on_applied(const PatchSite& p, std::string& err);

} // namespace host::app
