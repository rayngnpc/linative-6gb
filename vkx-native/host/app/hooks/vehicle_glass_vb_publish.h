#pragma once
// Publish CPU-written CVehicleGlassComponent dynamic cracked-glass vertex buffers to discrete VRAM.
//
// CVehicleGlassComponent allocates vertex buffers in the Streaming Arena (external streaming allocation
// when g_CVehicleGlassComponent_ResetStreamingSlots == 1, or tracked arena chunk when == 0), writes a
// 0x80-byte vertex stream descriptor + packed vertices directly via raw CPU stores
// (grcVertexBuffer_WritePackedVertex 0x1409b23c0), and never calls sysMemCache_WritebackRange.
//
// All 3 builders (the sole callers of grcVertexBuffer_WritePackedVertex in the binary) are hooked:
//   1. graphics.vehicle_glass_vb_initial (0x140f833e0+0x4de): publishes [component+0x28] BEFORE storing
//      it into [component+0x20], so the render thread never observes an unuploaded vertex buffer.
//   2. graphics.vehicle_glass_vb_rebuild (0x1409b1cc0+0x6c5): publishes [component+0x20] at the success
//      epilogue after subsequent-impact vertex rebuild completes.
//   3. graphics.vehicle_glass_vb_tracked (0x143361680+0x6af): publishes [component+0x20] at the epilogue
//      of the tracked-chunk fallback path when non-null.

#include "patch_site.h"

#include <cstdint>
#include <functional>
#include <string>

namespace host::app {

void* vehicle_glass_vb_initial_entry();
void* vehicle_glass_vb_rebuild_entry();
void* vehicle_glass_vb_tracked_entry();

bool vehicle_glass_vb_initial_on_applied(const PatchSite& p, std::string& err);
bool vehicle_glass_vb_rebuild_on_applied(const PatchSite& p, std::string& err);
bool vehicle_glass_vb_tracked_on_applied(const PatchSite& p, std::string& err);

// Test seams for offline ABI, null-safety, and VRAM-publish verification.
using VehicleGlassVbPublishHandler = std::function<void(uint64_t cpu_va, uint64_t bytes, uint64_t site)>;
void vehicle_glass_vb_set_publish_handler_for_test(VehicleGlassVbPublishHandler fn);
void vehicle_glass_vb_bind_for_test(uint64_t initial_resume, uint64_t initial_site, uint64_t rebuild_site,
                                    uint64_t tracked_site);
uint64_t vehicle_glass_vb_publish_calls();
uint64_t vehicle_glass_vb_publish_bytes();

} // namespace host::app
