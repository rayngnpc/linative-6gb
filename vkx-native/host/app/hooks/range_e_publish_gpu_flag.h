#pragma once

#include "patch_site.h"

#include <cstdint>
#include <functional>
#include <string>

namespace host::app {

// Guest hook for `graphics.range_e_publish_gpu_flag` (`gfxRangeE_PublishGpuFlag` 0x14044b6b0):
// replays `*gfx_gpu_flag_cell = g_GfxRangeEGpuFlagGeneration`, then calls `host::gfx::publish_frame_flag(cell_va, gen)`
// which posts an empty `vkQueueSubmit2` signaling the `FrameFlag` timeline semaphore (strictly preserving Vulkan Host
// Write Ordering Guarantees for all prior FlushRangeE host writes).
void* range_e_publish_gpu_flag_stub_entry() noexcept;
bool range_e_publish_gpu_flag_on_applied(const PatchSite& site, std::string& err);
bool range_e_publish_gpu_flag_hook_applied() noexcept;
uint64_t range_e_publish_gpu_flag_calls() noexcept;

// Guest hook for `graphics.gpu_sync_alloc_cell` (`gfxGpuSync_AllocCell+0x52` 0x1415de0c2):
// replays the stock tail (writing `sync->sync_cell` and the name-hash slot) and atomically bumps the host per-cell
// generation while zeroing `*cell_va` synchronized with `gfx_completion`.
void* gpu_sync_alloc_cell_stub_entry() noexcept;
bool gpu_sync_alloc_cell_on_applied(const PatchSite& site, std::string& err);
bool gpu_sync_alloc_cell_hook_applied() noexcept;
uint64_t gpu_sync_alloc_cell_calls() noexcept;

// Tests: configure targets and install a test handler without running the game.
void range_e_publish_gpu_flag_set_targets_for_test(uint64_t flag_cell_ptr, uint64_t generation_ptr) noexcept;
void range_e_publish_gpu_flag_set_handler_for_test(std::function<void(uint64_t cell_va, uint64_t generation)> fn);
void gpu_sync_alloc_cell_set_target_for_test(uint64_t sync_cells_ptr) noexcept;
void gpu_sync_alloc_cell_set_handler_for_test(std::function<void(uint32_t cell_idx, uint64_t cell_va)> fn);

} // namespace host::app
