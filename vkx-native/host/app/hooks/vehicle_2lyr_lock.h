#pragma once
// Serializes gfxVehicle2LyrBatch_EnsureSlotAndAcquire (0x140bc0380) under g_gfxVehicle2LyrBatchBuildLock
// (0x1476b8e70) so concurrent vehicle-batch worker jobs cannot race between slot size check, free, realloc, and
// acquire.

#include "patch_site.h"

#include <cstdint>
#include <string>

namespace host::app {

void* vehicle_2lyr_slot_ensure_entry() noexcept;
bool vehicle_2lyr_slot_ensure_on_applied(const PatchSite& site, std::string& err);
bool vehicle_2lyr_slot_ensure_hook_applied() noexcept;

// Test-only target injection (for synthetic MS-ABI trampoline tests without loading game code).
void vehicle_2lyr_slot_ensure_set_targets_for_test(uint64_t resume_va, uint64_t lock_object, uint64_t lock_fn,
                                                   uint64_t unlock_fn) noexcept;

} // namespace host::app
