#pragma once

// The indirect guard's per-axis dispatch limits (indirect_args_prep.comp checks each axis after the wave_groups
// scaling of X).

#include <algorithm>
#include <cstdint>

namespace host::gfx {

// Caps each axis at the device's maxComputeWorkGroupCount. A dispatch guarded here goes to vkCmdDispatchIndirect as
// one command: its limit is the device's. The folded (batched) path packs its axes in 16 bits and checks them itself
// (indirect_batch_prep.comp, dims_ok), so its limit does not belong here: with X capped at 65535, a guarded dispatch
// whose wave_groups scaling took X past 65535 was zeroed although the device runs it (from a player's RTX 3080 patch).
inline void clamp_indirect_guard_dispatch_caps(uint32_t cap[3], const uint32_t device[3]) noexcept {
    for (int i = 0; i < 3; ++i)
        cap[i] = std::min(cap[i], std::max<uint32_t>(1u, device[i]));
}

} // namespace host::gfx
