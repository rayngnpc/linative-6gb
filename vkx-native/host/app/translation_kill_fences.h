#pragma once

// Programs translated without the GVN Step 7a2 live-range kill fences (xlat TargetCaps::no_state_kill_fences) under
// Safe Vulkan Paths (RTX 30/40). A digest input (CMakeLists.txt VKX_XLAT_DIGEST_INPUTS): a change here moves the
// translator digest.

#include <cstdint>

namespace host::app {

// The ped skinning compute programs (CS_PedStandardSkinning_0..12). A player reports that driver 620.85.02 on an RTX
// 3080 (SM86) miscompiles the OpPhi(..., OpUndef) kill fences in them, clobbering registers still live; the skinned
// peds came out wrong (from a player's RTX 3080 patch, not yet reproduced here). Other programs keep their fences.
constexpr bool kill_fences_exempt(uint64_t program_hash) noexcept {
    switch (program_hash) {
    case 0xeaa0effdca4cea07ull: // CS_PedStandardSkinning_0
    case 0x330ba4112869db7full: // CS_PedStandardSkinning_1
    case 0xca0e9e43369a968eull: // CS_PedStandardSkinning_2
    case 0xdece64119d195f11ull: // CS_PedStandardSkinning_3
    case 0xbc89f1189cb646aaull: // CS_PedStandardSkinning_4
    case 0x12bb61acfbc658daull: // CS_PedStandardSkinning_5
    case 0x86fafd676e28db49ull: // CS_PedStandardSkinning_6
    case 0x82ca64de98e205a6ull: // CS_PedStandardSkinning_7
    case 0xca15f224a44959a7ull: // CS_PedStandardSkinning_8
    case 0xe6359ac2133566e1ull: // CS_PedStandardSkinning_9
    case 0xb21ad0109bc5ffb6ull: // CS_PedStandardSkinning_10
    case 0xdac439545c19c9b5ull: // CS_PedStandardSkinning_11
    case 0x8adb8f8218454d6bull: // CS_PedStandardSkinning_12
        return true;
    default:
        return false;
    }
}

} // namespace host::app
