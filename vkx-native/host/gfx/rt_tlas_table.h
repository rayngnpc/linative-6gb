#pragma once

// Native ray tracing O(1) per-TLAS native-address slot constants.
//
// Each owned TLAS allocation is assigned a persistent 8-byte GPU-ordered slot in RtManager's slot buffer holding its
// current native VkAccelerationStructureKHR device address (0 = empty / immediate miss). D3D12 acceleration-structure
// SRVs (view_dimension == 11) encode the slot's canonical 48-bit Vulkan device address in words[0..1]; translated
// shaders load the u64 address in O(1) via PhysicalStorageBuffer64 without set 2 binding 6, guest VA keys, or any
// < 2^40 address ceiling.

#include <cstdint>

namespace host::gfx {

inline constexpr uint32_t kRtTlasSlotAlignment = 8u;
inline constexpr uint32_t kRtTlasSlotBaseOffset = 256u; // reserve [0..255] so valid slot BDAs have non-zero bits [39:8]
inline constexpr uint32_t kRtTlasMaxSlots = 1024u;      // persistent slots per RtManager (8 KiB VRAM)

} // namespace host::gfx
