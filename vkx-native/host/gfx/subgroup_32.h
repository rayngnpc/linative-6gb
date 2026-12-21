#pragma once

// Translations are written for 32-lane subgroups (translator.md: a wave-64 program runs as two 32-lane halves). A
// driver whose default subgroup is wider (RADV: 64 for compute, pixel and geometry stages) runs them 32 wide in the
// stages it lets a pipeline ask for a size. These two functions are that rule, kept free of the device so a test can
// state it: subgroup_32_stages() at device creation, subgroup_32_for() per translation.

#include <vulkan/vulkan.h>

#include <cstdint>

namespace host::gfx {

// Bits of DeviceCaps::subgroup_32_stages and TranslationFacts::device_subgroup_32_stages.
inline constexpr uint8_t kSubgroup32Compute = 1u;
inline constexpr uint8_t kSubgroup32Pixel = 2u;
inline constexpr uint8_t kSubgroup32Mesh = 4u;

// The stages whose translations ask for 32 lanes: none when the driver's default (VkPhysicalDeviceVulkan11Properties::
// subgroupSize) is 32 or less or 32 is out of [minSubgroupSize, maxSubgroupSize]; otherwise those of compute, pixel and
// mesh in requiredSubgroupSizeStages. NVIDIA reports 32 and gets none. RADV lists no vertex bit, so vertex stages keep
// the driver's size.
constexpr uint8_t subgroup_32_stages(uint32_t default_size, uint32_t min_size, uint32_t max_size,
                                     VkShaderStageFlags required_size_stages) noexcept {
    if (default_size <= 32 || min_size > 32 || max_size < 32)
        return 0;
    return uint8_t(((required_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) ? kSubgroup32Compute : 0u) |
                   ((required_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) ? kSubgroup32Pixel : 0u) |
                   ((required_size_stages & VK_SHADER_STAGE_MESH_BIT_EXT) ? kSubgroup32Mesh : 0u));
}

// The size a translation asks for: its own when it has one (the translator's convergent compute and mesh forms),
// else 32 when its stage bit is in `stages_32`, else 0 (the driver's size).
constexpr uint32_t subgroup_32_for(uint32_t own_size, uint8_t stage_bit, uint8_t stages_32) noexcept {
    if (own_size)
        return own_size;
    return (stages_32 & stage_bit) ? 32u : 0u;
}

} // namespace host::gfx
