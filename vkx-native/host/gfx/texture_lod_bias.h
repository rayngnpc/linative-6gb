#pragma once

// Texture LOD bias for a lowered render resolution (developer switch, GFX_TEXTURE_LOD_BIAS below) and the title's
// own sampler bias, counted (always on).
//
// When an upscaler renders below the output resolution, texture derivatives belong to the smaller render target, so
// textures are sampled from a coarser mip than the output would use. Upscaler integrations commonly lower the bias by
// log2(render width / output width) to keep texture detail at the output's level (NVIDIA's DLSS programming guide
// recommends a negative mip bias of that kind; FSR's documentation suggests the same with an extra -1). Whether the
// title already does this is what the counters below are for.
//
// GFX_TEXTURE_LOD_BIAS (the runner sets it from the launcher's developer switch NATIV64_VKX_TEXTURE_LOD_BIAS, with
// auto already resolved): unset/off (default, the title's bias as given), a number added to every eligible sampler's
// bias (for example -0.585 for 67%, -1), or auto (log2 of NATIV64_VKX_UPSCALER_SCALE when an upscaler is set and the scale is
// below 1, else 0; for runs without the runner). Read once per process; samplers are made once per distinct state, so
// a change needs a restart. Only samplers with mips and a filtered minification take it (not point/no-mip, not depth
// compare).

#include <cstdint>
#include <string_view>

#include "gfx/desc/hw_descriptors.h"

namespace host::gfx {

struct TextureLodBiasSetting {
    enum class Mode : uint8_t { Off, Auto, Fixed };
    Mode mode = Mode::Off;
    float value = 0.0f; // Fixed only
    bool valid = true;  // false: the text was not off/auto/a number (treated as off)
};

TextureLodBiasSetting parse_texture_lod_bias(std::string_view text) noexcept;

// The bias to add: Fixed -> value; Auto -> log2(scale) when `upscaler` names one (not empty, not "off") and 0 < scale
// < 1; otherwise 0. `scale_text` is NATIV64_VKX_UPSCALER_SCALE as given.
float resolve_texture_lod_bias(const TextureLodBiasSetting& s, std::string_view upscaler,
                               std::string_view scale_text) noexcept;

// Whether a title sampler takes the added bias: mips with a filtered minification, no depth compare.
bool texture_lod_bias_applies(const DecodedSamplerState& st) noexcept;

// The sampler's bias with `add`, kept inside +-max_bias (the device's maxSamplerLodBias; <= 0: no clamp).
float biased_lod(float title_bias, float add, float max_bias) noexcept;

// Process-wide: the resolved addition (from the environment, once; logs one run_config line).
float texture_lod_bias_add() noexcept;

// Counts a title sampler creation (every call, hits included) by its own bias; logs the distribution when a new bias
// value appears and at 256, 512, 1024, ... creations. Two relaxed atomics per call once a value is known.
void note_title_sampler_bias(const DecodedSamplerState& st) noexcept;

} // namespace host::gfx
