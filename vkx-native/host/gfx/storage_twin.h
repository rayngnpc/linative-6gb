#pragma once

#include <cstddef>
#include <cstdint>

namespace host::gfx {

// Per-exit fallback attribution for Translator::try_lower_depth_copy (shadowSmartBlit:CS_DepthCopy 23554,
// im:CS_CopyDepth / im:CS_CopyDepthStencil 26688..26689, im:CS_DepthCopy* 26690..26693) and try_lower_depth_upscale
// (postfx:CS_DepthUpscale 23219).
enum class DepthCopyFallbackReason : uint8_t {
    Precondition = 0,
    BinderOrLayout = 1,
    TableBoundsOrUnwitnessable = 2,
    SrvDescriptor = 3,
    UavNotTwin = 4,
    CbvDescriptor = 5,
    ImageOrFormatMismatch = 6,
    ViewMismatch = 7,
    ExtentMismatch = 8,
    LayerBounds = 9,
    SelfOrAliasOverlap = 10,
    Count = 11,
};

const char* depth_copy_fallback_reason_name(DepthCopyFallbackReason reason) noexcept;

void count_twin_dispatch() noexcept;
void count_twin_copy(uint32_t views, uint64_t texels) noexcept;
void count_depth_copy_native_lowered(uint64_t texels) noexcept;
void count_depth_copy_native_fallback(DepthCopyFallbackReason reason) noexcept;
void count_depth_copy_native_not_attempted() noexcept;
void count_depth_upscale_native_lowered(uint64_t texels) noexcept;
void count_depth_upscale_native_fallback(DepthCopyFallbackReason reason) noexcept;
void count_depth_upscale_native_not_attempted() noexcept;
void read_depth_copy_native_counters_for_test(uint64_t out[4]) noexcept;
void read_depth_copy_native_fallback_reasons_for_test(uint64_t out[size_t(DepthCopyFallbackReason::Count)]) noexcept;
void read_depth_upscale_native_counters_for_test(uint64_t out[4]) noexcept;
void read_depth_upscale_native_fallback_reasons_for_test(uint64_t out[size_t(DepthCopyFallbackReason::Count)]) noexcept;

class VkDeviceContext;
void prebuild_twin_convert_pipelines(VkDeviceContext& ctx);
uint64_t twin_convert_pipeline_compiles_for_test() noexcept;

} // namespace host::gfx
