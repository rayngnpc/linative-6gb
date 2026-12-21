#pragma once

// Opt-in live-game seam connecting the title's FidelityFX Super Resolution boundary (object 7 +
// amd_fidelityfx_loader_xbox.dll imports) to native Vulkan NVIDIA NGX DLSS Super Resolution.
// 100% dormant when DLSS SR is off: zero code patches and zero import interception.

#include <cstdint>
#include <string>

#include "gfx/vk_backend.h"

namespace host {
class ImportRegistry;
struct PeImage;
class PeLoader;
} // namespace host

namespace host::app {

inline constexpr uint64_t kFfxDescTypeUpscaleCreate = 0x10000ull;
inline constexpr uint64_t kFfxDescTypeUpscaleDispatch = 0x10001ull;
inline constexpr uint64_t kFfxDescTypeUpscaleGetJitterPhaseCount = 0x10004ull;
inline constexpr uint64_t kFfxDescTypeUpscaleGetJitterOffset = 0x10005ull;
inline constexpr uint64_t kFfxDescTypeUpscaleGetGpuMemoryUsage = 0x10008ull;
inline constexpr uint64_t kFfxDescTypeUpscaleVersion = 0x1000bull;
inline constexpr uint64_t kFfxDescTypeBackendXbox = 0x01000002ull;

inline constexpr uint32_t kFfxUpscaleFlagHdr = 1u << 0;
inline constexpr uint32_t kFfxUpscaleFlagDisplayResMv = 1u << 1;
inline constexpr uint32_t kFfxUpscaleFlagMvJittered = 1u << 2;
inline constexpr uint32_t kFfxUpscaleFlagDepthInverted = 1u << 3;
inline constexpr uint32_t kFfxUpscaleFlagDepthInfinite = 1u << 4;
inline constexpr uint32_t kFfxUpscaleFlagAutoExposure = 1u << 5;

inline constexpr uint32_t kFfxReturnOk = 0u;
inline constexpr uint32_t kFfxReturnError = 1u;
inline constexpr uint32_t kFfxReturnErrorUnknownDescType = 2u;
inline constexpr uint32_t kFfxReturnErrorParameter = 4u;

struct FfxApiHeader {
    uint64_t type = 0;
    FfxApiHeader* pNext = nullptr;
};

struct FfxCreateContextDescUpscale {
    FfxApiHeader header{};
    uint32_t flags = 0;
    uint32_t max_render_width = 0;
    uint32_t max_render_height = 0;
    uint32_t max_upscale_width = 0;
    uint32_t max_upscale_height = 0;
    void* fp_message = nullptr;
};

struct FfxQueryDescUpscaleGetJitterPhaseCount {
    FfxApiHeader header{};
    uint32_t render_width = 0;
    uint32_t display_width = 0;
    int32_t* out_phase_count = nullptr;
};

struct FfxQueryDescUpscaleGetJitterOffset {
    FfxApiHeader header{};
    int32_t index = 0;
    int32_t phase_count = 0;
    float* out_x = nullptr;
    float* out_y = nullptr;
};

struct FfxApiEffectMemoryUsage {
    uint64_t total_usage_in_bytes = 0;
    uint64_t aliasable_usage_in_bytes = 0;
};

struct FfxQueryDescUpscaleGetGpuMemoryUsage {
    FfxApiHeader header{};
    FfxApiEffectMemoryUsage* gpu_memory_usage = nullptr;
};

struct FfxApiResource {
    void* resource = nullptr;
    uint8_t desc[0x20]{};
    uint32_t state = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(FfxApiResource) == 0x30);

struct FfxDispatchDescUpscale {
    FfxApiHeader header{};                     // +0x00
    void* command_list = nullptr;              // +0x10
    FfxApiResource color{};                    // +0x18
    FfxApiResource depth{};                    // +0x48
    FfxApiResource motion_vectors{};           // +0x78
    FfxApiResource exposure{};                 // +0xa8
    FfxApiResource reactive{};                 // +0xd8
    FfxApiResource transparency_composition{}; // +0x108
    FfxApiResource output{};                   // +0x138
    float jitter_x = 0.0f;                     // +0x168
    float jitter_y = 0.0f;                     // +0x16c
    float mv_scale_x = 1.0f;                   // +0x170
    float mv_scale_y = 1.0f;                   // +0x174
    uint32_t render_width = 0;                 // +0x178
    uint32_t render_height = 0;                // +0x17c
    uint32_t upscale_width = 0;                // +0x180
    uint32_t upscale_height = 0;               // +0x184
    uint8_t enable_sharpening = 0;             // +0x188
    uint8_t pad_189[3]{};
    float sharpness = 0.0f;        // +0x18c
    float frame_time_delta = 0.0f; // +0x190
    float pre_exposure = 1.0f;     // +0x194
    uint8_t reset = 0;             // +0x198
    uint8_t pad_199[3]{};
    float camera_near = 0.0f;          // +0x19c
    float camera_far = 0.0f;           // +0x1a0
    float camera_fov_y = 0.0f;         // +0x1a4
    float view_space_to_meters = 0.0f; // +0x1a8
    uint32_t flags = 0;                // +0x1ac
};

// Optional test hooks overriding the default host::gfx / real-FFX backend calls.
struct DlssSeamHooks {
    using FnFfxCreate = uint32_t(__attribute__((ms_abi)) *)(void** ctx, FfxApiHeader* desc, const void* mem_cb);
    using FnFfxQuery = uint32_t(__attribute__((ms_abi)) *)(void** ctx, FfxApiHeader* desc);
    using FnFfxDispatch = uint32_t(__attribute__((ms_abi)) *)(void** ctx, FfxApiHeader* desc);
    using FnFfxDestroy = uint32_t(__attribute__((ms_abi)) *)(void** ctx, const void* mem_cb);

    FnFfxCreate real_create = nullptr;
    FnFfxQuery real_query = nullptr;
    FnFfxDispatch real_dispatch = nullptr;
    FnFfxDestroy real_destroy = nullptr;

    bool (*query_optimal)(uint32_t out_w, uint32_t out_h, uint32_t& render_w, uint32_t& render_h,
                          float& sharpness) = nullptr;
    uint64_t (*query_vram_bytes)() = nullptr;
    bool (*create_context)(const host::gfx::DlssContextCreateDesc& desc) = nullptr;
    void (*destroy_context)(uint64_t ctx_id) = nullptr;
    bool (*record_evaluate)(void* cmd_list, host::gfx::DlssEvaluateDesc desc) = nullptr;
    host::gfx::Image* (*resolve_resource_image)(void* com_resource) = nullptr;
    bool (*alloc_phys_pages)(uint32_t flags, uint64_t* count, uint64_t* frames) = nullptr;
    bool (*read_current_viewport_camera)(host::gfx::CameraMatricesSnapshot& out) = nullptr;
    uint64_t (*current_frame_number)() = nullptr;
    bool (*is_session_loading_postfx)() = nullptr;
    void (*note_hook_drop)(const char* hook, const char* reason) = nullptr;
};

// Stock Xbox Series X RT-pool physical frame count (11,360 x 64 KiB = 710.0 MiB in sub_141d488a0).
inline constexpr uint64_t kStockSeriesXRtPoolFrames = 0x2c60ull;

// Tag for synthetic unique RT-pool frame IDs populated by dlss_alloc_rt_pool_frames() with zero physical memfd pages.
// grcRtPool_CommitGroup only compares frame IDs to build its alias list; memPagePool_MapGraphicsPage is patched to ret.
inline constexpr uint64_t kSyntheticRtPoolFrameTag = 0x5254000000000000ull;

// Independent RT-pool virtual chunk unit (1024 x 64 KiB = 64 MiB) for capacity sizing & reporting.
inline constexpr uint64_t kRtPoolChunkFrames = 1024ull;

// Default generous virtual RT-pool capacity (0x5400 = 21,504 x 64 KiB = 1,344 MiB = 21 x 64 MiB chunks).
// This is a baseline. Larger render sizes raise it without backing unused chunks in VRAM.
inline constexpr uint64_t kDefaultVirtualRtPoolFrames = 0x5400ull;

// The synthetic frame array's size: graphics.rt-pool-grow raises the game's reserved count up to it (0x20000 x 64 KiB
// = 8 GiB of page IDs, 1 MiB of host memory). The array is filled once at boot and never moves, so the commit's
// readers (graphics.dlss-rt-pool-readers) can hold its pointer while the count grows.
inline constexpr uint64_t kRtPoolReserveFrames = 0x20000ull;

// What graphics.rt-pool-grow found for one commit: whether the group fits (after growing if it had to), and the
// reserved count before and after.
struct RtPoolGrowth {
    bool fits = false;
    bool grew = false;
    uint64_t asked_frames = 0;
    uint64_t held_before = 0;
    uint64_t held_after = 0;
    uint64_t reserve = 0; // frames the array holds (0: the array is not vkx's, so the count cannot grow)
};
// Called from grcRtPool_CommitGroup's capacity check with the group's peak bytes and the game's reserved-page count.
// Within the count: fits. Above it, while the synthetic array is vkx's and holds enough: raises *held to the need
// rounded up to a 64 MiB chunk (capped at the array) and fits. Otherwise does not fit (the game's int3 follows).
RtPoolGrowth dlss_rt_pool_grow(uint64_t* held, uint64_t asked_bytes) noexcept;

// Aligns a queried DLSS optimal render width to a multiple of 16 pixels (clamped within [16, max_dim & ~15]).
// Half-res stochastic reflection ray-binning (`#24426 CS_RayBudgeting_Cull_RayBinning`, 8x8 workgroups) gates its
// `tid = 0..7` (`LocalID.y == 0, LocalID.x == 0..7`) LDS-to-`u40` atomic flush on `x < half_w && y < half_h`, while
// `#24431 CS_GenerateRayBins` uses `tid < 8` unconditionally. Whenever `render_w % 16 == 8` (e.g. `1704 -> half_w=852`,
// `852 % 8 == 4`), `tid = 4..7` in the rightmost 8x8 column are out-of-bounds, dropping below-horizon octant bins 4..7
// from `#24426`, overflowing `#24431`, and leaving random rightmost 8x8 tiles unwritten (exposing aliased RT-pool
// garbage as neon orange/blue blocks on glass/reflections). Stock console widths (1280, 1920, 2560, 3840) are all
// multiples of 16.
uint32_t dlss_align_rage_render_width(uint32_t dim, uint32_t max_dim) noexcept;

// Aligns a queried DLSS optimal render height to a multiple of 8 pixels (clamped within [8, max_dim & ~7]).
// RAGE allocates 1/2, 1/4, and 1/8 scene/reflection targets with mixed floor (`h >> k`) and ceil
// (`(h + (1<<k)-1) >> k`) formulas; stock console heights (720, 1080, 1440, 2160) are all multiples of 8 (1080 is
// not a multiple of 16, and `LocalID.y == 0` in `#24426` is always in-bounds as long as `half_h` is even).
uint32_t dlss_align_rage_render_dim(uint32_t dim, uint32_t max_dim) noexcept;

// Computes the required 64-KiB RT-pool physical frame count for Object 7's internal render dimensions
// (stock Series X is 0x2c60 = 710.0 MiB, which fits <=1920x1080 render; Quality 2560x1440 requires 718.5 MiB
// and native 3840x2160 HDR can exceed 1.6 GiB).
uint64_t dlss_rt_pool_frames_for_render(uint32_t render_w, uint32_t render_h) noexcept;

// Queries the virtual 64-KiB RT-pool frame capacity to reserve in 64 MiB chunks (defaults to
// kDefaultVirtualRtPoolFrames = 0x5400 / 1,344 MiB, overridable by dlss_seam_set_rt_pool_mb, and always at least the
// active DLSS SR render requirement for `output_w x output_h`).
uint64_t dlss_seam_query_rt_pool_target_frames(uint32_t output_w = 3840u, uint32_t output_h = 2160u);
// The launch configuration's rt_pool_mb (710..4096 MiB; 0: the default capacity). Process-wide, set at start-up.
void dlss_seam_set_rt_pool_mb(uint32_t mb);
// Optional callback fired when ffxCreateContext creates an owned DLSS context (used to tune console RT denoisers).
void dlss_seam_set_on_create_callback(void (*fn)()) noexcept;
// Optional callback reading the calling render thread's active grcViewport camera matrices (TLS->current_viewport at
// CRenderPhasePostFX_Draw 0x1404adbcb) so DLSS-RR/FG evaluate consume frame-N matrices rather than a racy update-thread
// snapshot.
void dlss_seam_set_camera_reader(bool (*fn)(host::gfx::CameraMatricesSnapshot& out)) noexcept;
// Optional callback detecting CRenderer_DrawSessionLoading (0x144fd1ef7, mode 5) calling PostFX_Draw(-1) outside a
// draw-list command so DLSS resets temporal history across the loading transition.
void dlss_seam_set_session_loading_detector(bool (*fn)()) noexcept;

// Applies graphics.dlss-fsr-slot15 (0x1428f0700 -> dlss_fsr_slot15_reuse_history); implemented in view.cpp.
bool apply_dlss_fsr_slot15_patch(host::PeLoader& loader, host::PeImage& exe, std::string& err);

// Records the bound .bss pointer slot (mem_graphics_physical_frames) and expanded frame count for
// dlss_alloc_rt_pool_frames(); called by apply_dlss_exe_patches() in view.cpp once the named RT-pool patches bind.
void dlss_seam_configure_rt_pool_target(uint64_t** ptr_slot, uint64_t frame_count);

// Installs the 4 EXE-facing amd_fidelityfx_loader_xbox.dll import wrappers (call after mapping the loader DLL and
// before load_main, ONLY when host::gfx::dlss_sr_active() is true).
bool install_dlss_ffx_hooks(host::PeLoader& loader, const host::PeImage& ffx_loader_dll, host::ImportRegistry& registry,
                            std::string& err);

// Direct MS-ABI entry points exposed for named code-patch jump tables (view.cpp) and unit testing.
uint32_t __attribute__((ms_abi)) dlss_ffx_create_context(void** context, FfxApiHeader* desc, const void* mem_cb);
uint32_t __attribute__((ms_abi)) dlss_ffx_query(void** context, FfxApiHeader* desc);
uint32_t __attribute__((ms_abi)) dlss_ffx_dispatch(void** context, FfxApiHeader* desc);
uint32_t __attribute__((ms_abi)) dlss_ffx_destroy_context(void** context, const void* mem_cb);
void __attribute__((ms_abi)) dlss_sizing_slot10(void* self, uint32_t* out_w, uint32_t* out_h, uint32_t supply_w,
                                                uint32_t supply_h);
// MS-ABI wrapper for gfxFsrUpscaler vtable slot 15 (gfxFsrUpscaler_SetHistoryAsAlternateOutput 0x1428f0700): replays
// stock `self->result.alternate_output_rt = self->history_target`, marks the owned DLSS context for temporal reset on
// next dispatch (since slot 15 skips ffxDispatch and jitter advance), and flags unpopulated history loudly.
void __attribute__((ms_abi)) dlss_fsr_slot15_reuse_history(void* self);
// Pure C++ entry for slot-15 UI history reuse notification (returns true when `context` is an owned DLSS context).
bool dlss_seam_on_history_reuse(void* const* context, void* history_target);
uint64_t __attribute__((ms_abi)) dlss_alloc_rt_pool_frames();

// Test support: override hooks and reset owned context state cleanly between tests.
void dlss_seam_set_hooks_for_test(const DlssSeamHooks& hooks);
void dlss_seam_set_rt_pool_target_for_test(uint64_t** ptr_slot, uint64_t frame_count);
void dlss_seam_reset_for_test();
size_t dlss_seam_owned_context_count_for_test();

// vkx: install_dlss_ffx_hooks per import (dlss_seam.cpp).
void* dlss_ffx_wrap_import(const char* name, void* real) noexcept;
bool dlss_ffx_wrapped_complete() noexcept;

} // namespace host::app
