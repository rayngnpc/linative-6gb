#pragma once

// Pipeline build descriptors, GPL stage descriptors, and VkBackendConfig.

#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gfx/memory/gpu_memory.h"
#include "gfx/ngx_dlss.h"
#include "gfx/pipeline_binary_store.h"
#include "gfx/translate.h"
#include "gfx/vk_config.h"
#include "gfx/vk_present_timing.h"

struct SDL_Window;
union SDL_Event;

namespace host::gfx {

struct GraphicsPipelineDesc;
// The vertex-input slot of the game's stand-in element (q22: an input the declaration lacks reads slot 31, offset 0,
// per instance), bound by the layer to a constant (0, 0, 0, 1): float at offset 0, integer at kStandInIntegerOffset.
inline constexpr uint32_t kStandInVertexSlot = 31;
inline constexpr uint32_t kStandInIntegerOffset = 16;
// What build_graphics (d3d12_xs.cpp) hands the device to create a graphics pipeline.
struct HeapGraphicsPipeline {
    struct Stage {
        VkShaderStageFlagBits stage = VK_SHADER_STAGE_VERTEX_BIT;
        const std::vector<uint32_t>* spirv = nullptr;
        const std::vector<std::pair<uint32_t, uint32_t>>* specialisation = nullptr;
        bool full_subgroups = false;         // a mesh stage (design 5.9): each half of a wave one whole subgroup
        uint32_t required_subgroup_size = 0; // 0: any
        bool native_v1 = false;              // maps set 3 (native_binding_abi.h); the SPIR-V's own say when present
    };
    Stage stages[6];
    uint32_t stage_count = 0;
    // A mesh pipeline: no vertex input and no input assembly; the list's topology and vertex strides do not apply.
    bool mesh = false;
    const GraphicsPipelineDesc* desc = nullptr; // fixed state, formats, dynamic states
    std::vector<VkVertexInputAttributeDescription> attributes;
    std::vector<VkVertexInputBindingDescription> bindings;              // strides are dynamic (IASetVertexBuffers)
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; // its class; the list's value is dynamic
    uint32_t patch_control_points = 0;
    // GDK-GFX-01: when true, set static pSampleMask = 0xFFFFFFFF so dynamic OMSetSampleMaskX can override/enable
    // samples independently per pixel in a 2x2 quad even when the PSO's static sample_mask cleared bits.
    bool quad_sample_mask = false;
};

// Descriptions for the four VK_EXT_graphics_pipeline_library parts (areas/design/pipeline-miss.md).
struct GplVertexInputDesc {
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
};
struct GplPreRasterDesc {
    HeapGraphicsPipeline::Stage stages[4];
    uint32_t stage_count = 0;
    VkPolygonMode polygon_mode = VK_POLYGON_MODE_FILL;
    bool depth_clamp_enable = false;
    uint32_t conservative_raster = 0;
    uint32_t patch_control_points = 0;
};
struct GplFragmentShaderDesc {
    bool has_stage = false;
    HeapGraphicsPipeline::Stage stage{};
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool sample_shading = false;
    float min_sample_shading = 0.0f;
    bool descriptor_free = false; // An internal shader that can link with either pre-raster root ABI.
};
struct GplFragmentOutputDesc {
    uint32_t color_format_count = 0;
    VkFormat color_formats[8]{};
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat stencil_format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool alpha_to_coverage = false;
    VkSampleMask sample_mask = 0xFFFFFFFFu;
    bool logic_op_enable = false;
    VkLogicOp logic_op = VK_LOGIC_OP_NO_OP;
    VkPipelineColorBlendAttachmentState attachments[8]{};
};
struct ComputeBinaryRestoreDesc {
    bool full_subgroups = false;
    uint32_t required_subgroup_size = 0;
    const std::vector<std::pair<uint32_t, uint32_t>>* specialisation = nullptr;
    bool native_v1 = false; // maps set 3 (native_binding_abi.h)
};

enum class WindowMode : uint8_t {
    Auto = 0,
    Visible = 1,
    Hidden = 2,
    Headless = 3,
};

// The GPU memory component's video-memory budget on a device-local heap of `heap_bytes`:
// the heap less a quarter of it, and at least 2 GiB, for the layer's own images (targets, textures, the swapchain)
// and the desktop. Never 0, which would turn eviction and the return of free blocks off.
inline uint64_t vram_budget_for_heap(uint64_t heap_bytes) {
    const uint64_t reserve = std::max<uint64_t>(heap_bytes / 4, 2ull << 30);
    return heap_bytes > reserve + (1ull << 30) ? heap_bytes - reserve : std::max<uint64_t>(heap_bytes / 2, 1);
}

// Our header in front of the driver's pipeline-cache data on disk: a file without it (made before the cache was
// created ahead of the device's first pipeline, so possibly holding records the driver cannot decompress) is not
// loaded.
inline constexpr char kPipelineCacheHeader[32] = "vkx-host vk pipeline cache v2";

struct VkBackendConfig {
    bool rtx_compat = false; // resolved from the physical device, not the name filter
    WindowMode window_mode = WindowMode::Auto;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool enable_validation = true;
    // Vulkan Synchronization Validation (VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT +
    // syncval_submit_time_validation); implies validation. Off by default (zero overhead when off).
    bool enable_sync_validation = false;
    bool log_probes = false;
    std::string window_title = "vkx-host";
    // Optional path to a PNG window icon (empty: none), loaded via SDL_LoadPNG + SDL_SetWindowIcon.
    std::string window_icon_path;
    // The screen to open on, by connector name (SDL_HINT_VIDEO_DISPLAY_PRIORITY), full screen there; empty: none.
    std::string output_name;
    // The driver's pipeline cache on disk (empty: none), loaded before the device's first pipeline (initialize).
    std::string pipeline_cache_file;
    // Mixed into PipelineBinaryStore's alias keys (console key -> content key) so bumping xlat::kVersion (or toggling
    // loop-guard) re-translates on the first hit while keeping unchanged compiled pipeline binaries on disk.
    uint64_t translator_version = 0;
    // Standalone tools and tests: initialize() (and start()) first overlay the GFX_* environment on this config
    // (apply_standalone_env, vk_config_env.cpp). A host that builds its whole config from its own settings sets this
    // false, and nothing in gfx/ reads the environment.
    bool read_standalone_env = true;

    // ------------------------------------------------ the GPU memory component (memory::Options)
    // true: `memory` goes to the component as given (the layer still sets what it owns: enable_rt_build_inputs from
    // the negotiated device, and describe_code / vram_budget_bytes when left empty / 0). false: built from the
    // convenience fields below.
    bool use_explicit_memory_options = false;
    memory::Options memory;
    // Checking build of the GPU memory component (copied pages read-only for the CPU).
    bool memory_write_guard = false;
    uint64_t staging_pool_cap_bytes = 0; // 0: clamp(host RAM / 32, 256 MiB, 1 GiB) (GFX_STAGING_POOL_MB)
    // Video memory the GPU memory component may hold before it evicts and returns free blocks. 0: steered by the
    // live VK_EXT_memory_budget headroom (memory::kLiveVramBudget).
    uint64_t memory_vram_budget = 0;
    // false: never read new card mappings in before their first copy (memory::Options::rebar_prefault turns off too;
    // GFX_REBAR_PREFAULT=0).
    bool memory_rebar_prefault = true;

    // ------------------------------------------------ device features
    // Opt-in native Vulkan NVIDIA NGX DLSS Super Resolution & Frame Generation. 100% OFF by default (zero NGX init or
    // extra extensions).
    bool anti_lag = false, motion_fg = false, amd_fg = false, intel_fg = false;
    AntiLagPacer anti_lag_pacer = AntiLagPacer::Auto; // with anti_lag (vk_config.h)
    uint32_t fsr = 0;
    float fsr_scale = 0;
    int (*anr_worker)(void (*)(void*, const uintptr_t*), void*, void* (*)(const char*)) = nullptr;
    uint32_t anr_generated = 0;
    std::string fsr_library, fsr_assets, radeon_fg_dir;
    DlssSrMode dlss_sr_mode = DlssSrMode::Off;
    DlssFgMode dlss_fg_mode = DlssFgMode::Off;
    bool dlss_rr = false; // Opt-in DLSS 4 Ray Reconstruction (requires dlss_sr_mode != Off + RR-capable GPU)
    bool dlss_rr_spatial_bypass = false; // Bypass redundant console spatial denoisers when dlss_rr is active
    bool dlss_nr = false; // Opt-in DLSS 5 Neural Rendering (DLSSNR / NGX Feature 18; post-tonemap pre-HUD)
    // Optional NVSDK_NGX_DLSS_Hint_Render_Preset override for SR (0 = SDK default, which selects Blackwell Transformer
    // presets K/L/M automatically; 10=J, 11=K, 12=L, 13=M).
    uint32_t dlss_render_preset = 0;
    // Optional NVSDK_NGX_RayReconstruction_Hint_Render_Preset override for RR (0 = SDK default; 4=D, 5=E, 6=F).
    uint32_t dlss_rr_render_preset = 0;
    // Optional DLSSNR.Hint.Render.Preset override for DLSS 5 NR (0 = shipping default; 1=A, 2=B, 3=C, 4=D).
    uint32_t dlss_nr_render_preset = 0;
    // Official DLSSNR.Intensity in [0.0, 1.0] (1.0 = full neural rendering blend).
    float dlss_nr_intensity = 1.0f;
    // DLSSNR.LocalToneStrength in [0.0, 1.0] (neural lighting/color/tone blend).
    float dlss_nr_local_tone_strength = 1.0f;
    // DLSSNR.LocalStructureStrength in [0.0, 1.0] (neural surface/texture detail blend).
    float dlss_nr_local_structure_strength = 1.0f;
    // DLSSNR.SkinStructureStrength in [0.0, 1.0] (skin/face detail blend; activates auto-mask when != structure).
    float dlss_nr_skin_structure_strength = 1.0f;
    // DLSSNR.UseAutoMask (enables built-in scene/skin mask for separate skin vs. surface structure).
    bool dlss_nr_auto_mask = false;
    // DLSSNR.Style (model style conditioning index, clamped by nvngx_dlssnr.dll to the active model's range).
    uint32_t dlss_nr_style = 0;
    std::string dlss_feature_dir; // empty: /dlss, or local/third-party/dlss/lib/Linux_x86_64/rel near the binary
    std::string dlss_nr_dll_path; // empty: /dlss-nr or local/third-party/dlss-nr/nvngx_dlssnr.dll near the binary
    std::string dlss_data_dir;    // empty: ./ngx

    DeviceConfig device;
    DisplayConfig display;
    PerfConfig perf;
    RtConfig rt;
    PgoConfig pgo;
    DiagConfig diag;
    FaultHistoryConfig fault;
    ProfileConfig profile;
    FrameCaptureConfig capture;
    NvPerfRequest nvperf;

    // DIAGNOSIS ONLY, off by default (vkx-host --continue-past alias, or all): a read of an uninitialised spoiled
    // aliased placed resource logs the pair once (with formats, sizes, backing, and recent events) and continues
    // instead of stopping the run. Ordinary runs always stop loudly.
    bool continue_past_alias = false;
    bool stop_on_sampler_fault = false;
    // Turns a guest code address into "(module+rva)" for loud stops and the memory component's reports.
    std::function<std::string(uint64_t)> describe_code;
    // The host's per-event hook (the input component's contract): pump_window_events hands it every event
    // SDL_PollEvent returns, on the main thread, before the device's own handling. Null: none.
    void (*on_window_event)(const SDL_Event*) = nullptr;
    bool (*keep_cursor_visible)() = nullptr;
    // vkx: true while the host wants the desktop cursor shown over the window (vkx_window_show_cursor), over
    // cursor_policy. Null: never.
    bool (*host_cursor_shown)() = nullptr;
    // Optional clean-exit hook invoked on the main thread when the user closes the window (SDL_EVENT_QUIT or
    // SDL_EVENT_WINDOW_CLOSE_REQUESTED). Null: ignore close requests.
    void (*on_window_close)() = nullptr;
    // vkx: called on the main thread after pump_window_events has handed out its events (a host applies window
    // requests of its own there, e.g. the relative mouse mode). Null: none.
    void (*after_window_events)(SDL_Window* window) = nullptr;
    // vkx: the shared port's diagnostic hotkeys (F9 capture burst, F10 conservative barriers). Off when the host
    // takes the window's keys (nativ64's F10 releases the mouse).
    bool diag_hotkeys = true;
    // vkx: F7 takes the next two frames' passes into the frame capture (when it has a folder), whatever diag_hotkeys.
    bool capture_hotkey = false;
    std::string performance_dir;
    bool performance_history = false;
    // vkx: the desktop cursor over the window outside the relative mouse mode. 0: the shared port's own rule (shown,
    // hidden after idle time on a focused window); 1: always hidden (nativ64's default); 2: always shown.
    int cursor_policy = 0;
    // Optional main-thread hotkey callbacks (F12 screenshot, F9 performance HUD step). Null: pass keys through.
    void (*on_screenshot_hotkey)() = nullptr;
    void (*on_hud_toggle_hotkey)() = nullptr;
    // the in-game settings menu (F10). Called first with every keyboard / mouse event of a visible
    // window: kind 0 a key (SDL scancode), 1 a mouse event. 0: not the menu's, 1: consumed (the game never sees it),
    // 2: consumed and the menu just opened (the window lets go of the keys the game holds).
    int (*on_menu_input)(int kind, uint32_t scancode, bool down, bool repeat) = nullptr;
    // Whether the menu wants typed text now: the window's text input runs only then. Null: never.
    bool (*menu_text_wanted)() = nullptr;
    // Typed text (UTF-8) of a visible window, before the game sees it. True: the menu took it. Null: none.
    bool (*on_menu_text)(const char* text) = nullptr;
    // Optional hook invoked when PresentX changes the game content size or normalized [0, 1] letterbox/pillarbox
    // viewport rectangle inside the swapchain/window. Null: none.
    void (*on_present_viewport)(uint32_t src_w, uint32_t src_h, float vp_x0, float vp_y0, float vp_w,
                                float vp_h) = nullptr;
};

// Overlays the GFX_* environment of a standalone tool or test on `cfg` (only variables that are set change a field;
// WindowMode::Auto is resolved from GFX_HEADLESS, GFX_WINDOW_HIDDEN and the display variables). The one place gfx/
// reads the environment (vk_config_env.cpp). Applies nothing when cfg.read_standalone_env is false.
// Clears read_standalone_env once applied.
void apply_standalone_env(VkBackendConfig& cfg);
// The settings menu's key from a gamepad (any thread): queued for the window thread, which hands it to on_menu_input
// as a key (HID usage) and never to the game, whether the menu takes it or not. False before the window's events
// are up.
bool push_menu_pad_key(uint32_t scancode, bool down, bool repeat);
// GFX_ANTI_LAG_PACER (read whatever read_standalone_env says, an A/B switch over the host's setting): auto, driver or
// vkx sets anti_lag_pacer and turns anti_lag on; off turns anti_lag off (vk_config.h AntiLagPacer).
void apply_anti_lag_pacer_env(VkBackendConfig& cfg);
// Mesa's own MESA_VK_WSI_DEBUG (read whatever read_standalone_env says): set by the player, vkx never changes it.
bool mesa_wsi_debug_set() noexcept;
// MESA_VK_WSI_DEBUG=buffer for every Vulkan instance created from here on (Mesa reads it when an instance enumerates
// its devices): the driver's copy path for a swapchain its direct path refuses (wsi_probe.h).
void use_mesa_wsi_copy_path() noexcept;
// Of those, only the variables a host that builds its own config delegates to this layer: the device's choice and
// window (GFX_VK_DEVICE, GFX_VK_VALIDATION, GFX_VK_SYNCVAL, GFX_HEADLESS, GFX_WINDOW_HIDDEN), checks (GFX_CHECK_*,
// GFX_MAP_SYNC, GFX_FAULT_*, GFX_STOP_ON_MIP_UNDERFILL, GFX_DEVICE_LOSS_GRACE_S), logs (GFX_LOG_*, GFX_DEBUG_LABELS),
// captures (GFX_CAPTURE_*, GFX_DUMP_FRAMES_*), profiles (GFX_GPU_BRACKETS, GFX_GPU_OP*, GFX_STUTTER_THRESHOLD_US),
// counters (GFX_NVPERF*), DLSS folders, and the performance and PGO switches no host setting owns. Never a host-owned
// setting (GFX_BREADCRUMBS, VKX_TIMELINE_FRAMES, the PerfConfig/RtConfig/PgoConfig switches host::app maps, queues,
// VRS, vsync). Reads regardless of read_standalone_env, and leaves it as it is.
void apply_standalone_diag_env(VkBackendConfig& cfg);
// One boolean setting as apply_standalone_env would read it: `configured`, or the variable `name` when cfg reads the
// environment (queries made before a device exists).
bool standalone_env_flag(const VkBackendConfig& cfg, const char* name, bool configured);

// Converts raw Vulkan GPU timestamp ticks to nanoseconds without 53-bit double quantization on epoch-sized clocks
// (GFX-B12): uses exact integer identity at period == 1 ns and 64-bit-significand long double otherwise.
inline uint64_t gpu_ticks_to_ns(uint64_t ticks, double period_ns) noexcept {
    if (period_ns <= 0.0)
        return 0;
    if (period_ns == 1.0)
        return ticks;
    return static_cast<uint64_t>(static_cast<long double>(ticks) * static_cast<long double>(period_ns));
}

// Subtracts raw Vulkan GPU timestamp ticks before scaling by timestampPeriod, honoring queue-family timestampValidBits
// wraparound so short (1..255 ns) durations on epoch-sized clocks are never quantized to 0 or 256 ns (GFX-B12).
inline uint64_t gpu_ticks_delta_ns(uint64_t t0, uint64_t t1, uint32_t valid_bits, double period_ns) noexcept {
    if (period_ns <= 0.0 || valid_bits == 0)
        return 0;
    uint64_t dt = 0;
    if (valid_bits >= 64) {
        dt = t1 >= t0 ? (t1 - t0) : 0;
    } else {
        const uint64_t mask = (1ull << valid_bits) - 1ull;
        const uint64_t diff = ((t1 & mask) - (t0 & mask)) & mask;
        dt = (diff <= (mask >> 1)) ? diff : 0;
    }
    return gpu_ticks_to_ns(dt, period_ns);
}

} // namespace host::gfx
