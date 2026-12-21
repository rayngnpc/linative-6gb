#pragma once

// Focused backend telemetry, scratch, DLSS/present, and pass-lowering types used by VkDeviceContext
// (aliased inside VkDeviceContext).

#include <vulkan/vulkan.h>

#include <chrono>
#include <cstdint>
#include <span>
#include <string>

#include "diag/frame_spec.h"
#include "gfx/perf_hud_draw.h"
#include "gfx/ui_draw.h"
#include "gfx/translation_provider.h"
#include "gfx/vk_device_types.h"
#include "gfx/vk_recording.h"

struct SDL_Window;

namespace host::gfx::vk_detail {

struct DeviceScratchStats {
    uint64_t allocs = 0;
    uint64_t reuses = 0;
    uint64_t device_local_allocs = 0;
    uint64_t fallback_host_allocs = 0;
    uint64_t direct_depth_copies = 0;
    uint64_t pooled_bytes = 0;
    uint32_t slab_count = 0;
};

struct DeviceScratchSlab {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t device_address = 0;
    uint64_t capacity = 0;
    uint64_t cursor = 0;
    uint32_t in_flight = 0;
    VkMemoryPropertyFlags memory_props = 0;
    uint64_t generation = 0; // perf-frametime: persistent slabs: bumped on every return (a stale return is ignored)
    uint32_t lent_refs = 0;  // gate 47b: recordings still holding a return callback for it (no trim while > 0)
};

struct DepthCopyPipeEntry {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

enum class DepthZropKind : uint8_t {
    Upscale23219 = 0,
    ShadowCopyArray23554 = 1,
    ImCopy26690 = 2,
    ImDownsample1 = 3,
    ImDownsample2 = 4,
    ImDownsample2HalfWidth = 5,
};

struct DepthZropPipeEntry {
    DepthZropKind kind = DepthZropKind::Upscale23219;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkPipeline pipeline = VK_NULL_HANDLE;
};

using CameraMatricesSnapshot = host::gfx::CameraMatricesSnapshot;

struct DlssFgLastEvalForTest {
    uint32_t depth_subrect_w = 0;
    uint32_t depth_subrect_h = 0;
    uint32_t mv_subrect_w = 0;
    uint32_t mv_subrect_h = 0;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    float camera_fov = 0.0f;
    float camera_aspect = 0.0f;
    bool had_hudless = false;
};

// Tests: inspect host-owned unpacked DLSS-RR G-buffer VkImages for GPU readback verification.
struct DlssRrImagesForTest {
    VkImage diffuse_albedo = VK_NULL_HANDLE;
    VkImage specular_albedo = VK_NULL_HANDLE;
    VkImage normals_roughness = VK_NULL_HANDLE;
    VkImage specular_hit_dist = VK_NULL_HANDLE;
    VkImage reactive_mask = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t reactive_width = 0;
    uint32_t reactive_height = 0;
    bool has_hit_dist = false;
};

struct PresentHudPicture {
    uint64_t frame = 0;                           // the number this present's frame dump is named by
    uint32_t width = 0, height = 0;               // the picture on screen
    uint32_t source_width = 0, source_height = 0; // the game's picture it is made from
};

struct PresentHud {
    std::span<const PerfHudQuad> quads;
    const HudAtlas* atlas = nullptr;
    const HostPicture* picture = nullptr; // drawn under the quads
    const UiFrame* ui = nullptr;          // the host's interface, over the quads (vkx_ui_*)
};

// Tests: deterministic Flip Metering probe for headless MFG verification.
struct PresentMeteringProbe {
    bool is_generated = false;
    uint32_t gen_index = 0;
    bool has_present_config = false;
    uint32_t num_frames_per_batch = 0;
    uint64_t target_ns = 0;
    uint32_t* feedback_out = nullptr;
};

// perf_hud_stats: the running counts at its last call, and the last detail.
struct PerfHudCounts {
    uint64_t draws = 0, dispatches = 0, lists = 0, generated = 0;
    PerfHudStats detail;
};

// Small ring mapping Reflex presentID -> FramePacingPolicy::seq when both Reflex and PresentTiming are active,
// so VkPresentId2KHR carries the exact Reflex presentID while scanned_out() still matches DisplaySchedule::seq.
struct PresentIdMapEntry {
    uint64_t vk_id = 0;
    uint64_t sched_id = 0;
};

// Owned by gfx_present (finish_present_metrics) with atomic `last_us` / `next_sample_us` / `stamp_reserved` read by
// gfx_submit so only one timestamp query is ever in flight in `pool` at a time.
struct FrameMetrics {
    uint64_t frames = 0;
    std::atomic<uint64_t> last_us{0};
    std::atomic<uint64_t> next_sample_us{0};
    uint64_t pending_serial = 0, sample_frame = 0, sample_us = 0;
    uint64_t previous_frame = 0, previous_us = 0, previous_ticks = 0;
    std::atomic<bool> stamp_reserved{false};
    VkQueryPool pool = VK_NULL_HANDLE;
    VkBuffer readback_buf = VK_NULL_HANDLE;
    VkDeviceMemory readback_mem = VK_NULL_HANDLE;
    const uint64_t* readback_map = nullptr;
    void reset() noexcept {
        frames = pending_serial = sample_frame = sample_us = previous_frame = previous_us = 0;
        previous_ticks = 0;
        last_us.store(0, std::memory_order_relaxed);
        next_sample_us.store(0, std::memory_order_relaxed);
        stamp_reserved.store(false, std::memory_order_relaxed);
        pool = VK_NULL_HANDLE;
        readback_buf = VK_NULL_HANDLE;
        readback_mem = VK_NULL_HANDLE;
        readback_map = nullptr;
    }
};

struct FrameProfileState {
    static constexpr uint64_t kBusyDraws = 100;
    bool calibrated_timestamps = false;
    bool calibrated_domains = false;
    VkTimeDomainKHR calibrated_host_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
    std::atomic<uint64_t> last_execute_ticket{0};
    std::atomic<uint64_t> stutter_threshold_ns{2'000'000ull};
    bool gpu_op_on = false;
    diag::FrameSpec spec;
    std::chrono::steady_clock::time_point start{};
    uint64_t busy_base = UINT64_MAX;
    uint64_t draws_at_present = 0;
    bool lists_only = false;
    // DIAGNOSTIC (perf-frametime): GFX_GPU_OP_DETAIL=<seconds>:<frames> records per-operation stamps for <frames>
    // frames starting <seconds> after the profiler started, inside an otherwise list-level run.
    double detail_at_s = -1.0;
    uint32_t detail_frames = 0;
    mutable std::atomic<uint64_t> detail_base{UINT64_MAX};
    bool drain_compute = false;
    bool barriers = false;
    bool indirect_args = true;
    std::vector<uint64_t> shader_set;
    std::atomic<uint64_t> frame{0};
    FrameMetrics metrics;
    std::atomic<bool> armed{false};
    std::atomic<bool> list_close_armed{false};
};

enum class ComputeInstancingReject : uint8_t {
    Env = 0,
    Twin = 1,
    Shape = 2,
    Short = 3,
    Pipe = 4,
    Arena = 5,
    Program = 6,
    Singleton = 7,
    Count = 8,
};

struct ComputeInstancingStats {
    uint64_t runs_instanced = 0;
    uint64_t dispatches_folded = 0;
    uint64_t variants_built = 0;
    uint64_t reject_env = 0;
    uint64_t reject_twin = 0;
    uint64_t reject_shape = 0;
    uint64_t reject_short = 0;
    uint64_t reject_pipe = 0;
    uint64_t reject_arena = 0;
    uint64_t reject_program = 0;   // Subset of shape rejections.
    uint64_t reject_singleton = 0; // Subset of short rejections.
};

struct ComputeInstancingAtomics {
    std::atomic<int32_t> override_flag{-1}; // <0: default ON
    std::atomic<uint64_t> runs{0};
    std::atomic<uint64_t> folded{0};
    std::atomic<uint64_t> variants{0};
    std::atomic<uint64_t> reject[static_cast<size_t>(ComputeInstancingReject::Count)]{};
    std::atomic<bool> stats_logged{false};
};

struct MultiDrawMeshStats {
    uint64_t runs_folded = 0;
    uint64_t draws_folded = 0;
    uint64_t singletons = 0;
    uint64_t indirect_noncontig = 0;
    uint64_t variants_built = 0;
};

struct MultiDrawMeshAtomics {
    std::atomic<uint64_t> runs_folded{0};
    std::atomic<uint64_t> draws_folded{0};
    std::atomic<uint64_t> singletons{0};
    std::atomic<uint64_t> indirect_noncontig{0};
    std::atomic<uint64_t> variants_built{0};
    std::atomic<bool> stats_logged{false};
};

// Auto-probed Vulkan device capabilities & denormal probe results (set once during device init / first probe).
struct DeviceCaps {
    bool uniform_control_flow = false;
    bool mesh_shader = false;
    MeshLimits mesh_limits{};
    bool image_int64_atomics = false;
    bool storage_io16 = false;
    bool has_image_view_min_lod = false;
    bool native_rt = false;
    bool native_rt_position_fetch = false;
    bool native_rt_maintenance1 = false;
    bool flushes_denormals = false;
    bool d16s8 = false;                        // D16_UNORM_S8_UINT depth-stencil attachment
    bool depth_bias_exact = false;             // VK_EXT_depth_bias_control exact bias
    bool conservative_raster = false;          // VK_EXT_conservative_rasterization
    bool depth_clip_enable_ext = false;        // VK_EXT_depth_clip_enable
    bool depth_range_unrestricted_ext = false; // VK_EXT_depth_range_unrestricted
    bool depth_clamp_zero_one_ext = false;     // VK_KHR/EXT_depth_clamp_zero_one
    bool shader_output_layer = false;          // Vulkan 1.2 shaderOutputLayer (VS gl_Layer for 23554 Z-ROP copy)
    bool non_seamless_cube_map_ext = false;    // VK_EXT_non_seamless_cube_map
    bool border_color_swizzle_ext = false;     // VK_EXT_border_color_swizzle
    bool gpl = false;                          // VK_EXT_graphics_pipeline_library
    bool gpl_fast_linking = false;             // graphicsPipelineLibraryFastLinking
    bool pipeline_binary = false;              // VK_KHR_pipeline_binary
    bool pipeline_exec_stats = false;          // DIAGNOSTIC (perf-frametime): VK_KHR_pipeline_executable_properties
    bool copies_depth_and_colour = false;      // VK_KHR_maintenance8
    bool raw_access_chains_ok = false;         // VK_NV_raw_access_chains
    bool subgroup_partitioned_ok = false;      // VK_NV/EXT_shader_subgroup_partitioned
    bool vulkan_memory_model_ok = false;       // vulkanMemoryModel + DeviceScope
    bool compute_shader_derivatives_ok = false;
    bool high_global_priority = false;
    bool zero_init_device_memory_ok = false;
    bool maintenance11_ok = false;
    bool unused_attachments_ok = false;
    bool eds3_fo_dynamic = false;  // VK_EXT_extended_dynamic_state3 FO blend/write-mask/alpha-to-coverage/logic-op-en
    bool eds3_sample_mask = false; // VK_EXT_extended_dynamic_state3 sampleMask (subset of eds3_fo_dynamic)
    bool eds2_logic_op = false;    // VK_EXT_extended_dynamic_state2 logicOp (subset of eds3_fo_dynamic)
    bool contracts_const_mul = false;
    bool f2i_saturates = false;
    bool log2_edges_exact = false;
    bool minmax_orders_zero = false;
    bool pack_half_rtz = false;         // PackHalf2x16 rounds toward zero (RADV)
    uint32_t shift_add_carry_wrong = 0; // probe_words::shift_add_wrong: 0 when the scalar shift-add carry is right
    bool quad_divergent_implicit_lod = false;
    // Translations are written for 32-lane subgroups (translator.md: a wave-64 program runs as two 32-lane halves). A
    // driver whose default subgroup is wider (RADV: 64 for compute, pixel and geometry stages) runs them 32 wide in
    // the stages it lets a pipeline ask for that: bit 0 compute, 1 pixel, 2 mesh. Zero where 32 is the default.
    uint8_t subgroup_32_stages = 0;
    // Mesa's nir_lower_io (26.3, and main as of 2026-12) turns a pixel input decorated both Flat and PerVertexKHR into
    // load_per_vertex_input, which no fragment shader may use: RADV crashes compiling it. Every driver but NVIDIA's.
    bool drops_flat_on_per_vertex = false;
    bool float16_szinp = false;
    bool logic_op = false;
    uint32_t denormal_probe[3] = {};
    VkQueueFlags copy_memory_indirect_queues = 0;
};

// Device-level Vulkan extension function pointers loaded once during create_instance_and_device().
struct DeviceProcs {
    PFN_vkCmdPushDataEXT cmd_push_data = nullptr;
    PFN_vkCmdWriteBufferMarker2AMD cmd_write_buffer_marker = nullptr;
    PFN_vkCmdSetDepthBias2EXT cmd_set_depth_bias2 = nullptr;
    PFN_vkCmdSetFragmentShadingRateKHR cmd_set_fragment_shading_rate = nullptr;
    PFN_vkGetDeviceFaultInfoEXT get_device_fault_info = nullptr;
    PFN_vkCmdSetCheckpointNV cmd_set_checkpoint_nv = nullptr;
    PFN_vkGetQueueCheckpointDataNV get_queue_checkpoint_data_nv = nullptr;
    PFN_vkCreatePipelineBinariesKHR create_pipeline_binaries = nullptr;
    PFN_vkDestroyPipelineBinaryKHR destroy_pipeline_binary = nullptr;
    PFN_vkGetPipelineBinaryDataKHR get_pipeline_binary_data = nullptr;
    PFN_vkGetPipelineKeyKHR get_pipeline_key = nullptr;
    PFN_vkReleaseCapturedPipelineDataKHR release_captured_pipeline_data = nullptr;
    PFN_vkCmdCopyMemoryIndirectKHR cmd_copy_memory_indirect_khr = nullptr;
    PFN_vkCmdCopyMemoryIndirectNV cmd_copy_memory_indirect_nv = nullptr;
    PFN_vkSetHdrMetadataEXT set_hdr_metadata = nullptr;
    PFN_vkGetCalibratedTimestampsKHR calibrated_timestamps = nullptr;
    PFN_vkCmdSetColorBlendEnableEXT cmd_set_color_blend_enable = nullptr;
    PFN_vkCmdSetColorBlendEquationEXT cmd_set_color_blend_equation = nullptr;
    PFN_vkCmdSetColorWriteMaskEXT cmd_set_color_write_mask = nullptr;
    PFN_vkCmdSetAlphaToCoverageEnableEXT cmd_set_alpha_to_coverage_enable = nullptr;
    PFN_vkCmdSetLogicOpEnableEXT cmd_set_logic_op_enable = nullptr;
    PFN_vkCmdSetLogicOpEXT cmd_set_logic_op = nullptr;
    PFN_vkCmdSetSampleMaskEXT cmd_set_sample_mask = nullptr;
};

struct WindowState {
    bool sdl_initialized = false;
    void* wayland_content = nullptr;
    SDL_Window* window = nullptr;
    std::string video_driver = "none";
    VkExtent2D native_display_mismatch_reported{};
    bool hdr_pq_to_sdr_active = false;
    float last_hdr_max_nits = 1000.0f;
    float last_hdr_fall_nits = 400.0f;
    uint64_t last_mouse_activity_ns = 0; // main thread only: idle cursor auto-hide
    bool cursor_hidden_by_host = false;  // main thread only
    bool menu_text_on = false;           // the window's text input, started for the menu (main thread only)
    bool was_relative_mouse = false;     // main thread only: relative->cursor transitions
    bool fullscreen_said = false;        // the fullscreen flag gfx.window_state last reported (pumping thread)
    uint32_t display_said = 0;           // the SDL_DisplayID gfx.window_state last reported (pumping thread)
};

struct NvdictState {
    std::mutex mutex;
    void* ddict = nullptr; // cached ZSTD_DDict* for NVIDIA _NVDICT_ transcode stopgap
    uint32_t id = 0;
    std::atomic<uint32_t> transcoded{0};
    std::atomic<uint32_t> unhandled{0};
    std::atomic<bool> unhandled_logged{false};
};

struct TwinStorageState {
    std::atomic<uint32_t> storage_twins{0};
    std::mutex programs_mutex;
    std::vector<std::pair<const void*, const Image*>> programs;
    std::vector<TwinConvertPipeline> pipelines;
    std::atomic<uint64_t> dispatches{0}, copies{0}, texels{0};
};

struct TexStagingPool {
    std::mutex mutex;
    std::vector<TexStagingSlab*> slabs;
    uint64_t pooled_bytes = 0;
    std::atomic<uint64_t> allocs{0}, reuses{0};
};

struct AliasTrackerState {
    static constexpr uint32_t kTraceCap = 256;
    mutable std::mutex mutex;
    IntervalIndex<Image*> placed_intervals;
    std::unordered_multimap<uint64_t, Image*> placed_by_va;
    mutable std::atomic<uint64_t> query_visits{0};
    std::unordered_map<const Image*, CheckingAliasState> checking_state;
    std::unordered_map<const Image*, PoolCheckingState> pool_checking_state;
    std::vector<AliasPairKey> logged_pairs;
    std::vector<AliasTraceEntry> trace;
    uint32_t trace_next = 0;
    uint64_t batch = 0;
};

struct CpuReadTracker {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::shared_ptr<CpuRead>> entries;
    std::atomic<uint32_t> count{0};
    // Incremented under `mutex` whenever GPU readback writes directly into a guest VA (lets off-lock shadow snapshots
    // in `register_direct_cpu_read` detect & retry under `mutex` if an aliased `shared_placed` readback raced).
    std::atomic<uint64_t> readback_publish_seq{0};
    DirectCpuReadBounds direct_bounds;
    std::vector<TailBuffer> tails;
};

} // namespace host::gfx::vk_detail
