#pragma once

// The graphics layer's typed settings: the sub-structs of VkBackendConfig (vk_pipeline_types.h). Defaults are the
// shipped behaviour. Nothing in gfx/ reads the environment except vk_config_env.cpp, which maps the GFX_* variables
// onto these fields for standalone tools and tests (VkBackendConfig::read_standalone_env), and the diagnostic ones a
// host delegates for a host that builds the rest itself (apply_standalone_diag_env, vk_pipeline_types.h).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "diag/frame_spec.h"
#include "gfx/memory/event_types.h"
#include "os/proc_info.h"

namespace host::gfx {

// How much a Close records for hang reports (vk_backend.h, take_breadcrumb_slot): `Full` a marker per operation and
// the op trace; `List` one marker at the start and end of each execution (names the unfinished recordings, -1.72 ms
// GPU per frame against Full in the Checkpoint D Diner runs); `Off` none.
enum class BreadcrumbMode : uint8_t { Full, List, Off };

// Checking-mode bindless descriptor / slot-70 eviction detector (vk_bindless_check.cpp).
enum class BindlessCheckMode : uint8_t { Off = 0, Warn = 1, Stop = 2 };

// The swapchain's present mode: Auto picks timed FIFO when present timing paces, else MAILBOX -> IMMEDIATE -> FIFO.
enum class VsyncMode : uint8_t { Auto, On, Off };

// HDR10 output mode: Auto enables HDR10 only when both the Vulkan surface and Wayland monitor report HDR active.
enum class HdrMode : uint8_t { Auto, On, Off };

// Whether to hint Wayland before SDL video init, given the requested HDR mode and this session's WAYLAND_DISPLAY.
bool prefer_wayland_for_hdr(HdrMode mode) noexcept;

// NVIDIA Reflex low-latency mode (VK_NV_low_latency2): off/on/boost (DisplayConfig::low_latency defaults to On).
enum class LowLatencyMode : uint8_t { Off = 0, On = 1, Boost = 2 };

// Which pacer holds the simulation for latency on a card without Reflex, when VkBackendConfig::anti_lag is on.
// Auto: vkx's own on RADV (q0_pacer.h: Mesa's Anti-Lag times only the queue that presents, and vkx presents from
// another queue than q0), the driver's VK_AMD_anti_lag on other AMD drivers. Driver: VK_AMD_anti_lag where offered
// (never with frame generation). Vkx: vkx's own, also with frame generation. GFX_ANTI_LAG_PACER.
enum class AntiLagPacer : uint8_t { Auto = 0, Driver = 1, Vkx = 2 };

// Auto: the checking build's choice (RuntimeInvariants::configure_for_device).
enum class InvariantsMode : uint8_t { Auto, Off, Warn, Stop };

// Physical device and queue selection (vk_device_create.cpp).
struct DeviceConfig {
    // A part of the device name to pick (tests run on "llvmpipe" first); empty: the discrete GPU.
    std::string name;
    // Dedicated hardware transfer/DMA queue family (QUEUE_TRANSFER_BIT without graphics/compute) for GpuMemory copies;
    // opt-in until paired RTX measurements prove a win.
    bool transfer_queue_family = false;
    // VkQueues the lanes spread over, clamped to what the chosen families offer (1 on llvmpipe).
    uint32_t vk_queue_count = host::os::default_vk_queue_count();
    // vk_queue_count was set by hand (GFX_VK_QUEUES, host::app's vk_queues): left as given even where a diagnostic
    // mode wants one queue (requested_vk_queue_count).
    bool vk_queue_count_explicit = false;
    // Native Tier-1 variable-rate shading (VK_KHR_fragment_shading_rate, pipelineFragmentShadingRate) for
    // RSSetShadingRate; default ON (auto-probed against physical device capability).
    bool enable_vrs = true;
};

// Presentation (vk_present.cpp, vk_swapchain.cpp).
struct DisplayConfig {
    VsyncMode vsync = VsyncMode::Auto;
    HdrMode hdr_mode = HdrMode::Auto;
    float hdr_max_nits = 0.0f;         // 0: auto from display/Wayland color management (fallback 1000 nits)
    float hdr_paper_white_nits = 0.0f; // 0: auto from display SDR white level (fallback 203 nits)
    bool fullscreen = false;           // Start directly in borderless fullscreen (Alt+Enter still toggles)
    // NVIDIA Reflex (VK_NV_low_latency2): default ON (inactive when headless or when VK_NV_low_latency2 is absent).
    LowLatencyMode low_latency = LowLatencyMode::On;
    // Blackwell hardware Flip Metering (VK_NV_present_metering) for DLSS 4 Multi-Frame Generation bursts; opt-in until
    // paired RTX 5080 measurements prove a net win.
    bool present_metering = false;
    bool fg_pacing = false; // Software spacing on the present worker, never with hardware metering.
    // Opt-in DLSS-FG pre-HUD color capture (DLSSG.HUDLess); default OFF until paired RTX 5080 measurements prove a win.
    bool dlss_hudless = false;
    // Opt-in DLSS-RR pre-transparency color capture (DLSSD.ColorBeforeTransparency); default OFF until paired RTX 5080
    // measurements prove a win.
    bool dlss_rr_pretransp = false;
    // Frame dumps (PPM) of presented frames: every `dump_frames_every` frames into `dump_frames_dir` (empty: none).
    std::string dump_frames_dir;
    uint64_t dump_frames_every = 0; // 0: no periodic dumps, including when only a directory was supplied
    bool dump_frames_every_set = false;
};

// Recording, barrier and submission optimisations.
struct PerfConfig {
    // Opt-in Translator wide fast-math mode (GFX_XLAT_FAST_MATH=0|1|2; 0 = strict Xbox FP semantics).
    uint8_t xlat_fast_math = 0;
    // Opt-in Tier-1 zero-readback PGO specialization on invariant ArgKind::constant root dwords
    // (GFX_PGO_USER_DATA_CONST=1; default OFF until live-measured).
    bool pgo_user_data_const = false;
    bool profile_lazy = false; // keep the store open but skip speculative restores and cold compute compiles
    bool defer_cold_compute(bool retained_bytecode) const noexcept {
        return profile_lazy && retained_bytecode;
    }
    uint32_t rt_pool_lookback = 0; // include earlier graphics phases in async overlap windows
    uint32_t detile_fixup_max_cold_views = 32; // per-fixup cap on cold storage VkImageView creations (0: unlimited)
};

// Native ray tracing's runtime (rt_manager.cpp). VkBackendConfig::enable_native_rt asks for the extensions.
struct RtConfig {
    bool no_update_compaction = false; // omit compaction for updateable BLAS, including the initial build
    // Checking-mode structural invariants (RtManager): off by default (zero overhead). Automatically enabled when
    // VkDeviceContext::checking_mode() is active (--checking) or VKX_BVH_CHECK_INSTANCES=1.
    bool check_invariants = false;
    // Sample every Nth non-empty TLAS build for GPU instance-buffer validation (dangling BLAS refs + finite 3x4
    // transforms). Default 16 in --checking; 1 when VKX_BVH_CHECK_INSTANCES=1 or in unit tests.
    uint32_t tlas_check_interval = 16;
};

// Profile-guided pipeline specialisation (d3d12_pipelines_pgo*.cpp). With no profile, witness or stored variant it
// specialises nothing: restore_only admits only variants already on disk.
struct PgoConfig {
    bool specialize = true;
    bool restore_only = true;
    bool online_admit = false;
    uint32_t admit_threshold = 0; // 0: the built-in threshold
    bool log_stages = false;
    std::string witness_in, witness_out; // empty: none
};

// GPU fault history depth (fault_history.cpp) and its checkpoints.
struct FaultHistoryConfig {
    bool history = false;
    bool checkpoints = false;
    bool stop_premature = false;
    bool compact = false; // compact live/recent rings (e.g. checking mode) without detailed stream tracing
    // VK_NV_device_diagnostics_config when the device has it: automatic checkpoints, resource tracking, shader debug
    // info and shader error reporting (ABI 0.38 bit 23). Independent of history/checkpoints.
    bool nv_diagnostics = false;
    bool detailed() const noexcept { return history || checkpoints || stop_premature; }
    bool enabled() const noexcept { return detailed() || compact; }
};

// Fast O(1)/O(log N) scheduler hint from loaded override / pack TOC metadata (zero decompression).
struct OverrideScheduleHint {
    uint64_t spirv_id = 0;    // 0 = not overridden; shared across stages with identical SPIR-V payload
    uint32_t spirv_usize = 0; // uncompressed SPIR-V byte size (0 = not overridden)
};

// Checks, logs and diagnosis-only switches.
struct DiagConfig {
    // Checking-mode default quarantine delay (extra serials beyond GPU retirement before recycling a bindless slot).
    static constexpr uint64_t kCheckingDefaultQuarantineSerials = 4;
    // Checking-mode default sampled GPU-vs-CPU texture detile spot-check cadence (every Nth eligible GPU detile).
    static constexpr uint32_t kCheckingDefaultDetileSpotCheckInterval = 512;
    BreadcrumbMode breadcrumb_mode = BreadcrumbMode::List;
    bool debug_labels = false;
    InvariantsMode check_invariants = InvariantsMode::Auto;
    bool bindless_check_auto = true; // true: Warn in the checking build, else Off; false: bindless_check below
    BindlessCheckMode bindless_check = BindlessCheckMode::Off;
    uint64_t bindless_quarantine_serials = 0;  // 0: automatic (kCheckingDefaultQuarantineSerials in checking mode)
    bool bindless_quarantine_explicit = false; // true when GFX_CHECK_BINDLESS_QUARANTINE was explicitly set (even 0)
    uint32_t detile_spot_check_interval = 0;   // 0: automatic (kCheckingDefaultDetileSpotCheckInterval in checking)
    bool detile_spot_check_explicit = false;   // true when GFX_CHECK_DETILE_INTERVAL was explicitly set (even 0)
    bool log_address_views = false;
    uint32_t stop_on_mip_underfill = 0;
    std::string placed_census_path; // empty: no census
    bool map_sync = false;          // drain and compare at every texture Map
    bool bvh_announce_log = false;
    // Seconds the device-loss report waits for the driver after a timeout; < 0: automatic.
    int64_t device_loss_grace_s = -1;
    // The memory component's wait limit was set by hand: the grace follows it down.
    bool grace_follows_wait_limit = false;
    // GPU program SPIR-V overrides are active (host::app's GFX_SHADER_OVERRIDE_DIR): native-RT shortcuts, compute
    // instancing, and GPL dead-export pruning stay off for overridden programs. When `shader_override_scoped` is true,
    // only hashes in sorted `shader_override_digests` are treated as overridden so unrelated pipelines keep full PC
    // optimizations; when false (unit tests setting `shader_override = true` directly), every program is treated as
    // overridden.
    bool shader_override = false;
    bool shader_override_scoped = false;
    // A zero digest marks a named file that could not be loaded. Wildcard overrides have no reusable aliases.
    using OverrideDigest = std::pair<uint64_t, uint64_t>;
    std::vector<OverrideDigest> shader_override_digests;
    // Sorted (program_hash, batched_digest) for stages that also provide a valid `<16-hex>.batched.spv`.
    std::vector<OverrideDigest> shader_batched_override_digests;
    // Bitmask flags for BatchedFamilyEntry::flags and ShaderOverride::batched_flags.
    static constexpr uint32_t kBatchedFlagQueueCountsCompact = 1u << 0; // rt_resolve 1D QueueCounts compaction
    // Sorted by `hash`: stages whose `.batched.spv` is a shared multi-PSO uber-kernel family. Consecutive indirect
    // dispatches across distinct PSOs with the same non-zero `family_id` coalesce into one uber-kernel launch, passing
    // per-instance `variant_id` in `InstanceRecord::reserved[0]`.
    struct BatchedFamilyEntry {
        uint64_t hash = 0;
        uint64_t family_id = 0;
        uint32_t variant_id = 0;
        uint32_t flags = 0;
        bool operator==(const BatchedFamilyEntry&) const = default;
    };
    std::vector<BatchedFamilyEntry> shader_batched_families;
    // Sorted (program_hash, spirv_id, spirv_usize) for wave scheduling & override-size LPT in shipped_fill.
    struct OverrideScheduleEntry {
        uint64_t hash = 0;
        uint64_t spirv_id = 0;
        uint32_t spirv_usize = 0;
    };
    std::vector<OverrideScheduleEntry> shader_override_schedule;
    auto find_shader_override(uint64_t hash) const noexcept {
        return std::lower_bound(shader_override_digests.begin(), shader_override_digests.end(), hash,
                                [](const OverrideDigest& entry, uint64_t key) { return entry.first < key; });
    }
    auto find_shader_batched_override(uint64_t hash) const noexcept {
        return std::lower_bound(shader_batched_override_digests.begin(), shader_batched_override_digests.end(), hash,
                                [](const OverrideDigest& entry, uint64_t key) { return entry.first < key; });
    }
    bool shader_is_overridden(uint64_t hash) const noexcept {
        if (!shader_override)
            return false;
        if (!shader_override_scoped)
            return true;
        const auto it = find_shader_override(hash);
        return it != shader_override_digests.end() && it->first == hash;
    }
    bool shader_has_batched_override(uint64_t hash) const noexcept {
        if (!shader_override || !shader_override_scoped)
            return false;
        const auto it = find_shader_batched_override(hash);
        return it != shader_batched_override_digests.end() && it->first == hash && it->second != 0;
    }
    uint64_t shader_override_digest(uint64_t hash) const noexcept {
        const auto it = find_shader_override(hash);
        return it != shader_override_digests.end() && it->first == hash ? it->second : 0;
    }
    uint64_t shader_batched_override_digest(uint64_t hash) const noexcept {
        const auto it = find_shader_batched_override(hash);
        return it != shader_batched_override_digests.end() && it->first == hash ? it->second : 0;
    }
    const BatchedFamilyEntry* find_shader_batched_family(uint64_t hash) const noexcept {
        if (!shader_override || !shader_override_scoped || shader_batched_families.empty())
            return nullptr;
        const auto it =
            std::lower_bound(shader_batched_families.begin(), shader_batched_families.end(), hash,
                             [](const BatchedFamilyEntry& entry, uint64_t key) { return entry.hash < key; });
        return (it != shader_batched_families.end() && it->hash == hash && it->family_id != 0) ? &*it : nullptr;
    }
    OverrideScheduleHint override_schedule_hint(uint64_t hash) const noexcept {
        if (!shader_override || !shader_override_scoped || shader_override_schedule.empty())
            return {};
        const auto it =
            std::lower_bound(shader_override_schedule.begin(), shader_override_schedule.end(), hash,
                             [](const OverrideScheduleEntry& entry, uint64_t key) { return entry.hash < key; });
        if (it == shader_override_schedule.end() || it->hash != hash)
            return {};
        return {it->spirv_id, it->spirv_usize};
    }
    // Permanent diagnostic switch (GFX_CONSERVATIVE_BARRIERS): force full ALL_COMMANDS barriers across translator and
    // fixup command buffers, disabling barrier narrowing, UAV barrier elision, tight indirect barriers, and
    // barrier-only segment CB elision.
    bool conservative_barriers = false;
    // Recording-only probes. 0x400 refreshes arguments before their own draw. The
    // separate late mode reproduces the reported workaround at pipeline selection.
    uint32_t draw_reemit = 0;
    bool late_draw_reset = false;
    bool refresh_draw_arguments() const noexcept { return (draw_reemit & 0x400u) && !late_draw_reset; }
    bool no_compute_batch = false;
    // RTX 30/40 probes (ABI 0.38). compute_reemit rebinds the descriptor heaps and pushes every push-data byte before
    // each compute dispatch, batched and replayed runs included, as draw_reemit does for draws. null_table_zero_span pushes the all-zero span in place of a
    // table-block address that is 0 (no heap or no root table yet) and logs gpu.null_table_push. push_history keeps
    // each compute dispatch's push bytes per recording for the device-loss report.
    bool compute_reemit = false;
    bool null_table_zero_span = false;
    bool push_history = false;
    // vkd3d-proton paths (ABI 0.38 bit 25): translate with dxil-spirv's control-flow shape and no raw access chains;
    // implies compute_reemit and null_table_zero_span. Compute batching stays its own setting.
    bool proven_paths = false;
    // Recording bit 26, a diagnosis: the render-target pool plans no shared memory (rt_plan_no_sharing), so a target
    // never holds another target's bytes. Costs the pool's aliasing savings.
    bool rt_pool_no_alias = false;
    uint32_t rt_pool_isolate = 0; // RtPlanIsolate word: which items rt_pool_no_alias takes (untagged: all)
    // The indirect-argument sentinel (indirect_sentinel.h, GFX_INDIRECT_SENTINEL): checks every ExecuteIndirect record
    // on the card before its consumer runs, clamps a runaway one to zero work and reports it. A diagnostic, off.
    bool indirect_sentinel = false;
    bool indirect_guard = false;
    bool descriptor_guard = false;
    bool heap_watch = false;
    uint64_t no_batch_shader = 0;
    uint64_t indirect_sentinel_max_groups = 1ull << 22; // a dispatch or mesh record's groups (x * y * z)
    uint64_t indirect_sentinel_max_draw = 1ull << 30;   // a draw record's vertex (index) count x instances
    // Targeted memory watchpoint (GFX_MEM_WATCH=<va>[+<bytes>|<lo>-<hi>], comma-separated up to 4 ranges; empty = off).
    std::vector<memory::MemWatchRange> mem_watch_ranges;
};

// Parses GFX_MEM_WATCH spec (`0xADDR`, `0xADDR+0xSIZE`, `0xLO-0xHI`, comma-separated up to 4 ranges).
// Returns true on valid spec (including empty -> clears `out`); false with reason in `*err` on malformed input.
bool parse_mem_watch_spec(std::string_view spec, std::vector<memory::MemWatchRange>& out, std::string* err = nullptr);

// Loads built-in structural overrides and overlays any `<16-hex>.spv` overrides from `dir`, populating
// `d.shader_override*`. Empty `dir` populates built-in overrides only; a non-empty unreadable directory falls back
// safely to wildcard (`shader_override = true`, `shader_override_scoped = false`) while keeping built-in entries.
void populate_shader_override_hashes(DiagConfig& d, std::string_view dir);

// The profiler's GPU side (vk_frame_profile.cpp).
struct ProfileConfig {
    bool gpu_brackets = true;
    uint64_t stutter_threshold_us = 2000;
    std::string gpu_op_frames, gpu_op, gpu_op_shaders; // VKX_TIMELINE_FRAMES, GFX_GPU_OP, GFX_GPU_OP_SHADERS
};

// One frame's render targets and UAVs written out (frame_capture.cpp). `dir` empty: off.
struct FrameCaptureConfig {
    std::string dir;
    std::string frame_spec = "busy+60";
    uint32_t min_dim = 640;
    uint64_t max_staging_bytes = 3072ull * 1024ull * 1024ull;
    uint32_t max_slices = 192;
    uint32_t raw_mode = 0;               // 0=auto, 1=all, 2=none
    bool include_uint = false;           // skip pure integer (UINT/SINT) UAV/RT tables by default
    uint64_t focus_shader = 0;           // 0=none; else pso_hash or stage_hash match (first hash when multi-hash)
    std::vector<uint64_t> focus_shaders; // optional comma-separated GFX_CAPTURE_SHADER list
    bool has_focus_shader() const noexcept { return focus_shader != 0 || !focus_shaders.empty(); }
    bool matches_focus_hash(uint64_t h) const noexcept {
        if (!h)
            return false;
        if (!focus_shaders.empty()) {
            for (uint64_t want : focus_shaders)
                if (h == want)
                    return true;
            return false;
        }
        return focus_shader != 0 && h == focus_shader;
    }
    // The watch: a patch around one pixel of every image of this size (or a half, quarter, eighth of it, the pixel
    // scaled with it), read after each pass that binds it, outside the slice and size limits. watch_w 0: none.
    // The patch reaches watch_rx image pixels left and right of the pixel and watch_ry above and below.
    static constexpr uint32_t kMaxWatchRadius = 256;
    uint32_t watch_w = 0, watch_h = 0, watch_x = 0, watch_y = 0, watch_rx = 8, watch_ry = 8;
    // GFX_CAPTURE_WATCH and VkxStartConfig::capture_watch: <width>x<height>:<x>,<y>[:<radius>[,<vertical radius>]].
    // One radius covers both axes; each is capped at kMaxWatchRadius. False, the watch unchanged, on anything else.
    bool parse_watch(const char* spec) noexcept {
        unsigned ww = 0, wh = 0, wx = 0, wy = 0, rx = 8, ry = 0;
        const int got = spec ? std::sscanf(spec, "%ux%u:%u,%u:%u,%u", &ww, &wh, &wx, &wy, &rx, &ry) : 0;
        if (got < 4 || !ww || !wh || wx >= ww || wy >= wh)
            return false;
        watch_w = ww;
        watch_h = wh;
        watch_x = wx;
        watch_y = wy;
        watch_rx = std::min(rx, kMaxWatchRadius);
        watch_ry = std::min(got >= 6 ? ry : rx, kMaxWatchRadius);
        return true;
    }
    // With the watch: every draw into a watched image is its own pass (so the patch is read after each draw) and
    // its inputs are written as a focus draw's are.
    bool watch_draws = false;
    uint32_t rows_w = 0, rows_h = 0, rows_slot = 0, row_step = 0;
    // Textures a program reaches by index (the skin's material buffer, picture2 S1b): the raw buffer at table slot
    // `index_slot` of root parameter `index_table` holds heap indices, `index_count` of them from the byte offset in
    // root constant `index_const` of parameter `index_param` (index_param < 0: offset 0); each is resolved to its
    // descriptor in the resource heap and named. index_count 0: off.
    uint32_t index_table = 0, index_slot = 0, index_count = 0, index_const = 0;
    int32_t index_param = -1;
    uint64_t index_sources = 0;
    std::vector<uint64_t> cull_draws;
    struct CullRefs {
        uint32_t table = 0, slot = 0, param = 0, word = 0, stride = 0, mask = 0, mib = 0;
    } refs;
    uint32_t ref_op = UINT32_MAX;
    // Stage 6A lightweight survey mode (opt-in, default OFF).
    bool survey = false;
    uint64_t survey_max_bytes = 10ull * 1024ull * 1024ull;
    // Stage 6A closed compute dispatch packet mode (opt-in, default OFF).
    bool dispatch_packet = false;
    uint32_t packet_max_dispatches = 4;
    uint32_t packet_op = UINT32_MAX;
    // Packets on trigger (GFX_CAPTURE_PACKET_TRIGGER=K): no frame is armed by the frame spec; arm_packet_trigger
    // (the indirect-argument sentinel's violation) arms the next K executions of one program, at most
    // packet_max_dispatches packets per program a run. Compute dispatches only: the sentinel's writers are dispatches.
    uint32_t packet_trigger = 0;
    // Whether CreatePipelineState builds a graphics pipeline with any of these program hashes for packet capture: a
    // monolithic build off the GPL fast link, with a heap-trace twin. Only a capture whose targets are known at
    // creation pays that: on trigger, no graphics pipeline is (every one would, and the game's load waits on them).
    bool builds_graphics_packet(std::initializer_list<uint64_t> hashes) const noexcept {
        if (!dispatch_packet || packet_trigger)
            return false;
        if (!has_focus_shader())
            return true;
        for (uint64_t h : hashes)
            if (matches_focus_hash(h))
                return true;
        return false;
    }
    // Whether ordinary render-target/UAV PPM/RAW slice capture is active (false for survey/packet-only captures).
    bool capture_images = true;
};

// Nsight Perf counter collection (vk_nvperf.h). An unreadable setting is a gpu.nvperf_failed event (op=config) and
// the mode off.
struct NvPerfRequest {
    enum class Mode : uint8_t { off, periodic, range };
    Mode mode = Mode::off;
    std::vector<std::string> metrics; // empty: the mode's default set (vk_nvperf.cpp says why each)
    uint32_t interval_us = 1000;
    diag::FrameSpec frames; // range
    std::string dir;        // the folder holding libnvperf_grfx_host.so; empty: the build's default
};

// The VkQueue count the device asks for, before clamping to what its families offer: Nsight Perf's range profiler
// supports one queue only, so a range request (GFX_NVPERF=range:...) with the count left at its default runs on one
// queue. A count set by hand stays; a range request then reports the conflict (vk_nvperf_sdk.cpp, start_range).
inline uint32_t requested_vk_queue_count(const DeviceConfig& d, const NvPerfRequest& nvperf) noexcept {
    return nvperf.mode == NvPerfRequest::Mode::range && !d.vk_queue_count_explicit ? 1u : d.vk_queue_count;
}

// Effective bindless slot quarantine delay (extra serials past after_serial before recycling): zero in normal
// (--no-checking) runs unless explicitly requested, and DiagConfig::kCheckingDefaultQuarantineSerials in checking mode
// unless explicitly overridden (including GFX_CHECK_BINDLESS_QUARANTINE=0).
inline uint64_t effective_bindless_quarantine_serials(const DiagConfig& d, bool checking_mode) noexcept {
    if (d.bindless_quarantine_explicit || d.bindless_quarantine_serials != 0)
        return d.bindless_quarantine_serials;
    return checking_mode ? DiagConfig::kCheckingDefaultQuarantineSerials : 0ull;
}

// Effective checking-mode sampled GPU-vs-CPU texture detile spot-check interval (every Nth eligible GPU detile):
// 0 in normal (--no-checking) runs unless explicitly requested, and kCheckingDefaultDetileSpotCheckInterval (512) in
// checking mode unless explicitly overridden (including GFX_CHECK_DETILE_INTERVAL=0 to disable).
inline uint32_t effective_detile_spot_check_interval(const DiagConfig& d, bool checking_mode) noexcept {
    if (d.detile_spot_check_explicit || d.detile_spot_check_interval != 0)
        return d.detile_spot_check_interval;
    return checking_mode ? DiagConfig::kCheckingDefaultDetileSpotCheckInterval : 0u;
}

} // namespace host::gfx
