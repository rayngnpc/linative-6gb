#pragma once

// The console's D3D12 interfaces the game calls directly (d3d12_xs.dll), implemented on the host's Vulkan device.
//
// Invariants read from the executable (README.md lists each with its address):
// - Device byte +0x18 is nonzero, so the game creates CBVs (slot 17) and copies descriptors (slot 24) through the
//   device instead of writing descriptor bytes itself (q21).
// - A command list's +0x18 cursor and its +0x28 / +0x30 limits are equal and point at a page with no access, so
//   every inline write site takes its interface call (q17) and one that skips its room test faults by name.
// - A command list has at least 0x564 writable bytes (+0x544..+0x563 take a 32-byte pipeline copy before the room
//   test) and a pipeline object at least 0x30 readable bytes (q17).
// - Structure returns through a hidden pointer follow each call site: device 25, 26, 108 take (out, this);
//   resource 10 GetDesc takes (this, out); descriptor heap 9 and 10 return in RAX.

#include <cstdint>
#include <cstdio>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gfx/desc/pipeline_desc.h"
#include "gfx/frame_pacing.h"
#include "gfx/gfx_abi.h"
#include "gfx/vk_backend.h"

namespace host {
class ImportRegistry;
}

namespace host::gfx {

using MsSetEvent = int32_t(__attribute__((ms_abi)) *)(void* handle);

struct GfxRuntimeConfig {
    VkBackendConfig vk{};
    PacingConfig pacing{};
    // kernel32.dll!SetEvent of the Windows core component: fence slot 9 with an event signals it on completion.
    MsSetEvent set_event = nullptr;
    // One line per call of the pipeline-cache slots 55, 57 and 67 (q42 asks a run to record each key and outcome),
    // and the device set-up timings. Null: none.
    FILE* log = stderr;
    // The driver's pipeline cache on disk: loaded at start, saved at stop and every 32 new pipelines.
    // Empty: $XDG_CACHE_HOME (or ~/.cache)/vkx-host/vk_pipeline_cache.bin. "-": none.
    std::string pipeline_cache_path;
    // Scopes PipelineBinaryStore's (console key, translator_version) fast-path aliases (content keys persist across
    // translator bumps so unchanged modules restore without compiling).
    uint64_t translator_version = 0;
    // Version before shader overrides, with the same device capabilities folded in by start().
    uint64_t base_translator_version = 0;
    bool prewarm_used_pipelines = true; // Offline fills only need persisted binaries, so they skip startup restores.
    // Each graphics description the game builds, kept for the prebuild's replay (pipeline_capture.h), and the
    // executable's identity it is kept under. Empty: none (every program but the game run, vkx-host).
    std::string pipeline_capture_path, pipeline_capture_tag;
    // A line in `log` per graphics pipeline built (device slot 86): its translations' time, the driver's compile and
    // the whole, with the programs' identities (vkx-host --time-pipelines). Off: none.
    bool time_pipelines = false;
    // DIAGNOSIS ONLY, off by default (vkx-host --continue-past all): a pipeline the layer refuses to build (no
    // translation, a limit, the driver) is created without a Vulkan pipeline, with a loud line, instead of stopping
    // the run; a draw or dispatch of it still stops by name. Lets a run show what the game does after a refusal.
    bool continue_past_refused = false;
};

// Creates the Vulkan device, the GPU memory component (registered as host::mem's observer) and the presentation
// target. Call after host::mem::initialize() and before the game's first XMemVirtualAlloc: the GPU side must see
// every reservation. D3D12XboxCreateDevice wraps this device; it stops loudly if start() was not called.
bool start(const GfxRuntimeConfig& config);
// apply_standalone_env (vk_pipeline_types.h) for the whole runtime config (pacing too); start() calls it.
void apply_standalone_env(GfxRuntimeConfig& cfg);
// apply_standalone_diag_env (vk_pipeline_types.h) for the whole runtime config (GFX_DISPLAY_FLIP_WAIT_GPU too): a
// host that builds its own config calls it for the variables it delegates.
void apply_standalone_diag_env(GfxRuntimeConfig& cfg);
void stop();
bool started() noexcept;

VkDeviceContext* active_device() noexcept;
FramePacingPolicy* active_pacing() noexcept;
const GfxRuntimeConfig& runtime_config() noexcept;

// d3d12_xs.dll (D3D12XboxCreateDevice; the root-signature exports of gfx/desc) and xg_xs.dll.
void register_gfx_imports(ImportRegistry& registry);

extern "C" {
GFX_MS_ABI int32_t host_D3D12XboxCreateDevice(void* adapter, const D3D12XboxCreateDeviceParams* params,
                                              const Guid* riid, void** pp_device);
}

// ---------------------------------------------------------------- the ahead-of-time pipeline build
// The pipeline store behind device slots 86 and 62, for a host tool that builds every pipeline the game creates at
// boot before the game starts (pipelines are built in the creating call). Same decoded description, same
// key, same result as the game's own call; returns the key (the description's hash). `com_device` is a device from
// D3D12XboxCreateDevice. Programs are read through the description's pointers during the call.
// A build's result, refusals included (no translation, a limit refused by require_compute_limits, a driver
// failure): `built` false and `why` the message the game's own call would
// stop with. The entry keeps the refusal, so asking again gives the same answer without retrying. Converts to the key
// when built and to 0 when not, for callers that compare keys.
// Graphics: the store keys of the GPL libraries the pipeline was linked from (the pre-rasterisation library pruned or
// generic, as built; the base fragment library), the keys its binaries persist under, so a replay credits exactly
// those (gpl_used.bin / gpl_used_pruned.bin) and never a key it guessed before the build. has_pr false: no libraries
// (a device without graphics pipeline libraries, or a compute pipeline).
struct PrebuildResult {
    uint64_t key = 0;
    bool built = false;
    std::string why;
    bool has_pr = false, has_fs = false;
    uint64_t pr_lo = 0, pr_hi = 0, fs_lo = 0, fs_hi = 0;
    operator uint64_t() const noexcept { return built ? key : 0; }
};
PrebuildResult prebuild_compute_pipeline(void* com_device, const ComputePipelineDesc& desc, std::string_view name = {});
// Builds and persists only the `batched_compute_dispatch = true` compute variant for `desc` (for `--prebuild` replay
// of batched compute store keys recorded in compute_used.bin).
PrebuildResult prebuild_batched_compute_pipeline(void* com_device, const ComputePipelineDesc& desc,
                                                 std::string_view name = {});
PrebuildResult prebuild_graphics_pipeline(void* com_device, const GraphicsPipelineDesc& desc,
                                          std::string_view name = {}, bool allow_prune = true);
// Builds and persists only the monolithic direct-buffer override variant (`uses_monolithic_override(desc)`) into
// PipelineBinaryStore, skipping in O(1) when its exact `(desc_hash, root_key, eds3_fo_mask)` alias is already warm.
// Builds and persists only the `quad_sample_mask = true` fragment library for `desc` (for `--prebuild` replay of QSM
// FsKeys recorded in gpl_used*.bin).
PrebuildResult prebuild_quad_sample_mask_fs(void* com_device, const GraphicsPipelineDesc& desc,
                                            std::string_view name = {});
// Whether the store already names a `quad_sample_mask = true` fragment library for `desc` (its alias is there, whatever
// it points at): prebuild_quad_sample_mask_fs would then restore it rather than translate. Conservative for pairing
// translations: true on any doubt (no device or store: false, the sibling is then always translated).
bool quad_sample_mask_fs_stored(void* com_device, const GraphicsPipelineDesc& desc);
// Fast warm-store checks for offline shipped prebuild (avoid DXBC inflation / PRIV parsing when every required
// stage binary is already verified warm in PipelineBinaryStore; return false on any miss or uncertainty).
bool check_compute_stage_warm(void* com_device, uint64_t program_hash, uint64_t program_size);
bool check_pr_stages_warm(void* com_device, std::span<const GraphicsPipelineDesc> descs);
bool check_fs_stages_warm(void* com_device, std::span<const GraphicsPipelineDesc> descs, bool check_qsm);
// Full-fact observations shared by live profiling and the offline specialized binary builder.
struct PgoWitness {
    bool compute = false;
    uint64_t stage_hash = 0, observations = 0;
    PgoSpecFacts facts;
};
bool read_pgo_witnesses(const std::string& path, std::vector<PgoWitness>& rows);
enum class PgoPrebuildResult { already_warm, built, skipped_override, failed };
// For pixel programs, graphics supplies the mapped state from pipelines.capture.
PgoPrebuildResult prebuild_pgo_variant(void* com_device, const PgoWitness& witness, const ShaderProgramRef& program,
                                       const GraphicsPipelineDesc* graphics, std::string_view name);

// Translates any unaliased GPL PR/FS libraries of `desc` and writes (store_key, translator_version) -> content_key
// aliases into PipelineBinaryStore whenever the content record already exists on disk. Never invokes Vulkan pipeline
// compilation (used by prebuild replay to warm aliases for captured unused graphics libraries across translator bumps).
struct AliasRebindResult {
    bool pr_done = false;    // PR already aliased, newly aliased, or cleanly translated with changed content key
    bool fs_done = false;    // FS already aliased, newly aliased, or cleanly translated with changed content key
    bool pr_rebound = false; // newly wrote a PR alias from an existing content record
    bool fs_rebound = false; // newly wrote an FS alias from an existing content record
    bool pr_changed = false; // PR translated cleanly but content key not in store (SPIR-V changed)
    bool fs_changed = false; // FS translated cleanly but content key not in store (SPIR-V changed)
    // The library store keys handled (the PR key pruned or generic, as allow_prune and the pixel program's words gave
    // it), so a replay credits exactly those and never the key it scheduled the rebind under.
    bool has_pr = false, has_fs = false;
    uint64_t pr_lo = 0, pr_hi = 0, fs_lo = 0, fs_hi = 0;
};
// allow_prune false keeps the PR key generic (and reads no pixel input words) whatever prune_dead_exports says.
AliasRebindResult rebind_graphics_pipeline_aliases(void* com_device, const GraphicsPipelineDesc& desc,
                                                   bool allow_prune = true);
// Store keys matching the GPL PR/FS and compute manifests (gpl_used.bin, compute_used.bin) so the prebuild replay can
// deduplicate captured graphics PSOs by unique library keys and build the used set first.
struct PipelineCaptureIndex;

struct GraphicsPipelineStoreKeys {
    uint64_t pr_lo = 0, pr_hi = 0;
    bool has_fs = false;
    uint64_t fs_lo = 0, fs_hi = 0;
    uint64_t fs_qsm_lo = 0, fs_qsm_hi = 0;
    uint64_t generic_pr_lo = 0, generic_pr_hi = 0;
    // When dead-export pruning is enabled but a scoped shader override suppressed it for this pipeline, the pruned PR
    // key an un-overridden run would have recorded in gpl_used_pruned.bin (zero otherwise).
    uint64_t stock_pruned_pr_lo = 0, stock_pruned_pr_hi = 0;
    // True when `uses_monolithic_override(desc)` holds (mesh pipeline with any overridden stage), so its direct-buffer
    // variant is persisted monolithically per `(desc_hash, root_hash)` rather than via GPL PR/FS libraries.
    bool mono_direct_override = false;
    uint64_t desc_hash = 0, root_hash = 0;
};
GraphicsPipelineStoreKeys graphics_pipeline_store_keys(const GraphicsPipelineDesc& desc, void* com_device = nullptr,
                                                       bool allow_translate = false) noexcept;
struct ReplayClassifyOptions {
    bool allow_prune = true;
    bool translate_all_pruned = false;
    std::function<bool(uint64_t fs_lo, uint64_t fs_hi, uint64_t qsm_lo, uint64_t qsm_hi)> want_translate_fs;
    unsigned threads = 1;
};
// Batch-classifies every indexed pipeline in `cap` in parallel, deduplicating fragment input-word lookups and
// translations per unique FsKey without decoding vertex input layouts or writing aliases for unused pipelines.
void classify_captured_pipelines(void* com_device, const PipelineCaptureIndex& cap, const ReplayClassifyOptions& opts,
                                 std::vector<GraphicsPipelineStoreKeys>& out_keys);
void compute_pipeline_store_key(uint64_t program_hash, uint64_t program_size, uint64_t& lo, uint64_t& hi) noexcept;
void compute_pipeline_batched_store_key(uint64_t program_hash, uint64_t program_size, uint64_t& lo,
                                        uint64_t& hi) noexcept;
// The version of the used-library records (gpl_used.bin) names the key schema of the PR and FS keys above: a change to
// what those keys mix moves it, and a record made under another schema is not read, since its keys name libraries this
// build never makes. 2: the FS key carries dual-source blending. 3: and the full-precision target mask.
inline constexpr uint32_t kGplManifestVersion = 3;
// What the game used, as the device recorded it in the store's folder (gpl_used.bin, compute_used.bin), in the keys
// above; empty where a file is missing or of another version. With dead-export pruning on the PR keys come from
// gpl_used_pruned.bin, or from the generic gpl_used.bin of a store written without pruning when there is none yet:
// `gpl_pruned` says which file was read. A pruning-enabled run can use both pruned and generic libraries.
struct UsedLibraryKeys {
    std::vector<std::pair<uint64_t, uint64_t>> pr, fs, cs;
    bool gpl_pruned = false; // read from gpl_used_pruned.bin
};
UsedLibraryKeys read_used_library_keys(const std::string& dir);
// The pipeline cache's save: `bytes` replace the file at `path` only when all of them were written (through
// `path`.tmp and a rename); otherwise false with the reason, the old file untouched and no temporary left.
bool replace_file_whole(const std::string& path, const void* data, size_t bytes, std::string& why);
// The host program's way to see through a return address it replaced: the app's run log returns a watched call into
// its own trampoline and keeps the guest's return address (host/app runlog.cpp). Given the live return address, the
// resolver gives the guest's; null (the default) takes the live one as the guest's. Read where the layer identifies
// its caller by return address (slot 133).
using ReturnResolver = uint64_t (*)(uint64_t live_return);
void set_return_resolver(ReturnResolver fn);
uint64_t resolve_guest_return_rip(uint64_t live_return) noexcept;
// Slot 133's CPU-access flags from the game's own resource descriptor: read only for
// the two callers whose `out` lies inside that descriptor, identified by their (resolved) return address.
uint32_t slot133_descriptor_access(uint64_t live_return, void* const* out);
// Tests: a root signature object made from a decoded layout (as slot 16 makes one from a blob, keyed the same way),
// for layouts whose packed PRIV blob a test cannot write.
void* make_root_signature_for_test(void* com_device, const RootLayout& layout);
// Tests: a descriptor heap over memory the test chose (as slot 14 makes the game's main heap over range A through the
// q18 allocation hook): type 0 or 1, shader visible.
// The work being recorded into this list (the game's list object) will write [game_gpu_va, +bytes) of copied memory
// on the card with no resource over it: when the list is submitted, the card's bytes become the truth for it
// (GpuMemory::card_writes). For a caller that sees such work recorded without a resource: the structure builder's
// hooks (app/src/bvh_announce.cpp).
void note_card_writes(void* com_list, uint64_t game_gpu_va, uint64_t bytes);
// The work recorded into the list so far writes [game_gpu_va, +bytes) of copied memory the CPU reads afterwards,
// and nothing else writes those bytes meanwhile (the builder's in-place unpack of a structure inside a streamed
// resource): the card copies them into the CPU's copy at this point of the list. No claim is left behind, so nothing
// can come back later over memory the game has since given to something else.
void note_card_copy_back(void* com_list, uint64_t game_gpu_va, uint64_t bytes);
// Native Vulkan RT build/rebuild/copy hooks (active whenever the device negotiated VK_KHR_ray_query +
// VK_KHR_acceleration_structure + RtManager).
bool native_rt_enabled() noexcept;
// NATIV64_VKX_RT=off (read once): the structure builder's hooks build nothing and answer every size with the
// minimum, so no acceleration structure holds card memory and rays find an empty scene (as VODKA's LARP_RT=off).
bool rt_off() noexcept;
// An 8-byte write of `value` to game memory at `game_gpu_va`, in the list's order on the card (the list's
// Write64BitValueBottomOfPipe): the builder's postbuild answers when nothing is built (rt_off).
void record_qword_write(void* com_list, uint64_t game_gpu_va, uint64_t value);
// Single effective native-RT mode across provider identity, alias versioning, and warm certificates:
// negotiated device state once gfx::start() has succeeded, or true before device creation.
bool native_rt_effective(const VkBackendConfig& cfg = {}) noexcept;
// Derives the effective alias translator_version from a base translator version, negotiated RT mode, and
// shader-extension / fast_math modes. Leaves base_version unchanged when all are false/zero.
uint64_t effective_translator_version(uint64_t base_version, bool native_rt, uint32_t xlat_ext_mask = 0,
                                      uint8_t xlat_fast_math = 0) noexcept;
void record_rt_build(void* com_list, RtBuildDesc desc);
void record_rt_rebuild_from_geometry(void* com_list, RtBuildDesc desc);
void record_rt_copy(void* com_list, RtCopyDesc desc);
// Opt-in native Vulkan DLSS Super Resolution, Frame Generation, Ray Reconstruction & Neural Rendering (100% off when
// unset/off).
bool dlss_sr_active() noexcept;
bool dlss_fg_active() noexcept;
bool dlss_rr_active() noexcept;
bool dlss_nr_active() noexcept;
bool dlss_sr_query_optimal(uint32_t output_w, uint32_t output_h, uint32_t& out_render_w, uint32_t& out_render_h,
                           float& out_sharpness);
uint64_t dlss_sr_vram_bytes() noexcept;
bool dlss_sr_create_context(const DlssContextCreateDesc& desc);
void dlss_sr_destroy_context(uint64_t ctx_id);
bool record_dlss_evaluate(void* com_list, DlssEvaluateDesc desc);
bool record_dlss_rr_capture(void* com_list, DlssRrCaptureDesc desc);
bool record_dlss_fg_hudless_capture(void* com_list, Image* display_buf, const DlssHudlessHdrParams* hdr = nullptr);
bool record_dlss_nr_evaluate(void* com_list, Image* display_buf, const DlssHudlessHdrParams* hdr = nullptr);
bool record_dlss_rr_pre_transp_capture(void* com_list, Image* hdr_color);
// Unpacks CS_DenoiseShadowMaskPoissonDisc's 6-bit sqrt-shadow + 2-bit penumbra atlas (src_6bit, R8_UINT)
// into 8-bit linear shadow (dst_8bit, R8_UINT) while keeping src_6bit intact for next-frame temporal history.
// Records a host Vulkan compute pass unpacking the 6-bit sqrt-shadow RT local shadow atlas (`src_6bit`,
// BankedFormat3ETargets[idx], R8_UINT) into 8-bit linear shadow (`dst_8bit`, TraceResolveFormat3ETarget, R8_UINT).
// When the secondary hair/non-BVH targets (`prim_tilemap`, `sec_tilemap`, `sec_atlas`) are also supplied, runs the
// tile-driven unpack + `min(primary_8bit, secondary_8bit)` composite, updating `sec_tilemap` in place while keeping
// `src_6bit` and `prim_tilemap` untouched for next-frame temporal history reprojection.
bool record_rt_local_shadow_unpack(void* com_list, Image* src_6bit, Image* dst_8bit, Image* prim_tilemap = nullptr,
                                   Image* sec_tilemap = nullptr, Image* sec_atlas = nullptr);
// For a check: a command list's pin on retired address-view images (UINT64_MAX: none).
uint64_t list_address_view_pin_for_test(void* list);
// For a check: the first mip the address-view image at `va` holds (UINT32_MAX: no image there).
uint32_t address_texture_first_mip_for_test(void* com_device, uint64_t va);
void* make_descriptor_heap_for_test(void* com_device, uint32_t type, uint32_t descriptors, uint64_t address);

// ---------------------------------------------------------------- for the host's own tests
struct ListProbe {
    size_t stream_bytes = 0;    // always 0 under direct Vulkan recording (no capture stream)
    size_t stream_capacity = 0; // always 0 under direct Vulkan recording
    uint32_t records = 0;
    uint32_t recordings = 0; // Vulkan recordings the list owns
    bool has_pool = false;   // true once the list has created at least one Recording
};
ListProbe probe_list(void* com_list) noexcept;
Image* resource_image(void* com_resource) noexcept;
uint64_t resource_gpu_va(void* com_resource) noexcept;
uint64_t resource_bytes(void* com_resource) noexcept;
// Validates `com_resource` against the live host XsResource registry without dereferencing unowned/stale pointers.
// Returns true and populates `out_gpu_va` / `out_bytes` iff `com_resource` is a live XsResource; otherwise zeros both
// outputs and returns false.
bool try_query_resource_info(const void* com_resource, uint64_t& out_gpu_va, uint64_t& out_bytes) noexcept;
bool is_bink_register_scope_active() noexcept;
// Marks all eligible guest-backed (`contents_from_guest`) Slot-70 and placed COM images at exact `gpu_va` stale
// (deduplicated across both indexes) when a pixel-bearing H1/H2 commit updates an already-cached VA. Returns count.
uint64_t mark_committed_texture_stale_by_va(uint64_t gpu_va);
// Observe-only RT-pool registry: records the active gfxRenderPassId on an open command list, and reads the owning
// guest gfxContext / gfxComputeContext pass ID on command-list Reset (allocator SetAllocatorCallbackX context).
using GuestContextPassIdReader = uint32_t (*)(const void* guest_ctx, uint32_t list_type) noexcept;
void set_guest_context_pass_id_reader(GuestContextPassIdReader fn) noexcept;
void set_command_list_render_pass_id(void* com_list, uint32_t pass_id) noexcept;
uint32_t command_list_render_pass_id_for_test(const void* com_list) noexcept;
uint32_t resolve_reset_render_pass_id_for_test(uint32_t list_type, void* alloc_cb, void* alloc_cb_ctx) noexcept;

// Explicit GPU->host-owned-cached-memory readback handoff for raw-backing `gfxTextureReadback_Copy` calls
// (`rb->cpu_buffer == nullptr`, e.g. PedShot linear targets, Savegame/HDR screenshots, StudioShot PNGs).
// `record_raw_texture_readback` allocates/reuses a host-owned cached CPU buffer, schedules the Vulkan image->host
// transfer on `com_list`, and returns the cached buffer pointer to store into `rb->sample_data`.
// `wait_raw_texture_readback` ensures GPU completion and CPU visibility before conversion `memcpy` / image encode.
// `release_raw_texture_readback` drops the registry entry on `~gfxTextureReadback`.
void* record_raw_texture_readback(void* com_list, uint64_t guest_readback, void* com_resource, uint64_t src_va,
                                  uint64_t byte_size, uint32_t mip = 0, uint64_t caller = 0,
                                  bool* out_cpu_authoritative = nullptr);
bool wait_raw_texture_readback(uint64_t guest_readback);
void release_raw_texture_readback(uint64_t guest_readback);
// The argument records a command signature owns (16 bytes each); returns their count.
uint32_t probe_signature(void* com_signature, uint32_t* words, uint32_t max_args) noexcept;

struct GplStats {
    uint32_t vi_built = 0;
    uint32_t pr_built = 0;
    uint32_t fs_built = 0;
    uint32_t fo_built = 0;
    uint32_t fast_links = 0;
    uint32_t binary_hits = 0;
    uint32_t binary_misses = 0;
    uint32_t binary_restore_failures = 0;
    uint32_t binary_nvdict_transcoded = 0;
    uint32_t binary_nvdict_unhandled = 0;
    uint32_t compute_deferred = 0;
    uint32_t compute_resident = 0;
    uint64_t compute_resident_bytes = 0;
    uint32_t compute_manifest_prewarmed = 0;
    uint32_t gpl_manifest_prewarmed = 0;
    uint32_t pr_bound = 0;
    uint32_t fs_bound = 0;
    uint32_t compute_bound = 0;
    uint32_t gfx_deferred = 0;
    uint32_t worst_frame_restores = 0;
    uint64_t worst_frame_restore_us = 0;
    uint64_t total_restore_us = 0;
    uint32_t lazy_store_misses = 0;
    uint32_t compute_prepare_enqueued = 0;
};
GplStats device_gpl_stats(void* com_device) noexcept;
GplStats active_gpl_stats() noexcept;

// Outcome of draining the host's boot compute compiles into PipelineBinaryStore (hooked at the game's boot shader-group
// drain inside gfxPipelineCache_LoadShaderGroupAndDrain while the watchdog scope is active and the splash animates).
struct BootComputeDrainResult {
    bool ok = false;
    bool timed_out = false;
    size_t compiled = 0;
    size_t outstanding = 0;
    size_t in_flight = 0;
    size_t queued = 0;
    size_t failed = 0;
    uint64_t elapsed_ms = 0;
    uint64_t first_hash = 0;
    std::string first_id;
    std::string why;
};
// Waits for queued/in-flight boot compute compiles on `com_device` (null = active COM device) to finish compiling into
// the store, stopping loudly only if no compile completes for `no_progress_timeout_ms` (0 = immediate check), then
// transitions the pipeline scheduler from Boot (wide) to Play (2-4 threads on frequency cores).
BootComputeDrainResult drain_boot_compute_pipelines(void* com_device = nullptr,
                                                    uint64_t no_progress_timeout_ms = 120000,
                                                    bool emit_failure_event = true);
// Marks whether the app installed the graphics.boot-pipeline-drain code patch; unpatched/synthetic runs fall back to
// Play on the first present, whereas patched runs fall back on the first main-driven present if the hook was missed.
void set_boot_pipeline_drain_hook_armed(bool armed) noexcept;
bool boot_pipeline_drain_hook_armed() noexcept;
// Binds the guest `.data` pointer slots for `gfx_gpu_sync_cells` (0x1475e6ef8, 128 uint64_t sync cells),
// `gfx_gpu_flag_cell` (0x1475e75d0, once-per-frame Range E GPU flag), and `gfx_gpu_marker_frames` (0x1475df268,
// 0xd8-byte CPU-read GPU progress marker array). Safe to call before device creation.
void bind_guest_sync_globals(const uint64_t* sync_cells_ptr_global, const uint64_t* flag_cell_ptr_global,
                             const uint64_t* marker_frames_ptr_global = nullptr) noexcept;
// Called by `graphics.range_e_publish_gpu_flag` right after the game stores `generation` to `cell_va` (strictly
// after FlushRangeE's commits): posts an empty vkQueueSubmit2 signaling the FrameFlag timeline semaphore to
// `generation` (carrying Vulkan's Host Write Ordering Guarantee) and wakes any waiting lane via condition variable.
void publish_frame_flag(uint64_t cell_va, uint64_t generation) noexcept;
// Called by `graphics.gpu_sync_alloc_cell` (`gfxGpuSync_AllocCell` 0x1415de070) when allocating or reusing a
// `gfxGpuSync` cell: atomically bumps the cell's generation and zeroes `*cell_va` synchronized with `gfx_completion`.
void reset_sync_cell(uint32_t cell_idx, uint64_t cell_va = 0) noexcept;
// Count of post-boot recording-thread compute compiles and restores (should be 0 in a warm live run).
uint32_t device_compute_cold_dispatches(void* com_device) noexcept;
// Counts of post-boot graphics PSO misses (Device11 slot 55 state-diff derivation and slot 86 compile/restore/link
// misses; should be 0 in a warm live run after prebuild/prewarm).
struct GraphicsPsoMissStats {
    uint32_t slot55_misses = 0;
    uint32_t slot86_compile_misses = 0;
    uint32_t slot86_restore_misses = 0;
    uint32_t slot86_link_misses = 0;
};
GraphicsPsoMissStats device_graphics_pso_misses(void* com_device = nullptr) noexcept;
// Test seam: override background compute resident-memory caps.
void set_compute_bg_resident_budget_for_test(uint64_t single_bytes, uint64_t total_bytes) noexcept;

struct ImageStats {
    uint64_t live = 0, live_bytes = 0;
    uint64_t guest = 0, guest_bytes = 0;
    uint64_t placed = 0, placed_bytes = 0;
    uint64_t placed_rt = 0, placed_rt_bytes = 0;
    uint64_t aliased = 0, aliased_bytes = 0;
    uint64_t aliased_own = 0, aliased_own_bytes = 0; // aliased placed images holding memory of their own
    uint64_t slot70 = 0, slot70_bytes = 0;
    uint64_t slot70_unmap_evictions = 0;
    uint64_t slot70_hits = 0; // views that found their texture cached
    uint64_t slot70_replaced = 0, slot70_replaced_described = 0, slot70_replaced_copies = 0; // XsDevice
    uint64_t slot70_cube_same_va_evictions = 0; // SameVaReusedPool evictions triggered by dimension-9 cube views
    uint64_t slot70_unmap_seq_spared = 0;
    uint64_t slot70_double_held_vram_bytes = 0;
    // Detile requests for textures already detiled once (VkDeviceContext::RedetileSource::Unmap).
    uint64_t redetile_unmap = 0;
    // Placed textures that took the image of a live one with the same description at the same address (slot 133).
    uint64_t placed_shared = 0;
    // Stage 1A: Eligible streamed arena slot-133 placed textures kept metadata-only until first pixel exposure.
    uint64_t lazy_placed_deferred = 0;
    uint64_t lazy_placed_materialized = 0;
    uint64_t lazy_placed_released_unmaterialized = 0;
    uint64_t retired = 0, retired_bytes = 0;
    uint64_t slot70_epoch = 0, slot70_min_epoch = 0;
    uint64_t dedicated_allocs = 0, dedicated_bytes = 0;
    uint64_t slab_count = 0, slab_alloc_bytes = 0, slab_used_bytes = 0;
    uint64_t rt_pool_contig = 0, rt_pool_sparse = 0, rt_pool_logical_bytes = 0, rt_pool_backing_bytes = 0;
    uint64_t heap_usage_bytes = 0, heap_budget_bytes = 0;
    VkDeviceContext::BindlessCheckStats bindless_check{};
};
using BindlessCheckStats = VkDeviceContext::BindlessCheckStats;
ImageStats active_image_stats() noexcept;
BindlessCheckStats active_bindless_check_stats() noexcept;
std::string active_bindless_check_summary();
// Opt-in peak-aligned slot-133 vs slot-70 placed VRAM census (GFX_LOG_PLACED_CENSUS=<path>; empty = off).
// Finalizes the report (writing to GFX_LOG_PLACED_CENSUS) and returns a concise headline summary string (empty if off).
std::string finalize_placed_vram_census(bool once = true);
// Tests: configure/finalize the placed VRAM census programmatically on the active device.
void configure_placed_vram_census_for_test(const std::string& path);
CensusReport finalize_placed_vram_census_for_test();

// Tests: run `between` on the next slot-70 texture creation before the new image is cached.
void set_slot70_insert_hook_for_test(std::function<void()> between);
// Tests: run `during_build` on the next slot-70 off-lock candidate image build (one shot; runs OUTSIDE slot70_mutex,
// so tests can concurrently run unmaps / slot-70 calls to verify lock-free build and race-safe commit/discard).
void set_slot70_build_hook_for_test(std::function<void()> during_build);
// Tests: total interval-tree node visits across slot-70 range evictions (verifies O(log N + hits) scaling).
uint64_t slot70_evict_query_visits_for_test() noexcept;
// Tests: opt into CopyDescriptorsSimple replaced-view copy counting without enabling checking/logging globally.
void set_slot70_replaced_copy_tracking_for_test(bool enabled) noexcept;
// Tests: synchronously evict cached slot-70 address textures overlapping [va, va + bytes).
void evict_address_textures_in_range(uint64_t va, uint64_t bytes, uint64_t unmap_seq = 0);

// Optional callback invoked inside stop_loudly before _exit (mirrors app's stop reporter in tests).
using StopHook = std::function<void(const char* what)>;
void set_stop_hook(StopHook fn);

// Explicit Bink cached-CPU -> Vulkan VkImage plane lifecycle & atomic multi-plane frame upload.
struct BinkPlaneUpload {
    uint64_t guest_va = 0;
    const void* src_bytes = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pitch = 0;
    uint64_t bytes = 0;
};
void bink_enter_register_scope() noexcept;
void bink_leave_register_scope() noexcept;
void bink_register_plane(uint64_t guest_va, uint64_t bytes);
bool bink_upload_planes(const BinkPlaneUpload* planes, size_t count);
bool bink_upload_plane(uint64_t guest_va, const void* src_bytes, uint32_t width, uint32_t height, uint32_t pitch,
                       uint64_t bytes);
void bink_unregister_plane(uint64_t guest_va, uint64_t bytes);

void start_quad_sample_mask_pipeline(const void* com_pso);

} // namespace host::gfx
