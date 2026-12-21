#pragma once

// The seam between the interface layer (d3d12_xs.cpp) and the Close translator (vk_translate.cpp).

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include <memory>
#include <vector>

#include "gfx/cmd_recorder.h"
#include "gfx/descriptor_heap.h"
#include "gfx/fssm_used_resources.h"
#include "gfx/root_binding.h"
#include "gfx/rt_manager.h"
#include "gfx/translation_provider.h"

namespace host::gfx {

class VkDeviceContext;
class HostObject;
struct Recording;
struct DlssEvaluateDesc;
struct DlssRrCaptureDesc;

namespace textures {
struct TextureReadbackBuffer;
}
namespace xlat_detail {
class Translator;
}

struct TranslateStats {
    uint64_t barriers_emitted = 0;
    uint64_t compute_barriers = 0; // of them, in the form between dispatches (vk_translate.cpp, flush_barrier)
    uint64_t compute_barriers_after_one = 0; // of those, with one dispatch since the dependency before
    uint64_t compute_draw_switches = 0;      // a dispatch after a draw in one command buffer, or a draw after one
    uint64_t root_tables = 0;                // root tables written (root_table.h)
    uint64_t dispatches = 0;                 // dispatches recorded
    uint64_t draws = 0;                      // draws recorded
    uint64_t segment_splits = 0;
    uint64_t compute_binds = 0; // compute pipelines bound (a dispatch whose program differs from the one before it)
    uint64_t timestamp_queries_reset = 0;  // slot-72 timestamp queries the recording resets before writing them
    uint64_t render_passes_begun = 0;      // vkCmdBeginRendering calls recorded for guest draws
    uint64_t indirect_draws_coalesced = 0; // consecutive ExecuteIndirect draws folded into multi-draw indirect
    uint64_t dyn_state_cmds = 0;           // dynamic-state / VB / IB Vulkan setter calls recorded before draws
};

// What forced a deferred one-way (colour twin -> depth/stencil) writeback for tiled lighting (#24560/#24561).
enum class TwinFlush : uint8_t {
    kClose,     // end of the command list
    kSegment,   // segment split
    kSyncPoint, // GDK SyncTop/BottomOfPipeX or WriteQword sync point
    kDraw,      // graphics draw or mesh dispatch
    kDispatch,  // non-tiled-lighting compute dispatch (or indirect dispatch)
    kImageOp,   // clear, copy, or lowered depth op touching the target (or an alias)
    kBarrier,   // aliasing barrier, discard, or barrier on an aliased peer image
    kOp,        // any other host op
    kCapacity,  // more than Translator::kMaxPendingTwins pending
    kCapture,   // frame capture flushes immediately after dispatch
    kCount,
};
void count_twin_flush(TwinFlush why, uint64_t twins, uint8_t op = 0) noexcept;

// Direct Vulkan command-buffer recorder driven at each ID3D12GraphicsCommandList vtable call on the calling thread
// (no capture-and-replay bytecode stream). A command list creates one lazily on its first command and reuses it across
// Reset/Close; VkCommandBuffer acquisition and vkBeginCommandBuffer stay lazy until the first GPU-visible op so
// empty and state-only lists touch no Vulkan command buffers.
class DirectRecorder {
  public:
    using AcquireRecordingFn = Recording* (*)(void* ctx);

    explicit DirectRecorder(VkDeviceContext& ctx);
    // Convenience constructor for unit tests that already own a Recording* and TranslateStats.
    DirectRecorder(VkDeviceContext& ctx, Recording& rec, TranslateStats& stats);
    ~DirectRecorder();
    DirectRecorder(const DirectRecorder&) = delete;
    DirectRecorder& operator=(const DirectRecorder&) = delete;

    // Starts a fresh recording session (reusing internal state/RootBinder capacity). When `rec` is null,
    // `acquire_fn(acquire_ctx)` is invoked lazily on the first op that requires a Recording.
    void begin(Recording* rec, bool compute_list, uint32_t initial_pass_id, AcquireRecordingFn acquire_fn = nullptr,
               void* acquire_ctx = nullptr, TranslateStats* external_stats = nullptr);
    void begin(Recording& rec);
    // Finalizes the open recording: flushes pending compute runs, rendering, depth twins, clears, timestamp copies,
    // and trailing barriers, and ends the active VkCommandBuffer. Returns the finalized Recording* (null if the list
    // was completely empty with no commands).
    Recording* finish(TranslateStats& out_stats);
    // Discards an unclosed recording (e.g. Reset or list destruction before Close).
    void abort();

    bool has_any_commands() const noexcept;
    Recording* active_recording() const noexcept;
    uint32_t copy_back_count_for_test() const noexcept;

    // ---- State setters (do not open a VkCommandBuffer)
    void cmd_om_set_render_targets(uint32_t count, const HostDescriptor* rtvs, bool has_dsv, const HostDescriptor& dsv);
    void cmd_set_pipeline_state(void* pso);
    void cmd_set_pipeline_state_known(void* pso, bool is_gfx, uint32_t static_sample_mask);
    void cmd_set_root_signature(bool compute, void* rs);
    void cmd_set_descriptor_heaps(uint32_t count, void* const* heaps);
    void cmd_set_root_table(bool compute, uint32_t index, uint64_t handle);
    void cmd_set_root_view(bool compute, uint32_t kind, uint32_t index, uint64_t va);
    void cmd_set_root_constants(bool compute, uint32_t index, uint32_t dest_offset, uint32_t count,
                                const uint32_t* values);
    void cmd_ia_set_topology(uint32_t topo);
    void cmd_rs_set_viewports(uint32_t count, const D3D12Viewport* vps);
    void cmd_rs_set_scissors(uint32_t count, const D3D12Rect* rects);
    void cmd_om_set_blend_factor(const float factor[4]);
    void cmd_om_set_stencil_ref(uint32_t ref);
    void cmd_ia_set_index_buffer(bool bound, const D3D12IndexBufferView& view);
    void cmd_ia_set_vertex_buffers(uint32_t start, uint32_t count, const D3D12VertexBufferView* views);
    void cmd_set_depth_bounds(float lo, float hi);
    void cmd_set_pipeline_bool_75(uint32_t flag);
    void cmd_clear_batch_scope_101(uint32_t enable);
    void cmd_set_shading_rate(uint32_t rate, uint32_t comb0, uint32_t comb1);
    void cmd_set_shading_rate_image(void* res);
    void cmd_set_sample_mask(uint64_t mask);
    void cmd_set_render_pass_id(uint16_t pass_id);

    // ---- Barriers (coalesced online)
    void cmd_barrier(const CmdBarrier& b);
    void cmd_image_barrier(const CmdImageBarrier& b);

    // ---- GPU-visible operations (lazily begin VkCommandBuffer)
    void cmd_draw_instanced(uint32_t v, uint32_t i, uint32_t sv, uint32_t si);
    void cmd_draw_indexed(uint32_t n, uint32_t i, uint32_t si, int32_t bv, uint32_t st);
    void cmd_dispatch(uint32_t slot, uint32_t x, uint32_t y, uint32_t z, uint32_t word = 0);
    void cmd_execute_indirect(const CmdExecuteIndirect& c);
    void cmd_dispatch_mesh(uint32_t x, uint32_t y, uint32_t z);
    void cmd_clear_rtv(const CmdClearRtv& c);
    void cmd_clear_dsv(const CmdClearDsv& c);
    void cmd_copy_buffer_region(uint64_t dst_va, uint64_t src_va, uint64_t bytes);
    void cmd_copy_buffer_image(bool to_image, const CmdCopyBufferImage& c);
    void cmd_copy_image(const CmdCopyImage& c);
    void cmd_copy_memory(uint64_t dst_va, uint64_t src_va, uint64_t bytes, uint32_t flags = 0, uint64_t caller = 0);
    void cmd_texture_readback(Image* img, std::shared_ptr<textures::TextureReadbackBuffer> handoff,
                              uint64_t handoff_gen, uint32_t mip_mask = ~0u, uint64_t src_offset = 0,
                              uint64_t caller = 0);
    void cmd_copy_back(uint64_t va, uint64_t bytes);
    void cmd_begin_query(QueryPool* pool, uint32_t d3d_type, uint32_t index);
    void cmd_end_query(QueryPool* pool, uint32_t d3d_type, uint32_t index);
    void cmd_resolve_query(QueryPool* pool, uint32_t d3d_type, uint32_t start, uint32_t count, uint64_t dst_va);
    void cmd_write_dword(const CmdWriteDword& c);
    void cmd_write_qword(const CmdWriteQword& c);
    void cmd_write_timestamp(const CmdWriteTimestamp& c);
    void cmd_wait_memory(const CmdWaitMemory& c);
    void cmd_list_config_sync(bool is_131, const uint64_t q[4]);
    void cmd_rt_op(RtOpPayload payload);
    void cmd_dlss_evaluate(const DlssEvaluateDesc& desc);
    void cmd_dlss_rr_capture(const DlssRrCaptureDesc& desc);
    void cmd_rt_local_shadow_unpack(Image* src_6bit, Image* dst_8bit, Image* prim_tilemap = nullptr,
                                    Image* sec_tilemap = nullptr, Image* sec_atlas = nullptr);
    void cmd_note_card_writes(uint64_t va, uint64_t bytes);

  private:
    std::unique_ptr<xlat_detail::Translator> impl_;
    TranslateStats* bound_stats_ = nullptr;
};

// The decoded layout of a root signature object (slot 16), for binding at draw and dispatch time.
const RootLayout* root_layout_of(const void* com_root_signature);
// A shader-visible descriptor heap's GPU start and its final device address; *sampler says which heap it is.
HeapBinding heap_binding_of(VkDeviceContext& ctx, const void* com_heap, bool* sampler);

// A pipeline's Vulkan object (null until a translation exists), the console's group shape of its compute program and
// the signature key its translation states; a root signature's key as the device computed it.
// ensure_compute_pipeline materializes a deferred compute PSO on its first dispatch (no-op if already resident or
// graphics).
void ensure_compute_pipeline(const void* com_pso);
// ensure_graphics_pipeline materializes a deferred GPL graphics PSO (restoring PR/FS shader libraries from
// PipelineBinaryStore and fast-linking) on its first draw (no-op if already resident or non-deferred).
void ensure_graphics_pipeline(const void* com_pso);
// GDK-GFX-01: lazily compiles or fast-links the opt-in `quad_sample_mask = true` variant of a graphics PSO (or
// attaches the cached depth-only helper fragment shader when the PSO has no pixel shader).
VkPipeline ensure_quad_sample_mask_graphics_pipeline(const void* com_pso);
// Opt-in GFX_INSTANCE_COMPUTE_RUNS=1: O(1) lock-free readiness probe (true when variant is already known unavailable
// or queued on a background worker, so lookahead skips scanning).
bool batched_compute_pipeline_skip_scan(const void* com_pso) noexcept;
// Opt-in GFX_INSTANCE_COMPUTE_RUNS=1: lazily restores (restore-only) from PipelineBinaryStore or queues async
// compilation on pso62-prep workers for the batched compute variant of `com_pso`. Lock-free fast path once ready;
// returns VK_NULL_HANDLE while compiling or when ineligible so Close falls back to individual dispatches with 0 stall.
VkPipeline ensure_batched_compute_pipeline(const void* com_pso);
uint64_t pipeline_batched_family_id(const void* com_pso) noexcept;
// Test helpers: allow synchronous cold build or wait for queued async batched compute builds.
void set_batched_compute_sync_compile_for_test(bool enable) noexcept;
void wait_batched_compute_pipelines_for_test(void* com_device);
// Tier 1 Multi-Draw Mesh-Shader Folding: lazily restores or queues async build of the `.batched.spv`
// (BATCHED_MESH_DRAW) companion graphics pipeline for an eligible `native-v1` mesh PSO (depth-only or MS+PS).
// Lock-free once resolved; returns VK_NULL_HANDLE while compiling or when ineligible so Close falls back to individual
// draws with 0 stall.
VkPipeline ensure_batched_mesh_pipeline(const void* com_pso);
void set_batched_mesh_sync_compile_for_test(bool enable) noexcept;
void wait_batched_mesh_pipelines_for_test(void* com_device);
// Replicates a graphics PSO's 16-bit per-pixel sample mask across all four 2x2 quad lanes.
inline constexpr uint64_t replicate_sample_mask_quad(uint32_t sample_mask) noexcept {
    const uint64_t m16 = uint64_t(sample_mask & 0xFFFFu);
    return m16 | (m16 << 16) | (m16 << 32) | (m16 << 48);
}
// Returns true and writes the PSO's static 32-bit sample mask when `com_pso` is a graphics PSO; returns false for
// null or compute PSOs without triggering deferred materialization.
bool pipeline_graphics_sample_mask(const void* com_pso, uint32_t& out_mask) noexcept;
// start_graphics_pipeline begins building a deferred graphics PSO on a background worker (a list bound it: its draw
// follows at Close). high_priority=true (SetPipelineState) drains ahead of speculative create-time compiles (false).
void start_graphics_pipeline(const void* com_pso, bool high_priority = true);
VkPipeline pipeline_vk(const void* com_pso);
void pipeline_console_group(const void* com_pso, uint32_t out[3]);
uint32_t pipeline_root_key(const void* com_pso);
// A pipeline's cache entry (lives as long as the device; null for none) and its description (hash, programs, name).
const void* pipeline_entry_of(const void* com_pso);
std::string describe_pipeline_entry(const void* entry);
// perf-frametime gate 61: what a graphics program may write (d3d12_pipelines_graphics.cpp): 2 nothing, 1 image writes
// only, 0 buffer stores / atomics, -1 not known yet (asked for first); stats: programs known, jobs queued, translated,
// failed, learned from builds, dropped (queue bound).
// The translator identity program_writes.txt is kept for (set once at start, before any fact; empty: not kept).
void set_program_write_identity(const std::string& identity);
int program_write_level(uint64_t hash) noexcept;
void program_write_note(uint64_t hash, const std::vector<uint32_t>& spirv);
void program_write_stats(uint64_t out[7]) noexcept;
bool program_write_claim(uint64_t hash);     // not known nor queued: now queued (true)
bool program_write_is_wanted(uint64_t hash); // a split window asked for it
size_t program_write_take_wanted(std::vector<uint64_t>& out); // the programs split windows asked for, not known yet
void program_write_done(uint64_t hash, const std::vector<uint32_t>* spirv, const std::vector<uint32_t>* extra);
void program_write_queue_stats(uint64_t jobs, uint64_t dropped) noexcept;
// The root signature a pipeline was created with, when it is of that kind (compute or graphics): its own table extents,
// whatever signature a list binds beside it.
const RootLayout* pipeline_root_layout(const void* com_pso, bool compute);
struct ShaderUsedTableSlots;
// The shader's own PRIV/RTS0 RootLayout (authoritative under Q38 shared root-signature cache keys); nullptr when a
// synthetic/test shader carries no embedded root signature.
const RootLayout* pipeline_own_root_layout(const void* com_pso, bool compute) noexcept;
// Compute shader's FSSM XBSC_UsedResourceInfo static table slots (populated when GFX_CAPTURE_PACKET is enabled).
VkPipeline pipeline_heap_trace(const void* com_pso);
// perf-frametime gate 67: a compute pipeline's access-census variant (xlat::instrument_census), built in the background
// from the pipeline's creation when GFX_CENSUS is set; VK_NULL_HANDLE until built (or when it cannot be).
VkPipeline pipeline_census(const void* com_pso);
VkPipeline pipeline_census_gfx(const void* com_pso); // gate 67c: GFX_CENSUS_GFX graphics variant, or null
void census_request(const void* com_pso); // queue its census variant's background build (once)
const ShaderUsedTableSlots* pipeline_used_table_slots(const void* com_pso) noexcept;
// Graphics pipeline UAV table slots decoded from its own stages' PRIV/RTS0 signatures (known==false if any stage lacks
// an embedded signature, in which case callers fall back to the bound/creation root signature).
TableUavSlots pipeline_graphics_uav_slots(const void* com_pso, bool& out_unbounded, bool& out_directly_indexed,
                                          bool* out_direct_uav_image_possible = nullptr) noexcept;
LaunchLayout pipeline_launch(const void* com_pso);
bool pipeline_reads_thread_counts(const void* com_pso);
uint32_t root_key_of(const void* com_root_signature);

// Pipelines a device has built (the store builds one per distinct description).
uint32_t device_pipelines_built(void* com_device);
// The store's collision check: the same description hash with another kind or identity stops loudly.
void require_same_pipeline(bool stored_compute, const std::string& stored, bool compute, const std::string& canonical,
                           uint64_t hash);

// Whether a command signature (slot 41) has an argument of the given type.
bool command_signature_has_argument(const void* com_signature, uint32_t type);
// Single-argument command signature: returns true with its D3D12_INDIRECT_ARGUMENT_TYPE (0 Draw, 1 DrawIndexed,
// 2 Dispatch, 10 DispatchMesh) and byte stride; false for empty or multi-argument signatures.
bool command_signature_single_arg(const void* com_signature, uint32_t& out_type, uint32_t& out_stride);
// The record stride of a signature of mesh dispatches: exactly one argument, of type 10 (DispatchMesh, three group
// counts; the game's fifth set-up signature, 0x142479646). 0 for any other signature.
uint32_t command_signature_mesh_stride(const void* com_signature);

// A compute pipeline's program hash (0 for graphics or none).
uint64_t pipeline_program_hash(const void* com_pso);
// A graphics pipeline's pixel-shader program hash (0 for compute, depth-only, or none).
uint64_t pipeline_ps_hash(const void* com_pso);

// A graphics pipeline's topology type (1 point, 2 line, 3 triangle, 4 patch, 0x13 rect list); 0 for compute.
uint32_t pipeline_topology_type(const void* com_pso);
// Vulkan 1.3 dynamic rasteriser and depth-stencil state carried by a graphics PSO and emitted on pipeline change
// (dirty-tracked in Translator so consecutive draws with matching state emit zero extra commands).
struct PipelineDynamicState {
    VkCullModeFlags cull_mode = VK_CULL_MODE_NONE;
    VkFrontFace front_face = VK_FRONT_FACE_CLOCKWISE;
    float depth_bias_constant = 0.0f; // pre-scaled x256 when depth format uses the D16S8 -> D24S8 stand-in
    float depth_bias_clamp = 0.0f;
    float depth_bias_slope = 0.0f;
    VkCompareOp depth_compare_op = VK_COMPARE_OP_ALWAYS;
    VkStencilOp front_fail = VK_STENCIL_OP_KEEP;
    VkStencilOp front_pass = VK_STENCIL_OP_KEEP;
    VkStencilOp front_depth_fail = VK_STENCIL_OP_KEEP;
    VkCompareOp front_compare = VK_COMPARE_OP_NEVER;
    VkStencilOp back_fail = VK_STENCIL_OP_KEEP;
    VkStencilOp back_pass = VK_STENCIL_OP_KEEP;
    VkStencilOp back_depth_fail = VK_STENCIL_OP_KEEP;
    VkCompareOp back_compare = VK_COMPARE_OP_NEVER;
    uint32_t stencil_compare_mask = 0;
    uint32_t stencil_write_mask = 0;
    bool depth_bias_enable = false;
    bool depth_test_enable = false;
    bool depth_write_enable = false;
    bool depth_bounds_test_enable = false;
    bool stencil_test_enable = false;
    bool operator==(const PipelineDynamicState&) const = default;
};

// VK_EXT_extended_dynamic_state3 (+ VK_EXT_extended_dynamic_state2 logicOp) fragment-output dynamic state carried
// by a graphics PSO and emitted lazily before graphics draws when VkDeviceContext::eds3_fo_dynamic() is active.
struct FoDynamicState {
    uint32_t color_count = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkSampleMask sample_mask = 0xFFFFFFFFu;
    VkLogicOp logic_op = VK_LOGIC_OP_NO_OP;
    bool alpha_to_coverage = false;
    bool logic_op_enable = false;
    VkBool32 blend_enable[8]{};
    VkColorBlendEquationEXT blend_equation[8]{};
    VkColorComponentFlags color_write_mask[8]{};
};

// Split geometry (GFX_SPLIT_GEOMETRY=<mesh hash>[,..], perf-frametime): a mesh pipeline's two twins, built in the
// background: phase 1 (the mesh program as batched compute writing records) and the copy-mesh pipeline (same state,
// the copy-mesh in the mesh stage). `words`: one group's record (xlat Description::split_record_words).
struct SplitTwin {
    bool reads_images = false; // perf-frametime: phase 1 has an image instruction (zero-cut hazard rule)
    uint64_t p1_key = 0;       // perf-frametime: phase 1's SPIR-V hash: twins with equal keys share zero-cut slots
    VkPipeline phase1 = VK_NULL_HANDLE;
    VkPipeline copy = VK_NULL_HANDLE;
    uint32_t words = 0;
    uint64_t ms_hash = 0;
    bool auto_twin = false; // perf-frametime gate 63: an automatic twin (not listed in GFX_SPLIT_GEOMETRY)
    // perf-frametime gate 67 (5B stage 1): the native-v1 pairing: the lean copy-mesh (mode 2, no fallback body) with the
    // game's native pack pixel shader (GFX_NATIVE_PS_DIR); null when the pairing is not proven safe for this twin
    VkPipeline native_copy = VK_NULL_HANDLE;
    // its complement (mesh_split 5, translated, v1): the groups without a record run the program's body, so a split draw
    // through the pairing is exact even when its index run or pool overflowed (drawn right after the native draw)
    VkPipeline native_rest = VK_NULL_HANDLE;
};
// perf-frametime gate 63: the pipeline layer's hook for automatic split twins: the translator calls it when a mesh
// pipeline without twins is bound in its 3rd frame (vk_translate_split.cpp keeps it; d3d12_pipelines_graphics.cpp sets it).
using SplitAutoHook = void (*)(const void* com_pso);
void set_split_auto_hook(SplitAutoHook hook) noexcept;
SplitAutoHook split_auto_hook_fn() noexcept;

// What a draw needs of its pipeline, read once per pipeline change (Translator::draw).
struct PipelineDrawInfo {
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t topology_type = 0; // 0 for compute
    uint32_t root_key = 0;
    uint32_t vertex_bindings = 0;
    bool mesh = false;      // a mesh pipeline: drawn only by ExecuteIndirect with argument type 10 (topology_type 0)
    uint8_t blend_mask = 0; // render targets the pipeline blends into (reads)
    bool depth_reads = false, depth_writes = false;
    // Bitmask for O(1) per-draw alias tracking: bits 0..8 = read (RT 0..7 blended, bit 8 depth_reads);
    // bits 9..17 = write (RT 0..7 non-zero colorWriteMask, bit 17 depth_writes); bit 18 = stencil read;
    // bit 19 = stencil_writes.
    uint32_t alias_rw_mask = 0;
    uint32_t static_sample_mask = 0xFFFFFFFFu;
    const PipelineDynamicState* dyn = nullptr;
    const FoDynamicState* fo_dyn = nullptr;
    bool uses_rt = true;
    bool native_abi = false;          // a native-v1 stage (native_binding_abi.h)
    bool has_ps = true;               // false for depth-only graphics pipelines
    bool batched_ms_eligible = false; // native-v1 mesh PSO (depth-only or MS+PS) eligible for multi-draw folding
    const SplitTwin* split = nullptr; // its split-geometry twins once built (null: draw it whole)
};
PipelineDrawInfo pipeline_draw_info(const void* com_pso);
struct GraphicsPacketPipeline;
std::shared_ptr<const GraphicsPacketPipeline> pipeline_graphics_packet(const void* com_pso);
// What a compute dispatch needs of its pipeline, read once per pipeline change (GFX-B04).
struct PipelineComputeInfo {
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t root_key = 0;
    uint32_t console_group[3] = {1, 1, 1};
    LaunchLayout launch = LaunchLayout::RootRegisters;
    bool reads_thread_counts = false;
    TableUavSlots uav_slots; // of the program's own signature; not `known` when it carries none (a test's program)
    bool uav_has_unbounded = false; // true if program's own signature is bindless or has an unbounded UAV range
    bool table_uav_unbounded =
        false;                     // true only if a dynamically-indexed table UAV range is unbounded (excludes DI flag)
    uint32_t wave_groups = 1;      // workgroups launched per console group along x (one console wave each)
    bool has_global_store = false; // true if shader emits global/flat stores or global atomics (or unknown)
    bool all_addresses_from_descriptors = false; // true iff proven descriptor-only
    bool uses_rt = true;
    bool uses_images = true;                   // false iff proven buffer-only (zero VkImage accesses)
    bool direct_uav_image_possible = false;    // true if directly-indexed shader may load a UAV texture from res_heap
    FssmDirectHeapAccess direct_heap_access{}; // FSSM type-7 direct ResourceDescriptorHeap access classification
    bool native_abi = false;                   // native-v1 program (native_binding_abi.h)
    uint64_t batched_family_id = 0;            // non-zero when `.batched.spv` is a shared multi-PSO uber-kernel family
    uint32_t batched_variant_id = 0;           // uniform per-instance variant ID written to InstanceRecord::reserved[0]
    uint32_t batched_flags = 0;                // DiagConfig::kBatchedFlag* bitmask
    bool dlss_rr_bypass = false;               // true when DLSS-RR console spatial denoiser bypass pipeline is bound
};

// S1: Scan bounded descriptor-table UAV runs without rejecting ordinary unbounded UAV ranges (num_descriptors ==
// 0xFFFFFFFFu) or overflowing 32-bit offsets; sets `has_unbounded = true` for any unbounded/bindless UAV access.
inline TableUavSlots bounded_table_uav_slots(const RootLayout& layout, bool& has_unbounded) noexcept {
    TableUavSlots out;
    out.known = true;
    if ((layout.flags & 0x400u /*D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED*/) != 0)
        has_unbounded = true;
    for (size_t p = 0; p < layout.parameters.size(); ++p) {
        const RootParameterLayout& param = layout.parameters[p];
        if (param.parameter_type != 0)
            continue;
        uint64_t next = 0;
        bool table_unbounded = false;
        for (const RootDescriptorRangeLayout& r : param.ranges) {
            uint64_t first = 0;
            if (r.offset_in_descriptors_from_table_start == 0xFFFFFFFFu) {
                if (table_unbounded) {
                    if (r.range_type == 1 && r.num_descriptors != 0)
                        has_unbounded = true;
                    continue;
                }
                first = next;
            } else {
                first = r.offset_in_descriptors_from_table_start;
                table_unbounded = false;
            }
            if (r.num_descriptors == 0xFFFFFFFFu) {
                table_unbounded = true;
                if (r.range_type == 1)
                    has_unbounded = true;
                continue;
            }
            next = first + uint64_t(r.num_descriptors);
            if (r.range_type != 1 || r.num_descriptors == 0)
                continue;
            if (out.runs && out.run[out.runs - 1].parameter == p &&
                uint64_t(out.run[out.runs - 1].first) + out.run[out.runs - 1].count == first &&
                uint64_t(out.run[out.runs - 1].count) + r.num_descriptors <= 0xffffu) {
                out.run[out.runs - 1].count = uint16_t(out.run[out.runs - 1].count + r.num_descriptors);
            } else if (out.runs == TableUavSlots::kMaxRuns || p > 0xff || first > 0xffffu ||
                       r.num_descriptors > 0xffffu || next > 0xffffu) {
                out.overflow = true;
            } else {
                out.run[out.runs++] = {uint8_t(p), uint16_t(first), uint16_t(r.num_descriptors)};
            }
        }
    }
    return out;
}
PipelineComputeInfo pipeline_compute_info(const void* com_pso);
// A graphics pipeline's vertex-buffer bindings (bit per input slot; slot 31 the layer's stand-in constant).
uint32_t pipeline_vertex_bindings(const void* com_pso);

// "hash 0x… (VS 0x…/size, PS …)" for a pipeline object, for loud stops.
std::string describe_pipeline(const void* com_pso);

// Stage program hashes for per-draw/dispatch GPU timestamps (channel gpu_op).
// stage_hash: [0]=CS (compute) or VS/MS (graphics), [1]=PS, [2]=GS.
struct PipelineProfileInfo {
    uint64_t pso_hash = 0;
    uint64_t stage_hash[3] = {};
    uint8_t is_compute = 0;
    uint8_t is_mesh = 0;
};
PipelineProfileInfo pipeline_profile_info(const void* com_pso);

// Stage 6C: guarded profile-guided image-class specialization (PgoConfig::specialize, on by default with
// restore_only: only variants already stored are used).
bool pgo_specialize_enabled() noexcept;
bool pipeline_pgo_active(const void* com_pso) noexcept;
void set_pgo_specialize_for_test(int state) noexcept; // -1 = follow PgoConfig, 0 = off, 1 = on
// Tests only: the calling thread's Closes use the generic pipeline (as with no stored variant or PGO off).
struct ScopedForceGenericPgo {
    bool prev = false;
    ScopedForceGenericPgo() noexcept;
    ~ScopedForceGenericPgo() noexcept;
};
bool pgo_force_generic_active() noexcept;

// Tests only: disables UAV barrier elision on the calling thread (as capture and conservative barriers do).
struct ScopedForceNoUavBarrierElision {
    bool prev = false;
    ScopedForceNoUavBarrierElision() noexcept;
    ~ScopedForceNoUavBarrierElision() noexcept;
};
bool force_no_uav_barrier_elision_active() noexcept;

// What a lookup with the same inputs (pipeline and root constants) would count if
// repeated later in the same Close. None: a repeat is not the same lookup (this one counted an online observation,
// stepped a failure backoff, or was cap-rejected, or per-lookup logging is on) and must run in full.
enum class PgoRepeat : uint8_t { None, Missing, Mismatch, Complete, Ready, Pending, ReadyUserConst };
inline constexpr uint32_t kPgoRepeatKinds = 7;

struct SpecializedPipelineResult {
    VkPipeline pipeline = VK_NULL_HANDLE;
    HostObject* lifetime_pin = nullptr; // retained on return; caller transfers ownership to Recording::retained
    bool specialized = false;
    uint32_t witnessed_const_mask = 0; // root-constant dword bits witnessed by `pipeline` (0 if none)
    PgoRepeat repeat = PgoRepeat::None;
};

struct PgoSpecStats {
    uint64_t lookups = 0;
    uint64_t witness_complete = 0;
    uint64_t witness_missing = 0;
    uint64_t witness_mismatch = 0;
    uint64_t ready_hits = 0;
    uint64_t pending_hits = 0;
    uint64_t failure_hits = 0;
    uint64_t admitted = 0;
    uint64_t built = 0;
    uint64_t build_failures = 0;
    uint64_t cap_rejected = 0;
    uint64_t profile_entries = 0;
    uint64_t user_const_built = 0;
    uint64_t user_const_ready_hits = 0;
    uint64_t user_const_witness_misses = 0;
    uint64_t user_const_disqualified = 0;
};

SpecializedPipelineResult lookup_specialized_pipeline(const void* com_pso, bool compute, const RootBinder& binder);
// A Close's lookups answered from its own earlier identical lookups (Translator's PGO memo), counted into the device's
// statistics once per Close as if each had run (indexed by PgoRepeat). `com_pso`: any pipeline of the device.
void count_repeated_pgo_lookups(const void* com_pso, const uint32_t (&counts)[kPgoRepeatKinds]) noexcept;
size_t load_pgo_profile(void* com_device, const std::string& path);
PgoSpecStats device_pgo_stats(void* com_device) noexcept;
void log_pgo_stats(void* com_device);
void wait_pgo_specializations_for_test(void* com_device);
void set_pgo_online_admit_threshold_for_test(void* com_device, uint32_t threshold);

// Decodes a recording's saved command stream and bound memory/descriptor state on a GPU hang timeout (cold path only).
// Prints a recording's operations: the first 80, and whatever their index every one from `focus` to `focus_last`
// (marked ">>"; `focus_last` below `focus` means `focus` alone) with the two either side.
// Prints operations `first` to `last` of a recording from its always-on op trace (kind and pipeline with its programs),
// for a hang report without detailed fault tracing (no command stream kept).
void print_op_trace(const Recording& rec, FILE* out, size_t first, size_t last);
// Same, plus dumps the bound root views, bound root tables (decoded V#/T# descriptors and GpuMemory owners), root
// signature key, and active pipeline variant flags of the first kOpTraceInputDumps entries printed: on a lost device
// several of a recording's operations run at once, any of which can be the one that faulted. Takes only try-locks, so
// a device-loss report can call it while another thread holds a lock and waits on the lost device.
// `faults` (VK_EXT_device_fault's address and precision pairs): every printed operation's bound buffer views are
// matched against them, not only the first kOpTraceInputDumps', and an operation one lands in is named with the
// view, offset and element, and the words of its small buffers (its constants, what its indices come from).
inline constexpr size_t kOpTraceInputDumps = 4;
using DeviceFaultAddresses = std::span<const std::pair<uint64_t, uint64_t>>;
void print_op_trace(VkDeviceContext& ctx, const Recording& rec, FILE* out, size_t first, size_t last,
                    DeviceFaultAddresses faults = {});
// Cold diagnostic helper: formats one op's active variant flags, bound root views, and bound root tables (decoded
// V#/T# descriptors + GpuMemory owners; an image descriptor names its Image's id, which rt_pool_targets.json and
// fault_history also name, and whether it is sparse-bound) to `out`. Safe to call on unmapped guest VAs (uses
// process_vm_readv), and with the memory component's or the descriptor heap's lock held elsewhere (it says so).
struct OpInputDumpDesc {
    const void* pipeline_entry = nullptr;
    uint32_t root_key = 0;
    uint8_t variant_flags = 0;
    bool compute = false;
    const BoundRootInput* root_views = nullptr;
    size_t root_view_count = 0;
    const BoundRootInput* root_tables = nullptr;
    size_t root_table_count = 0;
    uint64_t res_heap_end =
        0; // guest VA end of the bound resource heap (0 = unknown; still clamped by GpuMemory range)
    DeviceFaultAddresses faults; // fault pages to match the bound buffer views against
    bool print_inputs = true;    // false: print only the views a fault lands in (and the op's small buffers' words)
    std::string_view label;      // the operation ("op[22]: Dispatch"), named first where its inputs are not printed
};
void dump_op_bound_inputs(VkDeviceContext& ctx, const OpInputDumpDesc& desc, FILE* out);
// Whether a recorded operation (CmdOp) does work on the card, after which a breadcrumb is written.
bool op_does_card_work(uint8_t op);
void dump_recording_ops(VkDeviceContext& ctx, const Recording& rec, FILE* out, size_t focus = SIZE_MAX,
                        size_t focus_last = 0);

} // namespace host::gfx
