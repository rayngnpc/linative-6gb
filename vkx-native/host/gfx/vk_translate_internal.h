#pragma once

// List::Close: translates a list's stream into a Vulkan command buffer on the recording thread.
//
// Layouts are the translator's: every game image lives in GENERAL (VK_KHR_unified_image_layouts), so no command
// depends on another list's layout and the submit side only initialises images never used before. The console's
// numeric barrier values are not yet verified against its runtime, so a guest barrier is
// translated as what it certainly is: an ordered execution and memory dependency at its position. Consecutive
// barriers become one, and one between compute dispatches takes the form that names only what they do
// (Translator::flush_barrier). Each recording starts with a full dependency, the boundary D3D12 gives between
// ExecuteCommandLists calls, and ends with one that makes its writes visible to the host.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>

#include "gfx/vk_census.h"
#include "gfx/backing_span.h"
#include "gfx/cmd_recorder.h"
#include "gfx/d3d12_xs_internal.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/dispatch.h"
#include "gfx/root_table.h"
#include "gfx/runtime_invariants.h"
#include "gfx/storage_twin.h"
#include "gfx/topology.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_translate_barriers.h"

static_assert(sizeof(VkBuffer) == sizeof(uint64_t));

namespace host::gfx {

bool pipeline_all_addresses_from_descriptors(const void* com_pso) noexcept;

namespace xlat_detail {

extern std::atomic<uint64_t> g_indirect_span_reuses;
extern std::atomic<uint64_t> g_indirect_span_resolves;
extern bool g_indirect_span_reuse_enabled;
extern std::atomic<uint64_t> g_prov_cs_all_addrs_dispatches;
extern std::atomic<uint64_t> g_prov_cs_global_store_admitted;
extern std::atomic<uint64_t> g_prov_cs_global_store_rejected;
extern std::atomic<uint64_t> g_prov_cs_global_store_uav_deferred;

bool claim_twin_diag_once(const VkDeviceContext* ctx, const void* pso, const Image* depth) noexcept;

inline constexpr uint32_t kQueryOcclusion = 0, kQueryBinaryOcclusion = 1, kQueryTimestamp = 2, kQueryPipelineStats = 3;

[[noreturn]] void stop_close(const char* fmt, uint64_t a = 0, uint64_t b = 0, uint64_t c = 0);

void dependency(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access);

// Low-overhead operation stamps. On the RTX 5080 these can run ahead of compute: bench/dispatch_gap.sh puts a
// 115 us dispatch's time in the following gap or list tail. The optional compute-drain profile orders its endpoints.
constexpr VkPipelineStageFlags2 kProfileStamp = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

// shadowSmartBlit:CS_DepthCopy_7de143e1_Wrapped (shader 23554, 1180 B): 1:1 2D-array depth copy via Gather4 + Store.
constexpr uint64_t kShadowDepthCopyHash = 0xe111bb0e6b75de59ull;
// im:CS_CopyDepth_ad74dcab_Wrapped (shader 26688, 84 B): 1:1 2D depth copy via Load_2D.r + Store_2D.
constexpr uint64_t kImCopyDepthHash = 0x241c742762b9b963ull;
// im:CS_CopyDepthStencil_fbc475fa_Wrapped (shader 26689, 140 B): 1:1 2D depth+stencil copy via Load_2D.r/.g + Store_2D.
constexpr uint64_t kImCopyDepthStencilHash = 0xa0fb47839c917f20ull;
// im:CS_DepthCopy_9c3b492b_Wrapped (shader 26690, 252 B): 2D Gather4 depth copy -> Z-ROP.
constexpr uint64_t kImDepthCopyHash = 0x999e745bb878ca04ull;
// im:CS_DepthCopyDownsample_9c3b492b_Wrapped (shader 26691, 324 B): 2D Gather4 depth copy + 1/2 checkerboard Z-ROP.
constexpr uint64_t kImDepthCopyDownsampleHash = 0x2653acff873b4cd9ull;
// im:CS_DepthCopyDoubleDownsample_9c3b492b_Wrapped (shader 26692, 468 B): copy + 1/2 + 1/4 checkerboard Z-ROP.
constexpr uint64_t kImDepthCopyDoubleDownsampleHash = 0xb2ed5f1df59c605eull;
// im:CS_DepthCopyDoubleDownsampleHalfWidth_9c3b492b_Wrapped (shader 26693, 492 B): copy + 1/2 + 1/2x1/4 Z-ROP.
constexpr uint64_t kImDepthCopyDoubleDownsampleHalfWidthHash = 0x5497907a0c4902c6ull;
// postfx:CS_DepthUpscale_ba568097_Wrapped (shader 23219, 216 B): 2D Gather4 max4 depth upscale -> Z-ROP.
constexpr uint64_t kPostfxDepthUpscaleHash = 0x5d0974796c6d4a74ull;
// compute_graph_ops:CS_ZeroOperation_63bfc116_Wrapped (shader 22570): 1D typed-buffer zero fill -> vkCmdFillBuffer.
constexpr uint64_t kComputeGraphZeroOpHash = 0x85a2567b29ca0834ull;
// tiled_lighting:CS_GenerateMaterialMasks_5305082e_Wrapped (shader 24560): writes 100% of DXGI 118 depth + stencil.
constexpr uint64_t kTiledMaterialMasksHash = 0xfb6d8f8da2cf9a31ull;
// tiled_lighting:CS_MaterialTilesInitial_62659891_Wrapped (shader 24561): patches DXGI 118 depth twin in-place.
constexpr uint64_t kTiledMaterialTilesInitialHash = 0x177cabdbeee325daull;
// PS_Prepass_StencilCulling_b075baf4_Wrapped (shader 18775): graphics PS clearing 2x2 texels of DXGI 19 (D32S8) depth
// UAV.
constexpr uint64_t kPrepassStencilCullingPsHash = 0x8109ccb7e7975b18ull;

inline bool is_supported_graphics_depth_uav(uint64_t ps_hash, uint32_t dxgi_format, VkFormat vk_format,
                                            VkImageType type, uint32_t samples, uint32_t mips, uint32_t layers,
                                            const ViewKey& dk) noexcept {
    return ps_hash == kPrepassStencilCullingPsHash && dxgi_format == 19u && vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
           type == VK_IMAGE_TYPE_2D && samples == 1u && mips == 1u && layers == 1u && !dk.empty_mip_range &&
           dk.type == VK_IMAGE_VIEW_TYPE_2D && dk.aspect == VK_IMAGE_ASPECT_DEPTH_BIT && dk.base_mip == 0u &&
           dk.mip_count == 1u && dk.base_layer == 0u && dk.layer_count == 1u;
}

inline bool is_tiled_lighting_twin_hash(uint64_t h) noexcept {
    return h == kTiledMaterialMasksHash || h == kTiledMaterialTilesInitialHash;
}

inline bool is_native_depth_copy_hash(uint64_t h) noexcept {
    return h == kShadowDepthCopyHash || h == kImCopyDepthHash || h == kImCopyDepthStencilHash ||
           h == kImDepthCopyHash || h == kImDepthCopyDownsampleHash || h == kImDepthCopyDoubleDownsampleHash ||
           h == kImDepthCopyDoubleDownsampleHalfWidthHash || h == kComputeGraphZeroOpHash;
}

// Pure ABI planner for compute_graph_ops:CS_ZeroOperation (#22570, hash 0x85a2567b29ca0834).
// Shader ABI: [numthreads(64, 1, 1)], param0 = table0 (+0x00 UAV TypedBuffer Tensor(0)),
// param1 = root constants {c0 = GraphOutputOffset (2-element / 8-halfword / 16 B units for half4),
// c1 = GraphElementCount (elements)}.
// Exact ISA/HLSL: if (tid < c1) WriteHalf4(Tensor(0), ((c0 << 3) + (tid << 2)) >> 2, 0).
struct ZeroFillPlan {
    enum class Status : uint8_t {
        Fill,
        NoOp,
        FallbackDescriptor,
        FallbackSplitSpan,
        FallbackIndexOverflow,
        FallbackAlignment,
    };
    Status status = Status::FallbackDescriptor;
    bool needs_slot_witness = false;
    bool is_native_tagged = false;
    uint32_t esize = 0;
    uint64_t base_dev_va = 0;
    uint64_t byte_offset = 0;
    uint64_t fill_dev_va = 0;
    uint64_t fill_bytes = 0;
    uint64_t written_elems = 0;
};

ZeroFillPlan plan_compute_graph_zero_fill(const uint32_t slot_w[8], uint32_t c0, uint32_t c1, uint32_t gx, uint32_t gy,
                                          uint32_t gz) noexcept;

struct State {
    void* heaps[2] = {};
    uint32_t heap_count = 0;
    void* pso = nullptr;
    void* gfx_root = nullptr;
    void* cmp_root = nullptr;
    HostDescriptor rtvs[8]{};
    uint32_t rtv_count = 0;
    HostDescriptor dsv{};
    bool has_dsv = false;
    float depth_bounds[2] = {0.0f, 1.0f};
    uint32_t pipeline_bool_75 = 0;
    uint32_t clear_batch_depth = 0;
    uint32_t shading_rate[3] = {}; // RSSetShadingRate: D3D12_SHADING_RATE, then its two combiners (1x1, PASSTHROUGH)
    void* shading_rate_image = nullptr;
    uint64_t config_131[4] = {}, config_132[4] = {};
    uint64_t sample_mask = ~0ull;
    bool sample_mask_overridden = false;
    uint32_t topology = 0;      // list slot 20's value
    bool heaps_changed = false; // SetDescriptorHeaps since the binder last saw them
    // Draw state, applied at the next draw as Vulkan dynamic state (every pipeline declares the same dynamic set,
    // so it survives pipeline changes).
    static constexpr uint32_t kMaxViewports = 16;
    D3D12Viewport viewports[kMaxViewports]{};
    uint32_t viewport_count = 0; // raw guest count (checked <= 16 at draw time)
    D3D12Rect scissors[kMaxViewports]{};
    uint32_t scissor_count = 0;                       // raw guest count (checked <= 16 at draw time)
    float blend_factor[4] = {1.0f, 1.0f, 1.0f, 1.0f}; // D3D12_DEFAULT_BLEND_FACTOR_* (d3d12_xs.h:11700)
    uint32_t stencil_ref = 0;
    D3D12VertexBufferView vbs[32]{};
    uint32_t vbs_set_mask = 0; // bitmask of VB slots written since reset() (avoids zeroing 512 B vbs[32] per Reset)
    D3D12IndexBufferView ib{};
    bool ib_bound = false;
    uint32_t dirty = ~0u;        // kDirty* bits: everything at a recording's first draw
    bool targets_changed = true; // OMSetRenderTargets since rendering last began

    // Resets only active scalars and occupancy counts/masks, skipping ~1.4 KiB of untouched rtvs/viewports/scissors/vbs
    // array zeroing on every command-list Reset/Begin.
    void reset() noexcept {
        heaps[0] = nullptr;
        heaps[1] = nullptr;
        heap_count = 0;
        pso = nullptr;
        gfx_root = nullptr;
        cmp_root = nullptr;
        rtv_count = 0;
        dsv = {};
        has_dsv = false;
        depth_bounds[0] = 0.0f;
        depth_bounds[1] = 1.0f;
        pipeline_bool_75 = 0;
        clear_batch_depth = 0;
        shading_rate[0] = 0;
        shading_rate[1] = 0;
        shading_rate[2] = 0;
        shading_rate_image = nullptr;
        std::memset(config_131, 0, sizeof(config_131));
        std::memset(config_132, 0, sizeof(config_132));
        sample_mask = ~0ull;
        sample_mask_overridden = false;
        topology = 0;
        heaps_changed = false;
        viewport_count = 0;
        scissor_count = 0;
        blend_factor[0] = 1.0f;
        blend_factor[1] = 1.0f;
        blend_factor[2] = 1.0f;
        blend_factor[3] = 1.0f;
        stencil_ref = 0;
        vbs_set_mask = 0;
        ib = {};
        ib_bound = false;
        dirty = ~0u;
        targets_changed = true;
    }
};
constexpr uint32_t kDirtyViewport = 1, kDirtyScissor = 2, kDirtyBlend = 4, kDirtyStencil = 8, kDirtyDepthBounds = 16,
                   kDirtyTopology = 32, kDirtyVertexBuffers = 64, kDirtyIndexBuffer = 128, kDirtyPsoDyn = 256,
                   kDirtyShadingRate = 512; // set only where the device has VRS (VkDeviceContext::vrs)

class Translator final : public NativeRootViewResolver {
  public:
    explicit Translator(VkDeviceContext& ctx) : ctx_(ctx) {}
    ~Translator() { abort_recording(); }

    void begin_recording(Recording* rec, bool compute_list, uint32_t initial_pass_id,
                         DirectRecorder::AcquireRecordingFn acquire_fn = nullptr, void* acquire_ctx = nullptr,
                         bool force_compute_family = false);
    Recording* finish_recording(TranslateStats& out_stats);
    void abort_recording();

    bool has_any_commands() const noexcept { return any_commands_; }
    Recording* active_recording() const noexcept { return rec_; }
    uint32_t copy_back_count_for_test() const noexcept { return copy_back_count_; }
    uint64_t final_sample_mask() const noexcept { return st_.sample_mask; }
    bool final_sample_mask_overridden() const noexcept { return st_.sample_mask_overridden; }

    // ---- Direct call-time entry points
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
    void cmd_barrier(const CmdBarrier& b);
    void cmd_image_barrier(const CmdImageBarrier& b);
    void cmd_draw_instanced(uint32_t v, uint32_t i, uint32_t sv, uint32_t si);
    void cmd_draw_indexed(uint32_t n, uint32_t i, uint32_t si, int32_t bv, uint32_t st);
    void cmd_dispatch(uint32_t slot, uint32_t x, uint32_t y, uint32_t z, uint32_t word);
    void cmd_execute_indirect(const CmdExecuteIndirect& c);
    void cmd_dispatch_mesh(uint32_t x, uint32_t y, uint32_t z);
    void cmd_clear_rtv(const CmdClearRtv& c);
    void cmd_clear_dsv(const CmdClearDsv& c);
    void cmd_copy_buffer_region(uint64_t dst_va, uint64_t src_va, uint64_t bytes);
    void cmd_copy_buffer_image(bool to_image, const CmdCopyBufferImage& c);
    void cmd_copy_image(const CmdCopyImage& c);
    void cmd_copy_memory(uint64_t dst_va, uint64_t src_va, uint64_t bytes, uint32_t flags, uint64_t caller);
    void cmd_texture_readback(Image* img, std::shared_ptr<textures::TextureReadbackBuffer> handoff,
                              uint64_t handoff_gen, uint32_t mip_mask, uint64_t src_offset, uint64_t caller);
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
    friend struct TranslatorQ38TestAccess;
    friend struct TranslatorNativeAbiTestAccess;
    void reset_for_begin();
    // Ensures `rec_` exists and segment 0 metadata is initialized (does NOT open a VkCommandBuffer yet).
    void ensure_recording_started();
    // Ensures the active segment has an open VkCommandBuffer (acquires from CommandPoolManager & vkBeginCommandBuffer).
    void ensure_cb_open();
    // Pre-work orchestration shared by GPU-visible operations (segment splits, barriers, twins, rendering,
    // checkpoints). Returns the allocated diag_op_idx for this op.
    uint32_t prepare_work_op(CmdOp op, bool needs_gfx, const ConsumerInfo& ci_in, const DecodedIndirect* ind = nullptr,
                             const CmdCopyImage* copy_img = nullptr, const CmdCopyBufferImage* copy_bi = nullptr,
                             bool host_marker_dword = false);
    void finish_work_op(CmdOp op, uint32_t this_op, bool record_card_work = true);
    void note_dlss_written_img(Image* img);
    void note_dlss_written_rtv(const HostDescriptor& rtv);
    void note_seg_pipeline_use(bool is_compute, bool may_read_rt, bool may_read_images = true) noexcept;
    void note_seg_image_use() noexcept { seg_uses_images_ = true; }
    void note_seg_buffer_use() noexcept { seg_uses_buffers_ = true; }
    void finalize_seg_use_meta() noexcept;

    void retain(HostObject* o) {
        // Dedupe with a small open-addressing set (inline on stack up to 16 objects, zero heap allocs for typical
        // lists): one reference per object per recording, no shared counter touched twice.
        const size_t cap = seen_cap_;
        size_t h = (reinterpret_cast<uintptr_t>(o) >> 4) * 0x9E3779B97F4A7C15ull >> 40;
        for (size_t i = 0; i < cap; ++i) {
            const size_t pos = (h + i) & (cap - 1);
            HostObject*& slot = seen_data_[pos];
            if (slot == o)
                return;
            if (!slot) {
                slot = o;
                seen_direct_gen_data_[pos] = 0;
                o->retain();
                rec_->retained.push_back(o);
                if (++seen_count_ * 2 > cap)
                    rehash();
                return;
            }
        }
    }
    // Adopts a caller-retained (+1 ref) HostObject into `rec_->retained`, deduplicating against `seen_data_`.
    void adopt_retained(HostObject* o) {
        const size_t cap = seen_cap_;
        size_t h = (reinterpret_cast<uintptr_t>(o) >> 4) * 0x9E3779B97F4A7C15ull >> 40;
        for (size_t i = 0; i < cap; ++i) {
            const size_t pos = (h + i) & (cap - 1);
            HostObject*& slot = seen_data_[pos];
            if (slot == o) {
                o->release();
                return;
            }
            if (!slot) {
                slot = o;
                seen_direct_gen_data_[pos] = 0;
                rec_->retained.push_back(o);
                if (++seen_count_ * 2 > cap)
                    rehash();
                return;
            }
        }
    }
    // Transfers caller's +1 reference on a NativeBufferView into `rec_->retained_buffer_views` (deduplicated via
    // `seen_data_`, releasing the duplicate reference if already retained by this recording).
    void retain_buffer_view_adopted(NativeBufferView* v);
    __attribute__((noinline)) void rehash();
    // Non-pooled placed-image standing alias content-validity events (always on for non-pooled placed images; skipped
    // for host-planned RT-pool / placed-alias images).
    void alias_event(Image* img, Recording::AliasEvent::Kind kind, const char* what, Image::AliasRegion region = {}) {
        if (__builtin_expect(!placed_census_enabled() && !img->rt_pool_planned &&
                                 !img->placed_owner.load(std::memory_order_relaxed),
                             1))
            return;
        alias_event_slow(img, kind, what, region);
    }
    __attribute__((noinline)) void alias_event_slow(Image* img, Recording::AliasEvent::Kind kind, const char* what,
                                                    Image::AliasRegion region);
    // Checking-mode-only pooled-target read-after-peer-overwrite & out-of-lifetime-read events (zero cost in
    // production runs).
    void note_pool_access(Image* img, Recording::Segment::PoolAccessEvent::Kind kind, const char* op) {
        if (__builtin_expect(checking_mode_, 0))
            note_pool_access_cold(img, kind, op);
    }
    __attribute__((noinline)) void note_pool_access_cold(Image* img, Recording::Segment::PoolAccessEvent::Kind kind,
                                                         const char* op);
    void record_pool_desc_scan(bool compute, const char* op) {
        if (__builtin_expect(!checking_mode_ && !mem_watch_active_, 1))
            return;
        if (checking_mode_)
            record_pool_desc_scan_slow(compute, op);
        if (__builtin_expect(mem_watch_active_, 0))
            record_mem_watch_bindings_cold(compute, op);
    }
    __attribute__((noinline)) void record_pool_desc_scan_slow(bool compute, const char* op);
    __attribute__((noinline)) void record_mem_watch_bindings_cold(bool compute, const char* op);
    void use_image(Image* img, bool volatile_uav_ref = false, bool is_write = false);
    __attribute__((noinline)) void alias_draw(uint32_t todo);
    // One-way tiled-lighting depth-UAV colour twins (#24560 CS_GenerateMaterialMasks and #24561
    // CS_MaterialTilesInitial). Every UAV slot read is noted for admission checking (Recording::UavSlotRead); any
    // unexpected shader or format/range/indirect-dispatch binding a depth UAV stops loudly.
    struct TwinUse {
        ImageView* plane = nullptr; // depth/stencil view named by the game's descriptor
        ImageView* twin = nullptr;  // matching view of the one-way colour twin
    };
    static constexpr uint32_t kMaxTwinViews = 4;
    [[noreturn]] static void stop_unsupported_depth_uav(const void* pso, uint64_t prog_hash, const Image* depth_img,
                                                        const ImageView* depth_view, bool indirect, const char* reason);
    [[noreturn]] void stop_unsupported_depth_uav_index(const void* pso, uint64_t prog_hash, uint32_t heap_index,
                                                       bool indirect, const char* reason);
    __attribute__((noinline)) uint32_t
    twin_views_of_dispatch(TwinUse* out, const DispatchShape* shape = nullptr, bool has_lowering_fallback = false,
                           DepthCopyFallbackReason lowering_reason = DepthCopyFallbackReason::Precondition);
    // One-way flush (colour twin -> depth/stencil plane) ordered against preceding and following work.
    __attribute__((noinline)) void copy_twins_to_depth(const TwinUse* uses, uint32_t n);
    void convert_twin_to_depth(const TwinUse& u);
    struct PendingTwin {
        TwinUse use{};
        Image* depth = nullptr;
        VkImageAspectFlags plane = 0;
    };
    static constexpr uint32_t kMaxPendingTwins = 4;
    PendingTwin pending_twins_[kMaxPendingTwins]{};
    uint32_t pending_twin_count_ = 0;
    static bool pending_twin_exact_match(const PendingTwin& p, const TwinUse& u) noexcept {
        const Image* twin = u.twin->image;
        return p.depth == twin->twin_of && p.plane == twin->twin_plane;
    }
    void invalidate_twin_depth_seed(Image* img) {
        if (__builtin_expect(!img || img->dxgi_format != 118u, 1))
            return;
        use_image(img);
        auto& evs = rec_->segments[seg_idx_].twin_depth_events;
        if (!evs.empty() && evs.back().depth == img &&
            evs.back().kind == Recording::Segment::TwinDepthEvent::Kind::Invalidate)
            return;
        evs.push_back({img, nullptr, 0ull, Recording::Segment::TwinDepthEvent::Kind::Invalidate});
    }
    void invalidate_twin_depth_seed_for_handoff(Image* img) {
        if (!img || (!img->rt_pool_shared_memory && img->dxgi_format != 118u))
            return;
        use_image(img);
        auto& evs = rec_->segments[seg_idx_].twin_depth_events;
        if (!evs.empty() && evs.back().depth == img &&
            evs.back().kind == Recording::Segment::TwinDepthEvent::Kind::AliasHandoff)
            return;
        evs.push_back({img, nullptr, 0ull, Recording::Segment::TwinDepthEvent::Kind::AliasHandoff});
    }
    // `why` is counted per twin flushed (count_twin_flush); TwinFlush::kCount when the caller counted already.
    __attribute__((noinline)) void flush_pending_twins(TwinFlush why, uint8_t op = 0);
    __attribute__((noinline)) void flush_pending_twins_mask(uint32_t mask, TwinFlush why);
    __attribute__((noinline)) void flush_pending_twins_for_image(const Image* img);
    __attribute__((noinline)) void flush_aliased_pending_twins();
    __attribute__((noinline)) void note_barrier_for_pending_twins(const CmdBarrier* c);
    __attribute__((noinline)) void note_image_barrier_for_pending_twins(const CmdImageBarrier* c);
    __attribute__((noinline)) void prepare_dispatch_twins(const TwinUse* twins, uint32_t ntwins,
                                                          bool& out_defer_writeback);
    __attribute__((noinline)) void finish_dispatch_twins(const TwinUse* twins, uint32_t ntwins, uint64_t prog_hash,
                                                         bool defer_writeback);
    // Seeds a DXGI 19 (D32_SFLOAT_S8_UINT) R32_FLOAT colour twin for #18775 PS_Prepass_StencilCulling and schedules
    // deferred twin->depth writeback on subsequent barrier/draw/pass boundary. Stops loudly on any other graphics depth
    // UAV.
    __attribute__((noinline)) void prepare_graphics_depth_uav_twin(uint32_t heap_index, bool indirect);
    // Lowers depth-UAV compute shaders (is_native_depth_copy_hash: shadowSmartBlit:CS_DepthCopy 23554,
    // im:CS_CopyDepth / im:CS_CopyDepthStencil 26688..26689, and im:CS_DepthCopy* 26690..26693) directly to native
    // vkCmdCopyImage2 (26688/26689) or host-owned fullscreen Z-ROP pixel shaders reading live GPU SRV + CBV.
    __attribute__((noinline)) bool try_lower_depth_copy(const CmdDraw* c, const DispatchShape& shape,
                                                        uint64_t prog_hash, DepthCopyFallbackReason& out_reason);
    __attribute__((noinline)) bool try_lower_im_depth_copy(const CmdDraw* c, const DispatchShape& shape,
                                                           uint64_t prog_hash, DepthCopyFallbackReason& out_reason);
    __attribute__((noinline)) bool try_lower_im_depth_downsample(const CmdDraw* c, const DispatchShape& shape,
                                                                 uint64_t prog_hash,
                                                                 DepthCopyFallbackReason& out_reason);
    // Lowers postfx:CS_DepthUpscale (kPostfxDepthUpscaleHash, 23219) directly to a fullscreen Z-ROP fragment pass
    // reading live GPU SRV + CBV, bypassing compute dispatch and colour-twin creation/copies.
    __attribute__((noinline)) bool try_lower_depth_upscale(const CmdDraw* c, const DispatchShape& shape,
                                                           DepthCopyFallbackReason& out_reason);
    // Lowers compute_graph_ops:CS_ZeroOperation (kComputeGraphZeroOpHash, 22570) directly to native hardware
    // vkCmdFillBuffer (0 ULP exact) on both graphics and dedicated async compute queues.
    __attribute__((noinline)) bool try_lower_zero_fill(const CmdDraw* c, const DispatchShape& shape,
                                                       DepthCopyFallbackReason& out_reason);

    void forget_bound_state();
    const RootLayout* twin_layout_ = nullptr; // the bound signature `twin_layout_slots_` was read from
    TableUavSlots twin_layout_slots_{};
    bool twin_layout_unbounded_ = false;
    void refresh_twin_layout_slots(const RootLayout* bound) noexcept {
        if (__builtin_expect(bound != twin_layout_, 0))
            refresh_twin_layout_slots_slow(bound);
    }
    void refresh_twin_layout_slots_slow(const RootLayout* bound) noexcept;

    // MAP-1: Cached graphics-draw UAV layout & per-segment table scan.
    const void* gfx_uav_pso_ = reinterpret_cast<const void*>(1);
    const RootLayout* gfx_uav_prog_layout_ = reinterpret_cast<const RootLayout*>(1);
    const RootLayout* gfx_uav_bound_layout_ = reinterpret_cast<const RootLayout*>(1);
    TableUavSlots gfx_uav_slots_{};
    uint64_t gfx_uav_param_mask_ = 0;
    uint64_t gfx_uav_scanned_seg_gen_ = 0;
    uint64_t gfx_uav_scanned_heap_va_ = 0;
    uint64_t gfx_uav_scanned_heap_bytes_ = 0;
    uint64_t gfx_uav_scanned_tables_[TableUavSlots::kMaxRuns]; // valid when gfx_uav_scanned_seg_gen_ == uav_seg_gen_
    bool gfx_uav_unknown_ = false;
    bool gfx_uav_dirty_ = true;
    const RootLayout* cmp_uav_prog_layout_ = reinterpret_cast<const RootLayout*>(1);
    const RootLayout* cmp_uav_bound_layout_ = reinterpret_cast<const RootLayout*>(1);
    bool cmp_uav_layout_unbounded_ = false;
    // Cached parameter-type compatibility between a compute PSO's own PRIV/RTS0 layout and the bound root signature.
    const void* cmp_layout_compat_pso_ = reinterpret_cast<const void*>(1);
    const RootLayout* cmp_layout_compat_own_ = reinterpret_cast<const RootLayout*>(1);
    const RootLayout* cmp_layout_compat_bound_ = reinterpret_cast<const RootLayout*>(1);
    bool cmp_layout_compat_ok_ = false;
    static bool layout_has_unbounded_uav(const RootLayout& rl) noexcept;
    __attribute__((noinline)) void refresh_gfx_uav_layout(const void* pso, const RootLayout* prog_layout,
                                                          const RootLayout* bound_layout) noexcept;
    __attribute__((always_inline)) void prepare_graphics_binder() {
        ensure_binder();
        if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
            set_heaps();
            bind_flags_ &= ~kBindHeapsChanged;
        }
    }
    __attribute__((always_inline)) void prepare_compute_binder() {
        ensure_binder();
        if (__builtin_expect((bind_flags_ & kBindHeapsChanged) != 0, 0)) {
            set_heaps();
            bind_flags_ &= ~kBindHeapsChanged;
        }
        const bool want_table = (compute_info_.launch == LaunchLayout::RootTableAddress);
        if (__builtin_expect(binder_->table_form() != want_table, 0))
            binder_->set_launch_form(want_table);
        sync_native_views(true);
    }
    __attribute__((always_inline)) void record_graphics_uav_writes() {
        if (__builtin_expect(!gfx_uav_dirty_, 1))
            return;
        record_graphics_uav_writes_slow();
    }
    __attribute__((noinline)) void record_graphics_uav_writes_slow();

    // Per-Close cache + per-segment deduplication set for UAV descriptor word7 pointers.
    static constexpr size_t kUavCacheInlineCap = 256;
    UavWord7CacheEntry uav_cache_inline_[kUavCacheInlineCap]; // lazily zeroed on first UAV read via ensure_uav_cache()
    std::vector<UavWord7CacheEntry> uav_cache_heap_;
    UavWord7CacheEntry* uav_cache_data_ = uav_cache_inline_;
    size_t uav_cache_cap_ = kUavCacheInlineCap;
    size_t uav_cache_used_ = 0;
    uint64_t uav_seg_gen_ = 1;
    bool uav_cache_inited_ = false;
    __attribute__((noinline)) void init_uav_cache() noexcept;
    __attribute__((always_inline)) void ensure_uav_cache() noexcept {
        if (__builtin_expect(!uav_cache_inited_, 0))
            init_uav_cache();
    }
    __attribute__((noinline)) void rehash_uav_cache();
    uint32_t read_uav_word7_cached(const uint32_t* word7);
    bool read_and_record_uav_word7(const uint32_t* word7, uint32_t& out_index);
    void emit_uav_read_in_segment(const uint32_t* word7, uint32_t index);
    bool record_uav_word7_in_segment(const uint32_t* word7, uint32_t index);
    static void finalize_segment_uav_reads(std::vector<Recording::UavSlotRead>& reads);

    void retire_covered_aux_state(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                  VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept;
    ConsumerInfo classify_consumer(CmdOp op, const DecodedIndirect* ind = nullptr) const noexcept;
    bool try_resolve_buffer_span(uint64_t va, uint64_t bytes, BackingSpan& out_span, uint64_t& out_base_dev_va,
                                 bool announce = false, memory::GpuSpan* out_gpu_span = nullptr,
                                 bool* out_announced = nullptr, SpanCache* cache = nullptr) noexcept;
    bool resolve_barrier_span(uint64_t va, uint64_t bytes, BackingSpan& out_span) noexcept;

    // Compute UAV barrier elision helpers (vk_translate_barriers_uav.cpp).
    bool guest_buffer_range_safe(uint64_t va, uint64_t bytes, uint64_t* out_avail = nullptr) const noexcept {
        if (!va || !bytes || bytes > UINT64_MAX - va)
            return false;
        uint64_t lo = 0, hi = 0;
        if (!ctx_.gpu_memory().safe_buffer_range_bounds(va, lo, hi))
            return false;
        const uint64_t avail = hi - va;
        if (avail < bytes)
            return false;
        if (out_avail)
            *out_avail = avail;
        return true;
    }
    bool collect_compute_dispatch_accesses(DispatchAccessSet& out, uint64_t args_va = 0,
                                           uint64_t args_bytes = 0) noexcept;
    void handle_compute_dispatch_barrier(const DecodedIndirect* ind);
    void record_compute_dispatch_accesses(uint64_t args_va = 0, uint64_t args_bytes = 0) noexcept;
    void promote_deferred_cs_into_pending() noexcept;
    void commit_lowered_descriptor_witnesses(const DescriptorHeapStore::RecordingImageWitness* w, size_t n);
    void reset_pb_uav_meta() noexcept {
        pb_uav_guest_ranges_.reset();
        pb_uav_images_.reset();
        pb_uav_has_write_src_ = false;
        pb_uav_overflow_ = false;
    }
    void clear_deferred_cs() noexcept {
        deferred_cs_pending_ = false;
        deferred_cs_absorbed_ = 0;
        deferred_cs_indirect_affected_ = false;
        deferred_cs_had_uav_ = false;
        deferred_cs_had_enh_buf_ = false;
        deferred_cs_had_enh_tex_ = false;
        deferred_cs_reads_any_buffer_ = false;
        deferred_cs_reads_any_image_ = false;
        deferred_cs_write_ranges_.reset();
        deferred_cs_read_ranges_.reset();
        deferred_cs_write_images_.reset();
        deferred_cs_read_images_.reset();
        deferred_cs_backing_spans_.count = 0;
    }
    void clear_unbarriered_cs() noexcept {
        unbarriered_cs_unknown_ = false;
        unbarriered_cs_reads_any_buffer_ = false;
        unbarriered_cs_reads_any_image_ = false;
        unbarriered_cs_write_ranges_.reset();
        unbarriered_cs_read_ranges_.reset();
        unbarriered_cs_write_images_.reset();
        unbarriered_cs_read_images_.reset();
    }
    void note_image_barrier_record(const CmdImageBarrier* c);
    bool pending_barrier_disjoint_from_indirect(const DecodedIndirect& ind,
                                                PreResolvedIndirectSpans& out_spans) noexcept;
    bool indirect_disjoint(const DecodedIndirect& ind, const BarrierBufferRanges& buffers,
                           PreResolvedIndirectSpans& out_spans, bool track_enh) noexcept;
    void defer_indirect(uint8_t producers, const BarrierBufferRanges& buffers) noexcept;
    void require_deferred_indirect() noexcept;
    bool all_synced_no_work() const noexcept;
    void flush_barrier(const ConsumerInfo& ci = ConsumerInfo{.is_segment_end = true});
    void full_dependency_now(FullBarrierCause cause = FullBarrierCause::Global);
    void clear_indirect_reads() noexcept;
    void note_indirect_read(uint64_t arg_va, const memory::GpuSpan& args, uint64_t arg_bytes, uint64_t cnt_va = 0,
                            const memory::GpuSpan* cnt = nullptr) noexcept;
    void dependency_is_full();
    void note_work(bool compute) {
        stats_.compute_draw_switches += last_work_ != 0 && (last_work_ == 1) != compute;
        last_work_ = compute ? 1 : 2;
        dispatches_since_dependency_ += compute;
    }
    // DIAGNOSTIC (perf-frametime): GFX_PASS_LABELS=1 (with GFX_DEBUG_LABELS=1) nests a "pass <id>" debug label per
    // game render pass inside each segment's "list r s" label, for GPU tools (Nsight GPU Trace).
    static bool pass_labels_enabled() noexcept {
        static const bool on = [] {
            const char* v = std::getenv("GFX_PASS_LABELS");
            return v && v[0] == '1';
        }();
        return on;
    }
    void switch_pass_label() noexcept {
        if (!cmd_ || !cb_open_ || cur_pass_id_ == label_pass_)
            return;
        if (pass_label_open_)
            ctx_.debug_labels().end(cmd_);
        if (cur_pass_id_ < 256u)
            ctx_.debug_labels().begin(cmd_, "pass %u", unsigned(cur_pass_id_));
        else
            ctx_.debug_labels().begin(cmd_, "pass unknown");
        pass_label_open_ = true;
        label_pass_ = cur_pass_id_;
    }
    void close_pass_label() noexcept {
        if (pass_label_open_ && cmd_)
            ctx_.debug_labels().end(cmd_);
        pass_label_open_ = false;
        label_pass_ = 0xFFFF;
    }
    uint16_t label_pass_ = 0xFFFF;
    bool pass_label_open_ = false;
    void note_segment_pass() noexcept {
        if (__builtin_expect(ctx_.debug_labels().on(), 0) && pass_labels_enabled())
            switch_pass_label();
        if (!rec_ || seg_idx_ >= rec_->segments.size())
            return;
        auto& seg = rec_->segments[seg_idx_];
        if (cur_pass_id_ < 256u)
            seg.pass_mask[cur_pass_id_ >> 6] |= 1ull << (cur_pass_id_ & 63u);
        else
            seg.has_unknown_pass = true;
    }
    uint32_t dispatches_since_dependency_ = 0;
    uint8_t last_work_ = 0; // in this command buffer: 0 none yet, 1 a dispatch, 2 a draw
    void begin_segment_work();
    void settle_owed_dependency(const ConsumerInfo& ci, VkPipelineStageFlags2 extra_src = 0);
    __attribute__((always_inline)) bool has_owed_dependency(const ConsumerInfo& ci) const noexcept {
        if (__builtin_expect((seg_entry_owed_ & ci.domains) != 0, 0))
            return true;
        uint64_t owed_any = 0;
        std::memcpy(&owed_any, owed_prods_, sizeof(owed_any));
        return __builtin_expect(owed_any != 0, 0);
    }

    BarrierCensus census_{};
    PendingBarrier pb_{};
    uint8_t unbarriered_prods_ = 0;
    BarrierBufferRanges deferred_indirect_ranges_;
    uint8_t deferred_indirect_prods_ = 0;
    static_assert(kNumDoms <= 7);
    uint8_t owed_prods_[8] = {}; // [0..kNumDoms-1] live, [7] always 0 for single 64-bit zero test
    uint8_t seg_entry_owed_ = 0;
    bool seg_entry_emitted_ = false;
    bool conservative_barriers_ = false;
    bool uav_barrier_elision_ = false;
    bool tight_indirect_barriers_ = false;
    bool work_since_barrier_ = false;
    bool indirect_read_since_barrier_ = false;
    uint8_t indirect_war_owed_ = 0;
    BarrierBufferRanges indirect_read_spans_{};
    bool indirect_read_spans_overflow_ = false;
    // Per-segment deferred compute UAV barrier & closed-world access state.
    GuestVaRanges pb_uav_guest_ranges_{};
    BarrierImageSet pb_uav_images_{};
    bool pb_uav_has_write_src_ = false;
    bool pb_uav_overflow_ = false;
    bool deferred_cs_pending_ = false;
    uint32_t deferred_cs_absorbed_ = 0;
    bool deferred_cs_indirect_affected_ = false;
    bool deferred_cs_had_uav_ = false;
    bool deferred_cs_had_enh_buf_ = false;
    bool deferred_cs_had_enh_tex_ = false;
    bool deferred_cs_reads_any_buffer_ = false;
    bool deferred_cs_reads_any_image_ = false;
    GuestVaRanges deferred_cs_write_ranges_{};
    GuestVaRanges deferred_cs_read_ranges_{};
    BarrierImageSet deferred_cs_write_images_{};
    BarrierImageSet deferred_cs_read_images_{};
    BarrierBufferRanges deferred_cs_backing_spans_{};
    bool unbarriered_cs_unknown_ = false;
    bool unbarriered_cs_reads_any_buffer_ = false;
    bool unbarriered_cs_reads_any_image_ = false;
    GuestVaRanges unbarriered_cs_write_ranges_{};
    GuestVaRanges unbarriered_cs_read_ranges_{};
    BarrierImageSet unbarriered_cs_write_images_{};
    BarrierImageSet unbarriered_cs_read_images_{};
    std::vector<DescriptorHeapStore::RecordingImageWitness> lowered_descriptor_witnesses_;
    bool witness_cleanup_installed_ = false;
    void note_recording_witness_registered();
    void flush_lowered_descriptor_witnesses();
    DispatchAccessSet cur_dispatch_acc_{};
    bool cur_dispatch_acc_valid_ = false;
    uint64_t tel_narrow_ = 0, tel_full_ = 0, tel_coalesced_ = 0, tel_uav_narrow_ = 0, tel_state_narrow_ = 0,
             tel_prod_narrow_ = 0, tel_seg_entry_narrow_ = 0, tel_seg_entry_skipped_ = 0, tel_clears_fused_ = 0,
             tel_indirect_narrow_ = 0, tel_alias_handoff_undef_ = 0, tel_dont_care_loads_ = 0;

    // Alias hand-off & discarded-attachment state (vk_translate_barriers_handoff.cpp).
    std::vector<PendingHandoffImage> pending_handoff_images_;
    std::vector<uint8_t> handoff_keep_;
    std::vector<const PendingHandoffImage*> handoff_batch_meta_;
    std::vector<VkImageMemoryBarrier2> handoff_batch_ibs_;
    std::vector<const Image*> seen_shared_pool_imgs_;
    static constexpr uint32_t kMaxDiscardedAtt = 32;
    DiscardedAtt discarded_att_[kMaxDiscardedAtt]{};
    uint32_t discarded_att_count_ = 0;

    bool note_intralist_pool_handoff(const Image* img) {
        if (__builtin_expect(!img || !img->rt_pool_shared_memory, 1))
            return false;
        return note_intralist_pool_handoff_slow(img);
    }
    bool note_intralist_pool_handoff_slow(const Image* img);
    bool aliases_bound_render_target(const Image* img) const noexcept {
        if (__builtin_expect(!img || !img->rt_pool_shared_memory, 1))
            return false;
        return aliases_bound_render_target_slow(img);
    }
    bool aliases_bound_render_target_slow(const Image* img) const noexcept;
    void trigger_intralist_pool_handoff(Image* img, uint8_t immediate_flush_domains = 0) {
        if (__builtin_expect(!img || !img->rt_pool_shared_memory, 1))
            return;
        trigger_intralist_pool_handoff_slow(img, immediate_flush_domains);
    }
    void trigger_intralist_pool_handoff_slow(Image* img, uint8_t immediate_flush_domains);
    void queue_alias_handoff_image(Image* img);
    void queue_alias_handoff_image(Image* img, uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                                   uint32_t layer_count, uint8_t aspect_mask, bool zero_fill = false);
    void note_discarded_attachment(const Image* img, uint16_t base_mip, uint16_t mip_count, uint16_t base_layer,
                                   uint16_t layer_count, uint8_t aspects) noexcept;
    bool consume_discarded_attachment(const ImageView* view, uint8_t aspect_bit) noexcept {
        if (__builtin_expect(!discarded_att_count_, 1))
            return false;
        return consume_discarded_attachment_slow(view, aspect_bit);
    }
    bool consume_discarded_attachment_slow(const ImageView* view, uint8_t aspect_bit) noexcept;
    void clear_discarded_attachment(const Image* img, uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                                    uint32_t layer_count, uint8_t aspects = 0xffu) noexcept {
        if (__builtin_expect(!discarded_att_count_, 1))
            return;
        clear_discarded_attachment_slow(img, base_mip, mip_count, base_layer, layer_count, aspects);
    }
    void clear_discarded_attachment(const ImageView* view, uint8_t aspects = 0xffu) noexcept {
        if (__builtin_expect(!discarded_att_count_ || !view || !view->image, 1))
            return;
        clear_discarded_attachment_slow(view->image, view->key.base_mip, std::max(1u, view->key.mip_count),
                                        view->key.base_layer, std::max(1u, view->key.layer_count), aspects);
    }
    void clear_discarded_attachment(const Image* img, uint8_t aspects = 0xffu) noexcept {
        if (__builtin_expect(!discarded_att_count_ || !img, 1))
            return;
        clear_discarded_attachment_slow(img, 0u, std::max(1u, img->mips), 0u, std::max(1u, img->layers), aspects);
    }
    void clear_discarded_attachment_slow(const Image* img, uint32_t base_mip, uint32_t mip_count, uint32_t base_layer,
                                         uint32_t layer_count, uint8_t aspects) noexcept;
    void clear_all_discarded_attachments() noexcept { discarded_att_count_ = 0; }
    void emit_pending_handoffs(VkPipelineStageFlags2 extra_ss = 0, VkAccessFlags2 extra_sa = 0,
                               VkPipelineStageFlags2 extra_ds = 0, VkAccessFlags2 extra_da = 0);
    void flush_pending_handoffs_only(const ConsumerInfo& ci);

    void note_pool_buffer_write_if_checking(uint64_t va, const char* op = "BufWrite") {
        if (__builtin_expect(!ctx_.checking_mode() || !rt_registry().is_pool_va(va), 1))
            return;
        note_pool_buffer_write_if_checking_cold(va, op);
    }
    __attribute__((noinline)) void note_pool_buffer_write_if_checking_cold(uint64_t va, const char* op);
    void check_frame_suffix_gpu_write_if_checking(uint64_t va, uint64_t bytes, const char* op) noexcept {
        if (__builtin_expect(!ctx_.checking_mode(), 1))
            return;
        ctx_.gpu_memory().check_frame_arena_suffix_gpu_write(va, bytes, op, /*allow_whole_cde_uav=*/false);
    }

    // --- Checking-mode runtime invariant helpers (zero overhead when RuntimeInvariants::enabled() is false).
    std::vector<InvWrittenRange> inv_written_ranges_;
    RuntimeInvariants::SegmentMeta inv_seg_meta_{};
    bool inv_depth_to_compute_ok_ = false;
    bool inv_depth_to_gfx_ok_ = false;
    bool inv_depth_to_dsv_ok_ = false;
    bool inv_storage_to_indirect_ok_ = false;
    bool inv_storage_to_compute_ok_ = false;
    bool inv_storage_to_gfx_ok_ = false;

    void emit_dep(VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da,
                  uint32_t barrier_tag = 32u, bool include_handoffs = true);
    void emit_full_dep();
    void emit_compute_dep();
    [[gnu::noinline]] void inv_reset_segment_cold();
    [[gnu::noinline]] void inv_on_barrier_cold(VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds,
                                               VkAccessFlags2 da);
    [[gnu::noinline]] void inv_record_write_cold(uint64_t dev_va, uint64_t bytes, uint8_t prod_mask);
    void for_each_compute_buffer_uav_impl(void (*fn)(uint64_t, uint64_t, bool, void*), void* user);
    template <class Fn> void for_each_compute_buffer_uav(Fn&& fn) {
        auto thunk = [](uint64_t dva, uint64_t bytes, bool root, void* user) {
            (*static_cast<Fn*>(user))(dva, bytes, root);
        };
        for_each_compute_buffer_uav_impl(thunk, &fn);
    }
    [[gnu::noinline]] void inv_record_compute_uav_writes_cold(uint64_t exclude_lo = 0, uint64_t exclude_hi = 0);
    [[gnu::noinline]] void inv_note_consumer_cold(bool is_compute, bool is_gfx, bool has_dsv, bool is_indirect);
    [[gnu::noinline]] void inv_finish_segment_cold();

    ImageView* view_of(const HostDescriptor& d, DescriptorKind want, const char* what);
    [[gnu::noinline]] void note_segment_buffer_use_cold(uint64_t dev_va, uint64_t bytes);
    [[gnu::noinline]] void note_frame_suffix_read_cold(uint64_t va, uint64_t bytes, const char* op,
                                                       bool for_read = true, const char* pso = nullptr,
                                                       const char* stage = nullptr);
    [[gnu::noinline]] void note_mem_watch_bind_cold(uint64_t va, uint64_t bytes, const char* op, bool is_write = false,
                                                    const char* pso = nullptr) noexcept;
    [[gnu::noinline]] void note_mem_watch_bind_device_cold(uint64_t dev_va, uint64_t bytes, const char* op,
                                                           bool is_write = false, const char* pso = nullptr) noexcept;
    [[gnu::noinline]] void note_slot2_access_cold(uint64_t va, uint64_t bytes);
    [[gnu::noinline]] void note_cached_span_diag_cold(uint64_t va, uint64_t dev_va, uint64_t bytes);
    memory::GpuSpan resolve(uint64_t address, uint64_t bytes, bool for_read = true);
    void emit_buffer_copy(uint64_t src_va, uint64_t dst_va, uint64_t bytes);
    __attribute__((noinline)) memory::GpuSpan cached_span_miss(SpanCache& c, uint64_t va, uint64_t bytes);
    memory::GpuSpan cached_span(SpanCache& c, uint64_t va, uint64_t bytes) {
        if (__builtin_expect(
                c.span.buffer && va >= c.va && va - c.va <= c.span.bytes && bytes <= c.span.bytes - (va - c.va), 1)) {
            const uint64_t delta = va - c.va;
            memory::GpuSpan s = c.span;
            s.offset += delta;
            s.device_address += delta;
            s.bytes -= delta;
            if (__builtin_expect(cached_span_diag_, 0))
                note_cached_span_diag_cold(va, s.device_address, bytes);
            return s;
        }
        return cached_span_miss(c, va, bytes);
    }
    [[gnu::noinline]] memory::GpuSpan inv_resolve_indirect_cold(SpanCache& cache, uint64_t va, uint64_t bytes,
                                                                bool is_count, const char* kind);
    memory::GpuSpan resolve_indirect_checked(SpanCache& cache, uint64_t va, uint64_t bytes, bool is_count,
                                             const char* kind, const memory::GpuSpan* pre_span = nullptr);
    SpanCache vb_span_{};
    SpanCache ib_span_{};
    SpanCache rv_span_{};
    SpanCache ind_span_{};
    SpanCache cnt_span_{};
    static constexpr uint32_t kBarrierSpanCaches = 4;
    SpanCache barrier_span_[kBarrierSpanCaches]{};
    uint32_t barrier_span_next_ = 0;
    bool detailed_fault_ = false; // opt-in detailed fault tracing (per-segment buffer_uses)
    bool checking_mode_ = false;  // VkDeviceContext::checking_mode(), read once a Close
    bool mem_watch_active_ = false;
    bool cached_span_diag_ = false; // checking_mode_ || mem_watch_active_ || detailed_fault_
    bool nvperf_ranges_ = false;    // opt-in GFX_NVPERF=range segment attribution (zero overhead when off)
    std::unordered_set<uint64_t> seg_seen_dev_vas_;
    [[gnu::noinline]] NvPerfRangeMeta& ensure_nvperf_seg_meta_cold();
    [[gnu::noinline]] void nvperf_note_op_cold(bool is_compute, uint32_t count = 1, uint32_t folded = 0);
    [[gnu::noinline]] void nvperf_note_rt_op_cold();
    [[gnu::noinline]] void nvperf_note_label_cold(const char* label);
    void check_fresh(Image*, const char*) {}
    void host_write_follows() { host_writes_ = true; }

    __attribute__((noinline)) void clear_rtv(const CmdClearRtv* c);
    __attribute__((noinline)) void clear_dsv(const CmdClearDsv* c);
    __attribute__((noinline)) void flush_pending_clears();
    __attribute__((noinline)) void copy_buffer_image(const CmdCopyBufferImage* c, bool to_image);
    __attribute__((noinline)) void copy_image(const CmdCopyImage* c);
    void copy_depth_through_buffer(const CmdCopyImage* c, const std::vector<VkImageCopy2>& regions);
    __attribute__((noinline)) void write_dword(const CmdWriteDword* c);
    __attribute__((noinline)) void write_qword(const CmdWriteQword* c);
    __attribute__((noinline)) void write_timestamp(const CmdWriteTimestamp* c);
    void sync_before_copy_if_needed() {
        if (__builtin_expect(marker_written_, 0))
            sync_before_copy_slow();
    }
    void sync_before_copy_slow();
    [[noreturn]] void needs_program(const CmdDraw* c, const char* what);
    __attribute__((noinline)) void set_heaps();
    __attribute__((noinline)) void init_binder();
    // A native-v1 pipeline's root view (RootBinder): resolved through the root-view span cache, then turned into heap
    // words by the device (VkDeviceContext::native_root_view_words).
    uint64_t native_root_view_words(uint8_t param_type, uint64_t game_address) override;
    void ensure_binder() {
        if (__builtin_expect(!binder_, 0))
            init_binder();
    }
    void push_data(uint32_t offset, const void* data, uint32_t bytes);
    // diag.push_history: the bytes pushed in this command buffer, and a bit per byte that is defined on the card.
    alignas(8) uint8_t push_shadow_[Recording::PushSnapshot::kBytes] = {};
    uint8_t push_defined_[Recording::PushSnapshot::kBytes / 8] = {};
    void shadow_push(uint32_t offset, const void* data, uint32_t bytes) noexcept;
    void forget_push_shadow() noexcept { std::memset(push_defined_, 0, sizeof push_defined_); }
    void note_push_history();
    uint32_t active_queries_ = 0;
    struct OpenQuery {
        VkQueryPool pool = VK_NULL_HANDLE;
        uint32_t index = 0;
        VkQueryControlFlags flags = 0;
        bool vk_active = false;
        bool deferred_begin = false;
        bool began_in_rendering = false;
    };
    std::vector<OpenQuery> open_queries_[2];
    struct QuerySpan {
        VkQueryPool pool = VK_NULL_HANDLE;
        uint32_t first = 0;
        uint32_t count = 0;
    };
    static constexpr size_t kMaxTrackedQuerySpans = 256;
    std::vector<QuerySpan> seg_touched_queries_;
    bool seg_touched_queries_overflow_ = false;
    bool can_hoist_query_reset(VkQueryPool pool, uint32_t index) const noexcept;
    void mark_query_range_touched(VkQueryPool pool, uint32_t first, uint32_t count);
    void queue_seg_query_reset(VkQueryPool pool, uint32_t index);
    void flush_deferred_queries_in_rendering();
    void end_in_rendering_vk_queries(const char* reason);
    void end_active_vk_queries(const char* reason, bool allow_open_cb = true);

    // Consecutive identical-state graphics ExecuteIndirect coalescing into multi-draw indirect.
    struct PendingIndirectDraw {
        enum class Kind : uint8_t { None, Mesh, Draw, DrawIndexed };
        Kind kind = Kind::None;
        VkBuffer buffer = VK_NULL_HANDLE;
        uint64_t offset = 0;
        uint32_t count = 0;
        uint32_t stride = 0;
        uint32_t elem_bytes = 0;
        bool stride_locked = false;
    };
    PendingIndirectDraw pending_ind_draw_{};
    // Split geometry (perf-frametime; vk_translate_split.cpp): the open stretch's prologue and its draw groups.
    struct SplitGroup {
        const SplitTwin* twin = nullptr;
        uint32_t chunk = 0, n = 0, max_wg = 0;
        uint8_t* inst_cpu = nullptr;
        uint64_t inst_bda = 0, rec_bda = 0, map_bda = 0, map_off = 0;
        VkBuffer map_buf = VK_NULL_HANDLE;
        std::vector<uint64_t> arg_bdas;
        alignas(8) uint8_t push[kPushDataBytes];
    };
    std::vector<SplitGroup> split_groups_;
    VkCommandBuffer split_pre_ = VK_NULL_HANDLE;
    bool split_open_ = false;
    uint32_t split_seg_ = UINT32_MAX;
    uint16_t split_pass_ = 0xFFFF;
    uint32_t split_prof_q_ = UINT32_MAX;
    uint32_t split_stretches_ = 0; // stretches opened by this recording
    uint32_t split_pool_words_last_ = 0; // the last stretch's pool (log)
    // Async phase 1 (gate 28, GFX_SPLIT_ASYNC, default on): the culling dispatch (learned: the last dispatch of the
    // recording before its first stretch, keyed by pass and program) ends its segment; with nothing that may write
    // memory recorded between that cut and a stretch, the stretch's prologue forks onto the compute queue there.
    uint64_t split_last_disp_key_ = 0; // the recording's last dispatch: pass << 48 ^ program hash (0: none)
    bool split_cut_pending_ = false;   // a learned dispatch was just recorded: cut before the next op
    uint32_t split_cull_seg_ = UINT32_MAX; // the segment the last cut closed (this recording)
    bool split_cull_dirty_ = false;    // something that may write memory was recorded since that cut
    bool split_async_cur_ = false;     // the open stretch's prologue is async
    bool split_gfx_root_uav_ = false;  // a graphics root UAV view was set in this recording
    // Zero-cut split (gate 32, GFX_SPLIT_ZEROCUT=1): phase 1 pre-recorded inline right after a learned writer dispatch,
    // its slots (one InstanceRecord chunk, an argument table, a workgroup map and an index table each, per ready twin)
    // filled as the stretch's draws are recorded; no segment cut.
    struct ZcSlot {
        const SplitTwin* twin = nullptr;
        uint8_t* inst_cpu = nullptr;
        uint64_t inst_bda = 0, args_bda = 0, map_bda = 0, idx_bda = 0;
        uint64_t* args_cpu = nullptr;
        uint32_t n = 0;
        uint32_t cap = 256; // gate 63: draws it takes (its InstanceRecord and argument table sizes)
    };
    struct ZcPrologue {
        bool active = false;
        uint8_t* jobs_cpu = nullptr;
        uint64_t pool_bda = 0;
        uint32_t used_draws = 0;
        uint64_t pos = 0; // the position (dispatch-history signature) it was recorded at
        VkBuffer pool_buf = VK_NULL_HANDLE;
        bool reset_flagged = false; // a slot's job carries the pool-header reset (its first draw)
        bool phase_b = false;       // gate 47: the A/B phase it was recorded in (per-phase telemetry)
        bool arena = false;         // gate 61: its records go to the record arena (not a slab)
        std::vector<ZcSlot> slots;
        alignas(8) uint8_t push_ref[kPushDataBytes];
    };
    ZcPrologue zc_;
    uint64_t zc_sig_ = 0;          // running hash of every dispatch (pass, program) recorded so far in this recording
    uint64_t zc_last_disp_sig_ = 0; // the signature right after the last dispatch
    uint64_t zc_run_key_ = 0;       // the key of the last dispatch
    std::vector<uint64_t> zc_keys_; // the distinct dispatches recorded so far in this recording (zc_sig_ is their set)
    bool zc_pending_ = false;       // an armed position's run is open: the prologue goes in when the run ends
    uint64_t zc_pending_sig_ = 0;
    bool zc_img_written_ = false;   // a draw writing images (no buffers) ran since the prologue
    uint32_t zc_win_draws_ = 0;     // gate 61: draws since the prologue (each writes its render targets)
    bool split_dirty_rt_ = false;   // gate 61: the window ended by the render-target barrier rule
    bool zc_first_op_ = true;       // the recording's first draw is still to come (first-draw positions)
    uint64_t zc_fd_key_ = 0;        // this list's first-draw position (no dispatch before it, no render pass open), or 0
    bool zc_fd_fire_ = false;       // that position is armed: the first draw's handler records the prologue
  public:
    void zc_first_draw_prologue();
  private:
    void zc_retire();               // the current prologue's use counts toward its position
  public:
    void split_note_barrier();
    // Nsight Perf per-dispatch ranges (perf-frametime research, GFX_NVPERF_DISPATCH_PASSES=32,23,...): each dispatch of
    // the listed passes runs alone (pending compute instancing flushed around it) inside its own stable range
    // d<pass>.<program>.<n>, n counting that program's dispatches in the pass this frame.
    static bool nvp_dispatch_on() noexcept {
        static const bool on = std::getenv("GFX_NVPERF_DISPATCH_PASSES") != nullptr;
        return on;
    }
    void nvp_dispatch_begin();
    void nvp_dispatch_end();
  private:
    VkCommandBuffer nvp_cb_ = VK_NULL_HANDLE;
    void zc_record_prologue(uint64_t pos);
    bool zc_take(const SplitTwin& twin);
    bool zc_draw(const CmdExecuteIndirect* c, uint32_t stride);
    void zc_add_draw(const SplitTwin& twin, uint64_t ind_bda, uint64_t out_push[2]);
    int zc_store_free(const void* pso); // 2 no memory writes, 1 no buffer stores / atomics (image writes), 0 other
    const void* zc_sf_pso_ = nullptr;
    int zc_sf_level_ = 0;
  public:
    static bool split_zerocut_mode() noexcept {
        static const bool on = [] {
            const char* e = std::getenv("GFX_SPLIT_ZEROCUT");
            return e && e[0] == '1';
        }();
        return on;
    }
  private:
    const void* split_uav_pso_ = nullptr; // the last graphics pipeline checked for UAV writes
    bool split_uav_pso_writes_ = false;
    int split_uav_pso_why_ = 0; // 2 unknown/unbounded/bindless, 3 UAV table slots (diagnostic)
  public: // the DirectRecorder hooks (split geometry, perf-frametime)
    static bool split_geometry_on_hook() noexcept { return split_geometry_on(); }
    static bool split_cut_only_hook() noexcept { return split_cut_only_mode(); }
    void split_before_op(int kind, const char* what); // 0 draw, 1 dispatch, 2 other (a possible write)
    void split_after_dispatch();
    bool split_ei_is_dispatch(const CmdExecuteIndirect& c) const;
  private:
    void split_cull_cut();
    bool split_range_ = false;     // the open prologue carries an Nsight Perf range
    bool split_eligible(const CmdExecuteIndirect* c, uint32_t stride) const;
    static bool split_cut_only_mode() noexcept {
        static const bool on = [] {
            const char* e = std::getenv("GFX_SPLIT_CUT_ONLY");
            return e && e[0] == '1';
        }();
        return on;
    }
    static bool split_geometry_on() noexcept {
        static const bool on = std::getenv("GFX_SPLIT_GEOMETRY") != nullptr;
        return on;
    }
    void split_open_stretch();
    void split_add_draw(const SplitTwin& twin, uint64_t ind_bda, uint64_t out_push[2]);
    void split_finish();
    __attribute__((noinline)) void flush_pending_indirect_draw();
    __attribute__((always_inline)) void flush_indirect_draw_run_if_active() {
        if (__builtin_expect(pending_ind_draw_.kind != PendingIndirectDraw::Kind::None, 0))
            flush_pending_indirect_draw();
        if (__builtin_expect(!pending_ms_run_.empty() && !flushing_ms_run_, 0))
            flush_pending_multi_mesh();
    }
    // Tier 1 Multi-Draw Mesh-Shader Folding holdback (depth-only native-v1 MS passes with `.batched.spv`).
    struct HeldMsDraw {
        batched_ms::DrawRecord rec{};
        uint64_t table_blocks[5]{};
        uint32_t groups[3] = {};
        VkBuffer ind_buf = VK_NULL_HANDLE;
        uint64_t ind_off = 0;
        uint32_t ind_stride = 0;
    };
    std::vector<HeldMsDraw> pending_ms_run_;
    void* pending_ms_pso_ = nullptr;
    VkPipeline pending_ms_generic_pipe_ = VK_NULL_HANDLE;
    bool pending_ms_indirect_ = false;
    VkBuffer pending_ms_ind_buf_ = VK_NULL_HANDLE;
    uint64_t pending_ms_ind_base_off_ = 0;
    uint32_t pending_ms_ind_stride_ = 0;
    bool pending_ms_stride_locked_ = false;
    bool flushing_ms_run_ = false;
    std::vector<batched_ms::DrawRecord> batch_ms_records_;
    std::vector<VkDrawMeshTasksIndirectCommandEXT> batch_ms_cmds_;
    uint64_t ms_runs_folded_ = 0;
    uint64_t ms_draws_folded_ = 0;
    uint64_t ms_singletons_ = 0;
    uint64_t ms_indirect_noncontig_ = 0;
    __attribute__((noinline)) bool try_hold_mesh_draw(const CmdDraw* draw_cmd, bool is_indirect, uint32_t gx,
                                                      uint32_t gy, uint32_t gz, VkBuffer ind_buf, uint64_t ind_off,
                                                      uint32_t ind_stride);
    __attribute__((noinline)) void flush_pending_multi_mesh();
    __attribute__((always_inline)) void flush_ms_run_if_active() {
        if (__builtin_expect(!pending_ms_run_.empty() && !flushing_ms_run_, 0))
            flush_pending_multi_mesh();
    }
    __attribute__((noinline)) void launch_dispatch(const CmdDraw* c, const DispatchShape& shape,
                                                   bool allow_spec_in = true);
    template <bool Tracing>
    void launch_dispatch_impl(const CmdDraw* c, const DispatchShape& shape, bool allow_spec_in,
                              VkPipeline trace_pipeline, uint64_t trace_addr = 0);
    void launch_packet_dispatch(const CmdDraw* c, const DispatchShape& shape, bool allow_spec_in, uint32_t capture_op);
    VkPipeline bind_packet_trace(uint32_t capture_op, uint64_t* out_trace_addr);
    void push_packet_trace(uint64_t trace_addr);
    // Online compute-run instancing holdback.
    struct HeldCsDispatch {
        batched_cs::InstanceRecord inst{};
        uint64_t table_blocks[5]{};
        CmdDraw cmd{};
        uint32_t groups[3] = {};
        uint32_t diag_op_idx = 0;
        void* pso = nullptr;
        VkPipeline generic_pipe = VK_NULL_HANDLE;
        bool native_abi = false;
        VkBuffer ind_buf = VK_NULL_HANDLE;
        uint64_t ind_off = 0;
        uint64_t ind_bda = 0;
    };
    bool prepare_held_indirect(HeldCsDispatch* held, size_t count); // true: held args now point at a prepared copy
    bool exclude_batch_shader();
    std::vector<HeldCsDispatch> pending_cs_run_;
    // Barrier-free multi-bucket holdback for multi-PSO uber-kernel families (`batched_family_id != 0`).
    // Interleaved non-family compute indirect dispatches in the same barrier-free sweep do not flush these buckets;
    // any barrier, graphics PSO/draw, direct dispatch, root-sig/heap change, copy/clear/RT op, or segment end flushes
    // every bucket before the ordering point.
    struct DeferredFamilyRun {
        uint64_t family_id = 0;
        uint32_t batched_flags = 0;
        uint32_t console_group_x = 1;
        uint32_t wave_groups = 1;
        bool native_abi = false;
        bool uav_unknown = false;
        uint8_t ind_arg_prods = 0;
        bool ind_arg_seg_entry = false;
        void* first_pso = nullptr;
        VkPipeline first_generic_pipe = VK_NULL_HANDLE;
        std::vector<HeldCsDispatch> dispatches;
    };
    std::vector<DeferredFamilyRun> deferred_family_runs_;
    // Interleaved non-family ExecuteIndirect dispatches held behind active `deferred_family_runs_` within the same
    // barrier-free sweep so Phase 1 `indirect_batch_prep.comp` + ONE `post_mb` runs with ZERO heavy shaders in flight,
    // and Phase 2 launches all uber-kernels + these tail dispatches back-to-back with 100% GPU overlap.
    std::vector<HeldCsDispatch> deferred_nonfamily_dispatches_;
    bool deferred_nonfamily_uav_unknown_ = false;
    void* pending_cs_pso_ = nullptr;
    void* pending_cs_last_pso_ = nullptr;
    VkPipeline pending_cs_generic_pipe_ = VK_NULL_HANDLE;
    uint64_t pending_cs_family_id_ = 0;
    uint32_t pending_cs_batched_flags_ = 0;
    uint32_t pending_cs_console_group_x_ = 1;
    bool pending_cs_native_abi_ = false;
    bool pending_cs_indirect_ = false;
    uint8_t last_ind_only_owed_prods_ = 0;
    bool last_ind_only_seg_entry_ = false;
    uint8_t pending_cs_ind_arg_prods_ = 0;
    bool pending_cs_ind_arg_seg_entry_ = false;
    DispatchShape pending_cs_first_shape_{};
    bool pending_cs_binder_mutated_ = false;
    uint32_t pending_cs_total_wg_ = 0;
    uint32_t pending_cs_wave_groups_ = 1;
    bool pending_cs_uav_unknown_ = false;
    bool pending_cs_tables_dirty_ = false;
    uint64_t pending_cs_uav_tables_[TableUavSlots::kMaxRuns]{};
    const TableUavSlots* pending_cs_uav_slots_ = nullptr;
    __attribute__((noinline)) bool try_hold_compute_dispatch(const CmdDraw* c, const DispatchShape& shape);
    __attribute__((noinline)) bool try_hold_indirect_dispatch(const CmdExecuteIndirect* c, uint32_t stride,
                                                              const PreResolvedIndirectSpans* pre);
    __attribute__((noinline)) void flush_pending_cs_run(bool stopped_on_twin = false);
    __attribute__((noinline)) void flush_deferred_family_runs();
    __attribute__((always_inline)) void flush_cs_run_if_active() {
        if (__builtin_expect(!pending_cs_run_.empty(), 0))
            flush_pending_cs_run();
        if (__builtin_expect(!deferred_family_runs_.empty() || !deferred_nonfamily_dispatches_.empty(), 0))
            flush_deferred_family_runs();
    }
    std::vector<batched_cs::InstanceRecord> batch_cs_instances_;
    std::vector<batched_cs::WgMapEntry> batch_cs_wg_map_;
    std::vector<uint64_t> batch_cs_ind_arg_bdas_;
    uint64_t cs_runs_instanced_ = 0;
    uint64_t cs_dispatches_folded_ = 0;
    static constexpr size_t kCsRejectCount = static_cast<size_t>(VkDeviceContext::ComputeInstancingReject::Count);
    uint32_t cs_rejects_[kCsRejectCount] = {};
    bool cs_inst_env_blocked_ = false;
    void note_cs_reject(VkDeviceContext::ComputeInstancingReject r) noexcept { ++cs_rejects_[static_cast<size_t>(r)]; }
    void record_indirect_dispatch_bookkeeping(uint64_t arg_va, const memory::GpuSpan& args, uint64_t span,
                                              uint32_t max_count, bool record_uav_table_reads);
    __attribute__((noinline)) void draw(const CmdDraw* c, bool indexed);
    __attribute__((noinline)) void draw_mesh_indirect(const CmdExecuteIndirect* c, uint32_t stride,
                                                      const PreResolvedIndirectSpans* pre = nullptr);
    uint64_t indirect_span_reuses_ = 0;
    uint64_t indirect_span_resolves_ = 0;
    uint64_t prov_cs_all_addrs_dispatches_ = 0;
    uint64_t prov_cs_global_store_admitted_ = 0;
    uint64_t prov_cs_global_store_rejected_ = 0;
    uint64_t prov_cs_global_store_uav_deferred_ = 0;
    const void* last_twin_diag_pso_ = nullptr;
    const Image* last_twin_diag_img_ = nullptr;
    __attribute__((noinline)) void dispatch_indirect(const CmdExecuteIndirect* c, uint32_t stride,
                                                     const PreResolvedIndirectSpans* pre = nullptr);
    __attribute__((noinline)) void draw_indirect(const CmdExecuteIndirect* c, uint32_t stride, bool indexed,
                                                 const PreResolvedIndirectSpans* pre = nullptr);
    struct IndirectArgsPrep {
        VkBuffer buffer = VK_NULL_HANDLE;
        uint64_t offset = 0;
        uint64_t device_address = 0;
        uint32_t stride = 0;
        uint64_t count_offset = 0; // the count word's offset in `buffer` (with a count buffer)
    };
    IndirectArgsPrep prep_indirect_args(IndirectSentinel::Kind kind, const CmdExecuteIndirect* c, uint32_t stride,
                                        const memory::GpuSpan& args, const memory::GpuSpan* count, uint32_t scale_x);
    [[gnu::noinline]] void sentinel_note_writes(uint32_t op_idx);
    bool sentinel_on_ = false; // IndirectSentinel::enabled(), read once a Close
    std::vector<IndirectSentinel::Writer> sentinel_writers_;
    __attribute__((noinline)) void draw_mesh_direct(const CmdDraw* c);
    PFN_vkCmdDrawMeshTasksIndirectEXT mesh_indirect_fn_ = nullptr;
    PFN_vkCmdDrawMeshTasksEXT mesh_direct_fn_ = nullptr;
    uint32_t diag_op_idx_ = 0;        // matches dump_recording_ops() op numbering for GFX_FAULT_CHECKPOINTS=1
    uint32_t statistics_queries_ = 0; // pipeline-statistics queries begun and not ended

    void begin_rendering(const CmdDraw* c);
    [[gnu::noinline]] uint32_t begin_graphics_packet(const DrawTopology& topology, GraphicsPacketCapture::Launch launch,
                                                     std::array<uint32_t, 5> args = {},
                                                     const FrameCaptureIndirectArgs* indirect = nullptr,
                                                     const FrameCaptureIndirectArgs* count = nullptr);
    void end_graphics_packet(uint32_t packet);
    void capture_rendering_attachments(const VkRenderingInfo& ri, ImageView* const* rtvs, ImageView* dsv);
    uint32_t graphics_packet_ = UINT32_MAX;
    void refresh_attachment_aliases();
    void record_stored(Image* img, bool transfer_clear);
    void emit_checkpoint(uint32_t op_idx, uint8_t cmd_op, uint8_t phase) {
        if (__builtin_expect(ctx_.cmd_set_checkpoint_nv() != nullptr, 0))
            emit_checkpoint_cold(op_idx, cmd_op, phase);
    }
    __attribute__((noinline)) void emit_checkpoint_cold(uint32_t op_idx, uint8_t cmd_op, uint8_t phase);

    // Breadcrumbs & op-trace recording (vk_translate_diag.cpp / vk_translate.cpp).
    void crumb(CmdOp op) {
        if (__builtin_expect(trace_ops_, 0))
            crumb_slow(op);
    }
    __attribute__((noinline)) void crumb_slow(CmdOp op);
    void trace_submit_work(CmdOp op);
    __attribute__((noinline)) void record_list_pipeline();
    __attribute__((always_inline)) void crumb_run(CmdOp op) {
        // S8: Close the previous OpTrace BEFORE advancing `run_last_` so a root-table/view/heap change under the
        // same PSO produces strictly non-overlapping [first, last] trace ranges.
        if (__builtin_expect(trace_stale_ && trace_ops_, 0))
            new_trace_run(diag_op_idx_ - 1, uint8_t(op));
        else if (__builtin_expect(list_pipeline_summary_ && st_.pso != list_last_pso_, 0))
            record_list_pipeline();
        run_last_ = diag_op_idx_; // this operation's number + 1
        // Under GFX_BREADCRUMBS=full, flush every non-render-pass op immediately with a serializing barrier so
        // device loss pinpoints the exact single faulting dispatch rather than an entire coalesced run.
        if (__builtin_expect(crumbs_ && !rendering_, 0))
            flush_crumb();
    }
    __attribute__((noinline)) void crumb_zero_work(CmdOp op);
    __attribute__((noinline)) void refresh_trace_pso() noexcept;
    struct LayoutExtentsEntry {
        const RootLayout* layout;
        uint32_t nparams;
        uint32_t slots[RootValues::kMaxParameters];
    };
    static constexpr uint32_t kLayoutExtentsCap = 8;
    LayoutExtentsEntry layout_extents_[kLayoutExtentsCap]; // populated lazily; valid count in layout_extents_count_
    uint32_t layout_extents_count_ = 0;
    uint32_t layout_extents_next_ = 0;
    __attribute__((noinline)) const LayoutExtentsEntry*
    populate_layout_extents(const RootLayout* rl, const LayoutExtentsEntry* pinned = nullptr) noexcept;
    const LayoutExtentsEntry* find_layout_extents(const RootLayout* rl,
                                                  const LayoutExtentsEntry* pinned = nullptr) noexcept;
    struct TraceSlice {
        uint32_t offset = 0;
        uint8_t count = 0;
        bool valid = false;
    };
    __attribute__((noinline)) void snapshot_trace_tables(bool compute, const RootLayout* prog_rl,
                                                         Recording::OpTrace& t);
    void new_trace_nonrun(uint32_t op_idx, uint8_t cmd_op);
    __attribute__((noinline)) void new_trace_run(uint32_t op_idx, uint8_t cmd_op);
    void close_run() {
        if (trace_last_ && trace_run_)
            trace_last_->last = run_last_ - 1;
    }
    bool trace_run_ = false;  // the last entry is a run (crumb_run), its last operation in run_last_
    bool trace_stale_ = true; // the next run starts a new entry (the pipeline/roots/heaps changed, or other card work)
    Recording::OpTrace* trace_last_ = nullptr;
    const void* trace_pso_ = reinterpret_cast<const void*>(1);
    const void* trace_pso_entry_ = nullptr;
    const RootLayout* trace_pso_rl_[2] = {};
    const RootLayout* trace_prog_rl_[2] = {};
    uint8_t trace_pso_native_rq_ = 0;
    bool supports_native_rt_ = false;
    bool pgo_enabled_this_close_ = false;
    uint64_t cached_res_heap_end_ = 0;
    TraceSlice trace_views_cache_[2]{};
    TraceSlice trace_tables_cache_[2]{};
    const RootLayout* trace_tables_prog_rl_[2] = {};
    bool trace_views_table_form_ = false;
    bool crumbs_ = false;      // a breadcrumb after each operation with card work (GFX_BREADCRUMBS=full, a slot)
    bool trace_ops_ = false;   // the op trace that names those operations (GFX_BREADCRUMBS=full)
    bool list_crumbs_ = false; // GFX_BREADCRUMBS=list: a breadcrumb only after each submitted segment buffer
    bool list_pipeline_summary_ = false; // GFX_BREADCRUMBS=list: deduplicated bound pipeline summary for stall dumps
    const void* list_last_pso_ = nullptr;
    bool crumb_zero_owed_ = false;
    bool crumb_zero_in_cb_ = false; // `cmd_` begins with that marker
    void write_owed_crumb_zero();
    void flush_crumb() {
        if (__builtin_expect(run_last_ > crumb_written_ && crumbs_, 0))
            flush_crumb_slow();
    }
    __attribute__((noinline)) void flush_crumb_slow();
    uint32_t run_last_ = 0, crumb_written_ = 0; // the run's last operation's number + 1; the last marker's value
    uint32_t crumb_markers_ = 0;                // markers this Close wrote (counted into the device's once, at its end)

    void end_rendering() {
        if (__builtin_expect(rendering_, 0))
            end_rendering_slow();
        else
            flush_crumb();
    }
    void end_rendering_slow();
    void order_attachments(Image* const* needed, uint32_t needed_count);
    Image* stored_images_[16] = {};
    uint32_t stored_count_ = 0;
    bool stored_overflow_ = false;
    bool stored_had_color_ = false;
    bool stored_had_depth_ = false;
    bool stored_had_transfer_clear_ = false;
    ImageView* active_rtvs_[8] = {};
    uint32_t active_rtv_count_ = 0;
    ImageView* active_dsv_ = nullptr;
    uint32_t active_dsv_flags_ = 0;
    static bool dsv_depth_writable(const ImageView* v, uint32_t flags) noexcept {
        return v && (v->image->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) && !(flags & kDsvFlagReadOnlyDepth);
    }
    static bool dsv_stencil_writable(const ImageView* v, uint32_t flags) noexcept {
        return v && (v->image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && !(flags & kDsvFlagReadOnlyStencil);
    }
    static bool dsv_any_writable(const ImageView* v, uint32_t flags) noexcept {
        return dsv_depth_writable(v, flags) || dsv_stencil_writable(v, flags);
    }
    VkExtent2D active_ext_{};
    uint32_t active_layers_ = 0;
    PendingClear pending_clears_[9]{};
    uint32_t pending_clear_count_ = 0;
    bool pending_clears_all_fold_for_current_targets() const noexcept;
    uint32_t ts_reset_end_ = 0;
    MarkerLoc written_markers_[8]{};
    uint32_t written_marker_count_ = 0;
    bool written_marker_overflow_ = false;
    bool marker_written_ = false;
    bool copy_ran_since_barrier_ = false;
    static constexpr uint32_t kCopyTouches = 32;
    CopyTouch copy_touches_[kCopyTouches]{};
    uint32_t copy_touch_count_ = 0;
    bool copy_touch_overflow_ = false;
    SameClWriteRanges same_cl_write_ranges_{};
    void note_same_cl_guest_write(uint64_t guest_va, uint64_t bytes);
    void forget_copies() {
        copy_touch_count_ = 0;
        copy_touch_overflow_ = false;
    }
    CopyTouch buffer_touch(const memory::GpuSpan& s, uint64_t bytes, bool write, uint64_t guest_va = 0) {
        if (write && guest_va)
            same_cl_write_ranges_.add(guest_va, bytes);
        return {uint64_t(s.buffer), s.offset, s.offset + bytes, write};
    }
    static CopyTouch image_touch(const Image* img, bool write) { return {uint64_t(img->image), 0, ~0ull, write}; }
    void order_copy(const CopyTouch* touches, uint32_t n);
    __attribute__((noinline)) void apply_viewport_scissor(const CmdDraw* c, uint32_t dirty);
    void fill_vertex_binding(uint32_t slot, VkBuffer& buf, VkDeviceSize& off, VkDeviceSize& size, VkDeviceSize& stride);
    __attribute__((noinline)) void bind_vertex_buffers_multi(uint32_t rem);

    // Root-constant PGO specialization cache.
    struct PgoMemo {
        const void* pso = nullptr;
        VkPipeline specialized = VK_NULL_HANDLE; // null: the generic pipeline
        uint32_t const_mask = 0;
        uint32_t witnessed_const_mask = 0;
        uint32_t const_vals[kMaxRootArgumentDwords] = {};
        bool compute = false;
        bool check_consts = false;
        PgoRepeat repeat = PgoRepeat::None;
    };
    static bool const_dwords_equal(uint32_t mask, const uint32_t a[kMaxRootArgumentDwords],
                                   const uint32_t b[kMaxRootArgumentDwords]) noexcept;
    static constexpr uint32_t kPgoMemoSets = 16, kPgoMemoWays = 4; // a list's specialization lookups
    PgoMemo pgo_memo_[kPgoMemoSets][kPgoMemoWays];
    uint8_t pgo_memo_next_[kPgoMemoSets] = {}; // the way each set replaces next (round robin)
    uint16_t pgo_memo_dirty_sets_ = 0;         // bitmask of sets touched in this recording (fast O(touched) reset)
    uint32_t pgo_repeats_[kPgoRepeatKinds] = {};
    const void* pgo_repeated_pso_ = nullptr; // a pipeline of the device the repeats are counted into
    PgoMemo* pgo_last_ = nullptr;            // the previous lookup
    uint64_t pgo_last_cgen_ = 0;
    VkPipeline select_pgo_pipeline(bool compute, VkPipeline generic_pipe);
    bool pgo_force_generic_this_close_ = false;
    uint64_t cached_fa_dev_lo_ = 0;
    uint64_t cached_fa_dev_hi_ = 0;
    uint64_t cached_fa_guest_lo_ = 0;
    uint64_t cached_fa_guest_hi_ = 0;
    uint64_t cached_fa_suffix_lo_ = 0;
    uint64_t cached_fa_suffix_hi_ = 0;
    uint64_t verified_ind_page_ = UINT64_MAX; // last 4 KiB page verified non-VideoOnly / non-alias / non-pool
    VkPipeline select_effective_pipeline(bool compute, VkPipeline generic_pipe, bool allow_pgo);
    void prepare_graphics_draw_pipeline();
    bool needs_quad_sample_mask() const noexcept {
        return st_.sample_mask_overridden && st_.sample_mask != replicate_sample_mask_quad(info_.static_sample_mask);
    }
    void apply_draw_state(const CmdDraw* c, const DrawTopology& t, bool indexed);
    __attribute__((noinline)) void apply_shading_rate();
    uint32_t applied_shading_rate_ = ~0u; // the fragment size last set in this command buffer (vrs() only)
    __attribute__((noinline)) void apply_pso_dynamic_state();
    __attribute__((noinline)) void apply_fo_dynamic_state();
    bool rendering_ = false;
    uint32_t alias_targets_ = 0, alias_seen_ = 0;
    Image* alias_rt_[9] = {};
    ImageView* alias_view_[9] = {};
    const void* info_pso_ = reinterpret_cast<const void*>(1); // never a pipeline: the first draw reads its info
    PipelineDrawInfo info_{};
    const void* compute_pso_ = reinterpret_cast<const void*>(1); // cached compute pipeline metadata (GFX-B04)
    PipelineComputeInfo compute_info_{};
    uint64_t compute_prog_hash_ = 0;
    const RootLayout* compute_own_layout_ = nullptr;
    const ShaderUsedTableSlots* compute_used_slots_ = nullptr;
    bool compute_all_addrs_from_desc_ = false;
    bool compute_is_lowering_ = false;
    bool compute_batch_static_ok_ = false;
    bool compute_batch_override_reject_ = false;
    bool compute_batch_skip_scan_ = false;
    uint64_t compute_key_checked_ = ~0ull;
    void refresh_compute_info() {
        if (__builtin_expect(st_.pso != compute_pso_, 0))
            refresh_compute_info_slow();
    }
    void refresh_compute_info_slow();
    uint32_t topology_checked_ = ~0u;
    DrawTopology topology_{};
    uint64_t key_checked_ = ~0ull; // (pipeline key, bound signature key) last accepted
    VkPipeline bound_graphics_ = VK_NULL_HANDLE;
    bool last_op_compute_ = false;
    void close_segment_command_buffers();
    // gate 67c: a draw in a GPU census granule (set by census_draw): its pipeline bind takes the census twin if one
    // is registered (census::gfx_lookup), with the granule's bitmaps
    census::Granule* census_gfx_g_ = nullptr;
    VkPipeline census_bind_gfx(VkPipeline pipeline);
    void bind_guest_pipeline(bool compute, VkPipeline pipeline) {
        if (__builtin_expect(census_gfx_g_ != nullptr, 0) && !compute) {
            pipeline = census_bind_gfx(pipeline);
            census_gfx_g_ = nullptr;
        }
        const VkPipelineBindPoint point = compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
        VkPipeline& bound = compute ? bound_compute_ : bound_graphics_;
        if (compute)
            nvp_bound_ = pipeline; // (per-dispatch range naming)
        if (pipeline != bound) {
            flush_indirect_draw_run_if_active();
            vkCmdBindPipeline(cmd_, point, pipeline);
            bound = pipeline;
            if (compute)
                ++stats_.compute_binds;
            else if (!info_.vertex_bindings && !info_.mesh) {
                valid_vbs_ = 0;
                bound_vb_valid_mask_ = 0;
            }
        }
    }
    void bind_descriptor_heaps();
    template <typename F, typename... Args> __attribute__((always_inline)) void record_cmd(F&& f, Args... args) {
        if constexpr (std::is_same_v<std::decay_t<F>, decltype(&vkCmdBindPipeline)>) { // the compute pipeline bound now
            if (__builtin_expect(nvp_dispatch_on(), 0) &&
                reinterpret_cast<void*>(f) == reinterpret_cast<void*>(&vkCmdBindPipeline))
                nvp_note_bind(args...);
        }
        if constexpr (std::is_same_v<std::decay_t<F>, decltype(&vkCmdDispatch)> ||
                      std::is_same_v<std::decay_t<F>, decltype(&vkCmdDispatchIndirect)>) {
            // perf-frametime: per-dispatch Nsight Perf ranges wrap exactly the Vulkan dispatch (never across buffers)
            if (__builtin_expect(nvp_dispatch_on(), 0) &&
                (reinterpret_cast<void*>(f) == reinterpret_cast<void*>(&vkCmdDispatch) ||
                 reinterpret_cast<void*>(f) == reinterpret_cast<void*>(&vkCmdDispatchIndirect))) {
                const bool open = nvp_range_begin();
                f(cmd_, args...);
                if (open)
                    nvp_range_end();
                return;
            }
        }
        f(cmd_, args...);
    }
    bool nvp_range_begin();
    void nvp_range_end();
    VkPipeline nvp_bound_ = VK_NULL_HANDLE; // the compute pipeline last bound in cmd_ (per-dispatch range naming)
    template <typename... A> void nvp_note_bind(VkPipelineBindPoint point, VkPipeline p, A...) {
        if (point == VK_PIPELINE_BIND_POINT_COMPUTE)
            nvp_bound_ = p;
    }
    template <typename... A> void nvp_note_bind(A...) {}
    void write_recorded_breadcrumb(uint32_t value, bool serialize = false) {
        record_cmd([&](VkCommandBuffer cb) { ctx_.write_breadcrumb(cb, rec_->breadcrumb_slot, value, serialize); });
    }
    PipelineDynamicState bound_dyn_{};
    bool pso_dyn_valid_ = false;
    FoDynamicState bound_fo_{};
    bool fo_dyn_valid_ = false;
    uint8_t fo_blend_en_count_ = 0;
    uint8_t fo_blend_eq_count_ = 0;
    uint8_t fo_write_mask_count_ = 0;
    bool active_fo_uses_const_blend_ = true;
    static constexpr uint8_t kDeferredBlend = 1u << 0;
    static constexpr uint8_t kDeferredStencil = 1u << 1;
    static constexpr uint8_t kDeferredDepthBounds = 1u << 2;
    uint8_t deferred_dyn_dirty_ = 0;
    float bound_blend_factor_[4] = {};
    bool blend_const_valid_ = false;
    uint32_t bound_stencil_ref_ = 0;
    bool stencil_ref_valid_ = false;
    float bound_depth_bounds_[2] = {};
    bool depth_bounds_valid_ = false;
    VkPrimitiveTopology bound_topology_ = VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
    bool topology_valid_ = false;
    VkViewport bound_vps_[State::kMaxViewports]{};
    uint32_t bound_vp_count_ = 0;
    bool vp_valid_ = false;
    VkRect2D bound_scs_[State::kMaxViewports]{};
    uint32_t bound_sc_count_ = 0;
    bool sc_valid_ = false;
    VkBuffer bound_ib_buf_ = VK_NULL_HANDLE;
    VkDeviceSize bound_ib_off_ = 0;
    VkDeviceSize bound_ib_size_ = 0;
    VkIndexType bound_ib_type_ = VK_INDEX_TYPE_MAX_ENUM;
    bool ib_valid_ = false;
    struct BoundVb {
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceSize off = 0;
        VkDeviceSize size = 0;
        VkDeviceSize stride = 0;
    };
    BoundVb bound_vb_[32]{};
    uint32_t bound_vb_valid_mask_ = 0;
    uint32_t valid_vbs_ = 0;          // bitmask of VB slots whose bound Vulkan state matches st_.vbs[slot]
    uint64_t standin_offset_ = ~0ull; // the slot-31 constant's offset in the root-table arena's buffer
    bool heaps_bound_ = false;
    static constexpr uint8_t kBindNoInitial = 1u << 0;
    static constexpr uint8_t kBindHeapsChanged = 1u << 1;
    static constexpr uint8_t kBindDispatchDirty = 1u << 2;
    static constexpr uint8_t kBindRootBeforeSig = 1u << 3;
    uint8_t bind_flags_ = kBindNoInitial;
    alignas(8) uint8_t known_push_[kRangeTablePushOffset];
    uint32_t known_push_bytes_ = 0;
    void push_compute_span(RootBinder::PushSpan span, bool full);
    VkPipeline bound_compute_ = VK_NULL_HANDLE;
    uint32_t dispatch_block_[4] = {};
    const void* cur_sig_[2] = {};
    __attribute__((noinline)) void apply_root_sig(bool compute, void* ptr);
    uint64_t place_root_table(const uint8_t* table, uint32_t bytes);
    std::vector<uint32_t> table_chunks_;
    uint32_t table_used_ = RootTableArena::kChunkBytes; // bytes used in the last chunk (full: take a new one)
    std::unique_ptr<RootBinder> owned_binder_;
    RootBinder* binder_ = nullptr;
    __attribute__((noinline)) DrawTopology check_topology(const CmdDraw* c);
    void bind_arguments(bool compute);
    void prepare_graphics_push_block_cpu();
    void reemit_compute_state();
    uint32_t acquire_native_heap_words();
    void push_native_heap_words();
    void push_native_full(const void* block, uint32_t block_bytes);
    // A full native-v1 push goes out as one contiguous push (push_native_full): Safe Vulkan Paths (RTX 30/40) only.
    bool merge_native_push() const noexcept { return ctx_.config().diag.proven_paths; }
    void
    sync_native_views(bool compute); // the binder's root-view form from the bound pipeline (first in bind_arguments)
    // info_ for the bound graphics pipeline, re-read when the PSO changed. Every draw calls it before
    // bind_arguments(false), which reads info_.native_abi.
    void refresh_graphics_draw_info() {
        if (__builtin_expect(st_.pso != info_pso_, 0)) {
            info_ = pipeline_draw_info(st_.pso);
            info_pso_ = st_.pso;
            topology_checked_ = ~0u;
            st_.dirty |= kDirtyPsoDyn;
            if (st_.pso)
                note_seg_pipeline_use(false, info_.uses_rt);
            if (st_.pso && info_.mesh && !info_.split)
                split_auto_note_bind(); // gate 63: an automatic split candidate's use
        }
    }
    void split_auto_note_bind();
    // perf-frametime gate 67: access census (vk_census.h, vk_translate_census.cpp)
  public:
    void census_draw();
    // M-b Phase 2a (gate 73): the current segment is an offload segment; per-op and per-pass state machine
    bool mb_off_ = false;
    void mb_pre_op(CmdOp op);
    void mb_pass_changed();
    void mb_end_offload(bool join_now);
    void census_depth(Image* depth_written); // gate 69
  private:
    census::Granule* census_granule();
    void census_dispatch();
    void census_copy(const Image* dst, const Image* src, uint64_t dst_va, uint64_t src_va, uint64_t bytes);
    void census_clear(const HostDescriptor& d, DescriptorKind kind);
    Recording* census_rec_ = nullptr;
    int census_cur_ = -1;
    uint32_t census_op_ = 0;
    __attribute__((noinline)) void bind_changed(bool compute);
    uint64_t last_pushed_zero_span_addr_ = 0;
    // The native binding ABI's heap-words SSBO index (push byte 176, native_binding_abi.h) for the bound resource heap:
    // UINT32_MAX until a native-v1 pipeline needs it after set_heaps, and what this command buffer last pushed.
    uint32_t native_heap_words_idx_ = UINT32_MAX;
    uint32_t native_sampler_heap_words_idx_ = UINT32_MAX;
    uint32_t acquire_native_sampler_heap_words();
    uint32_t last_pushed_heap_words_idx_ = 0;
    bool last_pushed_heap_words_valid_ = false;
    uint64_t last_pushed_quad_sample_mask_ = 0;
    bool last_pushed_quad_sample_mask_valid_ = false;

    DecodedIndirect cur_ind_buf_{};
    PreResolvedIndirectSpans cur_pre_ind_buf_{};
    const DecodedIndirect* cur_ind_ = nullptr;
    const PreResolvedIndirectSpans* cur_pre_ind_ = nullptr;
    __attribute__((noinline)) void split_segment(bool graphics = false);
    bool compute_family_ = false;
    bool force_compute_family_ = false;
    bool needs_graphics(CmdOp op, const DecodedIndirect* ind = nullptr) const;
    VkCommandBuffer acquire_segment_cb(bool compute_fam);
    void release_pool_leases() noexcept;

    VkDeviceContext& ctx_;
    VkDeviceContext::CommandPoolLease pool_lease_[2]{};
    Recording* rec_ = nullptr;
    DirectRecorder::AcquireRecordingFn acquire_rec_fn_ = nullptr;
    void* acquire_rec_ctx_ = nullptr;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    TranslateStats stats_{};
    bool active_ = false;
    bool rec_started_ = false;
    bool cb_open_ = false;
    bool any_commands_ = false;
    bool compute_list_ = false;
    bool finishing_elidable_tail_ = false;
    bool has_rt_or_dlss_ops_ = false;
    bool seg_uses_rt_ = false;
    bool seg_uses_images_ = false;
    bool seg_uses_buffers_ = false;
    bool active_compute_rt_ = false;
    bool active_gfx_rt_ = false;
    bool active_compute_images_ = false;
    bool active_gfx_images_ = false;
    bool active_has_shader_ = false;
    uint32_t initial_pass_id_ = UINT32_MAX;
    uint32_t copy_back_count_ = 0;
    std::vector<Image*> dlss_written_imgs_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_card_writes_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_video_card_writes_;
    State st_{};
    HostObject* inline_seen_[32]{};
    uint64_t inline_seen_direct_gen_[32]; // parallel to inline_seen_; written on insert so empty lists skip zeroing
    HostObject** seen_data_ = inline_seen_;
    uint64_t* seen_direct_gen_data_ = inline_seen_direct_gen_;
    size_t seen_cap_ = 32;
    std::vector<HostObject*> seen_heap_;
    std::vector<uint64_t> seen_direct_gen_heap_;
    size_t seen_count_ = 0;
    bool host_writes_ = false;
    uint32_t seg_idx_ = 0;
    uint32_t alias_order_seq_ = 0;
    bool seg_has_work_ = false;
    bool split_before_next_work_ = false;
    uint8_t seg_cb_content_ = 0;
    void finish_segment_cb_content();
    __attribute__((noinline)) void emit_dlss_evaluate(const DlssEvaluateDesc& op);
    __attribute__((noinline)) void emit_dlss_rr_capture(const DlssRrCaptureDesc& op);
    __attribute__((noinline)) void emit_rt_local_shadow_unpack(Image* src_6bit, Image* dst_8bit,
                                                               Image* prim_tilemap = nullptr,
                                                               Image* sec_tilemap = nullptr,
                                                               Image* sec_atlas = nullptr);

    // GPU frame profiling & capture (vk_translate_diag.cpp / vk_translate_binding.cpp).
    bool profiling_ = false;         // the frame is profiled and each operation gets a row
    bool profile_lists_ = false;     // the frame is profiled: each list gets a row
    bool profile_list_only_ = false; // pure LIST-only mode: record only each segment's 2 timestamp slots
    bool profile_barriers_ = false;  // opt-in per-barrier GPU timestamps (GFX_GPU_OP=barriers)
    bool profile_shader_runs_ = false;
    __attribute__((noinline)) uint32_t acquire_profile_args_row(const memory::GpuSpan& first_args);
    bool shader_run_selected_ = false;
    uint32_t shader_run_query_ = UINT32_MAX;
    uint64_t shader_run_dispatches_ = 0;
    void end_shader_run();
    void profile_shader_work(CmdOp op);
    void note_shader_run_dispatch(uint32_t count);
    uint32_t profile_list_q_ = UINT32_MAX; // the open row of the whole list (one a segment)
    uint16_t cur_pass_id_ = 0xFFFF;        // active game render pass id (0xFFFF: unknown/unset)
    uint64_t profile_frame_ = UINT64_MAX;
    bool capturing_ = false;
    uint64_t capture_frame_ = UINT64_MAX;
    uint32_t cap_draw_count_ = 0;
    PipelineProfileInfo cap_first_pi_{};
    uint64_t cap_extra_ps_[4] = {};
    bool watch_this_draw_ = false; // the capture takes this draw alone: its pass ends after it
    uint32_t cap_extra_ps_count_ = 0;
    CapturePipeMode last_pipe_mode_ = CapturePipeMode::Generic;
    CapturePipeMode cap_pass_pipe_mode_ = CapturePipeMode::Generic;
    bool cap_pass_override_active_ = false;
    uint32_t cap_pass_override_fallbacks_ = 0;
    bool pi_has_shader_override(const PipelineProfileInfo& pi) const noexcept {
        const auto& diag = ctx_.config().diag;
        return (pi.stage_hash[0] && diag.shader_is_overridden(pi.stage_hash[0])) ||
               (pi.stage_hash[1] && diag.shader_is_overridden(pi.stage_hash[1])) ||
               (pi.stage_hash[2] && diag.shader_is_overridden(pi.stage_hash[2]));
    }
    FrameCaptureExecMeta make_capture_exec_meta(const PipelineProfileInfo& pi, CapturePipeMode mode,
                                                uint32_t extra_fallbacks = 0) const noexcept {
        FrameCaptureExecMeta em{};
        em.owner_segment = seg_idx_;
        em.pipe_mode = mode;
        const bool has_ov = pi_has_shader_override(pi);
        const bool direct_ov_fb = has_ov && mode == CapturePipeMode::GenericFallback;
        em.override_active = has_ov && !direct_ov_fb;
        em.direct_override_fallbacks = extra_fallbacks + (direct_ov_fb ? 1u : 0u);
        em.batched_disabled = capturing_ && ctx_.instance_compute_runs_enabled();
        em.barriers_forced_conservative =
            capturing_ && (!uav_barrier_elision_ || !tight_indirect_barriers_ || conservative_barriers_);
        return em;
    }
    __attribute__((noinline)) void note_capture_draw(SurveyOpKind survey_kind = SurveyOpKind::Draw, uint32_t d0 = 0,
                                                     uint32_t d1 = 0, uint32_t d2 = 0);
    __attribute__((noinline)) void collect_compute_views(std::vector<std::pair<uint32_t, ImageView*>>& uavs,
                                                         std::vector<std::pair<uint32_t, ImageView*>>& srvs);
    __attribute__((noinline)) std::pair<VkQueryPool, uint32_t> profile_alloc_pair();
    uint32_t profile_span_begin(bool compute = false) {
        return __builtin_expect(profiling_, 0) ? profile_span_begin_slow(compute) : UINT32_MAX;
    }
    uint32_t profile_span_begin_slow(bool compute);
    uint32_t profile_list_begin();
    uint32_t profile_span_alloc() { return __builtin_expect(profiling_, 0) ? profile_alloc_pair().second : UINT32_MAX; }
    void profile_stamp(uint32_t q, bool compute = false) {
        if (__builtin_expect(q != UINT32_MAX, 0))
            profile_stamp_slow(q, compute);
    }
    void profile_stamp_slow(uint32_t q, bool compute);
    void profile_dispatch_end(uint32_t q, const uint32_t groups[3]);
    void profile_span_end(uint32_t q, uint8_t kind, uint64_t amount = 0, bool with_pso = false) {
        if (__builtin_expect(q != UINT32_MAX, 0))
            profile_span_end_slow(q, kind, amount, with_pso);
    }
    void profile_span_end_slow(uint32_t q, uint8_t kind, uint64_t amount, bool with_pso);

    // Recording-local streamed copy writes (vk_translate_ops.cpp).
    struct LocalStreamedWrite {
        uint64_t image_id = 0;
        uint32_t mip_mask = 0;
        uint32_t first_layer = 0;
        uint32_t layer_count = 0;
    };
    std::vector<LocalStreamedWrite> streamed_local_writes_;
    void record_local_streamed_write(const Image* img, uint32_t full_mip_mask, uint32_t first_layer,
                                     uint32_t layer_count);
    void fill_local_streamed_slice_masks(const Image* img, std::vector<uint32_t>& out) const;
    uint32_t local_streamed_written_mask(const Image* img, uint32_t layer, bool whole_resource) const noexcept;
};

inline VkExtent2D view_extent(const ImageView* v) {
    return {std::max(1u, v->image->width >> v->key.base_mip), std::max(1u, v->image->height >> v->key.base_mip)};
}

} // namespace xlat_detail

// Telemetry counters for Translator v2 descriptor-provenance barrier narrowing (all_addresses_from_descriptors).
struct DescriptorProvenanceBarrierStats {
    uint64_t cs_all_addrs_dispatches = 0;      // compute dispatches scanned with all_addresses_from_descriptors == true
    uint64_t cs_global_store_admitted = 0;     // has_global_store compute dispatches admitted via descriptor provenance
    uint64_t cs_global_store_rejected = 0;     // has_global_store compute dispatches rejected (unproven or no UAV slot)
    uint64_t cs_global_store_uav_deferred = 0; // UAV barriers deferred across a descriptor-proven global_store dispatch
};
DescriptorProvenanceBarrierStats descriptor_provenance_barrier_stats() noexcept;
void reset_descriptor_provenance_barrier_stats() noexcept;

// Telemetry counters for compute_graph_ops:CS_ZeroOperation (#22570) -> native vkCmdFillBuffer lowering.
struct ZeroFillLoweringStats {
    uint64_t lowered_fills = 0;
    uint64_t lowered_noops = 0;
    uint64_t lowered_bytes = 0;
    uint64_t fallbacks = 0;
    uint64_t fb_precondition = 0;
    uint64_t fb_binder_or_layout = 0;
    uint64_t fb_table_or_witness = 0;
    uint64_t fb_descriptor = 0;
    uint64_t fb_split_span = 0;
    uint64_t fb_index_overflow = 0;
    uint64_t fb_alignment = 0;
    uint64_t fb_backing_span = 0;
};
ZeroFillLoweringStats zero_fill_lowering_stats() noexcept;
void reset_zero_fill_lowering_stats() noexcept;

} // namespace host::gfx
