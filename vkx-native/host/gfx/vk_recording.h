#pragma once

// Per-list Recording state, FenceState, PresentRequest, DlssEvaluateDesc, SubmitStats,
// QueueMemWaitTracker, and Vulkan format compatibility helpers.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gfx/cmd_recorder.h"
#include "gfx/frame_capture.h"
#include "gfx/ngx_dlss.h"
#include "gfx/root_binding.h"
#include "gfx/rt_manager.h"
#include "gfx/rt_registry.h"
#include "gfx/textures/texture_readback.h"
#include "gfx/translate.h"
#include "gfx/vk_resources.h"

namespace host::gfx {
namespace census {
struct RecCensus;
}

inline constexpr uint32_t kVkMaxQueues = 5;
inline constexpr uint32_t kVkLogicalLanes = 5; // 0: direct/copy, 1..4: async compute 0..3
// gate 79 (GFX_P3_HOLE): the DLSS depth input's VkImage (0: none), set on gfx_submit, read by the translator
inline std::atomic<uint64_t> g_p3_depth_image{0};
// gate 79: the DLSS evaluate's other images (colour, motion vectors, output, exposure, reactive): a frame N+1 list that
// renders into or clears one ends the hole (it would race the evaluate)
inline std::atomic<uint64_t> g_p3_guard_images[5]{};
inline bool p3_is_guard_image(uint64_t img) noexcept {
    for (const auto& g : g_p3_guard_images)
        if (img && g.load(std::memory_order_relaxed) == img)
            return true;
    return false;
}

struct Recording;
struct NvPerfRangeMeta;
struct CommandPoolChunk;

struct CommandPoolStats {
    uint64_t chunks_created = 0;
    uint64_t chunks_recycled = 0; // wholesale vkResetCommandPool reuses across epochs (TLS ring + global)
    uint64_t cbs_allocated = 0;
    uint64_t cbs_reused = 0;
    uint64_t tls_ring_recycled = 0;     // lock-free per-thread TLS ring resets outside CommandPoolManager::mutex
    uint64_t global_mutex_acquires = 0; // total CommandPoolManager::mutex acquisitions (acquire + release)
};

// Optional CPU-only Vulkan pool hooks for concurrency/lifecycle unit tests (unused in production).
struct CommandPoolTestOps {
    VkResult (*create_pool)(void* user, uint32_t family, VkCommandPool* out_pool) = nullptr;
    VkResult (*reset_pool)(void* user, VkCommandPool pool) = nullptr;
    void (*destroy_pool)(void* user, VkCommandPool pool) = nullptr;
    VkResult (*alloc_cbs)(void* user, VkCommandPool pool, uint32_t count, VkCommandBuffer* out_cbs) = nullptr;
    void* user = nullptr;
};

// CPU-only test handle driving the exact production CommandPoolManager + per-thread TLS chunk ring.
struct CommandPoolTestHarness {
    std::shared_ptr<void> mgr;
    static CommandPoolTestHarness create(uint32_t universal_family, uint32_t compute_family,
                                         const CommandPoolTestOps& ops);
    VkCommandBuffer acquire(Recording& rec, bool compute_family, uint64_t frame_epoch,
                            std::shared_ptr<CommandPoolChunk>* lease) const;
    void release_lease(std::shared_ptr<CommandPoolChunk>& lease, uint64_t frame_epoch) const noexcept;
    void release_recording(Recording& rec) const noexcept;
    CommandPoolStats stats() const noexcept;
    void shutdown();
};

// Tri-state ray-tracing / ray-query usage stored directly on PipelineEntry and GPL stage slots
// (wire-compatible with PipelineBinaryStore sidecars: 0=NoRt, 1=UsesRt, 2=Unknown).
enum class PipelineRtUse : uint8_t {
    NoRt = 0,
    UsesRt = 1,
    Unknown = 2,
};
constexpr PipelineRtUse combine_pipeline_rt_use(PipelineRtUse a, PipelineRtUse b) noexcept {
    if (a == PipelineRtUse::UsesRt || b == PipelineRtUse::UsesRt)
        return PipelineRtUse::UsesRt;
    if (a == PipelineRtUse::Unknown || b == PipelineRtUse::Unknown)
        return PipelineRtUse::Unknown;
    return PipelineRtUse::NoRt;
}
PipelineRtUse pipeline_rt_use(const void* com_pso) noexcept;

// Tri-state VkImage usage stored on compute PipelineEntry and ComputeSidecar
// (wire-compatible with PipelineBinaryStore "IMGU" tagged section: 0=NoImages, 1=UsesImages, 2=Unknown).
enum class PipelineImageUse : uint8_t {
    NoImages = 0,
    UsesImages = 1,
    Unknown = 2,
};
PipelineImageUse pipeline_image_use(const void* com_pso) noexcept;

// Subphase timing and counts reported by batch unmap hooks (d3d12_xs.cpp -> vk_init.cpp unmap profiler).
struct Slot70UnmapTiming {
    uint64_t lock_ns = 0;
    uint64_t drain_ns = 0;
    uint64_t overlap_ns = 0;
    uint64_t collect_ns = 0;
    uint64_t defer_ns = 0;
    uint64_t evicted = 0;
    uint64_t tail_trimmed = 0;
    uint64_t spared = 0;
    uint64_t visits = 0;
};
// Subphase timing and evicted counts reported by evict_buffer_views_in_ranges (vk_init.cpp unmap profiler).
struct BufferViewsUnmapTiming {
    uint64_t lock_ns = 0;
    uint64_t slots_ns = 0;
    uint64_t views_ns = 0;
    uint64_t evicted = 0;
};
namespace memory {
struct UnmapIntervalIndex;
} // namespace memory

using BatchUnmapHook = std::function<void(const memory::UnmapIntervalIndex&, Slot70UnmapTiming*)>;

void bindless_set_slot70_recreate_context(uint64_t va, uint32_t width, uint32_t height, uint32_t mip_levels,
                                          uint32_t dxgi_format, bool streaming) noexcept;

// Analytic HDR ACES+ST.2084 PQ conversion parameters for DLSS-FG HUD-less capture and DLSS 5 NR HDR bridge
// (matches game shader 25526 PS_BlitHDRACES_8811c139_Wrapped, pass 0xbf, 0x142618030 / 0x14011fdf0).
struct DlssHudlessHdrParams {
    bool enabled = false;
    float peak_nits = 1000.0f;      // b26+0x54: (float)*(uint32_t*)0x149162c68
    float knee_ratio = 0.9f;        // b26+0x5c: *(float*)0x149162c40
    float rolloff = 0.5f;           // b26+0x60: *(float*)0x149162c44
    float black_pt = 0.0f;          // b26+0x78: *(float*)0x149162c7c
    float paper_white_scale = 1.0f; // b26+0x8c: *(float*)0x149162cc0
    float contrast = 1.0f;          // b26+0x94: *(float*)0x149162c74
    // t272+0x00..0x20: 3x3 CIE XYZ -> Rec.2020 D65 primaries (0x147b95a0c, SMPTE default fallback).
    float xyz_to_rec2020[9] = {
        1.71665119f,  -0.35567078f, -0.25336628f, //
        -0.66668435f, 1.61648124f,  0.01576855f,  //
        0.01763986f,  -0.04277061f, 0.94210312f,  //
    };
    uint32_t d60_to_d65 = 1u; // t272+0x5c: 1 in HDR10 PQ mode (sub_1401201e0)
};

// Per-segment usage sideband hooks invoked from Close() / pipeline info lookup without changing vk_translate.cpp.
void begin_translate_use_tracking(const VkDeviceContext* ctx) noexcept;
uint8_t note_translate_segment_created(uint32_t diag_rec_id) noexcept;
void note_translate_pipeline_use(bool is_compute, bool may_read_tlas_or_as, bool may_read_images = true) noexcept;
void note_translate_image_use() noexcept;
void finish_translate_use_tracking() noexcept;

// Camera matrices snapshot captured from a game grcViewport:
//   - On the render thread from TLS->current_viewport ([*(gs:[0x58]) + 0x12b8]):
//       * DL_LIGHTING (0x1415b4b3a) binds phase+0x780 (copied + SetReverseDepth(1) by 0x1404dafd0) across
//         pass 0x3f/0x4b (gfxSr_Denoise -> DlssRrCaptureDesc.camera).
//       * DL_DRAWSCENE_POSTFX (0x1404adbcb) binds phase->viewports[subrender_idx] (copied + SetReverseDepth(1) by
//         0x14200ebb0) across PostFX_Draw -> gfxFsrUpscaler_Dispatch -> ffxDispatch (DlssEvaluateDesc.camera).
//   - Fallback on the update thread from grcViewport::Perspective (0x1451d15d0) via VkDeviceContext::camera_matrices().
struct CameraMatricesSnapshot {
    bool valid = false;
    float world_to_view[16]{};
    float view_to_clip[16]{};
    float
        normalized_jitter[2]{}; // grcViewport+0x708 (baked into ViewToClip[8..9]; stripped for NGX pInViewToClipMatrix)
    bool has_normalized_jitter = false;
    float fov_y_deg = 0.0f;
    float aspect = 0.0f;
    float near_clip = 0.0f;
    float far_clip = 0.0f;
};

struct DlssContextCreateDesc {
    uint64_t ctx_id = 0;
    uint32_t max_render_width = 0;
    uint32_t max_render_height = 0;
    uint32_t output_width = 0;
    uint32_t output_height = 0;
    bool hdr = true;
    bool inverted_depth = true;
    bool low_res_mv = true;
    bool mv_jittered = false;
    bool auto_exposure = true;
};

struct DlssEvaluateDesc {
    uint64_t ctx_id = 0;
    Image* color = nullptr;
    Image* depth = nullptr;
    Image* motion_vectors = nullptr;
    Image* output = nullptr;
    Image* exposure = nullptr; // optional
    Image* reactive = nullptr; // optional FSR/game reactive mask -> BiasCurrentColorMask
    uint32_t render_width = 0;
    uint32_t render_height = 0;
    uint32_t max_render_width = 0;  // 0 defaults to render_width (DRS max without feature rebuild)
    uint32_t max_render_height = 0; // 0 defaults to render_height
    uint32_t output_width = 0;
    uint32_t output_height = 0;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    float mv_scale_x = 1.0f;
    float mv_scale_y = 1.0f;
    float pre_exposure = 1.0f;
    float sharpness = 0.0f;
    float frame_time_delta_ms = 0.0f;
    float camera_near = 0.0f;
    float camera_far = 0.0f;
    float camera_fov_y = 0.0f;
    bool reset = false;
    bool hdr = true;
    bool inverted_depth = true;
    bool low_res_mv = true;
    bool mv_jittered = false;
    bool auto_exposure = true;
    bool enable_sharpening = false;
    bool infinite_depth = false;
    float view_space_to_meters = 1.0f;
    CameraMatricesSnapshot camera{}; // Frame-paired render-thread viewport matrices (TLS->current_viewport at dispatch)
};

// The result of recording one command list: Vulkan primary command buffers (from per-thread frame-recycled command
// pools), the host objects they reference, and what the submit side must reconcile. A recording with work in flight is
// never re-recorded (the list takes another), and a list released while its work is in flight leaves the recording to
// the completion thread.
struct Recording {
    bool compute_family = false; // true when this recording belongs to the dedicated compute queue family
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    // Per-thread frame-recycled command pool chunks this recording drew command buffers from (1 chunk in the common
    // case; released back to the device's pool manager once this recording is abandoned/destroyed and GPU-retired).
    std::vector<std::shared_ptr<CommandPoolChunk>> pool_chunks;
    // Its life in one word, changed only by compare-exchange, so that each thread's decision and its effect are one
    // step: bits 0-15 count submissions not yet retired, bit 16 is set while the list holds it, bits
    // 17-18 say whether its payload is kept, given up by a guest Reset while work is pending (`kAbandoned`), or being
    // released (`kReleasing`). The thread that moves it to kReleasing releases the payload; it is the last to touch
    // the recording, and destroys it if the list let go meanwhile (VkDeviceContext::abandon_recording,
    // release_submission, release_list).
    static constexpr uint32_t kPendingMask = 0xffff, kListHolds = 1u << 16;
    static constexpr uint32_t kAbandoned = 1u << 17, kReleasing = 2u << 17, kStateMask = 3u << 17;
    std::atomic<uint32_t> life{kListHolds};
    // Reusable by its list: nothing pending, and no payload release outstanding from a guest Reset.
    bool idle() const noexcept { return life.load(std::memory_order_acquire) == kListHolds; }
    bool translated = false;
    std::vector<HostObject*> retained; // released when re-recorded or destroyed
    // Persistent NativeBufferViews retained by this recording; released in one batched retirement on reset/destroy.
    std::vector<NativeBufferView*> retained_buffer_views;
    // Retains active RT-pool non-sparse VkBuffers + RtPoolBackings captured at Close() past on_decommit_all()
    // until this recording is reset/destroyed after GPU completion.
    std::shared_ptr<const RtActivePoolSnapshot> pool_buffer_hold;
    // With the breadcrumbs: the operations with card work, in order, an entry for each run of one kind with one
    // pipeline (its cache entry, which lives as long as the device): the first and last operation's numbers in the
    // breadcrumbs' numbering, so a hang report names the shaders of those unfinished.
    struct OpTrace {
        const void* pipeline = nullptr;
        uint32_t first = 0, last = 0;
        uint8_t op = 0;
        // Bit 0: PGO-specialized variant, bit 1: split-span variant, bit 2: native ray-query, bit 3: compute bind point
        uint8_t variant_flags = 0;
        uint8_t root_view_count = 0;
        uint8_t root_table_count = 0;
        uint32_t root_view_offset = 0;
        uint32_t root_table_offset = 0;
        uint32_t root_key = 0;
        uint64_t res_heap_end = 0; // guest VA end of the bound CBV/SRV/UAV heap for safe table-read clamping
    };
    static constexpr uint8_t kOpVarPgoSpec = 1u << 0;
    static constexpr uint8_t kOpVarSplitSpan = 1u << 1;
    static constexpr uint8_t kOpVarNativeRq = 1u << 2;
    static constexpr uint8_t kOpVarCompute = 1u << 3;
    std::vector<OpTrace> op_trace;
    // RTX 30/40 probe (diag.push_history): the push-data bytes each compute dispatch saw, as the translator pushed them
    // in this command buffer. `defined` has a bit per byte written since the command buffer began or its bound state
    // was last forgotten; the other bytes are undefined on the card. Read only by the device-loss report.
    struct PushSnapshot {
        static constexpr uint32_t kBytes = 192;
        uint32_t op = 0;
        uint64_t pso_hash = 0, stage_hash = 0;
        uint8_t bytes[kBytes] = {};
        uint8_t defined[kBytes / 8] = {};
    };
    static constexpr size_t kMaxPushHistory = 4096;
    std::vector<PushSnapshot> push_history;
    uint32_t push_history_dropped = 0;
    // Lightweight deduplicated pipeline entries recorded under GFX_BREADCRUMBS=list (zero GPU markers, reused across
    // resets) so gpu/stall.txt names every shader inside a stalled recording even without per-op tracing.
    static constexpr size_t kMaxListPipelines = 64;
    std::vector<const void*> list_pipelines;
    uint32_t list_pipelines_overflow = 0;
    // Flat per-recording snapshots of bound root views/tables for each OpTrace entry (reused across resets: zero
    // steady-state allocations; read only on cold GPU hang diagnostics).
    std::vector<BoundRootInput> op_root_views;
    std::vector<BoundRootInput> op_root_tables;
    std::vector<Image*> first_use;      // images this recording touches (initialized on the submit side if new)
    std::vector<Image*> written_images; // subset of `first_use` explicitly written by this recording (CPU readbacks)
    bool tracks_written_images = false; // true for Translator-recorded lists; false for synthetic test Recordings
    // In recorded order, for placed images: what the recording does to their contents (stored per segment and replayed
    // at segment admission in submission order by VkDeviceContext::replay_alias_events).
    struct AliasEvent {
        enum Kind : uint8_t { Write, Init, Read, Discard } kind;
        Image* image;
        const char* what;
        Image::AliasRegion region{}; // all-zero => full image (all mips, all layers, full extent)
        uint32_t order = 0;          // per-segment monotonic recording order shared with PoolAccessEvent
    };
    // An unordered-access slot of a table a dispatch was translated with, and the storage index read from it then.
    // The translation decides at Close whether the dispatch names a depth image's storage view; the game may write
    // a table until submission (every range is DESCRIPTORS_VOLATILE, q38), so the slot is read again at admission
    // and a change that would alter the decision stops the run (vk_submit_worker.cpp).
    struct UavSlotRead {
        const uint32_t* word7; // in the game's descriptor heap
        uint32_t index;
    };
    bool per_use_queries = false; // writes GPU timestamps into host VkQueryPool (slot 72 flag 1)
    // Atomic reservation for `per_use_queries` recordings: acquired at Execute admission, cleared strictly AFTER
    // `vkGetQueryPoolResults` completes and BEFORE publishing guest fences so an immediate guest re-execution on
    // fence observation never hits a false duplicate-execution stop while `life` holds completion bookkeeping.
    std::atomic<bool> ts_reserved{false};
    // Run when the recording is reset or destroyed (never while in flight): returns transient upload memory.
    std::vector<std::function<void()>> on_reset;
    // Extra timeline semaphore waits required before this recording executes on its consumer queue (e.g. streamed
    // texture detile_timeline_ dependencies for copies, avoiding synchronous CPU waits on recording/translate threads).
    std::vector<std::pair<VkSemaphore, uint64_t>> extra_sem_waits;
    // Streamed_managed images written by this recording (guest copies into streamed textures; need WAR wait on
    // streamed_detile_read_serial in addition to streamed_detile_serial).
    std::vector<Image*> streamed_written_images;
    // Post-GPU-completion callbacks appended to Retire::callbacks when this recording retires (must not capture `this`
    // because release_submission(rec) runs before Retire::callbacks).
    std::vector<std::function<void()>> on_complete;
    static constexpr uint32_t kTimestampsPerPool = 64;
    std::vector<VkQueryPool> timestamp_pools; // owned; each query is reset inside the recording before its use
    uint32_t timestamps_used = 0;
    // How many timestamps the translation writes: List::Close sets it from its stream, and a translation leaves what it
    // wrote (for a retranslation of the same stream). Exactly that many queries are reset up front, outside rendering;
    // any further query just before its write. Resetting the whole 64-query pool in a list holding one timestamp cost
    // ~1.2 us of card time a list on the RTX 5080 (80 such lists: 533 us, against 436 us with exact resets).
    uint32_t timestamps_reset_hint = 0;
    // Segment splitting (draw-path.md 5.2): 1 segment in the 99% case (`cmd` is segment 0); split only at Slot 74
    // (WaitMemory) or after mid-list Slot 72 flag 0 (Write64BitValueBottomOfPipeX) so cross-queue sync never forms a
    // whole-list cycle.
    struct WaitOp {
        uint64_t cell_va = 0;
        uint64_t datum = 0;
        int32_t sync_cell_idx = -1; // >= 0: gfx_gpu_sync_cells[idx] timeline semaphore
        uint64_t sync_cell_gen = 0; // generation captured at Close (0 = sample current on submit)
    };
    struct SignalOp {
        uint64_t cell_va = 0;
        uint64_t value = 0;
        int32_t sync_cell_idx = -1; // >= 0: gfx_gpu_sync_cells[idx] timeline semaphore; -1: legacy GPU-written buffer
        uint64_t sync_cell_gen = 0; // generation captured at Close
    };
    struct HostDwordWrite {
        uint64_t dst_va = 0;
        uint32_t value = 0;
    };
    struct TimestampWrite {
        VkQueryPool pool = VK_NULL_HANDLE;
        uint32_t query = 0;
        uint64_t dst_va = 0;
    };
    struct FgImage;
    struct DlssRrCommit {
        uint32_t width = 0;
        uint32_t height = 0;
        bool has_hit_dist = false;
        std::shared_ptr<FgImage> images[4]; // pins unpacked RR target images while recording is alive
    };
    struct DlssRrPreTranspCommit {
        VkImage src_image = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        std::shared_ptr<FgImage> target; // pins pre-transp target image while recording is alive
    };
    struct DlssEvalOp {
        DlssEvaluateDesc op{};
        DlssSrEvalParams eval_params{};
        std::shared_ptr<struct FsrContext> fsr;
        Recording* rec = nullptr;
        // Its operation number in `rec`: the submission's evaluation buffer writes it + 1 into `rec`'s breadcrumb
        // after the evaluation (UINT32_MAX: no op trace numbered it).
        uint32_t diag_op_idx = UINT32_MAX;
        uint32_t cur_rw = 0;
        uint32_t cur_rh = 0;
        uint32_t max_rw = 0;
        uint32_t max_rh = 0;
        uint32_t target_w = 0;
        uint32_t target_h = 0;
        bool has_camera_matrices = false;
        float world_to_view[16]{};
        float view_to_clip[16]{};
        std::shared_ptr<FgImage> rr_reactive_mask; // pinned under dlss_mutex_ at Close() for submit-time synth reactive
    };
    struct DlssNrEvalOp {
        Image* source = nullptr;
        VkImageView src_view = VK_NULL_HANDLE;
        DlssHudlessHdrParams hdr{};
        D3D12Rect src_rect{};
        uint32_t width = 0;
        uint32_t height = 0;
        bool is_hdr = false;
        bool is_srgb_format = false;
        std::shared_ptr<FgImage> work_sdr;
        std::shared_ptr<FgImage> work_ratio;
    };
    // What a segment's own command buffer (`cmd`) gives the card, set when the segment's recording ends: one bit per
    // class of GPU-visible command. Binds, dynamic state and frame-profile stamps are not counted: a segment with no
    // bit (a list of state setters, a list whose only wait split it) has nothing the card must run, and is not
    // submitted (`cb_skip`).
    static constexpr uint8_t kSegCbWork = 1u, kSegCbBarrier = 2u, kSegCbMarker = 4u, kSegCbTimestamp = 8u,
                             kSegCbQuery = 16u, kSegCbOther = 32u;
    struct Segment {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        std::vector<WaitOp> waits;
        std::vector<SignalOp> signals;
        std::vector<AliasEvent> alias_events;
        std::vector<UavSlotRead> uav_reads;
        std::vector<std::pair<uint64_t, uint64_t>> card_writes;
        size_t stream_end = 0;
        bool host_writes = false;
        uint64_t vk_serial = 0; // of the batch it last went to the card in: what its rows in the frame profile name
        std::vector<FaultHistory::DeviceUse> buffer_uses; // populated only when detailed fault tracing is enabled
        uint32_t diag_rec_id = 0;                         // owning recording id for per-segment last-use stamping
        bool compute_family = false;
        // M-b Phase 2a (perf-frametime gate 73): an offload segment (a planned compute-only pass, compute family,
        // forked onto the M-b queue) / the first segment queue 0 joins pending offloads before
        bool mb_offload = false;
        bool mb_join = false;
        // Native RT ops admitted in queue submission order immediately after `cmd`. They are not recorded at the call
        // (DESIGN.md §4) because RtManager's guest-VA -> AS maps, the BLAS snapshot a TLAS's instance patch reads,
        // overlap eviction and TLAS slot writes change in submission order, which Close() order does not follow
        // (lists close in parallel and out of order), and because transient/pin leases retire on the execution's
        // ticket, which a list executed again gets anew. Moving them needs AS objects owned per guest AS allocation
        // with stable addresses (no per-build map), not a different place to call admit_ops.
        std::vector<RtOpPayload> rt_ops;
        // DLSS-RR capture commits & DLSS SR/RR evaluations prepared at Close() and committed/recorded in strict GPU
        // submission order on gfx_submit (assemble_batch_commands_and_waits_locked). Evaluations are not recorded at
        // the call: whether RR runs, its G-buffer/pre-transparency inputs, the history resets and NR's depth/MV
        // guidance all come from other lists' captures committed in submission order, and CL_PostFX can close before
        // CL_Deferred (test_ngx_dlss_host_rr_e2e `dlss_rr_out_of_order_close_submit_order`).
        std::vector<DlssRrCommit> dlss_rr_commits;
        std::vector<DlssRrPreTranspCommit> dlss_rr_pre_transp_commits;
        std::vector<DlssEvalOp> dlss_evals;
        std::vector<DlssNrEvalOp> dlss_nr_evals;
        bool has_dlss_hudless = false;
        // Conservative per-segment consumer flags resolved once at admission from Close()-time pipeline metadata.
        // Hand-crafted or unknown segments default to true so no cross-queue dependency is ever elided unsafely.
        bool may_read_tlas_or_as = true;
        bool may_read_images = true;
        bool may_access_buffers = true; // true for shaders, buffer copies, RT ops, queries, or opaque/hand-built segs
        bool has_unknown_image_write = false; // unbounded/bindless/opaque GPU write that may touch any image
        bool use_meta_resolved = false;
        uint8_t seg_track_init = note_translate_segment_created(diag_rec_id);
        // S2/S4: Non-volatile direct image references recorded in THIS segment (for per-segment pending writer
        // tracking; volatile UAV slots are matched live via `uav_reads` instead).
        std::vector<Image*> direct_images;
        // Checking-mode-only pooled-target read-after-peer-overwrite events (zero entries in production runs).
        struct PoolDescSlot {
            const uint32_t* slot_base = nullptr; // 32-byte descriptor slot (words[0..7]) in shader-visible heap
            uint32_t byte_offset = 0;            // byte offset from root-table base (for hazard diagnostics)
            uint16_t param = 0xFFFFu;            // root-signature parameter index (0xFFFF: unknown)
            uint8_t kind = 0;                    // 0=ImageSrv (word[0]), 1=ImageUav (word[7]/V#), 2=BufferUav (V# BDA)
            uint8_t is_dynamic = 0;              // 1: part of a dynamic/bindless range (may contain free-list slots)
        };
        struct PoolAccessEvent {
            enum class Kind : uint8_t {
                Read = 0,
                WriteInit = 1,
                Discard = 2,
                DescriptorScan = 3,
                BufferWrite = 4,
            };
            Kind kind = Kind::Read;
            bool is_compute = false;
            uint32_t order = 0; // per-segment monotonic recording order shared with AliasEvent
            uint16_t pass_id = 0xFFFF;
            Image* image = nullptr;
            std::shared_ptr<RtPoolBacking> buf_backing;
            uint64_t buf_offset = 0;
            uint64_t buf_bytes = 0;
            uint64_t buf_guest_va = 0;
            uint32_t desc_offset = 0;
            uint32_t desc_count = 0;
            const char* op = "";
            std::string pso_identity; // checking-mode-only shader identity for DescriptorScan hazards
        };
        std::vector<PoolDescSlot> pool_desc_slots;
        std::vector<PoolAccessEvent> pool_access_events;
        // Checking-mode-only FrameArena Range E suffix buffer binds (zero entries when off).
        struct FrameSuffixRead {
            uint64_t va = 0;
            uint64_t bytes = 0;
            const char* op = "";
            std::string pso;
            const char* stage = "-";
        };
        std::vector<FrameSuffixRead> frame_suffix_reads;
        // Targeted memory watchpoint (GFX_MEM_WATCH) recorded bindings (zero entries when GFX_MEM_WATCH is unset).
        struct MemWatchBind {
            uint64_t va = 0;
            uint64_t bytes = 0;
            const char* op = "";
            std::string pso;
            bool is_write = false;
        };
        std::vector<MemWatchBind> mem_watch_binds;
        // Checking-mode-only bitmask of single-slot FrameArena rings (Pools 1..5, Sub390 Pool 6 VB/IB) accessed by
        // this segment (populated independently of the 64-entry suffix parity cap so Execute queues every ring reader
        // before vkQueueSubmit2).
        uint32_t frame_suffix_ring_mask = 0;
        // Checking-mode-only non-ring fixed-region Range E suffix VA spans read by this segment (resolved & pinned
        // atomically under lock at Execute so table indices never recycle between recording and Execute).
        std::vector<memory::FrameFixedSpan> frame_suffix_fixed_spans;
        // Checking-mode-only sorted disjoint Slot 2 guest VA intervals accessed by this segment (empty when --checking
        // is off).
        std::vector<memory::Slot2Interval> slot2_accesses;
        // Hand-built segments (tests, synthetic submissions) count as carrying unknown commands, so they are submitted.
        uint8_t cb_content = kSegCbOther;
        // `cmd` is left out of the batch's vkQueueSubmit2: it carries nothing GPU-visible (cb_content 0), or only a
        // trailing dependency (each later segment orders itself after all earlier work at its own entry; disabled by
        // GFX_CONSERVATIVE_BARRIERS=1). Set with `cb_content`; the frame profile skips the rows of a skipped buffer.
        bool cb_skip = false;
        // A left-out first segment: its recording's breadcrumb slot, which the submission resets to 0 from the CPU
        // (the buffer that would have reset it on the card does not run). UINT32_MAX otherwise.
        uint32_t crumb_reset_slot = UINT32_MAX;
        // Per-segment attribution metadata populated strictly when GFX_NVPERF=range is active (null when off).
        std::shared_ptr<NvPerfRangeMeta> nvperf_meta;
        // Z-ROP embeds these non-FrameArena GPU addresses in its push data.
        struct ZropConstantBuffer {
            uint64_t address;
            uint64_t bytes;
            uint64_t unmap_seq;
            uint32_t mapping_gen;
        };
        std::vector<ZropConstantBuffer> zrop_constant_buffers;
        // Host-only retirement writes (slot 71 uncached-block markers & slot 72 flag 1 timestamps), populated at
        // Close and stored into ordinary host memory by gfx_completion strictly before fences publish.
        std::vector<HostDwordWrite> host_dword_writes;
        std::vector<TimestampWrite> timestamp_writes;
        // Per-segment hoisted query-pool resets (occlusion & timestamp queries first used in this segment), executed
        // in a pre-segment command buffer right before `cmd` so dynamic rendering never breaks for vkCmdResetQueryPool.
        struct QueryReset {
            VkQueryPool pool = VK_NULL_HANDLE;
            uint32_t first = 0;
            uint32_t count = 0;
        };
        std::vector<QueryReset> query_resets;
        // Ordered RT-pool UNDEFINED -> GENERAL transitions ACTUALLY emitted into this segment's command buffer.
        // Drives submit-time alias ownership, initialization state, peer-queue waits, and frontier publication
        // strictly in segment admission order.
        struct EmittedPoolHandoff {
            Image* img = nullptr;
            bool full_image = false;
        };
        std::vector<EmittedPoolHandoff> emitted_pool_handoffs;
        // Ordered tiled-lighting depth-twin lifecycle events (#24560 seed, #24561 patch, direct depth write
        // invalidation, and in-band alias handoff peer invalidation) replayed strictly in GPU submission order.
        struct TwinDepthEvent {
            enum class Kind : uint8_t { Seed24560, Patch24561, Invalidate, AliasHandoff };
            Image* depth = nullptr;          // retained in Recording::retained (target or handed-off alias peer)
            const void* pso_entry = nullptr; // device-lifetime pipeline entry (for Patch24561 loud stop)
            uint64_t prog_hash = 0;
            Kind kind = Kind::Invalidate;
        };
        std::vector<TwinDepthEvent> twin_depth_events;
        // 256-bit mask of game render pass IDs observed during GPU work in this segment. Defaults to
        // `has_unknown_pass = true` for synthetic/hand-built test segments; Translator clears it on segment creation
        // and sets it back to true whenever any work op runs with an unset/out-of-range pass ID (>= 256).
        uint64_t pass_mask[4]{};
        bool has_unknown_pass = true;
        // Split geometry (perf-frametime): a prologue submitted right before `cmd` (same family): the stretch's
        // compaction, phase-1 compute and the compute -> mesh barrier, recorded while `cmd`'s render pass replays.
        VkCommandBuffer pre_cmd = VK_NULL_HANDLE;
        // Async split (gate 28): `pre_cmd` is a compute-family buffer the submitter runs on the compute queue, forked
        // right after the segment carrying fork id `pre_fork_id` (the culling's, split_fork_id) and joined before
        // `cmd`; with that segment not in the batch, it runs in line as an other-family run instead.
        bool pre_async = false;
        uint32_t pre_fork_id = 0;
        uint32_t split_fork_id = 0; // this segment ends right after a learned culling dispatch (0: not)
    };
    std::vector<Segment> segments;
    // List slot 62 & raw-backing `gfxTextureReadback_Copy` texture readbacks recorded in this list: GPU copies into
    // `rb.staging`, and completion runs `finish_retile_into` on the CPU strictly before publishing fences (staging is
    // freed on reset/destroy). When `handoff` is non-null, completion writes directly into the host-owned cached CPU
    // buffer without a guest-memory write bracket and signals `handoff->mark_complete(handoff_gen)`.
    struct RetileOp {
        RetileReadback rb;
        uint64_t dst_va = 0;
        uint64_t dst_bytes = 0;
        uint64_t src_offset = 0;
        bool host_write_bracket = true;
        std::shared_ptr<textures::TextureReadbackBuffer> handoff;
        uint64_t handoff_gen = 0;
    };
    std::vector<RetileOp> retiles;
    // G-4c.1: CopyBackLease handles recorded in this list (`CmdOp::CopyBack`). On each submission `mark_submitted()` is
    // called; on GPU completion `pre_fence_callbacks` calls `complete_to_host()` strictly before fences become visible;
    // on reset/destroy (including abandoned unsubmitted recordings) the vector is cleared without calling
    // `complete_to_host()`.
    std::vector<std::shared_ptr<memory::CopyBackLease>> copy_backs;
    // gate 79 (GFX_P3_HOLE): this list's ClearDepthStencilView calls on, and depth-attachment writes to, the P3 depth
    // image (the DLSS depth input; g_p3_depth_image)
    struct P3DsvClear {
        uint8_t flags = 0;
        uint8_t stencil = 0;
        uint16_t nrects = 0;
        float depth = 0.0f;
        uint16_t base_mip = 0, mip_count = 0, base_layer = 0, layer_count = 0;
    };
    // gate 79 (p3h7): recorded for every list, whatever image: render targets drawn into or cleared, depth-stencil
    // attachments bound writable, and ClearDepthStencilView calls (with their image)
    std::vector<uint64_t> p3_rt_images, p3_ds_written;
    std::vector<std::pair<uint64_t, P3DsvClear>> p3_dsv_clears;
    static void p3_note(std::vector<uint64_t>& v, uint64_t img) {
        if (!img || (!v.empty() && v.back() == UINT64_MAX))
            return;
        if (v.size() >= 64) { // overflow: from here on, any image (UINT64_MAX matches everything in the P3 checks)
            v.push_back(UINT64_MAX);
            return;
        }
        for (uint64_t x : v)
            if (x == img)
                return;
        v.push_back(img);
    }
    // DLSS-FG HUD-less captures recorded into this list at Close() time; validated against writer frontiers and
    // committed into `fg_hudless_valid_` at submit time (vk_submit_batch.cpp) in strict GPU submission order so
    // parallel subrender Close() ordering never races with preceding PostFX submissions or PresentX.
    // Host-owned image backing DLSS-FG / DLSS-RR capture & backbuffer surfaces (moved here so
    // Recording::DlssHudlessCapture can retain the exact FgImage handle recorded at Close() until both the Recording
    // and its consuming Present retire).
    struct FgImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageAspectFlags barrier_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t width = 0;
        uint32_t height = 0;
        bool read_write = false;

        DlssImageResource as_dlss_resource() const noexcept {
            return make_dlss_image_resource(image, view, format, width, height, read_write, aspect, barrier_aspect);
        }
    };
    struct DlssHudlessCapture {
        Image* source = nullptr;         // lifetime kept by `retained` (added by `use_image`)
        std::shared_ptr<FgImage> target; // exact fg_hudless image written by this recording (safe across resize)
        D3D12Rect src_rect{};
        bool written_in_list = false;
        bool is_hdr = false;
    };
    std::vector<DlssHudlessCapture> dlss_hudless_captures;
    // Opt-in per-draw/dispatch GPU timestamps (channel gpu_op; empty when off).
    struct ProfileOp {
        uint8_t kind = 0; // 1=Dispatch, 2=Draw, 3=DrawIndexed, 4=MeshIndirect, then the kProfile kinds below
        uint8_t rtv_count = 0;
        uint8_t has_dsv = 0;
        uint8_t is_mesh = 0;
        uint32_t dim0 = 0, dim1 = 0, dim2 = 0;
        uint32_t wg0 = 0, wg1 = 0, wg2 = 0;
        uint32_t rt_w = 0, rt_h = 0;
        uint64_t pso_hash = 0;
        uint64_t stage_hash[3] = {};
        uint32_t ts_begin = 0, ts_end = 0;
        uint32_t args_row = UINT32_MAX; // an indirect dispatch: its row of `profile_args`
        uint16_t pass_id = 0xFFFF;      // game render pass id (0xFFFF: unknown/unset)
    };
    // Rows around what the four kinds above do not time; `dim0` (low) and `dim1` (high) hold an amount: dispatches
    // or draws, bytes or texels copied, texels cleared, the segment of a list.
    static constexpr uint8_t kProfileDispatchIndirect = 5, kProfileDrawIndirect = 6, kProfileCopy = 7,
                             kProfileTwinCopy = 8, kProfileClear = 9, kProfileList = 10, kProfileShaderRun = 11,
                             kProfileBarrier = 12, kProfileDetile = 13, kProfileRtBlasBuild = 14,
                             kProfileRtTlasBuild = 15, kProfileRtAsCopy = 16, kProfileRtTlasPublish = 17,
                             kProfileFixup = 18, kProfileDlss = 19;
    uint32_t initial_render_pass_id =
        UINT32_MAX; // game render pass id active at list reset/first op (UINT32_MAX: none)
    static constexpr uint32_t kProfileTsPerPool = 4096;
    std::vector<VkQueryPool> profile_ts_pools;
    uint32_t profile_ts_used = 0;
    bool requires_readback = false;
    std::atomic<uint32_t> readback_inflight{0}; // executions with a pending CPU readback
    uint64_t profile_frame = UINT64_MAX;
    // frame_number() when the game closed the list. It is executed in a later frame (or the same): the game closes
    // lists in bursts out of step with its presents, while executes and presents reach us in its order.
    uint64_t closed_frame = UINT64_MAX;
    // Per-closed-generation execution tracking (updated on DirectRecorder::finish() / Close() and execute()):
    // separates first execution of a closed recording from legal repeat replay (e.g. bootstrap list 0x142482660).
    uint64_t close_generation = 0;
    uint64_t closed_exec_count = 0;
    std::vector<ProfileOp> profile_ops;
    // The group counts the card read for each indirect dispatch of a profiled frame: three dwords copied out of the
    // argument buffer beside the dispatch (an earlier program writes them, so only the card has them). They are the
    // row's wg0..wg2: how much work the dispatch was given, which its time alone does not say.
    static constexpr uint32_t kProfileArgsRows = 2048;
    VkBuffer profile_args = VK_NULL_HANDLE; // made at the first indirect dispatch of a profiled frame
    VkDeviceMemory profile_args_memory = VK_NULL_HANDLE;
    const uint32_t* profile_args_map = nullptr;
    uint32_t profile_args_used = 0;
    std::unique_ptr<FrameCaptureRecording> capture;
    // Checking-mode render sanity sentinel DLSS input capture slot (`UINT32_MAX`: none; released in reset_recording).
    uint32_t sanity_dlss_slot = UINT32_MAX;
    uint32_t diag_rec_id = 0; // monotonic recording id for NV checkpoint attribution
    std::shared_ptr<census::RecCensus> census; // perf-frametime gate 67: access census of this recording (GFX_CENSUS)
    uint32_t breadcrumb_slot =
        UINT32_MAX;             // its slot in the device's breadcrumbs (VkDeviceContext::take_breadcrumb_slot)
    bool has_witnesses = false; // true when DescriptorHeapStore holds submit-time witnesses for this recording
};

// ---------------------------------------------------------------- fences (ID3D12Fence)
// The completion word the game polls: fence slot 12 returns its address and the game MONITORX/MWAITX-waits on it
// (0x144fb0aec..0x144fb0c00); fence slot 8 reads it. It lives in game memory: CreateFence allocates it through
// XMemAlloc with allocator 0x80 and memory type 0x140000000, which the game's hook 0x1458865b0 (pushed around
// device slot 36 at 0x141d0b2c7) serves from the uncached block. Written only by the completion thread, once the
// queue work that preceded the Signal has completed; UINT64_MAX after device loss.
using FenceWord = std::atomic<uint64_t>;
static_assert(sizeof(FenceWord) == 8 && FenceWord::is_always_lock_free);

// Lifetime-owned fence handle carried by queued, parked, in-flight, and pre-fence signal ops (A11).
// `word` is cleared under retire_mutex_ in unregister_fence() before the XMem allocation is freed, so an async signal
// that outlives COM Release never writes freed memory or corrupts a new fence that reused the same XMem address.
struct FenceState {
    FenceWord* word = nullptr;
};

// ---------------------------------------------------------------- the device
struct PresentRequest {
    Image* source = nullptr;
    D3D12Rect src_rect{};
    float dst_rect[4] = {0, 0, 1, 1};
    uint32_t color_space = 0; // D3D12XboxPresentPlaneParams::color_space (0 = SDR, 0xc = HDR10 ST.2084 PQ)
    bool capture_readback = false;
    // PresentX's second plane, the interface (interface_plane_draw.h): laid over the picture by its alpha, or null.
    // Its values are sRGB, its colours weighted by its alpha.
    Image* interface_plane = nullptr;
    D3D12Rect interface_src_rect{};
    float interface_dst_rect[4] = {0, 0, 1, 1};
    uint32_t interface_color_space = 0;
};

// Live pre-aliasing/pre-UI captures for DLSS 4 Ray Reconstruction & Frame Generation:
// - RrGbufferAndHitDist (pass 0x4b): G-buffer + specular hit distance unpack before RT-pool aliasing at 0x4c/0x4d.
// - FgHudless (pass 0xb2): post-tonemap / pre-HUD display buffer capture for DLSSG.HUDLess (SDR blit or HDR ACES+PQ).
// - RrPreTransparency (pass 0x58): opaque-only HDR scene color before water/glass/particles for
//   DLSSD.ColorBeforeTransparency.
struct DlssRrCaptureDesc {
    enum class Kind : uint8_t {
        RrGbufferAndHitDist = 0,
        FgHudless = 1,
        RrPreTransparency = 2,
        NrEvaluate = 3,
    };
    Kind kind = Kind::RrGbufferAndHitDist;
    Image* gbuf0_albedo = nullptr;       // *0x149188b40 (MRT0: rgb albedo SRGB, a 5-bit materialId)
    Image* gbuf1_normal_rough = nullptr; // *0x149188b48 (MRT1: x 1-roughness, yzw 24-bit octahedral normal)
    Image* gbuf2_specular = nullptr;     // *0x149188b50 (MRT2: rgb sqrt(1 - sqrt(1 - f0)))
    Image* depth = nullptr;              // *0x147665bc0 (gfx_depth_copy_source_rt, D32S8 inverted hardware depth)
    Image* specular_hit_dist = nullptr;  // *0x14876e2d0 (optional R32F sr_tracing hit distance)
    Image* source = nullptr;             // FgHudless (*0x14a9439a8[idx] or *0x147665c98) or RrPreTransparency
    DlssHudlessHdrParams hdr{};          // FgHudless HDR intermediate ACES+PQ conversion parameters
    CameraMatricesSnapshot
        camera{}; // Frame-paired render-thread viewport matrices (TLS->current_viewport at pass 0x4b)
    // Half-res sr_tracing ray-origin selection seed (b17[+0x200..+0x204], derived from *0x14876e1f0 % 4 in
    // gfxSr_PrepareOpaque 0x14358ed29 and hashed identically in #24418 / #24455).
    uint8_t sr_ray_seed_x = 0;
    uint8_t sr_ray_seed_y = 0;
    bool has_sr_ray_seed = false;
};

struct PresentedImageReadback {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba8;
};

// Per-barrier guest census recorded during direct command-list recording.
struct BarrierCensus {
    uint64_t legacy_uav_null = 0;
    uint64_t legacy_uav_buffer = 0;
    uint64_t legacy_uav_image = 0;
    uint64_t legacy_uav_other = 0;
    uint64_t legacy_transition_buffer = 0;
    uint64_t legacy_transition_image = 0;
    uint64_t legacy_aliasing = 0;
    uint64_t enhanced_global = 0;
    uint64_t enhanced_buffer = 0;
    uint64_t enhanced_texture = 0;
    uint64_t buffer_span_resolved = 0;
    uint64_t buffer_span_unresolved = 0;
    // Stage 3E-1: enhanced buffer barrier span resolution & indirect-consumer disjoint-span proof counters.
    uint64_t enh_buf_span_resolved = 0;
    uint64_t enh_ind_elided = 0;
    uint64_t enh_ind_fb_global = 0;  // global / split / aliasing / generic barrier forced DRAW_INDIRECT
    uint64_t enh_ind_fb_unknown = 0; // unresolved/unknown barrier or indirect arg/count range or span overflow
    uint64_t enh_ind_fb_overlap = 0; // resolved enhanced buffer span overlapped indirect arg or count buffer
    uint64_t enh_ind_fb_access = 0;  // sync_after/access_after matched INDIRECT_ARGUMENT or COMMON+indirect
    // Wave I-2: per-cause full ALL_COMMANDS barrier breakdown + narrowed alias handoff count.
    uint64_t full_alias_discard = 0;   // full barriers forced by LegacyAliasing (0 for narrowed EnhancedTexture)
    uint64_t full_unclass = 0;         // full barriers forced by unclassified producer (work_since_barrier_ && !src)
    uint64_t full_global = 0;          // full barriers forced by global sync / RtOp / DLSS / capture / unknown / off
    uint64_t full_close = 0;           // full barriers forced by trailing barrier at Close() / split_segment()
    uint64_t alias_handoff_narrow = 0; // narrowed DISCARD / aliased LAYOUT_UNDEFINED image handoff barriers
    // Compute UAV / enhanced barrier elision & deferral counters.
    uint64_t uav_barriers_total = 0;        // compute-domain / trailing-close barrier flush candidates evaluated
    uint64_t uav_barriers_elided = 0;       // barriers eliminated (coalesced after deferral, dead, or Close-elided)
    uint64_t uav_barriers_deferred = 0;     // compute barriers deferred across at least one provably disjoint dispatch
    uint64_t uav_barriers_close_elided = 0; // trailing segment-end Close/split barriers elided (covered by seg_entry)
    // Mid-list UAV barrier deferral rejection-reason breakdown (mutually exclusive per non-deferred candidate).
    uint64_t uav_rej_state = 0; // non-pure-CS state or non-deferrable barrier kind (global/legacy/alias/indirect-war)
    uint64_t uav_rej_unk = 0;   // prior unbarriered compute dispatch in segment had unknown accesses
    uint64_t uav_rej_ovf = 0;   // pb_uav_overflow_, merge overflow, or slot/range/image set capacity exceeded
    uint64_t uav_rej_unb = 0;   // unbounded table UAV, non-register launch, table_form, or incompatible layouts
    uint64_t uav_rej_dir = 0;   // directly-indexed heap with unknown FSSM or dynamic ResourceDescriptorHeap UAV
    uint64_t uav_rej_gs = 0;    // unproven global_store (all_addresses_from_descriptors==false or no UAV param)
    uint64_t uav_rej_nonrc = 0; // mutable non-Range-C descriptor table slot
    uint64_t uav_rej_buf = 0;   // unsafe/unresolved buffer or indirect arg range (VideoOnly/RT-pool/alias/raw V#)
    uint64_t uav_rej_img = 0; // unsafe/unresolved T# image slot (twin, non-pooled alias, replaced/rebind, streamed UAV)
    uint64_t uav_rej_conflict = 0; // provably overlapping RAW/WAW/WAR data dependency (or dynamic SRV vs prior write)
};

struct SubmitStats {
    uint64_t submissions = 0;
    uint64_t command_buffers = 0; // in them: recordings' segments, fix-up buffers, the closing host-read dependency
    uint64_t fixup_buffers = 0;
    uint64_t retired = 0;
    uint64_t presents = 0;
    uint64_t fg_real_frames = 0;               // real frames presented with DLSS FG active
    uint64_t fg_generated_frames = 0;          // intermediate frames generated and presented by DLSS FG/MFG
    uint64_t fg_skipped_frames = 0;            // non-3D/menu/video frames presented at 1x while DLSS FG is active
    uint64_t texture_refreshes = 0;            // images over game memory detiled and uploaded
    uint64_t gpu_detiles = 0;                  // of them, by the GPU detile (streamed textures, video-only memory)
    uint64_t gpu_detile_bytes = 0;             // their tiled bytes
    uint64_t detile_restored_for_redetile = 0; // released frames brought back before a stale arena texture's detile
    uint64_t lists_by_close_lag[4] = {};       // lists executed 0, 1, 2, 3 or more frames after the one they closed in
    uint64_t first_exec_by_close_lag[4] = {};  // first execute of a closed generation, by close lag 0, 1, 2, >=3
    uint64_t repeat_replay_by_close_lag[4] = {}; // repeat replay of an already-executed generation, by close lag
    uint64_t first_exec_late_lists = 0;          // first execute with close_age >= 3 frames (true submission delay)
    uint64_t repeat_replay_lists = 0;            // repeat replay with close_age >= 3 frames (e.g. bootstrap list)
    uint64_t first_exec_late_max_lag = 0;
    uint32_t first_exec_late_max_rec_id = 0;
    uint64_t first_exec_late_max_gen = 0;
    uint32_t first_exec_late_max_lane = 0;
    uint64_t top_replayed_count = 0; // repeat replay executions (excluding first) of most-replayed generation
    uint64_t top_replayed_max_lag = 0;
    uint32_t top_replayed_rec_id = 0;
    uint64_t top_replayed_gen = 0;
    uint32_t top_replayed_lane = 0;
    uint64_t top_replayed_closed_frame = UINT64_MAX;
    uint64_t detile_released_frames = 0; // 64 KiB frames of streamed textures' tiled bytes released from video memory
    uint64_t detile_kept_shared_frames =
        0;                         // whole 64 KiB frames kept because they share a page with a non-resident mip
    uint64_t retile_readbacks = 0; // list slot 62 texture readbacks re-tiled into CPU memory on completion
    // Maps of textures the card writes (ID3D12Resource::Map): how many, how many found the texture written and
    // read it back, and the time the calls waited for the card
    uint64_t texture_maps = 0, texture_map_readbacks = 0, texture_map_wait_ns = 0;
    uint64_t texture_map_waits = 0;         // Maps that waited for the card (a texture's first)
    uint64_t texture_map_narrow_skip = 0;   // first Maps that skipped both worker drain and GPU queue waits
    uint64_t texture_map_narrow_wait = 0;   // first Maps that waited only on targeted writer ticket/serial
    uint64_t texture_map_fallback_full = 0; // first Maps that fell back to full drain / unknown-writer wait
    uint64_t tex_staging_allocs = 0;        // new Vulkan slab allocations for CPU-written texture refreshes
    uint64_t tex_staging_reuses = 0; // CPU-written texture refreshes served from pooled slabs (0 vkAllocateMemory)
    // Streamed textures from storage's fill of their bytes to the completion of the submission that detiled them (its
    // lists, after the detile, are the first that can sample them): how many, the sum and the largest, nanoseconds.
    struct FillToSampledBucket {
        uint64_t n = 0, sum_ns = 0, max_ns = 0;
    };
    uint64_t fill_to_sampled_n = 0, fill_to_sampled_sum_ns = 0, fill_to_sampled_max_ns = 0;
    // Breakdown by Image::DetileCause (0=unknown, 1=initial, 2=in-place, 3=redetile) and phase (fill->mark,
    // mark->submit, submit->done).
    FillToSampledBucket fill_to_sampled_by_cause[4]{};
    uint64_t fill_to_mark_n = 0, fill_to_mark_sum_ns = 0, fill_to_mark_max_ns = 0, mark_before_fill_n = 0;
    uint64_t mark_to_submit_n = 0, mark_to_submit_sum_ns = 0, mark_to_submit_max_ns = 0;
    uint64_t submit_to_done_n = 0, submit_to_done_sum_ns = 0, submit_to_done_max_ns = 0;
    uint64_t gpu_detiles_by_cause[4] = {};
    uint64_t gpu_detiles_over_freed = 0;
    uint64_t gpu_detiles_partial_mip = 0; // redetiles that detiled a strict subset of resident mips (M7)
    uint64_t unmap_empty_skipped = 0; // guest-backed texture Unmap calls with an explicit empty written range skipped
    uint64_t unmap_narrow_scoped = 0; // guest-backed texture Unmap calls scoped to a narrower written byte/mip range
    uint64_t fixup_rebind_batches = 0, fixup_rebinds_total = 0, fixup_rebinds_max = 0, fixup_rebinds_coalesced = 0;
    uint64_t fixup_rebind_dedup_probes = 0; // O(N) rebind-dedup table probes in record_fixup_cb_locked
    uint64_t image_initialisations = 0;     // UNDEFINED -> GENERAL transitions made at submission (one per image)
    uint64_t aliased_init_barriers = 0;    // first-use UNDEFINED -> GENERAL transitions with aliased-backing memory dep
    uint64_t rt_reader_waits = 0;          // cross-queue reader-before-write waits before RtTlasTable pointer updates
    uint64_t rt_consumer_waits_elided = 0; // cross-queue peer RT-publish waits skipped for non-RT batches
    uint64_t tlas_pub_waits_elided =
        0; // peer waits skipped on TLAS publish / in-place AS update (no unwaited RT reader)
    uint64_t fixup_async_waits_elided = 0;    // q0 fixup async-peer waits skipped (already waited or no image reader)
    uint64_t completed_cell_waits_elided = 0; // Slot-74 waits skipped (already GPU-visible and completed)
    uint64_t mem_waits_total = 0;             // memory-timeline waits considered across queue submissions
    uint64_t mem_waits_elided = 0;            // memory-timeline waits elided (dominated by prior wait on same VkQueue)
    // Real-run counters for world-load profiling (read out by host/app):
    uint64_t lists_closed = 0;
    uint64_t lists_closed_empty = 0;
    uint64_t draws = 0;
    uint64_t dispatches = 0;
    uint64_t barriers_emitted = 0;
    uint64_t compute_barriers = 0;                                      // of them, in the form between dispatches
    uint64_t compute_barriers_after_one = 0, compute_draw_switches = 0; // as TranslateStats
    uint64_t segment_splits = 0;
    uint64_t compute_binds = 0;
    uint64_t queue_submissions[5] = {}; // per logical lane: [0] direct/copy, [1..4] async compute 0..3
    uint64_t slot74_waits = 0;
    uint64_t slot74_cross_queue_waits = 0;
    uint64_t slot74_parks = 0;
    uint64_t sync_cell_signals = 0;
    uint64_t sync_cell_signals_deduped = 0;
    uint64_t sync_cell_waits = 0;
    uint64_t in_batch_sync_cell_waits = 0;
    uint64_t slot74_fallback_waits = 0;
    uint64_t slot72_fallback_qword_writes = 0;
    uint64_t slot71_fallback_dword_writes = 0;
    uint64_t frame_flag_publishes = 0;
    uint64_t frame_flag_waits = 0;
    uint64_t retired_timestamps = 0;
    uint64_t retired_cell_stores = 0;
    uint64_t frame_fence_peer_checks = 0;
    uint64_t frame_fence_peer_inflight = 0;
    // How long lanes stayed parked on a wait for a cell no GPU writer is known for (one the CPU writes): from the
    // lane's park to its last parked item leaving; summed, and the longest (run 453: a present drained lane 0 957 ms).
    uint64_t slot74_park_ns = 0, slot74_park_longest_ns = 0;
    uint64_t fixup_cross_queue_waits = 0;
    // Async-queue batches that read no image and so skipped q0's latest image fixup.
    uint64_t fixup_cross_queue_waits_elided = 0;
    // Segment command buffers left out of submissions (Recording::Segment::cb_skip), by what they carried: nothing
    // GPU-visible, or a trailing dependency alone.
    uint64_t segment_cbs_elided_empty = 0, segment_cbs_elided_barrier = 0;
    // Segment command buffers submitted whose only GPU-visible content was one class: a dependency, a marker write
    // (slot 71/72 flag 0), a game timestamp, a query op. What a further coalescing of tiny lists would act on.
    uint64_t segment_cbs_barrier_only = 0, segment_cbs_marker_only = 0, segment_cbs_timestamp_only = 0,
             segment_cbs_query_only = 0;
    uint64_t fixup_async_reader_waits = 0, fixup_async_wait_batches = 0, fixup_exclusive_wait_free_batches = 0;
    // Batches ended right after a segment writing a guest marker (slot 71/72 flag 0) so its waiter wakes early;
    // marker segments the batch went on past because no other lane waited on the cell, waits a marker earlier in the
    // same batch satisfied, and how many of those marker decisions had to scan the submission queue because another
    // queue had queued work with a Slot-74 wait.
    uint64_t marker_splits = 0, merged_unwaited_markers = 0, in_batch_marker_waits = 0, marker_queue_scans = 0;
    // Consecutive ready same-lane Execute ops merged into one batch/Retire/VkSubmitInfo2 on single-queue runs.
    uint64_t coalesced_executes = 0;
    // Frame-profile timestamp queries reset per submission (exactly the queries each profiled recording writes).
    uint64_t profile_query_resets = 0;
    uint64_t fixup_calls = 0, main_calls = 0, merged_calls = 0, present_calls = 0;
    uint64_t texture_first_maps = 0, texture_first_map_ns = 0;
    uint64_t retire_wake_signals = 0;
    uint64_t max_submit_queue_depth = 0;
    uint64_t flush_total_ns = 0;
    uint64_t flush_max_ns = 0;
    uint64_t after_flush_total_ns = 0; // from the end of the memory flush to the submission made (the worker's rest)
    uint64_t flushes_without_scan = 0; // flushes whose submission a scan for CPU writes already covered
    uint64_t scan_submissions = 0;     // submissions that ran a CPU-write scan
    uint64_t scan_by_lane[5] = {};     // scanning submissions per logical lane [0..4]
    // Per-submission scan trigger bitmask: bit 0 = fresh (scans_started <= scans_at_enqueue),
    // bit 1 = resolved_cpu_waits > 0. Index 0 is skipped (flushes_without_scan).
    uint64_t scan_by_reason[8] = {};
    uint64_t scan_wait_gpu_only = 0;      // scanning submissions with GPU-only waits (scanned only because fresh)
    uint64_t scan_wait_with_cpu = 0;      // scanning submissions with >= 1 CPU-cell wait
    uint64_t skip_wait_gpu_only = 0;      // skipped-scan submissions whose Slot-74 waits were all GPU markers
    uint64_t skip_unparked = 0;           // skipped-scan unparked submissions (no CPU-cell wait, already covered)
    uint64_t scan_split_continuation = 0; // scanning submissions starting mid-item (rec_idx > 0 || seg_idx > 0)
    uint64_t flush_memory_scans = 0;      // FlushMemory ops that ran gpu_memory_.flush() outside try_submit_item
    BarrierCensus barrier_census{};       // per-barrier guest population census
};

// Per-physical-queue memory-timeline wait dominance frontier (Stage 3F-4a): tracks the greatest memory-timeline value
// already successfully posted as a wait on one physical VkQueue for a specific VkSemaphore handle and covered
// VkPipelineStageFlags2. A narrow-stage acquire never suppresses a broader or disjoint stage wait.
struct QueueMemWaitTracker {
    static constexpr uint32_t kMaxStageEntries = 8;
    struct StageFrontier {
        VkPipelineStageFlags2 stage_mask = 0;
        uint64_t value = 0;
    };
    uint64_t epoch = 0;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    bool has_all_commands = false;
    uint64_t all_commands_value = 0;
    StageFrontier entries[kMaxStageEntries]{};
    uint32_t entry_count = 0;

    static constexpr bool stage_mask_covers(VkPipelineStageFlags2 covered, VkPipelineStageFlags2 want) noexcept {
        if (want == 0)
            return covered != 0;
        if ((covered & want) == want)
            return true;
        if ((covered & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0 && (want & VK_PIPELINE_STAGE_2_HOST_BIT) == 0)
            return true;
        return false;
    }

    void reset() noexcept {
        semaphore = VK_NULL_HANDLE;
        has_all_commands = false;
        all_commands_value = 0;
        entry_count = 0;
    }

    bool is_dominated(VkSemaphore sem, uint64_t value, VkPipelineStageFlags2 stage_mask) const noexcept {
        if (sem == VK_NULL_HANDLE || sem != semaphore)
            return false;
        if (has_all_commands && all_commands_value >= value && (stage_mask & VK_PIPELINE_STAGE_2_HOST_BIT) == 0)
            return true;
        VkPipelineStageFlags2 covered = 0;
        if (has_all_commands && all_commands_value >= value)
            covered |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        for (uint32_t i = 0; i < entry_count; ++i) {
            if (entries[i].value >= value)
                covered |= entries[i].stage_mask;
        }
        return stage_mask_covers(covered, stage_mask);
    }

    void record_acquired(VkSemaphore sem, uint64_t value, VkPipelineStageFlags2 stage_mask) noexcept {
        if (sem == VK_NULL_HANDLE || stage_mask == 0)
            return;
        if (sem != semaphore) {
            reset();
            semaphore = sem;
        }
        if ((stage_mask & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0) {
            if (!has_all_commands || value > all_commands_value) {
                has_all_commands = true;
                all_commands_value = value;
            }
            if ((stage_mask & VK_PIPELINE_STAGE_2_HOST_BIT) == 0)
                return;
        }
        for (uint32_t i = 0; i < entry_count; ++i) {
            if (entries[i].stage_mask == stage_mask) {
                if (value > entries[i].value)
                    entries[i].value = value;
                return;
            }
        }
        if (entry_count < kMaxStageEntries) {
            entries[entry_count++] = {stage_mask, value};
            return;
        }
        uint32_t min_idx = 0;
        for (uint32_t i = 1; i < entry_count; ++i) {
            if (entries[i].value < entries[min_idx].value)
                min_idx = i;
        }
        if (value > entries[min_idx].value)
            entries[min_idx] = {stage_mask, value};
    }
};

// Guest timeline waits may enter a physical queue only after their signal has been submitted.
void check_queue_submission_order(uint32_t consumer, uint64_t serial, uint32_t producer, uint64_t wait,
                                  uint64_t issued);

// Formats legacy raw close-lag buckets alongside first-execute vs repeat-replay breakdown and top replayed metadata.
std::string format_close_lag_stats(const SubmitStats& s);
// Formats Stage 3G-3 narrow first-Map wait telemetry (`map_waits: narrow_skip=... narrow_wait=... fallback_full=...`).
std::string format_map_wait_stats(const SubmitStats& s);

// Lock-free RtManager stats snapshot and formatter (zero mutex acquisition; safe from report_memory() /
// watchdog exit paths even if another thread holds RtManager::mutex_).
RtManager::Stats rt_manager_stats_lockfree(const RtManager& rt) noexcept;
std::string format_rt_manager_stats(const RtManager::Stats& s);
std::string format_rt_manager_stats_lockfree(const RtManager& rt);
std::string format_rt_diag(); // DIAGNOSTIC (perf-frametime)
uint64_t diag_handoff_splits() noexcept; // DIAGNOSTIC (perf-frametime)
inline thread_local uint64_t g_pipeline_stats_hash = 0; // DIAGNOSTIC (perf-frametime)

// Vulkan format compatibility classes (Vulkan spec "Format Compatibility Classes"): each BC compression family is its
// own class (e.g. BC3 != BC7, BC1 != BC4), while uncompressed color formats group by texel byte size.
enum class VkFormatCompatClass : uint8_t {
    Unknown = 0,
    Uncompressed8,
    Uncompressed16,
    Uncompressed32,
    Uncompressed64,
    Uncompressed96,
    Uncompressed128,
    Bc1Rgb,
    Bc1Rgba,
    Bc2,
    Bc3,
    Bc4,
    Bc5,
    Bc6h,
    Bc7,
};
VkFormatCompatClass vk_format_compat_class(VkFormat f) noexcept;
// True when an image created with `image_format` and `image_create_flags` may legally be viewed with `view_format`
// (VUID-VkImageViewCreateInfo-image-01761 / 01583, including the uncompressed-view-of-block-compatible case).
bool vk_formats_view_compatible(VkFormat image_format, VkFormat view_format,
                                VkImageCreateFlags image_create_flags = 0) noexcept;

// Marks the last occurrence of each descriptor slot index in `indices[0..count)` as kept (1) and earlier duplicates
// as superseded (0) in O(N) time. Optional `probes` counts table probes performed.
void mark_last_rebind_per_slot(const uint32_t* indices, size_t count, std::vector<uint8_t>& keep,
                               uint64_t* probes = nullptr);

} // namespace host::gfx
