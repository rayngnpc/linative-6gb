#pragma once

// Internal helper and telemetry structs used by VkDeviceContext (aliased inside VkDeviceContext).

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gfx/gpu_detile.h"
#include "gfx/gpu_timeline.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/ngx_dlss.h"
#include "gfx/vk_diag_types.h"
#include "gfx/vk_recording.h"
#include "gfx/vk_resources.h"

namespace host::gfx { class MotionFg; class AmdFg; class XeFg; class RadeonFg; }
namespace host::gfx::vk_detail {

inline constexpr uint32_t kMaxQueues = kVkMaxQueues;
inline constexpr uint32_t kLogicalLanes = kVkLogicalLanes;

struct PresentSchedule {
    uint64_t id = 0;
    uint64_t not_before_ns = 0;
};

struct PresentFeedback {
    std::function<void(uint64_t id, uint64_t shown_ns)> shown;
    std::function<void(DisplayTiming)> display;
    std::function<bool()> queue_frames;
};

struct BarrierTelemetry {
    uint64_t narrow = 0;              // narrowed stage+access barriers (no ALL_COMMANDS / no MEMORY_READ)
    uint64_t full = 0;                // full ALL_COMMANDS barriers (guest fallback / aliasing / end-of-list)
    uint64_t coalesced = 0;           // consecutive guest barriers merged or redundant zero-producer barriers elided
    uint64_t uav_narrow = 0;          // narrow UAV / compute->compute barriers
    uint64_t state_narrow = 0;        // narrow legacy D3D12_RESOURCE_STATES transition barriers
    uint64_t prod_narrow = 0;         // narrow producer->consumer barriers (enhanced / owed)
    uint64_t seg_entry_narrow = 0;    // segment-entry barriers narrowed to active consumer domains
    uint64_t seg_entry_skipped = 0;   // segments needing zero entry barrier (empty/state-only/WaitMemory-only)
    uint64_t clears_fused = 0;        // deferred ClearRTV/ClearDSV fused into LOAD_OP_CLEAR
    uint64_t indirect_narrow = 0;     // disjoint-resource guest barriers before ExecuteIndirect narrowed to CS->CS
    uint64_t alias_handoff_undef = 0; // UNDEFINED -> GENERAL layout transitions emitted at alias hand-offs
    uint64_t dont_care_loads = 0;     // VK_ATTACHMENT_LOAD_OP_DONT_CARE used after discard / alias hand-off
};

struct TexStagingSlab {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint8_t* map = nullptr;
    uint64_t capacity = 0;
    uint64_t cursor = 0;
    uint32_t in_flight = 0;
};

struct Retire {
    uint64_t serial = 0; // enqueue ticket (matches completed_serial() / vk_detile.cpp)
    uint32_t finished_items = 0;
    uint64_t vk_serial = 0; // value signalled on timelines_[vk_queue]
    uint32_t vk_queue = 0;
    uint32_t lane = 0;
    uint32_t cb_count = 0;
    uint32_t wait_count = 0;
    bool had_fixup = false;
    bool lane_fence_target = false; // true for logical-lane guest work / PresentX (not async q0 helper fixups)
    bool published = false;         // completion-only scratch: true once finish_entry_locked published this entry
    uint64_t exec_ticket = 0;       // the ticket it ran under (also when `serial` is 0: a split item, a helper fixup)
    GpuTimeline::Ref brackets;      // its submission brackets (gpu_timeline.h)
    // The frame fence (the Signal after present `frame_fence`, d3d12_xs_queue.cpp) rides on this entry, and when the
    // completion thread published it (tsc): the ledger's h_gpu_done_to_fence_us.
    // Checking-mode-only enqueue ordering metadata (0 when --checking is off).
    uint64_t exec_frame = 0;
    uint64_t submit_seq = 0;
    uint64_t frame_fence = 0, fence_published_tsc = 0;
    // Channel gpu_op (vk_frame_profile.cpp): this submission's fix-up buffer's stamps (UINT32_MAX: none), the frame,
    // and how many images it converted and first laid out.
    uint32_t fixup_ts = UINT32_MAX;
    uint64_t fixup_frame = 0;
    uint32_t fixup_converted = 0, fixup_laid_out = 0;
    // Channel gpu_op: per-submission spans (DETILE, RT_BLAS_BUILD, RT_TLAS_BUILD, RT_AS_COPY, RT_TLAS_PUBLISH) from
    // `fixup_ts_pool_` when `frame_profile_armed()` is true (empty when off).
    struct SubmitProfileSpan {
        uint8_t kind = 0;
        uint32_t ts_begin = UINT32_MAX;
        uint64_t frame = 0;
        uint32_t op_idx = 0;
        uint32_t seg = 0;
        uint32_t dim0 = 0, dim1 = 0, dim2 = 0;
        uint32_t wg0 = 0, wg1 = 0, wg2 = 0;
        uint16_t pass_id = 0xFFFF;
    };
    std::vector<SubmitProfileSpan> submit_profile_spans;
    struct WaitInfo {
        VkSemaphore sem = VK_NULL_HANDLE;
        uint64_t value = 0;
    };
    WaitInfo waits[8]{};
    struct RetireFence {
        std::shared_ptr<FenceState> fence;
        uint64_t value = 0;
        uint64_t frame_fence = 0;        // non-zero if this individual Signal is a PresentX frame fence
        uint64_t present_submit_seq = 0; // exact FIFO submit_seq of PresentX `frame_fence` (0 if unset)
        bool pre_publish_live = false;   // captured under completion_.mutex before unlocked pre-publish check
    };
    std::vector<Recording*> recordings;  // one pending submission each, retired here
    std::vector<uint64_t> extra_serials; // additional coalesced enqueue tickets retired with `serial`
    std::vector<RetireFence> fences;
    std::vector<HostObject*> release_objects;   // flat releases (no per-image std::function)
    std::vector<uint32_t> rebind_indices;       // heap slots unpinned via end_rebind on fixup retire
    std::vector<uint32_t> publish_indices;      // recycled heap slots unpinned via end_publish on retire
    std::vector<TexStagingSlab*> release_slabs; // pooled CPU-detile staging slabs returned on retire
    struct RetiredCellWrite {
        uint32_t cell_idx = 0;
        uint64_t cell_va = 0;
        uint64_t value = 0;
        uint64_t gen = 0;
    };
    struct RetiredDwordWrite {
        uint64_t dst_va = 0;
        uint32_t value = 0;
    };
    struct RetiredTimestamp {
        VkQueryPool pool = VK_NULL_HANDLE;
        uint32_t query = 0;
        uint64_t dst_va = 0;
    };
    // Producer queue-serial dependencies whose host-side retirement stores (timestamps, sync cells, markers) MUST
    // complete before this entry's fences publish (covers cross-queue and same-queue cross-lane dependencies).
    uint64_t dep_queue_serial[kMaxQueues]{};
    std::vector<RetiredCellWrite> retired_cell_writes;
    std::vector<RetiredDwordWrite> retired_dword_writes;
    std::vector<RetiredTimestamp> retired_timestamps;
    std::vector<std::function<void()>> pre_fence_callbacks; // must complete BEFORE publishing fences
    std::vector<std::function<void()>> callbacks;           // GPU detile buffer releases / telemetry
    void clear() {
        serial = 0;
        finished_items = 0;
        vk_serial = 0;
        vk_queue = 0;
        lane = 0;
        cb_count = 0;
        wait_count = 0;
        had_fixup = false;
        lane_fence_target = false;
        published = false;
        exec_ticket = 0;
        brackets = {};
        exec_frame = 0;
        submit_seq = 0;
        frame_fence = fence_published_tsc = 0;
        fixup_ts = UINT32_MAX;
        submit_profile_spans.clear();
        recordings.clear();
        extra_serials.clear();
        fences.clear();
        release_objects.clear();
        rebind_indices.clear();
        publish_indices.clear();
        release_slabs.clear();
        retired_cell_writes.clear();
        retired_dword_writes.clear();
        retired_timestamps.clear();
        for (uint32_t q = 0; q < kMaxQueues; ++q)
            dep_queue_serial[q] = 0;
        pre_fence_callbacks.clear();
        callbacks.clear();
    }
};

struct FenceWaiter {
    FenceWord* fence;
    uint64_t value;
    std::function<void()> fn;
};

struct FixupBuffer {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t serial = 0; // retired when q_completed_[queue] >= serial
    uint32_t queue = 0;
};

struct PresentRingSlot {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE; // non-null when created with STORAGE_BIT for direct-to-ring DLSS-FG
    // A colour view the interface plane is drawn through (interface_plane_draw.h), made on first use by gfx_submit.
    VkImageView attachment_view = VK_NULL_HANDLE;
    uint32_t width = 0;
    uint32_t height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool has_storage = false;

    DlssImageResource as_dlss_resource() const noexcept {
        return make_dlss_image_resource(image, view, format, width, height, has_storage);
    }
};

struct DisplaySlot {
    VkCommandBuffer cmd = VK_NULL_HANDLE; // allocated from display_pool_ (present_family_)
    VkSemaphore acquire = VK_NULL_HANDLE; // binary acquire semaphore for vkAcquireNextImageKHR
    uint64_t serial = 0;                  // present_timeline_ value of this slot's last submission
};

struct FlushWait {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    memory::SyncPoint sp{};
};

using FgImage = Recording::FgImage;

// Immutable bundle of FG surfaces + NGX handle published by Close() and loaded/pinned whole on gfx_submit.
struct FgBundle {
    std::shared_ptr<FgImage> backbuffer;
    std::shared_ptr<FgImage> depth_copy;
    std::shared_ptr<FgImage> mv_copy;
    std::shared_ptr<MotionFg> motion;
    std::shared_ptr<AmdFg> amd;
    std::shared_ptr<XeFg> intel;
    std::shared_ptr<RadeonFg> radeon;
    std::shared_ptr<FgImage> cropped_output; // only padded NGX/ANR frames, local origin (0,0)
    std::shared_ptr<FgImage> history[2];
    bool ready() const { return bool(radeon) || bool(intel) || bool(amd) || bool(motion) || bool(fg_handle); }
    std::shared_ptr<void> fg_handle; // NVSDK_NGX_Handle* with deleter calling release_fg_handle
    uint64_t fg_generation = 0;      // monotonic per created fg_handle (avoids raw-pointer ABA on reset)
    DlssFgCreateParams fg_params{};
};

template <typename T> inline void upsert_frame_entry(std::deque<T>& q, T&& entry, size_t max_entries = 8) {
    for (auto& existing : q) {
        if (existing.frame == entry.frame) {
            existing = std::move(entry);
            return;
        }
    }
    if (q.size() >= max_entries)
        q.pop_front();
    auto pos = q.end();
    while (pos != q.begin() && std::prev(pos)->frame > entry.frame)
        --pos;
    q.insert(pos, std::move(entry));
}

template <typename T> inline bool consume_frame_entry(std::deque<T>& q, uint64_t frame, T& out) {
    while (!q.empty() && q.front().frame < frame)
        q.pop_front();
    if (!q.empty() && q.front().frame == frame) {
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
    return false;
}

struct FgCapturedMeta {
    uint64_t frame = 0; // enqueue_frame (0-based) matching PresentPayload::cur_frame
    std::shared_ptr<FgImage> depth_img;
    std::shared_ptr<FgImage> mv_img;
    uint32_t render_w = 0, render_h = 0;
    float jitter_x = 0.0f, jitter_y = 0.0f;
    float mv_scale_x = 1.0f, mv_scale_y = 1.0f;
    float camera_near = 0.1f, camera_far = 10000.0f, camera_fov_y = 1.0471976f;
    float delta_ms = 0, meters = 1;
    bool has_camera_fov_aspect = false;
    float camera_fov_deg = 0.0f;
    float camera_aspect = 0.0f;
    bool depth_inverted = true;
    bool mv_jittered = false;
    bool reset = false;
    uint32_t max_render_w = 0;
    uint32_t max_render_h = 0;
};

struct FgHudlessEntry {
    uint64_t frame = 0; // enqueue_frame (0-based) matching PresentPayload::cur_frame
    std::shared_ptr<FgImage> image;
    D3D12Rect src_rect{};
    bool valid = false;
};

struct PresentPayload {
    VkDeviceContext* owner = nullptr; // non-null while reserved_slots need releasing on destruction
    PresentRequest req{};
    Image* source_ref = nullptr; // retained on enqueue, released by produce or ~PresentPayload
    Image* interface_ref = nullptr; // req.interface_plane, the same
    uint64_t anti_lag_id = 0;
    uint64_t frame = 0;          // 0-based frame index assigned at enqueue (1-based present_frame = frame + 1)
    uint64_t busy_base = UINT64_MAX;
    uint64_t last_exec_ticket = 0;
    bool sync_readback = false;
    std::vector<uint32_t> reserved_slots; // ring slots reserved at enqueue; transferred to DisplayItems on gfx_submit
    std::function<PresentSchedule()> accept;
    std::function<void(uint64_t present_frame)> on_accepted;
    std::function<void(int32_t hr, bool shown, uint64_t q0_serial)> on_done;
    std::atomic<bool> done{false};

    ~PresentPayload();

    void finish(int32_t result_hr, bool was_shown, uint64_t serial) {
        if (done.exchange(true, std::memory_order_acq_rel))
            return;
        if (auto cb = std::move(on_done))
            cb(result_hr, was_shown, serial);
    }
};

struct DisplayItem {
    std::shared_ptr<PresentPayload> payload;
    uint32_t ring_slot = UINT32_MAX, width = 0, height = 0;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR ring_color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    uint64_t write_q0_serial = 0, frame = 0, ll_present_id = 0, anti_lag_id = 0;
    uint32_t color_space = 0, fg_gen_index = 0, fg_burst_size = 0;
    uint64_t fg_produced_ns = 0; // producer timestamp of the first generated frame
    bool is_generated = false, fg_have_frame = false, fg_reset_or_skipped = false, stamp_metrics = false;
    bool sync_readback = false, check_health = false, dump_numbered = false, dump_latest = false;
    uint64_t staging_offset = 0, staging_bytes = 0, float_health_bytes = 0;
    uint32_t float_health_slot = UINT32_MAX, float_health_w = 0, float_health_h = 0;
    VkFormat float_health_format = VK_FORMAT_UNDEFINED;
    std::string dump_dir, screenshot_path;
};

// Per-Execute boundary preserved when consecutive ready same-lane Execute ops are coalesced on single-queue runs.
// Lets partial splits/parks retire completed Execute tickets immediately while deferring parked ones cleanly.
struct CoalescedExecBoundary {
    uint32_t rec_end = 0; // exclusive index into `recs`
    uint64_t ticket = 0;
    uint64_t submit_seq = 0;
};

struct SubmitOp {
    enum class Kind : uint8_t {
        Execute,
        Signal,
        MapTiles,
        FlushMemory,
        FlushBufferNulls,
        Present
    } kind = Kind::Execute;
    uint32_t lane = 0;
    uint64_t ticket = 0;
    uint64_t submit_seq = 0;           // strictly FIFO submit-queue sequence number assigned under submit_queue_mutex_
    uint64_t exec_frame = 0;           // frame_number() when ExecuteCommandLists was called on the game thread
    uint64_t scans_at_enqueue = 0;     // cpu_write_scans_started_ when the game handed this over
    uint64_t arena_write_cutoff = 0;   // ArenaHeap::mark_submit_epoch() snapshot at ExecuteCommandLists enqueue
    uint64_t direct_upload_cutoff = 0; // direct_upload_seq_ sealed at ExecuteCommandLists enqueue
    uint64_t rebind_cutoff = 0;        // rebind_seq_ sampled at ExecuteCommandLists enqueue (gates later NULL rebinds)
    uint64_t enqueue_tsc = 0;          // when that was (diag::tl::now())
    uint64_t enqueue_frame = 0;        // 0-based frame index at ExecuteCommandLists (keys FG captures to their Present)
    uint64_t enqueue_unmap_seq = 0;    // GpuMemory::unmap_seq() snapshotted at Execute enqueue (before later unmaps)
    bool has_unknown_image_write = false;
    // Checking-mode-only per-segment FrameArena ring/fixed masks pinned at Execute (carried through mid-Execute
    // splits).
    struct PendingFrameSegMasks {
        uint32_t ring_mask = 0;
        uint64_t fixed_mask = 0;
    };
    uint32_t pending_ring_mask = 0;
    uint64_t pending_fixed_mask = 0;
    uint64_t pool4_rot_gen = 0; // stamped Pool 4 rotation generation when pending_ring_mask covers RangeDPool4
    std::vector<PendingFrameSegMasks> pending_frame_seg_masks;
    std::vector<uint32_t> pending_frame_rec_offsets; // flat segment start offset per recording (captured at Execute)
    // Checking-mode-only queued Slot 2 access token registered at Execute (0 when --checking is off or empty).
    uint64_t slot2_pending_token = 0;
    // Execute:
    std::vector<Recording*> recs;
    std::vector<CoalescedExecBoundary> coalesced_bounds; // non-empty only when >=2 Execute ops were coalesced
    bool has_waits = false; // a segment of `recs` has a Slot-74 wait (counted in queued_waiting_executes_ while queued)
    VkCommandBuffer extra = VK_NULL_HANDLE;
    bool has_extra_wait = false;
    VkSemaphoreSubmitInfo extra_wait{};
    bool has_gate_wait = false;
    VkSemaphoreSubmitInfo gate_wait{};
    // Signal:
    std::shared_ptr<FenceState> fence;
    uint64_t fence_value = 0;
    uint64_t frame_fence = 0; // the Signal right after PresentX of this present frame (the fence the game waits on)
    uint64_t present_submit_seq = 0; // exact FIFO submit_seq of PresentX `frame_fence` (checking mode)
    // MapTiles (slot 31):
    uint64_t alias_va = 0;
    std::vector<uint64_t> map_frames;
    uint32_t map_pages = 0;
    uint64_t map_unmap_seq = 0;
    // FlushMemory (S2):
    std::shared_ptr<FlushWait> flush_wait;
    // Present (lane 0):
    std::shared_ptr<PresentPayload> present;
};

struct ParkedItem {
    enum class Kind : uint8_t { Execute, Signal, Present } kind = Kind::Execute;
    uint32_t lane = 0;
    uint64_t ticket = 0;
    uint64_t submit_seq = 0;
    uint64_t exec_frame = 0;
    uint64_t scans_at_enqueue = 0;
    uint64_t arena_write_cutoff = 0;
    uint64_t direct_upload_cutoff = 0;
    uint64_t rebind_cutoff = 0;
    uint64_t enqueue_tsc = 0;
    uint64_t enqueue_frame = 0;
    uint64_t enqueue_unmap_seq = 0;
    bool has_unknown_image_write = false;
    uint32_t pending_ring_mask = 0;  // remaining armed FrameArena ring-reader bits from Execute
    uint64_t pending_fixed_mask = 0; // remaining armed non-ring fixed-region reader bits from Execute
    uint64_t pool4_rot_gen = 0;      // stamped Pool 4 rotation generation from Execute
    std::vector<SubmitOp::PendingFrameSegMasks> pending_frame_seg_masks;
    std::vector<uint32_t> pending_frame_rec_offsets;
    uint64_t slot2_pending_token = 0; // remaining armed Slot 2 queued-access token from Execute
    uint8_t pending_writer_mask = 0;  // non-zero while registered in pending_writers_ (kPend* bits)
    // Execute continuation:
    std::vector<Recording*> recs;
    std::vector<CoalescedExecBoundary> coalesced_bounds;
    uint32_t coalesced_bound_idx = 0;
    uint32_t rec_idx = 0;
    uint32_t seg_idx = 0;
    VkCommandBuffer extra = VK_NULL_HANDLE;
    bool has_extra_wait = false;
    VkSemaphoreSubmitInfo extra_wait{};
    bool has_gate_wait = false;
    VkSemaphoreSubmitInfo gate_wait{};
    // gate 79 (GFX_P3_HOLE): admitted into the DLSS hole (or hoisted) past frame N's held tail; buffers from the P3 ring
    // run ahead of the item's first batch and after its last
    bool p3_bypass = false;
    bool p3_dlss_rest = false; // the rest of a deferred-join DLSS item: held behind the join
    VkCommandBuffer p3_pre_cb = VK_NULL_HANDLE;
    VkCommandBuffer p3_post_cb = VK_NULL_HANDLE;
    // Signal:
    std::shared_ptr<FenceState> fence;
    uint64_t fence_value = 0;
    uint64_t frame_fence = 0; // the Signal right after PresentX of this present frame (the fence the game waits on)
    uint64_t present_submit_seq = 0; // exact FIFO submit_seq of PresentX `frame_fence` (checking mode)
    // Present:
    std::shared_ptr<PresentPayload> present;
};

struct MarkerHistory {
    uint64_t cell_va = 0;
    struct Entry {
        uint64_t datum = 0;
        uint32_t vk_queue = 0;
        uint64_t timeline_value = 0;
    };
    static constexpr uint32_t kCap = 4;
    Entry entries[kCap]{};
    uint32_t count = 0;
    uint32_t next = 0;
};

struct PendingDescriptorRebind {
    uint32_t index = 0;
    Image* image = nullptr;     // new image: retained until the fixup submission completes (may be null for null write)
    Image* old_image = nullptr; // replaced image: retained until the fixup overwrites res_.buffer[index]
    std::vector<uint8_t> bytes;
    bool is_publish = false; // true: initial recycled-slot publish (begin_publish/end_publish)
    VkSemaphore wait_semaphore =
        VK_NULL_HANDLE; // optional producer timeline semaphore (e.g. streamed detile_timeline_)
    uint64_t wait_value = 0;
    uint64_t enqueue_seq = 0; // monotonic rebind_seq_ assigned under stale_mutex_
};

struct PreparedDetileBatch {
    std::vector<std::pair<Image*, uint32_t>> set;
    std::vector<DetileSource> src;
    std::vector<std::shared_ptr<memory::DetileReadLease>> leases;
    DetilePlan plan;
    DetileBuffer jobs;
    DetileBuffer linear;
    std::vector<VkImageView> output_views;       // legacy non-heap storage path: cached Image::detile_views
    std::vector<uint32_t> output_heap_slots;     // descriptor-heap storage path: ring or overflow slots
    GpuDetiler::HeapSlotLease heap_slot_lease{}; // ring lease committed on q0_serial
    bool output_heap_slots_overflow = false;     // true if slots came from heaps_.add_storage_images_batch
};

struct PendingWriterTarget {
    const Image* img = nullptr;
    uint64_t seq = 0;
};

struct WaitWakeInfo {
    enum class Kind : uint8_t {
        None = 0,
        Cpu = 1,
        GpuMarker = 2,
        SameQueue = 3,
        Elided = 4,
        SyncCell = 5,
        FrameFlag = 6
    } kind = Kind::None;
    uint32_t producer_vk_q = UINT32_MAX;
    uint64_t producer_serial = 0;
};

struct ImageMemoryStats {
    uint64_t live = 0, live_bytes = 0;
    uint64_t guest = 0, guest_bytes = 0;
    uint64_t placed = 0, placed_bytes = 0;
    uint64_t placed_rt = 0, placed_rt_bytes = 0;
    uint64_t aliased = 0, aliased_bytes = 0;
    uint64_t aliased_own = 0,
             aliased_own_bytes = 0; // of them, those holding memory of their own (outside the pool)
    uint64_t dedicated_allocs = 0, dedicated_bytes = 0;
    uint64_t slab_count = 0, slab_alloc_bytes = 0, slab_used_bytes = 0;
    uint64_t rt_pool_contig = 0, rt_pool_sparse = 0, rt_pool_logical_bytes = 0, rt_pool_backing_bytes = 0;
    uint64_t heap_usage_bytes = 0, heap_budget_bytes = 0;
};

struct PlacedAliasGroupKey {
    uint64_t va = 0;
    uint32_t mem_type = 0;
    bool operator==(const PlacedAliasGroupKey& o) const noexcept { return va == o.va && mem_type == o.mem_type; }
};

struct PlacedAliasGroupKeyHash {
    size_t operator()(const PlacedAliasGroupKey& k) const noexcept {
        return std::hash<uint64_t>{}(k.va ^ (uint64_t(k.mem_type) * 0x9e3779b97f4a7c15ull));
    }
};

// Non-pooled placed-image alias content-validity state (always active for non-pooled placed images).
struct CheckingAliasState {
    bool initialised = false;
    bool written = false;
    std::vector<Image::AliasRegion> init_regions;
    uint64_t spoiled_by_id = 0, spoiled_by_va = 0;
    uint32_t spoiled_by_format = 0, spoiled_by_width = 0, spoiled_by_height = 0, spoiled_by_layers = 0,
             spoiled_by_mips = 0;
    bool spoiled_by_rt_pool = false;
    Image::AliasNote recent[Image::kAliasRecentCap]{};
    uint32_t recent_count = 0, recent_next = 0;
    Image::AliasNote spoiled_by_recent[Image::kAliasRecentCap]{};
    uint32_t spoiled_by_recent_count = 0, spoiled_by_recent_next = 0;
};

// Checking-mode-only per-pooled-image read-after-peer-overwrite state (zero cost in production runs).
struct PoolCheckingState {
    bool has_own_write = false;
    bool overwritten_by_peer = false;
    uint64_t writer_guest_obj = 0;
    uint64_t writer_image_id = 0;
    uint64_t writer_guest_va = 0;
    uint32_t writer_first_phase = 0;
    uint32_t writer_last_phase = 0;
    bool writer_has_lifetime = false;
    bool writer_is_buffer = false;
    uint16_t writer_pass_id = 0xFFFF;
    uint32_t writer_vk_q = 0;
    const char* writer_op = "";
    std::string writer_label;
};

struct UnmapProfileStats {
    std::atomic<uint64_t> batches{0};
    std::atomic<uint64_t> ranges{0};
    std::atomic<uint64_t> max_ranges{0};
    std::atomic<uint64_t> slow_batches{0};
    std::atomic<uint64_t> total_ns{0};
    std::atomic<uint64_t> max_ns{0};
    std::atomic<uint64_t> bindless_ns{0};
    std::atomic<uint64_t> buf_views_ns{0};
    std::atomic<uint64_t> buf_views_lock_ns{0};
    std::atomic<uint64_t> buf_views_slots_ns{0};
    std::atomic<uint64_t> buf_views_views_ns{0};
    std::atomic<uint64_t> rt_ns{0};
    std::atomic<uint64_t> slot70_ns{0};
    std::atomic<uint64_t> slot70_lock_ns{0};
    std::atomic<uint64_t> slot70_drain_ns{0};
    std::atomic<uint64_t> slot70_overlap_ns{0};
    std::atomic<uint64_t> slot70_collect_ns{0};
    std::atomic<uint64_t> slot70_defer_ns{0};
    std::atomic<uint64_t> other_hooks_ns{0};
    std::atomic<uint32_t> slow_logged{0};
    void reset() noexcept {
        batches.store(0, std::memory_order_relaxed);
        ranges.store(0, std::memory_order_relaxed);
        max_ranges.store(0, std::memory_order_relaxed);
        slow_batches.store(0, std::memory_order_relaxed);
        total_ns.store(0, std::memory_order_relaxed);
        max_ns.store(0, std::memory_order_relaxed);
        bindless_ns.store(0, std::memory_order_relaxed);
        buf_views_ns.store(0, std::memory_order_relaxed);
        buf_views_lock_ns.store(0, std::memory_order_relaxed);
        buf_views_slots_ns.store(0, std::memory_order_relaxed);
        buf_views_views_ns.store(0, std::memory_order_relaxed);
        rt_ns.store(0, std::memory_order_relaxed);
        slot70_ns.store(0, std::memory_order_relaxed);
        slot70_lock_ns.store(0, std::memory_order_relaxed);
        slot70_drain_ns.store(0, std::memory_order_relaxed);
        slot70_overlap_ns.store(0, std::memory_order_relaxed);
        slot70_collect_ns.store(0, std::memory_order_relaxed);
        slot70_defer_ns.store(0, std::memory_order_relaxed);
        other_hooks_ns.store(0, std::memory_order_relaxed);
        slow_logged.store(0, std::memory_order_relaxed);
    }
};

struct TwinConvertPipeline {
    VkFormat target;
    VkPipeline pipeline;
};

struct AliasPairKey {
    uint64_t target_id = 0, spoiler_id = 0;
    bool operator==(const AliasPairKey&) const = default;
};

struct AliasTraceEntry {
    uint64_t image_id = 0, va = 0, bytes = 0;
    uint64_t batch = 0; // replay_alias_events call: one admitted segment
    const char* what = nullptr;
    Image::AliasRegion region{};
    uint32_t width = 0, height = 0, layers = 0;
    uint8_t kind = 0; // Recording::AliasEvent::Kind
};

struct PendingWriterEntry {
    uint64_t seq = 0;
    uint8_t mask = 0;
    std::vector<const Image*> direct_imgs; // sorted unique non-owning pointers (identity comparison only)
    std::vector<Recording::UavSlotRead> uav_reads;
};

struct BufferViewCacheKey {
    NativeBufferViewKind kind = NativeBufferViewKind::None;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint64_t guest_va = 0;
    uint64_t device_address = 0;
    uint64_t byte_size = 0;
    uint32_t vsharp[4] = {};
    bool operator==(const BufferViewCacheKey&) const = default;
};

struct BufferViewCacheKeyHash {
    size_t operator()(const BufferViewCacheKey& k) const noexcept {
        auto mix = [](uint64_t h, uint64_t v) noexcept {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        };
        uint64_t h = uint64_t(k.kind) ^ (uint64_t(k.vk_format) << 8);
        h = mix(h, k.guest_va);
        h = mix(h, k.device_address);
        h = mix(h, k.byte_size);
        h = mix(h, (uint64_t(k.vsharp[0]) << 32) | k.vsharp[1]);
        h = mix(h, (uint64_t(k.vsharp[2]) << 32) | k.vsharp[3]);
        return size_t(h);
    }
};

struct BufferSlotIndex {
    std::set<uint64_t> dests;
    IntervalIndex<uint64_t> data_intervals;
    size_t ordinary_count = 0;

    void insert(const BufferSlotMeta& m) {
        dests.insert(m.dest);
        ++ordinary_count;
        if (m.byte_size)
            data_intervals.insert(m.guest_va, m.byte_size, m.dest);
    }
    void remove(const BufferSlotMeta& m) noexcept {
        dests.erase(m.dest);
        if (ordinary_count)
            --ordinary_count;
        if (m.byte_size)
            data_intervals.erase(m.guest_va, m.dest);
    }
    void clear() noexcept {
        dests.clear();
        data_intervals.clear();
        ordinary_count = 0;
    }
};

struct DumpSlot {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* map = nullptr;
    uint64_t cap = 0;
    std::atomic<bool> in_use{false};
};

struct DumpJob {
    uint32_t slot = 0;
    uint64_t frame = 0;
    uint32_t width = 0, height = 0;
    bool bgra = false;
    bool dump_numbered = false;
    bool dump_latest = false;
    std::string dir;
    uint32_t fg_index = 0; // 0: real frame (/frame_%05llu.ppm); >0: generated (/frame_%05llu_fg%u.ppm)
    bool check_health = false;
    bool from_health_ring = false;
    VkFormat health_format = VK_FORMAT_UNDEFINED;
    std::string png_path; // non-empty: save RGBA PNG screenshot on dump_writer_thread_ (F12 / XAppCapture)
    float pq_paper_white_nits = 0.0f; // > 0: an HDR10 picture, tone mapped to sRGB with this paper white
};

struct CpuRead {
    Image* image = nullptr; // retained
    uint64_t va = 0, bytes = 0;
    std::vector<uint8_t> handed;   // what Map returns a pointer to: its storage never moves while this lives
    std::vector<uint8_t> pristine; // those bytes as handed over: at Unmap, whether the game wrote any
    std::vector<uint8_t> newest;   // from the newest completed read-back not handed over yet (gated by newest_valid)
    bool newest_valid = false;     // true when `newest` holds an unconsumed read-back; keeps backing allocated on reuse
    struct Slot {
        RetileReadback rb;
        std::vector<uint8_t> output; // slot-owned private output buffer for off-lock XG retile
        uint64_t gen = 0;            // monotonic per-slot acquisition generation
        uint64_t submit_seq = 0;     // submission order on this CpuRead
        bool busy = false;           // recorded into a submission that has not completed
    };
    std::vector<std::unique_ptr<Slot>> slots; // staging buffers, used again once their submission completed
    uint64_t next_submit_seq = 0;
    uint64_t published_seq = 0;
    uint64_t created_unmap_seq = 0; // GpuMemory::unmap_seq() when direct-VA was registered; spares VA reuse
    uint32_t active_maps = 0;       // overlapping Map() count on HostHeap direct/staging readback (protects snapshot)
    std::vector<uint8_t>
        direct_write_pristine; // lazily captured on write-only Map({0,0}) to verify actual CPU writes on Unmap
    bool syncing = false;      // first-map synchronous readback in progress on `va` (serializes overlapping Maps)
    bool write_to_guest_va =
        false; // copy retiled readback straight into `va` for unmapped UMA CPU readers (water grids)
    bool host_heap_direct =
        false; // `va` is in WB DDR5 HostHeap: publish straight into `va` without shadow `handed`/`pristine`
    bool staging_promote_on_map =
        false;         // `HostHeap` staging readback: stage completed frames in `newest` and promote into `va` on Map
    bool dead = false; // forgotten: freed when its last read-back in flight completes
};

struct TailBuffer {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t queue = 0;
    uint64_t serial = 0;
};

} // namespace host::gfx::vk_detail
