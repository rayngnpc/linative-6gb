#pragma once

// Submission admission, fixup planning, detile spot-check, op2 transient restore, and completion-owner
// structures used by VkDeviceContext (aliased inside VkDeviceContext).

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "gfx/gfx_abi.h"
#include "gfx/gpu_timeline.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/memory/submitter.h"
#include "gfx/vk_device_types.h"
#include "gfx/vk_diag_types.h"
#include "gfx/vk_recording.h"
#include "gfx/vk_resources.h"

namespace host::gfx {

class VkDeviceContext;

namespace vk_detail {

struct ImageReleaser {
    void operator()(Image* p) const noexcept {
        if (p)
            p->release();
    }
};
using RetainedImage = std::unique_ptr<Image, ImageReleaser>;

// Caller request for one direct cached-CPU -> Vulkan VkImage upload (staged and committed atomically per batch).
struct DirectImageUploadRequest {
    Image* image = nullptr;
    const void* src_bytes = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pitch = 0;
    uint64_t bytes = 0;
    uint32_t depth = 1;
    uint32_t slice_pitch = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
};

// One host-cached linear CPU image upload (e.g. decoded Bink plane) staged into a pooled TexStagingSlab and
// copied directly into its Vulkan VkImage on the next q0 fixup without touching guest backing memory or detiling.
struct PendingDirectImageUpload {
    Image* image = nullptr;         // retained while owned by pending_direct_uploads_ or PreparedFixup
    TexStagingSlab* slab = nullptr; // owned while !handed_to_retire
    VkBuffer buffer = VK_NULL_HANDLE;
    VkBufferImageCopy region{};
    uint64_t enqueue_seq = 0;      // monotonic direct-upload sequence (sealed at ExecuteCommandLists)
    bool handed_to_retire = false; // true once record_fixup_cb_locked transferred image+slab to Retire
};

struct PreparedFixup {
    VkDeviceContext* ctx = nullptr;
    std::vector<std::shared_ptr<memory::DetileReadLease>> leases;
    std::shared_ptr<DetileSpotCheckJob> spot_check;
    bool needs_flush = false, has_card_written_source = false;
    uint64_t resolve_ns = 0, plan_ns = 0, buf_ns = 0, view_ns = 0;
    void submitted(uint64_t serial, Retire& entry);
    std::vector<Image*> cpu_refresh;
    std::vector<std::pair<Image*, uint64_t>> cpu_write_gens;
    PreparedDetileBatch gpu_batches[2]; // [0] buffer path, [1] direct storage path
    std::vector<PendingDirectImageUpload> direct_uploads;
    bool has_gpu_detile() const { return !gpu_batches[0].plan.outputs.empty() || !gpu_batches[1].plan.outputs.empty(); }

    PreparedFixup() = default;
    ~PreparedFixup();
    PreparedFixup(const PreparedFixup&) = delete;
    PreparedFixup& operator=(const PreparedFixup&) = delete;
    PreparedFixup(PreparedFixup&& other) noexcept;
    PreparedFixup& operator=(PreparedFixup&& other) noexcept;
};

// P1-04 + P2-02: Explicit classification and payloads for one fixup batch prepared during submission admission.
struct FixupPlan {
    std::vector<Image*> to_init;
    std::vector<Image*> stale;
    std::vector<std::pair<Image*, uint32_t>> stale_work;
    std::vector<PendingDescriptorRebind> rebinds;
    // Producer timeline waits collected strictly from the surviving coalesced `rebinds` (discarded earlier writes to
    // the same slot never stall q0).
    std::vector<std::pair<VkSemaphore, uint64_t>> rebind_waits;
    bool rebind_waits_prepared = false;
    PreparedFixup prepared;
    std::vector<VkImageMemoryBarrier2> init_barriers;
    // Placed-alias depth images needing a cross-sibling handoff: transition UNDEFINED -> TRANSFER_DST,
    // clear depth to 1.0f, then transition TRANSFER_DST -> GENERAL (eliminates Vulkan UB on unrendered sibling reads).
    std::vector<Image*> init_depth_clears;
    // Streamed-managed images whose UNDEFINED -> GENERAL check/claim must be serialized under
    // `streamed_image_order_mutex_` right before fixup CB recording & submit (avoids double UNDEFINED transitions).
    std::vector<Image*> streamed_init_candidates;
    // GPU-ordered overwrites of already-committed / retired ArenaHeap subpages (applied via vkCmdCopyBuffer on q0
    // behind prior-reader barriers and ahead of subsequent shader/RT/transfer reads).
    std::vector<memory::ArenaHeap::PendingGpuWrite> arena_writes;
    // Sticky flag set when `arena_writes` is non-empty during prepare/drain so `needs_async_reader_wait()`,
    // `needs_global_peer_wait()`, and `last_arena_fixup_q0_` publication remain accurate AFTER
    // `record_fixup_cb_locked` consumes and clears `arena_writes`.
    bool has_arena_writes = false;
    // GPU-ordered buffer-descriptor null copies (slot 0 -> tombstoned slot index on `heaps_.resource_buffer()`):
    // serialized via global peer waits + `last_arena_fixup_q0_` so neither prior nor subsequent GPU readers on any
    // queue can race with the null write, and each entry retains a `slot_ref` on its `NativeBufferView*` owner.
    std::vector<DescriptorHeapStore::PendingGpuBufferNull> buffer_nulls;
    bool has_buffer_nulls = false;
    bool nulls_matured = false; // M3: every null in this fix-up was held until all async readers completed (no wait)
    bool has_aliased_init = false;
    bool has_aliased_stale = false;
    bool has_aliased_buffer_init = false;
    bool has_aliased_buffer_stale = false;
    bool has_published_init = false;
    bool has_visible_redetile = false;
    uint64_t aliased_init_count = 0;
    uint64_t fixup_reader_waits = 0;
    uint64_t fixup_reader_waits_elided = 0;
    uint64_t prepare_ns = 0;
    // Stage 3G-3 + S2: Images whose `writer_submit_active` was incremented under `stale_mutex_` when popped for
    // fixup. Released after `last_writer_q_serial` / `q_submitted_` publication (or idempotently on destruction).
    // Fixup completion is tracked independently of parked/split direct Execute writers (never marks a parked
    // segment's write satisfied).
    std::vector<Image*> active_writer_imgs;

    ~FixupPlan() {
        release_active_writers();
        for (const auto& bn : buffer_nulls) {
            if (bn.owner)
                static_cast<NativeBufferView*>(bn.owner)->release_slot();
        }
        buffer_nulls.clear();
    }
    void mark_active_writer(Image* img) {
        if (!img)
            return;
        img->writer_submit_active.fetch_add(1, std::memory_order_acq_rel);
        active_writer_imgs.push_back(img);
    }
    void release_active_writers() noexcept {
        for (Image* img : active_writer_imgs) {
            if (img->writer_submit_active.fetch_sub(1, std::memory_order_acq_rel) == 1u)
                img->writer_submit_active.notify_all();
        }
        active_writer_imgs.clear();
    }

    bool has_image_work() const noexcept {
        return !init_barriers.empty() || !init_depth_clears.empty() || !streamed_init_candidates.empty() ||
               !stale.empty() || !rebinds.empty() || !prepared.direct_uploads.empty();
    }
    bool needed() const noexcept {
        return has_image_work() || has_arena_writes || !arena_writes.empty() || has_buffer_nulls ||
               !buffer_nulls.empty();
    }
    // True whenever this fixup batch mutates any GPU-visible/shared state (already-published image, aliased
    // backing, descriptor heap slot, ArenaHeap live buffer overwrite, or reads a GPU-authored source). False only for
    // pure exclusive brand-new image init / host-sourced first-detile batches, which safely skip q1..q4 reader waits.
    bool needs_async_reader_wait() const noexcept {
        return has_aliased_init || has_aliased_stale || has_published_init || has_visible_redetile ||
               prepared.has_card_written_source || !rebinds.empty() || has_arena_writes || !arena_writes.empty() ||
               ((has_buffer_nulls || !buffer_nulls.empty()) && !nulls_matured);
    }
    // True when the fixup touches non-image shared state (aliased memory that may overlap buffers, GPU-authored tiled
    // sources, live ArenaHeap buffers, or live buffer descriptor heap slots) and must therefore wait on every peer
    // queue's latest submitted serial rather than only image-reading peer serials.
    bool needs_global_peer_wait() const noexcept {
        return has_aliased_buffer_init || has_aliased_buffer_stale || prepared.has_card_written_source ||
               has_arena_writes || !arena_writes.empty() || ((has_buffer_nulls || !buffer_nulls.empty()) && !nulls_matured);
    }
};

using BufferRun = std::pair<uint32_t, uint32_t>; // half-open span recorded for the other family

// P2-02: Single admitted batch descriptor replacing ad-hoc locals and duplicate segment command lists in
// try_submit_item().
struct AdmittedBatch {
    ParkedItem* item = nullptr;
    uint32_t vk_q = 0;
    uint32_t next_rec = 0;
    uint32_t next_seg = 0;
    bool item_finished = false;
    bool allow_park = false;
    bool is_split_cont = false;
    bool blocked_mid = false;
    bool split_after_signal = false;
    bool p3_split = false; // gate 79: ends right after a deferred-join-eligible DLSS segment
    bool host_writes = false;
    // Marker segments admitted past, and waits a marker/sync cell in this batch satisfied.
    uint32_t merged_unwaited_markers = 0;
    uint32_t in_batch_marker_waits = 0;
    uint32_t in_batch_sync_cell_waits = 0;
    // Recordings whose first segment is in this batch and whose CPU readback must finish before reuse.
    std::vector<Recording*> readback_recordings;
    // Checking-mode-only FrameArena ring-slot bitmask (Pools 1..5, Sub390 Pool 6 VB/IB) and non-ring fixed-region
    // Range E suffix VA spans consumed by this batch (Close()-recorded + admission-time DescriptorScan V#s).
    uint32_t frame_suffix_ring_mask = 0;
    std::vector<memory::FrameFixedSpan> frame_suffix_fixed_spans;
    // Checking-mode-only Slot 2 guest VA intervals accessed by this batch (Close()-recorded + DescriptorScan V#s;
    // empty when --checking is off).
    std::vector<memory::Slot2Interval> slot2_accesses;
    uint64_t blocked_cell = 0;
    uint64_t blocked_datum = 0;
    uint64_t flush_start_ns = 0;
    uint64_t flush_ns = 0;
    uint64_t resolved_waits = 0;
    uint64_t resolved_cross_q = 0;
    uint64_t resolved_cpu_waits = 0;
    uint64_t resolved_sync_cell_waits = 0;
    uint64_t resolved_frame_flag_waits = 0;
    uint64_t resolved_fallback_waits = 0;
    uint64_t completed_cell_waits_elided = 0;
    // Peer-queue timeline frontiers established transitively by waiting on a gfxGpuSync cell timeline semaphore
    // (propagated to last_waited_peer_ and RuntimeInvariants without adding redundant Vulkan semaphore waits).
    uint64_t sync_cell_peer_serial[kMaxQueues]{};
    // Producer queue-serial dependencies whose retirement host stores must drain before this batch's fences publish
    // (includes both cross-queue and same-queue cross-lane producers).
    uint64_t dep_queue_serial[kMaxQueues]{};
    // Segment command buffers left out (Segment::cb_skip) and single-class ones submitted (SubmitStats names).
    uint32_t cbs_elided_empty = 0, cbs_elided_barrier = 0;
    uint32_t cbs_barrier_only = 0, cbs_marker_only = 0, cbs_timestamp_only = 0, cbs_query_only = 0;
    bool fixup_xq_wait_elided = false;
    bool batch_may_read_rt = false;
    bool batch_may_read_images = false;
    bool batch_may_access_buffers = false;
    uint32_t scan_reason_mask = 0;
    bool scan = false;
    bool has_gpu_only_wait = false;
    memory::SyncPoint mem_sync{};
    struct PendingMemWait {
        VkSemaphore semaphore = VK_NULL_HANDLE;
        uint64_t value = 0;
        VkPipelineStageFlags2 stage_mask = 0;
        uint64_t epoch = 0;
    };
    PendingMemWait pending_mem_wait{};
    std::vector<VkSemaphoreSubmitInfo> sem_waits;
    std::vector<std::pair<Image*, bool>>
        streamed_images; // streamed_managed images referenced by recordings (+ is_write)
    std::vector<Recording*> retire_recs;
    std::vector<Recording::SignalOp> signals;
    std::vector<std::pair<uint64_t, uint64_t>> card_writes;
    std::vector<Recording::Segment*> segs;
    std::vector<uint32_t> seg_frames; // each segment's recording's closed frame (its GPU spans' recorded-for)
    GpuTimeline::Batch brackets;      // gpu_timeline.h
    uint32_t bracket_cbs = 0;         // of the batch's command buffers, its stamps (not in SubmitStats)
    std::vector<Image*> cpu_reads;
    std::vector<uint32_t> uav_write_slots;
    // Inline RT-pool start-of-lifetime hand-off barriers emitted strictly before `batch.segs[before_seg_ord]` inside
    // the same `vkQueueSubmit2` submission on universal queues (avoids splitting ExecuteCommandLists into per-handoff
    // submit batches and avoids standalone q0 fixups / unnecessary peer-queue stalls for already-initialized targets).
    struct InlineHandoff {
        uint32_t before_seg_ord = 0;
        Image* img = nullptr;
        bool was_uninitialized = false;
        // Brand-new peer B whose memory span is fully covered by an earlier inline-handoff peer A at `before_seg_ord`
        // AND has ZERO live overlapping peers: emitted strictly BEFORE A's hand-off in the pre-segment CB (serialized
        // against any overlapping pre-inits) so Khronos VVL's same-submit compatible-alias tracker sees B initialized
        // before A takes ownership, without ever clobbering any live peer.
        bool pre_alias_init = false;
    };
    std::vector<InlineHandoff> inline_handoffs;
    // RT-pool images that actually emitted an in-band UNDEFINED -> GENERAL transition inside admitted segments of
    // this batch (both brand-new and already-initialized switches): drives peer-queue waits, writer-frontier
    // publication, initialization state (when full_image), and last_global_fixup_q0_.
    struct IntralistHandoff {
        Image* img = nullptr;
        bool full_image = false;
        bool was_uninitialized = false;
    };
    std::vector<IntralistHandoff> intralist_handoffs;
    // Union of active game render pass IDs (0..255) across admitted segments of this batch (`has_unknown_pass` is true
    // if any admitted segment or synthetic/extra submission has work with pass_id >= 256 or unset).
    uint64_t pass_mask[4]{};
    bool has_unknown_pass = false;
    // RT-pool shared-memory images directly referenced by recordings admitted into this batch.
    std::vector<Image*> direct_pool_images;
    uint64_t inline_handoff_peer_waits = 0;
    uint64_t inline_handoff_peer_waits_elided = 0;
    // Multi-queue q0 batch with global fixup: fixup and main VkSubmitInfo2s submitted together in one vkQueueSubmit2
    // while keeping fixup's earlier timeline signal (`vk_serial` -> `last_global_fixup_q0_`) so q1..q4 never stall
    // behind q0's graphics work.
    struct FoldedQ0Fixup {
        bool active = false;
        bool has_fixup_work = false;
        uint32_t inline_handoff_count = 0;
        uint32_t non_bracket_cbs = 0;
        uint64_t vk_serial = 0;
        uint64_t main_vk_serial = 0;
        Retire retire;
        memory::Submitter::SubmitJob job{};
        PendingMemWait pending_mem_wait{};
        uint64_t waited_peer[kMaxQueues]{};
    };
    FoldedQ0Fixup folded_fixup;
    bool has_unknown_image_write = false;
    bool aborted_on_loss = false;
    FixupPlan fixup;
    uint64_t sub_q0_lock_ns = 0;
    uint64_t sub_fixup_cb_ns = 0;
    uint64_t sub_rt_admit_ns = 0;
    uint32_t sub_rt_ops = 0;
    // Opt-in admission / worker phase stutter breakdown (populated only when stutter_log_active_ is true).
    bool track_stutter = false;
    uint64_t worker_start_ns = 0;
    uint64_t admit_ns = 0;
    uint64_t admit_wait_ns = 0;
    uint64_t admit_check_uav_ns = 0;
    uint64_t admit_alias_ns = 0;
    uint64_t admit_cpu_read_lock_ns = 0;
    uint64_t admit_mapped_scan_ns = 0;
    uint64_t admit_first_use_ns = 0;
    uint64_t acquire_retire_ns = 0;
    uint64_t post_flush_plan_ns = 0;
    uint64_t cb_build_ns = 0;
    uint64_t post_ns = 0;
    uint32_t admit_uav_reads_cnt = 0;
    uint32_t admit_mapped_cnt = 0;
    uint32_t admit_alias_ev_cnt = 0;
    uint32_t admit_first_use_cnt = 0;
};

struct alignas(64) AtomicTranslatedRecUse {
    std::atomic<uint32_t> rec_id{0};
    std::atomic<uint8_t> tails{3}; // bit 0 = rt_tail, bit 1 = img_tail
    std::atomic<uint64_t> rt_seg_mask{0};
    std::atomic<uint64_t> img_seg_mask{0};
};

// Owned completion, retirement, and logical-lane fence publication seam.
//
// Lock ordering rule (strictly acyclic):
//   1. Queue commit (`q0_submit_mutex_`) MAY call `register_retire()` (acquires `completion_.mutex` briefly).
//   2. Completion detaches ready `Retire` entries under `completion_.mutex`, UNLOCKS before running
//      `pre_fence_callbacks`, post-retire callbacks, object releases, or destructors, and re-locks only to
//      publish fences and advance `lane_retired_serial` / `completed_ticket`.
//   3. Completion NEVER acquires `q0_submit_mutex_` (or `submit_queue_mutex_`) while holding `completion_.mutex`.
struct CompletionState {
    struct PendingLaneFence {
        uint64_t target_serial = 0; // logical lane's admitted vk_serial whose pre-fence callbacks must finish first
        std::shared_ptr<FenceState> fence;
        uint64_t value = 0;
        uint64_t frame_fence = 0;
        uint64_t present_submit_seq = 0;
        bool pre_publish_checked = false;
    };
    struct DetachedBatch {
        std::vector<Retire> done;
        std::vector<std::function<void()>> early_ready;
        std::vector<std::function<void()>> ready;
        std::function<void()> pre_fence_hook;
        uint64_t completed_ticket = 0;
        bool has_pre_fence = false;
        bool published_any_early = false;
    };

    struct PresentRetire {
        uint64_t present_serial = 0; // value signalled on present_timeline_
        uint32_t ring_slot = UINT32_MAX;
    };
    static constexpr uint32_t kPresentWaitBit = 1u << kMaxQueues;

    std::mutex mutex;
    std::condition_variable wake_cv;    // wakes the completion thread
    std::condition_variable settled_cv; // wakes wait_idle() when in_flight and retiring drain
    std::condition_variable fence_cv;   // wakes CPU fence waiters
    std::atomic<uint32_t> fence_waiter_count{0};
    void notify_fence_waiters() noexcept {
        if (__builtin_expect(fence_waiter_count.load(std::memory_order_seq_cst) != 0, 0))
            fence_cv.notify_all();
    }
    // Host-signalled timeline semaphore included in completion_loop()'s vkWaitSemaphores(WAIT_ANY) so a newly
    // active queue wakes the wait immediately instead of stalling up to 100 ms behind an unrelated queue (GFX-B00).
    VkSemaphore wake_sem = VK_NULL_HANDLE;
    uint64_t wake_val = 0;
    uint32_t waiting_mask = 0;
    bool wake_signalled = false;
    std::atomic<uint64_t> wake_signals{0};
    // Retirements in progress (their callbacks still running), under `mutex`; wait_idle waits for zero.
    uint32_t retiring = 0;
    std::function<void()> pre_fence_test_hook;
    std::function<VkResult(VkDevice, VkQueryPool, uint32_t, uint32_t, uint64_t*)> ts_query_hook_for_test;
    std::function<VkResult(VkDevice, VkSemaphore, uint64_t*)> sem_counter_hook_for_test;
    uint64_t pre_fence_drained_serial[kMaxQueues]{}; // highest vk_serial per queue whose pre-fence host stores drained
    std::deque<Retire> in_flight[kMaxQueues];        // ordered by vk_serial per physical queue
    std::deque<PresentRetire> present_in_flight;     // ordered by present_serial on present_vk_queue_
    // Per logical-lane completion frontiers (under `mutex`): a Signal on logical lane `l` binds strictly to
    // `lane_admitted_serial[l]` (even when multiple lanes share one physical VkQueue) and publishes immediately
    // once `lane_retired_serial[l]` reaches it (strictly after that lane's GPU work and pre-fence callbacks).
    uint64_t lane_admitted_serial[kLogicalLanes]{};
    uint64_t lane_retired_serial[kLogicalLanes]{};
    std::vector<PendingLaneFence> lane_pre_fence_pending[kLogicalLanes]; // signals arriving during lane pre-fence
    std::vector<Retire> retire_pool;                                     // pooled Retire entries (reuses storage)
    uint64_t next_unretired_ticket = 1;
    std::vector<uint64_t> early_retired_tickets;
    std::atomic<uint64_t> completed_ticket{0}; // highest ticket retired with no earlier gaps (completed_serial())
    std::vector<FenceWaiter> fence_waiters;
    std::vector<std::shared_ptr<FenceState>> live_fences;
    bool stop = false;

    uint64_t completed_serial() const noexcept { return completed_ticket.load(std::memory_order_acquire); }
    void set_pre_fence_test_hook(std::function<void()> hook) {
        std::lock_guard<std::mutex> lock(mutex);
        pre_fence_test_hook = std::move(hook);
    }
    void
    set_ts_query_hook_for_test(std::function<VkResult(VkDevice, VkQueryPool, uint32_t, uint32_t, uint64_t*)> hook) {
        std::lock_guard<std::mutex> lock(mutex);
        ts_query_hook_for_test = std::move(hook);
    }
    void set_sem_counter_hook_for_test(std::function<VkResult(VkDevice, VkSemaphore, uint64_t*)> hook) {
        std::lock_guard<std::mutex> lock(mutex);
        sem_counter_hook_for_test = std::move(hook);
    }
    Retire acquire_retire();
    void release_retire(Retire&& r);
    void advance_completed_ticket_locked(uint64_t ticket);
    void advance_completed_ticket(uint64_t ticket);
    void wake_locked(VkDevice device);
    void register_retire(VkDevice device, uint32_t vk_q, Retire&& entry);
    void register_present_retire(VkDevice device, PresentRetire&& entry);
    void request_stop(VkDevice device);
    void destroy_wake_semaphore(VkDevice device);
    void begin_retiring();
    void finish_retiring();
    bool all_queues_idle_locked(uint32_t vk_queue_count) const noexcept;
    void register_fence(const std::shared_ptr<FenceState>& fence, const std::atomic<bool>& device_lost);
    void unregister_fence(const std::shared_ptr<FenceState>& fence);
    void run_ready_fence_waiters_locked(std::vector<std::function<void()>>& out);
    void publish_lane_pending_locked(uint32_t lane, const std::atomic<bool>& device_lost, uint64_t& wake_mask);
    void finish_entry_locked(Retire& r, std::atomic<uint32_t>& q_queued, const std::atomic<bool>& device_lost,
                             uint64_t& wake_mask);
    using PrePublishFrameFenceFn = std::function<void(uint32_t, uint64_t, uint64_t)>;
    bool signal_lane_fence(uint32_t lane, uint32_t vk_q, std::shared_ptr<FenceState> fence, uint64_t value,
                           const std::atomic<bool>& device_lost, std::vector<std::function<void()>>& out_ready,
                           uint64_t frame_fence = 0, uint64_t present_submit_seq = 0,
                           const PrePublishFrameFenceFn& pre_publish_frame_fence = {});
    void signal_fence_immediate(FenceWord* fence, uint64_t value, const std::atomic<bool>& device_lost,
                                std::vector<std::function<void()>>& out_ready);
    void signal_fence_immediate(const std::shared_ptr<FenceState>& fence, uint64_t value,
                                const std::atomic<bool>& device_lost, std::vector<std::function<void()>>& out_ready);
    bool wait_fence(FenceWord* fence, uint64_t value, const std::atomic<bool>& device_lost);
    void when_fence_reaches(FenceWord* fence, uint64_t value, std::function<void()> on_complete);
    void publish_device_lost(uint32_t vk_queue_count, const std::atomic<bool>& device_lost,
                             std::vector<std::function<void()>>& out_ready);
    DetachedBatch detach_through(uint32_t q, uint64_t vk_serial, std::atomic<uint32_t>& q_queued,
                                 const std::atomic<bool>& device_lost, bool defer_frame_fence_for_check = false);
    // Returns false if a timestamp query failed with VK_ERROR_DEVICE_LOST (caller already notified via on_device_lost).
    void drain_pre_fence_and_publish(VkDevice device, uint32_t q, DetachedBatch& batch, std::atomic<uint32_t>& q_queued,
                                     const std::atomic<bool>& device_lost, std::mutex& cell_host_mu,
                                     const std::atomic<uint64_t>* cell_gens, uint32_t cell_count,
                                     uint64_t& out_timestamps_written, uint64_t& out_cells_written,
                                     const std::function<void(const char*, uint32_t, uint64_t)>& on_device_lost,
                                     const std::function<void(uint32_t, uint64_t, VkResult)>& on_query_error,
                                     const PrePublishFrameFenceFn& pre_publish_frame_fence = {});
};

} // namespace vk_detail
} // namespace host::gfx
