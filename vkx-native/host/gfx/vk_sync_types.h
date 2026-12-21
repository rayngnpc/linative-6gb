#pragma once

// Submission synchronization, gfxGpuSync cell tracking, peer-execute checking, queue frontiers,
// lane-parking, and pending-writer structures used by VkDeviceContext.

#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#include "gfx/vk_device_types.h"

namespace host::gfx::vk_detail {

inline constexpr uint32_t kSyncCellCount = 128;
inline constexpr uint64_t kGpuMarkerFramesBytes = 0xd8;
inline constexpr size_t kPresentSeqRingSize = 64;
inline constexpr size_t kMaxPendingSubmitOps = 512;
inline constexpr uint32_t kInitialFixupBuffers = 128;
inline constexpr size_t kRecUseRingSize = 8192;
inline constexpr uint32_t kUavSlotHashSize = 1024;
inline constexpr uint32_t kUavSlotHashMask = kUavSlotHashSize - 1;
inline constexpr uint64_t kDirectLost = 1ull << 63;
inline constexpr uint8_t kPendUav = 1u << 0;
inline constexpr uint8_t kPendAliased = 1u << 1;
inline constexpr uint8_t kPendUnknown = 1u << 2;
inline constexpr uint8_t kPendDirect = 1u << 3;

struct SyncCellProdState {
    uint64_t cur_gen = 1;
    uint64_t cur_val = 0;
    uint64_t first_sem_in_gen = 0;
    uint32_t last_vk_queue = UINT32_MAX;
    uint64_t last_vk_serial = 0;
    uint64_t last_evicted_gen = 0;
    uint64_t last_evicted_val = 0;
    uint64_t last_evicted_sem = 0;
    uint64_t evicted_max_serial[kMaxQueues]{};
};

struct SyncCellHistory {
    struct Entry {
        uint64_t gen = 0;
        uint64_t value = 0;
        uint64_t sem_val = 0;
        uint32_t vk_queue = 0;
        uint64_t vk_serial = 0;
    };
    static constexpr uint32_t kCap = 16;
    Entry entries[kCap]{};
    uint32_t count = 0;
    uint32_t next = 0;
    bool push(uint64_t gen, uint64_t v, uint64_t sem_val, uint32_t q, uint64_t serial, Entry& evicted) noexcept {
        const bool did_evict = (count == kCap);
        if (did_evict)
            evicted = entries[next];
        entries[next] = {gen, v, sem_val, q, serial};
        next = (next + 1) % kCap;
        if (count < kCap)
            ++count;
        return did_evict;
    }
};

// gfxGpuSync timeline semaphore table (128 cells), FrameFlag semaphore, and host/producer tracking.
struct SyncCellTable {
    VkSemaphore sems[kSyncCellCount]{};
    VkSemaphore frame_flag_sem = VK_NULL_HANDLE;
    std::atomic<const uint64_t*> guest_sync_cells_ptr{nullptr};
    std::atomic<const uint64_t*> guest_flag_cell_ptr{nullptr};
    mutable std::atomic<uint64_t> base{0};
    std::atomic<uint32_t> count{kSyncCellCount};
    mutable std::atomic<uint64_t> frame_flag_cell_va{0};
    std::atomic<const uint64_t*> guest_marker_frames_ptr{nullptr};
    mutable std::atomic<uint64_t> marker_frames_base{0};
    mutable std::atomic<uint64_t> marker_frames_bytes{0};
    std::mutex frame_flag_mutex;
    bool frame_flag_closed = false;
    std::atomic<uint64_t> frame_flag_submitted{0};
    std::atomic<uint64_t> frame_flag_publishes{0};
    std::mutex host_mu;
    std::atomic<uint64_t> gen[kSyncCellCount]{};
    std::atomic<uint64_t> sem_seq[kSyncCellCount]{};
    // Generation in which this cell was observed in a cross-queue wait (producer vk_q != consumer vk_q).
    // Owned exclusively by submit_worker_; automatically invalidated whenever AllocCell bumps `gen[idx]`.
    uint64_t cross_queue_gen[kSyncCellCount]{};
    SyncCellProdState state[kSyncCellCount]{};
    SyncCellHistory history[kSyncCellCount]{};
};

struct PendingPeerExecute {
    uint32_t lane = 0;
    uint32_t vk_q = 0;
    uint64_t submit_seq = 0;
    uint64_t exec_frame = 0;
    uint32_t rec_id = 0;
};

struct PresentSeqEntry {
    uint64_t present_frame = 0;
    uint64_t submit_seq = 0;
};

// Checking-mode peer-execute vs PresentX frame-fence ordering tracker (strict leaf mutex).
struct PeerCheckState {
    mutable std::mutex mu;
    std::vector<PendingPeerExecute> pending;
    PresentSeqEntry present_seq_ring[kPresentSeqRingSize]{};
    std::atomic<uint64_t> checks{0};
    std::atomic<uint64_t> inflight{0};
};

// Per-queue submission/visibility frontier tracking owned by submit_worker_ (atomics readable cross-thread).
struct QueueFrontierState {
    struct PeerBatchMeta {
        uint64_t vk_serial = 0;
        uint64_t pass_mask[4]{};
        bool has_unknown_pass = true;
        bool may_read_images = true;
        bool may_access_buffers = true;
    };
    static constexpr uint32_t kPeerBatchRingCap = 16;

    std::atomic<uint64_t> last_global_fixup_q0{0};
    uint64_t last_seen_fixup_q0[kMaxQueues]{};
    std::atomic<uint64_t> last_peer_handoff_q[kMaxQueues]{};
    uint64_t last_seen_peer_handoff[kMaxQueues][kMaxQueues]{};
    std::atomic<uint64_t> last_arena_fixup_q0{0};
    uint64_t last_seen_arena_fixup_q0[kMaxQueues]{};
    uint64_t last_rt_publish_serial[kMaxQueues]{};
    uint64_t last_seen_rt_publish[kMaxQueues][kMaxQueues]{};
    uint64_t last_waited_peer[kMaxQueues][kMaxQueues]{};
    uint64_t last_waited_rt_reader_tlas[kMaxQueues][kMaxQueues]{};
    uint64_t last_waited_rt_reader_as[kMaxQueues][kMaxQueues]{};
    uint64_t last_rt_reader_serial[kMaxQueues]{};
    uint64_t last_image_reader_serial[kMaxQueues]{};
    PeerBatchMeta recent_batches[kMaxQueues][kPeerBatchRingCap]{};
    uint32_t recent_batch_head[kMaxQueues]{};
    uint32_t recent_batch_count[kMaxQueues]{};
    uint64_t recent_batch_evicted_serial[kMaxQueues]{};
    uint64_t recent_batch_last_recorded[kMaxQueues]{};
};

// Lane-parking queues and Slot-74 marker history (owned exclusively by submit_worker_).
struct LaneParkState {
    std::deque<ParkedItem> parked[kLogicalLanes];
    uint64_t parked_since_ns[kLogicalLanes]{};
    uint64_t park_start_ns[kLogicalLanes]{};
    uint64_t park_cell[kLogicalLanes]{};
    uint64_t park_datum[kLogicalLanes]{};
    uint64_t park_checks[kLogicalLanes]{};
    WaitWakeInfo park_wake[kLogicalLanes]{};
    std::vector<MarkerHistory> marker_writers;
};

// Parked/split writer and UAV/alias/unknown writer-frontier tracker for narrow texture-Map waits.
struct PendingWriterTracker {
    std::atomic<uint64_t> uav_enqueued_seq{0};
    std::atomic<uint64_t> aliased_writer_enqueued_seq{0};
    std::atomic<uint64_t> aliased_writer_q_serial[kMaxQueues]{};
    std::atomic<uint64_t> unknown_writer_enqueued_seq{0};
    std::atomic<uint64_t> unknown_writer_q_serial[kMaxQueues]{};
    std::atomic<uint32_t> count[4]{}; // 0=UAV, 1=Aliased, 2=Unknown, 3=Direct (lock-free fast path)
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<PendingWriterEntry> entries;
    std::atomic<uint64_t> uav_slot_writer_serial[kUavSlotHashSize][kMaxQueues]{};
};

// Unmap / MapTiles-applied callback registries.
struct HookRegistry {
    using UnmapHook = std::function<void(uint64_t va, uint64_t bytes, uint64_t unmap_seq)>;
    using MapTilesUnmapAppliedHook = std::function<void(uint64_t unmap_seq)>;

    std::mutex unmap_mutex;
    std::vector<std::pair<uint64_t, UnmapHook>> unmap;
    uint64_t unmap_next = 1;

    std::mutex batch_unmap_mutex;
    std::vector<std::pair<uint64_t, BatchUnmapHook>> batch_unmap;
    uint64_t batch_unmap_next = 1;

    std::mutex map_tiles_applied_mutex;
    std::vector<std::pair<uint64_t, MapTilesUnmapAppliedHook>> map_tiles_applied;
    uint64_t map_tiles_applied_next = 1;
};

// Unit-test synchronization seams (zero cost in production when unset).
struct SubmitTestSeams {
    std::mutex map_tiles_hook_mu;
    std::function<void()> map_tiles_pre_enqueue_hook;
    std::atomic<VkSemaphore> q0_wait_watch_sem{VK_NULL_HANDLE};
    std::atomic<uint64_t> q0_wait_watch_val{0};
    std::mutex q0_wait_watch_mu;
    std::condition_variable q0_wait_watch_cv;
    std::mutex gate_mutex;
    VkSemaphore gate = VK_NULL_HANDLE;
    uint64_t gate_value = 0;
    bool gate_armed = false;
    std::atomic<void (*)(int)> retire_hook{nullptr};
    std::atomic<void (*)(uint64_t)> image_destroy_hook{nullptr};
    // evict_buffer_views_in_index: after the single `unmap_gen` advance, before taking `view_mutex`.
    std::atomic<void (*)()> buffer_view_evict_hook{nullptr};
    std::mutex detile_hook_mutex;
    std::function<void()> detile_plan_hook;
    std::function<void()> detile_spot_check_after_prepare_hook;
    std::function<void()> cpu_read_retile_hook;
};

// Submission worker pools, reusable fixup/boundary command buffers, per-batch scratch vectors, and family bridge.
struct SubmitBuffersState {
    VkCommandPool submit_pool = VK_NULL_HANDLE;
    VkCommandBuffer batch_host_cb = VK_NULL_HANDLE;
    VkCommandBuffer fault_host_cb = VK_NULL_HANDLE;
    VkCommandPool compute_submit_pool = VK_NULL_HANDLE;
    VkCommandBuffer compute_host_cb = VK_NULL_HANDLE;
    VkCommandBuffer compute_fault_host_cb = VK_NULL_HANDLE;
    std::vector<FixupBuffer> fixups;
    size_t fixup_cursor = 0;
    std::vector<FixupBuffer> compute_fixups;
    size_t compute_fixup_cursor = 0;
    std::vector<VkCommandBufferSubmitInfo> scratch_cbs;
    std::vector<Image*> scratch_init;
    std::vector<std::pair<uint32_t, Image*>> scratch_mapped_storage;
    std::vector<Image*> scratch_cpu_read_images;
    uint64_t family_bridge_value[kMaxQueues]{};
    VkSemaphore family_bridge[kMaxQueues]{};
    // Split geometry's async prologues (perf-frametime, gate 28): forked onto the compute queue after the command
    // buffer index `fork_at` (the culling segment's end) and joined before `join_at` (the stretch's segment).
    struct SplitFork {
        uint32_t fork_at = 0, join_at = 0;
        VkCommandBuffer pre = VK_NULL_HANDLE;
        bool mb = false; // gate 73: an M-b offload segment (the M-b queue; join_at UINT32_MAX = the batch's end)
        uint64_t p3_signal = 0; // gate 79: signals the P3 DLSS timeline at this value; no join in this batch
    };
    std::vector<SplitFork> split_forks; // the batch being assembled
    VkSemaphore split_sem[3]{};         // timelines: [0] graphics -> compute (fork), [1] compute -> graphics (join),
    uint64_t split_sem_value[3]{};      // [2] M-b queue -> graphics (gate 73: its own, as one queue signals it)
};

// Submit-worker FIFO queue, park/unpark coordination, and sequence tracking.
struct SubmitQueueState {
    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable space_cv;
    std::condition_variable drained_cv;
    uint32_t space_waiters = 0;
    std::deque<SubmitOp> queue;
    std::atomic<uint32_t> queued_waiting_executes[kMaxQueues]{};
    std::atomic<uint64_t> marker_queue_scans{0};
    bool worker_busy = false;
    std::atomic<bool> stop_worker{false};
    std::atomic<uint32_t> parked_lanes{0};
    std::atomic<uint64_t> parked_wake_epoch{0};
    std::thread worker_thread;
    std::atomic<uint32_t> worker_tid{0};
    std::atomic<uint64_t> texture_map_narrow_skip{0}, texture_map_narrow_wait{0}, texture_map_fallback_full{0};
    std::atomic<uint64_t> seq_enqueued{0}, seq_processed{0};
    std::atomic<uint32_t> seq_waiters{0};
    std::atomic<uint64_t> map_tiles_epoch{1};
    std::atomic<bool> worker_paused_for_test{false};
};

} // namespace host::gfx::vk_detail
