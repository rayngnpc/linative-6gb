#pragma once

// Checking-mode-only Slot 2 demand-free-while-in-flight verifier.
//
// Tracks exact Slot 2 guest VA intervals `[lo, hi)` accessed by queued-not-yet-submitted and
// submitted in-flight GPU work across queues `q0..q4`, and verifies on every individual Slot 2
// free (`memory.slot2_demand_free`) that no queued or incomplete GPU submission overlaps the
// freed allocation span.
//
// Invariants:
//  - Zero overhead when `--checking` is off: every hot path gates on a single relaxed atomic
//    `enabled_` load with zero allocations and zero mutex acquisitions.
//  - Exact VA interval isolation: tracks `[va, va + bytes)` rather than 64 MiB chunk granularity,
//    so freeing sibling allocation B in the same 64 MiB chunk while A is in flight never triggers
//    a false positive.
//  - Strict leaf mutex: `mu_` and `map_mu_` never call Vulkan or acquire any other host lock.
//    `vkGetSemaphoreCounterValue` is always queried outside `mu_` before emitting a hazard so
//    already-completed GPU submissions never false-positive.

#include <vulkan/vulkan.h>

#include "os/thread_safety.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace host::gfx::memory {

struct Slot2Interval {
    uint64_t lo = 0; // inclusive guest VA
    uint64_t hi = 0; // exclusive guest VA (lo < hi)
};

// Descriptor-table slot reference kept alive while an Execute is queued or parked so volatile descriptors
// populated after ExecuteCommandLists (or after a mid-Execute split) are still visible to `check_free`.
struct Slot2PendingDescSlot {
    const uint32_t* slot_base = nullptr;
    uint8_t kind = 0; // matches Recording::Segment::PoolDescSlot::kind (4=BufferRead 16B, else 32B)
};

struct Slot2CheckingStats {
    uint64_t checks = 0;
    uint64_t hazards = 0;
    uint64_t active_intervals = 0;
    uint64_t peak_active_intervals = 0;
    uint64_t queued_submissions = 0;
    uint64_t overflow_coalesces = 0;
};

class Slot2Checking {
  public:
    static constexpr uint32_t kMaxQueues = 8;
    static constexpr size_t kMaxMappedSpans = 128;
    static constexpr size_t kMaxSubmittedPerQueue = 16384;

    using CompletedQueryFn = uint64_t (*)(void* ctx, uint32_t vk_q);
    using ResolveDescImageFn = bool (*)(void* ctx, uint32_t raw_idx, uint64_t& out_gva, uint64_t& out_bytes);

    Slot2Checking() = default;
    ~Slot2Checking() = default;
    Slot2Checking(const Slot2Checking&) = delete;
    Slot2Checking& operator=(const Slot2Checking&) = delete;

    // ---- Enable gate & Slot 2 guest VA range
    void set_enabled(bool on) noexcept HOST_EXCLUDES(mu_, map_mu_);
    bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }

    void set_range(uint64_t base, uint64_t bytes) noexcept;
    void clear_range() noexcept;

    bool contains_va(uint64_t va) const noexcept {
        if (!enabled_.load(std::memory_order_relaxed))
            return false;
        const uint64_t lo = slot2_lo_.load(std::memory_order_acquire);
        return lo != 0 && va >= lo && va < slot2_hi_.load(std::memory_order_relaxed);
    }

    // Clips `[va, va + bytes)` to the active Slot 2 VA range. Returns false (with zero locks)
    // when checking is disabled, no Slot 2 range is active, or the span does not overlap Slot 2.
    bool clip_to_range(uint64_t va, uint64_t bytes, uint64_t& out_lo, uint64_t& out_hi) const noexcept {
        if (!enabled_.load(std::memory_order_relaxed) || !bytes)
            return false;
        const uint64_t lo = slot2_lo_.load(std::memory_order_acquire);
        if (!lo)
            return false;
        const uint64_t hi = slot2_hi_.load(std::memory_order_relaxed);
        const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
        if (va >= hi || end <= lo)
            return false;
        out_lo = va > lo ? va : lo;
        out_hi = end < hi ? end : hi;
        return out_lo < out_hi;
    }

    // ---- Device-address (BDA) -> guest VA mapping for committed Slot 2 spans (DescriptorScan V#s)
    // No-op when checking is disabled; rebuilt from live regions via clear_mapped_spans()/seed_span_mapped() on enable.
    void note_span_mapped(uint64_t guest_va, uint64_t dev_va, uint64_t bytes) noexcept HOST_EXCLUDES(map_mu_);
    void seed_span_mapped(uint64_t guest_va, uint64_t dev_va, uint64_t bytes) noexcept HOST_EXCLUDES(map_mu_);
    void note_span_unmapped(uint64_t guest_va) noexcept HOST_EXCLUDES(map_mu_);
    void clear_mapped_spans() noexcept HOST_EXCLUDES(map_mu_);
    bool guest_span_for_device(uint64_t dev_va, uint64_t bytes, uint64_t& out_lo, uint64_t& out_hi) const noexcept
        HOST_EXCLUDES(map_mu_);

    // ---- Timeline semaphore binding, device-loss closure & completion hints (strictly outside leaf mutex)
    void set_reader_semaphores(VkDevice device, const VkSemaphore* sems, uint32_t count) noexcept;
    void set_completed_query_for_test(CompletedQueryFn fn, void* ctx) noexcept;
    void set_desc_image_resolver(ResolveDescImageFn fn, void* ctx) noexcept;
    void advance_completed(uint32_t vk_q, uint64_t completed) noexcept;
    void note_device_lost() noexcept HOST_EXCLUDES(mu_);
    bool device_lost() const noexcept { return device_lost_.load(std::memory_order_acquire); }

    // ---- Sorted, disjoint interval helper for per-segment / per-batch collection
    static void append_interval(std::vector<Slot2Interval>& dst, uint64_t lo, uint64_t hi);
    static void merge_intervals_into(std::vector<Slot2Interval>& dst, const std::vector<Slot2Interval>& src);

    // ---- Submission lifecycle hooks (no-ops when checking is disabled or device is lost)
    // Registers queued-not-yet-submitted intervals and/or pending descriptor slots at ExecuteCommandLists; returns a
    // non-zero token to release via `note_submitted` or `note_cancelled` (or 0 when disabled / empty).
    uint64_t note_queued(std::vector<Slot2Interval> intervals, std::vector<Slot2PendingDescSlot> desc_slots = {})
        HOST_EXCLUDES(mu_);

    // Transitions a submission to in-flight `(vk_q, vk_serial)` and atomically releases (or
    // shrinks, for split/parked batches) `queued_token`.
    // When `remaining_queued` or `remaining_desc_slots` is non-empty, keeps or allocates a queued token covering the
    // remaining unsubmitted segments (so an Execute whose initial scan was empty still pins volatile descriptors across
    // splits). Otherwise erases `queued_token` and returns 0.
    uint64_t note_submitted(uint64_t queued_token, std::vector<Slot2Interval> intervals, uint32_t vk_q,
                            uint64_t vk_serial, uint64_t hint_completed = 0,
                            std::vector<Slot2Interval>* remaining_queued = nullptr,
                            std::vector<Slot2PendingDescSlot>* remaining_desc_slots = nullptr) HOST_EXCLUDES(mu_);

    // Cancels a queued-pending token on device loss / abort without submission.
    void note_cancelled(uint64_t queued_token) noexcept HOST_EXCLUDES(mu_);

    // ---- Free verifier hook (called from slot2_demand_free for every non-CPU-only Slot 2 free)
    // Checks queued-pending intervals and in-flight submitted intervals (querying live timeline
    // semaphore counters outside `mu_` before emitting `mem.slot2_free_in_flight`).
    void check_free(uint64_t va, uint64_t bytes, uint64_t caller_pc = 0) noexcept HOST_EXCLUDES(mu_, map_mu_);

    // Explicitly prunes completed submitted intervals using `cached_completed_`.
    void prune_completed() noexcept HOST_EXCLUDES(mu_);

    // Clears all tracked intervals, stats, and cached completion state (keeps mapped spans & semaphores).
    void clear_tracking() noexcept HOST_EXCLUDES(mu_);
    // Full reset (clears tracking, range, mapped spans, and test query callback).
    void reset() noexcept HOST_EXCLUDES(mu_, map_mu_);

    Slot2CheckingStats stats() const noexcept;

  private:
    struct MappedSpan {
        uint64_t guest_va = 0;
        uint64_t dev_lo = 0;
        uint64_t dev_hi = 0;
    };

    struct SubmittedInterval {
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t serial = 0;
    };

    struct QueuedEntry {
        std::vector<Slot2Interval> intervals;
        std::vector<Slot2PendingDescSlot> desc_slots;
    };

    struct QueryResult {
        uint64_t value = 0;
        bool lost = false;
    };

    static void coalesce_sorted(std::vector<Slot2Interval>& intervals);
    QueryResult query_completed_unlocked(uint32_t vk_q) const noexcept HOST_EXCLUDES(mu_);
    bool resolve_pending_desc_slot_unlocked(const Slot2PendingDescSlot& slot, uint64_t& out_lo,
                                            uint64_t& out_hi) const noexcept HOST_EXCLUDES(mu_, map_mu_);
    void update_cached_completed(uint32_t vk_q, uint64_t value) noexcept;
    void recompute_active_locked() noexcept HOST_REQUIRES(mu_);
    void prune_queue_locked(uint32_t vk_q, uint64_t done) noexcept HOST_REQUIRES(mu_);

    std::atomic<bool> enabled_{false};
    mutable std::atomic<bool> device_lost_{false};
    std::atomic<uint64_t> slot2_lo_{0};
    std::atomic<uint64_t> slot2_hi_{0};

    // Device-to-guest mapping (leaf mutex `map_mu_`, fast atomic bounding-box pre-filter).
    mutable host::os::CheckedMutex map_mu_;
    std::atomic<uint64_t> dev_min_{UINT64_MAX};
    std::atomic<uint64_t> dev_max_{0};
    std::vector<MappedSpan> mapped_spans_ HOST_GUARDED_BY(map_mu_);

    // Timeline semaphore handles (queried strictly outside `mu_`, Dekker-drained on clear).
    std::atomic<VkDevice> vk_device_{VK_NULL_HANDLE};
    std::atomic<uint32_t> reader_sem_count_{0};
    std::atomic<VkSemaphore> reader_sems_[kMaxQueues]{};
    mutable std::atomic<uint32_t> active_sem_queries_{0};
    std::atomic<CompletedQueryFn> completed_query_fn_{nullptr};
    std::atomic<void*> completed_query_ctx_{nullptr};
    std::atomic<ResolveDescImageFn> desc_image_resolver_{nullptr};
    std::atomic<void*> desc_image_resolver_ctx_{nullptr};
    mutable std::atomic<uint32_t> active_img_resolves_{0};
    mutable std::atomic<uint64_t> cached_completed_[kMaxQueues]{};

    // Interval tracking state (strict leaf mutex `mu_`: never calls Vulkan or takes other locks).
    mutable host::os::CheckedMutex mu_;
    uint64_t next_token_ HOST_GUARDED_BY(mu_) = 1;
    uint64_t state_epoch_ HOST_GUARDED_BY(mu_) =
        0; // bumped on queued/submitted/cancelled transitions for check_free re-verification
    std::unordered_map<uint64_t, QueuedEntry> queued_ HOST_GUARDED_BY(mu_);
    std::vector<SubmittedInterval> submitted_[kMaxQueues] HOST_GUARDED_BY(mu_);

    // Atomic stats (lock-free snapshots for stop report).
    std::atomic<uint64_t> checks_{0};
    std::atomic<uint64_t> hazards_{0};
    std::atomic<uint64_t> active_intervals_{0};
    std::atomic<uint64_t> peak_active_intervals_{0};
    std::atomic<uint64_t> queued_submissions_{0};
    std::atomic<uint64_t> overflow_coalesces_{0};
};

} // namespace host::gfx::memory
