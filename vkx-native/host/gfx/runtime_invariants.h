#pragma once

// Checking-mode runtime rendering invariants (Part 2):
//   1. Detile unmapped / zero-BDA source page reads (vk_detile.cpp)
//   2. Indirect draw / DispatchMesh / ExecuteIndirect argument-buffer validation & producer->consumer barrier checks
//      (vk_translate.cpp + vk_submit.cpp)
//   3. Aliased / placed uninitialized-read telemetry & ScopedSegmentBarriers read-after-write gap checks
//      (vk_translate.cpp + vk_submit.cpp)
//
// Zero-overhead design: every call site short-circuits on a single relaxed atomic load
// (`RuntimeInvariants::enabled()`), which is false by default when `--no-checking` is active and `GFX_CHECK_INVARIANTS`
// is unset. Controlled by `GFX_CHECK_INVARIANTS=0|1|stop` (and automatically enabled in `--checking` mode unless set to
// `0`).

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

#include "gfx/memory/gpu_memory.h"
#include "gfx/vk_config.h"
#include "gfx/xg_layout.h"

namespace host::gfx {

class RuntimeInvariants {
  public:
    static constexpr uint32_t kMaxUniqueLogs = 32;
    static constexpr uint32_t kMaxTrackedQueues = 5;
    static constexpr size_t kMaxSegmentMetaEntries = 8192;
    static constexpr size_t kMaxQueueWriteRanges = 256;
    // Maximum declared byte span of a compute table buffer UAV recorded for indirect-argument overlap checks.
    // Dedicated indirect-argument buffers are small (12 B..a few KiB); larger views are multi-frame / sub-allocated
    // shared rings (e.g. double-buffered +0x60000 frame slices) whose declared view covers unrelated offsets written
    // concurrently on other queues or sibling dispatches. Exact transfer writes (CopyBuffer/CopyMemory/WriteDword/
    // ResolveQueryData) always write every byte of their span and are never size-capped.
    static constexpr uint64_t kMaxTrackedUavWriteBytes = 64ull * 1024ull;

    enum class Kind : uint8_t {
        DetileUnmappedPageRead = 0,
        IndirectUnmappedArgBuf = 1,
        IndirectMissingBarrier = 2,
        UninitializedAliasRead = 3,
        ScopedBarrierReadAfterWriteGap = 4,
    };

    struct Counts {
        uint64_t detile_unmapped_page_reads = 0;
        uint64_t indirect_unmapped_arg_buf = 0;
        uint64_t indirect_missing_barrier = 0;
        uint64_t uninitialized_alias_reads = 0;
        uint64_t scoped_barrier_read_after_write_gap = 0;

        uint64_t total() const noexcept {
            return detile_unmapped_page_reads + indirect_unmapped_arg_buf + indirect_missing_barrier +
                   uninitialized_alias_reads + scoped_barrier_read_after_write_gap;
        }
    };

    // Checked vs skipped/truncated coverage denominators (E3): every run with total=0 reports what was actually
    // inspected and what was omitted due to size caps, inline metadata truncation, slot collisions, or ring evictions.
    struct Coverage {
        uint64_t detile_pages_checked = 0;
        uint64_t indirect_arg_checks = 0;
        uint64_t indirect_checks_evaluated = 0;
        uint64_t scoped_barrier_checks_evaluated = 0;
        uint64_t segments_recorded = 0;
        uint64_t segments_dropped = 0;
        uint64_t written_ranges_recorded = 0;
        uint64_t written_ranges_skipped_oversize = 0;
        uint64_t written_ranges_truncated = 0;
        uint64_t queue_write_ranges_evicted = 0;
        uint64_t indirect_ranges_recorded = 0;
        uint64_t indirect_ranges_truncated = 0;
    };

    struct DevRange {
        uint64_t lo = 0;
        uint64_t hi = 0; // exclusive
    };

    // Per-segment metadata recorded during Close() (vk_translate.cpp) and inspected at queue admission
    // (vk_submit.cpp) for cross-queue indirect sync and ScopedSegmentBarriers RAW coverage checks.
    struct SegmentMeta {
        bool used_scoped_entry = false;
        bool compute_family = false;
        bool had_full_barrier = false;
        bool wrote_depth = false;
        bool wrote_storage = false;
        bool read_compute = false;
        bool read_gfx = false;
        bool read_depth_att = false;
        bool read_indirect = false;
        bool first_compute_had_depth_src = true;
        bool first_compute_had_storage_src = true;
        bool first_gfx_had_depth_src = true;
        bool first_gfx_had_storage_src = true;
        bool first_dsv_had_depth_src = true;
        bool first_indirect_had_storage_src = true;
        std::vector<DevRange> written_dev_ranges;
        std::vector<DevRange> indirect_read_dev_ranges;
        uint32_t written_ranges_skipped_oversize = 0;
    };

    // Pure POD view of Image::AliasRegion so alias-coverage checks remain decoupled from vk_backend.h.
    struct AliasRegionSpec {
        uint16_t base_mip = 0;
        uint16_t mip_count = 0;
        uint16_t base_layer = 0;
        uint16_t layer_count = 0;
        uint32_t x0 = 0;
        uint32_t y0 = 0;
        uint32_t x1 = 0;
        uint32_t y1 = 0;
        uint8_t aspects = 0;
    };

    static RuntimeInvariants& instance() noexcept;

    // Single atomic fast-path gate (zero overhead when disabled).
    static bool enabled() noexcept { return enabled_.load(std::memory_order_relaxed); }
    static bool stop_on_violation() noexcept { return stop_on_violation_.load(std::memory_order_relaxed); }

    void set_enabled(bool on) noexcept;
    void set_stop_on_violation(bool on) noexcept;
    // DiagConfig::check_invariants (GFX_CHECK_INVARIANTS 0/1/stop); Auto: on in the checking build (`checking_mode`).
    void configure_for_device(bool checking_mode, InvariantsMode mode = InvariantsMode::Auto) noexcept;
    // Resets all counters, unique-log dedup state, and per-queue/segment tracking (for tests).
    void reset() noexcept;

    Counts counts() const noexcept;
    Coverage coverage() const noexcept;
    uint32_t unique_logged_count() const noexcept;

    // Evaluates whether a declared compute table UAV write span should be tracked (<= kMaxTrackedUavWriteBytes).
    // When enabled() and span_bytes > kMaxTrackedUavWriteBytes, increments written_ranges_skipped_oversize and
    // returns false so skipped coarse rings remain visible in the summary denominator.
    bool should_track_uav_write(uint64_t span_bytes) noexcept;
    void note_written_range_skipped_oversize(uint64_t count = 1) noexcept;

    // --- Invariant 1: Detile unmapped-page / zero-BDA source reads (vk_detile.cpp)
    // Validates every page covered by dirty resident mip spans (excluding `prefix` padding before
    // `guest_layout_offset`) against `page_bdas`. Returns the number of unmapped pages detected.
    uint32_t check_detile_paged_source(uint64_t image_id, uint64_t guest_va, uint64_t guest_bytes,
                                       uint64_t guest_layout_offset, uint32_t first_mip, uint32_t dirty_mip_mask,
                                       uint64_t origin, uint64_t layout_va_offset, uint64_t prefix,
                                       const XgLayoutSpans& xg_spans, const std::vector<uint64_t>& page_bdas);

    void note_detile_unmapped_page(uint64_t image_id, uint64_t guest_va, uint32_t first_mip, uint32_t dirty_mip_mask,
                                   uint64_t page_index, uint64_t page_offset, size_t table_pages);

    // --- Invariant 2: Indirect draw / DispatchMesh / ExecuteIndirect checks (vk_translate.cpp + vk_submit.cpp)
    // Validates an indirect argument or count buffer's mapping and resolved span. Returns true if valid.
    bool check_indirect_arg_span(uint64_t va, uint64_t bytes, bool is_count, const char* kind, memory::Row row_start,
                                 memory::Row row_end, const char* pool_name, bool has_buffer, uint64_t resolved_bytes);

    void note_indirect_unmapped_arg(uint64_t va, uint64_t bytes, bool is_count, const char* kind, const char* reason);

    void note_indirect_missing_barrier(uint64_t arg_va, uint64_t dev_va, uint64_t bytes, bool is_count,
                                       const char* kind, const char* scope, uint32_t producer_mask_or_queue,
                                       uint32_t consumer_queue = 0);

    // --- Invariant 3a: Aliased / placed uninitialized reads (vk_submit.cpp)
    void note_uninitialized_alias_read(uint64_t image_id, uint64_t guest_va, uint32_t dxgi_format,
                                       uint64_t spoiled_by_id, uint64_t spoiled_by_va, const char* what,
                                       const AliasRegionSpec& region, bool allow_stop = true);

    // Pure region-coverage check matching replay_alias_events semantics (shared by vk_submit.cpp and tests).
    static bool alias_region_covered(uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                                     uint8_t image_aspects, bool alias_initialised,
                                     const std::vector<AliasRegionSpec>& init_regions,
                                     const AliasRegionSpec& read_region);
    static bool alias_region_full_image(uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                                        uint8_t image_aspects, const AliasRegionSpec& r);
    static bool alias_region_contains(uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                                      uint8_t image_aspects, const AliasRegionSpec& outer,
                                      const AliasRegionSpec& inner);
    // Decodes a D3D12_BARRIER_SUBRESOURCE_RANGE (all-subresources sentinel 0xFFFFFFFFu, flattened single subresource
    // when num_mips == 0, or explicit [mip, slice, plane] box clamped to image bounds) into an AliasRegionSpec.
    // Returns false when the decoded range is empty or out of bounds.
    static bool decode_enhanced_subresource_range(uint32_t mips, uint32_t layers, uint8_t image_aspects,
                                                  uint32_t index_or_first_mip, uint32_t num_mips, uint32_t first_slice,
                                                  uint32_t num_slices, uint32_t first_plane, uint32_t num_planes,
                                                  AliasRegionSpec& out) noexcept;
    // Subresource-scoped discard invalidation: subtracts discard_region from (alias_initialised, init_regions)
    // across (aspects, mips, layers) while preserving untouched subresources and their initialized rectangles.
    // Returns false when discard_region is empty for the target image.
    static bool alias_region_discard(uint32_t mips, uint32_t layers, uint8_t image_aspects, bool& alias_initialised,
                                     std::vector<AliasRegionSpec>& init_regions, const AliasRegionSpec& discard_region);

    // --- Invariant 3b: Cross-queue indirect sync & ScopedSegmentBarriers RAW gap checks
    void note_scoped_barrier_gap(uint32_t vk_queue, uint32_t rec_id, uint32_t seg_idx, const char* detail);

    void record_segment_meta(uint32_t rec_id, uint32_t seg_idx, SegmentMeta&& meta);

    // Called at batch admission/submission in vk_submit.cpp (only when enabled()).
    struct SubmittedSegmentRef {
        uint32_t rec_id = 0;
        uint32_t seg_idx = 0;
        bool compute_family = false;
    };
    void on_batch_submit(uint32_t vk_queue, uint64_t vk_serial, const SubmittedSegmentRef* segs, size_t seg_count,
                         const VkSemaphoreSubmitInfo* waits, size_t wait_count, const VkSemaphore* queue_timelines,
                         uint32_t queue_count, const uint64_t* queue_completed = nullptr);
    // Records cross-queue semaphore waits on a queue submission that carries no recording segments (e.g. an async
    // queue's q0 fixup submission waiting on q1..q4 timelines, or an extra-CB-only submission).
    void on_queue_waits(uint32_t vk_queue, const VkSemaphoreSubmitInfo* waits, size_t wait_count,
                        const VkSemaphore* queue_timelines, uint32_t queue_count);

    // Barrier stage/access helpers (also usable in unit tests).
    static bool dst_covers_indirect(VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept;
    static bool barrier_covers_depth_to_stage(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                              VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                                              VkPipelineStageFlags2 want_dst_stage,
                                              VkAccessFlags2 want_dst_access) noexcept;
    static bool barrier_covers_storage_to_stage(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                                                VkPipelineStageFlags2 want_dst_stage,
                                                VkAccessFlags2 want_dst_access) noexcept;

    // Formatting & shutdown reporting.
    std::string format_summary() const;
    void dump_summary(FILE* out = stderr) const;

  private:
    RuntimeInvariants() noexcept;

    void record_violation(Kind kind, uint64_t unique_key, const std::string& message, bool allow_stop = true);
    void apply_queue_waits_locked(uint32_t vk_queue, const VkSemaphoreSubmitInfo* waits, size_t wait_count,
                                  const VkSemaphore* queue_timelines, uint32_t queue_count) noexcept;

    static uint64_t make_seg_key(uint32_t rec_id, uint32_t seg_idx) noexcept {
        return (uint64_t(rec_id) << 16) | uint64_t(seg_idx & 0xFFFFu);
    }

    static std::atomic<bool> enabled_;
    static std::atomic<bool> stop_on_violation_;

    std::atomic<uint64_t> detile_unmapped_page_reads_{0};
    std::atomic<uint64_t> indirect_unmapped_arg_buf_{0};
    std::atomic<uint64_t> indirect_missing_barrier_{0};
    std::atomic<uint64_t> uninitialized_alias_reads_{0};
    std::atomic<uint64_t> scoped_barrier_read_after_write_gap_{0};

    // Lock-free coverage / skipped / truncated denominators (E3).
    std::atomic<uint64_t> detile_pages_checked_{0};
    std::atomic<uint64_t> indirect_arg_checks_{0};
    std::atomic<uint64_t> indirect_checks_evaluated_{0};
    std::atomic<uint64_t> scoped_barrier_checks_evaluated_{0};
    std::atomic<uint64_t> segments_recorded_{0};
    std::atomic<uint64_t> segments_dropped_{0};
    std::atomic<uint64_t> written_ranges_recorded_{0};
    std::atomic<uint64_t> written_ranges_skipped_oversize_{0};
    std::atomic<uint64_t> written_ranges_truncated_{0};
    std::atomic<uint64_t> queue_write_ranges_evicted_{0};
    std::atomic<uint64_t> indirect_ranges_recorded_{0};
    std::atomic<uint64_t> indirect_ranges_truncated_{0};

    mutable std::mutex log_mutex_;
    std::unordered_set<uint64_t> logged_keys_;
    uint32_t unique_logged_{0};

    static constexpr size_t kSegMetaSlots = 8192;
    static constexpr size_t kMaxInlineWrittenRanges = 48;
    static constexpr size_t kMaxInlineIndirectRanges = 24;

    struct SegMetaPod {
        bool used_scoped_entry = false;
        bool compute_family = false;
        bool had_full_barrier = false;
        bool wrote_depth = false;
        bool wrote_storage = false;
        bool read_compute = false;
        bool read_gfx = false;
        bool read_depth_att = false;
        bool read_indirect = false;
        bool first_compute_had_depth_src = true;
        bool first_compute_had_storage_src = true;
        bool first_gfx_had_depth_src = true;
        bool first_gfx_had_storage_src = true;
        bool first_dsv_had_depth_src = true;
        bool first_indirect_had_storage_src = true;
        uint8_t written_count = 0;
        uint8_t indirect_count = 0;
        DevRange written[kMaxInlineWrittenRanges]{};
        DevRange indirect_read[kMaxInlineIndirectRanges]{};
    };
    struct SegMetaSlot {
        std::atomic<uint64_t> seq{0}; // even = stable, odd = writer active (lock-free Close path)
        uint64_t key = 0;
        SegMetaPod meta{};
    };

    struct QueueWriteRecord {
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t serial = 0;
    };
    struct QueueTrackState {
        bool wrote_depth = false;
        bool wrote_storage = false;
        std::deque<QueueWriteRecord> writes;
        uint64_t synced_from[kMaxTrackedQueues]{};
    };

    // Lock-free direct-mapped segment metadata table so recording threads never take a mutex in Close().
    std::unique_ptr<SegMetaSlot[]> seg_slots_;
    mutable std::mutex track_mutex_;
    QueueTrackState queue_state_[kMaxTrackedQueues]{};
};

} // namespace host::gfx
