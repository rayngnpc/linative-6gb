#pragma once

// Opt-in peak-aligned object-lifetime VRAM census for slot-133 placed textures vs slot-70 address views.
// Controlled by GFX_LOG_PLACED_CENSUS=<output_path> (default OFF: zero overhead when unset).
//
// Design invariants:
// - Never acquires any lock or invokes Vulkan/GpuMemory callbacks under CardMemory::mu_.
// - PlacedVramCensus::mu_ is strictly a leaf mutex (no external locks or Vulkan calls while held).
// - Every live image at each snapshot (peak_nonresident, peak_over_budget, end) is keyed by unique monotonic
//   image_id (never subtracting mismatched aggregate counters) and assigned to at most one non-overlapping bucket:
//     (a) never-exposed placements,
//     (b) same-generation compatible distinct full/partial sibling images,
//     (c) excess fine mips in still-needed placements (0 credit for Unknown coverage),
//     (d) release/retirement backlog.

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gfx/gfx_abi.h"
#include "gfx/memory/card_memory.h"
#include "gfx/memory/gpu_memory.h"
#include "gfx/xg_layout.h"

namespace host::gfx {

class VkDeviceContext;
class Image;

extern std::atomic<bool> g_placed_census_enabled;

inline bool placed_census_enabled() noexcept {
    return __builtin_expect(g_placed_census_enabled.load(std::memory_order_relaxed), 0);
}

enum class CensusProducer : uint8_t {
    Unknown = 0,
    Slot133Fresh = 1,
    Slot133Shared = 2,
    Slot133Adopted = 3,
    Slot70Fresh = 4,
    Slot70Replacement = 5,
    Committed = 6,
    Other = 7,
};
const char* census_producer_name(CensusProducer p) noexcept;

enum class CensusAllocKind : uint8_t {
    Unknown = 0,
    Dedicated = 1,
    ImageHeapDedicated = 2,
    ImageHeapSlab = 3,
    RtPoolPlanned = 4,
    PlacedAliasPlanned = 5,
};
const char* census_alloc_kind_name(CensusAllocKind k) noexcept;

enum class CensusZeroOwnerReason : uint8_t {
    None = 0,
    ComRelease = 1,
    DeviceTeardown = 2,
    Destructor = 3,
};

enum CensusExposureBit : uint32_t {
    kCensusExpNone = 0u,
    kCensusExpMetaGetDesc = 1u << 0,
    kCensusExpMetaGetGpuVa = 1u << 1,
    kCensusExpSlot18Srv = 1u << 2,
    kCensusExpSlot19Uav = 1u << 3,
    kCensusExpSlot20Rtv = 1u << 4,
    kCensusExpSlot21Dsv = 1u << 5,
    kCensusExpSlot70Srv = 1u << 6,
    kCensusExpCpuMap = 1u << 7,
    kCensusExpRawAddressCopy = 1u << 8,
    kCensusExpResCopyRead = 1u << 9,
    kCensusExpResCopyWrite = 1u << 10,
    kCensusExpAliasBarrier = 1u << 11,
};

inline constexpr uint32_t kCensusMetaOnlyMask = kCensusExpMetaGetDesc | kCensusExpMetaGetGpuVa;
inline constexpr uint32_t kCensusPixelExposureMask = kCensusExpSlot18Srv | kCensusExpSlot19Uav | kCensusExpSlot20Rtv |
                                                     kCensusExpSlot21Dsv | kCensusExpSlot70Srv | kCensusExpCpuMap |
                                                     kCensusExpRawAddressCopy | kCensusExpResCopyRead |
                                                     kCensusExpResCopyWrite | kCensusExpAliasBarrier;
inline constexpr uint32_t kCensusFullChainExposureMask =
    kCensusExpCpuMap | kCensusExpRawAddressCopy | kCensusExpResCopyRead | kCensusExpResCopyWrite;

struct CensusOffenderRow {
    uint64_t rip = 0;
    std::string rip_symbol;
    CensusProducer producer = CensusProducer::Unknown;
    std::string desc_shape;
    uint64_t image_count = 0;
    uint64_t total_logical_bytes = 0;
    uint64_t candidate_logical_bytes = 0;
    uint64_t bucket_a_bytes = 0;
    uint64_t bucket_b_bytes = 0;
    uint64_t bucket_c_bytes = 0;
    uint64_t bucket_d_bytes = 0;
    uint64_t never_exposed_count = 0;
    uint64_t exposed_count = 0;
    uint64_t host_detiles = 0;
};

struct CensusSnapshotReport {
    std::string label;
    bool present = false;
    uint64_t seq = 0;
    uint64_t t_ns = 0;
    double t_s = 0.0;
    double heap_sample_age_ms = 0.0;
    bool coverage_available = false;

    // Pressure sample / ledger context at this snapshot.
    uint64_t card_bytes = 0;
    uint64_t heap_usage_bytes = 0;
    uint64_t heap_budget_bytes = 0;
    uint64_t not_resident_bytes = 0;
    uint64_t over_budget_bytes = 0;
    uint64_t pending_free_bytes = 0;
    uint64_t streamed_device_bytes = 0;
    uint64_t streamed_slab_used_bytes = 0;
    uint64_t streamed_slab_alloc_bytes = 0;
    uint64_t total_slab_used_bytes = 0;
    uint64_t total_slab_alloc_bytes = 0;

    // Exact live population keyed by unique image_id (no counter subtraction).
    uint64_t live_unique_images = 0;
    uint64_t live_logical_bytes = 0;
    uint64_t live_streamed_images = 0;
    uint64_t live_streamed_bytes = 0;
    uint64_t live_placed_index_ids = 0;
    uint64_t live_placed_index_bytes = 0;
    uint64_t live_placed_guest_filled_ids = 0;
    uint64_t live_placed_guest_filled_bytes = 0;
    uint64_t live_slot70_unique_ids = 0;
    uint64_t live_slot70_keys = 0;
    uint64_t live_slot70_bytes = 0;
    // Exact Venn intersections.
    uint64_t venn_placed_and_slot70_ids = 0;
    uint64_t venn_placed_and_slot70_bytes = 0;
    uint64_t venn_placed_only_no_slot70_ids = 0;
    uint64_t venn_placed_only_no_slot70_bytes = 0;

    // Producer breakdown (unique live IDs & logical bytes).
    std::array<uint64_t, 8> live_by_producer_count{};
    std::array<uint64_t, 8> live_by_producer_bytes{};

    // Non-overlapping candidate buckets (every unique live image_id assigned to AT MOST ONE bucket):
    // (a) Never-exposed guest-filled single-sample placed images (slot 133).
    uint64_t bucket_a_count = 0;
    uint64_t bucket_a_logical_bytes = 0;
    uint64_t bucket_a_meta_only_count = 0;
    uint64_t bucket_a_detiled_count = 0;
    uint64_t bucket_a_host_detiles = 0;
    uint64_t bucket_a_never_ever_count = 0;
    uint64_t bucket_a_never_ever_bytes = 0;
    uint64_t bucket_a_exposed_later_count = 0;
    uint64_t bucket_a_exposed_later_bytes = 0;

    // (b) Same-generation compatible distinct full/partial sibling images.
    uint64_t bucket_b_removable_count = 0;
    uint64_t bucket_b_logical_bytes = 0;
    uint64_t bucket_b_replacement_cost_bytes = 0;
    uint64_t bucket_b_pair_count = 0;
    uint64_t bucket_b_full_sibling_bytes = 0;
    uint64_t bucket_b_partial_sibling_bytes = 0;
    uint64_t bucket_b_full_needs_mip0_pairs = 0;
    uint64_t bucket_b_full_coarse_only_pairs = 0;

    // (c) Excess fine mips in still-needed guest-filled placements (0 credit for Unknown coverage).
    uint64_t bucket_c_image_count = 0;
    uint64_t bucket_c_full_logical_bytes = 0;
    uint64_t bucket_c_reduced_logical_bytes = 0; // replacement allocation cost
    uint64_t bucket_c_excess_logical_bytes = 0;  // removable net bytes (full - reduced)
    uint64_t bucket_c_unmapped_excess_bytes = 0;
    uint64_t bucket_c_mapped_unfilled_excess_bytes = 0;
    uint64_t bucket_c_unknown_zero_credit_count = 0;
    uint64_t bucket_c_unknown_zero_credit_bytes = 0;
    // Coverage breakdown across all live guest-filled slot-133 images (mip 0 status at creation vs snapshot).
    std::array<uint64_t, 4> creation_mip0_cov_count{};
    std::array<uint64_t, 4> creation_mip0_cov_bytes{};
    std::array<uint64_t, 4> pressure_mip0_cov_count{};
    std::array<uint64_t, 4> pressure_mip0_cov_bytes{};
    uint64_t placed_with_mip_residency_rank = 0;

    // (d) Release / retirement backlog (ownerless guest/placed/slot70 images awaiting retirement).
    uint64_t bucket_d_count = 0;
    uint64_t bucket_d_logical_bytes = 0;
    uint64_t bucket_d_gpu_deferred_count = 0;
    uint64_t bucket_d_gpu_deferred_bytes = 0;
    uint64_t bucket_d_epoch_retired_count = 0;
    uint64_t bucket_d_epoch_retired_bytes = 0;
    uint64_t bucket_d_stale_or_recording_count = 0;
    uint64_t bucket_d_stale_or_recording_bytes = 0;
    uint64_t bucket_d_other_ownerless_count = 0;
    uint64_t bucket_d_other_ownerless_bytes = 0;
    // Separate leak diagnostic (NOT double-counted in a/b/c/d): placed_owner > 0 over guest-freed VA.
    uint64_t diag_guest_freed_surviving_owner_count = 0;
    uint64_t diag_guest_freed_surviving_owner_bytes = 0;

    // Retained still-needed live images (everything not in a, b, c_excess, d).
    uint64_t retained_count = 0;
    uint64_t retained_logical_bytes = 0;

    // Slab-level physical reclaimability (slab slack counted at most ONCE per slab).
    uint64_t total_candidate_logical_bytes = 0; // a + b + c_excess + d
    uint64_t exact_fit_dedicated_removable_bytes = 0;
    uint64_t wholly_avoidable_slab_count = 0;
    uint64_t wholly_avoidable_slab_logical_bytes = 0;
    uint64_t wholly_avoidable_slab_capacity_bytes = 0;
    uint64_t known_returnable_device_commitment_bytes = 0; // exact_fit_dedicated + wholly_avoidable_slab_capacity
    uint64_t mixed_slab_count = 0;
    uint64_t mixed_slab_candidate_logical_bytes = 0;
    uint64_t mixed_slab_total_capacity_bytes = 0;
    uint64_t mixed_slab_surviving_bytes = 0;

    // Physical mirror frame intersection under eligible guest-filled placements.
    memory::GpuMemory::MirrorFrameBreakdown mirror_breakdown{};

    // Top 20 (rip, desc_shape) offenders ranked by candidate_logical_bytes.
    std::vector<CensusOffenderRow> top_offenders;
};

struct CensusReport {
    bool enabled = false;
    std::string output_path;
    uint64_t lazy_placed_deferred = 0;
    uint64_t lazy_placed_materialized = 0;
    uint64_t lazy_placed_released_unmaterialized = 0;
    CensusSnapshotReport peak_nonresident;
    CensusSnapshotReport peak_over_budget;
    CensusSnapshotReport end;
    std::string headline_summary;
    std::string full_text;
};

class PlacedVramCensus {
  public:
    PlacedVramCensus() = default;
    ~PlacedVramCensus();

    // Configure from GFX_LOG_PLACED_CENSUS env var (or explicit path for tests). Empty path disables census.
    void configure(memory::CardMemory* card, const std::string& output_path);
    void reset();
    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    const std::string& output_path() const noexcept { return output_path_; }

    // --- Lifecycle hooks (caller checks placed_census_enabled() first; mu_ is strictly a leaf lock) ---
    void on_image_allocated(const Image& img, const D3D12ResourceDesc& orig_desc, memory::MemClass mem_class,
                            CensusAllocKind alloc_kind, uint64_t block_id, uint64_t block_capacity,
                            uint64_t alloc_offset, uint64_t vk_req_bytes);

    void on_slot133_fresh(const Image& img, uint64_t resolved_rip, uint64_t guest_va, uint64_t guest_bytes,
                          const D3D12ResourceDesc& orig_desc, bool wants_guest_pixels, bool is_arena_alias,
                          uint64_t created_unmap_seq, uint64_t created_free_seq,
                          const memory::GpuMemory::PlacementCoverageResult& creation_cov);
    void on_slot133_shared(const Image& img, uint64_t resolved_rip);
    void on_slot133_adopted(const Image& img, uint64_t resolved_rip, const D3D12ResourceDesc& placed_desc);
    void on_committed_created(const Image& img, uint64_t resolved_rip, const D3D12ResourceDesc& orig_desc);
    void on_lazy_placed_deferred() noexcept { lazy_placed_deferred_.fetch_add(1, std::memory_order_relaxed); }
    void on_lazy_placed_materialized() noexcept { lazy_placed_materialized_.fetch_add(1, std::memory_order_relaxed); }
    void on_lazy_placed_released_unmaterialized() noexcept {
        lazy_placed_released_unmaterialized_.fetch_add(1, std::memory_order_relaxed);
    }

    void on_slot70_created(const Image& img, bool is_replacement, uint64_t resolved_rip, uint64_t guest_va,
                           uint64_t guest_bytes, const D3D12ResourceDesc& orig_desc, uint32_t first_mip,
                           bool is_placeholder, bool is_arena_alias, uint32_t base_frame, uint32_t base_frame_gen,
                           uint64_t created_unmap_seq, uint64_t created_free_seq);
    void on_slot70_key_added(const Image& img, uint64_t cache_key, bool is_placed_match, uint64_t resolved_rip);
    void on_slot70_key_removed(const Image& img, uint64_t cache_key, uint8_t eviction_source);
    void on_slot70_tail_trimmed(const Image& img);
    void on_slot70_epoch_retire_enter(const Image& img);
    void on_slot70_epoch_retire_exit(const Image& img);

    void on_placed_owner_release(const Image& img, uint32_t new_owner_count, CensusZeroOwnerReason reason);
    void on_placed_index_change(uint64_t image_id, bool entered);
    void on_stale_change(uint64_t image_id, bool in_stale);
    void on_recording_ref_delta(uint64_t image_id, int32_t delta);
    void on_recording_submitted(uint64_t image_id);
    void on_gpu_retire_enter(uint64_t image_id);
    void on_image_destroyed(uint64_t image_id);

    void on_exposure(Image& img, uint32_t bit, uint32_t req_min_mip = UINT32_MAX, uint32_t req_max_mip = 0);
    void on_host_detile(uint64_t image_id, uint32_t mip_mask);

    void on_guest_free_range(uint64_t gpu_va, uint64_t bytes, uint64_t free_gen, uint64_t free_seq, bool is_block_free);
    void on_mip_residency(uint64_t old_gpu_va, uint64_t res_gpu_va, uint64_t res_bytes, uint8_t completed_rank,
                          uint8_t cap_rank);

    // Called outside CardMemory::mu_ and slot70_mutex (e.g. on submit worker after gpu_memory_.flush()) whenever
    // CardMemory's peak_not_resident_gen or peak_over_budget_gen has advanced.
    void poll_pressure_snapshots(VkDeviceContext& ctx, bool force_sync = false);

    // Captures the end snapshot, computes cached hypothetical reduced-chain Vulkan req bytes, reconstructs all three
    // snapshots (peak_nonresident, peak_over_budget, end), writes the output file (if path non-empty), and returns the
    // full structured report. Idempotent when `once == true`.
    CensusReport finalize(VkDeviceContext& ctx, bool once = true);
    bool emitted() const noexcept { return emitted_.load(std::memory_order_acquire); }

  private:
    enum class TransitionKind : uint8_t {
        PlacedOwnerDelta = 1, // val = new count, reason = CensusZeroOwnerReason (on 0) or producer
        PlacedIndex = 3,      // val = 1 enter / 0 exit
        Slot70KeyDelta = 4,   // val = 1 add / 0 remove, reason = EvictionSource, aux = key
        Slot70Epoch = 5,      // val = 1 enter / 0 exit
        TailTrimmed = 6,      // val = 1
        StaleState = 7,       // val = 1 enter / 0 exit
        RecordingDelta = 8,   // val = 1 add / 0 sub
        GpuRetireEnter = 9,   // val = 1
        Exposure = 10,        // val = bit, aux = (uint64_t(min_mip) << 32) | max_mip
        HostDetile = 11,      // val = mip_mask
        LastSubmit = 12,      // aux = t_ns
        GuestFreed = 13,      // aux = free_gen
        ProducerTag = 14,     // val = CensusProducer, aux = resolved_rip
    };

    struct LifeTransition {
        uint64_t seq = 0;
        uint64_t aux = 0;
        uint32_t val = 0;
        TransitionKind kind = TransitionKind::PlacedOwnerDelta;
        uint8_t reason = 0;
    };

    struct ImageRecord {
        uint64_t image_id = 0;
        uint64_t create_seq = 0;
        uint64_t create_ns = 0;
        uint64_t destroy_seq = 0;
        uint64_t destroy_ns = 0;

        CensusProducer producer = CensusProducer::Unknown;
        uint64_t create_rip = 0;
        uint64_t slot133_rip = 0;
        uint64_t guest_va = 0;
        uint64_t guest_bytes = 0;
        uint32_t created_base_frame = 0;
        uint32_t created_base_frame_gen = 0;
        uint64_t created_unmap_seq = 0;
        uint64_t created_free_seq = 0;

        D3D12ResourceDesc orig_desc{};
        uint32_t first_mip = 0;
        bool contents_from_guest = false;
        bool is_arena_alias = false;
        bool is_placeholder = false;

        memory::MemClass mem_class = memory::MemClass::Texture;
        CensusAllocKind alloc_kind = CensusAllocKind::Unknown;
        uint64_t block_id = 0;
        uint64_t block_capacity = 0;
        uint64_t alloc_offset = 0;
        uint64_t vk_req_bytes = 0;

        bool has_creation_cov = false;
        memory::GpuMemory::PlacementCoverageResult creation_cov{};
        std::vector<memory::GpuMemory::PlacementMipSpan> mip_spans;

        std::vector<LifeTransition> transitions;
    };

    struct GuestFreeRecord {
        uint64_t seq = 0;
        uint64_t gpu_va = 0;
        uint64_t bytes = 0;
        uint64_t free_gen = 0;
        uint64_t free_seq = 0;
        bool is_block_free = false;
    };

    struct MipResidencyRecord {
        uint64_t seq = 0;
        uint64_t old_gpu_va = 0;
        uint64_t res_gpu_va = 0;
        uint64_t res_bytes = 0;
        uint8_t completed_rank = 0;
        uint8_t cap_rank = 0;
    };

    struct CoverageSnapshot {
        bool valid = false;
        uint64_t peak_gen = 0;
        uint64_t census_seq = 0;
        uint64_t t_ns = 0;
        memory::CardMemory::PressureSample pressure{};
        std::unordered_map<uint64_t, memory::GpuMemory::PlacementCoverageResult> by_image_id;
        memory::GpuMemory::MirrorFrameBreakdown mirror{};
    };

    struct ReducedDescKey {
        uint32_t dimension = 0;
        uint32_t dxgi_format = 0;
        uint32_t flags = 0;
        uint32_t samples = 1;
        uint32_t layout = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint16_t depth_or_array_size = 1;
        uint16_t mip_levels = 1;
        bool operator==(const ReducedDescKey&) const = default;
    };
    struct ReducedDescKeyHash {
        size_t operator()(const ReducedDescKey& k) const noexcept;
    };

    uint64_t next_seq() noexcept;
    static uint64_t monotonic_ns() noexcept;
    CoverageSnapshot capture_coverage_snapshot(VkDeviceContext& ctx, bool try_lock_only);
    CensusSnapshotReport
    build_snapshot_report(const char* label, uint64_t snap_seq, uint64_t snap_ns, uint64_t init_ns,
                          const memory::CardMemory::PressureSample& ps, const CoverageSnapshot* cov_snap,
                          const std::unordered_map<uint64_t, ImageRecord>& records,
                          const std::vector<GuestFreeRecord>& guest_frees,
                          const std::vector<MipResidencyRecord>& mip_res, VkDeviceContext& ctx,
                          std::unordered_map<ReducedDescKey, uint64_t, ReducedDescKeyHash>& req_cache) const;
    static std::string format_full_report(const CensusReport& report);
    static std::string format_headline_summary(const CensusReport& report);

    std::atomic<bool> enabled_{false};
    std::atomic<bool> emitted_{false};
    memory::CardMemory* card_ = nullptr;
    std::atomic<uint64_t> fallback_seq_{0};
    std::string output_path_;

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, ImageRecord> records_;
    std::vector<GuestFreeRecord> guest_frees_;
    std::vector<MipResidencyRecord> mip_residencies_;
    std::atomic<uint64_t> captured_nr_gen_{0};
    std::atomic<uint64_t> captured_ob_gen_{0};
    std::atomic<uint64_t> lazy_placed_deferred_{0};
    std::atomic<uint64_t> lazy_placed_materialized_{0};
    std::atomic<uint64_t> lazy_placed_released_unmaterialized_{0};
    CoverageSnapshot peak_nr_cov_;
    CoverageSnapshot peak_ob_cov_;
    std::optional<CensusReport> last_report_;
};

} // namespace host::gfx
