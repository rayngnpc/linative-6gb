#pragma once

// Diagnostic, telemetry, breadcrumb, bindless-check, detile spot-checker, mesh-indirect safe range,
// direct CPU-readback bounds, and DLSS test-seam record structures used by VkDeviceContext.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "gfx/gfx_abi.h"
#include "gfx/ngx_dlss.h"
#include "gfx/vk_config.h"
#include "gfx/vk_resources.h"

namespace host::gfx {

class VkDeviceContext;
struct Recording;

namespace vk_detail {

// What asked for a texture over game memory to be detiled again, counted per request for the stop summary.
enum class RedetileSource : uint8_t { Unmap, Count };

struct Breadcrumb {
    uint32_t finished, rec_id;
};

inline constexpr uint32_t kBreadcrumbSlots = 16384; // far more than the recordings in flight

struct BreadcrumbState {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    volatile Breadcrumb* map = nullptr;
    mutable std::atomic<uint64_t> recorded{0};          // markers recorded into command buffers (tests)
    mutable std::atomic<uint64_t> barriers_recorded{0}; // GFX_BREADCRUMBS=full serialization barriers
    std::atomic<uint32_t> next{0};
    std::atomic<uint8_t> mode{uint8_t(BreadcrumbMode::List)};
};

// An in-flight recording whose breadcrumb stops before its last operation with card work: on each queue's oldest
// submission every such recording (started or not), on later ones only those that started (a later submission can
// run first when it waits on another queue, or its queue's front waits on one). Caller holds completion_.mutex.
struct UnfinishedRecording {
    uint32_t queue = 0;
    size_t entry = 0; // index into completion_.in_flight[queue]
    const Recording* rec = nullptr;
    uint32_t finished = 0; // the breadcrumb: operations before this number finished
};

// Lock-free seqlock summary of active direct-VA CpuRead entries (!dead && write_to_guest_va && va && bytes).
// Writers always hold cpu_read_mutex_ and publish `seq` even with seq_cst BEFORE reading gpu_memory_.unmap_seq()
// (Dekker handshake with GpuMemory's seq_cst unmap_seq increment + disarm's seq_cst load of `seq`).
struct DirectCpuReadBounds {
    std::atomic<uint64_t> seq{0};            // even = stable, odd = writer updating under cpu_read_mutex_
    std::atomic<uint32_t> count{0};          // exact active direct-VA CpuRead count
    std::atomic<uint64_t> va_lo{UINT64_MAX}; // min(c->va) across active direct entries (UINT64_MAX when empty)
    std::atomic<uint64_t> va_hi{0};          // max(inclusive end) across active direct entries (0 when empty)
};

// Test seam for mocking NGX DLSS SR/RR lifecycle in headless unit tests.
struct DlssTestOps {
    std::function<bool()> initialized;
    std::function<bool()> sr_created;
    std::function<bool()> rr_created;
    std::function<bool()> nr_created;
    std::function<DlssSrCapabilities(uint32_t, uint32_t, DlssQualityMode)> query_sr_caps;
    std::function<bool(VkCommandBuffer, const DlssSrCreateParams&)> create_sr;
    std::function<bool(VkCommandBuffer, const DlssRrCreateParams&)> create_rr;
    std::function<bool(VkCommandBuffer, const DlssNrCreateParams&, std::string*)> create_nr;
    std::function<void()> destroy_sr;
    std::function<void()> destroy_rr;
    std::function<void()> destroy_nr;
    std::function<bool(VkCommandBuffer, const DlssSrEvalParams&, std::string*)> evaluate_sr;
    std::function<bool(VkCommandBuffer, const DlssRrEvalParams&, std::string*)> evaluate_rr;
    std::function<bool(VkCommandBuffer, const DlssNrEvalParams&, std::string*)> evaluate_nr;
    std::function<std::string()> last_error;
    std::function<bool(const std::function<void(VkCommandBuffer)>&)> run_now;
    std::function<void()> wait_idle;
};

struct BindlessCheckStats {
    static constexpr size_t kSrcCount = size_t(Image::EvictionSource::Count);
    uint64_t stale_heap_evict_hits = 0;
    uint64_t stale_heap_evict_by_src[kSrcCount]{};
    uint64_t stale_heap_release_hits = 0;
    uint64_t stale_heap_release_by_src[kSrcCount]{};
    uint64_t stale_overlap_same_va = 0;
    uint64_t stale_overlap_range = 0;
    uint64_t base_still_mapped_evictions = 0;
    uint64_t evict_recreate_thrash = 0;
    uint64_t evict_recreate_thrash_by_src[kSrcCount]{};
    uint64_t tracked_dests = 0;
    uint64_t tracked_handles = 0;
    uint64_t dest_cap_overflows = 0;
    uint64_t unreadable_dests = 0;
    uint64_t recent_eviction_capacity = 0;
    uint32_t last_hit_h = 0;
    uint64_t last_hit_dest = 0;
    uint64_t last_hit_va = 0;
    uint8_t last_hit_src = 0; // Image::EvictionSource
};

struct RegisteredHeapRange {
    uint64_t start = 0;
    uint64_t end = 0;
};

struct RecentSlot70Eviction {
    uint64_t va = 0;
    uint32_t first_mip = 0;
    Image::EvictionSource src = Image::EvictionSource::None;
    uint64_t frame = 0;
    uint64_t free_gen = 0;
    uint32_t bound_frame = 0;
    uint32_t bound_gen = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 0;
    uint32_t dxgi_format = 0;
    uint32_t placed_owner = 0;
    uint8_t overlap_kind = 0;
    uint64_t evicted_by_va = 0;
    uint64_t created_unmap_seq = 0;
    bool had_live_descriptor = false;
    bool had_registered_heaps = false;
    bool valid = false;
};

struct DetileSpotCheckStats {
    uint64_t checks_run = 0;
    uint64_t mismatches = 0;
    uint64_t skipped_ineligible = 0;
    uint64_t skipped_busy = 0;
    uint64_t skipped_raced = 0;
    uint64_t staging_failed = 0;
    uint64_t staging_capacity_bytes = 0;
};

struct DetileSpotCheckJob {
    VkDeviceContext* owner = nullptr;
    VkImage image = VK_NULL_HANDLE;
    D3D12ResourceDesc xg_desc{};
    uint64_t image_id = 0;
    uint64_t guest_va = 0;
    uint64_t origin_page_va = 0;
    uint64_t layout_va_offset = 0;
    uint64_t linear_bytes = 0;
    uint32_t subresource = 0;
    uint32_t image_mip = 0; // image-relative mip for vkCmdCopyImageToBuffer
    uint32_t full_mip = 0;  // full-description mip for diagnostics
    uint32_t layer = 0;
    uint32_t dxgi_fmt = 0;
    uint32_t mip_w = 0; // texels
    uint32_t mip_h = 0; // texels
    uint32_t mip_d = 1; // depth slices (1 for 2D/array/cube)
    bool storage_path = false;
    bool has_live_source = false;
    std::vector<uint32_t> live_pages;

    DetileSpotCheckJob() = default;
    ~DetileSpotCheckJob();
    DetileSpotCheckJob(const DetileSpotCheckJob&) = delete;
    DetileSpotCheckJob& operator=(const DetileSpotCheckJob&) = delete;
};

struct AtomicFillBucket {
    std::atomic<uint64_t> n{0}, sum_ns{0}, max_ns{0};
};

struct DetileTelemetryAtomics {
    std::atomic<uint64_t> fill_to_sampled_n{0}, fill_to_sampled_sum_ns{0}, fill_to_sampled_max_ns{0};
    AtomicFillBucket fill_to_sampled_cause[4]{};
    std::atomic<uint64_t> fill_to_mark_n{0}, fill_to_mark_sum_ns{0}, fill_to_mark_max_ns{0}, mark_before_fill_n{0};
    std::atomic<uint64_t> mark_to_submit_n{0}, mark_to_submit_sum_ns{0}, mark_to_submit_max_ns{0};
    std::atomic<uint64_t> submit_to_done_n{0}, submit_to_done_sum_ns{0}, submit_to_done_max_ns{0};
    std::atomic<uint64_t> unmap_empty_skipped{0};
    std::atomic<uint64_t> unmap_narrow_scoped{0};
    std::atomic<uint64_t> redetile_requests[size_t(RedetileSource::Count)]{};
};

struct CloseStatsAtomics {
    std::atomic<uint64_t> lists_closed{0}, lists_closed_empty{0}, draws{0}, dispatches{0}, barriers_emitted{0},
        compute_barriers{0}, compute_barriers_after_one{0}, compute_draw_switches{0}, segment_splits{0},
        compute_binds{0};
    std::atomic<uint64_t> barriers_narrow{0}, barriers_full{0}, barriers_coalesced{0}, barriers_uav_narrow{0},
        barriers_state_narrow{0}, barriers_prod_narrow{0}, barriers_seg_entry_narrow{0}, barriers_seg_entry_skipped{0},
        clears_fused{0}, barriers_indirect_narrow{0}, alias_handoff_undef{0}, dont_care_loads{0};
};

struct BarrierCensusAtomics {
    std::atomic<bool> dirty{false};
    std::atomic<uint64_t> legacy_uav_null{0}, legacy_uav_buffer{0}, legacy_uav_image{0}, legacy_uav_other{0},
        legacy_trans_buffer{0}, legacy_trans_image{0}, legacy_aliasing{0}, enhanced_global{0}, enhanced_buffer{0},
        enhanced_texture{0}, buf_span_resolved{0}, buf_span_unresolved{0}, enh_buf_span_resolved{0}, enh_ind_elided{0},
        enh_ind_fb_global{0}, enh_ind_fb_unknown{0}, enh_ind_fb_overlap{0}, enh_ind_fb_access{0}, full_alias_discard{0},
        full_unclass{0}, full_global{0}, full_close{0}, alias_handoff_narrow{0}, uav_barriers_total{0},
        uav_barriers_elided{0}, uav_barriers_deferred{0}, uav_barriers_close_elided{0}, uav_rej_state{0},
        uav_rej_unk{0}, uav_rej_ovf{0}, uav_rej_unb{0}, uav_rej_dir{0}, uav_rej_gs{0}, uav_rej_nonrc{0}, uav_rej_buf{0},
        uav_rej_img{0}, uav_rej_conflict{0};
};

} // namespace vk_detail
} // namespace host::gfx
