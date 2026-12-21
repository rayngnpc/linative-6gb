#include "gfx/placed_vram_census.h"
#include "diag/diag.h"

#include <time.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <unordered_set>

#include "gfx/d3d12_xs.h"
#include "gfx/vk_backend.h"
#include "os/clock.h"

namespace host::gfx {

std::atomic<bool> g_placed_census_enabled{false};

const char* census_producer_name(CensusProducer p) noexcept {
    switch (p) {
    case CensusProducer::Unknown:
        return "unknown";
    case CensusProducer::Slot133Fresh:
        return "slot133_fresh";
    case CensusProducer::Slot133Shared:
        return "slot133_shared";
    case CensusProducer::Slot133Adopted:
        return "slot133_adopted";
    case CensusProducer::Slot70Fresh:
        return "slot70_fresh";
    case CensusProducer::Slot70Replacement:
        return "slot70_replacement";
    case CensusProducer::Committed:
        return "committed";
    case CensusProducer::Other:
        return "other";
    }
    return "?";
}

const char* census_alloc_kind_name(CensusAllocKind k) noexcept {
    switch (k) {
    case CensusAllocKind::Unknown:
        return "unknown";
    case CensusAllocKind::Dedicated:
        return "dedicated";
    case CensusAllocKind::ImageHeapDedicated:
        return "image_heap_dedicated";
    case CensusAllocKind::ImageHeapSlab:
        return "image_heap_slab";
    case CensusAllocKind::RtPoolPlanned:
        return "rt_pool_planned";
    case CensusAllocKind::PlacedAliasPlanned:
        return "placed_alias_planned";
    }
    return "?";
}

size_t PlacedVramCensus::ReducedDescKeyHash::operator()(const ReducedDescKey& k) const noexcept {
    uint64_t h = 14695981039346656037ull;
    const auto* p = reinterpret_cast<const uint8_t*>(&k);
    for (size_t i = 0; i < sizeof(k); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return size_t(h);
}

PlacedVramCensus::~PlacedVramCensus() {
    if (enabled_.load(std::memory_order_relaxed))
        g_placed_census_enabled.store(false, std::memory_order_release);
}

uint64_t PlacedVramCensus::monotonic_ns() noexcept {
    return os::mono_ns();
}

uint64_t PlacedVramCensus::next_seq() noexcept {
    if (card_)
        return card_->next_census_seq();
    return fallback_seq_.fetch_add(1, std::memory_order_acq_rel) + 1;
}

void PlacedVramCensus::configure(memory::CardMemory* card, const std::string& output_path) {
    std::lock_guard<std::mutex> lk(mu_);
    card_ = card;
    output_path_ = output_path;
    const bool on = !output_path_.empty();
    records_.clear();
    guest_frees_.clear();
    mip_residencies_.clear();
    peak_nr_cov_ = {};
    peak_ob_cov_ = {};
    last_report_.reset();
    captured_nr_gen_.store(0, std::memory_order_release);
    captured_ob_gen_.store(0, std::memory_order_release);
    lazy_placed_deferred_.store(0, std::memory_order_relaxed);
    lazy_placed_materialized_.store(0, std::memory_order_relaxed);
    lazy_placed_released_unmaterialized_.store(0, std::memory_order_relaxed);
    emitted_.store(false, std::memory_order_release);
    enabled_.store(on, std::memory_order_release);
    g_placed_census_enabled.store(on, std::memory_order_release);
}

void PlacedVramCensus::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    records_.clear();
    guest_frees_.clear();
    mip_residencies_.clear();
    peak_nr_cov_ = {};
    peak_ob_cov_ = {};
    last_report_.reset();
    captured_nr_gen_.store(0, std::memory_order_release);
    captured_ob_gen_.store(0, std::memory_order_release);
    lazy_placed_deferred_.store(0, std::memory_order_relaxed);
    lazy_placed_materialized_.store(0, std::memory_order_relaxed);
    lazy_placed_released_unmaterialized_.store(0, std::memory_order_relaxed);
    emitted_.store(false, std::memory_order_release);
}

namespace {

std::vector<memory::GpuMemory::PlacementMipSpan> compute_census_mip_spans(const D3D12ResourceDesc& desc) {
    std::vector<memory::GpuMemory::PlacementMipSpan> out;
    if (desc.dimension <= 1u || desc.sample_desc.count > 1u)
        return out;
    const XgLayoutSpans spans = xg_compute_layout_spans(desc);
    out.reserve(spans.spans.size());
    for (const XgMipSpan& s : spans.spans)
        out.push_back({s.begin, s.end, s.mip});
    return out;
}

std::string format_desc_shape(const D3D12ResourceDesc& d) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "dim=%u fmt=%u %llux%ux%u mips=%u ms=%u flg=0x%x lay=0x%x", d.dimension, d.format,
                  static_cast<unsigned long long>(d.width), d.height, unsigned(d.depth_or_array_size),
                  unsigned(d.mip_levels), d.sample_desc.count, d.flags, d.layout);
    return buf;
}

double mib(uint64_t bytes) noexcept {
    return double(bytes) / (1024.0 * 1024.0);
}

bool descs_sibling_compatible(const D3D12ResourceDesc& a, const D3D12ResourceDesc& b) noexcept {
    if (a.dimension != b.dimension || a.width != b.width || a.height != b.height ||
        a.depth_or_array_size != b.depth_or_array_size || a.mip_levels != b.mip_levels ||
        a.sample_desc.count != b.sample_desc.count || a.sample_desc.quality != b.sample_desc.quality ||
        a.layout != b.layout)
        return false;
    if (a.format == b.format)
        return true;
    const FormatMetrics ma = format_metrics(a.format);
    const FormatMetrics mb = format_metrics(b.format);
    return ma.bytes_per_element != 0 && ma.bytes_per_element == mb.bytes_per_element && ma.is_bc == mb.is_bc &&
           ma.block_width == mb.block_width && ma.block_height == mb.block_height;
}

} // namespace

void PlacedVramCensus::on_image_allocated(const Image& img, const D3D12ResourceDesc& orig_desc,
                                          memory::MemClass mem_class, CensusAllocKind alloc_kind, uint64_t block_id,
                                          uint64_t block_capacity, uint64_t alloc_offset, uint64_t vk_req_bytes) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    const uint64_t ns = monotonic_ns();
    std::lock_guard<std::mutex> lk(mu_);
    ImageRecord& r = records_[img.image_id];
    r.image_id = img.image_id;
    r.create_seq = seq;
    r.create_ns = ns;
    r.orig_desc = orig_desc;
    r.orig_desc.pad0 = 0;
    r.orig_desc.pad1 = 0;
    r.first_mip = img.first_mip;
    r.mem_class = mem_class;
    r.alloc_kind = alloc_kind;
    r.block_id = block_id;
    r.block_capacity = block_capacity;
    r.alloc_offset = alloc_offset;
    r.vk_req_bytes = vk_req_bytes;
}

void PlacedVramCensus::on_slot133_fresh(const Image& img, uint64_t resolved_rip, uint64_t guest_va,
                                        uint64_t guest_bytes, const D3D12ResourceDesc& orig_desc,
                                        bool wants_guest_pixels, bool is_arena_alias, uint64_t created_unmap_seq,
                                        uint64_t created_free_seq,
                                        const memory::GpuMemory::PlacementCoverageResult& creation_cov) {
    if (!enabled())
        return;
    std::vector<memory::GpuMemory::PlacementMipSpan> spans;
    if (wants_guest_pixels && orig_desc.dimension > 1u && orig_desc.sample_desc.count <= 1u) {
        if (!img.xg_spans.spans.empty()) {
            spans.reserve(img.xg_spans.spans.size());
            for (const XgMipSpan& s : img.xg_spans.spans)
                spans.push_back({s.begin, s.end, s.mip});
        } else {
            spans = compute_census_mip_spans(orig_desc);
        }
    }
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    ImageRecord& r = records_[img.image_id];
    r.image_id = img.image_id;
    if (!r.create_seq) {
        r.create_seq = seq;
        r.create_ns = monotonic_ns();
    }
    r.producer = CensusProducer::Slot133Fresh;
    r.create_rip = resolved_rip;
    r.slot133_rip = resolved_rip;
    r.guest_va = guest_va;
    r.guest_bytes = guest_bytes;
    r.orig_desc = orig_desc;
    r.orig_desc.pad0 = 0;
    r.orig_desc.pad1 = 0;
    r.contents_from_guest = wants_guest_pixels;
    r.is_arena_alias = is_arena_alias;
    r.created_unmap_seq = created_unmap_seq;
    r.created_free_seq = created_free_seq;
    if (creation_cov.locked) {
        r.has_creation_cov = true;
        r.creation_cov = creation_cov;
        r.created_base_frame = creation_cov.base_frame;
        r.created_base_frame_gen = creation_cov.base_frame_gen;
    }
    if (!spans.empty())
        r.mip_spans = std::move(spans);
    const LifeTransition owner_tr{r.create_seq, resolved_rip, 1u, TransitionKind::PlacedOwnerDelta,
                                  uint8_t(CensusProducer::Slot133Fresh)};
    r.transitions.insert(r.transitions.begin(), owner_tr);
}

void PlacedVramCensus::on_slot133_shared(const Image& img, uint64_t resolved_rip) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    const uint32_t new_cnt = img.placed_owner.load(std::memory_order_acquire);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    ImageRecord& r = it->second;
    r.transitions.push_back(
        {seq, resolved_rip, new_cnt, TransitionKind::PlacedOwnerDelta, uint8_t(CensusProducer::Slot133Shared)});
}

void PlacedVramCensus::on_slot133_adopted(const Image& img, uint64_t resolved_rip,
                                          const D3D12ResourceDesc& placed_desc) {
    if (!enabled())
        return;
    std::vector<memory::GpuMemory::PlacementMipSpan> spans;
    if (img.contents_from_guest && placed_desc.dimension > 1u && placed_desc.sample_desc.count <= 1u) {
        if (!img.xg_spans.spans.empty()) {
            spans.reserve(img.xg_spans.spans.size());
            for (const XgMipSpan& s : img.xg_spans.spans)
                spans.push_back({s.begin, s.end, s.mip});
        } else {
            spans = compute_census_mip_spans(placed_desc);
        }
    }
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    ImageRecord& r = it->second;
    r.slot133_rip = resolved_rip;
    if (r.mip_spans.empty() && !spans.empty())
        r.mip_spans = std::move(spans);
    r.transitions.push_back(
        {seq, resolved_rip, uint32_t(CensusProducer::Slot133Adopted), TransitionKind::ProducerTag, 0});
    r.transitions.push_back(
        {seq, resolved_rip, 1u, TransitionKind::PlacedOwnerDelta, uint8_t(CensusProducer::Slot133Adopted)});
}

void PlacedVramCensus::on_committed_created(const Image& img, uint64_t resolved_rip,
                                            const D3D12ResourceDesc& orig_desc) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    ImageRecord& r = records_[img.image_id];
    r.image_id = img.image_id;
    if (!r.create_seq) {
        r.create_seq = seq;
        r.create_ns = monotonic_ns();
    }
    r.producer = CensusProducer::Committed;
    r.create_rip = resolved_rip;
    r.orig_desc = orig_desc;
}

void PlacedVramCensus::on_slot70_created(const Image& img, bool is_replacement, uint64_t resolved_rip,
                                         uint64_t guest_va, uint64_t guest_bytes, const D3D12ResourceDesc& orig_desc,
                                         uint32_t first_mip, bool is_placeholder, bool is_arena_alias,
                                         uint32_t base_frame, uint32_t base_frame_gen, uint64_t created_unmap_seq,
                                         uint64_t created_free_seq) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    ImageRecord& r = records_[img.image_id];
    r.image_id = img.image_id;
    if (!r.create_seq) {
        r.create_seq = seq;
        r.create_ns = monotonic_ns();
    }
    r.producer = is_replacement ? CensusProducer::Slot70Replacement : CensusProducer::Slot70Fresh;
    r.create_rip = resolved_rip;
    r.guest_va = guest_va;
    r.guest_bytes = guest_bytes;
    r.orig_desc = orig_desc;
    r.orig_desc.pad0 = 0;
    r.orig_desc.pad1 = 0;
    r.first_mip = first_mip;
    r.contents_from_guest = true;
    r.is_arena_alias = is_arena_alias;
    r.is_placeholder = is_placeholder;
    r.created_base_frame = base_frame;
    r.created_base_frame_gen = base_frame_gen;
    r.created_unmap_seq = created_unmap_seq;
    r.created_free_seq = created_free_seq;
}

void PlacedVramCensus::on_slot70_key_added(const Image& img, uint64_t cache_key, bool is_placed_match,
                                           uint64_t resolved_rip) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back(
        {seq, cache_key, 1u, TransitionKind::Slot70KeyDelta, uint8_t(is_placed_match ? 1 : 0)});
    (void)resolved_rip;
}

void PlacedVramCensus::on_slot70_key_removed(const Image& img, uint64_t cache_key, uint8_t eviction_source) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, cache_key, 0u, TransitionKind::Slot70KeyDelta, eviction_source});
}

void PlacedVramCensus::on_slot70_tail_trimmed(const Image& img) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, 1u, TransitionKind::TailTrimmed, 0});
}

void PlacedVramCensus::on_slot70_epoch_retire_enter(const Image& img) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, 1u, TransitionKind::Slot70Epoch, 0});
}

void PlacedVramCensus::on_slot70_epoch_retire_exit(const Image& img) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, 0u, TransitionKind::Slot70Epoch, 0});
}

void PlacedVramCensus::on_placed_owner_release(const Image& img, uint32_t new_owner_count,
                                               CensusZeroOwnerReason reason) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, new_owner_count, TransitionKind::PlacedOwnerDelta, uint8_t(reason)});
}

void PlacedVramCensus::on_placed_index_change(uint64_t image_id, bool entered) {
    if (!enabled() || !image_id)
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, entered ? 1u : 0u, TransitionKind::PlacedIndex, 0});
}

void PlacedVramCensus::on_stale_change(uint64_t image_id, bool in_stale) {
    if (!enabled() || !image_id)
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, in_stale ? 1u : 0u, TransitionKind::StaleState, 0});
}

void PlacedVramCensus::on_recording_ref_delta(uint64_t image_id, int32_t delta) {
    if (!enabled() || !image_id || delta == 0)
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, delta > 0 ? 1u : 0u, TransitionKind::RecordingDelta, 0});
}

void PlacedVramCensus::on_recording_submitted(uint64_t image_id) {
    if (!enabled() || !image_id)
        return;
    const uint64_t seq = next_seq();
    const uint64_t ns = monotonic_ns();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(image_id);
    if (it == records_.end())
        return;
    // Coalesce repeated submit stamps if the last transition on this image was already LastSubmit.
    auto& tr = it->second.transitions;
    if (!tr.empty() && tr.back().kind == TransitionKind::LastSubmit) {
        tr.back().seq = seq;
        tr.back().aux = ns;
    } else {
        tr.push_back({seq, ns, 0u, TransitionKind::LastSubmit, 0});
    }
}

void PlacedVramCensus::on_gpu_retire_enter(uint64_t image_id) {
    if (!enabled() || !image_id)
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, 1u, TransitionKind::GpuRetireEnter, 0});
}

void PlacedVramCensus::on_image_destroyed(uint64_t image_id) {
    if (!enabled() || !image_id)
        return;
    const uint64_t seq = next_seq();
    const uint64_t ns = monotonic_ns();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(image_id);
    if (it == records_.end())
        return;
    it->second.destroy_seq = seq;
    it->second.destroy_ns = ns;
}

void PlacedVramCensus::on_exposure(Image& img, uint32_t bit, uint32_t req_min_mip, uint32_t req_max_mip) {
    if (!enabled() || !bit)
        return;
    const uint32_t prev_bits = img.census_exposure_bits.load(std::memory_order_relaxed);
    const uint32_t prev_min = img.census_min_mip.load(std::memory_order_relaxed);
    const bool new_bit = (prev_bits & bit) == 0;
    const bool finer_mip = req_min_mip < prev_min;
    if (!new_bit && !finer_mip)
        return; // lock-free fast path for repeated exposures
    if (new_bit)
        img.census_exposure_bits.fetch_or(bit, std::memory_order_acq_rel);
    if (finer_mip) {
        uint32_t cur = prev_min;
        while (req_min_mip < cur &&
               !img.census_min_mip.compare_exchange_weak(cur, req_min_mip, std::memory_order_acq_rel)) {
        }
    }
    const uint64_t seq = next_seq();
    const uint64_t packed = (uint64_t(req_min_mip) << 32) | uint64_t(req_max_mip);
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(img.image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, packed, bit, TransitionKind::Exposure, 0});
}

void PlacedVramCensus::on_host_detile(uint64_t image_id, uint32_t mip_mask) {
    if (!enabled() || !image_id)
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    auto it = records_.find(image_id);
    if (it == records_.end())
        return;
    it->second.transitions.push_back({seq, 0, mip_mask, TransitionKind::HostDetile, 0});
}

void PlacedVramCensus::on_guest_free_range(uint64_t gpu_va, uint64_t bytes, uint64_t free_gen, uint64_t free_seq,
                                           bool is_block_free) {
    if (!enabled() || !gpu_va || !bytes)
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    guest_frees_.push_back({seq, gpu_va, bytes, free_gen, free_seq, is_block_free});
}

void PlacedVramCensus::on_mip_residency(uint64_t old_gpu_va, uint64_t res_gpu_va, uint64_t res_bytes,
                                        uint8_t completed_rank, uint8_t cap_rank) {
    if (!enabled())
        return;
    const uint64_t seq = next_seq();
    std::lock_guard<std::mutex> lk(mu_);
    mip_residencies_.push_back({seq, old_gpu_va, res_gpu_va, res_bytes, completed_rank, cap_rank});
}

PlacedVramCensus::CoverageSnapshot PlacedVramCensus::capture_coverage_snapshot(VkDeviceContext& ctx,
                                                                               bool try_lock_only) {
    CoverageSnapshot snap{};
    snap.t_ns = monotonic_ns();
    snap.census_seq = card_ ? card_->current_census_seq() : fallback_seq_.load(std::memory_order_acquire);

    struct QueryItem {
        uint64_t image_id = 0;
        uint64_t va = 0;
        uint64_t layout_bytes = 0;
        uint32_t mip_count = 0;
        uint32_t expected_base_frame = 0;
        uint32_t expected_base_frame_gen = 0;
        std::vector<memory::GpuMemory::PlacementMipSpan> spans;
    };
    std::vector<QueryItem> items;
    std::vector<std::pair<uint64_t, uint64_t>> eligible_spans;
    {
        std::lock_guard<std::mutex> lk(mu_);
        items.reserve(records_.size() / 4 + 16);
        for (const auto& [id, r] : records_) {
            if (r.destroy_seq != 0)
                continue;
            const bool is_slot133 = (r.producer == CensusProducer::Slot133Fresh ||
                                     r.producer == CensusProducer::Slot133Adopted || r.slot133_rip != 0);
            if (!is_slot133 || !r.contents_from_guest || r.orig_desc.sample_desc.count > 1u || !r.guest_va ||
                !r.guest_bytes)
                continue;
            QueryItem qi{};
            qi.image_id = id;
            qi.va = r.guest_va;
            qi.layout_bytes = r.guest_bytes;
            qi.mip_count = r.orig_desc.mip_levels ? r.orig_desc.mip_levels : 1u;
            qi.expected_base_frame = r.created_base_frame;
            qi.expected_base_frame_gen = r.created_base_frame_gen;
            qi.spans = r.mip_spans;
            items.push_back(std::move(qi));
            if (r.is_arena_alias)
                eligible_spans.emplace_back(r.guest_va, r.guest_bytes);
        }
    }

    // Outside PlacedVramCensus::mu_ and outside CardMemory::mu_: query GpuMemory in a single batch.
    std::vector<memory::GpuMemory::PlacementCoverageQuery> queries;
    queries.reserve(items.size());
    for (const QueryItem& it : items) {
        queries.push_back({it.va, it.layout_bytes, it.mip_count, it.expected_base_frame, it.expected_base_frame_gen,
                           std::span<const memory::GpuMemory::PlacementMipSpan>(it.spans)});
    }
    std::vector<memory::GpuMemory::PlacementCoverageResult> results;
    const bool got_cov = ctx.gpu_memory().query_placement_coverage_batch(queries, results, try_lock_only);
    snap.mirror = ctx.gpu_memory().query_mirror_intersection(eligible_spans, try_lock_only);
    if (got_cov) {
        snap.valid = true;
        snap.by_image_id.reserve(items.size());
        for (size_t i = 0; i < items.size() && i < results.size(); ++i)
            snap.by_image_id.emplace(items[i].image_id, results[i]);
    }
    return snap;
}

void PlacedVramCensus::poll_pressure_snapshots(VkDeviceContext& ctx, bool force_sync) {
    if (!enabled() || !card_)
        return;
    const uint64_t nr_gen = card_->peak_not_resident_gen();
    const uint64_t ob_gen = card_->peak_over_budget_gen();
    const bool need_nr = nr_gen != 0 && nr_gen != captured_nr_gen_.load(std::memory_order_acquire);
    const bool need_ob = ob_gen != 0 && ob_gen != captured_ob_gen_.load(std::memory_order_acquire);
    if (!need_nr && !need_ob)
        return;

    // Capture outside CardMemory::mu_ and outside PlacedVramCensus::mu_.
    CoverageSnapshot snap = capture_coverage_snapshot(ctx, /*try_lock_only=*/!force_sync);
    if (!snap.valid && !snap.mirror.locked)
        return;

    std::optional<memory::CardMemory::PressureSample> nr_ps;
    std::optional<memory::CardMemory::PressureSample> ob_ps;
    if (need_nr)
        nr_ps = card_->peak_not_resident_snapshot();
    if (need_ob)
        ob_ps = card_->peak_over_budget_snapshot();

    std::lock_guard<std::mutex> lk(mu_);
    if (need_nr && nr_ps) {
        peak_nr_cov_ = snap;
        peak_nr_cov_.peak_gen = nr_gen;
        peak_nr_cov_.pressure = *nr_ps;
        captured_nr_gen_.store(nr_gen, std::memory_order_release);
    }
    if (need_ob && ob_ps) {
        peak_ob_cov_ = snap;
        peak_ob_cov_.peak_gen = ob_gen;
        peak_ob_cov_.pressure = *ob_ps;
        captured_ob_gen_.store(ob_gen, std::memory_order_release);
    }
}

CensusSnapshotReport PlacedVramCensus::build_snapshot_report(
    const char* label, uint64_t snap_seq, uint64_t snap_ns, uint64_t init_ns,
    const memory::CardMemory::PressureSample& ps, const CoverageSnapshot* cov_snap,
    const std::unordered_map<uint64_t, ImageRecord>& records, const std::vector<GuestFreeRecord>& guest_frees,
    const std::vector<MipResidencyRecord>& mip_res, VkDeviceContext& ctx,
    std::unordered_map<ReducedDescKey, uint64_t, ReducedDescKeyHash>& req_cache) const {
    struct LiveImageState {
        const ImageRecord* rec = nullptr;
        CensusProducer producer = CensusProducer::Unknown;
        uint64_t attribution_rip = 0;
        uint32_t placed_owner_count = 0;
        bool ever_had_placed_owner = false;
        CensusZeroOwnerReason zero_owner_reason = CensusZeroOwnerReason::None;
        bool in_placed_index = false;
        uint32_t active_slot70_keys = 0;
        bool in_slot70_epoch_retired = false;
        bool tail_trimmed = false;
        bool in_stale_queue = false;
        uint32_t recording_refs = 0;
        bool in_gpu_deferred = false;
        uint32_t exposure_bits_at_s = 0;
        uint32_t exposure_bits_ever = 0;
        uint32_t min_viewed_mip_at_s = UINT32_MAX;
        uint32_t max_viewed_mip_at_s = 0;
        uint32_t detile_count_at_s = 0;
        uint64_t last_submit_seq = 0;
        bool guest_freed_at_s = false;
        uint64_t guest_free_gen = 0;
        bool has_pressure_cov = false;
        memory::GpuMemory::PlacementCoverageResult pressure_cov{};

        // Mutually exclusive bucket assignment:
        // 0 = retained/needed, 1 = (a) never-exposed, 2 = (b) sibling duplicate, 3 = (c) excess fine mips,
        // 4 = (d) backlog
        uint8_t bucket = 0;
        uint64_t removable_logical_bytes = 0;
        uint64_t replacement_cost_bytes = 0;
        bool wholly_removable = false; // true for buckets a, b, d; false for c and retained
    };
    CensusSnapshotReport out{};
    out.label = label;
    out.present = true;
    out.seq = snap_seq;
    out.t_ns = snap_ns;
    out.t_s = (init_ns && snap_ns >= init_ns) ? double(snap_ns - init_ns) * 1e-9 : 0.0;
    out.heap_sample_age_ms = double(ps.heap_sample_age_ns) * 1e-6;
    out.card_bytes = ps.card_bytes;
    out.heap_usage_bytes = ps.heap_usage;
    out.heap_budget_bytes = ps.heap_budget;
    out.not_resident_bytes = ps.not_resident_bytes;
    out.over_budget_bytes = ps.over_budget_bytes;
    out.pending_free_bytes = ps.pending_free_bytes;
    out.streamed_device_bytes = ps.device_bytes[size_t(memory::MemClass::Streamed)];
    out.streamed_slab_used_bytes = ps.streamed_slab_used_bytes;
    out.streamed_slab_alloc_bytes = ps.streamed_slab_alloc_bytes;
    out.total_slab_used_bytes = ps.slab_used_bytes;
    out.total_slab_alloc_bytes = ps.slab_alloc_bytes;
    if (cov_snap) {
        out.coverage_available = cov_snap->valid;
        out.mirror_breakdown = cov_snap->mirror;
    }

    // Build latest published mip residency rank/cap per res_gpu_va up to snap_seq.
    std::unordered_map<uint64_t, std::pair<uint8_t, uint8_t>> latest_rank_by_va;
    for (const MipResidencyRecord& mr : mip_res) {
        if (mr.seq > snap_seq)
            break;
        if (mr.res_gpu_va)
            latest_rank_by_va[mr.res_gpu_va] = {mr.completed_rank, mr.cap_rank};
    }

    // Reconstruct exact live image set at snap_seq.
    std::vector<LiveImageState> live;
    live.reserve(records.size());
    std::unordered_map<uint64_t, size_t> live_idx_by_id;
    live_idx_by_id.reserve(records.size());

    for (const auto& [id, r] : records) {
        if (r.create_seq == 0 || r.create_seq > snap_seq)
            continue;
        if (r.destroy_seq != 0 && r.destroy_seq <= snap_seq)
            continue;

        LiveImageState st{};
        st.rec = &r;
        st.producer = r.producer;
        st.attribution_rip = r.slot133_rip ? r.slot133_rip : r.create_rip;

        int32_t slot70_keys = 0;
        int32_t rec_refs = 0;
        for (const LifeTransition& tr : r.transitions) {
            // Track full-run exposure even past snap_seq so bucket (a) splits never_ever vs exposed_later.
            if (tr.kind == TransitionKind::Exposure)
                st.exposure_bits_ever |= tr.val;
            if (tr.seq > snap_seq)
                continue;
            switch (tr.kind) {
            case TransitionKind::PlacedOwnerDelta:
                st.placed_owner_count = tr.val;
                if (tr.val > 0) {
                    st.ever_had_placed_owner = true;
                } else {
                    st.zero_owner_reason = CensusZeroOwnerReason(tr.reason);
                }
                break;
            case TransitionKind::PlacedIndex:
                st.in_placed_index = tr.val != 0;
                break;
            case TransitionKind::Slot70KeyDelta:
                slot70_keys += (tr.val ? 1 : -1);
                if (slot70_keys < 0)
                    slot70_keys = 0;
                break;
            case TransitionKind::Slot70Epoch:
                st.in_slot70_epoch_retired = tr.val != 0;
                break;
            case TransitionKind::TailTrimmed:
                st.tail_trimmed = tr.val != 0;
                break;
            case TransitionKind::StaleState:
                st.in_stale_queue = tr.val != 0;
                break;
            case TransitionKind::RecordingDelta:
                rec_refs += (tr.val ? 1 : -1);
                if (rec_refs < 0)
                    rec_refs = 0;
                break;
            case TransitionKind::GpuRetireEnter:
                st.in_gpu_deferred = tr.val != 0;
                break;
            case TransitionKind::Exposure: {
                st.exposure_bits_at_s |= tr.val;
                const uint32_t mn = uint32_t(tr.aux >> 32);
                const uint32_t mx = uint32_t(tr.aux & 0xFFFFFFFFu);
                if (mn < st.min_viewed_mip_at_s)
                    st.min_viewed_mip_at_s = mn;
                if (mx > st.max_viewed_mip_at_s)
                    st.max_viewed_mip_at_s = mx;
                break;
            }
            case TransitionKind::HostDetile:
                ++st.detile_count_at_s;
                break;
            case TransitionKind::LastSubmit:
                st.last_submit_seq = tr.seq;
                break;
            case TransitionKind::GuestFreed:
                st.guest_freed_at_s = true;
                st.guest_free_gen = tr.aux;
                break;
            case TransitionKind::ProducerTag:
                st.producer = CensusProducer(tr.val);
                if (tr.aux)
                    st.attribution_rip = tr.aux;
                break;
            }
        }
        st.active_slot70_keys = uint32_t(slot70_keys);
        st.recording_refs = uint32_t(rec_refs);
        if (cov_snap && cov_snap->valid) {
            if (auto cit = cov_snap->by_image_id.find(id); cit != cov_snap->by_image_id.end()) {
                st.has_pressure_cov = true;
                st.pressure_cov = cit->second;
            }
        }
        live_idx_by_id.emplace(id, live.size());
        live.push_back(st);
    }

    // Match guest free events against surviving images created before each free event (same VA span).
    if (!guest_frees.empty() && !live.empty()) {
        std::vector<std::pair<uint64_t, size_t>> live_by_va;
        live_by_va.reserve(live.size());
        for (size_t i = 0; i < live.size(); ++i)
            if (live[i].rec->guest_va)
                live_by_va.emplace_back(live[i].rec->guest_va, i);
        std::sort(live_by_va.begin(), live_by_va.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const GuestFreeRecord& gf : guest_frees) {
            if (gf.seq > snap_seq)
                break;
            const uint64_t fend = (UINT64_MAX - gf.gpu_va < gf.bytes) ? UINT64_MAX : gf.gpu_va + gf.bytes;
            auto it = std::lower_bound(live_by_va.begin(), live_by_va.end(), gf.gpu_va,
                                       [](const auto& a, uint64_t va) { return a.first < va; });
            for (; it != live_by_va.end() && it->first < fend; ++it) {
                LiveImageState& st = live[it->second];
                if (st.rec->create_seq >= gf.seq || st.rec->created_free_seq >= gf.free_seq)
                    continue;
                st.guest_freed_at_s = true;
                st.guest_free_gen = gf.free_gen;
            }
        }
    }

    // Aggregate exact unique population & Venn diagram metrics.
    for (const LiveImageState& st : live) {
        const ImageRecord& r = *st.rec;
        ++out.live_unique_images;
        out.live_logical_bytes += r.vk_req_bytes;
        if (r.mem_class == memory::MemClass::Streamed) {
            ++out.live_streamed_images;
            out.live_streamed_bytes += r.vk_req_bytes;
        }
        const size_t pi = size_t(st.producer) < out.live_by_producer_count.size() ? size_t(st.producer) : 0u;
        ++out.live_by_producer_count[pi];
        out.live_by_producer_bytes[pi] += r.vk_req_bytes;

        const bool has_s70 = st.active_slot70_keys > 0;
        if (st.in_placed_index) {
            ++out.live_placed_index_ids;
            out.live_placed_index_bytes += r.vk_req_bytes;
            if (r.contents_from_guest) {
                ++out.live_placed_guest_filled_ids;
                out.live_placed_guest_filled_bytes += r.vk_req_bytes;
            }
            if (has_s70) {
                ++out.venn_placed_and_slot70_ids;
                out.venn_placed_and_slot70_bytes += r.vk_req_bytes;
            } else {
                ++out.venn_placed_only_no_slot70_ids;
                out.venn_placed_only_no_slot70_bytes += r.vk_req_bytes;
            }
        }
        if (has_s70) {
            ++out.live_slot70_unique_ids;
            out.live_slot70_keys += st.active_slot70_keys;
            out.live_slot70_bytes += r.vk_req_bytes;
        }
        if (st.placed_owner_count > 0 && st.guest_freed_at_s) {
            ++out.diag_guest_freed_surviving_owner_count;
            out.diag_guest_freed_surviving_owner_bytes += r.vk_req_bytes;
        }
        if (st.placed_owner_count > 0 && r.contents_from_guest && r.orig_desc.sample_desc.count <= 1u) {
            if (r.has_creation_cov && r.creation_cov.mip_count > 0) {
                const size_t ci = size_t(r.creation_cov.mip_coverage[0]) & 3u;
                ++out.creation_mip0_cov_count[ci];
                out.creation_mip0_cov_bytes[ci] += r.vk_req_bytes;
            }
            if (st.has_pressure_cov && st.pressure_cov.mip_count > 0) {
                const size_t pi_cov = size_t(st.pressure_cov.mip_coverage[0]) & 3u;
                ++out.pressure_mip0_cov_count[pi_cov];
                out.pressure_mip0_cov_bytes[pi_cov] += r.vk_req_bytes;
            }
            if (latest_rank_by_va.contains(r.guest_va))
                ++out.placed_with_mip_residency_rank;
        }
    }

    // ---- Mutually exclusive classification: (d) -> (a) -> (b) -> (c) -> retained ----

    // 1. Bucket (d): release / retirement backlog (guest/placed/slot70 image whose active owners all ended).
    for (LiveImageState& st : live) {
        const ImageRecord& r = *st.rec;
        const bool is_guest_or_placed =
            (r.guest_va != 0 || st.ever_had_placed_owner || st.producer == CensusProducer::Slot133Fresh ||
             st.producer == CensusProducer::Slot133Adopted || st.producer == CensusProducer::Slot70Fresh ||
             st.producer == CensusProducer::Slot70Replacement);
        if (!is_guest_or_placed)
            continue;
        if (st.placed_owner_count == 0 && st.active_slot70_keys == 0) {
            st.bucket = 4;
            st.wholly_removable = true;
            st.removable_logical_bytes = r.vk_req_bytes;
            ++out.bucket_d_count;
            out.bucket_d_logical_bytes += r.vk_req_bytes;
            if (st.in_gpu_deferred) {
                ++out.bucket_d_gpu_deferred_count;
                out.bucket_d_gpu_deferred_bytes += r.vk_req_bytes;
            } else if (st.in_slot70_epoch_retired) {
                ++out.bucket_d_epoch_retired_count;
                out.bucket_d_epoch_retired_bytes += r.vk_req_bytes;
            } else if (st.in_stale_queue || st.recording_refs > 0) {
                ++out.bucket_d_stale_or_recording_count;
                out.bucket_d_stale_or_recording_bytes += r.vk_req_bytes;
            } else {
                ++out.bucket_d_other_ownerless_count;
                out.bucket_d_other_ownerless_bytes += r.vk_req_bytes;
            }
        }
    }

    // 2. Bucket (a): never-exposed guest-filled single-sample placed images (slot 133).
    for (LiveImageState& st : live) {
        if (st.bucket != 0)
            continue;
        const ImageRecord& r = *st.rec;
        if (st.placed_owner_count == 0 || !r.contents_from_guest || r.orig_desc.sample_desc.count > 1u)
            continue;
        if ((st.exposure_bits_at_s & kCensusPixelExposureMask) != 0)
            continue;
        st.bucket = 1;
        st.wholly_removable = true;
        st.removable_logical_bytes = r.vk_req_bytes;
        ++out.bucket_a_count;
        out.bucket_a_logical_bytes += r.vk_req_bytes;
        if ((st.exposure_bits_at_s & kCensusMetaOnlyMask) != 0)
            ++out.bucket_a_meta_only_count;
        if (st.detile_count_at_s > 0) {
            ++out.bucket_a_detiled_count;
            out.bucket_a_host_detiles += st.detile_count_at_s;
        }
        if ((st.exposure_bits_ever & kCensusPixelExposureMask) == 0) {
            ++out.bucket_a_never_ever_count;
            out.bucket_a_never_ever_bytes += r.vk_req_bytes;
        } else {
            ++out.bucket_a_exposed_later_count;
            out.bucket_a_exposed_later_bytes += r.vk_req_bytes;
        }
    }

    // 3. Bucket (b): same-generation compatible distinct full/partial sibling images.
    {
        std::unordered_map<uint64_t, std::vector<size_t>> by_va;
        for (size_t i = 0; i < live.size(); ++i) {
            if (live[i].bucket != 0)
                continue;
            const ImageRecord& r = *live[i].rec;
            if (!r.guest_va || !r.contents_from_guest || r.orig_desc.sample_desc.count > 1u)
                continue;
            by_va[r.guest_va].push_back(i);
        }
        auto same_guest_gen = [](const LiveImageState& a, const LiveImageState& b) noexcept {
            const uint32_t fa =
                a.has_pressure_cov && a.pressure_cov.base_frame ? a.pressure_cov.base_frame : a.rec->created_base_frame;
            const uint32_t ga = a.has_pressure_cov && a.pressure_cov.base_frame ? a.pressure_cov.base_frame_gen
                                                                                : a.rec->created_base_frame_gen;
            const uint32_t fb =
                b.has_pressure_cov && b.pressure_cov.base_frame ? b.pressure_cov.base_frame : b.rec->created_base_frame;
            const uint32_t gb = b.has_pressure_cov && b.pressure_cov.base_frame ? b.pressure_cov.base_frame_gen
                                                                                : b.rec->created_base_frame_gen;
            if (fa != 0 && fb != 0)
                return fa == fb && ga == gb;
            // Fallback when frame wasn't mapped at creation: both live in the same free/unmap generation.
            return !a.guest_freed_at_s && !b.guest_freed_at_s;
        };
        for (auto& [va, indices] : by_va) {
            if (indices.size() < 2)
                continue;
            std::vector<size_t> placed_full;
            std::vector<size_t> slot70_sibs;
            for (size_t idx : indices) {
                if (live[idx].placed_owner_count > 0 && live[idx].rec->first_mip == 0)
                    placed_full.push_back(idx);
                else if (live[idx].active_slot70_keys > 0 && live[idx].placed_owner_count == 0)
                    slot70_sibs.push_back(idx);
            }
            for (size_t pi : placed_full) {
                LiveImageState& full_st = live[pi];
                if (full_st.bucket != 0)
                    continue;
                for (size_t qi : slot70_sibs) {
                    LiveImageState& part_st = live[qi];
                    if (part_st.bucket != 0)
                        continue;
                    if (full_st.rec->image_id == part_st.rec->image_id)
                        continue;
                    if (!descs_sibling_compatible(full_st.rec->orig_desc, part_st.rec->orig_desc))
                        continue;
                    if (!same_guest_gen(full_st, part_st))
                        continue;
                    ++out.bucket_b_pair_count;
                    out.bucket_b_full_sibling_bytes += full_st.rec->vk_req_bytes;
                    out.bucket_b_partial_sibling_bytes += part_st.rec->vk_req_bytes;

                    // Conservative bound: if the full placement was exposed through any full-chain path or a view
                    // demanding finer mips than the partial sibling holds, keep the full image and credit only the
                    // smaller sibling. Only credit the full image if every view on it already fits inside the sibling.
                    const bool full_needs_finer =
                        (full_st.exposure_bits_at_s & kCensusFullChainExposureMask) != 0 ||
                        full_st.min_viewed_mip_at_s < part_st.rec->first_mip ||
                        ((full_st.exposure_bits_at_s & (kCensusExpSlot18Srv | kCensusExpSlot19Uav |
                                                        kCensusExpSlot20Rtv | kCensusExpSlot21Dsv)) != 0 &&
                         full_st.min_viewed_mip_at_s == UINT32_MAX);
                    if (full_needs_finer) {
                        ++out.bucket_b_full_needs_mip0_pairs;
                        part_st.bucket = 2;
                        part_st.wholly_removable = true;
                        part_st.removable_logical_bytes = part_st.rec->vk_req_bytes;
                        ++out.bucket_b_removable_count;
                        out.bucket_b_logical_bytes += part_st.rec->vk_req_bytes;
                    } else {
                        ++out.bucket_b_full_coarse_only_pairs;
                        full_st.bucket = 2;
                        full_st.wholly_removable = true;
                        full_st.removable_logical_bytes = full_st.rec->vk_req_bytes;
                        ++out.bucket_b_removable_count;
                        out.bucket_b_logical_bytes += full_st.rec->vk_req_bytes;
                        break; // full_st is now assigned; don't double-count it against a second sibling
                    }
                }
            }
        }
    }

    // 4. Bucket (c): excess fine mips in still-needed guest-filled placements (0 credit for Unknown coverage).
    auto query_reduced_req = [&](const D3D12ResourceDesc& orig, uint32_t target_first_mip) -> uint64_t {
        D3D12ResourceDesc red = orig;
        red.width = std::max<uint64_t>(1, red.width >> target_first_mip);
        red.height = std::max<uint32_t>(1, red.height >> target_first_mip);
        if (red.dimension == 4u)
            red.depth_or_array_size = uint16_t(std::max<uint32_t>(1, red.depth_or_array_size >> target_first_mip));
        red.mip_levels = uint16_t(red.mip_levels > target_first_mip ? red.mip_levels - target_first_mip : 1u);
        const ReducedDescKey key{red.dimension, red.format,          red.flags,  red.sample_desc.count,
                                 red.layout,    uint32_t(red.width), red.height, red.depth_or_array_size,
                                 red.mip_levels};
        if (auto it = req_cache.find(key); it != req_cache.end())
            return it->second;
        const uint64_t bytes = ctx.query_image_memory_requirements_bytes(red);
        req_cache.emplace(key, bytes);
        return bytes;
    };

    for (LiveImageState& st : live) {
        if (st.bucket != 0)
            continue;
        const ImageRecord& r = *st.rec;
        if (st.placed_owner_count == 0 || !r.contents_from_guest || r.orig_desc.sample_desc.count > 1u ||
            r.first_mip != 0 || r.orig_desc.mip_levels <= 1u)
            continue;
        if (!st.has_pressure_cov || !st.pressure_cov.locked || st.pressure_cov.mip_count <= 1u) {
            ++out.bucket_c_unknown_zero_credit_count;
            out.bucket_c_unknown_zero_credit_bytes += r.vk_req_bytes;
            continue;
        }
        const auto& cov = st.pressure_cov;
        const uint32_t nmips = std::min<uint32_t>(cov.mip_count, r.orig_desc.mip_levels);
        // Find finest mip that is Valid or Unknown (0 credit for Unknown!).
        uint32_t target_first_mip = nmips - 1u;
        bool saw_unknown_blocking = false;
        bool any_unmapped_dropped = false;
        bool any_mapped_unfilled_dropped = false;
        for (uint32_t m = 0; m < nmips; ++m) {
            const auto mc = cov.mip_coverage[m];
            if (mc == memory::GpuMemory::MipCoverage::Valid || mc == memory::GpuMemory::MipCoverage::Unknown) {
                target_first_mip = m;
                if (m == 0 && mc == memory::GpuMemory::MipCoverage::Unknown)
                    saw_unknown_blocking = true;
                break;
            }
            if (mc == memory::GpuMemory::MipCoverage::Unmapped)
                any_unmapped_dropped = true;
            else if (mc == memory::GpuMemory::MipCoverage::MappedUnfilled)
                any_mapped_unfilled_dropped = true;
        }
        if (target_first_mip == 0) {
            if (saw_unknown_blocking) {
                ++out.bucket_c_unknown_zero_credit_count;
                out.bucket_c_unknown_zero_credit_bytes += r.vk_req_bytes;
            }
            continue;
        }
        const uint64_t red_bytes = query_reduced_req(r.orig_desc, target_first_mip);
        if (red_bytes == 0 || red_bytes >= r.vk_req_bytes)
            continue;
        const uint64_t excess = r.vk_req_bytes - red_bytes;
        st.bucket = 3;
        st.wholly_removable = false;
        st.removable_logical_bytes = excess;
        st.replacement_cost_bytes = red_bytes;
        ++out.bucket_c_image_count;
        out.bucket_c_full_logical_bytes += r.vk_req_bytes;
        out.bucket_c_reduced_logical_bytes += red_bytes;
        out.bucket_c_excess_logical_bytes += excess;
        if (any_unmapped_dropped && !any_mapped_unfilled_dropped)
            out.bucket_c_unmapped_excess_bytes += excess;
        else
            out.bucket_c_mapped_unfilled_excess_bytes += excess;
    }

    // 5. Retained images (everything not assigned to a/b/c/d).
    for (const LiveImageState& st : live) {
        if (st.bucket == 0) {
            ++out.retained_count;
            out.retained_logical_bytes += st.rec->vk_req_bytes;
        }
    }

    out.total_candidate_logical_bytes = out.bucket_a_logical_bytes + out.bucket_b_logical_bytes +
                                        out.bucket_c_excess_logical_bytes + out.bucket_d_logical_bytes;

    // ---- Slab-level physical reclaimability (count each slab's capacity/slack at most ONCE) ----
    struct SlabGroup {
        uint64_t capacity = 0;
        uint64_t live_count = 0;
        uint64_t wholly_removable_count = 0;
        uint64_t candidate_logical_bytes = 0;
        uint64_t wholly_removable_logical_bytes = 0;
        uint64_t surviving_bytes = 0;
        bool touched_by_candidate = false;
    };
    std::unordered_map<uint64_t, SlabGroup> slabs;
    for (const LiveImageState& st : live) {
        const ImageRecord& r = *st.rec;
        if (r.alloc_kind == CensusAllocKind::Dedicated || r.alloc_kind == CensusAllocKind::ImageHeapDedicated) {
            if (st.wholly_removable) {
                out.exact_fit_dedicated_removable_bytes += r.block_capacity ? r.block_capacity : r.vk_req_bytes;
            } else if (st.bucket == 3 && st.removable_logical_bytes > 0) {
                // Dedicated exact-fit reduction returns (block_capacity - reduced_req) net after replacement.
                const uint64_t cap = r.block_capacity ? r.block_capacity : r.vk_req_bytes;
                if (cap > st.replacement_cost_bytes)
                    out.exact_fit_dedicated_removable_bytes += cap - st.replacement_cost_bytes;
            }
        } else if (r.alloc_kind == CensusAllocKind::ImageHeapSlab && r.block_id != 0) {
            SlabGroup& sg = slabs[r.block_id];
            if (sg.capacity == 0)
                sg.capacity = r.block_capacity;
            ++sg.live_count;
            if (st.wholly_removable) {
                ++sg.wholly_removable_count;
                sg.wholly_removable_logical_bytes += st.removable_logical_bytes;
                sg.candidate_logical_bytes += st.removable_logical_bytes;
                sg.touched_by_candidate = true;
            } else if (st.bucket == 3 && st.removable_logical_bytes > 0) {
                sg.candidate_logical_bytes += st.removable_logical_bytes;
                sg.surviving_bytes += st.replacement_cost_bytes;
                sg.touched_by_candidate = true;
            } else {
                sg.surviving_bytes += r.vk_req_bytes;
            }
        }
    }
    for (const auto& [bid, sg] : slabs) {
        if (!sg.touched_by_candidate)
            continue;
        if (sg.wholly_removable_count == sg.live_count && sg.live_count > 0) {
            ++out.wholly_avoidable_slab_count;
            out.wholly_avoidable_slab_logical_bytes += sg.wholly_removable_logical_bytes;
            out.wholly_avoidable_slab_capacity_bytes += sg.capacity;
        } else {
            ++out.mixed_slab_count;
            out.mixed_slab_candidate_logical_bytes += sg.candidate_logical_bytes;
            out.mixed_slab_total_capacity_bytes += sg.capacity;
            out.mixed_slab_surviving_bytes += sg.surviving_bytes;
        }
    }
    out.known_returnable_device_commitment_bytes =
        out.exact_fit_dedicated_removable_bytes + out.wholly_avoidable_slab_capacity_bytes;

    // ---- Top 20 (rip, desc_shape) offenders ----
    struct OffenderKey {
        uint64_t rip = 0;
        CensusProducer producer = CensusProducer::Unknown;
        std::string shape;
        bool operator==(const OffenderKey&) const = default;
    };
    struct OffenderKeyHash {
        size_t operator()(const OffenderKey& k) const noexcept {
            size_t h = std::hash<uint64_t>{}(k.rip);
            h ^= std::hash<uint8_t>{}(uint8_t(k.producer)) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= std::hash<std::string>{}(k.shape) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        }
    };
    std::unordered_map<OffenderKey, CensusOffenderRow, OffenderKeyHash> offenders;
    for (const LiveImageState& st : live) {
        const ImageRecord& r = *st.rec;
        if (r.guest_va == 0 && st.bucket == 0)
            continue;
        OffenderKey ok{st.attribution_rip, st.producer, format_desc_shape(r.orig_desc)};
        CensusOffenderRow& row = offenders[ok];
        if (row.image_count == 0) {
            row.rip = st.attribution_rip;
            row.producer = st.producer;
            row.desc_shape = ok.shape;
        }
        ++row.image_count;
        row.total_logical_bytes += r.vk_req_bytes;
        row.candidate_logical_bytes += st.removable_logical_bytes;
        if (st.bucket == 1)
            row.bucket_a_bytes += st.removable_logical_bytes;
        else if (st.bucket == 2)
            row.bucket_b_bytes += st.removable_logical_bytes;
        else if (st.bucket == 3)
            row.bucket_c_bytes += st.removable_logical_bytes;
        else if (st.bucket == 4)
            row.bucket_d_bytes += st.removable_logical_bytes;
        if ((st.exposure_bits_at_s & kCensusPixelExposureMask) == 0)
            ++row.never_exposed_count;
        else
            ++row.exposed_count;
        row.host_detiles += st.detile_count_at_s;
    }
    out.top_offenders.reserve(offenders.size());
    for (auto& [k, row] : offenders)
        out.top_offenders.push_back(std::move(row));
    std::sort(out.top_offenders.begin(), out.top_offenders.end(),
              [](const CensusOffenderRow& a, const CensusOffenderRow& b) {
                  if (a.candidate_logical_bytes != b.candidate_logical_bytes)
                      return a.candidate_logical_bytes > b.candidate_logical_bytes;
                  return a.total_logical_bytes > b.total_logical_bytes;
              });
    if (out.top_offenders.size() > 20)
        out.top_offenders.resize(20);
    const auto& describe_code = ctx.config().describe_code;
    for (CensusOffenderRow& row : out.top_offenders) {
        if (row.rip && describe_code)
            row.rip_symbol = describe_code(row.rip);
    }

    return out;
}

std::string PlacedVramCensus::format_headline_summary(const CensusReport& report) {
    auto fmt_one = [](const CensusSnapshotReport& s) -> std::string {
        if (!s.present)
            return s.label + "=none";
        char buf[512];
        std::snprintf(
            buf, sizeof buf,
            "%s(+%.2fs card=%.1fMiB usage=%.1f/%.1fMiB nonres=%.1fMiB): "
            "removable_commit=%.1fMiB [exact_ded=%.1f + whole_slabs=%.1f(%llu) | mixed_slabs_cand=%.1f/%llu] "
            "logical=%.1fMiB (a_never_exp=%.1f/%llu b_sib=%.1f/%llu c_excess_mips=%.1f/%llu d_backlog=%.1f/%llu)",
            s.label.c_str(), s.t_s, mib(s.card_bytes), mib(s.heap_usage_bytes), mib(s.heap_budget_bytes),
            mib(s.not_resident_bytes), mib(s.known_returnable_device_commitment_bytes),
            mib(s.exact_fit_dedicated_removable_bytes), mib(s.wholly_avoidable_slab_capacity_bytes),
            static_cast<unsigned long long>(s.wholly_avoidable_slab_count), mib(s.mixed_slab_candidate_logical_bytes),
            static_cast<unsigned long long>(s.mixed_slab_count), mib(s.total_candidate_logical_bytes),
            mib(s.bucket_a_logical_bytes), static_cast<unsigned long long>(s.bucket_a_count),
            mib(s.bucket_b_logical_bytes), static_cast<unsigned long long>(s.bucket_b_removable_count),
            mib(s.bucket_c_excess_logical_bytes), static_cast<unsigned long long>(s.bucket_c_image_count),
            mib(s.bucket_d_logical_bytes), static_cast<unsigned long long>(s.bucket_d_count));
        return buf;
    };
    std::string out = "placed_vram_census";
    if (!report.output_path.empty())
        out += " (" + report.output_path + ")";
    out += ":\n    " + fmt_one(report.peak_nonresident);
    out += "\n    " + fmt_one(report.peak_over_budget);
    out += "\n    " + fmt_one(report.end);
    if (report.lazy_placed_deferred || report.lazy_placed_materialized || report.lazy_placed_released_unmaterialized) {
        char lbuf[256];
        const uint64_t def = report.lazy_placed_deferred;
        const uint64_t mat = report.lazy_placed_materialized;
        const uint64_t rel = report.lazy_placed_released_unmaterialized;
        const uint64_t live_unmat = def > mat + rel ? def - mat - rel : 0ull;
        std::snprintf(lbuf, sizeof lbuf,
                      "\n    lazy_placed: deferred=%" PRIu64 " materialized=%" PRIu64 " released_unmat=%" PRIu64
                      " still_unmat=%" PRIu64,
                      def, mat, rel, live_unmat);
        out += lbuf;
    }
    return out;
}

std::string PlacedVramCensus::format_full_report(const CensusReport& report) {
    std::string out;
    out.reserve(16384);
    out += "# Placed vs Slot-70 Object-Lifetime VRAM Census\n\n";
    out += report.headline_summary + "\n\n";

    auto append_snap = [&](const CensusSnapshotReport& s) {
        char buf[1024];
        out += "================================================================================\n";
        std::snprintf(buf, sizeof buf, "SNAPSHOT: %s\n", s.label.c_str());
        out += buf;
        if (!s.present) {
            out += "  (no sample recorded for this peak)\n\n";
            return;
        }
        std::snprintf(buf, sizeof buf,
                      "  time=+%.3fs seq=%" PRIu64 " heap_sample_age=%.2fms coverage_snapshot=%s\n"
                      "  card_alloc=%.1f MiB | driver_usage=%.1f / budget=%.1f MiB | fresh_nonresident=%.1f MiB | "
                      "over_budget=%.1f MiB | pending_free=%.1f MiB\n"
                      "  streamed_class=%.1f MiB | streamed_slabs=%.1f/%.1f MiB (slack=%.1f MiB) | "
                      "all_slabs=%.1f/%.1f MiB\n",
                      s.t_s, s.seq, s.heap_sample_age_ms, s.coverage_available ? "available" : "unavailable",
                      mib(s.card_bytes), mib(s.heap_usage_bytes), mib(s.heap_budget_bytes), mib(s.not_resident_bytes),
                      mib(s.over_budget_bytes), mib(s.pending_free_bytes), mib(s.streamed_device_bytes),
                      mib(s.streamed_slab_used_bytes), mib(s.streamed_slab_alloc_bytes),
                      s.streamed_slab_alloc_bytes > s.streamed_slab_used_bytes
                          ? mib(s.streamed_slab_alloc_bytes - s.streamed_slab_used_bytes)
                          : 0.0,
                      mib(s.total_slab_used_bytes), mib(s.total_slab_alloc_bytes));
        out += buf;

        std::snprintf(buf, sizeof buf,
                      "\n  [HEADLINE] Estimated removable device commitment: %.1f MiB known-returnable\n"
                      "    exact_fit/dedicated removable: %.1f MiB\n"
                      "    wholly avoidable slabs:        %.1f MiB capacity across %" PRIu64
                      " slabs (%.1f MiB logical; slab slack counted once)\n"
                      "    mixed-live slabs (SEPARATE):   %.1f MiB candidate logical inside %" PRIu64
                      " mixed slabs (%.1f MiB total cap, %.1f MiB surviving)\n"
                      "    total candidate logical bytes: %.1f MiB (a=%.1f + b=%.1f + c=%.1f + d=%.1f)\n",
                      mib(s.known_returnable_device_commitment_bytes), mib(s.exact_fit_dedicated_removable_bytes),
                      mib(s.wholly_avoidable_slab_capacity_bytes), s.wholly_avoidable_slab_count,
                      mib(s.wholly_avoidable_slab_logical_bytes), mib(s.mixed_slab_candidate_logical_bytes),
                      s.mixed_slab_count, mib(s.mixed_slab_total_capacity_bytes), mib(s.mixed_slab_surviving_bytes),
                      mib(s.total_candidate_logical_bytes), mib(s.bucket_a_logical_bytes),
                      mib(s.bucket_b_logical_bytes), mib(s.bucket_c_excess_logical_bytes),
                      mib(s.bucket_d_logical_bytes));
        out += buf;

        std::snprintf(
            buf, sizeof buf,
            "\n  [NON-OVERLAPPING BUCKETS] (unique image_id assigned at most once)\n"
            "    (a) never-exposed placements: %" PRIu64 " imgs, %.1f MiB logical\n"
            "        meta_only=%" PRIu64 " host_detiled_imgs=%" PRIu64 " (detiles=%" PRIu64
            ") | never_exposed_ever=%" PRIu64 " (%.1f MiB) exposed_later=%" PRIu64 " (%.1f MiB)\n"
            "    (b) same-gen compatible distinct siblings: %" PRIu64
            " removable imgs, %.1f MiB logical (replacement_cost=%.1f MiB)\n"
            "        pairs=%" PRIu64 " (full_needs_mip0=%" PRIu64 " full_coarse_only=%" PRIu64
            ") full_sib_total=%.1f MiB partial_sib_total=%.1f MiB\n"
            "    (c) excess fine mips in still-needed placements: %" PRIu64
            " imgs, %.1f MiB excess (full=%.1f MiB -> reduced=%.1f MiB replacement_cost)\n"
            "        unmapped_excess=%.1f MiB mapped_unfilled_excess=%.1f MiB | unknown_0credit=%" PRIu64
            " imgs (%.1f MiB)\n"
            "    (d) release/retirement backlog: %" PRIu64 " imgs, %.1f MiB logical\n"
            "        gpu_deferred=%" PRIu64 " (%.1f MiB) slot70_epoch=%" PRIu64 " (%.1f MiB) stale_or_rec=%" PRIu64
            " (%.1f MiB) other_ownerless=%" PRIu64 " (%.1f MiB)\n"
            "        [diag, not double-counted] guest_freed_with_surviving_placed_owner=%" PRIu64 " (%.1f MiB)\n"
            "    (retained needed) %" PRIu64 " imgs, %.1f MiB logical\n",
            s.bucket_a_count, mib(s.bucket_a_logical_bytes), s.bucket_a_meta_only_count, s.bucket_a_detiled_count,
            s.bucket_a_host_detiles, s.bucket_a_never_ever_count, mib(s.bucket_a_never_ever_bytes),
            s.bucket_a_exposed_later_count, mib(s.bucket_a_exposed_later_bytes), s.bucket_b_removable_count,
            mib(s.bucket_b_logical_bytes), mib(s.bucket_b_replacement_cost_bytes), s.bucket_b_pair_count,
            s.bucket_b_full_needs_mip0_pairs, s.bucket_b_full_coarse_only_pairs, mib(s.bucket_b_full_sibling_bytes),
            mib(s.bucket_b_partial_sibling_bytes), s.bucket_c_image_count, mib(s.bucket_c_excess_logical_bytes),
            mib(s.bucket_c_full_logical_bytes), mib(s.bucket_c_reduced_logical_bytes),
            mib(s.bucket_c_unmapped_excess_bytes), mib(s.bucket_c_mapped_unfilled_excess_bytes),
            s.bucket_c_unknown_zero_credit_count, mib(s.bucket_c_unknown_zero_credit_bytes), s.bucket_d_count,
            mib(s.bucket_d_logical_bytes), s.bucket_d_gpu_deferred_count, mib(s.bucket_d_gpu_deferred_bytes),
            s.bucket_d_epoch_retired_count, mib(s.bucket_d_epoch_retired_bytes), s.bucket_d_stale_or_recording_count,
            mib(s.bucket_d_stale_or_recording_bytes), s.bucket_d_other_ownerless_count,
            mib(s.bucket_d_other_ownerless_bytes), s.diag_guest_freed_surviving_owner_count,
            mib(s.diag_guest_freed_surviving_owner_bytes), s.retained_count, mib(s.retained_logical_bytes));
        out += buf;

        std::snprintf(buf, sizeof buf,
                      "\n  [UNIQUE POPULATION & VENN]\n"
                      "    live_unique=%" PRIu64 " (%.1f MiB) | streamed=%" PRIu64 " (%.1f MiB)\n"
                      "    placed_index=%" PRIu64 " (%.1f MiB; guest_filled=%" PRIu64
                      "/%.1f MiB) | slot70_unique=%" PRIu64 " (keys=%" PRIu64 ", %.1f MiB)\n"
                      "    venn: placed_only_no_s70=%" PRIu64 " (%.1f MiB) placed_and_s70=%" PRIu64 " (%.1f MiB)\n",
                      s.live_unique_images, mib(s.live_logical_bytes), s.live_streamed_images,
                      mib(s.live_streamed_bytes), s.live_placed_index_ids, mib(s.live_placed_index_bytes),
                      s.live_placed_guest_filled_ids, mib(s.live_placed_guest_filled_bytes), s.live_slot70_unique_ids,
                      s.live_slot70_keys, mib(s.live_slot70_bytes), s.venn_placed_only_no_slot70_ids,
                      mib(s.venn_placed_only_no_slot70_bytes), s.venn_placed_and_slot70_ids,
                      mib(s.venn_placed_and_slot70_bytes));
        out += buf;

        out += "    by_producer:";
        for (size_t pi = 0; pi < s.live_by_producer_count.size(); ++pi) {
            if (!s.live_by_producer_count[pi])
                continue;
            std::snprintf(buf, sizeof buf, " %s=%" PRIu64 "(%.1fMiB)", census_producer_name(CensusProducer(pi)),
                          s.live_by_producer_count[pi], mib(s.live_by_producer_bytes[pi]));
            out += buf;
        }
        out += "\n";

        std::snprintf(
            buf, sizeof buf,
            "    slot133_mip0_coverage(creation): unmapped=%" PRIu64 "(%.1fMiB) mapped_unfilled=%" PRIu64
            "(%.1fMiB) valid=%" PRIu64 "(%.1fMiB) unknown=%" PRIu64 "(%.1fMiB)\n"
            "    slot133_mip0_coverage(snapshot): unmapped=%" PRIu64 "(%.1fMiB) mapped_unfilled=%" PRIu64
            "(%.1fMiB) valid=%" PRIu64 "(%.1fMiB) unknown=%" PRIu64 "(%.1fMiB) with_rank_cap=%" PRIu64 "\n",
            s.creation_mip0_cov_count[0], mib(s.creation_mip0_cov_bytes[0]), s.creation_mip0_cov_count[1],
            mib(s.creation_mip0_cov_bytes[1]), s.creation_mip0_cov_count[2], mib(s.creation_mip0_cov_bytes[2]),
            s.creation_mip0_cov_count[3], mib(s.creation_mip0_cov_bytes[3]), s.pressure_mip0_cov_count[0],
            mib(s.pressure_mip0_cov_bytes[0]), s.pressure_mip0_cov_count[1], mib(s.pressure_mip0_cov_bytes[1]),
            s.pressure_mip0_cov_count[2], mib(s.pressure_mip0_cov_bytes[2]), s.pressure_mip0_cov_count[3],
            mib(s.pressure_mip0_cov_bytes[3]), s.placed_with_mip_residency_rank);
        out += buf;

        if (!s.mirror_breakdown.locked) {
            out += "    mirrors: UNAVAILABLE (GpuMemory lock busy)\n";
        } else {
            const auto& mb = s.mirror_breakdown;
            std::snprintf(buf, sizeof buf,
                          "    mirrors(eligible_placements): unique_vram_frames=%" PRIu64 " (%.1f MiB) op0=%" PRIu64
                          " op2=%" PRIu64 " raw_cover=%" PRIu64 " gpu_owned=%" PRIu64 " cpu_or_cold=%" PRIu64
                          " pinned=%" PRIu64 " mixed=%" PRIu64 " pure_eligible=%" PRIu64 " (%.1f MiB)\n",
                          mb.total_unique_vram_frames, mib(mb.total_unique_vram_frames * 65536ull), mb.op0_frames,
                          mb.op2_frames, mb.raw_cover_frames, mb.gpu_owned_frames, mb.cpu_written_or_cold_frames,
                          mb.pinned_frames, mb.mixed_or_unknown_frames, mb.pure_eligible_mirror_frames,
                          mib(mb.pure_eligible_mirror_frames * 65536ull));
            out += buf;
        }

        if (!s.top_offenders.empty()) {
            out += "\n  [TOP 20 (RIP, DESC_SHAPE) OFFENDERS]\n";
            for (size_t i = 0; i < s.top_offenders.size(); ++i) {
                const CensusOffenderRow& row = s.top_offenders[i];
                std::snprintf(buf, sizeof buf,
                              "    %2zu. rip=0x%llx%s%s prod=%s imgs=%" PRIu64 " cand=%.1fMiB/tot=%.1fMiB "
                              "(a=%.1f b=%.1f c=%.1f d=%.1f) exp=%" PRIu64 "/unexp=%" PRIu64 " detiles=%" PRIu64
                              " | %s\n",
                              i + 1, static_cast<unsigned long long>(row.rip), row.rip_symbol.empty() ? "" : " ",
                              row.rip_symbol.c_str(), census_producer_name(row.producer), row.image_count,
                              mib(row.candidate_logical_bytes), mib(row.total_logical_bytes), mib(row.bucket_a_bytes),
                              mib(row.bucket_b_bytes), mib(row.bucket_c_bytes), mib(row.bucket_d_bytes),
                              row.exposed_count, row.never_exposed_count, row.host_detiles, row.desc_shape.c_str());
                out += buf;
            }
        }
        out += "\n";
    };

    append_snap(report.peak_nonresident);
    append_snap(report.peak_over_budget);
    append_snap(report.end);
    return out;
}

CensusReport PlacedVramCensus::finalize(VkDeviceContext& ctx, bool once) {
    CensusReport report{};
    if (!enabled())
        return report;
    if (once && emitted_.exchange(true, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lk(mu_);
        if (last_report_)
            return *last_report_;
        return report;
    }

    // Refresh any uncaptured peak coverage snapshot first (outside CardMemory::mu_).
    poll_pressure_snapshots(ctx, /*force_sync=*/true);

    // Capture end-of-run coverage snapshot (outside PlacedVramCensus::mu_ and CardMemory::mu_).
    CoverageSnapshot end_cov = capture_coverage_snapshot(ctx, /*try_lock_only=*/false);

    // Read CardMemory snapshots and live end ledger (outside PlacedVramCensus::mu_).
    const auto& card = ctx.gpu_memory().card();
    const uint64_t init_ns = card.init_time_ns();
    const auto nr_snap = card.peak_not_resident_snapshot();
    const auto ob_snap = card.peak_over_budget_snapshot();
    const auto end_ledger = card.ledger();
    const auto end_heap_stats = ctx.gpu_memory().images().stats();

    memory::CardMemory::PressureSample end_ps{};
    end_ps.t_ns = end_cov.t_ns;
    end_ps.census_seq = end_cov.census_seq;
    end_ps.heap_sample_age_ns = 0;
    end_ps.heap_usage = end_ledger.heap.usage;
    end_ps.heap_budget = end_ledger.heap.budget;
    end_ps.card_bytes = end_ledger.card_bytes;
    end_ps.pending_free_bytes = end_ledger.pending_free_bytes;
    end_ps.reserved_bytes = end_ledger.reserved_bytes;
    end_ps.not_resident_bytes = end_ledger.not_resident();
    end_ps.over_budget_bytes = end_ledger.over_budget();
    end_ps.device_bytes = end_ledger.device_bytes;
    end_ps.all_bytes = end_ledger.bytes;
    end_ps.slab_used_bytes = end_heap_stats.used_bytes;
    end_ps.slab_alloc_bytes = end_heap_stats.block_bytes;
    end_ps.slab_dedicated_bytes = end_heap_stats.dedicated_bytes;
    const auto& sc_str = end_heap_stats.by_class[size_t(memory::MemClass::Streamed)];
    end_ps.streamed_slab_used_bytes = sc_str.used_bytes;
    end_ps.streamed_slab_alloc_bytes = sc_str.block_bytes;

    // Copy event state out under PlacedVramCensus::mu_ so hypothetical Vulkan req queries run completely lock-free!
    std::unordered_map<uint64_t, ImageRecord> records_copy;
    std::vector<GuestFreeRecord> frees_copy;
    std::vector<MipResidencyRecord> mip_res_copy;
    CoverageSnapshot nr_cov_copy;
    CoverageSnapshot ob_cov_copy;
    std::string out_path;
    {
        std::lock_guard<std::mutex> lk(mu_);
        records_copy = records_;
        frees_copy = guest_frees_;
        mip_res_copy = mip_residencies_;
        nr_cov_copy = peak_nr_cov_;
        ob_cov_copy = peak_ob_cov_;
        out_path = output_path_;
    }

    report.enabled = true;
    report.output_path = out_path;
    report.lazy_placed_deferred = lazy_placed_deferred_.load(std::memory_order_relaxed);
    report.lazy_placed_materialized = lazy_placed_materialized_.load(std::memory_order_relaxed);
    report.lazy_placed_released_unmaterialized = lazy_placed_released_unmaterialized_.load(std::memory_order_relaxed);

    std::unordered_map<ReducedDescKey, uint64_t, ReducedDescKeyHash> req_cache;
    if (nr_snap && nr_snap->not_resident_bytes > 0) {
        const CoverageSnapshot* cov_ptr = nr_cov_copy.valid ? &nr_cov_copy : nullptr;
        report.peak_nonresident =
            build_snapshot_report("peak_nonresident", nr_snap->census_seq, nr_snap->t_ns, init_ns, *nr_snap, cov_ptr,
                                  records_copy, frees_copy, mip_res_copy, ctx, req_cache);
    } else {
        report.peak_nonresident.label = "peak_nonresident";
        report.peak_nonresident.present = false;
    }

    if (ob_snap && ob_snap->over_budget_bytes > 0) {
        const CoverageSnapshot* cov_ptr = ob_cov_copy.valid ? &ob_cov_copy : nullptr;
        report.peak_over_budget =
            build_snapshot_report("peak_over_budget", ob_snap->census_seq, ob_snap->t_ns, init_ns, *ob_snap, cov_ptr,
                                  records_copy, frees_copy, mip_res_copy, ctx, req_cache);
    } else {
        report.peak_over_budget.label = "peak_over_budget";
        report.peak_over_budget.present = false;
    }

    report.end = build_snapshot_report("end", end_ps.census_seq, end_ps.t_ns, init_ns, end_ps, &end_cov, records_copy,
                                       frees_copy, mip_res_copy, ctx, req_cache);
    report.headline_summary = format_headline_summary(report);
    report.full_text = format_full_report(report);

    if (!out_path.empty() && out_path != "-") {
        std::error_code ec;
        const std::filesystem::path p(out_path);
        if (p.has_parent_path())
            std::filesystem::create_directories(p.parent_path(), ec);
        std::string why;
        if (!replace_file_whole(out_path, report.full_text.data(), report.full_text.size(), why)) {
            char qp[256], qw[256];
            DIAG(gfx_vram_census_write_failed, "path=%s text=%s", diag::quote(qp, sizeof qp, out_path.c_str()),
                 diag::quote(qw, sizeof qw, why.c_str()));
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        last_report_ = report;
    }
    return report;
}

} // namespace host::gfx
