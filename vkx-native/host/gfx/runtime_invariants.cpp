#include "gfx/runtime_invariants.h"
#include "diag/diag.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "gfx/gfx_abi.h"
#include "mem/xmem.h"

namespace host::gfx {

std::atomic<bool> RuntimeInvariants::enabled_{false};
std::atomic<bool> RuntimeInvariants::stop_on_violation_{false};

namespace {

uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 0x100000001b3ull;
    return h;
}

uint64_t make_key(RuntimeInvariants::Kind kind, uint64_t a, uint64_t b, uint64_t c = 0) noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    h = fnv1a_mix(h, uint64_t(kind));
    h = fnv1a_mix(h, a);
    h = fnv1a_mix(h, b);
    h = fnv1a_mix(h, c);
    return h;
}

const char* kind_label(RuntimeInvariants::Kind kind) noexcept {
    switch (kind) {
    case RuntimeInvariants::Kind::DetileUnmappedPageRead:
        return "detile_unmapped_page_read";
    case RuntimeInvariants::Kind::IndirectUnmappedArgBuf:
        return "indirect_unmapped_arg_buf";
    case RuntimeInvariants::Kind::IndirectMissingBarrier:
        return "indirect_missing_barrier";
    case RuntimeInvariants::Kind::UninitializedAliasRead:
        return "uninitialized_alias_read";
    case RuntimeInvariants::Kind::ScopedBarrierReadAfterWriteGap:
        return "scoped_barrier_read_after_write_gap";
    }
    return "unknown";
}

uint8_t effective_aspects(uint8_t image_aspects, uint8_t req) noexcept {
    return req ? uint8_t(req & image_aspects) : image_aspects;
}

bool rect_covered(uint32_t rx0, uint32_t ry0, uint32_t rx1, uint32_t ry1, uint32_t mip, uint32_t layer,
                  uint8_t aspect_bit, uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                  uint8_t image_aspects, const std::vector<RuntimeInvariants::AliasRegionSpec>& inits) {
    const uint32_t mw = std::max(1u, width >> mip);
    const uint32_t mh = std::max(1u, height >> mip);
    struct Rect {
        uint32_t x0, y0, x1, y1;
    };
    std::vector<Rect> clipped;
    clipped.reserve(inits.size());
    for (const auto& r : inits) {
        if ((effective_aspects(image_aspects, r.aspects) & aspect_bit) == 0)
            continue;
        const uint32_t bm = r.mip_count ? r.base_mip : 0u;
        const uint32_t me = bm + (r.mip_count ? r.mip_count : mips);
        if (mip < bm || mip >= me)
            continue;
        const uint32_t bl = r.layer_count ? r.base_layer : 0u;
        const uint32_t le = bl + (r.layer_count ? r.layer_count : layers);
        if (layer < bl || layer >= le)
            continue;
        const uint32_t ix0 = (r.x1 == 0 && r.y1 == 0) ? 0u : r.x0;
        const uint32_t iy0 = (r.x1 == 0 && r.y1 == 0) ? 0u : r.y0;
        const uint32_t ix1 = (r.x1 == 0 && r.y1 == 0) ? mw : std::min(r.x1, mw);
        const uint32_t iy1 = (r.x1 == 0 && r.y1 == 0) ? mh : std::min(r.y1, mh);
        if (ix0 <= rx0 && iy0 <= ry0 && ix1 >= rx1 && iy1 >= ry1)
            return true;
        const uint32_t cx0 = std::max(rx0, ix0), cy0 = std::max(ry0, iy0);
        const uint32_t cx1 = std::min(rx1, ix1), cy1 = std::min(ry1, iy1);
        if (cx0 < cx1 && cy0 < cy1)
            clipped.push_back({cx0, cy0, cx1, cy1});
    }
    if (clipped.empty())
        return false;
    std::vector<uint32_t> ys;
    ys.reserve(clipped.size() * 2 + 2);
    ys.push_back(ry0);
    ys.push_back(ry1);
    for (const Rect& c : clipped) {
        ys.push_back(c.y0);
        ys.push_back(c.y1);
    }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    std::vector<std::pair<uint32_t, uint32_t>> xs;
    xs.reserve(clipped.size());
    for (size_t i = 0; i + 1 < ys.size(); ++i) {
        const uint32_t ya = ys[i], yb = ys[i + 1];
        xs.clear();
        for (const Rect& c : clipped)
            if (c.y0 <= ya && c.y1 >= yb)
                xs.emplace_back(c.x0, c.x1);
        if (xs.empty())
            return false;
        std::sort(xs.begin(), xs.end());
        uint32_t reach = rx0;
        for (const auto& [xa, xb] : xs) {
            if (xa > reach)
                return false;
            reach = std::max(reach, xb);
            if (reach >= rx1)
                break;
        }
        if (reach < rx1)
            return false;
    }
    return true;
}

} // namespace

RuntimeInvariants::RuntimeInvariants() noexcept : seg_slots_(std::make_unique<SegMetaSlot[]>(kSegMetaSlots)) {}

RuntimeInvariants& RuntimeInvariants::instance() noexcept {
    static RuntimeInvariants g;
    return g;
}

void RuntimeInvariants::set_enabled(bool on) noexcept {
    enabled_.store(on, std::memory_order_release);
}

void RuntimeInvariants::set_stop_on_violation(bool on) noexcept {
    stop_on_violation_.store(on, std::memory_order_release);
}

void RuntimeInvariants::configure_for_device(bool checking_mode, InvariantsMode mode) noexcept {
    const bool en = mode == InvariantsMode::Auto ? checking_mode : mode != InvariantsMode::Off;
    enabled_.store(en, std::memory_order_release);
    stop_on_violation_.store(mode == InvariantsMode::Stop, std::memory_order_release);
}

void RuntimeInvariants::reset() noexcept {
    detile_unmapped_page_reads_.store(0, std::memory_order_relaxed);
    indirect_unmapped_arg_buf_.store(0, std::memory_order_relaxed);
    indirect_missing_barrier_.store(0, std::memory_order_relaxed);
    uninitialized_alias_reads_.store(0, std::memory_order_relaxed);
    scoped_barrier_read_after_write_gap_.store(0, std::memory_order_relaxed);
    detile_pages_checked_.store(0, std::memory_order_relaxed);
    indirect_arg_checks_.store(0, std::memory_order_relaxed);
    indirect_checks_evaluated_.store(0, std::memory_order_relaxed);
    scoped_barrier_checks_evaluated_.store(0, std::memory_order_relaxed);
    segments_recorded_.store(0, std::memory_order_relaxed);
    segments_dropped_.store(0, std::memory_order_relaxed);
    written_ranges_recorded_.store(0, std::memory_order_relaxed);
    written_ranges_skipped_oversize_.store(0, std::memory_order_relaxed);
    written_ranges_truncated_.store(0, std::memory_order_relaxed);
    queue_write_ranges_evicted_.store(0, std::memory_order_relaxed);
    indirect_ranges_recorded_.store(0, std::memory_order_relaxed);
    indirect_ranges_truncated_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(log_mutex_);
        logged_keys_.clear();
        unique_logged_ = 0;
    }
    {
        std::lock_guard<std::mutex> lk(track_mutex_);
        if (seg_slots_) {
            for (size_t i = 0; i < kSegMetaSlots; ++i) {
                const uint64_t s = seg_slots_[i].seq.load(std::memory_order_relaxed);
                seg_slots_[i].key = 0;
                seg_slots_[i].seq.store((s + 2) & ~1ull, std::memory_order_release);
            }
        }
        for (auto& q : queue_state_) {
            q.wrote_depth = false;
            q.wrote_storage = false;
            q.writes.clear();
            std::memset(q.synced_from, 0, sizeof(q.synced_from));
        }
    }
}

RuntimeInvariants::Counts RuntimeInvariants::counts() const noexcept {
    return {detile_unmapped_page_reads_.load(std::memory_order_relaxed),
            indirect_unmapped_arg_buf_.load(std::memory_order_relaxed),
            indirect_missing_barrier_.load(std::memory_order_relaxed),
            uninitialized_alias_reads_.load(std::memory_order_relaxed),
            scoped_barrier_read_after_write_gap_.load(std::memory_order_relaxed)};
}

RuntimeInvariants::Coverage RuntimeInvariants::coverage() const noexcept {
    return {detile_pages_checked_.load(std::memory_order_relaxed),
            indirect_arg_checks_.load(std::memory_order_relaxed),
            indirect_checks_evaluated_.load(std::memory_order_relaxed),
            scoped_barrier_checks_evaluated_.load(std::memory_order_relaxed),
            segments_recorded_.load(std::memory_order_relaxed),
            segments_dropped_.load(std::memory_order_relaxed),
            written_ranges_recorded_.load(std::memory_order_relaxed),
            written_ranges_skipped_oversize_.load(std::memory_order_relaxed),
            written_ranges_truncated_.load(std::memory_order_relaxed),
            queue_write_ranges_evicted_.load(std::memory_order_relaxed),
            indirect_ranges_recorded_.load(std::memory_order_relaxed),
            indirect_ranges_truncated_.load(std::memory_order_relaxed)};
}

bool RuntimeInvariants::should_track_uav_write(uint64_t span_bytes) noexcept {
    if (!enabled() || span_bytes == 0)
        return false;
    if (span_bytes > kMaxTrackedUavWriteBytes) {
        written_ranges_skipped_oversize_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

void RuntimeInvariants::note_written_range_skipped_oversize(uint64_t count) noexcept {
    if (!enabled() || count == 0)
        return;
    written_ranges_skipped_oversize_.fetch_add(count, std::memory_order_relaxed);
}

uint32_t RuntimeInvariants::unique_logged_count() const noexcept {
    std::lock_guard<std::mutex> lk(log_mutex_);
    return unique_logged_;
}

void RuntimeInvariants::record_violation(Kind kind, uint64_t unique_key, const std::string& message, bool allow_stop) {
    if (!enabled())
        return;
    switch (kind) {
    case Kind::DetileUnmappedPageRead:
        detile_unmapped_page_reads_.fetch_add(1, std::memory_order_relaxed);
        break;
    case Kind::IndirectUnmappedArgBuf:
        indirect_unmapped_arg_buf_.fetch_add(1, std::memory_order_relaxed);
        break;
    case Kind::IndirectMissingBarrier:
        indirect_missing_barrier_.fetch_add(1, std::memory_order_relaxed);
        break;
    case Kind::UninitializedAliasRead:
        uninitialized_alias_reads_.fetch_add(1, std::memory_order_relaxed);
        break;
    case Kind::ScopedBarrierReadAfterWriteGap:
        scoped_barrier_read_after_write_gap_.fetch_add(1, std::memory_order_relaxed);
        break;
    }

    const bool do_stop = allow_stop && stop_on_violation();
    bool should_log = false;
    {
        std::lock_guard<std::mutex> lk(log_mutex_);
        if (do_stop) {
            should_log = true;
            if (logged_keys_.insert(unique_key).second && unique_logged_ < kMaxUniqueLogs)
                ++unique_logged_;
        } else if (unique_logged_ < kMaxUniqueLogs && logged_keys_.insert(unique_key).second) {
            ++unique_logged_;
            should_log = true;
        }
    }
    if (should_log) {
        char q[512];
        DIAG(gpu_runtime_invariant, "kind=%s text=%s", kind_label(kind), diag::quote(q, sizeof q, message.c_str()));
    }
    if (do_stop) {
        const std::string full = std::string("[gfx-invariant] ") + kind_label(kind) + ": " + message;
        stop_loudly(full.c_str(), 0);
    }
}

uint32_t RuntimeInvariants::check_detile_paged_source(uint64_t image_id, uint64_t guest_va, uint64_t guest_bytes,
                                                      uint64_t guest_layout_offset, uint32_t first_mip,
                                                      uint32_t dirty_mip_mask, uint64_t origin,
                                                      uint64_t layout_va_offset, uint64_t prefix,
                                                      const XgLayoutSpans& xg_spans,
                                                      const std::vector<uint64_t>& page_bdas) {
    (void)origin;
    if (!enabled() || dirty_mip_mask == 0u)
        return 0;
    constexpr uint64_t kPage = host::mem::kPageSize;
    std::vector<std::pair<uint64_t, uint64_t>> page_ranges;

    if (!xg_spans.spans.empty()) {
        page_ranges.reserve(xg_spans.spans.size());
        const uint64_t mapped_end =
            guest_bytes > 0
                ? (guest_bytes <= UINT64_MAX - guest_layout_offset ? guest_layout_offset + guest_bytes : UINT64_MAX)
                : UINT64_MAX;
        for (const XgMipSpan& sp : xg_spans.spans) {
            if (sp.mip < first_mip)
                continue;
            if (sp.mip < 32u && (dirty_mip_mask & (1u << sp.mip)) == 0u)
                continue;
            const uint64_t sb = std::max<uint64_t>(sp.begin, guest_layout_offset);
            const uint64_t se = std::min<uint64_t>(sp.end, mapped_end);
            if (sb >= se)
                continue;
            const uint64_t p_first = std::max<uint64_t>((layout_va_offset + sb) / kPage, prefix);
            const uint64_t p_last = (layout_va_offset + se - 1) / kPage;
            if (p_first <= p_last)
                page_ranges.emplace_back(p_first, p_last);
        }
    } else if (guest_bytes > 0) {
        const uint64_t sb = guest_layout_offset;
        const uint64_t se = guest_layout_offset + guest_bytes;
        const uint64_t p_first = std::max<uint64_t>((layout_va_offset + sb) / kPage, prefix);
        const uint64_t p_last = (layout_va_offset + se - 1) / kPage;
        if (p_first <= p_last)
            page_ranges.emplace_back(p_first, p_last);
    }

    if (page_ranges.empty())
        return 0;
    std::sort(page_ranges.begin(), page_ranges.end());
    uint32_t found = 0;
    uint64_t checked_pages = 0;
    uint64_t cur_lo = page_ranges[0].first;
    uint64_t cur_hi = page_ranges[0].second;
    auto scan_range = [&](uint64_t lo, uint64_t hi) {
        checked_pages += (hi - lo + 1);
        for (uint64_t p = lo; p <= hi; ++p) {
            if (p >= page_bdas.size() || page_bdas[p] == 0) {
                const uint64_t page_off = p * kPage >= layout_va_offset ? (p * kPage - layout_va_offset) : 0;
                note_detile_unmapped_page(image_id, guest_va, first_mip, dirty_mip_mask, p, page_off, page_bdas.size());
                ++found;
            }
        }
    };
    for (size_t i = 1; i < page_ranges.size(); ++i) {
        if (page_ranges[i].first <= cur_hi + 1) {
            cur_hi = std::max(cur_hi, page_ranges[i].second);
        } else {
            scan_range(cur_lo, cur_hi);
            cur_lo = page_ranges[i].first;
            cur_hi = page_ranges[i].second;
        }
    }
    scan_range(cur_lo, cur_hi);
    if (checked_pages > 0)
        detile_pages_checked_.fetch_add(checked_pages, std::memory_order_relaxed);
    return found;
}

void RuntimeInvariants::note_detile_unmapped_page(uint64_t image_id, uint64_t guest_va, uint32_t first_mip,
                                                  uint32_t dirty_mip_mask, uint64_t page_index, uint64_t page_offset,
                                                  size_t table_pages) {
    if (!enabled())
        return;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "image=#%llu guest_va=0x%llx first_mip=%u dirty_mip_mask=0x%x unmapped_page=%llu "
                  "page_offset=0x%llx (table_pages=%zu)",
                  static_cast<unsigned long long>(image_id), static_cast<unsigned long long>(guest_va), first_mip,
                  dirty_mip_mask, static_cast<unsigned long long>(page_index),
                  static_cast<unsigned long long>(page_offset), table_pages);
    record_violation(Kind::DetileUnmappedPageRead,
                     make_key(Kind::DetileUnmappedPageRead, image_id, page_index, guest_va), buf);
}

bool RuntimeInvariants::check_indirect_arg_span(uint64_t va, uint64_t bytes, bool is_count, const char* kind,
                                                memory::Row row_start, memory::Row row_end, const char* pool_name,
                                                bool has_buffer, uint64_t resolved_bytes) {
    if (!enabled())
        return true;
    indirect_arg_checks_.fetch_add(1, std::memory_order_relaxed);
    const char* k = kind ? kind : "ExecuteIndirect";
    if (va == 0 || bytes == 0 || bytes > UINT64_MAX - va) {
        note_indirect_unmapped_arg(va, bytes, is_count, k, "zero-or-overflow");
        return false;
    }
    const bool bad_row = row_start == memory::Row::NotGpu || row_start == memory::Row::FrameSource ||
                         row_end == memory::Row::NotGpu || row_end == memory::Row::FrameSource;
    if (bad_row) {
        char why[128];
        std::snprintf(why, sizeof why, "non-gpu-row(start=%s,end=%s,pool=%s)", memory::row_name(row_start),
                      memory::row_name(row_end), pool_name && *pool_name ? pool_name : "?");
        note_indirect_unmapped_arg(va, bytes, is_count, k, why);
        return false;
    }
    if (!has_buffer || resolved_bytes < bytes) {
        char why[128];
        std::snprintf(why, sizeof why, "unmapped-or-truncated(has_buf=%d,resolved=%llu,need=%llu)", int(has_buffer),
                      static_cast<unsigned long long>(resolved_bytes), static_cast<unsigned long long>(bytes));
        note_indirect_unmapped_arg(va, bytes, is_count, k, why);
        return false;
    }
    return true;
}

void RuntimeInvariants::note_indirect_unmapped_arg(uint64_t va, uint64_t bytes, bool is_count, const char* kind,
                                                   const char* reason) {
    if (!enabled())
        return;
    char buf[320];
    std::snprintf(buf, sizeof buf, "%s %s buffer va=0x%llx bytes=%llu failed check: %s",
                  kind ? kind : "ExecuteIndirect", is_count ? "count" : "arg", static_cast<unsigned long long>(va),
                  static_cast<unsigned long long>(bytes), reason ? reason : "unmapped");
    record_violation(Kind::IndirectUnmappedArgBuf,
                     make_key(Kind::IndirectUnmappedArgBuf, va, bytes, uint64_t(is_count)), buf);
}

void RuntimeInvariants::note_indirect_missing_barrier(uint64_t arg_va, uint64_t dev_va, uint64_t bytes, bool is_count,
                                                      const char* kind, const char* scope,
                                                      uint32_t producer_mask_or_queue, uint32_t consumer_queue) {
    if (!enabled())
        return;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "%s %s buffer va=0x%llx dev_va=0x%llx bytes=%llu missing INDIRECT_COMMAND_READ/MEMORY_READ barrier "
                  "(scope=%s prod=0x%x dst_q=%u)",
                  kind ? kind : "ExecuteIndirect", is_count ? "count" : "arg", static_cast<unsigned long long>(arg_va),
                  static_cast<unsigned long long>(dev_va), static_cast<unsigned long long>(bytes),
                  scope ? scope : "intra-segment", producer_mask_or_queue, consumer_queue);
    record_violation(Kind::IndirectMissingBarrier,
                     make_key(Kind::IndirectMissingBarrier, dev_va ? dev_va : arg_va, producer_mask_or_queue,
                              (uint64_t(consumer_queue) << 1) | uint64_t(is_count)),
                     buf);
}

void RuntimeInvariants::note_uninitialized_alias_read(uint64_t image_id, uint64_t guest_va, uint32_t dxgi_format,
                                                      uint64_t spoiled_by_id, uint64_t spoiled_by_va, const char* what,
                                                      const AliasRegionSpec& region, bool allow_stop) {
    if (!enabled())
        return;
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "%s uninitialized aliased image=#%llu va=0x%llx dxgi=%u (mip=%u+%u layer=%u+%u rect=[%u,%u,%u,%u]) "
                  "spoiled_by=#%llu va=0x%llx",
                  what ? what : "read of", static_cast<unsigned long long>(image_id),
                  static_cast<unsigned long long>(guest_va), dxgi_format, region.base_mip, region.mip_count,
                  region.base_layer, region.layer_count, region.x0, region.y0, region.x1, region.y1,
                  static_cast<unsigned long long>(spoiled_by_id), static_cast<unsigned long long>(spoiled_by_va));
    record_violation(Kind::UninitializedAliasRead,
                     make_key(Kind::UninitializedAliasRead, image_id, spoiled_by_id, guest_va), buf, allow_stop);
}

bool RuntimeInvariants::alias_region_full_image(uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                                                uint8_t image_aspects, const AliasRegionSpec& r) {
    if (effective_aspects(image_aspects, r.aspects) != image_aspects)
        return false;
    const uint32_t bm = r.mip_count ? r.base_mip : 0u;
    const uint32_t mc = r.mip_count ? r.mip_count : mips;
    const uint32_t bl = r.layer_count ? r.base_layer : 0u;
    const uint32_t lc = r.layer_count ? r.layer_count : layers;
    if (bm != 0 || mc < mips || bl != 0 || lc < layers)
        return false;
    if (r.x1 == 0 && r.y1 == 0)
        return true;
    return mips == 1 && r.x0 == 0 && r.y0 == 0 && r.x1 >= width && r.y1 >= height;
}

bool RuntimeInvariants::alias_region_contains(uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                                              uint8_t image_aspects, const AliasRegionSpec& outer,
                                              const AliasRegionSpec& inner) {
    const uint8_t oa = effective_aspects(image_aspects, outer.aspects);
    const uint8_t ia = effective_aspects(image_aspects, inner.aspects);
    if ((ia & ~oa) != 0)
        return false;
    const uint32_t obm = outer.mip_count ? outer.base_mip : 0u;
    const uint32_t ome = obm + (outer.mip_count ? outer.mip_count : mips);
    const uint32_t ibm = inner.mip_count ? inner.base_mip : 0u;
    const uint32_t ime = ibm + (inner.mip_count ? inner.mip_count : mips);
    if (obm > ibm || ome < ime)
        return false;
    const uint32_t obl = outer.layer_count ? outer.base_layer : 0u;
    const uint32_t ole = obl + (outer.layer_count ? outer.layer_count : layers);
    const uint32_t ibl = inner.layer_count ? inner.base_layer : 0u;
    const uint32_t ile = ibl + (inner.layer_count ? inner.layer_count : layers);
    if (obl > ibl || ole < ile)
        return false;
    if (outer.x1 == 0 && outer.y1 == 0)
        return true;
    if (inner.x1 == 0 && inner.y1 == 0)
        return ime == ibm + 1 && outer.x0 == 0 && outer.y0 == 0 && outer.x1 >= std::max(1u, width >> ibm) &&
               outer.y1 >= std::max(1u, height >> ibm);
    return outer.x0 <= inner.x0 && outer.y0 <= inner.y0 && outer.x1 >= inner.x1 && outer.y1 >= inner.y1;
}

bool RuntimeInvariants::alias_region_covered(uint32_t width, uint32_t height, uint32_t mips, uint32_t layers,
                                             uint8_t image_aspects, bool alias_initialised,
                                             const std::vector<AliasRegionSpec>& init_regions,
                                             const AliasRegionSpec& read_region) {
    if (alias_initialised)
        return true;
    if (init_regions.empty())
        return false;
    const uint8_t want_aspects = effective_aspects(image_aspects, read_region.aspects);
    const uint32_t bm = read_region.mip_count ? read_region.base_mip : 0u;
    const uint32_t me = std::min(mips, bm + (read_region.mip_count ? read_region.mip_count : mips));
    const uint32_t bl = read_region.layer_count ? read_region.base_layer : 0u;
    const uint32_t le = std::min(layers, bl + (read_region.layer_count ? read_region.layer_count : layers));
    for (uint8_t bit : {uint8_t(VK_IMAGE_ASPECT_COLOR_BIT), uint8_t(VK_IMAGE_ASPECT_DEPTH_BIT),
                        uint8_t(VK_IMAGE_ASPECT_STENCIL_BIT)}) {
        if ((want_aspects & bit) == 0)
            continue;
        for (uint32_t m = bm; m < me; ++m) {
            const uint32_t mw = std::max(1u, width >> m);
            const uint32_t mh = std::max(1u, height >> m);
            const uint32_t rx0 = (read_region.x1 == 0 && read_region.y1 == 0) ? 0u : std::min(read_region.x0, mw);
            const uint32_t ry0 = (read_region.x1 == 0 && read_region.y1 == 0) ? 0u : std::min(read_region.y0, mh);
            const uint32_t rx1 = (read_region.x1 == 0 && read_region.y1 == 0) ? mw : std::min(read_region.x1, mw);
            const uint32_t ry1 = (read_region.x1 == 0 && read_region.y1 == 0) ? mh : std::min(read_region.y1, mh);
            if (rx0 >= rx1 || ry0 >= ry1)
                continue;
            for (uint32_t l = bl; l < le; ++l)
                if (!rect_covered(rx0, ry0, rx1, ry1, m, l, bit, width, height, mips, layers, image_aspects,
                                  init_regions))
                    return false;
        }
    }
    return true;
}

bool RuntimeInvariants::decode_enhanced_subresource_range(uint32_t mips, uint32_t layers, uint8_t image_aspects,
                                                          uint32_t index_or_first_mip, uint32_t num_mips,
                                                          uint32_t first_slice, uint32_t num_slices,
                                                          uint32_t first_plane, uint32_t num_planes,
                                                          AliasRegionSpec& out) noexcept {
    out = {};
    if (mips == 0 || layers == 0 || image_aspects == 0)
        return false;
    const bool has_depth = (image_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
    const bool has_stencil = (image_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
    const uint32_t plane_count = (has_depth && has_stencil) ? 2u : 1u;
    auto plane_aspect = [&](uint32_t p) noexcept -> uint8_t {
        if (has_depth && has_stencil)
            return p == 0u ? uint8_t(VK_IMAGE_ASPECT_DEPTH_BIT) : uint8_t(VK_IMAGE_ASPECT_STENCIL_BIT);
        return image_aspects;
    };

    if (index_or_first_mip == 0xFFFFFFFFu) {
        out = {0, uint16_t(mips), 0, uint16_t(layers), 0, 0, 0, 0, image_aspects};
        return true;
    }

    if (num_mips == 0u) {
        const uint64_t plane_stride = uint64_t(mips) * uint64_t(layers);
        const uint64_t total_subres = plane_stride * uint64_t(plane_count);
        if (uint64_t(index_or_first_mip) >= total_subres)
            return false;
        const uint32_t mip = index_or_first_mip % mips;
        const uint32_t slice = (index_or_first_mip / mips) % layers;
        const uint32_t plane = uint32_t(uint64_t(index_or_first_mip) / plane_stride);
        out = {uint16_t(mip), 1u, uint16_t(slice), 1u, 0, 0, 0, 0, plane_aspect(plane)};
        return true;
    }

    if (index_or_first_mip >= mips || num_slices == 0u || first_slice >= layers || num_planes == 0u ||
        first_plane >= plane_count)
        return false;
    const uint32_t m_end = uint32_t(std::min<uint64_t>(uint64_t(index_or_first_mip) + num_mips, mips));
    const uint32_t l_end = uint32_t(std::min<uint64_t>(uint64_t(first_slice) + num_slices, layers));
    const uint32_t p_end = uint32_t(std::min<uint64_t>(uint64_t(first_plane) + num_planes, plane_count));
    uint8_t aspects = 0;
    for (uint32_t p = first_plane; p < p_end; ++p)
        aspects |= plane_aspect(p);
    if (aspects == 0 || m_end <= index_or_first_mip || l_end <= first_slice)
        return false;
    out = {uint16_t(index_or_first_mip),
           uint16_t(m_end - index_or_first_mip),
           uint16_t(first_slice),
           uint16_t(l_end - first_slice),
           0,
           0,
           0,
           0,
           aspects};
    return true;
}

bool RuntimeInvariants::alias_region_discard(uint32_t mips, uint32_t layers, uint8_t image_aspects,
                                             bool& alias_initialised, std::vector<AliasRegionSpec>& init_regions,
                                             const AliasRegionSpec& discard_region) {
    if (mips == 0 || layers == 0 || image_aspects == 0)
        return false;
    const uint8_t d_aspects = effective_aspects(image_aspects, discard_region.aspects);
    const uint32_t dm0 = discard_region.mip_count ? discard_region.base_mip : 0u;
    const uint32_t dm1 = std::min(mips, dm0 + (discard_region.mip_count ? discard_region.mip_count : mips));
    const uint32_t dl0 = discard_region.layer_count ? discard_region.base_layer : 0u;
    const uint32_t dl1 = std::min(layers, dl0 + (discard_region.layer_count ? discard_region.layer_count : layers));
    if (d_aspects == 0 || dm0 >= dm1 || dl0 >= dl1)
        return false;

    if (d_aspects == image_aspects && dm0 == 0 && dm1 == mips && dl0 == 0 && dl1 == layers) {
        alias_initialised = false;
        init_regions.clear();
        return true;
    }

    if (alias_initialised) {
        alias_initialised = false;
        init_regions.clear();
        init_regions.push_back({0, uint16_t(mips), 0, uint16_t(layers), 0, 0, 0, 0, image_aspects});
    }
    if (init_regions.empty())
        return true;

    std::vector<AliasRegionSpec> next;
    next.reserve(init_regions.size() + 4);
    for (const AliasRegionSpec& r : init_regions) {
        const uint8_t ra = effective_aspects(image_aspects, r.aspects);
        const uint32_t rm0 = r.mip_count ? r.base_mip : 0u;
        const uint32_t rm1 = std::min(mips, rm0 + (r.mip_count ? r.mip_count : mips));
        const uint32_t rl0 = r.layer_count ? r.base_layer : 0u;
        const uint32_t rl1 = std::min(layers, rl0 + (r.layer_count ? r.layer_count : layers));
        if (ra == 0 || rm0 >= rm1 || rl0 >= rl1)
            continue;

        const uint8_t hit_a = uint8_t(ra & d_aspects);
        const uint32_t om0 = std::max(rm0, dm0);
        const uint32_t om1 = std::min(rm1, dm1);
        const uint32_t ol0 = std::max(rl0, dl0);
        const uint32_t ol1 = std::min(rl1, dl1);
        if (hit_a == 0 || om0 >= om1 || ol0 >= ol1) {
            next.push_back(r);
            continue;
        }

        const uint8_t rem_a = uint8_t(ra & ~d_aspects);
        if (rem_a != 0)
            next.push_back({uint16_t(rm0), uint16_t(rm1 - rm0), uint16_t(rl0), uint16_t(rl1 - rl0), r.x0, r.y0, r.x1,
                            r.y1, rem_a});
        if (rm0 < om0)
            next.push_back({uint16_t(rm0), uint16_t(om0 - rm0), uint16_t(rl0), uint16_t(rl1 - rl0), r.x0, r.y0, r.x1,
                            r.y1, hit_a});
        if (om1 < rm1)
            next.push_back({uint16_t(om1), uint16_t(rm1 - om1), uint16_t(rl0), uint16_t(rl1 - rl0), r.x0, r.y0, r.x1,
                            r.y1, hit_a});
        if (rl0 < ol0)
            next.push_back({uint16_t(om0), uint16_t(om1 - om0), uint16_t(rl0), uint16_t(ol0 - rl0), r.x0, r.y0, r.x1,
                            r.y1, hit_a});
        if (ol1 < rl1)
            next.push_back({uint16_t(om0), uint16_t(om1 - om0), uint16_t(ol1), uint16_t(rl1 - ol1), r.x0, r.y0, r.x1,
                            r.y1, hit_a});
    }
    init_regions.swap(next);
    return true;
}

void RuntimeInvariants::note_scoped_barrier_gap(uint32_t vk_queue, uint32_t rec_id, uint32_t seg_idx,
                                                const char* detail) {
    if (!enabled())
        return;
    char buf[256];
    std::snprintf(buf, sizeof buf, "q=%u rec=%u seg=%u omitted scoped segment-entry dependency: %s", vk_queue, rec_id,
                  seg_idx, detail ? detail : "unknown");
    uint64_t dh = 0xcbf29ce484222325ull;
    if (detail)
        for (const char* p = detail; *p; ++p)
            dh = fnv1a_mix(dh, uint64_t(uint8_t(*p)));
    record_violation(Kind::ScopedBarrierReadAfterWriteGap,
                     make_key(Kind::ScopedBarrierReadAfterWriteGap, vk_queue, dh, seg_idx), buf);
}

void RuntimeInvariants::record_segment_meta(uint32_t rec_id, uint32_t seg_idx, SegmentMeta&& meta) {
    if (!enabled() || !seg_slots_)
        return;
    if (meta.written_ranges_skipped_oversize > 0)
        written_ranges_skipped_oversize_.fetch_add(meta.written_ranges_skipped_oversize, std::memory_order_relaxed);
    const uint64_t key = make_seg_key(rec_id, seg_idx);
    const size_t idx = size_t((key * 0x9E3779B97F4A7C15ull) >> 51) & (kSegMetaSlots - 1);
    SegMetaSlot& slot = seg_slots_[idx];
    uint64_t s = slot.seq.load(std::memory_order_relaxed);
    if ((s & 1u) != 0 || !slot.seq.compare_exchange_strong(s, s + 1, std::memory_order_acquire)) {
        segments_dropped_.fetch_add(1, std::memory_order_relaxed);
        return; // concurrent writer on colliding hash slot: drop rather than taking a lock in Close()
    }
    SegMetaPod pod{};
    pod.used_scoped_entry = meta.used_scoped_entry;
    pod.compute_family = meta.compute_family;
    pod.had_full_barrier = meta.had_full_barrier;
    pod.wrote_depth = meta.wrote_depth;
    pod.wrote_storage = meta.wrote_storage;
    pod.read_compute = meta.read_compute;
    pod.read_gfx = meta.read_gfx;
    pod.read_depth_att = meta.read_depth_att;
    pod.read_indirect = meta.read_indirect;
    pod.first_compute_had_depth_src = meta.first_compute_had_depth_src;
    pod.first_compute_had_storage_src = meta.first_compute_had_storage_src;
    pod.first_gfx_had_depth_src = meta.first_gfx_had_depth_src;
    pod.first_gfx_had_storage_src = meta.first_gfx_had_storage_src;
    pod.first_dsv_had_depth_src = meta.first_dsv_had_depth_src;
    pod.first_indirect_had_storage_src = meta.first_indirect_had_storage_src;
    pod.written_count = uint8_t(std::min(meta.written_dev_ranges.size(), kMaxInlineWrittenRanges));
    for (uint8_t i = 0; i < pod.written_count; ++i)
        pod.written[i] = meta.written_dev_ranges[i];
    pod.indirect_count = uint8_t(std::min(meta.indirect_read_dev_ranges.size(), kMaxInlineIndirectRanges));
    for (uint8_t i = 0; i < pod.indirect_count; ++i)
        pod.indirect_read[i] = meta.indirect_read_dev_ranges[i];
    slot.key = key;
    slot.meta = pod;
    slot.seq.store(s + 2, std::memory_order_release);

    segments_recorded_.fetch_add(1, std::memory_order_relaxed);
    if (pod.written_count > 0)
        written_ranges_recorded_.fetch_add(pod.written_count, std::memory_order_relaxed);
    if (meta.written_dev_ranges.size() > kMaxInlineWrittenRanges) {
        written_ranges_truncated_.fetch_add(meta.written_dev_ranges.size() - kMaxInlineWrittenRanges,
                                            std::memory_order_relaxed);
    }
    if (pod.indirect_count > 0)
        indirect_ranges_recorded_.fetch_add(pod.indirect_count, std::memory_order_relaxed);
    if (meta.indirect_read_dev_ranges.size() > kMaxInlineIndirectRanges) {
        indirect_ranges_truncated_.fetch_add(meta.indirect_read_dev_ranges.size() - kMaxInlineIndirectRanges,
                                             std::memory_order_relaxed);
    }
}

void RuntimeInvariants::apply_queue_waits_locked(uint32_t vk_queue, const VkSemaphoreSubmitInfo* waits,
                                                 size_t wait_count, const VkSemaphore* queue_timelines,
                                                 uint32_t queue_count) noexcept {
    if (!waits || wait_count == 0 || !queue_timelines || vk_queue >= kMaxTrackedQueues)
        return;
    QueueTrackState& qs = queue_state_[vk_queue];
    const uint32_t nq = std::min<uint32_t>(queue_count, kMaxTrackedQueues);
    for (size_t wi = 0; wi < wait_count; ++wi) {
        for (uint32_t pq = 0; pq < nq; ++pq) {
            if (pq == vk_queue || queue_timelines[pq] == VK_NULL_HANDLE)
                continue;
            if (waits[wi].semaphore == queue_timelines[pq]) {
                if (waits[wi].value > qs.synced_from[pq])
                    qs.synced_from[pq] = waits[wi].value;
                for (uint32_t k = 0; k < nq; ++k)
                    if (k != vk_queue && queue_state_[pq].synced_from[k] > qs.synced_from[k])
                        qs.synced_from[k] = queue_state_[pq].synced_from[k];
            }
        }
    }
}

void RuntimeInvariants::on_queue_waits(uint32_t vk_queue, const VkSemaphoreSubmitInfo* waits, size_t wait_count,
                                       const VkSemaphore* queue_timelines, uint32_t queue_count) {
    if (!enabled() || vk_queue >= kMaxTrackedQueues || !waits || wait_count == 0 || !queue_timelines)
        return;
    std::lock_guard<std::mutex> lk(track_mutex_);
    apply_queue_waits_locked(vk_queue, waits, wait_count, queue_timelines, queue_count);
}

void RuntimeInvariants::on_batch_submit(uint32_t vk_queue, uint64_t vk_serial, const SubmittedSegmentRef* segs,
                                        size_t seg_count, const VkSemaphoreSubmitInfo* waits, size_t wait_count,
                                        const VkSemaphore* queue_timelines, uint32_t queue_count,
                                        const uint64_t* queue_completed) {
    if (!enabled() || !seg_slots_ || vk_queue >= kMaxTrackedQueues)
        return;
    if (!segs || seg_count == 0) {
        on_queue_waits(vk_queue, waits, wait_count, queue_timelines, queue_count);
        return;
    }

    struct PendingIndirectGap {
        uint64_t dev_va;
        uint64_t bytes;
        uint32_t prod_q;
    };
    struct PendingScopedGap {
        uint32_t rec_id;
        uint32_t seg_idx;
        const char* detail;
    };
    std::vector<PendingIndirectGap> indirect_gaps;
    std::vector<PendingScopedGap> scoped_gaps;
    uint64_t local_segs_missed = 0;
    uint64_t local_indirect_checks = 0;
    uint64_t local_scoped_checks = 0;
    uint64_t local_queue_evicted = 0;

    auto read_meta = [&](uint64_t key, SegMetaPod& out) -> bool {
        const size_t idx = size_t((key * 0x9E3779B97F4A7C15ull) >> 51) & (kSegMetaSlots - 1);
        const SegMetaSlot& slot = seg_slots_[idx];
        const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0)
            return false;
        const uint64_t k = slot.key;
        const SegMetaPod pod = slot.meta;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) != s1 || k != key)
            return false;
        out = pod;
        return true;
    };

    {
        std::lock_guard<std::mutex> lk(track_mutex_);
        QueueTrackState& qs = queue_state_[vk_queue];
        const uint32_t nq = std::min<uint32_t>(queue_count, kMaxTrackedQueues);
        uint64_t completed[kMaxTrackedQueues]{};
        if (queue_completed) {
            for (uint32_t pq = 0; pq < nq; ++pq) {
                completed[pq] = queue_completed[pq];
                if (completed[pq] == 0)
                    continue;
                auto& pwrites = queue_state_[pq].writes;
                while (!pwrites.empty() && pwrites.front().serial <= completed[pq])
                    pwrites.pop_front();
            }
        }
        apply_queue_waits_locked(vk_queue, waits, wait_count, queue_timelines, queue_count);

        // Subtract `[wr_lo, wr_hi)` from another queue's pending write ranges so ring-buffer slot reuse on
        // `vk_queue` clears superseded writes from other queues while preserving non-overlapping live ranges.
        auto clear_other_queue_writes = [&](uint64_t wr_lo, uint64_t wr_hi) {
            for (uint32_t pq = 0; pq < nq; ++pq) {
                if (pq == vk_queue)
                    continue;
                auto& pwrites = queue_state_[pq].writes;
                if (pwrites.empty())
                    continue;
                std::deque<QueueWriteRecord> next;
                for (const QueueWriteRecord& w : pwrites) {
                    if (w.hi <= wr_lo || wr_hi <= w.lo) {
                        next.push_back(w);
                    } else {
                        if (w.lo < wr_lo)
                            next.push_back({w.lo, wr_lo, w.serial});
                        if (wr_hi < w.hi)
                            next.push_back({wr_hi, w.hi, w.serial});
                    }
                }
                while (next.size() > kMaxQueueWriteRanges) {
                    next.pop_front();
                    ++local_queue_evicted;
                }
                pwrites.swap(next);
            }
        };

        for (size_t si = 0; si < seg_count; ++si) {
            const SubmittedSegmentRef& sref = segs[si];
            SegMetaPod m{};
            if (!read_meta(make_seg_key(sref.rec_id, sref.seg_idx), m)) {
                ++local_segs_missed;
                continue;
            }

            // Cross-queue indirect argument visibility check:
            for (uint8_t ri = 0; ri < m.indirect_count; ++ri) {
                const DevRange& ir = m.indirect_read[ri];
                if (ir.lo >= ir.hi)
                    continue;
                ++local_indirect_checks;
                // If this segment itself wrote a range covering `ir`, `vk_queue` is the producer (any missing
                // intra-segment barrier is already caught in vk_translate.cpp); do not trip on older ring writes.
                bool written_in_this_seg = false;
                for (uint8_t wi = 0; wi < m.written_count; ++wi) {
                    if (m.written[wi].lo <= ir.lo && ir.hi <= m.written[wi].hi) {
                        written_in_this_seg = true;
                        break;
                    }
                }
                if (written_in_this_seg)
                    continue;
                for (uint32_t pq = 0; pq < nq; ++pq) {
                    if (pq == vk_queue)
                        continue;
                    const uint64_t synced = std::max(qs.synced_from[pq], completed[pq]);
                    const auto& pwrites = queue_state_[pq].writes;
                    for (auto rit = pwrites.rbegin(); rit != pwrites.rend(); ++rit) {
                        if (rit->serial <= synced)
                            break;
                        if (rit->lo < ir.hi && ir.lo < rit->hi) {
                            indirect_gaps.push_back({ir.lo, ir.hi - ir.lo, pq});
                            break;
                        }
                    }
                }
            }

            // ScopedSegmentBarriers same-queue RAW gap check:
            if (m.used_scoped_entry) {
                ++local_scoped_checks;
                if (qs.wrote_depth && !m.compute_family) {
                    if (m.read_compute && !m.first_compute_had_depth_src)
                        scoped_gaps.push_back({sref.rec_id, sref.seg_idx, "depth_write->compute_hzb_read"});
                    if (m.read_gfx && !m.first_gfx_had_depth_src)
                        scoped_gaps.push_back({sref.rec_id, sref.seg_idx, "depth_write->gfx_shader_read"});
                    if (m.read_depth_att && !m.first_dsv_had_depth_src)
                        scoped_gaps.push_back({sref.rec_id, sref.seg_idx, "depth_write->depth_attachment"});
                }
                if (qs.wrote_storage) {
                    if (m.read_indirect && !m.first_indirect_had_storage_src)
                        scoped_gaps.push_back({sref.rec_id, sref.seg_idx, "storage_write->indirect_read"});
                    if (m.read_compute && !m.first_compute_had_storage_src)
                        scoped_gaps.push_back({sref.rec_id, sref.seg_idx, "storage_write->compute_read"});
                    if (m.read_gfx && !m.first_gfx_had_storage_src)
                        scoped_gaps.push_back({sref.rec_id, sref.seg_idx, "storage_write->gfx_shader_read"});
                }
            }

            if (m.had_full_barrier) {
                qs.wrote_depth = m.wrote_depth;
                qs.wrote_storage = m.wrote_storage;
            } else {
                if (m.wrote_depth)
                    qs.wrote_depth = true;
                if (m.wrote_storage)
                    qs.wrote_storage = true;
            }

            for (uint8_t wi = 0; wi < m.written_count; ++wi) {
                const DevRange& wr = m.written[wi];
                if (wr.lo >= wr.hi)
                    continue;
                clear_other_queue_writes(wr.lo, wr.hi);
                if (qs.writes.size() >= kMaxQueueWriteRanges) {
                    qs.writes.pop_front();
                    ++local_queue_evicted;
                }
                qs.writes.push_back({wr.lo, wr.hi, vk_serial});
            }
        }
    }

    if (local_segs_missed > 0)
        segments_dropped_.fetch_add(local_segs_missed, std::memory_order_relaxed);
    if (local_indirect_checks > 0)
        indirect_checks_evaluated_.fetch_add(local_indirect_checks, std::memory_order_relaxed);
    if (local_scoped_checks > 0)
        scoped_barrier_checks_evaluated_.fetch_add(local_scoped_checks, std::memory_order_relaxed);
    if (local_queue_evicted > 0)
        queue_write_ranges_evicted_.fetch_add(local_queue_evicted, std::memory_order_relaxed);

    for (const auto& g : indirect_gaps)
        note_indirect_missing_barrier(0, g.dev_va, g.bytes, false, "ExecuteIndirect", "cross-queue", g.prod_q,
                                      vk_queue);
    for (const auto& g : scoped_gaps)
        note_scoped_barrier_gap(vk_queue, g.rec_id, g.seg_idx, g.detail);
}

bool RuntimeInvariants::dst_covers_indirect(VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept {
    const bool stage_ok =
        (dst_stage & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT)) != 0;
    const bool access_ok = (dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT)) != 0;
    return stage_ok && access_ok;
}

bool RuntimeInvariants::barrier_covers_depth_to_stage(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                                      VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                                                      VkPipelineStageFlags2 want_dst_stage,
                                                      VkAccessFlags2 want_dst_access) noexcept {
    constexpr VkPipelineStageFlags2 kDepthSrcStages =
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    constexpr VkAccessFlags2 kDepthSrcAccess =
        VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    if ((src_stage & kDepthSrcStages) == 0 || (src_access & kDepthSrcAccess) == 0)
        return false;
    const bool dst_st = (dst_stage & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | want_dst_stage)) != 0;
    const bool dst_ac = (dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | want_dst_access)) != 0;
    return dst_st && dst_ac;
}

bool RuntimeInvariants::barrier_covers_storage_to_stage(VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                                        VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                                                        VkPipelineStageFlags2 want_dst_stage,
                                                        VkAccessFlags2 want_dst_access) noexcept {
    constexpr VkPipelineStageFlags2 kStorageSrcStages =
        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    constexpr VkAccessFlags2 kStorageSrcAccess = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    if ((src_stage & kStorageSrcStages) == 0 || (src_access & kStorageSrcAccess) == 0)
        return false;
    const bool dst_st = (dst_stage & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | want_dst_stage)) != 0;
    const bool dst_ac = (dst_access & (VK_ACCESS_2_MEMORY_READ_BIT | want_dst_access)) != 0;
    return dst_st && dst_ac;
}

std::string RuntimeInvariants::format_summary() const {
    const Counts c = counts();
    const Coverage cov = coverage();
    const uint32_t uniq = unique_logged_count();
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "[gfx-invariant] summary: total=%llu unique_logged=%u (cap=%u) "
                  "detile_unmapped_page_reads=%llu indirect_unmapped_arg_buf=%llu indirect_missing_barrier=%llu "
                  "uninitialized_alias_reads=%llu scoped_barrier_read_after_write_gap=%llu | "
                  "coverage: detile_pages_checked=%llu indirect_arg_checks=%llu indirect_checks_evaluated=%llu "
                  "scoped_checks=%llu segs_recorded=%llu segs_dropped=%llu "
                  "written_ranges(recorded=%llu skipped_oversize=%llu truncated=%llu queue_evicted=%llu) "
                  "indirect_ranges(recorded=%llu truncated=%llu)",
                  static_cast<unsigned long long>(c.total()), uniq, kMaxUniqueLogs,
                  static_cast<unsigned long long>(c.detile_unmapped_page_reads),
                  static_cast<unsigned long long>(c.indirect_unmapped_arg_buf),
                  static_cast<unsigned long long>(c.indirect_missing_barrier),
                  static_cast<unsigned long long>(c.uninitialized_alias_reads),
                  static_cast<unsigned long long>(c.scoped_barrier_read_after_write_gap),
                  static_cast<unsigned long long>(cov.detile_pages_checked),
                  static_cast<unsigned long long>(cov.indirect_arg_checks),
                  static_cast<unsigned long long>(cov.indirect_checks_evaluated),
                  static_cast<unsigned long long>(cov.scoped_barrier_checks_evaluated),
                  static_cast<unsigned long long>(cov.segments_recorded),
                  static_cast<unsigned long long>(cov.segments_dropped),
                  static_cast<unsigned long long>(cov.written_ranges_recorded),
                  static_cast<unsigned long long>(cov.written_ranges_skipped_oversize),
                  static_cast<unsigned long long>(cov.written_ranges_truncated),
                  static_cast<unsigned long long>(cov.queue_write_ranges_evicted),
                  static_cast<unsigned long long>(cov.indirect_ranges_recorded),
                  static_cast<unsigned long long>(cov.indirect_ranges_truncated));
    return buf;
}

void RuntimeInvariants::dump_summary(FILE* out) const {
    if (!out)
        return;
    const Counts c = counts();
    if (!enabled() && c.total() == 0)
        return;
    const std::string line = format_summary();
    std::fprintf(out, "%s\n", line.c_str());
    std::fflush(out);
}

} // namespace host::gfx
