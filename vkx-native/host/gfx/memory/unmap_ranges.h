#pragma once

// Unmap-range normalization shared between GpuMemory's unmap paths and unit tests.
// Drops zero-length entries, coalesces overlapping/touching ranges that share the same `seq`,
// then drops any earlier-seq range completely subsumed by the union of later-seq unmaps in
// O(N log N) worst-case time via an ordered disjoint-interval union.

#include "gfx/memory/gpu_memory.h"
#include "os/clock.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <map>
#include <utility>
#include <vector>

namespace host::gfx::memory {

struct UnmapNormalizeStats {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> in_ranges{0};
    std::atomic<uint64_t> out_ranges{0};
    std::atomic<uint64_t> max_in_ranges{0};
    std::atomic<uint64_t> total_ns{0};
    std::atomic<uint64_t> max_ns{0};
    std::atomic<uint64_t> slow_batches{0}; // >= 2 ms
};

inline UnmapNormalizeStats& unmap_normalize_stats() noexcept {
    static UnmapNormalizeStats stats;
    return stats;
}

inline uint64_t unmap_monotonic_ns() noexcept {
    return os::mono_ns();
}

inline void unmap_update_atomic_max(std::atomic<uint64_t>& dst, uint64_t val) noexcept {
    uint64_t cur = dst.load(std::memory_order_relaxed);
    while (val > cur && !dst.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}

// Overflow-safe inclusive end address for a non-empty range [va, va + bytes).
// Precondition: bytes > 0.
inline constexpr uint64_t unmap_inclusive_end(uint64_t va, uint64_t bytes) noexcept {
    return (UINT64_MAX - va < bytes - 1u) ? UINT64_MAX : va + (bytes - 1u);
}

// Overflow-safe byte length for a non-empty inclusive range [lo, hi].
// Precondition: lo <= hi.
inline constexpr uint64_t unmap_bytes_from_inclusive(uint64_t lo, uint64_t hi) noexcept {
    const uint64_t span = hi - lo;
    return span == UINT64_MAX ? UINT64_MAX : span + 1u;
}

inline void normalize_unmap_ranges(std::vector<GpuMemory::UnmapRange>& unmapped) {
    if (unmapped.empty())
        return;
    const uint64_t t0 = unmap_monotonic_ns();
    const uint64_t raw_count = unmapped.size();

    // Filter out zero-length entries before sorting so every remaining interval has bytes >= 1.
    size_t n_valid = 0;
    for (size_t i = 0; i < unmapped.size(); ++i) {
        if (unmapped[i].bytes == 0)
            continue;
        if (n_valid != i)
            unmapped[n_valid] = unmapped[i];
        ++n_valid;
    }
    unmapped.resize(n_valid);
    if (unmapped.empty()) {
        const uint64_t dt = unmap_monotonic_ns() - t0;
        auto& st = unmap_normalize_stats();
        st.calls.fetch_add(1, std::memory_order_relaxed);
        st.in_ranges.fetch_add(raw_count, std::memory_order_relaxed);
        unmap_update_atomic_max(st.max_in_ranges, raw_count);
        st.total_ns.fetch_add(dt, std::memory_order_relaxed);
        unmap_update_atomic_max(st.max_ns, dt);
        if (dt >= 2'000'000ull)
            st.slow_batches.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    std::sort(unmapped.begin(), unmapped.end(), [](const GpuMemory::UnmapRange& a, const GpuMemory::UnmapRange& b) {
        if (a.seq != b.seq)
            return a.seq < b.seq;
        if (a.va != b.va)
            return a.va < b.va;
        return a.bytes < b.bytes;
    });

    // Phase 1: coalesce overlapping or touching ranges that share the same `seq`.
    size_t k = 0;
    uint64_t prev_hi = 0;
    for (size_t i = 0; i < unmapped.size(); ++i) {
        const uint64_t cur_lo = unmapped[i].va;
        const uint64_t cur_hi = unmap_inclusive_end(cur_lo, unmapped[i].bytes);
        const uint64_t cur_touch_lo = cur_lo > 0 ? cur_lo - 1u : 0u;
        if (k && unmapped[k - 1].seq == unmapped[i].seq && prev_hi >= cur_touch_lo) {
            if (cur_hi > prev_hi) {
                prev_hi = cur_hi;
                unmapped[k - 1].bytes = unmap_bytes_from_inclusive(unmapped[k - 1].va, prev_hi);
            }
        } else {
            unmapped[k] = unmapped[i];
            unmapped[k].bytes = unmap_bytes_from_inclusive(cur_lo, cur_hi);
            prev_hi = cur_hi;
            ++k;
        }
    }
    unmapped.resize(k);

    // Phase 2: drop any earlier range completely subsumed by the union of later-seq unmaps:
    // the later seqs already evict everything the earlier seq would have evicted, while preserving
    // exact seq boundaries for all non-subsumed or partially-overlapping bytes.
    // Fast path: if all surviving ranges share one `seq`, Phase 1 already made them strictly disjoint.
    if (unmapped.size() > 1 && unmapped.front().seq != unmapped.back().seq) {
        std::vector<GpuMemory::UnmapRange> dedup;
        dedup.reserve(unmapped.size());
        // Ordered union of disjoint, non-touching inclusive intervals [lo, hi] (lo -> hi).
        // Invariant: for any adjacent entries (lo1, hi1) and (lo2, hi2), hi1 + 1 < lo2.
        std::map<uint64_t, uint64_t> covered;
        for (size_t i = unmapped.size(); i-- > 0;) {
            const GpuMemory::UnmapRange& u = unmapped[i];
            const uint64_t u_lo = u.va;
            const uint64_t u_hi = unmap_inclusive_end(u_lo, u.bytes);

            auto it = covered.upper_bound(u_lo);
            if (it != covered.begin()) {
                auto prev = std::prev(it);
                if (prev->second >= u_hi)
                    continue; // completely subsumed by the later-seq union
            }

            dedup.push_back(u);

            uint64_t new_lo = u_lo;
            uint64_t new_hi = u_hi;
            const uint64_t touch_lo = new_lo > 0 ? new_lo - 1u : 0u;
            if (it != covered.begin()) {
                auto prev = std::prev(it);
                if (prev->second >= touch_lo) {
                    new_lo = prev->first;
                    if (prev->second > new_hi)
                        new_hi = prev->second;
                    it = covered.erase(prev);
                }
            }
            while (it != covered.end() && it->first <= (new_hi < UINT64_MAX ? new_hi + 1u : UINT64_MAX)) {
                if (it->second > new_hi)
                    new_hi = it->second;
                it = covered.erase(it);
            }
            covered.emplace_hint(it, new_lo, new_hi);
        }
        std::reverse(dedup.begin(), dedup.end());
        unmapped.swap(dedup);
    }

    const uint64_t dt = unmap_monotonic_ns() - t0;
    auto& st = unmap_normalize_stats();
    st.calls.fetch_add(1, std::memory_order_relaxed);
    st.in_ranges.fetch_add(raw_count, std::memory_order_relaxed);
    st.out_ranges.fetch_add(unmapped.size(), std::memory_order_relaxed);
    unmap_update_atomic_max(st.max_in_ranges, raw_count);
    st.total_ns.fetch_add(dt, std::memory_order_relaxed);
    unmap_update_atomic_max(st.max_ns, dt);
    if (dt >= 2'000'000ull)
        st.slow_batches.fetch_add(1, std::memory_order_relaxed);
}

// Sorted, disjoint coalesced [va, va + bytes) span built by sorting and merging contiguous or overlapping
// UnmapRange entries regardless of `seq`, while keeping the [raw_begin, raw_end) slice into the VA-sorted
// raw array, [min_seq, max_seq] bounds for O(1) fast-path seq checks, and [seg_begin, seg_end) into
// `UnmapIntervalIndex::segs` for O(log N) max-sequence range queries on mixed-seq spans.
struct CoalescedUnmapSpan {
    uint64_t va = 0;
    uint64_t bytes = 0;
    uint64_t hi = 0; // inclusive end address (unmap_inclusive_end(va, bytes))
    uint64_t min_seq = 0;
    uint64_t max_seq = 0;
    size_t raw_begin = 0;
    size_t raw_end = 0;
    size_t seg_begin = 0;
    size_t seg_end = 0;
};

// Strictly disjoint inclusive VA segment [lo, hi] stamped with the maximum unmap sequence covering it.
struct UnmapSeqSegment {
    uint64_t lo = 0;
    uint64_t hi = 0;
    uint64_t max_seq = 0;
};

// Shared sorted/coalesced max-sequence interval index built ONCE per unmap batch (in vk_init.cpp) and shared
// across bindless check, slot70, and RT invalidation (zero duplicate sorts, worst-case O(log N) queries with
// zero quadratic fallback even on large mixed-seq contiguous bursts).
struct UnmapIntervalIndex {
    std::vector<GpuMemory::UnmapRange> sorted_raw;
    std::vector<CoalescedUnmapSpan> spans;
    std::vector<UnmapSeqSegment> segs;
    std::vector<uint64_t> tree; // size 2 * segs.size(), iterative max segment tree

    void clear() noexcept {
        sorted_raw.clear();
        spans.clear();
        segs.clear();
        tree.clear();
    }

    bool empty() const noexcept { return spans.empty(); }

    void build(const GpuMemory::UnmapRange* ranges, size_t count) {
        clear();
        if (!ranges || !count)
            return;
        sorted_raw.reserve(count);
        bool already_sorted = true;
        uint64_t prev_va = 0;
        uint64_t prev_bytes = 0;
        uint64_t prev_seq = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto& u = ranges[i];
            if (u.bytes == 0)
                continue;
            const uint64_t clamped_bytes = unmap_bytes_from_inclusive(u.va, unmap_inclusive_end(u.va, u.bytes));
            if (!sorted_raw.empty()) {
                if (u.va < prev_va || (u.va == prev_va && clamped_bytes < prev_bytes) ||
                    (u.va == prev_va && clamped_bytes == prev_bytes && u.seq < prev_seq)) {
                    already_sorted = false;
                }
            }
            prev_va = u.va;
            prev_bytes = clamped_bytes;
            prev_seq = u.seq;
            sorted_raw.push_back(GpuMemory::UnmapRange{u.va, clamped_bytes, u.seq});
        }
        if (sorted_raw.empty())
            return;
        // Sort by (va, bytes, seq) so both `va` and `va + bytes` are non-decreasing for equal `va`
        // (allowing downstream consumers like BufferSlotTable to detect pre-sorted input and skip sorting).
        if (!already_sorted && sorted_raw.size() > 1u) {
            std::sort(sorted_raw.begin(), sorted_raw.end(),
                      [](const GpuMemory::UnmapRange& a, const GpuMemory::UnmapRange& b) noexcept {
                          if (a.va != b.va)
                              return a.va < b.va;
                          if (a.bytes != b.bytes)
                              return a.bytes < b.bytes;
                          return a.seq < b.seq;
                      });
        }

        const size_t raw_n = sorted_raw.size();
        spans.reserve(raw_n);
        for (size_t i = 0; i < raw_n; ++i) {
            const auto& r = sorted_raw[i];
            const uint64_t lo = r.va;
            const uint64_t hi = unmap_inclusive_end(lo, r.bytes);
            const uint64_t touch_lo = lo > 0 ? lo - 1u : 0u;
            if (!spans.empty() && spans.back().hi >= touch_lo) {
                auto& cur = spans.back();
                if (hi > cur.hi) {
                    cur.hi = hi;
                    cur.bytes = unmap_bytes_from_inclusive(cur.va, cur.hi);
                }
                if (r.seq < cur.min_seq)
                    cur.min_seq = r.seq;
                if (r.seq > cur.max_seq)
                    cur.max_seq = r.seq;
                cur.raw_end = i + 1u;
            } else {
                spans.push_back(
                    CoalescedUnmapSpan{lo, unmap_bytes_from_inclusive(lo, hi), hi, r.seq, r.seq, i, i + 1u, 0, 0});
            }
        }

        // Decompose each span into strictly disjoint max-seq segments in O(R log R) total time:
        // uniform spans emit 1 segment; mixed-seq spans run a max-heap sweep-line so range queries are O(log N).
        segs.reserve(spans.size());
        std::vector<std::pair<uint64_t, uint64_t>> heap; // max-heap of (seq, inclusive_hi)
        for (auto& sp : spans) {
            const size_t seg_begin = segs.size();
            if (sp.min_seq == sp.max_seq) {
                segs.push_back(UnmapSeqSegment{sp.va, sp.hi, sp.max_seq});
                sp.seg_begin = seg_begin;
                sp.seg_end = segs.size();
                continue;
            }
            heap.clear();
            size_t r = sp.raw_begin;
            uint64_t cur_x = sorted_raw[r].va;
            bool done = false;
            while (!done && (r < sp.raw_end || !heap.empty())) {
                if (heap.empty()) {
                    if (r >= sp.raw_end)
                        break;
                    if (sorted_raw[r].va > cur_x)
                        cur_x = sorted_raw[r].va;
                }
                while (r < sp.raw_end && sorted_raw[r].va <= cur_x) {
                    const uint64_t r_hi = unmap_inclusive_end(sorted_raw[r].va, sorted_raw[r].bytes);
                    if (r_hi >= cur_x) {
                        heap.emplace_back(sorted_raw[r].seq, r_hi);
                        std::push_heap(heap.begin(), heap.end());
                    }
                    ++r;
                }
                while (!heap.empty() && heap.front().second < cur_x) {
                    std::pop_heap(heap.begin(), heap.end());
                    heap.pop_back();
                }
                if (heap.empty())
                    continue;
                const uint64_t top_seq = heap.front().first;
                const uint64_t top_hi = heap.front().second;
                uint64_t seg_hi = top_hi;
                if (r < sp.raw_end && sorted_raw[r].va > cur_x && sorted_raw[r].va - 1u < seg_hi)
                    seg_hi = sorted_raw[r].va - 1u;
                if (segs.size() > seg_begin && segs.back().hi + 1u == cur_x && segs.back().max_seq == top_seq) {
                    segs.back().hi = seg_hi;
                } else {
                    segs.push_back(UnmapSeqSegment{cur_x, seg_hi, top_seq});
                }
                if (seg_hi == UINT64_MAX) {
                    done = true;
                } else {
                    cur_x = seg_hi + 1u;
                }
            }
            sp.seg_begin = seg_begin;
            sp.seg_end = segs.size();
        }

        const size_t n = segs.size();
        if (!n)
            return;
        tree.resize(2u * n);
        for (size_t i = 0; i < n; ++i)
            tree[n + i] = segs[i].max_seq;
        for (size_t i = n; --i > 0;)
            tree[i] = std::max(tree[i << 1], tree[(i << 1) | 1u]);
    }

    uint64_t query_tree_max(size_t l, size_t r) const noexcept {
        const size_t n = segs.size();
        uint64_t ans = 0;
        for (l += n, r += n; l < r; l >>= 1, r >>= 1) {
            if (l & 1u)
                ans = std::max(ans, tree[l++]);
            if (r & 1u)
                ans = std::max(ans, tree[--r]);
        }
        return ans;
    }

    // O(1) uniform fast-path + O(log S) mixed-seq max-sequence eviction check within `span`.
    bool span_evicts(const CoalescedUnmapSpan& span, uint64_t obj_va, uint64_t obj_bytes,
                     uint64_t created_seq) const noexcept {
        if (obj_bytes == 0)
            return false;
        const uint64_t obj_hi = unmap_inclusive_end(obj_va, obj_bytes);
        if (obj_hi < span.va || obj_va > span.hi)
            return false;
        if (span.max_seq != UINT64_MAX && created_seq >= span.max_seq)
            return false;
        if (span.min_seq == UINT64_MAX || created_seq < span.min_seq)
            return true;
        if (span.seg_begin >= span.seg_end)
            return false;
        const UnmapSeqSegment* const begin = segs.data() + span.seg_begin;
        const UnmapSeqSegment* const end = segs.data() + span.seg_end;
        const UnmapSeqSegment* first = std::lower_bound(
            begin, end, obj_va, [](const UnmapSeqSegment& s, uint64_t lo) noexcept { return s.hi < lo; });
        if (first == end || first->lo > obj_hi)
            return false;
        uint64_t max_seq = first->max_seq;
        const UnmapSeqSegment* next = first + 1;
        if (next != end && next->lo <= obj_hi) {
            const UnmapSeqSegment* last = std::upper_bound(
                next, end, obj_hi, [](uint64_t hi, const UnmapSeqSegment& s) noexcept { return hi < s.lo; });
            max_seq = query_tree_max(size_t(first - segs.data()), size_t(last - segs.data()));
        }
        return max_seq == UINT64_MAX || created_seq < max_seq;
    }

    // Worst-case O(log N) max-sequence query over the entire index for [obj_va, obj_va + obj_bytes).
    // Returns 0 and sets `hit = false` if disjoint; otherwise sets `hit = true` and returns the maximum unmap sequence
    // covering any byte of [obj_va, obj_va + obj_bytes).
    uint64_t max_seq_overlapping(uint64_t obj_va, uint64_t obj_bytes, bool& hit) const noexcept {
        hit = false;
        if (obj_bytes == 0 || segs.empty())
            return 0;
        const uint64_t obj_hi = unmap_inclusive_end(obj_va, obj_bytes);
        if (obj_hi < segs.front().lo || obj_va > segs.back().hi)
            return 0;
        const UnmapSeqSegment* const begin = segs.data();
        const UnmapSeqSegment* const end = begin + segs.size();
        const UnmapSeqSegment* first = std::lower_bound(
            begin, end, obj_va, [](const UnmapSeqSegment& s, uint64_t lo) noexcept { return s.hi < lo; });
        if (first == end || first->lo > obj_hi)
            return 0;
        hit = true;
        uint64_t max_seq = first->max_seq;
        const UnmapSeqSegment* next = first + 1;
        if (next != end && next->lo <= obj_hi) {
            const UnmapSeqSegment* last = std::upper_bound(
                next, end, obj_hi, [](uint64_t hi, const UnmapSeqSegment& s) noexcept { return hi < s.lo; });
            max_seq = query_tree_max(size_t(first - begin), size_t(last - begin));
        }
        return max_seq;
    }

    // Worst-case O(log N) max-sequence eviction query over the entire index for [obj_va, obj_va + obj_bytes).
    bool evicts_range(uint64_t obj_va, uint64_t obj_bytes, uint64_t created_seq) const noexcept {
        bool hit = false;
        const uint64_t max_seq = max_seq_overlapping(obj_va, obj_bytes, hit);
        return hit && (max_seq == UINT64_MAX || created_seq < max_seq);
    }
};

inline void coalesce_unmap_spans(const GpuMemory::UnmapRange* ranges, size_t count,
                                 std::vector<GpuMemory::UnmapRange>& out_sorted_raw,
                                 std::vector<CoalescedUnmapSpan>& out_spans) {
    out_sorted_raw.clear();
    out_spans.clear();
    if (!ranges || !count)
        return;
    out_sorted_raw.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (ranges[i].bytes == 0)
            continue;
        out_sorted_raw.push_back(ranges[i]);
    }
    if (out_sorted_raw.empty())
        return;
    std::sort(out_sorted_raw.begin(), out_sorted_raw.end(),
              [](const GpuMemory::UnmapRange& a, const GpuMemory::UnmapRange& b) noexcept {
                  if (a.va != b.va)
                      return a.va < b.va;
                  if (a.seq != b.seq)
                      return a.seq < b.seq;
                  return a.bytes < b.bytes;
              });
    // Merge adjacent/overlapping entries that share the exact same `seq` before grouping contiguous spans.
    size_t raw_n = 0;
    uint64_t prev_raw_hi = 0;
    for (size_t i = 0; i < out_sorted_raw.size(); ++i) {
        const uint64_t lo = out_sorted_raw[i].va;
        const uint64_t hi = unmap_inclusive_end(lo, out_sorted_raw[i].bytes);
        const uint64_t touch_lo = lo > 0 ? lo - 1u : 0u;
        if (raw_n && out_sorted_raw[raw_n - 1].seq == out_sorted_raw[i].seq && prev_raw_hi >= touch_lo) {
            if (hi > prev_raw_hi) {
                prev_raw_hi = hi;
                out_sorted_raw[raw_n - 1].bytes = unmap_bytes_from_inclusive(out_sorted_raw[raw_n - 1].va, prev_raw_hi);
            }
        } else {
            out_sorted_raw[raw_n] = out_sorted_raw[i];
            out_sorted_raw[raw_n].bytes = unmap_bytes_from_inclusive(lo, hi);
            prev_raw_hi = hi;
            ++raw_n;
        }
    }
    out_sorted_raw.resize(raw_n);

    out_spans.reserve(raw_n);
    for (size_t i = 0; i < raw_n; ++i) {
        const auto& r = out_sorted_raw[i];
        const uint64_t lo = r.va;
        const uint64_t hi = unmap_inclusive_end(lo, r.bytes);
        const uint64_t touch_lo = lo > 0 ? lo - 1u : 0u;
        if (!out_spans.empty() && out_spans.back().hi >= touch_lo) {
            auto& cur = out_spans.back();
            if (hi > cur.hi) {
                cur.hi = hi;
                cur.bytes = unmap_bytes_from_inclusive(cur.va, cur.hi);
            }
            if (r.seq < cur.min_seq)
                cur.min_seq = r.seq;
            if (r.seq > cur.max_seq)
                cur.max_seq = r.seq;
            cur.raw_end = i + 1u;
        } else {
            out_spans.push_back(
                CoalescedUnmapSpan{lo, unmap_bytes_from_inclusive(lo, hi), hi, r.seq, r.seq, i, i + 1u});
        }
    }
}

// Exact eviction predicate for an object [obj_va, obj_va + obj_bytes) stamped with `created_seq` that overlaps
// `span`. Returns true iff some constituent raw range overlapping the object has `r.seq == UINT64_MAX ||
// created_seq < r.seq`.
inline bool coalesced_span_evicts(const CoalescedUnmapSpan& span, const GpuMemory::UnmapRange* sorted_raw,
                                  uint64_t obj_va, uint64_t obj_bytes, uint64_t created_seq) noexcept {
    if (obj_bytes == 0)
        return false;
    if (span.max_seq != UINT64_MAX && created_seq >= span.max_seq)
        return false;
    if (span.min_seq == UINT64_MAX || created_seq < span.min_seq)
        return true;
    const uint64_t obj_hi = unmap_inclusive_end(obj_va, obj_bytes);
    for (size_t i = span.raw_begin; i < span.raw_end; ++i) {
        const auto& r = sorted_raw[i];
        if (r.va > obj_hi)
            break;
        if (r.seq != UINT64_MAX && created_seq >= r.seq)
            continue;
        if (unmap_inclusive_end(r.va, r.bytes) >= obj_va)
            return true;
    }
    return false;
}

} // namespace host::gfx::memory
