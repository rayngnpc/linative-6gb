#include "gfx/rt_pool_plan.h"

#include <algorithm>
#include <utility>

namespace host::gfx {

namespace {

inline bool intervals_overlap(uint32_t a_first, uint32_t a_last, uint32_t b_first, uint32_t b_last) noexcept {
    return a_first <= b_last && b_first <= a_last;
}

inline bool overlaps_any_range(const RtPlanInput& t, std::span<const RtPlanPhaseRange> ranges) noexcept {
    for (const RtPlanPhaseRange& r : ranges) {
        if (intervals_overlap(t.first_phase, t.last_phase, r.first, r.last))
            return true;
    }
    return false;
}

inline bool sub_schedules_conflict(const RtPlanInput& a, const RtPlanInput& b,
                                   std::span<const RtPlanSubSchedule> sub_schedules) noexcept {
    for (const RtPlanSubSchedule& sched : sub_schedules) {
        const bool a_carried = a.first_phase < sched.entry_phase && a.last_phase >= sched.entry_phase;
        const bool b_carried = b.first_phase < sched.entry_phase && b.last_phase >= sched.entry_phase;
        if (sched.carried_keep_contents && (a_carried || b_carried))
            return true;
        if (a_carried && overlaps_any_range(b, sched.active_ranges))
            return true;
        if (b_carried && overlaps_any_range(a, sched.active_ranges))
            return true;
    }
    return false;
}

inline bool async_windows_conflict(const RtPlanInput& a, const RtPlanInput& b,
                                   std::span<const RtPlanAsyncOverlapWindow> async_windows) noexcept {
    for (const RtPlanAsyncOverlapWindow& w : async_windows) {
        const uint32_t first = std::min(w.overlap_first, w.async_first);
        if (first == w.async_first && w.overlap_last <= w.async_last)
            continue;
        const uint32_t last = std::max(w.overlap_last, w.async_last);
        const bool a_in_async = intervals_overlap(a.first_phase, a.last_phase, w.async_first, w.async_last);
        const bool b_in_async = intervals_overlap(b.first_phase, b.last_phase, w.async_first, w.async_last);
        if (a_in_async && intervals_overlap(b.first_phase, b.last_phase, first, last))
            return true;
        if (b_in_async && intervals_overlap(a.first_phase, a.last_phase, first, last))
            return true;
    }
    return false;
}

inline bool can_share_bytes(std::span<const RtPlanInput> inputs, size_t a, size_t b,
                            std::span<const RtPlanSubSchedule> sub_schedules,
                            std::span<const RtPlanAsyncOverlapWindow> async_windows) noexcept {
    if (!inputs[a].has_lifetime || !inputs[b].has_lifetime || inputs[a].no_share || inputs[b].no_share)
        return false;
    if (intervals_overlap(inputs[a].first_phase, inputs[a].last_phase, inputs[b].first_phase, inputs[b].last_phase))
        return false;
    if (sub_schedules_conflict(inputs[a], inputs[b], sub_schedules))
        return false;
    return !async_windows_conflict(inputs[a], inputs[b], async_windows);
}

std::pair<uint64_t, uint32_t> compute_chromatic_peak(std::span<const RtPlanInput> inputs,
                                                     const std::vector<size_t>& indices) {
    struct Event {
        uint32_t phase;
        uint8_t kind; // 0 = birth, 1 = death (closed intervals [first, last])
        int64_t delta;
    };
    std::vector<Event> events;
    events.reserve(indices.size() * 2);
    for (size_t idx : indices) {
        const RtPlanInput& t = inputs[idx];
        if (t.size == 0)
            continue;
        events.push_back({t.first_phase, 0, static_cast<int64_t>(t.size)});
        events.push_back({t.last_phase, 1, -static_cast<int64_t>(t.size)});
    }
    if (events.empty())
        return {0, 0};
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        if (a.phase != b.phase)
            return a.phase < b.phase;
        return a.kind < b.kind;
    });
    int64_t live = 0;
    uint64_t peak = 0;
    uint32_t peak_phase = 0;
    for (size_t i = 0; i < events.size();) {
        const uint32_t phase = events[i].phase;
        while (i < events.size() && events[i].phase == phase && events[i].kind == 0) {
            live += events[i].delta;
            ++i;
        }
        if (live > 0 && static_cast<uint64_t>(live) > peak) {
            peak = static_cast<uint64_t>(live);
            peak_phase = phase;
        }
        while (i < events.size() && events[i].phase == phase && events[i].kind == 1) {
            live += events[i].delta;
            ++i;
        }
    }
    return {peak, peak_phase};
}

void merge_occupied(std::vector<std::pair<uint64_t, uint64_t>>& intervals) {
    if (intervals.size() <= 1)
        return;
    std::sort(intervals.begin(), intervals.end());
    size_t w = 0;
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= intervals[w].second) {
            if (intervals[i].second > intervals[w].second)
                intervals[w].second = intervals[i].second;
        } else {
            intervals[++w] = intervals[i];
        }
    }
    intervals.resize(w + 1);
}

struct PlacedItem {
    size_t input_index = 0;
    uint64_t offset = 0;
};

uint64_t place_ordered(std::span<const RtPlanInput> inputs, const std::vector<size_t>& order, bool best_fit,
                       uint64_t buffer_image_granularity, std::span<const RtPlanSubSchedule> sub_schedules,
                       std::span<const RtPlanAsyncOverlapWindow> async_windows, std::vector<PlacedItem>& out_placed) {
    out_placed.clear();
    out_placed.reserve(order.size());
    std::vector<std::pair<uint64_t, uint64_t>> occupied;
    occupied.reserve(order.size());
    uint64_t heap_end = 0;

    for (size_t idx : order) {
        const RtPlanInput& t = inputs[idx];
        if (t.size == 0) {
            out_placed.push_back({idx, 0});
            continue;
        }
        // Keep pooled buffers 4 KiB-aligned for clean page-granularity aliasing in the RT pool planner
        // (runtime RangeTable was retired; retained to preserve planner alignment invariants).
        const uint64_t min_align = t.is_buffer ? kRtPlanRangeTableAlign : 1u;
        const uint64_t align = std::max<uint64_t>(t.alignment, min_align);
        occupied.clear();
        for (const PlacedItem& p : out_placed) {
            const RtPlanInput& pt = inputs[p.input_index];
            if (pt.size == 0)
                continue;
            if (can_share_bytes(inputs, idx, p.input_index, sub_schedules, async_windows))
                continue;
            uint64_t s = p.offset;
            uint64_t e = p.offset + pt.size;
            if (t.is_buffer != pt.is_buffer && buffer_image_granularity > 1) {
                s = rt_plan_align_down(s, buffer_image_granularity);
                e = rt_plan_align_up(e, buffer_image_granularity);
            }
            occupied.emplace_back(s, e);
        }
        merge_occupied(occupied);

        bool have_off = false;
        uint64_t best_off = 0;
        uint64_t best_slack = UINT64_MAX;
        uint64_t cursor = 0;
        for (const auto& [occ_s, occ_e] : occupied) {
            const uint64_t cand = rt_plan_align_up(cursor, align);
            if (cand <= occ_s && t.size <= occ_s - cand) {
                const uint64_t slack = occ_s - (cand + t.size);
                if (!best_fit) {
                    have_off = true;
                    best_off = cand;
                    break;
                }
                if (!have_off || slack < best_slack) {
                    have_off = true;
                    best_slack = slack;
                    best_off = cand;
                }
            }
            if (occ_e > cursor)
                cursor = occ_e;
        }
        if (!have_off)
            best_off = rt_plan_align_up(cursor, align);

        const uint64_t end = best_off + t.size;
        if (end > heap_end)
            heap_end = end;
        out_placed.push_back({idx, best_off});
    }
    return heap_end;
}

} // namespace

RtPlanResult plan_rt_pool(std::span<const RtPlanInput> inputs, uint64_t buffer_image_granularity,
                          uint32_t device_local_type_mask, std::span<const RtPlanSubSchedule> sub_schedules,
                          std::span<const RtPlanAsyncOverlapWindow> async_windows) {
    RtPlanResult res{};
    res.placements.resize(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        res.placements[i].input_index = i;
        res.placements[i].size = inputs[i].size;
        res.logical_sum_bytes += inputs[i].size;
    }

    std::vector<size_t> aliasable;
    aliasable.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const RtPlanInput& t = inputs[i];
        const bool invalid_interval = !t.has_lifetime || t.first_phase > t.last_phase;
        const bool needs_dedicated =
            t.requires_dedicated || t.no_share || invalid_interval || t.size == 0 || t.memory_type_bits == 0;
        if (needs_dedicated) {
            RtPlanPlacement& pl = res.placements[i];
            pl.offset = 0;
            pl.size = t.size;
            pl.group_index = UINT32_MAX;
            pl.dedicated = true;
            pl.shares_memory = false;
            if (t.size > 0) {
                ++res.dedicated_count;
                const uint64_t padded = rt_plan_align_up(t.size, std::max<uint64_t>(t.alignment, 4096u));
                res.dedicated_bytes += padded;
            }
            if (!t.is_buffer)
                ++res.non_aliased_image_count;
        } else {
            aliasable.push_back(i);
        }
    }

    // Partition aliasable targets into minimal groups with non-zero common memory_type_bits,
    // preserving at least one DEVICE_LOCAL memory type bit whenever both inputs support one.
    std::sort(aliasable.begin(), aliasable.end(), [&](size_t a, size_t b) {
        if (inputs[a].size != inputs[b].size)
            return inputs[a].size > inputs[b].size;
        return inputs[a].id < inputs[b].id;
    });

    struct RawGroup {
        uint32_t bits = 0;
        std::vector<size_t> indices;
    };
    std::vector<RawGroup> raw_groups;
    for (size_t idx : aliasable) {
        const uint32_t t_bits = inputs[idx].memory_type_bits;
        const bool t_has_dev = (t_bits & device_local_type_mask) != 0;
        bool placed = false;
        for (RawGroup& g : raw_groups) {
            const uint32_t common = g.bits & t_bits;
            if (common == 0)
                continue;
            const bool g_has_dev = (g.bits & device_local_type_mask) != 0;
            if ((t_has_dev || g_has_dev) && (common & device_local_type_mask) == 0)
                continue;
            g.bits = common;
            g.indices.push_back(idx);
            placed = true;
            break;
        }
        if (!placed)
            raw_groups.push_back({t_bits, {idx}});
    }

    res.groups.reserve(raw_groups.size());
    for (uint32_t gi = 0; gi < raw_groups.size(); ++gi) {
        const RawGroup& rg = raw_groups[gi];
        auto [peak, peak_phase] = compute_chromatic_peak(inputs, rg.indices);

        std::vector<size_t> by_size_desc = rg.indices;
        std::sort(by_size_desc.begin(), by_size_desc.end(), [&](size_t a, size_t b) {
            if (inputs[a].size != inputs[b].size)
                return inputs[a].size > inputs[b].size;
            const uint64_t dur_a = uint64_t(inputs[a].last_phase) - uint64_t(inputs[a].first_phase);
            const uint64_t dur_b = uint64_t(inputs[b].last_phase) - uint64_t(inputs[b].first_phase);
            if (dur_a != dur_b)
                return dur_a > dur_b;
            if (inputs[a].first_phase != inputs[b].first_phase)
                return inputs[a].first_phase < inputs[b].first_phase;
            return inputs[a].id < inputs[b].id;
        });

        std::vector<size_t> by_start = rg.indices;
        std::sort(by_start.begin(), by_start.end(), [&](size_t a, size_t b) {
            if (inputs[a].first_phase != inputs[b].first_phase)
                return inputs[a].first_phase < inputs[b].first_phase;
            if (inputs[a].size != inputs[b].size)
                return inputs[a].size > inputs[b].size;
            return inputs[a].id < inputs[b].id;
        });

        struct Candidate {
            const char* name;
            const std::vector<size_t>* order;
            bool best_fit;
        };
        const Candidate cands[3] = {
            {"size_desc_best_fit", &by_size_desc, true},
            {"size_desc_first_fit", &by_size_desc, false},
            {"start_first_fit", &by_start, false},
        };

        uint64_t best_size = UINT64_MAX;
        const char* best_name = "";
        std::vector<PlacedItem> best_items;
        std::vector<PlacedItem> scratch;
        for (const Candidate& c : cands) {
            const uint64_t sz = place_ordered(inputs, *c.order, c.best_fit, buffer_image_granularity, sub_schedules,
                                              async_windows, scratch);
            if (sz < best_size) {
                best_size = sz;
                best_name = c.name;
                best_items = scratch;
            }
        }

        // Round group allocation size up to 4 KiB (preserving at least 1 byte for non-empty groups).
        const uint64_t alloc_bytes = best_size ? rt_plan_align_up(best_size, 4096u) : 0;

        RtPlanGroup grp{};
        grp.group_index = gi;
        grp.memory_type_bits = rg.bits;
        grp.planned_bytes = alloc_bytes;
        grp.chromatic_peak_bytes = peak;
        grp.peak_phase = peak_phase;
        grp.strategy = best_name;
        grp.input_indices.reserve(best_items.size());
        for (const PlacedItem& it : best_items) {
            const RtPlanInput& t = inputs[it.input_index];
            grp.logical_sum_bytes += t.size;
            if (t.is_buffer)
                grp.has_buffers = true;
            grp.input_indices.push_back(it.input_index);

            RtPlanPlacement& pl = res.placements[it.input_index];
            pl.offset = it.offset;
            pl.size = t.size;
            pl.group_index = gi;
            pl.dedicated = false;
        }

        // Compute exact pairwise memory-overlap sets inside this group (controlling VK_IMAGE_CREATE_ALIAS_BIT
        // and host-plan alias hand-off invalidation).
        for (size_t i = 0; i < best_items.size(); ++i) {
            const size_t idx_a = best_items[i].input_index;
            const RtPlanInput& ta = inputs[idx_a];
            RtPlanPlacement& pa = res.placements[idx_a];
            for (size_t j = i + 1; j < best_items.size(); ++j) {
                const size_t idx_b = best_items[j].input_index;
                const RtPlanInput& tb = inputs[idx_b];
                RtPlanPlacement& pb = res.placements[idx_b];
                if (rt_plan_ranges_conflict(pa.offset, pa.size, ta.is_buffer, pb.offset, pb.size, tb.is_buffer,
                                            buffer_image_granularity)) {
                    pa.shares_memory = true;
                    pb.shares_memory = true;
                    pa.alias_input_indices.push_back(idx_b);
                    pb.alias_input_indices.push_back(idx_a);
                    ++res.total_shared_pairs;
                }
            }
            if (!ta.is_buffer) {
                if (pa.shares_memory)
                    ++res.aliased_image_count;
                else
                    ++res.non_aliased_image_count;
            }
        }

        res.aliased_heap_bytes += grp.planned_bytes;
        res.chromatic_lower_bound_bytes += grp.chromatic_peak_bytes;
        res.groups.push_back(std::move(grp));
    }

    res.chromatic_lower_bound_bytes += res.dedicated_bytes;
    res.total_planned_bytes = res.aliased_heap_bytes + res.dedicated_bytes;
    return res;
}

bool verify_rt_pool_plan(std::span<const RtPlanInput> inputs, const RtPlanResult& plan,
                         uint64_t buffer_image_granularity, const char** out_reason,
                         std::span<const RtPlanSubSchedule> sub_schedules,
                         std::span<const RtPlanAsyncOverlapWindow> async_windows) noexcept {
    if (plan.placements.size() != inputs.size()) {
        if (out_reason)
            *out_reason = "placement count mismatch";
        return false;
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
        const RtPlanInput& a = inputs[i];
        const RtPlanPlacement& pa = plan.placements[i];
        if (pa.input_index != i) {
            if (out_reason)
                *out_reason = "placement input_index mismatch";
            return false;
        }
        if (a.size == 0)
            continue;
        if (pa.dedicated) {
            if (pa.offset != 0 || pa.group_index != UINT32_MAX || pa.shares_memory) {
                if (out_reason)
                    *out_reason = "invalid dedicated placement";
                return false;
            }
            continue;
        }
        if (a.no_share) {
            if (out_reason)
                *out_reason = "no_share item placed in a shared group";
            return false;
        }
        if (pa.group_index >= plan.groups.size()) {
            if (out_reason)
                *out_reason = "group_index out of bounds";
            return false;
        }
        const RtPlanGroup& grp = plan.groups[pa.group_index];
        if ((grp.memory_type_bits & a.memory_type_bits) == 0) {
            if (out_reason)
                *out_reason = "memory_type_bits mismatch";
            return false;
        }
        const uint64_t req_align = a.is_buffer ? std::max<uint64_t>(a.alignment, kRtPlanRangeTableAlign) : a.alignment;
        if (req_align > 1 && (pa.offset % req_align) != 0) {
            if (out_reason)
                *out_reason = "alignment violation";
            return false;
        }
        if (pa.offset > grp.planned_bytes || a.size > grp.planned_bytes - pa.offset) {
            if (out_reason)
                *out_reason = "group bounds overflow";
            return false;
        }
        for (size_t j = i + 1; j < inputs.size(); ++j) {
            const RtPlanInput& b = inputs[j];
            const RtPlanPlacement& pb = plan.placements[j];
            if (b.size == 0 || pb.dedicated || pb.group_index != pa.group_index)
                continue;
            const bool conflict = rt_plan_ranges_conflict(pa.offset, a.size, a.is_buffer, pb.offset, b.size,
                                                          b.is_buffer, buffer_image_granularity);
            if (!conflict)
                continue;
            if (!a.has_lifetime || !b.has_lifetime || a.no_share || b.no_share) {
                if (out_reason)
                    *out_reason = (a.no_share || b.no_share) ? "no_share item on overlapping pair"
                                                             : "missing lifetime on overlapping pair";
                return false;
            }
            if (!pa.shares_memory || !pb.shares_memory) {
                if (out_reason)
                    *out_reason = "missing shares_memory flag on overlapping pair";
                return false;
            }
            if (a.first_phase <= b.last_phase && b.first_phase <= a.last_phase) {
                if (out_reason)
                    *out_reason = "live-lifetime memory overlap violation";
                return false;
            }
            if (sub_schedules_conflict(a, b, sub_schedules)) {
                if (out_reason)
                    *out_reason = "sub-schedule live-lifetime memory overlap violation";
                return false;
            }
            if (async_windows_conflict(a, b, async_windows)) {
                if (out_reason)
                    *out_reason = "async-overlap window memory aliasing violation";
                return false;
            }
        }
    }
    return true;
}

RtPlanResult rt_plan_remove_sharing(std::span<const RtPlanInput> inputs, const RtPlanResult& base,
                                    std::span<const RtPlanSubSchedule> sub_schedules,
                                    std::span<const RtPlanAsyncOverlapWindow> extra_windows, size_t* out_moved) {
    RtPlanResult res = base;
    const size_t n = std::min(inputs.size(), res.placements.size());
    std::vector<bool> moved(n, false);
    size_t moved_count = 0;
    for (size_t a = 0; a < n; ++a) {
        if (moved[a] || !base.placements[a].shares_memory)
            continue;
        for (size_t b : base.placements[a].alias_input_indices) {
            if (b <= a || b >= n || moved[b])
                continue;
            if (can_share_bytes(inputs, a, b, sub_schedules, extra_windows))
                continue;
            const size_t out = inputs[b].size < inputs[a].size ? b : (inputs[a].size < inputs[b].size ? a : b);
            moved[out] = true;
            ++moved_count;
            if (out == a)
                break;
        }
    }
    if (out_moved)
        *out_moved = moved_count;
    if (moved_count == 0)
        return res;

    for (size_t i = 0; i < n; ++i) {
        RtPlanPlacement& pl = res.placements[i];
        if (moved[i]) {
            const RtPlanInput& t = inputs[i];
            pl.offset = 0;
            pl.group_index = UINT32_MAX;
            pl.dedicated = true;
            pl.shares_memory = false;
            pl.alias_input_indices.clear();
            ++res.dedicated_count;
            res.dedicated_bytes += rt_plan_align_up(t.size, std::max<uint64_t>(t.alignment, 4096u));
            continue;
        }
        std::erase_if(pl.alias_input_indices, [&](size_t j) { return j < n && moved[j]; });
        pl.shares_memory = !pl.alias_input_indices.empty();
    }

    // The groups lose their moved members; offsets stay, so a group only shrinks to its last remaining byte.
    res.aliased_heap_bytes = 0;
    res.chromatic_lower_bound_bytes = 0;
    for (RtPlanGroup& g : res.groups) {
        std::erase_if(g.input_indices, [&](size_t j) { return j < n && moved[j]; });
        g.logical_sum_bytes = 0;
        g.has_buffers = false;
        uint64_t end = 0;
        for (size_t j : g.input_indices) {
            g.logical_sum_bytes += inputs[j].size;
            g.has_buffers = g.has_buffers || inputs[j].is_buffer;
            end = std::max(end, res.placements[j].offset + inputs[j].size);
        }
        g.planned_bytes = end ? rt_plan_align_up(end, 4096u) : 0;
        auto [peak, peak_phase] = compute_chromatic_peak(inputs, g.input_indices);
        g.chromatic_peak_bytes = peak;
        g.peak_phase = peak_phase;
        res.aliased_heap_bytes += g.planned_bytes;
        res.chromatic_lower_bound_bytes += g.chromatic_peak_bytes;
    }
    res.chromatic_lower_bound_bytes += res.dedicated_bytes;
    res.total_planned_bytes = res.aliased_heap_bytes + res.dedicated_bytes;

    res.aliased_image_count = 0;
    res.non_aliased_image_count = 0;
    uint64_t ends = 0;
    for (size_t i = 0; i < n; ++i) {
        ends += res.placements[i].alias_input_indices.size();
        if (inputs[i].is_buffer)
            continue;
        if (res.placements[i].shares_memory)
            ++res.aliased_image_count;
        else
            ++res.non_aliased_image_count;
    }
    res.total_shared_pairs = ends / 2;
    return res;
}

bool rt_plan_sharing_subset(const RtPlanResult& base, const RtPlanResult& plan) noexcept {
    if (base.placements.size() != plan.placements.size())
        return false;
    for (size_t i = 0; i < plan.placements.size(); ++i) {
        const RtPlanPlacement& p = plan.placements[i];
        const RtPlanPlacement& b = base.placements[i];
        if (!p.dedicated && (p.group_index != b.group_index || p.offset != b.offset || b.dedicated))
            return false;
        for (size_t j : p.alias_input_indices)
            if (std::find(b.alias_input_indices.begin(), b.alias_input_indices.end(), j) == b.alias_input_indices.end())
                return false;
    }
    return true;
}

} // namespace host::gfx
