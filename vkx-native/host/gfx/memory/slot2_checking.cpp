#include "gfx/memory/slot2_checking.h"
#include "gfx/memory/range_c_shadow.h"

#include <algorithm>
#include <utility>

#include "diag/diag.h"

namespace host::gfx::memory {

namespace {

inline void cpu_pause_hint() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

} // namespace

void Slot2Checking::set_enabled(bool on) noexcept {
    const bool prev = enabled_.exchange(on, std::memory_order_acq_rel);
    if (prev && !on) {
        clear_tracking();
        clear_mapped_spans();
    }
}

void Slot2Checking::set_range(uint64_t base, uint64_t bytes) noexcept {
    if (!base || !bytes || bytes > UINT64_MAX - base) {
        clear_range();
        return;
    }
    slot2_hi_.store(base + bytes, std::memory_order_relaxed);
    slot2_lo_.store(base, std::memory_order_release);
}

void Slot2Checking::clear_range() noexcept {
    slot2_lo_.store(0, std::memory_order_release);
    slot2_hi_.store(0, std::memory_order_relaxed);
}

void Slot2Checking::note_span_mapped(uint64_t guest_va, uint64_t dev_va, uint64_t bytes) noexcept {
    if (!enabled_.load(std::memory_order_relaxed))
        return;
    seed_span_mapped(guest_va, dev_va, bytes);
}

void Slot2Checking::seed_span_mapped(uint64_t guest_va, uint64_t dev_va, uint64_t bytes) noexcept {
    if (!guest_va || !dev_va || !bytes || bytes > UINT64_MAX - dev_va)
        return;
    host::os::CheckedLockGuard lk(map_mu_);
    const uint64_t dev_hi = dev_va + bytes;
    for (MappedSpan& s : mapped_spans_) {
        if (s.guest_va == guest_va) {
            s.dev_lo = dev_va;
            s.dev_hi = dev_hi;
            goto recompute;
        }
    }
    if (mapped_spans_.size() < kMaxMappedSpans)
        mapped_spans_.push_back({guest_va, dev_va, dev_hi});
recompute:
    uint64_t dmin = UINT64_MAX;
    uint64_t dmax = 0;
    for (const MappedSpan& s : mapped_spans_) {
        dmin = std::min(dmin, s.dev_lo);
        dmax = std::max(dmax, s.dev_hi);
    }
    dev_max_.store(dmax, std::memory_order_relaxed);
    dev_min_.store(dmin, std::memory_order_release);
}

void Slot2Checking::clear_mapped_spans() noexcept {
    host::os::CheckedLockGuard lk(map_mu_);
    mapped_spans_.clear();
    dev_max_.store(0, std::memory_order_relaxed);
    dev_min_.store(UINT64_MAX, std::memory_order_release);
}

void Slot2Checking::note_span_unmapped(uint64_t guest_va) noexcept {
    if (!enabled_.load(std::memory_order_relaxed) || !guest_va)
        return;
    host::os::CheckedLockGuard lk(map_mu_);
    auto it = std::find_if(mapped_spans_.begin(), mapped_spans_.end(),
                           [guest_va](const MappedSpan& s) { return s.guest_va == guest_va; });
    if (it == mapped_spans_.end())
        return;
    mapped_spans_.erase(it);
    uint64_t dmin = UINT64_MAX;
    uint64_t dmax = 0;
    for (const MappedSpan& s : mapped_spans_) {
        dmin = std::min(dmin, s.dev_lo);
        dmax = std::max(dmax, s.dev_hi);
    }
    dev_max_.store(dmax, std::memory_order_relaxed);
    dev_min_.store(dmin, std::memory_order_release);
}

bool Slot2Checking::guest_span_for_device(uint64_t dev_va, uint64_t bytes, uint64_t& out_lo,
                                          uint64_t& out_hi) const noexcept {
    if (!enabled_.load(std::memory_order_relaxed) || !dev_va || !bytes)
        return false;
    const uint64_t dmin = dev_min_.load(std::memory_order_acquire);
    const uint64_t dmax = dev_max_.load(std::memory_order_relaxed);
    if (dev_va < dmin || dev_va >= dmax)
        return false;
    host::os::CheckedLockGuard lk(map_mu_);
    for (const MappedSpan& s : mapped_spans_) {
        if (dev_va >= s.dev_lo && dev_va < s.dev_hi) {
            const uint64_t off = dev_va - s.dev_lo;
            const uint64_t avail = s.dev_hi - dev_va;
            const uint64_t len = std::min(bytes, avail);
            const uint64_t gva = s.guest_va + off;
            return clip_to_range(gva, len, out_lo, out_hi);
        }
    }
    return false;
}

void Slot2Checking::set_reader_semaphores(VkDevice device, const VkSemaphore* sems, uint32_t count) noexcept {
    // Dekker-drain any in-flight vkGetSemaphoreCounterValue call before replacing or clearing handles.
    reader_sem_count_.store(0, std::memory_order_seq_cst);
    while (active_sem_queries_.load(std::memory_order_seq_cst) != 0)
        cpu_pause_hint();
    vk_device_.store(device, std::memory_order_relaxed);
    const uint32_t n = (device != VK_NULL_HANDLE && sems) ? std::min<uint32_t>(count, kMaxQueues) : 0u;
    for (uint32_t q = 0; q < n; ++q)
        reader_sems_[q].store(sems[q], std::memory_order_relaxed);
    for (uint32_t q = n; q < kMaxQueues; ++q)
        reader_sems_[q].store(VK_NULL_HANDLE, std::memory_order_relaxed);
    for (uint32_t q = 0; q < kMaxQueues; ++q)
        cached_completed_[q].store(0, std::memory_order_relaxed);
    reader_sem_count_.store(n, std::memory_order_release);
}

void Slot2Checking::set_completed_query_for_test(CompletedQueryFn fn, void* ctx) noexcept {
    completed_query_ctx_.store(ctx, std::memory_order_relaxed);
    completed_query_fn_.store(fn, std::memory_order_release);
}

void Slot2Checking::set_desc_image_resolver(ResolveDescImageFn fn, void* ctx) noexcept {
    desc_image_resolver_.store(nullptr, std::memory_order_seq_cst);
    while (active_img_resolves_.load(std::memory_order_seq_cst) != 0)
        cpu_pause_hint();
    desc_image_resolver_ctx_.store(ctx, std::memory_order_relaxed);
    desc_image_resolver_.store(fn, std::memory_order_release);
}

void Slot2Checking::note_device_lost() noexcept {
    device_lost_.store(true, std::memory_order_release);
    clear_tracking();
}

void Slot2Checking::advance_completed(uint32_t vk_q, uint64_t completed) noexcept {
    if (vk_q >= kMaxQueues || !completed || completed == UINT64_MAX)
        return;
    update_cached_completed(vk_q, completed);
}

void Slot2Checking::update_cached_completed(uint32_t vk_q, uint64_t value) noexcept {
    if (vk_q >= kMaxQueues || value == UINT64_MAX)
        return;
    uint64_t cur = cached_completed_[vk_q].load(std::memory_order_relaxed);
    while (cur < value && !cached_completed_[vk_q].compare_exchange_weak(cur, value, std::memory_order_release,
                                                                         std::memory_order_relaxed)) {
    }
}

Slot2Checking::QueryResult Slot2Checking::query_completed_unlocked(uint32_t vk_q) const noexcept {
    if (device_lost_.load(std::memory_order_acquire))
        return {0, true};
    if (vk_q >= kMaxQueues)
        return {0, false};
    if (const CompletedQueryFn fn = completed_query_fn_.load(std::memory_order_acquire)) {
        const uint64_t v = fn(completed_query_ctx_.load(std::memory_order_relaxed), vk_q);
        if (v == UINT64_MAX) {
            device_lost_.store(true, std::memory_order_release);
            return {0, true};
        }
        uint64_t cur = cached_completed_[vk_q].load(std::memory_order_relaxed);
        while (cur < v && !cached_completed_[vk_q].compare_exchange_weak(cur, v, std::memory_order_release,
                                                                         std::memory_order_relaxed)) {
        }
        return {std::max(v, cur), false};
    }
    active_sem_queries_.fetch_add(1, std::memory_order_seq_cst);
    uint64_t result = cached_completed_[vk_q].load(std::memory_order_acquire);
    bool lost = false;
    const uint32_t n = reader_sem_count_.load(std::memory_order_seq_cst);
    if (vk_q < n) {
        const VkDevice dev = vk_device_.load(std::memory_order_relaxed);
        const VkSemaphore sem = reader_sems_[vk_q].load(std::memory_order_relaxed);
        if (dev != VK_NULL_HANDLE && sem != VK_NULL_HANDLE) {
            uint64_t v = 0;
            const VkResult vr = vkGetSemaphoreCounterValue(dev, sem, &v);
            if (vr == VK_ERROR_DEVICE_LOST || (vr == VK_SUCCESS && v == UINT64_MAX)) {
                device_lost_.store(true, std::memory_order_release);
                lost = true;
            } else if (vr == VK_SUCCESS && v > result) {
                result = v;
                uint64_t cur = cached_completed_[vk_q].load(std::memory_order_relaxed);
                while (cur < v && !cached_completed_[vk_q].compare_exchange_weak(cur, v, std::memory_order_release,
                                                                                 std::memory_order_relaxed)) {
                }
            }
        }
    }
    active_sem_queries_.fetch_sub(1, std::memory_order_release);
    return {result, lost};
}

bool Slot2Checking::resolve_pending_desc_slot_unlocked(const Slot2PendingDescSlot& slot, uint64_t& out_lo,
                                                       uint64_t& out_hi) const noexcept {
    if (!slot.slot_base)
        return false;
    uint32_t words[8]{};
    const size_t nwords = (slot.kind == 4u) ? 4u : 8u;
    descriptor_snapshot_words(slot.slot_base, words, nwords);
    const bool is_img_desc = (nwords == 8u) && (((words[5] >> 20u) & 0xFu) == 4u) && (slot.kind != 2u);
    if (!is_img_desc) {
        if (words[2] == 0u || (words[0] == 0u && (words[1] & 0xFFFFu) == 0u))
            return false;
        uint64_t bda = uint64_t(words[0]) | (uint64_t(words[1] & 0xFFFFu) << 32u);
        if (bda & (1ull << 47u))
            bda |= 0xFFFF000000000000ull;
        const uint32_t stride = (words[1] >> 16u) & 0x3FFFu;
        const uint64_t desc_bytes = stride ? (uint64_t(words[2]) * uint64_t(stride)) : uint64_t(words[2]);
        if (!desc_bytes)
            return false;
        const uint64_t probe_bytes = (words[2] >= 0xFFFFFF00u) ? 16ull : desc_bytes;
        return guest_span_for_device(bda, probe_bytes, out_lo, out_hi);
    }
    const bool is_uav = (slot.kind == 1u);
    const uint32_t raw_idx = words[is_uav ? 7 : 0] & 0x7FFFFFFFu;
    if (!raw_idx)
        return false;
    active_img_resolves_.fetch_add(1, std::memory_order_seq_cst);
    const ResolveDescImageFn fn = desc_image_resolver_.load(std::memory_order_seq_cst);
    void* const ctx = desc_image_resolver_ctx_.load(std::memory_order_relaxed);
    uint64_t img_gva = 0, img_bytes = 0;
    const bool got = fn && fn(ctx, raw_idx, img_gva, img_bytes);
    active_img_resolves_.fetch_sub(1, std::memory_order_release);
    if (!got || !img_gva || !img_bytes)
        return false;
    return clip_to_range(img_gva, img_bytes, out_lo, out_hi);
}

void Slot2Checking::append_interval(std::vector<Slot2Interval>& dst, uint64_t lo, uint64_t hi) {
    if (lo >= hi)
        return;
    // Keep `dst` sorted and disjoint (merging overlapping or adjacent intervals within one submission).
    auto it =
        std::lower_bound(dst.begin(), dst.end(), lo, [](const Slot2Interval& a, uint64_t val) { return a.hi < val; });
    if (it != dst.end() && it->lo <= lo && hi <= it->hi)
        return; // already fully covered (fast path for repeated binds in one segment)
    if (it == dst.end() || hi < it->lo) {
        dst.insert(it, Slot2Interval{lo, hi});
        return;
    }
    it->lo = std::min(it->lo, lo);
    it->hi = std::max(it->hi, hi);
    auto next = it + 1;
    while (next != dst.end() && next->lo <= it->hi) {
        it->hi = std::max(it->hi, next->hi);
        ++next;
    }
    if (next != it + 1)
        dst.erase(it + 1, next);
}

void Slot2Checking::merge_intervals_into(std::vector<Slot2Interval>& dst, const std::vector<Slot2Interval>& src) {
    if (src.empty())
        return;
    if (dst.empty()) {
        dst = src;
        return;
    }
    for (const Slot2Interval& iv : src)
        append_interval(dst, iv.lo, iv.hi);
}

void Slot2Checking::coalesce_sorted(std::vector<Slot2Interval>& intervals) {
    if (intervals.empty())
        return;
    std::sort(intervals.begin(), intervals.end(), [](const Slot2Interval& a, const Slot2Interval& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    size_t out = 0;
    for (const Slot2Interval& iv : intervals) {
        if (iv.lo >= iv.hi)
            continue;
        if (out > 0 && iv.lo <= intervals[out - 1].hi) {
            if (iv.hi > intervals[out - 1].hi)
                intervals[out - 1].hi = iv.hi;
        } else {
            intervals[out++] = iv;
        }
    }
    intervals.resize(out);
}

void Slot2Checking::recompute_active_locked() noexcept {
    uint64_t total = 0;
    for (const auto& [_, entry] : queued_)
        total += entry.intervals.size();
    for (uint32_t q = 0; q < kMaxQueues; ++q)
        total += submitted_[q].size();
    active_intervals_.store(total, std::memory_order_relaxed);
    queued_submissions_.store(queued_.size(), std::memory_order_relaxed);
    uint64_t peak = peak_active_intervals_.load(std::memory_order_relaxed);
    while (total > peak && !peak_active_intervals_.compare_exchange_weak(peak, total, std::memory_order_relaxed)) {
    }
}

void Slot2Checking::prune_queue_locked(uint32_t vk_q, uint64_t done) noexcept {
    if (vk_q >= kMaxQueues || done == 0)
        return;
    auto& vec = submitted_[vk_q];
    if (vec.empty())
        return;
    size_t dst = 0;
    for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i].serial > done) {
            if (dst != i)
                vec[dst] = vec[i];
            ++dst;
        }
    }
    vec.resize(dst);
}

uint64_t Slot2Checking::note_queued(std::vector<Slot2Interval> intervals,
                                    std::vector<Slot2PendingDescSlot> desc_slots) {
    if (!enabled_.load(std::memory_order_relaxed) || device_lost_.load(std::memory_order_acquire))
        return 0;
    coalesce_sorted(intervals);
    if (intervals.empty() && desc_slots.empty())
        return 0;
    host::os::CheckedLockGuard lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || device_lost_.load(std::memory_order_acquire))
        return 0;
    uint64_t token = next_token_++;
    if (token == 0)
        token = next_token_++;
    queued_.emplace(token, QueuedEntry{std::move(intervals), std::move(desc_slots)});
    ++state_epoch_;
    recompute_active_locked();
    return token;
}

uint64_t Slot2Checking::note_submitted(uint64_t queued_token, std::vector<Slot2Interval> intervals, uint32_t vk_q,
                                       uint64_t vk_serial, uint64_t hint_completed,
                                       std::vector<Slot2Interval>* remaining_queued,
                                       std::vector<Slot2PendingDescSlot>* remaining_desc_slots) {
    if (!enabled_.load(std::memory_order_relaxed) || device_lost_.load(std::memory_order_acquire)) {
        if (queued_token != 0)
            note_cancelled(queued_token);
        return 0;
    }
    if (hint_completed && vk_q < kMaxQueues)
        update_cached_completed(vk_q, hint_completed);
    coalesce_sorted(intervals);
    if (remaining_queued)
        coalesce_sorted(*remaining_queued);

    host::os::CheckedLockGuard lk(mu_);
    if (!enabled_.load(std::memory_order_relaxed) || device_lost_.load(std::memory_order_acquire)) {
        if (queued_token != 0)
            queued_.erase(queued_token);
        recompute_active_locked();
        return 0;
    }

    // 1. Publish submitted intervals FIRST so there is zero unprotected window between queued and submitted.
    if (vk_q < kMaxQueues && vk_serial != 0) {
        const uint64_t done = cached_completed_[vk_q].load(std::memory_order_acquire);
        auto& dst = submitted_[vk_q];
        if (!intervals.empty() && vk_serial > done) {
            // Merge sorted `dst` and sorted disjoint `intervals` in O(N + K):
            //  - prune any `dst` entry with `serial <= done`
            //  - drop any `dst` entry completely subsumed by an incoming interval with `e.serial <= vk_serial`
            //  - NEVER merge intervals with different serials under normal load (preserves exact per-serial
            //  isolation!).
            std::vector<SubmittedInterval> merged;
            merged.reserve(dst.size() + intervals.size());
            size_t di = 0, ii = 0;
            size_t cover_hint = 0;
            auto is_subsumed = [&](const SubmittedInterval& e) -> bool {
                if (e.serial > vk_serial)
                    return false;
                while (cover_hint < intervals.size() && intervals[cover_hint].hi <= e.lo)
                    ++cover_hint;
                return cover_hint < intervals.size() && intervals[cover_hint].lo <= e.lo &&
                       e.hi <= intervals[cover_hint].hi;
            };
            while (di < dst.size() || ii < intervals.size()) {
                while (di < dst.size() && (dst[di].serial <= done || is_subsumed(dst[di])))
                    ++di;
                if (di >= dst.size()) {
                    if (ii >= intervals.size())
                        break;
                    const Slot2Interval& inc = intervals[ii++];
                    merged.push_back({inc.lo, inc.hi, vk_serial});
                } else if (ii >= intervals.size()) {
                    merged.push_back(dst[di++]);
                } else {
                    const SubmittedInterval& e = dst[di];
                    const Slot2Interval& inc = intervals[ii];
                    if (e.lo < inc.lo || (e.lo == inc.lo && e.hi < inc.hi)) {
                        merged.push_back(e);
                        ++di;
                    } else {
                        merged.push_back({inc.lo, inc.hi, vk_serial});
                        ++ii;
                    }
                }
            }
            // Enforce strict per-queue memory bound WITHOUT EVER dropping unretired coverage:
            // conservatively coalesce adjacent sorted pairs into `{a.lo, max(a.hi, b.hi), max(a.serial, b.serial)}`.
            while (merged.size() > kMaxSubmittedPerQueue) {
                overflow_coalesces_.fetch_add(1, std::memory_order_relaxed);
                size_t out = 0;
                for (size_t i = 0; i < merged.size(); i += 2) {
                    if (i + 1 < merged.size()) {
                        merged[out++] = {merged[i].lo, std::max(merged[i].hi, merged[i + 1].hi),
                                         std::max(merged[i].serial, merged[i + 1].serial)};
                    } else {
                        merged[out++] = merged[i];
                    }
                }
                merged.resize(out);
            }
            dst = std::move(merged);
        } else {
            prune_queue_locked(vk_q, done);
        }
    }

    // 2. Release, shrink, or allocate `queued_token` AFTER submitted intervals are visible.
    const bool has_rem_iv = remaining_queued && !remaining_queued->empty();
    const bool has_rem_desc = remaining_desc_slots && !remaining_desc_slots->empty();
    uint64_t out_token = 0;
    if (has_rem_iv || has_rem_desc) {
        if (queued_token == 0) {
            queued_token = next_token_++;
            if (queued_token == 0)
                queued_token = next_token_++;
        }
        QueuedEntry qe;
        if (has_rem_iv)
            qe.intervals = std::move(*remaining_queued);
        if (has_rem_desc)
            qe.desc_slots = std::move(*remaining_desc_slots);
        queued_[queued_token] = std::move(qe);
        out_token = queued_token;
    } else if (queued_token != 0) {
        queued_.erase(queued_token);
    }
    ++state_epoch_;
    recompute_active_locked();
    return out_token;
}

void Slot2Checking::note_cancelled(uint64_t queued_token) noexcept {
    if (queued_token == 0)
        return;
    host::os::CheckedLockGuard lk(mu_);
    if (queued_.erase(queued_token) > 0) {
        ++state_epoch_;
        recompute_active_locked();
    }
}

void Slot2Checking::check_free(uint64_t va, uint64_t bytes, uint64_t caller_pc) noexcept {
    if (!enabled_.load(std::memory_order_relaxed) || device_lost_.load(std::memory_order_acquire) || !bytes)
        return;
    uint64_t free_lo = 0, free_hi = 0;
    if (!clip_to_range(va, bytes, free_lo, free_hi))
        return;

    checks_.fetch_add(1, std::memory_order_relaxed);

    bool queued_hit = false;
    uint64_t q_ov_lo = 0, q_ov_hi = 0;
    std::vector<Slot2PendingDescSlot> pending_descs;

    struct QueueCand {
        bool valid = false;
        uint64_t ov_lo = 0;
        uint64_t ov_hi = 0;
        uint64_t serial = 0;
    };
    QueueCand cands[kMaxQueues]{};
    bool any_cand = false;

    uint64_t epoch0 = 0;
    auto scan_submitted_locked = [&]() HOST_REQUIRES(mu_) noexcept {
        for (uint32_t q = 0; q < kMaxQueues; ++q) {
            const auto& vec = submitted_[q];
            if (vec.empty())
                continue;
            const uint64_t done = cached_completed_[q].load(std::memory_order_acquire);
            for (const SubmittedInterval& e : vec) {
                if (e.lo >= free_hi)
                    break; // sorted by `lo`
                if (e.hi <= free_lo || e.serial <= done)
                    continue;
                if (!cands[q].valid || e.serial > cands[q].serial) {
                    cands[q].valid = true;
                    cands[q].ov_lo = std::max(free_lo, e.lo);
                    cands[q].ov_hi = std::min(free_hi, e.hi);
                    cands[q].serial = e.serial;
                    any_cand = true;
                }
            }
        }
    };
    {
        host::os::CheckedLockGuard lk(mu_);
        epoch0 = state_epoch_;
        // 1. Check queued-not-yet-submitted intervals first, and snapshot any queued volatile descriptor slots.
        for (const auto& [_, entry] : queued_) {
            for (const Slot2Interval& iv : entry.intervals) {
                if (iv.lo >= free_hi)
                    break; // sorted by `lo`
                if (iv.hi > free_lo) {
                    queued_hit = true;
                    q_ov_lo = std::max(free_lo, iv.lo);
                    q_ov_hi = std::min(free_hi, iv.hi);
                    break;
                }
            }
            if (queued_hit)
                break;
            if (!entry.desc_slots.empty())
                pending_descs.insert(pending_descs.end(), entry.desc_slots.begin(), entry.desc_slots.end());
        }
        if (!queued_hit) {
            // 2. For each queue, find the overlapping submitted interval with the maximum serial > cached_completed.
            scan_submitted_locked();
        }
    }

    // 1b. Resolve any queued/parked volatile descriptor slots strictly outside `mu_`.
    if (!queued_hit && !pending_descs.empty()) {
        for (const Slot2PendingDescSlot& ds : pending_descs) {
            uint64_t dlo = 0, dhi = 0;
            if (resolve_pending_desc_slot_unlocked(ds, dlo, dhi) && dlo < free_hi && dhi > free_lo) {
                queued_hit = true;
                q_ov_lo = std::max(free_lo, dlo);
                q_ov_hi = std::min(free_hi, dhi);
                break;
            }
        }
        // If an admission occurred while we were scanning `pending_descs` unlocked, the descriptor could have been
        // rewritten right after admission published its submitted interval: re-scan submitted intervals once so the
        // transition cannot hide a live reader.
        if (!queued_hit) {
            host::os::CheckedLockGuard lk(mu_);
            if (state_epoch_ != epoch0)
                scan_submitted_locked();
        }
    }

    if (queued_hit) {
        if (device_lost_.load(std::memory_order_acquire))
            return;
        hazards_.fetch_add(1, std::memory_order_relaxed);
        DIAG(mem_slot2_free_in_flight,
             "va=0x%llx bytes=%llu overlap_va=0x%llx overlap_bytes=%llu queue=pending reader_serial=0 completed=0 "
             "caller=0x%llx",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
             static_cast<unsigned long long>(q_ov_lo), static_cast<unsigned long long>(q_ov_hi - q_ov_lo),
             static_cast<unsigned long long>(caller_pc));
        return;
    }

    if (!any_cand)
        return;

    // 3. Query live GPU timeline semaphores strictly OUTSIDE `mu_` so completed work never false-positives.
    //    Collect results across all queues first so device loss suppresses the entire sample.
    bool saw_completed = false;
    uint64_t live_done[kMaxQueues]{};
    bool live_hit[kMaxQueues]{};
    for (uint32_t q = 0; q < kMaxQueues; ++q) {
        if (!cands[q].valid)
            continue;
        const QueryResult qr = query_completed_unlocked(q);
        if (qr.lost) {
            clear_tracking();
            return;
        }
        live_done[q] = qr.value;
        if (qr.value < cands[q].serial)
            live_hit[q] = true;
        else
            saw_completed = true;
    }

    if (device_lost_.load(std::memory_order_acquire))
        return;
    for (uint32_t q = 0; q < kMaxQueues; ++q) {
        if (!live_hit[q])
            continue;
        hazards_.fetch_add(1, std::memory_order_relaxed);
        DIAG(mem_slot2_free_in_flight,
             "va=0x%llx bytes=%llu overlap_va=0x%llx overlap_bytes=%llu queue=%u reader_serial=%llu completed=%llu "
             "caller=0x%llx",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
             static_cast<unsigned long long>(cands[q].ov_lo),
             static_cast<unsigned long long>(cands[q].ov_hi - cands[q].ov_lo), q,
             static_cast<unsigned long long>(cands[q].serial), static_cast<unsigned long long>(live_done[q]),
             static_cast<unsigned long long>(caller_pc));
    }

    // 4. Prune newly-observed completed entries so memory stays small and active_intervals stays accurate.
    if (saw_completed)
        prune_completed();
}

void Slot2Checking::prune_completed() noexcept {
    host::os::CheckedLockGuard lk(mu_);
    for (uint32_t q = 0; q < kMaxQueues; ++q)
        prune_queue_locked(q, cached_completed_[q].load(std::memory_order_acquire));
    recompute_active_locked();
}

void Slot2Checking::clear_tracking() noexcept {
    host::os::CheckedLockGuard lk(mu_);
    queued_.clear();
    for (uint32_t q = 0; q < kMaxQueues; ++q)
        submitted_[q].clear();
    ++state_epoch_;
    recompute_active_locked();
}

void Slot2Checking::reset() noexcept {
    device_lost_.store(false, std::memory_order_release);
    clear_range();
    {
        host::os::CheckedLockGuard lk(map_mu_);
        mapped_spans_.clear();
        dev_max_.store(0, std::memory_order_relaxed);
        dev_min_.store(UINT64_MAX, std::memory_order_release);
    }
    set_completed_query_for_test(nullptr, nullptr);
    set_desc_image_resolver(nullptr, nullptr);
    for (uint32_t q = 0; q < kMaxQueues; ++q)
        cached_completed_[q].store(0, std::memory_order_relaxed);
    {
        host::os::CheckedLockGuard lk(mu_);
        queued_.clear();
        for (uint32_t q = 0; q < kMaxQueues; ++q)
            submitted_[q].clear();
        next_token_ = 1;
        checks_.store(0, std::memory_order_relaxed);
        hazards_.store(0, std::memory_order_relaxed);
        active_intervals_.store(0, std::memory_order_relaxed);
        peak_active_intervals_.store(0, std::memory_order_relaxed);
        queued_submissions_.store(0, std::memory_order_relaxed);
        overflow_coalesces_.store(0, std::memory_order_relaxed);
    }
}

Slot2CheckingStats Slot2Checking::stats() const noexcept {
    Slot2CheckingStats s{};
    s.checks = checks_.load(std::memory_order_relaxed);
    s.hazards = hazards_.load(std::memory_order_relaxed);
    s.active_intervals = active_intervals_.load(std::memory_order_relaxed);
    s.peak_active_intervals = peak_active_intervals_.load(std::memory_order_relaxed);
    s.queued_submissions = queued_submissions_.load(std::memory_order_relaxed);
    s.overflow_coalesces = overflow_coalesces_.load(std::memory_order_relaxed);
    return s;
}

} // namespace host::gfx::memory
