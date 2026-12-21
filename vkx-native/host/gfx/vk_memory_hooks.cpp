#include "diag/diag.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

#include "gfx/memory/unmap_ranges.h"
#include "gfx/vk_backend.h"

namespace host::gfx {

namespace {

struct UnmapBatchProbeAtomics {
    std::atomic<uint64_t> batches{0};
    std::atomic<uint64_t> ranges{0};
    std::atomic<uint64_t> buf_views_ns{0};
    std::atomic<uint64_t> max_buf_views_ns{0};
    std::atomic<uint64_t> slot70_ns{0};
    std::atomic<uint64_t> slot70_lock_ns{0};
    std::atomic<uint64_t> max_slot70_lock_ns{0};
    std::atomic<uint64_t> slot70_overlap_ns{0};
    std::atomic<uint64_t> slot70_visits{0};
};
UnmapBatchProbeAtomics g_unmap_batch_probe{};

} // namespace

void reset_unmap_batch_probe_for_test() noexcept {
    g_unmap_batch_probe.batches.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.ranges.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.buf_views_ns.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.max_buf_views_ns.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.slot70_ns.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.slot70_lock_ns.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.max_slot70_lock_ns.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.slot70_overlap_ns.store(0, std::memory_order_relaxed);
    g_unmap_batch_probe.slot70_visits.store(0, std::memory_order_relaxed);
}

void read_unmap_batch_probe_for_test(uint64_t& out_batches, uint64_t& out_ranges, uint64_t& out_buf_views_ns,
                                     uint64_t& out_max_buf_views_ns, uint64_t& out_slot70_ns,
                                     uint64_t& out_slot70_lock_ns, uint64_t& out_max_slot70_lock_ns,
                                     uint64_t& out_slot70_overlap_ns, uint64_t& out_slot70_visits) noexcept {
    out_batches = g_unmap_batch_probe.batches.load(std::memory_order_acquire);
    out_ranges = g_unmap_batch_probe.ranges.load(std::memory_order_acquire);
    out_buf_views_ns = g_unmap_batch_probe.buf_views_ns.load(std::memory_order_acquire);
    out_max_buf_views_ns = g_unmap_batch_probe.max_buf_views_ns.load(std::memory_order_acquire);
    out_slot70_ns = g_unmap_batch_probe.slot70_ns.load(std::memory_order_acquire);
    out_slot70_lock_ns = g_unmap_batch_probe.slot70_lock_ns.load(std::memory_order_acquire);
    out_max_slot70_lock_ns = g_unmap_batch_probe.max_slot70_lock_ns.load(std::memory_order_acquire);
    out_slot70_overlap_ns = g_unmap_batch_probe.slot70_overlap_ns.load(std::memory_order_acquire);
    out_slot70_visits = g_unmap_batch_probe.slot70_visits.load(std::memory_order_acquire);
}

uint64_t VkDeviceContext::add_batch_unmap_hook(BatchUnmapHook hook) {
    std::lock_guard<std::mutex> lock(hooks_.batch_unmap_mutex);
    const uint64_t id = hooks_.batch_unmap_next++;
    hooks_.batch_unmap.emplace_back(id, std::move(hook));
    return id;
}

void VkDeviceContext::remove_batch_unmap_hook(uint64_t id) {
    if (!id)
        return;
    std::lock_guard<std::mutex> lock(hooks_.batch_unmap_mutex);
    std::erase_if(hooks_.batch_unmap, [id](const auto& e) { return e.first == id; });
}

uint64_t VkDeviceContext::add_map_tiles_unmap_applied_hook(MapTilesUnmapAppliedHook hook) {
    std::lock_guard<std::mutex> lock(hooks_.map_tiles_applied_mutex);
    const uint64_t id = hooks_.map_tiles_applied_next++;
    hooks_.map_tiles_applied.emplace_back(id, std::move(hook));
    return id;
}

void VkDeviceContext::remove_map_tiles_unmap_applied_hook(uint64_t id) {
    if (!id)
        return;
    std::lock_guard<std::mutex> lock(hooks_.map_tiles_applied_mutex);
    std::erase_if(hooks_.map_tiles_applied, [id](const auto& e) { return e.first == id; });
}

void VkDeviceContext::notify_map_tiles_unmap_applied(uint64_t unmap_seq) {
    // S7: Invoke under hooks_.map_tiles_applied_mutex (matching hooks_.batch_unmap and hooks_.unmap) so
    // remove_map_tiles_unmap_applied_hook() waits for any in-flight callback before device_release() deletes XsDevice.
    std::lock_guard<std::mutex> lock(hooks_.map_tiles_applied_mutex);
    for (const auto& [id, h] : hooks_.map_tiles_applied)
        if (h)
            h(unmap_seq);
}

void VkDeviceContext::on_memory_unmapped(const std::vector<memory::GpuMemory::UnmapRange>& unmapped) {
    if (unmapped.empty())
        return;
    using memory::unmap_monotonic_ns;
    using memory::unmap_update_atomic_max;
    const uint64_t t_start = unmap_monotonic_ns();
    uint64_t t_cur = t_start;

    // Sort and coalesce contiguous/overlapping [va, va+bytes) ranges once outside every mutex before scanning
    // Build the sorted/coalesced max-sequence interval index ONCE per unmap batch and share it across
    // bindless check, BufferSlotTable (pre-sorted raw input), slot70, and RT manager (zero duplicate sorting,
    // O(log N) max-sequence queries, preserving exact per-range seq boundaries).
    memory::UnmapIntervalIndex unmap_index;
    unmap_index.build(unmapped.data(), unmapped.size());
    if (unmap_index.empty())
        return;

    // 1. Batch bindless purge under a single lock with O(log M + k) ordered dest lookup.
    uint64_t bindless_ns = 0;
    if (__builtin_expect(bindless_check_enabled(), 0)) {
        bindless_note_unmap_index(unmap_index);
        const uint64_t t_after = unmap_monotonic_ns();
        bindless_ns = t_after - t_cur;
        t_cur = t_after;
    }
    for (const memory::CoalescedUnmapSpan& span : unmap_index.spans) {
        const uint64_t end = (UINT64_MAX - span.va < span.bytes) ? UINT64_MAX : (span.va + span.bytes);
        if (__builtin_expect(heaps_.overlaps_guest_heap_range(span.va, end), 0))
            heaps_.unregister_guest_heap_range(span.va, span.bytes);
    }

    // 2. Batch buffer-slot & native-buffer-view invalidation: single mutex hold each, reusing shared index.
    BufferViewsUnmapTiming bv{};
    evict_buffer_views_in_index(unmap_index, &bv);
    const uint64_t t_after_bv = unmap_monotonic_ns();
    const uint64_t buf_views_ns = t_after_bv - t_cur;
    disarm_direct_cpu_reads_in_index(unmap_index);
    const uint64_t t_after_cpu_read = unmap_monotonic_ns();
    const uint64_t cpu_read_ns = t_after_cpu_read - t_after_bv;
    t_cur = t_after_cpu_read;

    // 3. Batch unmap hooks (slot70 address texture cache): single slot70_mutex hold, shared UnmapIntervalIndex.
    Slot70UnmapTiming s70{};
    {
        std::lock_guard<std::mutex> lock(hooks_.batch_unmap_mutex);
        for (const auto& [id, h] : hooks_.batch_unmap)
            h(unmap_index, &s70);
    }
    const uint64_t t_after_s70 = unmap_monotonic_ns();
    const uint64_t slot70_ns = t_after_s70 - t_cur;
    t_cur = t_after_s70;

    // 4. RT unmap hook (sequence-bearing UnmapIntervalIndex) & any per-range registered hooks under
    // hooks_.unmap_mutex (synchronized with removal).
    uint64_t rt_ns = 0;
    uint64_t other_hooks_ns = 0;
    {
        std::lock_guard<std::mutex> lock(hooks_.unmap_mutex);
        if (rt_unmap_hook_id_) {
            if (rt_manager_.may_have_tracked_vas_lockfree())
                rt_manager_.on_va_ranges_freed_index(unmap_index);
            const uint64_t t_after_rt = unmap_monotonic_ns();
            rt_ns = t_after_rt - t_cur;
            t_cur = t_after_rt;
        }
        if (!hooks_.unmap.empty()) {
            for (const auto& u : unmap_index.sorted_raw)
                for (const auto& [id, h] : hooks_.unmap)
                    h(u.va, u.bytes, u.seq);
            const uint64_t t_after_other = unmap_monotonic_ns();
            other_hooks_ns = t_after_other - t_cur;
            t_cur = t_after_other;
        }
    }

    const uint64_t total_ns = t_cur - t_start;
    auto& p = unmap_prof_;
    p.batches.fetch_add(1, std::memory_order_relaxed);
    p.ranges.fetch_add(unmapped.size(), std::memory_order_relaxed);
    unmap_update_atomic_max(p.max_ranges, unmapped.size());
    p.total_ns.fetch_add(total_ns, std::memory_order_relaxed);
    unmap_update_atomic_max(p.max_ns, total_ns);
    p.bindless_ns.fetch_add(bindless_ns, std::memory_order_relaxed);
    p.buf_views_ns.fetch_add(buf_views_ns, std::memory_order_relaxed);
    p.buf_views_lock_ns.fetch_add(bv.lock_ns, std::memory_order_relaxed);
    p.buf_views_slots_ns.fetch_add(bv.slots_ns, std::memory_order_relaxed);
    p.buf_views_views_ns.fetch_add(bv.views_ns, std::memory_order_relaxed);
    p.rt_ns.fetch_add(rt_ns, std::memory_order_relaxed);
    p.slot70_ns.fetch_add(slot70_ns, std::memory_order_relaxed);
    p.slot70_lock_ns.fetch_add(s70.lock_ns, std::memory_order_relaxed);
    p.slot70_drain_ns.fetch_add(s70.drain_ns, std::memory_order_relaxed);
    p.slot70_overlap_ns.fetch_add(s70.overlap_ns, std::memory_order_relaxed);
    p.slot70_collect_ns.fetch_add(s70.collect_ns, std::memory_order_relaxed);
    p.slot70_defer_ns.fetch_add(s70.defer_ns, std::memory_order_relaxed);
    p.other_hooks_ns.fetch_add(other_hooks_ns, std::memory_order_relaxed);
    g_unmap_batch_probe.batches.fetch_add(1, std::memory_order_relaxed);
    g_unmap_batch_probe.ranges.fetch_add(unmapped.size(), std::memory_order_relaxed);
    g_unmap_batch_probe.buf_views_ns.fetch_add(buf_views_ns, std::memory_order_relaxed);
    unmap_update_atomic_max(g_unmap_batch_probe.max_buf_views_ns, buf_views_ns);
    g_unmap_batch_probe.slot70_ns.fetch_add(slot70_ns, std::memory_order_relaxed);
    g_unmap_batch_probe.slot70_lock_ns.fetch_add(s70.lock_ns, std::memory_order_relaxed);
    unmap_update_atomic_max(g_unmap_batch_probe.max_slot70_lock_ns, s70.lock_ns);
    g_unmap_batch_probe.slot70_overlap_ns.fetch_add(s70.overlap_ns, std::memory_order_relaxed);
    g_unmap_batch_probe.slot70_visits.fetch_add(s70.visits, std::memory_order_release);
    if (total_ns >= 2'000'000ull) {
        p.slow_batches.fetch_add(1, std::memory_order_relaxed);
        if (p.slow_logged.fetch_add(1, std::memory_order_relaxed) < 32u) {
            DIAG(gpu_slow_unmap_batch,
                 "total_ms=%.2f ranges=%zu coalesced=%zu seq_lo=%llu seq_hi=%llu bindless_ms=%.2f "
                 "buf_views_ms=%.2f bv_lock_ms=%.2f bv_slots_ms=%.2f bv_views_ms=%.2f bv_evict=%llu "
                 "cpu_read_ms=%.2f rt_ms=%.2f slot70_ms=%.2f s70_lock_ms=%.2f s70_drain_ms=%.2f "
                 "s70_overlap_ms=%.2f s70_collect_ms=%.2f s70_defer_ms=%.2f s70_evict=%llu s70_trim=%llu "
                 "s70_spared=%llu s70_visits=%llu other_ms=%.2f",
                 total_ns / 1e6, unmapped.size(), unmap_index.spans.size(),
                 static_cast<unsigned long long>(unmapped.front().seq),
                 static_cast<unsigned long long>(unmapped.back().seq), bindless_ns / 1e6, buf_views_ns / 1e6,
                 bv.lock_ns / 1e6, bv.slots_ns / 1e6, bv.views_ns / 1e6, static_cast<unsigned long long>(bv.evicted),
                 cpu_read_ns / 1e6, rt_ns / 1e6, slot70_ns / 1e6, s70.lock_ns / 1e6, s70.drain_ns / 1e6,
                 s70.overlap_ns / 1e6, s70.collect_ns / 1e6, s70.defer_ns / 1e6,
                 static_cast<unsigned long long>(s70.evicted), static_cast<unsigned long long>(s70.tail_trimmed),
                 static_cast<unsigned long long>(s70.spared), static_cast<unsigned long long>(s70.visits),
                 other_hooks_ns / 1e6);
        }
    }
}

uint32_t VkDeviceContext::evict_buffer_views_under_pressure_locked(NativeBufferViewKind kind, uint64_t completed_serial,
                                                                   uint32_t target_evict) {
    // Precondition: caller holds exclusive `nb_.view_mutex`, and DescriptorHeapStore's pool mutex is NOT held.
    // Never calls `delete NativeBufferView` while holding `nb_.view_mutex` (its destructor takes `host_imports_mu`
    // via `release_import_holders` and can stop loudly); instead releases descriptor slots in batches (`slot_index =
    // 0`) and pushes retired views into `nb_.ready_delete_views` so `reap_retired_buffer_views()` deletes them
    // off-lock.

    // Phase 1: Reap GPU-retired deferred views from the monotonic front of `nb_.deferred_views` under leaf
    // `nb_.retire_mutex` (extracting and clearing `slot_index` BEFORE pushing into `nb_.ready_delete_views`, then
    // releasing `nb_.retire_mutex` BEFORE calling `heaps_.release_buffer_descriptors` so `retire_mutex` stays leaf).
    const size_t pool_idx = buffer_view_pool_index(kind);
    uint32_t reaped = 0;
    uint32_t reaped_for_kind = 0;
    const uint32_t max_reap = std::max<uint32_t>(target_evict * 2u, 512u);
    struct ReapSlotItem {
        NativeBufferViewKind kind = NativeBufferViewKind::None;
        uint64_t serial = 0;
        uint32_t slot = 0;
    };
    ReapSlotItem stack_reap_items[512];
    std::vector<ReapSlotItem> heap_reap_items;
    ReapSlotItem* reap_items = stack_reap_items;
    if (max_reap > 512u) {
        heap_reap_items.resize(max_reap);
        reap_items = heap_reap_items.data();
    }
    uint32_t n_reap_items = 0;
    {
        std::lock_guard<std::mutex> rlock(nb_.retire_mutex);
        bool popped_any = false;
        while (!nb_.deferred_views.empty() && nb_.deferred_views.front().first <= completed_serial &&
               reaped < max_reap) {
            const uint64_t ser = nb_.deferred_views.front().first;
            NativeBufferView* v = nb_.deferred_views.front().second;
            nb_.deferred_views.pop_front();
            popped_any = true;
            if (v) {
                if (const uint32_t s = v->slot_index; s != 0) {
                    v->slot_index = 0;
                    reap_items[n_reap_items++] = {v->kind, ser, s};
                    ++reaped;
                    if (buffer_view_pool_index(v->kind) == pool_idx)
                        ++reaped_for_kind;
                }
                nb_.ready_delete_views.push_back(v);
            }
        }
        if (popped_any) {
            nb_.deferred_min_serial.store(nb_.deferred_views.empty() ? UINT64_MAX : nb_.deferred_views.front().first,
                                          std::memory_order_release);
            nb_.deferred_ready_count.store(uint32_t(nb_.ready_delete_views.size()), std::memory_order_release);
        }
    }
    if (n_reap_items > 0) {
        uint32_t reap_slots[512];
        uint32_t reap_batch_n = 0;
        NativeBufferViewKind reap_batch_kind = NativeBufferViewKind::None;
        uint64_t reap_batch_ser = 0;
        auto flush_reap_batch = [&]() {
            if (reap_batch_n > 0) {
                heaps_.release_buffer_descriptors(reap_batch_kind, reap_slots, reap_batch_n, reap_batch_ser,
                                                  completed_serial);
                reap_batch_n = 0;
            }
        };
        for (uint32_t i = 0; i < n_reap_items; ++i) {
            const ReapSlotItem& it = reap_items[i];
            if (reap_batch_n > 0 && (it.kind != reap_batch_kind || it.serial != reap_batch_ser || reap_batch_n == 512u))
                flush_reap_batch();
            if (reap_batch_n == 0) {
                reap_batch_kind = it.kind;
                reap_batch_ser = it.serial;
            }
            reap_slots[reap_batch_n++] = it.slot;
        }
        flush_reap_batch();
    }
    // Only skip Phase 2 live-view eviction when Phase 1 already reaped at least `target_evict` slots for THIS pool;
    // bailing out on `reaped > 0 && has_reclaimable_buffer_slot()` starved proactive eviction whenever `free_slots`
    // was non-empty and any unrelated or single deferred view retired.
    if (reaped_for_kind >= target_evict)
        return reaped_for_kind;
    const uint32_t evict_need = target_evict - reaped_for_kind;

    BufferViewCacheMap& pool_cache = nb_.view_caches[pool_idx];
    BufferViewPoolSlotTable& st = nb_.view_slots[pool_idx];
    if (st.max_slot == 0)
        return reaped_for_kind;

    // Phase 2: Bounded O(batch) 2-pass Second-Chance Clock-Hand sweep over ONLY this pool's slot-indexed pointer
    // array `nb_.view_slots[pool_idx]` — zero heap allocation (<= 512 batch), zero `nth_element`, and zero
    // full `unordered_map` traversal.
    const uint32_t max_s = st.max_slot;
    uint32_t hand = (st.hand >= 1u && st.hand <= max_s) ? st.hand : 1u;
    const uint32_t window =
        std::min<uint32_t>(max_s, std::max<uint32_t>(evict_need * 2u, std::min<uint32_t>(max_s, 2048u)));

    constexpr uint32_t kStackVictims = 512u;
    NativeBufferView* stack_victims[kStackVictims];
    std::vector<NativeBufferView*> heap_victims;
    NativeBufferView** victims = stack_victims;
    if (evict_need > kStackVictims) {
        heap_victims.resize(evict_need);
        victims = heap_victims.data();
    }
    uint32_t n_victims = 0;
    uint64_t scanned = 0;
    uint32_t first_cleared = 0;
    uint32_t steps_to_first_cleared = 0;

    auto advance = [&](uint32_t s) noexcept -> uint32_t { return (s >= max_s) ? 1u : (s + 1u); };

    // Pass 1: Evict cold (clock_ref == 0) idle views (`ref_count == 1`); give hot (clock_ref == 1) idle views a
    // second chance by clearing `clock_ref` to 0. Clear `st.slots[s] = nullptr` immediately on selection so Pass 2
    // can never double-pick a Pass-1 victim.
    uint32_t pass1_steps = 0;
    for (; pass1_steps < window && n_victims < evict_need; ++pass1_steps) {
        const uint32_t s = hand;
        hand = advance(hand);
        NativeBufferView* v = st.slots[s];
        if (!v)
            continue;
        ++scanned;
        if (!v->is_sole_cache_ref())
            continue;
        if (v->clock_ref.load(std::memory_order_relaxed) != 0u) {
            v->clock_ref.store(0u, std::memory_order_relaxed);
            if (!first_cleared) {
                first_cleared = s;
                steps_to_first_cleared = pass1_steps;
            }
            continue;
        }
        st.slots[s] = nullptr;
        victims[n_victims++] = v;
    }

    // Pass 2: If Pass 1's bounded window was mostly hot idle views whose `clock_ref` we just cleared, re-sweep from
    // `first_cleared` within that same window so we still hit `evict_need` in O(evict_need) without scanning the
    // rest of the 44k-slot pool.
    if (n_victims < evict_need && first_cleared != 0u) {
        uint32_t p2_hand = first_cleared;
        const uint32_t p2_limit = pass1_steps - steps_to_first_cleared;
        for (uint32_t i = 0; i < p2_limit && n_victims < evict_need; ++i) {
            const uint32_t s = p2_hand;
            p2_hand = advance(p2_hand);
            NativeBufferView* v = st.slots[s];
            if (!v)
                continue;
            ++scanned;
            if (!v->is_sole_cache_ref())
                continue;
            if (v->clock_ref.load(std::memory_order_relaxed) != 0u)
                continue;
            st.slots[s] = nullptr;
            victims[n_victims++] = v;
        }
        hand = p2_hand;
    }

    // Pass 3 (heavily-pinned safety net): Only if Pass 1's window contained ZERO idle views (all empty or pinned
    // `ref_count > 1`), continue scanning the remaining slots once so an urgent pool never spuriously reports
    // capacity exhaustion while idle views exist elsewhere in the partition.
    if (n_victims == 0 && pass1_steps < max_s) {
        const uint32_t rem = max_s - pass1_steps;
        for (uint32_t i = 0; i < rem && n_victims < evict_need; ++i) {
            const uint32_t s = hand;
            hand = advance(hand);
            NativeBufferView* v = st.slots[s];
            if (!v)
                continue;
            ++scanned;
            if (!v->is_sole_cache_ref())
                continue;
            st.slots[s] = nullptr;
            victims[n_victims++] = v;
        }
    }

    st.hand = hand;
    nb_.counters.pressure_scan_entries.fetch_add(scanned, std::memory_order_relaxed);
    if (n_victims == 0)
        return reaped_for_kind;

    // Synchronize-with the release(acq_rel) that dropped each idle victim's refcount to 1.
    std::atomic_thread_fence(std::memory_order_acquire);

    const uint64_t sub = submitted_serial();
    const bool immediate = (completed_serial >= sub);
    uint32_t stack_rel_slots[kStackVictims];
    std::vector<uint32_t> heap_rel_slots;
    uint32_t* rel_slots = stack_rel_slots;
    if (immediate && n_victims > kStackVictims) {
        heap_rel_slots.resize(n_victims);
        rel_slots = heap_rel_slots.data();
    }
    uint32_t n_rel_slots = 0;
    uint32_t evicted_count = 0;

    for (uint32_t i = 0; i < n_victims; ++i) {
        NativeBufferView* v = victims[i];
        auto it = pool_cache.find(make_buffer_view_cache_key(*v));
        if (__builtin_expect(it == pool_cache.end() || it->second != v, 0))
            stop_loudly("native buffer view cache key mismatch during pressure eviction", 0);
        if (__builtin_expect(!pool_cache.erase_if_sole_cache_ref(it), 0)) {
            // A concurrent sharded reader in `find_pinned_or_miss()` retained `v` before `erase` took `shard.mu`:
            // keep `v` live in `st.slots` and `view_intervals` rather than retiring it.
            st.slots[v->slot_index] = v;
            continue;
        }
        nb_.view_intervals.erase(v->guest_va, v);
        victims[evicted_count++] = v;
        if (immediate) {
            const uint32_t s = v->slot_index;
            v->slot_index = 0;
            if (s)
                rel_slots[n_rel_slots++] = s;
        }
    }
    if (evicted_count > 0) {
        std::lock_guard<std::mutex> rlock(nb_.retire_mutex);
        if (immediate) {
            for (uint32_t i = 0; i < evicted_count; ++i)
                nb_.ready_delete_views.push_back(victims[i]);
            nb_.deferred_ready_count.store(uint32_t(nb_.ready_delete_views.size()), std::memory_order_release);
        } else {
            for (uint32_t i = 0; i < evicted_count; ++i)
                enqueue_deferred_buffer_view_locked(sub, victims[i]);
        }
    }
    while (st.max_slot > 0 && st.slots[st.max_slot] == nullptr)
        --st.max_slot;
    if (st.max_slot > 0 && st.hand > st.max_slot)
        st.hand = 1u;
    if (n_rel_slots > 0)
        heaps_.release_buffer_descriptors(kind, rel_slots, n_rel_slots, sub, completed_serial);
    if (evicted_count > 0)
        nb_.counters.pressure_evictions.fetch_add(evicted_count, std::memory_order_relaxed);
    return reaped_for_kind + evicted_count;
}

} // namespace host::gfx
