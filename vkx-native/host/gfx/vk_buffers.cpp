#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <utility>

#include "diag/timeline.h"
#include "gfx/desc/pipeline_desc.h"
#include "gfx/memory/unmap_ranges.h"
#include "gfx/vk_backend.h"

namespace host::gfx {

namespace {

thread_local std::vector<NativeBufferView*> g_tls_copy_guard_releases;

void drain_slot_view_releases(std::vector<NativeBufferView*>& views) {
    for (NativeBufferView* v : views) {
        if (v)
            v->release_slot();
    }
    views.clear();
}

constexpr uint64_t span_exclusive_hi(const memory::CoalescedUnmapSpan& sp) noexcept {
    return (sp.hi == UINT64_MAX) ? UINT64_MAX : (sp.hi + 1u);
}

constexpr uint64_t slot_dest_hi(uint64_t dest) noexcept {
    return dest <= UINT64_MAX - 32ull ? (dest + 32ull) : UINT64_MAX;
}

constexpr uint64_t slot_data_hi(uint64_t guest_va, uint64_t byte_size) noexcept {
    return (guest_va && byte_size) ? ((guest_va <= UINT64_MAX - byte_size) ? (guest_va + byte_size) : UINT64_MAX)
                                   : 0ull;
}

inline void slot_tracked_span(const BufferSlotMeta& m, uint64_t& lo, uint64_t& hi) noexcept {
    lo = (m.guest_va && m.byte_size) ? m.guest_va : 0ull;
    hi = slot_data_hi(m.guest_va, m.byte_size);
    if (m.view_lo < m.view_hi) {
        lo = (lo < hi) ? std::min(lo, m.view_lo) : m.view_lo;
        hi = std::max(hi, m.view_hi);
    }
}

template <typename Shard> void expand_shard_dest_filters_locked(Shard& shard, uint64_t dest) noexcept {
    const uint64_t dest_hi = slot_dest_hi(dest);
    if (dest < shard.dest_min.load(std::memory_order_relaxed))
        shard.dest_min.store(dest, std::memory_order_release);
    if (dest_hi > shard.dest_max_hi.load(std::memory_order_relaxed))
        shard.dest_max_hi.store(dest_hi, std::memory_order_release);
}

template <typename Shard> void refresh_shard_dest_filters_locked(Shard& shard) noexcept {
    if (shard.flat_entries.empty()) {
        shard.dest_min.store(UINT64_MAX, std::memory_order_release);
        shard.dest_max_hi.store(0, std::memory_order_release);
        return;
    }
    if (shard.flat_entries.size() > 512)
        return;
    uint64_t dmin = UINT64_MAX;
    uint64_t dmax = 0;
    for (const auto& e : shard.flat_entries) {
        const uint64_t dhi = slot_dest_hi(e.dest);
        if (e.dest < dmin)
            dmin = e.dest;
        if (dhi > dmax)
            dmax = dhi;
    }
    shard.dest_min.store(dmin, std::memory_order_release);
    shard.dest_max_hi.store(dmax, std::memory_order_release);
}

template <typename Table, typename Shard>
void refresh_shard_bloom_locked(Table& table, size_t sid, Shard& shard) noexcept {
    if (shard.flat_entries.empty()) {
        shard.bloom.store(0, std::memory_order_release);
        table.clear_stripe_bloom_locked(sid);
        return;
    }
    if (shard.flat_entries.size() <= 64) {
        uint64_t b = 0;
        uint64_t sb[Table::kStripeBloomWords]{};
        for (const auto& e : shard.flat_entries) {
            b |= Table::bloom_bit(e.dest);
            const uint32_t sidx = Table::stripe_bloom_bit_index(e.dest >> vk_detail::kBufferSlotStripeShift);
            sb[sidx >> 6] |= uint64_t{1} << (sidx & 63u);
        }
        shard.bloom.store(b, std::memory_order_release);
        for (size_t i = 0; i < Table::kStripeBloomWords; ++i)
            table.stripe_bloom[sid].words[i].store(sb[i], std::memory_order_release);
    } else if (shard.flat_entries.size() <= 256) {
        uint64_t sb[Table::kStripeBloomWords]{};
        for (const auto& e : shard.flat_entries) {
            const uint32_t sidx = Table::stripe_bloom_bit_index(e.dest >> vk_detail::kBufferSlotStripeShift);
            sb[sidx >> 6] |= uint64_t{1} << (sidx & 63u);
        }
        for (size_t i = 0; i < Table::kStripeBloomWords; ++i)
            table.stripe_bloom[sid].words[i].store(sb[i], std::memory_order_release);
    }
}

template <typename Table, typename Shard>
void maybe_refresh_shard_filters_locked(Table& table, size_t sid, Shard& shard) noexcept {
    if (shard.flat_entries.empty()) {
        shard.bloom.store(0, std::memory_order_release);
        table.clear_stripe_bloom_locked(sid);
        shard.dest_min.store(UINT64_MAX, std::memory_order_release);
        shard.dest_max_hi.store(0, std::memory_order_release);
        shard.stale_erases = 0;
        return;
    }
    // Bloom and dest-VA bounds are conservative over-approximations (zero false negatives): amortize O(shard_size)
    // tight-bound rebuilds across small erasures and cap-evictions so exclusive shard locks stay O(1).
    if (shard.stale_erases >= 32u || shard.stale_erases * 4u >= shard.flat_entries.size()) {
        refresh_shard_bloom_locked(table, sid, shard);
        refresh_shard_dest_filters_locked(shard);
        shard.stale_erases = 0;
    }
}

template <typename Shard>
vk_detail::FlatBufferSlot shard_erase_slot_no_data_index_locked(Shard& shard, uint32_t idx) noexcept {
    const vk_detail::FlatBufferSlot erased = shard.flat_entries[idx];
    const uint32_t last = uint32_t(shard.flat_entries.size() - 1);
    if (idx != last) {
        const auto moved = shard.flat_entries[last];
        shard.flat_entries[idx] = moved;
        shard.metas[idx] = shard.metas[last];
        shard.index.update_flat_idx(moved.dest, idx);
    }
    shard.flat_entries.pop_back();
    shard.metas.pop_back();
    shard.index.erase(erased.dest);
    ++shard.stale_erases;
    return erased;
}

template <typename Table, typename Shard> void shard_erase_slot_locked(Table&, Shard& shard, uint32_t idx) noexcept {
    const vk_detail::FlatBufferSlot erased = shard_erase_slot_no_data_index_locked(shard, idx);
    if (erased.data_lo < erased.data_hi && !erased.is_unindexed()) {
        shard.data_index.erase(erased.data_lo, erased.dest);
        shard.sync_data_bounds_locked();
    }
}

template <typename Shard>
inline void update_data_index_for_slot(Shard& shard, const vk_detail::FlatBufferSlot& prev_flat, uint64_t prev_data_seq,
                                       uint64_t dest, uint64_t data_lo, uint64_t data_hi, uint64_t seq,
                                       bool skip_data_index) {
    const bool prev_indexed = (prev_flat.data_lo < prev_flat.data_hi) && !prev_flat.is_unindexed();
    const bool new_indexed = (data_lo < data_hi) && !skip_data_index;
    if (!prev_indexed && !new_indexed)
        return;
    if (prev_indexed && new_indexed) {
        if (prev_flat.data_lo == data_lo && prev_flat.data_hi == data_hi && prev_data_seq == seq)
            return;
        if (prev_flat.data_lo != data_lo)
            shard.data_index.erase(prev_flat.data_lo, dest);
        shard.data_index.insert_interval(data_lo, data_hi, dest, seq);
    } else if (prev_indexed) {
        shard.data_index.erase(prev_flat.data_lo, dest);
    } else {
        shard.data_index.insert_interval(data_lo, data_hi, dest, seq);
    }
    shard.sync_data_bounds_locked();
}

template <typename Table, typename Shard> bool evict_one_shard_slot_locked(Table& table, Shard& shard) noexcept {
    // Never silently drop a live native-tagged slot from BufferSlotTable: its descriptor bytes hold a heap index that
    // must be nulled on backing unmap or pressure eviction before the index is recycled.
    for (uint32_t i = 0; i < shard.flat_entries.size(); ++i) {
        if (!shard.flat_entries[i].has_native_slot()) {
            shard_erase_slot_locked(table, shard, i);
            return true;
        }
    }
    return false;
}

struct ShardMask {
    static constexpr size_t kWords = 4; // 256 shards
    uint64_t w[kWords]{};

    void set(size_t idx) noexcept { w[idx >> 6] |= uint64_t{1} << (idx & 63u); }
    bool test(size_t idx) const noexcept { return (w[idx >> 6] & (uint64_t{1} << (idx & 63u))) != 0; }
    bool empty() const noexcept { return (w[0] | w[1] | w[2] | w[3]) == 0; }
    void set_all() noexcept { w[0] = w[1] = w[2] = w[3] = ~uint64_t{0}; }
    void or_with(const ShardMask& other) noexcept {
        for (size_t i = 0; i < kWords; ++i)
            w[i] |= other.w[i];
    }
    ShardMask and_not(const ShardMask& other) const noexcept {
        ShardMask r{};
        for (size_t i = 0; i < kWords; ++i)
            r.w[i] = w[i] & ~other.w[i];
        return r;
    }
    template <typename Fn> void for_each(Fn&& fn) const {
        for (size_t wi = 0; wi < kWords; ++wi) {
            uint64_t m = w[wi];
            while (m) {
                const unsigned bit = unsigned(std::countr_zero(m));
                m &= m - 1u;
                fn(unsigned((wi << 6) + bit));
            }
        }
    }
};

template <typename Shard> struct ShardWriteGuard {
    Shard* shards = nullptr;
    ShardMask locked{};

    ShardWriteGuard(Shard* s, const ShardMask& mask) : shards(s) {
        mask.for_each([&](unsigned idx) {
            shards[idx].mutex.lock();
            locked.set(idx);
        });
    }
    ~ShardWriteGuard() { unlock_all(); }
    void unlock_all() noexcept {
        ShardMask m = locked;
        locked = ShardMask{};
        m.for_each([&](unsigned idx) { shards[idx].mutex.unlock(); });
    }
    ShardWriteGuard(const ShardWriteGuard&) = delete;
    ShardWriteGuard& operator=(const ShardWriteGuard&) = delete;
};

template <typename Table, size_t kShards, unsigned kStripeShift>
ShardMask range_shard_mask(uint64_t lo, uint64_t hi) noexcept {
    static_assert(kShards == ShardMask::kWords * 64, "ShardMask width must match kShards");
    ShardMask mask{};
    const uint64_t s0 = lo >> kStripeShift;
    const uint64_t s1 = (hi - 1u) >> kStripeShift;
    if (s1 - s0 >= kShards - 1u) {
        mask.set_all();
        return mask;
    }
    for (uint64_t s = s0; s <= s1; ++s)
        mask.set(Table::shard_index_from_stripe(s));
    return mask;
}

bool span_evicts_fast(const memory::UnmapIntervalIndex& index, const memory::CoalescedUnmapSpan& iv, uint64_t lo,
                      uint64_t hi, uint64_t created_seq) noexcept {
    if (lo >= hi || hi <= iv.va || lo > iv.hi)
        return false;
    if (iv.max_seq != UINT64_MAX && created_seq >= iv.max_seq)
        return false;
    if (iv.min_seq == UINT64_MAX || created_seq < iv.min_seq)
        return true;
    return index.span_evicts(iv, lo, hi - lo, created_seq);
}

template <typename CacheMap, typename SlotTable, size_t N>
void evict_native_buffer_views_in_ranges_locked(vk_detail::BufferViewIntervalIndex& intervals, CacheMap (&caches)[N],
                                                SlotTable (&slot_tables)[N], const memory::CoalescedUnmapSpan* merged,
                                                size_t merged_count, std::vector<NativeBufferView*>& evicted) {
    if (intervals.empty() || !merged_count)
        return;
    using BatchItem = typename CacheMap::BatchEraseItem;
    static thread_local std::vector<BatchItem> extracted;
    extracted.clear();
    intervals.extract_overlap_sorted(
        merged, merged_count, [](const memory::CoalescedUnmapSpan& s) noexcept { return s.va; },
        [](const memory::CoalescedUnmapSpan& s) noexcept { return span_exclusive_hi(s); },
        [&](NativeBufferView* v, uint64_t h) { extracted.push_back({h, v}); });
    const size_t n_evicted = extracted.size();
    if (n_evicted == 0u)
        return;

    evicted.reserve(evicted.size() + n_evicted);
    bool touched_max_slot[N]{};
    constexpr size_t kPrefetchDist = 8u;
    if (n_evicted <= 8u) {
        for (size_t i = 0; i < n_evicted; ++i) {
            NativeBufferView* v = extracted[i].view;
            evicted.push_back(v);
            const size_t pool_idx = VkDeviceContext::buffer_view_pool_index(v->kind);
            caches[pool_idx].erase_view(v, extracted[i].hash);
            auto& st = slot_tables[pool_idx];
            if (v->slot_index < st.slots.size() && st.slots[v->slot_index] == v) {
                st.slots[v->slot_index] = nullptr;
                if (v->slot_index == st.max_slot)
                    touched_max_slot[pool_idx] = true;
            }
        }
    } else {
        static thread_local std::vector<BatchItem> pool_items[N];
        for (size_t p = 0; p < N; ++p)
            pool_items[p].clear();
        for (size_t i = 0; i < n_evicted; ++i) {
            if (i + kPrefetchDist < n_evicted)
                __builtin_prefetch(extracted[i + kPrefetchDist].view, 0, 1);
            NativeBufferView* v = extracted[i].view;
            evicted.push_back(v);
            const size_t pool_idx = VkDeviceContext::buffer_view_pool_index(v->kind);
            pool_items[pool_idx].push_back(extracted[i]);
            auto& st = slot_tables[pool_idx];
            if (v->slot_index < st.slots.size() && st.slots[v->slot_index] == v) {
                st.slots[v->slot_index] = nullptr;
                if (v->slot_index == st.max_slot)
                    touched_max_slot[pool_idx] = true;
            }
        }
        for (size_t p = 0; p < N; ++p) {
            if (!pool_items[p].empty())
                caches[p].erase_batch(pool_items[p].data(), pool_items[p].size());
        }
    }
    for (size_t p = 0; p < N; ++p) {
        if (!touched_max_slot[p])
            continue;
        auto& st = slot_tables[p];
        while (st.max_slot > 0 && st.slots[st.max_slot] == nullptr)
            --st.max_slot;
    }
}

} // namespace

NativeBufferView::~NativeBufferView() {
    if (slot_index)
        ctx->descriptor_heaps().release_buffer_descriptor(kind, slot_index, ctx->submitted_serial(),
                                                          ctx->completed_serial());
}

void NativeBufferView::release_slot() noexcept {
    if (release_slot_only())
        ctx->retire_buffer_view(this);
}

bool NativeBufferView::on_last_live_ref() noexcept {
    // Called by the unique thread whose `HostObject::refs_` dropped 1 -> 0. Because `kLiveDoneBit` is not set yet,
    // no `release_slot()` on another thread can retire/delete `this` or recycle `slot_index` until `fetch_or` below.
    // When surviving tombstoned slot(s) still reference `slot_index`, queue a GPU-ordered `vkCmdCopyBuffer` null
    // write (slot 0 -> `slot_index`) that retains its own `slot_ref` until the GPU copy finishes — so `slot_index`
    // can never be freed or recycled before the GPU null write completes, and CPU never races live GPU readers.
    if (slot_ref_count() != 0u && slot_index != 0u) {
        retain_slot();
        if (!ctx->descriptor_heaps().queue_gpu_buffer_null(kind, slot_index, this))
            (void)release_slot_only();
    }
    const uint64_t prev = slot_state_.fetch_or(kLiveDoneBit, std::memory_order_acq_rel);
    return (prev >> 32) == 0u;
}

void NativeBufferView::last_release() noexcept {
    if (on_last_live_ref())
        ctx->retire_buffer_view(this);
}

// ---------------------------------------------------------------- Phase 2 native buffer descriptor views
void VkDeviceContext::note_buffer_slot(const BufferSlotMeta& meta) {
    if (!meta.dest)
        return;
    BufferSlotMeta m = meta;
    m.mapping_gen = nb_.mapping_gen.load(std::memory_order_acquire);
    uint64_t data_lo = 0, data_hi = 0;
    slot_tracked_span(m, data_lo, data_hi);
    // Permanent FrameArena data spans are never partially unmapped during gameplay: skip per-page reverse indexing
    // (`BufferDataPageIndex::upsert_page`/`erase_page`) and fall back to a shard scan in `evict_buffer_views_in_index`
    // only if an unmap ever overlaps FrameArena (shutdown / synthetic test teardown).
    const bool skip_data_index =
        (data_lo < data_hi) && gpu_memory_ready_ && gpu_memory_.is_frame_arena_guest_span(data_lo, data_hi);
    const size_t sid = BufferSlotTable::shard_index(m.dest);
    BufferSlotShard& shard = nb_.slots.shards[sid];
    NativeBufferView* overwritten_view = nullptr;

    auto do_insert = [&]() {
        std::unique_lock<vk_detail::AdaptiveRwSpinLock> lock(shard.mutex);
        if (__builtin_expect(m.created_unmap_seq == 0 || m.dest_unmap_seq == 0, 0)) {
            const uint64_t cur_seq = gpu_memory_ready_ ? gpu_memory_.unmap_seq() : 0;
            if (m.created_unmap_seq == 0)
                m.created_unmap_seq = cur_seq;
            if (m.dest_unmap_seq == 0)
                m.dest_unmap_seq = cur_seq;
        }
        const bool is_native = (m.has_native_slot != 0);
        const uint64_t data_seq = is_native ? 0ull : m.created_unmap_seq;
        const uint64_t packed_seq = FlatBufferSlot::pack_seq(m.dest_unmap_seq, skip_data_index, is_native);
        if (skip_data_index && !nb_.slots.has_unindexed_fa_slots.load(std::memory_order_relaxed))
            nb_.slots.has_unindexed_fa_slots.store(true, std::memory_order_release);

        auto overwrite_existing = [&](uint32_t existing) {
            const FlatBufferSlot prev_flat = shard.flat_entries[existing];
            const uint64_t prev_data_seq = prev_flat.has_native_slot() ? 0ull : shard.metas[existing].created_unmap_seq;
            NativeBufferView* const prev_view = shard.metas[existing].native_view;
            if (prev_view != m.native_view) {
                if (m.native_view)
                    m.native_view->retain_slot();
                overwritten_view = prev_view;
            }
            shard.metas[existing] = m;
            shard.flat_entries[existing] = {m.dest, data_lo, data_hi, packed_seq};
            update_data_index_for_slot(shard, prev_flat, prev_data_seq, m.dest, data_lo, data_hi, data_seq,
                                       skip_data_index);
        };

        auto finish_new_entry = [&](bool evicted) {
            if (data_lo < data_hi && !skip_data_index) {
                shard.data_index.insert_interval(data_lo, data_hi, m.dest, data_seq);
                shard.sync_data_bounds_locked();
            }
            expand_shard_dest_filters_locked(shard, m.dest);
            nb_.slots.note_global_dest(m.dest);
            const uint64_t bit = BufferSlotTable::bloom_bit(m.dest);
            if (evicted) {
                maybe_refresh_shard_filters_locked(nb_.slots, sid, shard);
            } else {
                shard.count.store(uint32_t(shard.flat_entries.size()), std::memory_order_release);
                nb_.slot_count.fetch_add(1, std::memory_order_seq_cst);
            }
            // Unconditionally set `m.dest`'s Bloom bits even when `evicted` skipped full rebuild (>64/256 slots in
            // shard).
            const uint64_t cur_b = shard.bloom.load(std::memory_order_relaxed);
            if ((cur_b & bit) == 0)
                shard.bloom.store(cur_b | bit, std::memory_order_release);
            nb_.slots.set_stripe_bloom_locked(sid, m.dest);
        };

        if (__builtin_expect(nb_.slot_count.load(std::memory_order_relaxed) < kBufferSlotTrackerMax, 1)) {
            bool inserted_slot = false;
            uint32_t& flat_idx_ref = shard.index.find_or_insert(m.dest, inserted_slot);
            if (!inserted_slot) {
                overwrite_existing(flat_idx_ref);
            } else {
                if (m.native_view)
                    m.native_view->retain_slot();
                const uint32_t flat_idx = uint32_t(shard.flat_entries.size());
                shard.flat_entries.push_back({m.dest, data_lo, data_hi, packed_seq});
                shard.metas.push_back(m);
                flat_idx_ref = flat_idx;
                finish_new_entry(/*evicted=*/false);
            }
        } else {
            const uint32_t existing = shard.index.find(m.dest);
            if (existing != vk_detail::FlatBufferSlotIndex::kNotFound) {
                overwrite_existing(existing);
            } else {
                if (m.native_view)
                    m.native_view->retain_slot();
                bool evicted = false;
                if (!shard.flat_entries.empty())
                    evicted = evict_one_shard_slot_locked(nb_.slots, shard);
                const uint32_t flat_idx = uint32_t(shard.flat_entries.size());
                shard.flat_entries.push_back({m.dest, data_lo, data_hi, packed_seq});
                shard.metas.push_back(m);
                shard.index.insert(m.dest, flat_idx);
                finish_new_entry(evicted);
            }
        }
        shard.written.store(shard.written.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    };

    // Dekker epoch + bounding-box bracket: linearizes `note_buffer_slot` against `evict_buffer_views_in_index` with
    // zero `nb_.slot_mutex` contention in the common (even-epoch) case AND when an active odd-epoch eviction batch's
    // bounding box `[evict_batch_lo, evict_batch_hi)` is strictly disjoint from both `[m.dest, m.dest + 32)` and
    // `[data_lo, data_hi)`. Because `stripe` is held > 0 throughout `do_insert()`, any *later* eviction epoch (`ep +
    // 2`) that might overlap this slot is guaranteed to wait in `drain_active_writers()` before scanning `data_index`.
    // Finalizing with `fetch_sub(1u, seq_cst)` also completes the Dekker pair with
    // `publish_buffer_descriptor_seqlock()`'s post-check on `gm.unmap_seq()`.
    const uint64_t dest_lo = m.dest;
    const uint64_t dest_hi = slot_dest_hi(m.dest);
    auto span_disjoint_from_evict_bloom = [&](uint64_t lo, uint64_t hi, uint64_t b_lo, uint64_t b_hi,
                                              uint8_t bloom_valid) noexcept -> bool {
        if (lo >= hi || hi <= b_lo || lo >= b_hi)
            return true;
        if (!bloom_valid)
            return false;
        const uint64_t p0 = lo >> vk_detail::NativeBufferState::kEvictPageShift;
        const uint64_t p1 = (hi - 1u) >> vk_detail::NativeBufferState::kEvictPageShift;
        if (p1 - p0 >= vk_detail::NativeBufferState::kEvictBloomMaxInlinePages)
            return false;
        for (uint64_t p = p0; p <= p1; ++p) {
            const uint32_t bit_idx = vk_detail::NativeBufferState::evict_batch_bloom_bit(p);
            const uint64_t w = nb_.evict_batch_bloom[bit_idx >> 6].load(std::memory_order_relaxed);
            if ((w & (uint64_t{1} << (bit_idx & 63u))) != 0u)
                return false;
        }
        return true;
    };
    auto disjoint_from_active_evict = [&](uint64_t ep) noexcept -> bool {
        const uint64_t b_lo = nb_.evict_batch_lo.load(std::memory_order_relaxed);
        const uint64_t b_hi = nb_.evict_batch_hi.load(std::memory_order_relaxed);
        const uint8_t bloom_valid = nb_.evict_batch_bloom_valid.load(std::memory_order_relaxed);
        bool disj = true;
        if (b_lo < b_hi) {
            disj = span_disjoint_from_evict_bloom(dest_lo, dest_hi, b_lo, b_hi, bloom_valid) &&
                   span_disjoint_from_evict_bloom(data_lo, data_hi, b_lo, b_hi, bloom_valid);
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (nb_.slot_evict_epoch.load(std::memory_order_relaxed) != ep)
            return false;
        return disj;
    };
    bool inserted = false;
    {
        const uint64_t ep0 = nb_.slot_evict_epoch.load(std::memory_order_acquire);
        const bool try_fast = ((ep0 & 1u) == 0u) || disjoint_from_active_evict(ep0);
        if (__builtin_expect(try_fast, 1)) {
            auto& stripe = nb_.slots.active_writers[sid & (BufferSlotTable::kWriterStripes - 1u)].active;
            stripe.fetch_add(1u, std::memory_order_seq_cst);
            const uint64_t ep1 = nb_.slot_evict_epoch.load(std::memory_order_seq_cst);
            bool ok = false;
            if (__builtin_expect((ep1 & 1u) == 0u, 1)) {
                ok = true;
            } else if (ep1 == ep0) {
                // `ep1 == ep0` after `seq_cst` proves the active odd epoch `ep0` has not ended or cleared its bloom
                // since `disjoint_from_active_evict(ep0)` succeeded; `stripe > 0` blocks `ep0 + 2`.
                ok = true;
            } else {
                ok = disjoint_from_active_evict(ep1) && (nb_.slot_evict_epoch.load(std::memory_order_seq_cst) == ep1);
            }
            if (__builtin_expect(ok, 1)) {
                do_insert();
                stripe.fetch_sub(1u, std::memory_order_seq_cst);
                inserted = true;
            } else {
                stripe.fetch_sub(1u, std::memory_order_release);
            }
        }
    }
    if (!inserted) {
        TL_LOCK_GUARD(nb_.slot_mutex, "nb.slot_mutex:note");
        do_insert();
    }
    if (overwritten_view)
        overwritten_view->release_slot();
}

uint32_t VkDeviceContext::begin_buffer_slot_copy_guard(uint64_t hint_va, bool& locked_global) noexcept {
    const uint32_t stripe_idx =
        uint32_t(BufferSlotTable::shard_index(hint_va) & (BufferSlotTable::kWriterStripes - 1u));
    if (__builtin_expect((nb_.slot_evict_epoch.load(std::memory_order_acquire) & 1u) == 0u, 1)) {
        auto& stripe = nb_.slots.active_writers[stripe_idx].active;
        stripe.fetch_add(1u, std::memory_order_seq_cst);
        if (__builtin_expect((nb_.slot_evict_epoch.load(std::memory_order_seq_cst) & 1u) == 0u, 1)) {
            locked_global = false;
            return stripe_idx;
        }
        stripe.fetch_sub(1u, std::memory_order_release);
    }
    nb_.slot_mutex.lock();
    locked_global = true;
    return stripe_idx;
}

void VkDeviceContext::end_buffer_slot_copy_guard(uint32_t stripe_idx, bool locked_global) noexcept {
    if (locked_global)
        nb_.slot_mutex.unlock();
    else
        nb_.slots.active_writers[stripe_idx].active.fetch_sub(1u, std::memory_order_release);
    if (__builtin_expect(!g_tls_copy_guard_releases.empty(), 0))
        drain_slot_view_releases(g_tls_copy_guard_releases);
}

void VkDeviceContext::copy_buffer_slots(uint64_t dst, uint64_t src, uint32_t count, bool caller_holds_writer_guard) {
    if (!count || nb_.slot_count.load(std::memory_order_acquire) == 0)
        return;
    const uint64_t span_bytes = uint64_t(count) * 32ull;
    if (span_bytes / 32ull != count || src > UINT64_MAX - span_bytes || dst > UINT64_MAX - span_bytes)
        return;
    const uint64_t src_end = src + span_bytes;
    const uint64_t dst_end = dst + span_bytes;

    // Single-slot lock-free double-bloom rejection (common for texture-to-texture CopyDescriptorsSimple(1, ...)):
    // skip TLS setup, stack bitset zeroing, and epoch checks whenever neither `src` nor `dst` holds a tracked slot.
    if (count == 1u) {
        const uint64_t s_stripe = src >> kBufferSlotStripeShift;
        const size_t s_sid = BufferSlotTable::shard_index_from_stripe(s_stripe);
        const uint64_t d_stripe = dst >> kBufferSlotStripeShift;
        const size_t d_sid = BufferSlotTable::shard_index_from_stripe(d_stripe);
        const bool src_maybe =
            nb_.slots.test_stripe_bloom_acquire(s_sid, s_stripe) &&
            nb_.slots.shards[s_sid].count.load(std::memory_order_acquire) != 0 &&
            (nb_.slots.shards[s_sid].bloom.load(std::memory_order_acquire) & BufferSlotTable::bloom_bit(src)) != 0;
        const bool dst_maybe =
            nb_.slots.test_stripe_bloom_acquire(d_sid, d_stripe) &&
            nb_.slots.shards[d_sid].count.load(std::memory_order_acquire) != 0 &&
            (nb_.slots.shards[d_sid].bloom.load(std::memory_order_acquire) & BufferSlotTable::bloom_bit(dst)) != 0;
        if (__builtin_expect(!src_maybe && !dst_maybe, 1))
            return;
    }

    // Fast path for small-to-medium descriptor table copies (<= 512 slots = <= 65 stripes = 16 KiB): avoid 256-bit
    // ShardMask scans, full `flat_entries` shard scans, and std::sort by walking 256-byte stripes directly with
    // lock-free bloom rejection and flat hash probes, tracking copied indices in an 8-word bitset.
    constexpr uint32_t kFastCopyMaxSlots = 512u;
    if (__builtin_expect(count <= kFastCopyMaxSlots, 1)) {
        struct SmallCopied {
            uint32_t idx;
            BufferSlotMeta meta;
        };
        // Avoid default-initializing 512 x 88 B of stack BufferSlotMeta on every copy_buffer_slots call, and keep it
        // lazily heap-allocated per thread (8 B in static .tbss instead of 45 KiB per thread).
        static thread_local std::unique_ptr<SmallCopied[]> copied_buf_owner;
        if (__builtin_expect(!copied_buf_owner, 0))
            copied_buf_owner = std::make_unique<SmallCopied[]>(kFastCopyMaxSlots);
        SmallCopied* const copied_buf = copied_buf_owner.get();
        uint32_t copied_count = 0;

        auto run_small = [&](bool under_global_lock) -> bool {
            copied_count = 0;
            uint64_t copied_bits[8]{};
            auto set_copied = [&](uint32_t j) noexcept { copied_bits[j >> 6] |= (uint64_t{1} << (j & 63u)); };
            auto is_copied = [&](uint32_t j) noexcept -> bool {
                return ((copied_bits[j >> 6] >> (j & 63u)) & 1u) != 0;
            };
            const uint64_t ep0 = under_global_lock ? 0 : nb_.slot_evict_epoch.load(std::memory_order_acquire);
            if (!under_global_lock && (ep0 & 1u) != 0)
                return false;

            // Phase 1a: snapshot occupied source slots grouped by 256-byte stripe (<= 8 slots per shard lock).
            for (uint32_t i = 0; i < count;) {
                const uint64_t a0 = src + uint64_t(i) * 32ull;
                const uint64_t stripe = a0 >> kBufferSlotStripeShift;
                const uint64_t stripe_end = (stripe + 1ull) << kBufferSlotStripeShift;
                const uint32_t i_end = std::min(count, i + uint32_t((stripe_end - a0 + 31ull) >> 5));
                const size_t sid = BufferSlotTable::shard_index_from_stripe(stripe);
                if (nb_.slots.test_stripe_bloom_acquire(sid, stripe)) {
                    const BufferSlotShard& shard = nb_.slots.shards[sid];
                    if (shard.count.load(std::memory_order_acquire) != 0) {
                        const uint64_t dmin = shard.dest_min.load(std::memory_order_acquire);
                        const uint64_t dmax = shard.dest_max_hi.load(std::memory_order_acquire);
                        const uint64_t run_end = src + uint64_t(i_end) * 32ull;
                        if (run_end > dmin && a0 < dmax) {
                            uint64_t bmask = 0;
                            for (uint32_t j = i; j < i_end; ++j)
                                bmask |= BufferSlotTable::bloom_bit(src + uint64_t(j) * 32ull);
                            if ((shard.bloom.load(std::memory_order_acquire) & bmask) != 0) {
                                std::shared_lock<vk_detail::AdaptiveRwSpinLock> rlk(shard.mutex);
                                const uint64_t sbloom = shard.bloom.load(std::memory_order_relaxed);
                                for (uint32_t j = i; j < i_end; ++j) {
                                    const uint64_t addr = src + uint64_t(j) * 32ull;
                                    if ((sbloom & BufferSlotTable::bloom_bit(addr)) == 0)
                                        continue;
                                    const uint32_t flat_idx = shard.index.find(addr);
                                    if (flat_idx != vk_detail::FlatBufferSlotIndex::kNotFound) {
                                        copied_buf[copied_count].idx = j;
                                        copied_buf[copied_count].meta = shard.metas[flat_idx];
                                        copied_buf[copied_count].meta.dest = dst + uint64_t(j) * 32ull;
                                        if (copied_buf[copied_count].meta.native_view)
                                            copied_buf[copied_count].meta.native_view->retain_slot();
                                        ++copied_count;
                                        set_copied(j);
                                    }
                                }
                            }
                        }
                    }
                }
                i = i_end;
            }

            // Phase 1b: collect minimal sorted list of destination shards that must be mutated (at most 65 stripes).
            uint8_t write_ids[80];
            uint32_t n_write_ids = 0;
            uint64_t write_seen[4]{};
            auto has_write_shard = [&](uint8_t sid) noexcept -> bool {
                return ((write_seen[sid >> 6] >> (sid & 63u)) & 1u) != 0;
            };
            auto add_write_shard = [&](uint8_t sid) noexcept {
                if (!has_write_shard(sid)) {
                    write_seen[sid >> 6] |= (uint64_t{1} << (sid & 63u));
                    write_ids[n_write_ids++] = sid;
                }
            };
            for (uint32_t c = 0; c < copied_count; ++c)
                add_write_shard(uint8_t(BufferSlotTable::shard_index(copied_buf[c].meta.dest)));

            const bool dense_copy = (copied_count == count);
            if (!dense_copy) {
                for (uint32_t i = 0; i < count;) {
                    const uint64_t a0 = dst + uint64_t(i) * 32ull;
                    const uint64_t stripe = a0 >> kBufferSlotStripeShift;
                    const uint64_t stripe_end = (stripe + 1ull) << kBufferSlotStripeShift;
                    const uint32_t i_end = std::min(count, i + uint32_t((stripe_end - a0 + 31ull) >> 5));
                    const uint8_t sid = uint8_t(BufferSlotTable::shard_index_from_stripe(stripe));
                    if (!has_write_shard(sid) && nb_.slots.test_stripe_bloom_acquire(sid, stripe)) {
                        const BufferSlotShard& shard = nb_.slots.shards[sid];
                        if (shard.count.load(std::memory_order_acquire) != 0) {
                            const uint64_t dmin = shard.dest_min.load(std::memory_order_acquire);
                            const uint64_t dmax = shard.dest_max_hi.load(std::memory_order_acquire);
                            const uint64_t run_end = dst + uint64_t(i_end) * 32ull;
                            if (run_end > dmin && a0 < dmax) {
                                uint64_t bmask = 0;
                                for (uint32_t j = i; j < i_end; ++j)
                                    if (!is_copied(j))
                                        bmask |= BufferSlotTable::bloom_bit(dst + uint64_t(j) * 32ull);
                                if (bmask != 0 && (shard.bloom.load(std::memory_order_acquire) & bmask) != 0) {
                                    std::shared_lock<vk_detail::AdaptiveRwSpinLock> rlk(shard.mutex);
                                    const uint64_t sbloom = shard.bloom.load(std::memory_order_relaxed);
                                    for (uint32_t j = i; j < i_end; ++j) {
                                        if (is_copied(j))
                                            continue;
                                        const uint64_t addr = dst + uint64_t(j) * 32ull;
                                        if ((sbloom & BufferSlotTable::bloom_bit(addr)) != 0 &&
                                            shard.index.find(addr) != vk_detail::FlatBufferSlotIndex::kNotFound) {
                                            add_write_shard(sid);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    i = i_end;
                }
            }
            if (n_write_ids == 0)
                return true;

            // Insertion-sort ascending shard IDs for deadlock-free lock acquisition.
            for (uint32_t a = 1; a < n_write_ids; ++a) {
                const uint8_t v = write_ids[a];
                uint32_t b = a;
                while (b > 0 && write_ids[b - 1] > v) {
                    write_ids[b] = write_ids[b - 1];
                    --b;
                }
                write_ids[b] = v;
            }

            // Phase 2: lock only `write_ids[0..n_write_ids)` in ascending order under the Dekker writer bracket so an
            // unmap sweep cannot start Phase 1 while `copy_buffer_slots` is mutating `data_index`.
            std::atomic<uint32_t>* w_stripe =
                under_global_lock
                    ? nullptr
                    : &nb_.slots.active_writers[write_ids[0] & (BufferSlotTable::kWriterStripes - 1u)].active;
            if (w_stripe)
                w_stripe->fetch_add(1u, std::memory_order_seq_cst);
            auto abort_copied_refs = [&]() {
                for (uint32_t c = 0; c < copied_count; ++c) {
                    if (NativeBufferView* nv = copied_buf[c].meta.native_view)
                        g_tls_copy_guard_releases.push_back(nv);
                }
            };
            if (!under_global_lock && nb_.slot_evict_epoch.load(std::memory_order_seq_cst) != ep0) {
                w_stripe->fetch_sub(1u, std::memory_order_release);
                abort_copied_refs();
                return false;
            }
            for (uint32_t k = 0; k < n_write_ids; ++k)
                nb_.slots.shards[write_ids[k]].mutex.lock();
            auto unlock_all = [&]() noexcept {
                for (uint32_t k = 0; k < n_write_ids; ++k)
                    nb_.slots.shards[write_ids[k]].mutex.unlock();
                if (w_stripe)
                    w_stripe->fetch_sub(1u, std::memory_order_release);
            };
            if (!under_global_lock && nb_.slot_evict_epoch.load(std::memory_order_acquire) != ep0) {
                unlock_all();
                abort_copied_refs();
                return false;
            }

            uint64_t erased_seen[4]{};
            auto mark_erased = [&](uint8_t sid) noexcept { erased_seen[sid >> 6] |= (uint64_t{1} << (sid & 63u)); };
            auto was_erased = [&](uint8_t sid) noexcept -> bool {
                return ((erased_seen[sid >> 6] >> (sid & 63u)) & 1u) != 0;
            };

            if (!dense_copy) {
                for (uint32_t i = 0; i < count;) {
                    const uint64_t a0 = dst + uint64_t(i) * 32ull;
                    const uint64_t stripe = a0 >> kBufferSlotStripeShift;
                    const uint64_t stripe_end = (stripe + 1ull) << kBufferSlotStripeShift;
                    const uint32_t i_end = std::min(count, i + uint32_t((stripe_end - a0 + 31ull) >> 5));
                    const uint8_t sid = uint8_t(BufferSlotTable::shard_index_from_stripe(stripe));
                    if (has_write_shard(sid)) {
                        BufferSlotShard& shard = nb_.slots.shards[sid];
                        if (!shard.flat_entries.empty()) {
                            for (uint32_t j = i; j < i_end; ++j) {
                                if (is_copied(j))
                                    continue;
                                const uint32_t fidx = shard.index.find(dst + uint64_t(j) * 32ull);
                                if (fidx != vk_detail::FlatBufferSlotIndex::kNotFound) {
                                    if (NativeBufferView* old_v = shard.metas[fidx].native_view)
                                        g_tls_copy_guard_releases.push_back(old_v);
                                    shard_erase_slot_locked(nb_.slots, shard, fidx);
                                    mark_erased(sid);
                                }
                            }
                        }
                    }
                    i = i_end;
                }
            }

            const uint64_t copy_dest_seq = gpu_memory_ready_ ? gpu_memory_.unmap_seq() : 0;
            uint64_t fa_lo = 0, fa_hi = 0;
            const bool has_fa = gpu_memory_ready_ && gpu_memory_.frame_arena_guest_range(fa_lo, fa_hi);
            for (uint32_t c = 0; c < copied_count; ++c) {
                BufferSlotMeta& m = copied_buf[c].meta;
                m.dest_unmap_seq = copy_dest_seq;
                const uint8_t sid = uint8_t(BufferSlotTable::shard_index(m.dest));
                BufferSlotShard& shard = nb_.slots.shards[sid];
                uint64_t data_lo = 0, data_hi = 0;
                slot_tracked_span(m, data_lo, data_hi);
                const bool skip_data_index = (data_lo < data_hi) && has_fa && data_lo >= fa_lo && data_hi <= fa_hi;
                const bool is_native = (m.has_native_slot != 0);
                const uint64_t data_seq = is_native ? 0ull : m.created_unmap_seq;
                const uint64_t packed_seq = FlatBufferSlot::pack_seq(m.dest_unmap_seq, skip_data_index, is_native);
                if (skip_data_index && !nb_.slots.has_unindexed_fa_slots.load(std::memory_order_relaxed))
                    nb_.slots.has_unindexed_fa_slots.store(true, std::memory_order_release);
                const uint32_t existing = shard.index.find(m.dest);
                if (existing != vk_detail::FlatBufferSlotIndex::kNotFound) {
                    const FlatBufferSlot prev_flat = shard.flat_entries[existing];
                    const uint64_t prev_data_seq =
                        prev_flat.has_native_slot() ? 0ull : shard.metas[existing].created_unmap_seq;
                    if (NativeBufferView* old_v = shard.metas[existing].native_view)
                        g_tls_copy_guard_releases.push_back(old_v);
                    shard.metas[existing] = m;
                    shard.flat_entries[existing] = {m.dest, data_lo, data_hi, packed_seq};
                    update_data_index_for_slot(shard, prev_flat, prev_data_seq, m.dest, data_lo, data_hi, data_seq,
                                               skip_data_index);
                } else {
                    if (nb_.slot_count.load(std::memory_order_relaxed) >= kBufferSlotTrackerMax &&
                        !shard.flat_entries.empty()) {
                        if (evict_one_shard_slot_locked(nb_.slots, shard))
                            mark_erased(sid);
                    }
                    const uint32_t flat_idx = uint32_t(shard.flat_entries.size());
                    shard.flat_entries.push_back({m.dest, data_lo, data_hi, packed_seq});
                    shard.metas.push_back(m);
                    shard.index.insert(m.dest, flat_idx);
                    if (data_lo < data_hi && !skip_data_index) {
                        shard.data_index.insert_interval(data_lo, data_hi, m.dest, data_seq);
                        shard.sync_data_bounds_locked();
                    }
                    const uint64_t bit = BufferSlotTable::bloom_bit(m.dest);
                    const uint64_t cur_b = shard.bloom.load(std::memory_order_relaxed);
                    if ((cur_b & bit) == 0)
                        shard.bloom.store(cur_b | bit, std::memory_order_release);
                    nb_.slots.set_stripe_bloom_locked(sid, m.dest);
                    expand_shard_dest_filters_locked(shard, m.dest);
                    nb_.slots.note_global_dest(m.dest);
                }
                shard.copied.store(shard.copied.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            }

            for (uint32_t k = 0; k < n_write_ids; ++k) {
                const uint8_t sid = write_ids[k];
                BufferSlotShard& shard = nb_.slots.shards[sid];
                if (was_erased(sid))
                    maybe_refresh_shard_filters_locked(nb_.slots, sid, shard);
                const uint32_t prev_count = shard.count.load(std::memory_order_relaxed);
                const uint32_t new_count = uint32_t(shard.flat_entries.size());
                if (new_count != prev_count) {
                    shard.count.store(new_count, std::memory_order_release);
                    if (new_count > prev_count)
                        nb_.slot_count.fetch_add(new_count - prev_count, std::memory_order_release);
                    else
                        nb_.slot_count.fetch_sub(prev_count - new_count, std::memory_order_release);
                }
                shard.written.store(shard.written.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            }
            unlock_all();
            return true;
        };

        if (caller_holds_writer_guard) {
            (void)run_small(true);
            return;
        }
        if (!run_small(false)) {
            if (!g_tls_copy_guard_releases.empty())
                drain_slot_view_releases(g_tls_copy_guard_releases);
            TL_LOCK_GUARD(nb_.slot_mutex, "nb.slot_mutex:copy_small");
            (void)run_small(true);
        }
        if (!g_tls_copy_guard_releases.empty())
            drain_slot_view_releases(g_tls_copy_guard_releases);
        return;
    }

    const ShardMask src_mask =
        range_shard_mask<BufferSlotTable, kBufferSlotShards, kBufferSlotStripeShift>(src, src_end);
    const ShardMask dst_mask =
        range_shard_mask<BufferSlotTable, kBufferSlotShards, kBufferSlotStripeShift>(dst, dst_end);

    static thread_local std::vector<std::pair<uint32_t, BufferSlotMeta>> copied;

    auto run_copy = [&](bool under_global_lock) -> bool {
        copied.clear();
        const uint64_t ep0 = under_global_lock ? 0 : nb_.slot_evict_epoch.load(std::memory_order_acquire);
        if (!under_global_lock && (ep0 & 1u) != 0)
            return false;

        // Phase 1: snapshot occupied source slots under per-shard shared locks by scanning contiguous `flat_entries`.
        src_mask.for_each([&](unsigned s) {
            const BufferSlotShard& shard = nb_.slots.shards[s];
            if (shard.count.load(std::memory_order_acquire) == 0)
                return;
            const uint64_t dmin = shard.dest_min.load(std::memory_order_relaxed);
            const uint64_t dmax = shard.dest_max_hi.load(std::memory_order_relaxed);
            if (src_end <= dmin || src >= dmax)
                return;
            std::shared_lock<vk_detail::AdaptiveRwSpinLock> rlk(shard.mutex);
            const size_t n = shard.flat_entries.size();
            for (size_t fi = 0; fi < n; ++fi) {
                const uint64_t d = shard.flat_entries[fi].dest;
                if (d >= src && d < src_end && ((d - src) & 31ull) == 0) {
                    const BufferSlotMeta& sm = shard.metas[fi];
                    if (sm.native_view)
                        sm.native_view->retain_slot();
                    copied.emplace_back(uint32_t((d - src) >> 5), sm);
                }
            }
        });

        // Determine the exact minimal subset of destination shards that must be mutated.
        ShardMask write_mask{};
        for (auto& [i, m] : copied) {
            m.dest = dst + uint64_t(i) * 32u;
            write_mask.set(BufferSlotTable::shard_index(m.dest));
        }
        dst_mask.and_not(write_mask).for_each([&](unsigned d) {
            const BufferSlotShard& shard = nb_.slots.shards[d];
            if (shard.count.load(std::memory_order_acquire) == 0)
                return;
            const uint64_t dmin = shard.dest_min.load(std::memory_order_relaxed);
            const uint64_t dmax = shard.dest_max_hi.load(std::memory_order_relaxed);
            if (dst_end <= dmin || dst >= dmax)
                return;
            std::shared_lock<vk_detail::AdaptiveRwSpinLock> rlk(shard.mutex);
            for (const auto& e : shard.flat_entries) {
                if (e.dest >= dst && e.dest < dst_end && ((e.dest - dst) & 31ull) == 0) {
                    write_mask.set(d);
                    break;
                }
            }
        });
        if (write_mask.empty())
            return true;

        // Phase 2: acquire exclusive locks on `write_mask` in strictly ascending shard order under the Dekker writer
        // bracket so an unmap sweep cannot start Phase 1 while `copy_buffer_slots` is mutating `data_index`.
        struct StripeGuard {
            std::atomic<uint32_t>* a = nullptr;
            ~StripeGuard() {
                if (a)
                    a->fetch_sub(1u, std::memory_order_release);
            }
        } sg{under_global_lock ? nullptr : &nb_.slots.active_writers[0].active};
        auto abort_copied_refs = [&]() {
            for (const auto& [i, m] : copied) {
                (void)i;
                if (m.native_view)
                    g_tls_copy_guard_releases.push_back(m.native_view);
            }
        };
        if (sg.a)
            sg.a->fetch_add(1u, std::memory_order_seq_cst);
        if (!under_global_lock && nb_.slot_evict_epoch.load(std::memory_order_seq_cst) != ep0) {
            abort_copied_refs();
            return false;
        }

        ShardWriteGuard<BufferSlotShard> guard(nb_.slots.shards, write_mask);
        if (!under_global_lock && nb_.slot_evict_epoch.load(std::memory_order_acquire) != ep0) {
            abort_copied_refs();
            return false;
        }

        const bool dense_copy = (copied.size() == size_t(count));
        ShardMask erased_mask{};
        if (!dense_copy) {
            if (copied.size() > 1) {
                std::sort(copied.begin(), copied.end(),
                          [](const auto& a, const auto& b) { return a.second.dest < b.second.dest; });
            }
            write_mask.for_each([&](unsigned d) {
                BufferSlotShard& shard = nb_.slots.shards[d];
                if (shard.flat_entries.empty())
                    return;
                const uint64_t dmin = shard.dest_min.load(std::memory_order_relaxed);
                const uint64_t dmax = shard.dest_max_hi.load(std::memory_order_relaxed);
                if (dst_end <= dmin || dst >= dmax)
                    return;
                bool erased_any = false;
                for (size_t fi = shard.flat_entries.size(); fi > 0;) {
                    --fi;
                    const uint64_t slot_d = shard.flat_entries[fi].dest;
                    if (slot_d < dst || slot_d >= dst_end || ((slot_d - dst) & 31ull) != 0)
                        continue;
                    if (!copied.empty()) {
                        auto cit = std::lower_bound(copied.begin(), copied.end(), slot_d,
                                                    [](const auto& e, uint64_t key) { return e.second.dest < key; });
                        if (cit != copied.end() && cit->second.dest == slot_d)
                            continue; // overwritten in place below
                    }
                    if (NativeBufferView* old_v = shard.metas[fi].native_view)
                        g_tls_copy_guard_releases.push_back(old_v);
                    shard_erase_slot_locked(nb_.slots, shard, uint32_t(fi));
                    erased_any = true;
                }
                if (erased_any)
                    erased_mask.set(d);
            });
        }

        // Upsert copied entries into their destination shards (all locked by `guard`).
        const uint64_t copy_dest_seq = gpu_memory_ready_ ? gpu_memory_.unmap_seq() : 0;
        uint64_t fa_lo = 0, fa_hi = 0;
        const bool has_fa = gpu_memory_ready_ && gpu_memory_.frame_arena_guest_range(fa_lo, fa_hi);
        for (auto& [i, m] : copied) {
            (void)i;
            m.dest_unmap_seq = copy_dest_seq;
            const size_t sid = BufferSlotTable::shard_index(m.dest);
            BufferSlotShard& shard = nb_.slots.shards[sid];
            uint64_t data_lo = 0, data_hi = 0;
            slot_tracked_span(m, data_lo, data_hi);
            const bool skip_data_index = (data_lo < data_hi) && has_fa && data_lo >= fa_lo && data_hi <= fa_hi;
            const bool is_native = (m.has_native_slot != 0);
            const uint64_t data_seq = is_native ? 0ull : m.created_unmap_seq;
            const uint64_t packed_seq = FlatBufferSlot::pack_seq(m.dest_unmap_seq, skip_data_index, is_native);
            if (skip_data_index && !nb_.slots.has_unindexed_fa_slots.load(std::memory_order_relaxed))
                nb_.slots.has_unindexed_fa_slots.store(true, std::memory_order_release);
            const uint32_t existing = shard.index.find(m.dest);
            if (existing != vk_detail::FlatBufferSlotIndex::kNotFound) {
                const FlatBufferSlot prev_flat = shard.flat_entries[existing];
                const uint64_t prev_data_seq =
                    prev_flat.has_native_slot() ? 0ull : shard.metas[existing].created_unmap_seq;
                if (NativeBufferView* old_v = shard.metas[existing].native_view)
                    g_tls_copy_guard_releases.push_back(old_v);
                shard.metas[existing] = m;
                shard.flat_entries[existing] = {m.dest, data_lo, data_hi, packed_seq};
                update_data_index_for_slot(shard, prev_flat, prev_data_seq, m.dest, data_lo, data_hi, data_seq,
                                           skip_data_index);
            } else {
                if (nb_.slot_count.load(std::memory_order_relaxed) >= kBufferSlotTrackerMax &&
                    !shard.flat_entries.empty()) {
                    if (evict_one_shard_slot_locked(nb_.slots, shard))
                        erased_mask.set(sid);
                }
                const uint32_t flat_idx = uint32_t(shard.flat_entries.size());
                shard.flat_entries.push_back({m.dest, data_lo, data_hi, packed_seq});
                shard.metas.push_back(m);
                shard.index.insert(m.dest, flat_idx);
                if (data_lo < data_hi && !skip_data_index) {
                    shard.data_index.insert_interval(data_lo, data_hi, m.dest, data_seq);
                    shard.sync_data_bounds_locked();
                }
                const uint64_t bit = BufferSlotTable::bloom_bit(m.dest);
                const uint64_t cur_b = shard.bloom.load(std::memory_order_relaxed);
                if ((cur_b & bit) == 0)
                    shard.bloom.store(cur_b | bit, std::memory_order_release);
                nb_.slots.set_stripe_bloom_locked(sid, m.dest);
                expand_shard_dest_filters_locked(shard, m.dest);
                nb_.slots.note_global_dest(m.dest);
            }
            shard.copied.store(shard.copied.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        }

        // Publish per-shard bloom/counts and exact net delta to global `nb_.slot_count` while locks are held.
        write_mask.for_each([&](unsigned d) {
            BufferSlotShard& shard = nb_.slots.shards[d];
            if (erased_mask.test(d))
                maybe_refresh_shard_filters_locked(nb_.slots, d, shard);
            const uint32_t prev_count = shard.count.load(std::memory_order_relaxed);
            const uint32_t new_count = uint32_t(shard.flat_entries.size());
            if (new_count != prev_count) {
                shard.count.store(new_count, std::memory_order_release);
                if (new_count > prev_count)
                    nb_.slot_count.fetch_add(new_count - prev_count, std::memory_order_release);
                else
                    nb_.slot_count.fetch_sub(prev_count - new_count, std::memory_order_release);
            }
            shard.written.store(shard.written.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        });
        return true;
    };

    if (caller_holds_writer_guard) {
        (void)run_copy(true);
        return;
    }
    if (!run_copy(false)) {
        if (!g_tls_copy_guard_releases.empty())
            drain_slot_view_releases(g_tls_copy_guard_releases);
        TL_LOCK_GUARD(nb_.slot_mutex, "nb.slot_mutex:copy_large");
        (void)run_copy(true);
    }
    if (!g_tls_copy_guard_releases.empty())
        drain_slot_view_releases(g_tls_copy_guard_releases);
}

void VkDeviceContext::clear_all_buffer_slots_for_test() {
    std::vector<NativeBufferView*> to_release;
    {
        std::lock_guard<std::mutex> lock(nb_.slot_mutex);
        for (size_t si = 0; si < kBufferSlotShards; ++si) {
            for (const BufferSlotMeta& m : nb_.slots.shards[si].metas) {
                if (m.native_view)
                    to_release.push_back(m.native_view);
            }
        }
        nb_.slots.clear();
        nb_.slot_count.store(0, std::memory_order_release);
    }
    drain_slot_view_releases(to_release);
}

void VkDeviceContext::clear_buffer_slot(uint64_t dest) {
    if (!dest || nb_.slot_count.load(std::memory_order_acquire) == 0)
        return;
    const uint64_t stripe = dest >> kBufferSlotStripeShift;
    const size_t sid = BufferSlotTable::shard_index_from_stripe(stripe);
    if (!nb_.slots.test_stripe_bloom_acquire(sid, stripe))
        return;
    BufferSlotShard& shard = nb_.slots.shards[sid];
    if (shard.count.load(std::memory_order_acquire) == 0)
        return;
    // Most clear_buffer_slot calls come from image/null/AS descriptor writes on slots that were never buffer slots:
    // reject via the lock-free per-shard bloom filter first, then probe under shared_lock before taking unique_lock.
    if ((shard.bloom.load(std::memory_order_acquire) & BufferSlotTable::bloom_bit(dest)) == 0)
        return;
    {
        std::shared_lock<vk_detail::AdaptiveRwSpinLock> rlk(shard.mutex);
        if (shard.index.find(dest) == vk_detail::FlatBufferSlotIndex::kNotFound)
            return;
    }
    NativeBufferView* old_view = nullptr;
    {
        std::unique_lock<vk_detail::AdaptiveRwSpinLock> wlk(shard.mutex);
        const uint32_t idx = shard.index.find(dest);
        if (idx != vk_detail::FlatBufferSlotIndex::kNotFound) {
            old_view = shard.metas[idx].native_view;
            shard_erase_slot_locked(nb_.slots, shard, idx);
            maybe_refresh_shard_filters_locked(nb_.slots, sid, shard);
            shard.count.store(uint32_t(shard.flat_entries.size()), std::memory_order_release);
            nb_.slot_count.fetch_sub(1, std::memory_order_release);
            shard.cleared.store(shard.cleared.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
            shard.written.store(shard.written.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        }
    }
    if (old_view)
        old_view->release_slot();
}

bool VkDeviceContext::lookup_buffer_slot(uint64_t dest, BufferSlotMeta& out) const {
    if (!dest || nb_.slot_count.load(std::memory_order_acquire) == 0)
        return false;
    const uint64_t stripe = dest >> kBufferSlotStripeShift;
    const size_t sid = BufferSlotTable::shard_index_from_stripe(stripe);
    if (!nb_.slots.test_stripe_bloom_acquire(sid, stripe))
        return false;
    const BufferSlotShard& shard = nb_.slots.shards[sid];
    if (shard.count.load(std::memory_order_acquire) == 0)
        return false;
    if ((shard.bloom.load(std::memory_order_acquire) & BufferSlotTable::bloom_bit(dest)) == 0)
        return false;
    std::shared_lock<vk_detail::AdaptiveRwSpinLock> lock(shard.mutex);
    const uint32_t idx = shard.index.find(dest);
    if (idx == vk_detail::FlatBufferSlotIndex::kNotFound)
        return false;
    // Tombstoned native slot (backing unmapped while slot survives to reserve its nulled heap index): not live data.
    if (shard.metas[idx].byte_size == 0)
        return false;
    out = shard.metas[idx];
    out.native_view = nullptr; // BufferSlotTable owns the retained reference
    return true;
}

void VkDeviceContext::register_buffer_view_locked(size_t pool_idx, NativeBufferView* view, uint64_t interval_bytes) {
    nb_.view_intervals.insert(view->guest_va, interval_bytes, view);
    BufferViewPoolSlotTable& st = nb_.view_slots[pool_idx];
    if (view->slot_index >= st.slots.size())
        st.slots.resize(size_t(view->slot_index) + 1u, nullptr);
    if (__builtin_expect(st.slots[view->slot_index] != nullptr, 0))
        stop_loudly("native buffer view slot already occupied at registration", 0);
    st.slots[view->slot_index] = view;
    if (view->slot_index > st.max_slot)
        st.max_slot = view->slot_index;
}

void VkDeviceContext::enqueue_deferred_buffer_view_locked(uint64_t retire_serial, NativeBufferView* view) {
    // Precondition: caller holds leaf `nb_.retire_mutex`.
    if (!view)
        return;
    if (nb_.deferred_views.empty() || nb_.deferred_views.back().first <= retire_serial) {
        nb_.deferred_views.emplace_back(retire_serial, view);
    } else {
        auto at = nb_.deferred_views.end();
        while (at != nb_.deferred_views.begin() && std::prev(at)->first > retire_serial)
            --at;
        nb_.deferred_views.emplace(at, retire_serial, view);
    }
    nb_.deferred_min_serial.store(nb_.deferred_views.front().first, std::memory_order_release);
}

void VkDeviceContext::retire_buffer_view(NativeBufferView* view) {
    {
        TL_LOCK_GUARD(nb_.retire_mutex, "nb.retire_mutex:retire");
        const uint64_t submitted = submitted_serial();
        if (completed_serial() < submitted) {
            enqueue_deferred_buffer_view_locked(submitted, view);
            return;
        }
    }
    delete view;
    nb_.counters.retired_releases.fetch_add(1, std::memory_order_relaxed);
}

void VkDeviceContext::retire_buffer_views_batch(NativeBufferView* const* views, size_t count) {
    if (!views || !count)
        return;
    uint64_t submitted = 0;
    uint64_t completed = 0;
    {
        TL_LOCK_GUARD(nb_.retire_mutex, "nb.retire_mutex:retire_batch");
        submitted = submitted_serial();
        completed = completed_serial();
        if (completed < submitted) {
            const bool append_fast = nb_.deferred_views.empty() || nb_.deferred_views.back().first <= submitted;
            if (append_fast) {
                for (size_t i = 0; i < count; ++i) {
                    if (views[i])
                        nb_.deferred_views.emplace_back(submitted, views[i]);
                }
            } else {
                for (size_t i = 0; i < count; ++i)
                    enqueue_deferred_buffer_view_locked(submitted, views[i]);
            }
            if (!nb_.deferred_views.empty())
                nb_.deferred_min_serial.store(nb_.deferred_views.front().first, std::memory_order_release);
            return;
        }
    }
    // Immediate retirement (GPU idle): batch descriptor-heap slot releases before deleting views so `~NativeBufferView`
    // does not take `pool.mutex` once per view.
    uint32_t batch_slots[256];
    uint32_t batch_n = 0;
    NativeBufferViewKind batch_kind = NativeBufferViewKind::None;
    auto flush_batch = [&]() {
        if (batch_n > 0) {
            heaps_.release_buffer_descriptors(batch_kind, batch_slots, batch_n, submitted, completed);
            batch_n = 0;
        }
    };
    for (size_t i = 0; i < count; ++i) {
        NativeBufferView* v = views[i];
        if (!v)
            continue;
        if (const uint32_t s = v->slot_index; s != 0u) {
            v->slot_index = 0u;
            if (batch_n > 0 && (v->kind != batch_kind || batch_n == 256u))
                flush_batch();
            if (batch_n == 0)
                batch_kind = v->kind;
            batch_slots[batch_n++] = s;
        }
    }
    flush_batch();
    for (size_t i = 0; i < count; ++i)
        delete views[i];
    nb_.counters.retired_releases.fetch_add(count, std::memory_order_relaxed);
}

void VkDeviceContext::reap_retired_buffer_views() {
    const uint64_t completed = completed_serial();
    // Lock-free fast path: skip nb_.retire_mutex whenever nothing is ready for off-lock deletion or slot release.
    if (nb_.deferred_ready_count.load(std::memory_order_acquire) == 0u) {
        const uint64_t min_ser = nb_.deferred_min_serial.load(std::memory_order_acquire);
        if (min_ser == UINT64_MAX || completed < min_ser)
            return;
    }
    std::vector<NativeBufferView*> ready_delete;
    std::vector<std::pair<uint64_t, NativeBufferView*>> ready_deferred;
    {
        TL_LOCK_GUARD(nb_.retire_mutex, "nb.retire_mutex:reap");
        if (!nb_.ready_delete_views.empty()) {
            ready_delete.swap(nb_.ready_delete_views);
            nb_.deferred_ready_count.store(0u, std::memory_order_release);
        }
        while (!nb_.deferred_views.empty() && nb_.deferred_views.front().first <= completed) {
            ready_deferred.push_back(nb_.deferred_views.front());
            nb_.deferred_views.pop_front();
        }
        nb_.deferred_min_serial.store(nb_.deferred_views.empty() ? UINT64_MAX : nb_.deferred_views.front().first,
                                      std::memory_order_release);
    }
    for (NativeBufferView* v : ready_delete) {
        delete v;
        nb_.counters.retired_releases.fetch_add(1, std::memory_order_relaxed);
    }
    uint32_t batch_slots[256];
    uint32_t batch_n = 0;
    NativeBufferViewKind batch_kind = NativeBufferViewKind::None;
    uint64_t batch_ser = 0;
    auto flush_batch = [&]() {
        if (batch_n > 0) {
            heaps_.release_buffer_descriptors(batch_kind, batch_slots, batch_n, batch_ser, completed);
            batch_n = 0;
        }
    };
    for (auto& [ser, v] : ready_deferred) {
        if (!v)
            continue;
        if (const uint32_t s = v->slot_index; s != 0) {
            v->slot_index = 0;
            if (batch_n > 0 && (v->kind != batch_kind || ser != batch_ser || batch_n == 256u))
                flush_batch();
            if (batch_n == 0) {
                batch_kind = v->kind;
                batch_ser = ser;
            }
            batch_slots[batch_n++] = s;
        }
    }
    flush_batch();
    for (auto& [ser, v] : ready_deferred) {
        (void)ser;
        delete v;
        nb_.counters.retired_releases.fetch_add(1, std::memory_order_relaxed);
    }
    // Slots released here are GPU-retired: null and free them now, so a stale index reads the null descriptor
    // rather than the retired view until the next allocation happens to reclaim it.
    heaps_.reclaim_buffer_slots(completed);
}

void VkDeviceContext::evict_buffer_views_in_index(const memory::UnmapIntervalIndex& index,
                                                  BufferViewsUnmapTiming* timing) {
    if (index.empty())
        return;

    // 1. Advance `nb_.unmap_gen` and `nb_.mapping_gen` before taking `nb_.view_mutex` so concurrent cache-miss
    //    validations detect that an eviction has begun, and advance both again strictly under `nb_.view_mutex` after
    //    eviction completes so no validation that sampled between the pre-bump and eviction can publish a stale view
    //    (e.g. a retiring HostHeap suballocation whose parent block stays live). `acquire_native_buffer_view` retries
    //    up to 8 times across concurrent unmap bumps so disjoint unmap bursts never cause spurious misses.
    nb_.unmap_gen.fetch_add(1, std::memory_order_acq_rel);
    nb_.mapping_gen.fetch_add(1, std::memory_order_acq_rel);
    if (auto hook = test_seams_.buffer_view_evict_hook.load(std::memory_order_acquire);
        __builtin_expect(hook != nullptr, 0))
        hook();

    // 2. Evict `nb_.view_caches` FIRST (before `BufferSlotTable`) and post-bump `nb_.unmap_gen` + `nb_.mapping_gen`
    //    strictly under `nb_.view_mutex` after erasing from `nb_.view_caches`.
    std::vector<NativeBufferView*> evicted_views_to_retire;
    std::vector<NativeBufferView*> slot_released_views;
    if (nb_.counters.cache_misses.load(std::memory_order_acquire) != 0) {
        std::vector<NativeBufferView*> evicted;
        {
            const uint64_t t_vlock0 = timing ? memory::unmap_monotonic_ns() : 0;
            TL_LOCK_GUARD(nb_.view_mutex, "nb.view_mutex:evict");
            const uint64_t t_vlock1 = timing ? memory::unmap_monotonic_ns() : 0;
            evict_native_buffer_views_in_ranges_locked(nb_.view_intervals, nb_.view_caches, nb_.view_slots,
                                                       index.spans.data(), index.spans.size(), evicted);
            // Post-eviction unmap_gen + mapping_gen bump under `nb_.view_mutex` closes both the reader window (hitting
            // a view just before it was erased) and the stale-publication window (a miss validating a retiring span
            // between the pre-lock bump and eviction).
            nb_.unmap_gen.fetch_add(1, std::memory_order_acq_rel);
            nb_.mapping_gen.fetch_add(1, std::memory_order_acq_rel);
            if (timing) {
                const uint64_t t_views_end = memory::unmap_monotonic_ns();
                timing->lock_ns += (t_vlock1 - t_vlock0);
                timing->views_ns += (t_views_end - t_vlock1);
                timing->evicted += evicted.size();
            }
        }
        if (!evicted.empty()) {
            nb_.counters.unmap_evictions.fetch_add(evicted.size(), std::memory_order_relaxed);
            // Keep evicted views pinned until Step 3 has processed surviving/evicted descriptor slots (`dest_evicted`
            // releases its slot-owned ref; `!dest_evicted && data_evicted` tombstones the slot while keeping
            // `native_view` retained). Step 4 then drops the pin and either retires the view or nulls its
            // descriptor-heap slot in place without recycling the index.
            evicted_views_to_retire.swap(evicted);
        }
    }

    // 3. Single-pass per-shard `BufferSlotTable` invalidation via each `BufferSlotShard`'s L1d-hot augmented B+Tree
    //    `data_index` + lock-free global dest-VA skip filter. Zero Level-2/3 data-index locks, zero 16-page fanout,
    //    zero `hit_dests` sort, and zero `kMaxPageWalk` fallback cliff. Never dereferences guest descriptor memory:
    //    a surviving slot whose backing unmapped is tombstoned in place while keeping its `NativeBufferView*` ref
    //    alive so its nulled heap index cannot recycle until the slot (and every copy) is overwritten, cleared, or its
    //    heap is unmapped (`dest_evicted`).
    if (nb_.slot_count.load(std::memory_order_seq_cst) != 0 || nb_.slots.any_active_writer()) {
        const uint64_t t_lock0 = timing ? memory::unmap_monotonic_ns() : 0;
        TL_LOCK_GUARD(nb_.slot_mutex, "nb.slot_mutex:evict");
        const uint64_t t_lock1 = timing ? memory::unmap_monotonic_ns() : 0;

        constexpr uint64_t kMaxEvictBloomPages = 8192u; // 512 MiB (<= 25% load on 32,768-bit active-batch bloom)
        uint64_t total_pages = 0;
        for (const auto& iv : index.spans) {
            const uint64_t p0 = iv.va >> vk_detail::NativeBufferState::kEvictPageShift;
            const uint64_t p1 = iv.hi >> vk_detail::NativeBufferState::kEvictPageShift;
            const uint64_t span_pages = (p1 - p0) + 1u;
            if (span_pages > kMaxEvictBloomPages - total_pages) {
                total_pages = kMaxEvictBloomPages + 1u;
                break;
            }
            total_pages += span_pages;
        }

        const uint64_t batch_lo = index.spans.front().va;
        const uint64_t batch_hi = span_exclusive_hi(index.spans.back());
        // Publish the batch bounding box + active-batch 64 KiB-page Bloom filter BEFORE flipping `slot_evict_epoch` to
        // odd (seq_cst) so `note_buffer_slot()` for VAs disjoint from the unmapped pages never blocks on
        // `nb_.slot_mutex`, even when `[batch_lo, batch_hi)` spans a multi-GiB streaming pool.
        uint64_t dirty_bloom_words[vk_detail::NativeBufferState::kEvictBatchBloomWords / 64u]{};
        bool bloom_populated = false;
        if (total_pages <= kMaxEvictBloomPages) {
            uint64_t prev_p = UINT64_MAX;
            for (const auto& iv : index.spans) {
                const uint64_t p0 = iv.va >> vk_detail::NativeBufferState::kEvictPageShift;
                const uint64_t p1 = iv.hi >> vk_detail::NativeBufferState::kEvictPageShift;
                const uint64_t start_p = (p0 == prev_p) ? (p0 + 1u) : p0;
                for (uint64_t p = start_p; p <= p1; ++p) {
                    const uint32_t bit_idx = vk_detail::NativeBufferState::evict_batch_bloom_bit(p);
                    const uint32_t wi = bit_idx >> 6;
                    const uint64_t bit = uint64_t{1} << (bit_idx & 63u);
                    const uint64_t cur = nb_.evict_batch_bloom[wi].load(std::memory_order_relaxed);
                    if ((cur & bit) == 0u) {
                        nb_.evict_batch_bloom[wi].store(cur | bit, std::memory_order_relaxed);
                        dirty_bloom_words[wi >> 6] |= uint64_t{1} << (wi & 63u);
                    }
                }
                prev_p = p1;
            }
            nb_.evict_batch_bloom_valid.store(1u, std::memory_order_relaxed);
            bloom_populated = true;
        } else {
            nb_.evict_batch_bloom_valid.store(0u, std::memory_order_relaxed);
        }
        nb_.evict_batch_lo.store(batch_lo, std::memory_order_relaxed);
        nb_.evict_batch_hi.store(batch_hi, std::memory_order_relaxed);
        nb_.slot_evict_epoch.fetch_add(1, std::memory_order_seq_cst); // odd: sweep active
        nb_.slots.drain_active_writers();

        // Precompute descriptor-dest VA overlap mask (descriptor heap teardown/unmap only; skipped lock-free on
        // streaming data-VA unmaps via exact non-modulo 64 KiB-coalesced `dest_ranges`).
        ShardMask dest_mask{};
        const uint64_t g_dmin = nb_.slots.global_dest_min.load(std::memory_order_acquire);
        const uint64_t g_dmax = nb_.slots.global_dest_max_hi.load(std::memory_order_acquire);
        if (g_dmin < g_dmax && batch_hi > g_dmin && batch_lo < g_dmax) {
            for (const auto& iv : index.spans) {
                const uint64_t iv_hi = span_exclusive_hi(iv);
                if (iv_hi <= g_dmin || iv.va >= g_dmax)
                    continue;
                if (!nb_.slots.dest_ranges.overlaps(iv.va, iv_hi))
                    continue;
                const uint64_t shard_lo = (iv.va >= 31ull) ? (iv.va - 31ull) : 0ull;
                dest_mask.or_with(
                    range_shard_mask<BufferSlotTable, kBufferSlotShards, kBufferSlotStripeShift>(shard_lo, iv_hi));
            }
        }

        // Check whether unindexed permanent FrameArena data slots must be scanned (skipped in O(1) on 100% of
        // streaming unmaps during gameplay).
        bool scan_unindexed_fa = false;
        bool fa_live = false;
        if (nb_.slots.has_unindexed_fa_slots.load(std::memory_order_acquire)) {
            uint64_t fa_lo = 0, fa_hi = 0;
            fa_live = gpu_memory_ready_ && gpu_memory_.frame_arena_guest_range(fa_lo, fa_hi);
            scan_unindexed_fa = !fa_live || (batch_hi > fa_lo && batch_lo < fa_hi);
        }
        bool any_unindexed_remaining = false;

        auto span_pred = [&](size_t span_i, uint64_t lo, uint64_t hi, uint64_t seq) noexcept -> bool {
            return span_evicts_fast(index, index.spans[span_i], lo, hi, seq);
        };

        static thread_local std::vector<uint64_t> shard_hits;
        uint64_t total_cleared = 0;
        const auto* spans_ptr = index.spans.data();
        const size_t spans_cnt = index.spans.size();

        for (size_t si = 0; si < kBufferSlotShards; ++si) {
            BufferSlotShard& shard = nb_.slots.shards[si];
            if (shard.count.load(std::memory_order_acquire) == 0u)
                continue;
            const bool check_dest = dest_mask.test(si) && batch_hi > shard.dest_min.load(std::memory_order_acquire) &&
                                    batch_lo < shard.dest_max_hi.load(std::memory_order_acquire);
            const uint64_t sd_min = shard.data_min.load(std::memory_order_acquire);
            const uint64_t sd_max = shard.data_max_hi.load(std::memory_order_acquire);
            const bool check_data = (sd_min < sd_max && batch_hi > sd_min && batch_lo < sd_max);
            if (!check_dest && !scan_unindexed_fa && !check_data)
                continue;

            if (__builtin_expect(!check_dest && !scan_unindexed_fa, 1)) {
                // Fast streaming data-unmap path: probe under `shared_lock` first so untouched shards never take an
                // exclusive lock or stall concurrent readers/placement threads.
                bool may_hit = false;
                {
                    std::shared_lock<vk_detail::AdaptiveRwSpinLock> rlk(shard.mutex);
                    may_hit = shard.data_index.has_overlap_sorted(
                        spans_ptr, spans_cnt, [](const memory::CoalescedUnmapSpan& s) noexcept { return s.va; },
                        [](const memory::CoalescedUnmapSpan& s) noexcept { return span_exclusive_hi(s); }, span_pred);
                }
                if (!may_hit)
                    continue;

                shard_hits.clear();
                uint64_t cleared = 0;
                uint64_t tombstoned = 0;
                {
                    std::unique_lock<vk_detail::AdaptiveRwSpinLock> wlk(shard.mutex);
                    shard.data_index.extract_overlap_sorted_if(
                        spans_ptr, spans_cnt, [](const memory::CoalescedUnmapSpan& s) noexcept { return s.va; },
                        [](const memory::CoalescedUnmapSpan& s) noexcept { return span_exclusive_hi(s); }, span_pred,
                        [&](uint64_t dest, uint64_t) { shard_hits.push_back(dest); });
                    if (shard_hits.empty())
                        continue;
                    shard.sync_data_bounds_locked();
                    for (uint64_t dest : shard_hits) {
                        const uint32_t idx = shard.index.find(dest);
                        if (__builtin_expect(idx == vk_detail::FlatBufferSlotIndex::kNotFound, 0))
                            continue;
                        FlatBufferSlot& f = shard.flat_entries[idx];
                        BufferSlotMeta& sm = shard.metas[idx];
                        if (sm.native_view != nullptr) {
                            // Surviving descriptor slot whose backing was unmapped: tombstone in place while keeping
                            // `sm.native_view` retained so its nulled descriptor-heap index stays reserved.
                            f.data_lo = 0;
                            f.data_hi = 0;
                            f.created_unmap_seq =
                                FlatBufferSlot::pack_seq(f.unmap_seq(), /*unindexed=*/false, f.has_native_slot());
                            sm.guest_va = 0;
                            sm.device_address = 0;
                            sm.byte_size = 0;
                            sm.view_lo = 0;
                            sm.view_hi = 0;
                            ++tombstoned;
                        } else {
                            (void)shard_erase_slot_no_data_index_locked(shard, idx);
                            ++cleared;
                        }
                    }
                    if (cleared) {
                        maybe_refresh_shard_filters_locked(nb_.slots, si, shard);
                        shard.count.store(uint32_t(shard.flat_entries.size()), std::memory_order_release);
                        nb_.slot_count.fetch_sub(uint32_t(cleared), std::memory_order_release);
                        shard.cleared.store(shard.cleared.load(std::memory_order_relaxed) + cleared,
                                            std::memory_order_relaxed);
                        total_cleared += cleared;
                    }
                    if (cleared || tombstoned) {
                        shard.written.store(shard.written.load(std::memory_order_relaxed) + tombstoned +
                                                (cleared ? 1u : 0u),
                                            std::memory_order_relaxed);
                    }
                }
            } else {
                // Descriptor-heap teardown (`check_dest`) or FrameArena teardown (`scan_unindexed_fa`): scan this
                // shard's contiguous `flat_entries` directly under one exclusive lock.
                uint64_t cleared = 0;
                uint64_t tombstoned = 0;
                bool data_index_mutated = false;
                {
                    std::unique_lock<vk_detail::AdaptiveRwSpinLock> wlk(shard.mutex);
                    for (size_t fi = shard.flat_entries.size(); fi > 0u;) {
                        --fi;
                        FlatBufferSlot& f = shard.flat_entries[fi];
                        BufferSlotMeta& sm = shard.metas[fi];
                        const uint64_t dest_seq = f.unmap_seq();
                        const uint64_t data_seq = f.has_native_slot() ? 0ull : sm.created_unmap_seq;
                        const bool dest_evicted = check_dest && slot_dest_hi(f.dest) > batch_lo && f.dest < batch_hi &&
                                                  index.evicts_range(f.dest, 32ull, dest_seq);
                        const bool data_evicted = f.data_lo < f.data_hi && f.data_hi > batch_lo &&
                                                  f.data_lo < batch_hi &&
                                                  index.evicts_range(f.data_lo, f.data_hi - f.data_lo, data_seq);
                        if (!dest_evicted && !data_evicted) {
                            if (f.is_unindexed())
                                any_unindexed_remaining = true;
                            continue;
                        }
                        if (!dest_evicted && data_evicted && sm.native_view != nullptr) {
                            const FlatBufferSlot prev_flat = f;
                            f.data_lo = 0;
                            f.data_hi = 0;
                            f.created_unmap_seq =
                                FlatBufferSlot::pack_seq(f.unmap_seq(), /*unindexed=*/false, f.has_native_slot());
                            sm.guest_va = 0;
                            sm.device_address = 0;
                            sm.byte_size = 0;
                            sm.view_lo = 0;
                            sm.view_hi = 0;
                            if (prev_flat.data_lo < prev_flat.data_hi && !prev_flat.is_unindexed()) {
                                shard.data_index.erase(prev_flat.data_lo, prev_flat.dest);
                                data_index_mutated = true;
                            }
                            ++tombstoned;
                            continue;
                        }
                        if (sm.native_view)
                            slot_released_views.push_back(sm.native_view);
                        const FlatBufferSlot erased = shard_erase_slot_no_data_index_locked(shard, uint32_t(fi));
                        if (erased.data_lo < erased.data_hi && !erased.is_unindexed()) {
                            shard.data_index.erase(erased.data_lo, erased.dest);
                            data_index_mutated = true;
                        }
                        ++cleared;
                    }
                    if (data_index_mutated)
                        shard.sync_data_bounds_locked();
                    if (cleared) {
                        maybe_refresh_shard_filters_locked(nb_.slots, si, shard);
                        shard.count.store(uint32_t(shard.flat_entries.size()), std::memory_order_release);
                        nb_.slot_count.fetch_sub(uint32_t(cleared), std::memory_order_release);
                        shard.cleared.store(shard.cleared.load(std::memory_order_relaxed) + cleared,
                                            std::memory_order_relaxed);
                        total_cleared += cleared;
                    }
                    if (cleared || tombstoned) {
                        shard.written.store(shard.written.load(std::memory_order_relaxed) + tombstoned +
                                                (cleared ? 1u : 0u),
                                            std::memory_order_relaxed);
                    }
                }
            }
        }
        if (scan_unindexed_fa && !fa_live && !any_unindexed_remaining)
            nb_.slots.has_unindexed_fa_slots.store(false, std::memory_order_release);

        // Flip `slot_evict_epoch` to even with `seq_cst` BEFORE clearing `evict_batch_bloom`, so no bloom-clear store
        // can reorder before the even epoch becomes visible to concurrent `note_buffer_slot()` writers.
        nb_.slot_evict_epoch.fetch_add(1, std::memory_order_seq_cst); // even: sweep complete
        if (bloom_populated) {
            nb_.evict_batch_bloom_valid.store(0u, std::memory_order_relaxed);
            for (size_t dw = 0; dw < (vk_detail::NativeBufferState::kEvictBatchBloomWords / 64u); ++dw) {
                uint64_t m = dirty_bloom_words[dw];
                while (m) {
                    const unsigned bit = unsigned(std::countr_zero(m));
                    m &= m - 1u;
                    nb_.evict_batch_bloom[(dw << 6) + bit].store(0u, std::memory_order_relaxed);
                }
            }
        }
        if (timing) {
            const uint64_t t_slots_end = memory::unmap_monotonic_ns();
            timing->lock_ns += (t_lock1 - t_lock0);
            timing->slots_ns += (t_slots_end - t_lock1);
            timing->evicted += total_cleared;
        }
    }

    // 4. Drop slot-owned references from erased (`dest_evicted`) slots, unpin evicted views, and drop cache refs:
    //    `on_last_live_ref()` nulls any view still reserved by surviving tombstoned slots once all live refs (cache,
    //    pin, and any in-flight recordings) are gone, and retires views whose live + slot refs have both reached zero.
    if (!slot_released_views.empty() || !evicted_views_to_retire.empty()) {
        const uint64_t t_rel0 = timing ? memory::unmap_monotonic_ns() : 0;
        std::vector<NativeBufferView*> dead;
        dead.reserve(evicted_views_to_retire.size() + slot_released_views.size());
        for (NativeBufferView* v : slot_released_views) {
            if (v->release_slot_only())
                dead.push_back(v);
        }
        uint32_t ssbo_unpinned = 0u;
        const size_t n_ret = evicted_views_to_retire.size();
        constexpr size_t kPrefetchDist = 8u;
        for (size_t i = 0; i < n_ret; ++i) {
            if (i + kPrefetchDist < n_ret)
                __builtin_prefetch(evicted_views_to_retire[i + kPrefetchDist], 1, 1);
            NativeBufferView* v = evicted_views_to_retire[i];
            if (v->native_pin.exchange(0u, std::memory_order_acq_rel) != 0u) {
                if (v->kind == NativeBufferViewKind::StorageBufferReadOnly ||
                    v->kind == NativeBufferViewKind::StorageBufferReadWrite)
                    ++ssbo_unpinned;
                if (v->release_live_only())
                    stop_loudly("native buffer view: pin held the last reference at unmap", 0);
            }
            if (v->release_live_only())
                dead.push_back(v);
        }
        if (ssbo_unpinned > 0u) {
            ns_.ssbo_pins.fetch_sub(ssbo_unpinned, std::memory_order_acq_rel);
            heaps_.note_ssbo_pin(-int32_t(ssbo_unpinned));
        }
        if (!dead.empty())
            retire_buffer_views_batch(dead.data(), dead.size());
        if (timing)
            timing->views_ns += (memory::unmap_monotonic_ns() - t_rel0);
    }
}

void VkDeviceContext::evict_buffer_views_in_ranges(const memory::GpuMemory::UnmapRange* ranges, size_t count,
                                                   BufferViewsUnmapTiming* timing) {
    if (!ranges || !count)
        return;
    memory::UnmapIntervalIndex index;
    index.build(ranges, count);
    evict_buffer_views_in_index(index, timing);
}

void VkDeviceContext::evict_buffer_views_in_range(uint64_t va, uint64_t bytes) {
    if (!bytes)
        return;
    const memory::GpuMemory::UnmapRange one{va, bytes, UINT64_MAX};
    evict_buffer_views_in_ranges(&one, 1);
}

NativeBufferView* VkDeviceContext::acquire_native_buffer_view(const BufferSlotMeta& meta,
                                                              NativeBufferViewKind want_kind, uint16_t access_flags,
                                                              bool* out_created, bool pin_native,
                                                              uint64_t* out_interval_bytes) {
    if (out_created)
        *out_created = false;
    if (out_interval_bytes)
        *out_interval_bytes = 0;
    if (want_kind == NativeBufferViewKind::None || !meta.guest_va || !meta.device_address || !meta.byte_size ||
        (meta.vsharp[0] | meta.vsharp[1] | meta.vsharp[2] | meta.vsharp[3]) == 0) {
        nb_.counters.miss_range.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    const bool want_ubo = want_kind == DescriptorHeapStore::kUniformBufferViewKind;
    const bool want_ssbo = (want_kind == NativeBufferViewKind::StorageBufferReadOnly ||
                            want_kind == NativeBufferViewKind::StorageBufferReadWrite);
    const bool want_rw = (want_kind == NativeBufferViewKind::StorageBufferReadWrite ||
                          want_kind == NativeBufferViewKind::StorageTexelBuffer);
    if (want_rw && !meta.is_writable) {
        nb_.counters.miss_format.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    uint32_t elem_count = 0;
    uint64_t req_align = 1;
    uint64_t validated_bytes = meta.byte_size;
    uint32_t extra_flags = kWitnessFlagSingleSpan | (meta.identity_swizzle ? kWitnessFlagIdentitySwizzle : 0u) |
                           (!want_rw ? kWitnessFlagReadOnly : 0u);
    uint32_t gfx10_fmt = 0;

    if (want_ubo) {
        // An exact UBO (native binding ABI CBVs and root CBVs): at most maxUniformBufferRange bytes at an address
        // meeting minUniformBufferOffsetAlignment; robustness rounds the validated extent like an SSBO's.
        if (!native_buffer_caps_.robust_buffer_access2 || !native_buffer_caps_.null_descriptor ||
            heaps_.uniform_buffer_capacity() <= 1u) {
            nb_.counters.miss_capacity.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        if (meta.byte_size > max_uniform_buffer_range() || (meta.byte_size & 3ull) != 0) {
            nb_.counters.miss_range.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        req_align = std::max<uint64_t>(min_uniform_buffer_offset_alignment(), 4u);
        if ((meta.device_address % req_align) != 0) {
            nb_.counters.miss_unaligned.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const uint64_t rba_align = std::max<uint64_t>(native_buffer_caps_.robust_uniform_buffer_alignment, 1u);
        validated_bytes = (meta.byte_size + rba_align - 1u) / rba_align * rba_align;
        elem_count = uint32_t(meta.byte_size / 4u);
        extra_flags |= kWitnessFlagExactDwordExtent;
    } else if (want_ssbo) {
        if (!native_buffer_caps_.supports_native_ssbo()) {
            nb_.counters.miss_capacity.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        if (meta.byte_size > native_buffer_caps_.max_storage_buffer_range || (meta.byte_size & 3ull) != 0) {
            nb_.counters.miss_range.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        req_align = std::max<uint64_t>(native_buffer_caps_.min_storage_buffer_offset_alignment, 4u);
        if ((meta.device_address % req_align) != 0) {
            nb_.counters.miss_unaligned.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const uint64_t rba_align = std::max<uint64_t>(native_buffer_caps_.robust_storage_buffer_alignment, 1u);
        validated_bytes = (meta.byte_size + rba_align - 1u) / rba_align * rba_align;
        elem_count = uint32_t(meta.byte_size / 4u);
        extra_flags |= kWitnessFlagExactDwordExtent;
    } else {
        const bool storage = (want_kind == NativeBufferViewKind::StorageTexelBuffer);
        if (!(storage ? native_buffer_caps_.supports_native_storage_texel()
                      : native_buffer_caps_.supports_native_uniform_texel())) {
            nb_.counters.miss_capacity.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        // DXGI 65 (A8_UNORM) maps to VK_FORMAT_R8_UNORM, which cannot carry the (0,0,0,A) swizzle on a VkBufferView;
        // force the software formatted path so V# DST_SEL applies the alpha swizzle accurately.
        if (meta.dxgi_format == 0 || meta.dxgi_format == 65u || meta.is_raw || meta.structure_stride != 0 ||
            !meta.identity_swizzle || is_dxgi_typeless_format(meta.dxgi_format)) {
            nb_.counters.miss_format.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const HwFormatInfo* fi = lookup_dxgi_hw_format(meta.dxgi_format);
        vk_fmt = native_texel_vk_format(map_dxgi_format_strict(meta.dxgi_format));
        if (!fi || !fi->buffers_ok || !fi->bytes_per_element || vk_fmt == VK_FORMAT_UNDEFINED) {
            nb_.counters.miss_format.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const VkFormatFeatureFlags2 bf = buffer_format_features(vk_fmt);
        // Storage texel views are bound through OpTypeImage(..., ImageFormat Unknown) in spv_mem_native.cpp, so
        // Vulkan VUIDs 07029-07030 require STORAGE_WRITE_WITHOUT_FORMAT when written and STORAGE_READ_WITHOUT_FORMAT
        // when read (conservatively both when access_flags is unspecified / 0).
        const VkFormatFeatureFlags2 need_bf = storage ? storage_texel_required_format_features(access_flags)
                                                      : VK_FORMAT_FEATURE_2_UNIFORM_TEXEL_BUFFER_BIT;
        if ((bf & need_bf) != need_bf) {
            nb_.counters.miss_format.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const uint32_t tb = fi->bytes_per_element;
        if ((meta.byte_size % tb) != 0) {
            nb_.counters.miss_range.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        const uint64_t elems = meta.byte_size / tb;
        if (elems == 0 || elems > native_buffer_caps_.max_texel_buffer_elements) {
            nb_.counters.miss_range.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        req_align =
            effective_texel_buffer_alignment(tb, is_three_component_vk_format(vk_fmt),
                                             storage ? native_buffer_caps_.storage_texel_offset_alignment
                                                     : native_buffer_caps_.uniform_texel_offset_alignment,
                                             native_buffer_caps_.min_texel_buffer_offset_alignment,
                                             storage ? native_buffer_caps_.storage_texel_single_texel_alignment
                                                     : native_buffer_caps_.uniform_texel_single_texel_alignment);
        if (!req_align || (meta.device_address % req_align) != 0) {
            nb_.counters.miss_unaligned.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        elem_count = uint32_t(elems);
        gfx10_fmt = uint32_t(fi->gfx10_format) & 0xFFu;
    }
    if (out_interval_bytes)
        *out_interval_bytes = validated_bytes;

    BufferViewCacheKey key{};
    key.kind = want_kind;
    key.vk_format = vk_fmt;
    key.guest_va = meta.guest_va;
    key.device_address = meta.device_address;
    key.byte_size = meta.byte_size;
    std::memcpy(key.vsharp, meta.vsharp, sizeof key.vsharp);
    const size_t pool_idx = buffer_view_pool_index(want_kind);
    BufferViewCacheMap& pool_cache = nb_.view_caches[pool_idx];
    // A native slot's pin is taken here, under nb_.view_mutex, atomically with finding or making the view: an unmap
    // evicts under the exclusive lock, so it either sees the pin or the view was never handed out. Refused (nullptr)
    // when the SSBO pin budget is spent; the caller's reference is dropped under the lock, where the cache still holds
    // its own.
    auto pin_or_refuse = [&](NativeBufferView* v) -> NativeBufferView* {
        if (!pin_native || pin_native_view_locked(v))
            return v;
        if (v->release_live_only())
            stop_loudly("native buffer view: cached view lost its cache reference under the view lock", 0);
        return nullptr;
    };
    // Fast path: probe the 64-shard flat open-addressed view cache under a single shard `shared_lock` (zero global
    // `nb_.view_mutex`). Pressure eviction uses `erase_if_sole_cache_ref()` under exclusive `shard.mu` before erasing,
    // so returning a retained hit here is 100% race-free for both pinned and unpinned (`!pin_native`) views. Only a
    // caller requesting `pin_native == true` on a currently unpinned entry (`found_unpinned == true`) falls back to
    // `shared_lock(nb_.view_mutex)` so pinning stays serialized against unmap eviction.
    bool found_unpinned = false;
    if (NativeBufferView* hit = pool_cache.find_pinned_or_miss(key, pin_native, found_unpinned))
        return hit;
    if (__builtin_expect(found_unpinned, 0)) {
        std::shared_lock<std::shared_mutex> lock(nb_.view_mutex);
        auto it = pool_cache.find(key);
        if (it != pool_cache.end() && it->second->try_retain()) {
            it->second->touch_clock();
            nb_.counters.cache_hits.fetch_add(1, std::memory_order_relaxed);
            return pin_or_refuse(it->second);
        }
    }

    // Cache miss: fail fast lock-free when the SSBO pin budget is already full so repeated streaming placements
    // never contend on `GpuMemory::state_mu` or exclusive `nb_.view_mutex` for views that cannot be pinned.
    if (pin_native && want_ssbo && ns_.ssbo_pins.load(std::memory_order_acquire) >= native_ssbo_pin_cap()) {
        ns_.counters.pin_budget_refusals.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    // Bounded fallback reap strictly on cache miss if pressure-retired deletions accumulated above the high watermark
    // (steady-state reaping runs on `gfx_completion` in `release_submission()`, never on lock-free cache hits).
    constexpr uint32_t kAcquireReapReadyHighWatermark = 256u;
    if (__builtin_expect(nb_.deferred_ready_count.load(std::memory_order_relaxed) >= kAcquireReapReadyHighWatermark, 0))
        reap_retired_buffer_views();

    // Cache miss: verify the entire encoded extent lies within one live physical VkBuffer span before publishing a
    // hardware descriptor into the heap. Retry up to kMaxUnmapRetries times when concurrent disjoint unmaps bump
    // `nb_.unmap_gen` while validating an otherwise live span.
    nb_.counters.cache_misses.fetch_add(1, std::memory_order_acq_rel);
    constexpr int kMaxUnmapRetries = 8;
    std::unique_lock<std::shared_mutex> lock(nb_.view_mutex, std::defer_lock);
    bool validated = false;
    for (int attempt = 0; attempt < kMaxUnmapRetries; ++attempt) {
        const uint32_t unmap_before = nb_.unmap_gen.load(std::memory_order_acquire);
        const memory::GpuSpan span =
            gpu_memory_.existing_capture_span(meta.guest_va, meta.device_address, validated_bytes);
        if (!span.buffer || span.device_address != meta.device_address || span.bytes < validated_bytes) {
            nb_.counters.miss_multi_span.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        if ((span.offset % req_align) != 0) {
            nb_.counters.miss_unaligned.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        lock.lock();
        if (nb_.unmap_gen.load(std::memory_order_acquire) == unmap_before) {
            validated = true;
            break;
        }
        lock.unlock();
    }
    if (!validated) {
        nb_.counters.miss_multi_span.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (auto it = pool_cache.find(key); it != pool_cache.end() && it->second->try_retain()) {
        it->second->touch_clock();
        nb_.counters.cache_hits.fetch_add(1, std::memory_order_relaxed);
        return pin_or_refuse(it->second);
    }
    if (pin_native && want_ssbo && ns_.ssbo_pins.load(std::memory_order_acquire) >= native_ssbo_pin_cap()) {
        // No descriptor for a view that could not be pinned: the rest of the partition is v1's.
        ns_.counters.pin_budget_refusals.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    const uint64_t comp = completed_serial();
    const uint32_t slot = want_ubo ? heaps_.add_uniform_buffer(meta.device_address, meta.byte_size, comp)
                          : want_ssbo
                              ? heaps_.add_storage_buffer(meta.device_address, meta.byte_size, comp)
                              : heaps_.add_texel_buffer(meta.device_address, meta.byte_size, vk_fmt,
                                                        want_kind == NativeBufferViewKind::StorageTexelBuffer, comp);
    if (!slot) {
        nb_.counters.miss_capacity.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }

    auto* view = new NativeBufferView(this);
    view->kind = want_kind;
    view->slot_index = slot;
    view->elem_count = elem_count;
    view->flags = pack_witness_flags(want_kind, 0, gfx10_fmt, extra_flags);
    std::memcpy(view->vsharp, meta.vsharp, sizeof view->vsharp);
    view->guest_va = meta.guest_va;
    view->device_address = meta.device_address;
    view->byte_size = meta.byte_size;
    view->vk_format = vk_fmt;
    view->mapping_gen = nb_.mapping_gen.load(std::memory_order_acquire);
    view->retain(); // caller reference; cache owns the initial reference
    // Pin BEFORE publishing into `pool_cache` so concurrent sharded readers immediately observe `native_pin != 0`
    // and hit the zero-`nb_.view_mutex` fast path on the very first lookup.
    NativeBufferView* ret = pin_or_refuse(view);
    register_buffer_view_locked(pool_idx, view, validated_bytes);
    pool_cache.emplace(key, view);
    if (out_created)
        *out_created = true;
    return ret;
}

void VkDeviceContext::set_pipeline_native_buffer_slots(const void* pso_key, std::vector<DeclaredBufferSlot> slots) {
    std::lock_guard<std::mutex> lock(nb_.pipeline_slots_mutex);
    if (slots.empty())
        nb_.pipeline_slots.erase(pso_key);
    else
        nb_.pipeline_slots[pso_key] = std::move(slots);
    nb_.has_pipeline_slots.store(!nb_.pipeline_slots.empty(), std::memory_order_release);
    nb_.pipeline_slots_gen.fetch_add(1, std::memory_order_release);
}

bool VkDeviceContext::has_pipeline_native_buffer_slots(const void* pso_key) const {
    if (!pso_key || !nb_.has_pipeline_slots.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::mutex> lock(nb_.pipeline_slots_mutex);
    auto it = nb_.pipeline_slots.find(pso_key);
    return it != nb_.pipeline_slots.end() && !it->second.empty();
}

bool VkDeviceContext::pipeline_native_buffer_slots(const void* pso_key, std::vector<DeclaredBufferSlot>& out) const {
    if (!pso_key || !nb_.has_pipeline_slots.load(std::memory_order_acquire))
        return false;
    std::lock_guard<std::mutex> lock(nb_.pipeline_slots_mutex);
    auto it = nb_.pipeline_slots.find(pso_key);
    if (it == nb_.pipeline_slots.end() || it->second.empty())
        return false;
    out = it->second;
    return true;
}

NativeBufferHeapStats VkDeviceContext::native_buffer_stats() const noexcept {
    NativeBufferHeapStats s{};
    const auto ss = heaps_.buffer_partition_stats(NativeBufferViewKind::StorageBufferReadOnly);
    const auto ut = heaps_.buffer_partition_stats(NativeBufferViewKind::UniformTexelBuffer);
    const auto st = heaps_.buffer_partition_stats(NativeBufferViewKind::StorageTexelBuffer);
    const auto ub = heaps_.buffer_partition_stats(DescriptorHeapStore::kUniformBufferViewKind);
    s.published_ssbo = ss.published;
    s.published_utexel = ut.published;
    s.published_stexel = st.published;
    s.live_ssbo = ss.live;
    s.live_utexel = ut.live;
    s.live_stexel = st.live;
    s.peak_ssbo = ss.peak;
    s.peak_utexel = ut.peak;
    s.peak_stexel = st.peak;
    s.cap_ssbo = ss.capacity;
    s.cap_utexel = ut.capacity;
    s.cap_stexel = st.capacity;
    s.heap_bytes_ssbo = ss.heap_bytes;
    s.heap_bytes_utexel = ut.heap_bytes;
    s.heap_bytes_stexel = st.heap_bytes;
    s.slot_recycles = ss.recycles + ut.recycles + st.recycles + ub.recycles;
    uint64_t pool_cache_hits = 0;
    for (const auto& cache : nb_.view_caches)
        pool_cache_hits += cache.total_cache_hits();
    s.cache_hits = nb_.counters.cache_hits.load(std::memory_order_relaxed) + pool_cache_hits;
    s.cache_misses = nb_.counters.cache_misses.load(std::memory_order_relaxed);
    s.unmap_evictions = nb_.counters.unmap_evictions.load(std::memory_order_relaxed);
    s.retired_releases = nb_.counters.retired_releases.load(std::memory_order_relaxed);
    s.miss_multi_span = nb_.counters.miss_multi_span.load(std::memory_order_relaxed);
    s.miss_unaligned = nb_.counters.miss_unaligned.load(std::memory_order_relaxed);
    s.miss_format = nb_.counters.miss_format.load(std::memory_order_relaxed);
    s.miss_capacity = nb_.counters.miss_capacity.load(std::memory_order_relaxed);
    s.miss_range = nb_.counters.miss_range.load(std::memory_order_relaxed);
    uint64_t written = 0, copied = 0, cleared = 0;
    for (const BufferSlotShard& shard : nb_.slots.shards) {
        written += shard.written.load(std::memory_order_relaxed);
        copied += shard.copied.load(std::memory_order_relaxed);
        cleared += shard.cleared.load(std::memory_order_relaxed);
    }
    s.tracked_slots_written = written;
    s.tracked_slots_copied = copied;
    s.tracked_slots_cleared = cleared;
    return s;
}

std::string VkDeviceContext::format_native_buffer_stats() const {
    const NativeBufferHeapStats s = native_buffer_stats();
    const auto ub = heaps_.buffer_partition_stats(DescriptorHeapStore::kUniformBufferViewKind);
    char buf[768];
    std::snprintf(
        buf, sizeof buf,
        "native_buffer_heap: ssbo=%llu (live=%u peak=%u/%u %llu KiB) ubo=%llu (live=%u peak=%u/%u %llu KiB) "
        "utexel=%llu (live=%u peak=%u/%u %llu KiB) stexel=%llu (live=%u peak=%u/%u %llu KiB) cache=%llu/%llu "
        "evict=%llu retire=%llu recycle=%llu miss(span=%llu align=%llu fmt=%llu cap=%llu range=%llu)",
        static_cast<unsigned long long>(s.published_ssbo), s.live_ssbo, s.peak_ssbo, s.cap_ssbo,
        static_cast<unsigned long long>(s.heap_bytes_ssbo >> 10), static_cast<unsigned long long>(ub.published),
        ub.live, ub.peak, ub.capacity, static_cast<unsigned long long>(ub.heap_bytes >> 10),
        static_cast<unsigned long long>(s.published_utexel), s.live_utexel, s.peak_utexel, s.cap_utexel,
        static_cast<unsigned long long>(s.heap_bytes_utexel >> 10), static_cast<unsigned long long>(s.published_stexel),
        s.live_stexel, s.peak_stexel, s.cap_stexel, static_cast<unsigned long long>(s.heap_bytes_stexel >> 10),
        static_cast<unsigned long long>(s.cache_hits), static_cast<unsigned long long>(s.cache_misses),
        static_cast<unsigned long long>(s.unmap_evictions), static_cast<unsigned long long>(s.retired_releases),
        static_cast<unsigned long long>(s.slot_recycles), static_cast<unsigned long long>(s.miss_multi_span),
        static_cast<unsigned long long>(s.miss_unaligned), static_cast<unsigned long long>(s.miss_format),
        static_cast<unsigned long long>(s.miss_capacity), static_cast<unsigned long long>(s.miss_range));
    return buf;
}

uint32_t VkDeviceContext::evict_buffer_views_under_pressure_for_test(NativeBufferViewKind kind,
                                                                     uint64_t completed_serial, uint32_t target_evict) {
    std::unique_lock<std::shared_mutex> lock(nb_.view_mutex);
    return evict_buffer_views_under_pressure_locked(kind, completed_serial, target_evict);
}

} // namespace host::gfx
