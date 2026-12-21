// Out-of-line cold helpers, telemetry, filled-span coverage, external-pool snapshots, and reclaim payload
// lifecycle for GpuMemory::Impl, RegionState, and ReclaimPayloads.

#include "gfx/memory/gpu_memory_internal.h"

#include <utility>

namespace host::gfx::memory {

[[noreturn]] __attribute__((format(printf, 1, 2))) void stop(const char* fmt, ...) {
    char reason[900], quoted[980];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(reason, sizeof reason, fmt, ap);
    va_end(ap);
    DIAG_STOP(gpu_stop, host::kUnimplementedExitCode, "component=memory text=%s",
              diag::quote(quoted, sizeof quoted, reason));
}

[[noreturn]] __attribute__((format(printf, 2, 3))) void stop_why(const char* why, const char* fmt, ...) {
    char reason[900], quoted[980];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(reason, sizeof reason, fmt, ap);
    va_end(ap);
    DIAG_STOP(gpu_stop, host::kUnimplementedExitCode, "component=memory why=%s text=%s", why ? why : "unknown",
              diag::quote(quoted, sizeof quoted, reason));
}

// ---------------------------------------------------------------- RegionState cold helpers

void RegionState::note_async_write(uint64_t va) {
    if (async_page_writes.empty())
        async_page_writes.resize((size + 0xfff) >> 12);
    uint8_t& n = async_page_writes[(va - base) >> 12];
    n += n != 255;
    ++async_writes;
}

uint64_t RegionState::hash_demand_cpu_only_chunk_gens_locked(uint64_t c0, uint64_t c1) const noexcept {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint64_t c = c0; c <= c1; ++c) {
        const uint64_t g = c < demand_cpu_only_gen.size() ? demand_cpu_only_gen[c] : 0u;
        h = mix_demand_gen(h, g);
    }
    return h ? h : 1ull;
}

bool RegionState::demand_cpu_only_live_coverage_locked(uint64_t va, uint64_t bytes,
                                                       uint64_t* out_extent_gen) const noexcept {
    if (!bytes || demand_cpu_only_live_extents.empty())
        return false;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    auto it = demand_cpu_only_live_extents.upper_bound(va);
    if (it != demand_cpu_only_live_extents.begin())
        --it;
    uint64_t cur = va;
    uint64_t gen_acc = 0;
    size_t count = 0;
    while (it != demand_cpu_only_live_extents.end() && cur < end) {
        if (it->first > cur)
            return false;
        if (it->second.end > cur) {
            cur = std::min(end, it->second.end);
            gen_acc = (count == 0) ? it->second.alloc_gen : mix_demand_gen(gen_acc, it->second.alloc_gen);
            ++count;
        }
        ++it;
    }
    if (cur < end)
        return false;
    if (out_extent_gen)
        *out_extent_gen = gen_acc ? gen_acc : 1ull;
    return true;
}

void RegionState::demand_cpu_only_erase_live_range_locked(uint64_t va, uint64_t bytes) {
    if (!bytes || demand_cpu_only_live_extents.empty())
        return;
    const uint64_t lo = va;
    const uint64_t hi = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    auto it = demand_cpu_only_live_extents.lower_bound(lo);
    if (it != demand_cpu_only_live_extents.begin()) {
        auto prev = std::prev(it);
        if (prev->second.end > lo)
            it = prev;
    }
    while (it != demand_cpu_only_live_extents.end() && it->first < hi) {
        const uint64_t elo = it->first;
        const uint64_t ehi = it->second.end;
        const uint64_t egen = it->second.alloc_gen;
        if (ehi <= lo) {
            ++it;
            continue;
        }
        it = demand_cpu_only_live_extents.erase(it);
        if (elo < lo)
            demand_cpu_only_live_extents.emplace(elo, DemandCpuOnlyExtent{lo, egen});
        if (hi < ehi)
            demand_cpu_only_live_extents.emplace(hi, DemandCpuOnlyExtent{ehi, egen});
    }
}

uint64_t RegionState::demand_cpu_only_insert_live_range_locked(uint64_t va, uint64_t bytes) {
    if (!bytes)
        return 0;
    demand_cpu_only_erase_live_range_locked(va, bytes);
    const uint64_t gen = next_demand_cpu_only_alloc_gen++;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    demand_cpu_only_live_extents.emplace(va, DemandCpuOnlyExtent{end, gen});
    return gen;
}

// ---------------------------------------------------------------- ReclaimPayloads

void ReclaimPayloads::absorb(ReclaimPayloads& other) {
    if (!other.retired_fns.empty()) {
        retired_fns.insert(retired_fns.end(), std::make_move_iterator(other.retired_fns.begin()),
                           std::make_move_iterator(other.retired_fns.end()));
        other.retired_fns.clear();
    }
    if (!other.retired_regions.empty()) {
        retired_regions.insert(retired_regions.end(), other.retired_regions.begin(), other.retired_regions.end());
        other.retired_regions.clear();
    }
    if (!other.video_snapshots.empty()) {
        video_snapshots.insert(video_snapshots.end(), std::make_move_iterator(other.video_snapshots.begin()),
                               std::make_move_iterator(other.video_snapshots.end()));
        other.video_snapshots.clear();
    }
    if (!other.retired_arena_blocks.empty()) {
        retired_arena_blocks.insert(retired_arena_blocks.end(),
                                    std::make_move_iterator(other.retired_arena_blocks.begin()),
                                    std::make_move_iterator(other.retired_arena_blocks.end()));
        other.retired_arena_blocks.clear();
    }
}

void ReclaimPayloads::release() {
    retired_fns.clear();
    video_snapshots.clear();
    retired_arena_blocks.clear();
    for (RegionState* rs : retired_regions)
        delete rs;
    retired_regions.clear();
}

// ---------------------------------------------------------------- GpuMemory::Impl arena / binding helpers

void GpuMemory::Impl::dec_arena_cpu_only_pages_locked(uint64_t va, uint32_t detail) noexcept {
    if (__builtin_expect(arena_cpu_only_pages == 0, 0)) {
        DIAG_ALWAYS(mem_invariant_violation, "inv=arena_cpu_only_underflow va=0x%llx detail=%u",
                    static_cast<unsigned long long>(va), detail);
        assert(arena_cpu_only_pages > 0 && "arena_cpu_only_pages underflow");
    } else {
        --arena_cpu_only_pages;
    }
}

void GpuMemory::Impl::note_arena_cpu_view_mapped_locked(RegionState* rs, uint64_t page) noexcept {
    const bool gpu_bound = rs->alias && page < rs->alias->bound.size() && rs->alias->bound[page] != 0;
    if (gpu_bound || rs->is_arena_cpu_only_counted(page))
        return;
    // When mem_arena_page_table is bound, count strictly from the decoded map operation (op == 1: bit 62 == 1 &&
    // bit 63 == 0); op == 0 (CPU+GPU: bit 62 == 1 && bit 63 == 1) is never counted as CPU-only even before the
    // submit worker applies its arena_alias GPU bind. Fall back to !gpu_bound only when no page table is bound.
    if (game_budgets_arena_page_is_cpu_only_opt(page).value_or(true)) {
        rs->set_arena_cpu_only_counted(page, true);
        ++arena_cpu_only_pages;
    }
}

void GpuMemory::Impl::note_arena_cpu_view_unmapped_locked(RegionState* rs, uint64_t page) noexcept {
    if (rs->is_arena_cpu_only_counted(page)) {
        rs->set_arena_cpu_only_counted(page, false);
        dec_arena_cpu_only_pages_locked(rs->base + page * kPage, 1);
    }
}

void GpuMemory::Impl::update_arena_alias_bound_locked(RegionState* rs, uint64_t page, uint32_t old,
                                                      uint32_t f) noexcept {
    RegionState* cv = rs->cpu_view;
    const bool cpu_mapped = cv && page < cv->frames.size() && cv->frames[page] != 0;
    if (f != 0) {
        ++arena_alias_bound_pages;
        if (cv && cv->is_arena_cpu_only_counted(page)) {
            cv->set_arena_cpu_only_counted(page, false);
            dec_arena_cpu_only_pages_locked(rs->base + page * kPage, f);
        }
    } else {
        if (__builtin_expect(arena_alias_bound_pages == 0, 0)) {
            DIAG_ALWAYS(mem_invariant_violation, "inv=arena_alias_bound_underflow va=0x%llx f=%u detail=old=%u",
                        static_cast<unsigned long long>(rs->base + page * kPage), f, old);
            assert(arena_alias_bound_pages > 0 && "arena_alias_bound_pages underflow");
        } else {
            --arena_alias_bound_pages;
        }
        if (cpu_mapped && !cv->is_arena_cpu_only_counted(page) &&
            game_budgets_arena_page_is_cpu_only_opt(page).value_or(true)) {
            cv->set_arena_cpu_only_counted(page, true);
            ++arena_cpu_only_pages;
        }
    }
}

// ---------------------------------------------------------------- GpuMemory::Impl external RT-pool snapshots

void GpuMemory::Impl::publish_ext_pool_snapshot_locked() {
    if (external_buffers.empty() && committed_pool_ranges.empty()) {
        ext_pool_max_va.store(0, std::memory_order_release);
        ext_pool_min_va.store(UINT64_MAX, std::memory_order_release);
        ext_pool_snapshot.store(nullptr, std::memory_order_release);
        return;
    }
    auto snap = std::make_unique<ExternalPoolSnapshot>();
    uint64_t min_va = UINT64_MAX;
    uint64_t max_va = 0;
    snap->buffers.reserve(external_buffers.size());
    for (const auto& [_, eb] : external_buffers) {
        snap->buffers.push_back(eb);
        const uint64_t end = (eb.bytes <= UINT64_MAX - eb.va) ? (eb.va + eb.bytes) : UINT64_MAX;
        if (eb.va < min_va)
            min_va = eb.va;
        if (end > max_va)
            max_va = end;
    }
    snap->pool_ranges = committed_pool_ranges;
    for (const auto& [base, end] : snap->pool_ranges) {
        if (base < min_va)
            min_va = base;
        if (end > max_va)
            max_va = end;
    }
    const ExternalPoolSnapshot* raw = snap.get();
    ext_pool_snapshot_history.push_back(std::move(snap));
    ext_pool_snapshot.store(raw, std::memory_order_release);
    ext_pool_min_va.store(min_va, std::memory_order_release);
    ext_pool_max_va.store(max_va, std::memory_order_release);
}

[[gnu::noinline]] GpuMemory::Impl::ExtPoolLookup
GpuMemory::Impl::lookup_external_pool_slow(uint64_t va, uint64_t length, GpuSpan& out) const noexcept {
    const ExternalPoolSnapshot* snap = ext_pool_snapshot.load(std::memory_order_acquire);
    if (__builtin_expect(!snap, 0))
        return ExtPoolLookup::Miss;
    if (!snap->buffers.empty()) {
        auto it = std::upper_bound(snap->buffers.begin(), snap->buffers.end(), va,
                                   [](uint64_t key, const ExternalBufferEntry& e) { return key < e.va; });
        if (it != snap->buffers.begin()) {
            --it;
            const ExternalBufferEntry& eb = *it;
            const uint64_t end = (eb.bytes <= UINT64_MAX - eb.va) ? (eb.va + eb.bytes) : UINT64_MAX;
            if (va >= eb.va && va < end) {
                const uint64_t avail = end - va;
                if (length <= avail) {
                    const uint64_t off = va - eb.va;
                    out = {eb.buffer, off, eb.device_address + off, avail, Row::VideoOnly};
                    return ExtPoolLookup::HitBuffer;
                }
            }
        }
    }
    for (const auto& [base, end] : snap->pool_ranges)
        if (va >= base && va < end)
            return ExtPoolLookup::UnplannedPoolVa;
    return ExtPoolLookup::Miss;
}

bool GpuMemory::Impl::lookup_external_buffer_slow(uint64_t va, uint64_t length, GpuSpan& out) const noexcept {
    const ExternalPoolSnapshot* snap = ext_pool_snapshot.load(std::memory_order_acquire);
    if (__builtin_expect(!snap || snap->buffers.empty(), 1))
        return false;
    auto it = std::upper_bound(snap->buffers.begin(), snap->buffers.end(), va,
                               [](uint64_t key, const ExternalBufferEntry& e) { return key < e.va; });
    if (it == snap->buffers.begin())
        return false;
    --it;
    const ExternalBufferEntry& eb = *it;
    const uint64_t end = (eb.bytes <= UINT64_MAX - eb.va) ? (eb.va + eb.bytes) : UINT64_MAX;
    if (va < eb.va || va >= end)
        return false;
    const uint64_t avail = end - va;
    if (length > avail)
        return false;
    const uint64_t off = va - eb.va;
    out = {eb.buffer, off, eb.device_address + off, avail, Row::VideoOnly};
    return true;
}

bool GpuMemory::Impl::is_committed_pool_va_slow(uint64_t va) const noexcept {
    const ExternalPoolSnapshot* snap = ext_pool_snapshot.load(std::memory_order_acquire);
    if (__builtin_expect(!snap || snap->pool_ranges.empty(), 1))
        return false;
    for (const auto& [base, end] : snap->pool_ranges)
        if (va >= base && va < end)
            return true;
    return false;
}

[[noreturn]] [[gnu::noinline]] void GpuMemory::Impl::stop_unplanned_pool_va(const char* op, uint64_t va,
                                                                            uint64_t bytes) {
    DIAG(gpu_rt_pool_unplanned_access, "op=%s va=0x%llx bytes=%llu detail=unplanned_committed_pool_va", op ? op : "?",
         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
    stop("unplanned access (%s) to committed RT-pool VA 0x%llx (+0x%llx) with no host-planned pooled buffer",
         op ? op : "?", static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
}

// ---------------------------------------------------------------- GpuMemory::Impl readiness helpers

void GpuMemory::Impl::take_deferred_guard_ops_locked(std::vector<GuardOp>& out) {
    if (deferred_guard_ops.empty())
        return;
    out.insert(out.end(), deferred_guard_ops.begin(), deferred_guard_ops.end());
    deferred_guard_ops.clear();
}

void GpuMemory::Impl::clear_rebind_readiness_locked(uint32_t f) noexcept {
    FrameInfo& fi = frames[f];
    fi.unbound_epoch = UINT64_MAX;
    fi.rebound_stale_epoch = UINT64_MAX;
    fi.rebound_at_epoch = UINT64_MAX;
    fi.rebound_clean_mask = 0;
    fi.rebound_exposed_mask = 0;
}

void GpuMemory::Impl::reset_frame_readiness_locked(uint32_t f) {
    frames[f].gpu_exposed_mask = 0;
    clear_rebind_readiness_locked(f);
}

void GpuMemory::Impl::mark_frame_gpu_written_locked(uint32_t f, uint16_t mask) {
    frames[f].gpu_exposed_mask |= mask;
    clear_rebind_readiness_locked(f);
}

// ---------------------------------------------------------------- GpuMemory::Impl table / Vulkan / teardown helpers

void GpuMemory::Impl::set_table(RegionState* st, uint32_t value) {
    if (st->base < kTableBase || st->base >= kTableEnd) {
        for (auto& e : external_states) {
            RegionState* cur = e.load(std::memory_order_relaxed);
            if (value ? !cur : cur == st) {
                e.store(value ? st : nullptr, std::memory_order_seq_cst);
                return;
            }
        }
        if (value)
            stop("%s at 0x%llx: more than %zu regions outside the windows", st->cls.pool,
                 static_cast<unsigned long long>(st->base), host::mem::kMaxExternalRegions);
        return;
    }
    for (uint64_t p = 0; p < st->npages; ++p)
        table[(st->base - kTableBase) / kPage + p].store(value, std::memory_order_seq_cst);
}

uint64_t GpuMemory::Impl::completed() const {
    uint64_t v = 0;
    ctx.submitter->check_device_lost(vkGetSemaphoreCounterValue(ctx.device, timeline, &v), "memory timeline counter");
    return v;
}

uint32_t GpuMemory::Impl::find_type(uint32_t bits, VkMemoryPropertyFlags want) const {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & want) == want)
            return i;
    return UINT32_MAX;
}

void GpuMemory::Impl::free_pending_ae_placeholder_locked() noexcept {
    if (PlacedBuffer* pb = std::exchange(pending_ae_placeholder, nullptr)) {
        if (bar_used >= pb->size)
            bar_used -= pb->size;
        if (pb->mapped && pb->memory)
            vkUnmapMemory(ctx.device, pb->memory);
        if (pb->buffer)
            vkDestroyBuffer(ctx.device, pb->buffer, nullptr);
        if (pb->memory)
            card.free(pb->memory);
        delete pb;
    }
}

// ---------------------------------------------------------------- GpuMemory::Impl exact filled-span coverage

void GpuMemory::Impl::record_filled_span_locked(uint32_t f, uint32_t off, uint32_t len, uint32_t gen) {
    if (len == 0 || off >= kPage)
        return;
    const uint32_t hi = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(off) + len, kPage));
    FrameInfo& fi = frames[f];
    const uint64_t cur = fi.fill_cov_packed.load(std::memory_order_relaxed);
    const uint32_t gen29 = gen & kFillCovGenMask;
    if (fill_cov_gen29(cur) != gen29) {
        if (fill_cov_is_overflow(cur))
            fill_cov_overflow.erase(f);
        fi.fill_cov_packed.store(pack_fill_cov(gen, off, hi), std::memory_order_release);
        return;
    }
    if (!fill_cov_is_overflow(cur)) {
        const uint32_t cur_lo = fill_cov_lo(cur);
        const uint32_t cur_hi = fill_cov_hi(cur);
        if (cur_lo == 0 && cur_hi == kPage)
            return;
        if (cur_hi == 0) {
            fi.fill_cov_packed.store(pack_fill_cov(gen, off, hi), std::memory_order_release);
            return;
        }
        if (off <= cur_hi && hi >= cur_lo) {
            fi.fill_cov_packed.store(pack_fill_cov(gen, std::min(cur_lo, off), std::max(cur_hi, hi)),
                                     std::memory_order_release);
            return;
        }
        auto& v = fill_cov_overflow[f];
        v.clear();
        if (off < cur_lo) {
            v.push_back({off, hi});
            v.push_back({cur_lo, cur_hi});
        } else {
            v.push_back({cur_lo, cur_hi});
            v.push_back({off, hi});
        }
        fi.fill_cov_packed.store(pack_fill_cov(gen, 0, 0, /*overflow=*/true), std::memory_order_release);
        return;
    }
    auto& v = fill_cov_overflow[f];
    auto it = std::lower_bound(v.begin(), v.end(), off, [](const FillInterval& iv, uint32_t x) { return iv.hi < x; });
    uint32_t merged_lo = off;
    uint32_t merged_hi = hi;
    auto first = it;
    while (it != v.end() && it->lo <= merged_hi) {
        merged_lo = std::min(merged_lo, it->lo);
        merged_hi = std::max(merged_hi, it->hi);
        ++it;
    }
    if (first == it) {
        v.insert(first, {merged_lo, merged_hi});
    } else {
        first->lo = merged_lo;
        first->hi = merged_hi;
        v.erase(first + 1, it);
    }
    if (v.size() == 1) {
        const uint32_t sole_lo = v[0].lo;
        const uint32_t sole_hi = v[0].hi;
        fill_cov_overflow.erase(f);
        fi.fill_cov_packed.store(pack_fill_cov(gen, sole_lo, sole_hi), std::memory_order_release);
    }
}

void GpuMemory::Impl::clear_filled_span_locked(uint32_t f, uint32_t off, uint32_t len, uint32_t gen) {
    if (len == 0 || off >= kPage)
        return;
    const uint32_t hi = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(off) + len, kPage));
    FrameInfo& fi = frames[f];
    const uint64_t cur = fi.fill_cov_packed.load(std::memory_order_relaxed);
    const uint32_t gen29 = gen & kFillCovGenMask;
    if (fill_cov_gen29(cur) != gen29)
        return;
    std::vector<FillInterval> ivs;
    if (!fill_cov_is_overflow(cur)) {
        const uint32_t cur_lo = fill_cov_lo(cur);
        const uint32_t cur_hi = fill_cov_hi(cur);
        if (cur_hi == 0 || hi <= cur_lo || off >= cur_hi)
            return;
        ivs.push_back({cur_lo, cur_hi});
    } else {
        auto it = fill_cov_overflow.find(f);
        if (it == fill_cov_overflow.end())
            return;
        ivs = std::move(it->second);
        fill_cov_overflow.erase(it);
    }
    std::vector<FillInterval> kept;
    kept.reserve(ivs.size() + 1);
    for (const FillInterval& iv : ivs) {
        if (iv.hi <= off || iv.lo >= hi) {
            kept.push_back(iv);
            continue;
        }
        if (iv.lo < off)
            kept.push_back({iv.lo, off});
        if (iv.hi > hi)
            kept.push_back({hi, iv.hi});
    }
    if (kept.empty()) {
        fi.fill_cov_packed.store(pack_fill_cov(gen, 0, 0), std::memory_order_release);
    } else if (kept.size() == 1) {
        fi.fill_cov_packed.store(pack_fill_cov(gen, kept[0].lo, kept[0].hi), std::memory_order_release);
    } else {
        fill_cov_overflow[f] = std::move(kept);
        fi.fill_cov_packed.store(pack_fill_cov(gen, 0, 0, /*overflow=*/true), std::memory_order_release);
    }
}

uint32_t GpuMemory::Impl::filled_bytes_from_locked(uint32_t f, uint32_t off, uint32_t gen) const {
    if (off >= kPage)
        return 0;
    const uint64_t packed = frames[f].fill_cov_packed.load(std::memory_order_relaxed);
    if (fill_cov_gen29(packed) != (gen & kFillCovGenMask))
        return 0;
    if (!fill_cov_is_overflow(packed)) {
        const uint32_t lo = fill_cov_lo(packed);
        const uint32_t hi = fill_cov_hi(packed);
        return (off >= lo && off < hi) ? (hi - off) : 0u;
    }
    const auto it = fill_cov_overflow.find(f);
    if (it == fill_cov_overflow.end())
        return 0;
    const auto& v = it->second;
    const auto iv =
        std::upper_bound(v.begin(), v.end(), off, [](uint32_t x, const FillInterval& e) { return x < e.hi; });
    return (iv != v.end() && off >= iv->lo) ? (iv->hi - off) : 0u;
}

void GpuMemory::Impl::clear_filled_coverage_locked(uint32_t f) {
    FrameInfo& fi = frames[f];
    const uint64_t cur = fi.fill_cov_packed.load(std::memory_order_relaxed);
    if (fill_cov_is_overflow(cur))
        fill_cov_overflow.erase(f);
    fi.fill_cov_packed.store(0ull, std::memory_order_release);
}

void GpuMemory::Impl::subtract_filled_span_locked(uint32_t f, uint32_t rlo, uint32_t rhi, uint32_t gen) {
    if (rlo >= rhi || rlo >= kPage)
        return;
    rhi = std::min<uint32_t>(rhi, static_cast<uint32_t>(kPage));
    FrameInfo& fi = frames[f];
    const uint64_t cur = fi.fill_cov_packed.load(std::memory_order_relaxed);
    const uint32_t gen29 = gen & kFillCovGenMask;
    if (fill_cov_gen29(cur) != gen29)
        return;
    if (!fill_cov_is_overflow(cur)) {
        const uint32_t cur_lo = fill_cov_lo(cur);
        const uint32_t cur_hi = fill_cov_hi(cur);
        if (cur_hi == 0 || rhi <= cur_lo || rlo >= cur_hi)
            return;
        if (rlo <= cur_lo && rhi >= cur_hi) {
            fi.fill_cov_packed.store(0ull, std::memory_order_release);
            return;
        }
        if (rlo <= cur_lo) {
            fi.fill_cov_packed.store(pack_fill_cov(gen, rhi, cur_hi), std::memory_order_release);
            return;
        }
        if (rhi >= cur_hi) {
            fi.fill_cov_packed.store(pack_fill_cov(gen, cur_lo, rlo), std::memory_order_release);
            return;
        }
        auto& v = fill_cov_overflow[f];
        v.clear();
        v.push_back({cur_lo, rlo});
        v.push_back({rhi, cur_hi});
        fi.fill_cov_packed.store(pack_fill_cov(gen, 0, 0, /*overflow=*/true), std::memory_order_release);
        return;
    }
    auto it = fill_cov_overflow.find(f);
    if (it == fill_cov_overflow.end()) {
        fi.fill_cov_packed.store(0ull, std::memory_order_release);
        return;
    }
    std::vector<FillInterval> next;
    next.reserve(it->second.size() + 1);
    for (const FillInterval& iv : it->second) {
        if (iv.hi <= rlo || iv.lo >= rhi) {
            next.push_back(iv);
        } else {
            if (iv.lo < rlo)
                next.push_back({iv.lo, rlo});
            if (iv.hi > rhi)
                next.push_back({rhi, iv.hi});
        }
    }
    if (next.empty()) {
        fill_cov_overflow.erase(it);
        fi.fill_cov_packed.store(0ull, std::memory_order_release);
    } else if (next.size() == 1) {
        const uint32_t sole_lo = next[0].lo;
        const uint32_t sole_hi = next[0].hi;
        fill_cov_overflow.erase(it);
        fi.fill_cov_packed.store(pack_fill_cov(gen, sole_lo, sole_hi), std::memory_order_release);
    } else {
        it->second.swap(next);
    }
}

uint64_t GpuMemory::Impl::filled_run_locked(uint64_t va, uint64_t max_bytes,
                                            const std::function<bool(uint64_t)>& stop_at) const {
    uint64_t total = 0;
    while (total < max_bytes) {
        const uint64_t at = va + total;
        RegionState* rs = lookup(at);
        if (!rs || rs->dead.load(std::memory_order_acquire))
            break;
        const uint64_t page = (at - rs->base) / kPage;
        const uint32_t f = page < rs->bound.size() ? rs->bound[page] : 0;
        if (!f)
            break;
        const uint32_t step = filled_bytes_from_locked(f, static_cast<uint32_t>(at % kPage), frames[f].gen);
        if (!step)
            break;
        total += step;
        if (total < max_bytes && stop_at && stop_at(va + total))
            break;
    }
    return std::min(total, max_bytes);
}

uint64_t GpuMemory::Impl::filled_run_unlocked(uint64_t va, uint64_t max_bytes,
                                              const std::function<bool(uint64_t)>& stop_at) const {
    if (!max_bytes || !ready.load(std::memory_order_acquire) || !table || !frames)
        return 0;
    uint64_t total = 0;
    LockfreeQueryGuard guard(*this);
    while (total < max_bytes) {
        const uint64_t at = va + total;
        RegionState* rs = lookup(at);
        if (!rs || rs->dead.load(std::memory_order_acquire))
            break;
        const uint64_t page = (at - rs->base) / kPage;
        if (page >= rs->bound.size())
            break;
        const uint32_t f = __atomic_load_n(&rs->bound[page], __ATOMIC_ACQUIRE);
        if (!f)
            break;
        const uint32_t g1 = __atomic_load_n(&frames[f].gen, __ATOMIC_ACQUIRE);
        const uint64_t packed = frames[f].fill_cov_packed.load(std::memory_order_acquire);
        const uint32_t g2 = __atomic_load_n(&frames[f].gen, __ATOMIC_ACQUIRE);
        if (__builtin_expect(g1 != g2 || fill_cov_is_overflow(packed), 0)) {
            guard.release();
            return total + filled_run_locked_timed(at, max_bytes - total, stop_at);
        }
        if (fill_cov_gen29(packed) != (g1 & kFillCovGenMask))
            break;
        const uint32_t off = static_cast<uint32_t>(at % kPage);
        const uint32_t lo = fill_cov_lo(packed);
        const uint32_t hi = fill_cov_hi(packed);
        if (off < lo || off >= hi)
            break;
        total += (hi - off);
        if (total < max_bytes && stop_at && stop_at(va + total))
            break;
    }
    return std::min(total, max_bytes);
}

uint64_t GpuMemory::Impl::filled_run_locked_timed(uint64_t va, uint64_t max_bytes,
                                                  const std::function<bool(uint64_t)>& stop_at) const {
    StateMuTagScope tag(StateMuHolder::FilledRunFallback);
    StateLockGuard lk(state_mu);
    return filled_run_locked(va, max_bytes, stop_at);
}

// ---------------------------------------------------------------- GpuMemory::Impl budget, reader, & reclaim helpers

void GpuMemory::Impl::log_pool_steer_locked(const char* cause, uint64_t driver_usage, uint64_t driver_budget) {
    const DynamicBudgetStats st = live_budget_controller.stats();
    const uint64_t now = card.clock_now_ns();
    if (!pool_log_due(logged_pool, logged_pool_ns, st.current_pool_bytes, now))
        return;
    logged_pool = st.current_pool_bytes;
    logged_pool_ns = now;
    auto mib = [](uint64_t b) { return static_cast<unsigned long long>(b >> 20); };
    // Rate-limited above (pool_log_due), so every due line is written.
    DIAG_ALWAYS(memory_pool_steer,
                "cause=%s pool_mib=%llu boot_mib=%llu min_mib=%llu driver_usage_mib=%llu driver_budget_mib=%llu "
                "card_mib=%llu driver_reserve_mib=%llu",
                cause, mib(st.current_pool_bytes), mib(st.boot_pool_bytes), mib(st.min_pool_bytes), mib(driver_usage),
                mib(driver_budget), mib(card.card_bytes()),
                mib(CardMemory::driver_reserve_of(driver_budget, card.driver_reserve_cap())));
}

void GpuMemory::Impl::publish_live_budget_stats_locked() {
    host::os::CheckedLockGuard lk(live_budget_mu);
    live_budget_snapshot = live_budget_controller.stats();
}

void GpuMemory::Impl::arm_post_trim_deferral_locked(uint64_t target_free_seq, uint64_t now) noexcept {
    if (!target_free_seq)
        return;
    if (post_trim_target_free_seq == 0)
        post_trim_deadline_ns = now + 500'000'000ull; // anchored once from first trim in active deferral window
    post_trim_target_free_seq = std::max(post_trim_target_free_seq, target_free_seq);
}

bool GpuMemory::Impl::append_reader_waits(std::vector<VkSemaphore>& wsem, std::vector<uint64_t>& wval,
                                          std::vector<VkPipelineStageFlags>& wstage, VkPipelineStageFlags stage) const {
    bool added = false;
    for (const Reader& r : readers) {
        if (!r.timeline || !r.last_submitted)
            continue;
        const uint64_t v = r.last_submitted();
        if (!v)
            continue;
        wsem.push_back(r.timeline);
        wval.push_back(v);
        wstage.push_back(stage);
        added = true;
    }
    return added;
}

void GpuMemory::Impl::queue_video_snapshot_drop_locked(
    std::shared_ptr<VideoPublishSnapshot> snap, std::vector<std::shared_ptr<VideoPublishSnapshot>>* out_dropped) {
    if (!snap)
        return;
    if (out_dropped) {
        out_dropped->push_back(std::move(snap));
        return;
    }
    pending_offlock_reclaim.video_snapshots.push_back(std::move(snap));
    has_pending_offlock_reclaim.store(true, std::memory_order_release);
}

// ---------------------------------------------------------------- GpuMemory::Impl Wave 1A/1B telemetry & poison

RawViewClass GpuMemory::Impl::classify_raw_view_frame_locked(uint32_t f) const noexcept {
    const FrameInfo& fi = frames[f];
    if (fi.alias_binds)
        return fi.cpu_view_maps ? RawViewClass::Op0 : RawViewClass::Op2;
    if (fi.gpu_writers || fi.video)
        return RawViewClass::Video;
    return RawViewClass::Other;
}

void GpuMemory::Impl::record_raw_view_upload_locked(uint32_t f, uint64_t bytes, RawViewCaller caller) noexcept {
    if (!bytes)
        return;
    const size_t ci = static_cast<size_t>(classify_raw_view_frame_locked(f));
    const RawViewCaller eff =
        (caller == RawViewCaller::Unset || caller >= RawViewCaller::Count) ? RawViewCaller::Other : caller;
    const size_t wi = static_cast<size_t>(eff);
    raw_view_by_class[ci].bytes += bytes;
    ++raw_view_by_class[ci].copies;
    raw_view_by_caller[wi].bytes += bytes;
    ++raw_view_by_caller[wi].copies;
}

void GpuMemory::Impl::record_flush_listener(FlushListenerId id, uint64_t cb_ns, uint64_t prep_ns,
                                            uint64_t items) const noexcept {
    auto& s = flush_listener_stats[static_cast<size_t>(id)];
    s.calls.fetch_add(1, std::memory_order_relaxed);
    s.cb_ns.fetch_add(cb_ns, std::memory_order_relaxed);
    atomic_max_relaxed(s.max_cb_ns, cb_ns);
    if (prep_ns)
        s.prep_ns.fetch_add(prep_ns, std::memory_order_relaxed);
    if (items)
        s.items.fetch_add(items, std::memory_order_relaxed);
}

} // namespace host::gfx::memory
