// FrameArena A..E lock-free prefix/suffix commits, address queries, and Range E suffix carving/allocation.

#include "diag/diag.h"
#include "diag/timeline.h"
#include "gfx/memory/gpu_memory_internal.h"
#include "gfx/memory/range_c_shadow.h"

#include <cstdio>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace host::gfx::memory {

namespace {

inline void wc_sfence() noexcept {
#if defined(__x86_64__)
    _mm_sfence();
#endif
}

// Checks whether [olo, ohi) (with olo < ohi) lies wholly inside a single slot of `ring`, without 64-bit hardware
// division for small ring counts (stock FrameArena rings have 2-4 slots).
inline bool find_ring_single_slot(const Tier3SuffixRing& ring, uint64_t olo, uint64_t ohi,
                                  uint32_t& out_slot) noexcept {
    if (!ring.stride || !ring.count || olo < ring.base)
        return false;
    const uint64_t rel_lo = olo - ring.base;
    const uint64_t rel_hi = ohi - ring.base;
    if (__builtin_expect(ring.count <= 8u, 1)) {
        uint64_t slot_lo = 0;
        for (uint32_t s = 0; s < ring.count; ++s) {
            const uint64_t slot_hi = slot_lo + ring.stride;
            if (rel_lo < slot_hi) {
                if (rel_hi <= slot_hi) {
                    out_slot = s;
                    return true;
                }
                return false;
            }
            slot_lo = slot_hi;
        }
        return false;
    }
    const uint64_t r_bytes = ring.stride * ring.count;
    if (rel_hi > r_bytes)
        return false;
    const uint64_t s_lo = rel_lo / ring.stride;
    const uint64_t s_hi = (rel_hi - 1u) / ring.stride;
    if (s_lo == s_hi) {
        out_slot = static_cast<uint32_t>(s_lo);
        return true;
    }
    return false;
}

} // namespace

void GpuMemory::Impl::clear_frame_arena_commit_locked() noexcept {
    range_a_prefix_clear_spot_check_if_owner(this);
    frame_prefix_lo.store(0, std::memory_order_seq_cst);
    frame_prefix_hi.store(0, std::memory_order_seq_cst);
    frame_range_c_base.store(0, std::memory_order_seq_cst);
    frame_range_cde_bytes.store(0, std::memory_order_seq_cst);
    frame_suffix_lo.store(0, std::memory_order_seq_cst);
    frame_suffix_hi.store(0, std::memory_order_seq_cst);
    frame_suffix_dst_base.store(nullptr, std::memory_order_seq_cst);
    frame_suffix_dev_lo.store(0, std::memory_order_seq_cst);
    frame_suffix_dev_hi.store(0, std::memory_order_seq_cst);
    frame_arena_dev_lo.store(0, std::memory_order_seq_cst);
    frame_arena_dev_hi.store(0, std::memory_order_seq_cst);
    frame_arena_backed_dev_lo.store(0, std::memory_order_seq_cst);
    frame_arena_backed_dev_hi.store(0, std::memory_order_seq_cst);
    frame_sub390_check_lo.store(0, std::memory_order_seq_cst);
    frame_sub390_check_hi.store(0, std::memory_order_seq_cst);
    frame_sub390_pool_count.store(0, std::memory_order_seq_cst);
    frame_suffix_ring_count.store(0, std::memory_order_seq_cst);
    frame_check_rings_active_mask.store(0, std::memory_order_seq_cst);
    frame_check_rings_lo.store(0, std::memory_order_seq_cst);
    frame_check_rings_hi.store(0, std::memory_order_seq_cst);
    frame_arena_twin.store(nullptr, std::memory_order_seq_cst);
    frame_arena_base.store(0, std::memory_order_seq_cst);
    frame_arena_end.store(0, std::memory_order_seq_cst);
    frame_arena_size.store(0, std::memory_order_seq_cst);
    notify_frame_arena_changed();
    frame_prefix_sweep_cursor.store(0, std::memory_order_relaxed);
    drain_frame_commit_writers();
    for (size_t r = 0; r < kMaxFrameArenaCheckRings; ++r) {
        frame_check_rings[r] = {};
        for (size_t s = 0; s < kMaxFrameSuffixRingSlots; ++s) {
            frame_suffix_ring_pending[r][s].store(0, std::memory_order_relaxed);
            for (size_t q = 0; q < kMaxFrameSuffixCheckQueues; ++q) {
                frame_suffix_ring_reader_serial[r][s][q].store(0, std::memory_order_relaxed);
                frame_suffix_ring_checked_serial[r][s][q].store(0, std::memory_order_relaxed);
            }
        }
    }
    {
        host::os::CheckedLockGuard rilk(frame_suffix_ring_reader_info_mu);
        for (size_t r = 0; r < kMaxFrameArenaCheckRings; ++r)
            for (size_t s = 0; s < kMaxFrameSuffixRingSlots; ++s)
                frame_suffix_ring_reader_info[r][s] = {};
    }
    reset_pool4_gens_locked();
    clear_frame_arena_checking_locked();
    retire_frame_commit_stats_locked();
}

void GpuMemory::Impl::commit_frame_arena_suffix_synced(uint64_t va, uint64_t bytes) noexcept {
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    auto suffix_dst_of = [](const PlacedBuffer* pb) noexcept -> uint8_t* {
        if (!pb || !pb->commit_suffix_size)
            return nullptr;
        if (pb->direct_suffix_wb_va)
            return reinterpret_cast<uint8_t*>(pb->va) + pb->direct_suffix_ae_offset;
        if (pb->twin_map && pb->commit_suffix_va >= pb->va)
            return pb->twin_map + (pb->commit_suffix_va - pb->va);
        return nullptr;
    };
    std::vector<VkSemaphore> sems;
    std::vector<uint64_t> vals;
    {
        StateLockGuard lk(state_mu);
        if (!suffix_dst_of(ae_placed))
            return;
        sems.reserve(readers.size());
        vals.reserve(readers.size());
        for (const Reader& r : readers) {
            if (!r.timeline || !r.last_submitted)
                continue;
            const uint64_t v = r.last_submitted();
            if (v > 0) {
                sems.push_back(r.timeline);
                vals.push_back(v);
            }
        }
    }
    if (!sems.empty()) {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = static_cast<uint32_t>(sems.size());
        wi.pSemaphores = sems.data();
        wi.pValues = vals.data();
        vkWaitSemaphores(ctx.device, &wi, UINT64_MAX);
    }
    StateLockGuard lk(state_mu);
    uint8_t* const suffix_dst = suffix_dst_of(ae_placed);
    if (!suffix_dst)
        return;
    const uint64_t slo = ae_placed->commit_suffix_va;
    const uint64_t shi = slo + ae_placed->commit_suffix_size;
    const uint64_t olo = std::max(va, slo);
    const uint64_t ohi = std::min(end, shi);
    if (olo < ohi) {
        const uint64_t len = ohi - olo;
        const bool chk = frame_suffix_check_enabled.load(std::memory_order_relaxed);
        if (__builtin_expect(chk, 0))
            frame_suffix_active_commits.fetch_add(1, std::memory_order_seq_cst);
        std::memcpy(suffix_dst + (olo - slo), reinterpret_cast<const uint8_t*>(olo), len);
        wc_sfence();
        if (__builtin_expect(chk, 0)) {
            mark_sub390_slots_published(olo, ohi);
            frame_suffix_commit_seq.fetch_add(1, std::memory_order_release);
            frame_suffix_active_commits.fetch_sub(1, std::memory_order_seq_cst);
        }
        if (__builtin_expect(mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
            emit_mem_watch_hit_impl(MemWatchKind::Commit, olo, len, -1, 0, 0, "frame_suffix_synced", nullptr, 0,
                                    reinterpret_cast<const void*>(olo), false);
        }
        add_frame_commit_suffix_stats(frame_commit_stripe_index(), len);
    }
}

bool GpuMemory::Impl::commit_frame_arena_suffix_lockfree(uint64_t va, uint64_t bytes, uint64_t caller_pc) noexcept {
    if (!bytes)
        return false;
    const uint64_t slo = frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return false;
    const uint64_t shi = frame_suffix_hi.load(std::memory_order_relaxed);
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    if (va >= shi || end <= slo)
        return false;
    // Host-imported coherent FrameArena: guest RAM and GPU buffer share physical pages directly.
    if (!frame_suffix_dst_base.load(std::memory_order_acquire))
        return true;

    // Pin this thread's Dekker writer stripe BEFORE reading ring/sparse metadata and dst pointers so teardown/re-carve
    // drains all active writers before mutating frame_suffix_rings or unmapping the suffix target.
    const uint32_t stripe = enter_frame_commit_writer();
    const uint64_t slo2 = frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = frame_suffix_hi.load(std::memory_order_seq_cst);
    uint8_t* const suffix_dst2 = frame_suffix_dst_base.load(std::memory_order_seq_cst);
    if (!suffix_dst2 || !slo2 || slo2 >= shi2) {
        leave_frame_commit_writer(stripe);
        return true;
    }
    const uint64_t olo = std::max(va, slo2);
    const uint64_t ohi = std::min(end, shi2);
    if (olo >= ohi) {
        leave_frame_commit_writer(stripe);
        return true;
    }
    const uint64_t len = ohi - olo;
    const bool chk = frame_suffix_check_enabled.load(std::memory_order_relaxed);
    bool in_wait_free_ring = false;
    uint32_t hit_ring = UINT32_MAX;
    uint32_t hit_slot = UINT32_MAX;
    // Ring classification is only needed when checking is enabled OR when a span exceeds kFrameSuffixDirectMaxBytes
    // (64 KiB) and needs wait-free single-slot exemption from the synced fallback.
    if (__builtin_expect(chk || len > kFrameSuffixDirectMaxBytes, 0)) {
        const uint32_t rc = std::min<uint32_t>(frame_suffix_ring_count.load(std::memory_order_acquire),
                                               static_cast<uint32_t>(kMaxFrameSuffixRings));
        for (uint32_t r = 0; r < rc; ++r) {
            uint32_t slot = UINT32_MAX;
            if (find_ring_single_slot(frame_suffix_rings[r], olo, ohi, slot)) {
                in_wait_free_ring = true;
                hit_ring = r;
                hit_slot = slot;
                break;
            }
        }
        if (__builtin_expect(!in_wait_free_ring && len > kFrameSuffixDirectMaxBytes, 0)) {
            leave_frame_commit_writer(stripe);
            TL_ZONE_V(z, memory, "frame_arena.commit_synced", none);
            z.set_arg(caller_pc);
            commit_frame_arena_suffix_synced(va, bytes);
            return true;
        }
    }

    TL_ZONE_V(z, memory, "frame_arena.commit", none);
    z.set_arg(caller_pc);
    if (__builtin_expect(chk, 0)) {
        if (in_wait_free_ring && hit_ring < kMaxFrameSuffixRings && hit_slot < kMaxFrameSuffixRingSlots) {
            // Map wait-free suffix ring [0, 1] -> checking ring [RangeEPool2, RangeEPool3] (or matching check ring).
            const uint32_t active_mask = frame_check_rings_active_mask.load(std::memory_order_acquire);
            uint32_t check_ring = UINT32_MAX;
            const uint32_t direct_r = static_cast<uint32_t>(FrameArenaCheckRingId::RangeEPool2) + hit_ring;
            if (direct_r < kMaxFrameArenaCheckRings && (active_mask & (1u << direct_r)) != 0u &&
                frame_check_rings[direct_r].base == frame_suffix_rings[hit_ring].base &&
                frame_check_rings[direct_r].stride == frame_suffix_rings[hit_ring].stride) {
                check_ring = direct_r;
            } else {
                for (uint32_t cr = 0; cr < kMaxFrameArenaCheckRings; ++cr) {
                    if ((active_mask & (1u << cr)) == 0u)
                        continue;
                    uint32_t cslot = UINT32_MAX;
                    if (find_ring_single_slot(frame_check_rings[cr], olo, ohi, cslot)) {
                        check_ring = cr;
                        hit_slot = cslot;
                        break;
                    }
                }
            }
            if (check_ring < kMaxFrameArenaCheckRings && hit_slot < kMaxFrameSuffixRingSlots)
                (void)check_frame_arena_ring_wrap_in_writer(check_ring, hit_slot, olo, len, caller_pc);
        } else if (!in_wait_free_ring) {
            check_frame_arena_fixed_hazard_in_writer(olo, len, caller_pc);
        }
        frame_suffix_active_commits.fetch_add(1, std::memory_order_seq_cst);
    }
    std::memcpy(suffix_dst2 + (olo - slo2), reinterpret_cast<const uint8_t*>(olo), len);
    wc_sfence();
    if (__builtin_expect(chk, 0)) {
        mark_sub390_slots_published(olo, ohi);
        frame_suffix_commit_seq.fetch_add(1, std::memory_order_release);
        frame_suffix_active_commits.fetch_sub(1, std::memory_order_seq_cst);
    }
    if (__builtin_expect(mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
        emit_mem_watch_hit_impl(MemWatchKind::Commit, olo, len, -1, 0, 0, "frame_suffix", nullptr, caller_pc,
                                reinterpret_cast<const void*>(olo), false);
    }
    add_frame_commit_suffix_stats(stripe, len);
    leave_frame_commit_writer(stripe);
    return true;
}

bool GpuMemory::is_frame_arena_va(uint64_t va) const noexcept {
    const Impl& m = *impl_;
    const uint64_t lo = m.frame_arena_base.load(std::memory_order_acquire);
    if (lo && va >= lo && va < m.frame_arena_end.load(std::memory_order_relaxed))
        return true;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (slo && va >= slo && va < m.frame_suffix_hi.load(std::memory_order_relaxed))
        return true;
    if (!lo) {
        const uint64_t rlo = m.frame_check_rings_lo.load(std::memory_order_acquire);
        return rlo && va >= rlo && va < m.frame_check_rings_hi.load(std::memory_order_acquire);
    }
    return false;
}

bool GpuMemory::frame_arena_guest_for_device(uint64_t dev_va, uint64_t& out_guest_va) const noexcept {
    const Impl& m = *impl_;
    const uint64_t sdlo = m.frame_suffix_dev_lo.load(std::memory_order_acquire);
    if (sdlo && dev_va >= sdlo && dev_va < m.frame_suffix_dev_hi.load(std::memory_order_relaxed)) {
        const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_relaxed);
        if (slo) {
            out_guest_va = slo + (dev_va - sdlo);
            return true;
        }
    }
    const uint64_t dlo = m.frame_arena_dev_lo.load(std::memory_order_acquire);
    if (!dlo)
        return false;
    const uint64_t dhi = m.frame_arena_dev_hi.load(std::memory_order_relaxed);
    if (dev_va < dlo || dev_va >= dhi)
        return false;
    const uint64_t gbase = m.frame_arena_base.load(std::memory_order_relaxed);
    if (!gbase)
        return false;
    out_guest_va = gbase + (dev_va - dlo);
    return true;
}

bool GpuMemory::frame_arena_device_range(uint64_t& out_lo, uint64_t& out_hi) const noexcept {
    const Impl& m = *impl_;
    const uint64_t dlo = m.frame_arena_backed_dev_lo.load(std::memory_order_acquire);
    if (!dlo)
        return false;
    const uint64_t dhi = m.frame_arena_backed_dev_hi.load(std::memory_order_relaxed);
    if (dhi <= dlo)
        return false;
    out_lo = dlo;
    out_hi = dhi;
    return true;
}

bool GpuMemory::frame_arena_guest_range(uint64_t& out_lo, uint64_t& out_hi) const noexcept {
    const Impl& m = *impl_;
    const uint64_t lo = m.frame_arena_base.load(std::memory_order_acquire);
    if (!lo)
        return false;
    const uint64_t hi = m.frame_arena_end.load(std::memory_order_relaxed);
    if (hi <= lo)
        return false;
    out_lo = lo;
    out_hi = hi;
    return true;
}

bool GpuMemory::frame_arena_suffix_ranges(uint64_t& out_guest_lo, uint64_t& out_guest_hi, uint64_t& out_dev_lo,
                                          uint64_t& out_dev_hi) const noexcept {
    const Impl& m = *impl_;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    const uint64_t sdlo = m.frame_suffix_dev_lo.load(std::memory_order_acquire);
    if (!slo || !sdlo)
        return false;
    const uint64_t shi = m.frame_suffix_hi.load(std::memory_order_relaxed);
    const uint64_t sdhi = m.frame_suffix_dev_hi.load(std::memory_order_relaxed);
    if (shi <= slo || sdhi <= sdlo)
        return false;
    out_guest_lo = slo;
    out_guest_hi = shi;
    out_dev_lo = sdlo;
    out_dev_hi = sdhi;
    return true;
}

void GpuMemory::set_frame_arena_changed_hook(FrameArenaChangedFn fn, void* ctx) noexcept {
    if (!impl_)
        return;
    Impl& m = *impl_;
    if (!fn) {
        m.frame_arena_changed_fn.store(nullptr, std::memory_order_seq_cst);
        m.frame_arena_changed_ctx.store(nullptr, std::memory_order_release);
        return;
    }
    m.frame_arena_changed_ctx.store(ctx, std::memory_order_relaxed);
    m.frame_arena_changed_fn.store(fn, std::memory_order_release);
}

bool GpuMemory::is_frame_arena_guest_span(uint64_t lo, uint64_t hi) const noexcept {
    if (lo >= hi)
        return false;
    uint64_t fa_lo = 0, fa_hi = 0;
    return frame_arena_guest_range(fa_lo, fa_hi) && lo >= fa_lo && hi <= fa_hi;
}

bool GpuMemory::is_frame_arena_prefix_va(uint64_t va) const noexcept {
    const Impl& m = *impl_;
    const uint64_t plo = m.frame_prefix_lo.load(std::memory_order_acquire);
    if (!plo)
        return false;
    return va >= plo && va < m.frame_prefix_hi.load(std::memory_order_relaxed);
}

bool GpuMemory::is_frame_arena_suffix_va(uint64_t va) const noexcept {
    const Impl& m = *impl_;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return false;
    return va >= slo && va < m.frame_suffix_hi.load(std::memory_order_relaxed);
}

bool GpuMemory::overlaps_frame_arena_suffix(uint64_t va, uint64_t bytes) const noexcept {
    if (!bytes)
        return false;
    const Impl& m = *impl_;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return false;
    const uint64_t shi = m.frame_suffix_hi.load(std::memory_order_relaxed);
    if (slo >= shi)
        return false;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    return va < shi && end > slo;
}

bool GpuMemory::frame_arena_suffix_guest_for_device(uint64_t dev_va, uint64_t& out_guest_va) const noexcept {
    const Impl& m = *impl_;
    const uint64_t dlo = m.frame_suffix_dev_lo.load(std::memory_order_acquire);
    if (!dlo)
        return false;
    const uint64_t dhi = m.frame_suffix_dev_hi.load(std::memory_order_relaxed);
    if (dev_va < dlo || dev_va >= dhi)
        return false;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_relaxed);
    if (!slo)
        return false;
    out_guest_va = slo + (dev_va - dlo);
    return true;
}

void GpuMemory::note_descriptor_write_lockfree(uint64_t va, uint64_t bytes) noexcept {
    if (!bytes)
        return;
    Impl& m = *impl_;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    if (const uint64_t plo = m.frame_prefix_lo.load(std::memory_order_acquire)) {
        const uint64_t phi = m.frame_prefix_hi.load(std::memory_order_acquire);
        if (va < phi && end > plo) {
            if (!m.frame_arena_twin.load(std::memory_order_acquire))
                return;
            const uint32_t stripe = m.enter_frame_commit_writer();
            const uint64_t plo2 = m.frame_prefix_lo.load(std::memory_order_seq_cst);
            const uint64_t phi2 = m.frame_prefix_hi.load(std::memory_order_seq_cst);
            const uint64_t base2 = m.frame_arena_base.load(std::memory_order_seq_cst);
            uint8_t* twin2 = m.frame_arena_twin.load(std::memory_order_seq_cst);
            if (twin2 && plo2 < phi2) {
                const uint64_t olo = std::max(va, plo2);
                const uint64_t ohi = std::min(end, phi2);
                if (olo < ohi) {
                    const uint64_t len = ohi - olo;
                    const bool chk = m.frame_suffix_check_enabled.load(std::memory_order_relaxed);
                    if (__builtin_expect(chk, 0)) {
                        m.frame_prefix_active_commits.fetch_add(1, std::memory_order_acq_rel);
                        if (__builtin_expect(m.frame_prefix_commit_hook_armed.load(std::memory_order_acquire), 0))
                            m.frame_prefix_commit_hook_for_test();
                    }
                    std::memcpy(twin2 + (olo - base2), reinterpret_cast<const uint8_t*>(olo), len);
                    if (__builtin_expect(chk, 0)) {
                        m.frame_prefix_commit_seq.fetch_add(1, std::memory_order_release);
                        m.frame_prefix_active_commits.fetch_sub(1, std::memory_order_release);
                    }
                    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
                        m.emit_mem_watch_hit_impl(MemWatchKind::Commit, olo, len, -1, 0, 0, "frame_prefix", nullptr, 0,
                                                  reinterpret_cast<const void*>(olo), false);
                    }
                    m.add_frame_commit_prefix_stats(stripe, len);
                }
            }
            m.leave_frame_commit_writer(stripe);
            return;
        }
    }
}

bool GpuMemory::can_use_direct_frame_arena() const noexcept {
    if (!impl_)
        return false;
    StateLockGuard lk(impl_->state_mu);
    return impl_->can_use_direct_frame_arena_locked();
}

bool GpuMemory::is_direct_bar1_descriptor_va(uint64_t va, uint64_t bytes) const noexcept {
    if (!impl_ || !bytes)
        return false;
    const Impl& m = *impl_;
    if (m.frame_arena_twin.load(std::memory_order_acquire) != nullptr)
        return false;
    const uint64_t base = m.frame_arena_base.load(std::memory_order_acquire);
    const uint64_t sz = m.frame_arena_size.load(std::memory_order_relaxed);
    return base != 0 && va >= base && bytes <= sz && (va - base) <= sz - bytes;
}

bool GpuMemory::read_frame_arena_twin_bytes(uint64_t va, void* dst, size_t bytes) const noexcept {
    if (!impl_ || !dst || !bytes)
        return false;
    Impl& m = *impl_;
    if (!m.frame_suffix_dst_base.load(std::memory_order_acquire))
        return false;
    const uint32_t stripe = m.enter_frame_commit_writer();
    const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
    const uint8_t* suffix_dst2 = m.frame_suffix_dst_base.load(std::memory_order_seq_cst);
    bool ok = false;
    if (suffix_dst2 && slo2 && slo2 < shi2 && va >= slo2 && bytes <= (shi2 - slo2) &&
        va - slo2 <= (shi2 - slo2) - bytes) {
        std::memcpy(dst, suffix_dst2 + (va - slo2), bytes);
        ok = true;
    }
    m.leave_frame_commit_writer(stripe);
    return ok;
}

void GpuMemory::commit_frame_arena_spans_lockfree(const FrameArenaSpan* spans, size_t count,
                                                  uint64_t caller_pc) noexcept {
    if (!spans || !count || !impl_)
        return;
    Impl& m = *impl_;
    if (!m.frame_suffix_dst_base.load(std::memory_order_acquire) || !m.frame_suffix_lo.load(std::memory_order_acquire))
        return;

    const uint32_t stripe = m.enter_frame_commit_writer();
    uint8_t* const suffix_dst2 = m.frame_suffix_dst_base.load(std::memory_order_seq_cst);
    const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
    if (!suffix_dst2 || !slo2 || slo2 >= shi2) {
        m.leave_frame_commit_writer(stripe);
        return;
    }

    TL_ZONE_V(z, memory, "frame_arena.commit_batch", none);
    z.set_arg(caller_pc);

    const bool chk = m.frame_suffix_check_enabled.load(std::memory_order_relaxed);
    const bool watch_on = m.mem_watch_count.load(std::memory_order_relaxed) != 0u;
    bool entered_chk = false;
    uint64_t suffix_bytes = 0;

    for (size_t i = 0; i < count; ++i) {
        const uint64_t va = spans[i].va;
        const uint64_t bytes = spans[i].bytes;
        if (!va || !bytes)
            continue;
        const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
        const uint64_t olo = std::max(va, slo2);
        const uint64_t ohi = std::min(end, shi2);
        if (olo >= ohi)
            continue;
        const uint64_t len = ohi - olo;
        if (__builtin_expect(chk, 0)) {
            if (!entered_chk) {
                m.frame_suffix_active_commits.fetch_add(1, std::memory_order_seq_cst);
                entered_chk = true;
            }
            m.check_frame_arena_fixed_hazard_in_writer(olo, len, caller_pc);
        }
        std::memcpy(suffix_dst2 + (olo - slo2), reinterpret_cast<const uint8_t*>(olo), len);
        if (__builtin_expect(watch_on, 0)) {
            m.emit_mem_watch_hit_impl(MemWatchKind::Commit, olo, len, -1, 0, 0, "frame_batch", nullptr, caller_pc,
                                      reinterpret_cast<const void*>(olo), false);
        }
        suffix_bytes += len;
    }

    if (suffix_bytes) {
        wc_sfence();
        if (__builtin_expect(entered_chk, 0)) {
            for (size_t i = 0; i < count; ++i) {
                const uint64_t va = spans[i].va;
                const uint64_t bytes = spans[i].bytes;
                if (!va || !bytes)
                    continue;
                const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
                const uint64_t olo = std::max(va, slo2);
                const uint64_t ohi = std::min(end, shi2);
                if (olo < ohi)
                    m.mark_sub390_slots_published(olo, ohi);
            }
            m.frame_suffix_commit_seq.fetch_add(1, std::memory_order_release);
            m.frame_suffix_active_commits.fetch_sub(1, std::memory_order_seq_cst);
        }
        m.add_frame_commit_suffix_stats(stripe, suffix_bytes);
    } else if (__builtin_expect(entered_chk, 0)) {
        m.frame_suffix_active_commits.fetch_sub(1, std::memory_order_seq_cst);
    }
    m.leave_frame_commit_writer(stripe);
}

bool GpuMemory::Impl::apply_frame_arena_suffix_locked(uint64_t suffix_va, bool from_live_vram) {
    if (!ae_placed || (!ae_placed->twin_map && !ae_placed->is_unified_import && !ae_placed->direct_suffix_wb_va) ||
        !ae_regions[4] || ae_regions[4]->dead)
        return false;
    RegionState* re = ae_regions[4];
    const uint64_t e_lo = re->base;
    const uint64_t e_hi = re->base + re->size;
    const bool is_direct_wb_suffix = (ae_placed->direct_suffix_wb_va != 0);
    uint64_t suffix_size = 0;
    uint64_t suffix_hi = e_hi;
    if (is_direct_wb_suffix) {
        if (suffix_va != ae_placed->direct_suffix_wb_va || !ae_placed->direct_suffix_wb_size)
            return false;
        suffix_size = ae_placed->direct_suffix_wb_size;
        suffix_hi = suffix_va + suffix_size;
    } else {
        if ((suffix_va & (kSub - 1)) != 0 || suffix_va < e_lo || suffix_va >= e_hi)
            return false;
        suffix_size = e_hi - suffix_va;
    }
    if (ae_placed->suffix_rings_carved)
        return ae_placed->commit_suffix_va == suffix_va;
    if (is_direct_wb_suffix) {
        // Direct Live ReBAR separate WB Range E suffix buffer: Pool 1 remains in live WC BAR1, while Pool 2+ /
        // Sub390 live in WB CPU RAM `[suffix_va, suffix_hi)` and stream dirty spans into live WC BAR1 via the
        // lock-free suffix commit path. Dekker-drain any in-flight boot commits before publishing wait-free rings.
        ae_placed->commit_suffix_va = suffix_va;
        ae_placed->commit_suffix_size = suffix_size;
        frame_suffix_ring_count.store(0, std::memory_order_seq_cst);
        drain_frame_commit_writers();
    } else if (!ae_placed->is_unified_import) {
        if (from_live_vram)
            copy_back_placed_locked(re, ae_placed, suffix_va, e_hi);
        remap_memfd_range(re, suffix_va, e_hi);
        if (guard::installed())
            guard::forget_pages(suffix_va, suffix_size / kSub);
        unmark_placed_frames_locked(re, ae_placed, suffix_va, e_hi);
        if (!from_live_vram) {
            std::memcpy(ae_placed->twin_map + (suffix_va - ae_placed->va), reinterpret_cast<const void*>(suffix_va),
                        suffix_size);
            wc_sfence();
        }
        ae_placed->commit_suffix_va = suffix_va;
        ae_placed->commit_suffix_size = suffix_size;
    } else {
        ae_placed->commit_suffix_va = suffix_va;
        ae_placed->commit_suffix_size = suffix_size;
    }
    ae_placed->suffix_rings_carved = true;
    const uint32_t rc = std::min<uint32_t>(pending_frame_ring_count, static_cast<uint32_t>(kMaxFrameSuffixRings));
    for (uint32_t i = 0; i < rc; ++i)
        frame_suffix_rings[i] = pending_frame_rings[i];
    frame_suffix_ring_count.store(rc, std::memory_order_release);
    if (frame_suffix_check_enabled.load(std::memory_order_acquire))
        sync_frame_check_rings_locked();
    if (is_direct_wb_suffix) {
        uint8_t* const suffix_dst = reinterpret_cast<uint8_t*>(ae_placed->va) + ae_placed->direct_suffix_ae_offset;
        frame_suffix_dst_base.store(suffix_dst, std::memory_order_release);
        frame_suffix_hi.store(suffix_hi, std::memory_order_relaxed);
        frame_suffix_lo.store(suffix_va, std::memory_order_seq_cst);
        if (ae_placed->device_address) {
            const uint64_t dlo = ae_placed->device_address + ae_placed->direct_suffix_ae_offset;
            frame_suffix_dev_hi.store(dlo + suffix_size, std::memory_order_relaxed);
            frame_suffix_dev_lo.store(dlo, std::memory_order_release);
        }
    } else {
        if (!ae_placed->is_unified_import && ae_placed->twin_map && suffix_va >= ae_placed->va) {
            frame_suffix_dst_base.store(ae_placed->twin_map + (suffix_va - ae_placed->va), std::memory_order_release);
        }
        frame_suffix_hi.store(e_hi, std::memory_order_relaxed);
        frame_suffix_lo.store(suffix_va, std::memory_order_seq_cst);
        if (ae_placed->device_address && suffix_va >= ae_placed->va) {
            const uint64_t dlo = ae_placed->device_address + (suffix_va - ae_placed->va);
            frame_suffix_dev_hi.store(dlo + suffix_size, std::memory_order_relaxed);
            frame_suffix_dev_lo.store(dlo, std::memory_order_release);
        }
    }
    notify_frame_arena_changed();
    // Range E FrameArena suffix uses its own explicit lock-free commit contract (Sub390 ring slots share 4 KiB
    // pages with CPU-side retirement bookkeeping); keep it disarmed under --checking to avoid false positives.
    if (opt.write_guard && guard::installed())
        disarm_guard_range_locked(suffix_va, suffix_size);
    const uint64_t pool1_hi = is_direct_wb_suffix ? (e_hi - suffix_size) : suffix_va;
    DIAG_ALWAYS(mem_frame_arena_layout,
                "region=range_e_suffix va=%#llx end=%#llx mib=%llu mode=%s pool1_lo=%#llx pool1_hi=%#llx",
                static_cast<unsigned long long>(suffix_va), static_cast<unsigned long long>(suffix_hi),
                static_cast<unsigned long long>(suffix_size >> 20),
                is_direct_wb_suffix ? "direct_wb_rebar"
                                    : (ae_placed->is_unified_import ? "unified_import" : "memfd_twin"),
                static_cast<unsigned long long>(e_lo), static_cast<unsigned long long>(pool1_hi));
    return true;
}

bool GpuMemory::allocate_direct_frame_arena_suffix(uint64_t range_e_base, uint64_t p2_offset_in_range_e,
                                                   uint64_t& out_wb_va, uint64_t& out_suffix_size) {
    out_wb_va = 0;
    out_suffix_size = 0;
    if (!impl_)
        return false;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    if (!m.ae_placed || !m.ae_placed->host_placed || !m.ae_placed->mapped || m.ae_placed->twin_map ||
        m.ae_placed->is_unified_import || !m.ae_regions[4] || m.ae_regions[4]->dead)
        return false;
    RegionState* re = m.ae_regions[4];
    if (range_e_base != re->base || (p2_offset_in_range_e & (kSub - 1)) != 0 || p2_offset_in_range_e >= re->size)
        return false;
    if (re->base < m.ae_placed->va || re->base - m.ae_placed->va + re->size > m.ae_placed->size)
        return false;
    const uint64_t suffix_size = re->size - p2_offset_in_range_e;
    const uint64_t ae_off = (re->base - m.ae_placed->va) + p2_offset_in_range_e;
    if (m.ae_placed->direct_suffix_wb_va != 0) {
        if (m.ae_placed->direct_suffix_ae_offset == ae_off && m.ae_placed->direct_suffix_wb_size == suffix_size) {
            out_wb_va = m.ae_placed->direct_suffix_wb_va;
            out_suffix_size = m.ae_placed->direct_suffix_wb_size;
            return true;
        }
        return false;
    }
    void* wb = os::map_zeroed(suffix_size);
    if (!wb)
        return false;
    const uint64_t wb_va = reinterpret_cast<uint64_t>(wb);
    m.ae_placed->direct_suffix_wb_va = wb_va;
    m.ae_placed->direct_suffix_wb_size = suffix_size;
    m.ae_placed->direct_suffix_ae_offset = ae_off;
    m.ae_placed->commit_suffix_va = wb_va;
    m.ae_placed->commit_suffix_size = suffix_size;
    const uint64_t dev_addr = m.ae_placed->device_address ? (m.ae_placed->device_address + ae_off) : 0;
    {
        StorageObject obj{};
        obj.guest_va = wb_va;
        obj.bytes = suffix_size;
        obj.buffer = m.ae_placed->buffer;
        obj.buffer_offset = ae_off;
        obj.device_address = dev_addr;
        obj.storage_class = StorageClass::Committed;
        obj.kind = StorageKind::FrameArena;
        obj.row = Row::Shared;
        m.directory.upsert_frame_entry(obj);
    }
    uint8_t* const suffix_dst = reinterpret_cast<uint8_t*>(m.ae_placed->va) + ae_off;
    m.frame_suffix_dst_base.store(suffix_dst, std::memory_order_release);
    m.frame_suffix_hi.store(wb_va + suffix_size, std::memory_order_relaxed);
    m.frame_suffix_lo.store(wb_va, std::memory_order_seq_cst);
    if (dev_addr) {
        m.frame_suffix_dev_hi.store(dev_addr + suffix_size, std::memory_order_relaxed);
        m.frame_suffix_dev_lo.store(dev_addr, std::memory_order_release);
    }
    m.notify_frame_arena_changed();
    out_wb_va = wb_va;
    out_suffix_size = suffix_size;
    DIAG_ALWAYS(mem_frame_arena_layout,
                "region=range_e_direct_suffix va=%#llx end=%#llx mib=%llu ae_off=%#llx dev=%#llx",
                static_cast<unsigned long long>(wb_va), static_cast<unsigned long long>(wb_va + suffix_size),
                static_cast<unsigned long long>(suffix_size >> 20), static_cast<unsigned long long>(ae_off),
                static_cast<unsigned long long>(dev_addr));
    return true;
}

bool GpuMemory::carve_ae_tier3_suffix(uint64_t suffix_va, const Tier3SuffixRing* wait_free_rings,
                                      size_t wait_free_ring_count) {
    if (!suffix_va || (suffix_va & (kSub - 1)) != 0)
        return false;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    m.pending_frame_suffix_va = suffix_va;
    const uint32_t rc = wait_free_rings
                            ? static_cast<uint32_t>(std::min<size_t>(wait_free_ring_count, Impl::kMaxFrameSuffixRings))
                            : 0u;
    for (uint32_t i = 0; i < rc; ++i)
        m.pending_frame_rings[i] = wait_free_rings[i];
    m.pending_frame_ring_count = rc;
    return m.apply_frame_arena_suffix_locked(suffix_va, /*from_live_vram=*/true);
}

} // namespace host::gfx::memory
