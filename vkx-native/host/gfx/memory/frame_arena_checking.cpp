// Checking-mode FrameArena Range E suffix verification:
//  - Periodic rotating Sub390 live-slot parity sweep (catching unhooked writes read indirectly via the 174 MiB C+D+E
//    raw buffer `t20`, while skipping retired intrusive freelist slots, concurrent commits, and in-progress
//    allocations between used-bit set and publish).
//  - Non-ring `<= 64 KiB` Range E suffix fixed-region write-hazard detection:
//      * Subtracts wait-free ring and COW Sub390 intervals from mixed spans so fixed portions stay tracked.
//      * Resolves and pins slots atomically under `frame_suffix_fixed_reader_mu` at Execute so table indices can
//        never recycle between recording and Execute.
//      * Reserves bit 63 for a conservative overflow envelope if all 63 exact slots are simultaneously live.
// Inert (single relaxed atomic check) when `--checking` is off.

#include "diag/diag.h"
#include "gfx/memory/gpu_memory_internal.h"
#include "os/thread.h"
#include "os/vm.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace host::gfx::memory {

namespace {

constexpr size_t kSub390SweepChunkBytes = 256u;
constexpr size_t kSub390SweepMaxBytesPerCall = 32u << 10; // keep WC BAR1 read latency bounded per sweep
constexpr uint32_t kSub390SweepMaxMismatchesPerCall = 16u;
// Cap fixed-region hazard tracking at 64 KiB per remaining non-ring sub-span so whole-pool free-list / COW container
// V#s (e.g. the 11 MiB `g_GfxRangeDePools` fragment-record arena allocated by `gfxRangeE_AllocateFragmentRecords`
// 0x141f95ff0 via `atPool_AllocateFreeNode`) are not treated as single monolithic fixed regions.
constexpr uint64_t kMaxFrameSuffixFixedSpanBytes = 64u << 10;

inline void atomic_max_u64(std::atomic<uint64_t>& cell, uint64_t val) noexcept {
    uint64_t cur = cell.load(std::memory_order_relaxed);
    while (cur < val && !cell.compare_exchange_weak(cur, val, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

inline void atomic_min_u64(std::atomic<uint64_t>& cell, uint64_t val) noexcept {
    uint64_t cur = cell.load(std::memory_order_relaxed);
    while (cur > val && !cell.compare_exchange_weak(cur, val, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

inline uint64_t fnv1a_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Subtract all wait-free rings and Sub390 COW regions from `[lo, hi)`, appending the remaining fixed sub-spans to
// `out`. Caller must hold `frame_commit_writers` (or `state_mu`).
void subtract_excluded_fixed_intervals(const GpuMemory::Impl& m, uint64_t lo, uint64_t hi,
                                       std::vector<FrameFixedSpan>& out) noexcept {
    if (lo >= hi)
        return;
    FrameFixedSpan excl[GpuMemory::Impl::kMaxFrameSuffixRings + 1 + GpuMemory::Impl::kMaxSub390PrimaryPools];
    size_t nex = 0;

    const uint32_t rc = std::min<uint32_t>(m.frame_suffix_ring_count.load(std::memory_order_acquire),
                                           static_cast<uint32_t>(GpuMemory::Impl::kMaxFrameSuffixRings));
    for (uint32_t r = 0; r < rc; ++r) {
        const Tier3SuffixRing& ring = m.frame_suffix_rings[r];
        if (!ring.stride || !ring.count)
            continue;
        const uint64_t r_end = ring.base + ring.stride * ring.count;
        if (lo < r_end && hi > ring.base)
            excl[nex++] = {ring.base, r_end};
    }

    const uint64_t s_lo = m.frame_sub390_check_lo.load(std::memory_order_acquire);
    const uint64_t s_hi = s_lo ? m.frame_sub390_check_hi.load(std::memory_order_relaxed) : 0;
    if (s_lo < s_hi && lo < s_hi && hi > s_lo)
        excl[nex++] = {s_lo, s_hi};

    const uint32_t pc = std::min<uint32_t>(m.frame_sub390_pool_count.load(std::memory_order_acquire),
                                           static_cast<uint32_t>(GpuMemory::Impl::kMaxSub390PrimaryPools));
    for (uint32_t pi = 0; pi < pc; ++pi) {
        const Sub390PrimaryPoolDesc& p = m.frame_sub390_pools[pi];
        const uint64_t p_bytes = uint64_t(p.element_size) * uint64_t(p.element_count);
        if (p.slot_base && p_bytes && lo < p.slot_base + p_bytes && hi > p.slot_base)
            excl[nex++] = {p.slot_base, p.slot_base + p_bytes};
    }

    auto emit_fixed = [&](uint64_t a, uint64_t b) noexcept {
        if (a < b && (b - a) <= kMaxFrameSuffixFixedSpanBytes)
            out.push_back({a, b});
    };

    if (nex == 0) {
        emit_fixed(lo, hi);
        return;
    }
    std::sort(excl, excl + nex, [](const FrameFixedSpan& a, const FrameFixedSpan& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    uint64_t cur = lo;
    for (size_t i = 0; i < nex && cur < hi; ++i) {
        if (excl[i].hi <= cur)
            continue;
        if (excl[i].lo > cur)
            emit_fixed(cur, std::min(excl[i].lo, hi));
        if (excl[i].hi > cur)
            cur = excl[i].hi;
    }
    if (cur < hi)
        emit_fixed(cur, hi);
}

// Active-commit + monotonic-seq Dekker snapshot for one <= 256 B chunk of a live Sub390 primary slot:
// immune to arbitrary N concurrent direct/synced commits. Returns -1 on concurrent commit/write/retire,
// 0 on exact byte parity, or 1 on candidate mismatch.
inline int read_sub390_chunk_dekker(const std::atomic<uint32_t>& active_commits,
                                    const std::atomic<uint64_t>& commit_seq, const uint8_t* guest_ptr,
                                    const uint8_t* twin_ptr, size_t n, const uint8_t* live_flag, uint8_t* guest_pre,
                                    uint8_t* twin_snap, uint8_t* guest_post) noexcept {
    const uint64_t seq0 = commit_seq.load(std::memory_order_acquire);
    if (active_commits.load(std::memory_order_seq_cst) != 0u)
        return -1;
    if ((__atomic_load_n(live_flag, __ATOMIC_ACQUIRE) & 1u) == 0u)
        return -1;
    std::memcpy(guest_pre, guest_ptr, n);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    std::memcpy(twin_snap, twin_ptr, n);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    std::memcpy(guest_post, guest_ptr, n);
    if ((__atomic_load_n(live_flag, __ATOMIC_ACQUIRE) & 1u) == 0u)
        return -1;
    if (active_commits.load(std::memory_order_seq_cst) != 0u || commit_seq.load(std::memory_order_acquire) != seq0)
        return -1;
    if (std::memcmp(guest_pre, guest_post, n) != 0)
        return -1;
    return (std::memcmp(guest_pre, twin_snap, n) == 0) ? 0 : 1;
}

inline bool is_sub390_slot_published(const GpuMemory::Impl& m, uint32_t pool, uint32_t slot) noexcept {
    if (!m.frame_sub390_slot_published || pool >= GpuMemory::Impl::kMaxSub390PrimaryPools)
        return true; // fallback if no bitset
    const uint32_t idx = m.frame_sub390_pool_bit_off[pool] + slot;
    const uint32_t w = idx >> 6;
    if (w >= m.frame_sub390_slot_published_words)
        return true;
    return (m.frame_sub390_slot_published[w].load(std::memory_order_acquire) & (1ull << (idx & 63u))) != 0ull;
}

inline void clear_sub390_slot_published(GpuMemory::Impl& m, uint32_t pool, uint32_t slot) noexcept {
    if (!m.frame_sub390_slot_published || pool >= GpuMemory::Impl::kMaxSub390PrimaryPools)
        return;
    const uint32_t idx = m.frame_sub390_pool_bit_off[pool] + slot;
    const uint32_t w = idx >> 6;
    if (w < m.frame_sub390_slot_published_words)
        m.frame_sub390_slot_published[w].fetch_and(~(1ull << (idx & 63u)), std::memory_order_release);
}

// Allocate or reuse an exact fixed-reader slot [0..62] under `frame_suffix_fixed_reader_mu`, or fold into
// bit 63 (`kFrameSuffixFixedOverflowBit`) if all 63 exact slots are live. `protect_mask` names bits already
// resolved within the same batch before their `pending` or `reader_serial` fields are stamped.
uint64_t resolve_fixed_slot_locked(GpuMemory::Impl& m, uint64_t lo, uint64_t hi, uint64_t protect_mask) noexcept
    HOST_REQUIRES(m.frame_suffix_fixed_reader_mu) {
    const uint32_t cur_count =
        std::min<uint32_t>(m.frame_suffix_fixed_reader_count.load(std::memory_order_relaxed),
                           static_cast<uint32_t>(GpuMemory::Impl::kMaxFrameSuffixFixedExactSlots));
    uint32_t free_idx = UINT32_MAX;
    for (uint32_t i = 0; i < cur_count; ++i) {
        const uint64_t r_lo = m.frame_suffix_fixed_readers[i].lo.load(std::memory_order_relaxed);
        const uint64_t r_hi = m.frame_suffix_fixed_readers[i].hi.load(std::memory_order_relaxed);
        if (r_lo == lo && r_hi == hi)
            return 1ull << i;
        if (r_lo == 0 && free_idx == UINT32_MAX)
            free_idx = i;
    }
    if (free_idx == UINT32_MAX && cur_count < GpuMemory::Impl::kMaxFrameSuffixFixedExactSlots)
        free_idx = cur_count;

    // If all 63 exact slots are populated, reclaim a completed (pending == 0 and all GPU queues past reader_serial)
    // slot round-robin; never evict an actively pending, in-flight, or in-batch protected reader.
    if (free_idx == UINT32_MAX) {
        const uint32_t nq = std::min<uint32_t>(m.frame_suffix_reader_sem_count.load(std::memory_order_acquire),
                                               static_cast<uint32_t>(GpuMemory::Impl::kMaxFrameSuffixCheckQueues));
        for (uint32_t step = 0; step < GpuMemory::Impl::kMaxFrameSuffixFixedExactSlots; ++step) {
            const uint32_t idx = (m.frame_suffix_fixed_reader_cursor + step) %
                                 static_cast<uint32_t>(GpuMemory::Impl::kMaxFrameSuffixFixedExactSlots);
            if ((protect_mask & (1ull << idx)) != 0ull)
                continue;
            auto& slot = m.frame_suffix_fixed_readers[idx];
            if (slot.pending.load(std::memory_order_acquire) != 0u)
                continue;
            bool retired = true;
            for (uint32_t q = 0; q < GpuMemory::Impl::kMaxFrameSuffixCheckQueues; ++q) {
                const uint64_t need = slot.reader_serial[q].load(std::memory_order_acquire);
                if (!need)
                    continue;
                if (q >= nq) {
                    retired = false;
                    break;
                }
                if (need <= m.frame_suffix_fixed_completed_cache[q].load(std::memory_order_acquire))
                    continue;
                VkSemaphore sem = m.frame_suffix_reader_sems[q].load(std::memory_order_acquire);
                uint64_t completed = 0;
                if (m.ctx.device && sem != VK_NULL_HANDLE &&
                    vkGetSemaphoreCounterValue(m.ctx.device, sem, &completed) == VK_SUCCESS) {
                    atomic_max_u64(m.frame_suffix_fixed_completed_cache[q], completed);
                    if (completed >= need)
                        continue;
                }
                retired = false;
                break;
            }
            if (retired) {
                free_idx = idx;
                m.frame_suffix_fixed_reader_cursor =
                    (idx + 1u) % static_cast<uint32_t>(GpuMemory::Impl::kMaxFrameSuffixFixedExactSlots);
                break;
            }
        }
    }
    if (free_idx == UINT32_MAX) {
        // All 63 exact slots are actively pinned/in-flight: fold into the conservative overflow envelope (bit 63) so
        // table saturation NEVER silently drops live coverage. First reset the envelope if all prior overflow pins and
        // GPU serials have retired so stale spans from an earlier burst do not trigger later false positives.
        if ((protect_mask & GpuMemory::Impl::kFrameSuffixFixedOverflowBit) == 0ull &&
            m.frame_suffix_fixed_overflow_pending.load(std::memory_order_acquire) == 0u) {
            const uint32_t nq = std::min<uint32_t>(m.frame_suffix_reader_sem_count.load(std::memory_order_acquire),
                                                   static_cast<uint32_t>(GpuMemory::Impl::kMaxFrameSuffixCheckQueues));
            bool ov_retired = true;
            for (uint32_t q = 0; q < GpuMemory::Impl::kMaxFrameSuffixCheckQueues; ++q) {
                const uint64_t need = m.frame_suffix_fixed_overflow_serial[q].load(std::memory_order_acquire);
                if (!need)
                    continue;
                if (q >= nq) {
                    ov_retired = false;
                    break;
                }
                if (need <= m.frame_suffix_fixed_completed_cache[q].load(std::memory_order_acquire))
                    continue;
                VkSemaphore sem = m.frame_suffix_reader_sems[q].load(std::memory_order_acquire);
                uint64_t completed = 0;
                if (m.ctx.device && sem != VK_NULL_HANDLE &&
                    vkGetSemaphoreCounterValue(m.ctx.device, sem, &completed) == VK_SUCCESS) {
                    atomic_max_u64(m.frame_suffix_fixed_completed_cache[q], completed);
                    if (completed >= need)
                        continue;
                }
                ov_retired = false;
                break;
            }
            if (ov_retired) {
                m.frame_suffix_fixed_overflow_lo.store(UINT64_MAX, std::memory_order_relaxed);
                m.frame_suffix_fixed_overflow_hi.store(0, std::memory_order_relaxed);
                for (uint32_t q = 0; q < GpuMemory::Impl::kMaxFrameSuffixCheckQueues; ++q)
                    m.frame_suffix_fixed_overflow_serial[q].store(0, std::memory_order_relaxed);
            }
        }
        atomic_min_u64(m.frame_suffix_fixed_overflow_lo, lo);
        atomic_max_u64(m.frame_suffix_fixed_overflow_hi, hi);
        return GpuMemory::Impl::kFrameSuffixFixedOverflowBit;
    }

    auto& slot = m.frame_suffix_fixed_readers[free_idx];
    slot.seq.fetch_add(1, std::memory_order_release);
    slot.lo.store(lo, std::memory_order_relaxed);
    slot.hi.store(hi, std::memory_order_relaxed);
    for (size_t q = 0; q < GpuMemory::Impl::kMaxFrameSuffixCheckQueues; ++q)
        slot.reader_serial[q].store(0, std::memory_order_relaxed);
    slot.seq.fetch_add(1, std::memory_order_release);
    if (free_idx >= cur_count)
        m.frame_suffix_fixed_reader_count.store(free_idx + 1u, std::memory_order_release);
    return 1ull << free_idx;
}

} // namespace

void GpuMemory::Impl::clear_frame_arena_checking_locked() noexcept {
    frame_sub390_sweep_pool_cursor.store(0, std::memory_order_relaxed);
    frame_sub390_sweep_slot_cursor.store(0, std::memory_order_relaxed);
    for (auto& pm : frame_sub390_pending_mm)
        pm = {};
    host::os::CheckedLockGuard flk(frame_suffix_fixed_reader_mu);
    frame_suffix_fixed_reader_count.store(0, std::memory_order_seq_cst);
    frame_suffix_fixed_reader_cursor = 0;
    frame_suffix_fixed_overflow_pending.store(0, std::memory_order_relaxed);
    frame_suffix_fixed_overflow_lo.store(UINT64_MAX, std::memory_order_relaxed);
    frame_suffix_fixed_overflow_hi.store(0, std::memory_order_relaxed);
    for (size_t q = 0; q < kMaxFrameSuffixCheckQueues; ++q)
        frame_suffix_fixed_overflow_serial[q].store(0, std::memory_order_relaxed);
    for (size_t i = 0; i < kMaxFrameSuffixFixedExactSlots; ++i) {
        auto& slot = frame_suffix_fixed_readers[i];
        slot.seq.fetch_add(1, std::memory_order_release);
        slot.lo.store(0, std::memory_order_relaxed);
        slot.hi.store(0, std::memory_order_relaxed);
        slot.pending.store(0, std::memory_order_relaxed);
        for (size_t q = 0; q < kMaxFrameSuffixCheckQueues; ++q)
            slot.reader_serial[q].store(0, std::memory_order_relaxed);
        slot.seq.fetch_add(1, std::memory_order_release);
    }
    for (size_t q = 0; q < kMaxFrameSuffixCheckQueues; ++q)
        frame_suffix_fixed_completed_cache[q].store(0, std::memory_order_relaxed);
}

void GpuMemory::Impl::reset_frame_arena_fixed_reader_serials_locked() noexcept {
    for (size_t i = 0; i < kMaxFrameSuffixFixedExactSlots; ++i) {
        for (size_t q = 0; q < kMaxFrameSuffixCheckQueues; ++q)
            frame_suffix_fixed_readers[i].reader_serial[q].store(0, std::memory_order_relaxed);
    }
    for (size_t q = 0; q < kMaxFrameSuffixCheckQueues; ++q) {
        frame_suffix_fixed_overflow_serial[q].store(0, std::memory_order_relaxed);
        frame_suffix_fixed_completed_cache[q].store(0, std::memory_order_relaxed);
    }
}

void GpuMemory::sweep_frame_arena_sub390_parity(uint32_t max_slots_per_sweep) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !max_slots_per_sweep)
        return;
    if (!m.frame_sub390_pool_count.load(std::memory_order_acquire) ||
        !m.frame_suffix_dst_base.load(std::memory_order_acquire))
        return;
    if (m.frame_sub390_sweep_active.exchange(true, std::memory_order_acq_rel))
        return;

    const uint64_t this_epoch = ++m.frame_sub390_sweep_epoch;

    const uint32_t stripe = m.enter_frame_commit_writer();
    const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
    uint8_t* suffix_dst2 = m.frame_suffix_dst_base.load(std::memory_order_seq_cst);
    const uint32_t pc = std::min<uint32_t>(m.frame_sub390_pool_count.load(std::memory_order_seq_cst),
                                           static_cast<uint32_t>(Impl::kMaxSub390PrimaryPools));

    if (suffix_dst2 && slo2 && slo2 < shi2 && pc > 0) {
        uint64_t total_slots = 0;
        for (uint32_t pi = 0; pi < pc; ++pi)
            total_slots += m.frame_sub390_pools[pi].element_count;

        if (total_slots > 0) {
            uint32_t cur_pool = m.frame_sub390_sweep_pool_cursor.load(std::memory_order_relaxed);
            uint32_t cur_slot = m.frame_sub390_sweep_slot_cursor.load(std::memory_order_relaxed);
            if (cur_pool >= pc) {
                cur_pool = 0;
                cur_slot = 0;
            }

            uint32_t live_checked = 0;
            size_t bytes_checked = 0;
            uint64_t scanned_slots = 0;
            uint32_t sweep_mismatches = 0;

            alignas(32) uint8_t guest_pre[kSub390SweepChunkBytes]{};
            alignas(32) uint8_t twin_snap[kSub390SweepChunkBytes]{};
            alignas(32) uint8_t guest_post[kSub390SweepChunkBytes]{};
            alignas(32) uint8_t first_guest[kSub390SweepChunkBytes]{};

            auto can_continue = [&]() noexcept -> bool {
                return live_checked < max_slots_per_sweep && scanned_slots < total_slots &&
                       (live_checked == 0 || bytes_checked < kSub390SweepMaxBytesPerCall) &&
                       sweep_mismatches < kSub390SweepMaxMismatchesPerCall;
            };

            auto clear_pending_mm = [&](uint32_t pool, uint32_t slot) noexcept {
                for (auto& pm : m.frame_sub390_pending_mm) {
                    if (pm.pool == pool && pm.slot == slot)
                        pm = {};
                }
            };

            // Confirm an unseen (never-published) slot across a second sweep call so a producer thread paused
            // between `gfxSub390_AllocatePrimarySlot` (`used_flags[s] |= 1` at 0x144f3f9fd) and
            // `memory.sub390_commit` (0x144f3f640) never false-positives, while a genuinely unhooked brand-new
            // slot is still caught on the next sweep.
            auto confirm_unseen_across_sweeps = [&](uint32_t pool, uint32_t slot, uint64_t hash) noexcept -> bool {
                size_t free_idx = Impl::kMaxSub390PendingMismatches;
                for (size_t i = 0; i < Impl::kMaxSub390PendingMismatches; ++i) {
                    auto& pm = m.frame_sub390_pending_mm[i];
                    if (pm.pool == pool && pm.slot == slot) {
                        if (pm.sweep_epoch < this_epoch && pm.hash == hash) {
                            pm = {};
                            return true;
                        }
                        pm.hash = hash;
                        pm.sweep_epoch = this_epoch;
                        return false;
                    }
                    if (pm.pool == UINT32_MAX && free_idx == Impl::kMaxSub390PendingMismatches)
                        free_idx = i;
                }
                if (free_idx == Impl::kMaxSub390PendingMismatches)
                    free_idx = this_epoch % Impl::kMaxSub390PendingMismatches;
                m.frame_sub390_pending_mm[free_idx] = {pool, slot, hash, this_epoch};
                return false;
            };

            while (can_continue()) {
                const Sub390PrimaryPoolDesc& p = m.frame_sub390_pools[cur_pool];
                if (!p.slot_base || !p.element_size || !p.element_count || !p.used_flags ||
                    cur_slot >= p.element_count) {
                    cur_pool = (cur_pool + 1u) % pc;
                    cur_slot = 0;
                    continue;
                }

                while (cur_slot < p.element_count && can_continue()) {
                    const uint32_t s = cur_slot++;
                    ++scanned_slots;
                    // Retired primary slots hold intrusive next-free links written by gfxSub390_RetireFrameSlots
                    // (0x145244d50) outside publish hooks: inspect live slots (`used_flags[s] & 1`) only.
                    if ((__atomic_load_n(&p.used_flags[s], __ATOMIC_ACQUIRE) & 1u) == 0u) {
                        clear_sub390_slot_published(m, cur_pool, s);
                        clear_pending_mm(cur_pool, s);
                        continue;
                    }

                    const uint64_t slot_va = p.slot_base + uint64_t(s) * uint64_t(p.element_size);
                    const uint64_t slot_end = slot_va + uint64_t(p.element_size);
                    if (slot_va < slo2 || slot_end > shi2)
                        continue;

                    const bool seen_published = is_sub390_slot_published(m, cur_pool, s);
                    bool aborted = false;
                    bool matched_all = true;
                    for (size_t off = 0; off < p.element_size; off += kSub390SweepChunkBytes) {
                        const size_t n = std::min<size_t>(kSub390SweepChunkBytes, size_t(p.element_size) - off);
                        const uint8_t* guest_ptr = reinterpret_cast<const uint8_t*>(slot_va + off);
                        const uint8_t* twin_ptr = suffix_dst2 + (slot_va + off - slo2);

                        int res = read_sub390_chunk_dekker(m.frame_suffix_active_commits, m.frame_suffix_commit_seq,
                                                           guest_ptr, twin_ptr, n, &p.used_flags[s], guest_pre,
                                                           twin_snap, guest_post);
                        bytes_checked += n;
                        if (res < 0) {
                            aborted = true;
                            break;
                        }
                        if (__builtin_expect(res == 0, 1))
                            continue;

                        // Candidate mismatch: re-confirm across yields so concurrent commits resolve cleanly.
                        std::memcpy(first_guest, guest_pre, n);
                        bool confirmed = true;
                        for (int attempt = 0; attempt < 3; ++attempt) {
                            std::atomic_thread_fence(std::memory_order_seq_cst);
                            os::yield_thread();
                            res = read_sub390_chunk_dekker(m.frame_suffix_active_commits, m.frame_suffix_commit_seq,
                                                           guest_ptr, twin_ptr, n, &p.used_flags[s], guest_pre,
                                                           twin_snap, guest_post);
                            if (res <= 0 || std::memcmp(first_guest, guest_pre, n) != 0) {
                                confirmed = false;
                                break;
                            }
                        }
                        if (!confirmed) {
                            aborted = true;
                            break;
                        }

                        size_t diff_off = 0;
                        for (; diff_off < n; ++diff_off) {
                            if (guest_pre[diff_off] != twin_snap[diff_off])
                                break;
                        }
                        if (diff_off >= n)
                            continue;

                        // If this slot has never been published since allocation, wait for a second sweep to
                        // confirm it is not simply a producer paused between used_flags|=1 and memory.sub390_commit.
                        if (!seen_published && !is_sub390_slot_published(m, cur_pool, s)) {
                            const uint64_t h = fnv1a_bytes(guest_pre, n);
                            if (!confirm_unseen_across_sweeps(cur_pool, s, h)) {
                                aborted = true;
                                break;
                            }
                        }

                        matched_all = false;
                        m.frame_sub390_sweep_checks.fetch_add(1, std::memory_order_relaxed);
                        m.frame_sub390_sweep_mismatches.fetch_add(1, std::memory_order_relaxed);
                        ++live_checked;
                        ++sweep_mismatches;
                        char reg_buf[32];
                        std::snprintf(reg_buf, sizeof reg_buf, "sub390_sweep_p%u", cur_pool);
                        DIAG(mem_frame_arena_suffix_mismatch,
                             "region=%s va=0x%llx bytes=%zu off=+0x%zx guest=0x%02x twin=0x%02x op=sub390_sweep",
                             reg_buf, static_cast<unsigned long long>(slot_va), static_cast<size_t>(p.element_size),
                             off + diff_off, static_cast<unsigned>(guest_pre[diff_off]),
                             static_cast<unsigned>(twin_snap[diff_off]));
                        break;
                    }
                    if (!aborted && matched_all) {
                        clear_pending_mm(cur_pool, s);
                        m.frame_sub390_sweep_checks.fetch_add(1, std::memory_order_relaxed);
                        ++live_checked;
                    }
                }

                if (cur_slot >= p.element_count) {
                    cur_pool = (cur_pool + 1u) % pc;
                    cur_slot = 0;
                }
            }

            m.frame_sub390_sweep_pool_cursor.store(cur_pool, std::memory_order_relaxed);
            m.frame_sub390_sweep_slot_cursor.store(cur_slot, std::memory_order_relaxed);
        }
    }

    m.leave_frame_commit_writer(stripe);
    m.frame_sub390_sweep_active.store(false, std::memory_order_release);
}

bool GpuMemory::clip_frame_arena_suffix_fixed_spans(uint64_t va, uint64_t bytes,
                                                    std::vector<FrameFixedSpan>& out) const noexcept {
    const Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !bytes)
        return false;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return false;
    const uint64_t shi = m.frame_suffix_hi.load(std::memory_order_relaxed);
    // Require strict containment inside Range E suffix (excludes whole-C+D+E raw buffer `t20` starting in Range C).
    if (va < slo || va >= shi || bytes > shi - va)
        return false;

    const size_t before = out.size();
    const Impl::FrameCommitWriterGuard writer_guard(m);
    const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
    const uint64_t end = va + bytes;
    if (slo2 && slo2 < shi2 && va >= slo2 && end <= shi2)
        subtract_excluded_fixed_intervals(m, va, end, out);
    return out.size() > before;
}

void GpuMemory::pin_frame_arena_fixed_readers_per_seg_queued(
    const std::vector<std::vector<FrameFixedSpan>>& per_seg_spans, std::vector<uint64_t>& out_seg_masks,
    uint64_t& out_union_mask) noexcept {
    Impl& m = *impl_;
    out_union_mask = 0;
    out_seg_masks.assign(per_seg_spans.size(), 0ull);
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || per_seg_spans.empty())
        return;

    const Impl::FrameCommitWriterGuard writer_guard(m);
    const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
    if (slo2 && slo2 < shi2) {
        std::vector<FrameFixedSpan> clipped;
        host::os::CheckedLockGuard flk(m.frame_suffix_fixed_reader_mu);
        if (m.frame_suffix_lo.load(std::memory_order_acquire) == slo2) {
            for (size_t si = 0; si < per_seg_spans.size(); ++si) {
                uint64_t smask = 0;
                for (const FrameFixedSpan& raw : per_seg_spans[si]) {
                    if (raw.lo < slo2 || raw.hi > shi2 || raw.lo >= raw.hi)
                        continue;
                    clipped.clear();
                    subtract_excluded_fixed_intervals(m, raw.lo, raw.hi, clipped);
                    for (const FrameFixedSpan& sp : clipped)
                        smask |= resolve_fixed_slot_locked(m, sp.lo, sp.hi, out_union_mask | smask);
                }
                out_seg_masks[si] = smask;
                out_union_mask |= smask;
            }
            // Pin EVERY slot bit BEFORE releasing `frame_suffix_fixed_reader_mu` so no slot can be recycled.
            uint64_t rem = out_union_mask;
            while (rem) {
                const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(rem));
                rem &= rem - 1ull;
                if (idx == 63u)
                    m.frame_suffix_fixed_overflow_pending.fetch_add(1, std::memory_order_acq_rel);
                else
                    m.frame_suffix_fixed_readers[idx].pending.fetch_add(1, std::memory_order_acq_rel);
            }
        }
    }
}

void GpuMemory::publish_frame_arena_fixed_readers_submitted(uint64_t release_pending_mask,
                                                            const FrameFixedSpan* admitted_spans, size_t admitted_count,
                                                            uint32_t vk_q, uint64_t vk_serial) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed)) {
        if (release_pending_mask)
            note_frame_arena_fixed_reader_cancelled(release_pending_mask);
        return;
    }
    uint64_t admitted_mask = 0;
    if (admitted_spans && admitted_count > 0) {
        {
            const Impl::FrameCommitWriterGuard writer_guard(m);
            const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
            const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
            if (slo2 && slo2 < shi2) {
                std::vector<FrameFixedSpan> clipped;
                host::os::CheckedLockGuard flk(m.frame_suffix_fixed_reader_mu);
                if (m.frame_suffix_lo.load(std::memory_order_acquire) == slo2) {
                    for (size_t i = 0; i < admitted_count; ++i) {
                        const FrameFixedSpan& raw = admitted_spans[i];
                        if (raw.lo < slo2 || raw.hi > shi2 || raw.lo >= raw.hi)
                            continue;
                        clipped.clear();
                        subtract_excluded_fixed_intervals(m, raw.lo, raw.hi, clipped);
                        for (const FrameFixedSpan& sp : clipped)
                            admitted_mask |=
                                resolve_fixed_slot_locked(m, sp.lo, sp.hi, admitted_mask | release_pending_mask);
                    }
                    // Stamp serials while still holding the lock so newly allocated admitted slots cannot be evicted
                    // before `vk_serial` is visible.
                    if (vk_serial && vk_q < Impl::kMaxFrameSuffixCheckQueues) {
                        uint64_t rem = admitted_mask | release_pending_mask;
                        while (rem) {
                            const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(rem));
                            rem &= rem - 1ull;
                            if (idx == 63u)
                                atomic_max_u64(m.frame_suffix_fixed_overflow_serial[vk_q], vk_serial);
                            else
                                atomic_max_u64(m.frame_suffix_fixed_readers[idx].reader_serial[vk_q], vk_serial);
                        }
                    }
                }
            }
        }
        if (release_pending_mask)
            note_frame_arena_fixed_reader_cancelled(release_pending_mask);
        return;
    }
    note_frame_arena_fixed_reader_submitted(release_pending_mask, 0ull, vk_q, vk_serial);
}

uint64_t GpuMemory::frame_arena_suffix_fixed_reader_bit(uint64_t va, uint64_t bytes) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !bytes)
        return 0ull;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return 0ull;
    const uint64_t shi = m.frame_suffix_hi.load(std::memory_order_relaxed);
    // Require strict containment inside Range E suffix (excludes whole-C+D+E raw buffer `t20` starting in Range C).
    if (va < slo || va >= shi || bytes > shi - va)
        return 0ull;

    std::vector<FrameFixedSpan> clipped;
    uint64_t slo2 = 0;
    {
        const Impl::FrameCommitWriterGuard writer_guard(m);
        slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
        const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
        const uint64_t end = va + bytes;
        if (slo2 && slo2 < shi2 && va >= slo2 && end <= shi2)
            subtract_excluded_fixed_intervals(m, va, end, clipped);
    }
    if (clipped.empty())
        return 0ull;

    host::os::CheckedLockGuard flk(m.frame_suffix_fixed_reader_mu);
    if (m.frame_suffix_lo.load(std::memory_order_acquire) != slo2)
        return 0ull;
    uint64_t mask = 0;
    for (const FrameFixedSpan& sp : clipped)
        mask |= resolve_fixed_slot_locked(m, sp.lo, sp.hi, mask);
    return mask;
}

void GpuMemory::note_frame_arena_fixed_reader_queued(uint64_t slot_mask) noexcept {
    Impl& m = *impl_;
    if (!slot_mask || !m.frame_suffix_check_enabled.load(std::memory_order_relaxed))
        return;
    uint64_t rem = slot_mask;
    while (rem) {
        const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(rem));
        rem &= rem - 1ull;
        if (idx == 63u)
            m.frame_suffix_fixed_overflow_pending.fetch_add(1, std::memory_order_acq_rel);
        else
            m.frame_suffix_fixed_readers[idx].pending.fetch_add(1, std::memory_order_acq_rel);
    }
}

void GpuMemory::note_frame_arena_fixed_reader_submitted(uint64_t release_pending_mask, uint64_t reader_mask,
                                                        uint32_t vk_q, uint64_t vk_serial) noexcept {
    Impl& m = *impl_;
    const uint64_t pub_mask = release_pending_mask | reader_mask;
    if (!pub_mask || !m.frame_suffix_check_enabled.load(std::memory_order_relaxed))
        return;
    if (vk_serial && vk_q < Impl::kMaxFrameSuffixCheckQueues) {
        uint64_t rem = pub_mask;
        while (rem) {
            const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(rem));
            rem &= rem - 1ull;
            if (idx == 63u)
                atomic_max_u64(m.frame_suffix_fixed_overflow_serial[vk_q], vk_serial);
            else
                atomic_max_u64(m.frame_suffix_fixed_readers[idx].reader_serial[vk_q], vk_serial);
        }
    }
    if (release_pending_mask)
        note_frame_arena_fixed_reader_cancelled(release_pending_mask);
}

void GpuMemory::note_frame_arena_fixed_reader_cancelled(uint64_t slot_mask) noexcept {
    Impl& m = *impl_;
    if (!slot_mask)
        return;
    uint64_t rem = slot_mask;
    while (rem) {
        const uint32_t idx = static_cast<uint32_t>(__builtin_ctzll(rem));
        rem &= rem - 1ull;
        auto& pend = (idx == 63u) ? m.frame_suffix_fixed_overflow_pending : m.frame_suffix_fixed_readers[idx].pending;
        uint32_t p = pend.load(std::memory_order_acquire);
        while (p > 0 && !pend.compare_exchange_weak(p, p - 1u, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }
}

void GpuMemory::note_frame_arena_fixed_reader(uint64_t va, uint64_t bytes, uint32_t vk_q, uint64_t vk_serial) noexcept {
    if (!vk_serial || vk_q >= Impl::kMaxFrameSuffixCheckQueues)
        return;
    const FrameFixedSpan sp{va, (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes)};
    publish_frame_arena_fixed_readers_submitted(0ull, &sp, 1u, vk_q, vk_serial);
}

void GpuMemory::Impl::check_frame_arena_fixed_hazard_in_writer(uint64_t va, uint64_t bytes,
                                                               uint64_t caller_pc) noexcept {
    const uint32_t n = std::min<uint32_t>(frame_suffix_fixed_reader_count.load(std::memory_order_acquire),
                                          static_cast<uint32_t>(kMaxFrameSuffixFixedExactSlots));
    const uint64_t ov_lo = frame_suffix_fixed_overflow_lo.load(std::memory_order_acquire);
    const uint64_t ov_hi = frame_suffix_fixed_overflow_hi.load(std::memory_order_acquire);
    const bool has_overflow = (ov_lo < ov_hi);
    if ((n == 0 && !has_overflow) || !bytes)
        return;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    // Clip write span by subtracting wait-free rings and Sub390 COW regions so writes straddling an excluded region
    // still verify their non-excluded fixed portions!
    std::vector<FrameFixedSpan> write_spans;
    subtract_excluded_fixed_intervals(*this, va, end, write_spans);
    if (write_spans.empty())
        return;

    const uint32_t nq =
        std::min<uint32_t>(frame_suffix_reader_sem_count.load(std::memory_order_acquire), kMaxFrameSuffixCheckQueues);
    for (const FrameFixedSpan& ws : write_spans) {
        const uint64_t w_lo = ws.lo;
        const uint64_t w_hi = ws.hi;
        const uint64_t w_bytes = w_hi - w_lo;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& slot = frame_suffix_fixed_readers[i];
            const uint64_t seq0 = slot.seq.load(std::memory_order_acquire);
            if ((seq0 & 1ull) != 0ull)
                continue;
            const uint64_t r_lo = slot.lo.load(std::memory_order_relaxed);
            const uint64_t r_hi = slot.hi.load(std::memory_order_relaxed);
            if (slot.seq.load(std::memory_order_acquire) != seq0 || r_lo >= r_hi)
                continue;
            if (w_lo >= r_hi || w_hi <= r_lo)
                continue;

            const uint32_t pending = slot.pending.load(std::memory_order_acquire);
            if (__builtin_expect(pending != 0u, 0)) {
                if (slot.seq.load(std::memory_order_acquire) != seq0)
                    continue;
                frame_suffix_fixed_hazard_checks.fetch_add(1, std::memory_order_relaxed);
                frame_suffix_fixed_hazards.fetch_add(1, std::memory_order_relaxed);
                DIAG(mem_frame_arena_fixed_hazard,
                     "slot=%u span_va=0x%llx span_bytes=%llu queue=pending pending=%u va=0x%llx bytes=%llu "
                     "caller=0x%llx",
                     i, static_cast<unsigned long long>(r_lo), static_cast<unsigned long long>(r_hi - r_lo), pending,
                     static_cast<unsigned long long>(w_lo), static_cast<unsigned long long>(w_bytes),
                     static_cast<unsigned long long>(caller_pc));
                continue;
            }

            if (!ctx.device || nq == 0)
                continue;
            bool counted_check = false;
            for (uint32_t q = 0; q < nq; ++q) {
                const uint64_t need = slot.reader_serial[q].load(std::memory_order_acquire);
                if (!need)
                    continue;
                if (need <= frame_suffix_fixed_completed_cache[q].load(std::memory_order_acquire))
                    continue;
                if (slot.seq.load(std::memory_order_acquire) != seq0)
                    break;
                if (!counted_check) {
                    frame_suffix_fixed_hazard_checks.fetch_add(1, std::memory_order_relaxed);
                    counted_check = true;
                }
                VkSemaphore sem = frame_suffix_reader_sems[q].load(std::memory_order_acquire);
                if (sem == VK_NULL_HANDLE)
                    continue;
                uint64_t completed = 0;
                if (vkGetSemaphoreCounterValue(ctx.device, sem, &completed) == VK_SUCCESS) {
                    atomic_max_u64(frame_suffix_fixed_completed_cache[q], completed);
                    if (completed < need && slot.seq.load(std::memory_order_acquire) == seq0) {
                        frame_suffix_fixed_hazards.fetch_add(1, std::memory_order_relaxed);
                        DIAG(mem_frame_arena_fixed_hazard,
                             "slot=%u span_va=0x%llx span_bytes=%llu queue=%u reader_serial=%llu completed=%llu "
                             "va=0x%llx bytes=%llu caller=0x%llx",
                             i, static_cast<unsigned long long>(r_lo), static_cast<unsigned long long>(r_hi - r_lo), q,
                             static_cast<unsigned long long>(need), static_cast<unsigned long long>(completed),
                             static_cast<unsigned long long>(w_lo), static_cast<unsigned long long>(w_bytes),
                             static_cast<unsigned long long>(caller_pc));
                    }
                }
            }
        }
        // Check conservative overflow envelope (bit 63) if populated and overlapping this write span.
        if (has_overflow && w_lo < ov_hi && w_hi > ov_lo) {
            const uint32_t ov_pend = frame_suffix_fixed_overflow_pending.load(std::memory_order_acquire);
            if (__builtin_expect(ov_pend != 0u, 0)) {
                frame_suffix_fixed_hazard_checks.fetch_add(1, std::memory_order_relaxed);
                frame_suffix_fixed_hazards.fetch_add(1, std::memory_order_relaxed);
                DIAG(mem_frame_arena_fixed_hazard,
                     "slot=63 span_va=0x%llx span_bytes=%llu queue=pending pending=%u va=0x%llx bytes=%llu "
                     "caller=0x%llx",
                     static_cast<unsigned long long>(ov_lo), static_cast<unsigned long long>(ov_hi - ov_lo), ov_pend,
                     static_cast<unsigned long long>(w_lo), static_cast<unsigned long long>(w_bytes),
                     static_cast<unsigned long long>(caller_pc));
            } else if (ctx.device && nq > 0) {
                bool counted = false;
                for (uint32_t q = 0; q < nq; ++q) {
                    const uint64_t need = frame_suffix_fixed_overflow_serial[q].load(std::memory_order_acquire);
                    if (!need || need <= frame_suffix_fixed_completed_cache[q].load(std::memory_order_acquire))
                        continue;
                    if (!counted) {
                        frame_suffix_fixed_hazard_checks.fetch_add(1, std::memory_order_relaxed);
                        counted = true;
                    }
                    VkSemaphore sem = frame_suffix_reader_sems[q].load(std::memory_order_acquire);
                    uint64_t completed = 0;
                    if (sem != VK_NULL_HANDLE &&
                        vkGetSemaphoreCounterValue(ctx.device, sem, &completed) == VK_SUCCESS) {
                        atomic_max_u64(frame_suffix_fixed_completed_cache[q], completed);
                        if (completed < need) {
                            frame_suffix_fixed_hazards.fetch_add(1, std::memory_order_relaxed);
                            DIAG(mem_frame_arena_fixed_hazard,
                                 "slot=63 span_va=0x%llx span_bytes=%llu queue=%u reader_serial=%llu completed=%llu "
                                 "va=0x%llx bytes=%llu caller=0x%llx",
                                 static_cast<unsigned long long>(ov_lo), static_cast<unsigned long long>(ov_hi - ov_lo),
                                 q, static_cast<unsigned long long>(need), static_cast<unsigned long long>(completed),
                                 static_cast<unsigned long long>(w_lo), static_cast<unsigned long long>(w_bytes),
                                 static_cast<unsigned long long>(caller_pc));
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- Targeted memory watchpoint (GFX_MEM_WATCH)

void GpuMemory::set_mem_watch_ranges(const MemWatchRange* ranges, size_t count) noexcept {
    if (!impl_)
        return;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    m.mem_watch_count.store(0u, std::memory_order_seq_cst);
    m.mem_watch_lo.store(UINT64_MAX, std::memory_order_seq_cst);
    m.mem_watch_hi.store(0ull, std::memory_order_seq_cst);
    for (size_t k = 0; k < Impl::kMemWatchKindCount; ++k) {
        m.mem_watch_hits[k].store(0ull, std::memory_order_relaxed);
        m.mem_watch_suppressed[k].store(0ull, std::memory_order_relaxed);
    }
    uint32_t kept = 0u;
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0ull;
    if (ranges && count > 0) {
        const size_t n = std::min(count, kMaxMemWatchRanges);
        for (size_t i = 0; i < n; ++i) {
            if (ranges[i].lo == 0 || ranges[i].lo >= ranges[i].hi)
                continue;
            m.mem_watch_ranges[kept++] = ranges[i];
            lo = std::min(lo, ranges[i].lo);
            hi = std::max(hi, ranges[i].hi);
        }
    }
    if (kept > 0) {
        m.mem_watch_lo.store(lo, std::memory_order_relaxed);
        m.mem_watch_hi.store(hi, std::memory_order_relaxed);
        m.mem_watch_count.store(kept, std::memory_order_release);
    }
}

void GpuMemory::set_mem_watch_budget_for_test(uint64_t budget_per_kind) noexcept {
    if (!impl_)
        return;
    impl_->mem_watch_budget_per_kind.store(budget_per_kind, std::memory_order_relaxed);
}

bool GpuMemory::has_mem_watch() const noexcept {
    return impl_ && impl_->mem_watch_count.load(std::memory_order_relaxed) != 0u;
}

bool GpuMemory::Impl::mem_watch_overlaps_guest_locked_free(uint64_t va, uint64_t bytes, uint64_t& out_hit_va,
                                                           uint64_t& out_hit_end) const noexcept {
    const uint32_t cnt = mem_watch_count.load(std::memory_order_acquire);
    if (__builtin_expect(cnt == 0u || !va || !bytes, 1))
        return false;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    const uint64_t vlo = mem_watch_lo.load(std::memory_order_relaxed);
    const uint64_t vhi = mem_watch_hi.load(std::memory_order_relaxed);
    if (__builtin_expect(va >= vhi || end <= vlo, 1))
        return false;
    const uint32_t n = std::min<uint32_t>(cnt, static_cast<uint32_t>(kMaxMemWatchRanges));
    for (uint32_t i = 0; i < n; ++i) {
        const MemWatchRange& r = mem_watch_ranges[i];
        if (va < r.hi && end > r.lo) {
            out_hit_va = std::max(va, r.lo);
            out_hit_end = std::min(end, r.hi);
            return true;
        }
    }
    return false;
}

bool GpuMemory::mem_watch_overlaps_guest(uint64_t va, uint64_t bytes) const noexcept {
    if (!impl_)
        return false;
    uint64_t hlo = 0, hhi = 0;
    return impl_->mem_watch_overlaps_guest_locked_free(va, bytes, hlo, hhi);
}

bool GpuMemory::mem_watch_overlaps_device(uint64_t dev_va, uint64_t bytes, uint64_t& out_guest_va) const noexcept {
    out_guest_va = 0;
    if (!impl_ || !dev_va || !bytes)
        return false;
    const Impl& m = *impl_;
    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) == 0u, 1))
        return false;
    uint64_t gva = 0;
    if (!frame_arena_guest_for_device(dev_va, gva)) {
        if (find_guest_for_device(dev_va, dev_va, gva) != DeviceLookupResult::Found)
            return false;
    }
    uint64_t hlo = 0, hhi = 0;
    if (!m.mem_watch_overlaps_guest_locked_free(gva, bytes, hlo, hhi))
        return false;
    out_guest_va = gva;
    return true;
}

void GpuMemory::Impl::emit_mem_watch_hit_impl(MemWatchKind kind, uint64_t va, uint64_t bytes, int32_t queue,
                                              uint64_t serial, uint32_t rec, const char* op, const char* pso,
                                              uint64_t caller_pc, const void* sample_ptr,
                                              bool allow_probe_guest) noexcept {
    uint64_t hit_va = 0, hit_end = 0;
    if (!mem_watch_overlaps_guest_locked_free(va, bytes, hit_va, hit_end))
        return;
    const size_t kidx = static_cast<size_t>(kind);
    if (kidx >= kMemWatchKindCount)
        return;
    const uint64_t budget = mem_watch_budget_per_kind.load(std::memory_order_relaxed);
    const uint64_t seq = mem_watch_hits[kidx].fetch_add(1, std::memory_order_relaxed);
    if (seq >= budget) {
        mem_watch_suppressed[kidx].fetch_add(1, std::memory_order_relaxed);
        return;
    }

    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    const size_t avail_bytes = static_cast<size_t>(std::min<uint64_t>(end - hit_va, 64ull));
    uint8_t sample[64]{};
    size_t sample_len = 0;
    if (sample_ptr && avail_bytes > 0) {
        const auto* base_p = static_cast<const uint8_t*>(sample_ptr);
        const uint64_t off = (hit_va >= va) ? (hit_va - va) : 0ull;
        std::memcpy(sample, base_p + off, avail_bytes);
        sample_len = avail_bytes;
    } else if (allow_probe_guest && avail_bytes > 0) {
        const os::VmRegion reg = os::query(hit_va);
        const bool readable = (reg.state == os::VmState::committed || reg.state == os::VmState::mapped) &&
                              reg.access != os::Access::none && reg.size > 0 && hit_va >= reg.base &&
                              hit_va < reg.base + reg.size;
        if (readable) {
            sample_len = static_cast<size_t>(std::min<uint64_t>(avail_bytes, (reg.base + reg.size) - hit_va));
            std::memcpy(sample, reinterpret_cast<const uint8_t*>(hit_va), sample_len);
        }
    }

    char hash_buf[64]{};
    if (sample_len > 0) {
        const uint64_t h = fnv1a_bytes(sample, sample_len);
        char hex[33]{};
        const size_t hex_n = std::min<size_t>(sample_len, 16u);
        static constexpr char kHex[] = "0123456789abcdef";
        for (size_t i = 0; i < hex_n; ++i) {
            hex[i * 2u] = kHex[sample[i] >> 4];
            hex[i * 2u + 1u] = kHex[sample[i] & 0xFu];
        }
        hex[hex_n * 2u] = '\0';
        std::snprintf(hash_buf, sizeof hash_buf, "%016llx/%s", static_cast<unsigned long long>(h), hex);
    } else {
        std::snprintf(hash_buf, sizeof hash_buf, "0000000000000000/-");
    }

    char q_buf[16]{};
    if (queue >= 0)
        std::snprintf(q_buf, sizeof q_buf, "%d", queue);
    else
        std::snprintf(q_buf, sizeof q_buf, "-");

    DIAG(mem_watch_hit, "kind=%s va=0x%llx bytes=%llu hash=%s queue=%s serial=%llu rec=%u op=%s pso=%s caller=0x%llx",
         mem_watch_kind_name(kind), static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
         hash_buf, q_buf, static_cast<unsigned long long>(serial), rec, (op && op[0]) ? op : "-",
         (pso && pso[0]) ? pso : "-", static_cast<unsigned long long>(caller_pc));
}

void GpuMemory::note_mem_watch_hit(MemWatchKind kind, uint64_t va, uint64_t bytes, int32_t queue, uint64_t serial,
                                   uint32_t rec, const char* op, const char* pso, uint64_t caller_pc,
                                   const void* sample_ptr, bool allow_probe_guest) noexcept {
    if (!impl_)
        return;
    Impl& m = *impl_;
    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) == 0u, 1))
        return;
    m.emit_mem_watch_hit_impl(kind, va, bytes, queue, serial, rec, op, pso, caller_pc, sample_ptr, allow_probe_guest);
}

void GpuMemory::check_mem_watch_parity(uint64_t va, uint64_t bytes, int32_t queue, uint64_t serial, uint32_t rec,
                                       const char* op, const char* pso) noexcept {
    if (!impl_ || !va || !bytes)
        return;
    Impl& m = *impl_;
    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) == 0u, 1))
        return;
    uint64_t hit_va = 0, hit_end = 0;
    if (!m.mem_watch_overlaps_guest_locked_free(va, bytes, hit_va, hit_end))
        return;
    if (!m.frame_arena_twin.load(std::memory_order_acquire) && !m.frame_suffix_dst_base.load(std::memory_order_acquire))
        return;

    const Impl::FrameCommitWriterGuard writer_guard(m);
    uint8_t* const twin2 = m.frame_arena_twin.load(std::memory_order_seq_cst);
    uint8_t* const suffix_dst2 = m.frame_suffix_dst_base.load(std::memory_order_seq_cst);
    const uint64_t base2 = m.frame_arena_base.load(std::memory_order_seq_cst);
    const uint64_t end2 = m.frame_arena_end.load(std::memory_order_seq_cst);
    const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
    const bool in_suffix = (suffix_dst2 && slo2 && slo2 < shi2 && hit_va < shi2 && hit_end > slo2);
    const bool in_arena = (!in_suffix && twin2 && base2 && base2 < end2 && hit_va < end2 && hit_end > base2);
    if (in_suffix || in_arena) {
        const uint64_t olo = std::max(hit_va, in_suffix ? slo2 : base2);
        const uint64_t ohi = std::min(hit_end, in_suffix ? shi2 : end2);
        const size_t check_bytes = (olo < ohi) ? static_cast<size_t>(std::min<uint64_t>(ohi - olo, 256u)) : 0u;
        bool skip = (check_bytes == 0u);
        if (!skip) {
            // Skip Range D Pool 4 GPU-only scratch and GPU-written Range D pages to avoid false mismatch noise.
            const uint32_t active_rings = m.frame_check_rings_active_mask.load(std::memory_order_acquire);
            constexpr uint32_t kPool4Idx = static_cast<uint32_t>(FrameArenaCheckRingId::RangeDPool4);
            if ((active_rings & (1u << kPool4Idx)) != 0u) {
                const Tier3SuffixRing& p4 = m.frame_check_rings[kPool4Idx];
                if (p4.stride && p4.count && olo < p4.base + p4.stride * p4.count && olo + check_bytes > p4.base)
                    skip = true;
            }
        }
        if (!skip) {
            const uint8_t* guest_ptr = reinterpret_cast<const uint8_t*>(olo);
            const uint8_t* twin_ptr = in_suffix ? (suffix_dst2 + (olo - slo2)) : (twin2 + (olo - base2));
            alignas(32) uint8_t guest_pre[256]{};
            alignas(32) uint8_t twin_snap[256]{};
            alignas(32) uint8_t guest_post[256]{};
            auto read_once = [&]() noexcept -> int {
                const uint64_t pseq = m.frame_prefix_commit_seq.load(std::memory_order_acquire);
                const uint64_t sseq = m.frame_suffix_commit_seq.load(std::memory_order_acquire);
                if (m.frame_prefix_active_commits.load(std::memory_order_seq_cst) != 0u ||
                    m.frame_suffix_active_commits.load(std::memory_order_seq_cst) != 0u)
                    return -1;
                std::memcpy(guest_pre, guest_ptr, check_bytes);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                std::memcpy(twin_snap, twin_ptr, check_bytes);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                std::memcpy(guest_post, guest_ptr, check_bytes);
                if (m.frame_prefix_active_commits.load(std::memory_order_seq_cst) != 0u ||
                    m.frame_suffix_active_commits.load(std::memory_order_seq_cst) != 0u ||
                    m.frame_prefix_commit_seq.load(std::memory_order_acquire) != pseq ||
                    m.frame_suffix_commit_seq.load(std::memory_order_acquire) != sseq)
                    return -1;
                if (std::memcmp(guest_pre, guest_post, check_bytes) != 0)
                    return -1;
                return (std::memcmp(guest_pre, twin_snap, check_bytes) == 0) ? 0 : 1;
            };
            int res = read_once();
            if (res > 0) {
                alignas(32) uint8_t first_guest[256]{};
                std::memcpy(first_guest, guest_pre, check_bytes);
                bool confirmed = true;
                for (int attempt = 0; attempt < 2; ++attempt) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    os::yield_thread();
                    res = read_once();
                    if (res <= 0 || std::memcmp(first_guest, guest_pre, check_bytes) != 0) {
                        confirmed = false;
                        break;
                    }
                }
                if (confirmed) {
                    size_t diff_off = 0;
                    for (; diff_off < check_bytes; ++diff_off) {
                        if (guest_pre[diff_off] != twin_snap[diff_off])
                            break;
                    }
                    if (diff_off < check_bytes) {
                        char op_buf[96]{};
                        std::snprintf(op_buf, sizeof op_buf, "%s+0x%zx(g=%02x,t=%02x)", (op && op[0]) ? op : "exec",
                                      diff_off, static_cast<unsigned>(guest_pre[diff_off]),
                                      static_cast<unsigned>(twin_snap[diff_off]));
                        m.emit_mem_watch_hit_impl(MemWatchKind::Mismatch, olo + diff_off, check_bytes - diff_off, queue,
                                                  serial, rec, op_buf, pso, 0, guest_pre + diff_off, false);
                    }
                }
            }
        }
    }
}

void GpuMemory::check_mem_watch_all_parity(int32_t queue, uint64_t serial, uint32_t rec, const char* op,
                                           const char* pso) noexcept {
    if (!impl_)
        return;
    Impl& m = *impl_;
    const uint32_t cnt = m.mem_watch_count.load(std::memory_order_acquire);
    if (__builtin_expect(cnt == 0u, 1))
        return;
    if (!m.frame_arena_twin.load(std::memory_order_acquire) && !m.frame_suffix_dst_base.load(std::memory_order_acquire))
        return;
    const uint32_t n = std::min<uint32_t>(cnt, static_cast<uint32_t>(kMaxMemWatchRanges));
    for (uint32_t i = 0; i < n; ++i) {
        const MemWatchRange r = m.mem_watch_ranges[i];
        if (r.lo < r.hi)
            check_mem_watch_parity(r.lo, r.hi - r.lo, queue, serial, rec, op, pso);
    }
}

} // namespace host::gfx::memory
