// Checking-mode FrameArena ring-wrap, Range A prefix & Range E suffix parity/GPU-write verifiers, and Sub390 layout
// registration/publish tracking (complementing frame_arena_checking.cpp's Sub390 sweep, fixed-region hazards, and
// mem_watch).

#include "gfx/memory/gpu_memory_internal.h"
#include "gfx/memory/range_c_shadow.h"
#include "gfx/memory/ring_hazard_kind.h"
#include "os/thread.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace host::gfx::memory {

bool GpuMemory::Impl::check_frame_arena_ring_wrap_in_writer(uint32_t ring_idx, uint32_t slot_idx, uint64_t va,
                                                            uint64_t bytes, uint64_t caller_pc) noexcept {
    const char* rname = frame_arena_check_ring_name(static_cast<FrameArenaCheckRingId>(ring_idx));
    auto snapshot_reader_info = [&]() noexcept {
        host::os::CheckedLockGuard rilk(frame_suffix_ring_reader_info_mu);
        return frame_suffix_ring_reader_info[ring_idx][slot_idx];
    };
    // 1. Check for GPU readers already queued at ExecuteCommandLists that have not even reached vkQueueSubmit2 yet.
    const uint32_t pending = frame_suffix_ring_pending[ring_idx][slot_idx].load(std::memory_order_acquire);
    if (__builtin_expect(pending != 0u, 0)) {
        frame_suffix_ring_wrap_checks.fetch_add(1, std::memory_order_relaxed);
        frame_suffix_ring_wrap_hazards.fetch_add(1, std::memory_order_relaxed);
        const auto rinfo = snapshot_reader_info();
        const uint64_t rot_gen = frame_ring_rot_gen[ring_idx].load(std::memory_order_acquire);
        const uint64_t reader_gen = frame_suffix_ring_reader_gen[ring_idx][slot_idx].load(std::memory_order_relaxed);
        const uint32_t reader_cur = frame_suffix_ring_reader_cur[ring_idx][slot_idx].load(std::memory_order_relaxed);
#define VKX_RING_PENDING_ARGS                                                                                          \
    "ring=%s ring_id=%u slot=%u queue=pending pending=%u rot_gen=%llu reader_gen=%llu reader_cur_slot=%u va=0x%llx "   \
    "bytes=%llu caller=0x%llx last_reader_gva=0x%llx last_reader_bytes=%llu last_reader_pso=%s "                       \
    "last_reader_slot_off=0x%x",                                                                                       \
        rname, ring_idx, slot_idx, pending, static_cast<unsigned long long>(rot_gen),                                  \
        static_cast<unsigned long long>(reader_gen), reader_cur, static_cast<unsigned long long>(va),                  \
        static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(caller_pc),                            \
        static_cast<unsigned long long>(rinfo.gva), static_cast<unsigned long long>(rinfo.bytes),                      \
        rinfo.pso[0] ? rinfo.pso : "?", static_cast<unsigned>(rinfo.slot_off)
        if (ring_hazard_kind(slot_idx, reader_cur, reader_gen, rot_gen) == RingHazardKind::cross_slot) {
            frame_suffix_ring_cross_reads.fetch_add(1, std::memory_order_relaxed);
            DIAG(mem_frame_arena_ring_cross_read, VKX_RING_PENDING_ARGS);
        } else {
            DIAG(mem_frame_arena_ring_hazard, VKX_RING_PENDING_ARGS);
        }
#undef VKX_RING_PENDING_ARGS
        return true;
    }
    // 2. Check every queue whose published reader serial advanced past the last verified serial for (ring, slot),
    //    catching both ring wraps and subsequent commits to the same slot after a new reader registered.
    const uint32_t nq =
        std::min<uint32_t>(frame_suffix_reader_sem_count.load(std::memory_order_acquire), kMaxFrameSuffixCheckQueues);
    if (!ctx.device || nq == 0)
        return false;
    bool counted_check = false;
    bool hazard = false;
    for (uint32_t q = 0; q < nq; ++q) {
        const uint64_t need = frame_suffix_ring_reader_serial[ring_idx][slot_idx][q].load(std::memory_order_acquire);
        if (!need)
            continue;
        auto& checked_cell = frame_suffix_ring_checked_serial[ring_idx][slot_idx][q];
        uint64_t prev_checked = checked_cell.load(std::memory_order_relaxed);
        if (need <= prev_checked)
            continue;
        if (!counted_check) {
            frame_suffix_ring_wrap_checks.fetch_add(1, std::memory_order_relaxed);
            counted_check = true;
        }
        VkSemaphore sem = frame_suffix_reader_sems[q].load(std::memory_order_acquire);
        if (sem == VK_NULL_HANDLE)
            continue;
        uint64_t completed = 0;
        if (vkGetSemaphoreCounterValue(ctx.device, sem, &completed) == VK_SUCCESS) {
            if (completed < need) {
                hazard = true;
                frame_suffix_ring_wrap_hazards.fetch_add(1, std::memory_order_relaxed);
                const auto rinfo = snapshot_reader_info();
                const uint64_t rot_gen = frame_ring_rot_gen[ring_idx].load(std::memory_order_acquire);
                const uint64_t reader_gen =
                    frame_suffix_ring_reader_gen[ring_idx][slot_idx].load(std::memory_order_relaxed);
                const uint32_t reader_cur =
                    frame_suffix_ring_reader_cur[ring_idx][slot_idx].load(std::memory_order_relaxed);
#define VKX_RING_QUEUE_ARGS                                                                                            \
    "ring=%s ring_id=%u slot=%u queue=%u reader_serial=%llu completed=%llu rot_gen=%llu reader_gen=%llu "              \
    "reader_cur_slot=%u va=0x%llx bytes=%llu caller=0x%llx last_reader_gva=0x%llx last_reader_bytes=%llu "             \
    "last_reader_pso=%s last_reader_slot_off=0x%x",                                                                    \
        rname, ring_idx, slot_idx, q, static_cast<unsigned long long>(need), static_cast<unsigned long long>(completed), \
        static_cast<unsigned long long>(rot_gen), static_cast<unsigned long long>(reader_gen), reader_cur,             \
        static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),                                   \
        static_cast<unsigned long long>(caller_pc), static_cast<unsigned long long>(rinfo.gva),                        \
        static_cast<unsigned long long>(rinfo.bytes), rinfo.pso[0] ? rinfo.pso : "?",                                  \
        static_cast<unsigned>(rinfo.slot_off)
                if (ring_hazard_kind(slot_idx, reader_cur, reader_gen, rot_gen) == RingHazardKind::cross_slot) {
                    frame_suffix_ring_cross_reads.fetch_add(1, std::memory_order_relaxed);
                    DIAG(mem_frame_arena_ring_cross_read, VKX_RING_QUEUE_ARGS);
                } else {
                    DIAG(mem_frame_arena_ring_hazard, VKX_RING_QUEUE_ARGS);
                }
#undef VKX_RING_QUEUE_ARGS
            } else {
                while (prev_checked < need &&
                       !checked_cell.compare_exchange_weak(prev_checked, need, std::memory_order_release,
                                                           std::memory_order_relaxed)) {
                }
            }
        }
    }
    return hazard;
}

void GpuMemory::Impl::install_frame_check_ring_locked(FrameArenaCheckRingId id, uint64_t base, uint64_t stride,
                                                      uint32_t count) noexcept {
    const uint32_t r = static_cast<uint32_t>(id);
    if (r >= kMaxFrameArenaCheckRings || !base || !stride || !count || count > kMaxFrameSuffixRingSlots)
        return;
    if (stride > (UINT64_MAX - base) / count)
        return;
    const uint32_t prev_mask = frame_check_rings_active_mask.load(std::memory_order_relaxed);
    if ((prev_mask & (1u << r)) != 0u && frame_check_rings[r].base == base && frame_check_rings[r].stride == stride &&
        frame_check_rings[r].count == count)
        return;
    // Dekker-drain active frame_commit_writers before mutating ring geometry for slot `r`.
    frame_check_rings_active_mask.store(prev_mask & ~(1u << r), std::memory_order_seq_cst);
    drain_frame_commit_writers();
    frame_check_rings[r] = {base, stride, count};
    for (size_t s = 0; s < kMaxFrameSuffixRingSlots; ++s) {
        frame_suffix_ring_pending[r][s].store(0, std::memory_order_relaxed);
        for (size_t q = 0; q < kMaxFrameSuffixCheckQueues; ++q) {
            frame_suffix_ring_reader_serial[r][s][q].store(0, std::memory_order_relaxed);
            frame_suffix_ring_checked_serial[r][s][q].store(0, std::memory_order_relaxed);
        }
    }
    {
        host::os::CheckedLockGuard rilk(frame_suffix_ring_reader_info_mu);
        for (size_t s = 0; s < kMaxFrameSuffixRingSlots; ++s)
            frame_suffix_ring_reader_info[r][s] = {};
    }
    if (id == FrameArenaCheckRingId::RangeDPool4)
        reset_pool4_gens_locked();
    const uint32_t new_mask = prev_mask | (1u << r);
    uint64_t min_lo = UINT64_MAX;
    uint64_t max_hi = 0;
    for (uint32_t i = 0; i < kMaxFrameArenaCheckRings; ++i) {
        if ((new_mask & (1u << i)) == 0u)
            continue;
        const Tier3SuffixRing& ring = frame_check_rings[i];
        min_lo = std::min(min_lo, ring.base);
        max_hi = std::max(max_hi, ring.base + ring.stride * ring.count);
    }
    frame_check_rings_hi.store(max_hi, std::memory_order_release);
    frame_check_rings_lo.store((min_lo < max_hi) ? min_lo : 0u, std::memory_order_release);
    frame_check_rings_active_mask.store(new_mask, std::memory_order_release);
}

void GpuMemory::set_frame_arena_backed_device_range_for_test(uint64_t lo, uint64_t hi) noexcept {
    Impl& m = *impl_;
    if (lo && hi > lo) {
        m.frame_arena_backed_dev_hi.store(hi, std::memory_order_relaxed);
        m.frame_arena_backed_dev_lo.store(lo, std::memory_order_release);
    } else {
        m.frame_arena_backed_dev_lo.store(0, std::memory_order_seq_cst);
        m.frame_arena_backed_dev_hi.store(0, std::memory_order_seq_cst);
    }
    m.notify_frame_arena_changed();
}

void GpuMemory::Impl::reset_pool4_gens_locked() noexcept {
    host::os::CheckedLockGuard plk(pool4_gen_mu);
    pool4_rot_gen.store(1, std::memory_order_relaxed);
    pool4_gens.clear();
}

void GpuMemory::Impl::sync_frame_check_rings_locked() noexcept {
    const uint32_t rc = std::min<uint32_t>(frame_suffix_ring_count.load(std::memory_order_acquire),
                                           static_cast<uint32_t>(kMaxFrameSuffixRings));
    uint32_t ro_idx = 0;
    for (uint32_t i = 0; i < rc; ++i) {
        const Tier3SuffixRing& ring = frame_suffix_rings[i];
        if (!ring.stride || !ring.count)
            continue;
        if (ro_idx < 2u) {
            const auto check_id =
                static_cast<FrameArenaCheckRingId>(static_cast<uint8_t>(FrameArenaCheckRingId::RangeEPool2) + ro_idx++);
            install_frame_check_ring_locked(check_id, ring.base, ring.stride, ring.count);
        }
    }
}

void GpuMemory::set_frame_arena_suffix_check_for_test(bool enabled) noexcept {
    {
        StateLockGuard lk(impl_->state_mu);
        impl_->frame_suffix_check_enabled.store(enabled, std::memory_order_release);
        if (enabled)
            impl_->sync_frame_check_rings_locked();
        impl_->sync_range_c_spot_check();
    }
}

void GpuMemory::set_frame_arena_check_layout_for_test(const FrameArenaCheckTestLayout& layout) noexcept {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    range_a_prefix_clear_spot_check_if_owner(&m);
    m.frame_prefix_lo.store(0, std::memory_order_seq_cst);
    m.frame_prefix_hi.store(0, std::memory_order_seq_cst);
    m.frame_suffix_lo.store(0, std::memory_order_seq_cst);
    m.frame_suffix_hi.store(0, std::memory_order_seq_cst);
    m.frame_suffix_dst_base.store(nullptr, std::memory_order_seq_cst);
    m.frame_suffix_dev_lo.store(0, std::memory_order_seq_cst);
    m.frame_suffix_dev_hi.store(0, std::memory_order_seq_cst);
    m.frame_range_c_base.store(0, std::memory_order_seq_cst);
    m.frame_range_cde_bytes.store(0, std::memory_order_seq_cst);
    m.frame_arena_twin.store(nullptr, std::memory_order_seq_cst);
    m.frame_arena_base.store(0, std::memory_order_seq_cst);
    m.frame_arena_end.store(0, std::memory_order_seq_cst);
    m.frame_arena_size.store(0, std::memory_order_seq_cst);
    m.frame_arena_dev_lo.store(0, std::memory_order_seq_cst);
    m.frame_arena_dev_hi.store(0, std::memory_order_seq_cst);
    m.frame_arena_backed_dev_lo.store(0, std::memory_order_seq_cst);
    m.frame_arena_backed_dev_hi.store(0, std::memory_order_seq_cst);
    m.frame_prefix_sweep_cursor.store(0, std::memory_order_relaxed);
    m.drain_frame_commit_writers();
    if (!layout.arena_base || !layout.arena_size) {
        // Restore the live FrameArena layout if one is still active so tests that temporarily inject a synthetic
        // layout (e.g. mem_watch) do not leave subsequent tests with `frame_prefix_lo == 0` / `frame_arena_twin ==
        // nullptr`.
        if (PlacedBuffer* pb = m.ae_placed) {
            m.frame_arena_size.store(pb->size, std::memory_order_relaxed);
            m.frame_arena_end.store(pb->va + pb->size, std::memory_order_relaxed);
            m.frame_arena_base.store(pb->va, std::memory_order_release);
            if (pb->device_address) {
                m.frame_arena_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
                m.frame_arena_dev_lo.store(pb->device_address, std::memory_order_release);
                m.frame_arena_backed_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
                m.frame_arena_backed_dev_lo.store(pb->device_address, std::memory_order_release);
            }
            m.frame_arena_twin.store(pb->twin_map, std::memory_order_relaxed);
            if (m.ae_regions[2] && m.ae_regions[4]) {
                m.frame_range_c_base.store(m.ae_regions[2]->base, std::memory_order_relaxed);
                m.frame_range_cde_bytes.store((m.ae_regions[4]->base + m.ae_regions[4]->size) - m.ae_regions[2]->base,
                                              std::memory_order_relaxed);
            }
            if (pb->commit_prefix_size > 0) {
                m.frame_prefix_hi.store(pb->va + pb->commit_prefix_size, std::memory_order_relaxed);
                m.frame_prefix_lo.store(pb->va, std::memory_order_seq_cst);
            }
            if (pb->commit_suffix_size > 0 && pb->commit_suffix_va >= pb->va) {
                if (pb->twin_map) {
                    m.frame_suffix_dst_base.store(pb->twin_map + (pb->commit_suffix_va - pb->va),
                                                  std::memory_order_release);
                }
                m.frame_suffix_hi.store(pb->commit_suffix_va + pb->commit_suffix_size, std::memory_order_relaxed);
                m.frame_suffix_lo.store(pb->commit_suffix_va, std::memory_order_seq_cst);
                if (pb->device_address) {
                    const uint64_t dlo = pb->device_address + (pb->commit_suffix_va - pb->va);
                    m.frame_suffix_dev_hi.store(dlo + pb->commit_suffix_size, std::memory_order_relaxed);
                    m.frame_suffix_dev_lo.store(dlo, std::memory_order_release);
                }
            }
        }
        m.notify_frame_arena_changed();
        m.sync_range_c_spot_check();
        return;
    }
    m.frame_arena_size.store(layout.arena_size, std::memory_order_relaxed);
    m.frame_arena_end.store(layout.arena_base + layout.arena_size, std::memory_order_relaxed);
    m.frame_arena_base.store(layout.arena_base, std::memory_order_release);
    if (layout.arena_dev_base) {
        m.frame_arena_dev_hi.store(layout.arena_dev_base + layout.arena_size, std::memory_order_relaxed);
        m.frame_arena_dev_lo.store(layout.arena_dev_base, std::memory_order_release);
    }
    m.frame_arena_twin.store(layout.twin_map, std::memory_order_relaxed);
    m.frame_range_c_base.store(layout.range_c_base, std::memory_order_relaxed);
    m.frame_range_cde_bytes.store(layout.range_cde_bytes, std::memory_order_relaxed);
    if (layout.prefix_lo < layout.prefix_hi) {
        m.frame_prefix_hi.store(layout.prefix_hi, std::memory_order_relaxed);
        m.frame_prefix_lo.store(layout.prefix_lo, std::memory_order_seq_cst);
    }
    if (layout.suffix_lo < layout.suffix_hi) {
        if (layout.twin_map && layout.suffix_lo >= layout.arena_base &&
            layout.suffix_lo < layout.arena_base + layout.arena_size) {
            m.frame_suffix_dst_base.store(layout.twin_map + (layout.suffix_lo - layout.arena_base),
                                          std::memory_order_release);
        }
        m.frame_suffix_hi.store(layout.suffix_hi, std::memory_order_relaxed);
        m.frame_suffix_lo.store(layout.suffix_lo, std::memory_order_seq_cst);
        if (layout.arena_dev_base && layout.suffix_lo >= layout.arena_base) {
            const uint64_t dlo = layout.arena_dev_base + (layout.suffix_lo - layout.arena_base);
            m.frame_suffix_dev_hi.store(dlo + (layout.suffix_hi - layout.suffix_lo), std::memory_order_relaxed);
            m.frame_suffix_dev_lo.store(dlo, std::memory_order_release);
        }
    }
    m.notify_frame_arena_changed();
    m.sync_range_c_spot_check();
}

void GpuMemory::set_frame_prefix_check_sample_mask_for_test(uint64_t mask) noexcept {
    impl_->frame_prefix_sample_mask.store(mask, std::memory_order_relaxed);
    impl_->frame_prefix_sample_counter.store(0, std::memory_order_relaxed);
}

void GpuMemory::set_frame_prefix_commit_hook_for_test(std::function<void()> hook) {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    m.frame_prefix_commit_hook_armed.store(false, std::memory_order_seq_cst);
    m.drain_frame_commit_writers();
    m.frame_prefix_commit_hook_for_test = std::move(hook);
    m.frame_prefix_commit_hook_armed.store(static_cast<bool>(m.frame_prefix_commit_hook_for_test),
                                           std::memory_order_release);
}

bool GpuMemory::is_frame_arena_suffix_gpu_write_violation(uint64_t va, uint64_t bytes,
                                                          bool allow_whole_cde_uav) const noexcept {
    if (!va || !bytes)
        return false;
    const Impl& m = *impl_;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return false;
    const uint64_t shi = m.frame_suffix_hi.load(std::memory_order_relaxed);
    if (slo >= shi)
        return false;
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    if (va >= shi || end <= slo)
        return false;
    // The game binds one known whole-C+D+E raw buffer (`g_gfxRangeC_Buffer`, 0x141e8684c: base = gfx_range_c_base,
    // size = range_c + range_d + range_e, 174 MiB on retail). Exclude ONLY that exact container on shader UAV
    // descriptors; exact GPU copy/clear/resolve/write ops never take this exclusion.
    if (allow_whole_cde_uav) {
        const uint64_t c_base = m.frame_range_c_base.load(std::memory_order_acquire);
        const uint64_t cde_bytes = m.frame_range_cde_bytes.load(std::memory_order_relaxed);
        if (c_base && cde_bytes && va == c_base && bytes == cde_bytes)
            return false;
    }
    return true;
}

bool GpuMemory::check_frame_arena_suffix_gpu_write(uint64_t va, uint64_t bytes, const char* op,
                                                   bool allow_whole_cde_uav, const char* pso,
                                                   const char* stage) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !va || !bytes)
        return false;
    if (!m.frame_suffix_lo.load(std::memory_order_acquire))
        return false;
    m.frame_suffix_gpu_write_checks.fetch_add(1, std::memory_order_relaxed);
    if (__builtin_expect(!is_frame_arena_suffix_gpu_write_violation(va, bytes, allow_whole_cde_uav), 1))
        return false;
    m.frame_suffix_gpu_write_violations.fetch_add(1, std::memory_order_relaxed);
    DIAG(mem_frame_arena_suffix_gpu_write, "va=0x%llx bytes=%llu op=%s pso=%s stage=%s",
         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), op ? op : "?",
         (pso && pso[0]) ? pso : "-", (stage && stage[0]) ? stage : "-");
    return true;
}

bool GpuMemory::check_frame_arena_suffix_gpu_write_device(uint64_t dev_va, uint64_t bytes, const char* op,
                                                          bool allow_whole_cde_uav, const char* pso,
                                                          const char* stage) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !dev_va || !bytes)
        return false;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return false;
    uint64_t gva = 0;
    if (!frame_arena_guest_for_device(dev_va, gva)) {
        m.frame_suffix_gpu_write_checks.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const uint64_t sdlo = m.frame_suffix_dev_lo.load(std::memory_order_acquire);
    const uint64_t sdhi = sdlo ? m.frame_suffix_dev_hi.load(std::memory_order_relaxed) : 0;
    const uint64_t dend = (bytes > UINT64_MAX - dev_va) ? UINT64_MAX : (dev_va + bytes);
    if (sdlo && dev_va < sdlo && dend > sdlo && sdlo < sdhi) {
        const bool is_whole_cde = allow_whole_cde_uav && m.frame_range_c_base.load(std::memory_order_acquire) == gva &&
                                  m.frame_range_cde_bytes.load(std::memory_order_relaxed) == bytes;
        if (!is_whole_cde) {
            const uint64_t overlap_bytes = std::min(dend, sdhi) - sdlo;
            return check_frame_arena_suffix_gpu_write(slo, overlap_bytes, op, /*allow_whole_cde_uav=*/false, pso,
                                                      stage);
        }
    }
    return check_frame_arena_suffix_gpu_write(gva, bytes, op, allow_whole_cde_uav, pso, stage);
}

void GpuMemory::Impl::frame_prefix_spot_check_cb(void* ctx, uint64_t guest_va, size_t bytes) noexcept {
    auto* m = static_cast<Impl*>(ctx);
    if (!m || !m->frame_suffix_check_enabled.load(std::memory_order_relaxed) || !bytes)
        return;
    const uint64_t plo = m->frame_prefix_lo.load(std::memory_order_acquire);
    if (!plo)
        return;
    const uint64_t phi = m->frame_prefix_hi.load(std::memory_order_relaxed);
    const uint64_t end = (bytes > UINT64_MAX - guest_va) ? UINT64_MAX : (guest_va + bytes);
    if (guest_va >= phi || end <= plo)
        return;
    const uint64_t mask = m->frame_prefix_sample_mask.load(std::memory_order_relaxed);
    if ((m->frame_prefix_sample_counter.fetch_add(1, std::memory_order_relaxed) & mask) != 0ull)
        return;
    m->verify_frame_arena_prefix_span_impl(guest_va, bytes, "desc_read", /*filter_freelist_head=*/false);
}

void GpuMemory::Impl::verify_frame_arena_prefix_span_impl(uint64_t va, uint64_t bytes, const char* op,
                                                          bool filter_freelist_head) noexcept {
    if (!frame_suffix_check_enabled.load(std::memory_order_relaxed) || !bytes)
        return;
    const uint64_t plo = frame_prefix_lo.load(std::memory_order_acquire);
    if (!plo)
        return;
    const uint64_t phi = frame_prefix_hi.load(std::memory_order_relaxed);
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    if (va >= phi || end <= plo)
        return;
    if (!frame_arena_twin.load(std::memory_order_acquire))
        return;

    const FrameCommitWriterGuard writer_guard(*this);
    const uint64_t plo2 = frame_prefix_lo.load(std::memory_order_seq_cst);
    const uint64_t phi2 = frame_prefix_hi.load(std::memory_order_seq_cst);
    const uint64_t base2 = frame_arena_base.load(std::memory_order_seq_cst);
    uint8_t* twin2 = frame_arena_twin.load(std::memory_order_seq_cst);
    if (twin2 && plo2 < phi2) {
        const uint64_t olo = std::max(va, plo2);
        const uint64_t ohi = std::min(end, phi2);
        if (olo < ohi) {
            const uint64_t max_slots = (phi2 - plo2) / 32u;
            auto check_chunk = [&](uint64_t chunk_va, size_t chunk_bytes) noexcept -> int {
                const uint8_t* guest_ptr = reinterpret_cast<const uint8_t*>(chunk_va);
                const uint8_t* twin_ptr = twin2 + (chunk_va - base2);
                alignas(32) uint8_t guest_pre[256]{};
                alignas(32) uint8_t twin_snap[256]{};
                alignas(32) uint8_t guest_post[256]{};
                auto read_once = [&]() noexcept -> int {
                    if (frame_prefix_active_commits.load(std::memory_order_acquire) != 0u)
                        return -1;
                    // Synchronize with Range A descriptor writers holding DescriptorCheckingWriteGuard across
                    // guest-RAM write + note_descriptor_write_lockfree so preemption between the two cannot
                    // trigger a false mismatch. Checking active_commits first avoids self-deadlock on re-entrant
                    // commit hooks.
                    DescriptorCheckingWriteGuard desc_lk(chunk_va, chunk_bytes);
                    if (frame_prefix_active_commits.load(std::memory_order_acquire) != 0u)
                        return -1;
                    const uint64_t seq0 = frame_prefix_commit_seq.load(std::memory_order_acquire);
                    std::memcpy(guest_pre, guest_ptr, chunk_bytes);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    std::memcpy(twin_snap, twin_ptr, chunk_bytes);
                    std::atomic_thread_fence(std::memory_order_acquire);
                    std::memcpy(guest_post, guest_ptr, chunk_bytes);
                    if (frame_prefix_active_commits.load(std::memory_order_acquire) != 0u)
                        return -1;
                    if (frame_prefix_commit_seq.load(std::memory_order_acquire) != seq0)
                        return -1;
                    if (std::memcmp(guest_pre, guest_post, chunk_bytes) != 0)
                        return -1;
                    return (std::memcmp(guest_pre, twin_snap, chunk_bytes) == 0) ? 0 : 1;
                };
                int res = read_once();
                if (res < 0)
                    return -1;
                if (__builtin_expect(res == 0, 1))
                    return 0;
                alignas(32) uint8_t first_guest[256]{};
                std::memcpy(first_guest, guest_pre, chunk_bytes);
                for (int attempt = 0; attempt < 2; ++attempt) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    os::yield_thread();
                    res = read_once();
                    if (res <= 0 || std::memcmp(first_guest, guest_pre, chunk_bytes) != 0)
                        return res < 0 ? -1 : 0;
                }
                size_t diff_off = chunk_bytes;
                // Blind Range A sweeps can encounter retired 32-byte persistent descriptor slots whose first dword
                // holds an intrusive free-list next-index written by gfxDescriptorHeap_InitFreeList (0x14555e340) /
                // gfxDescriptorHeap_FreePersistent (0x144fb0580) without committing to twin_map.
                if (filter_freelist_head && ((chunk_va - plo2) & 31ull) == 0ull && (chunk_bytes & 31u) == 0u) {
                    for (size_t s = 0; s < chunk_bytes; s += 32u) {
                        if (std::memcmp(guest_pre + s, twin_snap + s, 32u) == 0)
                            continue;
                        if (std::memcmp(guest_pre + s + 4u, twin_snap + s + 4u, 28u) == 0) {
                            uint32_t w0 = 0;
                            std::memcpy(&w0, guest_pre + s, sizeof w0);
                            if (w0 == 0xFFFFFFFFu || uint64_t(w0) < max_slots)
                                continue;
                        }
                        for (size_t b = 0; b < 32u; ++b) {
                            if (guest_pre[s + b] != twin_snap[s + b]) {
                                diff_off = s + b;
                                break;
                            }
                        }
                        break;
                    }
                } else {
                    for (size_t b = 0; b < chunk_bytes; ++b) {
                        if (guest_pre[b] != twin_snap[b]) {
                            diff_off = b;
                            break;
                        }
                    }
                }
                if (diff_off >= chunk_bytes)
                    return 0;
                frame_prefix_spot_mismatches.fetch_add(1, std::memory_order_relaxed);
                DIAG(mem_frame_arena_prefix_mismatch, "va=0x%llx bytes=%zu off=+0x%zx guest=0x%02x twin=0x%02x op=%s",
                     static_cast<unsigned long long>(chunk_va), chunk_bytes, diff_off,
                     static_cast<unsigned>(guest_pre[diff_off]), static_cast<unsigned>(twin_snap[diff_off]),
                     op ? op : "?");
                if (__builtin_expect(mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
                    emit_mem_watch_hit_impl(MemWatchKind::Mismatch, chunk_va + diff_off, chunk_bytes - diff_off, -1, 0,
                                            0, op ? op : "prefix_parity", nullptr, 0, guest_pre + diff_off, false);
                }
                return 1;
            };

            const uint64_t total_check = std::min<uint64_t>(ohi - olo, filter_freelist_head ? 4096u : 256u);
            bool counted = false;
            for (uint64_t off = 0; off < total_check;) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(total_check - off, 256u));
                const int rc = check_chunk(olo + off, n);
                if (rc >= 0 && !counted) {
                    frame_prefix_spot_checks.fetch_add(1, std::memory_order_relaxed);
                    counted = true;
                }
                if (rc > 0)
                    break;
                off += n;
            }
        }
    }
}

void GpuMemory::verify_frame_arena_prefix_span(uint64_t va, uint64_t bytes, const char* op) noexcept {
    impl_->verify_frame_arena_prefix_span_impl(va, bytes, op, /*filter_freelist_head=*/false);
}

void GpuMemory::verify_frame_arena_prefix_span_sampled(uint64_t va, uint64_t bytes, const char* op) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !bytes)
        return;
    const uint64_t plo = m.frame_prefix_lo.load(std::memory_order_acquire);
    if (!plo)
        return;
    const uint64_t phi = m.frame_prefix_hi.load(std::memory_order_relaxed);
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    if (va >= phi || end <= plo)
        return;
    const uint64_t mask = m.frame_prefix_sample_mask.load(std::memory_order_relaxed);
    if ((m.frame_prefix_sample_counter.fetch_add(1, std::memory_order_relaxed) & mask) != 0ull)
        return;
    m.verify_frame_arena_prefix_span_impl(va, bytes, op, /*filter_freelist_head=*/false);
}

void GpuMemory::sweep_frame_arena_prefix_step(uint64_t chunk_bytes, const char* op) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed))
        return;
    const uint64_t plo = m.frame_prefix_lo.load(std::memory_order_acquire);
    if (!plo || !m.frame_arena_twin.load(std::memory_order_acquire))
        return;
    const uint64_t phi = m.frame_prefix_hi.load(std::memory_order_relaxed);
    if (plo >= phi)
        return;
    const uint64_t span = (phi - plo) & ~31ull;
    if (!span)
        return;
    const uint64_t step = std::clamp<uint64_t>(chunk_bytes & ~31ull, 32u, 4096u);
    const uint64_t raw = m.frame_prefix_sweep_cursor.fetch_add(step, std::memory_order_relaxed);
    const uint64_t off = (raw % span) & ~31ull;
    const uint64_t len = std::min<uint64_t>(step, span - off);
    m.verify_frame_arena_prefix_span_impl(plo + off, len, op ? op : "prefix_sweep", /*filter_freelist_head=*/true);
}

uint32_t GpuMemory::frame_arena_ring_slot_bit(uint64_t va, uint64_t bytes) const noexcept {
    const Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !bytes || bytes > UINT64_MAX - va)
        return 0u;
    const uint32_t mask0 = m.frame_check_rings_active_mask.load(std::memory_order_acquire);
    if (!mask0)
        return 0u;
    const uint64_t end = va + bytes;
    const uint64_t rlo = m.frame_check_rings_lo.load(std::memory_order_acquire);
    const uint64_t rhi = m.frame_check_rings_hi.load(std::memory_order_acquire);
    // Reject spans extending outside the union of registered rings (including whole-C+D+E 174 MiB t20 descriptors).
    if (!rlo || va < rlo || end > rhi)
        return 0u;
    const Impl::FrameCommitWriterGuard writer_guard(m);
    uint32_t bit = 0u;
    const uint32_t active_mask = m.frame_check_rings_active_mask.load(std::memory_order_seq_cst);
    for (uint32_t r = 0; r < Impl::kMaxFrameArenaCheckRings; ++r) {
        if ((active_mask & (1u << r)) == 0u)
            continue;
        const Tier3SuffixRing& ring = m.frame_check_rings[r];
        if (!ring.stride || !ring.count)
            continue;
        const uint64_t r_end = ring.base + ring.stride * ring.count;
        // Require strict single-slot containment: whole-ring descriptors (e.g. Pool 3's 0x144e333c0 base V# spanning
        // all 3 slots) and whole-C+D+E (174 MiB) descriptors must never falsely pin a single slot.
        if (va < ring.base || end > r_end)
            continue;
        const uint32_t slot_lo = static_cast<uint32_t>((va - ring.base) / ring.stride);
        const uint32_t slot_hi = static_cast<uint32_t>((end - 1 - ring.base) / ring.stride);
        if (slot_lo == slot_hi && slot_lo < Impl::kMaxFrameSuffixRingSlots)
            bit = 1u << (r * Impl::kMaxFrameSuffixRingSlots + slot_lo);
        break;
    }
    return bit;
}

void GpuMemory::register_frame_arena_check_ring(FrameArenaCheckRingId id, uint64_t base, uint64_t stride,
                                                uint32_t count) noexcept {
    Impl& m = *impl_;
    const uint32_t r = static_cast<uint32_t>(id);
    if (r >= Impl::kMaxFrameArenaCheckRings || !base || !stride || !count || count > Impl::kMaxFrameSuffixRingSlots)
        return;
    if (stride > (UINT64_MAX - base) / count)
        return;
    // Lock-free idempotent fast path so per-frame rotation hooks never take state_mu once registered.
    bool already = false;
    {
        const Impl::FrameCommitWriterGuard writer_guard(m);
        const uint32_t active = m.frame_check_rings_active_mask.load(std::memory_order_seq_cst);
        already = (active & (1u << r)) != 0u && m.frame_check_rings[r].base == base &&
                  m.frame_check_rings[r].stride == stride && m.frame_check_rings[r].count == count;
    }
    if (__builtin_expect(already, 1))
        return;
    StateLockGuard lk(m.state_mu);
    m.install_frame_check_ring_locked(id, base, stride, count);
}

void GpuMemory::check_frame_arena_ring_rotate(FrameArenaCheckRingId id, uint32_t incoming_slot,
                                              uint64_t caller_pc) noexcept {
    Impl& m = *impl_;
    const bool chk_on = m.frame_suffix_check_enabled.load(std::memory_order_relaxed);
    const bool watch_on = m.mem_watch_count.load(std::memory_order_relaxed) != 0u;
    if (!chk_on && !watch_on)
        return;
    const uint32_t r = static_cast<uint32_t>(id);
    if (r >= Impl::kMaxFrameArenaCheckRings || incoming_slot >= Impl::kMaxFrameSuffixRingSlots)
        return;
    const Impl::FrameCommitWriterGuard writer_guard(m);
    const uint32_t active = m.frame_check_rings_active_mask.load(std::memory_order_seq_cst);
    if ((active & (1u << r)) != 0u) {
        const Tier3SuffixRing ring = m.frame_check_rings[r];
        if (ring.stride && ring.count && incoming_slot < ring.count) {
            m.frame_ring_cur_slot[r].store(incoming_slot, std::memory_order_release);
            m.frame_ring_rot_gen[r].fetch_add(1, std::memory_order_acq_rel);
            const uint64_t slot_va = ring.base + uint64_t(incoming_slot) * ring.stride;
            if (__builtin_expect(watch_on, 0)) {
                char op_buf[48]{};
                std::snprintf(op_buf, sizeof op_buf, "%s_slot%u", frame_arena_check_ring_name(id), incoming_slot);
                m.emit_mem_watch_hit_impl(MemWatchKind::RingRotate, slot_va, ring.stride, -1, 0, 0, op_buf, nullptr,
                                          caller_pc, nullptr, false);
            }
            if (!chk_on)
                return;
            if (ring.count >= 2u) {
                (void)m.check_frame_arena_ring_wrap_in_writer(r, incoming_slot, slot_va, ring.stride, caller_pc);
            } else {
                // 1-slot GPU-only intra-frame scratch ring (Range D Pool 4): Frame N is legitimately still in flight
                // on the GPU when gfxRangePool_RotateRings runs for Frame N+1 (grcGpuSubmit_RetireOlderFrame only
                // waits Frame N-1). Advance the monotonic rotation generation and verify every older generation
                // (`slot_gen + 2 <= new_gen`) has BOTH zero parked/pending Executes AND all GPU queues retired.
                const uint64_t new_gen = m.pool4_rot_gen.fetch_add(1, std::memory_order_acq_rel) + 1u;
                const uint32_t nq = std::min<uint32_t>(m.frame_suffix_reader_sem_count.load(std::memory_order_acquire),
                                                       Impl::kMaxFrameSuffixCheckQueues);
                const char* rname = frame_arena_check_ring_name(id);
                host::os::CheckedLockGuard plk(m.pool4_gen_mu);
                size_t keep = 0;
                for (size_t k = 0; k < m.pool4_gens.size(); ++k) {
                    auto& gs = m.pool4_gens[k];
                    if (gs.gen == 0 || gs.gen + 2u > new_gen) {
                        if (keep != k)
                            m.pool4_gens[keep] = gs;
                        ++keep;
                        continue;
                    }
                    if (gs.pending != 0u) {
                        m.frame_suffix_ring_wrap_checks.fetch_add(1, std::memory_order_relaxed);
                        m.frame_suffix_ring_wrap_hazards.fetch_add(1, std::memory_order_relaxed);
                        GpuMemory::FrameArenaRingReaderInfo rinfo{};
                        {
                            host::os::CheckedLockGuard rilk(m.frame_suffix_ring_reader_info_mu);
                            rinfo = m.frame_suffix_ring_reader_info[r][0];
                        }
                        DIAG(mem_frame_arena_ring_hazard,
                             "ring=%s ring_id=%u slot=0 queue=pending pending=%u va=0x%llx bytes=%llu caller=0x%llx "
                             "last_reader_gva=0x%llx last_reader_bytes=%llu last_reader_pso=%s "
                             "last_reader_slot_off=0x%x",
                             rname, r, gs.pending, static_cast<unsigned long long>(slot_va),
                             static_cast<unsigned long long>(ring.stride), static_cast<unsigned long long>(caller_pc),
                             static_cast<unsigned long long>(rinfo.gva), static_cast<unsigned long long>(rinfo.bytes),
                             rinfo.pso[0] ? rinfo.pso : "?", static_cast<unsigned>(rinfo.slot_off));
                        if (keep != k)
                            m.pool4_gens[keep] = gs;
                        ++keep;
                        continue;
                    }
                    bool all_done = true;
                    bool counted_check = false;
                    for (uint32_t q = 0; q < Impl::kMaxFrameSuffixCheckQueues; ++q) {
                        const uint64_t need = gs.reader_serial[q];
                        if (!need)
                            continue;
                        if (need <= gs.checked_serial[q])
                            continue;
                        if (q >= nq || !m.ctx.device) {
                            all_done = false;
                            continue;
                        }
                        if (!counted_check) {
                            m.frame_suffix_ring_wrap_checks.fetch_add(1, std::memory_order_relaxed);
                            counted_check = true;
                        }
                        VkSemaphore sem = m.frame_suffix_reader_sems[q].load(std::memory_order_acquire);
                        if (sem == VK_NULL_HANDLE) {
                            all_done = false;
                            continue;
                        }
                        uint64_t completed = 0;
                        if (vkGetSemaphoreCounterValue(m.ctx.device, sem, &completed) == VK_SUCCESS) {
                            if (completed < need) {
                                all_done = false;
                                m.frame_suffix_ring_wrap_hazards.fetch_add(1, std::memory_order_relaxed);
                                GpuMemory::FrameArenaRingReaderInfo rinfo{};
                                {
                                    host::os::CheckedLockGuard rilk(m.frame_suffix_ring_reader_info_mu);
                                    rinfo = m.frame_suffix_ring_reader_info[r][0];
                                }
                                DIAG(mem_frame_arena_ring_hazard,
                                     "ring=%s ring_id=%u slot=0 queue=%u reader_serial=%llu completed=%llu "
                                     "va=0x%llx bytes=%llu caller=0x%llx last_reader_gva=0x%llx "
                                     "last_reader_bytes=%llu last_reader_pso=%s last_reader_slot_off=0x%x",
                                     rname, r, q, static_cast<unsigned long long>(need),
                                     static_cast<unsigned long long>(completed),
                                     static_cast<unsigned long long>(slot_va),
                                     static_cast<unsigned long long>(ring.stride),
                                     static_cast<unsigned long long>(caller_pc),
                                     static_cast<unsigned long long>(rinfo.gva),
                                     static_cast<unsigned long long>(rinfo.bytes), rinfo.pso[0] ? rinfo.pso : "?",
                                     static_cast<unsigned>(rinfo.slot_off));
                            } else {
                                gs.checked_serial[q] = std::max(gs.checked_serial[q], need);
                            }
                        } else {
                            all_done = false;
                        }
                    }
                    if (!all_done) {
                        if (keep != k)
                            m.pool4_gens[keep] = gs;
                        ++keep;
                    }
                }
                m.pool4_gens.resize(keep);
            }
        }
    }
}

void GpuMemory::register_sub390_check_layout(uint64_t sub390_va, uint64_t sub390_size,
                                             const Sub390PrimaryPoolDesc* pools, size_t pool_count) noexcept {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    // Dekker-drain active frame_commit_writers before rewriting Sub390 pool metadata.
    m.frame_sub390_pool_count.store(0, std::memory_order_seq_cst);
    m.frame_sub390_check_lo.store(0, std::memory_order_seq_cst);
    m.frame_sub390_check_hi.store(0, std::memory_order_seq_cst);
    m.drain_frame_commit_writers();
    const size_t n = (pools && pool_count) ? std::min(pool_count, Impl::kMaxSub390PrimaryPools) : 0u;
    size_t kept = 0;
    uint32_t total_slots = 0;
    for (size_t i = 0; i < n; ++i) {
        if (pools[i].slot_base && pools[i].element_size && pools[i].element_count && pools[i].used_flags) {
            m.frame_sub390_pools[kept] = pools[i];
            m.frame_sub390_pool_bit_off[kept] = total_slots;
            total_slots += pools[i].element_count;
            ++kept;
        }
    }
    const uint32_t words = (total_slots + 63u) / 64u;
    if (words > 0) {
        m.frame_sub390_slot_published = std::make_unique<std::atomic<uint64_t>[]>(words);
        for (uint32_t w = 0; w < words; ++w)
            m.frame_sub390_slot_published[w].store(0, std::memory_order_relaxed);
        m.frame_sub390_slot_published_words = words;
        // Seed already-live slots as published; newly allocated slots later start at 0 until memory.sub390_commit runs.
        for (size_t pi = 0; pi < kept; ++pi) {
            const Sub390PrimaryPoolDesc& p = m.frame_sub390_pools[pi];
            const uint32_t bit_base = m.frame_sub390_pool_bit_off[pi];
            for (uint32_t s = 0; s < p.element_count; ++s) {
                if ((__atomic_load_n(&p.used_flags[s], __ATOMIC_ACQUIRE) & 1u) != 0u) {
                    const uint32_t idx = bit_base + s;
                    m.frame_sub390_slot_published[idx >> 6].fetch_or(1ull << (idx & 63u), std::memory_order_relaxed);
                }
            }
        }
    } else {
        m.frame_sub390_slot_published.reset();
        m.frame_sub390_slot_published_words = 0;
    }
    for (auto& pm : m.frame_sub390_pending_mm)
        pm = {};
    m.frame_sub390_pool_count.store(static_cast<uint32_t>(kept), std::memory_order_release);
    m.frame_sub390_sweep_pool_cursor.store(0, std::memory_order_relaxed);
    m.frame_sub390_sweep_slot_cursor.store(0, std::memory_order_relaxed);
    if (sub390_va && sub390_size) {
        m.frame_sub390_check_hi.store(sub390_va + sub390_size, std::memory_order_relaxed);
        m.frame_sub390_check_lo.store(sub390_va, std::memory_order_release);
    }
}

void GpuMemory::Impl::mark_sub390_slots_published(uint64_t lo, uint64_t hi) noexcept {
    if (lo >= hi)
        return;
    const uint32_t pc = std::min<uint32_t>(frame_sub390_pool_count.load(std::memory_order_acquire),
                                           static_cast<uint32_t>(kMaxSub390PrimaryPools));
    if (!pc || !frame_sub390_slot_published || frame_sub390_slot_published_words == 0)
        return;
    for (uint32_t pi = 0; pi < pc; ++pi) {
        const Sub390PrimaryPoolDesc& p = frame_sub390_pools[pi];
        if (!p.slot_base || !p.element_size || !p.element_count)
            continue;
        const uint64_t p_end = p.slot_base + uint64_t(p.element_size) * uint64_t(p.element_count);
        if (lo >= p_end || hi <= p.slot_base)
            continue;
        const uint32_t s0 =
            (lo <= p.slot_base) ? 0u : static_cast<uint32_t>((lo - p.slot_base) / uint64_t(p.element_size));
        const uint32_t s1 = std::min<uint32_t>(
            p.element_count,
            static_cast<uint32_t>((std::min(hi, p_end) - 1u - p.slot_base) / uint64_t(p.element_size)) + 1u);
        const uint32_t bit_base = frame_sub390_pool_bit_off[pi];
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t idx = bit_base + s;
            const uint32_t w = idx >> 6;
            if (w < frame_sub390_slot_published_words)
                frame_sub390_slot_published[w].fetch_or(1ull << (idx & 63u), std::memory_order_release);
        }
    }
}

uint64_t GpuMemory::note_frame_arena_ring_reader_queued(uint32_t slot_mask) noexcept {
    Impl& m = *impl_;
    if (!slot_mask || !m.frame_suffix_check_enabled.load(std::memory_order_relaxed))
        return 0;
    uint64_t stamped_pool4_gen = 0;
    constexpr uint32_t kPool4Ring = static_cast<uint32_t>(FrameArenaCheckRingId::RangeDPool4);
    for (uint32_t bit = 0; bit < Impl::kMaxFrameArenaCheckRings * Impl::kMaxFrameSuffixRingSlots; ++bit) {
        if ((slot_mask & (1u << bit)) == 0u)
            continue;
        const uint32_t r = bit / Impl::kMaxFrameSuffixRingSlots;
        const uint32_t s = bit % Impl::kMaxFrameSuffixRingSlots;
        if (r == kPool4Ring && s == 0u) {
            host::os::CheckedLockGuard plk(m.pool4_gen_mu);
            const uint64_t g = m.pool4_rot_gen.load(std::memory_order_acquire);
            Impl::Pool4GenSlot* found = nullptr;
            for (auto& gs : m.pool4_gens) {
                if (gs.gen == g) {
                    found = &gs;
                    break;
                }
            }
            if (!found) {
                m.pool4_gens.push_back(Impl::Pool4GenSlot{g});
                found = &m.pool4_gens.back();
            }
            ++found->pending;
            stamped_pool4_gen = g;
        } else {
            m.frame_suffix_ring_reader_gen[r][s].store(m.frame_ring_rot_gen[r].load(std::memory_order_acquire),
                                                       std::memory_order_relaxed);
            m.frame_suffix_ring_reader_cur[r][s].store(m.frame_ring_cur_slot[r].load(std::memory_order_acquire),
                                                       std::memory_order_relaxed);
            m.frame_suffix_ring_pending[r][s].fetch_add(1, std::memory_order_acq_rel);
        }
    }
    return stamped_pool4_gen;
}

void GpuMemory::note_frame_arena_ring_reader_submitted(uint32_t release_pending_mask, uint32_t reader_mask,
                                                       uint32_t vk_q, uint64_t vk_serial, uint64_t pool4_gen) noexcept {
    Impl& m = *impl_;
    const uint32_t pub_mask = release_pending_mask | reader_mask;
    if (!pub_mask || !m.frame_suffix_check_enabled.load(std::memory_order_relaxed))
        return;
    constexpr uint32_t kPool4Ring = static_cast<uint32_t>(FrameArenaCheckRingId::RangeDPool4);
    constexpr uint32_t kPool4Bit = 1u << (kPool4Ring * Impl::kMaxFrameSuffixRingSlots);
    // Publish vk_serial for every read/released slot BEFORE decrementing pending so there is never an unprotected gap
    // between Execute and vkQueueSubmit2.
    if ((pub_mask & kPool4Bit) != 0u) {
        host::os::CheckedLockGuard plk(m.pool4_gen_mu);
        const uint64_t g = pool4_gen ? pool4_gen : m.pool4_rot_gen.load(std::memory_order_acquire);
        Impl::Pool4GenSlot* found = nullptr;
        for (auto& gs : m.pool4_gens) {
            if (gs.gen == g) {
                found = &gs;
                break;
            }
        }
        if (!found) {
            m.pool4_gens.push_back(Impl::Pool4GenSlot{g});
            found = &m.pool4_gens.back();
        }
        if (vk_serial && vk_q < Impl::kMaxFrameSuffixCheckQueues)
            found->reader_serial[vk_q] = std::max(found->reader_serial[vk_q], vk_serial);
        if ((release_pending_mask & kPool4Bit) != 0u && pool4_gen != 0u && found->pending > 0u)
            --found->pending;
    }
    if (vk_serial && vk_q < Impl::kMaxFrameSuffixCheckQueues) {
        for (uint32_t bit = 0; bit < Impl::kMaxFrameArenaCheckRings * Impl::kMaxFrameSuffixRingSlots; ++bit) {
            if ((pub_mask & (1u << bit)) == 0u || (1u << bit) == kPool4Bit)
                continue;
            const uint32_t r = bit / Impl::kMaxFrameSuffixRingSlots;
            const uint32_t s = bit % Impl::kMaxFrameSuffixRingSlots;
            auto& cell = m.frame_suffix_ring_reader_serial[r][s][vk_q];
            uint64_t cur = cell.load(std::memory_order_relaxed);
            while (cur < vk_serial &&
                   !cell.compare_exchange_weak(cur, vk_serial, std::memory_order_release, std::memory_order_relaxed)) {
            }
        }
    }
    if (release_pending_mask) {
        for (uint32_t bit = 0; bit < Impl::kMaxFrameArenaCheckRings * Impl::kMaxFrameSuffixRingSlots; ++bit) {
            if ((release_pending_mask & (1u << bit)) == 0u || (1u << bit) == kPool4Bit)
                continue;
            const uint32_t r = bit / Impl::kMaxFrameSuffixRingSlots;
            const uint32_t s = bit % Impl::kMaxFrameSuffixRingSlots;
            auto& pend = m.frame_suffix_ring_pending[r][s];
            uint32_t p = pend.load(std::memory_order_acquire);
            while (p > 0 &&
                   !pend.compare_exchange_weak(p, p - 1, std::memory_order_release, std::memory_order_relaxed)) {
            }
        }
    }
}

void GpuMemory::note_frame_arena_ring_reader_cancelled(uint32_t slot_mask, uint64_t pool4_gen) noexcept {
    Impl& m = *impl_;
    if (!slot_mask)
        return;
    constexpr uint32_t kPool4Ring = static_cast<uint32_t>(FrameArenaCheckRingId::RangeDPool4);
    constexpr uint32_t kPool4Bit = 1u << (kPool4Ring * Impl::kMaxFrameSuffixRingSlots);
    if ((slot_mask & kPool4Bit) != 0u && pool4_gen != 0u) {
        host::os::CheckedLockGuard plk(m.pool4_gen_mu);
        for (auto it = m.pool4_gens.begin(); it != m.pool4_gens.end(); ++it) {
            if (it->gen == pool4_gen) {
                if (it->pending > 0u)
                    --it->pending;
                bool any_serial = false;
                for (uint32_t q = 0; q < Impl::kMaxFrameSuffixCheckQueues; ++q)
                    any_serial = any_serial || (it->reader_serial[q] != 0u);
                if (it->pending == 0u && !any_serial)
                    m.pool4_gens.erase(it);
                break;
            }
        }
    }
    for (uint32_t bit = 0; bit < Impl::kMaxFrameArenaCheckRings * Impl::kMaxFrameSuffixRingSlots; ++bit) {
        if ((slot_mask & (1u << bit)) == 0u || (1u << bit) == kPool4Bit)
            continue;
        const uint32_t r = bit / Impl::kMaxFrameSuffixRingSlots;
        const uint32_t s = bit % Impl::kMaxFrameSuffixRingSlots;
        auto& pend = m.frame_suffix_ring_pending[r][s];
        uint32_t p = pend.load(std::memory_order_acquire);
        while (p > 0 && !pend.compare_exchange_weak(p, p - 1, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }
}

void GpuMemory::note_frame_arena_ring_reader(uint64_t va, uint64_t bytes, uint32_t vk_q, uint64_t vk_serial) noexcept {
    if (!vk_serial || vk_q >= Impl::kMaxFrameSuffixCheckQueues)
        return;
    const uint32_t mask = frame_arena_ring_slot_bit(va, bytes);
    if (!mask)
        return;
    note_frame_arena_ring_reader_info(mask, va, bytes, nullptr, 0u);
    note_frame_arena_ring_reader_submitted(0u, mask, vk_q, vk_serial, 0u);
}

void GpuMemory::note_frame_arena_ring_reader_info(uint32_t slot_bit, uint64_t reader_gva, uint64_t reader_bytes,
                                                  const char* pso, uint32_t slot_off) const noexcept {
    const Impl& m = *impl_;
    if (!slot_bit || !m.frame_suffix_check_enabled.load(std::memory_order_relaxed))
        return;
    host::os::CheckedLockGuard rilk(m.frame_suffix_ring_reader_info_mu);
    for (uint32_t bit = 0; bit < Impl::kMaxFrameArenaCheckRings * Impl::kMaxFrameSuffixRingSlots; ++bit) {
        if ((slot_bit & (1u << bit)) == 0u)
            continue;
        const uint32_t r = bit / Impl::kMaxFrameSuffixRingSlots;
        const uint32_t s = bit % Impl::kMaxFrameSuffixRingSlots;
        auto& info = m.frame_suffix_ring_reader_info[r][s];
        info.gva = reader_gva;
        info.bytes = reader_bytes;
        info.slot_off = slot_off;
        if (pso && pso[0]) {
            std::snprintf(info.pso, sizeof(info.pso), "%s", pso);
        } else {
            info.pso[0] = '\0';
        }
    }
}

GpuMemory::FrameArenaRingReaderInfo GpuMemory::last_frame_arena_ring_reader_info(FrameArenaCheckRingId id,
                                                                                 uint32_t slot_idx) const noexcept {
    const Impl& m = *impl_;
    const uint32_t r = static_cast<uint32_t>(id);
    if (r >= Impl::kMaxFrameArenaCheckRings || slot_idx >= Impl::kMaxFrameSuffixRingSlots)
        return {};
    host::os::CheckedLockGuard rilk(m.frame_suffix_ring_reader_info_mu);
    return m.frame_suffix_ring_reader_info[r][slot_idx];
}

void GpuMemory::verify_frame_arena_suffix_span(uint64_t va, uint64_t bytes, const char* op, const char* pso,
                                               const char* stage) noexcept {
    Impl& m = *impl_;
    if (!m.frame_suffix_check_enabled.load(std::memory_order_relaxed) || !bytes)
        return;
    const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
    if (!slo)
        return;
    const uint64_t shi = m.frame_suffix_hi.load(std::memory_order_relaxed);
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : (va + bytes);
    if (va >= shi || end <= slo)
        return;
    // Unified host-import: CPU and GPU share physical pages directly; no separate VRAM target exists.
    if (!m.frame_suffix_dst_base.load(std::memory_order_acquire))
        return;

    const Impl::FrameCommitWriterGuard writer_guard(m);
    const uint64_t slo2 = m.frame_suffix_lo.load(std::memory_order_seq_cst);
    const uint64_t shi2 = m.frame_suffix_hi.load(std::memory_order_seq_cst);
    uint8_t* const suffix_dst2 = m.frame_suffix_dst_base.load(std::memory_order_seq_cst);
    if (suffix_dst2 && slo2 && slo2 < shi2) {
        const uint64_t olo = std::max(va, slo2);
        const uint64_t ohi = std::min(end, shi2);
        if (olo < ohi) {
            auto check_bytes_span = [&](uint64_t check_va, size_t check_bytes, const char* region,
                                        const uint8_t* live_flag, bool filter_sub390_aux_link, uint64_t aux_lo,
                                        uint64_t aux_hi) noexcept -> bool {
                const uint8_t* guest_ptr = reinterpret_cast<const uint8_t*>(check_va);
                const uint8_t* twin_ptr = suffix_dst2 + (check_va - slo2);
                alignas(32) uint8_t guest_pre[256]{};
                alignas(32) uint8_t twin_snap[256]{};
                alignas(32) uint8_t guest_post[256]{};
                auto read_once = [&]() noexcept -> int {
                    const uint64_t seq0 = m.frame_suffix_commit_seq.load(std::memory_order_acquire);
                    if (m.frame_suffix_active_commits.load(std::memory_order_seq_cst) != 0u)
                        return -1; // one or more suffix commit memcpys in progress
                    if (live_flag && (__atomic_load_n(live_flag, __ATOMIC_ACQUIRE) & 1u) == 0u)
                        return -1;
                    std::memcpy(guest_pre, guest_ptr, check_bytes);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    std::memcpy(twin_snap, twin_ptr, check_bytes);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    std::memcpy(guest_post, guest_ptr, check_bytes);
                    if (live_flag && (__atomic_load_n(live_flag, __ATOMIC_ACQUIRE) & 1u) == 0u)
                        return -1;
                    if (m.frame_suffix_active_commits.load(std::memory_order_seq_cst) != 0u ||
                        m.frame_suffix_commit_seq.load(std::memory_order_acquire) != seq0)
                        return -1; // commit landed concurrently
                    if (std::memcmp(guest_pre, guest_post, check_bytes) != 0)
                        return -1; // concurrent guest write or retirement in progress
                    return (std::memcmp(guest_pre, twin_snap, check_bytes) == 0) ? 0 : 1;
                };
                int res = read_once();
                if (res < 0)
                    return true;
                m.frame_suffix_spot_checks.fetch_add(1, std::memory_order_relaxed);
                if (__builtin_expect(res == 0, 1))
                    return true;
                alignas(32) uint8_t first_guest[256]{};
                std::memcpy(first_guest, guest_pre, check_bytes);
                for (int attempt = 0; attempt < 2; ++attempt) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    os::yield_thread();
                    res = read_once();
                    if (res <= 0 || std::memcmp(first_guest, guest_pre, check_bytes) != 0)
                        return true;
                }
                size_t start_off = 0;
                // Sub390 Pools 3, 10, and 18 auxiliary atPoolFreeLists retire nodes via atPool_ReturnFreeNode
                // (0x144ea5b89), writing an 8-byte intrusive next-free pointer inside [sub390_lo, sub390_hi) at +0..+7
                // of the retired node without publishing to VRAM. Skip that 8-byte freelist head while still checking
                // bytes +8..check_bytes for real missing commits.
                if (filter_sub390_aux_link && check_bytes >= 8u) {
                    uint64_t head_word = 0;
                    std::memcpy(&head_word, guest_pre, sizeof head_word);
                    if (head_word == 0ull || (head_word >= aux_lo && head_word < aux_hi))
                        start_off = 8u;
                }
                size_t diff_off = start_off;
                for (; diff_off < check_bytes; ++diff_off) {
                    if (guest_pre[diff_off] != twin_snap[diff_off])
                        break;
                }
                if (diff_off >= check_bytes)
                    return true;
                m.frame_suffix_spot_mismatches.fetch_add(1, std::memory_order_relaxed);
                DIAG(mem_frame_arena_suffix_mismatch,
                     "region=%s va=0x%llx bytes=%zu off=+0x%zx guest=0x%02x twin=0x%02x op=%s pso=%s stage=%s", region,
                     static_cast<unsigned long long>(check_va), check_bytes, diff_off,
                     static_cast<unsigned>(guest_pre[diff_off]), static_cast<unsigned>(twin_snap[diff_off]),
                     op ? op : "?", (pso && pso[0]) ? pso : "-", (stage && stage[0]) ? stage : "-");
                if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
                    m.emit_mem_watch_hit_impl(MemWatchKind::Mismatch, check_va + diff_off, check_bytes - diff_off, -1,
                                              0, 0, op ? op : "suffix_parity", pso, 0, guest_pre + diff_off, false);
                }
                return false;
            };

            // Sub390 primary pools (0x140cc0f80): retired slots hold intrusive CPU freelist links written by
            // gfxSub390_RetireFrameSlots (0x145244e6d), so check live slots (`used_flags[slot] & 1`) only.
            bool handled_sub390_primary = false;
            const uint32_t pc = std::min<uint32_t>(m.frame_sub390_pool_count.load(std::memory_order_acquire),
                                                   static_cast<uint32_t>(Impl::kMaxSub390PrimaryPools));
            for (uint32_t pi = 0; pi < pc; ++pi) {
                const Sub390PrimaryPoolDesc& p = m.frame_sub390_pools[pi];
                const uint64_t p_bytes = uint64_t(p.element_size) * uint64_t(p.element_count);
                if (!p.slot_base || !p_bytes || olo < p.slot_base || olo >= p.slot_base + p_bytes)
                    continue;
                handled_sub390_primary = true;
                char reg_buf[24];
                std::snprintf(reg_buf, sizeof reg_buf, "sub390_p%u", pi);
                const uint32_t s0 = static_cast<uint32_t>((olo - p.slot_base) / p.element_size);
                const uint64_t span_hi = std::min(ohi, p.slot_base + p_bytes);
                const uint32_t s_end = std::min<uint32_t>(
                    p.element_count,
                    static_cast<uint32_t>((span_hi - p.slot_base + p.element_size - 1) / p.element_size));
                const uint32_t s_cap = std::min<uint32_t>(s_end, s0 + 128u);
                size_t checked_total = 0;
                for (uint32_t s = s0; s < s_cap && checked_total < 256u; ++s) {
                    if ((__atomic_load_n(&p.used_flags[s], __ATOMIC_ACQUIRE) & 1u) == 0u)
                        continue;
                    const uint64_t slot_lo = std::max(olo, p.slot_base + uint64_t(s) * p.element_size);
                    const uint64_t slot_hi = std::min(span_hi, p.slot_base + uint64_t(s + 1u) * p.element_size);
                    if (slot_lo >= slot_hi)
                        continue;
                    const size_t n = static_cast<size_t>(std::min<uint64_t>(slot_hi - slot_lo, 256u - checked_total));
                    if (!check_bytes_span(slot_lo, n, reg_buf, &p.used_flags[s], false, 0, 0))
                        break;
                    checked_total += n;
                }
                break;
            }
            if (!handled_sub390_primary) {
                const char* region = "fixed";
                bool skip_multi_slot_ring = false;
                bool is_sub390_aux = false;
                const uint64_t aux_lo = m.frame_sub390_check_lo.load(std::memory_order_acquire);
                const uint64_t aux_hi = aux_lo ? m.frame_sub390_check_hi.load(std::memory_order_relaxed) : 0;
                if (aux_lo < aux_hi && olo >= aux_lo && olo < aux_hi) {
                    region = "sub390_aux";
                    is_sub390_aux = true;
                } else {
                    const uint32_t rc = std::min<uint32_t>(m.frame_suffix_ring_count.load(std::memory_order_acquire),
                                                           static_cast<uint32_t>(Impl::kMaxFrameSuffixRings));
                    for (uint32_t r = 0; r < rc; ++r) {
                        const Tier3SuffixRing& ring = m.frame_suffix_rings[r];
                        const uint64_t r_end = ring.base + ring.stride * ring.count;
                        if (ring.stride && ring.count && olo >= ring.base && olo < r_end) {
                            // Whole-ring V# rooted at slot 0 spanning multiple ring slots (e.g. Pool 3's 0x144e333c0
                            // base V#): byte +0 is slot 0, which the CPU is legitimately building for frame N+1 while
                            // this GPU submission dynamically indexes slot 1 or 2.
                            if (ohi > ring.base + ((olo - ring.base) / ring.stride + 1u) * ring.stride) {
                                skip_multi_slot_ring = true;
                            } else {
                                region = (r == 0) ? "pool2" : (r == 1) ? "pool3" : "ring";
                            }
                            break;
                        }
                    }
                }
                if (!skip_multi_slot_ring) {
                    const size_t check_bytes = static_cast<size_t>(std::min<uint64_t>(ohi - olo, 256u));
                    (void)check_bytes_span(olo, check_bytes, region, nullptr, is_sub390_aux, aux_lo, aux_hi);
                }
            }
        }
    }
}

} // namespace host::gfx::memory
