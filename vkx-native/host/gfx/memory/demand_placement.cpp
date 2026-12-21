// Demand-backed slot 2 resource heap (GFX_DEMAND_SLOT2): a PROT_NONE reservation whose 64 MiB chunks are placed in
// the card's CPU-visible memory while the game's live allocations cover them (app/slot2_demand.h decides which).
//
// One non-sparse buffer per committed span: the driver places no sparse buffer in its CPU-visible memory type (RTX
// 5080, 620.73: memoryTypeBits 0x2 for every SPARSE_BINDING buffer; slot2_sparse_rebar_placed_64m_chunk_hardware_probe
// in tests/test_ae_tier_policy.cpp), so every allocation must lie inside one span to keep one device address.

#include "gfx/memory/gpu_memory_internal.h"

namespace host::gfx::memory {

namespace {
constexpr uint64_t kChunk = GpuMemory::kDemandChunkBytes;
} // namespace

void GpuMemory::set_demand_resource_heap(bool on, bool prefer_wpool) {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    m.demand_resource_heap = on;
    m.prefer_wpool_before_demand = on && prefer_wpool;
}

void GpuMemory::set_force_demand_resource_heap_for_test(bool on) noexcept {
    if (!impl_)
        return;
    StateLockGuard lk(impl_->state_mu);
    impl_->force_demand_for_test = on;
    impl_->demand_resource_heap = on;
}

bool GpuMemory::demand_resource_heap(uint64_t& base, uint64_t& bytes) const {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    if (!m.demand_rs)
        return false;
    base = m.demand_rs->base;
    bytes = m.demand_rs->size;
    return true;
}

// The heap's pages are all mapped: replace the frame file under them with a PROT_NONE reservation (what the CPU
// reaches there from now on is only a committed span). Its frames stay the region's, marked as behind a placed mapping
// (M18) as the whole-pool placement marks them.
bool GpuMemory::Impl::reserve_demand_region_locked(RegionState* rs) {
    const bool can_demand =
        (!unified_memory || force_demand_for_test) && !demand_rs &&
        ((has_placed && rebar_type != UINT32_MAX && rebar_heap != UINT32_MAX) ||
         (!has_placed && unified_import_mode == UnifiedImportMode::HostPointer) || force_demand_for_test);
    if (!can_demand)
        return false;
    const uint64_t lo = rs->base, hi = rs->base + rs->size;
    assert_m9_placed(rs, lo, hi, rs->cls.pool);
    reserve_inaccessible(rs, lo, hi);
    if (guard::installed())
        guard::forget_pages(lo, (hi - lo) / kSub);
    for (uint64_t p = 0; p < rs->npages; ++p)
        if (const uint32_t f = rs->frames[p]) {
            ++frames[f].tier2_placed;
            rs->demand_frames.push_back(f);
        }
    rs->demand_chunk_count = static_cast<uint32_t>((rs->size + kChunk - 1) / kChunk);
    rs->demand_chunks = std::make_unique<std::atomic<PlacedBuffer*>[]>(rs->demand_chunk_count);
    for (uint32_t c = 0; c < rs->demand_chunk_count; ++c)
        rs->demand_chunks[c].store(nullptr, std::memory_order_relaxed);
    rs->demand_seeded.assign(rs->demand_chunk_count, 0);
    rs->demand_cpu_only.assign(rs->demand_chunk_count, 0);
    rs->demand_cpu_only_readers.assign(rs->demand_chunk_count, 0);
    rs->demand_cpu_only_gen.assign(rs->demand_chunk_count, 0);
    rs->demand_cpu_only_spans.clear();
    rs->demand_cpu_only_live_extents.clear();
    rs->next_demand_cpu_only_alloc_gen = 1;
    rs->demand_closing = false;
    rs->demand_gen = next_demand_gen++;
    rs->pool_demand = true;
    demand_rs = rs;
    directory.set_slot2_range(rs->base, rs->size, /*demand=*/true);
    slot2_checking.set_range(rs->base, rs->size);
    st.slot2_demand_virtual_bytes = rs->size;
    return true;
}

bool GpuMemory::commit_demand_span(uint64_t va, uint64_t bytes) {
    Impl& m = *impl_;
    StateLock lk(m.state_mu);
    RegionState* rs = m.demand_rs;
    if (!rs || rs->dead.load())
        stop("demand slot 2 span 0x%llx (+0x%llx) committed with no demand-backed heap",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
    if (rs->demand_closing)
        return false;
    if (va < rs->base || va - rs->base >= rs->size)
        stop("demand slot 2 span 0x%llx (+0x%llx) is outside %s (0x%llx +0x%llx)", static_cast<unsigned long long>(va),
             static_cast<unsigned long long>(bytes), rs->cls.pool, static_cast<unsigned long long>(rs->base),
             static_cast<unsigned long long>(rs->size));
    const uint64_t off = va - rs->base;
    if (!bytes || off % kChunk || bytes > rs->size - off || (bytes % kChunk && off + bytes != rs->size))
        stop("demand slot 2 span 0x%llx (+0x%llx) is not whole chunks of %s (0x%llx +0x%llx)",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), rs->cls.pool,
             static_cast<unsigned long long>(rs->base), static_cast<unsigned long long>(rs->size));
    RegionState* const rs0 = rs;
    const uint64_t gen0 = rs->demand_gen;
    const uint64_t c0 = off / kChunk, c1 = (off + bytes - 1) / kChunk;
    m.snapshot_cv.wait(lk, [&]() HOST_REQUIRES(m.state_mu) {
        if (m.demand_rs != rs0 || rs0->dead.load() || rs0->demand_closing || rs0->demand_gen != gen0)
            return true;
        for (uint64_t c = c0; c <= c1; ++c)
            if (c < rs0->demand_cpu_only.size() && rs0->demand_cpu_only[c] == 2)
                return false;
        return true;
    });
    rs = m.demand_rs;
    if (!rs || rs != rs0 || rs->dead.load() || rs->demand_closing || rs->demand_gen != gen0 || m.lookup(va) != rs0)
        return false;
    for (uint64_t c = c0; c <= c1; ++c)
        if (rs->demand_chunks[c].load(std::memory_order_relaxed) || rs->demand_cpu_only[c])
            stop("demand slot 2 span 0x%llx (+0x%llx): chunk %llu is already committed",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
                 static_cast<unsigned long long>(c));
    PlacedAllocFailure fail{};
    PlacedBuffer* pb = m.allocate_placed_pool_locked(va, bytes, rs->cls.pool, &fail);
    if (!pb) {
        // Only invoke OOM recovery / live-budget tightening on real driver vkAllocateMemory OOM, never on static
        // capability or BAR-size refusals (no_rebar_placed, bar_size_cap, etc.).
        const bool driver_oom =
            fail.reason && std::strcmp(fail.reason, "vkAllocateMemory") == 0 &&
            (fail.vk_result == VK_ERROR_OUT_OF_DEVICE_MEMORY || fail.vk_result == VK_ERROR_OUT_OF_HOST_MEMORY);
        if (driver_oom) {
            uint64_t freed_bytes = 0;
            (void)m.make_room_locked(&lk, bytes, /*for_tier1_page=*/false, &freed_bytes);
            // Re-validate demand_rs, generation, and chunk slots because make_room_locked drops state_mu.
            rs = m.demand_rs;
            if (!rs || rs != rs0 || rs->dead.load() || rs->demand_closing || rs->demand_gen != gen0 ||
                m.lookup(va) != rs0)
                return false;
            for (uint64_t c = c0; c <= c1; ++c)
                if (rs->demand_chunks[c].load(std::memory_order_relaxed) || rs->demand_cpu_only[c])
                    stop("demand slot 2 span 0x%llx (+0x%llx): chunk %llu became committed during VRAM recovery",
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
                         static_cast<unsigned long long>(c));
            ++m.st.slot2_vram_reclaim_retries;
            PlacedAllocFailure retry_fail{};
            pb = m.allocate_placed_pool_locked(va, bytes, rs->cls.pool, &retry_fail);
            if (pb) {
                ++m.st.vram_oom_recoveries;
                m.emit_vram_oom_diag_locked("demand_slot2", "recovered", bytes, fail.reason, fail.vk_result,
                                            freed_bytes);
            } else {
                const VkResult retry_oom_result =
                    (retry_fail.reason && std::strcmp(retry_fail.reason, "vkAllocateMemory") == 0)
                        ? retry_fail.vk_result
                        : VK_SUCCESS;
                m.note_oom_retry_result_locked(bytes, freed_bytes, retry_oom_result, /*for_tier1_page=*/false);
                fail = retry_fail;
            }
        }
        if (!pb) {
            PlacedAllocFailure sys_fail{};
            pb = m.allocate_placed_locked(va, bytes, rs->cls.pool, /*use_sysmem=*/true, &sys_fail);
            if (pb) {
                ++m.st.slot2_sysmem_fallbacks;
                DIAG(gfx_vram_fallback, "va=0x%llx bytes=%llu pool=%s reason=%s vk_result=%d os_error=%d",
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), rs->cls.pool,
                     fail.reason, static_cast<int>(fail.vk_result), fail.os_error);
            } else {
                m.emit_vram_oom_diag_locked("demand_slot2", "fatal", bytes, fail.reason, fail.vk_result, 0);
                stop("demand slot 2 span 0x%llx (+0x%llx MiB) of %s could not be placed in VRAM (%s, VkResult %d, "
                     "os_error=%d) or host-visible sysmem (%s, VkResult %d, os_error=%d)",
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes >> 20), rs->cls.pool,
                     fail.reason, static_cast<int>(fail.vk_result), fail.os_error, sys_fail.reason,
                     static_cast<int>(sys_fail.vk_result), sys_fail.os_error);
            }
        }
    }
    // Fresh card memory holds anything: at a chunk's first commit copy_frame_data_locked writes/zeros the whole chunk
    // from the frame file (avoiding a redundant WC ReBAR memset); a later re-commit of an already-seeded chunk follows
    // a free of everything in it, so zero it once here.
    for (uint64_t c = c0; c <= c1; ++c) {
        const uint64_t clo = rs->base + c * kChunk;
        const uint64_t chi = std::min(clo + kChunk, rs->base + rs->size);
        if (!rs->demand_seeded[c]) {
            rs->demand_seeded[c] = 1;
            m.copy_frame_data_locked(rs, clo, chi);
        } else {
            std::memset(reinterpret_cast<void*>(clo), 0, chi - clo);
        }
    }
    pb->alloc_gen = rs->next_demand_gpu_alloc_gen++;
    for (uint64_t c = c0; c <= c1; ++c)
        rs->demand_chunks[c].store(pb, std::memory_order_release);
    m.note_device_span_change();
    {
        StorageObject obj{};
        obj.guest_va = pb->va;
        obj.bytes = pb->size;
        obj.buffer = pb->buffer;
        obj.buffer_offset = 0;
        obj.device_address = pb->device_address;
        obj.storage_class = pb->is_sysmem ? StorageClass::HostHeap : StorageClass::MappedCard;
        obj.kind = StorageKind::ResourceHeap;
        obj.row = Row::Shared;
        obj.rs = rs;
        m.directory.set_slot2_chunk(obj);
    }
    m.slot2_checking.note_span_mapped(pb->va, pb->device_address, pb->size);
    m.diag_map(pb->va, pb->size, pb->device_address, pb->pool);
    ++m.st.slot2_demand_commits;
    m.st.slot2_demand_live_bytes += bytes;
    m.st.slot2_demand_peak_bytes = std::max(m.st.slot2_demand_peak_bytes, m.st.slot2_demand_live_bytes);
    return true;
}

void GpuMemory::release_demand_span(uint64_t va) {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    RegionState* rs = m.demand_rs;
    const uint64_t c = rs && va >= rs->base ? (va - rs->base) / kChunk : UINT64_MAX;
    PlacedBuffer* pb = c < (rs ? rs->demand_chunk_count : 0) ? rs->demand_chunks[c].load() : nullptr;
    if (!pb || pb->va != va)
        stop("demand slot 2 span released at 0x%llx, where no span starts", static_cast<unsigned long long>(va));
    for (uint64_t k = c; k <= (pb->va + pb->size - 1 - rs->base) / kChunk; ++k)
        rs->demand_chunks[k].store(nullptr, std::memory_order_release);
    const uint64_t seq = m.unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (m.unmap_listener)
        m.pending_unmaps.push_back({pb->va, pb->size, seq});
    m.note_device_span_change();
    m.directory.clear_slot2_chunk(pb->va, pb->size);
    m.slot2_checking.note_span_unmapped(pb->va);
    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
        m.emit_mem_watch_hit_impl(MemWatchKind::Unmap, pb->va, pb->size, -1, 0, 0, "release_demand_span", nullptr, 0,
                                  nullptr, false);
    }
    m.st.slot2_demand_live_bytes -= pb->size;
    ++m.st.slot2_demand_releases;
    m.unmap_placed_locked(pb, false, nullptr); // UNMAP_RESERVE: PROT_NONE again, before anything maps there anew
    m.destroy_placed_later(pb);                // the buffer and its memory outlive the GPU work queued so far
}

bool GpuMemory::commit_demand_cpu_only_span(uint64_t va, uint64_t bytes, bool suballocated) {
    Impl& m = *impl_;
    StateLock lk(m.state_mu);
    RegionState* rs = m.demand_rs;
    if (!rs || rs->dead.load())
        stop("demand slot 2 CPU-only span 0x%llx (+0x%llx) committed with no demand-backed heap",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
    if (rs->demand_closing)
        return false;
    if (va < rs->base || va - rs->base >= rs->size)
        stop("demand slot 2 CPU-only span 0x%llx (+0x%llx) is outside %s (0x%llx +0x%llx)",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), rs->cls.pool,
             static_cast<unsigned long long>(rs->base), static_cast<unsigned long long>(rs->size));
    const uint64_t off = va - rs->base;
    if (!bytes || off % kChunk || bytes > rs->size - off || (bytes % kChunk && off + bytes != rs->size))
        stop("demand slot 2 CPU-only span 0x%llx (+0x%llx) is not whole chunks of %s (0x%llx +0x%llx)",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), rs->cls.pool,
             static_cast<unsigned long long>(rs->base), static_cast<unsigned long long>(rs->size));
    RegionState* const rs0 = rs;
    const uint64_t gen0 = rs->demand_gen;
    const uint64_t c0 = off / kChunk, c1 = (off + bytes - 1) / kChunk;
    m.snapshot_cv.wait(lk, [&]() HOST_REQUIRES(m.state_mu) {
        if (m.demand_rs != rs0 || rs0->dead.load() || rs0->demand_closing || rs0->demand_gen != gen0)
            return true;
        for (uint64_t c = c0; c <= c1; ++c)
            if (c < rs0->demand_cpu_only.size() && rs0->demand_cpu_only[c] == 2)
                return false;
        return true;
    });
    rs = m.demand_rs;
    if (!rs || rs != rs0 || rs->dead.load() || rs->demand_closing || rs->demand_gen != gen0 || m.lookup(va) != rs0)
        return false;
    for (uint64_t c = c0; c <= c1; ++c)
        if (rs->demand_chunks[c].load(std::memory_order_relaxed) || rs->demand_cpu_only[c])
            stop("demand slot 2 CPU-only span 0x%llx (+0x%llx): chunk %llu is already committed",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes),
                 static_cast<unsigned long long>(c));
    if (os::commit(va, bytes, os::Access::read_write) != os::VmResult::ok)
        stop("demand slot 2 CPU-only commit at 0x%llx (+0x%llx) failed (error %d)", static_cast<unsigned long long>(va),
             static_cast<unsigned long long>(bytes), os::vm_error());
    for (uint64_t c = c0; c <= c1; ++c) {
        const uint64_t clo = rs->base + c * kChunk;
        const uint64_t chi = std::min(clo + kChunk, rs->base + rs->size);
        if (!rs->demand_seeded[c]) {
            rs->demand_seeded[c] = 1;
            m.copy_frame_data_locked(rs, clo, chi);
        }
        rs->demand_cpu_only[c] = 1;
        if (c < rs->demand_cpu_only_gen.size())
            ++rs->demand_cpu_only_gen[c];
    }
    rs->demand_cpu_only_spans[va] = bytes;
    if (!suballocated)
        rs->demand_cpu_only_insert_live_range_locked(va, bytes);
    {
        StorageObject obj{};
        obj.guest_va = va;
        obj.bytes = bytes;
        obj.buffer = VK_NULL_HANDLE;
        obj.buffer_offset = 0;
        obj.device_address = 0;
        obj.storage_class = StorageClass::CpuOnly;
        obj.kind = StorageKind::ResourceHeap;
        obj.row = Row::Shared;
        obj.rs = rs;
        m.directory.set_slot2_chunk(obj);
    }
    ++m.st.slot2_cpu_only_commits;
    m.st.slot2_cpu_only_live_bytes += bytes;
    m.st.slot2_cpu_only_peak_bytes = std::max(m.st.slot2_cpu_only_peak_bytes, m.st.slot2_cpu_only_live_bytes);
    return true;
}

void GpuMemory::release_demand_cpu_only_span(uint64_t va) {
    Impl& m = *impl_;
    StateLock lk(m.state_mu);
    RegionState* rs = m.demand_rs;
    auto it = rs ? rs->demand_cpu_only_spans.find(va) : std::unordered_map<uint64_t, uint64_t>::iterator{};
    if (!rs || it == rs->demand_cpu_only_spans.end())
        stop("demand slot 2 CPU-only span released at 0x%llx, where no CPU-only span starts",
             static_cast<unsigned long long>(va));
    const uint64_t bytes = it->second;
    rs->demand_cpu_only_spans.erase(it);
    const uint64_t c0 = (va - rs->base) / kChunk;
    const uint64_t c1 = (va + bytes - 1 - rs->base) / kChunk;
    // Retire all live sub-extents in [va, va + bytes) and mark draining (2) FIRST so new detile readers and Slot-70
    // cache-hit checks stop accepting this span immediately; wait for all active off-lock detile readers on [c0, c1]
    // before remapping PROT_NONE.
    rs->demand_cpu_only_erase_live_range_locked(va, bytes);
    for (uint64_t c = c0; c <= c1; ++c) {
        rs->demand_cpu_only[c] = 2;
        if (c < rs->demand_cpu_only_gen.size())
            ++rs->demand_cpu_only_gen[c];
    }
    m.snapshot_cv.wait(lk, [&] {
        for (uint64_t c = c0; c <= c1; ++c)
            if (c < rs->demand_cpu_only_readers.size() && rs->demand_cpu_only_readers[c] != 0)
                return false;
        return true;
    });
    m.directory.clear_slot2_chunk(va, bytes);
    const uint64_t seq = m.unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (m.unmap_listener)
        m.pending_unmaps.push_back({va, bytes, seq});
    if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
        m.emit_mem_watch_hit_impl(MemWatchKind::Unmap, va, bytes, -1, 0, 0, "release_demand_cpu_only", nullptr, 0,
                                  nullptr, false);
    }
    (void)os::release(va, bytes);
    for (uint64_t c = c0; c <= c1; ++c) {
        rs->demand_cpu_only[c] = 0;
        if (c < rs->demand_cpu_only_gen.size())
            ++rs->demand_cpu_only_gen[c];
    }
    m.snapshot_cv.notify_all();
    m.st.slot2_cpu_only_live_bytes =
        m.st.slot2_cpu_only_live_bytes >= bytes ? m.st.slot2_cpu_only_live_bytes - bytes : 0;
    ++m.st.slot2_cpu_only_releases;
}

bool GpuMemory::publish_demand_cpu_only_subrange(uint64_t va, uint64_t bytes) {
    if (!bytes)
        return false;
    Impl& m = *impl_;
    StateLock lk(m.state_mu);
    RegionState* rs = m.demand_rs;
    if (!rs || rs->dead.load() || rs->demand_closing || va < rs->base || bytes > rs->base + rs->size - va)
        return false;
    const uint64_t c0 = (va - rs->base) / kChunk;
    const uint64_t c1 = (va + bytes - 1 - rs->base) / kChunk;
    for (uint64_t c = c0; c <= c1; ++c) {
        if (c >= rs->demand_cpu_only.size() || rs->demand_cpu_only[c] != 1)
            return false;
    }
    rs->demand_cpu_only_insert_live_range_locked(va, bytes);
    return true;
}

void GpuMemory::invalidate_demand_cpu_only_subrange(uint64_t va, uint64_t bytes) {
    if (!bytes)
        return;
    Impl& m = *impl_;
    StateLock lk(m.state_mu);
    RegionState* rs = m.demand_rs;
    if (!rs || rs->dead.load() || rs->demand_closing || va < rs->base || bytes > rs->base + rs->size - va)
        return;
    RegionState* const rs0 = rs;
    const uint64_t gen0 = rs->demand_gen;
    const uint64_t c0 = (va - rs->base) / kChunk;
    const uint64_t c1 = (va + bytes - 1 - rs->base) / kChunk;
    // 1. FIRST retire [va, va + bytes) from live sub-extents under state_mu so NO new detile reader or Slot-70
    //    is_backing_mapped() check can accept this freed sub-allocation from this moment onward.
    rs->demand_cpu_only_erase_live_range_locked(va, bytes);
    // 2. Wait for active off-lock detile readers on the chunk(s) covering this freed sub-allocation to drain to 0
    //    before returning so the sub-allocator never hands [va, va + bytes) to a new occupant mid-snapshot.
    m.snapshot_cv.wait(lk, [&]() HOST_REQUIRES(m.state_mu) {
        if (m.demand_rs != rs0 || rs0->dead.load() || rs0->demand_closing || rs0->demand_gen != gen0)
            return true;
        for (uint64_t c = c0; c <= c1; ++c)
            if (c < rs0->demand_cpu_only_readers.size() && rs0->demand_cpu_only_readers[c] != 0)
                return false;
        return true;
    });
    // 3. Emit the exact freed [va, va + bytes) extent into pending_unmaps for Slot-70 eviction.
    const uint64_t seq = m.unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (m.unmap_listener)
        m.pending_unmaps.push_back({va, bytes, seq});
}

DemandCpuOnlyIdentity GpuMemory::snapshot_demand_cpu_only_identity(uint64_t va, uint64_t bytes) const {
    DemandCpuOnlyIdentity out{};
    if (!bytes)
        return out;
    const Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    RegionState* rs = m.lookup(va);
    if (!rs || rs->dead.load() || bytes > rs->size - (va - rs->base)) {
        if (m.demand_resource_heap)
            out.is_demand_cpu_only = true;
        return out;
    }
    if (!rs->pool_demand) {
        if (m.demand_resource_heap && rs->cls.resource_heap)
            out.is_demand_cpu_only = true;
        return out;
    }
    const uint64_t c0 = (va - rs->base) / kChunk;
    const uint64_t c1 = (va + bytes - 1 - rs->base) / kChunk;
    bool all_gpu_placed = true;
    for (uint64_t c = c0; c <= c1; ++c) {
        if (c >= rs->demand_chunk_count || !rs->demand_chunks[c].load(std::memory_order_acquire)) {
            all_gpu_placed = false;
            break;
        }
    }
    if (all_gpu_placed)
        return out;
    out.is_demand_cpu_only = true;
    out.region_gen = rs->demand_gen;
    if (rs->demand_closing)
        return out;
    for (uint64_t c = c0; c <= c1; ++c) {
        if (c >= rs->demand_cpu_only.size() || rs->demand_cpu_only[c] != 1)
            return out;
    }
    uint64_t ext_gen = 0;
    if (!rs->demand_cpu_only_live_coverage_locked(va, bytes, &ext_gen))
        return out;
    out.live = true;
    out.chunk_gen_hash = rs->hash_demand_cpu_only_chunk_gens_locked(c0, c1);
    out.extent_gen = ext_gen;
    return out;
}

void GpuMemory::Impl::release_demand_spans_locked(RegionState* rs, bool now, StateLock* lk) {
    // Reject any concurrent commit_demand_span / commit_demand_cpu_only_span BEFORE dropping state_mu in
    // snapshot_cv.wait so no new span can slip in after cpu_only_spans is moved out.
    rs->demand_closing = true;
    rs->demand_cpu_only_live_extents.clear();
    if (lk)
        snapshot_cv.notify_all();
    auto cpu_only_spans = std::move(rs->demand_cpu_only_spans);
    rs->demand_cpu_only_spans.clear();
    std::vector<std::pair<uint64_t, uint64_t>> owned_chunks;
    owned_chunks.reserve(cpu_only_spans.size());
    for (const auto& [sva, sbytes] : cpu_only_spans) {
        const uint64_t c0 = (sva - rs->base) / kChunk;
        const uint64_t c1 = (sva + sbytes - 1 - rs->base) / kChunk;
        owned_chunks.emplace_back(c0, c1);
        for (uint64_t c = c0; c <= c1 && c < rs->demand_cpu_only.size(); ++c) {
            rs->demand_cpu_only[c] = 2;
            if (c < rs->demand_cpu_only_gen.size())
                ++rs->demand_cpu_only_gen[c];
        }
    }
    if (lk) {
        // Wait for active detile readers on our spans AND any concurrent release_demand_cpu_only_span draining others.
        snapshot_cv.wait(*lk, [&] {
            for (const auto& [c0, c1] : owned_chunks) {
                for (uint64_t c = c0; c <= c1 && c < rs->demand_cpu_only_readers.size(); ++c)
                    if (rs->demand_cpu_only_readers[c] != 0)
                        return false;
            }
            for (size_t c = 0; c < rs->demand_cpu_only.size(); ++c) {
                if (rs->demand_cpu_only[c] != 2)
                    continue;
                bool ours = false;
                for (const auto& [c0, c1] : owned_chunks) {
                    if (c >= c0 && c <= c1) {
                        ours = true;
                        break;
                    }
                }
                if (!ours)
                    return false;
            }
            return true;
        });
    }
    for (const auto& [sva, sbytes] : cpu_only_spans) {
        directory.clear_slot2_chunk(sva, sbytes);
        if (!now && unmap_listener) {
            const uint64_t seq = unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
            pending_unmaps.push_back({sva, sbytes, seq});
        }
        (void)os::release(sva, sbytes);
        st.slot2_cpu_only_live_bytes =
            st.slot2_cpu_only_live_bytes >= sbytes ? st.slot2_cpu_only_live_bytes - sbytes : 0;
        ++st.slot2_cpu_only_releases;
    }
    for (const auto& [c0, c1] : owned_chunks) {
        for (uint64_t c = c0; c <= c1 && c < rs->demand_cpu_only.size(); ++c) {
            rs->demand_cpu_only[c] = 0;
            if (c < rs->demand_cpu_only_gen.size())
                ++rs->demand_cpu_only_gen[c];
        }
    }
    if (lk)
        snapshot_cv.notify_all();
    for (uint32_t c = 0; c < rs->demand_chunk_count; ++c) {
        PlacedBuffer* pb = rs->demand_chunks[c].load(std::memory_order_relaxed);
        if (!pb)
            continue;
        for (uint32_t k = c; k < rs->demand_chunk_count && rs->demand_chunks[k].load() == pb; ++k)
            rs->demand_chunks[k].store(nullptr, std::memory_order_release);
        note_device_span_change();
        directory.clear_slot2_chunk(pb->va, pb->size);
        slot2_checking.note_span_unmapped(pb->va);
        st.slot2_demand_live_bytes -= pb->size;
        ++st.slot2_demand_releases;
        if (now) {
            free_placed_now(pb);
        } else {
            unmap_placed_locked(pb, false, nullptr);
            destroy_placed_later(pb);
        }
    }
}

// The heap goes whole or not at all, as the whole-pool placement: its spans leave the card, and the frame file is
// mapped there again so the CPU side's own unmapping finds what it mapped.
void GpuMemory::Impl::teardown_demand_region_locked(RegionState* rs, uint64_t lo, uint64_t hi, bool releasing,
                                                    StateLock* lk) {
    if (!releasing && (lo > rs->base || hi < rs->base + rs->size))
        stop("part of %s is unmapped at 0x%llx (+0x%llx) while the heap is demand-backed: not built", rs->cls.pool,
             static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo));
    release_demand_spans_locked(rs, false, lk);
    for (uint32_t f : rs->demand_frames)
        if (frames[f].tier2_placed > 0)
            --frames[f].tier2_placed;
    rs->demand_frames.clear();
    remap_memfd_range(rs, rs->base, rs->base + rs->size);
    rs->pool_demand = false; // demand_chunks stays (all null) for resolves still reading it: freed with the record
    directory.clear_slot2_all();
    slot2_checking.clear_range();
    if (demand_rs == rs)
        demand_rs = nullptr;
    st.slot2_demand_virtual_bytes = 0;
}

} // namespace host::gfx::memory
