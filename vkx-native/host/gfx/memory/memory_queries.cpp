// GpuMemory configuration setters, view/root announcements, VA diagnostics, video spans, and stats.

#include "gfx/memory/gpu_memory_internal.h"
#include "gfx/memory/rebar_prefault.h"
#include "os/clock.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>

namespace host::gfx::memory {

void GpuMemory::set_hang_reporter(HangReporter reporter) {
    StateLockGuard lk(impl_->state_mu);
    impl_->hang_reporter = std::move(reporter);
}

void GpuMemory::note_freeable() {
    impl_->layer_freeable_gen.fetch_add(1, std::memory_order_relaxed);
}

void GpuMemory::set_budget_trim_listener(BudgetTrimListener listener) {
    StateLock lk(impl_->state_mu);
    impl_->budget_trim_listener = std::move(listener);
    if (!impl_->budget_trim_listener)
        impl_->trim_done_cv.wait(lk, [&]() HOST_REQUIRES(impl_->state_mu) { return !impl_->trim_in_progress; });
}

void GpuMemory::set_unmap_listener(UnmapListener listener) {
    StateLockGuard lk(impl_->state_mu);
    impl_->unmap_listener = std::move(listener);
    impl_->pending_unmaps.clear();
}

void GpuMemory::set_readers(std::vector<Reader> readers) {
    StateLockGuard lk(impl_->state_mu);
    host::os::CheckedLockGuard ulk(impl_->upload_mu);
    impl_->readers.clear();
    impl_->reader_timelines.clear();
    for (auto& r : readers) {
        if (r.timeline && r.last_submitted) {
            if (std::find(impl_->reader_timelines.begin(), impl_->reader_timelines.end(), r.timeline) ==
                impl_->reader_timelines.end())
                impl_->reader_timelines.push_back(r.timeline);
            impl_->readers.push_back(std::move(r));
        }
    }
    // Dekker-drain active frame_commit_writers before replacing timeline semaphore handles or resetting per-queue
    // ring/fixed-reader serials so concurrent checks never query a destroyed handle or inherit stale serials.
    impl_->frame_suffix_reader_sem_count.store(0, std::memory_order_seq_cst);
    impl_->drain_frame_commit_writers();
    host::os::CheckedLockGuard flk(impl_->frame_suffix_fixed_reader_mu);
    for (size_t r = 0; r < Impl::kMaxFrameArenaCheckRings; ++r)
        for (size_t s = 0; s < Impl::kMaxFrameSuffixRingSlots; ++s)
            for (size_t q = 0; q < Impl::kMaxFrameSuffixCheckQueues; ++q) {
                impl_->frame_suffix_ring_reader_serial[r][s][q].store(0, std::memory_order_relaxed);
                impl_->frame_suffix_ring_checked_serial[r][s][q].store(0, std::memory_order_relaxed);
            }
    {
        host::os::CheckedLockGuard rilk(impl_->frame_suffix_ring_reader_info_mu);
        for (size_t r = 0; r < Impl::kMaxFrameArenaCheckRings; ++r)
            for (size_t s = 0; s < Impl::kMaxFrameSuffixRingSlots; ++s)
                impl_->frame_suffix_ring_reader_info[r][s] = {};
    }
    {
        host::os::CheckedLockGuard plk(impl_->pool4_gen_mu);
        for (auto& gs : impl_->pool4_gens) {
            for (size_t q = 0; q < Impl::kMaxFrameSuffixCheckQueues; ++q) {
                gs.reader_serial[q] = 0;
                gs.checked_serial[q] = 0;
            }
        }
    }
    impl_->reset_frame_arena_fixed_reader_serials_locked();
    const uint32_t sem_n =
        static_cast<uint32_t>(std::min<size_t>(impl_->readers.size(), Impl::kMaxFrameSuffixCheckQueues));
    VkSemaphore sems_buf[Impl::kMaxFrameSuffixCheckQueues]{};
    for (uint32_t q = 0; q < sem_n; ++q) {
        sems_buf[q] = impl_->readers[q].timeline;
        impl_->frame_suffix_reader_sems[q].store(sems_buf[q], std::memory_order_relaxed);
    }
    for (uint32_t q = sem_n; q < Impl::kMaxFrameSuffixCheckQueues; ++q)
        impl_->frame_suffix_reader_sems[q].store(VK_NULL_HANDLE, std::memory_order_relaxed);
    impl_->frame_suffix_reader_sem_count.store(sem_n, std::memory_order_release);
    impl_->slot2_checking.set_reader_semaphores(impl_->ctx.device, sems_buf, sem_n);
}

std::vector<std::pair<VkSemaphore, uint64_t>> GpuMemory::Impl::snapshot_reader_done_unlocked() const {
    std::vector<VkSemaphore> sems;
    {
        host::os::CheckedLockGuard ulk(upload_mu);
        if (reader_timelines.empty())
            return {};
        sems = reader_timelines;
    }
    std::vector<std::pair<VkSemaphore, uint64_t>> out;
    out.reserve(sems.size());
    for (VkSemaphore sem : sems) {
        uint64_t v = 0;
        if (ctx.submitter->check_device_lost(vkGetSemaphoreCounterValue(ctx.device, sem, &v),
                                             "memory reader counter") != VK_SUCCESS)
            v = 0;
        out.push_back({sem, v});
    }
    return out;
}

void GpuMemory::set_reader(VkSemaphore timeline, std::function<uint64_t()> last_submitted) {
    if (timeline && last_submitted)
        set_readers({Reader{timeline, std::move(last_submitted)}});
    else
        set_readers({});
}

void GpuMemory::set_submission_fence(std::function<uint64_t()> enqueued, std::function<uint64_t()> completed,
                                     bool gpu_staged_overwrites) {
    StateLockGuard lk(impl_->state_mu);
    host::os::CheckedLockGuard ulk(impl_->upload_mu);
    if (enqueued && completed) {
        impl_->submission_enqueued = std::move(enqueued);
        impl_->submission_completed = std::move(completed);
        impl_->arena_heap.set_gpu_staged_overwrites(gpu_staged_overwrites);
    } else {
        impl_->submission_enqueued = nullptr;
        impl_->submission_completed = nullptr;
        impl_->arena_heap.set_gpu_staged_overwrites(false);
    }
}

void GpuMemory::set_vram_budget(uint64_t bytes) {
    StateLockGuard lk(impl_->state_mu);
    impl_->opt.vram_budget_bytes = bytes;
    impl_->vram_budget_is_live.store(bytes == kLiveVramBudget, std::memory_order_release);
    impl_->vram_evicting = false;
}

uint64_t GpuMemory::vram_block_bytes() const {
    return impl_ ? impl_->block_bytes : Options{}.vram_block_bytes;
}

void GpuMemory::set_sized_for_budget(uint64_t bytes) {
    StateLockGuard lk(impl_->state_mu);
    impl_->sized_for = bytes;
    impl_->reported_squeezed_ns = 0;
}

void GpuMemory::configure_live_budgets(uint64_t boot_pool_bytes, bool enable) {
    uint32_t prewarm_dev_type = UINT32_MAX;
    {
        StateLockGuard lk(impl_->state_mu);
        impl_->live_budget_controller.configure(boot_pool_bytes, enable);
        impl_->reported_squeezed_ns = 0;
        impl_->publish_live_budget_stats_locked();
        impl_->logged_pool = 0;
        if (boot_pool_bytes > 0)
            impl_->log_pool_steer_locked("boot", 0, 0);
        if (enable && boot_pool_bytes > 0 && !impl_->unified_memory && impl_->device_local_heap != UINT32_MAX) {
            for (uint32_t t = 0; t < impl_->mem_props.memoryTypeCount; ++t) {
                if (impl_->mem_props.memoryTypes[t].heapIndex == impl_->device_local_heap &&
                    (impl_->mem_props.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                    prewarm_dev_type = t;
                    break;
                }
            }
        }
    }
    if (prewarm_dev_type != UINT32_MAX)
        impl_->images.prewarm_reserve(prewarm_dev_type);
}

DynamicBudgetStats GpuMemory::live_budget_stats() const {
    if (!impl_)
        return {};
    host::os::CheckedLockGuard lk(impl_->live_budget_mu);
    return impl_->live_budget_snapshot;
}

void GpuMemory::set_vram_budget_probe_for_test(std::function<std::pair<uint64_t, uint64_t>()> fn) {
    StateLockGuard lk(impl_->state_mu);
    impl_->card.set_heap_probe_for_test(std::move(fn));
    impl_->reported_over_ns = 0;
    impl_->reported_squeezed_ns = 0;
    impl_->reported_paged = 0;
    impl_->vram_evicting = false;
}

void GpuMemory::set_bar_budget_for_test(uint64_t bytes) {
    StateLockGuard lk(impl_->state_mu);
    impl_->bar_cap = bytes;
    impl_->bar_cap_explicit = true;
}

bool GpuMemory::test_frame_has_vram(uint64_t frame_id) const {
    StateLockGuard lk(impl_->state_mu);
    return impl_->frames[host::mem::frame_index(frame_id)].vram != 0;
}

bool GpuMemory::test_readback_pool_is_distinct() const {
    StateLockGuard lk(impl_->state_mu);
    return impl_->readback_pool != VK_NULL_HANDLE && impl_->readback_pool != impl_->pool;
}

void GpuMemory::set_resolve_pause_for_test(std::function<void(uint64_t)> fn) {
    StateLockGuard lk(impl_->state_mu);
    impl_->opt.resolve_pause_for_test = std::move(fn);
}

void GpuMemory::set_card_writes_hook_for_test(std::function<void()> fn) {
    StateLockGuard lk(impl_->state_mu);
    impl_->card_writes_hook_for_test = std::move(fn);
}

uint64_t GpuMemory::set_detile_max_bytes_for_test(uint64_t bytes) {
    std::shared_ptr<HostStagingSlabPool> sp;
    {
        StateLockGuard lk(impl_->state_mu);
        sp = impl_->staging_pool;
    }
    return sp ? sp->set_client_max_for_test(StagingClient::Detile, bytes) : 0;
}

uint64_t GpuMemory::set_video_snapshot_max_for_test(uint64_t bytes) {
    std::shared_ptr<HostStagingSlabPool> sp;
    {
        StateLockGuard lk(impl_->state_mu);
        sp = impl_->staging_pool;
    }
    return sp ? sp->set_client_max_for_test(StagingClient::VideoSnapshot, bytes, /*zero_means_deny=*/bytes == 0) : 0;
}

void GpuMemory::set_checking(bool on) {
    Impl& m = *impl_;
    if (on && !guard::installed())
        guard::install();
    std::vector<std::shared_ptr<VideoPublishSnapshot>> dropped_video_snaps;
    {
        StateLock lk(m.state_mu);
        if (on && !m.opt.write_guard)
            m.clear_video_snapshots_locked(&dropped_video_snaps);
        m.opt.write_guard = on;
        m.write_guard_atomic.store(on, std::memory_order_release);
        m.frame_suffix_check_enabled.store(on, std::memory_order_release);
        if (on)
            m.sync_frame_check_rings_locked();
        if (on) {
            // Rebuild the Slot 2 BDA->guest-VA reverse map from live regions BEFORE making checking visible so spans
            // unmapped while checking was disabled cannot leave stale reverse entries.
            m.slot2_checking.clear_mapped_spans();
            const RegionState* slot2_candidates[2] = {m.demand_rs, m.slot2_primary_rs};
            for (const RegionState* rs : slot2_candidates) {
                if (!rs || rs->dead)
                    continue;
                m.slot2_checking.set_range(rs->base, rs->size);
                if (const PlacedBuffer* pb = rs->placed.load(std::memory_order_acquire); pb && pb->device_address)
                    m.slot2_checking.seed_span_mapped(pb->va, pb->device_address, pb->size);
                if (rs->demand_chunks) {
                    const PlacedBuffer* prev_pb = nullptr;
                    for (uint32_t c = 0; c < rs->demand_chunk_count; ++c) {
                        const PlacedBuffer* pb = rs->demand_chunks[c].load(std::memory_order_acquire);
                        if (pb && pb != prev_pb && pb->device_address)
                            m.slot2_checking.seed_span_mapped(pb->va, pb->device_address, pb->size);
                        prev_pb = pb;
                    }
                }
            }
        }
        m.slot2_checking.set_enabled(on);
        m.sync_range_c_spot_check();
    }
    dropped_video_snaps.clear();
    m.drain_pending_offlock_reclaim_unlocked();
}

void GpuMemory::read_alias_bytes(uint64_t va, uint64_t bytes, uint8_t* out) {
    Impl& m = *impl_;
    StateLock lk(m.state_mu);
    RegionState* rs = m.lookup(va);
    if (!rs || !rs->cls.arena_alias || va - rs->base + bytes > rs->size)
        stop("read of 0x%llx (+0x%llx): not inside the streaming arena's GPU alias",
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
    for (uint64_t at = va, end = va + bytes; at < end;) {
        const uint64_t page = (at - rs->base) / kPage, off = (at - rs->base) % kPage;
        const uint64_t n = std::min(end - at, kPage - off);
        const uint32_t f = rs->bound[page];
        if (!f)
            stop("read of 0x%llx in the streaming arena's GPU alias: no frame is bound at its page",
                 static_cast<unsigned long long>(at));
        const uint8_t* src = m.view + static_cast<uint64_t>(f) * kPage + off;
        std::memcpy(out + (at - va), src, n);
        at += n;
    }
}

// Caller holds state_mu. No history or string construction on a successful read.
static std::string page_state(const RegionState& rs, uint64_t page, uint64_t unmap_seq) {
    return alias_page_details(rs.base + page * kPage, rs.bound_gen[page], rs.bound[page], unmap_seq,
                              rs.alias_history.empty() ? nullptr : &rs.alias_history[page]);
}

std::string GpuMemory::describe_alias_page(uint64_t va) const {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    const RegionState* rs = m.lookup(va);
    if (!rs || !rs->cls.arena_alias || va < rs->base || va - rs->base >= rs->size) return "outside_alias";
    return page_state(*rs, (va - rs->base) / kPage, m.unmap_seq.load(std::memory_order_relaxed));
}

bool GpuMemory::try_read_alias_bytes(uint64_t va, uint64_t bytes, uint8_t* out, std::string* missing) {
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    RegionState* rs = m.lookup(va);
    if (!rs || !rs->cls.arena_alias || bytes > rs->size || va - rs->base > rs->size - bytes) {
        if (missing) *missing = "outside_alias";
        return false;
    }
    for (uint64_t at = va, end = va + bytes; at < end;) {
        const uint64_t page = (at - rs->base) / kPage, off = (at - rs->base) % kPage;
        const uint64_t n = std::min(end - at, kPage - off);
        const uint32_t f = rs->bound[page];
        if (!f) {
            if (missing) *missing = page_state(*rs, page, m.unmap_seq.load(std::memory_order_relaxed));
            return false;
        }
        const uint8_t* src = m.view + static_cast<uint64_t>(f) * kPage + off;
        std::memcpy(out + (at - va), src, n);
        at += n;
    }
    return true;
}

bool GpuMemory::check_alias_pages_bound(uint64_t va, uint64_t bytes, uint64_t* out_missing_page) const {
    const Impl& m = *impl_;
    RegionState* rs = m.lookup(va);
    if (!rs || !rs->cls.arena_alias || !bytes || va < rs->base || bytes > rs->size ||
        va - rs->base > rs->size - bytes) {
        if (out_missing_page)
            *out_missing_page = va & ~(kPage - 1);
        return false;
    }
    const uint64_t p0 = (va - rs->base) / kPage;
    const uint64_t p1 = (va - rs->base + bytes - 1) / kPage;
    const size_t n = rs->bound.size();
    for (uint64_t page = p0; page <= p1; ++page) {
        if (page >= n || __atomic_load_n(&rs->bound[page], __ATOMIC_ACQUIRE) == 0) {
            if (out_missing_page)
                *out_missing_page = rs->base + page * kPage;
            return false;
        }
    }
    return true;
}

bool GpuMemory::is_backing_mapped(uint64_t va, uint64_t bytes, uint64_t* out_map_gen) const {
    if (out_map_gen)
        *out_map_gen = 0;
    if (!bytes)
        return false;
    const Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    RegionState* rs = m.lookup(va);
    if (!rs || rs->dead.load() || bytes > rs->size - (va - rs->base))
        return false;
    uint64_t h = RegionState::mix_demand_gen(0x517cc1b727220a95ull, rs->region_id);
    if (rs->cls.arena_alias) {
        const uint64_t p0 = (va - rs->base) / kPage;
        const uint64_t p1 = (va - rs->base + bytes + kPage - 1) / kPage;
        for (uint64_t p = p0; p < p1; ++p) {
            if (p >= rs->bound.size() || rs->bound[p] == 0)
                return false;
            const uint32_t f = rs->bound[p];
            h = RegionState::mix_demand_gen(h, f);
            h = RegionState::mix_demand_gen(h, m.frames[f].gen);
            if (p < rs->bound_gen.size())
                h = RegionState::mix_demand_gen(h, rs->bound_gen[p]);
        }
        if (out_map_gen)
            *out_map_gen = h ? h : 1u;
        return true;
    }
    if (rs->pool_demand) {
        if (rs->demand_closing)
            return false;
        const uint64_t end = va + bytes;
        const uint64_t c0 = (va - rs->base) / kDemandChunkBytes;
        const uint64_t c1 = (end - 1 - rs->base) / kDemandChunkBytes;
        for (uint64_t c = c0; c <= c1; ++c) {
            PlacedBuffer* gpu_pb =
                c < rs->demand_chunk_count ? rs->demand_chunks[c].load(std::memory_order_acquire) : nullptr;
            if (gpu_pb) {
                h = RegionState::mix_demand_gen(h, 1u);
                h = RegionState::mix_demand_gen(h, gpu_pb->alloc_gen);
                h = RegionState::mix_demand_gen(h, reinterpret_cast<uintptr_t>(gpu_pb));
                h = RegionState::mix_demand_gen(h, gpu_pb->device_address);
                continue;
            }
            const bool has_cpu = c < rs->demand_cpu_only.size() && rs->demand_cpu_only[c] == 1;
            if (!has_cpu)
                return false;
            const uint64_t clo = std::max(va, rs->base + c * kDemandChunkBytes);
            const uint64_t chi = std::min(end, rs->base + (c + 1) * kDemandChunkBytes);
            uint64_t ext_gen = 0;
            if (!rs->demand_cpu_only_live_coverage_locked(clo, chi - clo, &ext_gen))
                return false;
            h = RegionState::mix_demand_gen(h, 2u);
            h = RegionState::mix_demand_gen(h, c < rs->demand_cpu_only_gen.size() ? rs->demand_cpu_only_gen[c] : 0u);
            h = RegionState::mix_demand_gen(h, ext_gen);
        }
        if (out_map_gen)
            *out_map_gen = h ? h : 1u;
        return true;
    }
    h = RegionState::mix_demand_gen(h, rs->map_gen.load(std::memory_order_acquire));
    h = RegionState::mix_demand_gen(h, rs->mirror_bind_gen);
    if (!rs->frames.empty()) {
        const uint64_t p0 = (va - rs->base) / kPage;
        const uint64_t p1 = (va - rs->base + bytes + kPage - 1) / kPage;
        for (uint64_t p = p0; p < p1; ++p) {
            if (p >= rs->frames.size() || rs->frames[p] == 0)
                return false;
            const uint32_t f = rs->frames[p];
            h = RegionState::mix_demand_gen(h, f);
            h = RegionState::mix_demand_gen(h, m.frames[f].gen);
        }
        if (out_map_gen)
            *out_map_gen = h ? h : 1u;
        return true;
    }
    if (out_map_gen)
        *out_map_gen = h ? h : 1u;
    return true;
}

uint64_t GpuMemory::last_fill_ns(uint64_t va, uint64_t bytes) const {
    const Impl& m = *impl_;
    RegionState* rs = m.lookup(va);
    if (!rs || !rs->cls.arena_alias || !bytes || va < rs->base || bytes > rs->size || va - rs->base > rs->size - bytes)
        return 0;
    const uint64_t p0 = (va - rs->base) / kPage;
    const uint64_t p1 = (va - rs->base + bytes + kPage - 1) / kPage;
    const size_t n = rs->bound.size();
    uint64_t last = 0;
    for (uint64_t page = p0; page < p1 && page < n; ++page)
        if (const uint32_t f = __atomic_load_n(&rs->bound[page], __ATOMIC_ACQUIRE))
            last = std::max(last, __atomic_load_n(&m.frames[f].fill_ns, __ATOMIC_ACQUIRE));
    return last;
}

void GpuMemory::set_tier_handoff_hook_for_test(std::function<void(uint64_t)> fn) {
    StateLockGuard lk(impl_->state_mu);
    impl_->tier_handoff_hook_for_test = std::move(fn);
}

GpuMemory::DeviceLookupResult GpuMemory::find_guest_for_device(uint64_t dev_va, uint64_t aligned_va,
                                                               uint64_t& out_aligned_guest_va) const {
    out_aligned_guest_va = 0;
    if (!dev_va || aligned_va > dev_va)
        return DeviceLookupResult::NotFound;
    Impl& m = *impl_;
    auto check_span = [&](uint64_t dev_lo, uint64_t size, uint64_t guest_lo, DeviceLookupResult& out) -> bool {
        if (!dev_lo || !size || dev_va < dev_lo || dev_va - dev_lo >= size)
            return false;
        if (aligned_va < dev_lo) {
            out = DeviceLookupResult::Underflow;
            return true;
        }
        out_aligned_guest_va = guest_lo + (aligned_va - dev_lo);
        out = DeviceLookupResult::Found;
        return true;
    };
    DeviceLookupResult res = DeviceLookupResult::NotFound;
    // Check HostHeap and CommittedBufferObj before state_mu (HostHeap::mu_ ranks above state_mu).
    {
        uint64_t dlo = 0, dsz = 0, glo = 0;
        if (m.host_heap.find_block_by_device(dev_va, dlo, dsz, glo) && check_span(dlo, dsz, glo, res))
            return res;
        if (m.arena_heap.find_span_by_device(dev_va, dlo, dsz, glo) && check_span(dlo, dsz, glo, res))
            return res;
    }
    // Steady-state O(log N) lookup in the versioned flat sorted reverse index (zero committed_mu / state_mu).
    auto search_sorted = [&](const std::vector<Impl::DeviceSpanEntry>& spans, uint64_t max_size) noexcept {
        if (spans.empty())
            return DeviceLookupResult::NotFound;
        auto it =
            std::upper_bound(spans.begin(), spans.end(), dev_va,
                             [](uint64_t addr, const Impl::DeviceSpanEntry& e) noexcept { return addr < e.dev_lo; });
        if (it == spans.begin())
            return DeviceLookupResult::NotFound;
        DeviceLookupResult best_res = DeviceLookupResult::NotFound;
        uint64_t best_guest = 0;
        uint64_t best_avail = 0;
        uint8_t best_prio = 255u;
        while (it != spans.begin()) {
            --it;
            if (dev_va - it->dev_lo >= max_size)
                break;
            if (it->priority > best_prio)
                continue;
            DeviceLookupResult cand = DeviceLookupResult::NotFound;
            uint64_t saved = out_aligned_guest_va;
            if (check_span(it->dev_lo, it->size, it->guest_lo, cand)) {
                const uint64_t avail = it->size - (dev_va - it->dev_lo);
                const bool better =
                    (it->priority < best_prio) || (cand == DeviceLookupResult::Found &&
                                                   (best_res != DeviceLookupResult::Found || avail > best_avail));
                if (better) {
                    best_res = cand;
                    best_guest = out_aligned_guest_va;
                    best_avail = (cand == DeviceLookupResult::Found) ? avail : 0u;
                    best_prio = it->priority;
                }
            }
            out_aligned_guest_va = saved;
        }
        if (best_res != DeviceLookupResult::NotFound)
            out_aligned_guest_va = best_guest;
        return best_res;
    };

    const uint64_t want_gen = m.device_index_gen.load(std::memory_order_acquire);
    {
        host::os::CheckedSharedLock dlk(m.device_index_mu);
        if (__builtin_expect(m.device_index_built_gen == want_gen, 1))
            return search_sorted(m.device_spans, m.device_spans_max_size);
    }

    // Rebuild snapshot off device_index_mu (strictly preserving committed_mu -> state_mu order).
    // Capture `gen_before` BEFORE taking committed_mu/state_mu so any concurrent mutation advances device_index_gen
    // past `gen_before` and forces the next reader to refresh rather than caching a stale snapshot.
    const uint64_t gen_before = m.device_index_gen.load(std::memory_order_acquire);
    std::vector<Impl::DeviceSpanEntry> rebuilt;
    rebuilt.reserve(256);
    uint64_t max_size = 0;
    auto push_span = [&](uint64_t dev_lo, uint64_t size, uint64_t guest_lo, uint8_t prio) {
        if (!dev_lo || !size)
            return;
        rebuilt.push_back({dev_lo, size, guest_lo, prio});
        if (size > max_size)
            max_size = size;
    };
    {
        host::os::CheckedLockGuard clk(m.committed_mu);
        for (const CommittedBufferObj* cb : m.committed_buffers) {
            if (!cb->from_host_heap)
                push_span(cb->device_address, cb->bytes, cb->gpu_va, 0u);
        }
    }
    {
        StateLock lk(m.state_mu);
        for (const auto& [va, ext] : m.external_buffers)
            push_span(ext.device_address, ext.bytes, ext.va, 1u);
        for (uint32_t s = 0; s < m.nstates; ++s) {
            RegionState* rs = m.states[s];
            if (!rs || rs->dead.load(std::memory_order_acquire))
                continue;
            const PlacedBuffer* prev_pb = nullptr;
            const uint32_t nchunks = std::max<uint32_t>(rs->demand_chunk_count, 1u);
            for (uint32_t c = 0; c < nchunks; ++c) {
                PlacedBuffer* pb = rs->demand_chunks ? rs->demand_chunks[c].load(std::memory_order_acquire)
                                                     : rs->placed.load(std::memory_order_acquire);
                if (pb && pb != prev_pb) {
                    push_span(pb->device_address, pb->size, pb->va, 2u);
                    prev_pb = pb;
                }
            }
        }
        for (const auto& [rva, r] : m.live) {
            if (r.video_only_buf)
                push_span(r.video_only_buf->device_address, r.video_only_buf->bytes, rva, 3u);
            if (r.owns_placed && r.placed)
                push_span(r.placed->device_address, r.placed->size, r.placed->va, 3u);
        }
    }
    std::sort(rebuilt.begin(), rebuilt.end(),
              [](const Impl::DeviceSpanEntry& a, const Impl::DeviceSpanEntry& b) noexcept {
                  if (a.dev_lo != b.dev_lo)
                      return a.dev_lo < b.dev_lo;
                  if (a.priority != b.priority)
                      return a.priority < b.priority;
                  return a.size > b.size;
              });
    // Deduplicate identical (dev_lo, size, guest_lo) entries (e.g. unified A..E shared across 5 RegionStates).
    rebuilt.erase(std::unique(rebuilt.begin(), rebuilt.end(),
                              [](const Impl::DeviceSpanEntry& a, const Impl::DeviceSpanEntry& b) noexcept {
                                  return a.dev_lo == b.dev_lo && a.size == b.size && a.guest_lo == b.guest_lo;
                              }),
                  rebuilt.end());

    const DeviceLookupResult found = search_sorted(rebuilt, max_size);
    {
        host::os::CheckedExclusiveLock dlk(m.device_index_mu);
        if (gen_before >= m.device_index_built_gen) {
            m.device_spans = std::move(rebuilt);
            m.device_spans_max_size = max_size;
            m.device_index_built_gen = gen_before;
        }
    }
    return found;
}

host::storage::PhysicalPageResolver& GpuMemory::storage_resolver() {
    return *impl_->resolver;
}

host::storage::GpuPagesFilledHook GpuMemory::storage_hook() {
    return [this](const host::storage::FilledPageSpan* spans, size_t count) { pages_filled(spans, count); };
}

std::vector<Violation> GpuMemory::take_violations() {
    Impl& m = *impl_;
    std::vector<GuardOp> ops;
    std::vector<Violation> out;
    {
        StateLock lk(m.state_mu);
        if (guard::installed())
            m.drain_faults(ops);
    }
    m.print_new_violations();
    {
        StateLock lk(m.state_mu);
        out.swap(m.violations);
        m.printed = 0;
        m.violation_sites.clear();
        m.pending_suppressions.clear();
    }
    for (auto& v : out) // described outside every lock (cached per distinct writer PC)
        v.writer_text = m.describe_code_cached(v.writer);
    return out;
}

Classification GpuMemory::classification_of(uint64_t va) const {
    RegionState* rs = impl_->lookup(va);
    if (rs)
        return rs->cls;
    StorageObject obj{};
    if (impl_->directory.lookup(va, 1, obj)) {
        Classification c;
        c.row = obj.row;
        if (obj.kind == StorageKind::HostHeap)
            c.pool = "HostHeap";
        else if (obj.kind == StorageKind::FrameArena)
            c.pool = "range E";
        else
            c.pool = "CommittedBuffer";
        return c;
    }
    Classification c;
    c.pool = "(none)";
    return c;
}

bool GpuMemory::is_uncached_fence_block_unimported(uint64_t va) const noexcept {
    const Impl& m = *impl_;
    if (!m.ready.load(std::memory_order_acquire))
        return false;
    Impl::LockfreeQueryGuard guard(m);
    RegionState* rs = m.lookup(va);
    return rs && !rs->dead.load(std::memory_order_acquire) && rs->cls.uncached_fence_block &&
           rs->placed.load(std::memory_order_acquire) == nullptr;
}

bool GpuMemory::is_gpu_readonly_committed(uint64_t va, uint64_t bytes) const {
    const Impl& m = *impl_;
    if (!m.ready.load(std::memory_order_acquire) || bytes == 0)
        return false;
    const uint64_t end = (va <= UINT64_MAX - bytes) ? (va + bytes) : UINT64_MAX;
    {
        const uint64_t slo = m.frame_suffix_lo.load(std::memory_order_acquire);
        const uint64_t shi = m.frame_suffix_hi.load(std::memory_order_acquire);
        if (slo && slo < shi && va < shi && end > slo)
            return true;
        Impl::LockfreeQueryGuard guard(m);
        RegionState* rs = m.lookup(va);
        if (!rs || rs->dead.load(std::memory_order_acquire))
            return false;
        const uint64_t plo = m.frame_prefix_lo.load(std::memory_order_acquire);
        const uint64_t phi = m.frame_prefix_hi.load(std::memory_order_acquire);
        if (plo < phi && va < phi && end > plo)
            return true;
        if (rs->cls.arena_alias)
            return true;
        if (!rs->cls.resource_heap)
            return false;
    }
    StateLockGuard lk(m.state_mu);
    RegionState* rs = m.lookup(va);
    if (!rs || rs->dead || !rs->cls.resource_heap)
        return false;
    bool has_ro = false;
    bool has_rw = false;
    for (const auto& [rva, r] : m.live) {
        const uint64_t rend = (rva <= UINT64_MAX - r.bytes) ? (rva + r.bytes) : UINT64_MAX;
        if (rva < end && rend > va) {
            if (r.access & kGpuWrites)
                has_rw = true;
            else
                has_ro = true;
        }
    }
    return has_ro && !has_rw;
}

uint64_t GpuMemory::bytes_to_range_end(uint64_t va) const {
    RegionState* rs = impl_->lookup(va);
    if (rs)
        return rs->base + rs->size - va;
    StorageObject obj{};
    if (impl_->directory.lookup(va, 1, obj))
        return obj.guest_va + obj.bytes - va;
    return UINT64_MAX;
}

bool GpuMemory::safe_buffer_range_bounds(uint64_t va, uint64_t& out_lo, uint64_t& out_hi) const noexcept {
    const Impl& m = *impl_;
    if (__builtin_expect(m.is_committed_pool_va(va), 0))
        return false;
    if (RegionState* rs = m.lookup(va)) {
        const Classification& cls = rs->cls;
        if (cls.row == Row::NotGpu || cls.row == Row::FrameSource || cls.row == Row::VideoOnly || cls.arena_alias ||
            cls.arena_cpu_view)
            return false;
        out_lo = rs->base;
        out_hi = rs->base + rs->size;
        return true;
    }
    StorageObject obj{};
    if (m.directory.lookup(va, 1, obj)) {
        if (obj.row == Row::NotGpu || obj.row == Row::FrameSource || obj.row == Row::VideoOnly)
            return false;
        out_lo = obj.guest_va;
        out_hi = obj.guest_va + obj.bytes;
        return true;
    }
    return false;
}

uint64_t GpuMemory::rtas_srv_key(uint64_t guest_va) const noexcept {
    constexpr uint64_t kLimit40 = 1ull << 40;
    if (!guest_va || guest_va < kLimit40 || !impl_)
        return guest_va;
    StorageObject obj{};
    if (impl_->directory.lookup(guest_va, 256, obj) && obj.device_address) {
        const uint64_t dev = obj.device_address + (guest_va - obj.guest_va);
        if (dev < kLimit40 && (dev & 0xffull) == 0)
            return dev;
    }
    return guest_va;
}

uint32_t GpuMemory::bound_frame(uint64_t va) const {
    const Impl& m = *impl_;
    if (!m.ready.load(std::memory_order_acquire) || !m.table)
        return 0;
    Impl::LockfreeQueryGuard guard(m);
    RegionState* rs = m.lookup(va);
    if (!rs || rs->dead.load(std::memory_order_acquire))
        return 0;
    const uint64_t page = (va - rs->base) / kPage;
    return page < rs->bound.size() ? __atomic_load_n(&rs->bound[page], __ATOMIC_ACQUIRE) : 0;
}

uint64_t GpuMemory::filled_run(uint64_t va, uint64_t max_bytes, const std::function<bool(uint64_t)>& stop_at) const {
    return impl_->filled_run_unlocked(va, max_bytes, stop_at);
}

std::string GpuMemory::describe_va(uint64_t va) const {
    Impl& m = *impl_;
    if (!m.state_mu.try_lock())
        return "(gpu_memory lock held)";
    StateLock lk(m.state_mu, std::adopt_lock);
    RegionState* rs = m.lookup(va);
    if (!rs) {
        StorageObject obj{};
        if (m.directory.lookup(va, 1, obj)) {
            char buf[256];
            const uint64_t off = va - obj.guest_va;
            std::snprintf(buf, sizeof buf, "pool=%s row=Shared dev=0x%llx [0x%llx+0x%llx]",
                          obj.kind == StorageKind::HostHeap     ? "HostHeap"
                          : obj.kind == StorageKind::FrameArena ? "range E"
                                                                : "CommittedBuffer",
                          static_cast<unsigned long long>(obj.device_address + off),
                          static_cast<unsigned long long>(obj.guest_va), static_cast<unsigned long long>(off));
            return buf;
        }
        return "(no console region)";
    }
    const uint64_t off = va - rs->base;
    const uint64_t p = off / kPage;
    char buf[768];
    const char* rname = rs->cls.row == Row::Shared        ? "Shared"
                        : rs->cls.row == Row::CpuHeap     ? "CpuHeap"
                        : rs->cls.row == Row::VideoOnly   ? "VideoOnly"
                        : rs->cls.row == Row::FrameSource ? "FrameSource"
                                                          : "NotGpu";
    std::string extra;
    if (PlacedBuffer* pb = rs->placed_at(va)) {
        char b[96];
        std::snprintf(b, sizeof b, " %s dev=0x%llx", pb->is_sysmem ? "placed_wb_sysmem" : "tier2_placed",
                      static_cast<unsigned long long>(pb->device_address + (va - pb->va)));
        extra += b;
    }
    if (rs->cls.arena_alias) {
        const uint32_t bound_fid = p < rs->bound.size() ? __atomic_load_n(&rs->bound[p], __ATOMIC_ACQUIRE) : 0;
        StorageObject obj{};
        uint64_t dev = 0;
        if (m.directory.lookup(va, 1, obj) && obj.device_address)
            dev = obj.device_address + (va - obj.guest_va);
        char b[160];
        std::snprintf(b, sizeof b, " arena_dev=0x%llx page=%llu bound_f=%u", static_cast<unsigned long long>(dev),
                      static_cast<unsigned long long>(p), bound_fid);
        extra += b;
    }
    if (p < rs->frames.size() && rs->frames[p] && m.frames) { // the frame under it, and how lately storage filled it
        const uint32_t f = rs->frames[p];
        const FrameInfo& fi = m.frames[f];
        const uint64_t now = now_ns();
        char b[224];
        std::snprintf(b, sizeof b,
                      " frame=0x%x gen=%u maps=%u cpu_view_maps=%u video=%u pins=%u vram=%u valid=0x%04x claim=0x%04x "
                      "grant_rw=0x%04x upload_pending=0x%04x filled_unbacked=0x%04x last_fill=%s%.1fms_ago",
                      f, fi.gen, fi.map_count, fi.cpu_view_maps, fi.video, fi.pins, fi.vram ? 1u : 0u,
                      static_cast<unsigned>(uint16_t(fi.valid)), fi.card_claim, fi.grant_rw,
                      unsigned(fi.upload_pending), fi.filled_unbacked, fi.fill_ns ? "" : "never/",
                      fi.fill_ns ? double(now - fi.fill_ns) / 1e6 : 0.0);
        extra += b;
    }
    std::snprintf(buf, sizeof buf, "pool=%s row=%s resv=%d dead=%d [0x%llx+0x%llx]%s",
                  rs->cls.pool ? rs->cls.pool : "?", rname, int(rs->reserved), int(rs->dead.load()),
                  static_cast<unsigned long long>(rs->base), static_cast<unsigned long long>(off), extra.c_str());
    return buf;
}

GpuMemory::DeviceVaOwner GpuMemory::device_va_owner(uint64_t dev_va) const {
    using Kind = DeviceVaOwner::Kind;
    Impl& m = *impl_;
    if (!m.state_mu.try_lock())
        return {Kind::LockHeld};
    StateLock lk(m.state_mu, std::adopt_lock);
    if (!dev_va)
        return {Kind::Null};
    DeviceVaOwner dead_fallback{Kind::Unmapped};
    auto match = [&](DeviceVaOwner o) -> bool {
        if (!o.dead)
            return true;
        if (dead_fallback.kind == Kind::Unmapped)
            dead_fallback = o;
        return false;
    };
    for (uint32_t s = 0; s < m.nstates; ++s) {
        RegionState* rs = m.states[s];
        if (!rs)
            continue;
        const bool dead = rs->dead.load();
        for (uint32_t c = 0; c < std::max<uint32_t>(rs->demand_chunk_count, 1); ++c) {
            PlacedBuffer* pb = rs->demand_chunks ? rs->demand_chunks[c].load(std::memory_order_acquire)
                                                 : rs->placed.load(std::memory_order_acquire);
            if (pb && dev_va >= pb->device_address && dev_va < pb->device_address + pb->size) {
                const uint64_t pb_off = dev_va - pb->device_address;
                const bool in_direct_suffix = pb->direct_suffix_wb_va != 0 && pb_off >= pb->direct_suffix_ae_offset &&
                                              pb_off - pb->direct_suffix_ae_offset < pb->direct_suffix_wb_size;
                const uint64_t owner_va = in_direct_suffix
                                              ? (pb->direct_suffix_wb_va + (pb_off - pb->direct_suffix_ae_offset))
                                              : (pb->va + pb_off);
                DeviceVaOwner o{Kind::Placed, rs->cls.pool, owner_va, dead};
                if (match(o))
                    return o;
            }
        }
    }
    {
        uint64_t dlo = 0, dsz = 0, glo = 0;
        if (m.arena_heap.find_span_by_device(dev_va, dlo, dsz, glo))
            return {Kind::Placed, "arena_heap", glo + (dev_va - dlo), false};
        if (m.host_heap.find_block_by_device(dev_va, dlo, dsz, glo))
            return {Kind::HostHeap, "host_heap", glo + (dev_va - dlo), false};
    }
    for (const auto& [_, eb] : m.external_buffers) {
        if (eb.device_address && dev_va >= eb.device_address && dev_va < eb.device_address + eb.bytes)
            return {Kind::Placed, "external_buffer", eb.va + (dev_va - eb.device_address), false};
    }
    if (m.committed_mu.try_lock()) {
        host::os::CheckedUniqueLock clk(m.committed_mu, std::adopt_lock);
        for (const CommittedBufferObj* cb : m.committed_buffers) {
            if (cb && cb->device_address && dev_va >= cb->device_address && dev_va < cb->device_address + cb->bytes)
                return {Kind::Placed, "committed_buffer", cb->gpu_va + (dev_va - cb->device_address), false};
        }
    }
    return dead_fallback;
}

std::string GpuMemory::describe_device_va(uint64_t dev_va) const {
    using Kind = DeviceVaOwner::Kind;
    const DeviceVaOwner o = device_va_owner(dev_va);
    const auto gva = static_cast<unsigned long long>(o.game_va);
    char buf[384];
    switch (o.kind) {
    case Kind::LockHeld:
        return "(gpu_memory lock held)";
    case Kind::Null:
        return "(null dev_va)";
    case Kind::Unmapped:
        std::snprintf(buf, sizeof buf, "(UNMAPPED device_va 0x%llx)", static_cast<unsigned long long>(dev_va));
        return buf;
    case Kind::SpanImport:
        std::snprintf(buf, sizeof buf, "span_import game_va=0x%llx [dev 0x%llx+0x%llx]", gva,
                      static_cast<unsigned long long>(o.owner_dev),
                      static_cast<unsigned long long>(dev_va - o.owner_dev));
        return buf;
    case Kind::Mirror:
        std::snprintf(buf, sizeof buf,
                      "mirror(%s,resv=%d,dead=%d) game_va=0x%llx page=%llu bound_f=%u map_f=%u pend=%d(%u) "
                      "vram=%u rel=%u valid=0x%x",
                      o.pool, int(o.reserved), int(o.dead), gva, static_cast<unsigned long long>(o.page), o.bound_f,
                      o.map_f, int(o.pending), o.pend_f, o.vram, o.released, o.valid);
        return buf;
    default:
        break;
    }
    const char* kind = o.kind == Kind::Placed        ? "tier2_placed"
                       : o.kind == Kind::Tier4Import ? "tier4_import"
                       : o.kind == Kind::ResImport   ? "res_import"
                                                     : "host_heap";
    std::snprintf(buf, sizeof buf, "%s(%s) game_va=0x%llx dead=%d", kind, o.pool, gva, int(o.dead));
    return buf;
}

bool GpuMemory::lock_free_within(int ms) const {
    for (int i = 0; i <= ms; ++i) {
        if (impl_->state_mu.try_lock()) {
            StateLock lk(impl_->state_mu, std::adopt_lock);
            if (impl_->staging_mu.try_lock()) {
                host::os::CheckedUniqueLock slk(impl_->staging_mu, std::adopt_lock);
                if (impl_->upload_mu.try_lock()) {
                    host::os::CheckedUniqueLock ulk(impl_->upload_mu, std::adopt_lock);
                    return true;
                }
            }
        }
        os::sleep_ns(1'000'000);
    }
    return false;
}

CardMemory& GpuMemory::card() {
    return impl_->card;
}
const CardMemory& GpuMemory::card() const {
    return impl_->card;
}
ImageHeap& GpuMemory::images() {
    return impl_->images;
}
const ImageHeap& GpuMemory::images() const {
    return impl_->images;
}
std::shared_ptr<HostStagingSlabPool> GpuMemory::staging_pool() const {
    return impl_ ? impl_->staging_pool : nullptr;
}

uint64_t GpuMemory::min_imported_host_pointer_alignment() const {
    return impl_ ? impl_->min_host_ptr_alignment : 4096;
}

void GpuMemory::set_min_host_ptr_alignment_for_test(uint64_t align) {
    if (!impl_)
        return;
    StateLockGuard lk(impl_->state_mu);
    impl_->min_host_ptr_alignment = align ? align : impl_->device_min_host_ptr_alignment;
}

void GpuMemory::set_detile_resolve_hook_for_test(std::function<void()> hook, bool every_attempt) {
    if (!impl_)
        return;
    StateLockGuard lk(impl_->state_mu);
    impl_->detile_resolve_hook_for_test = std::move(hook);
    impl_->detile_resolve_hook_every_attempt = every_attempt;
}

void GpuMemory::set_copy_back_hook_for_test(std::function<void()> hook) {
    if (!impl_)
        return;
    StateLockGuard lk(impl_->state_mu);
    impl_->copy_back_hook_for_test = std::move(hook);
}

void GpuMemory::set_detile_snapshot_hook_for_test(std::function<void(uint8_t* slot_map, uint32_t frame)> hook) {
    if (!impl_)
        return;
    StateLockGuard lk(impl_->state_mu);
    impl_->detile_snapshot_hook_for_test = std::move(hook);
}

bool GpuMemory::push_retire_queue_for_test(uint64_t cpu_va, uint64_t bytes, uint64_t seq) {
    if (!impl_)
        return false;
    return impl_->retire_queue.push(cpu_va, bytes, seq);
}

void GpuMemory::set_detile_snapshot_chunk_hook_for_test(std::function<void(size_t chunk_end, size_t total)> hook) {
    if (!impl_)
        return;
    StateLockGuard lk(impl_->state_mu);
    impl_->detile_snapshot_chunk_hook_for_test = std::move(hook);
}

uint64_t GpuMemory::test_memcpy_pool_worker_chunks() const {
    return impl_ ? impl_->memcpy_pool.worker_chunks() : 0;
}

bool GpuMemory::unified_memory() const {
    return impl_ && impl_->unified_memory;
}

std::string GpuMemory::memory_metrics() const {
    const Impl& m = *impl_;
    if (!m.ready.load(std::memory_order_acquire))
        return {};
    auto mib = [](uint64_t b) { return double(b) / double(1u << 20); };
    const uint64_t hh_used = m.host_heap.live_bytes(), hh_held = m.host_heap.block_bytes();
    const ArenaHeap::Stats ah = m.arena_heap.stats();
    const CardMemory::Ledger l = m.card.ledger();
    char line[896];
    std::snprintf(line, sizeof line,
                  "host_heap_used_mib=%.1f host_heap_free_mib=%.1f host_heap_largest_kib=%" PRIu64
                  " host_heap_blocks=%" PRIu64 " arena_used_mib=%.1f arena_free_mib=%.1f arena_largest_kib=%" PRIu64
                  " arena_blocks=%" PRIu64 " vram_ours_mib=%.1f vram_usage_mib=%.1f vram_budget_mib=%.1f"
                  " vram_not_resident_mib=%.1f vram_pending_free_mib=%.1f",
                  mib(hh_used), mib(hh_held > hh_used ? hh_held - hh_used : 0), m.host_heap.largest_free() >> 10,
                  m.host_heap.block_count(), mib(ah.live_bytes),
                  mib(ah.block_bytes > ah.live_bytes ? ah.block_bytes - ah.live_bytes : 0),
                  m.arena_heap.largest_free() >> 10, ah.blocks, mib(l.card_bytes), mib(l.heap.usage),
                  mib(l.heap.budget), mib(l.not_resident()), mib(l.pending_free_bytes));
    if (l.amd.valid) {
        // amdgpu: the card's VRAM and GTT use (every process, sysfs) and this process's VRAM the kernel holds
        // elsewhere (DRM fdinfo), with where that figure came from and whether it steers.
        const size_t n = std::strlen(line);
        std::snprintf(line + n, sizeof line - n,
                      " amd_vram_used_mib=%.1f amd_vram_total_mib=%.1f gtt_used_mib=%.1f gtt_total_mib=%.1f"
                      " evicted_mib=%.1f evicted_from=%s drm_clients=%u gtt_short_mib=%.1f amd_steer=%d",
                      mib(l.amd.vram_used), mib(l.amd.vram_total), mib(l.amd.gtt_used), mib(l.amd.gtt_total),
                      mib(l.amd.evicted), amdgpu::evicted_from_name(l.amd.evicted_from), l.amd.clients,
                      mib(amdgpu::gtt_deficit(l.amd)), l.amd_steer ? 1 : 0);
    }
    std::string out(line);
    // New card mappings read in before their first copy (rebar_prefault.h); skipped: mapped already when read.
    const PrefaultTotals pf = prefault_totals();
    std::snprintf(line, sizeof line,
                  " rebar_prefault_maps=%" PRIu64 " rebar_prefault_skipped=%" PRIu64 " rebar_prefault_mib=%.1f"
                  " rebar_prefault_faults=%" PRIu64 " rebar_prefault_ms=%.1f",
                  pf.maps, pf.skipped, mib(pf.bytes), pf.faults, double(pf.ns) / 1e6);
    out += line;
    return out;
}

Stats GpuMemory::stats() const {
    Stats s;
    GpuMemory::Impl::ReclaimPayloads reclaim_payloads;
    {
        StateLockGuard lk(impl_->state_mu);
        if (impl_->ready.load(std::memory_order_acquire)) {
            impl_->reclaim(&reclaim_payloads);
        }
        host::os::CheckedLockGuard ulk(impl_->upload_mu);
        s = impl_->st;
        s.host_write_lock_retries = impl_->host_write_lock_retries.load(std::memory_order_relaxed);
        s.host_write_lock_retry_hits = impl_->host_write_lock_retry_hits.load(std::memory_order_relaxed);
        s.host_write_lock_retry_ns = impl_->host_write_lock_retry_ns.load(std::memory_order_relaxed);
        s.host_heap_live_bytes = impl_->host_heap.live_bytes();
        s.host_heap_block_bytes = impl_->host_heap.block_bytes();
        {
            const ArenaHeap::Stats ahs = impl_->arena_heap.stats();
            s.arena_heap_blocks = ahs.blocks;
            s.arena_heap_block_bytes = ahs.block_bytes;
            s.arena_heap_live_chunks = ahs.live_chunks;
            s.arena_heap_live_bytes = ahs.live_bytes;
            s.arena_heap_peak_live_bytes = ahs.peak_live_bytes;
            s.arena_heap_commit_calls = ahs.commit_calls;
            s.arena_heap_commit_bytes = ahs.commit_bytes;
            s.arena_heap_bvh_skipped_chunks = ahs.bvh_store_skipped_chunks;
            s.arena_heap_bvh_skipped_bytes = ahs.bvh_store_skipped_bytes;
        }
        for (size_t i = 0; i < Stats::kHostWriteSources; ++i) {
            const uint64_t skipped = impl_->host_writes_fast_skipped[i].load(std::memory_order_relaxed);
            s.host_writes += skipped;
            s.host_writes_by_source[i] += skipped;
        }
        const Impl::FrameCommitStatsTotals fc = impl_->sum_frame_commit_stats_locked();
        s.frame_commit_prefix_bytes = fc.prefix_bytes;
        s.frame_commit_prefix_calls = fc.prefix_calls;
        s.frame_commit_suffix_bytes = fc.suffix_bytes;
        s.frame_commit_suffix_calls = fc.suffix_calls;
        s.frame_prefix_spot_checks = impl_->frame_prefix_spot_checks.load(std::memory_order_relaxed);
        s.frame_prefix_spot_mismatches = impl_->frame_prefix_spot_mismatches.load(std::memory_order_relaxed);
        s.frame_suffix_spot_checks = impl_->frame_suffix_spot_checks.load(std::memory_order_relaxed);
        s.frame_suffix_spot_mismatches = impl_->frame_suffix_spot_mismatches.load(std::memory_order_relaxed);
        s.mem_watch_hits = 0;
        s.mem_watch_suppressed = 0;
        for (size_t k = 0; k < Impl::kMemWatchKindCount; ++k) {
            s.mem_watch_hits += impl_->mem_watch_hits[k].load(std::memory_order_relaxed);
            s.mem_watch_suppressed += impl_->mem_watch_suppressed[k].load(std::memory_order_relaxed);
        }
        s.frame_suffix_ring_wrap_checks = impl_->frame_suffix_ring_wrap_checks.load(std::memory_order_relaxed);
        s.frame_suffix_ring_wrap_hazards = impl_->frame_suffix_ring_wrap_hazards.load(std::memory_order_relaxed);
        s.frame_suffix_ring_cross_reads = impl_->frame_suffix_ring_cross_reads.load(std::memory_order_relaxed);
        s.frame_sub390_sweep_checks = impl_->frame_sub390_sweep_checks.load(std::memory_order_relaxed);
        s.frame_sub390_sweep_mismatches = impl_->frame_sub390_sweep_mismatches.load(std::memory_order_relaxed);
        s.frame_suffix_fixed_hazard_checks = impl_->frame_suffix_fixed_hazard_checks.load(std::memory_order_relaxed);
        s.frame_suffix_fixed_hazards = impl_->frame_suffix_fixed_hazards.load(std::memory_order_relaxed);
        s.frame_suffix_gpu_write_checks = impl_->frame_suffix_gpu_write_checks.load(std::memory_order_relaxed);
        s.frame_suffix_gpu_write_violations = impl_->frame_suffix_gpu_write_violations.load(std::memory_order_relaxed);
        {
            const Slot2CheckingStats s2 = impl_->slot2_checking.stats();
            s.slot2_free_checks = s2.checks;
            s.slot2_free_hazards = s2.hazards;
            s.slot2_active_intervals = s2.active_intervals;
        }
        s.dead_pool_provenance_dropped = impl_->pool_free_dropped.load(std::memory_order_relaxed);
        s.video_snapshot_pages = impl_->video_snapshots.size();
        s.video_snapshot_peak_pages = std::max(s.video_snapshot_peak_pages, s.video_snapshot_pages);
        if (impl_->staging_pool) {
            const HostStagingSlabPool::Usage u = impl_->staging_pool->usage();
            s.staging_pool_cap_bytes = u.cap_bytes;
            s.staging_pool_slab_bytes = u.slab_bytes;
            s.staging_pool_peak_slab_bytes = u.peak_slab_bytes;
            s.staging_pool_live_bytes = u.live_bytes;
            s.staging_pool_peak_live_bytes = u.peak_live_bytes;
            static_assert(Stats::kStagingPoolClients == kStagingClientCount);
            const HostStagingSlabPool::Limits lim = impl_->staging_pool->limits();
            for (size_t c = 0; c < kStagingClientCount; ++c) {
                s.staging_pool_client_bytes[c] = u.client_bytes[c];
                s.staging_pool_client_peak_bytes[c] = u.client_peak_bytes[c];
                s.staging_pool_reserve_bytes[c] = lim.reserve_bytes[c];
                s.staging_pool_max_bytes[c] = lim.max_bytes[c];
            }
            s.staging_pool_slabs_created = u.slabs_created;
            s.staging_pool_slabs_freed = u.slabs_freed;
            s.staging_pool_denials = u.denials;
            s.staging_pool_device_local = impl_->staging_pool->memory_type_device_local();
        }
    }
    reclaim_payloads.release();
    impl_->release_leases();
    impl_->drain_pending_unpins_unlocked();
    s.guard_faults = guard::installed() ? guard::total_faults() : 0;
    s.guard_dropped = guard::installed() ? guard::dropped_faults() : 0;
    s.guard_mprotects = guard::mprotect_calls();
    s.guard_protect_failures = guard::protect_failures();
    s.completed_value = impl_->ready.load(std::memory_order_acquire) ? impl_->completed() : 0;
    {
        StateLockGuard lk(impl_->state_mu);
        s.region_slots = impl_->nstates - impl_->free_slots.size();
    }
    return s;
}

Slot2Checking& GpuMemory::slot2_checking() noexcept {
    return impl_->slot2_checking;
}

const Slot2Checking& GpuMemory::slot2_checking() const noexcept {
    return impl_->slot2_checking;
}

void GpuMemory::check_slot2_free(uint64_t va, uint64_t bytes, uint64_t caller_pc) noexcept {
    if (!impl_)
        return;
    impl_->slot2_checking.check_free(va, bytes, caller_pc);
}

void GpuMemory::run_with_state_mu_held_for_test(const std::function<void()>& fn) {
    StateLockGuard lk(impl_->state_mu);
    if (fn)
        fn();
}

bool GpuMemory::try_lock_state_mu_for_test() const {
    if (!impl_->state_mu.try_lock())
        return false;
    StateLock lk(impl_->state_mu, std::adopt_lock);
    return true;
}

} // namespace host::gfx::memory
