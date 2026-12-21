// GpuMemory GpuObserver callbacks from host/mem (region creation/release, mapping, unmapping, protection, punch).

#include "gfx/memory/gpu_memory_internal.h"

namespace host::gfx::memory {

void GpuMemory::on_region_created(Region& r) {
    Impl& m = *impl_;
    StateMuTagScope tag(StateMuHolder::Observer);
    StateLockGuard lk(m.state_mu);
    Classification c = classify(r);
    if (!c.known)
        stop_why("unknown_memory_policy",
                 "no memory policy for a GPU-visible mapping: base 0x%llx size 0x%llx backing %u attributes 0x%x "
                 "protection 0x%x heap word 0x%llx, created from 0x%llx",
                 static_cast<unsigned long long>(r.base), static_cast<unsigned long long>(r.size),
                 static_cast<unsigned>(r.backing), r.attributes, r.protect,
                 static_cast<unsigned long long>(r.heap_attributes), static_cast<unsigned long long>(r.caller));
    if (m.free_slots.empty() && m.nstates == kMaxStates)
        stop("more than %u console memory regions live", kMaxStates);
    auto* rs = new RegionState;
    rs->region_id = m.next_region_id.fetch_add(1, std::memory_order_relaxed);
    if (!m.free_slots.empty()) {
        rs->slot = m.free_slots.back();
        m.free_slots.pop_back();
    } else {
        rs->slot = m.nstates++;
    }
    rs->region = &r;
    rs->base = r.base;
    rs->size = r.size;
    rs->npages = r.size / kPage;
    rs->cls = c;
    if (c.row == Row::Shared && r.backing == Backing::Reserved && r.attributes == 0x27) {
        switch (r.protect) {
        case 0x1004:
            rs->ae_role = 1;
            break;
        case 0x1404:
            rs->ae_role = 2;
            break;
        case 0x8404:
            rs->ae_role = 3;
            break;
        case 0x2404:
            rs->ae_role = 4;
            break;
        case 0x2004:
            rs->ae_role = 5;
            break;
        default:
            break;
        }
        if (rs->ae_role) {
            m.ae_regions[rs->ae_role - 1] = rs;
            m.directory.set_frame_arena_range(rs->base, rs->size);
        }
    }
    rs->cpu_rw = r.vis.cpu == CpuAccess::ReadWrite;
    rs->reserved = r.backing == Backing::Reserved;
    rs->heap_unclassified.store(r.backing == Backing::Heap, std::memory_order_relaxed);
    if (r.backing != Backing::Placeholder)
        rs->frames.assign(rs->npages, 0);
    if (c.arena_cpu_view) {
        rs->arena_cpu_only_bits.assign((rs->npages + 63) / 64, 0);
        m.arena_views.push_back(rs);
    }
    if (c.arena_alias) {
        rs->bound.assign(rs->npages, 0);
        rs->bound_gen.assign(rs->npages, 0);
        if (m.opt.alias_history) rs->alias_history.resize(rs->npages);
        // The alias is reserved right after its CPU view, with the same size (0x141e1d00a, 0x141e1d039).
        RegionState* view = nullptr;
        for (auto it = m.arena_views.rbegin(); it != m.arena_views.rend(); ++it)
            if ((*it)->size == r.size && !(*it)->dead) {
                view = *it;
                m.arena_views.erase(std::next(it).base());
                break;
            }
        if (!view)
            stop("arena GPU alias at 0x%llx (0x%llx bytes) has no CPU view of the same size",
                 static_cast<unsigned long long>(r.base), static_cast<unsigned long long>(r.size));
        view->alias = rs;
        rs->cpu_view = view;
        m.directory.add_arena_alias_range(rs->base, rs->size, view->base, rs);
        m.arena_heap.add_alias_range(rs->base, rs->size, view->base, rs);
    }
    if (c.resource_heap && !m.slot2_primary_rs) {
        m.slot2_primary_rs = rs;
        m.directory.set_slot2_range(rs->base, rs->size, false);
        m.slot2_checking.set_range(rs->base, rs->size);
    }
    m.states[rs->slot] = rs;
    m.set_table(rs, (rs->slot + 1) | (permanent_row(c.row) ? kPermanent : 0));
    r.gpu_policy.store(rs);
    // The page pool (Row::FrameSource, 0x141e6c295) is mapped once in contiguous runs, sealed PAGE_NOACCESS, and never
    // unmapped or replaced page-by-page; mapping whole runs avoids 163,840 64 KiB Windows views and VADs.
    if (c.row == Row::FrameSource)
        r.whole_run_views = true;
    if (r.backing == Backing::External)
        m.attach_wpool_locked(rs);
}

void GpuMemory::on_before_unmap(Region& r, uint64_t va, uint64_t bytes) {
    Impl& m = *impl_;
    if (__builtin_expect(bytes && m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
        m.emit_mem_watch_hit_impl(MemWatchKind::Unmap, va, bytes, -1, 0, 0, "on_before_unmap", nullptr, 0, nullptr,
                                  false);
    }
    std::vector<GuardOp> ops;
    StateLock lk(m.state_mu);
    auto* rs = static_cast<RegionState*>(r.gpu_policy.load());
    if (!rs || !bytes)
        return;
    m.teardown_region_placements_locked(rs, va, va + bytes, false, &lk);
    m.take_deferred_guard_ops_locked(ops);
}

void GpuMemory::Impl::pages_detached(Region& region, uint64_t va, uint64_t bytes) {
    StateLockGuard lk(state_mu);
    auto* rs = static_cast<RegionState*>(region.gpu_policy.load());
    if (!rs || !bytes)
        return;
    rs->map_gen.fetch_add(1, std::memory_order_acq_rel);
}

void GpuMemory::on_region_released(Region& r) {
    Impl& m = *impl_;
    std::vector<GuardOp> ops;
    uint64_t alias_to_remove = 0;
    {
        StateLock lk(m.state_mu);
        auto* rs = static_cast<RegionState*>(r.gpu_policy.load());
        if (!rs)
            return;
        if (__builtin_expect(m.mem_watch_count.load(std::memory_order_relaxed) != 0u, 0)) {
            m.emit_mem_watch_hit_impl(MemWatchKind::Unmap, rs->base, rs->size, -1, 0, 0, "on_region_released", nullptr,
                                      0, nullptr, false);
        }
        m.forget_guard_committed_pages_locked(rs->base, rs->base + rs->size);
        m.teardown_region_placements_locked(rs, rs->base, rs->base + rs->size, true, &lk);
        const uint64_t seq = m.unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
        if (m.unmap_listener)
            m.pending_unmaps.push_back({rs->base, rs->size, seq});
        for (uint64_t p = 0; p < rs->npages && rs->mapped; ++p)
            m.unmap_page(rs, p, ops, true);
        if (rs->cls.arena_alias) {
            for (uint64_t p = 0; p < rs->bound.size(); ++p) {
                if (const uint32_t f = rs->bound[p]) {
                    m.set_bound_locked(rs, p, 0, 0, AliasPageHistory::Event::Release);
                    auto [lo, hi] = m.binds_of.equal_range(f);
                    for (auto it = lo; it != hi; ++it) {
                        if (it->second.first == rs && it->second.second == p) {
                            m.binds_of.erase(it);
                            break;
                        }
                    }
                    if (m.frames[f].video > 0)
                        --m.frames[f].video;
                    if (m.frames[f].alias_binds > 0)
                        --m.frames[f].alias_binds;
                }
            }
            alias_to_remove = rs->base;
            m.directory.remove_arena_alias_range(rs->base);
        } else if (rs == m.slot2_primary_rs) {
            m.slot2_primary_rs = nullptr;
            m.directory.clear_slot2_all();
            m.directory.remove_general_overlapping(rs->base, rs->base + rs->size);
        } else if (rs->cls.resource_heap) {
            m.directory.remove_general_overlapping(rs->base, rs->base + rs->size);
        } else if (rs->ae_role) {
            m.directory.remove_frame_entry(rs->base, rs->size);
        } else {
            m.directory.remove_general_overlapping(rs->base, rs->base + rs->size);
        }
        if (rs->alias)
            rs->alias->cpu_view = nullptr;
        if (rs->cpu_view)
            rs->cpu_view->alias = nullptr;
        std::erase(m.arena_views, rs);
        m.set_table(rs, 0);
        rs->dead.store(true, std::memory_order_release);
        m.note_device_span_change();
        rs->map_gen.fetch_add(1, std::memory_order_acq_rel);
        r.gpu_policy.store(nullptr);
        const uint64_t r_lo = rs->base;
        const uint64_t r_hi = rs->base + rs->size;
        for (auto it = m.live.begin(); it != m.live.end() && it->first < r_hi;) {
            if (it->first + it->second.bytes > r_lo || it->second.state == rs) {
                const uint64_t rva = it->first;
                Resource res = std::move(it->second);
                it = m.live.erase(it);
                m.teardown_resource_locked(rva, std::move(res));
            } else {
                ++it;
            }
        }
        if (!permanent_row(rs->cls.row))
            m.defer_destroy_locked(m.delete_record(rs));
        m.take_deferred_guard_ops_locked(ops);
    }
    if (alias_to_remove)
        m.arena_heap.remove_alias_range(alias_to_remove);
}

void GpuMemory::on_external_span_released(uint64_t base, uint64_t size) {
    Impl& m = *impl_;
    StateMuTagScope tag(StateMuHolder::Observer);
    StateLockGuard lk(m.state_mu);
    if (m.pending_ae_placeholder && m.pending_ae_placeholder->va == base && m.pending_ae_placeholder->size == size)
        m.free_pending_ae_placeholder_locked();
}

void GpuMemory::on_pages_mapped(Region& r, std::span<const FrameRun> runs) {
    Impl& m = *impl_;
    std::vector<GuardOp> ops;
    StateMuTagScope tag(StateMuHolder::Observer);
    StateLock lk(m.state_mu);
    auto* rs = static_cast<RegionState*>(r.gpu_policy.load());
    if (!rs)
        return;
    if (rs->heap_unclassified.load(std::memory_order_relaxed)) {
        rs->cls = classify(r);
        rs->heap_unclassified.store(false, std::memory_order_release);
        m.set_table(rs, (rs->slot + 1) | (permanent_row(rs->cls.row) ? kPermanent : 0));
    }
    if (rs->cls.row != Row::FrameSource) {
        for (;;) {
            uint32_t busy_f = 0;
            for (const FrameRun& run : runs) {
                for (uint64_t k = 0; k < run.pages; ++k) {
                    const uint32_t f = static_cast<uint32_t>(host::mem::frame_index(run.first_frame) + k);
                    if (m.frames[f].frame_file_busy()) {
                        busy_f = f;
                        break;
                    }
                }
                if (busy_f)
                    break;
            }
            if (!busy_f)
                break;
            m.snapshot_cv.wait(lk, [&] { return !m.frames[busy_f].frame_file_busy(); });
        }
    }
    for (const FrameRun& run : runs) {
        uint64_t first = (run.va - rs->base) / kPage;
        for (uint64_t k = 0; k < run.pages; ++k) {
            uint64_t page = first + k, va = run.va + k * kPage;
            rs->detaching.erase(page);
            if (rs->frames[page])
                m.unmap_page(rs, page, ops);
            uint32_t f = static_cast<uint32_t>(host::mem::frame_index(run.first_frame) + k);
            FrameInfo& fi = m.frames[f];
            if (fi.tier2_placed)
                stop(
                    "CPU mapping at 0x%llx (%s) aliases frame 0x%llx which backs a live Tier 2 placed mapping (M9/M18)",
                    static_cast<unsigned long long>(va), rs->cls.pool,
                    static_cast<unsigned long long>(host::mem::frame_id(f)));
            rs->frames[page] = f;
            ++rs->mapped;
            if (rs->cls.arena_cpu_view) {
                m.note_arena_cpu_view_mapped_locked(rs, page);
                m.note_arena_page_mapped_locked(page * kPage);
            }
            if (rs->cls.row != Row::FrameSource)
                m.note_frame_live_locked(f);
            if (fi.map_count++ == 0) {
                m.bump_frame_gen_locked(f);
                m.clear_filled_coverage_locked(f);
                fi.event_write_active = 0;
            }
            if (rs->cls.arena_cpu_view)
                m.inc_cpu_view_maps_locked(f);
            if (rs->cls.row == Row::FrameSource) {
                ++fi.pool_maps;
                fi.pool_va = va;
            } else if (rs->cpu_rw) {
                ++fi.other_writable_cpu_maps;
            }
            if (rs->cpu_rw)
                m.add_va(f, va);
        }
    }
    rs->map_gen.fetch_add(1, std::memory_order_acq_rel);
    if (rs->cls.row == Row::Shared && !rs->cls.arena_alias && rs->mapped == rs->npages) {
        if (rs->ae_role) {
            if (m.unified_memory) {
                if (!rs->placed.load(std::memory_order_relaxed))
                    m.bind_unified_host_buffer_locked(rs);
            } else {
                m.try_place_ae_locked();
            }
        } else if (rs->cls.resource_heap) {
            if (m.unified_memory && !m.force_demand_for_test) {
                if (!rs->placed.load(std::memory_order_relaxed))
                    m.bind_unified_host_buffer_locked(rs);
            } else if (m.demand_resource_heap && !m.demand_rs) {
                if (!m.reserve_demand_region_locked(rs))
                    stop("%s (0x%llx bytes at 0x%llx) could not be reserved for demand-backed placement", rs->cls.pool,
                         static_cast<unsigned long long>(rs->size), static_cast<unsigned long long>(rs->base));
            } else if (!m.place_region_locked(rs)) {
                if (!m.has_placed && m.unified_import_mode != Impl::UnifiedImportMode::Unknown) {
                    if (!rs->placed.load(std::memory_order_relaxed))
                        m.bind_unified_host_buffer_locked(rs);
                } else {
                    stop("%s (0x%llx bytes at 0x%llx) could not be placed in the card's CPU-visible memory",
                         rs->cls.pool, static_cast<unsigned long long>(rs->size),
                         static_cast<unsigned long long>(rs->base));
                }
            }
        } else if (!rs->cls.uncached_fence_block) {
            if (m.unified_memory) {
                m.bind_unified_host_buffer_locked(rs);
            } else if (!m.place_region_locked(rs)) {
                if (!m.has_placed)
                    m.bind_unified_host_buffer_locked(rs);
                else
                    stop_why("discrete_shared_placement_failed",
                             "%s (0x%llx bytes at 0x%llx) could not be placed on discrete GPU", rs->cls.pool,
                             static_cast<unsigned long long>(rs->size), static_cast<unsigned long long>(rs->base));
            }
        }
    }
    m.take_deferred_guard_ops_locked(ops);
}

void GpuMemory::on_pages_unmapped(Region& r, uint64_t va, uint64_t pages) {
    Impl& m = *impl_;
    std::vector<GuardOp> ops;
    StateLockGuard lk(m.state_mu);
    auto* rs = static_cast<RegionState*>(r.gpu_policy.load());
    if (!rs)
        return;
    rs->map_gen.fetch_add(1, std::memory_order_acq_rel);
    uint64_t first = (va - rs->base) / kPage;
    for (uint64_t k = 0; k < pages; ++k) {
        rs->detaching.erase(first + k);
        m.unmap_page(rs, first + k, ops);
    }
    const uint64_t seq = m.unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
    if (m.unmap_listener)
        m.pending_unmaps.push_back({va, pages * kPage, seq});
    m.take_deferred_guard_ops_locked(ops);
}

void GpuMemory::on_protect_changed(Region& r, uint64_t va, uint64_t size, uint32_t new_protect) {
    Impl& m = *impl_;
    std::vector<GuardOp> ops;
    StateLock lk(m.state_mu);
    auto* rs = static_cast<RegionState*>(r.gpu_policy.load());
    if (!rs)
        return;
    if (rs->pool_demand)
        stop("%s is demand-backed: protection 0x%x at 0x%llx (+0x%llx) is not built", rs->cls.pool, new_protect,
             static_cast<unsigned long long>(va), static_cast<unsigned long long>(size));
    for (;;) {
        uint32_t busy_f = 0;
        for (uint64_t a = va; a < va + size; a += kPage) {
            const uint64_t page = (a - rs->base) / kPage;
            if (const uint32_t f = rs->frames[page]; f && m.frames[f].frame_file_busy()) {
                busy_f = f;
                break;
            }
        }
        if (!busy_f)
            break;
        m.snapshot_cv.wait(lk, [&] { return !m.frames[busy_f].frame_file_busy(); });
    }
    for (uint64_t a = va; a < va + size; a += kPage) {
        uint64_t page = (a - rs->base) / kPage;
        if (guard::installed()) {
            guard::forget_pages(a, kSubs);
            m.forget_guard_committed_pages_locked(a, a + kPage);
        }
        bool writable = (new_protect & 0x04) || (new_protect & 0x40);
        const bool was_writable = rs->writable(page);
        if (const auto f = rs->frames[page]; f && was_writable != writable) {
            if (rs->cls.row != Row::FrameSource) {
                if (writable)
                    ++m.frames[f].other_writable_cpu_maps;
                else
                    --m.frames[f].other_writable_cpu_maps;
            }
            if (writable)
                m.add_va(f, a);
            else
                m.remove_va(f, a);
        }
        if (new_protect != r.protect)
            rs->protect_override[page] = writable;
        else
            rs->protect_override.erase(page);
    }
    m.take_deferred_guard_ops_locked(ops);
}

void GpuMemory::on_frames_punched(uint64_t first_frame_index, uint64_t count) {
    if (!count)
        return;
    Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    const uint64_t end = std::min<uint64_t>(first_frame_index + count, host::mem::kMaxFrames);
    for (uint64_t f_idx = first_frame_index; f_idx < end; ++f_idx) {
        m.clear_filled_coverage_locked(static_cast<uint32_t>(f_idx));
        m.frames[f_idx].event_write_active = 0;
    }
}

} // namespace host::gfx::memory
