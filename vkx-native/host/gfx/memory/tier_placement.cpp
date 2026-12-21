// Discrete placed card memory (VK_EXT_map_memory_placed): Tier-2 placed regions, BAR cap, FrameArena A..E placement &
// teardown, and OS-neutral seed/copy-back helpers.

#include "diag/diag.h"
#include "gfx/memory/gpu_memory_internal.h"
#include "gfx/memory/range_c_shadow.h"
#include "gfx/memory/rebar_prefault.h"

#include <cstdio>
#include <cstring>
#include <thread>
#include <unordered_set>

namespace host::gfx::memory {

// M21: Dynamically computes the BAR budget cap from current VK_EXT_memory_budget unless pinned by an explicit
// opt/test override (keeping >= 92% of current VRAM budget free for RTs, depth, Slot 2, and streaming).
uint64_t GpuMemory::Impl::current_bar_cap_locked() const {
    if (bar_cap_explicit)
        return bar_cap;
    if (unified_memory || rebar_type == UINT32_MAX || rebar_heap == UINT32_MAX)
        return 0;
    const uint64_t heap_sz = mem_props.memoryHeaps[rebar_heap].size;
    uint64_t budget = heap_sz;
    if (has_memory_budget) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT bud{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &bud};
        vkGetPhysicalDeviceMemoryProperties2(ctx.physical_device, &mp2);
        if (bud.heapBudget[rebar_heap] > 0)
            budget = bud.heapBudget[rebar_heap];
    }
    const uint64_t usable_bar = heap_sz > (64ull << 20) ? heap_sz - (64ull << 20) : 0;
    return std::min<uint64_t>(usable_bar, (budget * 8) / 100);
}

// Places a whole region, every page of it mapped, as one buffer in the card's CPU-visible memory at the game's
// address. False (nothing changed) where the card cannot.
bool GpuMemory::Impl::place_region_locked(RegionState* rs) {
    if (unified_memory || !has_placed)
        return false;
    const uint64_t lo = rs->base, hi = rs->base + rs->size;
    assert_m9_placed(rs, lo, hi, rs->cls.pool);
    PlacedBuffer* pb = nullptr;
    if (rs->cls.uncached_fence_block && placed_wb_sysmem_type != UINT32_MAX) {
        // Uncached fence/marker block: host-owned cached coherent Vulkan memory (zero BAR1 cost, fast CPU polls).
        pb = allocate_placed_locked(lo, hi - lo, rs->cls.pool, /*use_sysmem=*/true);
    } else if (rebar_type != UINT32_MAX && rebar_heap != UINT32_MAX) {
        pb = allocate_placed_pool_locked(lo, hi - lo, rs->cls.pool);
        if (!pb && !rs->cls.resource_heap && !rs->ae_role && placed_wb_sysmem_type != UINT32_MAX)
            pb = allocate_placed_locked(lo, hi - lo, rs->cls.pool, /*use_sysmem=*/true);
    }
    if (!pb)
        return false;
    copy_frame_data_locked(rs, lo, hi);
    if (guard::installed()) {
        guard::forget_pages(lo, (hi - lo) / kSub);
        forget_guard_committed_pages_locked(lo, hi);
    }
    mark_placed_frames_locked(rs, pb, lo, hi);
    diag_map(pb->va, pb->size, pb->device_address, pb->pool);
    rs->placed.store(pb, std::memory_order_release);
    note_device_span_change();
    rs->pool_placed = true;
    {
        StorageObject obj{};
        obj.guest_va = pb->va;
        obj.bytes = pb->size;
        obj.buffer = pb->buffer;
        obj.buffer_offset = 0;
        obj.device_address = pb->device_address;
        obj.storage_class = pb->is_sysmem ? StorageClass::HostHeap : StorageClass::MappedCard;
        obj.kind = rs->cls.resource_heap ? StorageKind::ResourceHeap
                                         : (rs->ae_role ? StorageKind::FrameArena : StorageKind::UncachedBlock);
        obj.row = Row::Shared;
        obj.rs = rs;
        if (rs == slot2_primary_rs) {
            directory.set_slot2_whole(obj);
            slot2_checking.note_span_mapped(obj.guest_va, obj.device_address, obj.bytes);
        } else if (rs->ae_role)
            directory.upsert_frame_entry(obj);
        else
            directory.upsert_general(obj);
    }
    return true;
}

void GpuMemory::Impl::destroy_placed_later(PlacedBuffer* pb) {
    if (!pb)
        return;
    diag_unmap_guest(pb->va, pb->size, pb->device_address);
    // Invoked under `state_mu` from reclaim() / shutdown() via type-erased std::function.
    pending_destroy.push_back([this, pb]() HOST_NO_THREAD_SAFETY_ANALYSIS {
        diag_unmap_device(pb->device_address, pb->size, pb->va);
        if (pb->twin_map) {
            if (pb->twin_memory)
                vkUnmapMemory(ctx.device, pb->twin_memory);
            pb->twin_map = nullptr;
        }
        if (pb->twin_memory) {
            vkFreeMemory(ctx.device, pb->twin_memory, nullptr);
            pb->twin_memory = VK_NULL_HANDLE;
        }
        if (pb->twin_buffer) {
            vkDestroyBuffer(ctx.device, pb->twin_buffer, nullptr);
            pb->twin_buffer = VK_NULL_HANDLE;
        }
        if (pb->direct_suffix_wb_va) {
            directory.remove_frame_entry(pb->direct_suffix_wb_va, pb->direct_suffix_wb_size);
            os::unmap(reinterpret_cast<void*>(pb->direct_suffix_wb_va), pb->direct_suffix_wb_size);
            pb->direct_suffix_wb_va = 0;
            pb->direct_suffix_wb_size = 0;
            pb->direct_suffix_ae_offset = 0;
        }
        void* alias = pb->unified_alias_map;
        const uint64_t alias_bytes = pb->unified_alias_bytes;
        const bool alias_is_view = pb->unified_alias_is_view;
        pb->unified_alias_map = nullptr;
        pb->unified_alias_bytes = 0;
        pb->unified_alias_is_view = false;
        std::vector<uint64_t> held = std::move(pb->unified_held_frames);
        pb->unified_held_frames.clear();
        std::function<void()> cleanup;
        if (alias || !held.empty()) {
            cleanup = [this, alias, alias_bytes, alias_is_view, held = std::move(held)]() mutable {
                if (alias) {
                    if (alias_is_view)
                        os::unmap_view(alias, alias_bytes);
                    else
                        os::unmap_runs(alias, alias_bytes);
                }
                if (!held.empty()) {
                    if (card.on_free_worker())
                        host::mem::unpin_frames(held.data(), held.size());
                    else
                        enqueue_pending_unpins(held);
                }
            };
        }
        card.free_async(pb->memory, pb->buffer, std::move(cleanup));
        if (pb->is_sysmem) {
            st.placed_sysmem_bytes -= pb->size;
        } else {
            if (!pb->whole_pool)
                bar_used -= pb->size;
            st.tier2_placed_bytes -= pb->size;
        }
        delete pb;
    });
}

void GpuMemory::Impl::free_placed_now(PlacedBuffer* pb) {
    if (!pb)
        return;
    diag_unmap_guest(pb->va, pb->size, pb->device_address);
    diag_unmap_device(pb->device_address, pb->size, pb->va);
    if (pb->mapped)
        unmap_placed_locked(pb, false, nullptr);
    if (pb->twin_map) {
        if (pb->twin_memory)
            vkUnmapMemory(ctx.device, pb->twin_memory);
        pb->twin_map = nullptr;
    }
    if (pb->twin_memory) {
        vkFreeMemory(ctx.device, pb->twin_memory, nullptr);
        pb->twin_memory = VK_NULL_HANDLE;
    }
    if (pb->twin_buffer) {
        vkDestroyBuffer(ctx.device, pb->twin_buffer, nullptr);
        pb->twin_buffer = VK_NULL_HANDLE;
    }
    if (pb->direct_suffix_wb_va) {
        directory.remove_frame_entry(pb->direct_suffix_wb_va, pb->direct_suffix_wb_size);
        os::unmap(reinterpret_cast<void*>(pb->direct_suffix_wb_va), pb->direct_suffix_wb_size);
        pb->direct_suffix_wb_va = 0;
        pb->direct_suffix_wb_size = 0;
        pb->direct_suffix_ae_offset = 0;
    }
    vkDestroyBuffer(ctx.device, pb->buffer, nullptr);
    card.free(pb->memory);
    if (pb->unified_alias_map) {
        if (pb->unified_alias_is_view)
            os::unmap_view(pb->unified_alias_map, pb->unified_alias_bytes);
        else
            os::unmap_runs(pb->unified_alias_map, pb->unified_alias_bytes);
        pb->unified_alias_map = nullptr;
        pb->unified_alias_bytes = 0;
        pb->unified_alias_is_view = false;
    }
    if (!pb->unified_held_frames.empty()) {
        enqueue_pending_unpins(pb->unified_held_frames);
        pb->unified_held_frames.clear();
    }
    if (pb->is_sysmem) {
        st.placed_sysmem_bytes -= pb->size;
    } else {
        if (!pb->whole_pool)
            bar_used -= pb->size;
        st.tier2_placed_bytes -= pb->size;
    }
    delete pb;
}

bool GpuMemory::Impl::unmap_host_placed_locked(PlacedBuffer* pb) {
    if (!pb->host_placed)
        return false;
    if (pb->mapped && pb->memory)
        vkUnmapMemory(ctx.device, pb->memory);
    pb->mapped = false;
    std::erase(active_placed, pb);
    return true;
}

// Places Low4G graphics ranges A..E (185 MiB) into ONE contiguous ReBAR VkBuffer with an OPAQUE_FD twin CPU mapping
// (`pb->twin_map`). Ranges A (or A+B without range_c_shadow) stay on cached memfd and commit directly into `twin_map`
// on descriptor writes; Ranges C..E (or B..E with B+C shadow) are mapped card memory; Range E's GPU-RO suffix
// (including RangeE_Sub390 per M2) is carved back to cached memfd at boot (`apply_frame_arena_suffix_locked`) and
// commits directly into `twin_map` on `EventSource::ExplicitWriteback`. Zero DirectCopy, zero fallbacks.
void GpuMemory::Impl::try_place_ae_locked() {
    if (ae_placed || unified_memory)
        return;
    // If any two already-mapped regions in A..E are non-adjacent (synthetic partial test layout), place individually.
    for (uint32_t i = 0; i < 4u; ++i) {
        if (ae_regions[i] && !ae_regions[i]->dead && ae_regions[i]->mapped == ae_regions[i]->npages &&
            ae_regions[i + 1] && !ae_regions[i + 1]->dead && ae_regions[i + 1]->mapped == ae_regions[i + 1]->npages &&
            ae_regions[i]->base + ae_regions[i]->size != ae_regions[i + 1]->base) {
            for (int j = 0; j < 5; ++j)
                if (ae_regions[j] && !ae_regions[j]->dead && ae_regions[j]->mapped == ae_regions[j]->npages &&
                    !ae_regions[j]->placed.load(std::memory_order_relaxed)) {
                    if (has_placed)
                        place_region_locked(ae_regions[j]);
                    else
                        bind_unified_host_buffer_locked(ae_regions[j]);
                }
            return;
        }
    }
    for (uint32_t i = 0; i < 5u; ++i)
        if (!ae_regions[i] || ae_regions[i]->dead || ae_regions[i]->mapped != ae_regions[i]->npages)
            return;
    const uint64_t va = ae_regions[0]->base;
    const uint64_t total = (ae_regions[4]->base + ae_regions[4]->size) - va;
    PlacedBuffer* direct_pb = nullptr;
    bool direct_reattach = false;
    if (pending_ae_placeholder && pending_ae_placeholder->va == va && pending_ae_placeholder->size == total) {
        direct_pb = std::exchange(pending_ae_placeholder, nullptr);
    } else {
        bool any_external_ae = false;
        for (uint32_t i = 0; i < 5u; ++i)
            if (ae_regions[i]->region && ae_regions[i]->region->window == host::mem::Window::External)
                any_external_ae = true;
        if (any_external_ae) {
            for (auto it = deferred_ae_unmaps.begin(); it != deferred_ae_unmaps.end(); ++it) {
                PlacedBuffer* dpb = *it;
                if (dpb && dpb->host_placed && dpb->mapped && dpb->va == va && dpb->size == total) {
                    direct_pb = dpb;
                    direct_reattach = true;
                    deferred_ae_unmaps.erase(it);
                    break;
                }
            }
            if (!direct_pb)
                stop("FrameArena A-E [0x%llx..0x%llx) is Window::External without a matching live ReBAR buffer",
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(va + total));
        }
    }
    if (direct_pb) {
        // Direct Live ReBAR FrameArena (Windows discrete ReBAR GPU without VK_EXT_map_memory_placed):
        // The single mapped ReBAR VkBuffer placed by place_placeholder() directly backs Ranges A..E for both CPU and
        // GPU with zero commit hooks for Ranges C/D/Pool 1. Range A+B+C get a lock-free WB shadow
        // (seeded from live VA) while immutable-Range-C checks remain strictly scoped to Range C (`ae_regions[2]`).
        for (uint32_t i = 0; i < 5u; ++i)
            assert_m9_placed(ae_regions[i], ae_regions[i]->base, ae_regions[i]->base + ae_regions[i]->size,
                             ae_regions[i]->cls.pool);
        PlacedBuffer* pb = direct_pb;
        pb->whole_pool = false;
        pb->host_placed = true;
        pb->mapped = true;
        pb->pool = "ranges A-E";
        pb->commit_prefix_count = 0;
        pb->commit_prefix_size = 0;
        pb->commit_suffix_va = 0;
        pb->commit_suffix_size = 0;
        pb->suffix_rings_carved = false;

        if (!direct_reattach) {
            st.tier2_placed_bytes += total;
            ++st.tier2_placed_count;
            active_placed.push_back(pb);
        }

        if (guard::installed())
            guard::forget_pages(va, total / kSub);
        for (uint32_t i = 0; i < 5u; ++i)
            mark_placed_frames_locked(ae_regions[i], pb, ae_regions[i]->base,
                                      ae_regions[i]->base + ae_regions[i]->size);
        diag_map(pb->va, pb->size, pb->device_address, pb->pool);
        ae_placed = pb;
        for (uint32_t i = 0; i < 5u; ++i)
            ae_regions[i]->placed.store(pb, std::memory_order_release);
        note_device_span_change();
        {
            StorageObject obj{};
            obj.guest_va = pb->va;
            obj.bytes = pb->size;
            obj.buffer = pb->buffer;
            obj.buffer_offset = 0;
            obj.device_address = pb->device_address;
            obj.storage_class = StorageClass::MappedCard;
            obj.kind = StorageKind::FrameArena;
            obj.row = Row::Shared;
            directory.replace_frame_entries(obj);
        }
        frame_arena_end.store(va + total, std::memory_order_relaxed);
        frame_arena_size.store(total, std::memory_order_relaxed);
        frame_arena_base.store(va, std::memory_order_release);
        if (pb->device_address) {
            frame_arena_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
            frame_arena_dev_lo.store(pb->device_address, std::memory_order_release);
            frame_arena_backed_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
            frame_arena_backed_dev_lo.store(pb->device_address, std::memory_order_release);
        }
        frame_arena_twin.store(nullptr, std::memory_order_relaxed);
        frame_suffix_dst_base.store(nullptr, std::memory_order_relaxed);
        frame_range_c_base.store(ae_regions[2]->base, std::memory_order_relaxed);
        frame_range_cde_bytes.store((ae_regions[4]->base + ae_regions[4]->size) - ae_regions[2]->base,
                                    std::memory_order_relaxed);
        frame_prefix_hi.store(0, std::memory_order_relaxed);
        frame_prefix_lo.store(0, std::memory_order_seq_cst);
        frame_suffix_hi.store(0, std::memory_order_relaxed);
        frame_suffix_lo.store(0, std::memory_order_seq_cst);
        frame_suffix_dev_hi.store(0, std::memory_order_relaxed);
        frame_suffix_dev_lo.store(0, std::memory_order_release);
        notify_frame_arena_changed();

        bool shadow_registered = false;
        const bool range_abc_contiguous = ae_regions[0] && !ae_regions[0]->dead && ae_regions[0]->size &&
                                          ae_regions[1] && !ae_regions[1]->dead && ae_regions[1]->size &&
                                          ae_regions[2] && !ae_regions[2]->dead && ae_regions[2]->size &&
                                          ae_regions[0]->base + ae_regions[0]->size == ae_regions[1]->base &&
                                          ae_regions[1]->base + ae_regions[1]->size == ae_regions[2]->base;
        if (range_abc_contiguous) {
            uint64_t shadow_base = ae_regions[0]->base;
            const uint64_t shadow_size = ae_regions[0]->size + ae_regions[1]->size + ae_regions[2]->size;
            if (range_c_shadow_register(
                    shadow_base, shadow_size,
                    [](uint8_t* dst, uint64_t sz, void* raw) {
                        const uint64_t live_va = *static_cast<const uint64_t*>(raw);
                        std::memcpy(dst, reinterpret_cast<const void*>(live_va), sz);
                    },
                    &shadow_base, ae_regions[2]->base, ae_regions[2]->size)) {
                shadow_registered = true;
                trace("registered Range A+B+C WB shadow for [0x%llx..0x%llx) (%llu MiB, immutable Range C "
                      "[0x%llx..0x%llx))",
                      static_cast<unsigned long long>(shadow_base),
                      static_cast<unsigned long long>(shadow_base + shadow_size),
                      static_cast<unsigned long long>(shadow_size >> 20),
                      static_cast<unsigned long long>(ae_regions[2]->base),
                      static_cast<unsigned long long>(ae_regions[2]->base + ae_regions[2]->size));
            }
        }
        sync_range_c_spot_check();
        DIAG_ALWAYS(mem_frame_arena_layout,
                    "region=range_ae va=%#llx end=%#llx mib=%llu mode=direct_rebar shadow=%d dev=%#llx",
                    static_cast<unsigned long long>(va), static_cast<unsigned long long>(va + total),
                    static_cast<unsigned long long>(total >> 20), shadow_registered ? 1 : 0,
                    static_cast<unsigned long long>(pb->device_address));
        return;
    }
    if (!has_placed) {
        // Fallback when VK_EXT_map_memory_placed is absent and Direct Live ReBAR placeholder placement was not used
        // (e.g. BAR budget exceeded or software/non-ReBAR device): bind one coherent host-imported span covering A..E.
        for (uint32_t i = 0; i < 5u; ++i) {
            if (PlacedBuffer* old = ae_regions[i]->placed.exchange(nullptr, std::memory_order_acq_rel)) {
                directory.remove_frame_entry(old->va, old->size);
                destroy_placed_later(old);
                note_device_span_change();
            }
        }
        PlacedBuffer* pb =
            bind_unified_host_span_locked(va, total, StorageKind::FrameArena, /*in_frame_arena=*/true, ae_regions[0]);
        if (!pb) {
            stop("FrameArena (ranges A-E, %llu MiB at 0x%llx) host-import placement failed",
                 static_cast<unsigned long long>(total >> 20), static_cast<unsigned long long>(va));
        }
        pb->pool = "ranges A-E";
        const uint64_t prefix_size = ae_regions[0]->size + ae_regions[1]->size;
        pb->commit_prefix_count = 2u;
        pb->commit_prefix_size = prefix_size;
        ae_placed = pb;
        for (uint32_t i = 0; i < 5u; ++i)
            ae_regions[i]->placed.store(pb, std::memory_order_release);
        note_device_span_change();
        {
            StorageObject obj{};
            obj.guest_va = pb->va;
            obj.bytes = pb->size;
            obj.buffer = pb->buffer;
            obj.buffer_offset = 0;
            obj.device_address = pb->device_address;
            obj.storage_class = StorageClass::HostHeap;
            obj.kind = StorageKind::FrameArena;
            obj.row = Row::Shared;
            directory.replace_frame_entries(obj);
        }
        frame_arena_end.store(va + total, std::memory_order_relaxed);
        frame_arena_size.store(total, std::memory_order_relaxed);
        frame_arena_base.store(va, std::memory_order_release);
        if (pb->device_address) {
            frame_arena_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
            frame_arena_dev_lo.store(pb->device_address, std::memory_order_release);
            frame_arena_backed_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
            frame_arena_backed_dev_lo.store(pb->device_address, std::memory_order_release);
        }
        frame_arena_twin.store(nullptr, std::memory_order_relaxed);
        frame_suffix_dst_base.store(nullptr, std::memory_order_relaxed);
        frame_range_c_base.store(ae_regions[2]->base, std::memory_order_relaxed);
        frame_range_cde_bytes.store((ae_regions[4]->base + ae_regions[4]->size) - ae_regions[2]->base,
                                    std::memory_order_relaxed);
        frame_prefix_hi.store(va + prefix_size, std::memory_order_relaxed);
        frame_prefix_lo.store(va, std::memory_order_seq_cst);
        notify_frame_arena_changed();
        sync_range_c_spot_check();
        if (pending_frame_suffix_va)
            apply_frame_arena_suffix_locked(pending_frame_suffix_va, /*from_live_vram=*/false);
        return;
    }
    bool overlap_deferred = false;
    for (const PlacedBuffer* dpb : deferred_ae_unmaps) {
        if (dpb && dpb->va < va + total && va < dpb->va + dpb->size) {
            overlap_deferred = true;
            break;
        }
    }
    if (overlap_deferred) {
        for (uint32_t i = 0; i < 5u; ++i)
            if (!ae_regions[i]->placed.load(std::memory_order_relaxed))
                place_region_locked(ae_regions[i]);
        return;
    }
    for (uint32_t i = 0; i < 5u; ++i)
        assert_m9_placed(ae_regions[i], ae_regions[i]->base, ae_regions[i]->base + ae_regions[i]->size,
                         ae_regions[i]->cls.pool);
    PlacedAllocFailure fail{};
    const FrameArenaPlan plan = plan_frame_arena(twin_types, small_bar_host);
    if (plan.type == UINT32_MAX)
        stop("FrameArena (ranges A-E, %llu MiB at 0x%llx): no host-visible memory type allows an exportable "
             "buffer (export_types=%#x)",
             static_cast<unsigned long long>(total >> 20), static_cast<unsigned long long>(va), export_types);
    PlacedBuffer* pb = allocate_placed_locked(va, total, "ranges A-E", plan.sysmem, &fail,
                                              /*want_twin_map=*/true);
    if (!pb) {
        stop("FrameArena (ranges A-E, %llu MiB at 0x%llx) %s placement failed (%s, VkResult %d)",
             static_cast<unsigned long long>(total >> 20), static_cast<unsigned long long>(va),
             plan.sysmem ? "RAM twin" : "ReBAR", fail.reason,
             static_cast<int>(fail.vk_result));
    }
    if (plan.sysmem)
        DIAG_ALWAYS(mem_frame_arena_layout, "region=range_ae mode=sysmem_twin mib=%llu type=%u reason=%s",
                    static_cast<unsigned long long>(total >> 20), plan.type,
                    small_bar_host ? "small_bar" : "rebar_not_exportable");
    const bool range_bc_contiguous = ae_regions[1] && !ae_regions[1]->dead && ae_regions[1]->size && ae_regions[2] &&
                                     !ae_regions[2]->dead && ae_regions[2]->size &&
                                     ae_regions[1]->base + ae_regions[1]->size == ae_regions[2]->base;
    bool shadow_registered = false;
    bool range_b_live_with_shadow = false;
    if (ae_regions[2] && !ae_regions[2]->dead && ae_regions[2]->size) {
        struct SeedCtx {
            RegionState* rb;
            RegionState* rc;
            const uint8_t* view;
        } sctx{range_bc_contiguous ? ae_regions[1] : nullptr, ae_regions[2], view};
        const uint64_t shadow_base = range_bc_contiguous ? ae_regions[1]->base : ae_regions[2]->base;
        const uint64_t shadow_size =
            range_bc_contiguous ? (ae_regions[1]->size + ae_regions[2]->size) : ae_regions[2]->size;
        if (range_c_shadow_register(
                shadow_base, shadow_size,
                [](uint8_t* dst, uint64_t, void* raw) {
                    const auto* c = static_cast<const SeedCtx*>(raw);
                    uint64_t off = 0;
                    if (c->rb) {
                        for (uint64_t p = 0; p < c->rb->npages; ++p)
                            if (const uint32_t f = c->rb->frames[p])
                                std::memcpy(dst + off + p * kPage, c->view + static_cast<uint64_t>(f) * kPage, kPage);
                        off += c->rb->size;
                    }
                    for (uint64_t p = 0; p < c->rc->npages; ++p)
                        if (const uint32_t f = c->rc->frames[p])
                            std::memcpy(dst + off + p * kPage, c->view + static_cast<uint64_t>(f) * kPage, kPage);
                },
                &sctx, ae_regions[2]->base, ae_regions[2]->size)) {
            shadow_registered = true;
            range_b_live_with_shadow = range_bc_contiguous;
            trace("registered Range %s WB shadow for [0x%llx..0x%llx) (%llu MiB, immutable Range C [0x%llx..0x%llx))",
                  range_b_live_with_shadow ? "B+C" : "C", static_cast<unsigned long long>(shadow_base),
                  static_cast<unsigned long long>(shadow_base + shadow_size),
                  static_cast<unsigned long long>(shadow_size >> 20),
                  static_cast<unsigned long long>(ae_regions[2]->base),
                  static_cast<unsigned long long>(ae_regions[2]->base + ae_regions[2]->size));
        }
    }
    const uint32_t prefix_count = range_b_live_with_shadow ? 1u : 2u;
    // Read the card mappings in before the seeds below and the title's first writes (rebar_prefault.h), once, here:
    // the placed map from the end of the prefix up (the prefix goes back to the frame file below) and the whole twin,
    // through which the prefix and the Range E suffix are committed.
    if (!plan.sysmem && rebar_prefault_wanted(opt.rebar_prefault, mem_props.memoryTypes[plan.type].propertyFlags)) {
        uint64_t prefix = 0;
        for (uint32_t i = 0; i < prefix_count; ++i)
            prefix += ae_regions[i]->size;
        (void)prefault_mapping(reinterpret_cast<const void*>(va + prefix), total - prefix);
        if (pb->twin_map)
            (void)prefault_mapping(pb->twin_map, total);
    }
    uint64_t prefix_size = 0;
    for (uint32_t i = 0; i < prefix_count; ++i) {
        prefix_size += ae_regions[i]->size;
        seed_twin_from_view(ae_regions[i], pb->twin_map, va, ae_regions[i]->base,
                            ae_regions[i]->base + ae_regions[i]->size);
    }
    for (uint32_t i = prefix_count; i < 5u; ++i)
        seed_placed_from_view(ae_regions[i], ae_regions[i]->base, ae_regions[i]->base + ae_regions[i]->size);
    for (uint32_t i = 0; i < prefix_count; ++i)
        remap_memfd_range(ae_regions[i], ae_regions[i]->base, ae_regions[i]->base + ae_regions[i]->size);
    if (guard::installed())
        guard::forget_pages(va, total / kSub);

    pb->commit_prefix_size = prefix_size;
    pb->commit_prefix_count = prefix_count;
    for (uint32_t i = prefix_count; i < 5u; ++i)
        mark_placed_frames_locked(ae_regions[i], pb, ae_regions[i]->base, ae_regions[i]->base + ae_regions[i]->size);
    diag_map(pb->va, pb->size, pb->device_address, pb->pool);
    ae_placed = pb;
    for (uint32_t i = 0; i < 5u; ++i)
        ae_regions[i]->placed.store(pb, std::memory_order_release);
    note_device_span_change();
    {
        StorageObject obj{};
        obj.guest_va = pb->va;
        obj.bytes = pb->size;
        obj.buffer = pb->buffer;
        obj.buffer_offset = 0;
        obj.device_address = pb->device_address;
        obj.storage_class = pb->is_sysmem ? StorageClass::HostHeap : StorageClass::MappedCard;
        obj.kind = StorageKind::FrameArena;
        obj.row = Row::Shared;
        directory.replace_frame_entries(obj);
    }
    frame_arena_end.store(va + total, std::memory_order_relaxed);
    frame_arena_size.store(total, std::memory_order_relaxed);
    frame_arena_base.store(va, std::memory_order_release);
    if (pb->device_address) {
        frame_arena_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
        frame_arena_dev_lo.store(pb->device_address, std::memory_order_release);
        frame_arena_backed_dev_hi.store(pb->device_address + pb->size, std::memory_order_relaxed);
        frame_arena_backed_dev_lo.store(pb->device_address, std::memory_order_release);
    }
    frame_arena_twin.store(pb->twin_map, std::memory_order_relaxed);
    frame_suffix_dst_base.store(nullptr, std::memory_order_relaxed);
    frame_range_c_base.store(ae_regions[2]->base, std::memory_order_relaxed);
    frame_range_cde_bytes.store((ae_regions[4]->base + ae_regions[4]->size) - ae_regions[2]->base,
                                std::memory_order_relaxed);
    frame_prefix_hi.store(va + prefix_size, std::memory_order_relaxed);
    frame_prefix_lo.store(va, std::memory_order_seq_cst);
    notify_frame_arena_changed();
    (void)shadow_registered;
    sync_range_c_spot_check();
    if (pending_frame_suffix_va)
        apply_frame_arena_suffix_locked(pending_frame_suffix_va, /*from_live_vram=*/false);
}

namespace {

bool range_c_live_read_m3_safe(uint64_t guest_va, void* dst, size_t bytes) noexcept {
    std::memcpy(dst, reinterpret_cast<const void*>(guest_va), bytes);
    return true;
}

void range_c_spot_check_m3_safe(const RangeCShadowView* v, uint64_t guest_va, const void* shadow_ptr, size_t bytes,
                                uint64_t caller_pc) noexcept {
    range_c_shadow_verify_slot(v, guest_va, shadow_ptr, bytes, &range_c_live_read_m3_safe, caller_pc);
}

} // namespace

void GpuMemory::Impl::sync_range_c_spot_check() const noexcept {
    const bool chk_on = opt.write_guard || frame_suffix_check_enabled.load(std::memory_order_acquire);
    range_c_shadow_set_descriptor_checking(chk_on);
    if (opt.write_guard && range_c_shadow_active())
        range_c_shadow_set_spot_check(&range_c_spot_check_m3_safe, kRangeCSpotCheckDefaultMask);
    else
        range_c_shadow_set_spot_check(nullptr);
    if (frame_suffix_check_enabled.load(std::memory_order_acquire) &&
        frame_prefix_lo.load(std::memory_order_acquire) != 0 &&
        frame_arena_twin.load(std::memory_order_acquire) != nullptr) {
        range_a_prefix_set_spot_check(&Impl::frame_prefix_spot_check_cb, const_cast<Impl*>(this));
    } else {
        range_a_prefix_clear_spot_check_if_owner(const_cast<Impl*>(this));
    }
}

void GpuMemory::Impl::drain_deferred_ae_unmaps_locked(bool force_all) {
    for (auto it = deferred_ae_unmaps.begin(); it != deferred_ae_unmaps.end();) {
        PlacedBuffer* pb = *it;
        bool still_occupied = false;
        if (!force_all && pb) {
            for (uint32_t i = 0; i < 5u; ++i) {
                const RegionState* r = ae_regions[i];
                if (r && !r->dead && r->base < pb->va + pb->size && pb->va < r->base + r->size) {
                    still_occupied = true;
                    break;
                }
            }
        }
        if (still_occupied) {
            ++it;
            continue;
        }
        it = deferred_ae_unmaps.erase(it);
        if (!pb)
            continue;
        if (force_all) {
            free_placed_now(pb);
        } else {
            unmap_placed_locked(pb, false, nullptr);
            destroy_placed_later(pb);
        }
    }
}

void GpuMemory::Impl::teardown_ae_placed_locked(RegionState* target, uint64_t drop_lo, uint64_t drop_hi) {
    if (!ae_placed)
        return;
    range_c_shadow_unregister();
    PlacedBuffer* pb = ae_placed;
    ae_placed = nullptr;
    // Dekker-drain lock-free prefix/suffix commit writers before freeing the OPAQUE_FD twin mapping.
    clear_frame_arena_commit_locked();
    if (pb->twin_map) {
        if (pb->twin_memory)
            vkUnmapMemory(ctx.device, pb->twin_memory);
        pb->twin_map = nullptr;
    }
    if (pb->twin_memory) {
        vkFreeMemory(ctx.device, pb->twin_memory, nullptr);
        pb->twin_memory = VK_NULL_HANDLE;
    }
    if (pb->twin_buffer) {
        vkDestroyBuffer(ctx.device, pb->twin_buffer, nullptr);
        pb->twin_buffer = VK_NULL_HANDLE;
    }
    for (uint32_t f : pb->placed_frames)
        if (frames[f].tier2_placed > 0)
            --frames[f].tier2_placed;
    pb->placed_frames.clear();
    for (uint32_t i = 0; i < 5u; ++i)
        if (ae_regions[i])
            ae_regions[i]->placed.store(nullptr, std::memory_order_release);
    note_device_span_change();

    if (pb->host_placed) {
        bool any_surviving = false;
        bool range_e_surviving = false;
        for (uint32_t i = 0; i < 5u; ++i) {
            RegionState* rs = ae_regions[i];
            if (!rs || rs->dead)
                continue;
            const bool survives = (rs != target) || (drop_lo > rs->base || drop_hi < rs->base + rs->size);
            if (survives) {
                any_surviving = true;
                if (i == 4u)
                    range_e_surviving = true;
            }
        }
        if (pb->direct_suffix_wb_va) {
            if (pending_frame_suffix_va == pb->direct_suffix_wb_va) {
                pending_frame_suffix_va = 0;
                pending_frame_ring_count = 0;
            }
            directory.remove_frame_entry(pb->direct_suffix_wb_va, pb->direct_suffix_wb_size);
            if (!range_e_surviving) {
                os::unmap(reinterpret_cast<void*>(pb->direct_suffix_wb_va), pb->direct_suffix_wb_size);
                pb->direct_suffix_wb_va = 0;
                pb->direct_suffix_wb_size = 0;
                pb->direct_suffix_ae_offset = 0;
            }
        }
        pb->commit_prefix_size = 0;
        pb->commit_prefix_count = 0;
        pb->commit_suffix_va = 0;
        pb->commit_suffix_size = 0;
        pb->suffix_rings_carved = false;
        directory.remove_frame_entry(pb->va, pb->size);
        if (!any_surviving) {
            unmap_host_placed_locked(pb);
            destroy_placed_later(pb);
        } else {
            // Keep the single vkMapMemory mapping (and WB suffix if Range E survives) alive until all surviving
            // siblings release (or shutdown(), e.g. 0x142473090 releases E, D, C, A without B).
            deferred_ae_unmaps.push_back(pb);
        }
        return;
    }

    if (pb->is_unified_import) {
        if (pb->commit_suffix_size && guard::installed()) {
            check_guard_uncommitted_locked(pb->commit_suffix_va, pb->commit_suffix_va + pb->commit_suffix_size,
                                           "range E suffix");
            guard::forget_pages(pb->commit_suffix_va, pb->commit_suffix_size / kSub);
            forget_guard_committed_pages_locked(pb->commit_suffix_va, pb->commit_suffix_va + pb->commit_suffix_size);
        }
        pb->commit_prefix_size = 0;
        pb->commit_prefix_count = 0;
        pb->commit_suffix_va = 0;
        pb->commit_suffix_size = 0;
        pb->suffix_rings_carved = false;
        directory.remove_frame_entry(pb->va, pb->size);
        for (uint32_t i = 0; i < 5u; ++i) {
            RegionState* rs = ae_regions[i];
            if (!rs || rs->dead || rs == target)
                continue;
            if (rs->mapped == rs->npages && !rs->placed.load(std::memory_order_relaxed))
                bind_unified_host_buffer_locked(rs);
        }
        destroy_placed_later(pb);
        return;
    }

    auto for_surviving = [&](RegionState* rs, auto&& fn) HOST_REQUIRES(state_mu) {
        if (!rs || rs->dead || rs->mapped != rs->npages)
            return;
        const uint64_t r_lo = rs->base, r_hi = rs->base + rs->size;
        if (rs != target) {
            fn(r_lo, r_hi);
            return;
        }
        const uint64_t left_hi = std::min(drop_lo, r_hi);
        if (r_lo < left_hi)
            fn(r_lo, left_hi);
        const uint64_t right_lo = std::max(drop_hi, r_lo);
        if (right_lo < r_hi)
            fn(right_lo, r_hi);
    };
    const uint32_t prefix_count = pb->commit_prefix_count ? pb->commit_prefix_count : 2u;
    const uint64_t live_hi = pb->va + pb->size - pb->commit_suffix_size;
    // Copy back and atomically MAP_FIXED-remap ONLY the surviving ReBAR-mapped middle regions (C..E_prefix) directly
    // to cached memfd. Prefix (A / A+B) and Range E suffix are already on cached memfd and stay continuously mapped
    // with zero PROT_NONE window.
    for (uint32_t i = prefix_count; i < 5u; ++i)
        for_surviving(ae_regions[i], [&](uint64_t s_lo, uint64_t s_hi) HOST_REQUIRES(state_mu) {
            const uint64_t c_hi = std::min(s_hi, live_hi);
            if (s_lo >= c_hi)
                return;
            copy_back_placed_locked(ae_regions[i], pb, s_lo, c_hi);
            remap_memfd_range(ae_regions[i], s_lo, c_hi);
            if (guard::installed()) {
                guard::forget_pages(s_lo, (c_hi - s_lo) / kSub);
                forget_guard_committed_pages_locked(s_lo, c_hi);
            }
        });
    if (pb->commit_suffix_size && guard::installed()) {
        check_guard_uncommitted_locked(pb->commit_suffix_va, pb->commit_suffix_va + pb->commit_suffix_size,
                                       "range E suffix");
        guard::forget_pages(pb->commit_suffix_va, pb->commit_suffix_size / kSub);
        forget_guard_committed_pages_locked(pb->commit_suffix_va, pb->commit_suffix_va + pb->commit_suffix_size);
    }
    pb->commit_prefix_size = 0;
    pb->commit_prefix_count = 0;
    pb->commit_suffix_va = 0;
    pb->commit_suffix_size = 0;
    pb->suffix_rings_carved = false;

    bool any_surviving = false;
    for (uint32_t i = 0; i < 5u; ++i) {
        RegionState* rs = ae_regions[i];
        if (!rs || rs->dead)
            continue;
        if (rs == target) {
            if (drop_lo > rs->base || drop_hi < rs->base + rs->size)
                any_surviving = true;
        } else {
            any_surviving = true;
            if (rs->mapped == rs->npages && !rs->placed.load(std::memory_order_relaxed)) {
                if (unified_memory)
                    bind_unified_host_buffer_locked(rs);
                else
                    place_region_locked(rs);
            }
        }
    }
    directory.remove_frame_entry(pb->va, pb->size);
    if (!any_surviving) {
        unmap_placed_locked(pb, false, nullptr);
        destroy_placed_later(pb);
    } else {
        // Defer vkUnmapMemory2(UNMAP_RESERVE) until every surviving sibling in [pb->va, pb->va + pb->size) is
        // released (or shutdown) so UNMAP_RESERVE never punches a PROT_NONE hole across live sibling mappings.
        deferred_ae_unmaps.push_back(pb);
    }
}

// M21: Shared teardown helper for on_before_unmap and on_region_released (avoids duplicate loops).
void GpuMemory::Impl::teardown_region_placements_locked(RegionState* rs, uint64_t lo, uint64_t hi, bool releasing,
                                                        StateLock* lk) {
    if (!rs)
        return;
    if (rs->ae_role) {
        const uint64_t r_lo = releasing ? rs->base : lo;
        const uint64_t r_hi = releasing ? (rs->base + rs->size) : hi;
        if (ae_placed && ae_placed->va < r_hi && r_lo < ae_placed->va + ae_placed->size)
            teardown_ae_placed_locked(rs, r_lo, r_hi);
        if (releasing && ae_regions[rs->ae_role - 1] == rs)
            ae_regions[rs->ae_role - 1] = nullptr;
        if (releasing && !deferred_ae_unmaps.empty())
            drain_deferred_ae_unmaps_locked(false);
    }
    if (rs->pool_demand)
        teardown_demand_region_locked(rs, lo, hi, releasing, lk);
    if (rs->pool_placed) {
        if (!releasing && (lo > rs->base || hi < rs->base + rs->size))
            stop("part of %s is unmapped at 0x%llx (+0x%llx) while the heap is in single storage: not built",
                 rs->cls.pool, static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi - lo));
        PlacedBuffer* pb = rs->placed.exchange(nullptr);
        if (pb)
            note_device_span_change();
        rs->pool_placed = false;
        if (rs == slot2_primary_rs) {
            directory.clear_slot2_whole();
            slot2_checking.note_span_unmapped(pb->va);
        } else if (rs->ae_role)
            directory.remove_frame_entry(pb->va, pb->size);
        else
            directory.remove_general_overlapping(pb->va, pb->va + pb->size);
        unmap_placed_locked(pb, true, rs);
        destroy_placed_later(pb);
    } else if (PlacedBuffer* pb = rs->placed.load(std::memory_order_acquire); pb && pb->is_unified_import) {
        if (rs->placed.compare_exchange_strong(pb, nullptr, std::memory_order_acq_rel)) {
            if (rs == slot2_primary_rs) {
                directory.clear_slot2_whole();
                slot2_checking.note_span_unmapped(pb->va);
            } else if (rs->ae_role)
                directory.remove_frame_entry(pb->va, pb->size);
            else
                directory.remove_general_overlapping(pb->va, pb->va + pb->size);
            destroy_placed_later(pb);
        }
    }
}

// Allocates a device-local (or host-visible placed) buffer + memory in a single clean Vulkan allocation.
bool GpuMemory::Impl::alloc_vram_buffer_locked(uint64_t size, uint32_t mem_type, VkBuffer& out_buf,
                                               VkDeviceMemory& out_mem, uint64_t& out_addr,
                                               PlacedAllocFailure* out_fail, bool export_opaque_fd, bool* out_dedicated,
                                               uint64_t* out_alloc_size) {
    auto set_fail = [&](const char* reason, VkResult r) {
        if (out_fail)
            *out_fail = {reason, r};
    };
    const VkBufferUsageFlags usage = mirror_usage_for(opt);
    bool dedicated = false;
    if (export_opaque_fd) {
        VkPhysicalDeviceExternalBufferInfo ebi{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO};
        ebi.usage = usage;
        ebi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        VkExternalBufferProperties ebp{VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES};
        vkGetPhysicalDeviceExternalBufferProperties(ctx.physical_device, &ebi, &ebp);
        const VkExternalMemoryFeatureFlags feats = ebp.externalMemoryProperties.externalMemoryFeatures;
        if (!(feats & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ||
            !(feats & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
            set_fail("opaque_fd_unsupported", VK_ERROR_FEATURE_NOT_PRESENT);
            return false;
        }
        dedicated = (feats & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
    }
    VkExternalMemoryBufferCreateInfo ext_bi{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    ext_bi.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    if (export_opaque_fd)
        bi.pNext = &ext_bi;
    bi.size = size;
    bi.usage = usage;
    card.share_between_queues(bi);
    if (const VkResult r = vkCreateBuffer(ctx.device, &bi, nullptr, &out_buf); r != VK_SUCCESS) {
        set_fail("vkCreateBuffer", r);
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out_buf, &req);
    if (!(req.memoryTypeBits & (1u << mem_type))) {
        vkDestroyBuffer(ctx.device, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        set_fail("memtype_incompatible", VK_ERROR_FEATURE_NOT_PRESENT);
        return false;
    }
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkExportMemoryAllocateInfo exp{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exp.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkMemoryDedicatedAllocateInfo ded{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    ded.buffer = out_buf;
    if (export_opaque_fd) {
        flags.pNext = &exp;
        if (dedicated)
            exp.pNext = &ded;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &flags;
    ai.allocationSize = std::max<uint64_t>(req.size, size);
    ai.memoryTypeIndex = mem_type;
    const MemClass cls = (mem_props.memoryTypes[mem_type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                             ? MemClass::Shared
                             : MemClass::SysMem;
    if (const VkResult r = card.allocate(cls, ai, &out_mem); r != VK_SUCCESS) {
        vkDestroyBuffer(ctx.device, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        set_fail("vkAllocateMemory", r);
        return false;
    }
    if (const VkResult r = vkBindBufferMemory(ctx.device, out_buf, out_mem, 0); r != VK_SUCCESS)
        stop("binding a %llu MiB placed or twin buffer failed (VkResult %d)",
             static_cast<unsigned long long>(size >> 20), static_cast<int>(r));
    VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    da.buffer = out_buf;
    out_addr = vkGetBufferDeviceAddress(ctx.device, &da);
    if (out_dedicated)
        *out_dedicated = dedicated;
    if (out_alloc_size)
        *out_alloc_size = ai.allocationSize;
    return true;
}

// ---------------------------------------------------------------- OS-neutral placed/commit helpers

// Copies initial bytes from the frame-file view into a newly placed ReBAR mapping [lo, hi).
void GpuMemory::Impl::seed_placed_from_view(RegionState* rs, uint64_t lo, uint64_t hi) {
    uint64_t cur = lo;
    while (cur < hi) {
        const uint64_t page = (cur - rs->base) / kPage;
        const uint64_t sub_off = cur % kPage;
        const uint32_t f = rs->frames[page];
        const uint64_t end = std::min(hi, rs->base + (page + 1) * kPage);
        const uint64_t len = end - cur;
        if (f)
            std::memcpy(reinterpret_cast<void*>(cur), view + static_cast<uint64_t>(f) * kPage + sub_off, len);
        cur = end;
    }
}

// Copies initial bytes from the frame-file view into the host-internal twin mapping of a committed FrameArena range.
void GpuMemory::Impl::seed_twin_from_view(RegionState* rs, uint8_t* twin_base, uint64_t frame_base, uint64_t lo,
                                          uint64_t hi) {
    uint64_t cur = lo;
    while (cur < hi) {
        const uint64_t page = (cur - rs->base) / kPage;
        const uint64_t sub_off = cur % kPage;
        const uint32_t f = rs->frames[page];
        const uint64_t end = std::min(hi, rs->base + (page + 1) * kPage);
        const uint64_t len = end - cur;
        if (f)
            std::memcpy(twin_base + (cur - frame_base), view + static_cast<uint64_t>(f) * kPage + sub_off, len);
        cur = end;
    }
}

// M11: Copies [lo, hi) back from a placed ReBAR VkBuffer into the frame file via GPU DMA (~44 GiB/s, avoiding
// slow CPU BAR1 reads) BEFORE UNMAP_RESERVE + remap_memfd_range, preserving both CPU and GPU writes.
void GpuMemory::Impl::copy_back_placed_locked(RegionState* rs, PlacedBuffer* pb, uint64_t lo, uint64_t hi) {
    if (!rs || !pb || !pb->buffer || lo >= hi)
        return;
    lo = std::max(lo, std::max(rs->base, pb->va));
    hi = std::min(hi, std::min(rs->base + rs->size, pb->va + pb->size));
    if (lo >= hi)
        return;
    struct CopySpan {
        uint64_t src_off;
        uint64_t file_off;
        uint64_t len;
    };
    std::vector<CopySpan> spans;
    uint64_t cur = lo;
    while (cur < hi) {
        const uint64_t page = (cur - rs->base) / kPage;
        const uint32_t f = page < rs->frames.size() ? rs->frames[page] : 0;
        const uint64_t sub_off = cur % kPage;
        const uint64_t step = std::min(hi - cur, kPage - sub_off);
        if (f)
            spans.push_back({cur - pb->va, static_cast<uint64_t>(f) * kPage + sub_off, step});
        cur += step;
    }
    if (spans.empty())
        return;
    if (readback_failed) {
        state_mu.unlock();
        for (;;)
            std::this_thread::sleep_for(std::chrono::hours(24));
    }
    bool first_submit = true;
    for (const CopySpan& sp : spans) {
        vkResetCommandBuffer(readback_cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(readback_cmd, &bi);
        if (first_submit) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(readback_cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        }
        VkBufferCopy c{sp.src_off, 0, sp.len};
        vkCmdCopyBuffer(readback_cmd, pb->buffer, readback_buf, 1, &c);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT;
        vkCmdPipelineBarrier(readback_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        vkEndCommandBuffer(readback_cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &readback_cmd;
        std::vector<VkSemaphore> wsem;
        std::vector<uint64_t> wval;
        std::vector<VkPipelineStageFlags> wstage;
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        if (first_submit && append_reader_waits(wsem, wval, wstage, VK_PIPELINE_STAGE_TRANSFER_BIT)) {
            ts.waitSemaphoreValueCount = static_cast<uint32_t>(wval.size());
            ts.pWaitSemaphoreValues = wval.data();
            si.pNext = &ts;
            si.waitSemaphoreCount = static_cast<uint32_t>(wsem.size());
            si.pWaitSemaphores = wsem.data();
            si.pWaitDstStageMask = wstage.data();
        }
        first_submit = false;
        VkResult r = VK_SUCCESS;
        ctx.submitter->run_on(mem_queue, [&](VkQueue q) {
            r = ctx.submitter->check_device_lost(vkQueueSubmit(q, 1, &si, readback_fence), "memory readback submit");
        });
        if (r != VK_SUCCESS) {
            readback_failed = true;
            stop("placed copy-back submission failed (VkResult %d)", static_cast<int>(r));
        }
        if (const VkResult w =
                ctx.submitter->check_device_lost(wait_fence(ctx.device, readback_fence), "memory readback wait");
            w != VK_SUCCESS) {
            readback_failed = true;
            stop("placed copy-back submission did not complete (VkResult %d)", static_cast<int>(w));
        }
        vkResetFences(ctx.device, 1, &readback_fence);
        std::memcpy(view + sp.file_off, readback_ptr, sp.len);
    }
}

// M9: Assert before placing card/demand backing over [lo, hi) that no covered 64 KiB frame is aliased, reachable via a
// physical-frame array / page pool / streaming arena alias, or already backing a live placed mapping.
void GpuMemory::Impl::assert_m9_placed(RegionState* rs, uint64_t lo, uint64_t hi, const char* what) {
    const uint64_t p0 = (lo - rs->base) / kPage;
    const uint64_t p1 = (hi - rs->base + kPage - 1) / kPage;
    for (uint64_t p = p0; p < p1; ++p) {
        const uint32_t f = rs->frames[p];
        if (!f)
            stop("placed mapping (%s) at 0x%llx covers an unmapped page", what,
                 static_cast<unsigned long long>(rs->base + p * kPage));
        const FrameInfo& fi = frames[f];
        if (fi.map_count != 1 || fi.pool_maps != 0 || fi.alias_binds != 0 || fi.pins != 0 || fi.tier2_placed != 0)
            stop("placed mapping (%s) at 0x%llx: frame 0x%llx is aliased or reachable via frame array "
                 "(map_count=%u pool_maps=%u alias_binds=%u pins=%u tier2=%u, M9)",
                 what, static_cast<unsigned long long>(rs->base + p * kPage),
                 static_cast<unsigned long long>(host::mem::frame_id(f)), fi.map_count, fi.pool_maps, fi.alias_binds,
                 fi.pins, fi.tier2_placed);
    }
}

// M18: Marks every covered 64 KiB frame as backing a live placed mapping so later aliasing or pinning stops.
void GpuMemory::Impl::mark_placed_frames_locked(RegionState* rs, PlacedBuffer* pb, uint64_t lo, uint64_t hi) {
    if (!rs || !pb || lo >= hi)
        return;
    const uint64_t p0 = (lo - rs->base) / kPage;
    const uint64_t p1 = (hi - rs->base + kPage - 1) / kPage;
    for (uint64_t p = p0; p < p1; ++p) {
        if (const uint32_t f = rs->frames[p]) {
            ++frames[f].tier2_placed;
            pb->placed_frames.push_back(f);
        }
    }
}

void GpuMemory::Impl::unmark_placed_frames_locked(RegionState* rs, PlacedBuffer* pb, uint64_t lo, uint64_t hi) {
    if (!rs || !pb || lo >= hi)
        return;
    const uint64_t p0 = (lo - rs->base + kPage - 1) / kPage;
    const uint64_t p1 = (hi - rs->base) / kPage;
    if (p0 >= p1)
        return;
    std::unordered_set<uint32_t> drop;
    for (uint64_t p = p0; p < p1 && p < rs->frames.size(); ++p)
        if (const uint32_t f = rs->frames[p])
            drop.insert(f);
    if (drop.empty())
        return;
    std::vector<uint32_t> kept;
    kept.reserve(pb->placed_frames.size());
    for (uint32_t f : pb->placed_frames) {
        if (drop.erase(f)) {
            if (frames[f].tier2_placed)
                --frames[f].tier2_placed;
        } else {
            kept.push_back(f);
        }
    }
    pb->placed_frames.swap(kept);
}

} // namespace host::gfx::memory
