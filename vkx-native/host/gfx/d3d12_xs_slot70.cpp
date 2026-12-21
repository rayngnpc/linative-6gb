#include "gfx/d3d12_xs_internal.h"
#include "gfx/gfx_auditor.h"
#include "gfx/memory/unmap_ranges.h"
#include "gfx/xg_layout.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "gfx/d3d12_xs_objects.h"

namespace host::gfx {

namespace xs_detail {

// ---------------------------------------------------------------- non-streamed slot-70 texture cache
// Streamed textures (`ActiveViewContext::Kind::Publish`) are owned by StreamedTextureManager (right-sized dense
// VkImages uploaded asynchronously on `detile_queue_`) and RT-pool textures (`rt_registry().is_pool_va`) resolve
// directly through `RtRegistry`, so neither enters this cache.
//
// Remaining unavoidable non-streamed Slot-70 cases handled here (full-mip, `first_mip == 0`, epoch-retired on overlap
// or unmap, zero placeholders, zero B1 promotions, zero `run_now` / guest-free draining):
//   1. Boot splash / static non-streamed raw textures written directly by CPU into guest memory prior to Slot-70 SRV.
//   2. Pool-2 raw dynamic textures (e.g. `0x14193df4b` refilled in place via `XG::CopyIntoSubresource` with no
//      `ID3D12Resource` and no `MapTiles` remap): guest CPU writes tiled bytes and immediately binds the Slot-70 SRV
//      on the next `q0` command list, so redetile must order in the `q0` fixup CB ahead of that submission.
//   3. Op-0 placed/dictionary raw textures (no `grcTextureStreamer` / DirectStorage staging lifecycle) and Bink video
//      planes (`contents_from_guest = false`, initialized without detile).
// Because none of these receive DirectStorage staging chunks or streamer rank events, they cannot route through
// `StreamedTextureManager` / async `detile_queue_`; all eviction cleanup and `MapTiles` remap revalidation run off
// `slot70_mutex` with deferred image release (`defer_image_release`) so `q0` submission is never blocked here.

std::vector<Image*> collect_unpinned_address_textures_locked(XsDevice* dev) {
    std::vector<Image*> ready;
    if (dev->retired_address_textures.empty())
        return ready;
    // `slot70_epoch` is monotonically incremented strictly under `slot70_mutex`, so `front().first` is always the
    // earliest retired epoch. Stop scanning inline list slots as soon as any active list pins below it.
    const uint64_t earliest_retired = dev->retired_address_textures.front().first;
    uint64_t min_epoch = UINT64_MAX;
    const uint32_t n_inline =
        std::min<uint32_t>(dev->slot70_inline_next.load(std::memory_order_seq_cst), XsDevice::kSlot70InlineSlots);
    for (uint32_t i = 0; i < n_inline; ++i) {
        const uint64_t ep = dev->slot70_inline_epochs[i].epoch.load(std::memory_order_seq_cst);
        if (ep < earliest_retired)
            return ready;
        if (ep < min_epoch)
            min_epoch = ep;
    }
    for (const std::atomic<uint64_t>* ep_ptr : dev->live_list_epochs) {
        const uint64_t ep = ep_ptr->load(std::memory_order_seq_cst);
        if (ep < earliest_retired)
            return ready;
        if (ep < min_epoch)
            min_epoch = ep;
    }
    auto keep = dev->retired_address_textures.begin();
    for (auto& entry : dev->retired_address_textures) {
        if (entry.first <= min_epoch) {
            if (__builtin_expect(placed_census_enabled(), 0))
                dev->ctx->placed_census().on_slot70_epoch_retire_exit(*entry.second);
            ready.push_back(entry.second);
        } else {
            *keep++ = entry;
        }
    }
    dev->retired_address_textures.erase(keep, dev->retired_address_textures.end());
    dev->slot70_retired_count.store(uint32_t(dev->retired_address_textures.size()), std::memory_order_seq_cst);
    return ready;
}

void flush_slot70_evicted_cleanup(XsDevice* dev, std::vector<Slot70EvictedCleanup>& cleanup) {
    for (Slot70EvictedCleanup& item : cleanup) {
        if (!item.img)
            continue;
        if (item.note_replaced)
            note_address_texture_replaced(dev, item.img);
        item.img->release();
    }
    cleanup.clear();
}

void reap_retired_address_textures(XsDevice* dev, bool defer_release) {
    if (!dev)
        return;
    std::vector<Image*> ready;
    {
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        ready = collect_unpinned_address_textures_locked(dev);
    }
    if (ready.empty())
        return;
    if (defer_release) {
        dev->ctx->defer_image_release(std::move(ready));
    } else {
        for (Image* dead : ready)
            dead->release();
    }
}

void try_reap_retired_address_textures_nonblocking(XsDevice* dev) {
    if (!dev)
        return;
    std::vector<Image*> ready;
    {
        std::unique_lock<std::mutex> lock(dev->slot70_mutex, std::try_to_lock);
        if (!lock.owns_lock())
            return;
        ready = collect_unpinned_address_textures_locked(dev);
    }
    if (!ready.empty())
        dev->ctx->defer_image_release(std::move(ready));
}

void try_reap_retired_address_textures(XsDevice* dev) {
    if (!dev)
        return;
    std::vector<Image*> ready;
    {
        std::unique_lock<std::mutex> lock(dev->slot70_mutex, std::try_to_lock);
        if (!lock.owns_lock())
            return;
        ready = collect_unpinned_address_textures_locked(dev);
    }
    for (Image* dead : ready)
        dead->release();
}

void note_address_texture_replaced(XsDevice* dev, Image* old) {
    dev->slot70_replaced.fetch_add(1, std::memory_order_relaxed);
    bool described = false;
    {
        std::lock_guard<std::mutex> vl(old->views_mutex);
        for (ImageView* v : old->views) {
            if (const uint32_t h = v->heap_sampled.load(std::memory_order_relaxed)) {
                dev->ctx->descriptor_heaps().mark_replaced(h);
                described = true;
            }
            if (const uint32_t h = v->heap_storage.load(std::memory_order_relaxed)) {
                dev->ctx->descriptor_heaps().mark_replaced(h);
                described = true;
            }
        }
    }
    if (described) {
        dev->slot70_replaced_described.fetch_add(1, std::memory_order_relaxed);
        dev->slot70_any_replaced.store(true, std::memory_order_relaxed);
    }
}

__attribute__((noinline, cold)) void run_slot70_insert_hook_for_test(XsDevice* dev) {
    std::function<void()> hook;
    {
        std::lock_guard<std::mutex> hl(dev->slot70_insert_hook_mutex);
        hook = std::move(dev->slot70_insert_hook);
        dev->slot70_insert_hook_armed.store(false, std::memory_order_release);
    }
    if (hook)
        hook();
}

__attribute__((noinline, cold)) void run_slot70_build_hook_for_test(XsDevice* dev) {
    std::function<void()> hook;
    {
        std::lock_guard<std::mutex> hl(dev->slot70_build_hook_mutex);
        hook = std::move(dev->slot70_build_hook);
        dev->slot70_build_hook_armed.store(false, std::memory_order_release);
    }
    if (hook)
        hook();
}

void note_address_texture(Image* img, bool arena_alias, uint64_t max_live_token_exclusive) {
    if (arena_alias && img->guest_va && img->guest_bytes) {
        img->ctx->gpu_memory().note_exclusive_streamed_texture(img->guest_va, img->guest_bytes,
                                                               max_live_token_exclusive);
        img->exclusive_streamed_noted = true;
    }
}

Image* build_address_texture_image_offlock(VkDeviceContext* ctx, uint64_t va, const D3D12ResourceDesc& xg_desc,
                                           XgLayoutSpans spans, uint64_t bytes, bool arena_alias, std::string& why) {
    Image* img = ctx->create_image(xg_desc, why, /*streaming=*/arena_alias);
    if (!img)
        return nullptr;
    img->guest_va = va;
    img->guest_bytes = bytes;
    img->contents_from_guest = true;
    img->xg_desc = xg_desc;
    img->xg_spans = std::move(spans);
    img->first_mip = 0;
    img->guest_layout_offset = 0;
    img->newly_created_unpublished.store(true, std::memory_order_release);
    img->published_to_gpu.store(false, std::memory_order_release);
    return img;
}

namespace {

void retire_slot70_entry_locked(XsDevice* dev, const XsDevice::Slot70IntervalEntry& e, uint64_t va, uint64_t bytes,
                                uint64_t& evict_epoch, bool replaced, bool post_unmap, uint32_t incoming_view_dim,
                                bool check_bindless, std::vector<Slot70EvictedCleanup>* cleanup) {
    Image* old = e.img;
    const Image::EvictionSource src = replaced ? Image::EvictionSource::OverlapReplaced : Image::EvictionSource::Unmap;
    old->eviction_source.store(uint8_t(src), std::memory_order_relaxed);
    if (replaced) {
        const bool same_va = (old->guest_va == va);
        old->overlap_evict_kind.store(
            uint8_t(same_va ? Image::OverlapEvictKind::SameVaReusedPool : Image::OverlapEvictKind::RangeSweep),
            std::memory_order_relaxed);
        if (same_va && incoming_view_dim == 9u)
            dev->slot70_cube_same_va_evictions.fetch_add(1, std::memory_order_relaxed);
        old->evicted_by_va = va;
        old->evicted_by_bytes = bytes;
    }
    if (check_bindless) {
        uint32_t base_frame = 0;
        if (!replaced && dev->ctx->gpu_memory().classification_of(old->guest_va).arena_alias) {
            base_frame = dev->ctx->gpu_memory().bound_frame(old->guest_va);
            if ((va > old->guest_va && base_frame != 0) || (post_unmap && base_frame != 0))
                dev->ctx->bindless_on_base_still_mapped_eviction(old, va, bytes, base_frame);
        }
        dev->ctx->bindless_on_image_evicted(old, src, 0, base_frame);
    }
    if (!evict_epoch)
        evict_epoch = dev->slot70_epoch.fetch_add(1, std::memory_order_seq_cst) + 1;
    const bool need_unregister = !old->placed_owner.load(std::memory_order_acquire);
    if (need_unregister)
        old->contents_from_guest.store(false, std::memory_order_release);
    if (cleanup) {
        if (replaced) {
            old->retain();
            cleanup->push_back(Slot70EvictedCleanup{old, replaced});
        }
    } else if (replaced) {
        note_address_texture_replaced(dev, old);
    }
    dev->retired_address_textures.emplace_back(evict_epoch, old);
    if (__builtin_expect(placed_census_enabled(), 0)) {
        dev->ctx->placed_census().on_slot70_key_removed(*old, e.key, uint8_t(src));
        dev->ctx->placed_census().on_slot70_epoch_retire_enter(*old);
    }
    dev->ctx->gpu_memory().note_freeable();
    dev->address_textures.erase(e.key);
    dev->slot70_intervals.erase(old->guest_va, e);
    auto [lo, hi] = dev->address_textures_by_va.equal_range(old->guest_va);
    for (auto vit = lo; vit != hi; ++vit) {
        if (vit->second.first == e.key && vit->second.second == old) {
            dev->address_textures_by_va.erase(vit);
            break;
        }
    }
    ++dev->slot70_mutation_gen;
}

} // namespace

uint64_t evict_address_textures_in_range_locked_impl(XsDevice* dev, uint64_t va, uint64_t bytes, uint64_t& evict_epoch,
                                                     bool replaced, bool (*spare_fn)(Image*, void*), void* spare_ctx,
                                                     bool post_unmap, Slot70UnmapTiming* timing,
                                                     std::vector<XsDevice::Slot70IntervalEntry>* hits_scratch,
                                                     uint32_t incoming_view_dim,
                                                     std::vector<Slot70EvictedCleanup>* cleanup) {
    if (!bytes || dev->slot70_intervals.empty())
        return 0;
    const uint64_t end = (UINT64_MAX - va < bytes) ? UINT64_MAX : va + bytes;
    std::vector<XsDevice::Slot70IntervalEntry> local_hits;
    auto& hits = hits_scratch ? *hits_scratch : local_hits;
    hits.clear();
    uint64_t visits = 0;
    dev->slot70_intervals.query_overlap(
        va, end, [&](const XsDevice::Slot70IntervalEntry& e) { hits.push_back(e); }, visits);
    if (visits) {
        dev->slot70_evict_query_visits.fetch_add(visits, std::memory_order_relaxed);
        if (timing)
            timing->visits += visits;
    }
    if (hits.empty())
        return 0;
    const bool check_bindless = __builtin_expect(dev->ctx->bindless_check_enabled(), 0);
    uint64_t evicted = 0;
    for (const XsDevice::Slot70IntervalEntry& e : hits) {
        if (spare_fn(e.img, spare_ctx)) {
            if (timing)
                ++timing->spared;
            continue;
        }
        retire_slot70_entry_locked(dev, e, va, bytes, evict_epoch, replaced, post_unmap, incoming_view_dim,
                                   check_bindless, cleanup);
        ++evicted;
    }
    return evicted;
}

void evict_address_texture(XsDevice* dev, Image* target) {
    if (!dev || !target || !target->guest_va)
        return;
    std::vector<Image*> ready_release;
    std::vector<Slot70EvictedCleanup> cleanup;
    {
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        auto [lo, hi] = dev->address_textures_by_va.equal_range(target->guest_va);
        uint64_t evict_epoch = 0;
        for (auto it = lo; it != hi;) {
            if (it->second.second == target) {
                target->eviction_source.store(uint8_t(Image::EvictionSource::PlacedDetach), std::memory_order_relaxed);
                if (__builtin_expect(dev->ctx->bindless_check_enabled(), 0))
                    dev->ctx->bindless_on_image_evicted(target, Image::EvictionSource::PlacedDetach, 0, 0);
                if (!evict_epoch)
                    evict_epoch = dev->slot70_epoch.fetch_add(1, std::memory_order_seq_cst) + 1;
                target->contents_from_guest.store(false, std::memory_order_release);
                dev->retired_address_textures.emplace_back(evict_epoch, target);
                if (__builtin_expect(placed_census_enabled(), 0)) {
                    dev->ctx->placed_census().on_slot70_key_removed(*target, it->second.first,
                                                                    uint8_t(Image::EvictionSource::PlacedDetach));
                    dev->ctx->placed_census().on_slot70_epoch_retire_enter(*target);
                }
                dev->ctx->gpu_memory().note_freeable();
                dev->address_textures.erase(it->second.first);
                dev->slot70_intervals.erase(target->guest_va, XsDevice::Slot70IntervalEntry{it->second.first, target});
                ++dev->slot70_mutation_gen;
                it = dev->address_textures_by_va.erase(it);
            } else {
                ++it;
            }
        }
        if (evict_epoch) {
            dev->slot70_retired_count.store(uint32_t(dev->retired_address_textures.size()), std::memory_order_seq_cst);
            ready_release = collect_unpinned_address_textures_locked(dev);
        }
    }
    flush_slot70_evicted_cleanup(dev, cleanup);
    for (Image* dead : ready_release)
        dead->release();
}

void on_slot70_map_tiles_unmap_applied(XsDevice* dev, uint64_t token) {
    if (!dev)
        return;
    std::vector<Image*> ready_release;
    uint64_t evicted = 0;
    if (token == 0) {
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        dev->slot70_pending_by_seq.clear();
        {
            std::unique_lock<std::shared_mutex> plk(dev->slot70_pending_mutex);
            dev->slot70_pending_intervals.clear();
            dev->refresh_slot70_pending_bounds_locked();
        }
        dev->slot70_pending_by_remap.clear();
        const uint64_t ep = dev->slot70_applied_unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
        dev->slot70_recent_applied[dev->slot70_recent_applied_head % XsDevice::kSlot70RecentAppliedCap] = {
            0, UINT64_MAX, ep};
        ++dev->slot70_recent_applied_head;
        ++dev->slot70_remap_applied_gen;
        dev->slot70_pending_unmap_count.store(0, std::memory_order_seq_cst);
        if (dev->ctx)
            dev->ctx->gpu_memory().set_async_unmap_pending_count(0u);
        return;
    }
    const bool is_remap = (token & XsDevice::kSlot70RemapTokenBit) != 0;
    if (is_remap) {
        struct RevalCand {
            Image* img = nullptr;
            uint64_t guest_va = 0;
            uint64_t guest_bytes = 0;
            uint64_t created_map_gen = 0;
            uint64_t cur_map_gen = 0;
            bool valid = false;
        };
        std::vector<RevalCand> cands;
        std::vector<XsDevice::PendingSlot70Unmap> pending_items;
        // Single-pass bounded revalidation (zero spin, zero false eviction of concurrent valid inserts):
        //   Lock #1: Remove the pending remap token & bump `slot70_remap_applied_gen` immediately so any concurrent
        //            off-lock Slot-70 build that has not yet acquired `slot70_mutex` will self-validate against the
        //            already-applied post-remap backing in `d3d12_xs_descriptors.cpp` and stamp `created_unmap_seq >=
        //            p.seq`. Snapshot the finite set of already-present touched candidates (`cands`).
        //   Unlocked: Revalidate every candidate in `cands` once against `GpuMemory::filled_run()`.
        //   Lock #2: Spare candidates validated as live (advancing `created_unmap_seq >= p.seq`) and any entry inserted
        //            after Lock #1 (`created_unmap_seq >= p.seq`); evict only stale invalid entries.
        {
            std::lock_guard<std::mutex> lock(dev->slot70_mutex);
            auto rit = dev->slot70_pending_by_remap.find(token);
            if (rit == dev->slot70_pending_by_remap.end())
                return;
            std::vector<uint64_t> seqs = std::move(rit->second);
            dev->slot70_pending_by_remap.erase(rit);
            pending_items.reserve(seqs.size());
            {
                std::unique_lock<std::shared_mutex> plk(dev->slot70_pending_mutex);
                for (uint64_t seq : seqs) {
                    auto pit = dev->slot70_pending_by_seq.find(seq);
                    if (pit == dev->slot70_pending_by_seq.end() || pit->second.remap_token != token)
                        continue;
                    dev->slot70_pending_intervals.erase(pit->second.va, pit->second.seq);
                }
                dev->refresh_slot70_pending_bounds_locked();
            }
            for (uint64_t seq : seqs) {
                auto pit = dev->slot70_pending_by_seq.find(seq);
                if (pit == dev->slot70_pending_by_seq.end() || pit->second.remap_token != token)
                    continue;
                const XsDevice::PendingSlot70Unmap p = pit->second;
                dev->slot70_pending_by_seq.erase(pit);
                const uint64_t ep = dev->slot70_applied_unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
                dev->slot70_recent_applied[dev->slot70_recent_applied_head % XsDevice::kSlot70RecentAppliedCap] = {
                    p.va, p.end, ep};
                ++dev->slot70_recent_applied_head;
                if (p.touched && p.end > p.va && !dev->slot70_intervals.empty()) {
                    pending_items.push_back(p);
                    dev->slot70_intervals.query_overlap(p.va, p.end, [&](const XsDevice::Slot70IntervalEntry& e) {
                        if (!e.img || e.img->created_unmap_seq >= p.seq)
                            return;
                        for (const auto& existing : cands)
                            if (existing.img == e.img)
                                return;
                        e.img->retain();
                        cands.push_back({e.img, e.img->guest_va, e.img->guest_bytes, e.img->created_map_gen, 0, false});
                    });
                }
            }
            ++dev->slot70_remap_applied_gen;
            const uint32_t pending_n = uint32_t(dev->slot70_pending_by_seq.size());
            dev->slot70_pending_unmap_count.store(pending_n, std::memory_order_seq_cst);
            if (dev->ctx)
                dev->ctx->gpu_memory().set_async_unmap_pending_count(pending_n);
        }
        for (auto& c : cands) {
            if (c.guest_va != 0 && c.guest_bytes != 0) {
                const bool mapped = dev->ctx->gpu_memory().is_backing_mapped(c.guest_va, c.guest_bytes, &c.cur_map_gen);
                const uint64_t range_limit =
                    mapped ? std::min(c.guest_bytes, dev->ctx->gpu_memory().bytes_to_range_end(c.guest_va)) : 0;
                if (mapped && range_limit >= c.guest_bytes) {
                    const uint64_t filled = dev->ctx->gpu_memory().filled_run(c.guest_va, range_limit, {});
                    c.valid = (filled >= c.guest_bytes);
                }
                // Queue a refresh BEFORE sparing and publishing the updated sequence/generation so an already-
                // initialized image whose pages were remapped never keeps sampling the previous frame's pixels.
                if (c.valid && c.img->contents_from_guest.load(std::memory_order_acquire) &&
                    ((c.cur_map_gen != 0 && c.cur_map_gen != c.created_map_gen) ||
                     c.img->detiled_once.load(std::memory_order_acquire))) {
                    dev->ctx->mark_stale(c.img, Image::DetileCause::Redetile);
                }
            }
        }
        std::vector<Slot70EvictedCleanup> cleanup;
        if (!pending_items.empty()) {
            std::lock_guard<std::mutex> lock(dev->slot70_mutex);
            uint64_t evict_epoch = 0;
            std::vector<XsDevice::Slot70IntervalEntry> hits_scratch;
            for (const auto& p : pending_items) {
                if (dev->slot70_intervals.empty())
                    break;
                const uint64_t pseq = p.seq;
                auto spare = [dev, pseq, &cands](Image* old) noexcept {
                    if (pseq != UINT64_MAX && old->created_unmap_seq >= pseq) {
                        dev->slot70_unmap_seq_spared.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    }
                    for (const auto& c : cands) {
                        if (c.img == old) {
                            if (c.valid && old->guest_va == c.guest_va && old->guest_bytes == c.guest_bytes) {
                                old->created_unmap_seq = std::max(old->created_unmap_seq, pseq);
                                if (c.cur_map_gen != 0)
                                    old->created_map_gen = c.cur_map_gen;
                                return true;
                            }
                            return false;
                        }
                    }
                    return false;
                };
                evicted +=
                    evict_address_textures_in_range_locked(dev, p.va, p.end - p.va, evict_epoch, false, spare,
                                                           /*post_unmap=*/true, nullptr, &hits_scratch, 0, &cleanup);
            }
            if (evict_epoch) {
                dev->slot70_retired_count.store(uint32_t(dev->retired_address_textures.size()),
                                                std::memory_order_seq_cst);
                ready_release = collect_unpinned_address_textures_locked(dev);
            }
        }
        flush_slot70_evicted_cleanup(dev, cleanup);
        for (auto& c : cands)
            if (c.img)
                c.img->release();
        if (evicted)
            dev->slot70_unmap_evictions.fetch_add(evicted, std::memory_order_relaxed);
        if (!ready_release.empty())
            dev->ctx->defer_image_release(std::move(ready_release));
        return;
    }
    std::vector<Slot70EvictedCleanup> cleanup;
    {
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        uint64_t evict_epoch = 0;
        std::vector<XsDevice::Slot70IntervalEntry> hits_scratch;
        if (auto pit = dev->slot70_pending_by_seq.find(token);
            pit != dev->slot70_pending_by_seq.end() && pit->second.remap_token == 0) {
            const XsDevice::PendingSlot70Unmap p = pit->second;
            {
                std::unique_lock<std::shared_mutex> plk(dev->slot70_pending_mutex);
                dev->slot70_pending_intervals.erase(p.va, p.seq);
                dev->refresh_slot70_pending_bounds_locked();
            }
            dev->slot70_pending_by_seq.erase(pit);
            if (p.touched && p.end > p.va && !dev->slot70_intervals.empty()) {
                auto spare = [&](Image* old) noexcept { return old->created_unmap_seq >= p.seq; };
                evicted +=
                    evict_address_textures_in_range_locked(dev, p.va, p.end - p.va, evict_epoch, false, spare,
                                                           /*post_unmap=*/true, nullptr, &hits_scratch, 0, &cleanup);
            }
            const uint64_t ep = dev->slot70_applied_unmap_seq.fetch_add(1, std::memory_order_seq_cst) + 1;
            dev->slot70_recent_applied[dev->slot70_recent_applied_head % XsDevice::kSlot70RecentAppliedCap] = {
                p.va, p.end, ep};
            ++dev->slot70_recent_applied_head;
            ++dev->slot70_remap_applied_gen;
            const uint32_t pending_n = uint32_t(dev->slot70_pending_by_seq.size());
            dev->slot70_pending_unmap_count.store(pending_n, std::memory_order_seq_cst);
            if (dev->ctx)
                dev->ctx->gpu_memory().set_async_unmap_pending_count(pending_n);
        }
        if (evict_epoch) {
            dev->slot70_retired_count.store(uint32_t(dev->retired_address_textures.size()), std::memory_order_seq_cst);
            ready_release = collect_unpinned_address_textures_locked(dev);
        }
    }
    flush_slot70_evicted_cleanup(dev, cleanup);
    if (evicted)
        dev->slot70_unmap_evictions.fetch_add(evicted, std::memory_order_relaxed);
    if (!ready_release.empty())
        dev->ctx->defer_image_release(std::move(ready_release));
}

void evict_address_textures_in_index(XsDevice* dev, const memory::UnmapIntervalIndex& index, bool defer_release,
                                     Slot70UnmapTiming* timing) {
    if (!dev || index.empty())
        return;
    using memory::unmap_monotonic_ns;
    std::vector<Image*> ready_release;
    std::vector<Slot70EvictedCleanup> cleanup;
    uint64_t evicted = 0;
    {
        const uint64_t t_lock0 = timing ? unmap_monotonic_ns() : 0;
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        const uint64_t t_overlap0 = timing ? unmap_monotonic_ns() : 0;
        if (timing)
            timing->lock_ns += t_overlap0 - t_lock0;

        uint64_t evict_epoch = 0;
        if (!dev->slot70_intervals.empty()) {
            struct RawHit {
                XsDevice::Slot70IntervalEntry entry{};
                uint64_t span_va = 0;
                uint64_t span_bytes = 0;
                bool evict = false;
            };
            std::vector<RawHit> raw_hits;
            uint64_t visits = 0;
            dev->slot70_intervals.query_overlap_sorted(
                index.spans.data(), index.spans.size(),
                [](const memory::CoalescedUnmapSpan& s) noexcept { return s.va; },
                [](const memory::CoalescedUnmapSpan& s) noexcept {
                    return (UINT64_MAX - s.va < s.bytes) ? UINT64_MAX : (s.va + s.bytes);
                },
                [&](size_t span_idx, const XsDevice::Slot70IntervalEntry& e) {
                    const memory::CoalescedUnmapSpan& span = index.spans[span_idx];
                    const bool do_evict =
                        index.span_evicts(span, e.img->guest_va, e.img->guest_bytes, e.img->created_unmap_seq);
                    raw_hits.push_back(RawHit{e, span.va, span.bytes, do_evict});
                },
                visits);
            if (visits) {
                dev->slot70_evict_query_visits.fetch_add(visits, std::memory_order_relaxed);
                if (timing)
                    timing->visits += visits;
            }
            if (!raw_hits.empty()) {
                if (raw_hits.size() > 1) {
                    std::sort(raw_hits.begin(), raw_hits.end(), [](const RawHit& a, const RawHit& b) noexcept {
                        if (a.entry.key != b.entry.key)
                            return a.entry.key < b.entry.key;
                        if (a.entry.img != b.entry.img)
                            return a.entry.img < b.entry.img;
                        return a.evict > b.evict; // evict=true precedes spared=false for the same entry
                    });
                }
                const bool check_bindless = __builtin_expect(dev->ctx->bindless_check_enabled(), 0);
                uint64_t spared_count = 0;
                for (size_t i = 0; i < raw_hits.size(); ++i) {
                    const RawHit& h = raw_hits[i];
                    if (i > 0 && h.entry.key == raw_hits[i - 1].entry.key && h.entry.img == raw_hits[i - 1].entry.img)
                        continue;
                    if (!h.evict) {
                        ++spared_count;
                        continue;
                    }
                    retire_slot70_entry_locked(dev, h.entry, h.span_va, h.span_bytes, evict_epoch, /*replaced=*/false,
                                               /*post_unmap=*/defer_release, 0, check_bindless, &cleanup);
                    ++evicted;
                }
                if (spared_count) {
                    dev->slot70_unmap_seq_spared.fetch_add(spared_count, std::memory_order_relaxed);
                    if (timing)
                        timing->spared += spared_count;
                }
            }
        }
        const uint64_t t_collect0 = timing ? unmap_monotonic_ns() : 0;
        if (timing)
            timing->overlap_ns += t_collect0 - t_overlap0;

        if (evict_epoch) {
            dev->slot70_retired_count.store(uint32_t(dev->retired_address_textures.size()), std::memory_order_seq_cst);
            ready_release = collect_unpinned_address_textures_locked(dev);
        }
        if (timing)
            timing->collect_ns += unmap_monotonic_ns() - t_collect0;
    }
    const bool had_defer_work = !cleanup.empty() || !ready_release.empty() || evicted != 0;
    const uint64_t t_defer0 = (timing && had_defer_work) ? unmap_monotonic_ns() : 0;
    flush_slot70_evicted_cleanup(dev, cleanup);
    if (evicted) {
        dev->slot70_unmap_evictions.fetch_add(evicted, std::memory_order_relaxed);
        if (timing)
            timing->evicted += evicted;
    }
    if (!ready_release.empty()) {
        if (defer_release) {
            dev->ctx->defer_image_release(std::move(ready_release));
        } else {
            for (Image* dead : ready_release)
                dead->release();
        }
    }
    if (timing && had_defer_work)
        timing->defer_ns += unmap_monotonic_ns() - t_defer0;
}

void evict_address_textures_in_ranges_batch(XsDevice* dev, const memory::GpuMemory::UnmapRange* unmapped, size_t count,
                                            bool defer_release, Slot70UnmapTiming* timing, uint64_t* assigned_seqs,
                                            uint64_t submit_epoch) {
    if (!dev || !unmapped || !count)
        return;
    using memory::unmap_monotonic_ns;
    // When sweeping a drained multi-range batch (assigned_seqs == nullptr), build the max-sequence interval index
    // outside slot70_mutex so overlap checks run in O(log N) per image with zero quadratic fallback.
    if (!assigned_seqs && count > 1u) {
        memory::UnmapIntervalIndex index;
        index.build(unmapped, count);
        evict_address_textures_in_index(dev, index, defer_release, timing);
        return;
    }
    std::vector<Image*> ready_release;
    std::vector<Slot70EvictedCleanup> cleanup;
    uint64_t evicted = 0;
    {
        const uint64_t t_lock0 = timing ? unmap_monotonic_ns() : 0;
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        const uint64_t t_overlap0 = timing ? unmap_monotonic_ns() : 0;
        if (timing)
            timing->lock_ns += t_overlap0 - t_lock0;

        uint64_t evict_epoch = 0;
        if (assigned_seqs) {
            uint64_t batch_min = UINT64_MAX;
            uint64_t batch_max = 0;
            for (size_t i = 0; i < count; ++i) {
                if (!unmapped[i].bytes)
                    continue;
                const uint64_t u_va = unmapped[i].va;
                const uint64_t u_end =
                    (u_va <= UINT64_MAX - unmapped[i].bytes) ? (u_va + unmapped[i].bytes) : UINT64_MAX;
                if (u_va < batch_min)
                    batch_min = u_va;
                if (u_end > batch_max)
                    batch_max = u_end;
            }
            std::unique_lock<std::shared_mutex> plk(dev->slot70_pending_mutex);
            // Expand [slot70_pending_min_va, slot70_pending_max_end) and publish non-zero pending count BEFORE
            // advancing `unmap_seq` so lock-free descriptor writers observing the new `unmap_seq` are guaranteed to
            // see the expanded bounding box, serialize on `slot70_pending_mutex`, and never stamp `created_unmap_seq`
            // high enough to spare a pre-unmap BDA from the delayed sweep.
            if (batch_min < batch_max) {
                const uint64_t cur_min = dev->slot70_pending_min_va.load(std::memory_order_relaxed);
                const uint64_t cur_max = dev->slot70_pending_max_end.load(std::memory_order_relaxed);
                if (batch_min < cur_min)
                    dev->slot70_pending_min_va.store(batch_min, std::memory_order_seq_cst);
                if (batch_max > cur_max)
                    dev->slot70_pending_max_end.store(batch_max, std::memory_order_seq_cst);
            }
            const uint32_t pre_pending = uint32_t(dev->slot70_pending_by_seq.size() + count);
            dev->slot70_pending_unmap_count.store(pre_pending, std::memory_order_seq_cst);
            dev->ctx->gpu_memory().set_async_unmap_pending_count(pre_pending);
            for (size_t i = 0; i < count; ++i) {
                const uint64_t seq = dev->ctx->gpu_memory().advance_unmap_seq();
                assigned_seqs[i] = seq;
                if (unmapped[i].bytes) {
                    const uint64_t u_va = unmapped[i].va;
                    const uint64_t u_end =
                        (u_va <= UINT64_MAX - unmapped[i].bytes) ? (u_va + unmapped[i].bytes) : UINT64_MAX;
                    dev->slot70_pending_by_seq.emplace(
                        seq, XsDevice::PendingSlot70Unmap{u_va, u_end, seq, 0, submit_epoch, false});
                    dev->slot70_pending_intervals.insert(u_va, unmapped[i].bytes, seq);
                }
            }
            const uint32_t post_pending = uint32_t(dev->slot70_pending_by_seq.size());
            dev->slot70_pending_unmap_count.store(post_pending, std::memory_order_seq_cst);
            dev->ctx->gpu_memory().set_async_unmap_pending_count(post_pending);
        }

        if (!dev->slot70_intervals.empty()) {
            std::vector<XsDevice::Slot70IntervalEntry> hits_scratch;
            for (size_t i = 0; i < count; ++i) {
                const auto& u = unmapped[i];
                if (!u.bytes)
                    continue;
                const uint64_t seq = assigned_seqs ? assigned_seqs[i] : u.seq;
                auto spare = [dev, seq](Image* old) noexcept {
                    if (seq != UINT64_MAX && old->created_unmap_seq >= seq) {
                        dev->slot70_unmap_seq_spared.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    }
                    return false;
                };
                evicted += evict_address_textures_in_range_locked(dev, u.va, u.bytes, evict_epoch, false, spare,
                                                                  /*post_unmap=*/defer_release, timing, &hits_scratch,
                                                                  0, &cleanup);
            }
        }
        const uint64_t t_collect0 = timing ? unmap_monotonic_ns() : 0;
        if (timing)
            timing->overlap_ns += t_collect0 - t_overlap0;

        if (evict_epoch) {
            dev->slot70_retired_count.store(uint32_t(dev->retired_address_textures.size()), std::memory_order_seq_cst);
            ready_release = collect_unpinned_address_textures_locked(dev);
        }
        if (timing)
            timing->collect_ns += unmap_monotonic_ns() - t_collect0;
    }
    const uint64_t t_defer0 = timing ? unmap_monotonic_ns() : 0;
    flush_slot70_evicted_cleanup(dev, cleanup);
    if (evicted)
        dev->slot70_unmap_evictions.fetch_add(evicted, std::memory_order_relaxed);
    if (!ready_release.empty()) {
        if (defer_release) {
            dev->ctx->defer_image_release(std::move(ready_release));
        } else {
            for (Image* dead : ready_release)
                dead->release();
        }
    }
    if (timing && (!ready_release.empty() || evicted))
        timing->defer_ns += unmap_monotonic_ns() - t_defer0;
}

__attribute__((noinline)) void register_overflow_list_epoch(XsDevice* dev, XsCommandList* l) {
    std::lock_guard<std::mutex> lock(dev->slot70_mutex);
    if (!dev->slot70_free_slots.empty()) {
        l->slot70_slot = dev->slot70_free_slots.back();
        dev->slot70_free_slots.pop_back();
    } else {
        l->slot70_slot = XsDevice::kSlot70InlineSlots;
        dev->live_list_epochs.push_back(&l->slot70_overflow_epoch);
    }
}

} // namespace xs_detail

void evict_address_textures_in_range(uint64_t va, uint64_t bytes, uint64_t unmap_seq) {
    if (!bytes)
        return;
    const memory::GpuMemory::UnmapRange r{va, bytes, unmap_seq ? unmap_seq : UINT64_MAX};
    // Retain live devices and release `g_com_devices_mutex` BEFORE calling `evict_address_textures_in_ranges_batch`,
    // which may release images or invoke stop hooks that query `active_image_stats()`.
    const std::vector<XsDevice*> devs = xs_detail::retain_live_com_devices();
    for (XsDevice* dev : devs) {
        xs_detail::evict_address_textures_in_ranges_batch(dev, &r, 1, /*defer_release=*/false, nullptr);
        xs_detail::release_com_device(dev);
    }
}

void on_slot70_map_tiles_replaced(VkDeviceContext* ctx, const std::pair<uint64_t, uint64_t>* runs, size_t run_count) {
    if (!ctx || !runs || run_count == 0)
        return;
    struct Hit {
        Image* img = nullptr;
        uint64_t guest_va = 0;
        uint64_t guest_bytes = 0;
        uint64_t cur_map_gen = 0;
    };
    std::vector<Hit> hits;
    auto push_hit_unique = [&](Image* im) {
        if (!im || !im->contents_from_guest.load(std::memory_order_acquire))
            return;
        for (const auto& existing : hits)
            if (existing.img == im)
                return;
        if (im->try_retain())
            hits.push_back({im, im->guest_va, im->guest_bytes, 0});
    };
    xs_detail::for_each_live_com_device([&](XsDevice* dev) {
        if (dev->ctx != ctx)
            return;
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        if (dev->slot70_intervals.empty())
            return;
        for (size_t i = 0; i < run_count; ++i) {
            const uint64_t va = runs[i].first;
            const uint64_t bytes = runs[i].second;
            if (!bytes)
                continue;
            const uint64_t end = (va <= UINT64_MAX - bytes) ? (va + bytes) : UINT64_MAX;
            dev->slot70_intervals.query_overlap(
                va, end, [&](const XsDevice::Slot70IntervalEntry& e) { push_hit_unique(e.img); });
        }
    });
    std::vector<Image*> placed_hits;
    for (size_t i = 0; i < run_count; ++i)
        ctx->collect_placed_guest_images_overlapping(runs[i].first, runs[i].second, placed_hits);
    for (Image* im : placed_hits) {
        bool already = false;
        for (const auto& existing : hits) {
            if (existing.img == im) {
                already = true;
                break;
            }
        }
        if (already) {
            im->release();
        } else {
            hits.push_back({im, im->guest_va, im->guest_bytes, 0});
        }
    }
    if (hits.empty())
        return;
    for (Hit& h : hits) {
        if (h.guest_va != 0 && h.guest_bytes != 0 &&
            ctx->gpu_memory().is_backing_mapped(h.guest_va, h.guest_bytes, &h.cur_map_gen)) {
            ctx->mark_stale(h.img, Image::DetileCause::Redetile);
        }
    }
    xs_detail::for_each_live_com_device([&](XsDevice* dev) {
        if (dev->ctx != ctx)
            return;
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        for (const Hit& h : hits) {
            if (!h.cur_map_gen)
                continue;
            auto [lo, hi] = dev->address_textures_by_va.equal_range(h.guest_va);
            for (auto it = lo; it != hi; ++it) {
                if (it->second.second == h.img)
                    h.img->created_map_gen = h.cur_map_gen;
            }
        }
    });
    for (Hit& h : hits)
        h.img->release();
}

Image* find_slot70_image_at_va(VkDeviceContext* ctx, uint64_t guest_va) {
    if (!guest_va)
        return nullptr;
    Image* found = nullptr;
    xs_detail::for_each_live_com_device([&](XsDevice* dev) {
        if (found || (ctx && dev->ctx != ctx))
            return;
        std::lock_guard<std::mutex> lock(dev->slot70_mutex);
        auto [lo, hi] = dev->address_textures_by_va.equal_range(guest_va);
        for (auto it = lo; it != hi; ++it) {
            Image* img = it->second.second;
            if (img && img->try_retain()) {
                found = img;
                return;
            }
        }
    });
    return found;
}

uint64_t mark_committed_texture_stale_by_va(uint64_t gpu_va) {
    if (!gpu_va)
        return 0;
    std::vector<Image*> targets;
    std::vector<VkDeviceContext*> seen_ctxs;
    const std::vector<XsDevice*> devs = xs_detail::retain_live_com_devices();
    for (XsDevice* dev : devs) {
        {
            std::lock_guard<std::mutex> lock(dev->slot70_mutex);
            auto [lo, hi] = dev->address_textures_by_va.equal_range(gpu_va);
            for (auto it = lo; it != hi; ++it) {
                Image* target = it->second.second;
                if (!target || !target->contents_from_guest.load(std::memory_order_acquire))
                    continue;
                if (std::find(targets.begin(), targets.end(), target) != targets.end())
                    continue;
                if (target->try_retain())
                    targets.push_back(target);
            }
        }
        if (dev->ctx && std::find(seen_ctxs.begin(), seen_ctxs.end(), dev->ctx) == seen_ctxs.end()) {
            seen_ctxs.push_back(dev->ctx);
            dev->ctx->collect_placed_guest_images_at_va(gpu_va, targets);
        }
        xs_detail::release_com_device(dev);
    }
    if (VkDeviceContext* active = active_device();
        active && std::find(seen_ctxs.begin(), seen_ctxs.end(), active) == seen_ctxs.end()) {
        active->collect_placed_guest_images_at_va(gpu_va, targets);
    }
    for (Image* img : targets) {
        if (img->ctx)
            img->ctx->mark_stale(img, Image::DetileCause::Redetile);
        img->release();
    }
    return targets.size();
}

} // namespace host::gfx
