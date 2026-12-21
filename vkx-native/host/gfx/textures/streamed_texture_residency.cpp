#include "gfx/textures/streamed_texture_manager.h"
#include "gfx/vk_backend.h"

#include "diag/diag.h"
#include "gfx/memory/gpu_memory.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>

namespace host::gfx::textures {

// ---------------------------------------------------------------------------
// Timeline polling & detile CB acquire/submit helpers
// ---------------------------------------------------------------------------

bool StreamedTextureManager::ensure_heap_detile_ready_under_flush() {
    if (heap_detile_init_attempted_)
        return heap_detile_enabled_.load(std::memory_order_acquire);
    heap_detile_init_attempted_ = true;

    const uint32_t img_stride = ctx_.descriptor_heaps().image_stride();
    PFN_vkCmdPushDataEXT push_data = ctx_.cmd_push_data();
    const VkBuffer res_buf = ctx_.descriptor_heaps().resource_buffer();
    if (!img_stride || !push_data || res_buf == VK_NULL_HANDLE) {
        heap_detile_enabled_.store(false, std::memory_order_release);
        return false;
    }
    if (!ctx_.detiler().ensure_heap_pipelines(img_stride, push_data)) {
        heap_detile_enabled_.store(false, std::memory_order_release);
        return false;
    }
    if (heap_ring_base_ == 0u) {
        for (uint32_t want : {kStreamedHeapRingSlots, 1024u, 256u}) {
            const uint32_t base = ctx_.descriptor_heaps().reserve_contiguous_image_slots(want);
            if (base != 0u) {
                heap_ring_base_ = base;
                heap_ring_reserved_ = want;
                break;
            }
        }
    }
    if (heap_ring_base_ == 0u || heap_ring_reserved_ == 0u) {
        heap_detile_enabled_.store(false, std::memory_order_release);
        return false;
    }
    {
        std::lock_guard<std::mutex> hlk(heap_ring_mu_);
        streamed_heap_ring_.reset(heap_ring_reserved_, 1);
    }
    heap_detile_enabled_.store(true, std::memory_order_release);
    return true;
}

bool StreamedTextureManager::acquire_heap_ring_slots(uint32_t count, uint32_t& out_first_slot, uint64_t& out_slice_id) {
    out_first_slot = 0;
    out_slice_id = 0;
    if (count == 0u)
        return true;
    std::lock_guard<std::mutex> hlk(heap_ring_mu_);
    if (!heap_ring_base_ || count > streamed_heap_ring_.capacity())
        return false;
    LinearRingSlice slice{};
    auto fast_cb = [&]() -> uint64_t { return last_hw_detile_atomic_.load(std::memory_order_acquire); };
    auto hw_cb = [&]() -> uint64_t {
        uint64_t cur = last_hw_detile_atomic_.load(std::memory_order_acquire);
        if (detile_timeline_ != VK_NULL_HANDLE) {
            uint64_t hw = 0;
            if (vkGetSemaphoreCounterValue(ctx_.device(), detile_timeline_, &hw) == VK_SUCCESS && hw > cur) {
                cur = hw;
                // Advance cached atomic monotonically (CAS loop) so concurrent observers stay fresh.
                uint64_t prev = last_hw_detile_atomic_.load(std::memory_order_relaxed);
                while (hw > prev && !last_hw_detile_atomic_.compare_exchange_weak(prev, hw, std::memory_order_release,
                                                                                  std::memory_order_relaxed)) {
                }
            }
        }
        return cur;
    };
    if (!streamed_heap_ring_.acquire_reclaiming(count, slice, fast_cb, hw_cb))
        return false;
    out_first_slot = heap_ring_base_ + static_cast<uint32_t>(slice.offset);
    out_slice_id = slice.id;
    return true;
}

void StreamedTextureManager::commit_heap_ring_slice(uint64_t slice_id, uint64_t detile_serial) noexcept {
    if (!slice_id || !detile_serial)
        return;
    std::lock_guard<std::mutex> hlk(heap_ring_mu_);
    streamed_heap_ring_.commit(slice_id, detile_serial);
}

void StreamedTextureManager::release_heap_ring_slice(uint64_t slice_id, uint64_t hw_detile) noexcept {
    if (!slice_id)
        return;
    std::lock_guard<std::mutex> hlk(heap_ring_mu_);
    streamed_heap_ring_.release(slice_id, hw_detile);
}

uint64_t StreamedTextureManager::poll_detile_timeline_locked() noexcept {
    if (detile_timeline_ != VK_NULL_HANDLE && last_hw_detile_serial_ < next_detile_serial_) {
        uint64_t cur = 0;
        if (vkGetSemaphoreCounterValue(ctx_.device(), detile_timeline_, &cur) == VK_SUCCESS &&
            cur > last_hw_detile_serial_)
            last_hw_detile_serial_ = cur;
    }
    uint64_t prev = last_hw_detile_atomic_.load(std::memory_order_relaxed);
    while (last_hw_detile_serial_ > prev &&
           !last_hw_detile_atomic_.compare_exchange_weak(prev, last_hw_detile_serial_, std::memory_order_release,
                                                         std::memory_order_relaxed)) {
    }
    return last_hw_detile_serial_;
}

VkCommandBuffer StreamedTextureManager::acquire_detile_cb_under_flush(uint64_t caller_rip) {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!free_detile_cmds_.empty()) {
            cmd = free_detile_cmds_.back();
            free_detile_cmds_.pop_back();
        }
    }
    if (cmd == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = detile_cmd_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(ctx_.device(), &cbai, &cmd) != VK_SUCCESS || cmd == VK_NULL_HANDLE) {
            DIAG(gpu_streamed_tex_alloc_failed, "stage=detile_cmd_alloc");
            stop_loudly("StreamedTextureManager failed to allocate detile command buffer", caller_rip);
        }
    } else {
        vkResetCommandBuffer(cmd, 0);
    }
    return cmd;
}

void StreamedTextureManager::submit_detile_cb_locked(
    VkCommandBuffer cmd, uint64_t s_detile, uint64_t heap_slot_slice_id,
    std::vector<VkSemaphoreSubmitInfo>&& extra_waits, std::vector<StagingChunk>&& staging_chunks,
    std::vector<DetileBuffer>&& detile_buffers, std::vector<Image*>&& retained_images,
    std::vector<CompletedImageSwap>&& image_swaps, std::vector<CompletedUploadItem>&& completed_items) {
    commit_heap_ring_slice(heap_slot_slice_id, s_detile);
    InFlightUploadBatch batch{};
    batch.signal_serial = s_detile;
    batch.cmd = cmd;
    batch.heap_slot_slice_id = heap_slot_slice_id;
    batch.staging_chunks = std::move(staging_chunks);
    batch.detile_buffers = std::move(detile_buffers);
    batch.retained_images = std::move(retained_images);
    batch.image_swaps = std::move(image_swaps);
    batch.completed_items = std::move(completed_items);
    inflight_uploads_.push_back(std::move(batch));
    update_pending_reclaim_locked();

    memory::Submitter::SubmitJob job{};
    job.queue = detile_queue_;
    for (const VkSemaphoreSubmitInfo& w : extra_waits) {
        if (w.semaphore == VK_NULL_HANDLE || w.value == 0)
            continue;
        bool merged = false;
        for (VkSemaphoreSubmitInfo& cur : job.waits) {
            if (cur.semaphore == w.semaphore) {
                cur.value = std::max(cur.value, w.value);
                cur.stageMask |= w.stageMask;
                merged = true;
                break;
            }
        }
        if (!merged)
            job.waits.push_back(w);
    }
    if (test_detile_hold_sem_ != VK_NULL_HANDLE) {
        VkSemaphoreSubmitInfo hsi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        hsi.semaphore = test_detile_hold_sem_;
        hsi.value = test_detile_hold_val_;
        hsi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        job.waits.push_back(hsi);
    }
    VkCommandBufferSubmitInfo cbsi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbsi.commandBuffer = cmd;
    job.cbs.push_back(cbsi);
    VkSemaphoreSubmitInfo ssi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    ssi.semaphore = detile_timeline_;
    ssi.value = s_detile;
    ssi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    job.signals.push_back(ssi);
    job.on_done = [s_detile](VkResult res) {
        if (res != VK_SUCCESS) {
            DIAG(gpu_vk_error, "operation=streamed_detile_submit serial=%" PRIu64 " vk_result=%d", s_detile, int(res));
            char msg[160];
            std::snprintf(msg, sizeof msg,
                          "StreamedTextureManager detile vkQueueSubmit2 failed (serial=%" PRIu64 " res=%d)", s_detile,
                          int(res));
            stop_loudly(msg, 0);
        }
    };
    ctx_.submitter().post_submit(std::move(job));
}

// ---------------------------------------------------------------------------
// Descriptor-heap slot sync & reclamation (never acquires flush_mu_)
// ---------------------------------------------------------------------------

void StreamedTextureManager::enqueue_slot_syncs_for_entry_locked(StreamedEntry& e,
                                                                 std::vector<PendingSlotSync>& out_slot_syncs,
                                                                 bool count_as_swap) {
    // Snapshot candidate slot updates without advancing ts.bound_img / ts.bound_completed_mask yet:
    // finish_reclaim_unlocked encodes descriptor bytes off mu_ and commits ts.bound_img + rebind_streamed_heap_slot
    // atomically under mu_ so no concurrent publish_view_slot can ever observe an uncommitted slot as already bound.
    const StreamedEntry::EffectiveBinding eff = e.effective_binding();
    const uint32_t safe_completed = e.completed_mip_mask & ~e.pending_evict_mask();

    for (auto& ts : e.tracked_slots) {
        const bool img_changed = (ts.bound_img != eff.img);
        const bool mask_changed = (ts.bound_completed_mask != eff.mask);
        const bool key_changed = (eff.img != nullptr && ts.bound_full_key != ts.full_key);
        const bool want_upgrade =
            ts.pending_upgrade && e.img && ((ts.target_mip_mask & safe_completed) == ts.target_mip_mask);

        if (img_changed || mask_changed || key_changed || want_upgrade) {
            if (!eff.img) {
                out_slot_syncs.push_back(PendingSlotSync{e.texture_ptr, e.generation, ts.heap_index, ts.alloc_gen,
                                                         nullptr, ts.full_key, e.meta->mips, 0u, 0u, true,
                                                         count_as_swap, ts.pending_upgrade});
            } else if (eff.img->try_retain()) {
                out_slot_syncs.push_back(PendingSlotSync{e.texture_ptr, e.generation, ts.heap_index, ts.alloc_gen,
                                                         eff.img, ts.full_key, e.meta->mips, eff.mask, eff.wait_serial,
                                                         false, count_as_swap, ts.pending_upgrade});
            }
        }
    }
}

void StreamedTextureManager::reclaim_completed_locked(uint64_t hw_detile, uint64_t hw_consumer,
                                                      std::vector<Image*>& out_retire_releases,
                                                      std::vector<Image*>& out_release_refs,
                                                      std::vector<DetileBuffer>& out_recycle_bufs,
                                                      std::vector<PendingSlotSync>& out_slot_syncs,
                                                      std::vector<NewlyRetiredImage>& out_newly_retired,
                                                      bool& out_freed_staging, bool& out_wake_shrink) {
    std::vector<uint64_t> swapped_ptrs;
    std::vector<uint64_t> mask_changed_ptrs;

    while (!inflight_uploads_.empty() && inflight_uploads_.front().signal_serial <= hw_detile) {
        InFlightUploadBatch b = std::move(inflight_uploads_.front());
        inflight_uploads_.pop_front();

        for (CompletedImageSwap& sw : b.image_swaps) {
            auto lit = live_.find(sw.texture_ptr);
            if (lit == live_.end() || lit->second->generation != sw.entry_generation) {
                if (sw.new_img)
                    out_release_refs.push_back(sw.new_img);
                continue;
            }
            StreamedEntry& e = *lit->second;
            e.completed_detile_serial = std::max(e.completed_detile_serial, b.signal_serial);
            if (sw.is_shrink) {
                e.completed_mip_mask &= sw.keep_mip_mask;
                for (uint32_t& sm : e.per_slice_completed_mask)
                    sm &= sw.keep_mip_mask;
                trim_resident_for_shrink_locked(e, sw.keep_mip_mask);
                e.post_shrink_written_mask = 0;
                std::fill(e.post_shrink_per_slice_written_mask.begin(), e.post_shrink_per_slice_written_mask.end(), 0u);
                if (sw.swap_epoch >= e.latest_upgrade_epoch)
                    e.inflight_shrink_min_mip = 0;
                e.outgoing_shrink_floor_mip = 0;
                record_entry_event_locked(e, "shrk", sw.new_img ? sw.new_img->first_mip : e.meta->mips,
                                          e.resident_mip_mask);
            }
            Image* old_img = e.img;
            e.img = sw.new_img; // takes swap's ownership ref
            if (old_img == nullptr && e.img != nullptr)
                ++stats_.populated_textures;
            if (e.pending_img == sw.new_img) {
                if (e.copy_completed_pending_mask != 0) {
                    e.completed_mip_mask |= e.copy_completed_pending_mask;
                    e.copy_completed_pending_mask = 0;
                }
                out_release_refs.push_back(e.pending_img);
                e.pending_img = nullptr;
            }
            if (old_img != nullptr)
                out_newly_retired.push_back(NewlyRetiredImage{old_img, b.signal_serial});
            swapped_ptrs.push_back(sw.texture_ptr);
        }

        for (const CompletedUploadItem& ci : b.completed_items) {
            auto lit = live_.find(ci.texture_ptr);
            if (lit == live_.end() || lit->second->generation != ci.entry_generation)
                continue;
            StreamedEntry& e = *lit->second;
            e.completed_detile_serial = std::max(e.completed_detile_serial, b.signal_serial);
            const uint32_t prev_completed = e.completed_mip_mask;
            if (!e.per_slice_completed_mask.empty()) {
                for (uint32_t l = ci.first_layer;
                     l < ci.first_layer + ci.layer_count && l < e.per_slice_completed_mask.size(); ++l) {
                    e.per_slice_completed_mask[l] |= ci.written_mip_mask;
                }
                uint32_t all_layers = ~0u;
                for (uint32_t sm : e.per_slice_completed_mask)
                    all_layers &= sm;
                e.completed_mip_mask |= all_layers;
            } else {
                e.completed_mip_mask |= ci.written_mip_mask;
            }
            if (e.completed_mip_mask != prev_completed)
                mask_changed_ptrs.push_back(ci.texture_ptr);
        }

        if (b.heap_slot_slice_id != 0)
            release_heap_ring_slice(b.heap_slot_slice_id, hw_detile);
        if (!b.staging_chunks.empty())
            out_freed_staging = true;
        for (const auto& c : b.staging_chunks)
            release_staging_chunk_locked(c, out_recycle_bufs);
        for (auto& db : b.detile_buffers)
            out_recycle_bufs.push_back(db);
        for (Image* img : b.retained_images)
            out_release_refs.push_back(img);
        if (b.cmd != VK_NULL_HANDLE)
            free_detile_cmds_.push_back(b.cmd);
    }

    // Sync descriptor-heap slots on every texture whose image swapped (switches slots off old_img -> new_img).
    std::sort(swapped_ptrs.begin(), swapped_ptrs.end());
    swapped_ptrs.erase(std::unique(swapped_ptrs.begin(), swapped_ptrs.end()), swapped_ptrs.end());
    for (uint64_t tex_ptr : swapped_ptrs) {
        if (auto lit = live_.find(tex_ptr); lit != live_.end())
            enqueue_slot_syncs_for_entry_locked(*lit->second, out_slot_syncs, /*count_as_swap=*/true);
    }

    // Also sync textures whose completed_mip_mask advanced in place (no image swap), so an in-place upload completing
    // behind a concurrent image swap can never drop a slot sync via target_matches rejection.
    if (!mask_changed_ptrs.empty()) {
        std::sort(mask_changed_ptrs.begin(), mask_changed_ptrs.end());
        mask_changed_ptrs.erase(std::unique(mask_changed_ptrs.begin(), mask_changed_ptrs.end()),
                                mask_changed_ptrs.end());
        for (uint64_t tex_ptr : mask_changed_ptrs) {
            if (std::binary_search(swapped_ptrs.begin(), swapped_ptrs.end(), tex_ptr))
                continue;
            if (auto lit = live_.find(tex_ptr); lit != live_.end())
                enqueue_slot_syncs_for_entry_locked(*lit->second, out_slot_syncs, /*count_as_swap=*/false);
        }
    }

    // Promote any remaining deferred descriptor slots whose mips completed in place (no image swap), and drain any
    // entries whose slot syncs were previously rejected by a concurrent residency change (`dirty_slot_sync_ptrs_`).
    std::vector<uint64_t> upgrade_ptrs(pending_upgrade_ptrs_.begin(), pending_upgrade_ptrs_.end());
    for (uint64_t tex_ptr : upgrade_ptrs) {
        auto lit = live_.find(tex_ptr);
        if (lit == live_.end()) {
            pending_upgrade_ptrs_.erase(tex_ptr);
            continue;
        }
        enqueue_slot_syncs_for_entry_locked(*lit->second, out_slot_syncs, /*count_as_swap=*/false);
    }
    if (!dirty_slot_sync_ptrs_.empty()) {
        std::vector<uint64_t> dirty_ptrs(dirty_slot_sync_ptrs_.begin(), dirty_slot_sync_ptrs_.end());
        dirty_slot_sync_ptrs_.clear();
        for (uint64_t tex_ptr : dirty_ptrs) {
            if (auto lit = live_.find(tex_ptr); lit != live_.end())
                enqueue_slot_syncs_for_entry_locked(*lit->second, out_slot_syncs, /*count_as_swap=*/false);
        }
    }

    // Process pending rank-downs: full evicts (rank 0) clear inline without creating an image; ready partial shrinks
    // wake the background shrink worker (which coalesces into flush_pending_uploads() off gfx_completion / gfx_submit).
    for (auto it = pending_shrink_ptrs_.begin(); it != pending_shrink_ptrs_.end();) {
        auto lit = live_.find(*it);
        if (lit == live_.end()) {
            it = pending_shrink_ptrs_.erase(it);
            continue;
        }
        StreamedEntry& e = *lit->second;
        if (e.pending_shrink_min_mip == 0) {
            it = pending_shrink_ptrs_.erase(it);
            continue;
        }
        if (hw_consumer < e.pending_shrink_consumer_serial) {
            ++it;
            continue;
        }
        if (hw_detile < e.upload_ready_serial) {
            // Consumer gate has already cleared, only detile_timeline_ remains: wake gfx_tex_shrink so it waits on
            // detile_timeline_ even if q0 goes completely quiet.
            out_wake_shrink = true;
            ++it;
            continue;
        }
        if (e.pending_shrink_min_mip >= e.meta->mips) {
            e.pending_shrink_min_mip = 0;
            e.inflight_shrink_min_mip = 0;
            e.outgoing_shrink_floor_mip = 0;
            e.copy_completed_pending_mask = 0;
            e.completed_mip_mask = 0;
            for (uint32_t& sm : e.per_slice_completed_mask)
                sm = 0;
            for (uint32_t& sm : e.per_slice_resident_mask)
                sm = 0;
            set_entry_resident_mask_locked(e, 0u);
            if (e.img) {
                out_newly_retired.push_back(NewlyRetiredImage{e.img, e.upload_ready_serial});
                e.img = nullptr;
                if (stats_.populated_textures > 0)
                    --stats_.populated_textures;
            }
            if (e.pending_img) {
                out_newly_retired.push_back(NewlyRetiredImage{e.pending_img, e.upload_ready_serial});
                e.pending_img = nullptr;
            }
            enqueue_slot_syncs_for_entry_locked(e, out_slot_syncs, /*count_as_swap=*/true);
            ++stats_.evict_full_clears;
            record_entry_event_locked(e, "fclr", 0, 0);
            it = pending_shrink_ptrs_.erase(it);
            continue;
        }
        Image* latest = e.latest_image();
        if (!latest || e.pending_shrink_min_mip <= latest->first_mip) {
            e.pending_shrink_min_mip = 0;
            it = pending_shrink_ptrs_.erase(it);
            continue;
        }
        out_wake_shrink = true;
        ++it;
    }

    // Hand manager-owned references of GPU-retired images to ImageReaper::post_release() once timeline gates pass
    // (atomic release avoids racing with concurrent try_retain() and lets normal Image::last_release() retire them).
    auto keep = deferred_retire_images_.begin();
    for (auto& d : deferred_retire_images_) {
        if (!d.img)
            continue;
        if (hw_consumer >= d.retire_consumer_serial && hw_detile >= d.retire_detile_serial) {
            out_retire_releases.push_back(d.img);
            d.img = nullptr;
        } else {
            *keep++ = d;
        }
    }
    deferred_retire_images_.erase(keep, deferred_retire_images_.end());
    stats_.deferred_retire_pending = deferred_retire_images_.size();
    update_pending_reclaim_locked();
    if (!out_slot_syncs.empty() || !out_newly_retired.empty())
        ++active_reclaim_finishes_;
}

void StreamedTextureManager::release_retired_batch_unlocked(std::vector<Image*>& retire_releases) noexcept {
    if (retire_releases.empty())
        return;
    const size_t n = retire_releases.size();
    // Hand owned references to gfx_reaper::post_release (paced slices + SubmitBusyGuard yielding off
    // gfx_submit/gfx_completion). Falls back to inline atomic release only when reaper is stopped/not running.
    if (!ctx_.image_reaper().post_release(retire_releases)) {
        const uint64_t t0 = monotonic_ns();
        for (Image* img : retire_releases)
            if (img)
                img->release();
        const double ms = double(monotonic_ns() - t0) * 1e-6;
        retire_releases.clear();
        std::lock_guard<std::mutex> lk(mu_);
        if (uint64_t(n) > stats_.max_destroy_batch_count)
            stats_.max_destroy_batch_count = uint64_t(n);
        if (ms > stats_.max_destroy_batch_ms)
            stats_.max_destroy_batch_ms = ms;
    }
}

void StreamedTextureManager::finish_reclaim_unlocked(std::vector<Image*>& retire_releases,
                                                     std::vector<Image*>& release_refs,
                                                     std::vector<DetileBuffer>& recycle_bufs,
                                                     std::vector<PendingSlotSync>& slot_syncs,
                                                     std::vector<NewlyRetiredImage>& newly_retired, bool freed_staging,
                                                     bool wake_shrink) noexcept {
    const bool had_tracked = !slot_syncs.empty() || !newly_retired.empty();
    // Step 1: Encode view descriptors off mu_, then commit ts.bound_img/mask + rebind_streamed_heap_slot atomically
    // under mu_ (strict lock order: mu_ -> stale_mutex_ -> heaps_.mutex_, and leaf GfxAuditor::mu_ under mu_) BEFORE
    // capturing retire_consumer for replaced images. Retry rejected snapshots from current state so a canceled shrink
    // or concurrent residency transition can never strand a slot on a previous image.
    constexpr int kMaxSlotSyncPasses = 4;
    for (int pass = 0; pass < kMaxSlotSyncPasses && !slot_syncs.empty(); ++pass) {
        struct PreparedSlotSync {
            PendingSlotSync* src = nullptr;
            Image* target_img = nullptr; // non-null if non-null descriptor encoded
            ImageView* view = nullptr;
            std::vector<uint8_t> encoded;
        };
        std::vector<PreparedSlotSync> prepared;
        prepared.reserve(slot_syncs.size());
        std::string why;
        for (PendingSlotSync& ss : slot_syncs) {
            PreparedSlotSync p{};
            p.src = &ss;
            if (!ss.is_null && ss.target_img && ss.full_key) {
                ViewKey rel_k{};
                if (adapt_view_key_for_image(*ss.full_key, *ss.target_img, ss.full_mips, ss.completed_mask, rel_k)) {
                    p.view = ctx_.get_view(ss.target_img, rel_k, why);
                    ctx_.encode_sampled_view_bytes(ss.target_img, &rel_k, p.encoded);
                    p.target_img = ss.target_img;
                } else {
                    ctx_.encode_sampled_view_bytes(nullptr, nullptr, p.encoded);
                }
            } else {
                ctx_.encode_sampled_view_bytes(nullptr, nullptr, p.encoded);
            }
            prepared.push_back(std::move(p));
        }

        std::vector<Image*> old_refs_to_release;
        std::vector<PendingSlotSync> retry_syncs;
        std::unordered_set<uint64_t> retry_seen;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (PreparedSlotSync& p : prepared) {
                PendingSlotSync& ss = *p.src;
                auto lit = live_.find(ss.texture_ptr);
                if (lit == live_.end() || lit->second->generation != ss.entry_generation)
                    continue;
                StreamedEntry& e = *lit->second;
                const StreamedEntry::EffectiveBinding cur_eff = e.effective_binding();
                const uint32_t cur_safe = e.completed_mip_mask & ~e.pending_evict_mask();
                // Verify snapshot still matches current live entry state; if superseded (e.g. a concurrent shrink
                // changed cur_eff), mark the entry dirty and rebuild from current state so a later shrink cancel
                // cannot strand the slot on the previous image.
                const bool target_matches =
                    ss.is_null ? (!cur_eff.img) : (cur_eff.img == ss.target_img && cur_eff.mask == ss.completed_mask);
                if (!target_matches) {
                    if (retry_seen.insert(e.texture_ptr).second) {
                        if (pass + 1 < kMaxSlotSyncPasses) {
                            enqueue_slot_syncs_for_entry_locked(e, retry_syncs, ss.count_as_swap);
                        } else {
                            dirty_slot_sync_ptrs_.insert(e.texture_ptr);
                            update_pending_reclaim_locked();
                        }
                    }
                    continue;
                }

                bool any_pending = false;
                for (auto& ts : e.tracked_slots) {
                    if (ts.heap_index == ss.heap_index && ts.alloc_gen == ss.alloc_gen) {
                        if (ts.full_key != ss.full_key) {
                            if (retry_seen.insert(e.texture_ptr).second) {
                                if (pass + 1 < kMaxSlotSyncPasses) {
                                    enqueue_slot_syncs_for_entry_locked(e, retry_syncs, ss.count_as_swap);
                                } else {
                                    dirty_slot_sync_ptrs_.insert(e.texture_ptr);
                                    update_pending_reclaim_locked();
                                }
                            }
                            if (ts.pending_upgrade)
                                any_pending = true;
                            continue;
                        }
                        const uint32_t new_mask = p.target_img ? ss.completed_mask : 0u;
                        const bool img_changed = (ts.bound_img != p.target_img);
                        const bool mask_changed = (ts.bound_completed_mask != new_mask);
                        const bool key_changed = (p.target_img != nullptr && ts.bound_full_key != ss.full_key);
                        const bool want_upgrade =
                            ts.pending_upgrade && e.img && ((ts.target_mip_mask & cur_safe) == ts.target_mip_mask);
                        if (img_changed || mask_changed || key_changed || want_upgrade) {
                            // `ts.bound_img` is an owning ref held by the slot (guaranteed alive); pass directly as
                            // `old_image` and transfer its ref out for off-lock release only if rebind succeeds.
                            const uint64_t next_seq = ts.update_seq + 1u;
                            // Re-read the current detile wait serial under `mu_` after validating `cur_eff`
                            // so an ABA shrink->cancel->in-place detile during off-lock encoding never commits an older
                            // detile wait.
                            const uint64_t commit_wait =
                                p.target_img
                                    ? std::max(std::max(ss.wait_detile_serial, cur_eff.wait_serial),
                                               p.target_img->streamed_detile_serial.load(std::memory_order_acquire))
                                    : 0u;
                            const VkSemaphore wait_sem =
                                (p.target_img && commit_wait) ? detile_timeline_ : VK_NULL_HANDLE;
                            const uint64_t wait_val = commit_wait;
                            if (ctx_.rebind_streamed_heap_slot(ts.heap_index, ts.alloc_gen, next_seq, p.target_img,
                                                               p.view, ts.bound_img, std::move(p.encoded), wait_sem,
                                                               wait_val)) {
                                Image* prev_bound = ts.bound_img;
                                if (p.target_img)
                                    p.target_img->retain();
                                if (prev_bound)
                                    old_refs_to_release.push_back(prev_bound);
                                ts.update_seq = next_seq;
                                ts.bound_img = p.target_img;
                                ts.bound_completed_mask = new_mask;
                                ts.bound_full_key = p.target_img ? ss.full_key : nullptr;
                                if (!p.target_img) {
                                    ts.pending_upgrade = false;
                                } else if (e.img && (ts.target_mip_mask & cur_safe) == ts.target_mip_mask) {
                                    if (ts.pending_upgrade) {
                                        ts.pending_upgrade = false;
                                        ++stats_.deferred_slot_upgrades;
                                        record_entry_event_locked(e, "prom", ts.heap_index, ts.target_mip_mask);
                                    }
                                }
                                sync_auditor_slot_commit_locked(e, ts.heap_index, prev_bound, p.target_img);
                                if (ss.count_as_swap && img_changed)
                                    ++stats_.slot_image_swaps;
                            }
                        }
                    }
                    if (ts.pending_upgrade)
                        any_pending = true;
                }
                if (!any_pending) {
                    pending_upgrade_ptrs_.erase(e.texture_ptr);
                    update_pending_reclaim_locked();
                }
            }
        }
        for (Image* old_img : old_refs_to_release)
            old_img->release();
        for (PendingSlotSync& ss : slot_syncs) {
            if (ss.target_img) {
                ss.target_img->release();
                ss.target_img = nullptr;
            }
        }
        slot_syncs = std::move(retry_syncs);
    }

    // Step 2: Drop temporary CB retained refs.
    for (Image* img : release_refs)
        if (img)
            img->release();

    // Step 3: Capture retire_consumer AFTER all descriptor fixups are queued (any pending fixup retains old_img until
    // the GPU fixup CB completes) and hand GPU-retired owned refs to post_release().
    if (!newly_retired.empty()) {
        const uint64_t retire_consumer = ctx_.submitted_serial();
        const uint64_t hw_consumer = ctx_.completed_serial();
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t hw_detile = last_hw_detile_serial_;
        for (const NewlyRetiredImage& nr : newly_retired) {
            if (!nr.img)
                continue;
            if (hw_consumer >= retire_consumer && hw_detile >= nr.detile_serial) {
                retire_releases.push_back(nr.img);
            } else {
                deferred_retire_images_.push_back(DeferredRetireImage{nr.img, retire_consumer, nr.detile_serial});
            }
        }
        stats_.deferred_retire_pending = deferred_retire_images_.size();
        update_pending_reclaim_locked();
    }

    if (had_tracked) {
        std::lock_guard<std::mutex> lk(mu_);
        if (active_reclaim_finishes_ > 0 && --active_reclaim_finishes_ == 0)
            reclaim_finish_cv_.notify_all();
    }
    if (freed_staging)
        staging_cv_.notify_all();
    for (DetileBuffer& db : recycle_bufs)
        ctx_.detiler().recycle_buffer(db);
    release_retired_batch_unlocked(retire_releases);
    if (wake_shrink)
        wake_shrink_worker();
}

void StreamedTextureManager::reclaim_completed() noexcept {
    // Lock-free fast path: skip mu_ and vkGetSemaphoreCounterValue when no uploads, shrinks, upgrades, dirty slot
    // syncs, or deferred retirements are pending.
    if (!has_pending_reclaim_.load(std::memory_order_acquire))
        return;
    // Never acquires flush_mu_: completion_thread_ retirement never blocks behind DirectStorage flushes.
    std::vector<Image*> retire_releases;
    std::vector<Image*> release_refs;
    std::vector<DetileBuffer> recycle_bufs;
    std::vector<PendingSlotSync> slot_syncs;
    std::vector<NewlyRetiredImage> newly_retired;
    bool freed_staging = false;
    bool wake_shrink = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_)
            return;
        const uint64_t hw_detile = poll_detile_timeline_locked();
        const uint64_t hw_consumer = ctx_.completed_serial();
        reclaim_completed_locked(hw_detile, hw_consumer, retire_releases, release_refs, recycle_bufs, slot_syncs,
                                 newly_retired, freed_staging, wake_shrink);
    }
    finish_reclaim_unlocked(retire_releases, release_refs, recycle_bufs, slot_syncs, newly_retired, freed_staging,
                            wake_shrink);
}

} // namespace host::gfx::textures
