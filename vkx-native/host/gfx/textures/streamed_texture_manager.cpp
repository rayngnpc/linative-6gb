#include "gfx/textures/streamed_texture_manager.h"
#include "gfx/vk_backend.h"

#include "diag/diag.h"
#include "gfx/gfx_abi.h"
#include "gfx/memory/gpu_memory.h"
#include "os/thread.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace host::gfx::textures {

namespace {

uint64_t hash_game_desc(const GameTextureDesc& d) noexcept {
    uint64_t h = 14695981039346656037ull;
    const auto* p = reinterpret_cast<const uint8_t*>(&d);
    for (size_t i = 0; i < sizeof(d); ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t current_diag_frame() noexcept {
    const uint64_t f = diag::key::frame.get();
    return f == diag::Key::kUnset ? 0u : f;
}

GfxAuditor::TextureInfo make_streamed_auditor_info(const Image& img) noexcept {
    GfxAuditor::TextureInfo info{};
    info.image_id = img.image_id;
    info.gpu_va = img.guest_va;
    info.guest_bytes = img.guest_bytes;
    info.width = img.width;
    info.height = img.height;
    info.mips = img.mips;
    info.first_mip = img.first_mip;
    info.total_mips = img.xg_desc.mip_levels ? uint32_t(img.xg_desc.mip_levels) : (img.first_mip + img.mips);
    info.dxgi_fmt = img.dxgi_format;
    info.streamed = true;
    return info;
}

} // namespace

uint64_t StreamedTextureManager::monotonic_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

D3D12ResourceDesc StreamedTextureManager::build_mip_subset_desc(const StreamedLayoutMeta& meta,
                                                                uint32_t first_mip) noexcept {
    D3D12ResourceDesc d = meta.xg_desc;
    const uint32_t fm = std::min(first_mip, meta.mips > 0 ? meta.mips - 1u : 0u);
    d.width = std::max<uint64_t>(1u, uint64_t(meta.width) >> fm);
    d.height = std::max<uint32_t>(1u, meta.height >> fm);
    if (meta.is_3d)
        d.depth_or_array_size = static_cast<uint16_t>(std::max<uint32_t>(1u, meta.depth >> fm));
    d.mip_levels = static_cast<uint16_t>(meta.mips - fm);
    return d;
}

uint32_t StreamedTextureManager::StreamedEntry::pending_evict_mask() const noexcept {
    const uint32_t eff_min = std::max(pending_shrink_min_mip, inflight_shrink_min_mip);
    uint32_t mask = inflight_cancel_evict_mask;
    if (eff_min != 0) {
        const uint32_t limit = std::min(eff_min, meta ? meta->mips : 32u);
        mask |= (limit >= 32u) ? ~0u : ((1u << limit) - 1u);
    }
    return mask;
}

StreamedTextureManager::StreamedEntry::EffectiveBinding
StreamedTextureManager::StreamedEntry::effective_binding() const noexcept {
    const uint32_t evict_mask = pending_evict_mask();
    const uint32_t safe_completed = completed_mip_mask & ~evict_mask;
    if (img && safe_completed != 0) {
        return {img, safe_completed,
                std::max(completed_detile_serial, img->streamed_detile_serial.load(std::memory_order_acquire))};
    }
    // First-ever publish when no completed mip is usable yet (either initial upload on pending_img, or a multi-slice
    // texture whose earlier slice(s) already promoted `img` while the final slice is still in flight in place on
    // `img`): bind the chosen image gated on its own detile timeline serial via vkQueueSubmit2 instead of leaving the
    // bindless descriptor slot NULL (solid black on opaque ground; invisible on alpha-clipped foliage/bushes).
    // Once `img` has any usable completed mip (`safe_completed != 0`), rank-ups always take the branch above so q0
    // never stalls waiting on coarse->fine upgrades.
    Image* target = pending_img ? pending_img : img;
    if (!target)
        return {};
    const uint32_t safe_resident = (target->streamed_resident_mip_mask & resident_mip_mask) & ~evict_mask;
    const uint64_t detile_serial = target->streamed_detile_serial.load(std::memory_order_acquire);
    if (safe_resident != 0 && detile_serial != 0)
        return {target, safe_resident, detile_serial};
    return {};
}

uint64_t StreamedTextureManager::compute_resident_xg_bytes(const XgLayoutSpans& spans, uint32_t mip_mask) noexcept {
    if (mip_mask == 0 || spans.spans.empty())
        return 0;
    std::vector<std::pair<uint64_t, uint64_t>> intervals;
    intervals.reserve(spans.spans.size());
    for (const XgMipSpan& sp : spans.spans) {
        if (sp.mip < 32u && (mip_mask & (1u << sp.mip)) != 0 && sp.end > sp.begin)
            intervals.emplace_back(sp.begin, sp.end);
    }
    if (intervals.empty())
        return 0;
    std::sort(intervals.begin(), intervals.end());
    uint64_t total = 0;
    uint64_t cur_s = intervals[0].first;
    uint64_t cur_e = intervals[0].second;
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_e) {
            cur_e = std::max(cur_e, intervals[i].second);
        } else {
            total += cur_e - cur_s;
            cur_s = intervals[i].first;
            cur_e = intervals[i].second;
        }
    }
    total += cur_e - cur_s;
    return total;
}

bool StreamedTextureManager::adapt_view_key_for_image(const ViewKey& full_key, const Image& img, uint32_t full_mips,
                                                      uint32_t completed_mask, ViewKey& out_key) noexcept {
    if (full_key.empty_mip_range)
        return false;
    const uint32_t req_first = std::min(full_key.base_mip, full_mips);
    const uint32_t req_end = std::min(req_first + full_key.mip_count, full_mips);
    if (req_first >= req_end)
        return false;
    const uint32_t img_first = img.first_mip;
    const uint32_t img_end = std::min(img_first + img.mips, full_mips);
    const uint32_t lo = std::max(req_first, img_first);
    const uint32_t hi = std::min(req_end, img_end);
    if (lo >= hi)
        return false;
    const uint32_t safe_first = finest_completed_mip_in_range(lo, hi, completed_mask);
    if (safe_first >= hi)
        return false;
    out_key = full_key;
    out_key.base_mip = safe_first - img_first;
    out_key.mip_count = hi - safe_first;
    if (full_key.req_mip_ranged) {
        float clamp = 0.0f;
        if (full_key.req_min_lod_bits != 0)
            std::memcpy(&clamp, &full_key.req_min_lod_bits, sizeof(clamp));
        out_key.min_lod_bits =
            ViewKey::compute_effective_min_lod_bits(clamp, img_first, out_key.base_mip, out_key.mip_count);
        // Always clamp req_most_mip to `safe_first` during view creation so speculative off-lock `ctx_.get_view` calls
        // never race-arm `GfxAuditor::on_image_view`; streamed mip-stall tracking is driven strictly at commit time
        // under `mu_` via `sync_auditor_slot_commit_locked()`.
        if (out_key.req_most_mip < safe_first) {
            out_key.req_most_mip = safe_first;
            if (out_key.req_mip_levels != 0xFFFFFFFFu)
                out_key.req_mip_levels = hi - safe_first;
        }
    }
    return true;
}

void StreamedTextureManager::clear_auditor_detached_slot_locked(uint32_t heap_index, Image* old_img) noexcept {
    if (!GfxAuditor::mip_stall_audit_enabled() || !heap_index || !old_img)
        return;
    GfxAuditor::instance().on_bindless_rebind(heap_index, old_img->image_id, GfxAuditor::TextureInfo{});
}

void StreamedTextureManager::sync_auditor_slot_commit_locked(const StreamedEntry& e, uint32_t heap_index,
                                                             Image* old_img, Image* new_img) noexcept {
    if (!GfxAuditor::mip_stall_audit_enabled() || !heap_index)
        return;
    // GfxAuditor::mu_ is strictly a leaf mutex (gfx_auditor.h). Computing aggregate pending demand across all committed
    // slots on `e` under `mu_` guarantees total ordering with descriptor commits, race-free reads of `img->guest_va`,
    // and prevents syncing a coarse slot from clearing a sibling fine slot's mip-stall timer on the same image.
    bool old_still_pending = false;
    const ViewKey* new_finest_pending_key = nullptr;
    for (const auto& ts : e.tracked_slots) {
        if (!ts.pending_upgrade)
            continue;
        if (old_img && ts.bound_img == old_img)
            old_still_pending = true;
        if (new_img && ts.bound_img == new_img && ts.full_key) {
            if (!new_finest_pending_key || ts.full_key->req_most_mip < new_finest_pending_key->req_most_mip ||
                (ts.full_key->empty_mip_range && !new_finest_pending_key->empty_mip_range)) {
                new_finest_pending_key = ts.full_key.get();
            }
        }
    }
    const uint64_t old_id = old_img ? old_img->image_id : 0u;
    const GfxAuditor::TextureInfo new_info = new_img ? make_streamed_auditor_info(*new_img) : GfxAuditor::TextureInfo{};
    const bool new_has_pending = (new_finest_pending_key != nullptr);

    if (old_img == new_img) {
        if (!new_img)
            return;
        if (new_has_pending) {
            GfxAuditor::instance().on_image_view(new_info, new_finest_pending_key->req_mip_ranged,
                                                 new_finest_pending_key->req_most_mip,
                                                 new_finest_pending_key->empty_mip_range);
            if (GfxAuditor::audit_textures_enabled())
                GfxAuditor::instance().on_bindless_slot(new_info, heap_index);
        } else {
            GfxAuditor::instance().on_bindless_rebind(heap_index, old_id, GfxAuditor::TextureInfo{});
            if (GfxAuditor::audit_textures_enabled())
                GfxAuditor::instance().on_bindless_slot(new_info, heap_index);
        }
        return;
    }

    if (old_id && !old_still_pending) {
        if (new_img && new_has_pending) {
            GfxAuditor::instance().on_bindless_rebind(heap_index, old_id, new_info);
            GfxAuditor::instance().on_image_view(new_info, new_finest_pending_key->req_mip_ranged,
                                                 new_finest_pending_key->req_most_mip,
                                                 new_finest_pending_key->empty_mip_range);
        } else {
            GfxAuditor::instance().on_bindless_rebind(heap_index, old_id, GfxAuditor::TextureInfo{});
            if (new_img && GfxAuditor::audit_textures_enabled())
                GfxAuditor::instance().on_bindless_slot(new_info, heap_index);
        }
    } else {
        if (old_id) {
            // `old_img` still has another pending slot, so preserve its stall timer while removing the moved slot from
            // `old_e.bindless_slots` (and attaching it to `new_info` when full texture auditing is active).
            GfxAuditor::instance().on_bindless_rebind(heap_index, old_id, new_info, /*preserve_old_timer=*/true);
        } else if (new_img && GfxAuditor::audit_textures_enabled()) {
            GfxAuditor::instance().on_bindless_slot(new_info, heap_index);
        }
        if (new_img && new_has_pending) {
            GfxAuditor::instance().on_image_view(new_info, new_finest_pending_key->req_mip_ranged,
                                                 new_finest_pending_key->req_most_mip,
                                                 new_finest_pending_key->empty_mip_range);
        }
    }
}

bool StreamedTextureManager::checking_history_enabled() const noexcept {
    return ctx_.checking_mode() || TextureRegistry::instance().checking_enabled();
}

void StreamedTextureManager::record_entry_event_locked(StreamedEntry& e, const char* tag, uint32_t a,
                                                       uint32_t b) noexcept {
    if (!checking_history_enabled())
        return;
    CheckingHistory& h = checking_history_[e.texture_ptr];
    h.events[h.head] = CheckingHistory::RecentEvent{tag, a, b, current_diag_frame()};
    h.head = static_cast<uint8_t>((h.head + 1u) % CheckingHistory::kCap);
    if (h.count < CheckingHistory::kCap)
        ++h.count;
}

std::string StreamedTextureManager::format_entry_history_locked(uint64_t texture_ptr) const {
    auto it = checking_history_.find(texture_ptr);
    if (it == checking_history_.end())
        return {};
    const CheckingHistory& h = it->second;
    std::string out;
    const size_t n = h.count;
    const size_t start = (h.head + CheckingHistory::kCap - n) % CheckingHistory::kCap;
    char buf[64];
    for (size_t i = 0; i < n; ++i) {
        const auto& ev = h.events[(start + i) % CheckingHistory::kCap];
        if (!out.empty())
            out.push_back(',');
        std::snprintf(buf, sizeof buf, "f%" PRIu64 ":%s(%#x,%#x)", ev.frame, ev.tag ? ev.tag : "?", ev.a, ev.b);
        out.append(buf);
    }
    return out;
}

uint32_t StreamedTextureManager::finest_completed_mip_in_range(uint32_t first_mip, uint32_t end_mip,
                                                               uint32_t completed_mask) noexcept {
    uint32_t safe_first = end_mip;
    for (uint32_t m = end_mip; m > first_mip; --m) {
        const uint32_t bit = (m - 1u < 32u) ? (1u << (m - 1u)) : 0u;
        if ((completed_mask & bit) != 0)
            safe_first = m - 1u;
        else
            break;
    }
    return safe_first;
}

void StreamedTextureManager::set_entry_resident_mask_locked(StreamedEntry& e, uint32_t new_mask) noexcept {
    e.resident_mip_mask = new_mask;
    const uint64_t new_bytes = e.meta ? compute_resident_xg_bytes(e.meta->spans, new_mask) : 0ull;
    if (stats_.live_game_resident_bytes >= e.resident_game_bytes)
        stats_.live_game_resident_bytes -= e.resident_game_bytes;
    else
        stats_.live_game_resident_bytes = 0;
    stats_.live_game_resident_bytes += new_bytes;
    e.resident_game_bytes = new_bytes;
    if (stats_.live_game_resident_bytes > stats_.peak_game_resident_bytes)
        stats_.peak_game_resident_bytes = stats_.live_game_resident_bytes;
}

void StreamedTextureManager::note_image_created_locked(Image* img) noexcept {
    if (!img)
        return;
    ++stats_.images_created;
    const int64_t live = stat_live_image_vram_bytes_.fetch_add(int64_t(img->memory_bytes), std::memory_order_relaxed) +
                         int64_t(img->memory_bytes);
    if (live > 0) {
        uint64_t prev_peak = stat_peak_image_vram_bytes_.load(std::memory_order_relaxed);
        const uint64_t u = uint64_t(live);
        while (u > prev_peak &&
               !stat_peak_image_vram_bytes_.compare_exchange_weak(prev_peak, u, std::memory_order_relaxed)) {
        }
    }
    if (img->memory_slab == nullptr) {
        ++stats_.direct_dedicated_allocs;
        stat_direct_ded_bytes_.fetch_add(int64_t(img->memory_bytes), std::memory_order_relaxed);
    }
}

void StreamedTextureManager::on_image_destroyed(uint64_t memory_bytes, bool direct_dedicated) noexcept {
    stat_images_destroyed_.fetch_add(1, std::memory_order_relaxed);
    stat_live_image_vram_bytes_.fetch_sub(int64_t(memory_bytes), std::memory_order_relaxed);
    if (direct_dedicated) {
        stat_direct_ded_frees_.fetch_add(1, std::memory_order_relaxed);
        stat_direct_ded_bytes_.fetch_sub(int64_t(memory_bytes), std::memory_order_relaxed);
    }
}

void StreamedTextureManager::trim_resident_for_shrink_locked(StreamedEntry& e, uint32_t keep_mip_mask) noexcept {
    // Keep retained coarse bits PLUS only the exact new bits actually written per slice AFTER this shrink was
    // accepted (prevents leaking pre-shrink finer bits such as mip 0 when a partial upgrade wrote only mip 1 behind
    // a 0->2 shrink).
    if (!e.per_slice_resident_mask.empty()) {
        uint32_t all_res = ~0u;
        for (size_t l = 0; l < e.per_slice_resident_mask.size(); ++l) {
            const uint32_t post_w =
                (l < e.post_shrink_per_slice_written_mask.size()) ? e.post_shrink_per_slice_written_mask[l] : 0u;
            e.per_slice_resident_mask[l] = (e.per_slice_resident_mask[l] & keep_mip_mask) | post_w;
            all_res &= e.per_slice_resident_mask[l];
        }
        set_entry_resident_mask_locked(e, all_res);
    } else {
        set_entry_resident_mask_locked(e, (e.resident_mip_mask & keep_mip_mask) | e.post_shrink_written_mask);
    }
}

bool StreamedTextureManager::schedule_shrink_locked(StreamedEntry& e, uint8_t keep_rank,
                                                    uint64_t consumer_serial) noexcept {
    const uint32_t keep_min_mip = (keep_rank == 0) ? e.meta->mips : e.layout.min_mip_for_rank(keep_rank);
    if (keep_min_mip == 0)
        return false;
    if (keep_rank == 0)
        ++e.evict_epoch;
    Image* latest = e.latest_image();
    if (!latest && e.resident_mip_mask == 0) {
        // Rank-0 evict while initial off-lock image creation is running is handled by `++e.evict_epoch` above;
        // partial shrink during initial off-lock create records `pending_shrink_min_mip` so it trims after creation.
        if (keep_rank == 0 || e.inflight_create_count == 0)
            return false;
    }
    const uint32_t cur_first = latest ? latest->first_mip : 0u;
    if (latest && keep_min_mip <= cur_first && keep_min_mip < e.meta->mips)
        return false;

    e.pending_shrink_min_mip = std::max(e.pending_shrink_min_mip, keep_min_mip);
    e.pending_shrink_consumer_serial = std::max(e.pending_shrink_consumer_serial, consumer_serial);
    pending_shrink_ptrs_.insert(e.texture_ptr);
    update_pending_reclaim_locked();

    const uint32_t evict_mask = e.pending_evict_mask();
    bool any_pending = false;
    for (auto& ts : e.tracked_slots) {
        if ((ts.target_mip_mask & evict_mask) != 0)
            ts.pending_upgrade = false;
        if (ts.pending_upgrade)
            any_pending = true;
    }
    if (!any_pending)
        pending_upgrade_ptrs_.erase(e.texture_ptr);

    return ctx_.completed_serial() >= e.pending_shrink_consumer_serial;
}

Image* StreamedTextureManager::create_right_sized_image_unlocked(uint64_t texture_ptr, const StreamedLayoutMeta& meta,
                                                                 uint64_t backing_va, uint32_t first_mip,
                                                                 uint64_t caller_rip) {
    const D3D12ResourceDesc subset_desc = build_mip_subset_desc(meta, first_mip);
    std::string why;
    Image* img = ctx_.create_image(subset_desc, why, /*streaming=*/true);
    if (!img) {
        DIAG(gpu_streamed_tex_alloc_failed, "stage=create_streamed_image tex=%#" PRIx64 " first_mip=%u why=%s",
             texture_ptr, first_mip, why.c_str());
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "StreamedTextureManager failed to create right-sized image for tex=0x%" PRIx64
                      " first_mip=%u: %s",
                      texture_ptr, first_mip, why.c_str());
        stop_loudly(msg, caller_rip);
    }
    img->streamed_managed = true;
    img->streamed_texture_ptr = texture_ptr;
    img->contents_from_guest = false;
    img->xg_desc = meta.xg_desc;
    img->xg_spans = meta.spans;
    img->guest_va = backing_va;
    img->guest_bytes = meta.total_xg_bytes;
    img->first_mip = first_mip;
    img->guest_layout_offset = 0;
    img->initialized.store(false, std::memory_order_release);
    return img;
}

void StreamedTextureManager::wait_for_detile_serial(uint64_t serial) noexcept {
    if (!initialized_ || serial == 0 || detile_timeline_ == VK_NULL_HANDLE)
        return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (poll_detile_timeline_locked() >= serial)
            return;
    }
    ctx_.submitter().run([](VkQueue) {});
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &detile_timeline_;
    wi.pValues = &serial;
    vkWaitSemaphores(ctx_.device(), &wi, UINT64_MAX);
}

void StreamedTextureManager::set_detile_hold_semaphore_for_test(VkSemaphore sem, uint64_t wait_value) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    test_detile_hold_sem_ = sem;
    test_detile_hold_val_ = wait_value;
}

void StreamedTextureManager::set_after_create_hook_for_test(std::function<void()> hook) {
    std::lock_guard<std::mutex> lk(mu_);
    test_after_create_hook_ = std::move(hook);
}

void StreamedTextureManager::set_heap_ring_capacity_for_test(uint32_t cap) {
    wait_idle();
    std::lock_guard<std::mutex> flk(flush_mu_);
    if (!heap_detile_init_attempted_)
        ensure_heap_detile_ready_under_flush();
    std::lock_guard<std::mutex> hlk(heap_ring_mu_);
    if (!heap_ring_base_ || !heap_ring_reserved_)
        return;
    const uint32_t eff = (cap == 0u) ? heap_ring_reserved_ : std::min(cap, heap_ring_reserved_);
    streamed_heap_ring_.reset(eff, 1);
}

size_t StreamedTextureManager::checking_history_count_for_test() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return checking_history_.size();
}

void StreamedTextureManager::wake_shrink_worker() noexcept {
    if (shrink_pid_ != os::process_id())
        return;
    {
        std::lock_guard<std::mutex> lk(shrink_mu_);
        if (shrink_stop_)
            return;
        shrink_wakeup_ = true;
    }
    shrink_cv_.notify_one();
}

void StreamedTextureManager::shrink_worker_loop() {
    diag::set_thread_name("gfx_tex_shrink");
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(shrink_mu_);
            shrink_cv_.wait(lk, [&] { return shrink_stop_ || shrink_wakeup_; });
            if (shrink_stop_)
                return;
            shrink_wakeup_ = false;
        }
        for (;;) {
            flush_pending_uploads();
            // If any pending shrink is now blocked ONLY on detile_timeline_ (consumer serial already satisfied),
            // wait briefly on detile_timeline_ so quiet-q0 shrinks still complete promptly without polling.
            // If a pending or in-flight shrink ALREADY became ready between flush_pending_uploads() and our poll,
            // loop immediately to reclaim/submit it instead of going back to sleep.
            uint64_t wait_detile = UINT64_MAX;
            VkSemaphore sem = VK_NULL_HANDLE;
            bool ready_now = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                // Wait for any concurrent flush currently recording accepted shrink CBs off `mu_` so accepted shrinks
                // are never invisible between pending_shrink_ptrs_ erasure and inflight_uploads_ publication.
                if (inflight_recording_shrinks_ > 0) {
                    reclaim_finish_cv_.wait_for(lk, std::chrono::milliseconds(25),
                                                [&] { return inflight_recording_shrinks_ == 0 || !initialized_; });
                    if (!initialized_)
                        break;
                    if (inflight_recording_shrinks_ > 0)
                        ready_now = true;
                }
                if (!initialized_ || detile_timeline_ == VK_NULL_HANDLE)
                    break;
                const uint64_t hw_consumer = ctx_.completed_serial();
                const uint64_t hw_detile = poll_detile_timeline_locked();
                for (uint64_t tp : pending_shrink_ptrs_) {
                    auto it = live_.find(tp);
                    if (it == live_.end())
                        continue;
                    const StreamedEntry& e = *it->second;
                    if (e.pending_shrink_min_mip == 0)
                        continue;
                    if (hw_consumer >= e.pending_shrink_consumer_serial) {
                        if (hw_detile >= e.upload_ready_serial) {
                            ready_now = true;
                        } else {
                            wait_detile = std::min(wait_detile, e.upload_ready_serial);
                            sem = detile_timeline_;
                        }
                    }
                }
                // Also inspect already-submitted partial shrink CBs in inflight_uploads_ (their ptr was erased from
                // pending_shrink_ptrs_ at submit time) so quiet-queue shrinks still complete and swap/reclaim promptly.
                for (const InFlightUploadBatch& b : inflight_uploads_) {
                    bool has_shrink = false;
                    for (const CompletedImageSwap& sw : b.image_swaps) {
                        if (sw.is_shrink) {
                            has_shrink = true;
                            break;
                        }
                    }
                    if (!has_shrink)
                        continue;
                    if (b.signal_serial <= hw_detile) {
                        ready_now = true;
                    } else {
                        wait_detile = std::min(wait_detile, b.signal_serial);
                        sem = detile_timeline_;
                    }
                }
            }
            if (ready_now) {
                std::lock_guard<std::mutex> lk(shrink_mu_);
                if (shrink_stop_)
                    return;
                continue;
            }
            if (sem == VK_NULL_HANDLE || wait_detile == UINT64_MAX)
                break;
            {
                std::lock_guard<std::mutex> lk(shrink_mu_);
                if (shrink_stop_)
                    return;
            }
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &sem;
            wi.pValues = &wait_detile;
            // Bounded 25 ms wait keeps shutdown and new wakeups responsive.
            (void)vkWaitSemaphores(ctx_.device(), &wi, 25'000'000ull);
            {
                std::lock_guard<std::mutex> lk(shrink_mu_);
                if (shrink_stop_)
                    return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Lifecycle: ctor / dtor / init / shutdown
// ---------------------------------------------------------------------------

StreamedTextureManager::StreamedTextureManager(VkDeviceContext& ctx) : ctx_(ctx) {}

StreamedTextureManager::~StreamedTextureManager() {
    shutdown();
}

bool StreamedTextureManager::init(std::string& why) {
    if (initialized_)
        return true;

    VkDevice dev = ctx_.device();
    if (dev == VK_NULL_HANDLE) {
        why = "VkDevice not initialized";
        return false;
    }

    const bool single_q_lease = ctx_.submitter().has_card_lease();
    if (!single_q_lease && ctx_.vk_queue_count() > 1) {
        detile_queue_ = ctx_.vk_queue(1);
        detile_family_ = ctx_.family_for_queue(1);
    } else {
        detile_queue_ = ctx_.queue();
        detile_family_ = ctx_.queue_family();
    }

    VkSemaphoreTypeCreateInfo stci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    stci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    stci.initialValue = 0;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &stci};
    if (vkCreateSemaphore(dev, &sci, nullptr, &detile_timeline_) != VK_SUCCESS) {
        why = "vkCreateSemaphore(detile_timeline) failed";
        return false;
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = detile_family_;
    if (vkCreateCommandPool(dev, &cpci, nullptr, &detile_cmd_pool_) != VK_SUCCESS) {
        vkDestroySemaphore(dev, detile_timeline_, nullptr);
        detile_timeline_ = VK_NULL_HANDLE;
        why = "vkCreateCommandPool(detile_cmd_pool) failed";
        return false;
    }

    init_ns_ = monotonic_ns();
    initialized_ = true;
    {
        std::lock_guard<std::mutex> lk(shrink_mu_);
        shrink_stop_ = false;
        shrink_wakeup_ = false;
        shrink_pid_ = os::process_id();
        shrink_thread_ = std::thread([this] { shrink_worker_loop(); });
    }
    return true;
}

void StreamedTextureManager::wait_idle() noexcept {
    while (initialized_ && detile_timeline_ != VK_NULL_HANDLE && !ctx_.device_lost()) {
        uint64_t target_detile = 0;
        bool has_ready_shrink = false;
        {
            // Fence against any in-flight shrink_worker_loop() flush before reading next_detile_serial_.
            std::lock_guard<std::mutex> flk(flush_mu_);
            std::lock_guard<std::mutex> lk(mu_);
            if (!initialized_ || ctx_.device_lost())
                return;
            target_detile = next_detile_serial_;
            const uint64_t hw_consumer = ctx_.completed_serial();
            const uint64_t hw_detile = poll_detile_timeline_locked();
            for (uint64_t tp : pending_shrink_ptrs_) {
                auto it = live_.find(tp);
                if (it != live_.end() && it->second->pending_shrink_min_mip > 0 &&
                    it->second->pending_shrink_min_mip < it->second->meta->mips &&
                    hw_consumer >= it->second->pending_shrink_consumer_serial &&
                    hw_detile >= it->second->upload_ready_serial) {
                    has_ready_shrink = true;
                    break;
                }
            }
        }
        if (has_ready_shrink) {
            flush_pending_uploads();
            continue;
        }
        if (target_detile != 0) {
            ctx_.submitter().run([](VkQueue) {});
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = 1;
            wi.pSemaphores = &detile_timeline_;
            wi.pValues = &target_detile;
            if (vkWaitSemaphores(ctx_.device(), &wi, UINT64_MAX) != VK_SUCCESS)
                return;
        }
        reclaim_completed();
        bool still_ready = false;
        {
            std::unique_lock<std::mutex> lk(mu_);
            reclaim_finish_cv_.wait(lk, [&] {
                return !initialized_ || ctx_.device_lost() ||
                       (active_reclaim_finishes_ == 0 && inflight_recording_shrinks_ == 0);
            });
            if (!initialized_ || ctx_.device_lost())
                return;
            const uint64_t hw_consumer = ctx_.completed_serial();
            const uint64_t hw_detile = last_hw_detile_serial_;
            for (uint64_t tp : pending_shrink_ptrs_) {
                auto it = live_.find(tp);
                if (it != live_.end() && it->second->pending_shrink_min_mip > 0 &&
                    it->second->pending_shrink_min_mip < it->second->meta->mips &&
                    hw_consumer >= it->second->pending_shrink_consumer_serial &&
                    hw_detile >= it->second->upload_ready_serial) {
                    still_ready = true;
                    break;
                }
            }
            if (!still_ready && next_detile_serial_ == target_detile && inflight_uploads_.empty())
                break;
        }
    }
}

void StreamedTextureManager::shutdown() {
    if (!initialized_)
        return;

    // Stop shrink worker first before draining queues and tearing down entries.
    if (shrink_pid_ == os::process_id() && shrink_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(shrink_mu_);
            shrink_stop_ = true;
        }
        shrink_cv_.notify_all();
        shrink_thread_.join();
        shrink_pid_ = 0;
    }

    ctx_.submitter().wait_idle();
    wait_idle();

    std::vector<std::unique_ptr<StreamedEntry>> all_entries;
    std::vector<Image*> release_refs;
    std::vector<Image*> destroy_images;
    std::vector<DetileBuffer> recycle_bufs;

    {
        std::lock_guard<std::mutex> flk(flush_mu_);
        std::lock_guard<std::mutex> lk(mu_);
        initialized_ = false;

        for (auto& [_, e] : live_)
            all_entries.push_back(std::move(e));
        live_.clear();
        pending_upgrade_ptrs_.clear();
        pending_shrink_ptrs_.clear();
        checking_history_.clear();

        for (auto& d : deferred_retire_images_) {
            if (d.img) {
                destroy_images.push_back(d.img);
                d.img = nullptr;
            }
        }
        deferred_retire_images_.clear();

        for (auto& b : inflight_uploads_) {
            for (const auto& c : b.staging_chunks)
                release_staging_chunk_locked(c, recycle_bufs);
            for (auto& db : b.detile_buffers)
                recycle_bufs.push_back(db);
            for (Image* img : b.retained_images)
                release_refs.push_back(img);
            for (auto& sw : b.image_swaps)
                if (sw.new_img)
                    release_refs.push_back(sw.new_img);
        }
        inflight_uploads_.clear();
        update_pending_reclaim_locked();
        {
            std::lock_guard<std::mutex> hlk(heap_ring_mu_);
            streamed_heap_ring_.clear();
        }
        heap_detile_enabled_.store(false, std::memory_order_release);
        heap_detile_init_attempted_ = false;
        last_hw_detile_atomic_.store(0, std::memory_order_release);

        for (auto& [_, act] : active_staging_)
            release_staging_chunk_locked(act.chunk, recycle_bufs);
        active_staging_.clear();

        for (auto& pc : pending_chunks_)
            release_staging_chunk_locked(pc.chunk, recycle_bufs);
        pending_chunks_.clear();

        for (auto& e : all_entries)
            e->partial_spans.clear();
    }
    staging_cv_.notify_all();

    for (auto& db : recycle_bufs)
        ctx_.detiler().recycle_buffer(db);
    for (Image* img : release_refs)
        if (img)
            img->release();

    for (auto& e : all_entries) {
        if (!e)
            continue;
        for (auto& ts : e->tracked_slots) {
            if (ts.heap_index)
                ctx_.descriptor_heaps().release_image(ts.heap_index, UINT64_MAX);
            if (ts.bound_img) {
                ts.bound_img->release();
                ts.bound_img = nullptr;
            }
        }
        e->tracked_slots.clear();
        if (e->pending_img) {
            e->pending_img->release();
            e->pending_img = nullptr;
        }
        if (e->img) {
            e->img->release();
            e->img = nullptr;
        }
    }
    all_entries.clear();

    for (Image* img : destroy_images) {
        if (img)
            img->release();
    }

    VkDevice dev = ctx_.device();
    if (detile_cmd_pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(dev, detile_cmd_pool_, nullptr);
        detile_cmd_pool_ = VK_NULL_HANDLE;
    }
    free_detile_cmds_.clear();
    if (detile_timeline_ != VK_NULL_HANDLE) {
        vkDestroySemaphore(dev, detile_timeline_, nullptr);
        detile_timeline_ = VK_NULL_HANDLE;
    }
}

// ---------------------------------------------------------------------------
// Layout metadata cache
// ---------------------------------------------------------------------------

std::shared_ptr<const StreamedLayoutMeta>
StreamedTextureManager::get_or_build_layout_meta(const GameTextureDesc& desc) {
    const uint64_t key = hash_game_desc(desc);
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        if (auto it = layout_meta_cache_.find(key); it != layout_meta_cache_.end() && it->second->game_desc == desc)
            return it->second;
    }

    auto m = std::make_shared<StreamedLayoutMeta>(build_streamed_layout_meta(desc));
    {
        std::lock_guard<std::mutex> lk(meta_mu_);
        layout_meta_cache_.emplace(key, m);
    }
    return m;
}

// ---------------------------------------------------------------------------
// TextureRegistryBackend hooks
// ---------------------------------------------------------------------------

void StreamedTextureManager::on_texture_create(uint64_t texture_ptr, uint32_t generation,
                                               const GameStreamLayout& layout,
                                               uint64_t initial_backing_gpu_va) noexcept {
    if (!initialized_ || !texture_ptr)
        return;

    auto meta = get_or_build_layout_meta(layout.desc);
    auto entry = std::make_unique<StreamedEntry>();
    entry->texture_ptr = texture_ptr;
    entry->backing_va = initial_backing_gpu_va;
    entry->layout = layout;
    entry->meta = meta;
    if (meta->layers > 1) {
        entry->per_slice_completed_mask.assign(meta->layers, 0u);
        entry->per_slice_resident_mask.assign(meta->layers, 0u);
        entry->post_shrink_per_slice_written_mask.assign(meta->layers, 0u);
    }

    // Zero VkImage allocated at create time (resident_mip_mask == 0); the first right-sized image is created on the
    // upload/flush thread when mips arrive.
    struct DetachSlot {
        uint32_t heap_index = 0;
        uint64_t alloc_gen = 0;
        uint64_t update_seq = 0;
        Image* old_img = nullptr;
        bool was_ever_written = false;
    };
    std::unique_ptr<StreamedEntry> replaced;
    std::vector<DetachSlot> replaced_slots;
    uint64_t retire_consumer = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_)
            return;
        entry->generation = generation ? uint64_t(generation) : next_fallback_gen_++;
        entry->instance_id = next_entry_instance_id_++;
        if (auto it = live_.find(texture_ptr); it != live_.end()) {
            replaced = std::move(it->second);
            retire_consumer = ctx_.submitted_serial();
            replaced->partial_spans.clear();
            for (auto& ts : replaced->tracked_slots) {
                Image* prev = ts.bound_img; // transfer slot's owning ref out for off-lock release
                ts.bound_img = nullptr;
                if (!ts.heap_index) {
                    if (prev)
                        replaced_slots.push_back(DetachSlot{0, 0, 0, prev, false});
                    continue;
                }
                const bool ever_written = (ts.update_seq > 0) || (prev != nullptr);
                clear_auditor_detached_slot_locked(ts.heap_index, prev);
                replaced_slots.push_back(DetachSlot{ts.heap_index, ts.alloc_gen, ++ts.update_seq, prev, ever_written});
            }
            replaced->tracked_slots.clear();
            live_.erase(it);
            pending_upgrade_ptrs_.erase(texture_ptr);
            pending_shrink_ptrs_.erase(texture_ptr);
            dirty_slot_sync_ptrs_.erase(texture_ptr);
        }
        checking_history_.erase(texture_ptr);
        record_entry_event_locked(*entry, "crt", 0u, meta->mips);
        live_.emplace(texture_ptr, std::move(entry));

        ++stats_.live_textures;
        if (stats_.live_textures > stats_.peak_live_textures)
            stats_.peak_live_textures = stats_.live_textures;
    }

    if (replaced) {
        if (!replaced_slots.empty()) {
            std::vector<uint8_t> null_bytes;
            ctx_.encode_sampled_view_bytes(nullptr, nullptr, null_bytes);
            for (DetachSlot& ds : replaced_slots) {
                if (ds.heap_index != 0) {
                    // Queue a GPU-ordered null descriptor write BEFORE release_image (if ever written non-null) and
                    // mark `already_gpu_null=true` so neither release_image nor end_rebind performs a racing host
                    // memcpy.
                    bool already_null = !ds.was_ever_written;
                    if (ds.was_ever_written) {
                        already_null =
                            ctx_.rebind_streamed_heap_slot(ds.heap_index, ds.alloc_gen, ds.update_seq, nullptr, nullptr,
                                                           ds.old_img, null_bytes, VK_NULL_HANDLE, 0u);
                    }
                    ctx_.descriptor_heaps().release_image(ds.heap_index, retire_consumer, already_null);
                }
                if (ds.old_img)
                    ds.old_img->release();
            }
        }
        const uint64_t post_retire = ctx_.submitted_serial();
        std::lock_guard<std::mutex> lk(mu_);
        if (stats_.live_textures > 0)
            --stats_.live_textures;
        if (replaced->img && stats_.populated_textures > 0)
            --stats_.populated_textures;
        stats_.live_game_resident_bytes -= std::min(stats_.live_game_resident_bytes, replaced->resident_game_bytes);
        if (replaced->img) {
            deferred_retire_images_.push_back(
                DeferredRetireImage{replaced->img, post_retire, replaced->upload_ready_serial});
            replaced->img = nullptr;
        }
        if (replaced->pending_img) {
            deferred_retire_images_.push_back(
                DeferredRetireImage{replaced->pending_img, post_retire, replaced->upload_ready_serial});
            replaced->pending_img = nullptr;
        }
        stats_.deferred_retire_pending = deferred_retire_images_.size();
        update_pending_reclaim_locked();
    }
}

void StreamedTextureManager::on_texture_request(uint64_t texture_ptr, const GameStreamLayout& layout, uint8_t cur_rank,
                                                uint8_t target_rank, uint64_t new_backing_gpu_va,
                                                bool is_downgrade_read) noexcept {
    if (!initialized_ || !texture_ptr)
        return;
    const uint64_t consumer_serial = is_downgrade_read ? ctx_.submitted_serial() : 0u;
    bool wake_shrink = false;
    std::vector<PendingSlotSync> cancel_slot_syncs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(texture_ptr);
        if (it == live_.end())
            return;
        StreamedEntry& e = *it->second;
        if (new_backing_gpu_va)
            e.backing_va = new_backing_gpu_va;

        if (is_downgrade_read) {
            wake_shrink = schedule_shrink_locked(e, target_rank, consumer_serial);
            record_entry_event_locked(e, "dgr", (uint32_t(cur_rank) << 8) | target_rank, e.pending_shrink_min_mip);
        } else {
            if (e.pending_shrink_min_mip != 0 && target_rank > 0) {
                const uint32_t req_min_mip = layout.min_mip_for_rank(target_rank);
                if (req_min_mip < e.pending_shrink_min_mip) {
                    const uint32_t prev = e.pending_shrink_min_mip;
                    e.pending_shrink_min_mip = 0;
                    pending_shrink_ptrs_.erase(texture_ptr);
                    ++stats_.evict_cancels;
                    record_entry_event_locked(e, "cncl", prev, target_rank);
                    // A prior image swap's slot sync may have been rejected by `target_matches` while this shrink
                    // changed `cur_safe`; resync any stranded slots now that the shrink is canceled.
                    enqueue_slot_syncs_for_entry_locked(e, cancel_slot_syncs, /*count_as_swap=*/false);
                    if (!cancel_slot_syncs.empty())
                        ++active_reclaim_finishes_;
                }
            }
            record_entry_event_locked(e, "req", (uint32_t(cur_rank) << 8) | target_rank, e.resident_mip_mask);
        }
    }
    if (!cancel_slot_syncs.empty()) {
        std::vector<Image*> no_retire, no_rel;
        std::vector<DetileBuffer> no_rec;
        std::vector<NewlyRetiredImage> no_new;
        finish_reclaim_unlocked(no_retire, no_rel, no_rec, cancel_slot_syncs, no_new, /*freed_staging=*/false,
                                /*wake_shrink=*/false);
    }
    if (wake_shrink)
        wake_shrink_worker();
}

void StreamedTextureManager::on_texture_residency(uint64_t texture_ptr, uint64_t old_gpu_va, uint64_t res_gpu_va,
                                                  uint8_t /*completed_rank*/, uint8_t /*cap_rank*/) noexcept {
    if (!initialized_ || !texture_ptr)
        return;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = live_.find(texture_ptr);
    if (it == live_.end())
        return;
    StreamedEntry& e = *it->second;
    (void)old_gpu_va;
    if (res_gpu_va) {
        e.backing_va = res_gpu_va;
        if (e.img)
            e.img->guest_va = res_gpu_va;
        if (e.pending_img)
            e.pending_img->guest_va = res_gpu_va;
    }
}

void StreamedTextureManager::on_texture_evict(uint64_t old_texture_ptr, uint64_t new_texture_ptr, uint8_t cur_rank,
                                              uint8_t target_rank, uint8_t /*post_completed_rank*/,
                                              uint8_t /*post_cap_rank*/, uint64_t post_backing_gpu_va,
                                              uint32_t expected_generation) noexcept {
    if (!initialized_ || !old_texture_ptr)
        return;

    if (new_texture_ptr == 0) {
        on_texture_detach_if_gen(old_texture_ptr, expected_generation);
        return;
    }

    // In grcTextureStreamer_EvictMips (0x1443c4d90):
    // - cur_rank == 0 && target_rank == 0 with live slot->texture early-returns without freeing backing.
    // - target_rank > 0 keeps ranks <= target_rank (shrink to smaller right-sized dense image).
    // - target_rank == 0 (cur_rank > 0) frees backing and replaces it with NULL.
    if (cur_rank == 0 && target_rank == 0)
        return;

    const uint64_t consumer_serial = ctx_.submitted_serial();
    bool wake_shrink = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(old_texture_ptr);
        if (it == live_.end())
            return;
        if (expected_generation != TextureRegistry::kAnyGeneration &&
            it->second->generation != uint64_t(expected_generation))
            return;
        StreamedEntry& e = *it->second;
        if (post_backing_gpu_va) {
            e.backing_va = post_backing_gpu_va;
            if (e.img)
                e.img->guest_va = post_backing_gpu_va;
            if (e.pending_img)
                e.pending_img->guest_va = post_backing_gpu_va;
        }

        wake_shrink = schedule_shrink_locked(e, target_rank, consumer_serial);
        record_entry_event_locked(e, "evct", (uint32_t(cur_rank) << 8) | target_rank, e.pending_shrink_min_mip);
    }
    if (wake_shrink)
        wake_shrink_worker();
}

void StreamedTextureManager::on_texture_detach(uint64_t texture_ptr) noexcept {
    on_texture_detach_if_gen(texture_ptr, TextureRegistry::kAnyGeneration);
}

void StreamedTextureManager::on_texture_detach_if_gen(uint64_t texture_ptr, uint32_t expected_generation) noexcept {
    if (!initialized_ || !texture_ptr)
        return;

    struct DetachSlot {
        uint32_t heap_index = 0;
        uint64_t alloc_gen = 0;
        uint64_t update_seq = 0;
        Image* old_img = nullptr;
        bool was_ever_written = false;
    };
    std::unique_ptr<StreamedEntry> dead;
    std::vector<DetachSlot> dead_slots;
    const uint64_t retire_consumer = ctx_.submitted_serial();
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(texture_ptr);
        if (it == live_.end())
            return;
        // Window-2 ABA guard: if another thread recreated `texture_ptr` at a newer generation after TextureRegistry
        // unlocked `mu_` and before `on_texture_evict` ran, do NOT detach the new live entry.
        if (expected_generation != TextureRegistry::kAnyGeneration &&
            it->second->generation != uint64_t(expected_generation))
            return;
        dead = std::move(it->second);
        live_.erase(it);
        pending_upgrade_ptrs_.erase(texture_ptr);
        pending_shrink_ptrs_.erase(texture_ptr);
        dirty_slot_sync_ptrs_.erase(texture_ptr);
        checking_history_.erase(texture_ptr);
        dead->partial_spans.clear();
        for (auto& ts : dead->tracked_slots) {
            Image* prev = ts.bound_img; // transfer slot's owning ref out for off-lock release
            ts.bound_img = nullptr;
            if (!ts.heap_index) {
                if (prev)
                    dead_slots.push_back(DetachSlot{0, 0, 0, prev, false});
                continue;
            }
            const bool ever_written = (ts.update_seq > 0) || (prev != nullptr);
            clear_auditor_detached_slot_locked(ts.heap_index, prev);
            dead_slots.push_back(DetachSlot{ts.heap_index, ts.alloc_gen, ++ts.update_seq, prev, ever_written});
        }
        dead->tracked_slots.clear();

        if (stats_.live_textures > 0)
            --stats_.live_textures;
        if (dead->img && stats_.populated_textures > 0)
            --stats_.populated_textures;
        stats_.live_game_resident_bytes -= std::min(stats_.live_game_resident_bytes, dead->resident_game_bytes);
    }

    if (!dead_slots.empty()) {
        std::vector<uint8_t> null_bytes;
        ctx_.encode_sampled_view_bytes(nullptr, nullptr, null_bytes);
        for (DetachSlot& ds : dead_slots) {
            if (ds.heap_index != 0) {
                bool already_null = !ds.was_ever_written;
                if (ds.was_ever_written) {
                    already_null = ctx_.rebind_streamed_heap_slot(ds.heap_index, ds.alloc_gen, ds.update_seq, nullptr,
                                                                  nullptr, ds.old_img, null_bytes, VK_NULL_HANDLE, 0u);
                }
                ctx_.descriptor_heaps().release_image(ds.heap_index, retire_consumer, already_null);
            }
            if (ds.old_img)
                ds.old_img->release();
        }
    }

    const uint64_t post_retire = ctx_.submitted_serial();
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (dead->img) {
            deferred_retire_images_.push_back(DeferredRetireImage{dead->img, post_retire, dead->upload_ready_serial});
            dead->img = nullptr;
        }
        if (dead->pending_img) {
            deferred_retire_images_.push_back(
                DeferredRetireImage{dead->pending_img, post_retire, dead->upload_ready_serial});
            dead->pending_img = nullptr;
        }
        stats_.deferred_retire_pending = deferred_retire_images_.size();
        update_pending_reclaim_locked();
    }
}

// ---------------------------------------------------------------------------
// Slot-70 Publish, Slot-62 Readback & Copy Routing
// ---------------------------------------------------------------------------

StreamedTextureManager::PublishedStreamedImage
StreamedTextureManager::resolve_for_publish(uint64_t texture_ptr, const D3D12ShaderResourceViewDesc& srv,
                                            uint32_t min_mip) noexcept {
    PublishedStreamedImage out{};
    stat_publish_calls_.fetch_add(1, std::memory_order_relaxed);
    if (!initialized_ || !texture_ptr) {
        stat_publish_null_.fetch_add(1, std::memory_order_relaxed);
        return out;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(texture_ptr);
        if (it == live_.end()) {
            stat_publish_null_.fetch_add(1, std::memory_order_relaxed);
            return out;
        }
        StreamedEntry& e = *it->second;
        out.live_entry = true;
        out.meta = e.meta;
        out.effective_srv = srv;
        out.entry_generation = e.generation;
        out.entry_instance_id = e.instance_id;
        out.ready_detile_serial = e.upload_ready_serial;

        // Shrunk 4KB_S cube: RAGE publishes MostDetailedMip=0 on a shrunk XG desc; remap into full-resource mip
        // numbering so `adapt_view_key_for_image` maps cleanly into any right-sized cube VkImage.
        if (is_shrunk_4kb_cube(e.layout.desc, min_mip) && min_mip < e.meta->mips) {
            out.effective_srv.tex.most_detailed_mip = min_mip;
            out.effective_srv.tex.mip_levels = e.meta->mips - min_mip;
        }

        const uint32_t pub_first = std::min(out.effective_srv.tex.most_detailed_mip, e.meta->mips);
        const uint32_t avail_mips = (e.meta->mips > pub_first) ? (e.meta->mips - pub_first) : 0u;
        const uint32_t pub_count = (out.effective_srv.tex.mip_levels == 0 || out.effective_srv.tex.mip_levels == ~0u)
                                       ? avail_mips
                                       : std::min(out.effective_srv.tex.mip_levels, avail_mips);
        const uint32_t pub_end = pub_first + pub_count;
        uint32_t pub_mask = 0;
        for (uint32_t m = pub_first; m < pub_end && m < 32u; ++m)
            pub_mask |= (1u << m);
        out.pub_mip_mask = pub_mask;

        Image* ref_img = (e.resident_mip_mask != 0) ? (e.img ? e.img : e.pending_img) : nullptr;
        if (ref_img && ref_img->try_retain()) {
            out.img = ref_img;
            out.populated = true;
        } else {
            // Live streamed entry with zero resident mips yet: keep `populated=false, img=nullptr` while setting
            // `live_entry=true` so Slot 70 still allocates a tracked deferred descriptor slot via
            // `publish_view_slot()`. Upload / copy completion rebinds that slot in place once mips arrive instead of
            // stranding the guest descriptor at hardcoded null index 0.
            out.needs_deferred_upgrade = true;
            stat_publish_null_.fetch_add(1, std::memory_order_relaxed);
            return out;
        }

        const uint32_t missing_mask = pub_mask & ~e.resident_mip_mask;
        if (missing_mask != 0) {
            const std::string hist = format_entry_history_locked(texture_ptr);
            DIAG(gpu_streamed_tex_publish_unresident,
                 "tex=%#" PRIx64
                 " first_mip=%u mip_levels=%u pub_mask=%#x completed=%#x resident=%#x evict=%#x missing=%#x hist=[%s]",
                 texture_ptr, pub_first, pub_count, pub_mask, e.completed_mip_mask, e.resident_mip_mask,
                 e.pending_evict_mask(), missing_mask, hist.c_str());
        }

        if (!e.img || (pub_mask & e.completed_mip_mask) != pub_mask)
            out.needs_deferred_upgrade = true;

        if (e.waiting_first_publish_sample && e.last_upload_finished_ns != 0) {
            const uint64_t now_ns = monotonic_ns();
            const double dt_ms =
                (now_ns >= e.last_upload_finished_ns) ? double(now_ns - e.last_upload_finished_ns) * 1e-6 : 0.0;
            e.waiting_first_publish_sample = false;
            ++stats_.fill_to_sampled_count;
            fill_to_sampled_sum_ms_ += dt_ms;
            if (dt_ms > stats_.fill_to_sampled_max_ms)
                stats_.fill_to_sampled_max_ms = dt_ms;
        }
    }

    return out;
}

uint32_t StreamedTextureManager::publish_view_slot(uint64_t texture_ptr, const PublishedStreamedImage& pub,
                                                   const ViewKey& full_key, uint64_t caller_rip,
                                                   uint64_t guest_dest_va) {
    (void)caller_rip;
    uint64_t expected_gen = pub.entry_generation;
    uint64_t expected_inst = pub.entry_instance_id;
    uint32_t fresh_idx = 0;
    uint64_t fresh_alloc_gen = 0;
    bool tried_reclaim = false;
    auto release_fresh_unused = [&]() {
        if (fresh_idx != 0) {
            ctx_.descriptor_heaps().release_image(fresh_idx, ctx_.submitted_serial(), /*already_gpu_null=*/true);
            fresh_idx = 0;
            fresh_alloc_gen = 0;
        }
    };
    auto find_tracked_slot = [&](StreamedEntry& e) -> StreamedEntry::TrackedViewSlot* {
        if (guest_dest_va != 0) {
            for (auto& ts : e.tracked_slots) {
                if (ts.guest_dest_va == guest_dest_va)
                    return &ts;
            }
            return nullptr;
        }
        for (auto& ts : e.tracked_slots) {
            if (ts.guest_dest_va == 0 && ts.full_key && *ts.full_key == full_key)
                return &ts;
        }
        return nullptr;
    };

    for (;;) {
        uint32_t existing_idx = 0;
        uint64_t existing_alloc_gen = 0;
        Image* snap_img = nullptr;
        uint32_t snap_full_mips = 0;
        uint32_t snap_completed_mask = 0;
        uint64_t snap_wait_serial = 0;
        bool need_fresh = false;
        bool need_reclaim = false;

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = live_.find(texture_ptr);
            if (it == live_.end() || (expected_gen != 0 && it->second->generation != expected_gen) ||
                (expected_inst != 0 && it->second->instance_id != expected_inst)) {
                release_fresh_unused();
                return 0;
            }
            StreamedEntry& e = *it->second;
            if (expected_gen == 0)
                expected_gen = e.generation;
            if (expected_inst == 0)
                expected_inst = e.instance_id;
            const uint32_t safe_completed_pre = e.completed_mip_mask & ~e.pending_evict_mask();
            if (!tried_reclaim && (!e.img || safe_completed_pre == 0) && has_pending_reclaim()) {
                tried_reclaim = true;
                need_reclaim = true;
            } else {
                const StreamedEntry::EffectiveBinding eff = e.effective_binding();
                const uint32_t safe_completed = e.completed_mip_mask & ~e.pending_evict_mask();
                const bool ready_now = e.img && ((pub.pub_mip_mask & safe_completed) == pub.pub_mip_mask);
                StreamedEntry::TrackedViewSlot* found = find_tracked_slot(e);
                if (found) {
                    const Image* want_img = eff.img;
                    const uint32_t want_mask = eff.mask;
                    const bool key_already_bound = (!want_img && !found->bound_img) ||
                                                   (found->bound_full_key && *found->bound_full_key == full_key);
                    if (found->bound_img == want_img && found->bound_completed_mask == want_mask && key_already_bound) {
                        if (!found->full_key || *found->full_key != full_key)
                            found->full_key = std::make_shared<ViewKey>(full_key);
                        found->target_mip_mask = pub.pub_mip_mask;
                        const bool prev_pending = found->pending_upgrade;
                        if (!ready_now) {
                            if (!found->pending_upgrade) {
                                found->pending_upgrade = true;
                                pending_upgrade_ptrs_.insert(texture_ptr);
                                update_pending_reclaim_locked();
                                ++stats_.deferred_slot_publishes;
                                record_entry_event_locked(e, "defp", found->heap_index, pub.pub_mip_mask);
                            }
                        } else {
                            found->pending_upgrade = false;
                        }
                        if (found->pending_upgrade != prev_pending)
                            sync_auditor_slot_commit_locked(e, found->heap_index, found->bound_img, found->bound_img);
                        existing_idx = found->heap_index;
                    } else {
                        existing_idx = found->heap_index;
                        existing_alloc_gen = found->alloc_gen;
                        snap_full_mips = e.meta->mips;
                        snap_completed_mask = want_mask;
                        if (eff.img && eff.img->try_retain()) {
                            snap_img = eff.img;
                            snap_wait_serial = eff.wait_serial;
                        }
                    }
                } else if (fresh_idx == 0) {
                    need_fresh = true;
                } else if (!eff.img) {
                    // No completed or in-flight image available: FreshOnly slot already holds null on GPU.
                    StreamedEntry::TrackedViewSlot slot{};
                    slot.heap_index = fresh_idx;
                    slot.alloc_gen = fresh_alloc_gen;
                    slot.guest_dest_va = guest_dest_va;
                    slot.full_key = std::make_shared<ViewKey>(full_key);
                    slot.target_mip_mask = pub.pub_mip_mask;
                    slot.bound_img = nullptr;
                    slot.bound_completed_mask = 0u;
                    slot.pending_upgrade = !ready_now;
                    e.tracked_slots.push_back(std::move(slot));
                    if (!ready_now) {
                        pending_upgrade_ptrs_.insert(texture_ptr);
                        update_pending_reclaim_locked();
                        ++stats_.deferred_slot_publishes;
                        record_entry_event_locked(e, "defp", fresh_idx, pub.pub_mip_mask);
                    }
                    const uint32_t committed_idx = fresh_idx;
                    fresh_idx = 0;
                    fresh_alloc_gen = 0;
                    return committed_idx;
                } else {
                    snap_full_mips = e.meta->mips;
                    snap_completed_mask = eff.mask;
                    if (eff.img->try_retain()) {
                        snap_img = eff.img;
                        snap_wait_serial = eff.wait_serial;
                    }
                }
            }
        }

        if (need_reclaim) {
            reclaim_completed();
            continue;
        }
        if (existing_idx != 0 && existing_alloc_gen == 0) {
            release_fresh_unused();
            return existing_idx;
        }
        if (need_fresh) {
            fresh_idx = ctx_.descriptor_heaps().add_image(nullptr, false, ctx_.completed_serial(), nullptr,
                                                          DescriptorHeapStore::Publish::FreshOnly, &fresh_alloc_gen);
            continue;
        }

        std::vector<uint8_t> encoded;
        std::string why;
        Image* encoded_img = nullptr;
        ImageView* encoded_view = nullptr;
        if (snap_img) {
            ViewKey rel_k{};
            if (adapt_view_key_for_image(full_key, *snap_img, snap_full_mips, snap_completed_mask, rel_k)) {
                encoded_view = ctx_.get_view(snap_img, rel_k, why);
                ctx_.encode_sampled_view_bytes(snap_img, &rel_k, encoded);
                encoded_img = snap_img;
            } else {
                ctx_.encode_sampled_view_bytes(nullptr, nullptr, encoded);
            }
        } else {
            ctx_.encode_sampled_view_bytes(nullptr, nullptr, encoded);
        }

        // Commit `rebind_streamed_heap_slot` and `ts.bound_img` / `tracked_slots` atomically under `mu_`
        // (lock order: mu_ -> stale_mutex_ -> heaps_.mutex_) so no second publisher can return a slot before its
        // rebind is in `pending_rebinds_`, a rejected/detached rebind always returns 0, and detach+recreate at the
        // same `texture_ptr` rejects via `expected_gen` / `expected_inst`.
        uint32_t committed_idx = 0;
        bool retry = false;
        Image* prev_to_release = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = live_.find(texture_ptr);
            if (it != live_.end() && it->second->generation == expected_gen &&
                it->second->instance_id == expected_inst) {
                StreamedEntry& e = *it->second;
                const StreamedEntry::EffectiveBinding cur_eff = e.effective_binding();
                const uint32_t cur_safe = e.completed_mip_mask & ~e.pending_evict_mask();
                const Image* cur_want_img = cur_eff.img;
                const uint32_t cur_want_mask = cur_eff.mask;
                const bool ready_now = e.img && ((pub.pub_mip_mask & cur_safe) == pub.pub_mip_mask);

                if (cur_want_img != snap_img || cur_want_mask != snap_completed_mask) {
                    retry = true;
                } else {
                    StreamedEntry::TrackedViewSlot* found = find_tracked_slot(e);
                    // Re-read the current detile wait serial under `mu_` after validating `cur_eff` so an
                    // ABA shrink->cancel->in-place detile while encoding off `mu_` never commits an older wait.
                    const uint64_t commit_wait =
                        encoded_img ? std::max(std::max(snap_wait_serial, cur_eff.wait_serial),
                                               encoded_img->streamed_detile_serial.load(std::memory_order_acquire))
                                    : 0u;
                    const VkSemaphore wait_sem = (encoded_img && commit_wait) ? detile_timeline_ : VK_NULL_HANDLE;
                    const uint64_t wait_val = commit_wait;
                    if (found) {
                        const uint32_t new_mask = encoded_img ? cur_want_mask : 0u;
                        if (!found->full_key || *found->full_key != full_key)
                            found->full_key = std::make_shared<ViewKey>(full_key);
                        found->target_mip_mask = pub.pub_mip_mask;
                        const bool same_key = (!encoded_img && !found->bound_img) ||
                                              (found->bound_full_key && *found->bound_full_key == full_key);
                        if (found->bound_img == encoded_img && found->bound_completed_mask == new_mask && same_key) {
                            committed_idx = found->heap_index;
                        } else {
                            // `found->bound_img` is an owning ref held by the slot (guaranteed alive); pass directly
                            // as `old_image` and transfer its ref out for off-lock release only if rebind succeeds.
                            const uint64_t next_seq = found->update_seq + 1u;
                            if (ctx_.rebind_streamed_heap_slot(found->heap_index, found->alloc_gen, next_seq,
                                                               encoded_img, encoded_view, found->bound_img,
                                                               std::move(encoded), wait_sem, wait_val)) {
                                if (encoded_img)
                                    encoded_img->retain();
                                prev_to_release = found->bound_img;
                                found->update_seq = next_seq;
                                found->bound_img = encoded_img;
                                found->bound_completed_mask = new_mask;
                                found->bound_full_key = encoded_img ? found->full_key : nullptr;
                                committed_idx = found->heap_index;
                            } else {
                                committed_idx = 0;
                            }
                        }
                        if (committed_idx != 0) {
                            if (!ready_now) {
                                if (!found->pending_upgrade) {
                                    found->pending_upgrade = true;
                                    pending_upgrade_ptrs_.insert(texture_ptr);
                                    update_pending_reclaim_locked();
                                    ++stats_.deferred_slot_publishes;
                                    record_entry_event_locked(e, "defp", found->heap_index, pub.pub_mip_mask);
                                }
                            } else {
                                found->pending_upgrade = false;
                            }
                            sync_auditor_slot_commit_locked(e, committed_idx, prev_to_release, encoded_img);
                        }
                    } else if (fresh_idx != 0) {
                        const uint32_t new_mask = encoded_img ? cur_want_mask : 0u;
                        bool ok = true;
                        uint64_t seq = 0;
                        if (encoded_img != nullptr) {
                            seq = 1u;
                            const bool detile_done = encoded_img->initialized.load(std::memory_order_acquire) &&
                                                     (commit_wait == 0u || e.completed_detile_serial >= commit_wait);
                            bool published_direct = false;
                            if (detile_done && !ctx_.descriptor_heaps().recycled(fresh_idx)) {
                                published_direct = ctx_.descriptor_heaps().write_fresh_image_bytes_if_matching(
                                    fresh_idx, fresh_alloc_gen, seq, encoded_view, encoded.data(), encoded.size());
                            }
                            if (!published_direct) {
                                ok = ctx_.rebind_streamed_heap_slot(fresh_idx, fresh_alloc_gen, seq, encoded_img,
                                                                    encoded_view, nullptr, std::move(encoded), wait_sem,
                                                                    wait_val);
                            }
                        }
                        if (ok) {
                            if (encoded_img)
                                encoded_img->retain();
                            auto key_sp = std::make_shared<ViewKey>(full_key);
                            StreamedEntry::TrackedViewSlot slot{};
                            slot.heap_index = fresh_idx;
                            slot.alloc_gen = fresh_alloc_gen;
                            slot.update_seq = seq;
                            slot.guest_dest_va = guest_dest_va;
                            slot.full_key = key_sp;
                            slot.bound_full_key = encoded_img ? key_sp : nullptr;
                            slot.target_mip_mask = pub.pub_mip_mask;
                            slot.bound_img = encoded_img;
                            slot.bound_completed_mask = new_mask;
                            slot.pending_upgrade = !ready_now;
                            e.tracked_slots.push_back(std::move(slot));
                            if (!ready_now) {
                                pending_upgrade_ptrs_.insert(texture_ptr);
                                update_pending_reclaim_locked();
                                ++stats_.deferred_slot_publishes;
                                record_entry_event_locked(e, "defp", fresh_idx, pub.pub_mip_mask);
                            }
                            committed_idx = fresh_idx;
                            fresh_idx = 0;
                            fresh_alloc_gen = 0;
                            if (encoded_img != nullptr)
                                sync_auditor_slot_commit_locked(e, committed_idx, nullptr, encoded_img);
                        }
                    } else {
                        retry = true;
                    }
                }
            }
        }

        if (snap_img)
            snap_img->release();
        if (prev_to_release)
            prev_to_release->release();
        if (retry)
            continue;
        release_fresh_unused();
        return committed_idx;
    }
}

Image* StreamedTextureManager::find_image_by_backing_va(uint64_t gpu_va, uint64_t bytes,
                                                        uint32_t& out_resident_mip_mask,
                                                        uint64_t& out_base_va) noexcept {
    out_resident_mip_mask = 0;
    out_base_va = 0;
    if (!initialized_ || !gpu_va)
        return nullptr;

    TextureRegistry::BackingMatch match{};
    if (!TextureRegistry::instance().find_backing_overlap(gpu_va, bytes, match))
        return nullptr;

    uint64_t ready_serial = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(match.texture_ptr);
        if (it == live_.end()) {
            char msg[240];
            std::snprintf(msg, sizeof msg,
                          "slot-62 readback overlapped registered streamed backing va=0x%" PRIx64 " (base=0x%" PRIx64
                          " tex=0x%" PRIx64 ") with no live StreamedTextureManager entry",
                          gpu_va, match.base_gpu_va, match.texture_ptr);
            stop_loudly(msg, 0);
        }
        ready_serial = it->second->upload_ready_serial;
    }

    if (ready_serial != 0) {
        wait_for_detile_serial(ready_serial);
        reclaim_completed();
    }

    Image* result = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(match.texture_ptr);
        if (it == live_.end() || !it->second->img) {
            char msg[240];
            std::snprintf(msg, sizeof msg,
                          "slot-62 readback overlapped registered streamed backing va=0x%" PRIx64 " (base=0x%" PRIx64
                          " tex=0x%" PRIx64 ") with no populated StreamedTextureManager image",
                          gpu_va, match.base_gpu_va, match.texture_ptr);
            stop_loudly(msg, 0);
        }
        StreamedEntry& e = *it->second;
        if (!e.img->try_retain()) {
            char msg[240];
            std::snprintf(msg, sizeof msg,
                          "slot-62 readback overlapped registered streamed backing va=0x%" PRIx64 " (tex=0x%" PRIx64
                          ") whose image refcount already reached zero",
                          gpu_va, match.texture_ptr);
            stop_loudly(msg, 0);
        }
        result = e.img;
        out_resident_mip_mask = e.resident_mip_mask;
        out_base_va = match.base_gpu_va;
    }
    stat_slot62_hits_.fetch_add(1, std::memory_order_relaxed);
    return result;
}

Image* StreamedTextureManager::lookup_copy_image(uint64_t gpu_va, uint64_t bytes, const D3D12ResourceDesc& guest_desc,
                                                 uint32_t& out_mip_offset, bool& out_shrunk_desc,
                                                 uint64_t caller_rip) noexcept {
    out_mip_offset = 0;
    out_shrunk_desc = false;
    if (!initialized_ || !gpu_va)
        return nullptr;

    TextureRegistry::BackingMatch match{};
    if (!TextureRegistry::instance().find_backing_overlap(gpu_va, bytes, match))
        return nullptr;

    // Never block recording threads on detile_timeline_: resolve the latest image (completed or in-flight) directly
    // and let on_translate_copy carry any detile_timeline_ wait onto the consumer queue submission.
    bool need_lazy_img = false;
    std::shared_ptr<const StreamedLayoutMeta> lazy_meta;
    uint64_t lazy_gen = 0;
    uint64_t lazy_evict_epoch = 0;
    uint64_t lazy_va = 0;
    Image* result = nullptr;

    auto resolve_copy_offsets = [&](StreamedEntry& e, Image* img) {
        if (guest_desc.mip_levels > 0 && guest_desc.mip_levels < e.meta->mips) {
            out_shrunk_desc = true;
            const uint32_t guest_first = e.meta->mips - guest_desc.mip_levels;
            if (guest_first < img->first_mip) {
                img->release();
                char msg[240];
                std::snprintf(msg, sizeof msg,
                              "texture copy shrunk desc first_mip=%u finer than streamed image first_mip=%u "
                              "(tex=0x%" PRIx64 ")",
                              guest_first, img->first_mip, match.texture_ptr);
                stop_loudly(msg, caller_rip);
            }
            out_mip_offset = guest_first - img->first_mip;
        } else if (img->first_mip > 0) {
            img->release();
            char msg[240];
            std::snprintf(msg, sizeof msg,
                          "texture copy with full desc targeted right-sized streamed image first_mip=%u "
                          "(tex=0x%" PRIx64 ")",
                          img->first_mip, match.texture_ptr);
            stop_loudly(msg, caller_rip);
        }
    };

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(match.texture_ptr);
        if (it == live_.end()) {
            char msg[256];
            std::snprintf(msg, sizeof msg,
                          "texture copy targeted registered streamed backing va=0x%" PRIx64 " (base=0x%" PRIx64
                          " tex=0x%" PRIx64 ") with no live StreamedTextureManager entry",
                          gpu_va, match.base_gpu_va, match.texture_ptr);
            stop_loudly(msg, caller_rip);
        }
        StreamedEntry& e = *it->second;
        Image* cur = e.latest_image();
        if (cur && cur->try_retain()) {
            result = cur;
            resolve_copy_offsets(e, result);
            return result;
        }
        need_lazy_img = true;
        lazy_meta = e.meta;
        lazy_gen = e.generation;
        lazy_evict_epoch = e.evict_epoch;
        lazy_va = e.backing_va ? e.backing_va : match.base_gpu_va;
        ++e.inflight_create_count;
    }

    // Lazily allocate a full-size dense image for an unpopulated streamed copy destination (keeps resident_mip_mask==0
    // so resolve_for_publish remains unpopulated until the copy completes on the GPU; Recording::first_use transitions
    // its layout UNDEFINED -> GENERAL on the consumer queue without touching detile_queue_ or flush_mu_).
    Image* lazy_created = nullptr;
    if (need_lazy_img && lazy_meta)
        lazy_created = create_right_sized_image_unlocked(match.texture_ptr, *lazy_meta, lazy_va, 0u, caller_rip);

    Image* discard_lazy = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = live_.find(match.texture_ptr);
        if (it == live_.end()) {
            if (lazy_created) {
                note_image_created_locked(lazy_created);
                discard_lazy = lazy_created;
            }
        } else {
            StreamedEntry& e = *it->second;
            if (e.generation == lazy_gen && e.inflight_create_count > 0)
                --e.inflight_create_count;
            if (lazy_created) {
                note_image_created_locked(lazy_created);
                if (!e.img && !e.pending_img && e.generation == lazy_gen && e.evict_epoch == lazy_evict_epoch) {
                    e.img = lazy_created;
                    ++stats_.populated_textures;
                } else {
                    discard_lazy = lazy_created;
                }
            }
            Image* cur = e.latest_image();
            if (!cur || !cur->try_retain()) {
                // If a concurrent rank-0 eviction discarded our lazy image, return nullptr cleanly instead of
                // resurrecting an evicted entry.
                if (e.evict_epoch != lazy_evict_epoch) {
                    result = nullptr;
                } else {
                    char msg[240];
                    std::snprintf(msg, sizeof msg,
                                  "texture copy targeted streamed texture tex=0x%" PRIx64 " with no live image",
                                  match.texture_ptr);
                    stop_loudly(msg, caller_rip);
                }
            } else {
                result = cur;
                resolve_copy_offsets(e, result);
            }
        }
    }
    if (discard_lazy) {
        std::vector<Image*> one{discard_lazy};
        release_retired_batch_unlocked(one);
    }
    return result;
}

void StreamedTextureManager::complete_guest_copy_write(Image* dst_img, uint64_t dst_texture_ptr,
                                                       uint64_t entry_generation, uint32_t eff_mask,
                                                       uint32_t first_layer, uint32_t layer_count) noexcept {
    if (!dst_img || eff_mask == 0)
        return;
    std::vector<Image*> retire_releases;
    std::vector<Image*> release_refs;
    std::vector<DetileBuffer> recycle_bufs;
    std::vector<PendingSlotSync> slot_syncs;
    std::vector<NewlyRetiredImage> newly_retired;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Step 1: Always update the concrete retained Image*'s per-generation residency (even if the live entry has
        // since swapped or detached), so a later recording holding this same concrete Image* sees what the GPU wrote.
        const uint32_t img_layers = std::max(1u, dst_img->layers);
        if (img_layers > 1) {
            if (dst_img->streamed_slice_mip_mask.size() < img_layers)
                dst_img->streamed_slice_mip_mask.assign(img_layers, 0u);
            const uint32_t end_l = std::min<uint32_t>(first_layer + layer_count, img_layers);
            for (uint32_t l = first_layer; l < end_l; ++l)
                dst_img->streamed_slice_mip_mask[l] |= eff_mask;
            uint32_t all_l = ~0u;
            for (uint32_t sm : dst_img->streamed_slice_mip_mask)
                all_l &= sm;
            dst_img->streamed_resident_mip_mask |= all_l;
        } else {
            dst_img->streamed_resident_mip_mask |= eff_mask;
        }

        // Step 2: Gate live entry residency & descriptor slot updates on matching live entry + generation + current
        // image (never pollute a newer replacement generation with a write into an older swapped-out Image*).
        if (!initialized_ || entry_generation == 0)
            return;
        auto it = live_.find(dst_texture_ptr);
        if (it == live_.end() || it->second->generation != entry_generation)
            return;
        StreamedEntry& de = *it->second;
        const bool matches_live = (de.img == dst_img);
        const bool matches_pending = (de.pending_img == dst_img);
        if (!matches_live && !matches_pending)
            return;
        // If `dst_img` is an outgoing `de.img` while a shrink or smaller replacement is already accepted/pending,
        // dropped finer mips written only to the outgoing image MUST NOT pollute `post_shrink_written_mask` or
        // `resident_mip_mask` (they will not exist on the incoming replacement!).
        uint32_t carried_mask = eff_mask;
        if (!matches_pending) {
            uint32_t floor_mip = std::max(de.inflight_shrink_min_mip, de.outgoing_shrink_floor_mip);
            if (de.pending_img)
                floor_mip = std::max(floor_mip, de.pending_img->first_mip);
            if (floor_mip > 0)
                carried_mask &= mips_from_min_mip(floor_mip, de.meta->mips);
        }
        uint32_t new_res = de.resident_mip_mask;
        if (!de.per_slice_resident_mask.empty()) {
            const uint32_t end_l =
                std::min<uint32_t>(first_layer + layer_count, uint32_t(de.per_slice_resident_mask.size()));
            for (uint32_t l = first_layer; l < end_l; ++l) {
                de.per_slice_resident_mask[l] |= carried_mask;
                if (l < de.post_shrink_per_slice_written_mask.size())
                    de.post_shrink_per_slice_written_mask[l] |= carried_mask;
                if (matches_live)
                    de.per_slice_completed_mask[l] |= eff_mask;
            }
            uint32_t all_layers = ~0u;
            for (uint32_t sm : de.per_slice_resident_mask)
                all_layers &= sm;
            new_res |= all_layers;
            if (matches_live) {
                uint32_t all_comp = ~0u;
                for (uint32_t sm : de.per_slice_completed_mask)
                    all_comp &= sm;
                de.completed_mip_mask |= all_comp;
            } else {
                de.copy_completed_pending_mask |= (eff_mask & all_layers);
            }
        } else {
            new_res |= carried_mask;
            de.post_shrink_written_mask |= carried_mask;
            if (matches_live)
                de.completed_mip_mask |= eff_mask;
            else
                de.copy_completed_pending_mask |= eff_mask;
        }
        set_entry_resident_mask_locked(de, new_res);
        record_entry_event_locked(de, "cpy", eff_mask, de.resident_mip_mask);
        if (matches_live) {
            enqueue_slot_syncs_for_entry_locked(de, slot_syncs, /*count_as_swap=*/false);
            if (!slot_syncs.empty())
                ++active_reclaim_finishes_;
        }
    }
    if (!slot_syncs.empty()) {
        finish_reclaim_unlocked(retire_releases, release_refs, recycle_bufs, slot_syncs, newly_retired, false, false);
    }
}

StreamedTextureManager::CopyTranslateResult StreamedTextureManager::on_translate_copy(const StreamedCopyOp& op) {
    CopyTranslateResult res{};
    if (!initialized_)
        return res;

    const bool has_src_streamed =
        (op.dir == StreamedCopyOp::Dir::StreamedToStreamed || op.dir == StreamedCopyOp::Dir::StreamedToOther);
    const bool has_dst_streamed =
        (op.dir == StreamedCopyOp::Dir::CpuToStreamed || op.dir == StreamedCopyOp::Dir::StreamedToStreamed ||
         op.dir == StreamedCopyOp::Dir::OtherToStreamed);

    // Never acquires flush_mu_ and never blocks on detile_timeline_: returns GPU wait + GPU-completion callback.
    uint64_t wait_serial = 0;
    std::vector<PendingSlotSync> cancel_slot_syncs;
    {
        std::lock_guard<std::mutex> lk(mu_);
        switch (op.dir) {
        case StreamedCopyOp::Dir::CpuToStreamed:
            ++stats_.copy_cpu_to_streamed;
            break;
        case StreamedCopyOp::Dir::StreamedToStreamed:
            ++stats_.copy_streamed_to_streamed;
            break;
        case StreamedCopyOp::Dir::StreamedToOther:
            ++stats_.copy_streamed_to_other;
            break;
        case StreamedCopyOp::Dir::OtherToStreamed:
            ++stats_.copy_other_to_streamed;
            break;
        }
        if (op.whole_resource)
            ++stats_.copy_whole_resource;
        else
            ++stats_.copy_region;
        if (op.is_boxed)
            ++stats_.copy_boxed;
        else
            ++stats_.copy_full_mip;
        if (op.dst_shrunk_desc || op.src_shrunk_desc)
            ++stats_.copy_shrunk_desc;

        uint32_t src_resident_mask = ~0u;
        if (has_src_streamed) {
            auto sit = live_.find(op.src_texture_ptr);
            Image* src_img = op.src_img ? op.src_img : (sit != live_.end() ? sit->second->latest_image() : nullptr);
            if (!src_img) {
                char msg[240];
                std::snprintf(msg, sizeof msg,
                              "translated copy read streamed tex=0x%" PRIx64
                              " with no live StreamedTextureManager entry",
                              op.src_texture_ptr);
                stop_loudly(msg, op.caller_rip);
            }
            wait_serial = std::max(wait_serial, src_img->streamed_detile_serial.load(std::memory_order_acquire));
            // Check per-generation residency directly on the concrete list-captured `src_img` (plus any earlier writes
            // to `src_img` in this same Recording), NOT the current entry's mask — so an intervening swap neither
            // rejects valid data on an older generation nor accepts absent data that only exists on a newer one.
            if (op.whole_resource) {
                if (op.src_shrunk_desc) {
                    stop_loudly("translated whole-resource copy from shrunk-descriptor streamed texture is unhandled",
                                op.caller_rip);
                }
                if (src_img->layers > 1) {
                    // Union global and recording-local masks PER LAYER before intersecting across layers, so a mip
                    // already resident on layer 0 and locally written to layer 1 is recognized as resident across all
                    // layers.
                    uint32_t all_layers = ~0u;
                    for (uint32_t l = 0; l < src_img->layers; ++l) {
                        const uint32_t gmask =
                            (!src_img->streamed_slice_mip_mask.empty() && l < src_img->streamed_slice_mip_mask.size())
                                ? src_img->streamed_slice_mip_mask[l]
                                : src_img->streamed_resident_mip_mask;
                        const uint32_t lmask = (l < op.src_local_slice_written_mask.size())
                                                   ? op.src_local_slice_written_mask[l]
                                                   : op.src_local_written_mask;
                        all_layers &= (gmask | lmask);
                        if (all_layers == 0)
                            break;
                    }
                    src_resident_mask = all_layers;
                } else {
                    src_resident_mask = src_img->streamed_resident_mip_mask | op.src_local_written_mask;
                }
                if (src_resident_mask == 0) {
                    ++stats_.copy_src_mip_absent;
                    char msg[240];
                    std::snprintf(msg, sizeof msg,
                                  "translated whole-resource copy read streamed tex=0x%" PRIx64
                                  " with zero resident mips",
                                  op.src_texture_ptr);
                    stop_loudly(msg, op.caller_rip);
                }
                ++stats_.copy_src_mip_present;
            } else {
                const uint32_t full_src_mip = op.src_mip + src_img->first_mip;
                const uint32_t bit = (full_src_mip < 32u) ? (1u << full_src_mip) : 0u;
                uint32_t rmask = src_img->streamed_resident_mip_mask;
                if (!src_img->streamed_slice_mip_mask.empty() && op.src_layer < src_img->streamed_slice_mip_mask.size())
                    rmask = src_img->streamed_slice_mip_mask[op.src_layer];
                rmask |= op.src_local_written_mask;
                if (bit == 0 || (rmask & bit) == 0) {
                    ++stats_.copy_src_mip_absent;
                    char msg[240];
                    std::snprintf(msg, sizeof msg,
                                  "translated copy read unresident mip=%u layer=%u of streamed tex=0x%" PRIx64
                                  " (resident=%#x)",
                                  full_src_mip, op.src_layer, op.src_texture_ptr, rmask);
                    stop_loudly(msg, op.caller_rip);
                }
                ++stats_.copy_src_mip_present;
                src_resident_mask = bit;
            }
            res.effective_mip_mask = src_resident_mask >> src_img->first_mip;
        }

        if (has_dst_streamed) {
            if (op.is_boxed) {
                char msg[240];
                std::snprintf(msg, sizeof msg,
                              "translated boxed write into streamed tex=0x%" PRIx64
                              " mip=%u layer=%u is unhandled (would mis-mark whole mip resident)",
                              op.dst_texture_ptr, op.dst_mip, op.dst_layer);
                stop_loudly(msg, op.caller_rip);
            }
            if (op.whole_resource && op.dst_shrunk_desc) {
                stop_loudly("translated whole-resource copy into shrunk-descriptor streamed texture is unhandled",
                            op.caller_rip);
            }
            auto dit = live_.find(op.dst_texture_ptr);
            Image* dst_img = op.dst_img ? op.dst_img : (dit != live_.end() ? dit->second->latest_image() : nullptr);
            if (!dst_img) {
                char msg[240];
                std::snprintf(msg, sizeof msg,
                              "translated copy wrote streamed tex=0x%" PRIx64
                              " with no live StreamedTextureManager entry",
                              op.dst_texture_ptr);
                stop_loudly(msg, op.caller_rip);
            }
            wait_serial = std::max(wait_serial, dst_img->streamed_detile_serial.load(std::memory_order_acquire));
            wait_serial = std::max(wait_serial, dst_img->streamed_detile_read_serial.load(std::memory_order_acquire));
            // Derive destination mip and layer bounds directly from the concrete captured `dst_img` (NOT from the
            // current live entry, which may have been detached and recreated with a different layer/mip layout before
            // translation!).
            const uint32_t img_full_mips = dst_img->first_mip + dst_img->mips;
            const uint32_t img_layers = std::max(1u, dst_img->layers);
            const uint32_t img_mip_mask = mips_from_min_mip(dst_img->first_mip, img_full_mips);
            uint32_t eff_mask = 0;
            uint32_t fl = 0;
            uint32_t lc = img_layers;
            if (op.whole_resource) {
                eff_mask = img_mip_mask & src_resident_mask;
            } else {
                const uint32_t full_dst_mip = op.dst_mip + dst_img->first_mip;
                eff_mask = (op.dst_mip < dst_img->mips && full_dst_mip < 32u) ? (1u << full_dst_mip) : 0u;
                fl = std::min(op.dst_layer, img_layers - 1u);
                lc = 1u;
            }
            res.effective_mip_mask = eff_mask >> dst_img->first_mip;
            res.written_full_mip_mask = eff_mask;
            res.written_first_layer = fl;
            res.written_layer_count = lc;

            if (eff_mask != 0) {
                uint64_t dst_gen = 0;
                if (dit != live_.end()) {
                    StreamedEntry& de = *dit->second;
                    const bool target_is_current = (dst_img == de.img || dst_img == de.pending_img);
                    if (target_is_current) {
                        dst_gen = de.generation;
                        if (de.pending_shrink_min_mip != 0) {
                            de.pending_shrink_min_mip = 0;
                            pending_shrink_ptrs_.erase(op.dst_texture_ptr);
                            enqueue_slot_syncs_for_entry_locked(de, cancel_slot_syncs, /*count_as_swap=*/false);
                            if (!cancel_slot_syncs.empty())
                                ++active_reclaim_finishes_;
                        }
                    }
                }
                const uint64_t dst_tex = op.dst_texture_ptr;
                // Retain the concrete `dst_img` so pre-fence completion ALWAYS publishes its concrete residency even
                // if the live entry swaps or detaches before GPU completion (live entry update remains
                // generation-gated).
                dst_img->retain();
                auto dst_ref = std::shared_ptr<Image>(dst_img, [](Image* p) {
                    if (p)
                        p->release();
                });
                res.on_complete = [this, dst_ref = std::move(dst_ref), dst_tex, dst_gen, eff_mask, fl, lc]() {
                    complete_guest_copy_write(dst_ref.get(), dst_tex, dst_gen, eff_mask, fl, lc);
                };
            }
        }
    }

    if (!cancel_slot_syncs.empty()) {
        std::vector<Image*> no_retire, no_rel;
        std::vector<DetileBuffer> no_rec;
        std::vector<NewlyRetiredImage> no_new;
        finish_reclaim_unlocked(no_retire, no_rel, no_rec, cancel_slot_syncs, no_new, /*freed_staging=*/false,
                                /*wake_shrink=*/false);
    }

    if (wait_serial != 0 && detile_timeline_ != VK_NULL_HANDLE) {
        res.wait_semaphore = detile_timeline_;
        res.wait_value = wait_serial;
    }
    return res;
}

// ---------------------------------------------------------------------------
// Stats & Stop-Report Summary
// ---------------------------------------------------------------------------

StreamedTextureManagerStats StreamedTextureManager::stats() const {
    StreamedTextureManagerStats s{};
    uint64_t t0 = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        s = stats_;
        t0 = init_ns_;
        if (s.fill_to_sampled_count > 0)
            s.fill_to_sampled_mean_ms = fill_to_sampled_sum_ms_ / double(s.fill_to_sampled_count);
    }
    s.publish_calls = stat_publish_calls_.load(std::memory_order_relaxed);
    s.publish_null_unpopulated = stat_publish_null_.load(std::memory_order_relaxed);
    s.slot62_readback_hits = stat_slot62_hits_.load(std::memory_order_relaxed);
    s.images_destroyed = stat_images_destroyed_.load(std::memory_order_relaxed);
    s.live_image_vram_bytes =
        uint64_t(std::max<int64_t>(0, stat_live_image_vram_bytes_.load(std::memory_order_relaxed)));
    s.peak_image_vram_bytes = stat_peak_image_vram_bytes_.load(std::memory_order_relaxed);
    s.direct_dedicated_frees = stat_direct_ded_frees_.load(std::memory_order_relaxed);
    s.direct_dedicated_bytes = uint64_t(std::max<int64_t>(0, stat_direct_ded_bytes_.load(std::memory_order_relaxed)));

    const uint64_t now = monotonic_ns();
    const double elapsed_s = (t0 != 0 && now > t0) ? std::max(1e-6, double(now - t0) * 1e-9) : 1.0;
    s.create_rate_per_sec = double(s.images_created) / elapsed_s;
    s.destroy_rate_per_sec = double(s.images_destroyed) / elapsed_s;

    const ImageReaper& reaper = ctx_.image_reaper();
    if (reaper.max_slice_count() > s.max_destroy_batch_count)
        s.max_destroy_batch_count = reaper.max_slice_count();
    if (reaper.max_slice_ms() > s.max_destroy_batch_ms)
        s.max_destroy_batch_ms = reaper.max_slice_ms();

    const memory::ImageHeap::Stats ih_all = ctx_.gpu_memory().images().stats();
    const auto& ih = ih_all.by_class[size_t(memory::MemClass::Streamed)];
    s.heap_used_bytes = ih.used_bytes + s.direct_dedicated_bytes;
    s.heap_block_bytes = ih.block_bytes + s.direct_dedicated_bytes;
    s.heap_slack_bytes = ih.partial_slack_bytes + ih.empty_block_bytes;
    s.heap_blocks = ih.blocks;
    const uint64_t live_direct_ded = (s.direct_dedicated_allocs > s.direct_dedicated_frees)
                                         ? (s.direct_dedicated_allocs - s.direct_dedicated_frees)
                                         : 0u;
    s.heap_dedicated_blocks = ih.dedicated_blocks + live_direct_ded;
    s.heap_vk_allocs = ih.vk_allocs + s.direct_dedicated_allocs;
    s.heap_vk_frees = ih.vk_frees + s.direct_dedicated_frees;
    return s;
}

std::string StreamedTextureManager::format_stop_summary() const {
    const StreamedTextureManagerStats s = stats();
    char buf[1280];
    std::snprintf(
        buf, sizeof(buf),
        "streamed_textures: live=%" PRIu64 " (pop=%" PRIu64 " peak=%" PRIu64
        ") game_res=%.1fMiB img=%.1fMiB (peak %.1fMiB) heap=%.1f/%.1fMiB (slack=%.1fMiB blks=%" PRIu64 " ded=%" PRIu64
        " vk_a/f=%" PRIu64 "/%" PRIu64 ") create=%" PRIu64 " (%.1f/s max=%" PRIu64 "/%.2fms) destroy=%" PRIu64
        " (%.1f/s max=%" PRIu64 "/%.2fms) swaps(up=%" PRIu64 " down=%" PRIu64 " full=%" PRIu64 " cancel=%" PRIu64
        " copies=%" PRIu64 ") staged=%.1fMiB (bp_waits=%" PRIu64 ") detiled=%.1fMiB (subs=%" PRIu64 " batches=%" PRIu64
        ") skipped_redundant=%" PRIu64 " (%.1fMiB) dead_reads=%" PRIu64 " (det=%" PRIu64 " rep=%" PRIu64
        ") publish=%" PRIu64 " (null=%" PRIu64 " def=%" PRIu64 "/%" PRIu64 " swap=%" PRIu64
        ") fill_to_sampled=%.2fms (max %.2fms n=%" PRIu64 ") slot62=%" PRIu64 " copies(c2s=%" PRIu64 " s2s=%" PRIu64
        " s2o=%" PRIu64 " o2s=%" PRIu64 " whole=%" PRIu64 " reg=%" PRIu64 " box=%" PRIu64 " full=%" PRIu64
        " shrunk=%" PRIu64 " src_ok=%" PRIu64 " src_miss=%" PRIu64 ")",
        s.live_textures, s.populated_textures, s.peak_live_textures,
        double(s.live_game_resident_bytes) / double(1ull << 20), double(s.live_image_vram_bytes) / double(1ull << 20),
        double(s.peak_image_vram_bytes) / double(1ull << 20), double(s.heap_used_bytes) / double(1ull << 20),
        double(s.heap_block_bytes) / double(1ull << 20), double(s.heap_slack_bytes) / double(1ull << 20), s.heap_blocks,
        s.heap_dedicated_blocks, s.heap_vk_allocs, s.heap_vk_frees, s.images_created, s.create_rate_per_sec,
        s.max_create_batch_count, s.max_create_batch_ms, s.images_destroyed, s.destroy_rate_per_sec,
        s.max_destroy_batch_count, s.max_destroy_batch_ms, s.rank_up_swaps, s.rank_down_swaps, s.evict_full_clears,
        s.evict_cancels, s.retained_mip_copies, double(s.staging_bytes_acquired) / double(1ull << 20),
        s.staging_backpressure_waits, double(s.detiled_bytes) / double(1ull << 20), s.detiled_subresources,
        s.upload_batches, s.skipped_redundant_reqs, double(s.skipped_redundant_bytes) / double(1ull << 20),
        s.skipped_dead_reqs, s.skipped_dead_detached, s.skipped_dead_replaced, s.publish_calls,
        s.publish_null_unpopulated, s.deferred_slot_publishes, s.deferred_slot_upgrades, s.slot_image_swaps,
        s.fill_to_sampled_mean_ms, s.fill_to_sampled_max_ms, s.fill_to_sampled_count, s.slot62_readback_hits,
        s.copy_cpu_to_streamed, s.copy_streamed_to_streamed, s.copy_streamed_to_other, s.copy_other_to_streamed,
        s.copy_whole_resource, s.copy_region, s.copy_boxed, s.copy_full_mip, s.copy_shrunk_desc, s.copy_src_mip_present,
        s.copy_src_mip_absent);
    return std::string(buf);
}

} // namespace host::gfx::textures
