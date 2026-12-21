// Dynamic VK_EXT_memory_budget steering, live VRAM headroom watch, and OOM recovery ladder.

#include "diag/diag.h"
#include "gfx/memory/game_budgets.h"
#include "gfx/memory/host_memory_line.h"
#include "gfx/memory/memory_fit.h"
#include "gfx/memory/gpu_memory_internal.h"
#include "gfx/memory/unmap_ranges.h"
#include "mem/xmem.h"
#include "os/self.h"
#include "os/thread.h"

namespace host::gfx::memory {

bool GpuMemory::Impl::vram_budget_thresholds(uint64_t& trigger_bytes, uint64_t& target_bytes,
                                             const CardMemory::HeapSample* heap_override) const {
    if (opt.vram_budget_bytes == 0)
        return false;
    if (opt.vram_budget_bytes != kLiveVramBudget) {
        trigger_bytes = target_bytes = opt.vram_budget_bytes;
        return true;
    }
    const CardMemory::HeapSample s = heap_override ? *heap_override : card.device_heap();
    if (!s.valid) {
        if (device_local_heap == UINT32_MAX)
            return false;
        const uint64_t heap = mem_props.memoryHeaps[device_local_heap].size;
        const uint64_t reserve = std::max<uint64_t>(heap / 4, 2ull << 30);
        const uint64_t cap = heap > reserve + (1ull << 30) ? heap - reserve : std::max<uint64_t>(heap / 2, block_bytes);
        trigger_bytes = target_bytes = cap;
        return true;
    }
    const uint64_t effective_usage = std::max(s.usage, card.card_bytes());
    // The arena's blocks on the card: its system-memory fallback blocks are not in the driver's usage.
    const uint64_t arena_bytes = ArenaHeap::card_block_bytes(arena_heap.stats());
    const uint64_t other_bytes = effective_usage > arena_bytes ? effective_usage - arena_bytes : 0;
    const uint64_t trig_headroom = std::min<uint64_t>(kHeadroomTrigger, s.budget / 8);
    const uint64_t targ_headroom = std::min<uint64_t>(kHeadroomTarget, s.budget / 4);
    trigger_bytes = s.budget > other_bytes + trig_headroom ? s.budget - other_bytes - trig_headroom : 0;
    target_bytes = s.budget > other_bytes + targ_headroom ? s.budget - other_bytes - targ_headroom : 0;
    return true;
}

void GpuMemory::Impl::watch_card_locked(StateLock& lk, const CardMemory::Ledger* pre_ledger,
                                        const CardMemory::Ledger* post_ledger, bool already_released_empty,
                                        uint64_t pre_release_free_seq, bool already_trimmed_pressure) {
    if (post_ledger && post_ledger->free_enqueued_seq > pre_release_free_seq)
        arm_post_trim_deferral_locked(post_ledger->free_enqueued_seq, card.clock_now_ns());

    // Never hold `state_mu` across `release_empty()` (which may hit `vkFreeMemory` behind `driver_alloc_mu_` and
    // stall `gfx_submit`): unlock `lk`, release empty slabs, relock `lk`, arm post-trim deferral if any slabs were
    // freed, and restart the full pressure + live-budget evaluation from current mode and fresh ledger/sample.
    auto release_empty_unlocked = [&]() HOST_REQUIRES(state_mu) -> bool {
        const uint64_t seq_before = card.free_enqueued_seq();
        lk.unlock_for(state_mu);
        images.release_empty();
        arena_heap.release_empty();
        lk.lock_for(state_mu);
        already_released_empty = true;
        const uint64_t seq_after = card.free_enqueued_seq();
        if (seq_after > seq_before) {
            arm_post_trim_deferral_locked(seq_after, card.clock_now_ns());
            return true;
        }
        return false;
    };

    bool released_for_pressure = false;
    for (;;) {
        card_budget_deficit = 0;
        if (opt.vram_budget_bytes != kLiveVramBudget) {
            card_budget_pressure = false;
            card_budget_pressure_hint.store(false, std::memory_order_release);
            return;
        }
        CardMemory::Ledger l = pre_ledger ? *pre_ledger : card.ledger();
        CardMemory::HeapSample h = l.heap;
        if (!h.valid) {
            card_budget_pressure = false;
            card_budget_pressure_hint.store(false, std::memory_order_release);
            return;
        }
        uint64_t trig_headroom = std::min<uint64_t>(kHeadroomTrigger, h.budget / 8);
        uint64_t targ_headroom = std::min<uint64_t>(kHeadroomTarget, h.budget / 4);
        uint64_t effective_usage = std::max(h.usage, l.card_bytes);
        // Paged out, or with GpuMemory Options::amdgpu_steer the kernel's eviction count and GTT short (steer_short).
        uint64_t paged = l.steer_short();
        if (!card_budget_pressure) {
            if (effective_usage + trig_headroom > h.budget || paged > 0) {
                card_budget_pressure = true;
                pressure_seen_gen = 0;
                trim_seen_gen = 0;
            }
        } else if (effective_usage + targ_headroom <= h.budget && paged == 0) {
            card_budget_pressure = false;
            if (released_for_pressure) {
                card_budget_deficit = 1;
                uint64_t trigger_now = 0, target_now = 0;
                vram_budget_thresholds(trigger_now, target_now, &h);
                pressure_seen_gen = freeable_now();
                pressure_seen_target = target_now;
                pressure_deficit = card_budget_deficit;
            }
        }
        uint64_t trigger_now = 0, target_now = 0;
        vram_budget_thresholds(trigger_now, target_now, &h);
        if (card_budget_pressure && freeable_now() == pressure_seen_gen && target_now >= pressure_seen_target) {
            ++st.budget_pressure_flushes;
            ++st.budget_pressure_skipped;
            card_budget_deficit = pressure_deficit;
        } else if (card_budget_pressure) {
            if (!already_released_empty) {
                ++st.budget_pressure_flushes;
                if (effective_usage > h.budget || paged > 0) {
                    (void)release_empty_unlocked();
                    released_for_pressure = true;
                    pre_ledger = nullptr;
                    post_ledger = nullptr;
                    continue; // restart from current budget mode & fresh post-unlock ledger
                }
                if (!already_trimmed_pressure) {
                    // Steady tight-headroom pressure (not over budget, zero driver paging): keep <= 8 MiB of compact
                    // warm Streamed reserve so recording threads avoid synchronous vkAllocateMemory thrash while
                    // non-streamed and excess empty slabs still return immediately.
                    const uint64_t seq_before = card.free_enqueued_seq();
                    lk.unlock_for(state_mu);
                    if (images.has_empty_blocks())
                        images.trim_pressure_reserve();
                    arena_heap.release_empty();
                    lk.lock_for(state_mu);
                    already_trimmed_pressure = true;
                    const uint64_t seq_after = card.free_enqueued_seq();
                    if (seq_after > seq_before) {
                        arm_post_trim_deferral_locked(seq_after, card.clock_now_ns());
                        released_for_pressure = true;
                        pre_ledger = nullptr;
                        post_ledger = nullptr;
                        continue; // restart from current budget mode & fresh post-unlock ledger
                    }
                }
                released_for_pressure = true;
            }
            if (!released_for_pressure)
                ++st.budget_pressure_flushes;
            if (post_ledger) {
                l = *post_ledger;
                h = l.heap;
                if (!h.valid) {
                    card_budget_pressure = false;
                    card_budget_pressure_hint.store(false, std::memory_order_release);
                    return;
                }
                trig_headroom = std::min<uint64_t>(kHeadroomTrigger, h.budget / 8);
                targ_headroom = std::min<uint64_t>(kHeadroomTarget, h.budget / 4);
                effective_usage = std::max(h.usage, l.card_bytes);
                paged = l.steer_short();
                vram_budget_thresholds(trigger_now, target_now, &h);
            }
            if (effective_usage + targ_headroom <= h.budget && paged == 0) {
                card_budget_pressure = false;
                card_budget_deficit = 1;
            } else {
                const uint64_t over_target =
                    effective_usage + targ_headroom > h.budget ? effective_usage + targ_headroom - h.budget : 0;
                card_budget_deficit = std::max<uint64_t>({over_target, paged, 1});
            }
            pressure_seen_gen = freeable_now();
            pressure_seen_target = target_now;
            pressure_deficit = card_budget_deficit;
        }
        card_budget_pressure_hint.store(card_budget_pressure, std::memory_order_release);
        const uint64_t now = card.clock_now_ns();
        auto mib = [](uint64_t b) { return static_cast<unsigned long long>(b >> 20); };
        if (live_budget_controller.enabled() && game_budgets_applied()) {
            const LiveVramSample sample = build_live_vram_sample_locked(l, paged, card_budget_pressure);
            if (!already_released_empty && !(already_trimmed_pressure && effective_usage <= h.budget && paged == 0) &&
                live_budget_controller.would_tighten(sample, now)) {
                (void)release_empty_unlocked();
                pre_ledger = nullptr;
                post_ledger = nullptr;
                continue; // restart from current budget mode, pressure evaluation, and fresh ledger
            }
            bool defer_step_for_trim = false;
            if (post_trim_target_free_seq != 0) {
                if (l.heap_covers_free_seq >= post_trim_target_free_seq || now >= post_trim_deadline_ns) {
                    post_trim_target_free_seq = 0;
                    post_trim_deadline_ns = 0;
                } else if (paged == 0) {
                    defer_step_for_trim = true;
                }
            }
            if (!defer_step_for_trim) {
                if (const auto next = live_budget_controller.step(sample, now))
                    game_budgets_update_live(*next);
            }
            publish_live_budget_stats_locked();
            log_pool_steer_locked("step", h.usage, h.raw_budget());
        }
        if (const uint64_t gtt_short = l.gtt_deficit();
            gtt_short >= reported_gtt_short + kHeadroomTrigger || (gtt_short == 0 && reported_gtt_short)) {
            DIAG(gfx_gtt_short, "short_mib=%llu gtt_used_mib=%llu gtt_total_mib=%llu evicted_mib=%llu", mib(gtt_short),
                 mib(l.amd.gtt_used), mib(l.amd.gtt_total), mib(l.amd.evicted));
            reported_gtt_short = gtt_short;
        }
        if (paged >= reported_paged + kHeadroomTrigger || (paged == 0 && reported_paged)) {
            char ql[512];
            DIAG(gfx_vram_paged_out, "paged_mib=%llu ledger=%s", mib(paged),
                 diag::quote(ql, sizeof ql, format_ledger(l).c_str()));
            reported_paged = paged;
        }
        if (live_budget_controller.enabled()) {
            const DynamicBudgetStats lbs = live_budget_controller.stats();
            const bool squeezed_past_floor =
                lbs.floor_squeezed_bytes > 0 && (effective_usage + trig_headroom > h.budget || paged > 0);
            MemoryFitSample fit;
            fit.now_ns = now;
            fit.valid = true;
            fit.squeezed_past_floor = squeezed_past_floor;
            fit.paged_bytes = paged;
            fit.usage_bytes = effective_usage;
            fit.budget_bytes = h.budget;
            fit.loading = memory_fit_loading();
            const MemoryFitTracker::Event fe = memory_fit.observe(fit);
            if (fe.qualified)
                DIAG_ALWAYS(memory_fit,
                            "what=short reason=%s usage_mib=%llu budget_mib=%llu raw_budget_mib=%llu pool_mib=%llu "
                            "paged_mib=%llu",
                            fe.reason, mib(effective_usage), mib(h.budget), mib(h.raw_budget()),
                            mib(lbs.current_pool_bytes), mib(paged));
            if (fe.summary)
                log_memory_fit_summary_locked("minute");
            if (squeezed_past_floor && now - reported_squeezed_ns > 5'000'000'000ull) {
                DIAG(gfx_vram_squeezed, "budget_mib=%llu under_mib=%llu sized_mib=%llu", mib(h.budget),
                     mib(lbs.floor_squeezed_bytes), mib(lbs.current_pool_bytes));
                reported_squeezed_ns = now;
                ++st.squeezed_reports;
            }
        } else if (sized_for && h.budget + (1ull << 30) < sized_for && now - reported_squeezed_ns > 5'000'000'000ull) {
            DIAG(gfx_vram_squeezed, "budget_mib=%llu under_mib=%llu sized_mib=%llu", mib(h.budget),
                 mib(sized_for - h.budget), mib(sized_for));
            reported_squeezed_ns = now;
            ++st.squeezed_reports;
        }
        if (effective_usage > h.budget && now - reported_over_ns > 5'000'000'000ull) {
            char ql[512];
            DIAG(gfx_vram_over_budget, "over_mib=%llu ledger=%s", mib(effective_usage - h.budget),
                 diag::quote(ql, sizeof ql, format_ledger(l).c_str()));
            reported_over_ns = now;
            ++st.over_budget_reports;
        }
        break;
    }
}

void GpuMemory::Impl::log_memory_fit_summary_locked(const char* when) {
    const MemoryFitTracker& f = memory_fit;
    if (!f.warmed())
        return;
    DIAG_ALWAYS(memory_fit,
                "what=summary when=%s seconds=%llu short_episodes=%llu short_s=%llu min_headroom_mib=%llu "
                "budget_mib=%llu verdict=%s",
                when, static_cast<unsigned long long>(f.seconds()), static_cast<unsigned long long>(f.short_episodes()),
                static_cast<unsigned long long>(f.short_seconds()), static_cast<unsigned long long>(f.min_headroom_mib()),
                static_cast<unsigned long long>(f.budget_mib()), f.verdict());
}

void GpuMemory::Impl::emit_vram_oom_diag_locked(const char* what, const char* outcome, uint64_t req_bytes,
                                                const char* reason, VkResult vk_result, uint64_t freed_bytes) const {
    const CardMemory::Ledger l = card.ledger();
    auto mib = [](uint64_t b) { return static_cast<unsigned long long>(b >> 20); };
    const uint64_t arena_blocks = arena_heap.stats().blocks;
    const bool is_fatal = std::strcmp(outcome, "fatal") == 0;
    if (is_fatal) {
        DIAG_ALWAYS(gfx_vram_oom_recovery,
                    "what=%s outcome=%s bytes=%llu freed_bytes=%llu reason=%s vk_result=%d idle=0 "
                    "pending_free_mib=%llu vram_blocks=%llu card_mib=%llu usage_mib=%llu budget_mib=%llu "
                    "not_resident_mib=%llu",
                    what, outcome, static_cast<unsigned long long>(req_bytes),
                    static_cast<unsigned long long>(freed_bytes), reason, static_cast<int>(vk_result),
                    mib(l.pending_free_bytes), static_cast<unsigned long long>(arena_blocks), mib(l.card_bytes),
                    mib(l.heap.usage), mib(l.heap.budget), mib(l.not_resident()));
    } else {
        DIAG(gfx_vram_oom_recovery,
             "what=%s outcome=%s bytes=%llu freed_bytes=%llu reason=%s vk_result=%d idle=0 "
             "pending_free_mib=%llu vram_blocks=%llu card_mib=%llu usage_mib=%llu budget_mib=%llu "
             "not_resident_mib=%llu",
             what, outcome, static_cast<unsigned long long>(req_bytes), static_cast<unsigned long long>(freed_bytes),
             reason, static_cast<int>(vk_result), mib(l.pending_free_bytes),
             static_cast<unsigned long long>(arena_blocks), mib(l.card_bytes), mib(l.heap.usage), mib(l.heap.budget),
             mib(l.not_resident()));
    }
}

namespace {
// Reclaimable device-local free slack in ArenaHeap (excludes sysmem fallback blocks and pending_free retirement spans).
inline uint64_t arena_reclaimable_vram(const ArenaHeap::Stats& ahs) noexcept {
    return ahs.device_free_bytes;
}
} // namespace

LiveVramSample GpuMemory::Impl::build_live_vram_sample_locked(const CardMemory::Ledger& l, uint64_t paged,
                                                              bool pressure) const {
    LiveVramSample sample;
    sample.heap_usage = l.heap.usage;
    sample.heap_budget = l.heap.budget;
    sample.card_bytes = l.card_bytes;
    sample.reserved_bytes = l.reserved_bytes;
    const uint64_t pages_live_vram = l.device_bytes[static_cast<size_t>(MemClass::Pages)];
    const uint64_t streamed_live_vram = l.device_bytes[static_cast<size_t>(MemClass::Streamed)];
    // Keep freed streaming slabs (both still queued in free_async() AND already freed by vkFreeMemory after the
    // sampled Vulkan memory-properties probe) attributed as streaming/reclaimable until `heap` covers their free_id.
    const uint64_t pages_pending_free = l.pending_free_device_bytes[static_cast<size_t>(MemClass::Pages)] +
                                        l.freed_after_probe_device_bytes[static_cast<size_t>(MemClass::Pages)];
    const uint64_t streamed_pending_free = l.pending_free_device_bytes[static_cast<size_t>(MemClass::Streamed)] +
                                           l.freed_after_probe_device_bytes[static_cast<size_t>(MemClass::Streamed)];
    const ArenaHeap::Stats ahs = arena_heap.stats();
    const ImageHeap::ClassStats ihs_streamed = images.stats().by_class[static_cast<size_t>(MemClass::Streamed)];
    const uint64_t arena_slack = std::min(pages_live_vram, arena_reclaimable_vram(ahs));
    const uint64_t image_streamed_slack = std::min(
        streamed_live_vram,
        ihs_streamed.block_bytes > ihs_streamed.used_bytes ? (ihs_streamed.block_bytes - ihs_streamed.used_bytes) : 0);
    // Keep queued streaming free_async() slabs attributed to both streaming_vram and reclaimable_streaming_vram until
    // vkFreeMemory finishes so a stale driver heap_usage never misattributes them as non_streaming_vram.
    sample.streaming_vram = streamed_live_vram + pages_live_vram + streamed_pending_free + pages_pending_free;
    sample.reclaimable_streaming_vram = arena_slack + image_streamed_slack + streamed_pending_free + pages_pending_free;
    sample.paged_bytes = paged;
    sample.guest_used_bytes = game_budgets_page_pool_used();
    sample.gpu_mapped_bytes = arena_alias_bound_pages * kPage;
    sample.live_op1_bytes = arena_cpu_only_pages * kPage;
    sample.under_pressure = pressure;
    return sample;
}

void GpuMemory::Impl::tighten_live_budget_for_oom_locked(uint64_t deficit_bytes) {
    if (!card_budget_pressure) {
        card_budget_pressure = true;
        pressure_seen_gen = 0;
        trim_seen_gen = 0;
    }
    card_budget_pressure_hint.store(true, std::memory_order_release);
    if (!live_budget_controller.enabled() || !game_budgets_applied() || deficit_bytes == 0)
        return;
    if (const auto next = live_budget_controller.on_oom(deficit_bytes, now_ns()))
        game_budgets_update_live(*next);
    publish_live_budget_stats_locked();
    log_pool_steer_locked("oom", 0, 0);
}

bool GpuMemory::Impl::make_room_locked(StateLock* lk, uint64_t need_bytes, bool for_tier1_page,
                                       uint64_t* out_freed_bytes) {
    const uint64_t card_before = card.card_bytes();
    const uint64_t pending_free_before = card.pending_free_bytes();

    auto bytes_freed = [&]() -> uint64_t {
        const uint64_t cur_card = card.card_bytes();
        const uint64_t card_drop = card_before > cur_card ? (card_before - cur_card) : 0;
        const uint64_t cur_pending = card.pending_free_bytes();
        const uint64_t pending_flushed = pending_free_before > cur_pending ? (pending_free_before - cur_pending) : 0;
        return card_drop + pending_flushed;
    };
    auto enough_room = [&]() -> bool { return bytes_freed() >= need_bytes; };
    auto made_progress = [&]() -> bool { return bytes_freed() > 0; };
    auto finish = [&](bool ok) -> bool {
        if (out_freed_bytes)
            *out_freed_bytes = bytes_freed();
        return ok;
    };
    auto remaining_deficit = [&]() -> uint64_t {
        const uint64_t freed = bytes_freed();
        return need_bytes > freed ? (need_bytes - freed) : 0;
    };
    auto latch_pressure_for_oom = [&]() HOST_REQUIRES(state_mu) {
        if (!card_budget_pressure) {
            card_budget_pressure = true;
            pressure_seen_gen = 0;
            trim_seen_gen = 0;
        }
        card_budget_pressure_hint.store(true, std::memory_order_release);
    };
    auto try_claim_budget_trim = [&](GpuMemory::BudgetTrimListener& out_cb, bool& out_slab_progress)
                                     HOST_REQUIRES(state_mu) {
                                         out_cb = nullptr;
                                         out_slab_progress = false;
                                         if (!budget_trim_listener)
                                             return;
                                         const uint64_t slabs = images.emptied();
                                         const uint64_t g = slabs + layer_freeable_gen.load(std::memory_order_acquire);
                                         out_slab_progress = trim_seen_gen && slabs != trim_seen_slabs;
                                         if (!trim_in_progress && g != trim_seen_gen &&
                                             (!trim_seen_gen || out_slab_progress || now_ns() >= trim_retry_ns)) {
                                             trim_in_progress = true;
                                             trim_seen_gen = g;
                                             trim_seen_slabs = slabs;
                                             out_cb = budget_trim_listener;
                                             ++st.budget_trim_calls;
                                         } else {
                                             ++st.budget_trims_skipped;
                                         }
                                     };

    // Step 1: Reclaim completed retirements, release empty ArenaHeap/ImageHeap blocks, flush async frees BEFORE
    // touching the guest streaming budget (avoids cutting the guest pool when retired/empty host VRAM covers the ask).
    {
        ReclaimPayloads payloads;
        reclaim(lk ? &payloads : nullptr);
        if (lk) {
            lk->unlock_for(state_mu);
            payloads.release();
            arena_heap.release_empty();
            images.release_empty();
            card.flush_async_frees();
            lk->lock_for(state_mu);
        } else {
            arena_heap.release_empty();
            images.release_empty();
            card.flush_async_frees();
        }
    }
    if (enough_room())
        return finish(true);

    // Step 1 did not cover the request: latch pressure (resetting trim_seen_gen on a fresh episode so Step 2 fires).
    if (!for_tier1_page)
        latch_pressure_for_oom();

    // Step 2: Invoke graphics budget trim (reaps retired address/streamed textures and empties their slabs).
    if (lk) {
        GpuMemory::BudgetTrimListener trim_cb;
        bool slab_progress = false;
        try_claim_budget_trim(trim_cb, slab_progress);
        const uint64_t trim_deficit = std::max<uint64_t>(remaining_deficit(), 1);
        const uint64_t card_before_trim = trim_cb ? card.card_bytes() : 0;
        lk->unlock_for(state_mu);
        if (trim_cb)
            trim_cb(trim_deficit);
        arena_heap.release_empty();
        images.release_empty();
        card.flush_async_frees();
        lk->lock_for(state_mu);
        if (trim_cb) {
            trim_in_progress = false;
            trim_retry_ns = (!slab_progress && card.card_bytes() >= card_before_trim) ? now_ns() + 50'000'000 : 0;
            trim_done_cv.notify_all();
        }
    }
    if (enough_room())
        return finish(true);

    // Step 3: Bounded off-lock GPU wait for already-submitted retirements (`deferred`), then reclaim.
    if (lk) {
        std::vector<VkSemaphore> wait_sems;
        std::vector<uint64_t> wait_vals;
        auto add_wait = [&](VkSemaphore sem, uint64_t val) {
            if (!sem || !val)
                return;
            for (size_t i = 0; i < wait_sems.size(); ++i) {
                if (wait_sems[i] == sem) {
                    wait_vals[i] = std::max(wait_vals[i], val);
                    return;
                }
            }
            wait_sems.push_back(sem);
            wait_vals.push_back(val);
        };
        uint64_t need_mem = 0;
        std::vector<std::pair<VkSemaphore, uint64_t>> need_readers;
        auto merge_reader = [&](VkSemaphore sem, uint64_t v) {
            for (auto& [rs, rv] : need_readers) {
                if (rs == sem) {
                    rv = std::max(rv, v);
                    return;
                }
            }
            need_readers.push_back({sem, v});
        };
        {
            host::os::CheckedLockGuard ulk(upload_mu);
            for (const Deferred& d : deferred) {
                if (d.value <= submitted)
                    need_mem = std::max(need_mem, d.value);
                for (const auto& [rsem, rval] : d.reader_values)
                    merge_reader(rsem, rval);
            }
        }
        if (need_mem > completed())
            add_wait(timeline, need_mem);
        for (const auto& [rsem, rneed] : need_readers) {
            for (const Reader& r : readers) {
                if (r.timeline != rsem || !r.last_submitted)
                    continue;
                const uint64_t cap = std::min(rneed, r.last_submitted());
                if (!cap)
                    continue;
                uint64_t cur = 0;
                if (vkGetSemaphoreCounterValue(ctx.device, rsem, &cur) == VK_SUCCESS && cur < cap)
                    add_wait(rsem, cap);
            }
        }
        if (!wait_sems.empty()) {
            const uint64_t wait_ns = std::min<uint64_t>(500'000'000ull, gpu_wait_limit_ns());
            VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
            wi.semaphoreCount = static_cast<uint32_t>(wait_sems.size());
            wi.pSemaphores = wait_sems.data();
            wi.pValues = wait_vals.data();
            lk->unlock_for(state_mu);
            const VkResult w = vkWaitSemaphores(ctx.device, &wi, wait_ns);
            if (w != VK_SUCCESS && w != VK_TIMEOUT)
                ctx.submitter->check_device_lost(w, "memory OOM recovery wait");
            lk->lock_for(state_mu);

            ReclaimPayloads payloads;
            reclaim(&payloads);
            lk->unlock_for(state_mu);
            payloads.release();
            arena_heap.release_empty();
            images.release_empty();
            card.flush_async_frees();
            lk->lock_for(state_mu);
        }
    }
    if (enough_room())
        return finish(true);

    // Do NOT cut the guest streaming budget before retrying the Vulkan allocation: even partial reclaim may let the
    // retry succeed when the device already had headroom. Callers pass the retry VkResult to
    // note_oom_retry_result_locked() so a budget cut is staged ONLY if the retry still fails with device OOM.
    return finish(made_progress());
}

void GpuMemory::Impl::note_oom_retry_result_locked(uint64_t need_bytes, uint64_t freed_bytes, VkResult retry_result,
                                                   bool for_tier1_page) {
    if (for_tier1_page || retry_result != VK_ERROR_OUT_OF_DEVICE_MEMORY)
        return;
    const uint64_t deficit = need_bytes > freed_bytes ? (need_bytes - freed_bytes) : need_bytes;
    if (deficit > 0)
        tighten_live_budget_for_oom_locked(deficit);
}

bool GpuMemory::make_room_for_test(uint64_t need_bytes, bool for_tier1_page,
                                   std::function<VkResult(uint64_t)> retry_alloc) {
    Impl& m = *impl_;
    StateLock lk(m.state_mu);
    uint64_t freed_bytes = 0;
    const bool made = m.make_room_locked(&lk, need_bytes, for_tier1_page, &freed_bytes);
    if (retry_alloc) {
        const VkResult retry_res = retry_alloc(freed_bytes);
        m.note_oom_retry_result_locked(need_bytes, freed_bytes, retry_res, for_tier1_page);
    }
    return made;
}

LiveVramSample GpuMemory::sample_live_vram_for_test() const {
    const Impl& m = *impl_;
    StateLockGuard lk(m.state_mu);
    return m.build_live_vram_sample_locked(m.card.ledger(), 0, m.card_budget_pressure);
}

void GpuMemory::Impl::drain_pending_offlock_reclaim_unlocked() {
    if (!has_pending_offlock_reclaim.load(std::memory_order_acquire))
        return;
    ReclaimPayloads local;
    {
        StateLockGuard lk(state_mu);
        local.absorb(pending_offlock_reclaim);
        has_pending_offlock_reclaim.store(false, std::memory_order_release);
    }
    local.release();
}

void GpuMemory::Impl::frame_check_dead(uint32_t f) {
    FrameInfo& fi = frames[f];
    if (fi.map_count == 0 && fi.video == 0) {
        fi.gpu_dirty = 0;
        fi.fill_origin = 0;
        fi.host_write_src = 0;
        fi.grant = fi.grant_rw = 0;
        fi.ever_uploaded_mask = 0;
        erase_video_snapshot_locked(f);
        fi.event_write_active = 0;
        if (!fi.pins)
            fi.filled_unbacked = 0;
    }
}

void GpuMemory::Impl::unmap_page(RegionState* rs, uint64_t page, std::vector<GuardOp>&, bool /*releasing_region*/) {
    const uint32_t f = rs->frames[page];
    if (!f)
        return;
    const uint64_t va = rs->base + page * kPage;
    forget_guard_committed_pages_locked(va, va + kPage);
    rs->frames[page] = 0;
    --rs->mapped;
    if (rs->cls.arena_cpu_view)
        note_arena_cpu_view_unmapped_locked(rs, page);
    if (rs->writable(page)) {
        remove_va(f, va);
        if (rs->cls.row != Row::FrameSource)
            --frames[f].other_writable_cpu_maps;
    }
    if (opt.write_guard && guard::installed()) {
        check_guard_uncommitted_locked(va, va + kPage, rs->cls.pool);
        guard::forget_pages(va, kSubs);
    }
    rs->protect_override.erase(page);
    --frames[f].map_count;
    if (frames[f].map_count == 0)
        frames[f].event_write_active = 0;
    if (rs->cls.arena_cpu_view) {
        if (dec_cpu_view_maps_locked(f) == 0) {
            frames[f].fill_origin = 0;
            frames[f].host_write_src = 0;
            frames[f].event_write_active = 0;
            erase_video_snapshot_locked(f);
        }
    }
    if (rs->cls.row == Row::FrameSource) {
        --frames[f].pool_maps;
        if (frames[f].pool_va == va) {
            frames[f].pool_va = 0;
            each_va(f, [&](uint64_t a) {
                if (auto* pool = lookup(a); pool && pool->cls.row == Row::FrameSource)
                    frames[f].pool_va = a;
            });
        }
    }
    frame_check_dead(f);
    if (rs->cls.arena_cpu_view)
        note_arena_page_released_locked(page * kPage, f);
    maybe_queue_dead_pool_frame_locked(f);
}

void GpuMemory::Impl::drain_guard_faults_locked() {
    if (!guard::installed())
        return;
    guard::Fault buf[256];
    size_t n = 0;
    while ((n = guard::take_faults(buf, 256)) > 0) {
        for (size_t i = 0; i < n; ++i) {
            const uint64_t page = buf[i].address & ~(kSub - 1);
            guard_uncommitted_writes.emplace(page, buf[i].writer);
        }
    }
    st.guard_dropped = guard::dropped_faults();
}

void GpuMemory::Impl::forget_guard_committed_pages_locked(uint64_t lo, uint64_t hi) {
    if (guard_committed_pages.empty() || lo >= hi)
        return;
    const uint64_t alo = lo & ~(kSub - 1);
    const uint64_t ahi = (hi + kSub - 1) & ~(kSub - 1);
    for (uint64_t p = alo; p < ahi; p += kSub)
        guard_committed_pages.erase(p);
}

void GpuMemory::Impl::disarm_guard_range_locked(uint64_t va, uint64_t bytes) {
    if (!opt.write_guard || !guard::installed() || !bytes)
        return;
    drain_guard_faults_locked();
    const uint64_t end = (bytes > UINT64_MAX - va) ? UINT64_MAX : va + bytes;
    const uint64_t lo = va & ~(kSub - 1);
    const uint64_t hi = (end + kSub - 1) & ~(kSub - 1);
    uint64_t run_lo = 0, run_n = 0;
    auto flush_run = [&]() {
        if (run_n) {
            guard::set_level(run_lo, run_n, guard::Level::ReadWrite);
            run_lo = 0;
            run_n = 0;
        }
    };
    for (uint64_t p = lo; p < hi; p += kSub) {
        if (guard::level_of(p) == guard::Level::ReadOnly) {
            if (!run_n)
                run_lo = p;
            ++run_n;
        } else {
            flush_run();
        }
        guard_committed_pages.erase(p);
        guard_uncommitted_writes.erase(p);
    }
    flush_run();
    guard::forget_pages(lo, (hi - lo) / kSub);
}

void GpuMemory::Impl::note_guard_committed_locked(uint64_t va, uint64_t bytes) {
    if (!opt.write_guard || !guard::installed() || !bytes)
        return;
    drain_guard_faults_locked();
    const uint64_t end = va + bytes;
    const uint64_t lo = va & ~(kSub - 1);
    const uint64_t hi = (end + kSub - 1) & ~(kSub - 1);
    uint64_t arm_lo = 0, arm_n = 0;
    auto flush_arm = [&]() {
        if (arm_n) {
            guard::set_level(arm_lo, arm_n, guard::Level::ReadOnly);
            arm_lo = 0;
            arm_n = 0;
        }
    };
    for (uint64_t p = lo; p < hi; p += kSub) {
        RegionState* rs = lookup(p);
        if (!rs || rs->dead) {
            flush_arm();
            continue;
        }
        // Never arm PROT_READ on CPU-only op==1 virtual arena pages (e.g. par_psin_read_lrsc / fwMetaDataStore)
        // or unmapped arena pages; only guard GPU-committed physical pages and FrameArena cached suffix pages.
        if (rs->cls.arena_cpu_view) {
            const uint64_t arena_page = (p - rs->base) / kPage;
            if (arena_page >= rs->frames.size() || !rs->frames[arena_page] ||
                game_budgets_is_arena_page_cpu_only(arena_page)) {
                flush_arm();
                if (guard::level_of(p) == guard::Level::ReadOnly)
                    guard::set_level(p, 1, guard::Level::ReadWrite);
                guard::forget_pages(p, 1);
                guard_committed_pages.erase(p);
                guard_uncommitted_writes.erase(p);
                continue;
            }
        }
        // Never re-arm PROT_READ on a 4 KiB page with an active host_write_begin (e.g. concurrent DirectStorage
        // io_uring read into another offset on the same 4 KiB page -> kernel would fail with -EFAULT).
        if (guard_host_write_pins.contains(p)) {
            flush_arm();
            guard_uncommitted_writes.erase(p);
            continue;
        }
        const uint64_t c_lo = std::max(va, p) - p;
        const uint64_t c_hi = std::min(end, p + kSub) - p;
        const auto* live = reinterpret_cast<const uint8_t*>(p);
        auto fit = guard_uncommitted_writes.find(p);
        auto sit = guard_committed_pages.find(p);
        bool uncovered_dirty = false;
        if (fit != guard_uncommitted_writes.end() && (c_lo > 0 || c_hi < kSub) && sit != guard_committed_pages.end()) {
            const bool prefix_dirty = c_lo > 0 && std::memcmp(live, sit->second.data(), c_lo) != 0;
            const bool suffix_dirty =
                c_hi < kSub && std::memcmp(live + c_hi, sit->second.data() + c_hi, kSub - c_hi) != 0;
            if (prefix_dirty || suffix_dirty) {
                uncovered_dirty = true;
                ++st.writes_without_commit;
                record_violation_locked(Violation{p, fit->second, "partial_commit", "write_without_commit", {}, false});
            }
        }
        if (sit == guard_committed_pages.end()) {
            auto& snap = guard_committed_pages[p];
            std::memcpy(snap.data(), live, kSub);
        } else if (uncovered_dirty) {
            std::memcpy(sit->second.data(), live, kSub);
        } else {
            std::memcpy(sit->second.data() + c_lo, live + c_lo, c_hi - c_lo);
        }
        guard_uncommitted_writes.erase(p);
        if (!arm_n)
            arm_lo = p;
        ++arm_n;
    }
    flush_arm();
}

void GpuMemory::Impl::check_guard_uncommitted_locked(uint64_t lo, uint64_t hi, const char* pool) {
    if (!opt.write_guard || !guard::installed())
        return;
    drain_guard_faults_locked();
    for (auto it = guard_uncommitted_writes.begin(); it != guard_uncommitted_writes.end();) {
        if (it->first >= lo && it->first < hi) {
            ++st.writes_without_commit;
            record_violation_locked(
                Violation{it->first, it->second, pool ? pool : "committed", "write_without_commit", {}, false});
            it = guard_uncommitted_writes.erase(it);
        } else {
            ++it;
        }
    }
}

uint64_t GpuMemory::Impl::verify_commit_contract_locked() {
    if (!opt.write_guard || !guard::installed())
        return st.writes_without_commit;
    check_guard_uncommitted_locked(0, UINT64_MAX, "committed");
    return st.writes_without_commit;
}

uint64_t GpuMemory::verify_commit_contract() {
    Impl& m = *impl_;
    uint64_t total = 0;
    {
        StateLockGuard lk(m.state_mu);
        total = m.verify_commit_contract_locked();
    }
    m.print_new_violations();
    return total;
}

void GpuMemory::Impl::enqueue_pending_unpins(std::span<const uint64_t> ids) {
    if (ids.empty())
        return;
    host::os::CheckedLockGuard lk(unpin_mu);
    pending_unpin_frames.insert(pending_unpin_frames.end(), ids.begin(), ids.end());
    has_pending_unpin_frames.store(true, std::memory_order_release);
}

void GpuMemory::Impl::drain_pending_unpins_unlocked() {
    if (!has_pending_unpin_frames.load(std::memory_order_acquire))
        return;
    std::vector<uint64_t> batch;
    {
        host::os::CheckedLockGuard lk(unpin_mu);
        batch.swap(pending_unpin_frames);
        has_pending_unpin_frames.store(false, std::memory_order_release);
    }
    if (!batch.empty())
        host::mem::unpin_frames(batch.data(), batch.size());
}

void configure_staging_trace(const char*, uint64_t) {}

void GpuMemory::drain_submit_notifications() {
    Impl& m = *impl_;
    const bool stutter_on = m.flush_stutter_active.load(std::memory_order_acquire);
    const uint64_t t_start = stutter_on ? now_ns() : 0;
    m.drain_pending_unpins_unlocked();
    m.drain_pending_offlock_reclaim_unlocked();

    std::vector<uint64_t> unpin_ids;
    std::vector<UnmapRange> unmapped;
    UnmapListener unmap_listener;
    bool tracked_unmap_drain = false;
    bool has_new_violations = false;

    {
        StateMuTagScope tag(StateMuHolder::FlushMain);
        StateLock state_lk(m.state_mu);
        m.drain_event_retirements_locked();

        if (!m.pending_destroy.empty()) {
            std::vector<std::function<void()>> pend_dest;
            pend_dest.swap(m.pending_destroy);
            for (auto& fn : pend_dest)
                m.defer_destroy_locked(std::move(fn));
        }
        if (!m.lease_pending.empty()) {
            unpin_ids.insert(unpin_ids.end(), m.lease_pending.begin(), m.lease_pending.end());
            m.lease_pending.clear();
        }
        if (!m.to_unpin.empty()) {
            unpin_ids.insert(unpin_ids.end(), m.to_unpin.begin(), m.to_unpin.end());
            m.to_unpin.clear();
        }
        if (!unpin_ids.empty())
            m.st.leases_released += unpin_ids.size();

        ++m.flush_epoch;
        // Dekker order with `slot70` (`set_async_unmap_pending_count` -> `advance_unmap_seq`): sample `unmap_seq`
        // FIRST, then `async_unmap_pending_count` so any `drain_seq` observing an async MapTiles unmap sees `no_async
        // == false`.
        const uint64_t drain_seq = m.unmap_seq.load(std::memory_order_seq_cst);
        const bool no_async = (m.async_unmap_pending_count.load(std::memory_order_seq_cst) == 0u);
        if (!m.pending_unmaps.empty()) {
            unmapped.swap(m.pending_unmaps);
            unmap_listener = m.unmap_listener;
            ++m.unmap_inflight_drains;
            tracked_unmap_drain = true;
            if (no_async && drain_seq > m.unmap_pending_drain_max_seq)
                m.unmap_pending_drain_max_seq = drain_seq;
        } else if (no_async && m.unmap_inflight_drains == 0) {
            if (drain_seq > m.unmap_pending_drain_max_seq)
                m.unmap_pending_drain_max_seq = drain_seq;
            const uint64_t cur = m.unmap_drained_seq.load(std::memory_order_relaxed);
            if (drain_seq > cur)
                m.unmap_drained_seq.store(drain_seq, std::memory_order_release);
        }
        has_new_violations = (m.violations.size() > m.printed) || !m.pending_suppressions.empty();
    }

    if (!unpin_ids.empty())
        host::mem::unpin_frames(unpin_ids.data(), unpin_ids.size());
    m.drain_pending_unpins_unlocked();

    if (has_new_violations)
        m.print_new_violations();

    if (unmap_listener && !unmapped.empty()) {
        normalize_unmap_ranges(unmapped);
        unmap_listener(unmapped);
    }
    if (tracked_unmap_drain) {
        StateMuTagScope tag(StateMuHolder::FlushMain);
        StateLock state_lk(m.state_mu);
        if (--m.unmap_inflight_drains == 0) {
            const uint64_t cur = m.unmap_drained_seq.load(std::memory_order_relaxed);
            if (m.unmap_pending_drain_max_seq > cur)
                m.unmap_drained_seq.store(m.unmap_pending_drain_max_seq, std::memory_order_release);
        }
    }
    if (__builtin_expect(stutter_on, 0)) {
        const uint64_t total_ns = now_ns() - t_start;
        uint64_t phases[Stats::kFlushPhases]{};
        FlushStutterListener fsl;
        uint64_t thresh = 0;
        {
            StateLockGuard lk(m.state_mu);
            fsl = m.flush_stutter_listener;
            thresh = m.flush_stutter_threshold_ns;
        }
        if (fsl && total_ns >= thresh)
            fsl(total_ns, phases);
    }
}

namespace {
// metrics.gpu_memory every 5 s: the heaps and the card (memory_metrics()), then this process's RAM, the title memory,
// the machine's free RAM and swap, and the arena blocks spilled to system memory. Off every lock but the heaps' own.
void log_memory_metrics(const GpuMemory& g, GpuMemory::Impl& m) {
    const uint64_t now = m.card.clock_now_ns();
    uint64_t last = m.host_memory_logged_ns.load(std::memory_order_relaxed);
    if (!host_memory_due(last, now) ||
        !m.host_memory_logged_ns.compare_exchange_strong(last, now, std::memory_order_relaxed))
        return;
    const std::string heaps = g.memory_metrics();
    if (heaps.empty())
        return;
    HostMemorySample s;
    s.rss_bytes = host::os::resident_bytes();
    s.rss_peak_bytes = host::os::peak_resident_bytes();
    s.rss_anon_bytes = host::os::resident_anon_bytes();
    s.rss_shmem_bytes = host::os::resident_shmem_bytes();
    const host::mem::Stats xs = host::mem::stats();
    s.title_used_bytes = xs.title_used_bytes;
    s.title_budget_bytes = xs.title_budget_bytes;
    host::os::MemoryStatus ram;
    if (host::os::memory_status(ram)) {
        s.ram_total_bytes = ram.total_phys;
        s.ram_available_bytes = ram.avail_phys;
        s.swap_total_bytes = ram.total_pagefile > ram.total_phys ? ram.total_pagefile - ram.total_phys : 0;
        s.swap_free_bytes = ram.avail_pagefile > ram.avail_phys ? ram.avail_pagefile - ram.avail_phys : 0;
    }
    s.arena_sysmem_bytes = m.arena_heap.stats().sysmem_block_bytes;
    char host[512];
    format_host_memory(host, sizeof host, s);
    DIAG_ALWAYS(metrics_gpu_memory, "%s%s", heaps.c_str(), host);
}
} // namespace

void GpuMemory::maintain_residency() {
    Impl& m = *impl_;
    log_memory_metrics(*this, m);
    m.drain_pending_unpins_unlocked();
    m.drain_pending_offlock_reclaim_unlocked();

    const uint64_t initial_done = m.completed();
    auto reader_done = m.snapshot_reader_done_unlocked();
    std::optional<CardMemory::Ledger> initial_ledger;
    std::optional<CardMemory::Ledger> post_release_ledger;
    bool released_empty_images = false;
    bool trimmed_pressure_images = false;
    uint64_t pre_release_free_seq = 0;
    if (m.vram_budget_is_live.load(std::memory_order_acquire)) {
        initial_ledger = m.card.ledger();
        const CardMemory::HeapSample& h = initial_ledger->heap;
        if (h.valid) {
            const uint64_t trig_headroom = std::min<uint64_t>(Impl::kHeadroomTrigger, h.budget / 8);
            const uint64_t effective_usage = std::max(h.usage, initial_ledger->card_bytes);
            const uint64_t paged = initial_ledger->steer_short();
            const bool likely_pressure = m.card_budget_pressure_hint.load(std::memory_order_acquire) ||
                                         effective_usage + trig_headroom > h.budget || paged > 0;
            if (likely_pressure) {
                pre_release_free_seq = initial_ledger->free_enqueued_seq;
                if (effective_usage > h.budget || paged > 0) {
                    m.images.release_empty();
                    m.arena_heap.release_empty();
                    released_empty_images = true;
                    trimmed_pressure_images = true;
                    post_release_ledger = m.card.ledger();
                } else {
                    if (m.images.has_empty_blocks())
                        m.images.trim_pressure_reserve();
                    m.arena_heap.release_empty();
                    trimmed_pressure_images = true;
                    if (m.card.free_enqueued_seq() > pre_release_free_seq)
                        post_release_ledger = m.card.ledger();
                }
            }
        }
    }
    const CardMemory::HeapSample* initial_heap =
        initial_ledger ? &(post_release_ledger ? post_release_ledger->heap : initial_ledger->heap) : nullptr;

    BudgetTrimListener budget_trim_listener;
    uint64_t budget_trim_deficit = 0;
    bool slab_progress = false;

    {
        StateMuTagScope tag(StateMuHolder::FlushMain);
        StateLock state_lk(m.state_mu);
        m.drain_event_retirements_locked();

        GpuMemory::Impl::ReclaimPayloads reclaim_payloads;
        m.reclaim(&reclaim_payloads, initial_done, initial_heap, &reader_done);
        if (!reclaim_payloads.empty()) {
            state_lk.unlock();
            reclaim_payloads.release();
            state_lk.lock();
        }

        m.watch_card_locked(state_lk, initial_ledger ? &*initial_ledger : nullptr,
                            post_release_ledger ? &*post_release_ledger : nullptr, released_empty_images,
                            pre_release_free_seq, trimmed_pressure_images);

        if (m.card_budget_deficit > 0 && m.budget_trim_listener) {
            const uint64_t slabs = m.images.emptied();
            const uint64_t g = slabs + m.layer_freeable_gen.load(std::memory_order_acquire);
            slab_progress = m.trim_seen_gen && slabs != m.trim_seen_slabs;
            if (!m.trim_in_progress && g != m.trim_seen_gen &&
                (!m.trim_seen_gen || slab_progress || now_ns() >= m.trim_retry_ns)) {
                m.trim_in_progress = true;
                m.trim_seen_gen = g;
                m.trim_seen_slabs = slabs;
                budget_trim_deficit = m.card_budget_deficit;
                budget_trim_listener = m.budget_trim_listener;
                ++m.st.budget_trim_calls;
            } else {
                ++m.st.budget_trims_skipped;
            }
        }
    }

    if (m.staging_pool) {
        constexpr uint64_t kStagingPoolIdleNs = 30'000'000'000ull;
        m.staging_pool->trim_idle(now_ns(), kStagingPoolIdleNs);
    }
    m.images.evict_idle_reserve(now_ns());
    m.schedule_dead_pool_reclaim_unlocked();

    m.drain_pending_unpins_unlocked();
    m.drain_pending_offlock_reclaim_unlocked();

    if (budget_trim_listener && budget_trim_deficit > 0) {
        const uint64_t before = m.card.card_bytes();
        const uint64_t free_seq_before = m.card.free_enqueued_seq();
        budget_trim_listener(budget_trim_deficit);
        const uint64_t free_seq_after = m.card.free_enqueued_seq();
        StateMuTagScope tag(StateMuHolder::FlushBudgetTrim);
        StateLockGuard lk(m.state_mu);
        if (free_seq_after > free_seq_before)
            m.arm_post_trim_deferral_locked(free_seq_after, m.card.clock_now_ns());
        m.trim_in_progress = false;
        m.trim_retry_ns = (!slab_progress && m.card.card_bytes() >= before) ? now_ns() + 50'000'000 : 0;
        m.trim_done_cv.notify_all();
    }
}

void GpuMemory::drain_notifications() {
    maintain_residency();
    drain_submit_notifications();
}

void GpuMemory::wait(const SyncPoint& p) {
    if (p.timeline && p.value) {
        if (const VkResult w = wait_timeline(impl_->ctx.device, p.timeline, p.value); w != VK_SUCCESS) {
            impl_->ctx.submitter->check_device_lost(w, "GPU memory wait");
            impl_->report_hang("GPU hang diagnostic (a wait for the memory component's GPU work)");
            stop_why("wait_timeout", "a wait for GPU memory work (value %llu) did not complete (VkResult %d)",
                     static_cast<unsigned long long>(p.value), static_cast<int>(w));
        }
    }
    GpuMemory::Impl::ReclaimPayloads reclaim_payloads;
    {
        StateMuTagScope tag(StateMuHolder::Wait);
        StateLockGuard lk(impl_->state_mu);
        impl_->reclaim(&reclaim_payloads);
    }
    reclaim_payloads.release();
    impl_->release_leases();
    impl_->drain_pending_unpins_unlocked();
}

bool GpuMemory::has_pending_work() const {
    auto& m = *impl_;
    StateMuTagScope tag(StateMuHolder::HasPendingWork);
    StateLockGuard lk(m.state_mu);
    return !m.pending_unmaps.empty() || !m.pending_destroy.empty() || !m.lease_pending.empty();
}

void GpuMemory::Impl::reclaim(ReclaimPayloads* out_offlock, std::optional<uint64_t> done_override,
                              const CardMemory::HeapSample* /*heap_override*/,
                              const std::vector<std::pair<VkSemaphore, uint64_t>>* reader_done_override) {
    ReclaimPayloads* sink = out_offlock ? out_offlock : &pending_offlock_reclaim;
    bool has_deferred = false;
    {
        host::os::CheckedLockGuard ulk(upload_mu);
        has_deferred = !deferred.empty();
    }
    if (!has_deferred) {
        arena_heap.drain_retired(&sink->retired_arena_blocks);
        if (!out_offlock && !pending_offlock_reclaim.empty())
            has_pending_offlock_reclaim.store(true, std::memory_order_release);
        return;
    }
    const uint64_t done = done_override ? *done_override : completed();
    std::vector<std::function<void()>> ready_fns;
    {
        host::os::CheckedLockGuard ulk(upload_mu);
        if (!deferred.empty()) {
            bool need_reader = false;
            bool need_ticket = false;
            for (const auto& d : deferred) {
                if (!d.reader_values.empty())
                    need_reader = true;
                if (d.ticket)
                    need_ticket = true;
            }
            const uint64_t done_ticket = (need_ticket && submission_completed) ? submission_completed() : UINT64_MAX;
            std::vector<std::pair<VkSemaphore, uint64_t>> rdone;
            if (need_reader && !readers.empty()) {
                rdone.reserve(readers.size());
                for (const Reader& r : readers) {
                    if (!r.timeline)
                        continue;
                    uint64_t v = 0;
                    bool found = false;
                    if (reader_done_override) {
                        for (const auto& [rsem, rval] : *reader_done_override) {
                            if (rsem == r.timeline) {
                                v = rval;
                                found = true;
                                break;
                            }
                        }
                    }
                    if (!found) {
                        ctx.submitter->check_device_lost(vkGetSemaphoreCounterValue(ctx.device, r.timeline, &v),
                                                         "residency reader counter");
                    }
                    rdone.push_back({r.timeline, v});
                }
            }
            auto reader_list_ready = [&](const std::vector<std::pair<VkSemaphore, uint64_t>>& rvals) -> bool {
                for (const auto& [sem, need] : rvals) {
                    if (!need)
                        continue;
                    uint64_t cur = 0;
                    for (const auto& [rsem, rval] : rdone)
                        if (rsem == sem) {
                            cur = rval;
                            break;
                        }
                    if (cur < need)
                        return false;
                }
                return true;
            };
            size_t k = 0;
            for (size_t i = 0; i < deferred.size(); ++i) {
                if (deferred[i].value <= done && (!deferred[i].ticket || done_ticket >= deferred[i].ticket) &&
                    reader_list_ready(deferred[i].reader_values)) {
                    ready_fns.push_back(std::move(deferred[i].fn));
                } else {
                    if (k != i)
                        deferred[k] = std::move(deferred[i]);
                    ++k;
                }
            }
            deferred.resize(k);
            st.retire_pending = deferred.size();
        }
    }
    if (!ready_fns.empty()) {
        ReclaimPayloads* prev_payloads = active_reclaim_payloads;
        active_reclaim_payloads = sink;
        for (auto& fn : ready_fns) {
            fn();
            sink->retired_fns.push_back(std::move(fn));
        }
        active_reclaim_payloads = prev_payloads;
    }
    arena_heap.drain_retired(&sink->retired_arena_blocks);
    if (!out_offlock && !pending_offlock_reclaim.empty())
        has_pending_offlock_reclaim.store(true, std::memory_order_release);
}

std::function<void()> GpuMemory::Impl::delete_record(RegionState* rs) {
    // Invoked under `state_mu` from reclaim() / shutdown() via type-erased std::function.
    return [this, rs]() HOST_NO_THREAD_SAFETY_ANALYSIS {
        if (lockfree_query_readers.load(std::memory_order_seq_cst) > 0) {
            pending_destroy.push_back(delete_record(rs));
            return;
        }
        states[rs->slot] = nullptr;
        note_device_span_change();
        free_slots.push_back(rs->slot);
        if (active_reclaim_payloads)
            active_reclaim_payloads->retired_regions.push_back(rs);
        else
            delete rs;
    };
}

void GpuMemory::Impl::retire(uint64_t value, std::function<void()> fn, uint64_t min_ticket) {
    std::vector<std::pair<VkSemaphore, uint64_t>> rvals;
    rvals.reserve(readers.size());
    for (const Reader& r : readers) {
        if (!r.timeline || !r.last_submitted)
            continue;
        const uint64_t target = r.retire_target ? r.retire_target() : r.last_submitted() + 1;
        if (target)
            rvals.push_back({r.timeline, target});
    }
    uint64_t ticket = min_ticket;
    if (submission_enqueued)
        ticket = std::max(ticket, submission_enqueued());
    deferred.push_back({value, std::move(rvals), ticket, std::move(fn)});
}

void GpuMemory::Impl::drain_faults(std::vector<GuardOp>&) {
    guard::Fault buf[256];
    while (guard::take_faults(buf, 256) > 0) {
    }
    st.guard_dropped = guard::dropped_faults();
}

void GpuMemory::Impl::record_violation_locked(const Violation& v) {
    ++st.violations_total;
    const ViolationSiteKey key{v.writer, v.pool, v.kind, v.read};
    ViolationSite& site = violation_sites[key];
    if (site.count == 0)
        site.first = v;
    site.last_address = v.address;
    ++site.count;
    if (site.count <= kMaxViolationsPerSite && violations.size() < kMaxRetainedViolations) {
        violations.push_back(v);
        return;
    }
    ++site.suppressed;
    ++st.violations_suppressed;
    if (!site.suppression_queued) {
        site.suppression_queued = true;
        pending_suppressions.push_back(v);
    }
}

std::string GpuMemory::Impl::describe_code_cached(uint64_t pc) {
    if (!opt.describe_code)
        return {};
    {
        host::os::CheckedLockGuard lk(desc_mu);
        auto it = code_desc_cache.find(pc);
        if (it != code_desc_cache.end())
            return it->second;
    }
    std::string text = opt.describe_code(pc);
    {
        host::os::CheckedLockGuard lk(desc_mu);
        code_desc_cache.emplace(pc, text);
    }
    return text;
}

void GpuMemory::Impl::print_new_violations() {
    std::vector<Violation> fresh;
    std::vector<Violation> suppressed;
    {
        StateLockGuard lk(state_mu);
        if (violations.size() > printed) {
            fresh.assign(violations.begin() + static_cast<long>(printed), violations.end());
            printed = violations.size();
        }
        suppressed.swap(pending_suppressions);
    }
    for (const auto& v : fresh) {
        const std::string text = describe_code_cached(v.writer);
        char qt[256];
        DIAG(mem_write_guard_fault, "access=%s va=%#llx pool=%s writer=%#llx text=%s", v.read ? "read" : "write",
             static_cast<unsigned long long>(v.address), v.pool, static_cast<unsigned long long>(v.writer),
             diag::quote(qt, sizeof qt, text.c_str()));
    }
    (void)suppressed;
}

FrameResolver::~FrameResolver() = default;

uint8_t* FrameResolver::map_writable_page(uint64_t page_number) {
    return map_writable_page(page_number, 0, static_cast<uint32_t>(kPage));
}

uint8_t* FrameResolver::map_writable_page(uint64_t page_number, uint32_t offset_in_page, uint32_t length) {
    return map_writable_page_impl(page_number, offset_in_page, length, /*already_pinned=*/false);
}

size_t FrameResolver::map_writable_pages_batch(const host::storage::PageResolveReq* reqs, uint8_t** out_ptrs,
                                               size_t count) {
    if (count == 0 || !reqs || !out_ptrs)
        return 0;
    if (count == 1) {
        out_ptrs[0] = map_writable_page_impl(reqs[0].page_number, reqs[0].offset_in_page, reqs[0].length, false);
        return out_ptrs[0] ? 1u : 0u;
    }

    // Batch pin_frames() into one xmem lock acquisition (with per-frame fallback only on partial failure) and resolve
    // all frames under a single GpuMemory::Impl::state_mu acquisition instead of locking/unlocking once per page.
    std::vector<uint64_t> well_formed_ids;
    std::vector<size_t> well_formed_idx;
    std::vector<uint8_t> pinned(count, 0);
    well_formed_ids.reserve(count);
    well_formed_idx.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        out_ptrs[i] = nullptr;
        if (host::mem::frame_id_well_formed(reqs[i].page_number)) {
            well_formed_ids.push_back(reqs[i].page_number);
            well_formed_idx.push_back(i);
        }
    }
    if (!well_formed_ids.empty()) {
        if (host::mem::pin_frames(well_formed_ids.data(), well_formed_ids.size())) {
            for (size_t idx : well_formed_idx)
                pinned[idx] = 1;
        } else {
            for (size_t k = 0; k < well_formed_ids.size(); ++k) {
                const uint64_t fid = well_formed_ids[k];
                if (host::mem::pin_frames(&fid, 1))
                    pinned[well_formed_idx[k]] = 1;
            }
        }
    }

    size_t resolved_ok = 0;
    StateLock lk(impl_.state_mu);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t page_number = reqs[i].page_number;
        if (!pinned[i]) {
            ++impl_.st.resolver_refused;
            impl_.trace("pin_refused frame=0x%llx", static_cast<unsigned long long>(page_number));
            continue;
        }
        const uint32_t f = static_cast<uint32_t>(host::mem::frame_index(page_number));
        FrameInfo& fi = impl_.frames[f];
        if (fi.tier2_placed)
            stop("storage resolver tried to pin frame 0x%llx which backs a live Tier 2 placed mapping (M9/M18)",
                 static_cast<unsigned long long>(page_number));
        uint64_t observed = 0;
        for (;;) {
            impl_.wait_detile_writer(lk, f, observed);
            if (fi.snapshot_readers > 0) {
                impl_.snapshot_cv.wait(lk, [&] { return impl_.frames[f].snapshot_readers == 0; });
                continue;
            }
            break;
        }
        impl_.note_frame_live_locked(f);
        if (fi.pins++ == 0)
            fi.pin_gen = fi.gen;
        ++impl_.st.pins;
        impl_.trace("pin frame=0x%llx off=0x%x len=0x%x gen=%u", static_cast<unsigned long long>(page_number),
                    reqs[i].offset_in_page, reqs[i].length, fi.gen);
        out_ptrs[i] = impl_.view + host::mem::frame_file_offset(page_number);
        ++resolved_ok;
    }
    return resolved_ok;
}

uint8_t* FrameResolver::map_writable_page_impl(uint64_t page_number, uint32_t offset_in_page, uint32_t length,
                                               bool already_pinned) {
    const bool ok =
        already_pinned || (host::mem::frame_id_well_formed(page_number) && host::mem::pin_frames(&page_number, 1));
    StateLock lk(impl_.state_mu);
    if (!ok) {
        ++impl_.st.resolver_refused;
        impl_.trace("pin_refused frame=0x%llx", static_cast<unsigned long long>(page_number));
        return nullptr;
    }
    const uint32_t f = static_cast<uint32_t>(host::mem::frame_index(page_number));
    FrameInfo& fi = impl_.frames[f];
    if (fi.tier2_placed)
        stop("storage resolver tried to pin frame 0x%llx which backs a live Tier 2 placed mapping (M9/M18)",
             static_cast<unsigned long long>(page_number));
    uint64_t observed = 0;
    for (;;) {
        impl_.wait_detile_writer(lk, f, observed);
        if (fi.snapshot_readers > 0) {
            impl_.snapshot_cv.wait(lk, [&] { return impl_.frames[f].snapshot_readers == 0; });
            continue;
        }
        break;
    }
    impl_.note_frame_live_locked(f);
    if (fi.pins++ == 0)
        fi.pin_gen = fi.gen;
    ++impl_.st.pins;
    impl_.trace("pin frame=0x%llx off=0x%x len=0x%x gen=%u", static_cast<unsigned long long>(page_number),
                offset_in_page, length, fi.gen);
    return impl_.view + host::mem::frame_file_offset(page_number);
}

} // namespace host::gfx::memory
