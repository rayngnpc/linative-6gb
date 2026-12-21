#include "diag/diag.h"
#include "diag/game_phases.h"
#include "gfx/vk_census.h"
#include "gfx/program_ids.h"
#include <cinttypes>
#include <fcntl.h>
#include <time.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "gfx/memory/gpu_wait.h"
#include "gfx/runtime_invariants.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_present_state.h"
#include "gfx/xg_layout.h"
#include "threads/guest_thread.h"

#include "gfx/vk_submit_internal.h"
#include "os/clock.h"
#include "os/file.h"
#include "os/thread.h"

namespace host::gfx {

namespace {
// The frame fence (the Signal after PresentX of present `frame`) reached the game's fence word at tsc.
void note_frame_fence_published(uint64_t frame, uint64_t tsc) {
    diag::phases::fence_published(frame, tsc); // the game-phase side: the render thread's wait ends after this
}
} // namespace

using namespace vk_submit_detail;

// ---------------------------------------------------------------- completion owner & fences
vk_detail::Retire vk_detail::CompletionState::acquire_retire() {
    std::lock_guard<std::mutex> lock(mutex);
    if (!retire_pool.empty()) {
        Retire r = std::move(retire_pool.back());
        retire_pool.pop_back();
        r.clear();
        return r;
    }
    return Retire{};
}

void vk_detail::CompletionState::release_retire(Retire&& r) {
    r.clear();
    std::lock_guard<std::mutex> lock(mutex);
    if (retire_pool.size() < 64)
        retire_pool.push_back(std::move(r));
}

void vk_detail::CompletionState::advance_completed_ticket_locked(uint64_t ticket) {
    if (!ticket)
        return;
    if (ticket == next_unretired_ticket) {
        ++next_unretired_ticket;
        while (!early_retired_tickets.empty()) {
            auto it = std::find(early_retired_tickets.begin(), early_retired_tickets.end(), next_unretired_ticket);
            if (it == early_retired_tickets.end())
                break;
            *it = early_retired_tickets.back();
            early_retired_tickets.pop_back();
            ++next_unretired_ticket;
        }
        completed_ticket.store(next_unretired_ticket - 1, std::memory_order_release);
    } else if (ticket > next_unretired_ticket) {
        early_retired_tickets.push_back(ticket);
    }
}

void vk_detail::CompletionState::advance_completed_ticket(uint64_t ticket) {
    std::lock_guard<std::mutex> lock(mutex);
    advance_completed_ticket_locked(ticket);
}

void vk_detail::CompletionState::wake_locked(VkDevice device) {
    if (waiting_mask == 0 || wake_signalled || wake_sem == VK_NULL_HANDLE)
        return;
    wake_signalled = true;
    const uint64_t next = ++wake_val;
    VkSemaphoreSignalInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    si.semaphore = wake_sem;
    si.value = next;
    (void)vkSignalSemaphore(device, &si);
    wake_signals.fetch_add(1, std::memory_order_relaxed);
}

void vk_detail::CompletionState::register_retire(VkDevice device, uint32_t vk_q, Retire&& entry) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (entry.lane_fence_target && entry.lane < kLogicalLanes && entry.vk_serial > lane_admitted_serial[entry.lane])
            lane_admitted_serial[entry.lane] = entry.vk_serial;
        in_flight[vk_q].push_back(std::move(entry));
        if (waiting_mask != 0 && !(waiting_mask & (1u << vk_q)))
            wake_locked(device);
    }
    wake_cv.notify_one();
}

void vk_detail::CompletionState::register_present_retire(VkDevice device, PresentRetire&& entry) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        present_in_flight.push_back(std::move(entry));
        if (waiting_mask != 0 && !(waiting_mask & kPresentWaitBit))
            wake_locked(device);
    }
    wake_cv.notify_one();
}

void vk_detail::CompletionState::request_stop(VkDevice device) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
        wake_locked(device);
    }
    wake_cv.notify_all();
}

void vk_detail::CompletionState::destroy_wake_semaphore(VkDevice device) {
    if (wake_sem != VK_NULL_HANDLE)
        vkDestroySemaphore(device, wake_sem, nullptr);
    wake_sem = VK_NULL_HANDLE;
    wake_val = 0;
    waiting_mask = 0;
    wake_signalled = false;
}

void vk_detail::CompletionState::begin_retiring() {
    std::lock_guard<std::mutex> lock(mutex);
    ++retiring;
}

void vk_detail::CompletionState::finish_retiring() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        --retiring;
    }
    settled_cv.notify_all();
}

bool vk_detail::CompletionState::all_queues_idle_locked(uint32_t vk_queue_count) const noexcept {
    for (uint32_t q = 0; q < vk_queue_count; ++q)
        if (!in_flight[q].empty())
            return false;
    return present_in_flight.empty();
}

void vk_detail::CompletionState::register_fence(const std::shared_ptr<FenceState>& fence,
                                                const std::atomic<bool>& device_lost) {
    uint64_t wake_mask = 0;
    {
        std::lock_guard<std::mutex> lock(mutex);
        live_fences.push_back(fence);
        if (device_lost.load(std::memory_order_acquire) && fence && fence->word)
            wake_mask |= fence_wake_table().publish_deferred(fence->word, UINT64_MAX);
    }
    fence_wake_table().flush_wakes(wake_mask);
}

void vk_detail::CompletionState::unregister_fence(const std::shared_ptr<FenceState>& fence) {
    std::lock_guard<std::mutex> lock(mutex);
    FenceWord* w = fence ? fence->word : nullptr;
    if (fence)
        fence->word = nullptr; // invalidates every queued, parked, in-flight, and pre-fence signal holding `fence`
    live_fences.erase(std::remove(live_fences.begin(), live_fences.end(), fence), live_fences.end());
    if (w)
        fence_waiters.erase(std::remove_if(fence_waiters.begin(), fence_waiters.end(),
                                           [&](const FenceWaiter& fw) { return fw.fence == w; }),
                            fence_waiters.end());
}

void vk_detail::CompletionState::run_ready_fence_waiters_locked(std::vector<std::function<void()>>& out) {
    for (size_t i = 0; i < fence_waiters.size();) {
        if (fence_waiters[i].fence->load(std::memory_order_acquire) >= fence_waiters[i].value) {
            out.push_back(std::move(fence_waiters[i].fn));
            fence_waiters[i] = std::move(fence_waiters.back());
            fence_waiters.pop_back();
        } else {
            ++i;
        }
    }
}

void vk_detail::CompletionState::publish_lane_pending_locked(uint32_t lane, const std::atomic<bool>& device_lost,
                                                             uint64_t& wake_mask) {
    auto& pending = lane_pre_fence_pending[lane];
    if (pending.empty())
        return;
    const uint64_t retired = lane_retired_serial[lane];
    size_t keep = 0;
    for (size_t i = 0; i < pending.size(); ++i) {
        if (pending[i].target_serial <= retired) {
            const bool live = pending[i].fence && pending[i].fence->word != nullptr;
            wake_mask |= publish_fence_locked(pending[i].fence, pending[i].value, device_lost);
            if (live && pending[i].frame_fence)
                note_frame_fence_published(pending[i].frame_fence, diag::tl::now());
        } else {
            if (keep != i)
                pending[keep] = std::move(pending[i]);
            ++keep;
        }
    }
    pending.resize(keep);
}

void vk_detail::CompletionState::finish_entry_locked(Retire& r, std::atomic<uint32_t>& q_queued,
                                                     const std::atomic<bool>& device_lost, uint64_t& wake_mask) {
    uint64_t t = 0;
    bool any_live = false;
    for (auto& rf : r.fences) {
        const bool live = rf.fence && rf.fence->word != nullptr;
        wake_mask |= publish_fence_locked(rf.fence, rf.value, device_lost);
        if (live) {
            any_live = true;
            if (rf.frame_fence) {
                if (!t)
                    t = diag::tl::now();
                r.fence_published_tsc = t;
                note_frame_fence_published(rf.frame_fence, t);
            }
        }
    }
    if (!r.fences.empty()) {
        if (!t)
            t = diag::tl::now();
        if (any_live && r.frame_fence && !r.fence_published_tsc) {
            r.fence_published_tsc = t;
            note_frame_fence_published(r.frame_fence, t);
        }
        static constinit diag::tl::Site site{"fence published", __FILE__, __LINE__, diag::tl::Ch::submit,
                                             diag::tl::Bucket::none};
        if (diag::tl::enabled(diag::tl::Ch::submit)) // the flow of the submission it completes ends here
            diag::tl::emit(site, diag::tl::Kind::FlowIn, t, 0, 0, r.exec_ticket);
    }
    if (r.lane_fence_target && r.lane < kLogicalLanes) {
        if (r.vk_serial > lane_retired_serial[r.lane])
            lane_retired_serial[r.lane] = r.vk_serial;
        publish_lane_pending_locked(r.lane, device_lost, wake_mask);
    }
    advance_completed_ticket_locked(r.serial);
    for (uint64_t extra_serial : r.extra_serials)
        advance_completed_ticket_locked(extra_serial);
    if (r.finished_items)
        q_queued.fetch_sub(r.finished_items, std::memory_order_acq_rel);
}

bool vk_detail::CompletionState::signal_lane_fence(uint32_t lane, uint32_t vk_q, std::shared_ptr<FenceState> fence,
                                                   uint64_t value, const std::atomic<bool>& device_lost,
                                                   std::vector<std::function<void()>>& out_ready, uint64_t frame_fence,
                                                   uint64_t present_submit_seq,
                                                   const PrePublishFrameFenceFn& pre_publish_frame_fence) {
    uint64_t wake_mask = 0;
    {
        std::unique_lock<std::mutex> rl(mutex);
        const uint64_t target = lane_admitted_serial[lane];
        if (device_lost.load(std::memory_order_acquire) || target == 0 || target <= lane_retired_serial[lane]) {
            if (pre_publish_frame_fence && frame_fence != 0 && fence && fence->word &&
                !device_lost.load(std::memory_order_acquire)) {
                rl.unlock();
                pre_publish_frame_fence(lane, frame_fence, present_submit_seq);
                rl.lock();
            }
            const bool live = fence && fence->word != nullptr;
            wake_mask |= publish_fence_locked(fence, value, device_lost);
            if (live && frame_fence && !device_lost.load(std::memory_order_acquire))
                note_frame_fence_published(frame_fence, diag::tl::now());
            run_ready_fence_waiters_locked(out_ready);
        } else {
            // Bind strictly to `target` in `in_flight[vk_q]` (sorted in strictly ascending `vk_serial` order) so
            // unrelated or gated peer lanes sharing `vk_q` cannot delay this fence. If `target` has already been
            // dequeued by completion_thread_ into pre-fence callback drain, park the signal in
            // `lane_pre_fence_pending[lane]` until `lane_retired_serial[lane]` reaches `target`.
            Retire* target_entry = nullptr;
            for (auto it = in_flight[vk_q].rbegin(); it != in_flight[vk_q].rend(); ++it) {
                if (it->vk_serial == target) {
                    target_entry = &(*it);
                    break;
                }
                if (it->vk_serial < target)
                    break;
            }
            if (target_entry) {
                target_entry->fences.push_back({std::move(fence), value, frame_fence, present_submit_seq, false});
                if (frame_fence)
                    target_entry->frame_fence = frame_fence;
                return false;
            }
            lane_pre_fence_pending[lane].push_back(
                {target, std::move(fence), value, frame_fence, present_submit_seq, false});
            return false;
        }
    }
    fence_wake_table().flush_wakes(wake_mask);
    return true;
}

void vk_detail::CompletionState::signal_fence_immediate(FenceWord* fence, uint64_t value,
                                                        const std::atomic<bool>& device_lost,
                                                        std::vector<std::function<void()>>& out_ready) {
    uint64_t wake_mask = 0;
    {
        std::lock_guard<std::mutex> rl(mutex);
        wake_mask |= publish_fence_locked(fence, value, device_lost);
        run_ready_fence_waiters_locked(out_ready);
    }
    fence_wake_table().flush_wakes(wake_mask);
}

void vk_detail::CompletionState::signal_fence_immediate(const std::shared_ptr<FenceState>& fence, uint64_t value,
                                                        const std::atomic<bool>& device_lost,
                                                        std::vector<std::function<void()>>& out_ready) {
    uint64_t wake_mask = 0;
    {
        std::lock_guard<std::mutex> rl(mutex);
        wake_mask |= publish_fence_locked(fence, value, device_lost);
        run_ready_fence_waiters_locked(out_ready);
    }
    fence_wake_table().flush_wakes(wake_mask);
}

bool vk_detail::CompletionState::wait_fence(FenceWord* fence, uint64_t value, const std::atomic<bool>& device_lost) {
    if (device_lost.load(std::memory_order_acquire))
        return false;
    if (fence->load(std::memory_order_acquire) >= value)
        return true;
    const GuestThread::WaitScope note("a fence value from the card (the object is the value)", value,
                                      diag::tl::Bucket::wait_gpu);
    std::unique_lock<std::mutex> lock(mutex);
    fence_waiter_count.fetch_add(1u, std::memory_order_seq_cst);
    fence_cv.wait(lock, [&] {
        return fence->load(std::memory_order_acquire) >= value || device_lost.load(std::memory_order_acquire);
    });
    fence_waiter_count.fetch_sub(1u, std::memory_order_release);
    return !device_lost.load(std::memory_order_acquire);
}

void vk_detail::CompletionState::when_fence_reaches(FenceWord* fence, uint64_t value,
                                                    std::function<void()> on_complete) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (fence->load(std::memory_order_acquire) < value) {
            fence_waiters.push_back({fence, value, std::move(on_complete)});
            return;
        }
    }
    on_complete();
}

void vk_detail::CompletionState::publish_device_lost(uint32_t vk_queue_count, const std::atomic<bool>& device_lost,
                                                     std::vector<std::function<void()>>& out_ready) {
    {
        std::lock_guard<std::mutex> lock(mutex);
        uint64_t ignored_mask = 0;
        for (const auto& f : live_fences)
            if (f && f->word)
                ignored_mask |= fence_wake_table().publish_deferred(f->word, UINT64_MAX);
        for (uint32_t q = 0; q < vk_queue_count; ++q)
            for (auto& r : in_flight[q]) {
                for (Recording* rec : r.recordings)
                    rec->ts_reserved.store(false, std::memory_order_release);
                for (auto& rf : r.fences)
                    ignored_mask |= publish_fence_locked(rf.fence, rf.value, device_lost);
            }
        for (uint32_t lane = 0; lane < kLogicalLanes; ++lane) {
            for (auto& p : lane_pre_fence_pending[lane])
                ignored_mask |= publish_fence_locked(p.fence, p.value, device_lost);
            lane_pre_fence_pending[lane].clear();
        }
        (void)ignored_mask;
        run_ready_fence_waiters_locked(out_ready);
    }
    fence_wake_table().wake_all_slots();
}

vk_detail::CompletionState::DetachedBatch
vk_detail::CompletionState::detach_through(uint32_t q, uint64_t vk_serial, std::atomic<uint32_t>& q_queued,
                                           const std::atomic<bool>& device_lost, bool defer_frame_fence_for_check) {
    DetachedBatch batch;
    uint64_t wake_mask = 0;
    {
        std::lock_guard<std::mutex> lock(mutex);
        while (!in_flight[q].empty() && in_flight[q].front().vk_serial <= vk_serial) {
            batch.done.push_back(std::move(in_flight[q].front()));
            in_flight[q].pop_front();
        }
        bool lane_deferred[kLogicalLanes]{};
        const bool check_ff = defer_frame_fence_for_check && !device_lost.load(std::memory_order_acquire);
        for (size_t i = 0; i < batch.done.size(); ++i) {
            Retire& r = batch.done[i];
            r.published = false;
            bool entry_has_pre = !r.pre_fence_callbacks.empty() || !r.retired_cell_writes.empty() ||
                                 !r.retired_dword_writes.empty() || !r.retired_timestamps.empty();
            if (__builtin_expect(check_ff, 0)) {
                for (auto& rf : r.fences) {
                    const bool live = (rf.frame_fence != 0 && rf.fence && rf.fence->word != nullptr);
                    rf.pre_publish_live = live;
                    if (live)
                        entry_has_pre = true;
                }
                if (!entry_has_pre && r.lane_fence_target && r.lane < kLogicalLanes) {
                    for (const auto& p : lane_pre_fence_pending[r.lane]) {
                        if (p.target_serial <= r.vk_serial && p.frame_fence != 0 && p.fence && p.fence->word) {
                            entry_has_pre = true;
                            break;
                        }
                    }
                }
            }
            // Same-queue cross-lane dependency: if `r` waited on an earlier entry on queue `q` whose pre-fence host
            // stores have not yet drained (currently deferred in `batch.done`), defer `r` and its lane too.
            const bool dep_deferred = batch.has_pre_fence && r.dep_queue_serial[q] > pre_fence_drained_serial[q];
            if (entry_has_pre)
                batch.has_pre_fence = true;
            if (entry_has_pre || dep_deferred ||
                (r.lane_fence_target && r.lane < kLogicalLanes && lane_deferred[r.lane])) {
                if (r.lane_fence_target && r.lane < kLogicalLanes)
                    lane_deferred[r.lane] = true;
                continue;
            }
            finish_entry_locked(r, q_queued, device_lost, wake_mask);
            r.published = true;
            batch.published_any_early = true;
        }
        if (batch.has_pre_fence) {
            batch.pre_fence_hook = pre_fence_test_hook;
            if (batch.published_any_early)
                run_ready_fence_waiters_locked(batch.early_ready);
        } else {
            if (!batch.done.empty() && batch.done.back().vk_serial > pre_fence_drained_serial[q])
                pre_fence_drained_serial[q] = batch.done.back().vk_serial;
            batch.completed_ticket = completed_ticket.load(std::memory_order_acquire);
            run_ready_fence_waiters_locked(batch.ready);
        }
        ++retiring;
    }
    fence_wake_table().flush_wakes(wake_mask);
    return batch;
}

void vk_detail::CompletionState::drain_pre_fence_and_publish(
    VkDevice device, uint32_t q, DetachedBatch& batch, std::atomic<uint32_t>& q_queued,
    const std::atomic<bool>& device_lost, std::mutex& cell_host_mu, const std::atomic<uint64_t>* cell_gens,
    uint32_t cell_count, uint64_t& out_timestamps_written, uint64_t& out_cells_written,
    const std::function<void(const char*, uint32_t, uint64_t)>& on_device_lost,
    const std::function<void(uint32_t, uint64_t, VkResult)>& on_query_error,
    const PrePublishFrameFenceFn& pre_publish_frame_fence) {
    if (batch.published_any_early) {
        notify_fence_waiters();
        for (auto& fn : batch.early_ready)
            fn();
    }
    // Host-side timestamp readbacks (slot 72 flag 1), sync-cell CPU publication (slot 72 flag 0), host-only marker
    // stores (slot 71), and CPU readback re-tiles (slot 62) must finish writing into guest memory BEFORE any fence
    // signalled at or after this submission is published, so fence waiters never observe stale or partial bytes.
    if (batch.pre_fence_hook)
        batch.pre_fence_hook();
    std::function<VkResult(VkDevice, VkQueryPool, uint32_t, uint32_t, uint64_t*)> ts_hook;
    {
        std::lock_guard<std::mutex> lock(mutex);
        ts_hook = ts_query_hook_for_test;
    }
    uint64_t ts_buf[Recording::kTimestampsPerPool];
    const bool lost = device_lost.load(std::memory_order_acquire);
    for (Retire& r : batch.done) {
        if (!lost && device != VK_NULL_HANDLE && !r.retired_timestamps.empty()) {
            const auto& ts = r.retired_timestamps;
            size_t i = 0;
            while (i < ts.size()) {
                const VkQueryPool pool = ts[i].pool;
                const uint32_t first_q = ts[i].query;
                uint32_t count = 1;
                while (i + count < ts.size() && count < Recording::kTimestampsPerPool && ts[i + count].pool == pool &&
                       ts[i + count].query == first_q + count)
                    ++count;
                const VkResult qr =
                    ts_hook
                        ? ts_hook(device, pool, first_q, count, ts_buf)
                        : vkGetQueryPoolResults(device, pool, first_q, count, size_t(count) * sizeof(uint64_t), ts_buf,
                                                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
                if (qr == VK_SUCCESS) {
                    for (uint32_t k = 0; k < count; ++k) {
                        if (ts[i + k].dst_va != 0)
                            __atomic_store_n(reinterpret_cast<uint64_t*>(ts[i + k].dst_va), ts_buf[k],
                                             __ATOMIC_RELEASE);
                    }
                    out_timestamps_written += count;
                } else if (qr == VK_ERROR_DEVICE_LOST) {
                    // Never publish a successful fence after VK_ERROR_DEVICE_LOST: route through device-loss handler.
                    if (on_device_lost)
                        on_device_lost("vkGetQueryPoolResults.timestamp", q, r.vk_serial);
                    return;
                } else {
                    // Any other timestamp readback error MUST stop loudly BEFORE publishing the affected fence.
                    if (on_query_error)
                        on_query_error(q, r.vk_serial, qr);
                    return;
                }
                i += count;
            }
        }
        // Release per-recording timestamp reservation strictly AFTER vkGetQueryPoolResults completes and BEFORE
        // publishing guest fences so an immediate re-execution upon fence observation never trips a false stop.
        for (Recording* rec : r.recordings) {
            if (rec->ts_reserved.load(std::memory_order_relaxed))
                rec->ts_reserved.store(false, std::memory_order_release);
        }
        if (!lost) {
            if (!r.retired_cell_writes.empty()) {
                std::lock_guard<std::mutex> clk(cell_host_mu);
                for (const auto& cw : r.retired_cell_writes) {
                    if (cw.cell_va == 0)
                        continue;
                    if (cell_gens && cw.cell_idx < cell_count &&
                        cell_gens[cw.cell_idx].load(std::memory_order_acquire) != cw.gen)
                        continue; // AllocCell reused this cell in a newer generation: do not overwrite its zero!
                    auto* p = reinterpret_cast<uint64_t*>(cw.cell_va);
                    uint64_t cur = __atomic_load_n(p, __ATOMIC_ACQUIRE);
                    while (cur < cw.value &&
                           !__atomic_compare_exchange_n(p, &cur, cw.value, true, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
                    }
                    ++out_cells_written;
                }
            }
            for (const auto& dw : r.retired_dword_writes) {
                if (dw.dst_va != 0)
                    __atomic_store_n(reinterpret_cast<uint32_t*>(dw.dst_va), dw.value, __ATOMIC_RELEASE);
            }
        }
        for (auto& fn : r.pre_fence_callbacks)
            fn();
    }
    // Checking-mode pre-publish frame-fence verification: runs strictly BEFORE `finish_entry_locked` stores fence words
    // so waiters cannot wake before the host/GPU snapshot is taken. Uses `pre_publish_live` captured under `mutex` so
    // `FenceState::word` is never read unlocked while `unregister_fence` mutates it.
    if (__builtin_expect(pre_publish_frame_fence && !device_lost.load(std::memory_order_acquire), 0)) {
        for (size_t i = 0; i < batch.done.size(); ++i) {
            if (batch.done[i].published)
                continue;
            const Retire& r = batch.done[i];
            for (const auto& rf : r.fences) {
                if (rf.pre_publish_live)
                    pre_publish_frame_fence(r.lane, rf.frame_fence, rf.present_submit_seq);
            }
        }
    }
    uint64_t wake_mask = 0;
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (__builtin_expect(pre_publish_frame_fence && !device_lost.load(std::memory_order_acquire), 0)) {
            uint64_t max_lane_serial[kLogicalLanes]{};
            for (size_t i = 0; i < batch.done.size(); ++i) {
                if (batch.done[i].published)
                    continue;
                const Retire& r = batch.done[i];
                if (r.lane_fence_target && r.lane < kLogicalLanes && r.vk_serial > max_lane_serial[r.lane])
                    max_lane_serial[r.lane] = r.vk_serial;
            }
            struct PendingCheck {
                uint32_t lane = 0;
                uint64_t frame_fence = 0;
                uint64_t present_submit_seq = 0;
            };
            for (;;) {
                std::vector<PendingCheck> pending_ff;
                for (uint32_t lane = 0; lane < kLogicalLanes; ++lane) {
                    const uint64_t target_ret = std::max(lane_retired_serial[lane], max_lane_serial[lane]);
                    if (!target_ret)
                        continue;
                    for (auto& p : lane_pre_fence_pending[lane]) {
                        if (!p.pre_publish_checked && p.target_serial <= target_ret && p.frame_fence != 0 && p.fence &&
                            p.fence->word) {
                            p.pre_publish_checked = true;
                            pending_ff.push_back({lane, p.frame_fence, p.present_submit_seq});
                        }
                    }
                }
                if (pending_ff.empty())
                    break;
                lock.unlock();
                for (const PendingCheck& pc : pending_ff)
                    pre_publish_frame_fence(pc.lane, pc.frame_fence, pc.present_submit_seq);
                lock.lock();
                if (device_lost.load(std::memory_order_acquire))
                    break;
            }
        }
        if (!batch.done.empty() && batch.done.back().vk_serial > pre_fence_drained_serial[q])
            pre_fence_drained_serial[q] = batch.done.back().vk_serial;
        for (size_t i = 0; i < batch.done.size(); ++i) {
            if (batch.done[i].published)
                continue;
            finish_entry_locked(batch.done[i], q_queued, device_lost, wake_mask);
            batch.done[i].published = true;
        }
        batch.completed_ticket = completed_ticket.load(std::memory_order_acquire);
        run_ready_fence_waiters_locked(batch.ready);
    }
    fence_wake_table().flush_wakes(wake_mask);
}

void VkDeviceContext::register_fence(const std::shared_ptr<FenceState>& fence) {
    completion_.register_fence(fence, device_lost_);
}

void VkDeviceContext::unregister_fence(const std::shared_ptr<FenceState>& fence) {
    completion_.unregister_fence(fence);
}

void VkDeviceContext::signal_fence_cpu(FenceWord* fence, uint64_t value) {
    std::vector<std::function<void()>> ready;
    completion_.signal_fence_immediate(fence, value, device_lost_, ready);
    completion_.fence_cv.notify_all();
    notify_parked_lanes();
    for (auto& fn : ready)
        fn();
}

bool VkDeviceContext::wait_fence(FenceWord* fence, uint64_t value) {
    return completion_.wait_fence(fence, value, device_lost_);
}

void VkDeviceContext::when_fence_reaches(FenceWord* fence, uint64_t value, std::function<void()> on_complete) {
    completion_.when_fence_reaches(fence, value, std::move(on_complete));
}

// VK_EXT_device_fault's addresses and vendor records, printed and returned (valid only once the device is lost).
std::vector<std::pair<uint64_t, uint64_t>> VkDeviceContext::report_device_fault(FILE* out) {
    std::vector<std::pair<uint64_t, uint64_t>> fault_addrs;
    if (!procs_.get_device_fault_info)
        std::fputs("  VK_EXT_device_fault unavailable\n", out);
    if (procs_.get_device_fault_info) {
        VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
        const VkResult query = procs_.get_device_fault_info(device_, &counts, nullptr);
        if (query != VK_SUCCESS)
            std::fprintf(out, "  vkGetDeviceFaultInfoEXT(counts): VkResult %d\n", int(query));
        else {
            std::vector<VkDeviceFaultAddressInfoEXT> addrs(counts.addressInfoCount);
            std::vector<VkDeviceFaultVendorInfoEXT> vinfos(counts.vendorInfoCount);
            VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
            info.pAddressInfos = addrs.data();
            info.pVendorInfos = vinfos.data();
            // The vendor binary (NVIDIA: a GPU crash dump for Nsight Graphics) only with the RTX 30/40 probe.
            std::vector<uint8_t> vendor_binary(fault_vendor_binary_ ? size_t(counts.vendorBinarySize) : 0);
            if (vendor_binary.empty())
                counts.vendorBinarySize = 0; // only address and vendor records requested
            else
                info.pVendorBinaryData = vendor_binary.data();
            // VK_INCOMPLETE: more records than the first call counted; what was written is still the fault's.
            if (const VkResult r = procs_.get_device_fault_info(device_, &counts, &info);
                r == VK_SUCCESS || r == VK_INCOMPLETE) {
                std::fprintf(out, "  VK_EXT_device_fault: %s (addrs=%u vendor=%u)\n", info.description,
                             counts.addressInfoCount, counts.vendorInfoCount);
                auto fault_addr_type_name = [](VkDeviceFaultAddressTypeEXT t) noexcept -> const char* {
                    switch (t) {
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT:
                        return "NONE";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT:
                        return "READ_INVALID";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT:
                        return "WRITE_INVALID";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT:
                        return "EXECUTE_INVALID";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT:
                        return "INSTRUCTION_POINTER_UNKNOWN";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT:
                        return "INSTRUCTION_POINTER_INVALID";
                    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT:
                        return "INSTRUCTION_POINTER_FAULT";
                    default:
                        return "UNKNOWN";
                    }
                };
                for (uint32_t ai = 0; ai < counts.addressInfoCount; ++ai) {
                    const auto& a = addrs[ai];
                    std::fprintf(out, "    fault_addr[%u]: type=%d(%s) addr=0x%llx precision=0x%llx\n", ai,
                                 int(a.addressType), fault_addr_type_name(a.addressType),
                                 static_cast<unsigned long long>(a.reportedAddress),
                                 static_cast<unsigned long long>(a.addressPrecision));
                    const bool is_shader_ip =
                        a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT ||
                        a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT ||
                        a.addressType == VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT;
                    if (is_shader_ip) {
                        std::fprintf(out, "      shader instruction pointer (not a guest/device data VA)\n");
                        continue;
                    }
                    fault_addrs.emplace_back(a.reportedAddress, a.addressPrecision);
                    fault_history_.dump_for_va(a.reportedAddress, a.addressPrecision, snapshot_queues(), out);
                    std::fprintf(out, "      gpu_memory(dev): %s\n",
                                 gpu_memory_.describe_device_va(a.reportedAddress).c_str());
                    const std::string gdesc = gpu_memory_.describe_va(a.reportedAddress);
                    if (gdesc.find("no console region") == std::string::npos)
                        std::fprintf(out, "      gpu_memory(guest): %s\n", gdesc.c_str());
                }
                if (!vendor_binary.empty()) {
                    const size_t n = std::min<size_t>(vendor_binary.size(), size_t(counts.vendorBinarySize));
                    const os::Fd fd = diag::create_file("gpu", "device-fault-vendor.bin");
                    bool written = false;
                    if (fd != os::kNoFd) {
                        if (FILE* f = os::stream_of(fd, "wb")) {
                            written = std::fwrite(vendor_binary.data(), 1, n, f) == n;
                            written = std::fclose(f) == 0 && written;
                        } else
                            os::close(fd);
                    }
                    std::fprintf(out, "  vendor binary: %zu bytes%s\n", n,
                                 written ? " in gpu/device-fault-vendor.bin" : " (not saved)");
                } else if (fault_vendor_binary_)
                    std::fputs("  vendor binary: none reported\n", out);
                for (uint32_t vi = 0; vi < counts.vendorInfoCount; ++vi) {
                    const auto& v = vinfos[vi];
                    std::fprintf(out, "    vendor_fault[%u]: code=0x%llx data=0x%llx %s\n", vi,
                                 static_cast<unsigned long long>(v.vendorFaultCode),
                                 static_cast<unsigned long long>(v.vendorFaultData), v.description);
                }
            } else
                std::fprintf(out, "  vkGetDeviceFaultInfoEXT(info): VkResult %d\n", int(r));
        }
    }
    std::fflush(out);
    return fault_addrs;
}

void VkDeviceContext::dump_in_flight_diagnostic(FILE* out, bool lost, const char* reason, uint32_t stall_q,
                                                uint64_t stall_target, uint64_t stall_counter) {
    std::fprintf(out, "[gfx] %s: q=%u target=%llu counter=%llu\n", reason, stall_q,
                 static_cast<unsigned long long>(stall_target), static_cast<unsigned long long>(stall_counter));
    std::vector<std::pair<uint64_t, uint64_t>> fault_addrs;
    if (lost)
        fault_addrs = report_device_fault(out);
    {
        std::fprintf(out,
                     "  host BDA: safe_page=0x%llx zero_span=0x%llx fault_buf=0x%llx "
                     "res_heap=0x%llx smp_heap=0x%llx root_tables=0x%llx\n",
                     static_cast<unsigned long long>(safe_page_.word_address()),
                     static_cast<unsigned long long>(safe_page_.zero_span_address()),
                     static_cast<unsigned long long>(safe_page_.fault_buffer_address()),
                     static_cast<unsigned long long>(heaps_.resource_address()),
                     static_cast<unsigned long long>(heaps_.sampler_address()),
                     static_cast<unsigned long long>(root_tables_.gpu(0)));
        if (caps_.native_rt)
            std::fprintf(out, "  %s\n", format_rt_manager_stats_lockfree(rt_manager_).c_str());
        if (!lost) {
            const SubmitStats st = stats();
            if (st.first_exec_late_lists || st.repeat_replay_lists || st.top_replayed_count)
                std::fprintf(out, "  %s\n", format_close_lag_stats(st).c_str());
            if (st.rt_consumer_waits_elided || st.tlas_pub_waits_elided || st.fixup_async_waits_elided ||
                st.completed_cell_waits_elided || st.mem_waits_total) {
                std::fprintf(out,
                             "  wait narrowing: rt_consumer_elided=%llu tlas_pub_elided=%llu fixup_async_elided=%llu "
                             "completed_cell_elided=%llu mem_waits_elided=%llu/%llu (rt_reader_waits=%llu "
                             "fixup_async_waits=%llu/%llu)\n",
                             static_cast<unsigned long long>(st.rt_consumer_waits_elided),
                             static_cast<unsigned long long>(st.tlas_pub_waits_elided),
                             static_cast<unsigned long long>(st.fixup_async_waits_elided),
                             static_cast<unsigned long long>(st.completed_cell_waits_elided),
                             static_cast<unsigned long long>(st.mem_waits_elided),
                             static_cast<unsigned long long>(st.mem_waits_total),
                             static_cast<unsigned long long>(st.rt_reader_waits),
                             static_cast<unsigned long long>(st.fixup_async_reader_waits),
                             static_cast<unsigned long long>(st.fixup_async_wait_batches));
            }
        }
        uint64_t lost_faults = 0;
        if (lost && guard_slot_)
            safe_page_.report_descriptor_guards(true);
        const auto rf = safe_page_.snapshot_faults(&lost_faults);
        if (lost)
            safe_page_.report_faults_from(rf, lost_faults, false);
        AddressFault first_f{};
        const bool has_first = safe_page_.first_fault(first_f);
        if (!rf.empty() || lost_faults || has_first) {
            std::fprintf(out, "  shader faults (%zu, total=%llu, lost=%llu):", rf.size(),
                         static_cast<unsigned long long>(safe_page_.total_faults()),
                         static_cast<unsigned long long>(lost_faults));
            if (has_first)
                std::fprintf(out, " first=[prog=0x%x(%s) addr=0x%llx flags=0x%x]", first_f.program,
                             program_hashes_for_id(first_f.program).c_str(),
                             static_cast<unsigned long long>(first_f.address), first_f.flags);
            for (size_t fi = 0; fi < rf.size() && fi < 8; ++fi)
                std::fprintf(out, " [prog=0x%x(%s) addr=0x%llx flags=0x%x]", rf[fi].program,
                             program_hashes_for_id(rf[fi].program).c_str(),
                             static_cast<unsigned long long>(rf[fi].address), rf[fi].flags);
            std::fprintf(out, "\n");
        }
    }
    if (const std::string nb = format_native_buffer_stats(); !nb.empty())
        std::fprintf(out, "  %s\n", nb.c_str());
    for (const AddressFault& f : safe_page_.fault_history())
        std::fprintf(out, "  shader history: prog=%s id=%#x addr=%#" PRIx64 " flags=%#x\n",
                     program_hashes_for_id(f.program).c_str(), f.program, f.address, f.flags);
    // A queue can lose the device before the host publishes its Retire, or while the completion lock is held.
    // Preserve the most recent GPU-written markers even when no in-flight recording can be walked.
    if (lost && breadcrumbs_.map) {
        const uint32_t end = breadcrumbs_.next.load(std::memory_order_acquire);
        for (uint32_t i = std::min(end, 64u); i > 0; --i) {
            const uint32_t slot = (end - i) % vk_detail::kBreadcrumbSlots;
            const volatile Breadcrumb& marker = breadcrumbs_.map[slot];
            std::fprintf(out, "  breadcrumb slot=%u rec=%u finished=%u\n", slot, marker.rec_id, marker.finished);
        }
    }
    struct CheckpointTarget {
        uint32_t rec_id = 0;
        uint32_t min_op = UINT32_MAX;
        uint32_t max_op = 0;
    };
    std::vector<CheckpointTarget> cp_targets;
    if (procs_.get_queue_checkpoint_data_nv) {
        for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
            uint32_t n = 0;
            procs_.get_queue_checkpoint_data_nv(queues_[qi], &n, nullptr);
            if (!n)
                continue;
            std::vector<VkCheckpointDataNV> data(n, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
            procs_.get_queue_checkpoint_data_nv(queues_[qi], &n, data.data());
            std::fprintf(out, "  q%u NV checkpoints (%u):", qi, n);
            for (uint32_t ci = 0; ci < n; ++ci) {
                const uint64_t m = uint64_t(reinterpret_cast<uintptr_t>(data[ci].pCheckpointMarker));
                const uint32_t rec_id = uint32_t(m >> 36);
                const uint32_t op_i = uint32_t((m >> 12) & 0xFFFFFFu);
                const uint32_t cmd_op = uint32_t((m >> 4) & 0xFFu);
                const uint32_t ph = uint32_t(m & 0xFu);
                const char* phs = ph == 0 ? "before" : ph == 1 ? "after" : ph == 2 ? "end_rend" : "?";
                std::fprintf(out, " [stage=0x%x rec=%u op=%u cmd=%u %s]", uint32_t(data[ci].stage), rec_id, op_i,
                             cmd_op, phs);
                if (rec_id) {
                    auto it = std::find_if(cp_targets.begin(), cp_targets.end(),
                                           [&](const CheckpointTarget& t) { return t.rec_id == rec_id; });
                    if (it == cp_targets.end())
                        cp_targets.push_back({rec_id, op_i, op_i});
                    else {
                        it->min_op = std::min(it->min_op, op_i);
                        it->max_op = std::max(it->max_op, op_i);
                    }
                }
            }
            std::fprintf(out, "\n");
        }
    }
    std::fflush(out);
    for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
        uint64_t qv = 0;
        if (timelines_[qi])
            (void)vkGetSemaphoreCounterValue(device_, timelines_[qi], &qv);
        std::fprintf(
            out, "  queue %u: counter=%llu completed=%llu submitted=%llu vk_sub=%llu\n", qi,
            static_cast<unsigned long long>(qv),
            static_cast<unsigned long long>(q_completed_[qi].load(std::memory_order_acquire)),
            static_cast<unsigned long long>(q_submitted_[qi].load(std::memory_order_acquire)),
            static_cast<unsigned long long>(q_vk_submitted_[qi].load(std::memory_order_acquire) & ~kDirectLost));
    }
    {
        std::unique_lock rl(completion_.mutex, std::try_to_lock);
        if (!rl) {
            std::fputs("  in-flight recordings unavailable: completion lock held\n", out);
            return;
        }
        report_breadcrumbs(out, lost, fault_addrs);
        if (!cp_targets.empty()) {
            for (const CheckpointTarget& cp : cp_targets) {
                for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
                    for (size_t ei = 0; ei < completion_.in_flight[qi].size(); ++ei) {
                        const Retire& front = completion_.in_flight[qi][ei];
                        for (size_t ri = 0; ri < front.recordings.size(); ++ri) {
                            const Recording* rec = front.recordings[ri];
                            if (rec->diag_rec_id != cp.rec_id)
                                continue;
                            std::fprintf(out,
                                         "  checkpoint target q%u entry[%zu/%zu] vk_serial=%llu rec[%zu] (id=%u) "
                                         "ops=[%u..%u]: segs=%zu\n",
                                         qi, ei, completion_.in_flight[qi].size(),
                                         static_cast<unsigned long long>(front.vk_serial), ri, rec->diag_rec_id,
                                         cp.min_op, cp.max_op, rec->segments.size());
                            if (lost) {
                                // Summary of every distinct PSO active inside the checkpoint window.
                                std::vector<std::tuple<const void*, uint32_t, uint32_t, uint32_t>> pso_spans;
                                for (const Recording::OpTrace& t : rec->op_trace) {
                                    if (t.last < cp.min_op || t.first > cp.max_op)
                                        continue;
                                    auto it = std::find_if(pso_spans.begin(), pso_spans.end(),
                                                           [&](const auto& x) { return std::get<0>(x) == t.pipeline; });
                                    if (it == pso_spans.end())
                                        pso_spans.push_back({t.pipeline, t.first, t.last, 1u});
                                    else {
                                        std::get<1>(*it) = std::min(std::get<1>(*it), t.first);
                                        std::get<2>(*it) = std::max(std::get<2>(*it), t.last);
                                        ++std::get<3>(*it);
                                    }
                                }
                                for (const auto& [p, lo, hi, cnt] : pso_spans) {
                                    std::fprintf(out, "      [cp-pso] ops %u..%u (n=%u): %s\n", lo, hi, cnt,
                                                 describe_pipeline_entry(p).c_str());
                                }
                                print_op_trace(*this, *rec, out, cp.min_op, cp.max_op, fault_addrs);
                            } else
                                dump_recording_ops(*this, *rec, out);
                            std::fflush(out);
                        }
                    }
                }
            }
        }
        for (uint32_t qi = 0; qi < vk_queue_count_; ++qi) {
            if (!lost && stall_q < vk_queue_count_ && qi != stall_q)
                continue;
            if (completion_.in_flight[qi].empty())
                continue;
            const size_t n_dump = std::min<size_t>(completion_.in_flight[qi].size(), 4);
            for (size_t ei = 0; ei < n_dump; ++ei) {
                const Retire& front = completion_.in_flight[qi][ei];
                std::fprintf(out,
                             "  q%u entry[%zu/%zu]: serial=%llu vk_serial=%llu lane=%u cbs=%u fixup=%d recs=%zu "
                             "pre_cbs=%zu waits=%u\n",
                             qi, ei, completion_.in_flight[qi].size(), static_cast<unsigned long long>(front.serial),
                             static_cast<unsigned long long>(front.vk_serial), front.lane, front.cb_count,
                             int(front.had_fixup), front.recordings.size(), front.pre_fence_callbacks.size(),
                             front.wait_count);
                for (uint32_t wi = 0; wi < front.wait_count; ++wi) {
                    uint64_t cur = 0;
                    const VkResult cr = vkGetSemaphoreCounterValue(device_, front.waits[wi].sem, &cur);
                    const char* tag = "other";
                    for (uint32_t qj = 0; qj < vk_queue_count_; ++qj)
                        if (front.waits[wi].sem == timelines_[qj])
                            tag = qj == 0 ? "q0" : qj == 1 ? "q1" : qj == 2 ? "q2" : qj == 3 ? "q3" : "q4";
                    std::fprintf(out, "    wait[%u]: %s(%p) want=%llu cur=%llu (rc=%d)\n", wi, tag,
                                 static_cast<void*>(front.waits[wi].sem),
                                 static_cast<unsigned long long>(front.waits[wi].value),
                                 static_cast<unsigned long long>(cur), int(cr));
                }
                for (size_t ri = 0; ri < front.recordings.size(); ++ri) {
                    const Recording* rec = front.recordings[ri];
                    std::fprintf(out, "    rec[%zu] (id=%u): segs=%zu\n", ri, rec->diag_rec_id, rec->segments.size());
                    if (lost)
                        print_op_trace(*rec, out, 0, SIZE_MAX);
                    else
                        dump_recording_ops(*this, *rec, out);
                }
            }
        }
    }
    std::fflush(out);
}

namespace {
FILE* gpu_report(const char* filename) {
    const os::Fd fd = diag::create_file("gpu", filename);
    if (fd != os::kNoFd) {
        if (FILE* f = os::stream_of(fd, "w"))
            return f;
        os::close(fd);
    }
    return stderr;
}
} // namespace

[[noreturn]] void VkDeviceContext::stop_device_lost(const char* operation, uint32_t queue, uint64_t serial) {
    if (reporting_device_loss_.test_and_set(std::memory_order_acq_rel))
        for (;;)
            reporting_device_loss_.wait(true);
    FILE* out = gpu_report("device-fault.txt");
    dump_in_flight_diagnostic(out, true, operation, queue, serial, 0);
    const bool saved = out != stderr && fclose(out) == 0;
    DIAG_STOP(gpu_device_lost, 1, "operation=%s queue=%u serial=%" PRIu64 " evidence=%s", operation, queue, serial,
              saved ? "gpu/device-fault.txt" : "unavailable");
}

void VkDeviceContext::publish_device_lost() {
    invalidate_mem_wait_trackers();
    device_lost_.store(true, std::memory_order_release);
    gpu_memory_.slot2_checking().note_device_lost();
    submit_q_.seq_processed.fetch_or(kDirectLost, std::memory_order_release);
    submit_q_.seq_processed.notify_all();
    q_vk_submitted_[0].fetch_or(kDirectLost, std::memory_order_release);
    q_vk_submitted_[0].notify_all();
    {
        std::lock_guard<std::mutex> rl(present_->ring_mutex);
    }
    present_->ring_cv.notify_all();
    {
        std::lock_guard<std::mutex> pql(present_->queue_mutex);
    }
    present_->queue_cv.notify_all();
    present_->drained_cv.notify_all();
    {
        std::lock_guard<std::mutex> pcl(peer_check_.mu);
        peer_check_.pending.clear();
    }
    std::vector<std::function<void()>> ready;
    completion_.publish_device_lost(vk_queue_count_, device_lost_, ready);
    completion_.fence_cv.notify_all();
    submit_q_.cv.notify_all();
    submit_q_.space_cv.notify_all();
    submit_q_.drained_cv.notify_all();
    {
        std::lock_guard<std::mutex> pl(pending_writers_.mutex);
    }
    pending_writers_.cv.notify_all();
    notify_map_tiles_unmap_applied(0);
    completion_.settled_cv.notify_all();
    for (auto& fn : ready)
        fn();
}

// ---------------------------------------------------------------- completion thread (multi-queue)
void VkDeviceContext::retire_queue_through(uint32_t q, uint64_t vk_serial) {
    TL_ZONE(submit, "retire");
    if (q >= vk_queue_count_)
        return;

    struct RetireFrame {
        uint32_t q = 0;
        uint32_t next_pq = 0;
        uint64_t target = 0;
        uint64_t limits[kMaxQueues]{};
        uint64_t need_peer[kMaxQueues]{};
        bool has_limit[kMaxQueues]{};
        bool scanned = false;
        bool is_root = false;
    };

    auto scan_frame = [&](RetireFrame& f) -> bool {
        // Cap `target` strictly below any enclosing active retirement on `f.q` so `A1 -> B1 -> A2` lets `B1` drain the
        // strictly earlier prefix `A1` (`A1 < A2`) while keeping peer limits strictly decreasing and cycle-free.
        if (f.has_limit[f.q]) {
            if (f.limits[f.q] == 0)
                return false;
            if (f.target >= f.limits[f.q])
                f.target = f.limits[f.q] - 1;
        }
        bool any_in_flight = false;
        uint64_t max_serial = 0;
        for (uint32_t i = 0; i < kMaxQueues; ++i)
            f.need_peer[i] = 0;
        {
            std::lock_guard<std::mutex> lock(completion_.mutex);
            for (const Retire& r : completion_.in_flight[f.q]) {
                if (r.vk_serial > f.target)
                    break;
                any_in_flight = true;
                max_serial = r.vk_serial;
                for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
                    if (pq == f.q)
                        continue;
                    const uint64_t dep = r.dep_queue_serial[pq];
                    if (dep > completion_.pre_fence_drained_serial[pq] && (!f.has_limit[pq] || dep < f.limits[pq]) &&
                        dep > f.need_peer[pq]) {
                        f.need_peer[pq] = dep;
                    }
                }
            }
        }
        // Tighten `f.target` to the actual highest matching in-flight serial so enclosing limits are always real
        // finite submission serials (never an unbounded `UINT64_MAX` sentinel or a large gap above `in_flight`).
        if (any_in_flight)
            f.target = max_serial;
        f.scanned = true;
        return any_in_flight;
    };

    // Fast path: when `q` has no pending cross-queue producer dependencies, retire directly with zero heap allocations.
    RetireFrame root{};
    root.q = q;
    root.target = vk_serial;
    root.is_root = true;
    scan_frame(root);
    bool root_any_peer = false;
    for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
        if (root.need_peer[pq] != 0) {
            root_any_peer = true;
            break;
        }
    }
    if (!root_any_peer) {
        retire_queue_batch(root.q, root.target);
        return;
    }

    // Blocker #4: Before publishing any fence on queue `q` up to `vk_serial`, iteratively drain every cross-queue
    // producer dependency whose retirement host stores (timestamps, sync cells, markers) have not yet completed.
    // An explicit worklist keeps C++ call-stack usage O(1); each child tightens `limits[parent.q]` to `parent.target`
    // and drains only the exact causal prefix `need_peer[pq]`, so revisits strictly descend across distinct in-flight
    // entries (cycle-free and bounded by total in-flight entries across queues).
    std::vector<RetireFrame> worklist;
    worklist.push_back(root);
    while (!worklist.empty()) {
        RetireFrame& cur = worklist.back();
        if (!cur.scanned) {
            const bool any_in_flight = scan_frame(cur);
            if (!any_in_flight && !cur.is_root) {
                worklist.pop_back();
                continue;
            }
        }

        bool pushed_child = false;
        while (cur.next_pq < vk_queue_count_) {
            const uint32_t pq = cur.next_pq++;
            const uint64_t need = cur.need_peer[pq];
            if (need == 0)
                continue;
            {
                std::lock_guard<std::mutex> lock(completion_.mutex);
                if (need <= completion_.pre_fence_drained_serial[pq])
                    continue;
            }
            uint64_t pv = q_completed_[pq].load(std::memory_order_acquire);
            if (pv < need && !device_lost_.load(std::memory_order_acquire) && timelines_[pq] != VK_NULL_HANDLE) {
                uint64_t counter = 0;
                const VkResult vr = vkGetSemaphoreCounterValue(device_, timelines_[pq], &counter);
                // On Windows WDDM TDR / GPU reset, NVIDIA's monitored fence can report UINT64_MAX with VK_SUCCESS.
                if (vr == VK_ERROR_DEVICE_LOST || (vr == VK_SUCCESS && counter == UINT64_MAX)) {
                    stop_device_lost("vkGetSemaphoreCounterValue.peer_dep", pq, need);
                } else if (vr == VK_SUCCESS) {
                    pv = std::max(pv, counter);
                    if (pv < need) {
                        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
                        wi.semaphoreCount = 1;
                        wi.pSemaphores = &timelines_[pq];
                        wi.pValues = &need;
                        const VkResult wr = vkWaitSemaphores(device_, &wi, memory::gpu_wait_limit_ns());
                        if (wr == VK_ERROR_DEVICE_LOST)
                            stop_device_lost("vkWaitSemaphores.peer_dep", pq, need);
                        else if (wr == VK_SUCCESS)
                            pv = need;
                    }
                    advance_q_completed(pq, pv);
                }
            }
            if (pv >= need) {
                RetireFrame child{};
                child.q = pq;
                child.target = need;
                for (uint32_t i = 0; i < kMaxQueues; ++i) {
                    child.limits[i] = cur.limits[i];
                    child.has_limit[i] = cur.has_limit[i];
                }
                child.limits[cur.q] = cur.has_limit[cur.q] ? std::min(cur.limits[cur.q], cur.target) : cur.target;
                child.has_limit[cur.q] = true;
                worklist.push_back(child);
                pushed_child = true;
                break;
            }
        }
        if (pushed_child)
            continue;

        const uint32_t done_q = cur.q;
        const uint64_t done_target = cur.target;
        worklist.pop_back();
        retire_queue_batch(done_q, done_target);
    }
}

void VkDeviceContext::note_peer_execute_enqueued(uint32_t lane, uint32_t vk_q, uint64_t submit_seq, uint64_t exec_frame,
                                                 uint32_t rec_id) {
    std::lock_guard<std::mutex> lk(peer_check_.mu);
    peer_check_.pending.push_back({lane, vk_q, submit_seq, exec_frame, rec_id});
}

void VkDeviceContext::note_peer_execute_finished(uint64_t submit_seq) {
    if (!submit_seq)
        return;
    std::lock_guard<std::mutex> lk(peer_check_.mu);
    for (size_t i = 0; i < peer_check_.pending.size(); ++i) {
        if (peer_check_.pending[i].submit_seq == submit_seq) {
            peer_check_.pending[i] = peer_check_.pending.back();
            peer_check_.pending.pop_back();
            return;
        }
    }
}

void VkDeviceContext::note_present_enqueued_for_check(uint64_t present_frame, uint64_t submit_seq) {
    std::lock_guard<std::mutex> lk(peer_check_.mu);
    peer_check_.present_seq_ring[present_frame & (kPresentSeqRingSize - 1)] = {present_frame, submit_seq};
}

uint64_t VkDeviceContext::lookup_present_submit_seq_for_check(uint64_t present_frame) const noexcept {
    if (!present_frame)
        return 0;
    std::lock_guard<std::mutex> lk(peer_check_.mu);
    const PresentSeqEntry& slot = peer_check_.present_seq_ring[present_frame & (kPresentSeqRingSize - 1)];
    return (slot.present_frame == present_frame) ? slot.submit_seq : 0;
}

void VkDeviceContext::check_frame_fence_peer_inflight(uint32_t retired_lane, uint64_t frame_fence,
                                                      uint64_t present_submit_seq) {
    if (frame_fence == 0 || !checking_mode() || device_lost_.load(std::memory_order_acquire))
        return;
    // `frame_fence` is 1-based `present_frame` (`cur_frame + 1` in vk_present.cpp). When Present recorded its
    // monotonic FIFO `submit_seq` under `submit_q_.mutex`, we compare `peer.submit_seq < present_submit_seq` so
    // an Execute that sampled an older `frame_number()` before stalling cannot falsely appear before Present. When
    // synthetic tests bypass `enqueue_present`, we fall back to `exec_frame <= frame_fence - 1`.
    const uint64_t retired_exec_frame = frame_fence - 1;
    peer_check_.checks.fetch_add(1, std::memory_order_relaxed);

    struct PeerFinding {
        uint32_t lane = 0;
        uint32_t pq = 0;
        uint64_t peer_serial = 0;
        uint64_t completed = 0;
        uint64_t peer_exec_frame = 0;
        uint32_t rec_id = 0;
        bool parked = false;
    };
    struct PeerCandidate {
        uint32_t lane = 0;
        uint32_t pq = 0;
        uint64_t peer_serial = 0;
        uint64_t peer_exec_frame = 0;
        uint32_t rec_id = 0;
    };

    std::vector<PeerFinding> parked_findings;
    bool lane_has_parked[kLogicalLanes]{};
    // Snapshot queued/parked peer Executes FIRST (`peer_check_.mu`), then `completion_.in_flight`
    // (`completion_.mutex`). Because `submit_admitted_batch_and_retire` calls `completion_.register_retire` strictly
    // BEFORE `note_peer_execute_finished`, reading pending first and in-flight second can never miss a transitioning
    // item.
    {
        std::lock_guard<std::mutex> lk(peer_check_.mu);
        if (present_submit_seq == 0) {
            const PresentSeqEntry& slot = peer_check_.present_seq_ring[frame_fence & (kPresentSeqRingSize - 1)];
            if (slot.present_frame == frame_fence)
                present_submit_seq = slot.submit_seq;
        }
        for (const PendingPeerExecute& pe : peer_check_.pending) {
            if (pe.lane == retired_lane)
                continue;
            const bool older =
                present_submit_seq ? (pe.submit_seq < present_submit_seq) : (pe.exec_frame <= retired_exec_frame);
            if (!older)
                continue;
            if (pe.lane < kLogicalLanes && lane_has_parked[pe.lane])
                continue;
            if (pe.lane < kLogicalLanes)
                lane_has_parked[pe.lane] = true;
            parked_findings.push_back({pe.lane, pe.vk_q, 0u, 0u, pe.exec_frame, pe.rec_id, true});
        }
    }

    std::vector<PeerCandidate> candidates;
    std::function<VkResult(VkDevice, VkSemaphore, uint64_t*)> sem_hook;
    {
        std::lock_guard<std::mutex> lock(completion_.mutex);
        if (device_lost_.load(std::memory_order_acquire))
            return;
        for (uint32_t pq = 0; pq < vk_queue_count_ && pq < kMaxQueues; ++pq) {
            const uint64_t known_done = q_completed_[pq].load(std::memory_order_acquire);
            for (const Retire& peer : completion_.in_flight[pq]) {
                if (!peer.lane_fence_target || peer.lane == retired_lane)
                    continue;
                if (peer.lane < kLogicalLanes && lane_has_parked[peer.lane])
                    continue;
                // Shared physical queues (lanes 1/3 -> q1, lanes 2/4 -> q2) may park independently, so an older
                // submission can appear behind a newer one in in_flight[pq]: scan all entries rather than breaking.
                const bool older = (present_submit_seq && peer.submit_seq) ? (peer.submit_seq < present_submit_seq)
                                                                           : (peer.exec_frame <= retired_exec_frame);
                if (!older)
                    continue;
                if (peer.vk_serial == 0 || peer.vk_serial <= known_done)
                    continue;
                const uint32_t first_rec_id =
                    (!peer.recordings.empty() && peer.recordings.front()) ? peer.recordings.front()->diag_rec_id : 0u;
                candidates.push_back({peer.lane, pq, peer.vk_serial, peer.exec_frame, first_rec_id});
            }
        }
        if (!candidates.empty())
            sem_hook = completion_.sem_counter_hook_for_test;
    }
    if ((parked_findings.empty() && candidates.empty()) || device_lost_.load(std::memory_order_acquire))
        return;

    // Conservative pre-publication GPU sample outside `completion_.mutex` (runs strictly before `fence->word` is stored
    // so waiters never race it; collect all results before emitting so device loss suppresses the whole sample).
    uint64_t queried_cur[kMaxQueues]{};
    bool queried_ok[kMaxQueues]{};
    bool query_failed[kMaxQueues]{};
    std::vector<PeerFinding> confirmed = std::move(parked_findings);
    bool reported_lane[kLogicalLanes]{};
    for (uint32_t l = 0; l < kLogicalLanes; ++l)
        reported_lane[l] = lane_has_parked[l];

    for (const PeerCandidate& c : candidates) {
        if (c.lane < kLogicalLanes && reported_lane[c.lane])
            continue;
        if (!queried_ok[c.pq] && !query_failed[c.pq]) {
            uint64_t cur = q_completed_[c.pq].load(std::memory_order_acquire);
            if (sem_hook || (device_ != VK_NULL_HANDLE && timelines_[c.pq] != VK_NULL_HANDLE)) {
                uint64_t hw = 0;
                const VkResult vr = sem_hook ? sem_hook(device_, timelines_[c.pq], &hw)
                                             : vkGetSemaphoreCounterValue(device_, timelines_[c.pq], &hw);
                if (vr == VK_ERROR_DEVICE_LOST || (vr == VK_SUCCESS && hw == UINT64_MAX)) {
                    publish_device_lost();
                    return; // suppress entire sample and propagate device loss before fence publication
                }
                if (vr != VK_SUCCESS) {
                    query_failed[c.pq] = true;
                    continue;
                }
                cur = std::max(cur, hw);
            }
            queried_cur[c.pq] = cur;
            queried_ok[c.pq] = true;
        }
        if (query_failed[c.pq])
            continue;
        if (queried_cur[c.pq] < c.peer_serial) {
            if (c.lane < kLogicalLanes)
                reported_lane[c.lane] = true;
            confirmed.push_back({c.lane, c.pq, c.peer_serial, queried_cur[c.pq], c.peer_exec_frame, c.rec_id, false});
        }
    }

    if (device_lost_.load(std::memory_order_acquire))
        return;
    for (const PeerFinding& f : confirmed) {
        peer_check_.inflight.fetch_add(1, std::memory_order_relaxed);
        DIAG(gpu_frame_fence_peer_inflight,
             "frame_fence=%" PRIu64 " retired_exec_frame=%" PRIu64 " peer_lane=%u peer_queue=%u state=%s "
             "peer_exec_frame=%" PRIu64 " peer_serial=%" PRIu64 " completed=%" PRIu64 " rec_id=%u",
             frame_fence, retired_exec_frame, f.lane, f.pq, f.parked ? "parked" : "inflight", f.peer_exec_frame,
             f.peer_serial, f.completed, f.rec_id);
    }
}

void VkDeviceContext::retire_queue_batch(uint32_t q, uint64_t vk_serial) {
    const bool check_peer = checking_mode();
    CompletionState::DetachedBatch batch =
        completion_.detach_through(q, vk_serial, q_queued_[q], device_lost_, check_peer);
    if (batch.has_pre_fence) {
        // Yield gfx_reaper while gfx_completion drains timestamp queries and publishes guest fences so image
        // destruction never contends on NVIDIA's driver/WDDM lock during fence publication. Lock-ordering safe:
        // drain_pre_fence_and_publish() never calls image_reaper_.flush().
        ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
        uint64_t ts_written = 0, cells_written = 0;
        CompletionState::PrePublishFrameFenceFn pre_publish_cb;
        if (__builtin_expect(check_peer, 0))
            pre_publish_cb = [this](uint32_t flane, uint64_t ff, uint64_t pseq) {
                check_frame_fence_peer_inflight(flane, ff, pseq);
            };
        completion_.drain_pre_fence_and_publish(
            device_, q, batch, q_queued_[q], device_lost_, sync_cells_.host_mu, sync_cells_.gen, kSyncCellCount,
            ts_written, cells_written,
            [this](const char* op, uint32_t dq, uint64_t ser) { stop_device_lost(op, dq, ser); },
            [](uint32_t dq, uint64_t ser, VkResult qr) {
                DIAG(gpu_vk_error, "operation=vkGetQueryPoolResults.timestamp queue=%u serial=%" PRIu64 " code=%d", dq,
                     ser, int(qr));
                stop_loudly("vkGetQueryPoolResults failed on the completion thread", 0);
            },
            pre_publish_cb);
        if (ts_written)
            retired_timestamps_count_.fetch_add(ts_written, std::memory_order_relaxed);
        if (cells_written)
            retired_cell_stores_count_.fetch_add(cells_written, std::memory_order_relaxed);
    }
    bool readback_retired = false;
    for (Retire& r : batch.done) {
        // After the fences are published: the brackets' spans and the ledger (gpu_timeline.h).
        gpu_timeline_.retire({r.brackets, r.frame_fence, r.fence_published_tsc});
        if (__builtin_expect(r.fixup_ts != UINT32_MAX, 0))
            write_profile_fixup(r);
        if (__builtin_expect(!r.submit_profile_spans.empty(), 0))
            write_profile_submit_spans(r);
        if (__builtin_expect(indirect_sentinel_.enabled(), 0))
            indirect_sentinel_.drain(q, r.vk_serial, r.recordings, frame_capture_);
        for (Recording* rec : r.recordings) {
            if (__builtin_expect(!rec->profile_ops.empty(), 0))
                write_profile_ops(*rec, q, r.vk_serial, r.exec_ticket);
            if (__builtin_expect(rec->capture != nullptr, 0))
                frame_capture_.finish_recording(*rec, q, r.vk_serial);
            if (__builtin_expect(rec->census != nullptr, 0)) // perf-frametime gate 67
                census::finish(rec->census, q, r.vk_serial, r.exec_ticket);
            if (__builtin_expect(rec->readback_inflight.load(std::memory_order_relaxed) != 0, 0)) {
                rec->readback_inflight.fetch_sub(1, std::memory_order_release);
                readback_retired = true;
            }
            if (__builtin_expect(rec->sanity_dlss_slot != UINT32_MAX, 0))
                render_sanity_sentinel_.on_dlss_recording_retired(rec->sanity_dlss_slot);
            release_submission(rec);
            if (auto hook = test_seams_.retire_hook.load(std::memory_order_acquire))
                hook(1);
        }
        if (!r.rebind_indices.empty() || !r.publish_indices.empty()) {
            // Unpin rebound/published heap slots strictly after this fixup CB's descriptor writes completed on the GPU,
            // and before releasing objects so any resulting Image::~Image() can null its slot cleanly.
            const uint64_t after = submitted_serial();
            for (uint32_t idx : r.rebind_indices)
                heaps_.end_rebind(idx, after);
            for (uint32_t idx : r.publish_indices)
                heaps_.end_publish(idx, after);
        }
        for (HostObject* o : r.release_objects)
            o->release();
        for (TexStagingSlab* slab : r.release_slabs)
            release_tex_staging(slab);
        for (auto& fn : r.callbacks)
            fn();
        completion_.release_retire(std::move(r));
    }
    if (!batch.done.empty()) {
        drain_faults_if_quiescent(); // VM-03: drain/clear fault mailbox only when all GPU queues are quiescent
        retired_count_.fetch_add(batch.done.size(), std::memory_order_relaxed);
        if (__builtin_expect(readback_retired, 0)) {
            std::lock_guard<std::mutex> lock(completion_.mutex);
            completion_.notify_fence_waiters();
        } else {
            completion_.notify_fence_waiters();
        }
        notify_parked_lanes();
    }
    for (auto& fn : batch.ready)
        fn();
    // Images released while work was pending: destroyed once every ticket submitted before the release has retired,
    // by the reaper, so this thread goes straight back to publishing the next completions.
    if (__builtin_expect(deferred_min_ticket_.load(std::memory_order_acquire) <= batch.completed_ticket, 0)) {
        std::vector<Image*> dead;
        std::vector<RtPooledBuffer*> dead_bufs;
        {
            std::lock_guard<std::mutex> lock(deferred_mutex_);
            uint64_t next_min = UINT64_MAX;
            auto keep = deferred_images_.begin();
            for (auto& d : deferred_images_) {
                if (d.first <= batch.completed_ticket) {
                    dead.push_back(d.second);
                } else {
                    if (d.first < next_min)
                        next_min = d.first;
                    *keep++ = d;
                }
            }
            deferred_images_.erase(keep, deferred_images_.end());
            auto keep_b = deferred_pooled_buffers_.begin();
            for (auto& d : deferred_pooled_buffers_) {
                if (d.first <= batch.completed_ticket) {
                    dead_bufs.push_back(d.second);
                } else {
                    if (d.first < next_min)
                        next_min = d.first;
                    *keep_b++ = d;
                }
            }
            deferred_pooled_buffers_.erase(keep_b, deferred_pooled_buffers_.end());
            deferred_min_ticket_.store(next_min, std::memory_order_release);
        }
        if (!dead.empty() && !image_reaper_.post_destroy(dead))
            for (Image* img : dead)
                delete img;
        for (RtPooledBuffer* pb : dead_bufs)
            delete pb;
    }
    if (caps_.native_rt)
        rt_manager_.reap(batch.completed_ticket);
    if (dlss_sr_active_)
        reap_dlss_destroy(batch.completed_ticket);
    if (streamed_textures_)
        streamed_textures_->reclaim_completed();
    completion_.finish_retiring();
}

void VkDeviceContext::defer_image_release(std::vector<Image*> imgs) {
    if (!image_reaper_.post_release(imgs))
        for (Image* img : imgs)
            img->release();
}

thread_local bool VkDeviceContext::on_completion_thread_ = false;

void VkDeviceContext::destroy_image(Image* img) {
    if (!on_completion_thread_ || !image_reaper_.post_destroy(img))
        delete img;
}

void VkDeviceContext::retire_present_through(uint64_t present_serial) {
    std::vector<CompletionState::PresentRetire> done;
    {
        std::lock_guard<std::mutex> lock(completion_.mutex);
        while (!completion_.present_in_flight.empty() &&
               completion_.present_in_flight.front().present_serial <= present_serial) {
            done.push_back(std::move(completion_.present_in_flight.front()));
            completion_.present_in_flight.pop_front();
        }
        if (done.empty())
            return;
        ++completion_.retiring;
    }
    for (const auto& pr : done) {
        if (pr.ring_slot != UINT32_MAX)
            release_ring_slot(pr.ring_slot);
    }
    completion_.finish_retiring();
}

void VkDeviceContext::completion_loop() {
    // Each gpu_op span writes 4 timeline records (~20k-50k records/frame): size the completion ring so tail dumps
    // keep multiple full present intervals and stream mode does not overrun between 20 ms writer drains.
    if (diag::tl::enabled(diag::tl::Ch::gpu_op))
        diag::tl::reserve_ring(1u << 18);    // 262,144 records (8 MiB)
    diag::set_thread_name("gfx_completion"); // events, the timeline and the CPU profiler name it
    // Elevate slightly above normal (Windows ABOVE_NORMAL / Linux nice -5; strictly below audio MMCSS/HIGHEST)
    // so GPU fence/timeline completions aren't delayed by normal/background workers on 8c/16t CPUs.
    (void)os::set_thread_nice(os::thread_id(), -5);
    on_completion_thread_ = true;
    completion_tid_.store(os::thread_id(), std::memory_order_release);
    uint64_t next_fault_poll = now_monotonic_ns() + 1'000'000'000;
    constexpr uint64_t kResidencyMaintainIntervalNs = 16'000'000ull; // ~60 Hz off-submit budget/reclaim cadence
    uint64_t next_residency_maintain = now_monotonic_ns() + kResidencyMaintainIntervalNs;
    constexpr uint32_t kPresentIdx = kMaxQueues;
    uint64_t waiting_for[kMaxQueues + 1]{};
    uint64_t since[kMaxQueues + 1]{};
    for (;;) {
        VkSemaphore sems[kMaxQueues + 2]{};
        uint64_t vals[kMaxQueues + 2]{};
        uint32_t qidx[kMaxQueues + 1]{};
        uint32_t n = 0;
        uint32_t wait_count = 0;
        bool woke_idle_for_residency = false;
        {
            std::unique_lock<std::mutex> lock(completion_.mutex);
            completion_.waiting_mask = 0;
            auto any_in_flight = [&] { return !completion_.all_queues_idle_locked(vk_queue_count_); };
            if (!completion_.stop && !any_in_flight()) {
                if (!device_lost_.load(std::memory_order_acquire)) {
                    const uint64_t now_idle = now_monotonic_ns();
                    const uint64_t wait_ns =
                        (now_idle < next_residency_maintain) ? (next_residency_maintain - now_idle) : 0ull;
                    if (wait_ns > 0) {
                        completion_.wake_cv.wait_for(lock, std::chrono::nanoseconds(wait_ns),
                                                     [&] { return completion_.stop || any_in_flight(); });
                    }
                    if (!completion_.stop && !any_in_flight())
                        woke_idle_for_residency = true;
                } else {
                    completion_.wake_cv.wait(lock, [&] { return completion_.stop || any_in_flight(); });
                }
            }
            if (!any_in_flight()) {
                if (woke_idle_for_residency) {
                    lock.unlock();
                    const uint64_t now_m = now_monotonic_ns();
                    if (!device_lost_.load(std::memory_order_acquire) &&
                        (now_m >= next_residency_maintain ||
                         gpu_memory_.arena_heap().pending_free_bytes() >= (32ull << 20))) {
                        maintain_off_submit_memory_residency(gpu_memory_);
                        next_residency_maintain = now_monotonic_ns() + kResidencyMaintainIntervalNs;
                    }
                    continue;
                }
                return; // stopped with nothing in flight
            }
            uint32_t mask = 0;
            for (uint32_t q = 0; q < vk_queue_count_; ++q)
                if (!completion_.in_flight[q].empty()) {
                    sems[n] = timelines_[q];
                    vals[n] = completion_.in_flight[q].front().vk_serial;
                    qidx[n] = q;
                    mask |= (1u << q);
                    ++n;
                }
            if (!completion_.present_in_flight.empty() && present_timeline_ != VK_NULL_HANDLE) {
                sems[n] = present_timeline_;
                vals[n] = completion_.present_in_flight.front().present_serial;
                qidx[n] = kPresentIdx;
                mask |= CompletionState::kPresentWaitBit;
                ++n;
            }
            wait_count = n;
            completion_.waiting_mask = mask;
            completion_.wake_signalled = false;
            if (completion_.wake_sem != VK_NULL_HANDLE) {
                sems[wait_count] = completion_.wake_sem;
                vals[wait_count] = completion_.wake_val + 1;
                ++wait_count;
            }
        }
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.flags = VK_SEMAPHORE_WAIT_ANY_BIT;
        wi.semaphoreCount = wait_count;
        wi.pSemaphores = sems;
        wi.pValues = vals;
        const uint64_t pre_wait_now = now_monotonic_ns();
        const uint64_t residency_rem_ns = (pre_wait_now < next_residency_maintain)
                                              ? std::max<uint64_t>(1'000'000ull, next_residency_maintain - pre_wait_now)
                                              : 1'000'000ull;
        const uint64_t vk_wait_ns = std::min<uint64_t>(100'000'000ull, residency_rem_ns);
        const VkResult r = vkWaitSemaphores(device_, &wi, vk_wait_ns);
        if (r == VK_ERROR_DEVICE_LOST) {
            stop_device_lost("vkWaitSemaphores.completion");
        }
        if (r != VK_SUCCESS && r != VK_TIMEOUT) {
            DIAG(gpu_vk_error, "operation=vkWaitSemaphores.completion code=%d", int(r));
            stop_loudly("vkWaitSemaphores failed on the completion thread", 0);
        }
        const uint64_t now = now_monotonic_ns();
        if (now >= next_fault_poll) {
            if (!drained_since_poll_.exchange(false, std::memory_order_relaxed))
                drain_faults_if_quiescent();
            next_fault_poll = now + 1'000'000'000;
        }
        const uint64_t limit = memory::gpu_wait_limit_ns();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t q = qidx[i];
            const uint64_t target = vals[i];
            const VkSemaphore sem = (q == kPresentIdx) ? present_timeline_ : timelines_[q];
            uint64_t value = 0;
            const VkResult vr = vkGetSemaphoreCounterValue(device_, sem, &value);
            // Windows WDDM monitored fences report UINT64_MAX on GPU reset / TDR before VK_ERROR_DEVICE_LOST surfaces.
            if (vr == VK_ERROR_DEVICE_LOST || (vr == VK_SUCCESS && value == UINT64_MAX)) {
                stop_device_lost("vkGetSemaphoreCounterValue", q, target);
            }
            if (vr != VK_SUCCESS) {
                DIAG(gpu_vk_error, "operation=vkGetSemaphoreCounterValue queue=%u code=%d", q, int(vr));
                stop_loudly("reading queue progress failed on the completion thread", 0);
            }
            if (value < target) {
                if (waiting_for[q] != target)
                    waiting_for[q] = target, since[q] = now;
                else if (now - since[q] > limit) {
                    report_stall("GPU hang diagnostic", q, target, value);
                    char buf[220];
                    std::snprintf(buf, sizeof buf,
                                  "GPU queue %u submission %llu did not complete in %llu s (the device made no "
                                  "progress: a ring reset that lost it?)",
                                  q, static_cast<unsigned long long>(target),
                                  static_cast<unsigned long long>(limit / 1'000'000'000ull));
                    stop_loudly(buf, 0);
                }
            } else {
                waiting_for[q] = 0;
            }
            if (q == kPresentIdx) {
                Image::atomic_max_u64(present_q_completed_, value);
                if (value >= target)
                    retire_present_through(value);
            } else {
                advance_q_completed(q, value);
                if (value >= target)
                    retire_queue_through(q, value);
            }
        }
        // Run VRAM residency maintenance (budget polling, release_empty, reclaim_completed) off the critical
        // gfx_submit path and strictly AFTER retiring completed queues so fence publication latency is unaffected.
        if (!device_lost_.load(std::memory_order_acquire) &&
            (now >= next_residency_maintain || gpu_memory_.arena_heap().pending_free_bytes() >= (32ull << 20))) {
            maintain_off_submit_memory_residency(gpu_memory_);
            next_residency_maintain = now_monotonic_ns() + kResidencyMaintainIntervalNs;
        }
    }
}

uint64_t VkDeviceContext::device_loss_grace_ns() const noexcept {
    if (const int64_t s = config_.diag.device_loss_grace_s; s >= 0)
        return uint64_t(s) * 1'000'000'000ull;
    const uint64_t wait_limit = memory::gpu_wait_limit_ns();
    if (!procs_.get_device_fault_info)
        return std::min<uint64_t>(2'000'000'000ull, wait_limit);
    if (config_.diag.grace_follows_wait_limit)
        return std::min<uint64_t>(kDeviceLossGraceNs, wait_limit);
    return kDeviceLossGraceNs;
}

// Every wait on the card that passes its limit reports here (a queue's submission, the memory component's GPU work).
// The driver resets a hung channel some seconds after its timeout (on the RTX 5080 the reset's Xid 31 follows the
// timeout's Xid 109 by about 16 s), and only a lost device answers VK_EXT_device_fault, which names the faulting
// address and instruction. So the report first dumps in-flight state + breadcrumbs immediately, then gives the driver
// up to device_loss_grace_ns() to declare VK_ERROR_DEVICE_LOST across any active queue timeline, and dumps
// VK_EXT_device_fault + GpuMemory/RangeTable mappings as soon as the device transitions to lost.
void VkDeviceContext::report_stall(const char* what, uint32_t q, uint64_t target, uint64_t value) {
    // What the card had in flight, with the breadcrumbs, first: the game's own render watchdog may end the run soon.
    DIAG(gpu_stall, "queue=%u serial=%" PRIu64 " completed=%" PRIu64, q, target, value);
    FILE* out = gpu_report("stall.txt");
    dump_in_flight_diagnostic(out, false, what, q, target, value);
    if (out != stderr)
        fclose(out);
    VkSemaphore sems[kMaxQueues]{};
    uint64_t nevers[kMaxQueues]{};
    uint32_t nsems = 0;
    for (uint32_t qi = 0; qi < vk_queue_count_ && qi < kMaxQueues; ++qi) {
        if (timelines_[qi] != VK_NULL_HANDLE) {
            sems[nsems] = timelines_[qi];
            nevers[nsems] = UINT64_MAX;
            ++nsems;
        }
    }
    const uint64_t grace_ns = device_loss_grace_ns();
    bool lost = device_lost_.load(std::memory_order_acquire);
    const uint64_t end = now_monotonic_ns() + grace_ns;
    while (!lost && nsems > 0) {
        for (uint32_t i = 0; i < nsems && !lost; ++i) {
            uint64_t v = 0;
            const VkResult vr = vkGetSemaphoreCounterValue(device_, sems[i], &v);
            if (vr == VK_ERROR_DEVICE_LOST || (vr == VK_SUCCESS && v == UINT64_MAX))
                lost = true;
        }
        if (lost || now_monotonic_ns() >= end)
            break;
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.flags = VK_SEMAPHORE_WAIT_ANY_BIT;
        wi.semaphoreCount = nsems;
        wi.pSemaphores = sems;
        wi.pValues = nevers;
        const uint64_t rem = end - now_monotonic_ns();
        const uint64_t step = std::min<uint64_t>(rem, 100'000'000ull);
        if (vkWaitSemaphores(device_, &wi, step) == VK_ERROR_DEVICE_LOST)
            lost = true;
    }
    if (lost)
        stop_device_lost(what, q, target);
    publish_device_lost(); // the stop report's hooks (wait_idle, depth_storage_report) must not wait on the card
}

void VkDeviceContext::wait_queue_serial(uint32_t q, uint64_t vk_serial) {
    if (vk_serial == 0 || q_completed_[q].load(std::memory_order_acquire) >= vk_serial)
        return;
    if (__builtin_expect(submitter_.is_corked(), 0))
        submitter_.uncork();
    const VkResult r = memory::wait_timeline(device_, timelines_[q], vk_serial);
    if (r == VK_ERROR_DEVICE_LOST)
        stop_device_lost("vkWaitSemaphores", q, vk_serial);
    else if (r != VK_SUCCESS) {
        uint64_t value = 0;
        vkGetSemaphoreCounterValue(device_, timelines_[q], &value);
        report_stall("GPU hang diagnostic (a wait for a queue's submission)", q, vk_serial, value);
        char buf[220];
        std::snprintf(buf, sizeof buf,
                      "waited for GPU queue %u submission %llu: it did not complete (VkResult %d; a ring reset that "
                      "lost it?)",
                      q, static_cast<unsigned long long>(vk_serial), static_cast<int>(r));
        stop_loudly(buf, 0);
    }
}

bool VkDeviceContext::wait_queue_serial_timeout(uint32_t q, uint64_t vk_serial, uint64_t timeout_ns,
                                                const std::atomic<bool>* cancel) {
    if (q >= vk_queue_count_ || q >= kMaxQueues || !device_ || !timelines_[q]) {
        DIAG(gpu_vk_error, "operation=wait_queue_serial queue=%u queues=%u", q, vk_queue_count_);
        return false;
    }
    if (vk_serial == 0)
        return true;
    if (device_lost_.load(std::memory_order_acquire))
        return true;
    if (cancel && cancel->load(std::memory_order_acquire))
        return true;
    if (q_completed_[q].load(std::memory_order_acquire) >= vk_serial)
        return true;
    if (__builtin_expect(submitter_.is_corked(), 0))
        submitter_.uncork();

    if (timeout_ns == 0) {
        uint64_t cur = 0;
        const VkResult r = vkGetSemaphoreCounterValue(device_, timelines_[q], &cur);
        if (r == VK_ERROR_DEVICE_LOST || (r == VK_SUCCESS && cur == UINT64_MAX)) {
            stop_device_lost("queue progress", q, vk_serial);
        }
        if (r != VK_SUCCESS) {
            DIAG(gpu_vk_error, "operation=vkGetSemaphoreCounterValue queue=%u serial=%" PRIu64 " code=%d", q, vk_serial,
                 int(r));
            return false;
        }
        if (cur >= vk_serial) {
            advance_q_completed(q, cur);
            return true;
        }
        return false;
    }

    const GuestThread::WaitScope note("display flip GPU completion (the object is the q0 serial)", vk_serial,
                                      diag::tl::Bucket::wait_gpu);
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timelines_[q];
    wi.pValues = &vk_serial;

    constexpr uint64_t kSliceNs = 20'000'000ull; // 20 ms slices so device_lost_ / cancel never hangs a wait
    const bool infinite = (timeout_ns == UINT64_MAX);
    const uint64_t t_start = now_monotonic_ns();
    const uint64_t caller_deadline =
        (!infinite && timeout_ns <= UINT64_MAX - t_start) ? (t_start + timeout_ns) : UINT64_MAX;
    const uint64_t hang_limit = memory::gpu_wait_limit_ns();
    const uint64_t watchdog_deadline = (hang_limit <= UINT64_MAX - t_start) ? (t_start + hang_limit) : UINT64_MAX;
    const bool caller_wins = (!infinite && caller_deadline <= watchdog_deadline);
    const uint64_t effective_deadline = caller_wins ? caller_deadline : watchdog_deadline;

    for (;;) {
        if (device_lost_.load(std::memory_order_acquire))
            return true;
        if (cancel && cancel->load(std::memory_order_acquire))
            return true;
        if (q_completed_[q].load(std::memory_order_acquire) >= vk_serial)
            return true;

        const uint64_t now = now_monotonic_ns();
        if (now >= effective_deadline) {
            uint64_t cur = 0;
            const VkResult cr = vkGetSemaphoreCounterValue(device_, timelines_[q], &cur);
            if (cr == VK_ERROR_DEVICE_LOST || (cr == VK_SUCCESS && cur == UINT64_MAX)) {
                stop_device_lost("vkGetSemaphoreCounterValue", q, vk_serial);
            }
            if (cr != VK_SUCCESS) {
                DIAG(gpu_vk_error, "operation=vkGetSemaphoreCounterValue queue=%u serial=%" PRIu64 " code=%d", q,
                     vk_serial, int(cr));
                return false;
            }
            if (cur >= vk_serial) {
                advance_q_completed(q, cur);
                return true;
            }
            if (caller_wins)
                return false;
            report_stall("GPU hang diagnostic (a wait for a queue's submission)", q, vk_serial, cur);
            char buf[220];
            std::snprintf(buf, sizeof buf,
                          "waited for GPU queue %u submission %llu: it did not complete (VkResult %d; a ring reset "
                          "that lost it?)",
                          q, static_cast<unsigned long long>(vk_serial), static_cast<int>(VK_TIMEOUT));
            stop_loudly(buf, 0);
        }

        const uint64_t step = std::min<uint64_t>(effective_deadline - now, kSliceNs);
        const VkResult r = vkWaitSemaphores(device_, &wi, step);
        if (r == VK_SUCCESS) {
            advance_q_completed(q, vk_serial);
            return true;
        }
        if (r == VK_ERROR_DEVICE_LOST) {
            stop_device_lost("queue progress", q, vk_serial);
        }
        if (r != VK_TIMEOUT) {
            DIAG(gpu_vk_error, "operation=vkWaitSemaphores queue=%u serial=%" PRIu64 " code=%d", q, vk_serial, int(r));
            return false;
        }
    }
}

void VkDeviceContext::wait_present_timeline(uint64_t present_serial) {
    if (present_serial == 0 || !present_timeline_ || device_lost_.load(std::memory_order_acquire) ||
        present_q_completed_.load(std::memory_order_acquire) >= present_serial)
        return;
    const VkResult r = memory::wait_timeline(device_, present_timeline_, present_serial);
    if (r == VK_ERROR_DEVICE_LOST)
        stop_device_lost("vkWaitSemaphores.present", kMaxQueues, present_serial);
    else if (r != VK_SUCCESS) {
        uint64_t value = 0;
        vkGetSemaphoreCounterValue(device_, present_timeline_, &value);
        report_stall("GPU hang diagnostic (a wait for the present queue)", kMaxQueues, present_serial, value);
        char buf[220];
        std::snprintf(buf, sizeof buf,
                      "waited for GPU present queue submission %llu: it did not complete (VkResult %d)",
                      static_cast<unsigned long long>(present_serial), static_cast<int>(r));
        stop_loudly(buf, 0);
    }
    Image::atomic_max_u64(present_q_completed_, present_serial);
}

void VkDeviceContext::wait_serial(uint64_t serial) {
    if (serial == 0 || completed_serial() >= serial)
        return;
    // A caller waiting for a serial past anything submitted (e.g., after a lost submission or in the GPU-wait-limit
    // test) waits directly on queue 0's timeline so memory::wait_timeline enforces GFX_GPU_WAIT_LIMIT_S.
    if (serial > enqueued_serial_.load(std::memory_order_acquire)) {
        wait_queue_serial(0, serial);
        return;
    }
    drain_submit_worker(~0u);
    drain_present_worker();
    for (uint32_t q = 0; q < vk_queue_count_; ++q)
        wait_queue_serial(q, q_submitted_[q].load(std::memory_order_acquire));
    wait_present_timeline(present_q_submitted_.load(std::memory_order_acquire));
}

double VkDeviceContext::worker_threads_cpu_ms() {
    auto thread_ms = [](const std::thread& t, uint32_t tid) -> double {
        bool ok = false;
        const uint64_t ns = t.joinable() && tid ? os::thread_cpu_ns_of(tid, &ok) : 0;
        return ok ? double(ns) / 1e6 : 0.0;
    };
    return thread_ms(submit_q_.worker_thread, submit_q_.worker_tid.load(std::memory_order_acquire)) +
           thread_ms(present_->worker_thread, present_->worker_tid.load(std::memory_order_acquire)) +
           thread_ms(completion_thread_, completion_tid_.load(std::memory_order_acquire)) + submitter_.cpu_ms();
}

void VkDeviceContext::wait_completion_settled() {
    std::unique_lock<std::mutex> lock(completion_.mutex);
    auto all_empty = [&] { return completion_.all_queues_idle_locked(vk_queue_count_) && completion_.retiring == 0; };
    while (!all_empty() && !device_lost_.load(std::memory_order_acquire)) {
        completion_.wake_locked(device_);
        completion_.wake_cv.notify_one();
        completion_.settled_cv.wait_for(lock, std::chrono::milliseconds(1));
    }
}

// P2-02 multi-queue drain contract:
//  1. Drain every queued/parked submission on all lanes through submit_q_.worker_thread.
//  2. Wait hardware timeline semaphores on EVERY physical queue [0, vk_queue_count_) — unlike Submitter::wait_idle(),
//     which only drains the submission FIFO and idles q0.
//  3. Latch under completion_.mutex until all in_flight[q] queues and in-progress completion callbacks (`retiring`)
//     are empty.
//  4. Flush the image reaper (the dead images retirement handed it and defer_image_release()'s releases), flush any
//     pending unmap RtTlasTable update on the now-quiescent device (flushing the reaper again behind it), and drain
//     quiescent GPU address faults.
void VkDeviceContext::wait_idle() {
    if (!device_ || device_lost_.load(std::memory_order_acquire) || reporting_device_loss_.test())
        return;
    auto flush_buffer_nulls_if_pending = [&]() -> bool {
        if (!heaps_.has_pending_buffer_nulls() || device_lost_.load(std::memory_order_acquire))
            return false;
        // Route idle buffer-descriptor null flushes through the exact same submit-worker q0 fixup path
        // (`submit_standalone_q0_fixup`: global peer waits + `last_arena_fixup_q0` publication + loud stop on error)
        // so peer queues cannot race the null copy and retained owners are only released after GPU completion.
        if (os::process_id() != worker_pid_ || !submit_q_.worker_thread.joinable() ||
            std::this_thread::get_id() == submit_q_.worker_thread.get_id()) {
            submit_buffer_nulls_fixup_on_worker();
            return true;
        }
        SubmitOp op;
        op.kind = SubmitOp::Kind::FlushBufferNulls;
        {
            std::lock_guard<std::mutex> lock(submit_q_.mutex);
            if (submit_q_.stop_worker.load(std::memory_order_acquire))
                return false;
            op.submit_seq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
            submit_q_.queue.push_back(std::move(op));
        }
        submit_q_.cv.notify_one();
        drain_submit_worker(~0u);
        return true;
    };
    drain_submit_worker(~0u);
    (void)flush_buffer_nulls_if_pending();
    drain_present_worker();
    for (uint32_t q = 0; q < vk_queue_count_; ++q)
        wait_queue_serial(q, q_submitted_[q].load(std::memory_order_acquire));
    wait_present_timeline(present_q_submitted_.load(std::memory_order_acquire));
    // A latch, not a time bound: the completion thread has retired everything and no retirement's callbacks (event
    // signals, deferred destruction, ring slot frees) are still running.
    wait_completion_settled();
    // Retiring an abandoned recording during `wait_completion_settled()` can drop a view's final live ref and queue a
    // GPU null copy; flush it once more through the ordered submit-worker path and wait for its completion.
    if (flush_buffer_nulls_if_pending()) {
        for (uint32_t q = 0; q < vk_queue_count_; ++q)
            wait_queue_serial(q, q_submitted_[q].load(std::memory_order_acquire));
        wait_completion_settled();
    }
    image_reaper_.flush();
    maintain_off_submit_memory_residency(gpu_memory_);
    if (caps_.native_rt && rt_manager_.needs_tlas_publish() && !device_lost_.load(std::memory_order_acquire)) {
        // P0-02: Flush any pending unmap RtTlasTable publish via GPU-ordered vkCmdUpdateBuffer now that all queues are
        // quiescent, then drop pinned unmapped TLASes immediately after the GPU fence completes.
        std::vector<std::function<void()>> on_complete;
        const uint64_t ticket = completed_serial();
        run_now([&](VkCommandBuffer cmd) { (void)rt_manager_.flush_pending_tlas_publish(cmd, ticket, on_complete); });
        wait_completion_settled();
        for (auto& fn : on_complete)
            fn();
        image_reaper_.flush();
    }
    drain_faults_if_quiescent();
}

void VkDeviceContext::arm_test_gate() {
    std::lock_guard<std::mutex> lock(test_seams_.gate_mutex);
    if (!test_seams_.gate) {
        VkSemaphoreTypeCreateInfo t{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        t.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo c{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &t};
        vkCreateSemaphore(device_, &c, nullptr, &test_seams_.gate);
    }
    ++test_seams_.gate_value;
    test_seams_.gate_armed = true;
}

void VkDeviceContext::open_test_gate() {
    VkSemaphore gate = VK_NULL_HANDLE;
    uint64_t val = 0;
    {
        std::lock_guard<std::mutex> lock(test_seams_.gate_mutex);
        gate = test_seams_.gate;
        val = test_seams_.gate_value;
    }
    if (!gate)
        return;
    VkSemaphoreSignalInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    si.semaphore = gate;
    si.value = val;
    vkSignalSemaphore(device_, &si);
}

} // namespace host::gfx
