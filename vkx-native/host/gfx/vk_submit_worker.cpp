#include "gfx/ab_toggle.h"
#include <fcntl.h>
#include <time.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "gfx/d3d12_xs_internal.h"
#include "gfx/memory/gpu_wait.h"
#include "gfx/runtime_invariants.h"
#include "gfx/textures/texture_commit_tracker.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_init_internal.h"
#include "gfx/xg_layout.h"
#include "threads/guest_thread.h"

#include "diag/diag.h"
#include "gfx/vk_submit_internal.h"
#include "os/clock.h"
#include "os/thread.h"

namespace host::gfx {

using namespace vk_submit_detail;

// ---------------------------------------------------------------- submit worker & segment scheduler
void VkDeviceContext::submit_worker_loop() {
    diag::set_thread_name("gfx_submit"); // events, the timeline and the CPU profiler name it
    // Elevate slightly above normal (Windows ABOVE_NORMAL / Linux nice -5; strictly below audio MMCSS/HIGHEST)
    // so GPU submission isn't preempted by normal/background workers on 8c/16t CPUs.
    (void)os::set_thread_nice(os::thread_id(), -5);
    submit_q_.worker_tid.store(os::thread_id(), std::memory_order_release);
    auto run_loop = [this]() {
        struct ArenaStagedScope {
            memory::ArenaHeap& heap;
            explicit ArenaStagedScope(memory::ArenaHeap& h) : heap(h) { heap.set_gpu_staged_overwrites(true); }
            ~ArenaStagedScope() { heap.set_gpu_staged_overwrites(false); }
        } arena_staged_scope(gpu_memory_.arena_heap());
        uint64_t last_wake_epoch = submit_q_.parked_wake_epoch.load(std::memory_order_acquire);
        struct UncorkGuard {
            memory::Submitter& sub;
            ~UncorkGuard() { sub.uncork(); }
        } uncork_guard{submitter_};
        uint32_t cork_run = 0;
        constexpr uint32_t kMaxCorkOps = 32;
        for (;;) {
            SubmitOp op;
            bool have_op = false;
            bool keep_corked = false;
            bool cork_for_unpark = false;
            VkQueue cork_queue = VK_NULL_HANDLE;
            uint64_t processed_seq = 0;
            uint64_t coalesced_here = 0;
            {
                std::unique_lock<std::mutex> lock(submit_q_.mutex);
                if (submit_q_.queue.empty() && !submit_q_.worker_paused_for_test) {
                    if (cork_run || submitter_.is_corked()) {
                        submitter_.uncork();
                        cork_run = 0;
                    }
                    submit_q_.worker_busy = false;
                    submit_q_.drained_cv.notify_all();
                    const uint32_t parked = submit_q_.parked_lanes.load(std::memory_order_acquire);
                    if (submit_q_.stop_worker.load(std::memory_order_acquire) &&
                        (parked == 0 || device_lost_.load(std::memory_order_acquire))) {
                        if (parked)
                            drop_parked_on_loss();
                        return;
                    }
                    if (parked > 0) {
                        // Pure event-driven wakeup via condition variable (no 200 us polling loop); bounded only by the
                        // earliest parked lane's hang-watchdog deadline so unsatisfied waits still stop loudly on time.
                        uint64_t earliest_since = UINT64_MAX;
                        for (uint32_t lane = 0; lane < kLogicalLanes; ++lane)
                            if (!lane_park_.parked[lane].empty() && lane_park_.parked_since_ns[lane] < earliest_since)
                                earliest_since = lane_park_.parked_since_ns[lane];
                        const uint64_t now = now_monotonic_ns();
                        const uint64_t limit = memory::gpu_wait_limit_ns();
                        const uint64_t deadline = (earliest_since != UINT64_MAX && earliest_since <= UINT64_MAX - limit)
                                                      ? earliest_since + limit
                                                      : now + limit;
                        uint64_t wait_ns = (deadline > now) ? (deadline - now) : 0ull;
                        if (p3_.hold && wait_ns > 200'000ull)
                            wait_ns = 200'000ull; // gate 79: the hold's release checks
                        if (wait_ns > 0) {
                            submit_q_.cv.wait_for(lock, std::chrono::nanoseconds(wait_ns), [&] {
                                return !submit_q_.queue.empty() || submit_q_.worker_paused_for_test ||
                                       submit_q_.stop_worker.load(std::memory_order_acquire) ||
                                       device_lost_.load(std::memory_order_acquire) ||
                                       submit_q_.parked_wake_epoch.load(std::memory_order_acquire) != last_wake_epoch;
                            });
                        }
                    } else {
                        submit_q_.cv.wait(lock, [&] {
                            return !submit_q_.queue.empty() || submit_q_.worker_paused_for_test ||
                                   submit_q_.stop_worker.load(std::memory_order_acquire);
                        });
                    }
                }
                if (submit_q_.worker_paused_for_test && !submit_q_.stop_worker.load(std::memory_order_acquire)) {
                    if (cork_run || submitter_.is_corked()) {
                        submitter_.uncork();
                        cork_run = 0;
                    }
                    submit_q_.worker_busy = false;
                    submit_q_.drained_cv.notify_all();
                    submit_q_.cv.wait(lock, [&] {
                        return !submit_q_.worker_paused_for_test ||
                               submit_q_.stop_worker.load(std::memory_order_acquire);
                    });
                }
                if (!submit_q_.queue.empty() &&
                    (!submit_q_.worker_paused_for_test || submit_q_.stop_worker.load(std::memory_order_acquire))) {
                    op = std::move(submit_q_.queue.front());
                    submit_q_.queue.pop_front();
                    if (op.has_waits)
                        submit_q_.queued_waiting_executes[vk_queue_for_lane(op.lane)].fetch_sub(
                            1, std::memory_order_relaxed);
                    processed_seq = op.submit_seq;
                    submit_q_.worker_busy = true;
                    have_op = true;
                    const bool single_q = (vk_queue_count_ <= 1u);
                    const bool lost = device_lost_.load(std::memory_order_acquire);
                    // B3 (single-queue intra-lane Execute coalescing): merge consecutive ready same-lane Execute ops
                    // already queued behind `op` into one batch/Retire/VkSubmitInfo2 when cutoffs and frame/unmap
                    // epochs match identically. Preserves per-Execute boundaries so mid-batch parks still retire
                    // completed tickets immediately.
                    if (single_q && !lost && op.kind == SubmitOp::Kind::Execute && !checking_mode() &&
                        lane_park_.parked[op.lane].empty()) {
                        while (!submit_q_.queue.empty() &&
                               can_coalesce_execute_op_locked(op, submit_q_.queue.front(), coalesced_here + 1u)) {
                            SubmitOp next = std::move(submit_q_.queue.front());
                            submit_q_.queue.pop_front();
                            if (next.has_waits)
                                submit_q_.queued_waiting_executes[vk_queue_for_lane(next.lane)].fetch_sub(
                                    1, std::memory_order_relaxed);
                            if (op.coalesced_bounds.empty())
                                op.coalesced_bounds.push_back({uint32_t(op.recs.size()), op.ticket, op.submit_seq});
                            op.recs.insert(op.recs.end(), next.recs.begin(), next.recs.end());
                            op.coalesced_bounds.push_back({uint32_t(op.recs.size()), next.ticket, next.submit_seq});
                            op.has_waits |= next.has_waits;
                            op.has_unknown_image_write |= next.has_unknown_image_write;
                            if (next.scans_at_enqueue > op.scans_at_enqueue)
                                op.scans_at_enqueue = next.scans_at_enqueue;
                            if (next.submit_seq > processed_seq)
                                processed_seq = next.submit_seq;
                            ++coalesced_here;
                        }
                    }
                    if (!lost && cork_run < kMaxCorkOps) {
                        const uint32_t op_vk_q = vk_queue_for_lane(op.lane);
                        if (op.kind == SubmitOp::Kind::Execute && lane_park_.parked[op.lane].empty()) {
                            if (has_corkable_followup_locked(op_vk_q, /*allow_present=*/true)) {
                                keep_corked = true;
                                cork_queue = queues_[op_vk_q];
                            } else if (single_q && submit_q_.parked_lanes.load(std::memory_order_acquire) != 0) {
                                cork_for_unpark = true;
                                cork_queue = queues_[0];
                            }
                        } else if (op.kind == SubmitOp::Kind::Signal && op.frame_fence == 0 && submitter_.is_corked()) {
                            if (has_corkable_followup_locked(op_vk_q, /*allow_present=*/true)) {
                                keep_corked = true;
                                cork_queue = queues_[op_vk_q];
                            } else if (single_q && submit_q_.parked_lanes.load(std::memory_order_acquire) != 0) {
                                cork_for_unpark = true;
                                cork_queue = queues_[0];
                            }
                        }
                    }
                    if (submit_q_.space_waiters > 0)
                        submit_q_.space_cv.notify_all();
                }
            }
            if (coalesced_here != 0) {
                std::lock_guard<std::mutex> sl(stats_mutex_);
                stats_.coalesced_executes += coalesced_here;
            }
            // Sample submit_q_.parked_wake_epoch BEFORE processing/unparking so any concurrent notify_parked_lanes() /
            // publish_frame_flag() bump that races with park_lane_item() is guaranteed to skip sleep on the next turn.
            last_wake_epoch = submit_q_.parked_wake_epoch.load(std::memory_order_acquire);
            if (keep_corked) {
                submitter_.cork(cork_queue);
                ++cork_run;
            } else if (cork_for_unpark) {
                submitter_.cork(cork_queue);
            }
            if (have_op)
                process_submit_op(op);
            if (__builtin_expect(p3_.hold || p3_.has_stash, 0))
                p3_tick(); // gate 79
            const bool single_q = (vk_queue_count_ <= 1u);
            if (submit_q_.parked_lanes.load(std::memory_order_acquire) > 0) {
                if (device_lost_.load(std::memory_order_acquire)) {
                    if (cork_run || submitter_.is_corked()) {
                        submitter_.uncork();
                        cork_run = 0;
                    }
                    drop_parked_on_loss();
                } else {
                    if (!single_q) {
                        if (cork_run || submitter_.is_corked()) {
                            submitter_.uncork();
                            cork_run = 0;
                        }
                    } else if (!submitter_.is_corked() && queues_[0] != VK_NULL_HANDLE) {
                        submitter_.cork(queues_[0]);
                    }
                    try_unpark_lanes();
                    check_parked_timeouts();
                }
            }
            if (!keep_corked && (cork_run || submitter_.is_corked())) {
                submitter_.uncork();
                cork_run = 0;
            } else if (keep_corked && have_op && op.kind == SubmitOp::Kind::Execute &&
                       !lane_park_.parked[op.lane].empty() && (cork_run || submitter_.is_corked())) {
                submitter_.uncork();
                cork_run = 0;
            }
            if (processed_seq) {
                Image::atomic_max_u64(submit_q_.seq_processed, processed_seq);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (__builtin_expect(submit_q_.seq_waiters.load(std::memory_order_relaxed) > 0, 0))
                    submit_q_.seq_processed.notify_all();
            }
        }
    };
    // When DLSS 5 Neural Rendering is active, enter GuestThread once on gfx_submit so in-process nvngx_dlssnr.dll
    // evaluations have zero per-frame TEB/altstack setup overhead. Zero cost when dlss_nr is off.
    if (dlss_nr_active_) {
        host::GuestThread::enter_current(run_loop, false);
    } else {
        run_loop();
    }
}

bool VkDeviceContext::can_coalesce_execute_op_locked(const SubmitOp& base, const SubmitOp& next,
                                                     size_t merged_ops) const noexcept {
    constexpr size_t kMaxCoalescedExecutes = 16;
    constexpr size_t kMaxCoalescedRecs = 64;
    if (vk_queue_count_ > 1u || checking_mode() || merged_ops >= kMaxCoalescedExecutes)
        return false;
    if (base.kind != SubmitOp::Kind::Execute || next.kind != SubmitOp::Kind::Execute)
        return false;
    if (base.lane != next.lane || base.lane >= kLogicalLanes || !lane_park_.parked[base.lane].empty())
        return false;
    if (base.recs.empty() || next.recs.empty() || base.recs.size() + next.recs.size() > kMaxCoalescedRecs)
        return false;
    if (base.extra != VK_NULL_HANDLE || next.extra != VK_NULL_HANDLE || base.has_extra_wait || base.has_gate_wait ||
        next.has_extra_wait || next.has_gate_wait)
        return false;
    if (base.exec_frame != next.exec_frame || base.enqueue_frame != next.enqueue_frame ||
        base.enqueue_unmap_seq != next.enqueue_unmap_seq)
        return false;
    return base.arena_write_cutoff == next.arena_write_cutoff &&
           base.direct_upload_cutoff == next.direct_upload_cutoff && base.rebind_cutoff == next.rebind_cutoff;
}

bool VkDeviceContext::has_corkable_followup_locked(uint32_t vk_q, bool allow_present) const noexcept {
    for (const SubmitOp& cand : submit_q_.queue) {
        if (cand.kind == SubmitOp::Kind::Signal) {
            if (cand.frame_fence != 0)
                return false;
            continue;
        }
        if (cand.kind == SubmitOp::Kind::Execute)
            return vk_queue_for_lane(cand.lane) == vk_q && lane_park_.parked[cand.lane].empty();
        if (cand.kind == SubmitOp::Kind::Present)
            return allow_present && vk_q == 0u && lane_park_.parked[0].empty();
        return false;
    }
    return false;
}

void VkDeviceContext::drop_parked_on_loss() {
    std::vector<std::function<void()>> ready;
    for (uint32_t lane = 0; lane < kLogicalLanes; ++lane) {
        if (lane_park_.parked[lane].empty())
            continue;
        while (!lane_park_.parked[lane].empty()) {
            ParkedItem item = std::move(lane_park_.parked[lane].front());
            lane_park_.parked[lane].pop_front();
            if (item.kind == ParkedItem::Kind::Execute) {
                const uint32_t rem_items =
                    item.coalesced_bounds.empty()
                        ? 1u
                        : uint32_t(item.coalesced_bounds.size() -
                                   std::min<size_t>(item.coalesced_bound_idx, item.coalesced_bounds.size()));
                if (rem_items) {
                    q_unsubmitted_[vk_queue_for_lane(lane)].fetch_sub(rem_items, std::memory_order_acq_rel);
                    q_queued_[vk_queue_for_lane(lane)].fetch_sub(rem_items, std::memory_order_acq_rel);
                }
                if (item.pending_writer_mask)
                    remove_parked_pending_writer(item);
                if (item.pending_ring_mask) {
                    gpu_memory_.note_frame_arena_ring_reader_cancelled(item.pending_ring_mask, item.pool4_rot_gen);
                    item.pending_ring_mask = 0;
                    item.pool4_rot_gen = 0;
                }
                if (item.pending_fixed_mask) {
                    gpu_memory_.note_frame_arena_fixed_reader_cancelled(item.pending_fixed_mask);
                    item.pending_fixed_mask = 0;
                }
                if (item.slot2_pending_token) {
                    gpu_memory_.slot2_checking().note_cancelled(item.slot2_pending_token);
                    item.slot2_pending_token = 0;
                }
                if (__builtin_expect(checking_mode() && item.lane != 0, 0))
                    note_peer_execute_finished(item.submit_seq);
                for (uint32_t i = item.rec_idx; i < item.recs.size(); ++i)
                    release_submission(item.recs[i]);
                if (item.coalesced_bounds.empty()) {
                    if (item.ticket)
                        completion_.advance_completed_ticket(item.ticket);
                } else {
                    for (size_t bi = item.coalesced_bound_idx; bi < item.coalesced_bounds.size(); ++bi)
                        if (item.coalesced_bounds[bi].ticket)
                            completion_.advance_completed_ticket(item.coalesced_bounds[bi].ticket);
                }
            } else if (item.kind == ParkedItem::Kind::Present) {
                if (item.present) {
                    if (!item.present->reserved_slots.empty()) {
                        release_ring_slots(item.present->reserved_slots);
                        item.present->reserved_slots.clear();
                    }
                    item.present->finish(kDxgiErrorDeviceRemoved, false, 0);
                }
            } else if (item.fence) {
                completion_.signal_fence_immediate(item.fence, item.fence_value, device_lost_, ready);
            }
        }
        submit_q_.parked_lanes.fetch_and(~(1u << lane), std::memory_order_acq_rel);
    }
    completion_.fence_cv.notify_all();
    submit_q_.drained_cv.notify_all();
    for (auto& fn : ready)
        fn();
}

void VkDeviceContext::record_marker_signal(uint64_t cell_va, uint64_t datum, uint32_t vk_queue,
                                           uint64_t timeline_value) {
    for (auto& h : lane_park_.marker_writers) {
        if (h.cell_va == cell_va) {
            // A non-increasing write (GPU reset to a lower value or reuse of a reset cell) starts a new lifetime:
            // older writes from before the reset must not satisfy future waits (A12).
            if (h.count > 0) {
                const auto& last = h.entries[(h.next + MarkerHistory::kCap - 1) % MarkerHistory::kCap];
                if (datum <= last.datum) {
                    h.count = 0;
                    h.next = 0;
                }
            }
            h.entries[h.next] = {datum, vk_queue, timeline_value};
            h.next = (h.next + 1) % MarkerHistory::kCap;
            if (h.count < MarkerHistory::kCap)
                ++h.count;
            return;
        }
    }
    MarkerHistory h{};
    h.cell_va = cell_va;
    h.entries[0] = {datum, vk_queue, timeline_value};
    h.count = 1;
    h.next = 1;
    lane_park_.marker_writers.push_back(h);
}

bool VkDeviceContext::try_resolve_wait(uint32_t consumer_vk_q, uint64_t cell_va, uint64_t datum, uint64_t wait_cell_gen,
                                       std::vector<VkSemaphoreSubmitInfo>& out_waits, bool& cross_queue, bool& cpu_wait,
                                       bool& completed_elided, bool& is_sync_cell, bool& is_frame_flag,
                                       bool& is_fallback, uint64_t (&peer_serial)[kMaxQueues],
                                       uint64_t (&dep_serial)[kMaxQueues], WaitWakeInfo* out_wake) {
    cpu_wait = false;
    completed_elided = false;
    is_sync_cell = false;
    is_frame_flag = false;
    is_fallback = false;
    if (out_wake)
        *out_wake = {};

    // 1. Once-per-frame Range E GPU flag (`gfx_gpu_flag_cell` 0x1475e75d0): wait on the FrameFlag timeline semaphore
    //    signalled by an empty vkQueueSubmit2 in publish_frame_flag() (Host Write Ordering Guarantee).
    if (is_frame_flag_cell(cell_va)) {
        is_frame_flag = true;
        cpu_wait = true;
        if (datum == 0) {
            if (out_wake)
                *out_wake = {WaitWakeInfo::Kind::FrameFlag, 0u, 0u};
            return true;
        }
        uint64_t pub = sync_cells_.frame_flag_submitted.load(std::memory_order_acquire);
        if (pub == 0 && datum == 1) {
            // Kept strictly for the boot-edge generation 1 initial value: grcDevice_CreateWindowAndDevice (0x14247932d,
            // write at 0x142479337) initializes *gfx_gpu_flag_cell = 1 before the first gfxRangeE_PublishGpuFlag
            // (0x14044b6b0) hook runs. Publish strictly generation 1 so runtime generations stay on the hook path.
            const uint64_t cur = __atomic_load_n(reinterpret_cast<const uint64_t*>(cell_va), __ATOMIC_ACQUIRE);
            if (cur >= 1) {
                publish_frame_flag(cell_va, 1);
                pub = sync_cells_.frame_flag_submitted.load(std::memory_order_acquire);
            }
        }
        if (pub >= datum) {
            VkSemaphoreSubmitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            w.semaphore = sync_cells_.frame_flag_sem;
            w.value = datum;
            w.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            add_semaphore_wait(out_waits, w);
            if (out_wake)
                *out_wake = {WaitWakeInfo::Kind::FrameFlag, 0u, datum};
            return true;
        }
        return false;
    }

    // 2. Registered `gfxGpuSync` cell (`gfx_gpu_sync_cells` 0x1475e6ef8, 128 cells): direct per-cell Vulkan timeline
    //    semaphore wait keyed strictly to `target_gen` (bumped by AllocCell via reset_sync_cell()). Never reads
    //    imported GPU memory; parks cleanly on CV if no matching signal in `target_gen` has been submitted yet.
    const int32_t cell_idx = sync_cell_index(cell_va);
    if (cell_idx >= 0) {
        is_sync_cell = true;
        if (datum == 0) {
            if (out_wake)
                *out_wake = {WaitWakeInfo::Kind::SyncCell, consumer_vk_q, 0u};
            return true;
        }
        const uint64_t target_gen = wait_cell_gen ? wait_cell_gen : sync_cell_generation(uint32_t(cell_idx));
        const SyncCellProdState& st = sync_cells_.state[cell_idx];
        const auto& hist = sync_cells_.history[cell_idx];
        bool matched = false;
        bool exact_boundary = false;
        SyncCellHistory::Entry best{};
        for (uint32_t k = 0; k < hist.count; ++k) {
            const uint32_t idx = (hist.next + SyncCellHistory::kCap - 1 - k) % SyncCellHistory::kCap;
            const auto& e = hist.entries[idx];
            if (e.gen > target_gen)
                continue; // skip newer generation entries; keep scanning for `target_gen`
            if (e.gen < target_gen) {
                if (matched)
                    exact_boundary = true;
                break;
            }
            if (e.value < datum) {
                if (matched)
                    exact_boundary = true;
                break;
            }
            best = e;
            matched = true;
        }
        if (matched && !exact_boundary) {
            // If nothing from `target_gen` was ever evicted (`hist.count < kCap` or `last_evicted_gen < target_gen`),
            // OR `best` is the very first signal of `target_gen`, OR the newest evicted signal in `target_gen` was
            // strictly below `datum`, then `best` is provably the exact first signal >= `datum` (no fallback needed).
            if (hist.count < SyncCellHistory::kCap || st.last_evicted_gen < target_gen ||
                (st.cur_gen == target_gen && best.sem_val == st.first_sem_in_gen) ||
                (st.last_evicted_gen == target_gen && st.last_evicted_val < datum))
                exact_boundary = true;
        }
        if (matched && exact_boundary) {
            VkSemaphoreSubmitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            w.semaphore = sync_cells_.sems[cell_idx];
            w.value = best.sem_val;
            w.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            add_semaphore_wait(out_waits, w);
            if (best.vk_queue < vk_queue_count_) {
                if (best.vk_serial > dep_serial[best.vk_queue])
                    dep_serial[best.vk_queue] = best.vk_serial;
                if (best.vk_queue != consumer_vk_q) {
                    cross_queue = true;
                    sync_cells_.cross_queue_gen[cell_idx] = target_gen;
                    if (best.vk_serial > peer_serial[best.vk_queue])
                        peer_serial[best.vk_queue] = best.vk_serial;
                }
            }
            if (out_wake)
                *out_wake = {WaitWakeInfo::Kind::SyncCell, best.vk_queue, best.vk_serial};
            return true;
        }
        // History overflowed while still in `target_gen` and `datum <= last_evicted_val` (strictly older than the
        // ring's oldest entry in `target_gen`): wait on `last_evicted_sem` and NEVER credit a newer `peer_serial`.
        if (st.last_evicted_gen == target_gen && st.last_evicted_sem > 0 && st.last_evicted_val >= datum) {
            VkSemaphoreSubmitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
            w.semaphore = sync_cells_.sems[cell_idx];
            w.value = st.last_evicted_sem;
            w.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            add_semaphore_wait(out_waits, w);
            for (uint32_t q = 0; q < vk_queue_count_; ++q) {
                if (st.evicted_max_serial[q] > dep_serial[q])
                    dep_serial[q] = st.evicted_max_serial[q];
                if (q != consumer_vk_q && st.evicted_max_serial[q] > 0) {
                    cross_queue = true;
                    sync_cells_.cross_queue_gen[cell_idx] = target_gen;
                }
            }
            if (out_wake)
                *out_wake = {WaitWakeInfo::Kind::SyncCell, UINT32_MAX, 0u};
            return true;
        }
        return false;
    }

    // 3. Fallback strictly for standalone unit tests without registered guest sync globals.
    //    When guest sync globals are registered (all production runs), unregistered Slot-74 waits stop loudly —
    //    never falling back to volatile CPU-memory polling or GPU-memory-cell marker tracking (DESIGN.md §4).
    is_fallback = true;
    if (__builtin_expect(has_sync_cell_registration() || has_frame_flag_registration(), 0)) {
        DIAG(gpu_sync_fallback, "op=slot74_wait va=0x%" PRIx64 " datum=%" PRIu64 " q=%u", cell_va, datum,
             consumer_vk_q);
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "unregistered slot 74 wait at 0x%llx (datum=%llu, q=%u) while guest sync globals are registered",
                      static_cast<unsigned long long>(cell_va), static_cast<unsigned long long>(datum), consumer_vk_q);
        stop_loudly(buf, 0);
    }
    const uint64_t cur = datum <= 0xFFFFFFFFull ? *reinterpret_cast<const volatile uint32_t*>(cell_va)
                                                : *reinterpret_cast<const volatile uint64_t*>(cell_va);
    std::atomic_thread_fence(std::memory_order_acquire);
    // H1: Resolve known GPU writers BEFORE the CPU fast path and ALWAYS retain the first Vulkan cross-queue timeline
    // semaphore wait even if the CPU already sees the marker value or the producer timeline complete — in Vulkan,
    // host observation carries no GPU-side memory visibility guarantee between queues. Once `consumer_vk_q` has
    // already established an ALL_COMMANDS timeline wait covering `best.timeline_value` AND the producer serial is
    // GPU-completed with `cur >= datum`, a duplicate wait on that same already-visible serial can be safely elided.
    // A12: Walk newest-to-oldest so any GPU reset below `datum` or CPU reset after a retired write invalidates
    // earlier history instead of admitting a wait against a prior cell lifetime.
    uint32_t last_known_prod_q = UINT32_MAX;
    uint64_t last_known_prod_serial = 0;
    for (auto& h : lane_park_.marker_writers) {
        if (h.cell_va != cell_va)
            continue;
        if (h.count > 0) {
            const auto& newest = h.entries[(h.next + MarkerHistory::kCap - 1) % MarkerHistory::kCap];
            last_known_prod_q = newest.vk_queue;
            last_known_prod_serial = newest.timeline_value;
        }
        bool found = false;
        MarkerHistory::Entry best{};
        for (uint32_t k = 0; k < h.count; ++k) {
            const uint32_t idx = (h.next + MarkerHistory::kCap - 1 - k) % MarkerHistory::kCap;
            const auto& e = h.entries[idx];
            if (e.datum < datum)
                break; // a later GPU write reset the cell below target
            if (cur < datum) {
                uint64_t done = q_completed_[e.vk_queue].load(std::memory_order_acquire);
                if (done < e.timeline_value && timelines_[e.vk_queue] != VK_NULL_HANDLE)
                    (void)vkGetSemaphoreCounterValue(device_, timelines_[e.vk_queue], &done);
                if (done >= e.timeline_value)
                    break; // `e` already retired and flushed to host, yet cell is < datum: CPU reset the cell
            }
            best = e;
            found = true;
        }
        if (found) {
            if (best.vk_queue < vk_queue_count_ && best.timeline_value > dep_serial[best.vk_queue])
                dep_serial[best.vk_queue] = best.timeline_value;
            if (best.vk_queue != consumer_vk_q) {
                const bool already_visible =
                    best.timeline_value <= frontiers_.last_waited_peer[consumer_vk_q][best.vk_queue];
                const bool already_done =
                    cur >= datum && best.timeline_value <= q_completed_[best.vk_queue].load(std::memory_order_acquire);
                if (already_visible && already_done) {
                    completed_elided = true;
                    if (out_wake)
                        *out_wake = {WaitWakeInfo::Kind::Elided, best.vk_queue, best.timeline_value};
                } else {
                    VkSemaphoreSubmitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
                    w.semaphore = timelines_[best.vk_queue];
                    w.value = best.timeline_value;
                    w.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    add_semaphore_wait(out_waits, w);
                    cross_queue = true;
                    if (out_wake)
                        *out_wake = {WaitWakeInfo::Kind::GpuMarker, best.vk_queue, best.timeline_value};
                }
            } else if (out_wake) {
                *out_wake = {WaitWakeInfo::Kind::SameQueue, best.vk_queue, best.timeline_value};
            }
            return true;
        }
        break;
    }

    // CPU-written startup/worker cells (no active GPU writer matching current cell lifetime).
    cpu_wait = true;
    if (cur >= datum) {
        if (out_wake)
            *out_wake = {WaitWakeInfo::Kind::Cpu, last_known_prod_q, last_known_prod_serial};
        return true;
    }
    return false;
}

void VkDeviceContext::lane_parks(uint32_t lane, uint64_t cell_va, uint64_t datum) {
    lane_park_.park_start_ns[lane] = now_monotonic_ns();
    lane_park_.park_cell[lane] = cell_va;
    lane_park_.park_datum[lane] = datum;
    lane_park_.park_checks[lane] = 0;
    lane_park_.park_wake[lane] = {};
}

void VkDeviceContext::lane_unparked(uint32_t lane) {
    if (!lane_park_.park_start_ns[lane])
        return;
    const uint64_t ns = now_monotonic_ns() - lane_park_.park_start_ns[lane];
    lane_park_.park_start_ns[lane] = 0;
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        stats_.slot74_park_ns += ns;
        stats_.slot74_park_longest_ns = std::max(stats_.slot74_park_longest_ns, ns);
    }
    if (__builtin_expect(stutter_log_active(), 0)) {
        const uint64_t datum = lane_park_.park_datum[lane];
        const uint64_t va = lane_park_.park_cell[lane];
        const uint64_t now = !va                      ? 0
                             : datum <= 0xFFFFFFFFull ? *reinterpret_cast<const volatile uint32_t*>(va)
                                                      : *reinterpret_cast<const volatile uint64_t*>(va);
        const WaitWakeInfo& wi = lane_park_.park_wake[lane];
        const char* wake_name = "unknown";
        switch (wi.kind) {
        case WaitWakeInfo::Kind::Cpu:
            wake_name = "cpu";
            break;
        case WaitWakeInfo::Kind::GpuMarker:
            wake_name = "gpu_marker";
            break;
        case WaitWakeInfo::Kind::SameQueue:
            wake_name = "same_q";
            break;
        case WaitWakeInfo::Kind::Elided:
            wake_name = "elided";
            break;
        case WaitWakeInfo::Kind::SyncCell:
            wake_name = "sync_cell";
            break;
        case WaitWakeInfo::Kind::FrameFlag:
            wake_name = "frame_flag";
            break;
        case WaitWakeInfo::Kind::None:
            break;
        }
        const int prod_q = (wi.producer_vk_q < vk_queue_count_) ? int(wi.producer_vk_q) : -1;
        const uint64_t prod_post = prod_q >= 0 ? q_submitted_[prod_q].load(std::memory_order_acquire) : 0ull;
        const uint64_t prod_done = prod_q >= 0 ? q_completed_[prod_q].load(std::memory_order_acquire) : 0ull;
        char detail[288];
        std::snprintf(detail, sizeof detail,
                      "lane=%u cell=0x%llx datum=%llu now=%llu pred=ge wake=%s prod_q=%d prod_ser=%llu "
                      "prod_post=%llu prod_done=%llu checks=%llu",
                      lane, static_cast<unsigned long long>(va), static_cast<unsigned long long>(datum),
                      static_cast<unsigned long long>(now), wake_name, prod_q,
                      static_cast<unsigned long long>(wi.producer_serial), static_cast<unsigned long long>(prod_post),
                      static_cast<unsigned long long>(prod_done),
                      static_cast<unsigned long long>(lane_park_.park_checks[lane]));
        log_stutter_event("PARK", ns, detail);
    }
}

void VkDeviceContext::try_unpark_lanes() {
    bool progress = true;
    while (progress && !device_lost_.load(std::memory_order_acquire)) {
        progress = false;
        for (uint32_t lane = 0; lane < kLogicalLanes; ++lane) {
            if (lane == 0 && (p3_.hold || p3_.has_stash))
                continue; // gate 79: the held tail waits for its release; a pending join for p3_tick
            while (!lane_park_.parked[lane].empty()) {
                ParkedItem& front = lane_park_.parked[lane].front();
                const uint32_t old_r = front.rec_idx, old_s = front.seg_idx;
                bool submitted = false;
                if (front.kind == ParkedItem::Kind::Execute) {
                    ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
                    submitted = try_submit_item(front, /*allow_park=*/false);
                } else {
                    submitted = try_submit_item(front, /*allow_park=*/false);
                }
                if (!submitted) {
                    if (front.rec_idx != old_r || front.seg_idx != old_s) {
                        lane_park_.parked_since_ns[lane] = now_monotonic_ns();
                        progress = true;
                    } else {
                        ++lane_park_.park_checks[lane];
                    }
                    break;
                }
                lane_park_.parked[lane].pop_front();
                progress = true;
                if (__builtin_expect(lane == 0 && p3_.has_stash && !p3_.hold, 0))
                    p3_join_now(VK_NULL_HANDLE); // gate 79: a deferred-join DLSS batch left the queue here: join now
                if (lane_park_.parked[lane].empty()) {
                    lane_unparked(lane);
                    submit_q_.parked_lanes.fetch_and(~(1u << lane), std::memory_order_acq_rel);
                    submit_q_.space_cv.notify_all();
                    submit_q_.drained_cv.notify_all();
                } else {
                    lane_park_.parked_since_ns[lane] = now_monotonic_ns();
                }
            }
        }
    }
}

void VkDeviceContext::check_parked_timeouts() {
    if (submit_q_.parked_lanes.load(std::memory_order_acquire) == 0)
        return;
    const uint64_t now = now_monotonic_ns();
    const uint64_t limit = memory::gpu_wait_limit_ns();
    for (uint32_t lane = 0; lane < kLogicalLanes; ++lane) {
        if (lane_park_.parked[lane].empty() || (lane == 0 && p3_.hold))
            continue;
        if (now - lane_park_.parked_since_ns[lane] <= limit)
            continue;
        const ParkedItem& front = lane_park_.parked[lane].front();
        uint64_t cell_va = 0, datum = 0, actual = 0;
        if (front.kind == ParkedItem::Kind::Execute && front.rec_idx < front.recs.size()) {
            const auto& segs = front.recs[front.rec_idx]->segments;
            if (front.seg_idx < segs.size() && !segs[front.seg_idx].waits.empty()) {
                cell_va = segs[front.seg_idx].waits[0].cell_va;
                datum = segs[front.seg_idx].waits[0].datum;
                actual = datum <= 0xFFFFFFFFull ? *reinterpret_cast<const volatile uint32_t*>(cell_va)
                                                : *reinterpret_cast<const volatile uint64_t*>(cell_va);
            }
        }
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "list slot 74 on queue lane %u waited %llu s for [0x%llx] >= %llu (holds %llu; no GPU or CPU "
                      "writer satisfied it)",
                      lane, static_cast<unsigned long long>(limit / 1'000'000'000ull),
                      static_cast<unsigned long long>(cell_va), static_cast<unsigned long long>(datum),
                      static_cast<unsigned long long>(actual));
        stop_loudly(buf, 0);
    }
}


// gate 79 (GFX_P3_HOLE): Full Phase 3, worker side (see P3Hole in vk_backend.h)
namespace {
bool p3_item_has_pass(const vk_detail::ParkedItem& it, uint32_t p) {
    if (p >= 256)
        return false;
    for (const Recording* rec : it.recs)
        for (const auto& seg : rec->segments)
            if ((seg.pass_mask[p >> 6] >> (p & 63)) & 1ull)
                return true;
    return false;
}
bool p3_item_within(const vk_detail::ParkedItem& it, const uint64_t* m) {
    bool any = false;
    for (const Recording* rec : it.recs)
        for (const auto& seg : rec->segments) {
            if (seg.has_unknown_pass)
                return false;
            for (int i = 0; i < 4; ++i) {
                if (seg.pass_mask[i] & ~m[i])
                    return false;
                any |= seg.pass_mask[i] != 0;
            }
        }
    return any;
}
template <class Ring> void p3_free_cb(Ring& ring, VkCommandBuffer& cb) {
    for (auto& r : ring)
        if (r.cb == cb) {
            r.tag = 0;
            r.kind = 0;
        }
    cb = VK_NULL_HANDLE;
}
enum P3Release : uint32_t { kRelStop = 0, kRelTimeout, kRelStarve, kRelNonExec, kRelPark, kRelVerify, kRelLimit, kRelStop2 };
} // namespace

// The first frame N+1 list is about to enter the hole: check the held tail's use of the depth image (tracked at
// record time) and apply its ClearDepthStencilView calls on it ahead of the hole, as frame N+1 would see them.
bool VkDeviceContext::p3_hole_begin(ParkedItem& first) {
    std::vector<Recording::P3DsvClear> clears;
    const uint64_t dimg = reinterpret_cast<uint64_t>(p3_.depth);
    for (const ParkedItem& p : lane_park_.parked[0]) {
        if (p.kind != ParkedItem::Kind::Execute)
            continue;
        for (size_t ri = p.rec_idx; ri < p.recs.size(); ++ri) {
            const Recording* rec = p.recs[ri];
            for (uint64_t w : rec->p3_ds_written)
                if (w == dimg || w == UINT64_MAX) {
                    p3_.verify_why = 2; // the tail draws into it
                    return false;
                }
            for (const auto& [cimg, c] : rec->p3_dsv_clears) {
                if (cimg != dimg)
                    continue;
                if (c.nrects != 0 || c.base_mip != 0 || c.base_layer != 0 || c.mip_count > 1 || c.layer_count > 1) {
                    p3_.verify_why = 3;
                    return false;
                }
                clears.push_back(c);
            }
        }
    }
    VkCommandBuffer pre = VK_NULL_HANDLE;
    p3_.cb_restore = p3_take_cb();
    p3_.cb_post = p3_take_cb();
    if (!clears.empty())
        pre = p3_take_cb();
    if (!p3_.cb_restore || !p3_.cb_post || (!clears.empty() && !pre)) {
        p3_.verify_why = 4;
        p3_free_cb(p3_.ring, p3_.cb_restore);
        p3_free_cb(p3_.ring, p3_.cb_post);
        if (pre)
            p3_free_cb(p3_.ring, pre);
        return false;
    }
    if (pre) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(pre, &bi);
        p3_full_barrier(pre);
        p3_ts(pre, 2, false);
        for (const auto& c : clears) {
            VkImageAspectFlags a = 0;
            if ((c.flags & 1u) && (p3_.depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
                a |= VK_IMAGE_ASPECT_DEPTH_BIT;
            if ((c.flags & 2u) && (p3_.depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
                a |= VK_IMAGE_ASPECT_STENCIL_BIT;
            if (!a)
                continue;
            const VkClearDepthStencilValue v{c.depth, c.stencil};
            const VkImageSubresourceRange r{a, 0, 1, 0, 1};
            vkCmdClearDepthStencilImage(pre, p3_.depth, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &r);
            p3_full_barrier(pre);
        }
        p3_ts(pre, 2, true);
        vkEndCommandBuffer(pre);
        first.p3_pre_cb = pre;
    }
    p3_.hole_started = true;
    ++p3_.n_holes;
    return true;
}

// 0: hold it (the caller parks it behind the tail); 1: submitted past the tail; 2: the hold was released (the caller
// queues it as usual, behind the released tail)
int VkDeviceContext::p3_try_bypass(ParkedItem& item) {
    {
        uint64_t m[4]{};
        for (const Recording* rec : item.recs)
            for (const auto& seg : rec->segments)
                for (int i = 0; i < 4; ++i)
                    m[i] |= seg.pass_mask[i];
        int n = 0, k = 0;
        for (uint32_t p = 0; p < 256 && k < 8; ++p)
            if ((m[p >> 6] >> (p & 63)) & 1ull) {
                n += std::snprintf(p3_.last_passes + n, sizeof p3_.last_passes - n, "%s%u", k ? "," : "", p);
                ++k;
            }
        if (!k)
            std::snprintf(p3_.last_passes, sizeof p3_.last_passes, "-");
    }
    const bool hoist = !p3_.seen_present && p3_item_within(item, p3_hoist_mask());
    if (!hoist && !p3_.seen_present)
        return 0;
    if (!hoist) {
        // the hole ends at the first frame N+1 list that renders into an image the evaluate uses, or that was recorded
        // before the P3 tracking began (GFX_P3_STOP: also at a pass id; 0, the default, disables that)
        bool guard = false;
        for (const Recording* rec : item.recs)
            for (uint64_t img : rec->p3_rt_images)
                if (img == UINT64_MAX || p3_is_guard_image(img))
                    guard = true;
        if (guard || (p3_stop_pass() && p3_item_has_pass(item, p3_stop_pass()))) {
            p3_release(kRelStop);
            return 2;
        }
        if (p3_.hole_items >= p3_max_items()) {
            p3_release(kRelLimit);
            return 2;
        }
        if (!p3_.hole_started && !p3_hole_begin(item)) {
            p3_release(kRelVerify);
            return 2;
        }
    }
    item.p3_bypass = true;
    bool ok = false;
    {
        ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
        ok = try_submit_item(item, /*allow_park=*/false);
    }
    if (ok) {
        if (hoist) {
            ++p3_.hoisted;
            ++p3_.n_hoisted;
        } else {
            ++p3_.hole_items;
            ++p3_.n_items;
        }
        return 1;
    }
    item.p3_bypass = false; // its rest runs behind the tail
    p3_release(kRelPark);
    return 2;
}

void VkDeviceContext::p3_release(uint32_t reason) {
    if (!p3_.hold)
        return;
    p3_.hold = false;
    ++p3_.n_rel[std::min<uint32_t>(reason, 7u)];
    p3_.hole_us_sum += (now_monotonic_ns() - p3_.hold_t0) / 1000u;
    auto& parked = lane_park_.parked[0];
    ParkedItem* last_exec = nullptr;
    for (ParkedItem& p : parked) {
        p.p3_dlss_rest = false;
        if (p.kind == ParkedItem::Kind::Execute)
            last_exec = &p;
    }
    VkCommandBuffer restore = VK_NULL_HANDLE;
    if (p3_.hole_started && last_exec && p3_.cb_restore && p3_.cb_post) {
        // the tail sees frame N's depth (the snapshot); frame N+1's comes back after the tail's last list
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        restore = p3_.cb_restore;
        vkBeginCommandBuffer(restore, &bi);
        p3_full_barrier(restore);
        p3_ts(restore, 3, false);
        VkImageCopy r{};
        r.srcSubresource = r.dstSubresource = {p3_.depth_aspects, 0, 0, 1};
        r.extent = {p3_.depth_w, p3_.depth_h, 1};
        vkCmdCopyImage(restore, p3_.depth, VK_IMAGE_LAYOUT_GENERAL, p3_.n1->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        p3_full_barrier(restore);
        vkCmdCopyImage(restore, p3_.snap->image, VK_IMAGE_LAYOUT_GENERAL, p3_.depth, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        p3_full_barrier(restore);
        p3_ts(restore, 3, true);
        vkEndCommandBuffer(restore);
        VkCommandBuffer post = p3_.cb_post;
        vkBeginCommandBuffer(post, &bi);
        p3_full_barrier(post);
        p3_ts(post, 4, false);
        vkCmdCopyImage(post, p3_.n1->image, VK_IMAGE_LAYOUT_GENERAL, p3_.depth, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        p3_full_barrier(post);
        p3_ts(post, 4, true);
        vkEndCommandBuffer(post);
        last_exec->p3_post_cb = post;
        p3_.cb_restore = p3_.cb_post = VK_NULL_HANDLE;
        ++p3_.n_restores;
    } else {
        p3_free_cb(p3_.ring, p3_.cb_restore);
        p3_free_cb(p3_.ring, p3_.cb_post);
    }
    p3_join_now(restore);
    if (!parked.empty()) {
        lane_park_.parked_since_ns[0] = now_monotonic_ns();
        submit_q_.parked_lanes.fetch_or(1u, std::memory_order_acq_rel);
    } else {
        submit_q_.parked_lanes.fetch_and(~1u, std::memory_order_acq_rel);
        submit_q_.space_cv.notify_all();
        submit_q_.drained_cv.notify_all();
    }
    if (p3_.n_holds <= 40u) {
        static const char* const kWhy[8] = {"stop", "timeout", "starve", "non-exec", "park", "verify", "limit", "dlss-done"};
        std::fprintf(stderr,
                     "[gfx] P3: hold %llu released (%s): %u hole lists, %u hoisted, %zu held, present %d, %llu us; "
                     "last list passes %s; verify %u\n",
                     (unsigned long long)p3_.n_holds, kWhy[std::min<uint32_t>(reason, 7u)], p3_.hole_items,
                     p3_.hoisted, parked.size(), int(p3_.seen_present),
                     (unsigned long long)((now_monotonic_ns() - p3_.hold_t0) / 1000u), p3_.last_passes,
                     p3_.verify_why);
    }
    if (p3_.n_holds % 250u == 1u) {
        std::fprintf(stderr,
                     "[gfx] P3: holds %llu holes %llu (avg %.2f lists, %.2f hoisted, %.0f us held) restores %llu "
                     "snapshot refusals %llu | releases: stop %llu timeout %llu starve %llu non-exec %llu park %llu "
                     "verify %llu limit %llu dlss-done %llu\n",
                     (unsigned long long)p3_.n_holds, (unsigned long long)p3_.n_holes,
                     p3_.n_holes ? double(p3_.n_items) / double(p3_.n_holes) : 0.0,
                     p3_.n_holds ? double(p3_.n_hoisted) / double(p3_.n_holds) : 0.0,
                     p3_.n_holds ? double(p3_.hole_us_sum) / double(p3_.n_holds) : 0.0,
                     (unsigned long long)p3_.n_restores, (unsigned long long)p3_.n_snap_refused,
                     (unsigned long long)p3_.n_rel[kRelStop], (unsigned long long)p3_.n_rel[kRelTimeout],
                     (unsigned long long)p3_.n_rel[kRelStarve], (unsigned long long)p3_.n_rel[kRelNonExec],
                     (unsigned long long)p3_.n_rel[kRelPark], (unsigned long long)p3_.n_rel[kRelVerify],
                     (unsigned long long)p3_.n_rel[kRelLimit], (unsigned long long)p3_.n_rel[kRelStop2]);
        std::fprintf(stderr, "[gfx] P3: GPU copy time (us avg): snapshot %.1f (%llu) pre-clear %.1f (%llu) restore %.1f "
                             "(%llu) copy-back %.1f (%llu)\n",
                     p3_.copy_n[1] ? p3_.copy_ns[1] / 1e3 / p3_.copy_n[1] : 0.0, (unsigned long long)p3_.copy_n[1],
                     p3_.copy_n[2] ? p3_.copy_ns[2] / 1e3 / p3_.copy_n[2] : 0.0, (unsigned long long)p3_.copy_n[2],
                     p3_.copy_n[3] ? p3_.copy_ns[3] / 1e3 / p3_.copy_n[3] : 0.0, (unsigned long long)p3_.copy_n[3],
                     p3_.copy_n[4] ? p3_.copy_ns[4] / 1e3 / p3_.copy_n[4] : 0.0, (unsigned long long)p3_.copy_n[4]);
    }
}

// Each worker turn: start a hold after a deferred-join DLSS batch, end one that has run its course, and post the
// join of a deferred fork that no hold covers.
void VkDeviceContext::p3_tick() {
    if (device_lost_.load(std::memory_order_acquire)) {
        p3_.hold = false;
        return;
    }
    if (p3_.hold) {
        const uint64_t now = now_monotonic_ns();
        if (submit_q_.stop_worker.load(std::memory_order_acquire) || now - p3_.hold_t0 > p3_hold_max_ns()) {
            p3_release(kRelTimeout);
        } else {
            // queue 0 has run everything posted and the evaluate is done (or no frame N+1 list came): stop holding
            uint64_t q0 = 0, dl = 0;
            (void)vkGetSemaphoreCounterValue(device_, timelines_[0], &q0);
            (void)vkGetSemaphoreCounterValue(device_, p3_.sem, &dl);
            if (dl >= p3_.join_value)
                p3_release(kRelStop2); // the evaluate is done on the GPU: the tail goes now
            else if (q0 >= q_submitted_[0].load(std::memory_order_acquire) && p3_.hole_items == 0)
                p3_release(kRelStarve);
        }
        return;
    }
    if (p3_.has_stash) {
        auto& pk = lane_park_.parked[0];
        if ((pk.empty() || (pk.front().kind == ParkedItem::Kind::Execute && pk.front().p3_dlss_rest)) &&
            !device_lost_.load(std::memory_order_acquire)) {
            p3_.hold = true;
            p3_.seen_present = false;
            p3_.hole_started = false;
            p3_.verify_why = 0;
            std::snprintf(p3_.last_passes, sizeof p3_.last_passes, "-");
            for (const ParkedItem& p : pk)
                if (p.kind == ParkedItem::Kind::Present)
                    p3_.seen_present = true;
            p3_.hole_items = 0;
            p3_.hoisted = 0;
            p3_.hold_t0 = now_monotonic_ns();
            ++p3_.n_holds;
            submit_q_.parked_lanes.fetch_or(1u, std::memory_order_acq_rel); // drains wait for the held tail
        } else {
            p3_join_now(VK_NULL_HANDLE);
        }
    }
}

void VkDeviceContext::process_submit_op(SubmitOp& op) {
    if (device_lost_.load(std::memory_order_acquire)) {
        if (op.kind == SubmitOp::Kind::Execute) {
            const uint32_t item_count = op.coalesced_bounds.empty() ? 1u : uint32_t(op.coalesced_bounds.size());
            q_unsubmitted_[vk_queue_for_lane(op.lane)].fetch_sub(item_count);
            q_queued_[vk_queue_for_lane(op.lane)].fetch_sub(item_count);
            if (op.pending_ring_mask) {
                gpu_memory_.note_frame_arena_ring_reader_cancelled(op.pending_ring_mask, op.pool4_rot_gen);
                op.pending_ring_mask = 0;
                op.pool4_rot_gen = 0;
            }
            if (op.pending_fixed_mask) {
                gpu_memory_.note_frame_arena_fixed_reader_cancelled(op.pending_fixed_mask);
                op.pending_fixed_mask = 0;
            }
            if (op.slot2_pending_token) {
                gpu_memory_.slot2_checking().note_cancelled(op.slot2_pending_token);
                op.slot2_pending_token = 0;
            }
            if (__builtin_expect(checking_mode() && op.lane != 0, 0))
                note_peer_execute_finished(op.submit_seq);
            for (Recording* rec : op.recs)
                release_submission(rec);
            if (op.coalesced_bounds.empty()) {
                if (op.ticket)
                    completion_.advance_completed_ticket(op.ticket);
            } else {
                for (const auto& b : op.coalesced_bounds)
                    if (b.ticket)
                        completion_.advance_completed_ticket(b.ticket);
            }
        } else if (op.kind == SubmitOp::Kind::Signal && op.fence) {
            std::vector<std::function<void()>> ready;
            completion_.signal_fence_immediate(op.fence, op.fence_value, device_lost_, ready);
            completion_.fence_cv.notify_all();
            for (auto& fn : ready)
                fn();
        } else if (op.kind == SubmitOp::Kind::MapTiles && op.map_unmap_seq != 0) {
            notify_map_tiles_unmap_applied(op.map_unmap_seq);
        } else if (op.kind == SubmitOp::Kind::FlushMemory && op.flush_wait) {
            std::lock_guard<std::mutex> fl(op.flush_wait->mu);
            op.flush_wait->done = true;
            op.flush_wait->cv.notify_all();
        } else if (op.kind == SubmitOp::Kind::Present && op.present) {
            if (!op.present->reserved_slots.empty()) {
                release_ring_slots(op.present->reserved_slots);
                op.present->reserved_slots.clear();
            }
            op.present->finish(kDxgiErrorDeviceRemoved, false, 0);
        }
        return;
    }
    switch (op.kind) {
    case SubmitOp::Kind::MapTiles: {
        bool replaced_existing = false;
        std::vector<std::pair<uint64_t, uint64_t>> changed_mapped_runs;
        {
            ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
            replaced_existing = gpu_memory_.gpu_pages_mapped(
                op.alias_va, op.map_frames.empty() ? nullptr : op.map_frames.data(), op.map_pages,
                op.map_frames.empty() ? op.map_unmap_seq : 0, &changed_mapped_runs, op.submit_seq);
            // Reclaim completed ArenaHeap retirements during long MapTiles bursts (e.g. loading/streaming churn
            // without intervening Execute ops) so pending_free spans return to VRAM slabs instead of spilling.
            if (gpu_memory_.arena_heap().stats().pending_free_bytes >= (32ull << 20))
                gpu_memory_.drain_notifications();
        }
        if (op.map_frames.empty() || op.map_unmap_seq != 0 || replaced_existing) {
            nb_.unmap_gen.fetch_add(1, std::memory_order_release);
            nb_.mapping_gen.fetch_add(1, std::memory_order_release);
        }
        if (!changed_mapped_runs.empty())
            on_slot70_map_tiles_replaced(this, changed_mapped_runs.data(), changed_mapped_runs.size());
        if (op.map_unmap_seq != 0)
            notify_map_tiles_unmap_applied(op.map_unmap_seq);
        break;
    }
    case SubmitOp::Kind::FlushMemory: {
        {
            std::lock_guard<std::mutex> sl(stats_mutex_);
            ++stats_.flush_memory_scans;
        }
        memory::SyncPoint sp{};
        {
            ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
            gpu_memory_.drain_notifications();
        }
        if (op.flush_wait) {
            std::lock_guard<std::mutex> fl(op.flush_wait->mu);
            op.flush_wait->sp = sp;
            op.flush_wait->done = true;
            op.flush_wait->cv.notify_all();
        }
        break;
    }
    case SubmitOp::Kind::FlushBufferNulls:
        submit_buffer_nulls_fixup_on_worker();
        break;
    case SubmitOp::Kind::Signal:
        if (!lane_park_.parked[op.lane].empty() || (op.lane == 0 && p3_.hold)) { // gate 79: behind the held tail
            ParkedItem p;
            p.kind = ParkedItem::Kind::Signal;
            p.lane = op.lane;
            p.fence = op.fence;
            p.fence_value = op.fence_value;
            p.frame_fence = op.frame_fence;
            p.present_submit_seq = op.present_submit_seq;
            p.enqueue_tsc = op.enqueue_tsc;
            lane_park_.parked[op.lane].push_back(std::move(p));
        } else {
            process_signal_op(op.lane, op.fence, op.fence_value, op.frame_fence, op.present_submit_seq, op.enqueue_tsc);
        }
        break;
    case SubmitOp::Kind::Execute:
        process_execute_op(op);
        break;
    case SubmitOp::Kind::Present:
        if (p3_.hold)
            p3_.seen_present = true; // gate 79: frame N+1's lists follow
        if (!lane_park_.parked[0].empty() || p3_.hold) {
            ParkedItem p;
            p.kind = ParkedItem::Kind::Present;
            p.lane = 0;
            p.present = std::move(op.present);
            lane_park_.parked[0].push_back(std::move(p));
        } else if (op.present) {
            produce_present_on_submit_worker(op.present);
        }
        break;
    }
}

void VkDeviceContext::process_signal_op(uint32_t lane, std::shared_ptr<FenceState> fence, uint64_t value,
                                        uint64_t frame_fence, uint64_t present_submit_seq, uint64_t signal_tsc) {
    lane = lane < kLogicalLanes ? lane : 0u;
    const uint32_t vk_q = vk_queue_for_lane(lane);
    std::vector<std::function<void()>> ready;
    CompletionState::PrePublishFrameFenceFn pre_publish_cb;
    if (__builtin_expect(frame_fence != 0 && checking_mode(), 0)) {
        if (present_submit_seq == 0)
            present_submit_seq = lookup_present_submit_seq_for_check(frame_fence);
        pre_publish_cb = [this](uint32_t flane, uint64_t ff, uint64_t pseq) {
            check_frame_fence_peer_inflight(flane, ff, pseq);
        };
    }
    if (!completion_.signal_lane_fence(lane, vk_q, std::move(fence), value, device_lost_, ready, frame_fence,
                                       present_submit_seq, pre_publish_cb))
        return;
    if (__builtin_expect(frame_fence != 0 && signal_tsc != 0, 0)) {
        // published now: the work it covers had completed (gpu_timeline.h)
        gpu_timeline_.fence_published_at_signal(frame_fence, vk_q, signal_tsc, diag::tl::now());
    }
    completion_.fence_cv.notify_all();
    for (auto& fn : ready)
        fn();
}

void VkDeviceContext::process_execute_op(SubmitOp& op) {
    ParkedItem item;
    item.kind = ParkedItem::Kind::Execute;
    item.lane = op.lane;
    item.ticket = op.ticket;
    item.submit_seq = op.submit_seq;
    item.exec_frame = op.exec_frame;
    item.scans_at_enqueue = op.scans_at_enqueue;
    item.arena_write_cutoff = op.arena_write_cutoff;
    item.direct_upload_cutoff = op.direct_upload_cutoff;
    item.rebind_cutoff = op.rebind_cutoff;
    item.enqueue_tsc = op.enqueue_tsc;
    item.enqueue_frame = op.enqueue_frame;
    item.enqueue_unmap_seq = op.enqueue_unmap_seq;
    item.has_unknown_image_write = op.has_unknown_image_write;
    item.pending_ring_mask = op.pending_ring_mask;
    item.pending_fixed_mask = op.pending_fixed_mask;
    item.pool4_rot_gen = op.pool4_rot_gen;
    item.pending_frame_seg_masks = std::move(op.pending_frame_seg_masks);
    item.pending_frame_rec_offsets = std::move(op.pending_frame_rec_offsets);
    item.slot2_pending_token = op.slot2_pending_token;
    item.recs = std::move(op.recs);
    item.coalesced_bounds = std::move(op.coalesced_bounds);
    item.coalesced_bound_idx = 0;
    item.extra = op.extra;
    item.has_extra_wait = op.has_extra_wait;
    item.extra_wait = op.extra_wait;
    item.has_gate_wait = op.has_gate_wait;
    item.gate_wait = op.gate_wait;

    if (__builtin_expect(item.lane == 0 && p3_.hold, 0)) { // gate 79
        const int r = p3_try_bypass(item);
        if (r == 1)
            return;
        if (r == 0) {
            register_parked_pending_writer(item);
            lane_park_.parked[0].push_back(std::move(item));
            return;
        }
    }
    if (!lane_park_.parked[item.lane].empty()) {
        register_parked_pending_writer(item);
        lane_park_.parked[item.lane].push_back(std::move(item));
        return;
    }
    // In a forked child test (`run_child`), there is no background thread to poll parked lanes: wait inline until the
    // slot-74 limit fires cleanly.
    if (os::process_id() != worker_pid_ && !allow_fork_park_for_test_) {
        const uint64_t start = now_monotonic_ns();
        for (;;) {
            {
                ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
                if (try_submit_item(item, /*allow_park=*/false))
                    break;
            }
            if (now_monotonic_ns() - start > memory::gpu_wait_limit_ns()) {
                lane_park_.parked[item.lane].push_back(std::move(item));
                lane_park_.parked_since_ns[item.lane] = start;
                submit_q_.parked_lanes.fetch_or(1u << item.lane, std::memory_order_acq_rel);
                check_parked_timeouts();
                return;
            }
            os::sleep_ns(200'000);
        }
        return;
    }
    ImageReaper::SubmitBusyGuard reaper_guard(image_reaper_);
    try_submit_item(item, /*allow_park=*/true);
}

void check_queue_submission_order(uint32_t consumer, uint64_t serial, uint32_t producer, uint64_t wait,
                                  uint64_t issued) {
    if (wait <= issued)
        return;
    char message[256];
    std::snprintf(message, sizeof message,
                  "queue %u serial %llu waits for queue %u serial %llu, but its last issued signal is %llu", consumer,
                  static_cast<unsigned long long>(serial), producer, static_cast<unsigned long long>(wait),
                  static_cast<unsigned long long>(issued));
    stop_loudly(message, 0);
}

void VkDeviceContext::check_batch_waits(uint32_t queue, const VkSubmitInfo2& info, bool posting) const {
    if (device_lost_.load(std::memory_order_acquire))
        return;
    for (uint32_t i = 0; i < info.waitSemaphoreInfoCount; ++i) {
        const auto& wait = info.pWaitSemaphoreInfos[i];
        if (sync_cells_.frame_flag_sem != VK_NULL_HANDLE && wait.semaphore == sync_cells_.frame_flag_sem) {
            const uint64_t issued = sync_cells_.frame_flag_submitted.load(std::memory_order_acquire);
            if (wait.value > issued) {
                char msg[200];
                std::snprintf(msg, sizeof msg,
                              "queue %u serial %llu waits for FrameFlag %llu, but last issued signal is %llu", queue,
                              static_cast<unsigned long long>(info.pSignalSemaphoreInfos[0].value),
                              static_cast<unsigned long long>(wait.value), static_cast<unsigned long long>(issued));
                stop_loudly(msg, 0);
            }
            continue;
        }
        bool matched_sync = false;
        for (uint32_t ci = 0; ci < kSyncCellCount; ++ci) {
            if (sync_cells_.sems[ci] == wait.semaphore) {
                const uint64_t issued = sync_cells_.sem_seq[ci].load(std::memory_order_acquire);
                if (wait.value > issued) {
                    char msg[220];
                    std::snprintf(msg, sizeof msg,
                                  "queue %u serial %llu waits for sync_cell[%u] %llu, but last issued signal is %llu",
                                  queue, static_cast<unsigned long long>(info.pSignalSemaphoreInfos[0].value), ci,
                                  static_cast<unsigned long long>(wait.value), static_cast<unsigned long long>(issued));
                    stop_loudly(msg, 0);
                }
                matched_sync = true;
                break;
            }
        }
        if (matched_sync)
            continue;
        for (uint32_t producer = 0; producer < vk_queue_count_; ++producer) {
            if (timelines_[producer] != wait.semaphore)
                continue;
            const uint64_t issued =
                (posting ? q_submitted_[producer] : q_vk_submitted_[producer]).load(std::memory_order_acquire);
            if (!posting && (issued & kDirectLost) != 0)
                return;
            check_queue_submission_order(queue, info.pSignalSemaphoreInfos[0].value, producer, wait.value,
                                         issued & ~kDirectLost);
            break;
        }
    }
}

// A graphics-only operation in a compute list (including a draw introduced by the host)
// leaves and rejoins the lane. The first submission owns all original waits; the final
// home submission signals its timeline. The peer cannot already be waiting for that signal:
// check every batch's waits before admitting it to Vulkan, including ordinary peer batches and fixups.
// A guest marker with no submitted writer stays parked. Memory uses only last_submitted reader values,
// published after posting the signal to this same FIFO. Presentation waits only on image acquisition.
VkResult VkDeviceContext::submit_family_batch(uint32_t home, VkSubmitInfo2 batch, const std::vector<BufferRun>& away) {
    if (dedicated_compute())
        check_batch_waits(home, batch);

    const uint32_t other = home ? 0 : 1;
    VkSemaphoreSubmitInfo bridge{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, submit_bufs_.family_bridge[home], 0,
                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
    const VkSemaphoreSubmitInfo* original_signal = batch.pSignalSemaphoreInfos;
    const uint32_t original_signal_count = batch.signalSemaphoreInfoCount;
    auto commands = batch.pCommandBufferInfos;
    const uint32_t count = batch.commandBufferInfoCount;
    uint32_t cursor = 0;
    auto handoff = [&](uint32_t q, uint32_t end) {
        VkSemaphoreSubmitInfo signal = bridge;
        signal.value = ++submit_bufs_.family_bridge_value[home];
        batch.commandBufferInfoCount = end - cursor;
        batch.pCommandBufferInfos = commands + cursor;
        batch.signalSemaphoreInfoCount = 1;
        batch.pSignalSemaphoreInfos = &signal;
        ++direct_submit_calls_;
        VkResult res = vkQueueSubmit2(queues_[q], 1, &batch, VK_NULL_HANDLE);
        cursor = end;
        bridge = signal;
        batch.waitSemaphoreInfoCount = 1;
        batch.pWaitSemaphoreInfos = &bridge;
        return res;
    };
    std::vector<VkSemaphoreSubmitInfo> direct_waits;
    for (auto [begin, end] : away) {
        if (home != 0 && begin == 0) {
            // The first commands already belong to q0. A dedicated compute queue has only two producers:
            // its own batches (all signal timelines_[home]), and excursions from q0 (already acquired back
            // on q0 at ALL_COMMANDS). Acquire the former directly, plus all guest and memory waits. No
            // empty compute submit is needed to relay these edges. q0 itself also hosts untracked jobs.
            for (uint32_t i = 0; i < batch.waitSemaphoreInfoCount; ++i) {
                auto wait = batch.pWaitSemaphoreInfos[i];
                wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                add_semaphore_wait(direct_waits, wait);
            }
            const uint64_t previous = q_vk_submitted_[home].load(std::memory_order_acquire);
            if (previous)
                add_semaphore_wait(direct_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, timelines_[home],
                                                  previous, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            batch.waitSemaphoreInfoCount = uint32_t(direct_waits.size());
            batch.pWaitSemaphoreInfos = direct_waits.data();
        } else if (VkResult res = handoff(home, begin); res != VK_SUCCESS)
            return res;
        if (VkResult res = handoff(other, end); res != VK_SUCCESS)
            return res;
    }
    batch.commandBufferInfoCount = count - cursor;
    batch.pCommandBufferInfos = commands + cursor;
    batch.signalSemaphoreInfoCount = original_signal_count;
    batch.pSignalSemaphoreInfos = original_signal;
    ++direct_submit_calls_;
    return vkQueueSubmit2(queues_[home], 1, &batch, VK_NULL_HANDLE);
}

// Split geometry's async prologues (perf-frametime, gate 28): the home (graphics) batch is cut at each fork (the
// commands before it signal split_sem[0]) and each join (the commands from it wait split_sem[1] at the prologue's
// value); each prologue runs on the other queue between the two. Other-family runs (`away`) keep their linear
// bridge, as submit_family_batch's. The batch's own waits go with its first submission, its signals with its last.
VkResult VkDeviceContext::submit_split_forks(uint32_t home, VkSubmitInfo2 batch, const std::vector<BufferRun>& away,
                                             const std::vector<vk_detail::SubmitBuffersState::SplitFork>& forks_in) {
    if (forks_in.empty() || home != 0 || !dedicated_compute())
        return submit_family_batch(home, batch, away);
    // gate 73: an M-b fork no join marker met joins at the batch's end (before its completion signal, so its
    // recording never retires while the M-b queue still runs it)
    std::vector<vk_detail::SubmitBuffersState::SplitFork> forks = forks_in;
    for (auto& f : forks)
        if (f.join_at == UINT32_MAX || f.join_at > batch.commandBufferInfoCount)
            f.join_at = batch.commandBufferInfoCount;
    check_batch_waits(home, batch);
    auto& sb = submit_bufs_;
    for (int i = 0; i < 3; ++i)
        if (!sb.split_sem[i]) {
            VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
            ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
            VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
            if (vkCreateSemaphore(device_, &ci, nullptr, &sb.split_sem[i]) != VK_SUCCESS)
                stop_loudly("split geometry: vkCreateSemaphore (timeline) failed", 0);
        }
    const uint32_t other = 1;
    struct Ev {
        uint32_t at;
        int kind; // 0 fork, 1 join, 2 other-family run (at one index: a fork before a join, so a join never waits on
                  // a prologue not yet submitted)
        uint32_t i;
    };
    std::vector<Ev> evs;
    for (uint32_t k = 0; k < forks.size(); ++k) {
        evs.push_back({forks[k].fork_at, 0, k});
        if (!forks[k].p3_signal) // gate 79: a P3 fork joins later (p3_join_now)
            evs.push_back({forks[k].join_at, 1, k});
    }
    for (uint32_t k = 0; k < away.size(); ++k)
        evs.push_back({away[k].first, 2, k});
    std::stable_sort(evs.begin(), evs.end(), [](const Ev& a, const Ev& b) { return a.at != b.at ? a.at < b.at : a.kind < b.kind; });
    const VkCommandBufferSubmitInfo* commands = batch.pCommandBufferInfos;
    const uint32_t count = batch.commandBufferInfoCount;
    uint32_t cursor = 0;
    std::vector<VkSemaphoreSubmitInfo> waits(batch.pWaitSemaphoreInfos,
                                             batch.pWaitSemaphoreInfos + batch.waitSemaphoreInfoCount);
    auto submit_home = [&](uint32_t end, const VkSemaphoreSubmitInfo* sig, uint32_t nsig) {
        VkSubmitInfo2 b = batch;
        b.commandBufferInfoCount = end - cursor;
        b.pCommandBufferInfos = commands + cursor;
        b.waitSemaphoreInfoCount = uint32_t(waits.size());
        b.pWaitSemaphoreInfos = waits.data();
        b.signalSemaphoreInfoCount = nsig;
        b.pSignalSemaphoreInfos = sig;
        ++direct_submit_calls_;
        const VkResult r = vkQueueSubmit2(queues_[home], 1, &b, VK_NULL_HANDLE);
        cursor = end;
        waits.clear();
        return r;
    };
    auto submit_other = [&](const VkCommandBufferSubmitInfo* cbs, uint32_t n, const VkSemaphoreSubmitInfo& wait,
                            const VkSemaphoreSubmitInfo& sig, bool mb = false) {
        VkSubmitInfo2 o{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        o.waitSemaphoreInfoCount = 1;
        o.pWaitSemaphoreInfos = &wait;
        o.commandBufferInfoCount = n;
        o.pCommandBufferInfos = cbs;
        o.signalSemaphoreInfoCount = 1;
        o.pSignalSemaphoreInfos = &sig;
        ++direct_submit_calls_;
        return vkQueueSubmit2(mb && mb_queue_ ? mb_queue_ : queues_[other], 1, &o, VK_NULL_HANDLE);
    };
    auto sem = [](VkSemaphore s, uint64_t v) {
        return VkSemaphoreSubmitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, s, v,
                                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    };
    std::vector<uint64_t> joined(forks.size(), 0);
    std::vector<int> joined_sem(forks.size(), 1); // gate 73: the join timeline each fork signals
    uint32_t forked_at = UINT32_MAX;
    uint64_t fork_val = 0;
    for (const Ev& e : evs) {
        VkResult r = VK_SUCCESS;
        if (e.kind == 0) { // fork: the commands before signal; the prologue waits for them on the compute queue
            if (forked_at != e.at || cursor != e.at) {
                const VkSemaphoreSubmitInfo s = sem(sb.split_sem[0], ++sb.split_sem_value[0]);
                r = submit_home(e.at, &s, 1);
                forked_at = e.at;
                fork_val = s.value;
            }
            if (r == VK_SUCCESS) {
                const VkCommandBufferSubmitInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, forks[e.i].pre, 0};
                const int js = forks[e.i].mb && mb_queue_ ? 2 : 1; // gate 73: the M-b queue's own join timeline
                const VkSemaphoreSubmitInfo s = forks[e.i].p3_signal && p3_.sem != VK_NULL_HANDLE
                                                    ? sem(p3_.sem, forks[e.i].p3_signal) // gate 79
                                                    : sem(sb.split_sem[js], ++sb.split_sem_value[js]);
                r = submit_other(&cbi, 1, sem(sb.split_sem[0], fork_val), s, forks[e.i].mb);
                joined[e.i] = s.value;
                joined_sem[e.i] = js;
            }
        } else if (e.kind == 1) { // join: the commands from here wait for the prologue
            if (!joined[e.i])
                stop_loudly("split geometry: a join before its fork's prologue was submitted", 0);
            if (cursor < e.at)
                r = submit_home(e.at, nullptr, 0);
            waits.push_back(sem(sb.split_sem[joined_sem[e.i]], joined[e.i]));
        } else { // an other-family run, bridged as submit_family_batch does
            const auto [begin, end] = away[e.i];
            const VkSemaphoreSubmitInfo s = sem(sb.family_bridge[home], ++sb.family_bridge_value[home]);
            r = submit_home(begin, &s, 1);
            if (r == VK_SUCCESS) {
                const VkSemaphoreSubmitInfo back = sem(sb.family_bridge[home], ++sb.family_bridge_value[home]);
                r = submit_other(commands + begin, end - begin, s, back);
                cursor = end;
                waits.push_back(back);
            }
        }
        if (r != VK_SUCCESS)
            return r;
    }
    return submit_home(count, batch.pSignalSemaphoreInfos, batch.signalSemaphoreInfoCount);
}

void VkDeviceContext::park_lane_item(ParkedItem& item, uint64_t cell_va, uint64_t datum) {
    register_parked_pending_writer(item);
    if (lane_park_.parked[item.lane].empty()) {
        lane_park_.parked_since_ns[item.lane] = now_monotonic_ns();
        lane_parks(item.lane, cell_va, datum);
        submit_q_.parked_lanes.fetch_or(1u << item.lane, std::memory_order_seq_cst);
    }
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        ++stats_.slot74_parks;
    }
    lane_park_.parked[item.lane].push_back(std::move(item));
}

namespace {
// 1: the batch's last write of the wait's cell meets it; -1: that write is below it; 0: the batch does not write it.
int in_batch_marker(const std::vector<Recording::SignalOp>& signals, const Recording::WaitOp& w) noexcept {
    for (auto it = signals.rbegin(); it != signals.rend(); ++it)
        if (it->cell_va == w.cell_va && (w.sync_cell_idx < 0 || it->sync_cell_gen == w.sync_cell_gen))
            return it->value >= w.datum ? 1 : -1;
    return 0;
}

bool segment_satisfies_wait(const Recording::Segment& seg, const Recording::WaitOp& w) noexcept {
    for (const auto& sig : seg.signals) {
        if (sig.cell_va != w.cell_va || sig.value < w.datum)
            continue;
        if (w.sync_cell_idx >= 0 && sig.sync_cell_gen != 0 && w.sync_cell_gen != 0 &&
            sig.sync_cell_gen != w.sync_cell_gen)
            continue;
        return true;
    }
    return false;
}
} // namespace

bool VkDeviceContext::marker_awaited_elsewhere(const Recording::Segment& seg, uint32_t lane, uint32_t vk_q,
                                               const ParkedItem* item, uint32_t from_rec, uint32_t from_seg) {
    auto note_xq_cell = [&](const Recording::WaitOp& w) {
        if (w.sync_cell_idx >= 0 && uint32_t(w.sync_cell_idx) < kSyncCellCount) {
            const uint32_t idx = uint32_t(w.sync_cell_idx);
            const uint64_t eff_gen = w.sync_cell_gen ? w.sync_cell_gen : sync_cell_generation(idx);
            if (eff_gen != 0)
                sync_cells_.cross_queue_gen[idx] = eff_gen;
        }
    };
    auto fallback_signal_lowered_later = [&](const Recording::WaitOp& w) -> bool {
        if (!item || w.sync_cell_idx >= 0)
            return false;
        uint64_t sig_val = 0;
        bool matched_fallback = false;
        for (const auto& sig : seg.signals) {
            if (sig.sync_cell_idx < 0 && sig.cell_va == w.cell_va && sig.value >= w.datum) {
                sig_val = sig.value;
                matched_fallback = true;
                break;
            }
        }
        if (!matched_fallback)
            return false;
        for (size_t rr = from_rec; rr < item->recs.size(); ++rr) {
            const auto& rem_segs = item->recs[rr]->segments;
            for (size_t ss = (rr == from_rec ? from_seg : 0); ss < rem_segs.size(); ++ss) {
                for (const auto& later_sig : rem_segs[ss].signals) {
                    if (later_sig.sync_cell_idx < 0 && later_sig.cell_va == w.cell_va && later_sig.value <= sig_val)
                        return true;
                }
            }
        }
        return false;
    };
    auto waits_on_cell = [&](const Recording* const* recs, size_t count, uint32_t start_rec, uint32_t start_seg,
                             bool diff_vk_q, bool single_q_fallback_only) {
        for (size_t r = start_rec; r < count; ++r) {
            const auto& segs = recs[r]->segments;
            for (size_t s = r == start_rec ? start_seg : 0; s < segs.size(); ++s)
                for (const auto& w : segs[s].waits)
                    if (segment_satisfies_wait(seg, w)) {
                        if (single_q_fallback_only) {
                            if (fallback_signal_lowered_later(w))
                                return true;
                            continue;
                        }
                        if (diff_vk_q)
                            note_xq_cell(w);
                        return true;
                    }
        }
        return false;
    };
    // On single-queue runs (`vk_queue_count_ < 2`), every logical lane maps onto q0 in strict submission order, so
    // splitting a batch solely to wake a parked same-queue lane buys zero GPU overlap (any trailing segment that
    // actually depends on the parked lane already stops cleanly via `blocked_mid`). Only split if a later segment in
    // this same item would lower a non-sync-cell fallback marker before the parked lane resolves it.
    const bool single_q = (vk_queue_count_ < 2u);
    if (single_q) {
        bool has_fallback_signal = false;
        for (const auto& sig : seg.signals) {
            if (sig.sync_cell_idx < 0) {
                has_fallback_signal = true;
                break;
            }
        }
        if (!has_fallback_signal || !item || from_rec >= item->recs.size())
            return false;
    }
    // Parked lanes: every wait their items have left, the blocked front's first (a later item can be next once the
    // front's cell is written).
    for (uint32_t l = 0; l < kLogicalLanes; ++l) {
        if (l == lane)
            continue;
        const bool diff_vk_q = vk_queue_for_lane(l) != vk_q;
        for (const ParkedItem& p : lane_park_.parked[l])
            if (p.kind == ParkedItem::Kind::Execute &&
                waits_on_cell(p.recs.data(), p.recs.size(), p.rec_idx, p.seg_idx, diff_vk_q, single_q))
                return true;
    }
    // Work queued for another queue will wait on this batch's timeline value, so an early end lets it start sooner.
    // On one queue it runs after this item whatever the batch boundaries are. Only queued work with a Slot-74 wait can
    // wait on the cell: without any for another queue (the common case) the queue is neither locked nor scanned. Work
    // queued after this look is ordered all the same; it waits for the whole batch.
    if (single_q)
        return false;
    bool other_queue_waits = false;
    for (uint32_t q = 0; q < vk_queue_count_; ++q)
        other_queue_waits |= q != vk_q && submit_q_.queued_waiting_executes[q].load(std::memory_order_relaxed) != 0;
    if (!other_queue_waits)
        return false;
    submit_q_.marker_queue_scans.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(submit_q_.mutex);
    for (const SubmitOp& op : submit_q_.queue)
        if (op.kind == SubmitOp::Kind::Execute && op.has_waits && vk_queue_for_lane(op.lane) != vk_q &&
            waits_on_cell(op.recs.data(), op.recs.size(), 0, 0, true, false))
            return true;
    return false;
}

// DIAGNOSTIC (perf-frametime): GFX_HANDOFF_SPLIT switch and counter.
namespace {
std::atomic<uint64_t> g_handoff_splits{0};
bool handoff_split_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("GFX_HANDOFF_SPLIT");
        return v && v[0] == '1';
    }();
    return on;
}
void note_handoff_split() noexcept {
    g_handoff_splits.fetch_add(1, std::memory_order_relaxed);
}
} // namespace
uint64_t diag_handoff_splits() noexcept {
    return g_handoff_splits.load(std::memory_order_relaxed);
}

bool VkDeviceContext::admit_batch_segments(ParkedItem& item, uint32_t vk_q, bool allow_park, AdmittedBatch& batch) {
    batch.item = &item;
    batch.vk_q = vk_q;
    batch.allow_park = allow_park;
    batch.is_split_cont = (item.rec_idx > 0 || item.seg_idx > 0);
    const bool track = __builtin_expect(stutter_log_active(), 0);
    batch.track_stutter = track;
    if (__builtin_expect(track, 0))
        batch.worker_start_ns = now_monotonic_ns();

    // Fast pre-check: if the starting segment has an unsatisfied Slot-74 wait, park before touching flush/detile.
    if (item.rec_idx < item.recs.size()) {
        const auto& seg = item.recs[item.rec_idx]->segments[item.seg_idx];
        const uint64_t tw0 = (__builtin_expect(track, 0) && !seg.waits.empty()) ? now_monotonic_ns() : 0;
        for (const auto& w : seg.waits) {
            bool xq = false, cw = false, elided = false, sc = false, ff = false, fb = false;
            WaitWakeInfo wake{};
            if (!try_resolve_wait(vk_q, w.cell_va, w.datum, w.sync_cell_gen, batch.sem_waits, xq, cw, elided, sc, ff,
                                  fb, batch.sync_cell_peer_serial, batch.dep_queue_serial,
                                  !allow_park ? &wake : nullptr)) {
                if (allow_park) {
                    park_lane_item(item, w.cell_va, w.datum);
                } else {
                    lane_park_.park_cell[item.lane] = w.cell_va;
                    lane_park_.park_datum[item.lane] = w.datum;
                }
                return false;
            }
            if (!allow_park && w.cell_va == lane_park_.park_cell[item.lane] &&
                w.datum == lane_park_.park_datum[item.lane])
                lane_park_.park_wake[item.lane] = wake;
            ++batch.resolved_waits;
            if (xq)
                ++batch.resolved_cross_q;
            if (cw)
                ++batch.resolved_cpu_waits;
            if (sc)
                ++batch.resolved_sync_cell_waits;
            if (ff)
                ++batch.resolved_frame_flag_waits;
            if (fb)
                ++batch.resolved_fallback_waits;
            if (elided)
                ++batch.completed_cell_waits_elided;
        }
        if (__builtin_expect(tw0 != 0, 0))
            batch.admit_wait_ns += now_monotonic_ns() - tw0;
    }

    // Collect all consecutive segments from (rec_idx, seg_idx) up to either a blocked Slot-74 wait or right after
    // a segment that emits a Slot-72/71 signal (when more segments follow, so other lanes wake immediately).
    uint32_t r = item.rec_idx;
    uint32_t s = item.seg_idx;

    // Lazily snapshot mapped storage views ONLY on the first segment that actually has UAV slot reads.
    // Sorted flat scratch vector avoids per-batch heap allocations, avoids taking cpu_read_.mutex on batches
    // without UAV reads, and replaces the O(U * M) inner scan with range rejection + O(log M) binary search.
    bool mapped_storage_loaded = false;
    uint32_t mapped_min_h = UINT32_MAX;
    uint32_t mapped_max_h = 0;
    auto ensure_mapped_storage = [&] {
        if (mapped_storage_loaded)
            return;
        mapped_storage_loaded = true;
        submit_bufs_.scratch_mapped_storage.clear();
        submit_bufs_.scratch_cpu_read_images.clear();
        const uint64_t tl0 = __builtin_expect(track, 0) ? now_monotonic_ns() : 0;
        {
            std::lock_guard<std::mutex> cl(cpu_read_.mutex);
            for (const auto& c : cpu_read_.entries) {
                if (!c->dead && c->image) {
                    c->image->retain();
                    submit_bufs_.scratch_cpu_read_images.push_back(c->image);
                }
            }
        }
        for (Image* img : submit_bufs_.scratch_cpu_read_images) {
            {
                std::lock_guard<std::mutex> vl(img->views_mutex);
                for (const ImageView* v : img->views) {
                    if (const uint32_t h = v->heap_storage.load(std::memory_order_acquire))
                        submit_bufs_.scratch_mapped_storage.push_back({h, img});
                    for (uint32_t eh : v->extra_heap_storage)
                        if (eh)
                            submit_bufs_.scratch_mapped_storage.push_back({eh, img});
                }
            }
            img->release();
        }
        submit_bufs_.scratch_cpu_read_images.clear();
        if (submit_bufs_.scratch_mapped_storage.size() > 1) {
            std::sort(submit_bufs_.scratch_mapped_storage.begin(), submit_bufs_.scratch_mapped_storage.end());
            submit_bufs_.scratch_mapped_storage.erase(
                std::unique(submit_bufs_.scratch_mapped_storage.begin(), submit_bufs_.scratch_mapped_storage.end()),
                submit_bufs_.scratch_mapped_storage.end());
        }
        if (!submit_bufs_.scratch_mapped_storage.empty()) {
            mapped_min_h = submit_bufs_.scratch_mapped_storage.front().first;
            mapped_max_h = submit_bufs_.scratch_mapped_storage.back().first;
        }
        if (__builtin_expect(track, 0)) {
            batch.admit_cpu_read_lock_ns += now_monotonic_ns() - tl0;
            batch.admit_mapped_cnt = uint32_t(submit_bufs_.scratch_mapped_storage.size());
        }
    };
    submit_bufs_.scratch_init.clear();
    const uint64_t init_gen = ++init_mark_gen_;

    auto can_inline_img_handoff = [&](const Image* img) noexcept {
        if (vk_q == 0 || vk_queue_count_ == 1 || !dedicated_compute())
            return true;
        if (!img || img->graphics_only)
            return false; // EXCLUSIVE to universal family_
        // vkCmdClearDepthStencilImage requires VK_QUEUE_GRAPHICS_BIT.
        const bool needs_depth_clear = img->rt_pool_is_placed_alias && img->rt_pool_shared_memory &&
                                       (img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) &&
                                       (img->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        return !needs_depth_clear;
    };
    auto is_init_pending_in_batch = [&](const Image* img) noexcept {
        return img->initialized.load(std::memory_order_acquire) || img->init_mark_gen == init_gen;
    };
    auto needs_rt_pool_handoff = [&](const Image* img) noexcept {
        if (!img->rt_pool_shared_memory || img->streamed_managed)
            return false;
        // Placed-alias shadow cache triples and planned RT-pool images that do not overlap any pooled buffer cannot be
        // dirtied by an unlogged buffer write, so only hand off on first use or after an overlapping image peer runs.
        if (img->rt_pool_is_placed_alias || (img->rt_pool_planned && !img->rt_pool_overlaps_buffer))
            return !is_init_pending_in_batch(img) || img->rt_pool_needs_handoff;
        return !is_init_pending_in_batch(img) || img->rt_pool_needs_handoff ||
               img->rt_pool_handoff_frame != item.exec_frame;
    };
    auto overlaps_shared_pool = [](const Image* a, const Image* b) noexcept {
        if (!a || !b || a == b || !a->rt_pool_shared_memory || !b->rt_pool_shared_memory)
            return false;
        if (!a->memory || a->memory != b->memory || !a->memory_bytes || !b->memory_bytes)
            return false;
        const uint64_t a_end =
            a->memory_bytes <= UINT64_MAX - a->memory_offset ? a->memory_offset + a->memory_bytes : UINT64_MAX;
        const uint64_t b_end =
            b->memory_bytes <= UINT64_MAX - b->memory_offset ? b->memory_offset + b->memory_bytes : UINT64_MAX;
        return a->memory_offset < b_end && b->memory_offset < a_end;
    };

    while (r < item.recs.size()) {
        Recording* rec = item.recs[r];
        // A replay would overwrite staging or timestamp queries before the completion thread can read them.
        if (s == 0 && !(r == item.rec_idx && s == item.seg_idx) && __builtin_expect(rec->requires_readback, 0) &&
            std::find(batch.readback_recordings.begin(), batch.readback_recordings.end(), rec) !=
                batch.readback_recordings.end()) {
            break;
        }
        // Start-of-lifetime hand-off on a dedicated compute queue (`dedicated_compute() && vk_q != 0`): close the
        // current batch first ONLY when `rec` needs a graphics-only handoff (placed-alias depth clear or
        // graphics-only EXCLUSIVE image) that must run in a standalone q0 fixup strictly before `rec`. All other
        // CONCURRENT RT-pool UNDEFINED -> GENERAL transitions run inline on `vk_q` without stalling q0.
        if (dedicated_compute() && vk_q != 0 && vk_queue_count_ > 1 && s == 0 && !batch.segs.empty() &&
            !rec->first_use.empty()) {
            bool split_for_handoff = false;
            for (size_t i = 0; i < rec->first_use.size(); ++i) {
                const Image* img = rec->first_use[i];
                if (!needs_rt_pool_handoff(img) || can_inline_img_handoff(img))
                    continue;
                bool overlaps_earlier = false;
                for (size_t j = 0; j < i; ++j) {
                    if (overlaps_shared_pool(rec->first_use[j], img)) {
                        overlaps_earlier = true;
                        break;
                    }
                }
                if (!overlaps_earlier) {
                    split_for_handoff = true;
                    break;
                }
            }
            if (split_for_handoff)
                break;
        }
        // DIAGNOSTIC (perf-frametime): GFX_HANDOFF_SPLIT=1 ends the batch before a list (or mid-list segment) whose
        // RT-pool hand-offs need a peer-queue wait, so that wait no longer holds the earlier, independent lists of
        // the batch (the same rule as the split before a segment's new cross-queue game wait below). The wait itself
        // is computed unchanged for the next batch, which starts with this list.
        if (handoff_split_enabled() && vk_queue_count_ > 1 && !batch.segs.empty()) {
            thread_local std::vector<const Image*> split_imgs;
            split_imgs.clear();
            if (s == 0) {
                for (size_t i = 0; i < rec->first_use.size(); ++i) {
                    const Image* img = rec->first_use[i];
                    if (!img->rt_pool_shared_memory || !needs_rt_pool_handoff(img))
                        continue;
                    bool overlaps_earlier = false;
                    for (size_t j = 0; j < i; ++j) {
                        if (overlaps_shared_pool(rec->first_use[j], img)) {
                            overlaps_earlier = true;
                            break;
                        }
                    }
                    if (!overlaps_earlier)
                        split_imgs.push_back(img);
                }
            }
            for (const auto& eh : rec->segments[s].emitted_pool_handoffs)
                if (eh.img)
                    split_imgs.push_back(eh.img);
            if (!split_imgs.empty()) {
                bool needs_peer_wait = false;
                for (uint32_t qi = 0; qi < vk_queue_count_ && !needs_peer_wait; ++qi) {
                    if (qi == vk_q)
                        continue;
                    const uint64_t covered =
                        std::max(frontiers_.last_waited_peer[vk_q][qi], batch.sync_cell_peer_serial[qi]);
                    needs_peer_wait =
                        compute_handoff_peer_wait_serial_locked(vk_q, qi, covered, split_imgs.data(), split_imgs.size()) != 0;
                }
                waitdiag::t_reason = {}; // this probe adds no wait
                if (needs_peer_wait) {
                    note_handoff_split();
                    break;
                }
            }
        }
        auto& seg = rec->segments[s];
        for (const auto& cbv : seg.zrop_constant_buffers) {
            if ((gpu_memory_.unmap_seq() != cbv.unmap_seq || native_buffer_mapping_gen() != cbv.mapping_gen) &&
                !zrop_cbv_backing_live(cbv.address, cbv.bytes)) {
                DIAG_STOP(gpu_depth_uav_unsupported, host::kUnimplementedExitCode,
                          "hash=0x0 pso=zrop_persistent_cbv dxgi=0 vk_format=0 aspect=depth mips=0+0 layers=0+0 "
                          "indirect=0 reason=zrop_persistent_cbv_unmapped");
            }
        }
        if (__builtin_expect(rec->has_witnesses, 0) && !heaps_.verify_recording_witnesses(rec, s)) {
            DIAG_STOP(gpu_depth_uav_unsupported, host::kUnimplementedExitCode,
                      "hash=0x0 pso=fail_closed_witness dxgi=0 vk_format=0 aspect=depth mips=0+0 layers=0+0 "
                      "indirect=0 reason=zrop_witness_mismatch");
        }
        if (!(r == item.rec_idx && s == item.seg_idx) && !seg.waits.empty()) {
            const uint64_t tw0 = __builtin_expect(track, 0) ? now_monotonic_ns() : 0;
            std::vector<VkSemaphoreSubmitInfo> seg_waits;
            uint64_t seg_xq = 0, seg_cw = 0, seg_elided = 0, seg_sc = 0, seg_ff = 0, seg_fb = 0;
            uint32_t seg_in_batch_sc = 0, seg_in_batch_mk = 0;
            uint64_t seg_peer_serial[kMaxQueues]{};
            uint64_t seg_dep_serial[kMaxQueues]{};
            bool seg_new_xq_wait = false;
            bool ok = true;
            for (const auto& w : seg.waits) {
                bool xq = false, cw = false, elided = false, sc = false, ff = false, fb = false;
                // A marker an earlier segment of this batch writes (when admission went on past an unwaited marker)
                // is not yet in lane_park_.marker_writers; the same queue runs it first. If the batch's last
                // write of the cell is below the target, end the batch here and let the cell's history decide after it.
                const bool allow_in_batch =
                    (w.sync_cell_idx >= 0) || !(has_sync_cell_registration() || has_frame_flag_registration());
                const int in_batch = allow_in_batch ? in_batch_marker(batch.signals, w) : 0;
                if (in_batch > 0) {
                    if (w.sync_cell_idx >= 0) {
                        ++seg_in_batch_sc;
                    } else {
                        ++seg_in_batch_mk;
                        if (!is_frame_flag_cell(w.cell_va))
                            ++seg_fb;
                    }
                    continue;
                }
                const size_t sw_before = seg_waits.size();
                uint64_t w_peer_serial[kMaxQueues]{};
                if (in_batch < 0 || !try_resolve_wait(vk_q, w.cell_va, w.datum, w.sync_cell_gen, seg_waits, xq, cw,
                                                      elided, sc, ff, fb, w_peer_serial, seg_dep_serial)) {
                    ok = false;
                    batch.blocked_cell = w.cell_va;
                    batch.blocked_datum = w.datum;
                    break;
                }
                if (xq) {
                    ++seg_xq;
                    bool w_has_peer = false;
                    for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
                        if (pq == vk_q || w_peer_serial[pq] == 0)
                            continue;
                        w_has_peer = true;
                        if (w_peer_serial[pq] > seg_peer_serial[pq])
                            seg_peer_serial[pq] = w_peer_serial[pq];
                        const uint64_t covered =
                            std::max(frontiers_.last_waited_peer[vk_q][pq], batch.sync_cell_peer_serial[pq]);
                        if (w_peer_serial[pq] > covered)
                            seg_new_xq_wait = true;
                    }
                    if (!w_has_peer && !seg_new_xq_wait) {
                        for (size_t si = sw_before; si < seg_waits.size(); ++si) {
                            const auto& sw = seg_waits[si];
                            if (sw.semaphore == sync_cells_.frame_flag_sem)
                                continue;
                            bool covered = false;
                            for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
                                if (pq != vk_q && sw.semaphore == timelines_[pq] &&
                                    sw.value <= frontiers_.last_waited_peer[vk_q][pq]) {
                                    covered = true;
                                    break;
                                }
                            }
                            if (!covered) {
                                for (const auto& bw : batch.sem_waits) {
                                    if (bw.semaphore == sw.semaphore && bw.value >= sw.value) {
                                        covered = true;
                                        break;
                                    }
                                }
                            }
                            if (!covered) {
                                seg_new_xq_wait = true;
                                break;
                            }
                        }
                    }
                }
                if (cw)
                    ++seg_cw;
                if (sc)
                    ++seg_sc;
                if (ff)
                    ++seg_ff;
                if (fb)
                    ++seg_fb;
                if (elided)
                    ++seg_elided;
            }
            if (__builtin_expect(track, 0))
                batch.admit_wait_ns += now_monotonic_ns() - tw0;
            if (!ok) {
                batch.blocked_mid = true;
                break;
            }
            // Do not hoist a mid-batch cross-queue semaphore wait ahead of earlier independent segments: split before
            // this segment so preceding work overlaps with the peer queue and only this segment (and followers) waits.
            if (seg_new_xq_wait && !batch.segs.empty())
                break;
            batch.in_batch_sync_cell_waits += seg_in_batch_sc;
            batch.in_batch_marker_waits += seg_in_batch_mk;
            for (const auto& sw : seg_waits)
                add_semaphore_wait(batch.sem_waits, sw);
            for (uint32_t pq = 0; pq < vk_queue_count_; ++pq) {
                if (seg_peer_serial[pq] > batch.sync_cell_peer_serial[pq])
                    batch.sync_cell_peer_serial[pq] = seg_peer_serial[pq];
                if (seg_dep_serial[pq] > batch.dep_queue_serial[pq])
                    batch.dep_queue_serial[pq] = seg_dep_serial[pq];
            }
            batch.resolved_waits += seg.waits.size();
            batch.resolved_cross_q += seg_xq;
            batch.resolved_cpu_waits += seg_cw;
            batch.resolved_sync_cell_waits += seg_sc;
            batch.resolved_frame_flag_waits += seg_ff;
            batch.resolved_fallback_waits += seg_fb;
            batch.completed_cell_waits_elided += seg_elided;
        }
        if (!seg.uav_reads.empty()) {
            const bool check_twins = heaps_.has_storage_twin();
            const bool want_mapped = cpu_read_.count.load(std::memory_order_acquire) != 0;
            if (want_mapped)
                ensure_mapped_storage();
            const size_t mapped_n = want_mapped ? submit_bufs_.scratch_mapped_storage.size() : 0;
            const uint32_t only_h = mapped_n == 1 ? submit_bufs_.scratch_mapped_storage[0].first : 0;
            Image* const only_img = mapped_n == 1 ? submit_bufs_.scratch_mapped_storage[0].second : nullptr;
            bool found_only = mapped_n == 1 && std::find(batch.cpu_reads.begin(), batch.cpu_reads.end(), only_img) !=
                                                   batch.cpu_reads.end();
            const uint64_t tu0 = __builtin_expect(track, 0) ? now_monotonic_ns() : 0;
            for (const Recording::UavSlotRead& u : seg.uav_reads) {
                const uint32_t now =
                    u.word7 ? (read_uav_word7(u.word7) & (DescriptorHeapStore::kMaxImageIndex - 1)) : u.index;
                if (now)
                    batch.uav_write_slots.push_back(now);
                if (check_twins && u.word7 && __builtin_expect(now != u.index, 0) &&
                    (heaps_.storage_twin(now) || heaps_.storage_twin(u.index)))
                    stop_uav_twin_changed(u.word7, u.index, now);
                if (mapped_n == 1) {
                    if (!found_only && now == only_h) {
                        batch.cpu_reads.push_back(only_img);
                        found_only = true;
                    }
                } else if (mapped_n > 1 && now >= mapped_min_h && now <= mapped_max_h) {
                    auto it = std::lower_bound(
                        submit_bufs_.scratch_mapped_storage.begin(), submit_bufs_.scratch_mapped_storage.end(), now,
                        [](const std::pair<uint32_t, Image*>& e, uint32_t key) { return e.first < key; });
                    for (; it != submit_bufs_.scratch_mapped_storage.end() && it->first == now; ++it) {
                        Image* img = it->second;
                        if (std::find(batch.cpu_reads.begin(), batch.cpu_reads.end(), img) == batch.cpu_reads.end())
                            batch.cpu_reads.push_back(img);
                    }
                }
            }
            if (__builtin_expect(track, 0)) {
                const uint64_t dt = now_monotonic_ns() - tu0;
                if (check_twins)
                    batch.admit_check_uav_ns += dt;
                else
                    batch.admit_mapped_scan_ns += dt;
                batch.admit_uav_reads_cnt += uint32_t(seg.uav_reads.size());
            }
        }
        if (__builtin_expect(RuntimeInvariants::enabled() && !seg.alias_events.empty(), 0)) {
            struct ShadowAliasState {
                bool initialised = true;
                std::vector<RuntimeInvariants::AliasRegionSpec> init_regions;
                uint64_t spoiled_by_id = 0;
                uint64_t spoiled_by_va = 0;
            };
            struct AliasHit {
                uint64_t image_id = 0;
                uint64_t guest_va = 0;
                uint32_t dxgi_format = 0;
                uint64_t spoiled_by_id = 0;
                uint64_t spoiled_by_va = 0;
                const char* what = nullptr;
                RuntimeInvariants::AliasRegionSpec region{};
            };
            auto to_spec = [](const Image::AliasRegion& r) noexcept -> RuntimeInvariants::AliasRegionSpec {
                return {r.base_mip, r.mip_count, r.base_layer, r.layer_count, r.x0, r.y0, r.x1, r.y1, r.aspects};
            };
            std::vector<AliasHit> hits;
            {
                std::lock_guard<std::mutex> alock(alias_.mutex);
                std::unordered_map<const Image*, ShadowAliasState> shadow;
                auto get_shadow = [&](const Image* im) -> ShadowAliasState& {
                    auto it = shadow.find(im);
                    if (it != shadow.end())
                        return it->second;
                    ShadowAliasState st;
                    auto cit = alias_.checking_state.find(im);
                    if (cit != alias_.checking_state.end()) {
                        st.initialised = cit->second.initialised;
                        st.spoiled_by_id = cit->second.spoiled_by_id;
                        st.spoiled_by_va = cit->second.spoiled_by_va;
                        st.init_regions.reserve(cit->second.init_regions.size());
                        for (const auto& r : cit->second.init_regions)
                            st.init_regions.push_back(to_spec(r));
                    } else {
                        st.initialised = true;
                    }
                    return shadow.emplace(im, std::move(st)).first->second;
                };
                for (const Recording::AliasEvent& e : seg.alias_events) {
                    const Image* im = e.image;
                    if (!im || !im->aliased.load(std::memory_order_relaxed))
                        continue;
                    const auto reg = to_spec(e.region);
                    ShadowAliasState& st = get_shadow(im);
                    if (e.kind == Recording::AliasEvent::Read) {
                        if (!RuntimeInvariants::alias_region_covered(im->width, im->height, im->mips, im->layers,
                                                                     uint8_t(im->aspects), st.initialised,
                                                                     st.init_regions, reg)) {
                            hits.push_back({im->image_id, im->guest_va, im->dxgi_format, st.spoiled_by_id,
                                            st.spoiled_by_va, e.what, reg});
                        }
                        continue;
                    }
                    if (e.kind == Recording::AliasEvent::Init) {
                        if (!st.initialised) {
                            if (RuntimeInvariants::alias_region_full_image(im->width, im->height, im->mips, im->layers,
                                                                           uint8_t(im->aspects), reg)) {
                                st.initialised = true;
                                st.init_regions.clear();
                            } else {
                                bool already = false;
                                for (const auto& cur : st.init_regions)
                                    if (RuntimeInvariants::alias_region_contains(im->width, im->height, im->mips,
                                                                                 im->layers, uint8_t(im->aspects), cur,
                                                                                 reg)) {
                                        already = true;
                                        break;
                                    }
                                if (!already)
                                    st.init_regions.push_back(reg);
                            }
                        }
                    } else if (e.kind == Recording::AliasEvent::Discard) {
                        RuntimeInvariants::alias_region_discard(im->mips, im->layers, uint8_t(im->aspects),
                                                                st.initialised, st.init_regions, reg);
                        st.spoiled_by_id = im->image_id;
                        st.spoiled_by_va = im->guest_va;
                    }
                    uint64_t visits = 0;
                    const uint64_t im_end =
                        (im->guest_va <= UINT64_MAX - im->guest_bytes) ? (im->guest_va + im->guest_bytes) : UINT64_MAX;
                    alias_.placed_intervals.query_overlap(
                        im->guest_va, im_end,
                        [&](Image* other) {
                            if (other != im) {
                                ShadowAliasState& ost = get_shadow(other);
                                ost.initialised = false;
                                ost.init_regions.clear();
                                ost.spoiled_by_id = im->image_id;
                                ost.spoiled_by_va = im->guest_va;
                            }
                        },
                        visits);
                }
            }
            const bool allow_stop = !config_.continue_past_alias;
            for (const AliasHit& h : hits) {
                RuntimeInvariants::instance().note_uninitialized_alias_read(h.image_id, h.guest_va, h.dxgi_format,
                                                                            h.spoiled_by_id, h.spoiled_by_va, h.what,
                                                                            h.region, allow_stop);
            }
        }
        if (!seg.alias_events.empty() || (checking_mode() && !seg.pool_access_events.empty())) {
            const uint64_t ta0 = __builtin_expect(track, 0) ? now_monotonic_ns() : 0;
            const bool have_alias = !seg.alias_events.empty();
            const bool have_pool = checking_mode() && !seg.pool_access_events.empty();
            if (have_alias && !have_pool) {
                replay_alias_events(seg.alias_events);
            } else if (!have_alias && have_pool) {
                replay_pool_access_events(seg, vk_q, &batch.frame_suffix_ring_mask, &batch.frame_suffix_fixed_spans, 0,
                                          SIZE_MAX, nullptr, &batch.slot2_accesses);
            } else {
                // Replay both streams in exact per-segment recording order so a planned RT-pool clear followed by a
                // non-planned alias read or clear observes the exact same-segment ordering.
                size_t ai = 0, pi = 0;
                const size_t an = seg.alias_events.size();
                const size_t pn = seg.pool_access_events.size();
                uint32_t seg_vsharp_checked = 0;
                while (ai < an || pi < pn) {
                    if (pi >= pn || (ai < an && seg.alias_events[ai].order <= seg.pool_access_events[pi].order)) {
                        const size_t start = ai;
                        while (ai < an && (pi >= pn || seg.alias_events[ai].order <= seg.pool_access_events[pi].order))
                            ++ai;
                        replay_alias_events(seg.alias_events, start, ai);
                    } else {
                        const size_t start = pi;
                        while (pi < pn && (ai >= an || seg.pool_access_events[pi].order < seg.alias_events[ai].order))
                            ++pi;
                        replay_pool_access_events(seg, vk_q, &batch.frame_suffix_ring_mask,
                                                  &batch.frame_suffix_fixed_spans, start, pi, &seg_vsharp_checked,
                                                  &batch.slot2_accesses);
                    }
                }
            }
            if (__builtin_expect(track && have_alias, 0)) {
                batch.admit_alias_ns += now_monotonic_ns() - ta0;
                batch.admit_alias_ev_cnt += uint32_t(seg.alias_events.size());
            }
        }
        if (__builtin_expect(checking_mode(), 0)) {
            if (s == 0)
                gpu_memory_.sweep_frame_arena_prefix_step(4096u, "prefix_sweep");
            batch.frame_suffix_ring_mask |= seg.frame_suffix_ring_mask;
            if (!seg.frame_suffix_fixed_spans.empty()) {
                batch.frame_suffix_fixed_spans.insert(batch.frame_suffix_fixed_spans.end(),
                                                      seg.frame_suffix_fixed_spans.begin(),
                                                      seg.frame_suffix_fixed_spans.end());
            }
            for (const auto& r : seg.frame_suffix_reads)
                gpu_memory_.verify_frame_arena_suffix_span(r.va, r.bytes, r.op, r.pso.c_str(), r.stage);
            if (!seg.slot2_accesses.empty())
                memory::Slot2Checking::merge_intervals_into(batch.slot2_accesses, seg.slot2_accesses);
        }
        if (__builtin_expect(gpu_memory_.has_mem_watch(), 0)) {
            bool checked_bind_parity = false;
            for (const auto& b : seg.mem_watch_binds) {
                gpu_memory_.note_mem_watch_hit(memory::MemWatchKind::Bind, b.va, b.bytes, int32_t(vk_q),
                                               item.submit_seq, rec->diag_rec_id, b.op, b.pso.c_str(), 0, nullptr,
                                               true);
                if (!b.is_write) {
                    gpu_memory_.check_mem_watch_parity(b.va, b.bytes, int32_t(vk_q), item.submit_seq, rec->diag_rec_id,
                                                       b.op, b.pso.c_str());
                    checked_bind_parity = true;
                }
            }
            if (s == 0 && !checked_bind_parity) {
                gpu_memory_.check_mem_watch_all_parity(int32_t(vk_q), item.submit_seq, rec->diag_rec_id, "execute",
                                                       nullptr);
            }
        }
        if (cpu_read_.count.load(std::memory_order_acquire) && !rec->first_use.empty()) {
            const uint64_t tm0 = __builtin_expect(track, 0) ? now_monotonic_ns() : 0;
            // Translator-recorded lists populate `rec->written_images` with every explicitly written image (RTV/DSV,
            // clears, copy/resolve dst, UAV/twin writes, write->* barriers); only fall back to `rec->first_use` for
            // synthetic test recordings (`!tracks_written_images`) or segments with unbounded bindless UAV writes
            // (`seg.has_unknown_image_write`) so read-only SRV/copy-src lists never trigger GPU->CPU retile readbacks.
            const auto& scan_imgs =
                (!rec->tracks_written_images || seg.has_unknown_image_write) ? rec->first_use : rec->written_images;
            for (Image* img : scan_imgs)
                if (img->cpu_read.load(std::memory_order_relaxed) &&
                    std::find(batch.cpu_reads.begin(), batch.cpu_reads.end(), img) == batch.cpu_reads.end())
                    batch.cpu_reads.push_back(img);
            if (__builtin_expect(track, 0))
                batch.admit_mapped_scan_ns += now_monotonic_ns() - tm0;
        }
        if (s == 0 && __builtin_expect(rec->requires_readback, 0))
            batch.readback_recordings.push_back(rec);
        // Gather extra waits and streamed-image reads/writes for EVERY admitted segment (not just s == 0), so a
        // recording that parks at a wait and resumes in a later batch still picks up detiles posted in between and
        // reserves its guest serial under streamed_image_order_mutex_.
        if (__builtin_expect(!rec->extra_sem_waits.empty(), 0)) {
            for (const auto& [sem, val] : rec->extra_sem_waits) {
                if (sem != VK_NULL_HANDLE && val > 0)
                    add_semaphore_wait(batch.sem_waits, {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, sem, val,
                                                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0});
            }
        }
        if (!rec->first_use.empty()) {
            for (Image* img : rec->first_use) {
                if (img->rt_pool_shared_memory &&
                    std::find(batch.direct_pool_images.begin(), batch.direct_pool_images.end(), img) ==
                        batch.direct_pool_images.end()) {
                    batch.direct_pool_images.push_back(img);
                }
                if (__builtin_expect(!img->streamed_managed, 1))
                    continue;
                const bool is_w = std::find(rec->streamed_written_images.begin(), rec->streamed_written_images.end(),
                                            img) != rec->streamed_written_images.end();
                auto sit = std::find_if(batch.streamed_images.begin(), batch.streamed_images.end(),
                                        [img](const auto& p) { return p.first == img; });
                if (sit == batch.streamed_images.end())
                    batch.streamed_images.emplace_back(img, is_w);
                else if (is_w)
                    sit->second = true;
            }
        }
        if (s == 0 && !rec->first_use.empty()) {
            const uint64_t tf0 = __builtin_expect(track, 0) ? now_monotonic_ns() : 0;
            const uint32_t cur_seg_ord = uint32_t(batch.segs.size());
            // Emit pre-list hand-offs / initializations strictly against pre-list peer state, and NEVER emit a
            // pre-list UNDEFINED -> GENERAL (or placed-alias depth clear) for an image B that overlaps an earlier
            // image A in `rec->first_use` — doing so could clobber A's live memory before `rec` reads A.
            // Intra-list alias switches (including `A -> B -> A` and post-WaitMemory segments) are driven strictly by
            // each segment's ordered `seg.emitted_pool_handoffs` as that segment is admitted below.
            for (size_t i = 0; i < rec->first_use.size(); ++i) {
                Image* img = rec->first_use[i];
                bool overlaps_earlier = false;
                if (img->rt_pool_shared_memory) {
                    for (size_t j = 0; j < i; ++j) {
                        if (overlaps_shared_pool(rec->first_use[j], img)) {
                            overlaps_earlier = true;
                            break;
                        }
                    }
                }
                if (!overlaps_earlier) {
                    const bool pool_handoff = needs_rt_pool_handoff(img);
                    bool scheduled_init_or_handoff = false;
                    if (pool_handoff && can_inline_img_handoff(img)) {
                        const bool was_uninit = !is_init_pending_in_batch(img);
                        bool dup = false;
                        for (auto it = batch.inline_handoffs.rbegin();
                             it != batch.inline_handoffs.rend() && it->before_seg_ord == cur_seg_ord; ++it) {
                            if (it->img == img) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) {
                            batch.inline_handoffs.push_back({cur_seg_ord, img, was_uninit});
                            if (was_uninit)
                                img->init_mark_gen = init_gen;
                            scheduled_init_or_handoff = true;
                        }
                    } else if ((!img->initialized || pool_handoff) && img->init_mark_gen != init_gen) {
                        img->init_mark_gen = init_gen;
                        submit_bufs_.scratch_init.push_back(img);
                        scheduled_init_or_handoff = true;
                    }
                    if (scheduled_init_or_handoff)
                        img->twin_depth_seeded = false;
                    if (img->rt_pool_shared_memory && img->rt_pool_backing) {
                        img->rt_pool_backing->for_each_overlapping_member(img, [](Image* peer) {
                            peer->rt_pool_needs_handoff = true;
                            peer->twin_depth_seeded = false;
                        });
                        img->rt_pool_needs_handoff = false;
                        img->rt_pool_handoff_frame = item.exec_frame;
                    }
                } else if (can_inline_img_handoff(img) && img->rt_pool_shared_memory && img->rt_pool_backing &&
                           !is_init_pending_in_batch(img)) {
                    // Khronos VVL's same-submit compatible-alias layout tracker checks aliased peers at vkQueueSubmit2
                    // time when an earlier peer A in the same submit runs UNDEFINED -> GENERAL in `hcb` and is then
                    // used in `seg[0]` before brand-new B's in-band transition in `seg[0]`. Emit a pure
                    // `pre_alias_init` for brand-new B strictly BEFORE A's hand-off ONLY when:
                    //   (1) B actually emits an in-band handoff in `seg` (segment 0 — never for a later post-WaitMemory
                    //       segment that might not run in this batch),
                    //   (2) an inline-handoff peer A at `cur_seg_ord` covers B's ENTIRE memory span (so A's own
                    //       pre-list handoff is already discarding every byte of B),
                    //   (3) EVERY earlier overlapping image in `rec->first_use` is itself in `inline_handoffs` at
                    //       `cur_seg_ord`, and
                    //   (4) NO overlapping peer in `rt_pool_backing` holds live pre-list data.
                    // This guarantees zero possibility of clobbering a live overlapping peer (e.g. partial-overlap
                    // A + C -> B where A is live) or prematurely initializing a post-WaitMemory segment's image.
                    bool emitted_in_seg0 = false;
                    for (const auto& eh : seg.emitted_pool_handoffs) {
                        if (eh.img == img && eh.full_image) {
                            emitted_in_seg0 = true;
                            break;
                        }
                    }
                    auto is_primary_inline_at_cur = [&](const Image* cand) noexcept {
                        for (auto it = batch.inline_handoffs.rbegin();
                             it != batch.inline_handoffs.rend() && it->before_seg_ord == cur_seg_ord; ++it) {
                            if (!it->pre_alias_init && it->img == cand)
                                return true;
                        }
                        return false;
                    };
                    const uint64_t b_end = img->memory_bytes <= UINT64_MAX - img->memory_offset
                                               ? img->memory_offset + img->memory_bytes
                                               : UINT64_MAX;
                    bool covered_by_inline = false;
                    if (emitted_in_seg0) {
                        for (auto it = batch.inline_handoffs.rbegin();
                             it != batch.inline_handoffs.rend() && it->before_seg_ord == cur_seg_ord; ++it) {
                            if (it->pre_alias_init || !overlaps_shared_pool(it->img, img))
                                continue;
                            const uint64_t a_end = it->img->memory_bytes <= UINT64_MAX - it->img->memory_offset
                                                       ? it->img->memory_offset + it->img->memory_bytes
                                                       : UINT64_MAX;
                            if (it->img->memory_offset <= img->memory_offset && a_end >= b_end) {
                                covered_by_inline = true;
                                break;
                            }
                        }
                    }
                    bool any_live_overlap = !covered_by_inline;
                    if (!any_live_overlap) {
                        for (size_t j = 0; j < i; ++j) {
                            if (overlaps_shared_pool(rec->first_use[j], img) &&
                                !is_primary_inline_at_cur(rec->first_use[j])) {
                                any_live_overlap = true;
                                break;
                            }
                        }
                    }
                    if (!any_live_overlap) {
                        img->rt_pool_backing->for_each_overlapping_member(img, [&](Image* peer) {
                            if (any_live_overlap)
                                return;
                            if (is_init_pending_in_batch(peer) && !peer->rt_pool_needs_handoff &&
                                !is_primary_inline_at_cur(peer))
                                any_live_overlap = true;
                        });
                    }
                    if (!any_live_overlap) {
                        batch.inline_handoffs.push_back({cur_seg_ord, img, /*was_uninitialized=*/true,
                                                         /*pre_alias_init=*/true});
                        img->init_mark_gen = init_gen;
                        // A still takes ownership AFTER pre_alias_init in `hcb`, so B stays dirty until its own
                        // in-band handoff runs in `seg.emitted_pool_handoffs`.
                        img->rt_pool_needs_handoff = true;
                    }
                }
                if (__builtin_expect(checking_mode(), 0) && img->contents_from_guest.load(std::memory_order_relaxed) &&
                    !img->commit_first_use_checked.exchange(1u, std::memory_order_acq_rel)) {
                    textures::TextureCommitTracker::instance().on_first_gpu_use(img->image_id, img->guest_va,
                                                                                img->guest_bytes);
                }
                if (__builtin_expect(placed_census_enabled(), 0))
                    placed_census_.on_recording_submitted(img->image_id);
            }
            if (__builtin_expect(track, 0)) {
                batch.admit_first_use_ns += now_monotonic_ns() - tf0;
                batch.admit_first_use_cnt += uint32_t(rec->first_use.size());
            }
        }
        // Replay tiled-lighting depth-twin lifecycle events AFTER pre-list handoffs (`s == 0`) and in exact intra-
        // segment order alongside `AliasHandoff` events so overlapping peer handoffs invalidate affected seeds before
        // any subsequent #24561 patch.
        if (__builtin_expect(!seg.twin_depth_events.empty(), 0)) {
            for (const auto& ev : seg.twin_depth_events) {
                if (ev.kind == Recording::Segment::TwinDepthEvent::Kind::Seed24560) {
                    ev.depth->twin_depth_seeded = true;
                } else if (ev.kind == Recording::Segment::TwinDepthEvent::Kind::Invalidate) {
                    ev.depth->twin_depth_seeded = false;
                } else if (ev.kind == Recording::Segment::TwinDepthEvent::Kind::AliasHandoff) {
                    ev.depth->twin_depth_seeded = false;
                    if (ev.depth->rt_pool_shared_memory && ev.depth->rt_pool_backing) {
                        ev.depth->rt_pool_backing->for_each_overlapping_member(
                            ev.depth, [](Image* peer) { peer->twin_depth_seeded = false; });
                    }
                } else if (!ev.depth->twin_depth_seeded) {
                    const std::string desc = ev.pso_entry ? describe_pipeline_entry(ev.pso_entry) : "null";
                    DIAG_STOP(gpu_depth_uav_unsupported, host::kUnimplementedExitCode,
                              "hash=%#" PRIx64
                              " pso=%s dxgi=%u vk_format=%d aspect=depth mips=0+1 layers=0+1 indirect=0 "
                              "reason=24561_without_seeded_depth_twin",
                              ev.prog_hash, desc.c_str(), ev.depth->dxgi_format, int(ev.depth->format));
                }
            }
        }
        // Replay ordered RT-pool UNDEFINED -> GENERAL transitions ACTUALLY emitted in THIS segment: updates alias
        // ownership in exact execution order (handles `A -> B -> A`), defers post-WaitMemory segment transitions
        // until the segment actually admits, and feeds peer-queue waits + frontier publication even for
        // already-initialized in-band switches.
        if (!seg.direct_images.empty()) {
            for (Image* img : seg.direct_images) {
                if (img && img->rt_pool_shared_memory &&
                    std::find(batch.direct_pool_images.begin(), batch.direct_pool_images.end(), img) ==
                        batch.direct_pool_images.end()) {
                    batch.direct_pool_images.push_back(img);
                }
            }
        }
        if (!seg.emitted_pool_handoffs.empty()) {
            for (const auto& eh : seg.emitted_pool_handoffs) {
                Image* img = eh.img;
                if (!img)
                    continue;
                const bool was_uninit = !is_init_pending_in_batch(img);
                batch.intralist_handoffs.push_back({img, eh.full_image, was_uninit});
                if (img->rt_pool_shared_memory &&
                    std::find(batch.direct_pool_images.begin(), batch.direct_pool_images.end(), img) ==
                        batch.direct_pool_images.end()) {
                    batch.direct_pool_images.push_back(img);
                }
                if (eh.full_image && img->init_mark_gen != init_gen)
                    img->init_mark_gen = init_gen;
                if (img->rt_pool_shared_memory && img->rt_pool_backing) {
                    img->rt_pool_backing->for_each_overlapping_member(
                        img, [](Image* peer) { peer->rt_pool_needs_handoff = true; });
                    img->rt_pool_needs_handoff = false;
                    img->rt_pool_handoff_frame = item.exec_frame;
                }
            }
        }
        if (!seg.use_meta_resolved) {
            if (seg.diag_rec_id != 0) {
                uint64_t rt_mask = 0, img_mask = 0;
                bool rt_tail = true, img_tail = true;
                if (lookup_translated_rec_use(seg.diag_rec_id, rt_mask, rt_tail, img_mask, img_tail)) {
                    const bool seg_rt = (s < 64) ? (((rt_mask >> s) & 1ull) != 0) : rt_tail;
                    const bool seg_shader = (s < 64) ? (((img_mask >> s) & 1ull) != 0) : img_tail;
                    seg.may_read_tlas_or_as = seg_rt;
                    seg.may_read_images = seg_shader || !rec->first_use.empty() || !seg.alias_events.empty() ||
                                          !rec->retiles.empty() || !seg.uav_reads.empty();
                }
            }
            seg.use_meta_resolved = true;
        }
        batch.batch_may_read_rt |= seg.may_read_tlas_or_as;
        batch.batch_may_read_images |= seg.may_read_images;
        batch.batch_may_access_buffers |= seg.may_access_buffers;
        batch.has_unknown_image_write |= seg.has_unknown_image_write;
        for (int w = 0; w < 4; ++w)
            batch.pass_mask[w] |= seg.pass_mask[w];
        batch.has_unknown_pass |= seg.has_unknown_pass;
        batch.segs.push_back(&rec->segments[s]);
        batch.seg_frames.push_back(uint32_t(rec->closed_frame));
        batch.host_writes |= seg.host_writes;
        for (const auto& sig : seg.signals)
            batch.signals.push_back(sig);
        for (const auto& cw : seg.card_writes)
            batch.card_writes.push_back(cw);
        const bool last_seg_of_rec = (s + 1 == rec->segments.size());
        if (last_seg_of_rec) {
            batch.retire_recs.push_back(rec);
            ++r;
            s = 0;
        } else {
            ++s;
        }
        if (__builtin_expect(seg.dlss_evals.size() == 1 && seg.dlss_nr_evals.empty() && r < item.recs.size() &&
                                 vk_q == 0 && item.lane == 0 && p3_hole_enabled() && mb_queue_ != VK_NULL_HANDLE &&
                                 dedicated_compute() && !p3_.has_stash && !p3_.hold && mb_p3_on(item.enqueue_frame),
                             0)) {
            batch.p3_split = true; // gate 79: the DLSS segment ends its batch; the item's rest goes behind the join
            break;
        }
        if (!seg.signals.empty() && r < item.recs.size()) {
            if (marker_awaited_elsewhere(seg, item.lane, vk_q, &item, r, s)) {
                batch.split_after_signal = true;
                break;
            }
            // Selective cross-queue sync-cell splitting: on multi-queue devices, split immediately after a registered
            // gfxGpuSync cell signal ONLY when that cell has been observed in a cross-queue wait during its current
            // generation (and is not consumed by a later segment in this same Execute item). Intra-queue sync cells
            // stay merged in one batch so vkQueueSubmit2 / submit-worker CPU does not regress while cross-queue
            // consumers wake immediately on GPU.
            bool split_for_xq_sync_cell = false;
            if (vk_queue_count_ >= 2) {
                bool has_known_xq_cell = false;
                for (const auto& sig : seg.signals) {
                    if (sig.sync_cell_idx >= 0 && uint32_t(sig.sync_cell_idx) < kSyncCellCount) {
                        const uint32_t idx = uint32_t(sig.sync_cell_idx);
                        const uint64_t eff_gen = sig.sync_cell_gen ? sig.sync_cell_gen : sync_cell_generation(idx);
                        if (eff_gen != 0 && sync_cells_.cross_queue_gen[idx] == eff_gen) {
                            has_known_xq_cell = true;
                            break;
                        }
                    }
                }
                if (has_known_xq_cell) {
                    bool waited_in_same_item = false;
                    for (size_t rr = r; rr < item.recs.size() && !waited_in_same_item; ++rr) {
                        const auto& rem_segs = item.recs[rr]->segments;
                        for (size_t ss = (rr == r ? s : 0); ss < rem_segs.size() && !waited_in_same_item; ++ss) {
                            for (const auto& w : rem_segs[ss].waits) {
                                if (segment_satisfies_wait(seg, w)) {
                                    waited_in_same_item = true;
                                    break;
                                }
                            }
                        }
                    }
                    split_for_xq_sync_cell = !waited_in_same_item;
                }
            }
            if (split_for_xq_sync_cell) {
                batch.split_after_signal = true;
                break;
            }
            ++batch.merged_unwaited_markers;
        }
    }
    batch.next_rec = r;
    batch.next_seg = s;
    batch.item_finished = (r == item.recs.size());
    if (batch.item_finished && item.extra != VK_NULL_HANDLE) {
        batch.batch_may_read_rt = true;
        batch.batch_may_read_images = true;
        batch.batch_may_access_buffers = true;
        batch.has_unknown_image_write = true;
        batch.has_unknown_pass = true;
    } else if (batch.segs.empty()) {
        // Synthetic zero-recording submissions (used in tests) conservatively count as image/buffer readers so
        // fixup-wait tests exercising opaque async submissions stay ordered, without falsely claiming RT ray-query use.
        batch.batch_may_read_images = true;
        batch.batch_may_access_buffers = true;
        batch.has_unknown_pass = true;
    }
    if (__builtin_expect(track, 0))
        batch.admit_ns = now_monotonic_ns() - batch.worker_start_ns;
    return true;
}

} // namespace host::gfx
