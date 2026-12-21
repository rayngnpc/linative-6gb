#include "gfx/ab_toggle.h"
#include "diag/diag.h"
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

#include "gfx/d3d12_xs.h"
#include "gfx/memory/gpu_wait.h"
#include "gfx/runtime_invariants.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "gfx/xg_layout.h"
#include "threads/guest_thread.h"

#include "gfx/vk_submit_internal.h"
#include "os/thread.h"

namespace host::gfx {

using namespace vk_submit_detail;

namespace {

std::atomic<const uint64_t*> g_guest_sync_cells_ptr{nullptr};
std::atomic<const uint64_t*> g_guest_flag_cell_ptr{nullptr};
std::atomic<const uint64_t*> g_guest_marker_frames_ptr{nullptr};

// Module-level lifetime gate for guest sync hooks (publish_frame_flag / reset_sync_cell / bind_guest_sync_globals).
// Closed and drained in host::gfx::stop() and VkDeviceContext::shutdown() BEFORE tearing down Vulkan semaphores.
std::mutex g_sync_hook_mu;
std::condition_variable g_sync_hook_cv;
VkDeviceContext* g_sync_hook_ctx = nullptr;
uint32_t g_sync_hook_active = 0;

struct ActiveSyncHookGuard {
    VkDeviceContext* ctx = nullptr;
    ActiveSyncHookGuard() noexcept {
        std::lock_guard<std::mutex> lk(g_sync_hook_mu);
        ctx = g_sync_hook_ctx;
        if (ctx)
            ++g_sync_hook_active;
    }
    ~ActiveSyncHookGuard() noexcept {
        if (!ctx)
            return;
        std::lock_guard<std::mutex> lk(g_sync_hook_mu);
        if (--g_sync_hook_active == 0)
            g_sync_hook_cv.notify_all();
    }
    ActiveSyncHookGuard(const ActiveSyncHookGuard&) = delete;
    ActiveSyncHookGuard& operator=(const ActiveSyncHookGuard&) = delete;
};

struct TranslateUseTls {
    const VkDeviceContext* ctx = nullptr;
    uint32_t rec_id = 0;
    int32_t cur_seg = -1;
    uint64_t rt_seg_mask = 0;
    uint64_t img_seg_mask = 0;
    bool rt_tail = false;
    bool img_tail = false;
    bool active_compute_rt = false;
    bool active_gfx_rt = false;
    bool active_compute_images = false;
    bool active_gfx_images = false;
    bool active = false;
};
thread_local TranslateUseTls g_translate_use_tls{};

void mark_seg_bit(int32_t seg, uint64_t& mask, bool& tail) noexcept {
    if (seg < 0)
        return;
    if (seg < 64)
        mask |= (1ull << uint32_t(seg));
    else
        tail = true;
}

} // namespace

void begin_translate_use_tracking(const VkDeviceContext* ctx) noexcept {
    g_translate_use_tls = {};
    g_translate_use_tls.ctx = ctx;
    g_translate_use_tls.active = (ctx != nullptr);
}

uint8_t note_translate_segment_created(uint32_t diag_rec_id) noexcept {
    if (diag_rec_id == 0 || !g_translate_use_tls.active)
        return 0;
    if (g_translate_use_tls.rec_id == 0) {
        g_translate_use_tls.rec_id = diag_rec_id;
        g_translate_use_tls.cur_seg = 0;
    } else if (g_translate_use_tls.rec_id == diag_rec_id) {
        ++g_translate_use_tls.cur_seg;
    } else {
        g_translate_use_tls.active = false;
        return 0;
    }
    if (g_translate_use_tls.cur_seg > 0) {
        // Translator caches compute_pso_ and info_pso_ across segment splits; propagate active RT/shader use.
        if (g_translate_use_tls.active_compute_rt || g_translate_use_tls.active_gfx_rt)
            mark_seg_bit(g_translate_use_tls.cur_seg, g_translate_use_tls.rt_seg_mask, g_translate_use_tls.rt_tail);
        if (g_translate_use_tls.active_compute_images || g_translate_use_tls.active_gfx_images)
            mark_seg_bit(g_translate_use_tls.cur_seg, g_translate_use_tls.img_seg_mask, g_translate_use_tls.img_tail);
    }
    return 1;
}

void note_translate_pipeline_use(bool is_compute, bool may_read_tlas_or_as, bool may_read_images) noexcept {
    if (!g_translate_use_tls.active || g_translate_use_tls.cur_seg < 0)
        return;
    if (is_compute) {
        g_translate_use_tls.active_compute_rt = may_read_tlas_or_as;
        g_translate_use_tls.active_compute_images = may_read_images;
    } else {
        g_translate_use_tls.active_gfx_rt = may_read_tlas_or_as;
        g_translate_use_tls.active_gfx_images = may_read_images;
    }
    if (may_read_images)
        mark_seg_bit(g_translate_use_tls.cur_seg, g_translate_use_tls.img_seg_mask, g_translate_use_tls.img_tail);
    if (may_read_tlas_or_as)
        mark_seg_bit(g_translate_use_tls.cur_seg, g_translate_use_tls.rt_seg_mask, g_translate_use_tls.rt_tail);
}

void note_translate_image_use() noexcept {
    if (!g_translate_use_tls.active || g_translate_use_tls.cur_seg < 0)
        return;
    mark_seg_bit(g_translate_use_tls.cur_seg, g_translate_use_tls.img_seg_mask, g_translate_use_tls.img_tail);
}

void finish_translate_use_tracking() noexcept {
    if (g_translate_use_tls.active && g_translate_use_tls.ctx && g_translate_use_tls.rec_id != 0) {
        g_translate_use_tls.ctx->store_translated_rec_use(g_translate_use_tls.rec_id, g_translate_use_tls.rt_seg_mask,
                                                          g_translate_use_tls.rt_tail, g_translate_use_tls.img_seg_mask,
                                                          g_translate_use_tls.img_tail);
    }
    g_translate_use_tls = {};
}

void VkDeviceContext::store_translated_rec_use(uint32_t rec_id, uint64_t rt_seg_mask, bool rt_tail,
                                               uint64_t img_seg_mask, bool img_tail) const noexcept {
    if (rec_id == 0 || !rec_use_ring_)
        return;
    AtomicTranslatedRecUse& slot = rec_use_ring_[rec_id & (kRecUseRingSize - 1)];
    slot.rec_id.store(0, std::memory_order_release);
    slot.rt_seg_mask.store(rt_seg_mask, std::memory_order_relaxed);
    slot.img_seg_mask.store(img_seg_mask, std::memory_order_relaxed);
    slot.tails.store(uint8_t((rt_tail ? 1u : 0u) | (img_tail ? 2u : 0u)), std::memory_order_relaxed);
    slot.rec_id.store(rec_id, std::memory_order_release);
}

bool VkDeviceContext::lookup_translated_rec_use(uint32_t rec_id, uint64_t& rt_seg_mask, bool& rt_tail,
                                                uint64_t& img_seg_mask, bool& img_tail) const noexcept {
    if (rec_id == 0 || !rec_use_ring_)
        return false;
    const AtomicTranslatedRecUse& slot = rec_use_ring_[rec_id & (kRecUseRingSize - 1)];
    if (slot.rec_id.load(std::memory_order_acquire) != rec_id)
        return false;
    const uint64_t rt_m = slot.rt_seg_mask.load(std::memory_order_relaxed);
    const uint64_t img_m = slot.img_seg_mask.load(std::memory_order_relaxed);
    const uint8_t t = slot.tails.load(std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (slot.rec_id.load(std::memory_order_acquire) != rec_id)
        return false;
    rt_seg_mask = rt_m;
    img_seg_mask = img_m;
    rt_tail = (t & 1u) != 0;
    img_tail = (t & 2u) != 0;
    return true;
}

// ---------------------------------------------------------------- counters & lock-free progress
void VkDeviceContext::record_close_stats(const TranslateStats& ts, bool empty) noexcept {
    if (empty) {
        close_stats_.lists_closed_empty.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    close_stats_.lists_closed.fetch_add(1, std::memory_order_relaxed);
    if (ts.draws)
        close_stats_.draws.fetch_add(ts.draws, std::memory_order_relaxed);
    if (ts.dispatches)
        close_stats_.dispatches.fetch_add(ts.dispatches, std::memory_order_relaxed);
    if (ts.barriers_emitted)
        close_stats_.barriers_emitted.fetch_add(ts.barriers_emitted, std::memory_order_relaxed);
    if (ts.compute_barriers)
        close_stats_.compute_barriers.fetch_add(ts.compute_barriers, std::memory_order_relaxed);
    if (ts.compute_barriers_after_one)
        close_stats_.compute_barriers_after_one.fetch_add(ts.compute_barriers_after_one, std::memory_order_relaxed);
    if (ts.compute_draw_switches)
        close_stats_.compute_draw_switches.fetch_add(ts.compute_draw_switches, std::memory_order_relaxed);
    if (ts.segment_splits)
        close_stats_.segment_splits.fetch_add(ts.segment_splits, std::memory_order_relaxed);
    if (ts.compute_binds)
        close_stats_.compute_binds.fetch_add(ts.compute_binds, std::memory_order_relaxed);
}

namespace {
std::atomic<uint64_t> g_next_context_instance_id{1};
}

VkDeviceContext::VkDeviceContext()
    : dlss_(make_dlss_state()), fault_memory_observer_(make_fault_memory_observer(this)),
      context_instance_id_(g_next_context_instance_id.fetch_add(1, std::memory_order_relaxed)),
      present_(make_present_state()), frame_dump_(make_frame_dump_state()), device_aux_(make_device_aux_state()),
      bindless_check_(make_bindless_check_state()), detile_spot_(make_detile_spot_check_state()) {}

bool VkDeviceContext::has_inflight_gpu_work() const noexcept {
    if (active_run_now_.load(std::memory_order_acquire) != 0)
        return true;
    for (uint32_t q = 0; q < vk_queue_count_; ++q) {
        if (q_unsubmitted_[q].load(std::memory_order_acquire) != 0 || q_queued_[q].load(std::memory_order_acquire) != 0)
            return true;
        if (q_submitted_[q].load(std::memory_order_acquire) > q_completed_[q].load(std::memory_order_acquire))
            return true;
    }
    return false;
}

void VkDeviceContext::post_submitter_barrier_for_test(std::function<void()> fn) {
    submitter_.post([f = std::move(fn)](VkQueue) {
        if (f)
            f();
    });
}

SubmitStats VkDeviceContext::stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    SubmitStats s = stats_;
    s.fixup_calls = submitter_.single_calls(memory::Submitter::Site::Fixup);
    s.main_calls = submitter_.single_calls(memory::Submitter::Site::Main) + direct_submit_calls_.load();
    s.merged_calls = submitter_.merged_calls();
    s.present_calls = present_submit_calls_.load();
    s.marker_queue_scans = submit_q_.marker_queue_scans.load(std::memory_order_relaxed);
    s.retired = retired_count_.load(std::memory_order_relaxed);
    s.fill_to_sampled_n = detile_telemetry_.fill_to_sampled_n.load(std::memory_order_relaxed);
    s.fill_to_sampled_sum_ns = detile_telemetry_.fill_to_sampled_sum_ns.load(std::memory_order_relaxed);
    s.fill_to_sampled_max_ns = detile_telemetry_.fill_to_sampled_max_ns.load(std::memory_order_relaxed);
    for (int i = 0; i < 4; ++i) {
        s.fill_to_sampled_by_cause[i].n = detile_telemetry_.fill_to_sampled_cause[i].n.load(std::memory_order_relaxed);
        s.fill_to_sampled_by_cause[i].sum_ns =
            detile_telemetry_.fill_to_sampled_cause[i].sum_ns.load(std::memory_order_relaxed);
        s.fill_to_sampled_by_cause[i].max_ns =
            detile_telemetry_.fill_to_sampled_cause[i].max_ns.load(std::memory_order_relaxed);
    }
    s.fill_to_mark_n = detile_telemetry_.fill_to_mark_n.load(std::memory_order_relaxed);
    s.fill_to_mark_sum_ns = detile_telemetry_.fill_to_mark_sum_ns.load(std::memory_order_relaxed);
    s.fill_to_mark_max_ns = detile_telemetry_.fill_to_mark_max_ns.load(std::memory_order_relaxed);
    s.mark_before_fill_n = detile_telemetry_.mark_before_fill_n.load(std::memory_order_relaxed);
    s.mark_to_submit_n = detile_telemetry_.mark_to_submit_n.load(std::memory_order_relaxed);
    s.mark_to_submit_sum_ns = detile_telemetry_.mark_to_submit_sum_ns.load(std::memory_order_relaxed);
    s.mark_to_submit_max_ns = detile_telemetry_.mark_to_submit_max_ns.load(std::memory_order_relaxed);
    s.submit_to_done_n = detile_telemetry_.submit_to_done_n.load(std::memory_order_relaxed);
    s.submit_to_done_sum_ns = detile_telemetry_.submit_to_done_sum_ns.load(std::memory_order_relaxed);
    s.submit_to_done_max_ns = detile_telemetry_.submit_to_done_max_ns.load(std::memory_order_relaxed);
    s.unmap_empty_skipped = detile_telemetry_.unmap_empty_skipped.load(std::memory_order_relaxed);
    s.unmap_narrow_scoped = detile_telemetry_.unmap_narrow_scoped.load(std::memory_order_relaxed);
    s.lists_closed = close_stats_.lists_closed.load(std::memory_order_relaxed);
    s.lists_closed_empty = close_stats_.lists_closed_empty.load(std::memory_order_relaxed);
    s.draws = close_stats_.draws.load(std::memory_order_relaxed);
    s.dispatches = close_stats_.dispatches.load(std::memory_order_relaxed);
    s.barriers_emitted = close_stats_.barriers_emitted.load(std::memory_order_relaxed);
    s.compute_barriers = close_stats_.compute_barriers.load(std::memory_order_relaxed);
    s.compute_barriers_after_one = close_stats_.compute_barriers_after_one.load(std::memory_order_relaxed);
    s.compute_draw_switches = close_stats_.compute_draw_switches.load(std::memory_order_relaxed);
    s.segment_splits = close_stats_.segment_splits.load(std::memory_order_relaxed);
    s.compute_binds = close_stats_.compute_binds.load(std::memory_order_relaxed);
    s.tex_staging_allocs = tex_staging_.allocs.load(std::memory_order_relaxed);
    s.tex_staging_reuses = tex_staging_.reuses.load(std::memory_order_relaxed);
    s.retire_wake_signals = completion_.wake_signals.load(std::memory_order_relaxed);
    s.mem_waits_total = mem_waits_total_.load(std::memory_order_relaxed);
    s.mem_waits_elided = mem_waits_elided_.load(std::memory_order_relaxed);
    s.texture_map_narrow_skip = submit_q_.texture_map_narrow_skip.load(std::memory_order_relaxed);
    s.texture_map_narrow_wait = submit_q_.texture_map_narrow_wait.load(std::memory_order_relaxed);
    s.texture_map_fallback_full = submit_q_.texture_map_fallback_full.load(std::memory_order_relaxed);
    s.frame_flag_publishes = sync_cells_.frame_flag_publishes.load(std::memory_order_relaxed);
    s.retired_timestamps = retired_timestamps_count_.load(std::memory_order_relaxed);
    s.retired_cell_stores = retired_cell_stores_count_.load(std::memory_order_relaxed);
    s.slot72_fallback_qword_writes = slot72_fallback_qword_writes_.load(std::memory_order_relaxed);
    s.slot71_fallback_dword_writes = slot71_fallback_dword_writes_.load(std::memory_order_relaxed);
    s.frame_fence_peer_checks = peer_check_.checks.load(std::memory_order_relaxed);
    s.frame_fence_peer_inflight = peer_check_.inflight.load(std::memory_order_relaxed);
    return s;
}

std::string format_map_wait_stats(const SubmitStats& s) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "map_waits: narrow_skip=%llu narrow_wait=%llu fallback_full=%llu",
                  static_cast<unsigned long long>(s.texture_map_narrow_skip),
                  static_cast<unsigned long long>(s.texture_map_narrow_wait),
                  static_cast<unsigned long long>(s.texture_map_fallback_full));
    return buf;
}

std::string format_close_lag_stats(const SubmitStats& s) {
    // Watchdog (--timeout) and stop summaries call format_close_lag_stats() before _Exit skips ~XsDevice().
    // Emit [pgo-spec], [cbv-ubo], [buf-ssbo] and [native-slots] once here (no-op when disabled or already printed).
    log_pgo_stats(nullptr);
    if (VkDeviceContext* dev = active_device()) {
        dev->log_native_slot_stats();
        dev->log_compute_instancing_stats();
        dev->log_multi_draw_mesh_stats();
    }
    if (s.texture_map_narrow_skip || s.texture_map_narrow_wait || s.texture_map_fallback_full) {
        static std::atomic<bool> logged_map_waits{false};
        if (!logged_map_waits.exchange(true, std::memory_order_acq_rel)) {
            char q[512];
            DIAG_ALWAYS(gpu_shutdown_stats, "kind=map_waits text=%s",
                        diag::quote(q, sizeof q, format_map_wait_stats(s).c_str()));
        }
    }
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "lists close_lag: raw=[%llu,%llu,%llu,%llu] first_exec=[%llu,%llu,%llu,%llu] "
                  "(late=%llu max_lag=%llu rec=%u gen=%llu lane=%u) repeat_replay=[%llu,%llu,%llu,%llu] "
                  "(late=%llu top_count=%llu max_lag=%llu rec=%u gen=%llu lane=%u closed_f=%llu)",
                  static_cast<unsigned long long>(s.lists_by_close_lag[0]),
                  static_cast<unsigned long long>(s.lists_by_close_lag[1]),
                  static_cast<unsigned long long>(s.lists_by_close_lag[2]),
                  static_cast<unsigned long long>(s.lists_by_close_lag[3]),
                  static_cast<unsigned long long>(s.first_exec_by_close_lag[0]),
                  static_cast<unsigned long long>(s.first_exec_by_close_lag[1]),
                  static_cast<unsigned long long>(s.first_exec_by_close_lag[2]),
                  static_cast<unsigned long long>(s.first_exec_by_close_lag[3]),
                  static_cast<unsigned long long>(s.first_exec_late_lists),
                  static_cast<unsigned long long>(s.first_exec_late_max_lag), s.first_exec_late_max_rec_id,
                  static_cast<unsigned long long>(s.first_exec_late_max_gen), s.first_exec_late_max_lane,
                  static_cast<unsigned long long>(s.repeat_replay_by_close_lag[0]),
                  static_cast<unsigned long long>(s.repeat_replay_by_close_lag[1]),
                  static_cast<unsigned long long>(s.repeat_replay_by_close_lag[2]),
                  static_cast<unsigned long long>(s.repeat_replay_by_close_lag[3]),
                  static_cast<unsigned long long>(s.repeat_replay_lists),
                  static_cast<unsigned long long>(s.top_replayed_count),
                  static_cast<unsigned long long>(s.top_replayed_max_lag), s.top_replayed_rec_id,
                  static_cast<unsigned long long>(s.top_replayed_gen), s.top_replayed_lane,
                  static_cast<unsigned long long>(
                      s.top_replayed_closed_frame == UINT64_MAX ? 0ull : s.top_replayed_closed_frame));
    return std::string(buf);
}

bool VkDeviceContext::is_gpu_quiescent_locked() const noexcept {
    if (active_run_now_.load(std::memory_order_acquire) != 0)
        return false;
    for (uint32_t q = 0; q < vk_queue_count_; ++q) {
        const uint64_t sub = q_submitted_[q].load(std::memory_order_acquire);
        if (sub > 0 && q_completed_[q].load(std::memory_order_acquire) < sub)
            return false;
    }
    return true;
}

void VkDeviceContext::drain_faults_if_quiescent() {
    if (safe_page_.faults_held() || device_lost_.load(std::memory_order_acquire) || !is_gpu_quiescent_locked())
        return;
    std::vector<AddressFault> taken;
    uint64_t lost = 0;
    {
        std::lock_guard<std::mutex> flk(fault_sync_mutex_);
        if (!is_gpu_quiescent_locked())
            return;
        if (guard_slot_)
            safe_page_.report_descriptor_guards(false);
        taken = safe_page_.take_faults(&lost);
        drained_since_poll_.store(true, std::memory_order_relaxed);
    }
    if (!taken.empty() || lost)
        safe_page_.report_faults_from(taken, lost, true);
}

void VkDeviceContext::note_vk_submitted(uint32_t q, uint64_t value) {
    uint64_t cur = q_vk_submitted_[q].load(std::memory_order_relaxed);
    while ((cur & kDirectLost) == 0 && !q_vk_submitted_[q].compare_exchange_weak(cur, value, std::memory_order_release,
                                                                                 std::memory_order_relaxed)) {
    }
    if (q == 0)
        q_vk_submitted_[0].notify_all();
    diag::key::gpu_submit_seq.set_max(value);
}

void VkDeviceContext::advance_q_completed(uint32_t q, uint64_t value) noexcept {
    uint64_t cur = q_completed_[q].load(std::memory_order_relaxed);
    if (value > cur)
        diag::key::gpu_done_seq.set_max(value);
    while (cur < value &&
           !q_completed_[q].compare_exchange_weak(cur, value, std::memory_order_release, std::memory_order_relaxed)) {
    }
    if (__builtin_expect(checking_mode(), 0))
        gpu_memory_.slot2_checking().advance_completed(q, value);
}

VkDeviceContext::QueueCommit::QueueCommit(VkDeviceContext& ctx, uint32_t vk_q, uint64_t* lock_wait_ns)
    : ctx_(ctx), vk_q_(vk_q), q0_lock_(ctx.q0_submit_mutex_, std::defer_lock) {
    if (vk_q_ == 0) {
        const uint64_t t0 = lock_wait_ns ? now_monotonic_ns() : 0;
        q0_lock_.lock();
        if (lock_wait_ns)
            *lock_wait_ns = now_monotonic_ns() - t0;
    }
    vk_serial_ = ctx_.vk_submitted_.fetch_add(1, std::memory_order_acq_rel) + 1;
}

VkDeviceContext::QueueCommit::~QueueCommit() {
    if (q0_lock_.owns_lock())
        q0_lock_.unlock();
}

void VkDeviceContext::QueueCommit::finish_and_unlock(Retire&& entry) {
    entry.vk_queue = vk_q_;
    entry.vk_serial = vk_serial_;
    ctx_.completion_.register_retire(ctx_.device_, vk_q_, std::move(entry));
    if (q0_lock_.owns_lock())
        q0_lock_.unlock();
}

void VkDeviceContext::QueueCommit::finish_pair_and_unlock(Retire&& first, uint64_t first_serial, Retire&& second,
                                                          uint64_t second_serial) {
    first.vk_queue = vk_q_;
    first.vk_serial = first_serial;
    ctx_.completion_.register_retire(ctx_.device_, vk_q_, std::move(first));
    second.vk_queue = vk_q_;
    second.vk_serial = second_serial;
    ctx_.completion_.register_retire(ctx_.device_, vk_q_, std::move(second));
    if (q0_lock_.owns_lock())
        q0_lock_.unlock();
}

void VkDeviceContext::wait_submit_queue_space_locked(std::unique_lock<std::mutex>& lock, size_t max_depth) {
    if (submit_q_.worker_paused_for_test || std::this_thread::get_id() == submit_q_.worker_thread.get_id())
        return;
    const size_t cap = max_depth ? max_depth
                                 : (submit_q_.parked_lanes.load(std::memory_order_acquire) ? kMaxPendingSubmitOps * 2
                                                                                           : kMaxPendingSubmitOps);
    if (submit_q_.queue.size() >= cap) {
        const GuestThread::WaitScope note("room in the card's submission queue (it is full)", cap,
                                          diag::tl::Bucket::wait_gpu);
        ++submit_q_.space_waiters;
        submit_q_.space_cv.wait(lock, [&] {
            return submit_q_.queue.size() < cap || submit_q_.worker_paused_for_test ||
                   device_lost_.load(std::memory_order_acquire) ||
                   submit_q_.stop_worker.load(std::memory_order_acquire);
        });
        --submit_q_.space_waiters;
    }
}

// ---------------------------------------------------------------- non-blocking hand-off (RageGpuSubmit)
bool VkDeviceContext::execute(Recording* const* recs, uint32_t count, VkResult* failure, VkCommandBuffer extra,
                              const VkSemaphoreSubmitInfo* extra_wait, uint32_t lane, uint64_t* out_ticket) {
    if (device_lost_.load(std::memory_order_acquire)) {
        if (failure)
            *failure = VK_ERROR_DEVICE_LOST;
        return false;
    }
    lane = lane < kLogicalLanes ? lane : 0u;
    q_unsubmitted_[vk_queue_for_lane(lane)].fetch_add(1, std::memory_order_acq_rel);
    q_queued_[vk_queue_for_lane(lane)].fetch_add(1, std::memory_order_acq_rel);
    std::vector<Recording*> reserved_ts;
    for (uint32_t i = 0; i < count; ++i) {
        Recording* rec = recs[i];
        if (__builtin_expect(rec->per_use_queries, 0)) {
            // Atomically reserve a timestamp-bearing recording so neither concurrent ExecuteCommandLists nor duplicate
            // entries in one call can reset/overwrite query slots before gfx_completion finishes host readback.
            // Released in drain_pre_fence_and_publish strictly AFTER vkGetQueryPoolResults and BEFORE fence publish.
            if (rec->ts_reserved.exchange(true, std::memory_order_acq_rel)) {
                for (Recording* r : reserved_ts)
                    r->ts_reserved.store(false, std::memory_order_release);
                for (uint32_t j = 0; j < i; ++j)
                    recs[j]->life.fetch_sub(1, std::memory_order_acq_rel);
                q_queued_[vk_queue_for_lane(lane)].fetch_sub(1, std::memory_order_acq_rel);
                q_unsubmitted_[vk_queue_for_lane(lane)].fetch_sub(1, std::memory_order_acq_rel);
                stop_loudly("a list with GPU timestamps executed again while its previous execution is pending", 0);
            }
            reserved_ts.push_back(rec);
        }
        rec->life.fetch_add(1, std::memory_order_acq_rel); // pending immediately, before return
    }
    const uint64_t ticket = enqueued_serial_.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (out_ticket)
        *out_ticket = ticket;
    profile_.last_execute_ticket.store(ticket, std::memory_order_release);
    // The submission's flow (ticket): here, the submission worker, the submitter thread, its GPU spans (their
    // ticket), the fence it publishes.
    TL_FLOW_OUT(submit, "submission", ticket);

    SubmitOp op;
    // Drain the caller's store buffer before sampling cpu_write_scans_started_: on x86-64 TSO a prior guest store to
    // CPU-tracked memory can otherwise be reordered past this acquire load, letting a concurrent notification drain
    // miss the write while advancing cpu_write_scans_started_ past op.scans_at_enqueue.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    op.scans_at_enqueue = cpu_write_scans_started_.load(std::memory_order_acquire);
    op.arena_write_cutoff = gpu_memory_.arena_heap().mark_submit_epoch();
    op.direct_upload_cutoff = mark_direct_upload_epoch();
    op.rebind_cutoff = rebind_seq_.load(std::memory_order_acquire);
    op.enqueue_tsc = diag::tl::now();
    op.enqueue_frame = profile_.frame.load(std::memory_order_acquire);
    op.kind = SubmitOp::Kind::Execute;
    op.lane = lane;
    op.ticket = ticket;
    bool has_uav = false;
    bool has_unknown_write = (extra != VK_NULL_HANDLE);
    if (count) {
        op.recs.assign(recs, recs + count);
        for (uint32_t i = 0; i < count; ++i) {
            const Recording* rec = recs[i];
            for (const Recording::Segment& seg : rec->segments) {
                if (!seg.uav_reads.empty())
                    has_uav = true;
                if (seg.has_unknown_image_write)
                    has_unknown_write = true;
                op.has_waits |= !seg.waits.empty();
            }
        }
    }
    op.has_unknown_image_write = has_unknown_write;
    op.exec_frame = frame_number();
    op.extra = extra;
    if (extra_wait) {
        op.has_extra_wait = true;
        op.extra_wait = *extra_wait;
    }
    {
        std::lock_guard<std::mutex> gl(test_seams_.gate_mutex);
        if (test_seams_.gate_armed) {
            op.has_gate_wait = true;
            op.gate_wait = {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, test_seams_.gate, test_seams_.gate_value,
                            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,    0};
            test_seams_.gate_armed = false;
        }
    }

    if (__builtin_expect(checking_mode(), 0)) {
        const bool s2_on = gpu_memory_.slot2_checking().enabled();
        std::vector<memory::Slot2Interval> slot2_queued;
        std::vector<memory::Slot2PendingDescSlot> slot2_pending_descs;
        size_t total_segs = 0;
        for (const Recording* rec : op.recs)
            total_segs += rec->segments.size();
        std::vector<uint32_t> seg_ring_masks(total_segs, 0u);
        std::vector<std::vector<memory::FrameFixedSpan>> seg_fixed_spans(total_segs);
        uint32_t union_ring_mask = 0;
        bool any_fixed_spans = false;
        size_t flat_idx = 0;
        for (const Recording* rec : op.recs) {
            for (const auto& seg : rec->segments) {
                uint32_t rmask = seg.frame_suffix_ring_mask;
                auto& fspans = seg_fixed_spans[flat_idx];
                if (!seg.frame_suffix_fixed_spans.empty())
                    fspans = seg.frame_suffix_fixed_spans;
                if (!seg.pool_desc_slots.empty()) {
                    collect_frame_arena_descriptor_accesses(seg, rmask, fspans);
                    if (s2_on)
                        collect_slot2_descriptor_accesses(seg, slot2_queued, &slot2_pending_descs);
                }
                if (s2_on && !seg.slot2_accesses.empty())
                    memory::Slot2Checking::merge_intervals_into(slot2_queued, seg.slot2_accesses);
                seg_ring_masks[flat_idx] = rmask;
                union_ring_mask |= rmask;
                if (!fspans.empty())
                    any_fixed_spans = true;
                ++flat_idx;
            }
        }
        if (s2_on && (!slot2_queued.empty() || !slot2_pending_descs.empty())) {
            op.slot2_pending_token =
                gpu_memory_.slot2_checking().note_queued(std::move(slot2_queued), std::move(slot2_pending_descs));
        }
        if (union_ring_mask) {
            op.pool4_rot_gen = gpu_memory_.note_frame_arena_ring_reader_queued(union_ring_mask);
            op.pending_ring_mask = union_ring_mask;
        }
        std::vector<uint64_t> seg_fixed_masks;
        if (any_fixed_spans) {
            gpu_memory_.pin_frame_arena_fixed_readers_per_seg_queued(seg_fixed_spans, seg_fixed_masks,
                                                                     op.pending_fixed_mask);
        }
        if (op.pending_ring_mask || op.pending_fixed_mask) {
            op.pending_frame_seg_masks.resize(total_segs);
            for (size_t i = 0; i < total_segs; ++i) {
                op.pending_frame_seg_masks[i].ring_mask = seg_ring_masks[i];
                op.pending_frame_seg_masks[i].fixed_mask = (i < seg_fixed_masks.size()) ? seg_fixed_masks[i] : 0ull;
            }
            op.pending_frame_rec_offsets.resize(op.recs.size());
            uint32_t off = 0;
            for (size_t r = 0; r < op.recs.size(); ++r) {
                op.pending_frame_rec_offsets[r] = off;
                off += static_cast<uint32_t>(op.recs[r]->segments.size());
            }
        }
    }

    auto stamp_writers = [&](uint64_t sseq) {
        bool any_aliased = false;
        const bool chk = checking_mode();
        for (Recording* rec : op.recs) {
            for (Image* img : rec->first_use) {
                img->note_writer_ticket(sseq);
                if (img->has_aliased_backing())
                    any_aliased = true;
            }
        }
        if (__builtin_expect(chk && lane != 0, 0)) {
            const uint32_t first_rec_id = (!op.recs.empty() && op.recs.front()) ? op.recs.front()->diag_rec_id : 0u;
            note_peer_execute_enqueued(lane, vk_queue_for_lane(lane), sseq, op.exec_frame, first_rec_id);
        }
        if (any_aliased)
            Image::atomic_max_u64(pending_writers_.aliased_writer_enqueued_seq, sseq);
        if (has_uav)
            Image::atomic_max_u64(pending_writers_.uav_enqueued_seq, sseq);
        if (has_unknown_write)
            Image::atomic_max_u64(pending_writers_.unknown_writer_enqueued_seq, sseq);
        for (uint32_t i = 0; i < count; ++i)
            for (const auto& rop : recs[i]->retiles)
                if (rop.handoff)
                    rop.handoff->mark_submitted(rop.handoff_gen);
    };

    if (os::process_id() != worker_pid_) { // forked child test (run_child): worker threads do not survive fork()
        submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
        const uint64_t sseq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
        op.submit_seq = sseq;
        op.enqueue_unmap_seq = gpu_memory_.unmap_seq();
        stamp_writers(sseq);
        process_submit_op(op);
        if (device_lost_.load(std::memory_order_acquire)) {
            if (failure)
                *failure = VK_ERROR_DEVICE_LOST;
            return false;
        }
        return true;
    }

    size_t depth = 0;
    {
        std::unique_lock<std::mutex> lock(submit_q_.mutex);
        wait_submit_queue_space_locked(lock);
        submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
        const uint64_t sseq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
        op.submit_seq = sseq;
        // Snapshot GpuMemory::unmap_seq() at Execute enqueue BEFORE any later MapTiles unmap can advance it so a
        // lagging submit worker never stamps RT entries with a later unmap's sequence number.
        op.enqueue_unmap_seq = gpu_memory_.unmap_seq();
        // Stage 3G-3: Stamp per-image/alias/UAV/unknown queued writer frontier BEFORE pushing to submit_q_.queue
        // so any concurrent first-Map after Execute returns observes this exact FIFO sequence number.
        stamp_writers(sseq);
        if (op.has_waits)
            submit_q_.queued_waiting_executes[vk_queue_for_lane(lane)].fetch_add(1, std::memory_order_relaxed);
        submit_q_.queue.push_back(std::move(op));
        depth = submit_q_.queue.size();
        // Hand an idle worker the first Execute immediately. Per-list close-lag accounting below
        // can cover dozens of recordings and is independent of admission.
        if (depth == 1 && !submit_q_.worker_busy)
            submit_q_.cv.notify_one();
    }
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        if (depth > stats_.max_submit_queue_depth)
            stats_.max_submit_queue_depth = depth;
        // Executes and presents reach us in the game's order: the frame a list is executed in is frame_number() now.
        const uint64_t now = frame_number();
        for (uint32_t i = 0; i < count; ++i) {
            Recording* rec = recs[i];
            if (const uint64_t c = rec->closed_frame; c != UINT64_MAX) {
                const uint64_t lag = now >= c ? now - c : 0;
                const size_t bucket = std::min<size_t>(lag, 3);
                ++stats_.lists_by_close_lag[bucket];
                const uint64_t exec_num = ++rec->closed_exec_count;
                if (exec_num == 1) {
                    ++stats_.first_exec_by_close_lag[bucket];
                    if (lag >= 3) {
                        ++stats_.first_exec_late_lists;
                        if (lag > stats_.first_exec_late_max_lag) {
                            stats_.first_exec_late_max_lag = lag;
                            stats_.first_exec_late_max_rec_id = rec->diag_rec_id;
                            stats_.first_exec_late_max_gen = rec->close_generation;
                            stats_.first_exec_late_max_lane = lane;
                        }
                    }
                } else {
                    ++stats_.repeat_replay_by_close_lag[bucket];
                    if (lag >= 3)
                        ++stats_.repeat_replay_lists;
                    const uint64_t replays = exec_num - 1;
                    if (replays > stats_.top_replayed_count ||
                        (replays == stats_.top_replayed_count && lag > stats_.top_replayed_max_lag)) {
                        const bool same_top =
                            (stats_.top_replayed_rec_id == rec->diag_rec_id &&
                             stats_.top_replayed_gen == rec->close_generation && stats_.top_replayed_count > 0);
                        stats_.top_replayed_count = replays;
                        stats_.top_replayed_max_lag = same_top ? std::max(stats_.top_replayed_max_lag, lag) : lag;
                        stats_.top_replayed_rec_id = rec->diag_rec_id;
                        stats_.top_replayed_gen = rec->close_generation;
                        stats_.top_replayed_lane = lane;
                        stats_.top_replayed_closed_frame = c;
                    }
                }
            }
        }
    }
    return true;
}

void VkDeviceContext::signal_fence(std::shared_ptr<FenceState> fence, uint64_t value, uint32_t lane,
                                   uint64_t frame_fence, uint64_t present_submit_seq) {
    lane = lane < kLogicalLanes ? lane : 0u;
    SubmitOp op;
    op.kind = SubmitOp::Kind::Signal;
    op.lane = lane;
    op.fence = std::move(fence);
    op.fence_value = value;
    op.frame_fence = frame_fence;
    if (__builtin_expect(frame_fence != 0 && checking_mode(), 0))
        op.present_submit_seq =
            present_submit_seq ? present_submit_seq : lookup_present_submit_seq_for_check(frame_fence);
    op.enqueue_tsc = frame_fence ? diag::tl::now() : 0;
    if (os::process_id() != worker_pid_) {
        submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
        process_submit_op(op);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(submit_q_.mutex);
        submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
        op.submit_seq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
        submit_q_.queue.push_back(std::move(op));
    }
    submit_q_.cv.notify_one();
}

void VkDeviceContext::enqueue_gpu_pages_mapped(uint64_t alias_va, std::vector<uint64_t> frames, uint32_t pages,
                                               uint64_t unmap_seq) {
    SubmitOp op;
    op.kind = SubmitOp::Kind::MapTiles;
    op.alias_va = alias_va;
    op.map_frames = std::move(frames);
    op.map_pages = pages;
    op.map_unmap_seq = unmap_seq;
    if (os::process_id() != worker_pid_) {
        process_submit_op(op);
        return;
    }
    {
        std::unique_lock<std::mutex> lock(submit_q_.mutex);
        // Bound MapTiles queue depth strictly below Execute's kMaxPendingSubmitOps (512) so streaming page-map bursts
        // cannot starve ExecuteCommandLists / renderThread or accumulate unbounded pending_free ArenaHeap spans.
        wait_submit_queue_space_locked(lock, kMaxPendingSubmitOps / 2);
        op.submit_seq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
        submit_q_.queue.push_back(std::move(op));
    }
    submit_q_.cv.notify_one();
}

void VkDeviceContext::enqueue_gpu_pages_mapped_atomic(uint64_t alias_va, std::vector<uint64_t> frames, uint32_t pages,
                                                      const std::function<uint64_t(uint64_t cur_epoch)>& assign_token) {
    {
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> hlk(test_seams_.map_tiles_hook_mu);
            if (test_seams_.map_tiles_pre_enqueue_hook)
                hook = std::move(test_seams_.map_tiles_pre_enqueue_hook);
        }
        if (hook)
            hook();
    }
    SubmitOp op;
    op.kind = SubmitOp::Kind::MapTiles;
    op.alias_va = alias_va;
    op.map_frames = std::move(frames);
    op.map_pages = pages;
    if (os::process_id() != worker_pid_) {
        op.map_unmap_seq =
            assign_token ? assign_token(submit_q_.map_tiles_epoch.load(std::memory_order_acquire)) : 0ull;
        process_submit_op(op);
        return;
    }
    {
        std::unique_lock<std::mutex> lock(submit_q_.mutex);
        wait_submit_queue_space_locked(lock, kMaxPendingSubmitOps / 2);
        const uint64_t cur_epoch = submit_q_.map_tiles_epoch.load(std::memory_order_acquire);
        op.map_unmap_seq = assign_token ? assign_token(cur_epoch) : 0ull;
        op.submit_seq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
        submit_q_.queue.push_back(std::move(op));
    }
    submit_q_.cv.notify_one();
}

void VkDeviceContext::enqueue_gpu_pages_unmapped_batch(
    const std::vector<uint64_t>& vas, const std::vector<uint32_t>& pages,
    const std::function<void(uint64_t cur_epoch, std::vector<uint64_t>& out_seqs)>& assign_seqs) {
    if (vas.empty() || vas.size() != pages.size())
        return;
    std::vector<uint64_t> seqs;
    if (os::process_id() != worker_pid_) {
        if (assign_seqs)
            assign_seqs(submit_q_.map_tiles_epoch.load(std::memory_order_acquire), seqs);
        for (size_t i = 0; i < vas.size(); ++i) {
            SubmitOp op;
            op.kind = SubmitOp::Kind::MapTiles;
            op.alias_va = vas[i];
            op.map_pages = pages[i];
            op.map_unmap_seq = (i < seqs.size()) ? seqs[i] : 0ull;
            process_submit_op(op);
        }
        return;
    }
    {
        std::unique_lock<std::mutex> lock(submit_q_.mutex);
        wait_submit_queue_space_locked(lock, kMaxPendingSubmitOps / 2);
        const uint64_t cur_epoch = submit_q_.map_tiles_epoch.load(std::memory_order_acquire);
        if (assign_seqs)
            assign_seqs(cur_epoch, seqs);
        for (size_t i = 0; i < vas.size(); ++i) {
            SubmitOp op;
            op.kind = SubmitOp::Kind::MapTiles;
            op.alias_va = vas[i];
            op.map_pages = pages[i];
            op.map_unmap_seq = (i < seqs.size()) ? seqs[i] : 0ull;
            op.submit_seq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
            submit_q_.queue.push_back(std::move(op));
        }
    }
    submit_q_.cv.notify_one();
}

void VkDeviceContext::set_submit_worker_paused_for_test(bool paused) {
    std::unique_lock<std::mutex> lock(submit_q_.mutex);
    submit_q_.worker_paused_for_test = paused;
    submit_q_.cv.notify_all();
    submit_q_.space_cv.notify_all();
    if (paused && submit_q_.worker_thread.joinable() && std::this_thread::get_id() != submit_q_.worker_thread.get_id())
        submit_q_.drained_cv.wait(lock, [&] { return !submit_q_.worker_busy; });
}

memory::SyncPoint VkDeviceContext::flush_gpu_memory() {
    if (os::process_id() != worker_pid_ || !submit_q_.worker_thread.joinable() ||
        std::this_thread::get_id() == submit_q_.worker_thread.get_id()) {
        submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> sl(stats_mutex_);
            ++stats_.flush_memory_scans;
        }
        gpu_memory_.drain_notifications();
        return {};
    }
    auto fw = std::make_shared<FlushWait>();
    SubmitOp op;
    op.kind = SubmitOp::Kind::FlushMemory;
    op.flush_wait = fw;
    {
        std::lock_guard<std::mutex> lock(submit_q_.mutex);
        if (submit_q_.stop_worker.load(std::memory_order_acquire)) {
            submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
            {
                std::lock_guard<std::mutex> sl(stats_mutex_);
                ++stats_.flush_memory_scans;
            }
            gpu_memory_.drain_notifications();
            return {};
        }
        submit_q_.map_tiles_epoch.fetch_add(1, std::memory_order_acq_rel);
        op.submit_seq = submit_q_.seq_enqueued.fetch_add(1, std::memory_order_acq_rel) + 1;
        submit_q_.queue.push_back(std::move(op));
    }
    submit_q_.cv.notify_one();
    const GuestThread::WaitScope note("the submission worker's GPU memory flush", 0, diag::tl::Bucket::flush);
    std::unique_lock<std::mutex> lk(fw->mu);
    fw->cv.wait(lk, [&] { return fw->done; });
    return fw->sp;
}

void VkDeviceContext::notify_parked_lanes() noexcept {
    // Unconditional seq_cst bump BEFORE checking submit_q_.parked_lanes closes the store/load race against
    // submit_worker_loop() sampling submit_q_.parked_wake_epoch before try_unpark_lanes() / park_lane_item().
    submit_q_.parked_wake_epoch.fetch_add(1, std::memory_order_seq_cst);
    if (submit_q_.parked_lanes.load(std::memory_order_seq_cst) == 0)
        return;
    {
        std::lock_guard<std::mutex> lock(submit_q_.mutex);
    }
    submit_q_.cv.notify_all();
}

void VkDeviceContext::register_active_sync_ctx(VkDeviceContext* ctx) noexcept {
    std::lock_guard<std::mutex> lk(g_sync_hook_mu);
    g_sync_hook_ctx = ctx;
}

void VkDeviceContext::unregister_active_sync_ctx(VkDeviceContext* ctx) noexcept {
    std::unique_lock<std::mutex> lk(g_sync_hook_mu);
    if (g_sync_hook_ctx != ctx)
        return;
    g_sync_hook_ctx = nullptr;
    g_sync_hook_cv.wait(lk, [] { return g_sync_hook_active == 0; });
}

void VkDeviceContext::bind_guest_sync_globals(const uint64_t* sync_cells_ptr_global,
                                              const uint64_t* flag_cell_ptr_global,
                                              const uint64_t* marker_frames_ptr_global) noexcept {
    if (sync_cells_ptr_global) {
        sync_cells_.guest_sync_cells_ptr.store(sync_cells_ptr_global, std::memory_order_release);
        sync_cells_.base.store(0, std::memory_order_release);
        sync_cells_.count.store(kSyncCellCount, std::memory_order_release);
    }
    if (flag_cell_ptr_global) {
        sync_cells_.guest_flag_cell_ptr.store(flag_cell_ptr_global, std::memory_order_release);
        sync_cells_.frame_flag_cell_va.store(0, std::memory_order_release);
    }
    if (marker_frames_ptr_global) {
        sync_cells_.guest_marker_frames_ptr.store(marker_frames_ptr_global, std::memory_order_release);
        sync_cells_.marker_frames_base.store(0, std::memory_order_release);
        sync_cells_.marker_frames_bytes.store(kGpuMarkerFramesBytes, std::memory_order_release);
    }
}

void VkDeviceContext::register_sync_cell_table(uint64_t base_va, uint32_t count) {
    // Switching or clearing the sync-cell table invalidates any prior table's per-cell timeline history. Advance every
    // cell's generation under `host_mu` BEFORE publishing the new base so waits on the new table never match stale
    // history entries from a previous table and in-flight retirement stores from the old table cannot overwrite cells.
    std::lock_guard<std::mutex> lk(sync_cells_.host_mu);
    const uint64_t prev_base = sync_cells_.base.load(std::memory_order_acquire);
    if (base_va != prev_base) {
        for (uint32_t i = 0; i < kSyncCellCount; ++i)
            sync_cells_.gen[i].fetch_add(1, std::memory_order_acq_rel);
    }
    sync_cells_.guest_sync_cells_ptr.store(nullptr, std::memory_order_release);
    sync_cells_.count.store(std::min(count, kSyncCellCount), std::memory_order_release);
    sync_cells_.base.store(base_va, std::memory_order_release);
}

void VkDeviceContext::register_frame_flag_cell(uint64_t cell_va) noexcept {
    sync_cells_.guest_flag_cell_ptr.store(nullptr, std::memory_order_release);
    sync_cells_.frame_flag_cell_va.store(cell_va, std::memory_order_release);
}

void VkDeviceContext::register_marker_frames_range(uint64_t base_va, uint64_t bytes) noexcept {
    sync_cells_.guest_marker_frames_ptr.store(nullptr, std::memory_order_release);
    sync_cells_.marker_frames_bytes.store(base_va ? bytes : 0ull, std::memory_order_release);
    sync_cells_.marker_frames_base.store(base_va, std::memory_order_release);
}

int32_t VkDeviceContext::sync_cell_index(uint64_t va) const noexcept {
    if (va == 0)
        return -1;
    uint64_t base = sync_cells_.base.load(std::memory_order_acquire);
    if (base == 0) {
        const uint64_t* ptr = sync_cells_.guest_sync_cells_ptr.load(std::memory_order_acquire);
        if (!ptr)
            ptr = g_guest_sync_cells_ptr.load(std::memory_order_acquire);
        if (ptr) {
            base = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
            if (base != 0)
                sync_cells_.base.store(base, std::memory_order_release);
        }
    }
    if (base == 0 || va < base)
        return -1;
    const uint64_t off = va - base;
    if ((off & 7u) != 0)
        return -1;
    const uint64_t idx = off >> 3;
    const uint32_t limit = sync_cells_.count.load(std::memory_order_acquire);
    return idx < limit ? int32_t(idx) : -1;
}

bool VkDeviceContext::is_frame_flag_cell(uint64_t va) const noexcept {
    if (va == 0)
        return false;
    uint64_t flag_va = sync_cells_.frame_flag_cell_va.load(std::memory_order_acquire);
    if (flag_va == 0) {
        const uint64_t* ptr = sync_cells_.guest_flag_cell_ptr.load(std::memory_order_acquire);
        if (!ptr)
            ptr = g_guest_flag_cell_ptr.load(std::memory_order_acquire);
        if (ptr) {
            flag_va = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
            if (flag_va != 0)
                sync_cells_.frame_flag_cell_va.store(flag_va, std::memory_order_release);
        }
    }
    return flag_va != 0 && va == flag_va;
}

bool VkDeviceContext::is_host_marker_cell(uint64_t va) const noexcept {
    if (va == 0 || (va & 3u) != 0)
        return false;
    uint64_t base = sync_cells_.marker_frames_base.load(std::memory_order_acquire);
    uint64_t bytes = sync_cells_.marker_frames_bytes.load(std::memory_order_acquire);
    if (base == 0) {
        const uint64_t* ptr = sync_cells_.guest_marker_frames_ptr.load(std::memory_order_acquire);
        if (!ptr)
            ptr = g_guest_marker_frames_ptr.load(std::memory_order_acquire);
        if (ptr) {
            base = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
            if (base != 0) {
                bytes = kGpuMarkerFramesBytes;
                sync_cells_.marker_frames_bytes.store(bytes, std::memory_order_release);
                sync_cells_.marker_frames_base.store(base, std::memory_order_release);
            }
        }
    }
    return base != 0 && bytes >= 4 && va >= base && (va - base) <= (bytes - 4);
}

bool VkDeviceContext::has_sync_cell_registration() const noexcept {
    return sync_cells_.base.load(std::memory_order_acquire) != 0 ||
           sync_cells_.guest_sync_cells_ptr.load(std::memory_order_acquire) != nullptr ||
           g_guest_sync_cells_ptr.load(std::memory_order_acquire) != nullptr;
}

bool VkDeviceContext::has_frame_flag_registration() const noexcept {
    return sync_cells_.frame_flag_cell_va.load(std::memory_order_acquire) != 0 ||
           sync_cells_.guest_flag_cell_ptr.load(std::memory_order_acquire) != nullptr ||
           g_guest_flag_cell_ptr.load(std::memory_order_acquire) != nullptr;
}

bool VkDeviceContext::has_marker_frames_registration() const noexcept {
    return sync_cells_.marker_frames_base.load(std::memory_order_acquire) != 0 ||
           sync_cells_.guest_marker_frames_ptr.load(std::memory_order_acquire) != nullptr ||
           g_guest_marker_frames_ptr.load(std::memory_order_acquire) != nullptr;
}

void VkDeviceContext::reset_sync_cell(uint32_t cell_idx, uint64_t cell_va) {
    if (cell_idx >= kSyncCellCount) {
        if (cell_va != 0)
            __atomic_store_n(reinterpret_cast<uint64_t*>(cell_va), 0ull, __ATOMIC_RELEASE);
        return;
    }
    {
        // Synchronize generation bump + host zero with gfx_completion's retirement stores so a retiring write from
        // the prior owner can never overwrite the freshly zeroed cell.
        std::lock_guard<std::mutex> lk(sync_cells_.host_mu);
        sync_cells_.gen[cell_idx].fetch_add(1, std::memory_order_acq_rel);
        uint64_t dst = cell_va;
        if (dst == 0) {
            const uint64_t base = sync_cells_.base.load(std::memory_order_acquire);
            if (base != 0)
                dst = base + uint64_t(cell_idx) * 8u;
        }
        if (dst != 0)
            __atomic_store_n(reinterpret_cast<uint64_t*>(dst), 0ull, __ATOMIC_RELEASE);
    }
}

void VkDeviceContext::publish_frame_flag(uint64_t cell_va, uint64_t generation) {
    if (cell_va != 0 && sync_cells_.frame_flag_cell_va.load(std::memory_order_acquire) == 0)
        sync_cells_.frame_flag_cell_va.store(cell_va, std::memory_order_release);
    if (generation == 0)
        return;
    bool posted = false;
    uint64_t pub_count = 0;
    {
        std::lock_guard<std::mutex> lock(sync_cells_.frame_flag_mutex);
        if (sync_cells_.frame_flag_closed || !device_ || sync_cells_.frame_flag_sem == VK_NULL_HANDLE ||
            device_lost_.load(std::memory_order_acquire))
            return;
        if (generation <= sync_cells_.frame_flag_submitted.load(std::memory_order_relaxed))
            return;
        VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
        sig.semaphore = sync_cells_.frame_flag_sem;
        sig.value = generation;
        sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        if (os::process_id() != worker_pid_) {
            VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
            si.signalSemaphoreInfoCount = 1;
            si.pSignalSemaphoreInfos = &sig;
            const VkResult res = vkQueueSubmit2(queues_[0], 1, &si, VK_NULL_HANDLE);
            if (res == VK_ERROR_DEVICE_LOST)
                stop_device_lost("vkQueueSubmit2.frame_flag", 0, generation);
            else if (res != VK_SUCCESS)
                stop_loudly("FrameFlag empty vkQueueSubmit2 failed", 0);
        } else {
            // Empty vkQueueSubmit2 on q0 (NEVER vkSignalSemaphore) preserves Vulkan's Host Write Ordering Guarantees
            // for all prior FlushRangeE host commits before any waiting list runs on any queue.
            // gate 77 (GFX_MB_P3): the frame flag's signal from its own idle compute queue: still a queue submission
            // (host write ordering kept), no longer queued behind the previous frame's queue-0 work
            const bool p3 = flag_queue_ != VK_NULL_HANDLE && mb_p3_on(frame_number());
            memory::Submitter::SubmitJob job{
                p3 ? flag_queue_ : queues_[0],
                {},
                {},
                {sig},
                [this, generation](VkResult res) {
                    if (res == VK_ERROR_DEVICE_LOST)
                        stop_device_lost("vkQueueSubmit2.frame_flag", 0, generation);
                    else if (res != VK_SUCCESS)
                        stop_loudly("FrameFlag empty vkQueueSubmit2 failed on the submission thread", 0);
                },
                memory::Submitter::Site::Fixup};
            submitter_.post_submit(std::move(job));
        }
        sync_cells_.frame_flag_submitted.store(generation, std::memory_order_release);
        pub_count = sync_cells_.frame_flag_publishes.fetch_add(1, std::memory_order_relaxed) + 1u;
        posted = true;
    }
    if (posted) {
        notify_parked_lanes();
        // Periodic Sub390 live-slot parity sweep right after FlushRangeE finishes the frame's commits (checking-only;
        // every 4th published frame, bounded to 256 live slots / 32 KiB per sweep).
        if (__builtin_expect(checking_mode(), 0) && ((pub_count - 1u) & 3u) == 0u)
            gpu_memory_.sweep_frame_arena_sub390_parity(256u);
    }
}

void bind_guest_sync_globals(const uint64_t* sync_cells_ptr_global, const uint64_t* flag_cell_ptr_global,
                             const uint64_t* marker_frames_ptr_global) noexcept {
    if (sync_cells_ptr_global)
        g_guest_sync_cells_ptr.store(sync_cells_ptr_global, std::memory_order_release);
    if (flag_cell_ptr_global)
        g_guest_flag_cell_ptr.store(flag_cell_ptr_global, std::memory_order_release);
    if (marker_frames_ptr_global)
        g_guest_marker_frames_ptr.store(marker_frames_ptr_global, std::memory_order_release);
    ActiveSyncHookGuard guard;
    if (guard.ctx)
        guard.ctx->bind_guest_sync_globals(sync_cells_ptr_global, flag_cell_ptr_global, marker_frames_ptr_global);
}

void publish_frame_flag(uint64_t cell_va, uint64_t generation) noexcept {
    ActiveSyncHookGuard guard;
    if (guard.ctx)
        guard.ctx->publish_frame_flag(cell_va, generation);
}

void reset_sync_cell(uint32_t cell_idx, uint64_t cell_va) noexcept {
    ActiveSyncHookGuard guard;
    if (guard.ctx) {
        guard.ctx->reset_sync_cell(cell_idx, cell_va);
        return;
    }
    if (cell_va != 0)
        __atomic_store_n(reinterpret_cast<uint64_t*>(cell_va), 0ull, __ATOMIC_RELEASE);
}

void VkDeviceContext::drain_submit_worker(uint32_t wait_parked_mask) {
    if (os::process_id() != worker_pid_ || !submit_q_.worker_thread.joinable() ||
        std::this_thread::get_id() == submit_q_.worker_thread.get_id())
        return;
    const GuestThread::WaitScope note("the submission worker to drain (lanes in the object)", wait_parked_mask,
                                      diag::tl::Bucket::submit);
    std::unique_lock<std::mutex> lock(submit_q_.mutex);
    // Wake parked lanes unconditionally under submit_q_.mutex so a caller that updated a test CPU cell and
    // immediately called wait_idle() cannot race with submit_worker_ entering wait_until().
    submit_q_.parked_wake_epoch.fetch_add(1, std::memory_order_seq_cst);
    submit_q_.cv.notify_all();
    submit_q_.drained_cv.wait(lock, [&] {
        if (device_lost_.load(std::memory_order_acquire))
            return true;
        const bool q_empty = submit_q_.queue.empty() && !submit_q_.worker_busy;
        if (!q_empty)
            return false;
        return (submit_q_.parked_lanes.load(std::memory_order_acquire) & wait_parked_mask) == 0;
    });
}

void VkDeviceContext::wait_submit_seq(uint64_t target_seq) {
    if (!target_seq || os::process_id() != worker_pid_ || !submit_q_.worker_thread.joinable() ||
        std::this_thread::get_id() == submit_q_.worker_thread.get_id())
        return;
    if (submit_q_.seq_processed.load(std::memory_order_acquire) >= target_seq)
        return;
    const GuestThread::WaitScope note("the submission worker to post an image writer", target_seq,
                                      diag::tl::Bucket::submit);
    submit_q_.seq_waiters.fetch_add(1, std::memory_order_seq_cst);
    for (uint64_t n = submit_q_.seq_processed.load(std::memory_order_seq_cst);
         n < target_seq && !device_lost_.load(std::memory_order_acquire);
         n = submit_q_.seq_processed.load(std::memory_order_seq_cst))
        submit_q_.seq_processed.wait(n, std::memory_order_acquire);
    submit_q_.seq_waiters.fetch_sub(1, std::memory_order_release);
}

void VkDeviceContext::wait_image_active_writers(Image* img) {
    if (!img || os::process_id() != worker_pid_ || !submit_q_.worker_thread.joinable() ||
        std::this_thread::get_id() == submit_q_.worker_thread.get_id())
        return;
    for (uint32_t n = img->writer_submit_active.load(std::memory_order_acquire);
         n != 0 && !device_lost_.load(std::memory_order_acquire);
         n = img->writer_submit_active.load(std::memory_order_acquire))
        img->writer_submit_active.wait(n, std::memory_order_acquire);
}

void VkDeviceContext::fill_pending_writer_entry(const ParkedItem& item, uint32_t from_rec, uint32_t from_seg,
                                                PendingWriterEntry& out) {
    out.seq = item.submit_seq;
    out.mask = 0;
    out.direct_imgs.clear();
    out.uav_reads.clear();
    if (!item.submit_seq)
        return;
    if (item.extra != VK_NULL_HANDLE)
        out.mask |= kPendUnknown;
    for (uint32_t ri = from_rec; ri < item.recs.size(); ++ri) {
        const Recording* rec = item.recs[ri];
        const uint32_t start_s = (ri == from_rec) ? from_seg : 0u;
        for (uint32_t si = start_s; si < rec->segments.size(); ++si) {
            const Recording::Segment& seg = rec->segments[si];
            for (const Image* img : seg.direct_images) {
                out.direct_imgs.push_back(img);
                if (img->has_aliased_backing())
                    out.mask |= kPendAliased;
            }
            if (!seg.uav_reads.empty()) {
                out.mask |= kPendUav;
                out.uav_reads.insert(out.uav_reads.end(), seg.uav_reads.begin(), seg.uav_reads.end());
            }
            if (seg.has_unknown_image_write)
                out.mask |= kPendUnknown;
        }
    }
    if (!out.direct_imgs.empty()) {
        std::sort(out.direct_imgs.begin(), out.direct_imgs.end());
        out.direct_imgs.erase(std::unique(out.direct_imgs.begin(), out.direct_imgs.end()), out.direct_imgs.end());
        out.mask |= kPendDirect;
    }
}

void VkDeviceContext::register_parked_pending_writer(ParkedItem& item) {
    if (!item.submit_seq || item.pending_writer_mask)
        return;
    PendingWriterEntry entry{};
    fill_pending_writer_entry(item, item.rec_idx, item.seg_idx, entry);
    if (!entry.mask)
        return;
    const uint8_t mask = entry.mask;
    {
        std::lock_guard<std::mutex> lock(pending_writers_.mutex);
        pending_writers_.entries.push_back(std::move(entry));
        for (uint32_t b = 0; b < 4; ++b)
            if (mask & (1u << b))
                pending_writers_.count[b].fetch_add(1, std::memory_order_release);
    }
    item.pending_writer_mask = mask;
}

void VkDeviceContext::update_parked_pending_writer(ParkedItem& item, uint32_t from_rec, uint32_t from_seg) {
    if (!item.submit_seq || !item.pending_writer_mask)
        return;
    PendingWriterEntry next{};
    fill_pending_writer_entry(item, from_rec, from_seg, next);
    const uint8_t old_mask = item.pending_writer_mask;
    const uint8_t new_mask = next.mask;
    item.pending_writer_mask = new_mask;
    {
        std::lock_guard<std::mutex> lock(pending_writers_.mutex);
        for (size_t i = 0; i < pending_writers_.entries.size(); ++i) {
            if (pending_writers_.entries[i].seq == item.submit_seq) {
                if (new_mask == 0)
                    pending_writers_.entries.erase(pending_writers_.entries.begin() + ptrdiff_t(i));
                else
                    pending_writers_.entries[i] = std::move(next);
                break;
            }
        }
        for (uint32_t b = 0; b < 4; ++b) {
            const bool had = (old_mask & (1u << b)) != 0;
            const bool has = (new_mask & (1u << b)) != 0;
            if (had && !has)
                pending_writers_.count[b].fetch_sub(1, std::memory_order_release);
            else if (!had && has)
                pending_writers_.count[b].fetch_add(1, std::memory_order_release);
        }
    }
    pending_writers_.cv.notify_all();
}

void VkDeviceContext::remove_parked_pending_writer(ParkedItem& item) {
    if (!item.submit_seq || !item.pending_writer_mask)
        return;
    const uint8_t old_mask = item.pending_writer_mask;
    item.pending_writer_mask = 0;
    {
        std::lock_guard<std::mutex> lock(pending_writers_.mutex);
        for (size_t i = 0; i < pending_writers_.entries.size(); ++i) {
            if (pending_writers_.entries[i].seq == item.submit_seq) {
                pending_writers_.entries.erase(pending_writers_.entries.begin() + ptrdiff_t(i));
                break;
            }
        }
        for (uint32_t b = 0; b < 4; ++b)
            if (old_mask & (1u << b))
                pending_writers_.count[b].fetch_sub(1, std::memory_order_release);
    }
    pending_writers_.cv.notify_all();
}

bool VkDeviceContext::wait_pending_writers(const PendingWriterTarget* direct_targets, size_t direct_count,
                                           const std::vector<uint32_t>& storage_slots, uint64_t uav_seq,
                                           uint64_t aliased_seq, uint64_t unknown_seq, bool& waited_unknown) {
    if (os::process_id() != worker_pid_ || !submit_q_.worker_thread.joinable() ||
        std::this_thread::get_id() == submit_q_.worker_thread.get_id())
        return false;
    uint64_t max_direct_seq = 0;
    for (size_t i = 0; i < direct_count; ++i)
        if (direct_targets[i].img && direct_targets[i].seq > max_direct_seq)
            max_direct_seq = direct_targets[i].seq;
    const bool check_uav =
        uav_seq && !storage_slots.empty() && pending_writers_.count[0].load(std::memory_order_acquire) != 0;
    const bool check_aliased = aliased_seq && pending_writers_.count[1].load(std::memory_order_acquire) != 0;
    const bool check_unk = unknown_seq && pending_writers_.count[2].load(std::memory_order_acquire) != 0;
    const bool check_direct = max_direct_seq && pending_writers_.count[3].load(std::memory_order_acquire) != 0;
    if (!check_uav && !check_aliased && !check_unk && !check_direct)
        return false;
    auto has_blocking = [&](bool& hit_unk) -> bool {
        bool blocked = false;
        for (const PendingWriterEntry& e : pending_writers_.entries) {
            if (check_direct && (e.mask & kPendDirect) && e.seq <= max_direct_seq) {
                for (size_t i = 0; i < direct_count; ++i) {
                    if (direct_targets[i].img && direct_targets[i].seq && e.seq <= direct_targets[i].seq &&
                        std::binary_search(e.direct_imgs.begin(), e.direct_imgs.end(), direct_targets[i].img)) {
                        blocked = true;
                        break;
                    }
                }
            }
            if (check_uav && (e.mask & kPendUav) && e.seq <= uav_seq) {
                // S4: Match bounded UAV slot reads against the target image's (and overlapping aliases') storage slots
                // so First Map of image A never blocks on a parked bounded UAV writer targeting unrelated image B.
                for (const Recording::UavSlotRead& u : e.uav_reads) {
                    const uint32_t slot =
                        u.word7 ? (read_uav_word7(u.word7) & (DescriptorHeapStore::kMaxImageIndex - 1)) : u.index;
                    if (slot && std::binary_search(storage_slots.begin(), storage_slots.end(), slot)) {
                        blocked = true;
                        break;
                    }
                }
            }
            if (aliased_seq && (e.mask & kPendAliased) && e.seq <= aliased_seq)
                blocked = true;
            if (unknown_seq && (e.mask & kPendUnknown) && e.seq <= unknown_seq) {
                blocked = true;
                hit_unk = true;
            }
        }
        return blocked;
    };
    std::unique_lock<std::mutex> lock(pending_writers_.mutex);
    if (device_lost_.load(std::memory_order_acquire))
        return false;
    bool hit_unk = false;
    if (!has_blocking(hit_unk))
        return false;
    if (hit_unk)
        waited_unknown = true;
    const GuestThread::WaitScope note("parked or split image writers to post GPU serials",
                                      std::max({max_direct_seq, uav_seq, aliased_seq, unknown_seq}),
                                      diag::tl::Bucket::submit);
    pending_writers_.cv.wait(lock, [&] {
        if (device_lost_.load(std::memory_order_acquire))
            return true;
        bool u = false;
        const bool b = has_blocking(u);
        if (u)
            waited_unknown = true;
        return !b;
    });
    return true;
}

void VkDeviceContext::stamp_image_writer_frontier(Image* img, uint32_t vk_q, uint64_t vk_serial, bool propagate_alias) {
    if (!img)
        return;
    img->note_writer_q_serial(vk_q, vk_serial);
    if (propagate_alias && img->has_aliased_backing()) {
        // Every aliased consumer (`map_card_written`, `vk_detile_cpu_map.cpp`) takes
        // `max(img->last_writer_q_serial[q], pending_writers_.aliased_writer_q_serial[q])`, which monotonically
        // dominates every overlapping peer's writer serial (even after the writer Image is destroyed), so propagating
        // into every overlapping `RtPoolBacking` / `placed_intervals` peer here is strictly redundant O(K^2) work.
        if (vk_q < kMaxQueues && vk_serial)
            Image::atomic_max_u64(pending_writers_.aliased_writer_q_serial[vk_q], vk_serial);
    }
}

void VkDeviceContext::set_ts_query_hook_for_test(
    std::function<VkResult(VkDevice, VkQueryPool, uint32_t, uint32_t, uint64_t*)> fn) {
    completion_.set_ts_query_hook_for_test(std::move(fn));
}

void VkDeviceContext::set_image_reaper_pacing_for_test(size_t slice_size, uint32_t pause_us) noexcept {
    image_reaper_.set_pacing_for_test(slice_size, pause_us);
}

void VkDeviceContext::set_image_reaper_submit_yield_high_water_for_test(size_t high_water) noexcept {
    image_reaper_.set_submit_yield_high_water_for_test(high_water);
}

void VkDeviceContext::set_pre_fence_test_hook(std::function<void()> hook) {
    completion_.set_pre_fence_test_hook(std::move(hook));
}

void VkDeviceContext::wait_present_timeline_drained_for_test() {
    wait_present_timeline(present_q_submitted_.load(std::memory_order_acquire));
}

} // namespace host::gfx
