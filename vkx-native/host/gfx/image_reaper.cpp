#include "gfx/image_reaper.h"

#include <algorithm>
#include <chrono>

#include "diag/diag.h"
#include "diag/timeline.h"
#include "gfx/vk_backend.h"
#include "os/thread.h"

namespace host::gfx {

namespace {
// Set while executing inside ImageReaper::loop() so re-entrant post_* calls (from to_release_ or twin destruction)
// run inline on the reaper thread before the current batch advances done_, keeping flush() exact.
thread_local const ImageReaper* g_current_reaper = nullptr;
} // namespace

void ImageReaper::start() {
    os::CheckedLockGuard lock(mutex_);
    if (running_)
        return;
    running_ = true;
    pid_.store(os::process_id(), std::memory_order_release);
    thread_ = std::thread([this] { loop(); });
}

void ImageReaper::stop() {
    if (!runs_here())
        return;
    {
        os::CheckedLockGuard lock(mutex_);
        if (!running_)
            return;
        running_ = false;
    }
    work_cv_.notify_one();
    thread_.join();
    pid_.store(0, std::memory_order_release);
}

// A forked child inherits the queue and the mutex (possibly locked) but not the thread: it never touches them.
bool ImageReaper::runs_here() const noexcept {
    const uint32_t pid = pid_.load(std::memory_order_acquire);
    return pid != 0 && pid == os::process_id();
}

bool ImageReaper::post_destroy(Image* img) {
    if (__builtin_expect(img != nullptr && !img->is_live_magic(), 0))
        stop_loudly("ImageReaper::post_destroy received non-live Image* (use-after-free or double-destroy)", 0);
    if (!runs_here() || g_current_reaper == this)
        return false;
    {
        os::CheckedLockGuard lock(mutex_);
        if (!running_)
            return false;
        to_destroy_.push_back(img);
        ++posted_;
    }
    work_cv_.notify_one();
    return true;
}

bool ImageReaper::post_destroy(std::vector<Image*>& imgs) {
    if (imgs.empty())
        return true;
    for (const Image* img : imgs)
        if (__builtin_expect(img != nullptr && !img->is_live_magic(), 0))
            stop_loudly("ImageReaper::post_destroy(batch) received non-live Image* (use-after-free or double-destroy)",
                        0);
    if (!runs_here() || g_current_reaper == this)
        return false;
    {
        os::CheckedLockGuard lock(mutex_);
        if (!running_)
            return false;
        to_destroy_.insert(to_destroy_.end(), imgs.begin(), imgs.end());
        ++posted_;
    }
    work_cv_.notify_one();
    imgs.clear();
    return true;
}

bool ImageReaper::post_release(std::vector<Image*>& imgs) {
    if (imgs.empty())
        return true;
    for (const Image* img : imgs)
        if (__builtin_expect(img != nullptr && !img->is_live_magic(), 0))
            stop_loudly("ImageReaper::post_release received non-live Image* (use-after-free or double-destroy)", 0);
    if (!runs_here() || g_current_reaper == this)
        return false;
    {
        os::CheckedLockGuard lock(mutex_);
        if (!running_)
            return false;
        to_release_.insert(to_release_.end(), imgs.begin(), imgs.end());
        ++posted_;
    }
    work_cv_.notify_one();
    imgs.clear();
    return true;
}

void ImageReaper::begin_submit_critical() noexcept {
    submit_busy_.fetch_add(1, std::memory_order_acq_rel);
}

void ImageReaper::end_submit_critical() noexcept {
    // Dekker pair with loop(): decrement submit_busy_ (seq_cst) before loading submit_yield_waiting_ (seq_cst).
    // When the reaper is not parked in a yield, this stays completely lock-free.
    if (submit_busy_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
        if (__builtin_expect(submit_yield_waiting_.load(std::memory_order_seq_cst), 0)) {
            if (!runs_here())
                return;
            {
                os::CheckedLockGuard lock(mutex_);
            }
            work_cv_.notify_one();
        }
    }
}

void ImageReaper::flush() {
    if (!runs_here() || g_current_reaper == this || std::this_thread::get_id() == thread_.get_id())
        return;
    os::CheckedUniqueLock lock(mutex_);
    const uint64_t target = posted_;
    if (done_ >= target)
        return;
    ++flush_waiters_;
    work_cv_.notify_one();
    lock.wait(done_cv_, [&]() HOST_REQUIRES(mutex_) { return done_ >= target; });
    --flush_waiters_;
}

void ImageReaper::loop() {
    struct CurrentReaperScope {
        const ImageReaper* prev;
        explicit CurrentReaperScope(const ImageReaper* self) noexcept : prev(g_current_reaper) {
            g_current_reaper = self;
        }
        ~CurrentReaperScope() noexcept { g_current_reaper = prev; }
    } reaper_scope(this);
    diag::set_thread_name("gfx_reaper"); // events, the timeline and the CPU profiler name it
    (void)os::set_thread_nice(os::thread_id(),
                              10);        // background priority so destruction never preempts active submission
    std::vector<Image*> destroy, release; // the reaper's own, keeping their capacity between batches
    size_t slice_work = 0;
    os::CheckedUniqueLock lock(mutex_);
    for (;;) {
        if (to_destroy_.empty() && to_release_.empty()) {
            slice_work = 0;
            lock.wait(work_cv_, [&]() HOST_REQUIRES(mutex_) {
                return !running_ || !to_destroy_.empty() || !to_release_.empty();
            });
            if (to_destroy_.empty() && to_release_.empty())
                return; // stopped with nothing left
        }
        destroy.swap(to_destroy_);
        release.swap(to_release_);
        const uint64_t taken = posted_;
        size_t rel_pos = 0;
        size_t des_pos = 0;
        auto pending_count_locked = [&]() HOST_REQUIRES(mutex_) noexcept -> size_t {
            return (release.size() - rel_pos) + (destroy.size() - des_pos) + to_release_.size() + to_destroy_.size();
        };
        auto should_yield_to_submit_locked = [&]() HOST_REQUIRES(mutex_) noexcept -> bool {
            if (!running_ || flush_waiters_ > 0)
                return false;
            if (submit_busy_.load(std::memory_order_seq_cst) == 0)
                return false;
            const size_t hw = submit_yield_high_water_.load(std::memory_order_relaxed);
            if (hw > 0 && pending_count_locked() >= hw)
                return false;
            return true;
        };
        while (rel_pos < release.size() || des_pos < destroy.size()) {
            if (should_yield_to_submit_locked()) {
                // Publish waiting=true (seq_cst) BEFORE re-checking submit_busy_ (seq_cst) under mutex_ so a
                // concurrent end_submit_critical() cannot miss our wait.
                submit_yield_waiting_.store(true, std::memory_order_seq_cst);
                if (should_yield_to_submit_locked()) {
                    slice_work = 0;
                    submit_yields_.fetch_add(1, std::memory_order_relaxed);
                    lock.wait(work_cv_, [&]() HOST_REQUIRES(mutex_) { return !should_yield_to_submit_locked(); });
                }
                submit_yield_waiting_.store(false, std::memory_order_relaxed);
            }
            const size_t slice_cap = slice_size_.load(std::memory_order_relaxed);
            const uint32_t pause_us = slice_pause_us_.load(std::memory_order_relaxed);
            const size_t hw = submit_yield_high_water_.load(std::memory_order_relaxed);
            const bool urgent_flush = !running_ || flush_waiters_ > 0;
            const bool over_high_water = hw > 0 && pending_count_locked() >= hw;
            const bool allow_mid_slice_yield = !urgent_flush && !over_high_water;
            const bool unpaced = urgent_flush || slice_cap == 0 || pause_us == 0;
            const size_t budget = unpaced ? SIZE_MAX : (slice_work < slice_cap ? slice_cap - slice_work : 1u);
            const size_t rel_take = std::min(release.size() - rel_pos, budget);
            const size_t des_take = std::min(destroy.size() - des_pos, budget - rel_take);
            lock.unlock();
            size_t rel_done = 0;
            size_t des_done = 0;
            bool preempted = false;
            const auto slice_t0 = std::chrono::steady_clock::now();
            {
                TL_ZONE(submit, "reap");
                for (; rel_done < rel_take; ++rel_done) {
                    if (allow_mid_slice_yield && rel_done > 0 && submit_busy_.load(std::memory_order_acquire) != 0) {
                        preempted = true;
                        break;
                    }
                    release[rel_pos + rel_done]->release();
                }
                if (!preempted) {
                    for (; des_done < des_take; ++des_done) {
                        if (allow_mid_slice_yield && (rel_done > 0 || des_done > 0) &&
                            submit_busy_.load(std::memory_order_acquire) != 0) {
                            preempted = true;
                            break;
                        }
                        delete destroy[des_pos + des_done];
                    }
                }
            }
            const uint64_t slice_total = uint64_t(rel_done + des_done);
            if (slice_total > 0) {
                const uint64_t slice_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - slice_t0)
                        .count());
                uint64_t prev_c = max_slice_count_.load(std::memory_order_relaxed);
                while (slice_total > prev_c &&
                       !max_slice_count_.compare_exchange_weak(prev_c, slice_total, std::memory_order_relaxed)) {
                }
                uint64_t prev_ns = max_slice_ns_.load(std::memory_order_relaxed);
                while (slice_ns > prev_ns &&
                       !max_slice_ns_.compare_exchange_weak(prev_ns, slice_ns, std::memory_order_relaxed)) {
                }
            }
            if (preempted)
                submit_mid_slice_preempts_.fetch_add(1, std::memory_order_relaxed);
            if (des_done)
                destroyed_.fetch_add(des_done, std::memory_order_relaxed);
            rel_pos += rel_done;
            des_pos += des_done;
            slice_work += rel_done + des_done;
            lock.lock();
            if (!preempted && !should_yield_to_submit_locked()) {
                const bool more_local = rel_pos < release.size() || des_pos < destroy.size();
                const bool more_queued = !to_destroy_.empty() || !to_release_.empty();
                const size_t cur_cap = slice_size_.load(std::memory_order_relaxed);
                const uint32_t cur_pause = slice_pause_us_.load(std::memory_order_relaxed);
                if ((more_local || more_queued) && running_ && flush_waiters_ == 0 && cur_cap > 0 && cur_pause > 0 &&
                    slice_work >= cur_cap) {
                    slice_work = 0;
                    pacing_pauses_.fetch_add(1, std::memory_order_relaxed);
                    lock.wait_for(work_cv_, std::chrono::microseconds(cur_pause),
                                  [&]() HOST_REQUIRES(mutex_) { return !running_ || flush_waiters_ > 0; });
                }
            }
        }
        destroy.clear();
        release.clear();
        done_ = taken;
        done_cv_.notify_all();
    }
}

} // namespace host::gfx
