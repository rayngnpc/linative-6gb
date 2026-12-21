#include "gfx/memory/submitter.h"
#include "diag/diag.h"
#include "loader/import_registry.h"
#include "os/clock.h"
#include "os/lock.h"
#include "os/thread.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace host::gfx::memory {

void Submitter::start(VkQueue queue, VkDevice device, os::Fd card_fd, DeviceLost lost) {
    device_lost_ = std::move(lost);
    queue_ = queue;
    {
        host::os::CheckedLockGuard lk(mu_);
        submitted_queues_.clear();
        if (queue_ != VK_NULL_HANDLE)
            submitted_queues_.push_back(queue_);
        stopping_ = false;
    }
    if (card_fd != os::kNoFd && device) {
        VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &ti};
        const VkResult result =
            check_device_lost(vkCreateSemaphore(device, &si, nullptr, &card_timeline_), "card lease semaphore");
        if (result == VK_SUCCESS) {
            device_ = device;
            card_fd_ = card_fd;
        } else {
            DIAG(gpu_degraded, "type=exclusive_card_lease code=%d", int(result));
            (void)os::lock_file(card_fd, os::LockKind::exclusive, true);
        }
    }
    thread_ = std::thread([this] { loop(); });
}

void Submitter::stop() {
    if (!thread_.joinable())
        return;
    wait_idle();
    {
        host::os::CheckedLockGuard lk(mu_);
        stopping_ = true;
    }
    work_cv_.notify_one();
    thread_.join();
    if (card_timeline_) {
        vkDestroySemaphore(device_, card_timeline_, nullptr);
        card_timeline_ = VK_NULL_HANDLE;
    }
}

VkSubmitInfo2 Submitter::SubmitJob::info() const {
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = uint32_t(waits.size());
    si.pWaitSemaphoreInfos = waits.data();
    si.commandBufferInfoCount = uint32_t(cbs.size());
    si.pCommandBufferInfos = cbs.data();
    si.signalSemaphoreInfoCount = uint32_t(signals.size());
    si.pSignalSemaphoreInfos = signals.data();
    return si;
}

void Submitter::post(Job job) {
    post_on(VK_NULL_HANDLE, std::move(job));
}
void Submitter::post_on(VkQueue target, Job job) {
    enqueue(TargetedJob{target, std::move(job)});
}
void Submitter::post_submit(SubmitJob job) {
    enqueue(std::move(job));
}
void Submitter::cork(VkQueue queue) {
    if (queue == VK_NULL_HANDLE)
        return;
    host::os::CheckedLockGuard lk(mu_);
    if (stopping_ || waiters_ > 0)
        return;
    corked_queue_ = queue;
    corked_.store(true, std::memory_order_release);
}

void Submitter::uncork() {
    if (!corked_.load(std::memory_order_acquire))
        return;
    bool wake = false;
    {
        host::os::CheckedLockGuard lk(mu_);
        corked_queue_ = VK_NULL_HANDLE;
        corked_.store(false, std::memory_order_release);
        wake = sleeping_ && !jobs_.empty();
    }
    if (wake)
        work_cv_.notify_one();
}

void Submitter::post_submit_pair(SubmitJob first, SubmitJob second) {
    bool wake = false;
    {
        host::os::CheckedLockGuard lk(mu_);
        const bool same_cork = corked_queue_ != VK_NULL_HANDLE && waiters_ == 0 && first.queue == corked_queue_ &&
                               second.queue == corked_queue_;
        if (!same_cork && corked_queue_ != VK_NULL_HANDLE) {
            corked_queue_ = VK_NULL_HANDLE;
            corked_.store(false, std::memory_order_release);
        }
        jobs_.push_back(std::move(first));
        jobs_.push_back(std::move(second));
        posted_ += 2;
        wake = sleeping_ && !same_cork;
    }
    if (wake)
        work_cv_.notify_one();
}

void Submitter::enqueue(Item job) {
    bool wake = false;
    {
        host::os::CheckedLockGuard lk(mu_);
        const auto* sj = std::get_if<SubmitJob>(&job);
        const bool same_cork =
            corked_queue_ != VK_NULL_HANDLE && waiters_ == 0 && sj != nullptr && sj->queue == corked_queue_;
        if (!same_cork && corked_queue_ != VK_NULL_HANDLE) {
            corked_queue_ = VK_NULL_HANDLE;
            corked_.store(false, std::memory_order_release);
        }
        jobs_.push_back(std::move(job));
        ++posted_;
        wake = sleeping_ && !same_cork;
    }
    if (wake)
        work_cv_.notify_one();
}

void Submitter::run(const Job& job) {
    run_on(VK_NULL_HANDLE, job);
}

void Submitter::run_on(VkQueue target, const Job& job) {
    host::os::CheckedUniqueLock lk(mu_);
    if (corked_queue_ != VK_NULL_HANDLE) {
        corked_queue_ = VK_NULL_HANDLE;
        corked_.store(false, std::memory_order_release);
    }
    jobs_.push_back(TargetedJob{target, [&job](VkQueue q) { job(q); }});
    const uint64_t mine = ++posted_;
    if (sleeping_)
        work_cv_.notify_one();
    ++waiters_;
    lk.wait(done_cv_, [&]() HOST_REQUIRES(mu_) { return done_ >= mine; });
    --waiters_;
}

void Submitter::record_submitted_queue(VkQueue target) {
    host::os::CheckedLockGuard lk(mu_);
    if (std::find(submitted_queues_.begin(), submitted_queues_.end(), target) == submitted_queues_.end())
        submitted_queues_.push_back(target);
}

size_t Submitter::tracked_queue_count() const {
    host::os::CheckedLockGuard lk(mu_);
    return submitted_queues_.size();
}

void Submitter::wait_idle() {
    if (!thread_.joinable())
        return; // never started: nothing was posted
    run([this](VkQueue) {
        std::vector<VkQueue> queues;
        {
            host::os::CheckedLockGuard lk(mu_);
            queues = submitted_queues_;
        }
        for (VkQueue q : queues) {
            if (q != VK_NULL_HANDLE)
                check_device_lost(vkQueueWaitIdle(q), "vkQueueWaitIdle");
        }
    });
}

double Submitter::cpu_ms() {
    if (!thread_.joinable())
        return 0.0;
    bool ok = false;
    const uint32_t tid = tid_.load(std::memory_order_acquire);
    const uint64_t ns = tid ? os::thread_cpu_ns_of(tid, &ok) : 0;
    return ok ? static_cast<double>(ns) / 1e6 : 0.0;
}

void Submitter::take_card() {
    if (card_fd_ == os::kNoFd || card_held_)
        return;
    if (os::lock_file(card_fd_, os::LockKind::exclusive, false) != os::LockResult::held) {
        const auto t0 = std::chrono::steady_clock::now();
        (void)os::lock_file(card_fd_, os::LockKind::exclusive, true);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (s >= 5)
            DIAG(gfx_card_lock, "why=waited waited_s=%.0f", s);
    }
    card_held_ = true;
}

bool Submitter::card_work_done() {
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &card_timeline_;
    wi.pValues = &card_value_;
    return check_device_lost(vkWaitSemaphores(device_, &wi, 2'000'000ull), "card lease wait") != VK_TIMEOUT;
}

void Submitter::loop() {
    os::set_current_thread_name("vk_submitter");
    diag::set_thread_name("vk_submitter");
    // Elevate slightly above normal (Windows ABOVE_NORMAL / Linux nice -5; strictly below audio MMCSS/HIGHEST)
    // so vkQueueSubmit2 isn't preempted by normal/background workers on 8c/16t CPUs.
    (void)os::set_thread_nice(os::thread_id(), -5);
    tid_.store(os::thread_id(), std::memory_order_release);
    std::vector<SubmitJob> batch;
    std::vector<VkSubmitInfo2> infos;
    std::vector<VkLatencySubmissionPresentIdNV> ll_subs;
    std::vector<uint64_t> ll_end_ids;
    std::vector<VkQueue> local_queues;
    if (queue_ != VK_NULL_HANDLE)
        local_queues.push_back(queue_);
    auto note_queue_seen = [&](VkQueue target) {
        if (std::find(local_queues.begin(), local_queues.end(), target) != local_queues.end())
            return;
        local_queues.push_back(target);
        record_submitted_queue(target);
    };
    host::os::CheckedUniqueLock lk(mu_);
    auto should_hold_cork = [&]() HOST_REQUIRES(mu_) noexcept -> bool {
        if (corked_queue_ == VK_NULL_HANDLE || stopping_ || waiters_ > 0 || jobs_.empty())
            return false;
        const auto* front_sj = std::get_if<SubmitJob>(&jobs_.front());
        const auto* back_sj = std::get_if<SubmitJob>(&jobs_.back());
        return front_sj != nullptr && back_sj != nullptr && front_sj->queue == corked_queue_ &&
               back_sj->queue == corked_queue_;
    };
    for (;;) {
        if (jobs_.empty() || should_hold_cork()) {
            if (jobs_.empty() &&
                card_held_) { // give the card back once our work on it is done, unless a job comes first
                lk.unlock();
                const bool done = card_work_done();
                lk.lock();
                if (!jobs_.empty() || !done)
                    continue;
                os::unlock_file(card_fd_);
                card_held_ = false;
            }
            if (jobs_.empty() && stopping_)
                return;
            sleeping_ = true;
            lk.wait(work_cv_, [&]() HOST_REQUIRES(mu_) {
                return (!jobs_.empty() && !should_hold_cork()) || (jobs_.empty() && stopping_);
            });
            sleeping_ = false;
            continue;
        }
        Item first = std::move(jobs_.front());
        jobs_.pop_front();
        if (auto* submit = std::get_if<SubmitJob>(&first)) {
            batch.push_back(std::move(*submit));
            while (!jobs_.empty()) {
                auto* next = std::get_if<SubmitJob>(&jobs_.front());
                if (!next || next->queue != batch.front().queue)
                    break;
                batch.push_back(std::move(*next));
                jobs_.pop_front();
            }
        }
        const size_t count = batch.empty() ? 1 : batch.size();
        lk.unlock();
        take_card();
        if (batch.empty()) {
            TargetedJob& tj = std::get<TargetedJob>(first);
            const VkQueue target_queue = (tj.queue != VK_NULL_HANDLE) ? tj.queue : queue_;
            if (__builtin_expect(target_queue != queue_ && target_queue != VK_NULL_HANDLE, 0)) {
                if (card_fd_ != os::kNoFd) {
                    DIAG_STOP(gpu_stop, host::kUnimplementedExitCode,
                              "component=memory type=secondary_queue_with_card_lease queue=%p",
                              static_cast<void*>(target_queue));
                }
                note_queue_seen(target_queue);
            }
            tj.fn(target_queue);
        } else {
            TL_ZONE_B(submit, "vkQueueSubmit2", submit);
            const uint64_t post_tsc = diag::tl::now();
            ll_subs.resize(batch.size());
            ll_end_ids.assign(batch.size(), 0);
            uint64_t shared_marked_id = 0;
            for (size_t i = 0; i < batch.size(); ++i) {
                const auto& submit = batch[i];
                infos.push_back(submit.info());
                if (submit.hook.begin)
                    ll_end_ids[i] = submit.hook.begin(submit.hook.ctx, submit.hook.pre_id, submit.hook.mark_submit,
                                                      shared_marked_id, ll_subs[i], infos.back().pNext);
                if (submit.post_tsc)
                    submit.post_tsc->store(post_tsc, std::memory_order_release);
                if (submit.flow)
                    TL_FLOW_IN(submit, "submission", submit.flow);
            }
            const VkQueue target_queue = batch.front().queue;
            if (__builtin_expect(target_queue != queue_ && target_queue != VK_NULL_HANDLE, 0)) {
                if (card_fd_ != os::kNoFd) {
                    DIAG_STOP(gpu_stop, host::kUnimplementedExitCode,
                              "component=memory type=secondary_queue_with_card_lease queue=%p",
                              static_cast<void*>(target_queue));
                }
                note_queue_seen(target_queue);
            }
            if (busy_begin_)
                busy_begin_(busy_ctx_);
            const VkResult result = vkQueueSubmit2(target_queue, uint32_t(count), infos.data(), VK_NULL_HANDLE);
            if (busy_end_)
                busy_end_(busy_ctx_);
            if (count > 1)
                ++merged_calls_;
            else
                ++single_calls_[static_cast<unsigned>(batch.front().site)];
            for (size_t i = 0; i < batch.size(); ++i) {
                auto& submit = batch[i];
                if (submit.hook.end && ll_end_ids[i])
                    submit.hook.end(submit.hook.ctx, ll_end_ids[i]);
                if (submit.on_done)
                    submit.on_done(result);
                if (submit.flow)
                    TL_FLOW_OUT(submit, "submission", submit.flow);
            }
            batch.clear();
            infos.clear();
        }
        if (card_fd_ != os::kNoFd) { // an empty batch: its signal follows every command submitted before it
            VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            const uint64_t value = card_value_ + 1;
            ts.signalSemaphoreValueCount = 1;
            ts.pSignalSemaphoreValues = &value;
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
            si.signalSemaphoreCount = 1;
            si.pSignalSemaphores = &card_timeline_;
            if (check_device_lost(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "card lease submit") == VK_SUCCESS)
                card_value_ = value;
        }
        first = TargetedJob{}; // what it captured goes before the job counts as done
        lk.lock();
        done_ += count;
        if (waiters_)
            done_cv_.notify_all();
    }
}

} // namespace host::gfx::memory
