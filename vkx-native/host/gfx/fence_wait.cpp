#include "gfx/fence_wait.h"

#include "diag/diag.h"
#include "diag/timeline.h"
#include "os/clock.h"
#include "os/wait.h"
#include "threads/guest_thread.h"

namespace host::gfx {

uint64_t FenceWakeTable::publish_deferred(std::atomic<uint64_t>* word, uint64_t value) noexcept {
    if (!word)
        return 0;
    word->store(value, std::memory_order_seq_cst);
    const size_t idx = slot_index(word);
    Slot& s = slots_[idx];
    s.epoch.fetch_add(1, std::memory_order_seq_cst);
    if (s.waiters.load(std::memory_order_seq_cst) != 0)
        return uint64_t(1) << idx;
    return 0;
}

void FenceWakeTable::flush_wakes(uint64_t wake_mask) noexcept {
    while (wake_mask != 0) {
        const unsigned idx = static_cast<unsigned>(__builtin_ctzll(wake_mask));
        wake_mask &= wake_mask - 1;
        os::wake_all(slots_[idx].epoch);
    }
}

void FenceWakeTable::publish_and_wake(std::atomic<uint64_t>* word, uint64_t value) noexcept {
    flush_wakes(publish_deferred(word, value));
}

void FenceWakeTable::wake(const std::atomic<uint64_t>* word) noexcept {
    if (!word)
        return;
    Slot& s = slot_for(word);
    s.epoch.fetch_add(1, std::memory_order_seq_cst);
    if (s.waiters.load(std::memory_order_seq_cst) != 0)
        os::wake_all(s.epoch);
}

void FenceWakeTable::wake_all_slots() noexcept {
    for (Slot& s : slots_) {
        s.epoch.fetch_add(1, std::memory_order_seq_cst);
        if (s.waiters.load(std::memory_order_seq_cst) != 0)
            os::wake_all(s.epoch);
    }
}

FenceWaitOutcome FenceWakeTable::wait_reached(const std::atomic<uint64_t>* word, uint64_t target, uint64_t timeout_ns,
                                              decltype(&os::wait_u32_until) wait) noexcept {
    if (!word)
        return FenceWaitOutcome::already_reached;

    const uint64_t first = word->load(std::memory_order_seq_cst);
    if (fence_value_reached(first, target))
        return FenceWaitOutcome::already_reached;

    waits_.fetch_add(1, std::memory_order_relaxed);
    const GuestThread::WaitScope note("a GPU fence value (blocking wait)", target, diag::tl::Bucket::wait_gpu);
    const uint64_t deadline_ns = timeout_ns ? (os::mono_ns() + timeout_ns) : 0ull;
    Slot& s = slot_for(word);
    for (;;) {
        const uint32_t ep = s.epoch.load(std::memory_order_acquire);
        s.waiters.fetch_add(1, std::memory_order_seq_cst);
        const uint64_t cur = word->load(std::memory_order_seq_cst);
        if (fence_value_reached(cur, target)) {
            s.waiters.fetch_sub(1, std::memory_order_release);
            wakes_.fetch_add(1, std::memory_order_relaxed);
            return FenceWaitOutcome::woken;
        }
        os::WaitResult wr = os::WaitResult::woken;
        {
            // Safe exit park point (matches Sleep(1)): no host lock is held while parked in the kernel wait, so
            // host::end_process() / stop_others_for_exit() can stop this thread immediately for DLL_PROCESS_DETACH.
            const GuestThread::ExitParkPoint park;
            wr = wait(s.epoch, ep, deadline_ns);
        }
        s.waiters.fetch_sub(1, std::memory_order_release);
        const uint64_t after = word->load(std::memory_order_seq_cst);
        const bool timed_out_wait = (deadline_ns != 0 && wr == os::WaitResult::timed_out);
        if (fence_value_reached(after, target)) {
            if (timed_out_wait) {
                const uint64_t missed = missed_wakes_.fetch_add(1, std::memory_order_relaxed) + 1;
                if (missed <= 8 || (missed & 63u) == 0) {
                    DIAG(gfx_fence_wake_missed, "word=0x%llx target=0x%llx observed=0x%llx timeout_us=%llu missed=%llu",
                         static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(word)),
                         static_cast<unsigned long long>(target), static_cast<unsigned long long>(after),
                         static_cast<unsigned long long>(timeout_ns / 1000ull),
                         static_cast<unsigned long long>(missed));
                }
                return FenceWaitOutcome::woken_by_timeout;
            }
            wakes_.fetch_add(1, std::memory_order_relaxed);
            return FenceWaitOutcome::woken;
        }
        if (timed_out_wait || (deadline_ns != 0 && os::mono_ns() >= deadline_ns)) {
            timeouts_.fetch_add(1, std::memory_order_relaxed);
            return FenceWaitOutcome::timed_out;
        }
    }
}

FenceWaitStats FenceWakeTable::stats() const noexcept {
    return {waits_.load(std::memory_order_relaxed), wakes_.load(std::memory_order_relaxed),
            missed_wakes_.load(std::memory_order_relaxed), timeouts_.load(std::memory_order_relaxed)};
}

uint32_t FenceWakeTable::waiters_for(const std::atomic<uint64_t>* word) const noexcept {
    if (!word)
        return 0;
    return slot_for(word).waiters.load(std::memory_order_acquire);
}

FenceWakeTable& fence_wake_table() noexcept {
    static FenceWakeTable table;
    return table;
}

} // namespace host::gfx
