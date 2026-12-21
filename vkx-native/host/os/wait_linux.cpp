#include "os/wait.h"

#include <cerrno>
#include <ctime>
#include <linux/futex.h>
#include <linux/membarrier.h>
#include <mutex>
#include <sys/syscall.h>
#include <unistd.h>

#if !defined(SYS_futex_waitv) && defined(__x86_64__)
#define SYS_futex_waitv 449
#endif

namespace host::os {

namespace {
uint32_t* address(const std::atomic<uint32_t>& word) {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));
    return reinterpret_cast<uint32_t*>(const_cast<std::atomic<uint32_t>*>(&word));
}
} // namespace

void wait_u32(const std::atomic<uint32_t>& word, uint32_t expected, uint64_t timeout_ns) {
    timespec ts{time_t(timeout_ns / 1'000'000'000ull), long(timeout_ns % 1'000'000'000ull)};
    syscall(SYS_futex, address(word), FUTEX_WAIT_PRIVATE, expected, timeout_ns ? &ts : nullptr, nullptr, 0);
}

void wake_one(const std::atomic<uint32_t>& word) {
    syscall(SYS_futex, address(word), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}

void wake_all(const std::atomic<uint32_t>& word) {
    syscall(SYS_futex, address(word), FUTEX_WAKE_PRIVATE, 0x7fffffff, nullptr, nullptr, 0);
}

void wake_n(const std::atomic<uint32_t>& word, int count) {
    if (count <= 0)
        return;
    syscall(SYS_futex, address(word), FUTEX_WAKE_PRIVATE, count, nullptr, nullptr, 0);
}

WaitResult wait_u32_until(const std::atomic<uint32_t>& word, uint32_t expected, uint64_t deadline_ns) {
    if (deadline_ns == 0) {
        syscall(SYS_futex, address(word), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
        return WaitResult::woken;
    }
    timespec abs_ts{time_t(deadline_ns / 1'000'000'000ull), long(deadline_ns % 1'000'000'000ull)};
    const long rc = syscall(SYS_futex, address(word), FUTEX_WAIT_BITSET_PRIVATE, expected, &abs_ts, nullptr,
                            FUTEX_BITSET_MATCH_ANY);
    return (rc == -1 && errno == ETIMEDOUT) ? WaitResult::timed_out : WaitResult::woken;
}

bool wait_any_u32_supported() noexcept {
    static const bool supported = []() noexcept {
#if defined(SYS_futex_waitv) && defined(FUTEX_32)
        uint32_t probe_word = 1U;
        struct futex_waitv w{};
        w.val = 0U;
        w.uaddr = reinterpret_cast<uintptr_t>(&probe_word);
        w.flags = FUTEX_32 | FUTEX_PRIVATE_FLAG;
        w.__reserved = 0U;
        const long rc = syscall(SYS_futex_waitv, &w, 1U, 0U, nullptr, 0);
        return rc == -1 && errno == EAGAIN;
#else
        return false;
#endif
    }();
    return supported;
}

WaitAnyResult wait_any_u32(const std::atomic<uint32_t>* const* words, const uint32_t* expected, uint32_t count,
                           uint64_t deadline_ns) {
#if defined(SYS_futex_waitv) && defined(FUTEX_32)
    constexpr uint32_t kMax = 64;
    if (count == 0 || count > kMax)
        return WaitAnyResult::unsupported;
    struct futex_waitv waiters[kMax];
    for (uint32_t i = 0; i < count; ++i) {
        waiters[i].val = expected[i];
        waiters[i].uaddr = reinterpret_cast<uintptr_t>(address(*words[i]));
        waiters[i].flags = FUTEX_32 | FUTEX_PRIVATE_FLAG;
        waiters[i].__reserved = 0U;
    }
    timespec abs_ts{};
    const bool infinite = (deadline_ns == 0);
    if (!infinite) {
        abs_ts.tv_sec = time_t(deadline_ns / 1'000'000'000ull);
        abs_ts.tv_nsec = long(deadline_ns % 1'000'000'000ull);
    }
    const long rc =
        syscall(SYS_futex_waitv, waiters, count, 0U, infinite ? nullptr : &abs_ts, infinite ? 0 : CLOCK_MONOTONIC);
    if (rc < 0) {
        if (errno == ETIMEDOUT)
            return WaitAnyResult::timed_out;
        if (errno == ENOSYS || errno == EPERM)
            return WaitAnyResult::unsupported;
    }
    return WaitAnyResult::woken;
#else
    (void)words;
    (void)expected;
    (void)count;
    (void)deadline_ns;
    return WaitAnyResult::unsupported;
#endif
}

void flush_process_write_buffers() {
    static std::once_flag reg_once;
    static int membarrier_cmd = 0;
    std::call_once(reg_once, []() {
        const long cmds = syscall(SYS_membarrier, MEMBARRIER_CMD_QUERY, 0);
        if (cmds > 0 && (cmds & MEMBARRIER_CMD_PRIVATE_EXPEDITED) &&
            syscall(SYS_membarrier, MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, 0) == 0) {
            membarrier_cmd = MEMBARRIER_CMD_PRIVATE_EXPEDITED;
        } else if (cmds > 0 && (cmds & MEMBARRIER_CMD_GLOBAL)) {
            membarrier_cmd = MEMBARRIER_CMD_GLOBAL;
        }
    });
    if (membarrier_cmd != 0 && syscall(SYS_membarrier, membarrier_cmd, 0) == 0) {
        return;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

} // namespace host::os
