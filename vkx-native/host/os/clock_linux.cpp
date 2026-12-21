#include "os/clock.h"
#include "os/wait.h"

#include <cerrno>
#include <ctime>
#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace host::os {

namespace {
uint64_t clock_ns(clockid_t id, bool* ok = nullptr) {
    timespec ts{};
    const int rc = clock_gettime(id, &ts);
    if (ok)
        *ok = rc == 0;
    return rc == 0 ? uint64_t(ts.tv_sec) * 1'000'000'000ull + uint64_t(ts.tv_nsec) : 0;
}
} // namespace

uint64_t qpc_ticks_to_mono_ns(uint64_t ticks) {
    return ticks;
}

uint64_t mono_ns_to_qpc_ticks(uint64_t mono_ns) {
    return mono_ns;
}

uint64_t mono_ns() {
    return clock_ns(CLOCK_MONOTONIC);
}

uint64_t mono_raw_ns() {
    return clock_ns(CLOCK_MONOTONIC_RAW);
}

void sleep_ns(uint64_t ns) {
    timespec req{time_t(ns / 1'000'000'000ull), long(ns % 1'000'000'000ull)};
    while (nanosleep(&req, &req) == -1) {
    }
}

void sleep_until_ns(uint64_t deadline_ns) {
    timespec abs_ts{time_t(deadline_ns / 1'000'000'000ull), long(deadline_ns % 1'000'000'000ull)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &abs_ts, nullptr) == EINTR) {
    }
}

WallTime wall_time_utc() {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return {static_cast<int64_t>(ts.tv_sec), static_cast<int32_t>(ts.tv_nsec)};
}

int64_t local_utc_offset_seconds() {
    const time_t now = ::time(nullptr);
    struct tm local_tm{};
    ::localtime_r(&now, &local_tm);
    return static_cast<int64_t>(local_tm.tm_gmtoff);
}

uint64_t thread_cpu_ns() {
    return clock_ns(CLOCK_THREAD_CPUTIME_ID);
}

uint64_t thread_cpu_ns_of(uint32_t tid, bool* ok) {
    // The thread's CPU clock by kernel tid (what pthread_getcpuclockid gives for a live pthread; by tid, a thread that
    // has exited reads as an error instead of touching a freed pthread_t): CPUCLOCK_PERTHREAD | CPUCLOCK_SCHED.
    return clock_ns(clockid_t((~unsigned(tid) << 3) | 6u), ok);
}

uint64_t process_cpu_ns() {
    return clock_ns(CLOCK_PROCESS_CPUTIME_ID);
}

// The kernel's own TSC-to-nanoseconds factor (the conversion CLOCK_MONOTONIC_RAW uses), read from a perf_event page.
// Measured on the RTX 5080 machine: within 0.3 ppm of a 2 s reference, where a 10 ms calibration was off by -14 to
// -96 ppm.
uint64_t tsc_hz_from_os() {
    perf_event_attr attr{};
    attr.type = PERF_TYPE_SOFTWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_SW_DUMMY;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    const int fd = int(syscall(SYS_perf_event_open, &attr, 0, -1, -1, PERF_FLAG_FD_CLOEXEC));
    if (fd < 0)
        return 0;
    const long page = sysconf(_SC_PAGESIZE);
    void* p = mmap(nullptr, size_t(page), PROT_READ, MAP_SHARED, fd, 0);
    uint64_t hz = 0;
    if (p != MAP_FAILED) {
        const auto* pg = static_cast<const perf_event_mmap_page*>(p);
        if (pg->cap_user_time && pg->time_mult != 0) {
            const long double v = 1e9L * static_cast<long double>(1ULL << pg->time_shift) / (long double)pg->time_mult;
            hz = uint64_t(v + 0.5L);
        }
        munmap(p, size_t(page));
    }
    close(fd);
    return hz;
}

WakeableTimer::WakeableTimer() noexcept = default;
WakeableTimer::~WakeableTimer() noexcept = default;

void WakeableTimer::wake() noexcept {
    pending_.store(1, std::memory_order_release);
    wake_all(pending_);
}

void WakeableTimer::wait_until_ns(uint64_t deadline_mono_ns) noexcept {
    if (pending_.exchange(0, std::memory_order_acq_rel) != 0)
        return;
    const uint64_t now = mono_ns();
    if (now >= deadline_mono_ns)
        return;
    wait_u32(pending_, 0, deadline_mono_ns - now);
    pending_.exchange(0, std::memory_order_acq_rel);
}

} // namespace host::os
