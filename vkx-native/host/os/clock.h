// Clocks: monotonic time, the CPU's time-stamp counter rate, and CPU time used.
#pragma once

#include <atomic>
#include <cstdint>

namespace host::os {

// Monotonic nanoseconds (Linux CLOCK_MONOTONIC; Windows QueryPerformanceCounter).
uint64_t mono_ns();
// Monotonic nanoseconds never slewed by time synchronisation (Linux CLOCK_MONOTONIC_RAW; Windows
// QueryPerformanceCounter, which is never slewed).
uint64_t mono_raw_ns();
// Converts between raw QueryPerformanceCounter ticks (e.g. VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR) and
// mono_ns()'s nanosecond scale. On non-Windows platforms, both are identity.
uint64_t qpc_ticks_to_mono_ns(uint64_t ticks);
uint64_t mono_ns_to_qpc_ticks(uint64_t mono_ns);
// Sleeps at least `ns` nanoseconds.
void sleep_ns(uint64_t ns);
// Sleeps until mono_ns() reaches `deadline_ns` (high-resolution timer on Windows; TIMER_ABSTIME on Linux).
void sleep_until_ns(uint64_t deadline_ns);

struct WallTime {
    int64_t sec = 0;  // seconds since 1970-01-01 UTC
    int32_t nsec = 0; // [0, 999'999'999]
};
WallTime wall_time_utc();
// Local timezone offset from UTC in seconds (positive east of UTC, negative west of UTC, including DST).
int64_t local_utc_offset_seconds();

// Time-stamp counter ticks per second, computed once: the OS's own factor where it gives one (Linux's perf_event
// page, the conversion CLOCK_MONOTONIC_RAW itself uses), else 50 ms measured against mono_raw_ns.
uint64_t tsc_hz();

// CPU time the calling thread has used, in nanoseconds.
uint64_t thread_cpu_ns();
// CPU time the thread with OS thread id `tid` (thread_id(), os/thread.h) has used; *ok false when it cannot be read
// (the thread has exited).
uint64_t thread_cpu_ns_of(uint32_t tid, bool* ok);
// CPU time the whole process has used, in nanoseconds.
uint64_t process_cpu_ns();

// The OS's own time-stamp counter rate, or 0 when it gives none (Windows publishes none).
uint64_t tsc_hz_from_os();

// High-resolution interruptible sleep for audio/frame pacing loops:
//   - Linux: futex wait with nanosecond hrtimer precision.
//   - Windows: reusable high-resolution waitable timer + auto-reset event (avoids the 15.6 ms system tick that
//     std::condition_variable::wait_for quantizes to).
// wake() sets an auto-reset signal so a wake before wait_until_ns() is not lost; callers recheck their predicate.
class WakeableTimer {
  public:
    WakeableTimer() noexcept;
    ~WakeableTimer() noexcept;
    WakeableTimer(const WakeableTimer&) = delete;
    WakeableTimer& operator=(const WakeableTimer&) = delete;

    void wake() noexcept;
    void wait_until_ns(uint64_t deadline_mono_ns) noexcept;

  private:
#ifdef _WIN32
    void* handles_[2]{};
#else
    std::atomic<uint32_t> pending_{0};
#endif
};

} // namespace host::os
