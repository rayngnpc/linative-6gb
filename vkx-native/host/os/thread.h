// Threads and the process as the OS sees them.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>
#if !defined(_WIN32)
#include <sched.h>
#endif

namespace host::os {

// The calling thread's OS thread id (Linux gettid; Windows GetCurrentThreadId).
uint32_t thread_id();
// The calling thread's OS name into `out` (NUL-terminated; empty when it has none).
void thread_name(char* out, size_t size);
// The process's id.
uint32_t process_id();
// Whether this process's thread `tid` is blocked in the kernel (asleep on a lock, an event or I/O) right now: what
// tests wait for before they time a contended path.
bool thread_is_waiting(uint32_t tid);
// Context switches for thread `tid` (Linux voluntary_ctxt_switches; Windows SYSTEM_THREAD_INFORMATION.ContextSwitches).
// Returns -1 when unavailable.
int64_t thread_voluntary_switches(uint32_t tid) noexcept;
// Process-wide voluntary context switches so far (Linux getrusage ru_nvcsw; Windows 0 when unavailable).
int64_t process_voluntary_switches() noexcept;

// Starts `fn(arg)` on a new detached thread that takes no signals (Linux: every signal blocked, so the host's
// signals reach only the guest and host threads that expect them). 0, or the OS's error code when it refuses.
int start_detached_thread(void (*fn)(void*), void* arg);

// A thread this process starts and later joins. A plain handle rather than a std::thread: a forked child that inherits
// the owner drops it without joining (a joinable std::thread would end the child), and Linux keeps the signal mask of
// the starting thread as pthread_create does.
struct JoinableThread {
    uintptr_t handle = 0; // pthread_t (Linux) or HANDLE (Windows); 0 when no thread
    explicit operator bool() const noexcept { return handle != 0; }
};
// Starts `fn(arg)` into `out` (optional `stack_bytes` reserves that stack size when nonzero). 0, or the OS's error
// code when it refuses (`out` stays empty).
int start_joinable_thread(JoinableThread& out, void (*fn)(void*), void* arg, size_t stack_bytes = 0);
// Waits for the thread to return and empties `t`; an empty `t` returns at once.
void join_thread(JoinableThread& t);

// Result of a best-effort request to elevate the calling thread for real-time audio work.
enum class AudioThreadPriorityKind : uint8_t {
    Unchanged,
    Nice,
    RealtimeRR,
    Mmcss,
};

struct AudioThreadPriority {
    AudioThreadPriorityKind kind = AudioThreadPriorityKind::Unchanged;
    int value = 0;
};

inline constexpr uint64_t kUnlimitedRlimit = ~uint64_t{0};

// Pure decision helper: chooses the strongest scheduling boost permitted by Linux RLIMIT_RTPRIO / RLIMIT_NICE
// without requesting privileges the process lacks.
inline AudioThreadPriority compute_linux_audio_priority_plan(uint64_t rtprio_cur, int sched_min, int sched_max,
                                                             uint64_t nice_cur, int cur_nice, int desired_rt = 20,
                                                             int desired_nice = -10) noexcept {
    if (rtprio_cur > 0 && sched_min >= 1 && sched_min <= sched_max) {
        const int cap =
            (rtprio_cur == kUnlimitedRlimit)
                ? sched_max
                : std::min<int>(sched_max,
                                static_cast<int>(std::min<uint64_t>(rtprio_cur, static_cast<uint64_t>(sched_max))));
        if (cap >= sched_min) {
            return {AudioThreadPriorityKind::RealtimeRR, std::clamp(desired_rt, sched_min, cap)};
        }
    }

    if (nice_cur > 0) {
        // Linux RLIMIT_NICE ceiling: lowest permitted nice value is 20 - rlim_cur.
        const int allowed_nice =
            (nice_cur == kUnlimitedRlimit || nice_cur >= 40) ? -20 : (20 - static_cast<int>(nice_cur));
        const int target_nice = std::max(std::clamp(desired_nice, -20, 19), allowed_nice);
        if (target_nice < cur_nice) {
            return {AudioThreadPriorityKind::Nice, target_nice};
        }
    }

    return {AudioThreadPriorityKind::Unchanged, cur_nice};
}

// Best-effort elevation of the calling thread for real-time audio work:
//   - Linux: SCHED_RR (bounded by RLIMIT_RTPRIO) or lower nice (bounded by RLIMIT_NICE); leaves existing FIFO/RR alone.
//   - Windows: MMCSS "Pro Audio" via avrt.dll (reverted automatically when the thread exits).
// Never fails loudly when running unprivileged.
AudioThreadPriority elevate_audio_thread(int desired_rt = 20, int desired_nice = -10) noexcept;

// Ends the process at once with `code`: no atexit handlers, no static destructors, no other thread runs on.
[[noreturn]] void exit_now(int code);

// Yields the current thread's timeslice (Linux sched_yield; Windows SwitchToThread).
void yield_thread() noexcept;

// Number of online logical CPUs on this host (clamped to [1, 64] for 64-bit masks).
uint32_t online_cpu_count() noexcept;

// CPU affinity set: aliases Linux cpu_set_t on Linux so existing Linux callers keep their type.
#if defined(_WIN32)
struct CpuSet {
    uint64_t bits[16]{};
};
inline constexpr int kCpuSetSize = 1024;
inline void cpu_zero(CpuSet& s) noexcept {
    for (auto& w : s.bits)
        w = 0;
}
inline void cpu_set(int cpu, CpuSet& s) noexcept {
    if (cpu >= 0 && cpu < kCpuSetSize)
        s.bits[cpu >> 6] |= 1ULL << (cpu & 63);
}
inline bool cpu_isset(int cpu, const CpuSet& s) noexcept {
    return cpu >= 0 && cpu < kCpuSetSize && ((s.bits[cpu >> 6] >> (cpu & 63)) & 1ULL) != 0;
}
inline int cpu_count(const CpuSet& s) noexcept {
    int n = 0;
    for (auto w : s.bits)
        n += __builtin_popcountll(w);
    return n;
}
inline void cpu_and(CpuSet& out, const CpuSet& a, const CpuSet& b) noexcept {
    for (size_t i = 0; i < 16; ++i)
        out.bits[i] = a.bits[i] & b.bits[i];
}
inline void cpu_or(CpuSet& out, const CpuSet& a, const CpuSet& b) noexcept {
    for (size_t i = 0; i < 16; ++i)
        out.bits[i] = a.bits[i] | b.bits[i];
}
inline bool cpu_equal(const CpuSet& a, const CpuSet& b) noexcept {
    for (size_t i = 0; i < 16; ++i)
        if (a.bits[i] != b.bits[i])
            return false;
    return true;
}
#else
using CpuSet = cpu_set_t;
inline constexpr int kCpuSetSize = CPU_SETSIZE;
inline void cpu_zero(CpuSet& s) noexcept {
    CPU_ZERO(&s);
}
inline void cpu_set(int cpu, CpuSet& s) noexcept {
    if (cpu >= 0 && cpu < CPU_SETSIZE)
        CPU_SET(cpu, &s);
}
inline bool cpu_isset(int cpu, const CpuSet& s) noexcept {
    return cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &s) != 0;
}
inline int cpu_count(const CpuSet& s) noexcept {
    return CPU_COUNT(&s);
}
inline void cpu_and(CpuSet& out, const CpuSet& a, const CpuSet& b) noexcept {
    CPU_AND(&out, &a, &b);
}
inline void cpu_or(CpuSet& out, const CpuSet& a, const CpuSet& b) noexcept {
    CPU_OR(&out, &a, &b);
}
inline bool cpu_equal(const CpuSet& a, const CpuSet& b) noexcept {
    return CPU_EQUAL(&a, &b) != 0;
}
#endif

inline CpuSet cpu_set_from_mask(uint64_t mask) noexcept {
    CpuSet s;
    cpu_zero(s);
    for (int bit = 0; bit < 64; ++bit) {
        if (mask & (1ULL << bit))
            cpu_set(bit, s);
    }
    return s;
}

bool get_process_affinity(CpuSet& out) noexcept;
bool get_current_thread_affinity(CpuSet& out) noexcept;
bool set_current_thread_affinity(const CpuSet& set) noexcept;

// One shared L3 cache domain (e.g., a single CCD on multi-CCD Ryzen CPUs).
struct L3CacheDomain {
    uint64_t size_bytes = 0;
    CpuSet cpus{};
};

// Enumerates the host's L3 cache domains intersected with `allowed`, deduplicated by CPU set (conflicting sizes for
// the same CPU set are dropped). Linux reads /sys/devices/system/cpu; Windows queries
// GetLogicalProcessorInformationEx(RelationCache).
std::vector<L3CacheDomain> detect_l3_cache_domains(const CpuSet& allowed);

// Parses Linux-style sysfs CPU cache directories (`<sysfs_cpu_root>/cpuN/cache/index*/...`) into L3 cache domains
// intersected with `allowed`. Used by Linux's detect_l3_cache_domains and cross-platform unit tests.
std::vector<L3CacheDomain> detect_l3_cache_domains_sysfs(const std::filesystem::path& sysfs_cpu_root,
                                                         const CpuSet& allowed);
#if defined(_WIN32)
// Parses a raw GetLogicalProcessorInformationEx(RelationCache, ...) buffer into L3 cache domains intersected with
// `allowed`. Exposed for unit tests covering single-group (GroupCount == 0) and multi-group (GroupCount >= 1) records.
std::vector<L3CacheDomain> parse_windows_l3_cache_relationships(const void* buf, size_t len, const CpuSet& allowed);
#endif

// Tight timed waits and sleeps for the calling thread (Linux PR_SET_TIMERSLACK=1) or the process (Windows: 0.5 ms
// timer resolution, without which every wait timeout rounds up to the 15.6 ms tick).
void set_low_timer_slack() noexcept;

// Thread nice priority (Linux getpriority/setpriority; Windows maps [-10, 19] onto SetThreadPriority levels
// THREAD_PRIORITY_HIGHEST..THREAD_PRIORITY_IDLE without ever touching THREAD_PRIORITY_TIME_CRITICAL).
bool get_thread_nice(uint32_t tid, int& out_nice) noexcept;
int set_thread_nice(uint32_t tid, int nice_val) noexcept;

// Current thread's OS stack [low, high) limits (Linux pthread_getattr_np; Windows GetCurrentThreadStackLimits).
void current_thread_stack_limits(uintptr_t& low, uintptr_t& high) noexcept;

// True when the OS owns the thread's real TEB ClientId (+0x40/+0x48) so guest code must NOT overwrite them.
bool os_owns_teb_client_id() noexcept;

// Names the calling thread for debuggers and profilers (Linux keeps the first 15 bytes).
void set_current_thread_name(const char* name) noexcept;

// Lowers the calling thread's scheduling priority for background work (Linux nice +10; Windows BELOW_NORMAL).
void lower_current_thread_priority() noexcept;

// Handle to a live OS thread for affinity, naming, liveness, and live SuspendThread/ResumeThread.
class OsThread {
  public:
    OsThread() noexcept = default;
    ~OsThread();
    OsThread(const OsThread&) = delete;
    OsThread& operator=(const OsThread&) = delete;

    // Captures the calling thread's native handle and kernel tid. Call once on the target thread.
    void capture_current() noexcept;
    // Clears the thread-local pointer used by Linux's SIGUSR2 suspend handler before the thread exits.
    void clear_current() noexcept;

    bool is_captured() const noexcept { return captured_.load(std::memory_order_acquire); }
    uint32_t kernel_tid() const noexcept { return ktid_.load(std::memory_order_acquire); }
    bool is_current() const noexcept;
    bool is_alive() const noexcept;

    void set_name(const char* name) noexcept;
    bool set_affinity(const CpuSet& set) noexcept;
    void suspend_live() noexcept;
    void resume_live() noexcept;

    struct Impl; // per-OS state (thread_<os>.cpp; Linux's suspend signal handler reaches it too)

  private:
    std::atomic<bool> captured_{false};
    std::atomic<uint32_t> ktid_{0};
    Impl* impl_ = nullptr;
};

} // namespace host::os
