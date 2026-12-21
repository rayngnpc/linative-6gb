// heavy.lock: a driver compile of a module of 750,000 words or more needs tens of GiB, so such compiles are admitted
// machine-wide: in arrival order, several at once when the memory available (less a reserve for the machine's owner)
// covers them all, the holders and the queue named to a waiter after 30 s, each hold bounded below.
// A Vulkan compile has no cancellation API. A deadline terminates the process so the driver and the kernel can
// reclaim its memory and locks. Sweeps run in a restartable worker and report the interrupted pipeline separately.
#pragma once

#include "diag/diag.h"
#include "gfx/memory/compile_activity.h"
#include "gfx/prepare_stats.h"
#include "os/checkout.h"
#include "os/file.h"
#include "os/lock.h"
#include "os/self.h"
#include "os/thread.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace host::gfx::memory {

inline constexpr int kCompileLimitExit = 86;
inline constexpr char kCompileLimitText[] = "compile over the limit";
inline constexpr char kCompileWaitPrefix[] = "heavy.lock: waiting for ";

// The process's explicit heavy.lock configuration (HeavyCompileLock::configure, for the host); each unset field falls
// back to the environment that standalone tools and tests use.
struct HeavyCompileLockConfig {
    std::string lock_path;               // empty: GFX_HEAVY_COMPILE_LOCK, else <checkout>/local/native/heavy.lock
    std::optional<bool> front;           // admitted ahead of the queue; unset: GFX_HEAVY_FRONT is set
    unsigned limit_s = 0;                // compile deadline; 0: XLAT_HEAVY_LIMIT_S, else 120
    std::optional<uint64_t> reserve_gib; // memory kept back for the machine; unset: GFX_HEAVY_RESERVE_GIB, else 8
};
struct HeavyCompileLockConfigState {
    std::mutex mutex;
    HeavyCompileLockConfig config;
};
inline HeavyCompileLockConfigState& heavy_compile_lock_config_state() {
    static HeavyCompileLockConfigState state;
    return state;
}
inline HeavyCompileLockConfig heavy_compile_lock_config() {
    auto& st = heavy_compile_lock_config_state();
    std::lock_guard lock(st.mutex);
    return st.config;
}

struct CompileTimeout {
    uint32_t id;
    unsigned seconds;
    size_t words;
    char name[241];
};
struct CompileTicket {
    os::Fd report_fd = os::kNoFd;
    uint32_t id = 0;
};

class CompileDeadline {
  public:
    CompileDeadline(std::string_view name, size_t words, CompileTicket ticket)
        : timeout_{ticket.id, limit(), words, {}}, fd_(ticket.report_fd),
          deadline_(Clock::now() + std::chrono::seconds(timeout_.seconds)) {
        if (!name.empty())
            memcpy(timeout_.name, name.data(), std::min(name.size(), sizeof timeout_.name - 1));
        auto& w = watchdog();
        std::lock_guard lock(w.mutex);
        entry_ = w.pending.emplace(deadline_, this);
        w.changed.notify_one();
    }
    ~CompileDeadline() {
        auto& w = watchdog();
        std::lock_guard lock(w.mutex);
        if (Clock::now() >= deadline_)
            expire();
        w.pending.erase(entry_);
        w.changed.notify_one();
    }
    CompileDeadline(const CompileDeadline&) = delete;
    CompileDeadline& operator=(const CompileDeadline&) = delete;

  private:
    using Clock = std::chrono::steady_clock;
    using Pending = std::multimap<Clock::time_point, const CompileDeadline*>;
    struct Watchdog {
        std::mutex mutex;
        std::condition_variable changed;
        Pending pending;

        void run() {
            std::unique_lock lock(mutex);
            for (;;) {
                if (pending.empty()) {
                    changed.wait(lock);
                    continue;
                }
                const auto next = pending.begin()->first;
                if (Clock::now() < next) {
                    changed.wait_until(lock, next);
                    continue;
                }
                pending.begin()->second->expire();
            }
        }
    };

    static Watchdog& watchdog() {
        // The service lives as long as the driver can block, including during teardown on another thread.
        static Watchdog* const service = [] {
            auto* w = new Watchdog;
            std::thread([w] { w->run(); }).detach();
            return w;
        }();
        return *service;
    }

    static unsigned limit() {
        if (const unsigned configured = heavy_compile_lock_config().limit_s)
            return configured;
        static const unsigned seconds = [] {
            if (const char* env = std::getenv("XLAT_HEAVY_LIMIT_S")) {
                unsigned n = 0;
                const char* end = env + strlen(env);
                const auto r = std::from_chars(env, end, n);
                if (r.ec == std::errc{} && r.ptr == end && n != 0)
                    return n;
                char q[128];
                DIAG(gpu_compile_wait, "why=bad_limit_s env=%s default_s=120", diag::quote(q, sizeof q, env));
            }
            return 120u;
        }();
        return seconds;
    }

    [[noreturn]] void expire() const {
        if (fd_ != os::kNoFd) {
            // One record, smaller than PIPE_BUF, for the sweep supervisor.
            (void)os::write_all(fd_, &timeout_, sizeof timeout_);
        } else {
            char line[384];
            const int n = std::snprintf(line, sizeof line, "FAIL  %s: %s (%u s, %zu words)\n", timeout_.name,
                                        kCompileLimitText, timeout_.seconds, timeout_.words);
            if (n > 0)
                (void)os::write_all(os::standard_error(), line, size_t(n));
        }
        // os::exit_now (TerminateProcess on Windows, SYS_exit_group on Linux): UCRT's std::_Exit calls ExitProcess,
        // which terminates worker threads first and then runs DLL_PROCESS_DETACH static destructors (~VkDeviceContext
        // -> Submitter::wait_idle), deadlocking on the already-killed Submitter thread.
        os::exit_now(kCompileLimitExit);
    }

    CompileTimeout timeout_;
    os::Fd fd_;
    Clock::time_point deadline_;
    Pending::iterator entry_;
};

// The driver compiling in this process, named by the device's vendor (one driver per card here): the compile lock
// keeps its memory estimates per driver, because they differ by more than ten times (RADV compiled 26727 at 17 to
// 25 GiB; NVIDIA compiles 0.9-million-word resolve modules at about 1 GiB).
inline std::atomic<uint32_t> heavy_lock_vendor{0};
inline void heavy_lock_set_device(uint32_t vendor) {
    heavy_lock_vendor.store(vendor);
}
inline const char* heavy_lock_driver() {
    switch (heavy_lock_vendor.load()) {
    case 0x10de:
        return "nvidia";
    case 0x1002:
        return "radv";
    case 0x10005:
        return "llvmpipe";
    default:
        return "unknown";
    }
}

// Set by a caller that times its own builds (the prebuild's replay): true while this thread waits for the lock, so a
// limit on a build counts its compile, not another process's hold.
inline thread_local std::atomic<bool>* heavy_lock_waiting = nullptr;

// Set by a caller running under a restartable supervisor (shipped fill): routes a compile-limit expiration to the
// supervisor's pipe with the caller's stage id instead of only printing to stderr.
inline thread_local CompileTicket heavy_compile_ticket{};

struct ScopedCompileTicket {
    CompileTicket prev;
    explicit ScopedCompileTicket(CompileTicket t) : prev(heavy_compile_ticket) { heavy_compile_ticket = t; }
    ~ScopedCompileTicket() { heavy_compile_ticket = prev; }
    ScopedCompileTicket(const ScopedCompileTicket&) = delete;
    ScopedCompileTicket& operator=(const ScopedCompileTicket&) = delete;
};

// compiles_in_flight / compiles_finished (compile_activity.h): every HeavyCompileLock counts as one, large or not.

class HeavyCompileLock {
  public:
    static constexpr size_t words = 750'000;

    explicit HeavyCompileLock(std::initializer_list<size_t> sizes, std::string_view name, CompileTicket ticket = {})
        : HeavyCompileLock(std::max(sizes), name, ticket) {}
    explicit HeavyCompileLock(size_t largest, std::string_view name, CompileTicket ticket = {}) {
        compiles_in_flight.fetch_add(1, std::memory_order_relaxed);
        if (largest >= words)
            acquire(name, largest);
        if (fd_ != os::kNoFd || ticket.report_fd != os::kNoFd)
            deadline_.emplace(name, largest, ticket);
    }
    ~HeavyCompileLock() { release(); }
    HeavyCompileLock(const HeavyCompileLock&) = delete;

    // Configures every later acquisition in this process explicitly (see HeavyCompileLockConfig).
    static void configure(HeavyCompileLockConfig config) {
        auto& st = heavy_compile_lock_config_state();
        std::lock_guard lock(st.mutex);
        st.config = std::move(config);
    }
    HeavyCompileLock& operator=(const HeavyCompileLock&) = delete;

    void release() {
        if (!released_) {
            released_ = true;
            compiles_in_flight.fetch_sub(1, std::memory_order_relaxed);
            compiles_finished.fetch_add(1, std::memory_order_relaxed);
        }
        deadline_.reset();
        if (fd_ != os::kNoFd) {
            record_growth();
            if (slot_ >= 0) {
                const Entry none{};
                (void)os::pwrite_fd(fd_, &none, sizeof none, entry_at(slot_));
                os::unlock_range(fd_, entry_at(slot_), sizeof(Entry));
                slot_ = -1;
            }
            os::close(fd_); // drops the shared (or read-only exclusive) whole-file lock
            fd_ = os::kNoFd;
        }
        if (in_process_.owns_lock())
            in_process_.unlock();
    }

  private:
    bool released_ = false;
    using Clock = std::chrono::steady_clock;
    // The admission table (2026-11-24): one entry per waiter or holder, each owned through an OFD byte-range lock on
    // its own bytes, so an entry whose process died is free again whatever its bytes say.
    struct Entry {
        uint32_t state; // 0 free, 1 waiting, 2 holding
        int32_t pid;
        uint64_t arrived_ns, since_ns, need_mib, words;
        char checkout[32], module[64];
    };
    static constexpr int kEntries = 64;
    static constexpr uint64_t kTable = 4096;
    static uint64_t entry_at(int i) { return kTable + uint64_t(i) * sizeof(Entry); }

    static uint64_t real_ns() { // compared between processes: wall-clock time
        return uint64_t(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
                .count());
    }
    static uint64_t available_mib() { // Linux MemAvailable
        os::MemoryStatus st;
        return os::memory_status(st) ? st.avail_phys >> 20 : 0;
    }
    // Measured per driver: each holder records how much its process grew during the compile, per word, in the lock
    // file (the 16 latest per driver); a compile is estimated at the largest of those plus a quarter. A driver with no
    // record yet gets 20 KiB a word (RADV compiled 26727, 1.0 to 1.3 million words, at 11 to 25 GiB).
    struct DriverStat {
        char driver[16];
        uint32_t n, next;
        float kib_per_word[16];
    };
    static constexpr int kDrivers = 8;
    static constexpr uint64_t kStats = 16384;
    uint64_t need_mib(size_t words) {
        double ratio = 20.0;
        DriverStat st[kDrivers]{};
        if (fd_ != os::kNoFd && os::pread_fd(fd_, st, sizeof st, kStats).value == int64_t(sizeof st))
            for (const DriverStat& d : st)
                if (d.n && strncmp(d.driver, heavy_lock_driver(), sizeof d.driver) == 0) {
                    float most = 0;
                    for (uint32_t k = 0; k < std::min<uint32_t>(d.n, 16); ++k)
                        most = std::max(most, d.kib_per_word[k]);
                    ratio = std::max(0.05, double(most) * 1.25);
                }
        return std::max<uint64_t>(256, uint64_t(double(words) * ratio / 1024.0));
    }
    static uint64_t rss_mib() { return os::resident_bytes() >> 20; }
    // At release: the process's growth and compile duration during this hold, per word, into this driver's record.
    void record_growth() {
        if (!sampler_.joinable())
            return;
        sampling_.store(false);
        sampler_.join();
        const double compile_s = std::chrono::duration<double>(Clock::now() - held_from_).count();
        const uint64_t grew = peak_mib_.load() > start_mib_ ? peak_mib_.load() - start_mib_ : 0;
        const float kib_per_word = words_ ? float(double(grew) * 1024.0 / double(words_)) : 0.f;
        char qm[128], qd[128];
        DIAG(gpu_compile_lock,
             "phase=release module=%s driver=%s compile_s=%.1f grew_mib=%llu start_mib=%llu kib_per_word=%.2f",
             diag::quote(qm, sizeof qm, module_.c_str()), diag::quote(qd, sizeof qd, heavy_lock_driver()), compile_s,
             (unsigned long long)grew, (unsigned long long)start_mib_, double(kib_per_word));
        if (os::lock_range(fd_, kStats, sizeof(DriverStat) * kDrivers, os::LockKind::exclusive, true) !=
            os::LockResult::held)
            return;
        DriverStat st[kDrivers]{};
        (void)os::pread_fd(fd_, st, sizeof st, kStats);
        DriverStat* d = nullptr;
        for (DriverStat& x : st)
            if (x.n && strncmp(x.driver, heavy_lock_driver(), sizeof x.driver) == 0)
                d = &x;
        for (DriverStat& x : st)
            if (!d && !x.n) {
                d = &x;
                std::snprintf(d->driver, sizeof d->driver, "%s", heavy_lock_driver());
            }
        if (d) {
            d->kib_per_word[d->next % 16] = kib_per_word;
            d->next = (d->next + 1) % 16;
            d->n = std::min<uint32_t>(d->n + 1, 16);
            (void)os::pwrite_fd(fd_, st, sizeof st, kStats);
        }
        os::unlock_range(fd_, kStats, sizeof(DriverStat) * kDrivers);
    }
    static uint64_t reserve_mib() { // for the machine's owner (the desktop) and everyone else's ordinary work
        if (const auto configured = heavy_compile_lock_config().reserve_gib)
            return *configured << 10;
        if (const char* e = std::getenv("GFX_HEAVY_RESERVE_GIB"); e && std::atoi(e) >= 0)
            return uint64_t(std::atoi(e)) << 10;
        return 8u << 10;
    }
    static bool entry_live(os::Fd fd, int i) { // someone else holds entry i's bytes
        return os::range_locked_elsewhere(fd, entry_at(i), sizeof(Entry));
    }

    // Whether this waiter (entry `me`, arrived `mine`) may hold now: no live waiter arrived before it, and nobody
    // holds or the memory available, less the reserve and every holder's estimate, covers its own. `report`: print
    // the holders and the queue ahead.
    bool admitted(int me, uint64_t mine, uint64_t need, bool report) {
        uint64_t held_need = 0;
        int holders = 0, ahead = 0;
        std::string who;
        const uint64_t now = real_ns();
        for (int i = 0; i < kEntries; ++i) {
            if (i == me || !entry_live(fd_, i))
                continue;
            Entry e{};
            if (os::pread_fd(fd_, &e, sizeof e, entry_at(i)).value != int64_t(sizeof e))
                continue;
            if (e.state == 2) {
                ++holders;
                held_need += e.need_mib;
                char line[256];
                std::snprintf(line, sizeof line,
                              "%spid %d checkout %.31s module %.63s (%llu words, about %llu GiB), held %llu s",
                              who.empty() ? "" : "; ", e.pid, e.checkout, e.module, (unsigned long long)e.words,
                              (unsigned long long)(e.need_mib >> 10),
                              (unsigned long long)((now - std::min(now, e.since_ns)) / 1'000'000'000ull));
                who += line;
            } else if (e.state == 1 && (e.arrived_ns < mine || (e.arrived_ns == mine && i < me))) {
                ++ahead;
            }
        }
        const uint64_t avail = available_mib(), reserve = reserve_mib();
        const bool fits = !holders || avail > reserve + held_need + need;
        if (report) {
            char q[400];
            DIAG(gpu_compile_wait, "holders=%s ahead=%d avail_gib=%llu reserve_gib=%llu need_gib=%llu",
                 diag::quote(q, sizeof q, holders ? who.c_str() : "none"), ahead, (unsigned long long)(avail >> 10),
                 (unsigned long long)(reserve >> 10), (unsigned long long)(need >> 10));
        }
        return !ahead && fits;
    }

    bool holders_of_this_process() {
        for (int i = 0; i < kEntries; ++i) {
            if (i == slot_)
                continue;
            Entry e{};
            if (os::pread_fd(fd_, &e, sizeof e, entry_at(i)).value == int64_t(sizeof e) && e.state == 2 &&
                uint32_t(e.pid) == os::process_id())
                return true; // our own entries' locks are ours, so liveness is the state written
        }
        return false;
    }

    void acquire(std::string_view name, size_t largest) {
        const prepare_stats::Scope timed(prepare_stats::Bucket::heavy_wait);
        const HeavyCompileLockConfig config = heavy_compile_lock_config();
        const char* bound =
            !config.lock_path.empty() ? config.lock_path.c_str() : std::getenv("GFX_HEAVY_COMPILE_LOCK");
        const std::filesystem::path checkout = checkout_of_this_binary();
        if (!bound && checkout.empty()) {
            DIAG_STOP(host_stop, 1, "component=heavy_lock why=locate_failed");
        }
        const std::filesystem::path path = bound ? std::filesystem::path(bound) : checkout / "local/native/heavy.lock";
        bool existed = false;
        int os_err = 0;
        fd_ = os::open_file(path, os::OpenMode::read_write,
                            bound ? os::OpenDisp::open_existing : os::OpenDisp::open_always, existed, os_err);
        const bool table = fd_ != os::kNoFd; // the admission table needs the file open for writing
        if (fd_ == os::kNoFd && bound)
            fd_ = os::open_read(path); // existing read-only sandbox launches still take the lock
        if (fd_ == os::kNoFd) {
            char q[256];
            DIAG_STOP(host_stop, 1, "component=heavy_lock why=open_failed path=%s os_error=%d",
                      diag::quote(q, sizeof q, path.string().c_str()), os_err);
        }
        const std::string base = checkout.filename().string();
        const auto waited_from = Clock::now();
        if (heavy_lock_waiting)
            heavy_lock_waiting->store(true);
        in_process_.lock(); // one waiter per process in the machine's queue
        const auto report_at = waited_from + std::chrono::seconds(30);
        bool reported = false;
        // Read-only sandbox mounts cannot write the admission table and serialize exclusively on the file.
        const os::LockKind whole = table ? os::LockKind::shared : os::LockKind::exclusive;
        for (os::LockResult r; (r = os::lock_file(fd_, whole, false)) != os::LockResult::held;) {
            if (r == os::LockResult::error) {
                char q[256];
                DIAG_STOP(host_stop, 1, "component=heavy_lock why=lock_failed path=%s",
                          diag::quote(q, sizeof q, path.string().c_str()));
            }
            if (!reported && Clock::now() >= report_at) {
                char q[256];
                DIAG(gpu_compile_wait, "why=file_lock path=%s", diag::quote(q, sizeof q, path.string().c_str()));
                reported = true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (table) {
            for (int i = 0; i < kEntries && slot_ < 0; ++i)
                if (os::lock_range(fd_, entry_at(i), sizeof(Entry), os::LockKind::exclusive, false) ==
                    os::LockResult::held)
                    slot_ = i;
        }
        if (slot_ >= 0) {
            Entry e{};
            e.state = 1;
            e.pid = int32_t(os::process_id());
            e.arrived_ns = real_ns();
            e.words = largest;
            e.need_mib = need_mib(largest);
            std::snprintf(e.checkout, sizeof e.checkout, "%s", base.c_str());
            memcpy(e.module, name.data(), std::min(name.size(), sizeof e.module - 1));
            (void)os::pwrite_fd(fd_, &e, sizeof e, entry_at(slot_));
            // The game's run is admitted at once (run.sh sets GFX_HEAVY_FRONT): the game ends itself when a render
            // frame waits 30 s, and an engineer's test compile does not.
            // A front compile does not queue behind anyone else's, but a second of the same process still needs the
            // memory: admitted at once when no other holder is of this process, else by the memory rule.
            const bool front = config.front ? *config.front : std::getenv("GFX_HEAVY_FRONT") != nullptr;
            while (!(front && !holders_of_this_process()) &&
                   !admitted(slot_, front ? 0 : e.arrived_ns, e.need_mib, !reported && Clock::now() >= report_at)) {
                if (!reported && Clock::now() >= report_at)
                    reported = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (front) { // a game run that needs the lock at all is a pipeline the prebuild did not leave warm
                char q[128];
                std::string mod(name);
                DIAG(gpu_compile_lock, "phase=acquire front=1 module=%s words=%zu",
                     diag::quote(q, sizeof q, mod.c_str()), largest);
            }
            e.state = 2;
            e.since_ns = real_ns();
            (void)os::pwrite_fd(fd_, &e, sizeof e, entry_at(slot_));
            words_ = largest;
            module_.assign(name.data(), name.size());
            held_from_ = Clock::now();
            start_mib_ = rss_mib();
            peak_mib_.store(start_mib_);
            sampling_.store(true);
            sampler_ = std::thread([this] {
                while (sampling_.load()) {
                    const uint64_t now = rss_mib();
                    if (now > peak_mib_.load())
                        peak_mib_.store(now);
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            });
        }
        // The process's turn governs the queue only: once admitted, another compile of this process may be admitted
        // beside it by the same rule (held for the whole compile, it ran the game's 23 large modules one at a time).
        if (in_process_.owns_lock())
            in_process_.unlock();
        if (heavy_lock_waiting)
            heavy_lock_waiting->store(false);
        // Always log waits >= 1 s so logs cleanly separate lock wait from compile work.
        const double waited_s = std::chrono::duration<double>(Clock::now() - waited_from).count();
        if (reported || waited_s >= 1.0) {
            char q[128];
            std::string mod(name);
            DIAG(gpu_compile_wait, "why=acquired waited_s=%.1f module=%s", waited_s,
                 diag::quote(q, sizeof q, mod.c_str()));
        }
    }

    os::Fd fd_ = os::kNoFd;
    int slot_ = -1;
    size_t words_ = 0;
    std::string module_;
    Clock::time_point held_from_{};
    uint64_t start_mib_ = 0;
    std::atomic<uint64_t> peak_mib_{0};
    std::atomic<bool> sampling_{false};
    std::thread sampler_;
    // One waiter per process in the machine-wide queue (the replay's 24 threads queued nine at once, 12:08).
    static std::mutex& process_turn() {
        static std::mutex m;
        return m;
    }
    std::unique_lock<std::mutex> in_process_{process_turn(), std::defer_lock};
    std::optional<CompileDeadline> deadline_;
};

} // namespace host::gfx::memory
