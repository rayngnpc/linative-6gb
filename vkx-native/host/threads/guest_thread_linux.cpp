// The gate's Linux half: pthreads, a TEB of the host's own that %gs points at (wrgsbase or arch_prctl), pooled
// alternate signal stacks, the stack-overflow reserve, and the exit stop and the stop report's visits by signal.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "diag/diag.h"
#include "threads/gate_state.h"
#include "threads/guest_thread.h"
#include "threads/signals_linux.h"
#include "threads/teb_linux.h"

#include <asm/prctl.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cxxabi.h>
#include <ucontext.h>

#include <chrono>
#include <thread>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace host {

using detail::fatal;
using detail::mstate;
using detail::t_active_gate;

struct GuestThread::Os {
    unsigned long pthread = 0;
    sigjmp_buf exit_jmp{};
    // Alternate signal stack: one taken here from the pool (returned in end()) when the thread had none usable.
    void* alt_block = nullptr;
    bool alt_restore_disable = false;
    // The stack-overflow reserve (LinuxTeb::stack_reserve): protected in the thread's own stack, or on the main
    // thread a mapping of its own below the growing stack; given back when the thread leaves the gate.
    uint64_t reserve_lo = 0;
    bool reserve_mapped = false;
};

namespace {

#ifndef HWCAP2_FSGSBASE
constexpr unsigned long kHwcap2FsgsbaseBit = (1UL << 1);
#else
constexpr unsigned long kHwcap2FsgsbaseBit = HWCAP2_FSGSBASE;
#endif

__attribute__((target("fsgsbase"))) inline uint64_t cpu_rdgsbase() noexcept {
    uint64_t value = 0;
    __asm__ volatile("rdgsbase %0" : "=r"(value));
    return value;
}

__attribute__((target("fsgsbase"))) inline void cpu_wrgsbase(uint64_t value) noexcept {
    __asm__ volatile("wrgsbase %0" : : "r"(value) : "memory");
}

uint64_t get_kernel_tid() noexcept {
    return static_cast<uint64_t>(syscall(SYS_gettid));
}

Peb g_process_peb{};

// getpid() is a system call; the process id only changes in a forked child.
pid_t g_pid = [] {
    pthread_atfork(nullptr, nullptr, [] { g_pid = getpid(); });
    return getpid();
}();

pthread_once_t g_key_once = PTHREAD_ONCE_INIT;
pthread_key_t g_key = 0;

// --- Alternate signal stacks (pooled: a thread's start costs two sigaltstack calls, not an mmap) ---

// Never destroyed: a thread joined during static destruction (a handle kept in another global) still returns its stack
// here, and a destroyed vector would free its buffer twice.
std::mutex& g_alt_mu = *new std::mutex;
std::vector<void*>& g_alt_pool = *new std::vector<void*>;

size_t page_size() {
    static const size_t ps = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    return ps;
}

void* alt_take() {
    {
        std::lock_guard lk(g_alt_mu);
        if (!g_alt_pool.empty()) {
            void* b = g_alt_pool.back();
            g_alt_pool.pop_back();
            return b;
        }
    }
    const size_t ps = page_size();
    void* b =
        mmap(nullptr, ps + kAltStackBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (b == MAP_FAILED)
        fatal("cannot map an alternate signal stack for a guest thread");
    if (mprotect(b, ps, PROT_NONE) != 0) // guard page below the alternate stack
        fatal("cannot protect the alternate signal stack's guard page");
    return b;
}

void alt_give(void* b) {
    std::lock_guard lk(g_alt_mu);
    g_alt_pool.push_back(b);
}

// The kernel's gap below a growing stack (the stack_guard_gap boot option, in pages; 256 by default).
uint64_t stack_guard_gap() {
    uint64_t pages = 256;
    if (FILE* f = std::fopen("/proc/cmdline", "re")) {
        char line[4096];
        if (std::fgets(line, sizeof line, f))
            if (const char* at = std::strstr(line, "stack_guard_gap="))
                pages = std::strtoull(at + 16, nullptr, 0);
        std::fclose(f);
    }
    return pages * uint64_t(sysconf(_SC_PAGESIZE));
}

// Stack bounds for a TEB. A spawned thread's stack is all mapped, with its guard page below. The process main
// thread's is the kernel's growing stack: the limit is the bottom of the region the kernel grows it into on any touch
// (RLIMIT_STACK from the top of the stack mapping, at most what every guest thread gets, and never within the kernel's
// guard gap of the mapping below), so nothing has to move it as the stack grows. Its readers stay safe: the game's
// __chkstk (crt_chkstk 0x145647140, the one reader of gs:[0x10] in the executable and each package DLL) probes only
// below the limit, and any touch above it is backed by the kernel (main_thread_stack_limit_is_growable); the exception
// dispatcher bounds frames by it.
void stack_bounds(uint64_t tid, uint64_t& low, uint64_t& high) {
    pthread_attr_t attr;
    void* stack_low = nullptr;
    size_t stack_size = 0;
    if (pthread_getattr_np(pthread_self(), &attr) != 0)
        throw std::runtime_error("pthread_getattr_np failed");
    const int rc = pthread_attr_getstack(&attr, &stack_low, &stack_size);
    pthread_attr_destroy(&attr);
    if (rc != 0)
        throw std::runtime_error("pthread_attr_getstack failed");
    low = reinterpret_cast<uint64_t>(stack_low);
    high = low + stack_size;
    if (tid != static_cast<uint64_t>(g_pid))
        return;
    const uint64_t sp = reinterpret_cast<uint64_t>(__builtin_frame_address(0));
    FILE* f = std::fopen("/proc/self/maps", "re");
    if (!f)
        throw std::runtime_error("cannot read /proc/self/maps for the main thread's stack");
    char line[512];
    uint64_t below_end = 0, top = 0;
    while (std::fgets(line, sizeof line, f)) {
        uint64_t a = 0, b = 0;
        if (std::sscanf(line, "%" SCNx64 "-%" SCNx64, &a, &b) != 2)
            continue;
        if (sp >= a && sp < b) {
            top = b;
            break;
        }
        below_end = b;
    }
    std::fclose(f);
    if (!top)
        throw std::runtime_error("the main thread's stack is not in /proc/self/maps");
    struct rlimit rl{};
    getrlimit(RLIMIT_STACK, &rl);
    const uint64_t size = std::min<uint64_t>(rl.rlim_cur, kDefaultGuestStackBytes);
    low = std::max(top - size, below_end + stack_guard_gap());
}

struct ThreadStartArgs {
    GuestThreadHooks hooks;
    std::function<void()> host_fn;
    bool enter_gate = false;
    void* alt_block = nullptr;
};

void* thread_entry_trampoline(void* raw) {
    std::unique_ptr<ThreadStartArgs> args(static_cast<ThreadStartArgs*>(raw));
    // Linux clone() copies the parent's gsbase to the new thread.
    // Clear %gs unconditionally so host threads always start with gs=0 and only the gate sets it.
    clear_gs_base();
    if (args->enter_gate) {
        gate_run_thread(args->hooks, args->alt_block);
    } else {
        args->host_fn();
    }
    return nullptr;
}

ThreadHandle launch_pthread(ThreadStartArgs* args, size_t stack_bytes) {
    void* alt = args->alt_block;
    auto fail = [&](const std::string& what) {
        delete args;
        if (alt)
            alt_give(alt);
        throw std::runtime_error(what);
    };
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0)
        fail("pthread_attr_init failed");
    if (stack_bytes > 0 && pthread_attr_setstacksize(&attr, stack_bytes) != 0) {
        pthread_attr_destroy(&attr);
        fail("pthread_attr_setstacksize failed");
    }
    pthread_t pt = 0;
    const int rc = pthread_create(&pt, &attr, &thread_entry_trampoline, args);
    pthread_attr_destroy(&attr);
    if (rc != 0)
        fail("pthread_create failed: " + std::string(std::strerror(rc)));
    return ThreadHandle(static_cast<uint64_t>(pt), alt);
}

void on_pthread_exit(void* ctx) {
    if (ctx != nullptr) {
        fatal("a guest thread ended through pthread_exit or cancellation instead of the gate's exit "
              "(GuestThread::exit_current); its DLL_THREAD_DETACH and completion would be lost",
              "pthread_exit");
    }
}

} // namespace

namespace detail {
__thread uint64_t t_gate_teb = 0;
bool g_have_fsgsbase = (getauxval(AT_HWCAP2) & kHwcap2FsgsbaseBit) != 0;
} // namespace detail

bool has_fsgsbase() noexcept {
    return detail::g_have_fsgsbase || (getauxval(AT_HWCAP2) & kHwcap2FsgsbaseBit) != 0;
}

uint64_t read_gs_base() noexcept {
    if (has_fsgsbase()) {
        return cpu_rdgsbase();
    }
    unsigned long base = 0;
    if (syscall(SYS_arch_prctl, ARCH_GET_GS, &base) != 0) {
        return 0;
    }
    return static_cast<uint64_t>(base);
}

void write_gs_base(uint64_t base) noexcept {
    if (has_fsgsbase()) {
        cpu_wrgsbase(base);
        return;
    }
    if (syscall(SYS_arch_prctl, ARCH_SET_GS, static_cast<unsigned long>(base)) != 0) {
        DIAG_STOP(host_stop, 134, "component=threads why=arch_prctl gs=%#llx errno=%d",
                  static_cast<unsigned long long>(base), errno);
    }
}

// --- ThreadHandle ---

void ThreadHandle::join() {
    if (raw_ == 0)
        return;
    pthread_t pt = static_cast<pthread_t>(raw_);
    raw_ = 0;
    const int rc = pthread_join(pt, nullptr);
    if (rc != 0) {
        static diag::Site s_join_fail{diag::Ev::platform_thread_join_failed, __FILE__, __LINE__};
        uint64_t n = 0;
        if (diag::hit(s_join_fail, n)) {
            char q[128];
            diag::emit(s_join_fail, n, "op=join os_error=%d err=%s", rc, diag::quote(q, sizeof q, std::strerror(rc)));
        }
    } else if (alt_) {
        alt_give(alt_); // the kernel thread is gone: nothing can be delivered on it any more
    }
    alt_ = nullptr;
}

bool ThreadHandle::try_join() {
    if (raw_ == 0)
        return true;
    pthread_t pt = static_cast<pthread_t>(raw_);
    const int rc = pthread_tryjoin_np(pt, nullptr);
    if (rc == EBUSY)
        return false;
    raw_ = 0;
    if (rc != 0) {
        static diag::Site s_tryjoin_fail{diag::Ev::platform_thread_join_failed, __FILE__, __LINE__};
        uint64_t n = 0;
        if (diag::hit(s_tryjoin_fail, n)) {
            char q[128];
            diag::emit(s_tryjoin_fail, n, "op=try_join os_error=%d err=%s", rc,
                       diag::quote(q, sizeof q, std::strerror(rc)));
        }
    } else if (alt_) {
        alt_give(alt_);
    }
    alt_ = nullptr;
    return true;
}

// --- HostThread ---

ThreadHandle HostThread::spawn(std::function<void()> fn, size_t stack_bytes) {
    auto* args = new ThreadStartArgs;
    args->host_fn = std::move(fn);
    return launch_pthread(args, stack_bytes);
}

// --- GuestThread ---

ThreadHandle GuestThread::spawn(GuestThreadHooks hooks, size_t stack_bytes) {
    auto* args = new ThreadStartArgs;
    args->hooks = std::move(hooks);
    args->enter_gate = true;
    args->alt_block = alt_take();
    return launch_pthread(args, stack_bytes);
}

void GuestThread::begin(void* own_alt_block) {
    pthread_once(&g_key_once, [] {
        if (pthread_key_create(&g_key, &on_pthread_exit) != 0)
            fatal("pthread_key_create failed");
    });

    tid_ = get_kernel_tid();
    uint64_t low = 0, high = 0;
    stack_bounds(tid_, low, high);

    auto* teb = static_cast<LinuxTeb*>(detail::alloc_zeroed_aligned(alignof(LinuxTeb), sizeof(LinuxTeb)));
    teb_ = teb;
    os_ = new Os;
    os_->pthread = static_cast<unsigned long>(pthread_self());
    teb->exception_list = ~0ULL;
    // The stack-overflow reserve at the bottom of the stack, with no access: the first touch is the overflow. On the
    // main thread it is a mapping of its own where the kernel would grow the stack last (the kernel's guard gap only
    // keeps a growing stack from accessible mappings, so the stack grows right up to it).
    if (high - low >= 4 * kStackOverflowReserve) {
        void* at = reinterpret_cast<void*>(low);
        if (tid_ == static_cast<uint64_t>(g_pid)) {
            os_->reserve_mapped = mmap(at, kStackOverflowReserve, PROT_NONE,
                                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0) == at;
            if (os_->reserve_mapped)
                os_->reserve_lo = low;
        } else if (mprotect(at, kStackOverflowReserve, PROT_NONE) == 0) {
            os_->reserve_lo = low;
        }
        if (os_->reserve_lo) {
            teb->stack_reserve = low;
            low += kStackOverflowReserve;
        }
    }
    teb->stack_limit = low;
    teb->stack_base = high;
    teb->self = teb;
    teb->process_id = static_cast<uint64_t>(g_pid);
    teb->thread_id = tid_;
    teb->tls_array = teb->tls_slots;
    teb->peb = &g_process_peb;

    // Alternate signal stack: a fault on a full stack still reaches its handler.
    stack_t old{};
    if (own_alt_block) {
        // A new thread has none (clone clears it). The block goes back to the pool when the thread is joined, so it
        // stays registered to the end of the thread.
        stack_t ss{};
        ss.ss_sp = static_cast<uint8_t*>(own_alt_block) + page_size();
        ss.ss_size = kAltStackBytes;
        if (sigaltstack(&ss, nullptr) != 0)
            fatal("sigaltstack failed for a guest thread");
        alt_lo_ = reinterpret_cast<uint64_t>(ss.ss_sp);
        alt_hi_ = alt_lo_ + kAltStackBytes;
    } else if (sigaltstack(nullptr, &old),
               (!(old.ss_flags & SS_DISABLE) && old.ss_size >= kMinAltStackBytes) || (old.ss_flags & SS_ONSTACK)) {
        alt_lo_ = reinterpret_cast<uint64_t>(old.ss_sp);
        alt_hi_ = alt_lo_ + old.ss_size;
    } else {
        os_->alt_block = alt_take();
        stack_t ss{};
        ss.ss_sp = static_cast<uint8_t*>(os_->alt_block) + page_size();
        ss.ss_size = kAltStackBytes;
        if (sigaltstack(&ss, nullptr) != 0)
            fatal("sigaltstack failed for a guest thread");
        alt_lo_ = reinterpret_cast<uint64_t>(ss.ss_sp);
        alt_hi_ = alt_lo_ + kAltStackBytes;
        // A smaller stack the thread had is not restored: the thread leaves with none (it was not usable).
        os_->alt_restore_disable = true;
    }

    {
        std::lock_guard lk(loader_lock());
        tls_install_all();
        mstate().live.push_back(this);
    }

    write_gs_base(reinterpret_cast<uint64_t>(teb_));
    t_active_gate = this;
    detail::t_gate_teb = reinterpret_cast<uint64_t>(teb_);
    pthread_setspecific(g_key, this);
    diag::run_thread_hook(); // every guest thread is profiled (its CPU samples and context switches), from its start
}

void GuestThread::end() {
    pthread_setspecific(g_key, nullptr);
    t_active_gate = nullptr;
    detail::t_gate_teb = 0;
    clear_gs_base();
    {
        std::lock_guard lk(loader_lock());
        auto& live = mstate().live;
        live.erase(std::remove(live.begin(), live.end(), this), live.end());
        tls_release_all();
    }
    std::free(teb_);
    teb_ = nullptr;
    if (os_->reserve_lo) { // the stack as it was (a pthread stack is reused by later threads)
        void* at = reinterpret_cast<void*>(os_->reserve_lo);
        if (os_->reserve_mapped)
            munmap(at, kStackOverflowReserve);
        else
            mprotect(at, kStackOverflowReserve, PROT_READ | PROT_WRITE);
    }
    if (os_->alt_block) {
        if (os_->alt_restore_disable) {
            stack_t off{};
            off.ss_flags = SS_DISABLE;
            sigaltstack(&off, nullptr);
        }
        alt_give(os_->alt_block);
    }
    delete os_;
    os_ = nullptr;
}

uint32_t GuestThread::guarded_stages(GuestThreadHooks& hooks, bool thread_notifications) {
    try {
        return stages(hooks, thread_notifications);
    } catch (abi::__forced_unwind&) {
        // pthread_exit or cancellation through host frames only (through guest frames, which have no unwind
        // tables for it, glibc abandons the frames instead and the key destructor stops). Either way the thread's
        // DLL_THREAD_DETACH and completion would be lost.
        fatal("a guest thread ended through pthread_exit or cancellation instead of the gate's exit "
              "(GuestThread::exit_current); its DLL_THREAD_DETACH and completion would be lost",
              "pthread_exit");
    }
}

uint32_t GuestThread::run_body(GuestThreadHooks& hooks) {
    // The boundary an explicit exit returns to. Nothing below this frame is unwound on the way.
    if (sigsetjmp(os_->exit_jmp, 0) == 0)
        return hooks.body ? hooks.body() : 0;
    return exit_code_;
}

// --- Stopping every other guest thread at process exit ---

namespace {

std::once_flag g_stop_handler_once;

void on_exit_stop(int, siginfo_t*, void* ctx) {
    if (!detail::g_stopping.load(std::memory_order_acquire))
        return;
    GuestThread* self = t_active_gate;
    const auto* uc = static_cast<const ucontext_t*>(ctx);
    const uint64_t pc = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
    if (detail::t_exit_veto > 0 || (!detail::in_guest_code(pc) && detail::t_park_point == 0))
        return; // may hold a host lock: asked again shortly, never stopped there
    if (self)
        GuestThread::mark_stopped(self);
    for (;;)
        pause();
}

} // namespace

ExitStopResult GuestThread::stop_others_for_exit() {
    // Never released: the process ends with this thread holding it. Bounded: a thread held inside a DLL
    // notification (which runs under this lock) must not keep the process from ending.
    const auto start = std::chrono::steady_clock::now();
    if (!loader_lock().try_lock_for(std::chrono::milliseconds(kExitStopGraceMs))) {
        ExitStopResult busy;
        busy.loader_busy = true;
        detail::publish_stop_result(busy);
        return busy;
    }
    std::call_once(g_stop_handler_once, [] {
        struct sigaction sa{};
        sa.sa_sigaction = &on_exit_stop;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
        sigfillset(&sa.sa_mask);
        sigaction(exit_stop_signal(), &sa, nullptr);
    });
    auto& s = mstate();
    detail::publish_guest_ranges();
    detail::g_stopping.store(true, std::memory_order_release);

    std::vector<GuestThread*> targets;
    for (GuestThread* g : s.live)
        if (g != t_active_gate)
            targets.push_back(g);
    for (;;) {
        bool all = true;
        for (GuestThread* g : targets) {
            if (g->stopped_.load(std::memory_order_acquire))
                continue;
            all = false;
            pthread_kill(static_cast<pthread_t>(g->os_->pthread), exit_stop_signal());
        }
        if (all)
            break;
        if (std::chrono::steady_clock::now() - start > std::chrono::milliseconds(kExitStopGraceMs))
            break;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    ExitStopResult r;
    for (GuestThread* g : targets) {
        if (g->stopped_.load(std::memory_order_acquire)) {
            ++r.stopped;
            r.stopped_kernel_tids.push_back(g->tid_);
        } else {
            ++r.unstopped;
        }
    }
    detail::publish_stop_result(r);
    return r;
}

void GuestThread::exit_current(uint32_t exit_code) {
    GuestThread* g = t_active_gate;
    if (!g)
        fatal("ExitThread/_endthreadex on a thread outside the guest gate");
    if (g->stage_ != Stage::Running)
        fatal("ExitThread/_endthreadex during a thread's start or exit sequence (inside a thread attach or "
              "detach notification)");
    g->exit_code_ = exit_code;
    siglongjmp(g->os_->exit_jmp, 1);
}

// --- The stop report's visits ---

namespace {

void nap_ms(int ms) noexcept {
    timespec ts{0, long(ms) * 1000000L};
    while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
    }
}

struct ReportReq {
    GuestThread* guest = nullptr;
    GuestThread::Visit visit = nullptr;
    GuestThread::HostVisit host_visit = nullptr;
    void* arg = nullptr;
    std::atomic<bool> in_use{false}; // true until claimed handler finishes (or caller cancels unclaimed request)
    std::atomic<bool> done{false};
};

constexpr size_t kReportSlots = 16;
ReportReq g_report_slots[kReportSlots];
// Packed active-request token: bits [0..31] = target kernel TID, [32..35] = slot index, [36..63] = monotonic gen (>=1).
// The signal handler validates target TID and claims ownership strictly via CAS on this token before reading any slot
// field, eliminating pointer-reuse ABA and out-of-band slot reads.
std::atomic<uint64_t> g_active_req{0};
std::atomic<uint32_t> g_report_gen{0};
std::atomic<bool> g_report_handler{false};

uint64_t make_report_token(size_t slot_idx, uint32_t target_tid) noexcept {
    uint32_t gen = (g_report_gen.fetch_add(1, std::memory_order_relaxed) + 1u) & 0x0FFFFFFFu;
    if (gen == 0)
        gen = (g_report_gen.fetch_add(1, std::memory_order_relaxed) + 1u) & 0x0FFFFFFFu;
    return (uint64_t(gen) << 36) | (uint64_t(slot_idx & 0xFu) << 32) | uint64_t(target_tid);
}

bool alloc_report_req(size_t& out_idx) noexcept {
    for (size_t i = 0; i < kReportSlots; ++i) {
        ReportReq& s = g_report_slots[i];
        if (!s.in_use.load(std::memory_order_acquire) || s.done.load(std::memory_order_acquire)) {
            s.guest = nullptr;
            s.visit = nullptr;
            s.host_visit = nullptr;
            s.arg = nullptr;
            s.done.store(false, std::memory_order_relaxed);
            s.in_use.store(true, std::memory_order_release);
            out_idx = i;
            return true;
        }
    }
    return false;
}

void ensure_report_handler() noexcept {
    if (g_report_handler.exchange(true))
        return;
    struct sigaction sa{};
    sa.sa_sigaction = [](int, siginfo_t*, void* uc) {
        uint64_t token = g_active_req.load(std::memory_order_acquire);
        if (token == 0)
            return;
        const int saved = errno;
        const uint32_t tid = static_cast<uint32_t>(syscall(SYS_gettid));
        if (static_cast<uint32_t>(token) != tid) {
            errno = saved;
            return;
        }
        if (!g_active_req.compare_exchange_strong(token, 0, std::memory_order_acq_rel)) {
            errno = saved;
            return;
        }
        ReportReq& req = g_report_slots[(token >> 32) & 0xFu];
        if (req.guest) {
            if (t_active_gate == req.guest)
                req.visit(*req.guest, uc, req.arg);
        } else if (req.host_visit) {
            req.host_visit(tid, uc, req.arg);
        }
        errno = saved;
        req.done.store(true, std::memory_order_release);
    };
    sa.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
    sigfillset(&sa.sa_mask);
    sigaction(report_signal(), &sa, nullptr);
}

enum class ReportWait { Answered, Unanswered, TimedOutAfterClaim };

ReportWait wait_report_answer(size_t slot_idx, uint64_t token) noexcept {
    ReportReq& req = g_report_slots[slot_idx];
    for (int ms = 0; ms < kReportAnswerMs && !req.done.load(std::memory_order_acquire); ++ms)
        nap_ms(1);
    if (req.done.load(std::memory_order_acquire)) {
        req.in_use.store(false, std::memory_order_release);
        return ReportWait::Answered;
    }
    uint64_t expected = token;
    if (g_active_req.compare_exchange_strong(expected, 0, std::memory_order_acq_rel)) {
        req.in_use.store(false, std::memory_order_release);
        return ReportWait::Unanswered; // handler never claimed it
    }
    for (int ms = 0; ms < 1000 && !req.done.load(std::memory_order_acquire); ++ms)
        nap_ms(1); // handler claimed it; wait for completion
    if (req.done.load(std::memory_order_acquire)) {
        req.in_use.store(false, std::memory_order_release);
        return ReportWait::Answered;
    }
    // Preserve `req` storage (in_use=true, done=false) until the late handler finishes, and stop the walk.
    return ReportWait::TimedOutAfterClaim;
}

} // namespace

bool GuestThread::visit_others(Visit visit, void* arg) noexcept {
    if (!detail::try_lock_for_visit())
        return false;
    ensure_report_handler();
    bool ok = true;
    for (GuestThread* g : mstate().live) {
        if (g == t_active_gate)
            continue;
        const uint32_t target_tid = static_cast<uint32_t>(g->tid_);
        if (target_tid == 0) {
            visit(*g, nullptr, arg);
            continue;
        }
        size_t slot_idx = 0;
        if (!alloc_report_req(slot_idx)) {
            ok = false;
            break;
        }
        ReportReq& req = g_report_slots[slot_idx];
        req.guest = g;
        req.visit = visit;
        req.arg = arg;
        const uint64_t token = make_report_token(slot_idx, target_tid);
        g_active_req.store(token, std::memory_order_release);
        pthread_kill(static_cast<pthread_t>(g->os_->pthread), report_signal());
        const ReportWait w = wait_report_answer(slot_idx, token);
        if (w == ReportWait::Unanswered) {
            visit(*g, nullptr, arg);
        } else if (w == ReportWait::TimedOutAfterClaim) {
            ok = false;
            break;
        }
    }
    loader_lock().unlock();
    return ok;
}

bool GuestThread::visit_host_thread(uint32_t tid, HostVisit visit, void* arg) noexcept {
    if (tid == 0 || !visit || tid == static_cast<uint32_t>(syscall(SYS_gettid)))
        return true;
    ensure_report_handler();
    size_t slot_idx = 0;
    if (!alloc_report_req(slot_idx))
        return false;
    ReportReq& req = g_report_slots[slot_idx];
    req.host_visit = visit;
    req.arg = arg;
    const uint64_t token = make_report_token(slot_idx, tid);
    g_active_req.store(token, std::memory_order_release);
    if (syscall(SYS_tgkill, getpid(), static_cast<pid_t>(tid), report_signal()) != 0) {
        uint64_t exp = token;
        if (g_active_req.compare_exchange_strong(exp, 0, std::memory_order_acq_rel))
            req.in_use.store(false, std::memory_order_release);
        return true;
    }
    const ReportWait w = wait_report_answer(slot_idx, token);
    if (w == ReportWait::Unanswered)
        visit(tid, nullptr, arg);
    return w != ReportWait::TimedOutAfterClaim;
}

} // namespace host
