#include "os/fault.h"

#include <dlfcn.h>
#include <execinfo.h>
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <mutex>

namespace host::os {

namespace {

constexpr int kMaxObservers = 8;
constexpr long long kTrapFlag = 0x100;
std::atomic<FaultObserver> g_observers[kMaxObservers];
std::atomic<int> g_count{0};
struct Owner {
    std::atomic<AccessFaultHandler> on_fault{nullptr};
    std::atomic<StepHandler> on_step{nullptr};
};
Owner g_owners[kMaxObservers];
std::atomic<int> g_owner_count{0};
std::mutex g_add_mu; // registrations; the handlers read without it
struct sigaction g_prev{};
struct sigaction g_prev_trap{};

void write_all(const char* s, size_t n) {
    while (n) {
        const ssize_t w = ::write(2, s, n);
        if (w <= 0)
            return;
        s += w;
        n -= size_t(w);
    }
}

void chain(const struct sigaction& prev, int sig, siginfo_t* si, void* uctx, bool& done) {
    done = true;
    if (prev.sa_flags & SA_SIGINFO) {
        if (prev.sa_sigaction) {
            prev.sa_sigaction(sig, si, uctx);
            return;
        }
    } else if (prev.sa_handler != SIG_DFL && prev.sa_handler != SIG_IGN) {
        prev.sa_handler(sig);
        return;
    }
    done = false;
}

void on_trap(int sig, siginfo_t* si, void* uctx) {
    auto* uc = static_cast<ucontext_t*>(uctx);
    for (int i = 0, n = g_owner_count.load(std::memory_order_acquire); i < n; ++i)
        if (StepHandler fn = g_owners[i].on_step.load(std::memory_order_acquire); fn && fn()) {
            uc->uc_mcontext.gregs[REG_EFL] &= ~kTrapFlag;
            return;
        }
    bool done = false;
    chain(g_prev_trap, sig, si, uctx, done);
    if (!done) {
        signal(sig, SIG_DFL);
        raise(sig);
    }
}

void on_segv(int sig, siginfo_t* si, void* uctx) {
    auto* uc = static_cast<ucontext_t*>(uctx);
    const auto addr = reinterpret_cast<uint64_t>(si->si_addr);
    const auto rip = static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]);
    AccessFault f;
    f.addr = addr;
    f.rip = rip;
    f.write = (uc->uc_mcontext.gregs[REG_ERR] & 2) != 0;
    for (int i = 0, n = g_owner_count.load(std::memory_order_acquire); i < n; ++i)
        if (AccessFaultHandler fn = g_owners[i].on_fault.load(std::memory_order_acquire); fn && fn(f)) {
            if (f.step)
                uc->uc_mcontext.gregs[REG_EFL] |= kTrapFlag;
            return;
        }
    for (int i = g_count.load(std::memory_order_acquire); i-- > 0;)
        if (FaultObserver fn = g_observers[i].load(std::memory_order_acquire); fn && fn(addr, rip))
            return;
    // Not ours: the previous handler (the GPU memory component's write guard, or the default action).
    bool done = false;
    chain(g_prev, sig, si, uctx, done);
    if (done)
        return;
    // Nobody's: name the access and the instruction before dying, since a core of this process may not be kept.
    Dl_info di{};
    const bool named = dladdr(reinterpret_cast<void*>(rip), &di) && di.dli_fname;
    char msg[512];
    const int n = std::snprintf(
        msg, sizeof msg,
        "[host] FATAL: signal %d at address 0x%llx by the instruction at 0x%llx (%s+0x%llx); backtrace:\n", sig,
        static_cast<unsigned long long>(addr), static_cast<unsigned long long>(rip), named ? di.dli_fname : "?",
        static_cast<unsigned long long>(named ? rip - reinterpret_cast<uint64_t>(di.dli_fbase) : rip));
    write_all(msg, size_t(n));
    void* frames[32];
    backtrace_symbols_fd(frames, backtrace(frames, 32), 2);
    signal(sig, SIG_DFL);
    raise(sig);
}

void install_segv_once() {
    static const bool installed = [] {
        struct sigaction sa{};
        sa.sa_sigaction = &on_segv;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGSEGV, &sa, &g_prev);
        return true;
    }();
    (void)installed;
}

} // namespace

void add_access_fault_handler(AccessFaultHandler on_fault, StepHandler on_step) {
    std::lock_guard lk(g_add_mu);
    const int i = g_owner_count.load(std::memory_order_relaxed);
    if (i >= kMaxObservers)
        return;
    if (on_step) {
        static const bool trap_installed = [] {
            struct sigaction st{};
            st.sa_sigaction = &on_trap;
            st.sa_flags = SA_SIGINFO | SA_NODEFER;
            sigemptyset(&st.sa_mask);
            sigaction(SIGTRAP, &st, &g_prev_trap);
            return true;
        }();
        (void)trap_installed;
    }
    g_owners[i].on_step.store(on_step, std::memory_order_release);
    g_owners[i].on_fault.store(on_fault, std::memory_order_release);
    g_owner_count.store(i + 1, std::memory_order_release);
    install_segv_once();
}

void add_fault_observer(FaultObserver fn) {
    std::lock_guard lk(g_add_mu);
    const int i = g_count.load(std::memory_order_relaxed);
    if (i >= kMaxObservers)
        return;
    g_observers[i].store(fn, std::memory_order_release);
    g_count.store(i + 1, std::memory_order_release);
    install_segv_once();
}

void set_unclaimed_exception_hook(UnclaimedExceptionHook) {}

void set_stub_fault_handler(StubFaultHandler) {}

} // namespace host::os
