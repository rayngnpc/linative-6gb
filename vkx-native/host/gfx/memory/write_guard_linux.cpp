#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "diag/diag.h"
#include "gfx/memory/write_guard.h"
#include "gfx/memory/write_guard_core.h"

#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>

#include "mem/xmem.h"

namespace host::gfx::memory::guard {

namespace {

constexpr uint64_t kSub = 0x1000;

struct Bitmap {
    uint64_t base = 0, end = 0;
    std::atomic<uint64_t>* armed = nullptr;
    std::atomic<uint64_t>* guarded = nullptr;
};
Bitmap g_maps[3];
bool g_installed = false;
struct sigaction g_prev_segv{};
struct sigaction g_prev_trap{};

constexpr long long kTrapFlag = 0x100;

void on_trap(int sig, siginfo_t* si, void* ucv) {
    auto* uc = static_cast<ucontext_t*>(ucv);
    if (core::publish_stepped()) {
        uc->uc_mcontext.gregs[REG_EFL] &= ~kTrapFlag;
        return;
    }
    if (g_prev_trap.sa_flags & SA_SIGINFO) {
        if (g_prev_trap.sa_sigaction) {
            g_prev_trap.sa_sigaction(sig, si, ucv);
            return;
        }
    } else if (g_prev_trap.sa_handler != SIG_DFL && g_prev_trap.sa_handler != SIG_IGN) {
        g_prev_trap.sa_handler(sig);
        return;
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

void step_then_publish(ucontext_t* uc, uint64_t addr) {
    core::step_then_publish(addr, static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]));
    uc->uc_mcontext.gregs[REG_EFL] |= kTrapFlag;
}

Bitmap* map_of(uint64_t va) {
    for (auto& m : g_maps)
        if (va >= m.base && va < m.end)
            return &m;
    return nullptr;
}

void* reserve_bits(uint64_t bytes_covered) {
    uint64_t bytes = bytes_covered / kSub / 8;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        DIAG_STOP(host_stop, 1, "component=write_guard why=bitmap_reserve_failed bytes=%llu os_error=%d",
                  static_cast<unsigned long long>(bytes), errno);
    }
    return p;
}

void on_segv(int sig, siginfo_t* si, void* ucv) {
    auto* uc = static_cast<ucontext_t*>(ucv);
    uint64_t addr = reinterpret_cast<uint64_t>(si->si_addr);
    Bitmap* m = map_of(addr);
    if (m && (uc->uc_mcontext.gregs[REG_ERR] & 2)) {
        uint64_t i = (addr - m->base) / kSub;
        uint64_t bit = 1ull << (i & 63);
        if (m->guarded[i >> 6].load(std::memory_order_acquire) & bit) {
            core::level_lock();
            if (m->guarded[i >> 6].load(std::memory_order_acquire) & bit) {
                if (syscall(SYS_mprotect, addr & ~(kSub - 1), kSub, PROT_READ | PROT_WRITE) != 0)
                    core::count_protect_failure();
                core::run_promotion_hook();
                m->guarded[i >> 6].fetch_and(~bit, std::memory_order_acq_rel);
                core::level_unlock();
                core::reset_retry();
                core::count_fault();
                step_then_publish(uc, addr);
                return;
            }
            core::level_unlock();
        }
    }
    if (m) {
        uint64_t i = (addr - m->base) / kSub;
        if (m->armed[i >> 6].load(std::memory_order_acquire) & (1ull << (i & 63))) {
            if (core::retry_unexplained(addr, static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP])))
                return;
        }
    }
    if (g_prev_segv.sa_flags & SA_SIGINFO) {
        if (g_prev_segv.sa_sigaction) {
            g_prev_segv.sa_sigaction(sig, si, ucv);
            return;
        }
    } else if (g_prev_segv.sa_handler != SIG_DFL && g_prev_segv.sa_handler != SIG_IGN) {
        g_prev_segv.sa_handler(sig);
        return;
    }
    signal(sig, SIG_DFL);
}

template <typename F> void each_word(uint64_t va, uint64_t n, F f) {
    Bitmap* m = map_of(va);
    if (!m || !n || va + n * kSub > m->end)
        return;
    uint64_t i = (va - m->base) / kSub;
    uint64_t rem = n;
    while (rem > 0) {
        uint64_t w = i >> 6;
        uint64_t bit = i & 63;
        uint64_t take = std::min(rem, 64 - bit);
        uint64_t mask = (take == 64) ? ~0ull : (((1ull << take) - 1) << bit);
        f(*m, w, mask);
        i += take;
        rem -= take;
    }
}

void protect_or_stop(uint64_t va, uint64_t bytes, int prot) {
    core::count_protect();
    if (mprotect(reinterpret_cast<void*>(va), bytes, prot) != 0) {
        DIAG_STOP(host_stop, 1, "component=write_guard why=mprotect_failed va=%#llx bytes=%#llx prot=%d os_error=%d",
                  static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes), prot, errno);
    }
}

} // namespace

void install() {
    if (g_installed)
        return;
    using namespace host::mem;
    g_maps[0] = {kLowWindowBase, kLowWindowEnd, nullptr, nullptr};
    g_maps[1] = {kGpuWindowBase, kGpuWindowEnd, nullptr, nullptr};
    g_maps[2] = {kCpuWindowBase, kCpuWindowEnd, nullptr, nullptr};
    for (auto& m : g_maps) {
        m.armed = static_cast<std::atomic<uint64_t>*>(reserve_bits(m.end - m.base));
        m.guarded = static_cast<std::atomic<uint64_t>*>(reserve_bits(m.end - m.base));
    }
    struct sigaction sa{};
    sa.sa_sigaction = on_segv;
    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &g_prev_segv);
    struct sigaction st{};
    st.sa_sigaction = on_trap;
    st.sa_flags = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&st.sa_mask);
    sigaction(SIGTRAP, &st, &g_prev_trap);
    g_installed = true;
}

bool installed() {
    return g_installed;
}

void uninstall() {
    if (!g_installed)
        return;
    sigaction(SIGSEGV, &g_prev_segv, nullptr);
    sigaction(SIGTRAP, &g_prev_trap, nullptr);
    for (auto& m : g_maps) {
        uint64_t bytes = (m.end - m.base) / kSub / 8;
        munmap(m.armed, bytes);
        munmap(m.guarded, bytes);
        m = {};
    }
    g_installed = false;
}

void set_level(uint64_t va, uint64_t n, Level level) {
    if (!g_installed || !n)
        return;
    core::LevelLock lk;
    if (level == Level::ReadWrite) {
        bool any = false;
        each_word(va, n, [&](Bitmap& m, uint64_t w, uint64_t mask) {
            if (m.guarded[w].load(std::memory_order_acquire) & mask)
                any = true;
        });
        if (any)
            protect_or_stop(va, n * kSub, PROT_READ | PROT_WRITE);
        each_word(va, n, [&](Bitmap& m, uint64_t w, uint64_t mask) {
            m.guarded[w].fetch_and(~mask, std::memory_order_acq_rel);
        });
        return;
    }
    each_word(va, n, [&](Bitmap& m, uint64_t w, uint64_t mask) {
        m.armed[w].fetch_or(mask);
        m.guarded[w].fetch_or(mask);
    });
    protect_or_stop(va, n * kSub, PROT_READ);
    each_word(va, n, [&](Bitmap& m, uint64_t w, uint64_t mask) { m.guarded[w].fetch_or(mask); });
}

void forget_pages(uint64_t va, uint64_t n) {
    if (!g_installed || !n)
        return;
    core::LevelLock lk;
    each_word(va, n, [](Bitmap& m, uint64_t w, uint64_t mask) {
        if (!(m.armed[w].load(std::memory_order_acquire) & mask))
            return;
        m.guarded[w].fetch_and(~mask);
        m.armed[w].fetch_and(~mask);
    });
}

Level level_of(uint64_t va) {
    if (!g_installed)
        return Level::ReadWrite;
    Bitmap* m = map_of(va);
    if (!m)
        return Level::ReadWrite;
    uint64_t i = (va - m->base) / kSub, bit = 1ull << (i & 63);
    return (m->guarded[i >> 6].load() & bit) ? Level::ReadOnly : Level::ReadWrite;
}

bool any_guarded(uint64_t va, uint64_t n) {
    if (!g_installed || !n)
        return false;
    bool any = false;
    each_word(va, n, [&](Bitmap& m, uint64_t w, uint64_t mask) {
        if (m.guarded[w].load(std::memory_order_acquire) & mask)
            any = true;
    });
    return any;
}

} // namespace host::gfx::memory::guard
