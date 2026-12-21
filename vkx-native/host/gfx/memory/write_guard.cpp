// OS-independent commit-contract write guard core: completed-write ring, level lock, and per-thread step state.
#include "gfx/memory/write_guard.h"
#include "gfx/memory/write_guard_core.h"

#include "os/thread.h"
#include "os/wait.h"

#include <atomic>

namespace host::gfx::memory::guard {

namespace {

std::atomic<uint32_t> g_level_lock{0};
std::atomic<void (*)()> g_promotion_hook{nullptr};
std::atomic<uint64_t (*)(uint64_t)> g_frame_lookup{nullptr};
std::atomic<uint64_t> g_protect_failures{0};
std::atomic<uint64_t> g_protects{0};

constexpr size_t kRing = 1u << 16;
struct Slot {
    std::atomic<uint64_t> address{0};
    uint64_t writer = 0;
    uint32_t frame = 0, gen = 0;
};
Slot g_ring[kRing];
std::atomic<uint64_t> g_head{0};
std::atomic<uint64_t> g_tail{0};
std::atomic<uint64_t> g_dropped{0};
std::atomic<uint64_t> g_total{0};

struct Pending {
    uint64_t address = 0, rip = 0;
    uint64_t frame = 0;
};
constexpr int kPendingMax = 4;
thread_local Pending t_pending[kPendingMax];
thread_local int t_pending_n = 0;
thread_local uint64_t t_retry_addr = 0;
thread_local uint64_t t_retry_rip = 0;
thread_local uint32_t t_retry_n = 0;

void publish(const Pending& p) {
    uint64_t slot = g_head.load(std::memory_order_acquire);
    do {
        if (slot - g_tail.load(std::memory_order_acquire) >= kRing) {
            g_dropped.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    } while (!g_head.compare_exchange_weak(slot, slot + 1, std::memory_order_acq_rel));
    Slot& s = g_ring[slot % kRing];
    s.writer = p.rip;
    s.frame = static_cast<uint32_t>(p.frame);
    s.gen = static_cast<uint32_t>(p.frame >> 32);
    s.address.store(p.address, std::memory_order_release);
}

void nap(uint64_t ns) {
    static const std::atomic<uint32_t> never{0};
    os::wait_u32(never, 0, ns);
}

} // namespace

namespace core {

void level_lock() {
    uint32_t c = 0;
    if (g_level_lock.compare_exchange_strong(c, 1, std::memory_order_acquire))
        return;
    if (c != 2)
        c = g_level_lock.exchange(2, std::memory_order_acquire);
    while (c != 0) {
        os::wait_u32(g_level_lock, 2, 0);
        c = g_level_lock.exchange(2, std::memory_order_acquire);
    }
}

void level_unlock() {
    if (g_level_lock.exchange(0, std::memory_order_release) == 2)
        os::wake_one(g_level_lock);
}

void run_promotion_hook() {
    if (auto* hook = g_promotion_hook.load(std::memory_order_acquire))
        hook();
}

uint64_t frame_of(uint64_t va) {
    auto* fn = g_frame_lookup.load(std::memory_order_acquire);
    return fn ? fn(va) : 0;
}

void count_protect() {
    g_protects.fetch_add(1, std::memory_order_relaxed);
}

void count_protect_failure() {
    g_protect_failures.fetch_add(1, std::memory_order_relaxed);
}

void count_fault() {
    g_total.fetch_add(1, std::memory_order_relaxed);
}

void step_then_publish(uint64_t addr, uint64_t rip) {
    const Pending p{addr, rip, frame_of(addr)};
    if (t_pending_n < kPendingMax)
        t_pending[t_pending_n++] = p;
    else
        publish(p);
}

bool publish_stepped() {
    if (!t_pending_n)
        return false;
    for (int i = 0; i < t_pending_n; ++i)
        publish(t_pending[i]);
    t_pending_n = 0;
    return true;
}

bool retry_unexplained(uint64_t addr, uint64_t rip) {
    if (addr != t_retry_addr || rip != t_retry_rip) {
        t_retry_addr = addr;
        t_retry_rip = rip;
        t_retry_n = 1;
        return true;
    }
    if (++t_retry_n < 2048u) {
        if (t_retry_n >= 64u)
            nap(100000);
        else if (t_retry_n >= 4u)
            os::yield_thread();
        return true;
    }
    t_retry_n = 0;
    return false;
}

void reset_retry() {
    t_retry_n = 0;
}

} // namespace core

void set_frame_lookup(uint64_t (*fn)(uint64_t va)) {
    g_frame_lookup.store(fn, std::memory_order_release);
}

void set_promotion_hook_for_test(void (*fn)()) {
    g_promotion_hook.store(fn, std::memory_order_release);
}

uint64_t protect_failures() {
    return g_protect_failures.load();
}

uint64_t mprotect_calls() {
    return g_protects.load();
}

size_t take_faults(Fault* out, size_t max) {
    size_t n = 0;
    const uint64_t head = g_head.load(std::memory_order_acquire);
    uint64_t tail = g_tail.load(std::memory_order_relaxed);
    while (n < max && tail < head) {
        Slot& s = g_ring[tail % kRing];
        uint64_t a;
        while ((a = s.address.load(std::memory_order_acquire)) == 0) {
        }
        out[n++] = {a, s.writer, s.frame, s.gen};
        s.address.store(0, std::memory_order_relaxed);
        g_tail.store(++tail, std::memory_order_release);
    }
    return n;
}

uint64_t dropped_faults() {
    return g_dropped.load();
}

uint64_t total_faults() {
    return g_total.load();
}

} // namespace host::gfx::memory::guard
