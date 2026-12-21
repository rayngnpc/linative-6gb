// vkx's stand-in for the shared port's app/src/unwind.h, for the SmallBlock trap (smallblock_check.cpp) only: its
// guest backtrace and symbol names come from their PE loader, which vkx does not have (nativ64 loads the title). The
// trap's STOP report gets the faulting rip as a plain address.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <pthread.h>

namespace host::app {

struct GuestContext {
    uint64_t gpr[16] = {};
    uint64_t rip = 0;
    uint64_t& rsp() { return gpr[4]; }
};

// The calling thread's stack, from pthread (nativ64 threads are pthreads).
inline void current_stack_bounds(uint64_t& lo, uint64_t& hi) {
    lo = hi = 0;
    pthread_attr_t a;
    if (pthread_getattr_np(pthread_self(), &a) != 0)
        return;
    void* base = nullptr;
    size_t size = 0;
    if (pthread_attr_getstack(&a, &base, &size) == 0) {
        lo = reinterpret_cast<uint64_t>(base);
        hi = lo + size;
    }
    pthread_attr_destroy(&a);
}

// The rip, then (exact_first) nothing more: without the title's unwind tables a scan would only guess.
inline std::vector<uint64_t> backtrace(GuestContext ctx, uint64_t, uint64_t, int max_frames = 48, bool = false) {
    std::vector<uint64_t> out;
    if (max_frames > 0 && ctx.rip)
        out.push_back(ctx.rip);
    return out;
}

inline std::string describe(uint64_t va) {
    char b[32];
    std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(va));
    return b;
}

} // namespace host::app
