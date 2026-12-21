// Fixes from a player's RTX 3080 patch (nativ64-ampere-sm86-fixes): the CPU translation counter the watchdog reads,
// the indirect guard's per-axis caps, and the programs translated without GVN kill fences.
#include "app/translation_kill_fences.h"
#include "gfx/indirect_guard_caps.h"
#include "gfx/memory/compile_activity.h"

#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
} // namespace

int main() {
    using namespace host::gfx;
    {
        const uint32_t in0 = memory::compiles_in_flight.load();
        const uint64_t done0 = memory::compiles_finished.load();
        {
            const memory::ScopedCompileActivity a;
            check(memory::compiles_in_flight.load() == in0 + 1, "a translation counts as in flight");
            {
                const memory::ScopedCompileActivity b;
                check(memory::compiles_in_flight.load() == in0 + 2, "nested work counts twice");
            }
            check(memory::compiles_finished.load() == done0 + 1, "the inner one finished");
        }
        check(memory::compiles_in_flight.load() == in0 && memory::compiles_finished.load() == done0 + 2,
              "both finished, none left in flight");
    }
    {
        // An RTX 30-class device: X up to 2^31-1, Y and Z 65535.
        const uint32_t device[3] = {2147483647u, 65535u, 65535u};
        uint32_t cap[3] = {UINT32_MAX, UINT32_MAX, UINT32_MAX};
        clamp_indirect_guard_dispatch_caps(cap, device);
        check(cap[0] == 2147483647u && cap[1] == 65535u && cap[2] == 65535u, "caps follow the device");
        check(uint64_t(40000u) * 4u <= cap[0], "a wave-scaled X past 65535 passes the guard");
        uint32_t tight[3] = {1000u, 10u, 70000u};
        clamp_indirect_guard_dispatch_caps(tight, device);
        check(tight[0] == 1000u && tight[1] == 10u && tight[2] == 65535u, "a tighter sentinel cap is kept");
        const uint32_t zero[3] = {0u, 0u, 0u};
        uint32_t c2[3] = {5u, 5u, 5u};
        clamp_indirect_guard_dispatch_caps(c2, zero);
        check(c2[0] == 1u && c2[1] == 1u && c2[2] == 1u, "a missing device limit counts as 1, never 0");
    }
    {
        using host::app::kill_fences_exempt;
        static_assert(kill_fences_exempt(0xeaa0effdca4cea07ull) && kill_fences_exempt(0x8adb8f8218454d6bull));
        const uint64_t listed[] = {0xeaa0effdca4cea07ull, 0x330ba4112869db7full, 0xca0e9e43369a968eull,
                                   0xdece64119d195f11ull, 0xbc89f1189cb646aaull, 0x12bb61acfbc658daull,
                                   0x86fafd676e28db49ull, 0x82ca64de98e205a6ull, 0xca15f224a44959a7ull,
                                   0xe6359ac2133566e1ull, 0xb21ad0109bc5ffb6ull, 0xdac439545c19c9b5ull,
                                   0x8adb8f8218454d6bull};
        int n = 0;
        for (uint64_t h : listed)
            n += kill_fences_exempt(h);
        check(n == 13, "the 13 ped skinning programs are exempt");
        check(!kill_fences_exempt(0) && !kill_fences_exempt(0x5643409033317777ull) &&
                  !kill_fences_exempt(0xeaa0effdca4cea06ull),
              "other programs keep their fences");
    }
    if (failures)
        return 1;
    std::puts("ampere_fixes_test: ok");
    return 0;
}
