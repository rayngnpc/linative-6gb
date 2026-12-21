// The parts of os/clock.h that are the same on every OS.
#include "os/clock.h"

namespace host::os {

namespace {

uint64_t rdtscp() {
    unsigned aux;
    return __builtin_ia32_rdtscp(&aux);
}

// The tightest of `tries` bracketed (tsc, mono_raw_ns) reads.
void bracket(int tries, uint64_t& tsc, uint64_t& ns) {
    uint64_t width = ~0ull;
    for (int i = 0; i < tries; ++i) {
        const uint64_t a = rdtscp();
        const uint64_t t = mono_raw_ns();
        const uint64_t b = rdtscp();
        if (b - a < width) {
            width = b - a;
            tsc = a + (b - a) / 2;
            ns = t;
        }
    }
}

// 50 ms against mono_raw_ns, each end taken from the tightest of eight bracketed samples.
uint64_t calibrate_tsc_hz() {
    uint64_t c0 = 0, c1 = 0, n0 = 0, n1 = 0;
    bracket(8, c0, n0);
    sleep_ns(50'000'000);
    bracket(8, c1, n1);
    if (n1 <= n0 || c1 <= c0)
        return 1'000'000'000ull;
    return uint64_t((unsigned __int128)(c1 - c0) * 1'000'000'000ull / (n1 - n0));
}

} // namespace

uint64_t tsc_hz() {
    static const uint64_t hz = [] {
        const uint64_t os = tsc_hz_from_os();
        return os ? os : calibrate_tsc_hz();
    }();
    return hz;
}

} // namespace host::os
