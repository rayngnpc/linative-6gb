// The timeline's clock: rdtscp ticks, their rate (os::tsc_hz), and the (tsc, monotonic) anchors that map them to the
// events.log clock. The host's QueryPerformanceCounter/Frequency (platform/win32) are these.
#include "diag/diag.h"
#include "diag/timeline_internal.h"

#include "os/clock.h"

namespace diag::tl {

namespace {

// The tightest of `tries` bracketed (tsc, monotonic ns) reads.
void bracket(int tries, uint64_t& tsc, uint64_t& ns, uint64_t& width) {
    width = ~0ull;
    for (int i = 0; i < tries; ++i) {
        const uint64_t a = now();
        const uint64_t t = host::os::mono_ns();
        const uint64_t b = now();
        if (b - a < width) {
            width = b - a;
            tsc = a + (b - a) / 2;
            ns = t;
        }
    }
}

// The in-process anchor (a seqlock: written by calibrate(), read by any thread).
std::atomic<uint32_t> g_anchor_seq{0};
uint64_t g_anchor_tsc = 0, g_anchor_ns = 0;
// The in-process GPU clock (the same seqlock shape: written by gpu_calib, read by gpu_tsc_of and gpu_ns_of_mono):
// the latest calibration's GPU ns and monotonic time, and the slope (GPU ns per monotonic ns) from the oldest of the
// last kGpuFits calibrations (8 s at gfx's 250 ms: a 1 us deviation at each end is 0.25 ppm), so it follows drift.
std::atomic<uint32_t> g_gpu_seq{0};
uint64_t g_gpu_ns = 0, g_gpu_mono_ns = 0;
double g_gpu_slope = 1.0;
Record g_gpu_cal_first{}, g_gpu_cal_last{};
bool g_gpu_has_cal = false;
constexpr uint32_t kGpuFits = 32;
struct GpuFit {
    uint64_t gpu_ns, mono_ns;
};
GpuFit g_gpu_fits[kGpuFits]; // written under g_gpu_write
uint32_t g_gpu_fit_n = 0;
std::atomic_flag g_gpu_write = ATOMIC_FLAG_INIT;

} // namespace

uint64_t detail::init_tsc_hz() {
    const uint64_t hz = host::os::tsc_hz();
    detail::g_tsc_hz.store(hz, std::memory_order_relaxed);
    return hz;
}

ClockPair clock_pair() {
    ClockPair p{};
    bracket(4, p.tsc, p.mono_ns, p.width);
    return p;
}

void calibrate() {
    const ClockPair p = clock_pair();
    const uint32_t s = g_anchor_seq.load(std::memory_order_relaxed);
    g_anchor_seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    g_anchor_tsc = p.tsc;
    g_anchor_ns = p.mono_ns;
    g_anchor_seq.store(s + 2, std::memory_order_release);
    detail::push(detail::ring(), p.tsc, p.mono_ns, 0, Kind::Calib, 0, p.width);
}

uint64_t mono_ns_of(uint64_t tsc) {
    uint64_t at, ns;
    for (;;) {
        const uint32_t s = g_anchor_seq.load(std::memory_order_acquire);
        at = g_anchor_tsc;
        ns = g_anchor_ns;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!(s & 1) && g_anchor_seq.load(std::memory_order_relaxed) == s)
            break;
    }
    if (!at) { // no anchor yet: take one without a record
        const ClockPair p = clock_pair();
        at = p.tsc;
        ns = p.mono_ns;
    }
    const uint64_t hz = tsc_hz();
    if (tsc >= at)
        return ns + uint64_t((unsigned __int128)(tsc - at) * 1000000000ull / hz);
    const uint64_t back = uint64_t((unsigned __int128)(at - tsc) * 1000000000ull / hz);
    return ns > back ? ns - back : 0;
}

namespace detail {
void reset_gpu_anchor() {
    while (g_gpu_write.test_and_set(std::memory_order_acquire)) {
    }
    g_gpu_fit_n = 0;
    const uint32_t s = g_gpu_seq.load(std::memory_order_relaxed);
    g_gpu_seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    g_gpu_ns = 0;
    g_gpu_mono_ns = 0;
    g_gpu_slope = 1.0;
    g_gpu_cal_first = {};
    g_gpu_cal_last = {};
    g_gpu_has_cal = false;
    g_gpu_seq.store(s + 2, std::memory_order_release);
    g_gpu_write.clear(std::memory_order_release);
}

void set_gpu_anchor(uint64_t mono_ns, uint64_t gpu_ticks, uint32_t period_ps, uint64_t max_deviation_ns,
                    uint16_t clock_id) {
    while (g_gpu_write.test_and_set(std::memory_order_acquire)) {
    }
    const uint64_t gpu_ns = uint64_t((unsigned __int128)gpu_ticks * period_ps / 1000);
    // A GPU clock that went backwards or a fit far from 1 (a reset, a test's made-up clock): start the history again.
    const GpuFit& far = g_gpu_fits[g_gpu_fit_n > kGpuFits ? g_gpu_fit_n % kGpuFits : 0];
    double slope = 1.0;
    if (g_gpu_fit_n && mono_ns > far.mono_ns + 100'000'000 && gpu_ns > far.gpu_ns) {
        slope = double(gpu_ns - far.gpu_ns) / double(mono_ns - far.mono_ns);
        if (slope < 0.999 || slope > 1.001)
            g_gpu_fit_n = 0, slope = 1.0;
    } else if (g_gpu_fit_n && (gpu_ns <= g_gpu_ns || mono_ns <= g_gpu_mono_ns)) {
        g_gpu_fit_n = 0;
    } else if (g_gpu_fit_n) {
        slope = g_gpu_slope; // too close to the far end for a better one
    }
    const bool restarted = (g_gpu_fit_n == 0);
    g_gpu_fits[g_gpu_fit_n++ % kGpuFits] = {gpu_ns, mono_ns};
    const Record rec{mono_ns, gpu_ticks, period_ps, uint16_t(Kind::GpuCalib), clock_id, max_deviation_ns};
    const uint32_t s = g_gpu_seq.load(std::memory_order_relaxed);
    g_gpu_seq.store(s + 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    g_gpu_ns = gpu_ns;
    g_gpu_mono_ns = mono_ns;
    g_gpu_slope = slope;
    if (restarted || !g_gpu_has_cal || g_gpu_cal_first.aux != clock_id)
        g_gpu_cal_first = rec;
    g_gpu_cal_last = rec;
    g_gpu_has_cal = true;
    g_gpu_seq.store(s + 2, std::memory_order_release);
    g_gpu_write.clear(std::memory_order_release);
}

size_t gpu_calib_records(Record* out, size_t max) {
    if (!out || max == 0)
        return 0;
    Record first{}, last{};
    bool has = false;
    for (;;) {
        const uint32_t s = g_gpu_seq.load(std::memory_order_acquire);
        has = g_gpu_has_cal;
        first = g_gpu_cal_first;
        last = g_gpu_cal_last;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!(s & 1) && g_gpu_seq.load(std::memory_order_relaxed) == s)
            break;
    }
    if (!has)
        return 0;
    if (max >= 2 && first.t1 != last.t1 && first.aux == last.aux) {
        out[0] = first;
        out[1] = last;
        return 2;
    }
    out[0] = last;
    return 1;
}
} // namespace detail

namespace {
// The GPU clock's latest point and slope, consistent (false: no calibration yet).
bool gpu_fit(uint64_t* g, uint64_t* m, double* slope) {
    for (;;) {
        const uint32_t s = g_gpu_seq.load(std::memory_order_acquire);
        *g = g_gpu_ns;
        *m = g_gpu_mono_ns;
        *slope = g_gpu_slope;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!(s & 1) && g_gpu_seq.load(std::memory_order_relaxed) == s)
            return *m != 0;
    }
}
} // namespace

bool gpu_ns_of_mono(uint64_t mono_ns, uint64_t* gpu_ns) {
    uint64_t g, m;
    double slope;
    if (!gpu_fit(&g, &m, &slope))
        return false;
    *gpu_ns = uint64_t(int64_t(g) + int64_t(double(int64_t(mono_ns - m)) * slope));
    return true;
}

bool gpu_tsc_of(uint64_t gpu_ns, uint64_t* tsc) {
    uint64_t g, m;
    double slope;
    if (!gpu_fit(&g, &m, &slope))
        return false;
    // The GPU time's monotonic time, then back through the CPU anchor: tsc = t + (mono - mono_ns_of(t)) x hz.
    const int64_t mono = int64_t(m) + int64_t(double(int64_t(gpu_ns - g)) / slope);
    const uint64_t at = now();
    const int64_t d_ns = mono - int64_t(mono_ns_of(at));
    *tsc = uint64_t(__int128(at) + (__int128)d_ns * (__int128)tsc_hz() / 1000000000);
    return true;
}

uint64_t run_us_of(uint64_t tsc) {
    const uint64_t ns = mono_ns_of(tsc), origin = clock_origin_ns();
    return ns > origin ? (ns - origin) / 1000 : 0;
}

} // namespace diag::tl
