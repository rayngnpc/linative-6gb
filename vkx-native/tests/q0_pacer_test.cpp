// vkx's low-latency pacer for queue 0 (gfx/q0_pacer_law.h), without a device: the law's arithmetic against Mesa's
// radv_anti_lag.c by hand, a closed loop with a GPU-bound and a CPU-bound title (the backlog drains, the frame rate
// holds, a CPU-bound title never sleeps), a step in GPU cost, the stale and cap guards. Also the ledger's per-queue
// smallest submit-to-start delay and q0's busy time as a union of spans (gfx/gpu_ledger.h).
#include "gfx/gpu_ledger.h"
#include "gfx/q0_pacer_law.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <vector>

using namespace host::gfx;

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x);                                                        \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr uint64_t kMs = 1'000'000;

// Mesa's frame_time_cb and get_wait_time, step by step, for one frame.
void law_arithmetic() {
    Q0PacerLaw law;
    const uint64_t t0 = 1000 * kMs;
    CHECK(law.input(t0) == t0); // no frame yet: nothing held
    law.frame({10 * kMs, 4 * int64_t(kMs)}, t0 + 1);
    // expected 0, current 14 ms: dev = 14/8 = 1.75 ms; avg = 10/2 = 5 ms; qd = -0/4 + 4/2 = 2 ms
    CHECK(law.deviation_ns() == 1'750'000);
    CHECK(law.avg_frame_ns() == 5'000'000);
    CHECK(law.queuing_delay_ns() == 2'000'000);
    // wait = 5 + 2 - min(1.75, 1) = 6 ms
    CHECK(law.wait_ns() == 6'000'000);
    law.frame({10 * kMs, 0}, t0 + 2);
    // expected 7, current 10: dev = 1.75 + (3 - 1.75)/8 = 1.90625; avg = 7.5; qd = -2/4 + 0 = -0.5
    CHECK(law.deviation_ns() == 1'906'250);
    CHECK(law.avg_frame_ns() == 7'500'000);
    CHECK(law.queuing_delay_ns() == -500'000);
    CHECK(law.wait_ns() == 6'000'000); // 7.5 - 0.5 - 1
    // the next input is one wait after the previous one (anchored at t0)
    CHECK(law.input(t0 + 3) == t0 + 6 * kMs);
    // an input that comes after its deadline anchors at its own time
    CHECK(law.input(t0 + 20 * kMs) == t0 + 12 * kMs);
    CHECK(law.input(t0 + 21 * kMs) == t0 + 26 * kMs);
    // a frame time of 0 (nothing measured) moves only the queuing delay
    const int64_t avg = law.avg_frame_ns(), dev = law.deviation_ns();
    law.frame({0, 8 * int64_t(kMs)}, t0 + 22 * kMs);
    CHECK(law.avg_frame_ns() == avg && law.deviation_ns() == dev);
    CHECK(law.queuing_delay_ns() == 125'000 + 4'000'000);
    // a negative delay (clock map) is taken as 0
    Q0PacerLaw l2;
    l2.frame({10 * kMs, -3 * int64_t(kMs)}, 1);
    CHECK(l2.queuing_delay_ns() == 0);
}

// Frames stop coming: after a second without one the law holds nothing and starts over.
void stale_and_caps() {
    Q0PacerLaw law;
    uint64_t t = 1000 * kMs;
    for (int i = 0; i < 20; ++i) {
        law.frame({16 * kMs, 2 * int64_t(kMs)}, t);
        law.input(t);
        t += 16 * kMs;
    }
    CHECK(law.wait_ns() > 10 * int64_t(kMs));
    t += 2000 * kMs;
    CHECK(law.input(t) == t);
    CHECK(law.resets() == 1);
    CHECK(law.avg_frame_ns() == 0);
    CHECK(law.input(t + kMs) == t + kMs); // still no frame since the reset
    // a stall: a frame of seconds and a delay of seconds never hold the simulation for more than the cap
    law.frame({5000 * kMs, 3000 * int64_t(kMs)}, t + 2 * kMs);
    for (int i = 0; i < 5; ++i)
        law.frame({5000 * kMs, 3000 * int64_t(kMs)}, t + 2 * kMs);
    CHECK(law.wait_ns() <= Q0PacerLaw::kFrameCapNs);
    const uint64_t now = t + 3 * kMs;
    const uint64_t d = law.input(now);
    CHECK(d <= now + uint64_t(Q0PacerLaw::kFrameCapNs));
}

// A title on one CPU thread and q0, in simulated time. Frame i: the simulation starts at in_i (the pacer's deadline,
// and no earlier than `frames_in_flight` frames after the GPU finished frame i - frames_in_flight, the title's own
// throttle), takes cpu_ns, then submits; q0 runs it after the frame before (gpu_ns of busy time). The ledger's row for
// a frame comes when the GPU has finished it.
struct Loop {
    uint64_t cpu_ns, gpu_ns;
    bool paced;
    uint32_t frames_in_flight = 3;
    Q0PacerLaw law;
    std::vector<uint64_t> in, submit, start, end;
    size_t delivered = 0;
    uint64_t slept_total = 0;
    uint64_t gpu_of(size_t i) const { return gpu_cost ? gpu_cost(i) : gpu_ns; }
    uint64_t (*gpu_cost)(size_t) = nullptr;

    void run(size_t n) {
        uint64_t cpu = 1000 * kMs;
        for (size_t i = 0; i < n; ++i) {
            if (i >= frames_in_flight)
                cpu = std::max(cpu, end[i - frames_in_flight]);
            // frames the GPU has finished by now reach the law (completion thread)
            while (delivered < i && end[delivered] <= cpu) {
                const int64_t d = int64_t(start[delivered]) - int64_t(submit[delivered]);
                law.frame({gpu_of(delivered), d}, end[delivered]);
                ++delivered;
            }
            if (paced) {
                const uint64_t deadline = law.input(cpu);
                if (deadline > cpu) {
                    slept_total += deadline - cpu;
                    cpu = deadline;
                }
            }
            in.push_back(cpu);
            cpu += cpu_ns;
            submit.push_back(cpu);
            const uint64_t s = std::max(cpu, i ? end[i - 1] : 0);
            start.push_back(s);
            end.push_back(s + gpu_of(i));
        }
    }
    // mean over frames [a, b)
    double latency_ms(size_t a, size_t b) const { // simulation start to the GPU done
        double s = 0;
        for (size_t i = a; i < b; ++i)
            s += double(end[i] - in[i]);
        return s / double(b - a) / 1e6;
    }
    double delay_ms(size_t a, size_t b) const { // submit to start
        double s = 0;
        for (size_t i = a; i < b; ++i)
            s += double(start[i] - submit[i]);
        return s / double(b - a) / 1e6;
    }
    double period_ms(size_t a, size_t b) const { return double(end[b - 1] - end[a]) / double(b - 1 - a) / 1e6; }
};

void gpu_bound() {
    // 8 ms of simulation and recording, 16 ms of GPU: three frames in flight queue two frames on q0 unpaced.
    Loop off{8 * kMs, 16 * kMs, false};
    Loop on{8 * kMs, 16 * kMs, true};
    off.run(600);
    on.run(600);
    const double lat_off = off.latency_ms(300, 600), lat_on = on.latency_ms(300, 600);
    const double per_off = off.period_ms(300, 600), per_on = on.period_ms(300, 600);
    std::printf("gpu-bound: latency %.2f -> %.2f ms, submit-to-start %.2f -> %.2f ms, period %.3f -> %.3f ms\n",
                lat_off, lat_on, off.delay_ms(300, 600), on.delay_ms(300, 600), per_off, per_on);
    CHECK(off.delay_ms(300, 600) > 20.0);     // unpaced: the queue holds about two frames
    // Paced: the backlog is gone but for the law's slack. At equilibrium the wait is one GPU frame, avg + qd - slack =
    // avg, so qd = slack (1 ms once the deviation is over 1 ms) and qd = -qd/4 + D/2 gives D = 2.5 ms: Mesa keeps that
    // much queued so the GPU never runs dry.
    CHECK(on.delay_ms(300, 600) < 3.0);
    CHECK(lat_on < lat_off * 0.6);            // input-to-GPU-done falls by most of the backlog
    CHECK(per_on < per_off * 1.04);           // the frame rate holds (within 4%)
    CHECK(on.slept_total > 0);
}

void cpu_bound() {
    // 20 ms of CPU per frame, 10 ms of GPU: the queue is free, nothing is held, the rate is the CPU's.
    Loop off{20 * kMs, 10 * kMs, false};
    Loop on{20 * kMs, 10 * kMs, true};
    off.run(300);
    on.run(300);
    std::printf("cpu-bound: period %.3f -> %.3f ms, slept %.3f ms over 300 frames\n", off.period_ms(100, 300),
                on.period_ms(100, 300), double(on.slept_total) / 1e6);
    CHECK(on.slept_total == 0);
    CHECK(on.period_ms(100, 300) <= off.period_ms(100, 300) * 1.001);
}

void near_balance() {
    // CPU 15 ms, GPU 16 ms: barely GPU-bound. Pacing must not cost the frame rate.
    Loop off{15 * kMs, 16 * kMs, false};
    Loop on{15 * kMs, 16 * kMs, true};
    off.run(600);
    on.run(600);
    std::printf("near balance: latency %.2f -> %.2f ms, period %.3f -> %.3f ms\n", off.latency_ms(300, 600),
                on.latency_ms(300, 600), off.period_ms(300, 600), on.period_ms(300, 600));
    CHECK(on.period_ms(300, 600) < off.period_ms(300, 600) * 1.04);
    CHECK(on.latency_ms(300, 600) <= off.latency_ms(300, 600) + 0.5);
}

uint64_t step_cost(size_t i) {
    return i < 300 ? 10 * kMs : 20 * kMs;
}

void gpu_step() {
    // The GPU's cost doubles mid-run: the paced loop follows it, at the new frame rate, with the backlog drained again.
    Loop on{5 * kMs, 0, true};
    on.gpu_cost = step_cost;
    on.run(700);
    Loop off{5 * kMs, 0, false};
    off.gpu_cost = step_cost;
    off.run(700);
    std::printf("gpu step: period %.3f -> %.3f ms (unpaced %.3f), submit-to-start after %.2f ms (unpaced %.2f)\n",
                on.period_ms(200, 300), on.period_ms(500, 700), off.period_ms(500, 700), on.delay_ms(500, 700),
                off.delay_ms(500, 700));
    CHECK(on.period_ms(500, 700) < off.period_ms(500, 700) * 1.04);
    CHECK(on.delay_ms(500, 700) < 3.0);
}

uint64_t noisy_cost(size_t i) {
    // 14..18 ms, a fixed pseudo-random sequence
    uint64_t x = i * 0x9E3779B97F4A7C15ull;
    x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 32;
    return 14 * kMs + x % (4 * kMs);
}

void gpu_noisy() {
    // GPU time jitters by +-2 ms around 16: the slack keeps a little queued, so the GPU never idles for want of work
    // and the rate holds.
    Loop on{8 * kMs, 0, true};
    on.gpu_cost = noisy_cost;
    on.run(1200);
    Loop off{8 * kMs, 0, false};
    off.gpu_cost = noisy_cost;
    off.run(1200);
    std::printf("gpu noisy: latency %.2f -> %.2f ms, submit-to-start %.2f -> %.2f ms, period %.3f -> %.3f ms\n",
                off.latency_ms(300, 1200), on.latency_ms(300, 1200), off.delay_ms(300, 1200), on.delay_ms(300, 1200),
                off.period_ms(300, 1200), on.period_ms(300, 1200));
    CHECK(on.period_ms(300, 1200) < off.period_ms(300, 1200) * 1.04);
    CHECK(on.latency_ms(300, 1200) < off.latency_ms(300, 1200) * 0.7);
}

// The ledger: q0's busy time is the union of its spans, and each queue's smallest submit-to-start delay among the
// submissions that started in the interval.
void ledger_rows() {
    std::vector<GpuLedger::Row> rows;
    GpuLedger l([&](const GpuLedger::Row& r) { rows.push_back(r); });
    l.present(1, 100);
    // interval 2: [100, 200)
    l.span(0, 110, 120);
    l.span(0, 150, 170); // a gap of 30 between: busy 30, not the 60 of first start to last end
    l.span(0, 160, 175); // overlaps the one before: union 110..120, 150..175 = 35
    l.span(1, 120, 140);
    l.submit_delay(0, 110, 7);
    l.submit_delay(0, 150, 3);
    l.submit_delay(1, 120, 1);
    l.submit_delay(0, 205, 0); // next interval
    l.present(2, 200);
    l.span(0, 205, 220);
    l.present(3, 300); // writes interval 2
    CHECK(rows.size() == 1);
    CHECK(rows[0].frame == 2);
    CHECK(rows[0].queue_busy_ns[0] == 35);
    CHECK(rows[0].queue_busy_ns[1] == 20);
    CHECK(rows[0].queue_min_delay_ns[0] == 3);
    CHECK(rows[0].queue_min_delay_ns[1] == 1);
    CHECK(rows[0].queue_min_delay_ns[2] == GpuLedger::kNone);
    l.present(4, 400); // writes interval 3
    CHECK(rows.size() == 2);
    CHECK(rows[1].queue_min_delay_ns[0] == 0);
    CHECK(rows[1].queue_busy_ns[0] == 15);
    // a delay for an interval already written is dropped
    l.submit_delay(0, 250, -5);
    l.present(5, 500);
    CHECK(rows.size() == 3 && rows[2].queue_min_delay_ns[0] == GpuLedger::kNone);
}

} // namespace

int main() {
    law_arithmetic();
    stale_and_caps();
    gpu_bound();
    cpu_bound();
    near_balance();
    gpu_step();
    gpu_noisy();
    ledger_rows();
    std::printf("q0_pacer_test: ok\n");
    return 0;
}
