// Prepare's timing summary: exclusive bucket accounting across nested scopes and threads, and the lines it prints.
#include "gfx/prepare_stats.h"

#include <cstdio>
#include <string>
#include <thread>

namespace ps = host::gfx::prepare_stats;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
void spin_ms(int ms) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
    while (std::chrono::steady_clock::now() < until) {
    }
}
bool has(const std::vector<std::string>& lines, const char* text) {
    for (const std::string& l : lines)
        if (l.find(text) != std::string::npos)
            return true;
    return false;
}
} // namespace

int main() {
    {
        const ps::Scope off(ps::Bucket::translate); // timing is off: nothing counted
        spin_ms(5);
    }
    ps::start();
    expect(ps::snapshot().count[size_t(ps::Bucket::translate)] == 0, "start clears, off scopes count nothing");
    std::thread worker([] {
        const ps::Scope stage(ps::Bucket::stage_other);
        spin_ms(20);
        {
            const ps::Scope tr(ps::Bucket::translate);
            spin_ms(40);
            const int r = ps::timed(ps::Bucket::driver_restore, [] {
                spin_ms(30);
                return 7;
            });
            expect(r == 7, "timed returns the call's value");
        }
        spin_ms(10);
    });
    worker.join(); // its counters move to the retired totals as it exits
    {
        const ps::Scope w(ps::Bucket::sched_wait);
        spin_ms(10);
    }
    ps::stop();
    {
        const ps::Scope after(ps::Bucket::container); // after stop: not counted
        spin_ms(5);
    }
    const ps::Totals t = ps::snapshot();
    auto ms = [&](ps::Bucket b) { return double(t.ns[size_t(b)]) / 1e6; };
    expect(ms(ps::Bucket::stage_other) >= 29 && ms(ps::Bucket::stage_other) < 45, "outer time excludes nested scopes");
    expect(ms(ps::Bucket::translate) >= 39 && ms(ps::Bucket::translate) < 55, "middle scope excludes the inner one");
    expect(ms(ps::Bucket::driver_restore) >= 29 && ms(ps::Bucket::driver_restore) < 45, "inner scope");
    expect(ms(ps::Bucket::sched_wait) >= 9, "a second thread's scope adds in");
    expect(t.count[size_t(ps::Bucket::container)] == 0 && t.ns[size_t(ps::Bucket::container)] == 0,
           "after stop nothing counts");
    expect(t.count[size_t(ps::Bucket::translate)] == 1 && t.count[size_t(ps::Bucket::driver_restore)] == 1, "counts");

    ps::Summary s;
    s.wall_s = 312.0;
    s.workers = 30;
    s.peak_rss_mib = 4096;
    s.totals.ns[size_t(ps::Bucket::translate)] = 6000'000'000'000ull;
    s.totals.count[size_t(ps::Bucket::translate)] = 40000;
    s.totals.ns[size_t(ps::Bucket::driver_restore)] = 2000'000'000'000ull;
    s.totals.count[size_t(ps::Bucket::driver_restore)] = 31000;
    s.totals.ns[size_t(ps::Bucket::sched_wait)] = 60'000'000'000ull;
    s.kinds = {{"compute", 2689, 2600, 812'000'000, 4'200'000}, {"pixel", 8543, 0, 5'000'000'000, 9'000'000}};
    s.variants = {{"ps_qsm", 8543, 1'500'000'000}};
    s.longest = {{0x792af18f4ca4c474ull, "compute", 4'210'000, 300.5}};
    s.last = {{0x1ull, "pixel", 1'000'000, 311.9}};
    s.provider_hits = 10;
    s.provider_misses = 40000;
    s.busy_avg = 28.5;
    s.busy_tail_s = 14.0;
    const std::vector<std::string> lines = ps::format_summary(s);
    for (const std::string& l : lines)
        std::printf("prepare: timing %s\n", l.c_str());
    expect(lines.size() == 7, "seven lines");
    expect(has(lines, "wall_s=312.0 workers=30 stage_worker_s=8000.0 sched_wait_s=60.0 idle_worker_s=1300.0"),
           "head line: stage time, scheduler waits and idle capacity");
    expect(has(lines, "buckets translate=6000.0s/75%/n40000 driver_restore=2000.0s/25%/n31000"),
           "buckets largest first with share of stage time");
    expect(!has(lines, "buckets translate=6000.0s/75%/n40000 driver_restore=2000.0s/25%/n31000 sched_wait"),
           "sched_wait is not a stage bucket");
    expect(has(lines, "provider hits=10 misses=40000 coalesced=0 evictions=0"), "provider line");
    expect(has(lines, "kinds compute=2689(warm 2600)/812.0s/max4.20s pixel=8543(warm 0)/5000.0s/max9.00s"), "kinds");
    expect(has(lines, "variants ps_qsm=8543/1500.0s"), "variants");
    expect(has(lines, "longest 792af18f4ca4c474:compute:4.21s"), "longest by hash only");
    expect(has(lines, "last 0000000000000001:pixel:1.00s@311.9"), "last finishers with their end time");
    if (failures)
        return 1;
    std::puts("prepare_stats_test: ok");
    return 0;
}
