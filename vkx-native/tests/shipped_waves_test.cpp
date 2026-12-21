// Standalone CPU test. Link shipped_fill.cpp with -ffunction-sections -fdata-sections -Wl,--gc-sections.
#include "app/shipped_fill.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {
using namespace host::app;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "shipped_waves_test: %s\n", what);
        std::exit(1);
    }
}
} // namespace

int main() {
    ShippedList list;
    list.stages.resize(6);
    for (size_t i = 0; i < list.stages.size(); ++i) {
        list.stages[i].hash = i;
        list.stages[i].kind = i == 4 ? StageKind::vertex : StageKind::compute;
        list.stages[i].size = 10;
    }
    auto hints = [](uint64_t h) -> host::gfx::OverrideScheduleHint {
        if (h == 5)
            return {};
        return h % 2 ? host::gfx::OverrideScheduleHint{2, 100} : host::gfx::OverrideScheduleHint{1, 200};
    };
    const std::vector<uint32_t> all{5, 4, 3, 2, 1, 0};
    const auto waves = schedule_shipped_stages_waves(list, all, nullptr, hints);
    check(waves.wave1 == std::vector<uint32_t>{0, 4, 1, 5}, "leader weight, kind and unshared stages");
    check(waves.wave2 == std::vector<uint32_t>{2, 3}, "follower ordering");
    std::vector<uint32_t> order;
    run_shipped_waves(waves, 1, [&](uint32_t s) { order.push_back(s); });
    check(order == std::vector<uint32_t>{0, 4, 1, 5, 2, 3}, "serial LPT order");

    // Leader 0 can't finish until another group's follower 3 runs. A global wave barrier stalls here.
    std::mutex mu;
    std::condition_variable cv;
    bool first_done = false;
    std::array<unsigned, 6> seen{};
    run_shipped_waves(waves, 2, [&](uint32_t s) {
        std::unique_lock lock(mu);
        check(++seen[s] == 1, "duplicate dispatch");
        if (s == 0) {
            check(cv.wait_for(lock, std::chrono::seconds(3), [&] { return seen[3]; }), "unrelated group blocked");
            first_done = true;
        } else if (s == 2) {
            check(first_done, "follower raced its own leader");
        } else if (s == 3) {
            check(seen[1] && seen[4] && seen[5], "follower overtook queued leaders");
            cv.notify_all();
        }
    });
    for (unsigned n : seen)
        check(n == 1, "lost stage");
    order.clear();
    run_shipped_waves(schedule_shipped_stages_waves(list, all), 0, [&](uint32_t s) { order.push_back(s); });
    check(order == std::vector<uint32_t>{0, 1, 2, 3, 4, 5}, "no overrides, one worker");
    run_shipped_waves({}, 2, [](uint32_t) { check(false, "empty schedule"); });
    std::puts("shipped_waves_test: ok");
}
