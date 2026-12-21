// Whether a session's video memory fit (gfx/memory/memory_fit.h), without a device: the first minute counts for
// nothing, an episode qualifies after 10 s of continuous short and ends after 30 s clear, a short dip does not qualify,
// loading screens freeze the clocks, and the verdicts and the minimum headroom.
#include "gfx/memory/memory_fit.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace host::gfx::memory;

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x);                                                        \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr uint64_t kMs = 1'000'000ull;
constexpr uint64_t kS = 1'000'000'000ull;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kBudget = 10417 * kMiB; // a 12 GB card less the driver's share

enum class State { Fine, Floor, Paged, Over };

struct Run {
    MemoryFitTracker t;
    uint64_t now = 1 * kS;
    uint64_t qualified = 0, summaries = 0;
    const char* last_reason = "";
    // `seconds` of samples every 100 ms in `state`, with `usage` of the budget when fine.
    void feed(double seconds, State state, uint64_t usage = 8000 * kMiB, bool loading = false) {
        const uint64_t n = uint64_t(seconds * 10.0 + 0.5);
        for (uint64_t i = 0; i < n; ++i) {
            now += 100 * kMs;
            MemoryFitSample s;
            s.now_ns = now;
            s.valid = true;
            s.budget_bytes = kBudget;
            s.usage_bytes = state == State::Over ? kBudget + 200 * kMiB : usage;
            s.squeezed_past_floor = state == State::Floor;
            s.paged_bytes = state == State::Paged ? 300 * kMiB : 0;
            s.loading = loading;
            const MemoryFitTracker::Event e = t.observe(s);
            if (e.qualified) {
                ++qualified;
                last_reason = e.reason;
            }
            summaries += e.summary;
        }
    }
    void warm() { feed(60.1, State::Fine); }
};

void warm_up_counts_nothing() {
    Run r;
    r.feed(55, State::Paged); // boot transients
    CHECK(!r.t.warmed() && r.qualified == 0 && r.t.seconds() == 0);
    r.feed(6, State::Fine);
    CHECK(r.t.warmed() && r.qualified == 0 && r.t.short_episodes() == 0);
    CHECK(std::strcmp(r.t.verdict(), "keep") == 0);
}

void ten_seconds_qualify() {
    Run r;
    r.warm();
    r.feed(9.5, State::Floor);
    CHECK(r.qualified == 0 && !r.t.in_episode());
    r.feed(1, State::Floor);
    CHECK(r.qualified == 1 && r.t.short_episodes() == 1 && r.t.in_episode());
    CHECK(std::strcmp(r.last_reason, "floor") == 0);
    CHECK(r.t.short_seconds() >= 10);
    // Still short: the same episode, no second event.
    r.feed(20, State::Paged);
    CHECK(r.qualified == 1 && r.t.short_seconds() >= 30);
    CHECK(std::strcmp(r.t.verdict(), "lower") == 0);
}

void short_dips_do_not_qualify() {
    Run r;
    r.warm();
    for (int i = 0; i < 20; ++i) {
        r.feed(8, State::Over);
        r.feed(0.5, State::Fine); // a breath under the budget restarts the streak
    }
    CHECK(r.qualified == 0 && r.t.short_episodes() == 0);
}

void episode_ends_after_thirty_seconds_clear() {
    Run r;
    r.warm();
    r.feed(11, State::Paged);
    CHECK(r.qualified == 1 && std::strcmp(r.last_reason, "paged") == 0);
    r.feed(25, State::Fine);
    CHECK(r.t.in_episode());
    r.feed(12, State::Over); // back within 30 s: the same episode
    CHECK(r.qualified == 1);
    r.feed(31, State::Fine);
    CHECK(!r.t.in_episode());
    r.feed(11, State::Over); // a new one
    CHECK(r.qualified == 2 && r.t.short_episodes() == 2 && std::strcmp(r.last_reason, "over") == 0);
}

void loading_freezes_the_clocks() {
    Run r;
    r.warm();
    r.feed(6, State::Floor);
    r.feed(60, State::Floor, 0, true); // a loading screen at the floor: no count
    CHECK(r.qualified == 0);
    r.feed(3, State::Fine, 9000 * kMiB, true); // nor does a loading-screen clear break the streak
    r.feed(5, State::Floor);
    CHECK(r.qualified == 1);
    const uint64_t before = r.t.seconds();
    r.feed(30, State::Fine, 8000 * kMiB, true);
    CHECK(r.t.seconds() == before && r.t.in_episode());
}

void verdicts_and_headroom() {
    Run r;
    r.warm();
    r.feed(600, State::Fine, kBudget - 3000 * kMiB);
    r.feed(1, State::Fine, kBudget - 2100 * kMiB);
    CHECK(r.t.min_headroom_mib() == 2100);
    CHECK(std::strcmp(r.t.verdict(), "keep") == 0); // not 20 minutes yet
    r.feed(600, State::Fine, kBudget - 2500 * kMiB);
    CHECK(r.t.seconds() >= 1200 && std::strcmp(r.t.verdict(), "raise") == 0);
    CHECK(r.t.budget_mib() == 10417);

    Run tight;
    tight.warm();
    tight.feed(1300, State::Fine, kBudget - 1500 * kMiB); // fit, but not with 2 GiB to spare
    CHECK(std::strcmp(tight.t.verdict(), "keep") == 0 && tight.t.min_headroom_mib() == 1500);

    Run over;
    over.warm();
    over.feed(1, State::Over);
    CHECK(over.t.min_headroom_mib() == 0);
}

void summaries_each_minute_and_gaps() {
    Run r;
    r.warm();
    r.feed(185, State::Fine);
    CHECK(r.summaries == 3);
    // A long gap between samples counts as one second, not as the whole gap.
    const uint64_t before = r.t.seconds();
    r.now += 50 * kS;
    r.feed(0.1, State::Fine);
    CHECK(r.t.seconds() - before <= 1);
    // Invalid samples are ignored.
    MemoryFitSample bad;
    bad.now_ns = r.now + 5 * kS;
    bad.paged_bytes = 1;
    CHECK(!r.t.observe(bad).qualified && r.t.seconds() - before <= 1);
}

} // namespace

int main() {
    warm_up_counts_nothing();
    ten_seconds_qualify();
    short_dips_do_not_qualify();
    episode_ends_after_thirty_seconds_clear();
    loading_freezes_the_clocks();
    verdicts_and_headroom();
    summaries_each_minute_and_gaps();
    std::puts("memory_fit_test: ok");
    return 0;
}
