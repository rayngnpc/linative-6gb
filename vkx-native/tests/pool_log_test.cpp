// memory.pool_steer's rate rule: first value, then moves of at least 64 MiB at most once a second.
#include "gfx/memory/game_budgets.h"

#include <cstdio>

using host::gfx::memory::pool_log_due;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
constexpr uint64_t MiB = 1ull << 20, S = 1'000'000'000ull;
} // namespace

int main() {
    expect(pool_log_due(0, 0, 4096 * MiB, 5), "first value is logged");
    expect(!pool_log_due(0, 0, 0, 5), "no pool, nothing to log");
    expect(!pool_log_due(4096 * MiB, 0, 4096 * MiB - 63 * MiB, 10 * S), "a move under 64 MiB waits");
    expect(pool_log_due(4096 * MiB, 0, 4096 * MiB - 64 * MiB, 10 * S), "a 64 MiB drop is logged");
    expect(pool_log_due(4096 * MiB, 0, 4096 * MiB + 64 * MiB, 10 * S), "a 64 MiB rise is logged");
    expect(!pool_log_due(4096 * MiB, 10 * S, 2048 * MiB, 10 * S + S / 2), "at most once a second");
    expect(pool_log_due(4096 * MiB, 10 * S, 2048 * MiB, 11 * S), "after a second it is logged");
    expect(!pool_log_due(4096 * MiB, 10 * S, 2048 * MiB, 9 * S), "a clock going back logs nothing");
    // Small steady steps add up against the last logged value, not the previous step.
    uint64_t logged = 4096 * MiB, at = 0, lines = 0;
    for (uint64_t t = 1; t <= 600; ++t) { // ten minutes of 16 MiB drops every second, floor 1 GiB
        const uint64_t cur = 4096 * MiB - std::min<uint64_t>(t * 16 * MiB, 3072 * MiB);
        if (pool_log_due(logged, at, cur, t * S)) {
            logged = cur;
            at = t * S;
            ++lines;
        }
    }
    expect(lines == 48, "a slow squeeze to the floor logs every 64 MiB (48 lines)");
    if (failures)
        return 1;
    std::puts("pool_log_test: ok");
    return 0;
}
