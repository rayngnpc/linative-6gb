// metrics.gpu_memory's host half (gfx/memory/host_memory_line.h) and the arena's card bytes (ArenaHeap::card_block_bytes),
// without a device: the 5 s cadence, every field and its unit, swap from totals, and system-memory fallback blocks
// left out of what the arena holds on the card (public issue 18: an 8 GB card that spilled arena blocks to RAM).
#include "gfx/memory/arena_heap.h"
#include "gfx/memory/host_memory_line.h"

#include <cstdio>
#include <cstring>

using namespace host::gfx::memory;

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
    expect(host_memory_due(0, 3 * S), "the first sample is logged");
    expect(!host_memory_due(0, 0), "no clock, nothing to log");
    expect(!host_memory_due(10 * S, 14 * S), "under 5 s waits");
    expect(host_memory_due(10 * S, 15 * S), "5 s later it is logged");
    expect(!host_memory_due(10 * S, 9 * S), "a clock going back logs nothing");
    // A 100 ms upkeep for a minute writes 12 lines.
    uint64_t last = 0, lines = 0;
    for (uint64_t t = 1; t <= 600; ++t) {
        const uint64_t now = t * (S / 10);
        if (host_memory_due(last, now)) {
            last = now;
            ++lines;
        }
    }
    expect(lines == 12, "a minute of upkeep writes 12 lines");

    HostMemorySample s;
    s.rss_bytes = 13000 * MiB;
    s.rss_peak_bytes = 13312 * MiB;
    s.rss_anon_bytes = 2500 * MiB;
    s.rss_shmem_bytes = 10400 * MiB;
    s.title_used_bytes = 10800 * MiB;
    s.title_budget_bytes = 11776 * MiB;
    s.ram_total_bytes = 15872 * MiB;
    s.ram_available_bytes = 900 * MiB;
    s.swap_total_bytes = 8192 * MiB;
    s.swap_free_bytes = 3816 * MiB;
    s.arena_sysmem_bytes = 512 * MiB;
    char line[512];
    const int n = format_host_memory(line, sizeof line, s);
    expect(n > 0 && size_t(n) < sizeof line, "the line fits");
    expect(line[0] == ' ', "the line starts with a space, after the heaps");
    for (const char* f : {" rss_mib=13000 ", " rss_peak_mib=13312 ", " rss_anon_mib=2500 ", " rss_shmem_mib=10400 ",
                          " title_used_mib=10800 ", " title_budget_mib=11776 ", " ram_available_mib=900 ",
                          " ram_total_mib=15872 ", " swap_used_mib=4376 "})
        expect(std::strstr(line, f) != nullptr, f);
    expect(std::strcmp(line + std::strlen(line) - std::strlen(" arena_sysmem_mib=512"), " arena_sysmem_mib=512") == 0,
           "the arena's system memory ends the line");
    s.swap_free_bytes = s.swap_total_bytes + MiB;
    format_host_memory(line, sizeof line, s);
    expect(std::strstr(line, " swap_used_mib=0 ") != nullptr, "more swap free than total reads as none used");

    ArenaHeap::Stats a;
    a.block_bytes = 2048 * MiB;
    a.sysmem_block_bytes = 1024 * MiB;
    expect(ArenaHeap::card_block_bytes(a) == 1024 * MiB, "fallback blocks are not on the card");
    a.sysmem_block_bytes = 0;
    expect(ArenaHeap::card_block_bytes(a) == 2048 * MiB, "with no fallback, every block is on the card");
    a.sysmem_block_bytes = 4096 * MiB;
    expect(ArenaHeap::card_block_bytes(a) == 0, "a stale larger figure never wraps");

    if (failures)
        return 1;
    std::printf("host_memory_line_test: ok\n");
    return 0;
}
