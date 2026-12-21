// The host-memory half of the periodic metrics.gpu_memory line: this process's resident memory split by kind, the
// guest title memory against its budget, the machine's free RAM and swap, and the streaming arena blocks that spilled
// to system memory. Pure (no OS calls), so the cadence and the fields are tested without a device.
//
// Public issue 18 (RTX 3070 8 GB, 16 GB RAM): a player measured RAM down to 900 MiB free with 4.2 GiB of swap and
// up to 13 GiB in the game during the opening cutscenes, and the run's log could not say what held it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace host::gfx::memory {

struct HostMemorySample {
    uint64_t rss_bytes = 0;          // VmRSS
    uint64_t rss_peak_bytes = 0;     // VmHWM
    uint64_t rss_anon_bytes = 0;     // RssAnon: the host's own heaps, the driver's, the game's CPU heaps
    uint64_t rss_shmem_bytes = 0;    // RssShmem: guest frames (the xmem frame file) touched by this process
    uint64_t title_used_bytes = 0;   // guest title memory handed out (xmem)
    uint64_t title_budget_bytes = 0; // the title budget the run reports to the game
    uint64_t ram_total_bytes = 0;
    uint64_t ram_available_bytes = 0; // MemAvailable
    uint64_t swap_total_bytes = 0;
    uint64_t swap_free_bytes = 0;
    uint64_t arena_sysmem_bytes = 0; // streaming arena blocks in system memory (gfx.vram_fallback), not on the card
};

inline constexpr uint64_t kHostMemoryIntervalNs = 5'000'000'000ull;

// Due at the first sample, then every `interval_ns`; a clock going back logs nothing.
constexpr bool host_memory_due(uint64_t last_ns, uint64_t now_ns, uint64_t interval_ns = kHostMemoryIntervalNs) noexcept {
    if (last_ns == 0)
        return now_ns != 0;
    return now_ns >= last_ns && now_ns - last_ns >= interval_ns;
}

// Writes the fields (" rss_mib=..." onwards, leading space included) to `out`; returns snprintf's result.
inline int format_host_memory(char* out, size_t size, const HostMemorySample& s) noexcept {
    auto mib = [](uint64_t b) { return static_cast<unsigned long long>(b >> 20); };
    const uint64_t swap_used = s.swap_total_bytes > s.swap_free_bytes ? s.swap_total_bytes - s.swap_free_bytes : 0;
    return std::snprintf(out, size,
                         " rss_mib=%llu rss_peak_mib=%llu rss_anon_mib=%llu rss_shmem_mib=%llu title_used_mib=%llu "
                         "title_budget_mib=%llu ram_available_mib=%llu ram_total_mib=%llu swap_used_mib=%llu "
                         "arena_sysmem_mib=%llu",
                         mib(s.rss_bytes), mib(s.rss_peak_bytes), mib(s.rss_anon_bytes), mib(s.rss_shmem_bytes),
                         mib(s.title_used_bytes), mib(s.title_budget_bytes), mib(s.ram_available_bytes),
                         mib(s.ram_total_bytes), mib(swap_used), mib(s.arena_sysmem_bytes));
}

} // namespace host::gfx::memory
