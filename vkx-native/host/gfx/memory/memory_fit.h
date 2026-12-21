#pragma once

// Whether a session's video memory fit: the launcher's Setup Auto reads memory.fit's lines from the last run and picks
// a lighter preset at the next start when it did not (the game rebuilds its render targets for the heavy settings, so
// nothing changes during the run). GpuMemory feeds the tracker from watch_card_locked with live steering on.
//
// "Short" is the pool controller pressed past its floor, driver paging, or usage over the budget (the budget less the
// share kept free for the driver). The first minute counts for nothing (boot transients); an episode qualifies after
// 10 s of continuous short and ends after 30 s of continuous not-short; loading screens freeze the clocks.

#include <cstdint>

namespace host::gfx::memory {

struct MemoryFitSample {
    uint64_t now_ns = 0;
    bool valid = false;
    bool squeezed_past_floor = false;
    uint64_t paged_bytes = 0;
    uint64_t usage_bytes = 0;  // effective usage: max(driver usage, vkx's own card bytes)
    uint64_t budget_bytes = 0; // the budget vkx steers to (the driver's less the reserve)
    bool loading = false;
};

class MemoryFitTracker {
  public:
    static constexpr uint64_t kWarmupNs = 60'000'000'000ull;
    static constexpr uint64_t kQualifyNs = 10'000'000'000ull;
    static constexpr uint64_t kEpisodeEndNs = 30'000'000'000ull;
    static constexpr uint64_t kSummaryNs = 60'000'000'000ull;
    static constexpr uint64_t kMaxStepNs = 1'000'000'000ull; // a longer gap between samples counts as one second
    static constexpr uint64_t kRaiseSeconds = 1200;
    static constexpr uint64_t kRaiseHeadroomMib = 2048;

    struct Event {
        bool qualified = false;   // an episode qualified with this sample: log what=short
        const char* reason = ""; // "paged", "over" or "floor"
        bool summary = false;     // a minute has passed since the last summary: log what=summary when=minute
    };
    Event observe(const MemoryFitSample& s) noexcept;

    bool warmed() const noexcept { return warmed_; }
    uint64_t seconds() const noexcept { return sampled_ns_ / 1'000'000'000ull; }
    uint64_t short_episodes() const noexcept { return episodes_; }
    uint64_t short_seconds() const noexcept { return short_ns_ / 1'000'000'000ull; }
    uint64_t min_headroom_mib() const noexcept { return has_headroom_ ? min_headroom_ >> 20 : 0; }
    uint64_t budget_mib() const noexcept { return budget_ >> 20; }
    bool in_episode() const noexcept { return in_episode_; }
    // "lower", "keep" or "raise" (see the header comment of memory_fit.cpp).
    const char* verdict() const noexcept;

  private:
    bool started_ = false, warmed_ = false;
    uint64_t first_ns_ = 0, last_ns_ = 0, last_summary_ns_ = 0;
    uint64_t streak_ns_ = 0;    // continuous short time not yet in an episode
    uint64_t clear_ns_ = 0;     // continuous not-short time inside an episode
    bool in_episode_ = false;
    uint64_t sampled_ns_ = 0, short_ns_ = 0, episodes_ = 0;
    uint64_t min_headroom_ = 0, budget_ = 0;
    bool has_headroom_ = false;
};

// The loading-screen probe (set by the app layer; memory code does not include app headers). Null: never loading.
void memory_fit_set_loading_probe(bool (*probe)()) noexcept;
bool memory_fit_loading() noexcept;

} // namespace host::gfx::memory
