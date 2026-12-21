// Verdicts: "lower" when any episode qualified (the next start should be lighter); "raise" after 20 minutes of play
// with no episode and at least 2 GiB of headroom throughout (the next start may be one step heavier); "keep" otherwise.

#include "gfx/memory/memory_fit.h"

#include <algorithm>
#include <atomic>

namespace host::gfx::memory {

MemoryFitTracker::Event MemoryFitTracker::observe(const MemoryFitSample& s) noexcept {
    Event ev;
    if (!s.valid)
        return ev;
    if (!started_) {
        started_ = true;
        first_ns_ = last_ns_ = s.now_ns;
    }
    const uint64_t dt = s.now_ns > last_ns_ ? std::min(s.now_ns - last_ns_, kMaxStepNs) : 0;
    last_ns_ = std::max(last_ns_, s.now_ns);
    if (!warmed_) {
        if (s.now_ns - first_ns_ < kWarmupNs)
            return ev;
        warmed_ = true;
        last_summary_ns_ = s.now_ns;
        return ev; // the first counted interval starts here
    }
    budget_ = s.budget_bytes;
    if (s.now_ns - last_summary_ns_ >= kSummaryNs) {
        last_summary_ns_ = s.now_ns;
        ev.summary = true;
    }
    if (s.loading)
        return ev; // frozen: neither counts nor breaks a streak
    sampled_ns_ += dt;
    const uint64_t headroom = s.budget_bytes > s.usage_bytes ? s.budget_bytes - s.usage_bytes : 0;
    min_headroom_ = has_headroom_ ? std::min(min_headroom_, headroom) : headroom;
    has_headroom_ = true;
    const bool over = s.usage_bytes > s.budget_bytes;
    const bool is_short = s.squeezed_past_floor || s.paged_bytes > 0 || over;
    if (is_short) {
        clear_ns_ = 0;
        if (in_episode_) {
            short_ns_ += dt;
        } else {
            streak_ns_ += dt;
            if (streak_ns_ >= kQualifyNs) {
                in_episode_ = true;
                ++episodes_;
                short_ns_ += streak_ns_;
                streak_ns_ = 0;
                ev.qualified = true;
                ev.reason = s.paged_bytes > 0 ? "paged" : over ? "over" : "floor";
            }
        }
    } else {
        streak_ns_ = 0;
        if (in_episode_) {
            clear_ns_ += dt;
            if (clear_ns_ >= kEpisodeEndNs) {
                in_episode_ = false;
                clear_ns_ = 0;
            }
        }
    }
    return ev;
}

const char* MemoryFitTracker::verdict() const noexcept {
    if (episodes_ > 0)
        return "lower";
    if (seconds() >= kRaiseSeconds && has_headroom_ && min_headroom_mib() >= kRaiseHeadroomMib)
        return "raise";
    return "keep";
}

namespace {
std::atomic<bool (*)()> g_loading{nullptr};
}

void memory_fit_set_loading_probe(bool (*probe)()) noexcept {
    g_loading.store(probe, std::memory_order_release);
}

bool memory_fit_loading() noexcept {
    bool (*probe)() = g_loading.load(std::memory_order_acquire);
    return probe && probe();
}

} // namespace host::gfx::memory
