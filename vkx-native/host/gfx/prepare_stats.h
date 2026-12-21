#pragma once

// Where Prepare's time goes (Stage 0 of the Prepare speed plan): exclusive time per bucket, summed over every worker
// thread, printed once at the end of a fill as "prepare: timing" lines. Off unless a fill turns it on, so play pays one
// relaxed load per Scope. Exclusive: a Scope opened inside another pauses the outer one, so the buckets of a stage add
// up to its wall time on that thread (warm-check time that does a store lookup counts as store_lookup, not twice).
//
// Kept out of the translator digest (CMakeLists.txt HOST_TRANSLATOR_DIGEST inputs): only host/gfx, host/app/shipped*
// and abi call it, never the translator or translation.cpp / translation_cache.cpp.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace host::gfx::prepare_stats {

enum class Bucket : uint8_t {
    stage_other,    // inside a stage, in none of the buckets below (descriptors, keys, hashing, metadata)
    warm_check,     // the stage's warm probe (store lookups inside it are store_lookup)
    container,      // reading and inflating the program's record
    root_sig,       // its root signature
    translate,      // the translation provider (its LRU cache hit, a coalesced wait, or a translation)
    driver_create,  // vkCreate*Pipelines that compile
    driver_restore, // vkCreate*Pipelines from pipeline binaries
    driver_other,   // vertex input / fragment output libraries, links
    binary_handles, // vkCreatePipelineBinariesKHR (blobs to handles)
    binary_extract, // reading a new pipeline's binaries back
    store_lookup,   // pipeline store reads (alias, sidecar, entry)
    store_put,      // pipeline store writes (entries, aliases, sidecars)
    heavy_wait,     // waiting for heavy-compile admission
    content_wait,   // waiting for another worker building the same content
    sched_wait,     // a worker waiting for a follower to become ready (between stages)
    count
};
inline constexpr size_t kBuckets = size_t(Bucket::count);
const char* bucket_name(Bucket b) noexcept;

namespace detail {
inline std::atomic<bool> g_on{false};
void enter(Bucket b) noexcept;
void leave() noexcept;
} // namespace detail

inline bool on() noexcept { return detail::g_on.load(std::memory_order_relaxed); }

// Times its lifetime into `b` (exclusive of Scopes opened inside it), when on.
class Scope {
  public:
    explicit Scope(Bucket b) noexcept : live_(on()) {
        if (live_)
            detail::enter(b);
    }
    ~Scope() {
        if (live_)
            detail::leave();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

  private:
    bool live_;
};

// f() timed into `b`: for a call inside an expression (a driver call in an if).
template <class F>
auto timed(Bucket b, F&& f) {
    const Scope s(b);
    return f();
}

struct Totals {
    std::array<uint64_t, kBuckets> ns{};    // exclusive nanoseconds, all threads
    std::array<uint64_t, kBuckets> count{}; // scopes entered
};

// Clears every thread's counters and turns timing on / off. start() before the workers start, stop() after they joined.
void start() noexcept;
void stop() noexcept;
Totals snapshot();

// ---- the summary (pure; tests/prepare_stats_test.cpp) ----

struct KindTime {
    const char* name = "";
    uint64_t stages = 0, warm = 0;
    uint64_t us = 0, max_us = 0;
};
struct StageTime {
    uint64_t hash = 0;
    const char* kind = "";
    uint32_t us = 0;
    double end_s = 0; // when it finished, from the fill's start
};
struct VariantTime {
    const char* name = "";
    uint64_t builds = 0, us = 0; // inclusive (its translation and driver time are in the buckets too)
};
struct Summary {
    double wall_s = 0;
    unsigned workers = 0;
    uint64_t peak_rss_mib = 0;
    Totals totals;
    std::vector<KindTime> kinds;
    std::vector<VariantTime> variants;
    std::vector<StageTime> longest; // longest first
    std::vector<StageTime> last;    // the last to finish, in finishing order
    uint64_t provider_hits = 0, provider_misses = 0, provider_coalesced = 0, provider_evictions = 0;
    double busy_avg = 0;       // workers inside a stage, sampled each second
    double busy_tail_s = 0;    // seconds from the first sample with fewer than half the workers busy to the end
};
// The "prepare: timing ..." lines (without the prefix), at most a dozen, no paths or names.
std::vector<std::string> format_summary(const Summary& s);

} // namespace host::gfx::prepare_stats
