#include "gfx/prepare_stats.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <mutex>

namespace host::gfx::prepare_stats {

const char* bucket_name(Bucket b) noexcept {
    switch (b) {
    case Bucket::stage_other: return "stage_other";
    case Bucket::warm_check: return "warm_check";
    case Bucket::container: return "container";
    case Bucket::root_sig: return "root_sig";
    case Bucket::translate: return "translate";
    case Bucket::driver_create: return "driver_create";
    case Bucket::driver_restore: return "driver_restore";
    case Bucket::driver_other: return "driver_other";
    case Bucket::binary_handles: return "binary_handles";
    case Bucket::binary_extract: return "binary_extract";
    case Bucket::store_lookup: return "store_lookup";
    case Bucket::store_put: return "store_put";
    case Bucket::heavy_wait: return "heavy_wait";
    case Bucket::content_wait: return "content_wait";
    case Bucket::sched_wait: return "sched_wait";
    case Bucket::count: break;
    }
    return "?";
}

namespace {

uint64_t now_ns() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

struct Acc;
struct Registry {
    std::mutex mu;
    std::vector<Acc*> live;
    Totals retired;
};
Registry& registry() {
    static Registry* r = new Registry(); // never destroyed: threads may exit after static destruction
    return *r;
}

// One per thread that ever entered a Scope. Only its own thread writes the counters (relaxed, so a snapshot from
// another thread is not a data race).
struct Acc {
    std::array<std::atomic<uint64_t>, kBuckets> ns{};
    std::array<std::atomic<uint64_t>, kBuckets> count{};
    static constexpr int kDepth = 16;
    Bucket stack[kDepth]{};
    int depth = 0;
    uint64_t since = 0;
    Acc() {
        Registry& r = registry();
        std::lock_guard lk(r.mu);
        r.live.push_back(this);
    }
    ~Acc() {
        Registry& r = registry();
        std::lock_guard lk(r.mu);
        for (size_t b = 0; b < kBuckets; ++b) {
            r.retired.ns[b] += ns[b].load(std::memory_order_relaxed);
            r.retired.count[b] += count[b].load(std::memory_order_relaxed);
        }
        r.live.erase(std::remove(r.live.begin(), r.live.end(), this), r.live.end());
    }
    void add(Bucket b, uint64_t d) noexcept {
        auto& slot = ns[size_t(b)];
        slot.store(slot.load(std::memory_order_relaxed) + d, std::memory_order_relaxed);
    }
};
Acc& acc() {
    thread_local Acc a;
    return a;
}

} // namespace

namespace detail {
void enter(Bucket b) noexcept {
    Acc& a = acc();
    const uint64_t t = now_ns();
    if (a.depth > 0 && a.depth <= Acc::kDepth)
        a.add(a.stack[a.depth - 1], t - a.since);
    if (a.depth < Acc::kDepth) {
        a.stack[a.depth] = b;
        auto& c = a.count[size_t(b)];
        c.store(c.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
    }
    ++a.depth;
    a.since = t;
}
void leave() noexcept {
    Acc& a = acc();
    if (a.depth <= 0)
        return;
    const uint64_t t = now_ns();
    if (a.depth <= Acc::kDepth)
        a.add(a.stack[a.depth - 1], t - a.since);
    --a.depth;
    a.since = t;
}
} // namespace detail

void start() noexcept {
    Registry& r = registry();
    {
        std::lock_guard lk(r.mu);
        r.retired = {};
        for (Acc* a : r.live)
            for (size_t b = 0; b < kBuckets; ++b) {
                a->ns[b].store(0, std::memory_order_relaxed);
                a->count[b].store(0, std::memory_order_relaxed);
            }
    }
    detail::g_on.store(true, std::memory_order_relaxed);
}

void stop() noexcept { detail::g_on.store(false, std::memory_order_relaxed); }

Totals snapshot() {
    Registry& r = registry();
    std::lock_guard lk(r.mu);
    Totals t = r.retired;
    for (const Acc* a : r.live)
        for (size_t b = 0; b < kBuckets; ++b) {
            t.ns[b] += a->ns[b].load(std::memory_order_relaxed);
            t.count[b] += a->count[b].load(std::memory_order_relaxed);
        }
    return t;
}

namespace {
std::string fmt(const char* f, auto... a) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a...);
    return buf;
}
double sec(uint64_t ns) { return double(ns) / 1e9; }
} // namespace

std::vector<std::string> format_summary(const Summary& s) {
    std::vector<std::string> out;
    uint64_t stage_ns = 0;
    for (size_t b = 0; b < kBuckets; ++b)
        if (Bucket(b) != Bucket::sched_wait)
            stage_ns += s.totals.ns[b];
    const double capacity = s.wall_s * double(s.workers);
    const double idle = std::max(0.0, capacity - sec(stage_ns) - sec(s.totals.ns[size_t(Bucket::sched_wait)]));
    out.push_back(fmt("wall_s=%.1f workers=%u stage_worker_s=%.1f sched_wait_s=%.1f idle_worker_s=%.1f "
                      "busy_avg=%.1f tail_s=%.1f peak_rss_mib=%" PRIu64,
                      s.wall_s, s.workers, sec(stage_ns), sec(s.totals.ns[size_t(Bucket::sched_wait)]), idle,
                      s.busy_avg, s.busy_tail_s, s.peak_rss_mib));
    // buckets, largest first, as seconds of worker time and share of the stage time
    std::vector<size_t> order;
    for (size_t b = 0; b < kBuckets; ++b)
        if (Bucket(b) != Bucket::sched_wait && (s.totals.ns[b] || s.totals.count[b]))
            order.push_back(b);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return s.totals.ns[a] > s.totals.ns[b]; });
    std::string line = "buckets";
    for (size_t b : order)
        line += fmt(" %s=%.1fs/%.0f%%/n%" PRIu64, bucket_name(Bucket(b)), sec(s.totals.ns[b]),
                    stage_ns ? 100.0 * double(s.totals.ns[b]) / double(stage_ns) : 0.0, s.totals.count[b]);
    out.push_back(line);
    out.push_back(fmt("provider hits=%" PRIu64 " misses=%" PRIu64 " coalesced=%" PRIu64 " evictions=%" PRIu64,
                      s.provider_hits, s.provider_misses, s.provider_coalesced, s.provider_evictions));
    line = "kinds";
    for (const KindTime& k : s.kinds)
        if (k.stages)
            line += fmt(" %s=%" PRIu64 "(warm %" PRIu64 ")/%.1fs/max%.2fs", k.name, k.stages, k.warm, double(k.us) / 1e6,
                        double(k.max_us) / 1e6);
    out.push_back(line);
    line = "variants";
    for (const VariantTime& v : s.variants)
        line += fmt(" %s=%" PRIu64 "/%.1fs", v.name, v.builds, double(v.us) / 1e6);
    out.push_back(line);
    line = "longest";
    for (const StageTime& t : s.longest)
        line += fmt(" %016" PRIx64 ":%s:%.2fs", t.hash, t.kind, double(t.us) / 1e6);
    out.push_back(line);
    line = "last";
    for (const StageTime& t : s.last)
        line += fmt(" %016" PRIx64 ":%s:%.2fs@%.1f", t.hash, t.kind, double(t.us) / 1e6, t.end_s);
    out.push_back(line);
    return out;
}

} // namespace host::gfx::prepare_stats
