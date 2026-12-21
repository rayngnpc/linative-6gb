// Host-side translation LRU cache, concurrent in-flight coalescing, dual-translation cache seeding, refusal logging,
// and test inspection hooks. Intentionally excluded from HOST_TRANSLATOR_DIGEST (app/cmake/write_build_stamp.cmake)
// so tuning host caching or logging never invalidates warm on-disk pipeline stores.

#include "translation_internal.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "os/file.h"
#include "runlog.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace host::app {

namespace {

std::mutex g_refusal_mu;
std::unordered_map<uint64_t, std::string> g_refusals; // program hash -> why the provider has no translation
struct TranslationRefusalItem {
    uint64_t hash = 0;
    std::string reason;
    uint32_t offset = 0;
};
std::vector<TranslationRefusalItem> g_refusal_items;
std::unordered_set<uint64_t> g_refusal_seen;
os::Fd g_refusal_fd = os::kNoFd;
os::Fd g_refusal_fd_run = os::kNoFd;
bool g_refusal_summary_emitted = false;

#ifdef HOST_WITH_TRANSLATOR
using translation_detail::ProvideCacheKey;
using translation_detail::ProvideCacheKeyHash;

constexpr size_t kLiveTranslationCacheBudgetBytes = 64ull * 1024ull * 1024ull;
constexpr size_t kOfflinePrebuildTranslationCacheBudgetBytes = 256ull * 1024ull * 1024ull;

struct ProvideDone {
    bool ok = false;
    gfx::ProgramTranslation t;
    std::vector<xlat::LiteralSampler> samplers;
    size_t bytes = 0;
};

size_t estimate_provide_done_bytes(const ProvideDone& d) noexcept {
    size_t n = sizeof(ProvideDone);
    n += d.t.spirv.capacity() * sizeof(uint32_t);
    n += d.t.rect_stage.capacity() * sizeof(uint32_t);
    n += d.t.specialisation.capacity() * sizeof(std::pair<uint32_t, uint32_t>);
    n += d.t.inputs.capacity() * sizeof(gfx::StageElement);
    n += d.t.declared_buffer_slots.capacity() * sizeof(gfx::DeclaredBufferSlot);
    n += d.t.refusal.capacity();
    n += d.samplers.capacity() * sizeof(xlat::LiteralSampler);
    return n;
}

struct ProvideInFlight {
    bool ready = false;
    std::shared_ptr<const ProvideDone> result;
    std::condition_variable cv;
};

struct ProvideCacheEntry {
    ProvideCacheKey key;
    std::shared_ptr<const ProvideDone> done;
};

// Bounded LRU translation cache with concurrent in-flight deduplication: keeps hot shaders warm across variants while
// capping retained SPIR-V memory (256 MiB during offline prebuild/replay, 64 MiB during live play) instead of letting
// multi-thousand-shader replays accumulate gigabytes of dead SPIR-V vectors.
struct ProvideCache {
    std::mutex mu;
    std::list<ProvideCacheEntry> lru; // front = MRU, back = LRU
    std::unordered_map<ProvideCacheKey, std::list<ProvideCacheEntry>::iterator, ProvideCacheKeyHash> index;
    std::unordered_map<ProvideCacheKey, std::shared_ptr<ProvideInFlight>, ProvideCacheKeyHash> in_flight;
    std::unordered_set<ProvideCacheKey, ProvideCacheKeyHash> logged;
    size_t cur_bytes = 0;
    size_t budget_override = std::numeric_limits<size_t>::max();
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t coalesced = 0;
    uint64_t evictions = 0;
    uint64_t dual_calls = 0;
    uint64_t dual_same_as_generic = 0;
    uint64_t dual_distinct_direct = 0;

    size_t effective_budget_locked() const noexcept {
        if (budget_override != std::numeric_limits<size_t>::max())
            return budget_override;
        const bool offline = gfx::started() && !gfx::runtime_config().prewarm_used_pipelines;
        return offline ? kOfflinePrebuildTranslationCacheBudgetBytes : kLiveTranslationCacheBudgetBytes;
    }

    void evict_to_locked(size_t max_bytes) {
        while (cur_bytes > max_bytes && !lru.empty()) {
            const ProvideCacheEntry& victim = lru.back();
            cur_bytes = cur_bytes >= victim.done->bytes ? (cur_bytes - victim.done->bytes) : 0;
            index.erase(victim.key);
            lru.pop_back();
            ++evictions;
        }
    }

    void insert_locked(const ProvideCacheKey& key, const std::shared_ptr<const ProvideDone>& done) {
        const size_t budget = effective_budget_locked();
        if (budget > 0 && done->bytes <= budget) {
            if (index.find(key) == index.end()) {
                evict_to_locked(budget - done->bytes);
                lru.push_front({key, done});
                index.emplace(key, lru.begin());
                cur_bytes += done->bytes;
            }
        } else {
            evict_to_locked(budget);
        }
    }

    void clear() {
        std::lock_guard lk(mu);
        lru.clear();
        index.clear();
        cur_bytes = 0;
        logged.clear();
        hits = 0;
        misses = 0;
        coalesced = 0;
        evictions = 0;
        dual_calls = 0;
        dual_same_as_generic = 0;
        dual_distinct_direct = 0;
    }
};

ProvideCache g_provide_cache;

void log_asked_program(uint64_t hash, uint64_t size, gfx::ProgramStage stage, const ProvideDone& made) {
    static const char* kStage[] = {"cs", "vs", "ps", "gs", "hs", "ds", "as", "ms"};
    runlog_line(false, "[program] 0x%016llx %llu bytes %s %s%s", static_cast<unsigned long long>(hash),
                static_cast<unsigned long long>(size), kStage[static_cast<int>(stage) & 7],
                made.ok ? "translated" : "refused: ", made.ok ? "" : made.t.refusal.c_str());
}
#endif

} // namespace

namespace translation_detail {

void record_translation_refusal(uint64_t hash, const char* reason, uint32_t offset) {
    std::lock_guard lk(g_refusal_mu);
    const os::Fd run = diag::run_dir_fd();
    if (run != g_refusal_fd_run) {
        if (g_refusal_fd != os::kNoFd) {
            os::close(g_refusal_fd);
            g_refusal_fd = os::kNoFd;
        }
        g_refusal_fd_run = run;
        g_refusal_items.clear();
        g_refusal_seen.clear();
        g_refusal_summary_emitted = false;
    }
    if (!g_refusal_seen.insert(hash).second)
        return;
    const char* rname = (reason && *reason) ? reason : "unknown";
    g_refusal_items.push_back({hash, rname, offset});
    if (run != os::kNoFd) {
        if (g_refusal_fd == os::kNoFd) {
            g_refusal_fd = os::create_in(run, "translation_refused.tsv", os::Create::append);
            if (g_refusal_fd != os::kNoFd && os::file_size(g_refusal_fd) == 0) {
                static constexpr char kHdr[] = "hash\treason\toffset\n";
                (void)os::write_all(g_refusal_fd, kHdr, sizeof(kHdr) - 1);
            }
        }
        if (g_refusal_fd != os::kNoFd) {
            char row[160];
            const int n = std::snprintf(row, sizeof row, "0x%016" PRIx64 "\t%s\t0x%x\n", hash, rname, offset);
            if (n > 0)
                (void)os::write_all(g_refusal_fd, row, size_t(std::min<int>(n, int(sizeof(row) - 1))));
        }
    }
}

bool refuse_program(uint64_t hash, gfx::ProgramTranslation& out, std::string why) {
    out.refusal = why;
    std::lock_guard lk(g_refusal_mu);
    g_refusals[hash] = std::move(why);
    return false;
}

void clear_provide_cache() {
#ifdef HOST_WITH_TRANSLATOR
    g_provide_cache.clear();
#endif
}

#ifdef HOST_WITH_TRANSLATOR
namespace {
thread_local bool tl_qsm_pair = false;
std::atomic<uint64_t> g_qsm_pair_stats[4];
} // namespace

bool qsm_pair_hint() noexcept {
    return tl_qsm_pair;
}
void count_qsm_pair(int which) noexcept {
    g_qsm_pair_stats[which].fetch_add(1, std::memory_order_relaxed);
}

bool provide(uint64_t hash, const void* bytes, uint64_t size, const gfx::TranslationContext& ctx,
             gfx::ProgramTranslation& out) {
    const ProvideCacheKey key = make_provide_cache_key(hash, size, ctx);
    // QsmPairScope: a cold plain pixel translation also makes the quad-sample-mask sibling the next build asks for,
    // unless that sibling is already cached or being made.
    const bool want_pair = tl_qsm_pair && ctx.stage == gfx::ProgramStage::Pixel && !ctx.quad_sample_mask;
    gfx::TranslationContext qctx;
    ProvideCacheKey qkey{};
    std::shared_ptr<ProvideInFlight> qflight;
    if (want_pair) {
        qctx = ctx;
        qctx.quad_sample_mask = true;
        qkey = make_provide_cache_key(hash, size, qctx);
    }

    std::shared_ptr<const ProvideDone> hit;
    std::shared_ptr<ProvideInFlight> flight;
    {
        std::unique_lock lk(g_provide_cache.mu);
        if (auto it = g_provide_cache.index.find(key); it != g_provide_cache.index.end()) {
            g_provide_cache.lru.splice(g_provide_cache.lru.begin(), g_provide_cache.lru, it->second);
            hit = it->second->done;
            ++g_provide_cache.hits;
        } else if (auto fit = g_provide_cache.in_flight.find(key); fit != g_provide_cache.in_flight.end()) {
            auto wait_flight = fit->second;
            ++g_provide_cache.coalesced;
            wait_flight->cv.wait(lk, [&] { return wait_flight->ready; });
            hit = wait_flight->result;
        } else {
            flight = std::make_shared<ProvideInFlight>();
            g_provide_cache.in_flight.emplace(key, flight);
            ++g_provide_cache.misses;
            if (want_pair && !g_provide_cache.index.count(qkey) && !g_provide_cache.in_flight.count(qkey)) {
                qflight = std::make_shared<ProvideInFlight>();
                g_provide_cache.in_flight.emplace(qkey, qflight);
            }
        }
    }
    if (!flight) {
        if (!hit)
            return false;
        out = hit->t;
        return hit->ok && bind_cached_samplers(hash, hit->samplers, ctx, out);
    }

    // Ensure waiters are always woken even if translate_program() exits via an exception.
    struct FlightGuard {
        const ProvideCacheKey& key;
        std::shared_ptr<ProvideInFlight> flight;
        bool armed = true;
        ~FlightGuard() {
            if (!armed)
                return;
            {
                std::lock_guard lk(g_provide_cache.mu);
                flight->ready = true;
                g_provide_cache.in_flight.erase(key);
            }
            flight->cv.notify_all();
        }
    } guard{key, flight};
    struct QsmFlightGuard {
        const ProvideCacheKey& key;
        std::shared_ptr<ProvideInFlight> flight;
        ~QsmFlightGuard() {
            if (!flight || flight->ready)
                return;
            {
                std::lock_guard lk(g_provide_cache.mu);
                flight->ready = true;
                g_provide_cache.in_flight.erase(key);
            }
            flight->cv.notify_all();
        }
    } qguard{qkey, qflight};

    auto made = std::make_shared<ProvideDone>();
    std::shared_ptr<ProvideDone> qmade;
    if (qflight) {
        qmade = std::make_shared<ProvideDone>();
        bool paired = false;
        made->ok = translate_program_qsm_pair(hash, bytes, size, ctx, qctx, made->t, made->samplers, qmade->t,
                                              qmade->samplers, qmade->ok, paired);
        if (!paired) // the sibling's own translation, as its build would have made it (waiters may hold its flight)
            qmade->ok = translate_program(hash, bytes, size, qctx, qmade->t, qmade->samplers);
        qmade->bytes = estimate_provide_done_bytes(*qmade);
    } else {
        made->ok = translate_program(hash, bytes, size, ctx, made->t, made->samplers);
    }
    made->bytes = estimate_provide_done_bytes(*made);
    out = made->t;
    if (qmade) {
        {
            std::lock_guard lk(g_provide_cache.mu);
            qflight->result = qmade;
            qflight->ready = true;
            g_provide_cache.in_flight.erase(qkey);
            g_provide_cache.insert_locked(qkey, qmade);
        }
        qflight->cv.notify_all();
        count_qsm_pair(1);
    }

    bool first_log = false;
    {
        std::lock_guard lk(g_provide_cache.mu);
        flight->result = made;
        flight->ready = true;
        g_provide_cache.in_flight.erase(key);
        guard.armed = false;
        g_provide_cache.insert_locked(key, made);
        if (log_asked_enabled())
            first_log = g_provide_cache.logged.emplace(key).second;
    }
    flight->cv.notify_all();

    if (first_log)
        log_asked_program(hash, size, ctx.stage, *made);
    return made->ok && bind_cached_samplers(hash, made->samplers, ctx, out);
}

#endif

} // namespace translation_detail

QsmPairScope::QsmPairScope(bool pair) noexcept {
#ifdef HOST_WITH_TRANSLATOR
    // VKX_QSM_PAIR=0: every translation on its own, as before (A/B timing, or to rule the pairing out)
    static const bool off = [] {
        const char* e = std::getenv("VKX_QSM_PAIR");
        return e && *e == '0';
    }();
    prev_ = translation_detail::tl_qsm_pair;
    translation_detail::tl_qsm_pair = pair && !off;
#else
    prev_ = pair;
#endif
}
QsmPairScope::~QsmPairScope() {
#ifdef HOST_WITH_TRANSLATOR
    translation_detail::tl_qsm_pair = prev_;
#endif
}
void qsm_pair_stats(uint64_t out[4]) noexcept {
    for (int i = 0; i < 4; ++i)
#ifdef HOST_WITH_TRANSLATOR
        out[i] = translation_detail::g_qsm_pair_stats[i].load(std::memory_order_relaxed);
#else
        out[i] = 0;
#endif
}

std::string translation_refusal(uint64_t program_hash) {
    if (!translation_provider_registered())
        return "no translation provider in this build (VKX_WITH_TRANSLATOR off)";
    std::lock_guard lk(g_refusal_mu);
    auto it = g_refusals.find(program_hash);
    return it == g_refusals.end() ? std::string() : it->second;
}

void flush_translation_refusals_summary() {
    std::lock_guard lk(g_refusal_mu);
    if (g_refusal_items.empty() || g_refusal_summary_emitted)
        return;
    g_refusal_summary_emitted = true;
    constexpr size_t kMaxShown = 4;
    std::string first;
    for (size_t i = 0; i < std::min(g_refusal_items.size(), kMaxShown); ++i) {
        const auto& it = g_refusal_items[i];
        char item[128];
        std::snprintf(item, sizeof item, "%s0x%016" PRIx64 ":%s@0x%x", i ? "," : "", it.hash, it.reason.c_str(),
                      it.offset);
        first += item;
    }
    const char* file = (g_refusal_fd != os::kNoFd) ? "translation_refused.tsv" : "-";
    DIAG_ALWAYS(shader_translation_refused, "count=%zu first=%s file=%s", g_refusal_items.size(), first.c_str(), file);
    if (g_refusal_fd != os::kNoFd) {
        os::close(g_refusal_fd);
        g_refusal_fd = os::kNoFd;
    }
}

void set_translation_cache_budget_for_test(size_t max_bytes) {
#ifdef HOST_WITH_TRANSLATOR
    std::lock_guard lk(g_provide_cache.mu);
    g_provide_cache.budget_override = max_bytes;
    g_provide_cache.evict_to_locked(g_provide_cache.effective_budget_locked());
#else
    (void)max_bytes;
#endif
}

void reset_translation_cache_budget_for_test() {
#ifdef HOST_WITH_TRANSLATOR
    std::lock_guard lk(g_provide_cache.mu);
    g_provide_cache.budget_override = std::numeric_limits<size_t>::max();
#endif
}

void clear_translation_cache_for_test() {
    translation_detail::clear_provide_cache();
}

void translation_cache_stats_for_test(size_t& out_entries, size_t& out_bytes, uint64_t& out_hits, uint64_t& out_misses,
                                      uint64_t& out_coalesced, uint64_t& out_evictions) {
#ifdef HOST_WITH_TRANSLATOR
    std::lock_guard lk(g_provide_cache.mu);
    out_entries = g_provide_cache.lru.size();
    out_bytes = g_provide_cache.cur_bytes;
    out_hits = g_provide_cache.hits;
    out_misses = g_provide_cache.misses;
    out_coalesced = g_provide_cache.coalesced;
    out_evictions = g_provide_cache.evictions;
#else
    out_entries = out_bytes = 0;
    out_hits = out_misses = out_coalesced = out_evictions = 0;
#endif
}

void translation_dual_stats_for_test(uint64_t& out_dual_calls, uint64_t& out_same_as_generic,
                                     uint64_t& out_distinct_direct) {
#ifdef HOST_WITH_TRANSLATOR
    std::lock_guard lk(g_provide_cache.mu);
    out_dual_calls = g_provide_cache.dual_calls;
    out_same_as_generic = g_provide_cache.dual_same_as_generic;
    out_distinct_direct = g_provide_cache.dual_distinct_direct;
#else
    out_dual_calls = out_same_as_generic = out_distinct_direct = 0;
#endif
}

} // namespace host::app
