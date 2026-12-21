#pragma once

// Single prioritized, content-key-deduplicated pipeline compile/restore/link scheduler for host/gfx.
// Replaces the four separate worker pools (gpl-prewarm, pso62-prep, gfx-link, pgo-spec) with one thread budget:
// wide across all process CPUs during boot/splash, narrowed to 2-4 low-priority threads pinned to the frequency
// cores (non-V-Cache CCD) once play begins, plus a small reserved normal-priority lane for non-waiting P0 Critical
// bind-time jobs (graphics links and quad-sample-mask variants).

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "os/thread.h"
#include "os/thread_safety.h"

namespace host::gfx {

// Provider returning the frequency-core (non-V-Cache CCD) CPU affinity mask for play-phase background workers.
// Returns false when CCD pinning is off or the CPU is symmetric / single-CCD.
using BackgroundCcdAffinityFn = bool (*)(host::os::CpuSet& out_mask);

void set_background_ccd_affinity_provider(BackgroundCcdAffinityFn fn) noexcept;
BackgroundCcdAffinityFn background_ccd_affinity_provider() noexcept;

// Captures the initial (unpinned) process CPU affinity mask so boot and critical workers never inherit a
// V-Cache-pinned creator thread's mask.
void capture_initial_process_affinity() noexcept;
bool initial_process_affinity(host::os::CpuSet& out_mask) noexcept;

// Strict priority classes (lower numeric value runs first; FIFO within each class unless weighted).
enum class PipelineJobPriority : uint8_t {
    Critical = 0, // P0: needed now by a recording thread (bind-time graphics links, QSM, promoted compute)
    Session = 1,  // P1: created by the game this session, in creation order
    Prewarm = 2,  // P2: used in earlier sessions (manifest restores, warm PGO restores)
    Upgrade = 3,  // P3: everything else and optional upgrades (cold PGO, direct-buffer, batched-CS)
    Count = 4,
};

// Job domain / library granularity tag mixed into PipelineJobKey.
enum class PipelineJobKind : uint8_t {
    ComputeCompile = 0,   // cold CS compilation into store / resident pipeline (key = cs_store_key)
    PrewarmCompute = 1,   // manifest CS restore from store (key = cs_store_key)
    PrewarmPr = 2,        // manifest PR library restore from store (key = pr_store_key)
    PrewarmFs = 3,        // manifest FS library restore from store (key = fs_store_key)
    GfxPrLib = 4,         // deferred PR library build/restore (key = pr_store_key)
    GfxFsLib = 5,         // deferred FS library build/restore (key = fs_store_key)
    GfxLink = 6,          // deferred graphics PSO link (key = entry->hash)
    QuadSampleMask = 7,   // quad-sample-mask graphics variant (key = entry->hash)
    BatchedCompute = 8,   // batched compute instancing variant (key = store_key_compute_batched)
    BatchedMesh = 9,      // batched multi-draw mesh variant (key = pr_store_key with batched=true)
    PgoProbe = 10,        // PGO stage recipe probe (key = stage recipe key)
    PgoVariant = 11,      // PGO specialized variant restore/compile (key = (entry->unique_id, witness_id))
    UtilityPrebuild = 12, // host-owned Z-ROP depth lowering and indirect-arg prep utility pipelines
    Count = 13,
};

struct PipelineJobKey {
    uint64_t lo = 0;
    uint64_t hi = 0;
    PipelineJobKind kind = PipelineJobKind::ComputeCompile;

    bool operator==(const PipelineJobKey&) const noexcept = default;
};

struct PipelineJobKeyHash {
    size_t operator()(const PipelineJobKey& k) const noexcept {
        uint64_t h = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull);
        h ^= uint64_t(k.kind) * 0xbf58476d1ce4e5b9ull;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return size_t(h);
    }
};

enum class PipelineJobOutcome : uint8_t {
    Done = 0,      // completed normally; keep content key deduplicated
    Completed = 1, // completed normally; do not retain key in done_keys_ (owner tracks completion)
    Retryable = 2, // failed or threw; erase key so a later submission can retry
};

enum class PipelineSubmitResult : uint8_t {
    Enqueued = 0,     // new job accepted into queue
    Promoted = 1,     // existing queued job raised to a higher priority
    Deduplicated = 2, // already queued at >= priority, in-flight, or already done
    Stopped = 3,      // scheduler stopped; job rejected
};

enum class PipelinePromoteResult : uint8_t {
    NotFound = 0, // key not queued or in-flight
    Promoted = 1, // was queued and promoted to Critical (worker idle or spawnable)
    Stolen = 2,   // was queued, all workers saturated; marked InFlight under caller (must call finish_stolen)
    InFlight = 3, // currently executing on a worker or stealer; caller may wait
    Done = 4,     // already completed
};

enum class PipelineSchedulerPhase : uint8_t {
    Boot = 0, // wide thread budget across all process CPUs (boot & splash)
    Play = 1, // 2..4 low-priority threads pinned to frequency cores (non-V-Cache CCD)
};

// The automatic worker counts for `hw` hardware threads (0 = unknown). Pure, so tests can check the table.
constexpr size_t boot_workers_for(unsigned hw) noexcept {
    return hw == 0 ? 4 : size_t(hw / 2u < 4u ? 4u : hw / 2u > 14u ? 14u : hw / 2u);
}
constexpr size_t play_workers_for(unsigned hw) noexcept {
    return hw == 0 ? 2 : size_t(hw / 8u < 2u ? 2u : hw / 8u > 4u ? 4u : hw / 8u);
}
// With a background CCD (its `cpus` processors), play workers come from it instead.
constexpr size_t play_workers_for_ccd(int cpus) noexcept {
    return size_t(cpus / 4 < 2 ? 2 : cpus / 4 > 4 ? 4 : cpus / 4);
}

struct PipelineSchedulerConfig {
    size_t boot_workers = 0;     // 0 = auto (clamped 4..14 from hardware concurrency)
    size_t play_workers = 0;     // 0 = auto (clamped 2..4 from frequency CCD / hardware concurrency)
    size_t critical_workers = 2; // reserved normal-priority unpinned workers for P0 Critical jobs (0 = none)
    bool lower_priority = true;
    bool start_paused = false;                             // test seam: no workers spawn; drive via step_one_inline()
    BackgroundCcdAffinityFn background_affinity = nullptr; // null = use global provider
    std::function<void(const std::string& label, const char* why)> on_exception;
};

// Test-only construction config override applied when PipelineScheduler is constructed with default auto budgets.
struct PipelineSchedulerTestBudget {
    size_t boot_workers = 0;
    size_t play_workers = 0;
    size_t critical_workers = 2;
    bool active = false;
};
void set_pipeline_scheduler_test_budget(PipelineSchedulerTestBudget budget) noexcept;

struct PipelineSchedulerStats {
    size_t boot_budget = 0;
    size_t play_budget = 0;
    size_t active_budget = 0;
    PipelineSchedulerPhase phase = PipelineSchedulerPhase::Boot;
    bool boot_auto = true; // boot_budget came from boot_workers_for, not a config or test budget
    bool play_auto = true;
};

struct PipelineOutstandingJob {
    uint64_t tag = 0;
    std::string label;
    bool in_flight = false;
};

struct PipelineKindFailure {
    uint64_t tag = 0;
    std::string label;
    std::string why;
};

struct PipelineDrainResult {
    bool completed = false;
    bool timed_out = false;
    size_t completed_count = 0;
    size_t in_flight = 0;
    size_t queued = 0;
    std::vector<PipelineOutstandingJob> outstanding;
    std::vector<PipelineKindFailure> failures;
};

class PipelineScheduler {
  public:
    using WorkFn = std::function<PipelineJobOutcome()>;

    explicit PipelineScheduler(PipelineSchedulerConfig cfg = {});
    ~PipelineScheduler();

    PipelineScheduler(const PipelineScheduler&) = delete;
    PipelineScheduler& operator=(const PipelineScheduler&) = delete;

    // Submit a job deduplicated by `key`. If `key` is queued at a lower priority, promotes it in O(1).
    // Optional `weight` (default 0 = strict FIFO) orders weighted jobs descending within their priority lane.
    PipelineSubmitResult submit(const PipelineJobKey& key, PipelineJobPriority priority, WorkFn fn, uint64_t tag = 0,
                                std::string label = {}, uint64_t weight = 0);

    // Promote a queued job to Critical (P0) when a worker slot is available, or steal it (marking it InFlight under
    // the caller) when saturated. Returns InFlight if already running, Done if completed, NotFound if absent.
    PipelinePromoteResult promote_or_steal(const PipelineJobKey& key);

    // Block until `key` is neither queued nor in-flight (or the scheduler stops).
    void wait_key(const PipelineJobKey& key);

    // Complete a job previously returned as `PipelinePromoteResult::Stolen`, clearing InFlight and waking waiters.
    void finish_stolen(const PipelineJobKey& key, PipelineJobOutcome outcome = PipelineJobOutcome::Done);

    // Wait for all queued and in-flight jobs of `kind` to finish, stopping loudly only if no job of `kind` completes
    // for `no_progress_timeout` (0 ms = immediate snapshot).
    PipelineDrainResult wait_kind_for(PipelineJobKind kind, std::chrono::milliseconds no_progress_timeout);

    // Wait until all queued and in-flight jobs across `kinds` are simultaneously idle, stopping only if no job
    // across `kinds` completes for `no_progress_timeout` (0 ms = immediate snapshot). Collects failures from all kinds.
    PipelineDrainResult wait_kinds_for(std::initializer_list<PipelineJobKind> kinds,
                                       std::chrono::milliseconds no_progress_timeout);

    // Record a terminal non-exception job failure (e.g., deferred Vulkan link/library refusal) so wait_kind_for /
    // wait_kinds_for surfaces it instead of reporting Done.
    void record_failure(PipelineJobKind kind, uint64_t tag, std::string label, std::string why);

    // Wait unboundedly until all queued and in-flight jobs across `kinds` finish (or stop()).
    void wait_kinds(std::initializer_list<PipelineJobKind> kinds);

    // Transition between Boot (wide) and Play (2..4 threads on frequency cores).
    void set_phase(PipelineSchedulerPhase phase);

    // Test seam for `start_paused` schedulers: pop and run one highest-priority queued job inline.
    bool step_one_inline();

    PipelineSchedulerStats stats() const noexcept;

    // Stop accepting new jobs, clear queued jobs, wake all waiters, and join every worker thread.
    void stop();

    static size_t default_boot_workers() noexcept;
    static size_t default_play_workers(BackgroundCcdAffinityFn affinity_fn = nullptr) noexcept;

  private:
    static constexpr size_t kPriorityCount = size_t(PipelineJobPriority::Count);
    static constexpr size_t kKindCount = size_t(PipelineJobKind::Count);
    enum class JobRunner : uint8_t { Background = 0, Critical = 1, Stolen = 2 };

    struct Job {
        PipelineJobKey key{};
        PipelineJobPriority priority = PipelineJobPriority::Upgrade;
        uint64_t tag = 0;
        uint64_t weight = 0;
        std::string label;
        WorkFn fn;
    };

    struct Tracked {
        bool in_flight = false;
        PipelineJobPriority priority = PipelineJobPriority::Upgrade;
        std::list<Job>::iterator it{};
        uint64_t tag = 0;
        std::string label;
    };

    std::list<Job>::iterator insert_locked(Job&& job) HOST_REQUIRES(mu_);
    size_t first_bg_lane_locked() const noexcept HOST_REQUIRES(mu_);
    bool has_work_locked(size_t first_lane, size_t last_lane) const noexcept HOST_REQUIRES(mu_);
    Job pop_locked(size_t first_lane, size_t last_lane) HOST_REQUIRES(mu_);
    void spawn_bg_locked() HOST_REQUIRES(mu_);
    void spawn_crit_locked() HOST_REQUIRES(mu_);
    void worker_loop(bool critical);
    void run_and_finish(Job&& job, JobRunner runner);
    void finish_locked(const PipelineJobKey& key, uint64_t tag, std::string label, PipelineJobOutcome outcome,
                       bool threw, const char* exc_what, JobRunner runner) HOST_REQUIRES(mu_);
    void apply_worker_affinity(PipelineSchedulerPhase phase) const noexcept;

    PipelineSchedulerConfig cfg_;
    size_t boot_budget_ = 4;
    size_t play_budget_ = 2;
    bool boot_auto_ = true;
    bool play_auto_ = true;
    host::os::CpuSet boot_affinity_{};
    bool has_boot_affinity_ = false;

    mutable host::os::CheckedMutex mu_;
    std::condition_variable work_cv_;
    std::condition_variable crit_cv_;
    std::condition_variable done_cv_;

    PipelineSchedulerPhase phase_ HOST_GUARDED_BY(mu_) = PipelineSchedulerPhase::Boot;
    size_t active_budget_ HOST_GUARDED_BY(mu_) = 4;
    size_t critical_budget_ HOST_GUARDED_BY(mu_) = 2;
    uint64_t affinity_gen_ HOST_GUARDED_BY(mu_) = 1;
    bool stopped_ HOST_GUARDED_BY(mu_) = false;

    size_t live_workers_ HOST_GUARDED_BY(mu_) = 0;
    size_t idle_workers_ HOST_GUARDED_BY(mu_) = 0;
    size_t busy_workers_ HOST_GUARDED_BY(mu_) = 0;
    size_t critical_live_ HOST_GUARDED_BY(mu_) = 0;
    size_t critical_idle_ HOST_GUARDED_BY(mu_) = 0;
    size_t critical_busy_ HOST_GUARDED_BY(mu_) = 0;
    size_t waiter_count_ HOST_GUARDED_BY(mu_) = 0;

    std::array<std::list<Job>, kPriorityCount> queues_ HOST_GUARDED_BY(mu_);
    std::unordered_map<PipelineJobKey, Tracked, PipelineJobKeyHash> active_ HOST_GUARDED_BY(mu_);
    std::unordered_set<PipelineJobKey, PipelineJobKeyHash> done_keys_ HOST_GUARDED_BY(mu_);
    std::array<size_t, kKindCount> kind_pending_ HOST_GUARDED_BY(mu_){};
    std::array<size_t, kKindCount> kind_completed_ HOST_GUARDED_BY(mu_){};
    std::array<std::vector<PipelineKindFailure>, kKindCount> kind_failures_ HOST_GUARDED_BY(mu_);

    std::vector<std::thread> threads_ HOST_GUARDED_BY(mu_);
    std::vector<std::thread> critical_threads_ HOST_GUARDED_BY(mu_);
};

} // namespace host::gfx
