#include "gfx/pipeline_scheduler.h"

#include "diag/diag.h"
#include "os/thread.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <utility>

namespace host::gfx {

namespace {

std::atomic<BackgroundCcdAffinityFn> g_bg_ccd_affinity_fn{nullptr};
os::CheckedMutex g_init_affinity_mu;
bool g_has_init_affinity HOST_GUARDED_BY(g_init_affinity_mu) = false;
host::os::CpuSet g_init_affinity HOST_GUARDED_BY(g_init_affinity_mu){};

os::CheckedMutex g_test_budget_mu;
PipelineSchedulerTestBudget g_test_budget HOST_GUARDED_BY(g_test_budget_mu){};

// Background shader-compile threads run at +12 nice above their creator (clamped to 19): Linux CFS weight ~70 vs 1024
// at nice 0 (14.6x weight for nice-0 audio and game threads on contested cores, zero throughput loss on idle cores).
constexpr int kBackgroundCompileNiceDelta = 12;

void apply_low_compile_priority() noexcept {
    int base = 0;
    if (!os::get_thread_nice(os::thread_id(), base)) {
        os::lower_current_thread_priority();
        return;
    }
    const int want = std::min(19, base + kBackgroundCompileNiceDelta);
    if (want > base)
        (void)os::set_thread_nice(os::thread_id(), want);
}

} // namespace

void set_background_ccd_affinity_provider(BackgroundCcdAffinityFn fn) noexcept {
    g_bg_ccd_affinity_fn.store(fn, std::memory_order_release);
}

BackgroundCcdAffinityFn background_ccd_affinity_provider() noexcept {
    return g_bg_ccd_affinity_fn.load(std::memory_order_acquire);
}

void capture_initial_process_affinity() noexcept {
    host::os::CpuSet mask{};
    if (!os::get_process_affinity(mask) || os::cpu_count(mask) == 0)
        return;
    os::CheckedLockGuard lk(g_init_affinity_mu);
    g_init_affinity = mask;
    g_has_init_affinity = true;
}

bool initial_process_affinity(host::os::CpuSet& out_mask) noexcept {
    os::CheckedLockGuard lk(g_init_affinity_mu);
    if (!g_has_init_affinity)
        return false;
    out_mask = g_init_affinity;
    return true;
}

void set_pipeline_scheduler_test_budget(PipelineSchedulerTestBudget budget) noexcept {
    os::CheckedLockGuard lk(g_test_budget_mu);
    g_test_budget = budget;
}

size_t PipelineScheduler::default_boot_workers() noexcept {
    return boot_workers_for(std::thread::hardware_concurrency());
}

size_t PipelineScheduler::default_play_workers(BackgroundCcdAffinityFn affinity_fn) noexcept {
    const BackgroundCcdAffinityFn fn = affinity_fn ? affinity_fn : background_ccd_affinity_provider();
    if (fn) {
        host::os::CpuSet bg{};
        if (fn(bg)) {
            const int cpus = os::cpu_count(bg);
            if (cpus > 0)
                return play_workers_for_ccd(cpus);
        }
    }
    return play_workers_for(std::thread::hardware_concurrency());
}

PipelineScheduler::PipelineScheduler(PipelineSchedulerConfig cfg) : cfg_(std::move(cfg)) {
    if (cfg_.boot_workers == 0 && cfg_.play_workers == 0 && !cfg_.start_paused) {
        os::CheckedLockGuard lk(g_test_budget_mu);
        if (g_test_budget.active) {
            cfg_.boot_workers = g_test_budget.boot_workers;
            cfg_.play_workers = g_test_budget.play_workers;
            cfg_.critical_workers = g_test_budget.critical_workers;
        }
    }
    boot_auto_ = cfg_.boot_workers == 0;
    play_auto_ = cfg_.play_workers == 0;
    boot_budget_ = cfg_.boot_workers > 0 ? cfg_.boot_workers : default_boot_workers();
    play_budget_ = cfg_.play_workers > 0 ? cfg_.play_workers : default_play_workers(cfg_.background_affinity);
    active_budget_ = cfg_.start_paused ? 0 : boot_budget_;
    critical_budget_ = cfg_.start_paused ? 0 : cfg_.critical_workers;
    has_boot_affinity_ = initial_process_affinity(boot_affinity_);
}

PipelineScheduler::~PipelineScheduler() {
    stop();
}

std::list<PipelineScheduler::Job>::iterator PipelineScheduler::insert_locked(Job&& job) {
    auto& q = queues_[size_t(job.priority)];
    auto pos = q.end();
    if (job.weight != 0) {
        while (pos != q.begin() && std::prev(pos)->weight < job.weight)
            --pos;
    }
    return q.insert(pos, std::move(job));
}

size_t PipelineScheduler::first_bg_lane_locked() const noexcept {
    const size_t crit_total = critical_busy_ + queues_[0].size();
    return (critical_budget_ > 0 && crit_total <= critical_budget_) ? 1 : 0;
}

bool PipelineScheduler::has_work_locked(size_t first_lane, size_t last_lane) const noexcept {
    for (size_t p = first_lane; p <= last_lane; ++p)
        if (!queues_[p].empty())
            return true;
    return false;
}

PipelineScheduler::Job PipelineScheduler::pop_locked(size_t first_lane, size_t last_lane) {
    for (size_t p = first_lane; p <= last_lane; ++p) {
        if (!queues_[p].empty()) {
            Job job = std::move(queues_[p].front());
            queues_[p].pop_front();
            active_.at(job.key).in_flight = true;
            return job;
        }
    }
    return {};
}

void PipelineScheduler::apply_worker_affinity(PipelineSchedulerPhase phase) const noexcept {
    if (phase == PipelineSchedulerPhase::Play) {
        const BackgroundCcdAffinityFn fn =
            cfg_.background_affinity ? cfg_.background_affinity : background_ccd_affinity_provider();
        if (fn) {
            host::os::CpuSet bg{};
            if (fn(bg) && os::cpu_count(bg) > 0) {
                (void)os::set_current_thread_affinity(bg);
                return;
            }
        }
    }
    if (has_boot_affinity_)
        (void)os::set_current_thread_affinity(boot_affinity_);
}

void PipelineScheduler::spawn_bg_locked() {
    size_t bg_queued = 0;
    const size_t first = first_bg_lane_locked();
    for (size_t p = first; p < kPriorityCount; ++p) {
        if (p == 0 && critical_budget_ > 0) {
            const size_t crit_total = critical_busy_ + queues_[0].size();
            bg_queued += crit_total > critical_budget_ ? (crit_total - critical_budget_) : 0;
        } else {
            bg_queued += queues_[p].size();
        }
    }
    while (!stopped_ && live_workers_ < active_budget_ && live_workers_ < busy_workers_ + bg_queued) {
        ++live_workers_;
        threads_.emplace_back([this] { worker_loop(/*critical=*/false); });
    }
}

void PipelineScheduler::spawn_crit_locked() {
    if (active_budget_ == 0)
        return;
    const size_t crit_queued = queues_[0].size();
    while (!stopped_ && critical_live_ < critical_budget_ && critical_live_ < critical_busy_ + crit_queued) {
        ++critical_live_;
        critical_threads_.emplace_back([this] { worker_loop(/*critical=*/true); });
    }
}

void PipelineScheduler::finish_locked(const PipelineJobKey& key, uint64_t tag, std::string label,
                                      PipelineJobOutcome outcome, bool threw, const char* exc_what, JobRunner runner) {
    const size_t ki = size_t(key.kind);
    if (threw)
        kind_failures_[ki].push_back({tag, std::move(label), exc_what ? exc_what : "unknown exception"});
    active_.erase(key);
    if (runner == JobRunner::Background)
        --busy_workers_;
    else if (runner == JobRunner::Critical)
        --critical_busy_;
    --kind_pending_[ki];
    ++kind_completed_[ki];
    if (outcome == PipelineJobOutcome::Done)
        done_keys_.insert(key);
    if (waiter_count_ > 0)
        done_cv_.notify_all();
}

void PipelineScheduler::run_and_finish(Job&& job, JobRunner runner) {
    PipelineJobOutcome outcome = PipelineJobOutcome::Done;
    bool threw = false;
    std::string exc_msg;
    try {
        if (job.fn)
            outcome = job.fn();
    } catch (const std::exception& e) {
        threw = true;
        exc_msg = e.what();
        outcome = PipelineJobOutcome::Retryable;
        if (cfg_.on_exception)
            cfg_.on_exception(job.label, e.what());
    } catch (...) {
        threw = true;
        exc_msg = "an exception that is not a std::exception";
        outcome = PipelineJobOutcome::Retryable;
        if (cfg_.on_exception)
            cfg_.on_exception(job.label, exc_msg.c_str());
    }
    os::CheckedLockGuard lk(mu_);
    finish_locked(job.key, job.tag, std::move(job.label), outcome, threw, threw ? exc_msg.c_str() : nullptr, runner);
}

void PipelineScheduler::worker_loop(bool critical) {
    const char* name = critical ? "pipeline-crit" : "pipeline-sched";
    os::set_current_thread_name(name);
    diag::set_thread_name(name);
    if (critical) {
        if (has_boot_affinity_)
            (void)os::set_current_thread_affinity(boot_affinity_);
    } else if (cfg_.lower_priority) {
        apply_low_compile_priority();
    }

    std::condition_variable& cv = critical ? crit_cv_ : work_cv_;
    uint64_t my_affinity_gen = 0;

    for (;;) {
        Job job{};
        PipelineSchedulerPhase want_phase = PipelineSchedulerPhase::Boot;
        bool update_affinity = false;
        {
            os::CheckedUniqueLock lk(mu_);
            size_t& live = critical ? critical_live_ : live_workers_;
            size_t& idle = critical ? critical_idle_ : idle_workers_;
            size_t& busy = critical ? critical_busy_ : busy_workers_;
            for (;;) {
                const bool exit_now =
                    stopped_ || (critical ? (active_budget_ == 0 || live > critical_budget_) : (live > active_budget_));
                if (exit_now) {
                    --live;
                    return;
                }
                if (!critical && my_affinity_gen != affinity_gen_) {
                    my_affinity_gen = affinity_gen_;
                    want_phase = phase_;
                    update_affinity = true;
                    break;
                }
                const size_t first = critical ? 0 : first_bg_lane_locked();
                const size_t last = critical ? 0 : (kPriorityCount - 1);
                if (has_work_locked(first, last)) {
                    job = pop_locked(first, last);
                    ++busy;
                    break;
                }
                ++idle;
                lk.wait(cv, [&]() HOST_REQUIRES(mu_) {
                    if (stopped_)
                        return true;
                    if (critical)
                        return active_budget_ == 0 || critical_live_ > critical_budget_ || !queues_[0].empty();
                    return live_workers_ > active_budget_ || my_affinity_gen != affinity_gen_ ||
                           has_work_locked(first_bg_lane_locked(), kPriorityCount - 1);
                });
                --idle;
            }
        }
        if (update_affinity) {
            apply_worker_affinity(want_phase);
            continue;
        }
        run_and_finish(std::move(job), critical ? JobRunner::Critical : JobRunner::Background);
    }
}

PipelineSubmitResult PipelineScheduler::submit(const PipelineJobKey& key, PipelineJobPriority priority, WorkFn fn,
                                               uint64_t tag, std::string label, uint64_t weight) {
    bool notify_bg = false;
    bool notify_crit = false;
    PipelineSubmitResult result = PipelineSubmitResult::Enqueued;
    {
        os::CheckedLockGuard lk(mu_);
        if (stopped_)
            return PipelineSubmitResult::Stopped;
        if (done_keys_.find(key) != done_keys_.end())
            return PipelineSubmitResult::Deduplicated;

        auto wake_locked = [&](PipelineJobPriority prio) HOST_REQUIRES(mu_) {
            if (prio == PipelineJobPriority::Critical && critical_budget_ > 0) {
                if (critical_idle_ > 0)
                    notify_crit = true;
                spawn_crit_locked();
                if (critical_busy_ + queues_[size_t(PipelineJobPriority::Critical)].size() > critical_budget_) {
                    if (idle_workers_ > 0)
                        notify_bg = true;
                    spawn_bg_locked();
                }
            } else {
                if (idle_workers_ > 0)
                    notify_bg = true;
                spawn_bg_locked();
            }
        };

        if (const auto it = active_.find(key); it != active_.end()) {
            Tracked& t = it->second;
            if (!t.in_flight && size_t(priority) < size_t(t.priority)) {
                Job moved = std::move(*t.it);
                queues_[size_t(t.priority)].erase(t.it);
                moved.priority = priority;
                moved.weight = weight;
                t.priority = priority;
                t.it = insert_locked(std::move(moved));
                result = PipelineSubmitResult::Promoted;
                wake_locked(priority);
            } else {
                return PipelineSubmitResult::Deduplicated;
            }
        } else {
            Job job{key, priority, tag, weight, label, std::move(fn)};
            auto qit = insert_locked(std::move(job));
            active_.emplace(key, Tracked{false, priority, qit, tag, std::move(label)});
            ++kind_pending_[size_t(key.kind)];
            result = PipelineSubmitResult::Enqueued;
            wake_locked(priority);
        }
    }
    if (notify_crit)
        crit_cv_.notify_one();
    if (notify_bg)
        work_cv_.notify_one();
    return result;
}

PipelinePromoteResult PipelineScheduler::promote_or_steal(const PipelineJobKey& key) {
    bool notify_bg = false;
    bool notify_crit = false;
    {
        os::CheckedLockGuard lk(mu_);
        if (done_keys_.find(key) != done_keys_.end())
            return PipelinePromoteResult::Done;
        const auto it = active_.find(key);
        if (it == active_.end())
            return PipelinePromoteResult::NotFound;
        Tracked& t = it->second;
        if (t.in_flight)
            return PipelinePromoteResult::InFlight;
        if (stopped_)
            return PipelinePromoteResult::NotFound;

        const bool crit_slot = active_budget_ > 0 && critical_budget_ > 0 && critical_busy_ < critical_budget_;
        const bool bg_slot = active_budget_ > 0 && busy_workers_ < active_budget_;
        if (!crit_slot && !bg_slot) {
            // Keep key tracked as InFlight until finish_stolen() so concurrent submit() deduplicates and wait_key()
            // waits until the stealer's inline build completes.
            queues_[size_t(t.priority)].erase(t.it);
            t.in_flight = true;
            return PipelinePromoteResult::Stolen;
        }
        if (t.priority != PipelineJobPriority::Critical) {
            Job moved = std::move(*t.it);
            queues_[size_t(t.priority)].erase(t.it);
            moved.priority = PipelineJobPriority::Critical;
            moved.weight = 0;
            t.priority = PipelineJobPriority::Critical;
            t.it = insert_locked(std::move(moved));
        }
        if (crit_slot) {
            spawn_crit_locked();
            notify_crit = true;
        } else {
            spawn_bg_locked();
            notify_bg = true;
        }
    }
    if (notify_crit)
        crit_cv_.notify_one();
    if (notify_bg)
        work_cv_.notify_one();
    return PipelinePromoteResult::Promoted;
}

void PipelineScheduler::wait_key(const PipelineJobKey& key) {
    os::CheckedUniqueLock lk(mu_);
    ++waiter_count_;
    lk.wait(done_cv_, [&]() HOST_REQUIRES(mu_) { return stopped_ || active_.find(key) == active_.end(); });
    --waiter_count_;
}

void PipelineScheduler::finish_stolen(const PipelineJobKey& key, PipelineJobOutcome outcome) {
    os::CheckedLockGuard lk(mu_);
    if (const auto it = active_.find(key); it != active_.end()) {
        const uint64_t tag = it->second.tag;
        std::string label = std::move(it->second.label);
        finish_locked(key, tag, std::move(label), outcome, false, nullptr, JobRunner::Stolen);
    } else if (outcome == PipelineJobOutcome::Done) {
        done_keys_.insert(key);
    }
}

void PipelineScheduler::record_failure(PipelineJobKind kind, uint64_t tag, std::string label, std::string why) {
    os::CheckedLockGuard lk(mu_);
    kind_failures_[size_t(kind)].push_back({tag, std::move(label), why.empty() ? "job failed" : std::move(why)});
}

PipelineDrainResult PipelineScheduler::wait_kind_for(PipelineJobKind kind,
                                                     std::chrono::milliseconds no_progress_timeout) {
    return wait_kinds_for({kind}, no_progress_timeout);
}

PipelineDrainResult PipelineScheduler::wait_kinds_for(std::initializer_list<PipelineJobKind> kinds,
                                                      std::chrono::milliseconds no_progress_timeout) {
    std::array<bool, kKindCount> want{};
    for (PipelineJobKind k : kinds)
        want[size_t(k)] = true;
    auto total_pending = [&]() HOST_REQUIRES(mu_) noexcept {
        size_t n = 0;
        for (size_t i = 0; i < kKindCount; ++i)
            if (want[i])
                n += kind_pending_[i];
        return n;
    };
    auto total_completed = [&]() HOST_REQUIRES(mu_) noexcept {
        size_t n = 0;
        for (size_t i = 0; i < kKindCount; ++i)
            if (want[i])
                n += kind_completed_[i];
        return n;
    };

    os::CheckedUniqueLock lk(mu_);
    ++waiter_count_;
    while (!stopped_ && total_pending() > 0) {
        if (no_progress_timeout.count() <= 0)
            break;
        const size_t done_before = total_completed();
        const auto deadline = std::chrono::steady_clock::now() + no_progress_timeout;
        const bool progressed = lk.wait_until(done_cv_, deadline, [&]() HOST_REQUIRES(mu_) {
            return stopped_ || total_pending() == 0 || total_completed() != done_before;
        });
        if (!progressed)
            break;
    }
    --waiter_count_;

    PipelineDrainResult out{};
    out.completed_count = total_completed();
    for (size_t i = 0; i < kKindCount; ++i) {
        if (!want[i])
            continue;
        const auto& fs = kind_failures_[i];
        out.failures.insert(out.failures.end(), fs.begin(), fs.end());
    }
    const size_t rem = total_pending();
    if (rem == 0 && !stopped_) {
        out.completed = true;
        return out;
    }
    out.timed_out = !stopped_ && rem > 0;
    for (const auto& [k, t] : active_) {
        if (!want[size_t(k.kind)])
            continue;
        if (t.in_flight)
            ++out.in_flight;
        else
            ++out.queued;
        out.outstanding.push_back({t.tag, t.label, t.in_flight});
    }
    return out;
}

void PipelineScheduler::wait_kinds(std::initializer_list<PipelineJobKind> kinds) {
    os::CheckedUniqueLock lk(mu_);
    auto all_idle = [&]() HOST_REQUIRES(mu_) {
        for (PipelineJobKind k : kinds)
            if (kind_pending_[size_t(k)] != 0)
                return false;
        return true;
    };
    ++waiter_count_;
    lk.wait(done_cv_, [&]() HOST_REQUIRES(mu_) { return stopped_ || all_idle(); });
    --waiter_count_;
}

void PipelineScheduler::set_phase(PipelineSchedulerPhase phase) {
    {
        os::CheckedLockGuard lk(mu_);
        phase_ = phase;
        active_budget_ = (phase == PipelineSchedulerPhase::Boot) ? boot_budget_ : play_budget_;
        ++affinity_gen_;
        if (!queues_[0].empty())
            spawn_crit_locked();
        spawn_bg_locked();
    }
    work_cv_.notify_all();
    crit_cv_.notify_all();
}

bool PipelineScheduler::step_one_inline() {
    Job job{};
    {
        os::CheckedLockGuard lk(mu_);
        if (stopped_ || !has_work_locked(0, kPriorityCount - 1))
            return false;
        job = pop_locked(0, kPriorityCount - 1);
        ++busy_workers_;
    }
    run_and_finish(std::move(job), JobRunner::Background);
    return true;
}

PipelineSchedulerStats PipelineScheduler::stats() const noexcept {
    os::CheckedLockGuard lk(mu_);
    return {boot_budget_, play_budget_, active_budget_, phase_, boot_auto_, play_auto_};
}

void PipelineScheduler::stop() {
    std::vector<std::thread> to_join;
    std::vector<std::thread> crit_to_join;
    {
        os::CheckedLockGuard lk(mu_);
        if (stopped_ && threads_.empty() && critical_threads_.empty())
            return;
        stopped_ = true;
        for (auto& q : queues_) {
            for (const Job& j : q) {
                active_.erase(j.key);
                --kind_pending_[size_t(j.key.kind)];
            }
            q.clear();
        }
        to_join.swap(threads_);
        crit_to_join.swap(critical_threads_);
    }
    work_cv_.notify_all();
    crit_cv_.notify_all();
    done_cv_.notify_all();
    for (std::thread& t : to_join)
        if (t.joinable())
            t.join();
    for (std::thread& t : crit_to_join)
        if (t.joinable())
            t.join();
}

} // namespace host::gfx
