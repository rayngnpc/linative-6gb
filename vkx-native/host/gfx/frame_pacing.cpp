#include "gfx/frame_pacing.h"

#include "diag/timeline.h"
#include "os/clock.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <time.h>

namespace host::gfx {

namespace {

constexpr uint32_t kEventOrigin = 0;
constexpr uint32_t kEventPresent = 2;
constexpr uint32_t kInfinite = 0xFFFFFFFFu;
constexpr uint32_t kWaitFlagPoll = 2u; // read at 0x142482440: (0, 0, NULL, 2, &token) is a poll
constexpr uint32_t kStatOrigin = 0x1000u;
constexpr uint32_t kStatPresent = 0x10000u;
constexpr uint32_t kSlot78Floor120HzUs = 8334u; // the 120 Hz row's 8,333 us, with its rounding (q27/q29)

class SystemClock final : public PacingClock {
  public:
    uint64_t now_ns() override { return os::mono_ns(); }
    void sleep_until_ns(uint64_t t) override {
        // Hybrid sleep + spin tail: sleep through the bulk of the interval, then spin the final 150 us with
        // _mm_pause() using calibrated invariant TSC (diag::tl::now() / tsc_hz()) to avoid repeated clock_gettime
        // calls in the spin loop while still hitting sub-microsecond cadence accuracy.
        constexpr uint64_t kSpinTailNs = 150'000ull;
        uint64_t now = os::mono_ns();
        if (t <= now)
            return;
        if (t - now > kSpinTailNs) {
            os::sleep_until_ns(t - kSpinTailNs);
            now = os::mono_ns();
            if (t <= now)
                return;
        }
        const uint64_t hz = diag::tl::tsc_hz();
        if (hz != 0) {
            const uint64_t rem_ns = t - now;
            const uint64_t end_tsc =
                diag::tl::now() +
                static_cast<uint64_t>((static_cast<unsigned __int128>(rem_ns) * hz) / 1'000'000'000ull);
            while (diag::tl::now() < end_tsc) {
                _mm_pause();
            }
            while (os::mono_ns() < t) {
                _mm_pause();
            }
            return;
        }
        while (os::mono_ns() < t) {
            _mm_pause();
        }
    }
    // Share the host's monotonic rdtscp QPC clock (diag::tl::now(), matching platform/win32/src/win32_time.cpp).
    uint64_t qpc() override { return diag::tl::now(); }
};

uint64_t ceil_div(uint64_t a, uint64_t b) {
    return (a + b - 1) / b;
}

} // namespace

PacingClock& system_pacing_clock() {
    static SystemClock clock;
    return clock;
}

FramePacingPolicy::FramePacingPolicy(PacingConfig config, PacingClock* clock)
    : config_(config), clock_(clock ? clock : &system_pacing_clock()),
      wait_gpu_on_display_flip_(config.wait_gpu_on_display_flip) {
    display_.set_aim_enabled(config_.aim_at_refreshes);
}

void FramePacingPolicy::set_gpu_serial_waiter(GpuSerialWaiter waiter) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (shutting_down_.load(std::memory_order_acquire))
        return;
    gpu_waiter_ = std::move(waiter);
}

void FramePacingPolicy::shutdown() {
    std::unique_lock<std::mutex> lock(mutex_);
    shutting_down_.store(true, std::memory_order_release);
    gpu_waiter_ = {};
    presented_cv_.notify_all();
    drain_cv_.wait(lock, [&] { return active_waits_ == 0; });
}

void FramePacingPolicy::set_wait_gpu_on_display_flip(bool enabled) {
    std::lock_guard<std::mutex> lock(mutex_);
    wait_gpu_on_display_flip_ = enabled;
}

bool FramePacingPolicy::wait_gpu_on_display_flip() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return wait_gpu_on_display_flip_;
}

uint64_t FramePacingPolicy::present_gpu_serial(uint64_t token) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const TokenRecord* r = find_locked(token);
    return (r && r->presented) ? r->present_gpu_serial : 0;
}

void FramePacingPolicy::reconfigure(const PacingConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_ = config;
    display_.set_aim_enabled(config_.aim_at_refreshes);
}

PacingConfig FramePacingPolicy::config() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_;
}

void FramePacingPolicy::set_fg_multi_frame_count(uint32_t count) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.fg_multi_frame_count = count;
}

uint32_t FramePacingPolicy::fg_multi_frame_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.fg_multi_frame_count;
}

void FramePacingPolicy::set_clock(PacingClock* clock) {
    std::lock_guard<std::mutex> lock(mutex_);
    clock_ = clock ? clock : &system_pacing_clock();
    last_present_ns_ = 0;
    origin_phase_ns_ = 0;
    sim_origin_phase_ns_ = 0;
    last_sim_origin_frame_id_ = ~0ull;
    sim_origin_pending_paces_ = 0;
    bound_sim_origin_paces_ = 0;
    sim_origin_wake_head_ = 0;
    for (uint64_t& w : sim_origin_wake_ns_)
        w = 0;
    for (TokenRecord& r : history_) {
        r.has_sim_origin_pace = false;
        r.sim_origin_wake_ns = 0;
    }
    for (uint64_t& w : sim_work_history_ns_)
        w = 0;
    sim_work_count_ = 0;
    sim_origin_active_ = false;
    unpaced_sim_origin_presents_ = 0;
}

uint64_t FramePacingPolicy::interval_for(uint32_t period_us, uint32_t limit_hz,
                                         uint32_t fg_multi_frame_count) noexcept {
    // The game's request: its rate table 0x1461ece60 holds 1e6 / hz to the nearest microsecond (33,333 for 30 Hz,
    // 16,667 for 60). Recover the rate and use the exact interval rounded up, so the game never sees a frame shorter
    // than its nominal one and the cadence is the rate itself (16,667 us as given would be 59.9988 Hz).
    uint64_t game_ns = 0;
    if (period_us != 0) {
        const uint64_t hz = (1'000'000ull + period_us / 2) / period_us;
        game_ns = (hz != 0 && (1'000'000ull + hz / 2) / hz == period_us) ? ceil_div(1'000'000'000ull, hz)
                                                                         : uint64_t(period_us) * 1000ull;
    }
    if (limit_hz == 0)
        return game_ns;
    // When DLSS FG/MFG is active, each real (simulation) frame emits (1 + fg_multi_frame_count) displayed frames,
    // so scale the frame-cap interval by that factor to cap display output FPS instead of real-frame FPS.
    const uint64_t fg_scale = 1ull + uint64_t(fg_multi_frame_count);
    const uint64_t limit_ns = ceil_div(1'000'000'000ull * fg_scale, limit_hz);
    if (period_us == 0)
        return limit_ns;
    // Above what slot 78 can express: the game asks for its 120 Hz floor and the host paces at the limit.
    if (limit_hz > 120 && period_us <= kSlot78Floor120HzUs)
        return limit_ns;
    return std::max(game_ns, limit_ns);
}

uint64_t FramePacingPolicy::interval_ns_locked() const noexcept {
    return interval_for(period_us_, config_.configured_frame_rate_limit_hz, config_.fg_multi_frame_count);
}

uint64_t FramePacingPolicy::interval_ns() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return interval_ns_locked();
}

PacingSnapshot FramePacingPolicy::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {period_us_, interval_ns_locked(), presents_, next_token_ > 1 ? next_token_ - 1 : 0,
            unpaced_sim_origin_presents_};
}

FramePacingPolicy::TokenRecord* FramePacingPolicy::find_locked(uint64_t token) {
    if (token == 0)
        return nullptr;
    TokenRecord& r = history_[token % kHistory];
    return r.token == token ? &r : nullptr;
}

const FramePacingPolicy::TokenRecord* FramePacingPolicy::find_locked(uint64_t token) const {
    if (token == 0)
        return nullptr;
    const TokenRecord& r = history_[token % kHistory];
    return r.token == token ? &r : nullptr;
}

int32_t FramePacingPolicy::set_frame_interval(uint32_t period_us, uint32_t interval_count, uint32_t flags) {
    std::lock_guard<std::mutex> lock(mutex_);
    period_us_ = period_us;
    interval_count_ = interval_count ? interval_count : 1;
    interval_flags_ = flags;
    return kS_OK;
}

int32_t FramePacingPolicy::schedule_frame_event(uint32_t event_type, uint32_t offset_us, uint32_t /*flags*/) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (event_type == kEventOrigin) {
        origin_scheduled_ = true;
        origin_offset_us_ = offset_us;
        // The offset sets the phase once; later origins step by whole intervals from it.
        origin_phase_ns_ = clock_->now_ns() + uint64_t(offset_us) * 1000ull;
        return kS_OK;
    }
    if (event_type == kEventPresent) {
        present_scheduled_ = true;
        present_offset_us_ = offset_us;
        return kS_OK;
    }
    return kE_INVALIDARG;
}

int32_t FramePacingPolicy::wait_frame_event(uint32_t event_type, uint32_t timeout_ms, uint32_t flags,
                                            uint64_t* inout_token) {
    if (!inout_token)
        return kE_POINTER;
    const bool poll = timeout_ms == 0 || (flags & kWaitFlagPoll) != 0;

    if (event_type == kEventOrigin) {
        uint64_t wake = 0;
        PacingClock* clock = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            clock = clock_;
            if (!poll && config_.enforce) {
                const uint64_t now = clock->now_ns();
                const uint64_t step = display_.cadence(interval_ns_locked());
                if (origin_phase_ns_ == 0)
                    origin_phase_ns_ = now;
                if (origin_phase_ns_ > now)
                    wake = origin_phase_ns_;
                if (timeout_ms != kInfinite && wake > now + uint64_t(timeout_ms) * 1'000'000ull)
                    wake = now + uint64_t(timeout_ms) * 1'000'000ull;
                // The next origin: one interval after this one, never in the past.
                origin_phase_ns_ = std::max(origin_phase_ns_, now) + step;
            }
        }
        if (wake != 0)
            clock->sleep_until_ns(wake);
        const uint64_t woke_ns = (!poll && wake != 0) ? clock->now_ns() : 0;
        bool evicted_unpresented = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const uint64_t tok = next_token_++;
            if (next_token_ == 0)
                next_token_ = 1;
            TokenRecord& r = history_[tok % kHistory];
            clear_token_sim_origin_pace_locked(r);
            evicted_unpresented = (r.token != 0 && !r.presented);
            r = {};
            r.token = tok;
            r.origin_qpc = clock_->qpc();
            if (!poll) {
                last_sim_origin_frame_id_ = ~0ull;
                sim_origin_active_ = true;
                r.has_sim_origin_pace = true;
                r.sim_origin_wake_ns = woke_ns;
                ++bound_sim_origin_paces_;
            } else if (sim_origin_pending_paces_ > 0) {
                // Bind the oldest unclaimed sim-origin pace credit (phase 0x0b / Reflex) to this token so coalesced
                // drops and authorize() match credits strictly to their own frame/token.
                r.sim_origin_wake_ns = pop_sim_origin_wake_locked();
                r.has_sim_origin_pace = true;
                ++bound_sim_origin_paces_;
            }
            *inout_token = tok;
        }
        if (evicted_unpresented)
            presented_cv_.notify_all();
        return kS_OK;
    }

    if (event_type == kEventPresent) {
        // D3D12XBOX_FRAME_EVENT_DISPLAY_FLIP (2, 0x142482405): wait for that token's PresentX submission AND for its
        // q0 GPU work (`present_gpu_serial`) to finish. Release `mutex_` before waiting on the GPU semaphore.
        const uint64_t tok = *inout_token;
        uint64_t gpu_serial = 0;
        GpuSerialWaiter waiter;
        const bool infinite = (timeout_ms == kInfinite);
        const auto deadline =
            (!poll && !infinite)
                ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(static_cast<int64_t>(timeout_ms)))
                : std::chrono::steady_clock::time_point{};
        struct ActiveWaitGuard {
            std::mutex& mu;
            uint32_t& count;
            std::condition_variable& drain_cv;
            bool active = false;
            void enter_locked() noexcept {
                if (!active) {
                    ++count;
                    active = true;
                }
            }
            void leave_locked() noexcept {
                if (!active)
                    return;
                active = false;
                if (--count == 0)
                    drain_cv.notify_all();
            }
            ~ActiveWaitGuard() {
                if (!active)
                    return;
                std::lock_guard<std::mutex> lk(mu);
                leave_locked();
            }
        };
        ActiveWaitGuard active_guard{mutex_, active_waits_, drain_cv_};
        {
            std::unique_lock<std::mutex> lock(mutex_);
            if (shutting_down_.load(std::memory_order_acquire))
                return kS_OK;
            const TokenRecord* r = find_locked(tok);
            if (!r)
                return kS_OK; // zero, unknown, or evicted token (0x142482405 first-frame behavior)
            if (poll) {
                if (!r->presented)
                    return kWaitTimeout;
            } else if (!r->presented) {
                active_guard.enter_locked();
                auto done = [&] {
                    if (shutting_down_.load(std::memory_order_acquire))
                        return true;
                    const TokenRecord* cur = find_locked(tok);
                    return cur == nullptr || cur->presented;
                };
                if (infinite) {
                    presented_cv_.wait(lock, done);
                } else if (!presented_cv_.wait_until(lock, deadline, done)) {
                    active_guard.leave_locked();
                    return kWaitTimeout;
                }
                if (shutting_down_.load(std::memory_order_acquire)) {
                    active_guard.leave_locked();
                    return kS_OK;
                }
                r = find_locked(tok);
                if (!r) {
                    active_guard.leave_locked();
                    return kS_OK;
                }
            }
            if (wait_gpu_on_display_flip_) {
                gpu_serial = r->present_gpu_serial;
                if (gpu_serial != 0)
                    waiter = gpu_waiter_;
            }
            if (gpu_serial == 0 || !waiter) {
                active_guard.leave_locked();
                return kS_OK;
            }
            active_guard.enter_locked();
        }
        uint64_t gpu_timeout_ns = 0;
        if (poll) {
            gpu_timeout_ns = 0;
        } else if (infinite) {
            gpu_timeout_ns = UINT64_MAX;
        } else {
            const auto now = std::chrono::steady_clock::now();
            gpu_timeout_ns = (now < deadline)
                                 ? static_cast<uint64_t>(
                                       std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count())
                                 : 0ull;
        }
        const bool completed = waiter(gpu_serial, gpu_timeout_ns);
        return (completed || shutting_down_.load(std::memory_order_acquire)) ? kS_OK : kWaitTimeout;
    }
    return kE_INVALIDARG;
}

FramePacingPolicy::PresentPlan FramePacingPolicy::authorize(uint64_t token, bool skip_sleep,
                                                            bool expect_sim_origin_pace) {
    uint64_t due = 0; // when this frame may go: one cadence after the previous, or the display's slot (0: at once)
    bool enforce = false;
    PacingClock* clock = nullptr;
    uint64_t requested = 0;
    uint64_t popped_sim_wake_ns = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        clock = clock_;
        bool paced_at_sim_origin = false;
        if (token != 0) {
            if (TokenRecord* r = find_locked(token)) {
                if (r->has_sim_origin_pace) {
                    popped_sim_wake_ns = r->sim_origin_wake_ns;
                    clear_token_sim_origin_pace_locked(*r);
                    paced_at_sim_origin = true;
                }
            }
            expire_older_bound_sim_origin_paces_locked(token);
        } else if (sim_origin_pending_paces_ > 0) {
            popped_sim_wake_ns = pop_sim_origin_wake_locked();
            paced_at_sim_origin = true;
        }
        if (!paced_at_sim_origin && expect_sim_origin_pace) {
            // Expected a sim-origin pace (Reflex at phase 0x0b or WaitFrameEventX(0)), but none was recorded for this
            // present (e.g. start-up/loading bypasses phase 0x0b, or swapchain recreation skipped sleep): count it and
            // fall back to PresentX sleeping so frames never run unlimited.
            ++unpaced_sim_origin_presents_;
        }
        enforce = config_.enforce && !skip_sleep && !paced_at_sim_origin;
        requested = interval_ns_locked();
        const uint64_t step = display_.cadence(requested);
        if (const uint64_t slot = display_.next_deadline(requested))
            due = slot;
        else if (step != 0 && last_present_ns_ != 0)
            due = last_present_ns_ + step;
    }
    const uint64_t arrived = clock->now_ns();
    const uint64_t deadline = enforce ? due : 0;
    if (arrived < deadline)
        clock->sleep_until_ns(deadline);
    std::lock_guard<std::mutex> lock(mutex_);
    if (popped_sim_wake_ns != 0 && arrived >= popped_sim_wake_ns)
        record_sim_work_locked(arrived - popped_sim_wake_ns);
    // A frame that arrived early is authorised at its deadline, whenever the sleep happened to wake, so wake latency
    // never stretches the cadence (16.747 ms instead of 16.667 at 60 Hz). A frame that arrived late is authorised
    // when it arrived and the next is measured from there (no catch-up burst after a stall), unless the display's
    // grid sets the next deadline: then a frame late by less than a refresh still makes its slot.
    const uint64_t at = std::max(arrived, deadline);
    PresentPlan plan;
    if (due != 0 && last_present_ns_ != 0) {
        PacingWindow& w = window_;
        const uint64_t waited = arrived < due ? due - arrived : 0; // without enforcement: the headroom
        w.waited_min_ns = w.presents == 0 ? waited : std::min(w.waited_min_ns, waited);
        w.waited_sum_ns += waited;
        w.late += arrived > due;
        const uint64_t gap = at - last_present_ns_;
        w.max_gap_ns = std::max(w.max_gap_ns, gap);
        plan.gap_ns = gap;
        plan.cadence_ns = display_.cadence(requested);
        plan.hitch = 2 * gap > 3 * plan.cadence_ns;
        w.hitches += plan.hitch;
        if (w.presents++ == 0)
            window_first_ns_ = last_present_ns_;
        window_last_ns_ = at;
    }
    last_present_ns_ = at;
    plan.seq = ++seq_;
    plan.at_ns = at;
    plan.target = display_.plan(at, requested);
    targets_[plan.seq % kHistory] = plan.target.scanout_ns;
    return plan;
}

void FramePacingPolicy::note_sim_origin_paced_locked(uint64_t game_frame_id, uint64_t wake_ns) noexcept {
    if (game_frame_id != ~0ull && game_frame_id == last_sim_origin_frame_id_)
        return;
    last_sim_origin_frame_id_ = game_frame_id;
    sim_origin_active_ = true;
    if (sim_origin_pending_paces_ < kSimOriginPendingCap) {
        const uint32_t idx = (sim_origin_wake_head_ + sim_origin_pending_paces_) % kSimOriginPendingCap;
        sim_origin_wake_ns_[idx] = wake_ns;
        ++sim_origin_pending_paces_;
    } else {
        // Ring full (e.g. a dropped frame never reached authorize): evict oldest entry to stay aligned.
        sim_origin_wake_ns_[sim_origin_wake_head_] = wake_ns;
        sim_origin_wake_head_ = (sim_origin_wake_head_ + 1u) % kSimOriginPendingCap;
    }
}

uint64_t FramePacingPolicy::pop_sim_origin_wake_locked() noexcept {
    if (sim_origin_pending_paces_ == 0)
        return 0;
    const uint64_t w = sim_origin_wake_ns_[sim_origin_wake_head_];
    sim_origin_wake_ns_[sim_origin_wake_head_] = 0;
    sim_origin_wake_head_ = (sim_origin_wake_head_ + 1u) % kSimOriginPendingCap;
    --sim_origin_pending_paces_;
    return w;
}

void FramePacingPolicy::clear_token_sim_origin_pace_locked(TokenRecord& r) noexcept {
    if (r.token != 0 && r.has_sim_origin_pace) {
        r.has_sim_origin_pace = false;
        r.sim_origin_wake_ns = 0;
        if (bound_sim_origin_paces_ > 0)
            --bound_sim_origin_paces_;
    }
}

void FramePacingPolicy::expire_older_bound_sim_origin_paces_locked(uint64_t token) noexcept {
    if (bound_sim_origin_paces_ == 0 || token == 0)
        return;
    for (TokenRecord& r : history_) {
        if (r.token != 0 && r.token < token && r.has_sim_origin_pace)
            clear_token_sim_origin_pace_locked(r);
    }
}

bool FramePacingPolicy::pop_oldest_bound_sim_origin_wake_locked(uint64_t& out_wake_ns) noexcept {
    if (bound_sim_origin_paces_ == 0)
        return false;
    TokenRecord* oldest = nullptr;
    for (TokenRecord& r : history_) {
        if (r.token != 0 && r.has_sim_origin_pace && (!oldest || r.token < oldest->token))
            oldest = &r;
    }
    if (!oldest) {
        bound_sim_origin_paces_ = 0;
        return false;
    }
    out_wake_ns = oldest->sim_origin_wake_ns;
    clear_token_sim_origin_pace_locked(*oldest);
    return true;
}

void FramePacingPolicy::record_sim_work_locked(uint64_t work_ns) noexcept {
    sim_work_history_ns_[sim_work_count_ % kSimWorkHistorySize] = work_ns;
    ++sim_work_count_;
}

uint64_t FramePacingPolicy::sim_work_estimate_ns_locked(uint64_t step_ns) const noexcept {
    const uint32_t n = std::min(sim_work_count_, kSimWorkHistorySize);
    if (n == 0)
        return 0;
    uint64_t max1 = 0, max2 = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint64_t v = std::min(sim_work_history_ns_[i], step_ns);
        if (v >= max1) {
            max2 = max1;
            max1 = v;
        } else if (v > max2) {
            max2 = v;
        }
    }
    // During warmup (< 4 frames) cover the observed peak; in steady state use the 2nd-largest of the last 8 frames
    // so alternating slow/fast frames remain covered while a single outlier hitch does not collapse pacing.
    return n < 4u ? max1 : max2;
}

void FramePacingPolicy::note_sim_origin_paced(uint64_t game_frame_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    note_sim_origin_paced_locked(game_frame_id);
}

bool FramePacingPolicy::pace_sim_origin(uint64_t game_frame_id) {
    uint64_t wake = 0;
    PacingClock* clock = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (game_frame_id != ~0ull && game_frame_id == last_sim_origin_frame_id_)
            return true;
        clock = clock_;
        const uint64_t requested = interval_ns_locked();
        const uint64_t step = display_.cadence(requested);
        if (config_.enforce && step != 0) {
            const uint64_t now = clock->now_ns();
            if (const uint64_t deadline = display_.next_deadline(requested)) {
                // Anchor sim-origin wake phase to DisplaySchedule::next_deadline() on fixed-refresh locked cadences
                // (offset by pending frames and estimated sim-to-authorize work) so wake phase tracks scanout feedback
                // and never drifts against the display crystal.
                const uint32_t pending_paces =
                    std::min<uint32_t>(sim_origin_pending_paces_ + bound_sim_origin_paces_, kSimOriginPendingCap);
                const uint64_t frame_deadline = deadline + uint64_t(pending_paces) * step;
                const uint64_t work_est = sim_work_estimate_ns_locked(step);
                const uint64_t anchored = frame_deadline > work_est ? (frame_deadline - work_est) : 0;
                if (anchored > now)
                    wake = anchored;
                sim_origin_phase_ns_ = std::max(anchored, now) + step;
            } else {
                if (sim_origin_phase_ns_ != 0 && sim_origin_phase_ns_ > now)
                    wake = sim_origin_phase_ns_;
                sim_origin_phase_ns_ = std::max(sim_origin_phase_ns_, now) + step;
            }
        } else {
            sim_origin_phase_ns_ = 0;
        }
    }
    if (wake != 0)
        clock->sleep_until_ns(wake);
    const uint64_t woke_ns = clock->now_ns();
    std::lock_guard<std::mutex> lock(mutex_);
    note_sim_origin_paced_locked(game_frame_id, woke_ns);
    return true;
}

bool FramePacingPolicy::sim_origin_active() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sim_origin_active_;
}

uint32_t FramePacingPolicy::sim_origin_interval_us() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.enforce)
        return 0;
    const uint64_t step_ns = display_.cadence(interval_ns_locked());
    if (step_ns == 0)
        return 0;
    const uint64_t us = ceil_div(step_ns, 1000ull);
    return us > UINT32_MAX ? UINT32_MAX : uint32_t(us);
}

void FramePacingPolicy::set_display(DisplayTiming t) {
    std::lock_guard<std::mutex> lock(mutex_);
    display_.set_display(t);
    last_shown_seq_ = last_shown_ns_ = 0;
}

bool FramePacingPolicy::queue_frames() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return display_.queue_frames(interval_ns_locked());
}

void FramePacingPolicy::scanned_out(uint64_t seq, uint64_t shown_ns) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (seq == 0 || seq > seq_ || seq + kHistory <= seq_)
        return; // not ours, or too old to know its target
    PacingWindow& w = window_;
    ++w.shown;
    w.shown_late += !display_.scanned_out(targets_[seq % kHistory], shown_ns);
    if (last_shown_seq_ != 0 && last_shown_seq_ + 1 == seq && shown_ns > last_shown_ns_)
        w.shown_max_gap_ns = std::max(w.shown_max_gap_ns, shown_ns - last_shown_ns_);
    last_shown_seq_ = seq;
    last_shown_ns_ = shown_ns;
}

void FramePacingPolicy::mark_unaimed(uint64_t seq) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (seq == 0 || seq > seq_ || seq + kHistory <= seq_)
        return;
    targets_[seq % kHistory] = 0;
}

uint64_t FramePacingPolicy::last_accepted_ns() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_present_ns_;
}
PacingClock* FramePacingPolicy::clock() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return clock_;
}

void FramePacingPolicy::present_done(uint64_t token, bool ok, uint64_t gpu_serial, uint64_t authorized_ns,
                                     bool coalesced_drop) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if ((ok || authorized_ns != 0) && window_.presents != 0) { // the window's presents, from authorisation to here
            const uint64_t now = clock_->now_ns();
            const uint64_t ref = authorized_ns != 0 ? authorized_ns : last_present_ns_;
            const uint64_t presenting = now >= ref ? (now - ref) : 0;
            window_.presenting_sum_ns += presenting;
            window_.presenting_max_ns = std::max(window_.presenting_max_ns, presenting);
        }
        if (ok) {
            ++presents_;
            if (TokenRecord* r = find_locked(token)) {
                clear_token_sim_origin_pace_locked(*r);
                r->present_qpc = clock_->qpc();
                r->present_gpu_serial = gpu_serial;
                r->presented = true;
            }
        } else {
            if (token != 0) {
                if (TokenRecord* r = find_locked(token)) {
                    clear_token_sim_origin_pace_locked(*r);
                    r->presented = true; // the milestone is over (dropped/failed); waiters must not hang on it
                    r->present_qpc = 0;
                    r->present_gpu_serial = coalesced_drop ? gpu_serial : 0;
                }
            } else if (coalesced_drop && authorized_ns == 0 && sim_origin_pending_paces_ > 0) {
                (void)pop_sim_origin_wake_locked();
            }
        }
    }
    presented_cv_.notify_all();
}

int32_t FramePacingPolicy::get_frame_statistics(uint64_t token, uint32_t event_mask, uint32_t* inout_count,
                                                D3D12XboxFrameStatisticsEntry* entries) {
    if (!inout_count || !entries)
        return kE_POINTER;
    std::lock_guard<std::mutex> lock(mutex_);
    const uint32_t capacity = *inout_count;
    uint32_t n = 0;
    const TokenRecord* r = find_locked(token);
    // Only events that have happened are reported: a present that has not occurred (or failed) has no timestamp.
    if (r && (event_mask & kStatOrigin) && n < capacity) {
        auto& e = entries[n++];
        std::memset(&e, 0, sizeof e);
        e.event_kind = kStatOrigin;
        e.token = token;
        e.timestamp_qpc = r->origin_qpc;
    }
    if (r && r->presented && r->present_qpc != 0 && (event_mask & kStatPresent) && n < capacity) {
        auto& e = entries[n++];
        std::memset(&e, 0, sizeof e);
        e.event_kind = kStatPresent;
        e.token = token;
        e.timestamp_qpc = r->present_qpc;
    }
    *inout_count = n;
    return kS_OK;
}

bool FramePacingPolicy::take_window(uint64_t min_span_ns, PacingWindow* out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (window_.presents == 0 || window_last_ns_ - window_first_ns_ < min_span_ns)
        return false;
    *out = window_;
    out->requested_period_us = period_us_;
    out->interval_ns = display_.cadence(interval_ns_locked());
    out->targets = display_.aim(interval_ns_locked());
    out->variable = display_.display().variable;
    out->found_variable = display_.found_variable();
    out->span_ns = window_last_ns_ - window_first_ns_;
    window_ = {};
    return true;
}

std::string describe(const PacingWindow& w) {
    const double ms = 1e-6;
    const double n = double(std::max<uint64_t>(w.presents, 1));
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%llu presents in %.3f s (%.2f/s) at %u us (%.3f ms); gap max %.2f ms, %llu over 1.5 intervals, "
                  "%llu late; waited for the deadline mean %.2f ms min %.2f ms; presenting mean %.2f ms max %.2f ms; "
                  "on screen %llu, %llu late, gap max %.2f ms; %s",
                  (unsigned long long)w.presents, w.span_ns * 1e-9, w.span_ns ? w.presents * 1e9 / w.span_ns : 0.0,
                  w.requested_period_us, w.interval_ns * ms, w.max_gap_ns * ms, (unsigned long long)w.hitches,
                  (unsigned long long)w.late, w.waited_sum_ns * ms / n, w.waited_min_ns * ms,
                  w.presenting_sum_ns * ms / n, w.presenting_max_ns * ms, (unsigned long long)w.shown,
                  (unsigned long long)w.shown_late, w.shown_max_gap_ns * ms,
                  !w.targets         ? "timer alone"
                  : w.found_variable ? "frames off the refresh grid, so variable refresh: shown on arrival"
                  : w.variable       ? "variable refresh: shown on arrival"
                                     : "aimed at refreshes");
    return buf;
}

std::vector<DxgiModeDesc> FramePacingPolicy::display_modes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<DxgiModeDesc> modes;
    auto push = [&](uint32_t w, uint32_t h, uint32_t hz) {
        DxgiModeDesc m{};
        m.width = w;
        m.height = h;
        m.refresh_rate = {hz, 1};
        m.format = kDxgiFormatR8G8B8A8Unorm;
        modes.push_back(m);
    };
    // Always a 120/1 mode: grcDevice_QueryDisplayModes (0x142481ca0, sole caller of GetDisplayModeListX) scans only
    // RefreshRate.Numerator == 120 (0x142481dfd) to pick the 120 Hz row of 0x1461ece60 (q29, the only row that can
    // express a 120 fps preset at 8,333 us; 30 and 60 fps get the same periods from either row).
    // When native_display_mode is on, advertise only the configured window resolution at 60/120 Hz; when off
    // (default), keep advertising 3840x2160 alongside it for stock compatibility.
    for (uint32_t hz : {60u, 120u}) {
        push(config_.display_width, config_.display_height, hz);
        if (!config_.native_display_mode && (config_.display_width != 3840 || config_.display_height != 2160))
            push(3840, 2160, hz);
    }
    return modes;
}

} // namespace host::gfx
