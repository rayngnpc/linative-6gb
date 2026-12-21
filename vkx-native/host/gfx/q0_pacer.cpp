#include "gfx/q0_pacer.h"

#include <algorithm>

#include "diag/diag.h"
#include "os/clock.h"

namespace host::gfx {

namespace {
constexpr uint64_t kReportNs = 5'000'000'000;
double ms(double ns) {
    return ns * 1e-6;
}
} // namespace

const char* Q0Pacer::name(Kind k) noexcept {
    switch (k) {
    case Kind::Driver: return "driver";
    case Kind::Vkx: return "vkx";
    case Kind::None: break;
    }
    return "none";
}

void Q0Pacer::configure(Kind kind, bool measure) noexcept {
    kind_ = kind;
    measure_ = measure || kind == Kind::Vkx;
}

void Q0Pacer::start(bool timeline_on) noexcept {
    if (!measure_)
        return;
    if (!timeline_on) {
        if (kind_ == Kind::Vkx)
            DIAG_ALWAYS(gfx_anti_lag, "pacer=vkx state=off why=no_gpu_timeline");
        return;
    }
    {
        std::lock_guard lk(mu_);
        w_ = {};
        w_.start_ns = os::mono_ns();
    }
    observing_.store(true, std::memory_order_release);
    if (kind_ == Kind::Vkx) {
        active_.store(true, std::memory_order_release);
        DIAG_ALWAYS(gfx_anti_lag, "pacer=vkx state=on queue=0 law=radv_anti_lag frame_time=q0_busy_union");
    }
}

void Q0Pacer::observe(const GpuLedger::Row& r) noexcept {
    if (!observing_.load(std::memory_order_acquire))
        return;
    const uint64_t now = os::mono_ns();
    const uint64_t busy = r.queue_busy_ns[0];
    const int64_t delay = r.queue_min_delay_ns[0];
    std::lock_guard lk(mu_);
    if (active())
        law_.frame({busy, delay == GpuLedger::kNone ? 0 : delay}, now);
    ++w_.frames;
    w_.busy_sum += busy;
    if (delay != GpuLedger::kNone) {
        const int64_t d = std::max<int64_t>(delay, 0);
        ++w_.delay_frames;
        w_.delay_sum += d;
        w_.delay_max = std::max<uint64_t>(w_.delay_max, uint64_t(d));
    }
    if (now - w_.start_ns >= kReportNs)
        report_locked(now, "window");
}

void Q0Pacer::input(uint64_t game_frame_id, bool fallback) noexcept {
    if (!active() || game_frame_id == ~0ull)
        return;
    const uint64_t now = os::mono_ns();
    uint64_t deadline;
    {
        std::lock_guard lk(mu_);
        if (game_frame_id == last_frame_id_ ||
            (fallback && last_from_pace_wait_ && game_frame_id == last_frame_id_ + 1))
            return;
        last_frame_id_ = game_frame_id;
        last_from_pace_wait_ = !fallback;
        deadline = law_.input(now);
    }
    const uint64_t slept = deadline > now ? deadline - now : 0;
    if (slept)
        os::sleep_until_ns(deadline);
    std::lock_guard lk(mu_);
    ++w_.inputs;
    if (slept) {
        ++w_.slept;
        w_.sleep_sum += slept;
        w_.sleep_max = std::max(w_.sleep_max, slept);
    }
}

void Q0Pacer::finish() noexcept {
    if (!observing_.exchange(false, std::memory_order_acq_rel))
        return;
    active_.store(false, std::memory_order_release);
    std::lock_guard lk(mu_);
    if (w_.frames || w_.inputs)
        report_locked(os::mono_ns(), "end");
}

void Q0Pacer::report_locked(uint64_t now_ns, const char* when) noexcept {
    const double frames = double(std::max<uint64_t>(w_.frames, 1));
    const double inputs = double(std::max<uint64_t>(w_.inputs, 1));
    const double delay_frames = double(std::max<uint64_t>(w_.delay_frames, 1));
    DIAG_ALWAYS(metrics_anti_lag,
                "pacer=%s when=%s window_s=%.1f frames=%llu q0_busy_ms=%.3f q0_submit_to_start_ms=%.3f "
                "q0_submit_to_start_max_ms=%.3f delay_frames=%llu inputs=%llu slept=%llu sleep_ms=%.3f "
                "sleep_max_ms=%.3f law_avg_ms=%.3f law_queuing_ms=%.3f law_dev_ms=%.3f law_wait_ms=%.3f "
                "law_resets=%llu",
                name(kind_), when, double(now_ns - w_.start_ns) * 1e-9, (unsigned long long)w_.frames,
                ms(double(w_.busy_sum) / frames), ms(double(w_.delay_sum) / delay_frames), ms(double(w_.delay_max)),
                (unsigned long long)w_.delay_frames, (unsigned long long)w_.inputs, (unsigned long long)w_.slept,
                ms(double(w_.sleep_sum) / inputs), ms(double(w_.sleep_max)), ms(double(law_.avg_frame_ns())),
                ms(double(law_.queuing_delay_ns())), ms(double(law_.deviation_ns())), ms(double(law_.wait_ns())),
                (unsigned long long)law_.resets());
    w_ = {};
    w_.start_ns = now_ns;
}

} // namespace host::gfx
