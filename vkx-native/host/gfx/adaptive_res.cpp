#include "gfx/adaptive_res.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <string_view>

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "gfx/frame_pacing.h"

namespace host::gfx {

// ---------------------------------------------------------------- the controller

AdaptiveResController::AdaptiveResController(const AdaptiveResParams& p, float start) : p_(p) {
    p_.floor = std::clamp(p_.floor, 0.05f, 1.0f);
    p_.ceiling = std::clamp(p_.ceiling, p_.floor, 1.0f);
    scale_ = clamp(start);
    settle_ = p_.settle_samples;
}

float AdaptiveResController::clamp(float v) const noexcept {
    return std::clamp(v, p_.floor, p_.ceiling);
}

float AdaptiveResController::quantize_down(float v) const noexcept {
    // A hair over the quantum's multiple (0.775 from a float sum) still counts as that multiple.
    return std::floor(v / p_.quantum + 1e-4f) * p_.quantum;
}

AdaptiveResController::Step AdaptiveResController::step(const AdaptiveResSample& s) {
    Step out;
    out.scale = scale_;
    auto rest = [&](const char* why) {
        settle_ = p_.settle_samples;
        over_ = under_ = 0;
        lowering_ = false;
        out.why = why;
        return out;
    };
    if (s.loading)
        return rest("loading");
    if (!(s.target_ms > 0))
        return rest("no_target");
    if (!(s.gpu_ms >= 0) || !(s.scale > 0))
        return rest("no_gpu_time");
    // A new budget (a frame-rate change, frame generation switched): start the smoothing again.
    if (last_target_ms_ > 0 && std::fabs(s.target_ms - last_target_ms_) > 0.05f * last_target_ms_)
        full_cost_ms_ = -1, settle_ = p_.settle_samples, over_ = under_ = 0, lowering_ = false;
    last_target_ms_ = s.target_ms;
    const float full = s.gpu_ms / (s.scale * s.scale);
    full_cost_ms_ = full_cost_ms_ < 0 ? full : p_.alpha * full + (1 - p_.alpha) * full_cost_ms_;
    out.cost_ms = full_cost_ms_ * scale_ * scale_;
    out.desired = full_cost_ms_ > 0 ? clamp(std::sqrt(p_.aim * s.target_ms / full_cost_ms_)) : p_.ceiling;
    if (settle_) {
        --settle_;
        out.why = "settle";
        return out;
    }
    ++active_;
    desired_bins_[std::min<size_t>(kBins - 1, size_t(quantize_down(out.desired) / p_.quantum + 0.5f))]++;
    out.why = "hold";
    // Once lowering, keep going (a step per settle) until the cost is down to the aim, not just under `over`.
    if (lowering_ && out.cost_ms <= p_.aim * s.target_ms)
        lowering_ = false;
    if (out.cost_ms > p_.over * s.target_ms || lowering_) {
        under_ = 0;
        if (!lowering_ && ++over_ < p_.down_samples)
            return out;
        over_ = 0;
        lowering_ = true;
        const float next = clamp(std::max(scale_ - p_.max_down, quantize_down(out.desired)));
        if (next < scale_ - 1e-4f) {
            scale_ = next;
            out.changed = true;
            out.why = "lower";
        } else {
            lowering_ = false; // at the floor
        }
    } else if (out.cost_ms < p_.under * s.target_ms) {
        over_ = 0;
        if (++under_ < p_.up_samples)
            return out;
        under_ = 0;
        const float next = clamp(std::min(scale_ + p_.max_up, quantize_down(out.desired)));
        if (next > scale_ + 1e-4f) {
            scale_ = next;
            out.changed = true;
            out.why = "raise";
        }
    } else {
        over_ = under_ = 0;
    }
    if (out.changed) {
        ++changes_;
        settle_ = p_.settle_samples;
        out.scale = scale_;
        out.cost_ms = full_cost_ms_ * scale_ * scale_;
    }
    return out;
}

float AdaptiveResController::suggest() const noexcept {
    uint64_t total = 0;
    for (uint64_t n : desired_bins_)
        total += n;
    if (!total)
        return p_.ceiling;
    const uint64_t quarter = (total + 3) / 4;
    uint64_t seen = 0;
    for (uint32_t i = 0; i < kBins; ++i) {
        seen += desired_bins_[i];
        if (seen >= quarter) {
            // The bins are multiples of the quantum: the one under a ceiling that is not (Quality's 0.667 -> 0.65)
            // means the ceiling itself, not a size a step under the mode's own.
            const float v = float(i) * p_.quantum;
            return v >= quantize_down(p_.ceiling) ? p_.ceiling : clamp(v);
        }
    }
    return p_.ceiling;
}

// ---------------------------------------------------------------- settings

namespace {

std::optional<float> percent(const char* v, float lo, float hi) {
    if (!v || !*v)
        return std::nullopt;
    std::string_view s(v);
    unsigned n = 0;
    const auto [end, err] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (err != std::errc{} || end != s.data() + s.size())
        return std::nullopt;
    return std::clamp(float(n) / 100.0f, lo, hi);
}

} // namespace

AdaptiveResSettings adaptive_res_settings_from(const char* on, const char* start, const char* floor) noexcept {
    AdaptiveResSettings s;
    s.on = on && (!std::strcmp(on, "1") || !std::strcmp(on, "on") || !std::strcmp(on, "true"));
    s.floor = percent(floor, 0.25f, 1.0f).value_or(0.5f);
    s.start = std::max(s.floor, percent(start, 0.0f, 1.0f).value_or(1.0f));
    return s;
}

AdaptiveResSettings adaptive_res_settings() noexcept {
    static const AdaptiveResSettings s = adaptive_res_settings_from(
        std::getenv("GFX_ADAPTIVE_RES"), std::getenv("GFX_ADAPTIVE_RES_START"), std::getenv("GFX_ADAPTIVE_RES_FLOOR"));
    return s;
}

// ---------------------------------------------------------------- the size at boot

namespace {
std::atomic<uint32_t> g_scale_milli{1000}; // the render scale this run uses (area-weighted), for the samples
std::atomic<uint32_t> g_mode_milli{1000};  // the upscaler mode's own scale: the controller's ceiling
std::atomic<bool> g_mode_known{false};     // the game has asked for the render size (its video-settings apply)
uint32_t milli(uint32_t w, uint32_t h, uint32_t out_w, uint32_t out_h) {
    return uint32_t(std::lround(1000.0 * std::sqrt(double(w) * double(h) / (double(out_w) * double(out_h)))));
}
} // namespace

void adaptive_res_limit(uint32_t out_w, uint32_t out_h, float start, float floor, uint32_t& w, uint32_t& h) noexcept {
    if (!out_w || !out_h || !w || !h)
        return;
    auto limit = [&](uint32_t out, uint32_t mode) {
        const uint32_t cap = uint32_t(std::lround(double(out) * double(start)));
        const uint32_t low = uint32_t(std::lround(double(out) * double(floor)));
        // The mode's own size when it is already under the floor; else between the floor and the cap.
        return mode <= low ? mode : std::clamp(std::min(mode, cap), low, mode);
    };
    w = limit(out_w, w);
    h = limit(out_h, h);
}

void adaptive_res_render_size(uint32_t out_w, uint32_t out_h, uint32_t& w, uint32_t& h) noexcept {
    const AdaptiveResSettings s = adaptive_res_settings();
    if (!s.on || !out_w || !out_h || !w || !h)
        return;
    g_mode_milli.store(std::min<uint32_t>(1000, milli(w, h, out_w, out_h)), std::memory_order_relaxed);
    adaptive_res_limit(out_w, out_h, s.start, s.floor, w, h);
    g_scale_milli.store(std::min<uint32_t>(1000, milli(w, h, out_w, out_h)), std::memory_order_relaxed);
    g_mode_known.store(true, std::memory_order_release);
}

// ---------------------------------------------------------------- live

namespace {

constexpr uint64_t kWindowNs = 500'000'000;
constexpr uint64_t kSummaryNs = 60'000'000'000;
constexpr uint64_t kMinBudgetNs = 16'666'667; // with no pacing interval: the refresh, but no faster than 60 rendered

struct Live {
    std::mutex mu;
    std::optional<AdaptiveResController> ctl;
    uint64_t window_start = 0, busy_sum = 0, frames = 0, refresh_ns = 0, last_summary = 0;
    uint32_t presented = 1;
    float scale_seen = 0;
    bool told_no_gpu = false;
    uint32_t mode_milli = 0; // the ceiling the controller was made with
};
Live& live() {
    static Live l;
    return l;
}
std::atomic<bool (*)()> g_loading{nullptr};

float budget_ms(uint64_t refresh_ns, uint32_t presented) {
    if (FramePacingPolicy* p = active_pacing())
        if (const uint64_t ns = p->snapshot().interval_ns)
            return float(double(ns) * 1e-6);
    if (!refresh_ns)
        return 0;
    return float(double(std::max<uint64_t>(refresh_ns * std::max<uint32_t>(presented, 1), kMinBudgetNs)) * 1e-6);
}

void summary(Live& l, const char* when) {
    const AdaptiveResController& c = *l.ctl;
    DIAG_ALWAYS(gfx_adaptive_res,
                "what=summary when=%s scale_now=%.3f suggest=%.3f start=%.3f floor=%.3f ceiling=%.3f samples=%llu "
                "changes=%llu applies=next_run",
                when, double(c.scale()), double(c.suggest()), double(adaptive_res_settings().start),
                double(c.params().floor), double(c.params().ceiling), (unsigned long long)c.active_samples(),
                (unsigned long long)c.changes());
}

} // namespace

void adaptive_res_set_loading_probe(bool (*probe)()) noexcept {
    g_loading.store(probe, std::memory_order_release);
}

void adaptive_res_observe(const AdaptiveResFrame& f, uint64_t now_ns) noexcept {
    const AdaptiveResSettings s = adaptive_res_settings();
    if (!s.on)
        return;
    // The ceiling is the upscaler mode's own scale, known once the game has asked for the render size: frames before
    // that (the splash, early loading) would make a controller with the full output as its ceiling for the whole run.
    if (!g_mode_known.load(std::memory_order_acquire))
        return;
    Live& l = live();
    std::lock_guard lk(l.mu);
    const uint32_t mode_milli = g_mode_milli.load(std::memory_order_relaxed);
    if (l.ctl && l.mode_milli != mode_milli) {
        // A new output size or upscaler mode: the old measurements were for another ceiling.
        if (l.ctl->active_samples())
            summary(l, "mode_change");
        l.ctl.reset();
        l.busy_sum = l.frames = 0;
    }
    if (!l.ctl) {
        l.mode_milli = mode_milli;
        AdaptiveResParams p;
        p.floor = s.floor;
        // Never above the upscaler mode's own size (the full output without an upscaler).
        p.ceiling = std::max(s.floor, float(g_mode_milli.load(std::memory_order_relaxed)) / 1000.0f);
        const float at = float(g_scale_milli.load(std::memory_order_relaxed)) / 1000.0f;
        l.ctl.emplace(p, at);
        l.window_start = l.last_summary = now_ns;
        DIAG(gfx_adaptive_res, "what=start scale=%.3f start=%.3f floor=%.3f applies=next_run", double(at),
             double(s.start), double(s.floor));
    }
    l.busy_sum += f.busy_ns;
    ++l.frames;
    if (f.refresh_ns)
        l.refresh_ns = f.refresh_ns;
    l.presented = std::max<uint32_t>(f.presented, 1);
    if (f.render_scale > 0)
        l.scale_seen = f.render_scale;
    if (now_ns - l.window_start < kWindowNs)
        return;
    AdaptiveResSample sample;
    sample.gpu_ms = l.frames ? float(double(l.busy_sum) / double(l.frames) * 1e-6) : -1.0f;
    if (l.busy_sum == 0) {
        sample.gpu_ms = -1; // brackets off or unavailable
        if (!l.told_no_gpu) {
            l.told_no_gpu = true;
            DIAG(gfx_adaptive_res, "what=no_gpu_time frames=%llu", (unsigned long long)l.frames);
        }
    }
    sample.target_ms = budget_ms(l.refresh_ns, l.presented);
    sample.scale = l.scale_seen > 0 ? l.scale_seen : float(g_scale_milli.load(std::memory_order_relaxed)) / 1000.0f;
    bool (*probe)() = g_loading.load(std::memory_order_acquire);
    sample.loading = probe && probe();
    l.window_start = now_ns;
    l.busy_sum = l.frames = 0;
    const AdaptiveResController::Step st = l.ctl->step(sample);
    if (st.changed)
        DIAG(gfx_adaptive_res, "what=%s scale=%.3f gpu_ms=%.2f target_ms=%.2f cost_ms=%.2f desired=%.3f run_scale=%.3f "
                               "applies=next_run",
             st.why, double(st.scale), double(sample.gpu_ms), double(sample.target_ms), double(st.cost_ms),
             double(st.desired), double(sample.scale));
    if (now_ns - l.last_summary >= kSummaryNs) {
        l.last_summary = now_ns;
        summary(l, "minute");
    }
}

float adaptive_res_live_ceiling() noexcept {
    Live& l = live();
    std::lock_guard lk(l.mu);
    return l.ctl ? l.ctl->params().ceiling : -1.0f;
}

void adaptive_res_finish() noexcept {
    Live& l = live();
    std::lock_guard lk(l.mu);
    if (l.ctl)
        summary(l, "end");
}

} // namespace host::gfx
