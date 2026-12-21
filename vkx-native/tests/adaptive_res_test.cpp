// Adaptive resolution's controller (gfx/adaptive_res.h), without a device: it lowers the scale in bounded steps when
// the GPU's time is over the budget, raises it slowly when well under, holds between, never leaves [floor, ceiling],
// freezes on loading screens, and does not oscillate on a noisy steady load. Also the boot size limit and settings.
#include "gfx/adaptive_res.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

using namespace host::gfx;

#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x);                                                        \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr float kTarget = 1000.0f / 60.0f;

bool near(float a, float b, float eps = 1e-3f) {
    return std::fabs(a - b) <= eps;
}

// The GPU's time at a scale for a scene costing `full` ms at the full output size.
float cost(float full, float scale) {
    return full * scale * scale;
}

// Closed loop: the frames run at the controller's scale.
struct Loop {
    AdaptiveResController c;
    uint64_t changes = 0;
    float largest_down = 0, largest_up = 0;
    uint32_t samples_since_change = 1000, shortest_gap = 1000;
    explicit Loop(AdaptiveResParams p, float start = 1.0f) : c(p, start) {}
    AdaptiveResController::Step run(float full, float noise = 0, std::mt19937* rng = nullptr, bool loading = false) {
        AdaptiveResSample s;
        float n = 1;
        if (rng && noise > 0)
            n = std::uniform_real_distribution<float>(1 - noise, 1 + noise)(*rng);
        s.gpu_ms = cost(full, c.scale()) * n;
        s.target_ms = kTarget;
        s.scale = c.scale();
        s.loading = loading;
        const float before = c.scale();
        const auto st = c.step(s);
        ++samples_since_change;
        if (st.changed) {
            ++changes;
            if (st.scale < before)
                largest_down = std::max(largest_down, before - st.scale);
            else
                largest_up = std::max(largest_up, st.scale - before);
            shortest_gap = std::min(shortest_gap, samples_since_change);
            samples_since_change = 0;
        }
        return st;
    }
};

void lowers_in_bounded_steps() {
    AdaptiveResParams p;
    Loop l(p);
    // 25 ms at full size against a 16.7 ms budget: aim at 90% -> sqrt(0.9 * 16.67 / 25) = 0.7746 -> 0.75 (rounded down to the quantum).
    for (int i = 0; i < 200; ++i)
        l.run(25.0f);
    CHECK(near(l.c.scale(), 0.75f));
    CHECK(l.largest_down <= p.max_down + 1e-4f);
    CHECK(l.largest_up == 0);
    // Each change waits out the settle and the samples in a row.
    CHECK(l.shortest_gap >= p.down_samples);
    // The cost at the chosen scale is under the budget.
    CHECK(cost(25.0f, l.c.scale()) < kTarget);
}

void open_loop_from_a_fixed_run_scale() {
    // This run keeps its size (the frames stay at 1.0): the controller still converges on the scale it would use.
    AdaptiveResParams p;
    AdaptiveResController c(p, 1.0f);
    for (int i = 0; i < 200; ++i)
        c.step({25.0f, kTarget, 1.0f, false});
    CHECK(near(c.scale(), 0.75f));
    // A run at 0.8 measures the same scene at 96% of the budget: inside the hold band, it stays (calm), while what it
    // suggests for the next start is the scale at the aim.
    AdaptiveResController d(p, 0.8f);
    for (int i = 0; i < 200; ++i)
        CHECK(!d.step({cost(25.0f, 0.8f), kTarget, 0.8f, false}).changed);
    CHECK(near(d.scale(), 0.8f));
    CHECK(near(d.suggest(), 0.75f));
}

void never_leaves_floor_and_ceiling() {
    AdaptiveResParams p;
    p.floor = 0.5f;
    p.ceiling = 2.0f / 3.0f; // DLSS quality: never above the mode's own size
    Loop heavy(p, 2.0f / 3.0f);
    for (int i = 0; i < 400; ++i)
        heavy.run(200.0f);
    CHECK(near(heavy.c.scale(), 0.5f));
    Loop light(p, 0.5f);
    for (int i = 0; i < 400; ++i)
        light.run(2.0f);
    CHECK(light.c.scale() <= 2.0f / 3.0f + 1e-4f);
    CHECK(light.c.scale() >= 0.625f - 1e-4f); // within a quantum of the ceiling
    // A start above the ceiling is clamped.
    AdaptiveResController c(p, 1.0f);
    CHECK(c.scale() <= 2.0f / 3.0f + 1e-4f);
}

void raises_slowly() {
    AdaptiveResParams p;
    Loop l(p, 0.5f);
    for (int i = 0; i < 1000; ++i)
        l.run(10.0f); // cheap: the full size fits (10 ms < 90% of 16.7)
    CHECK(near(l.c.scale(), 1.0f));
    CHECK(l.largest_up <= p.max_up + 1e-4f);
    CHECK(l.shortest_gap >= p.up_samples);
}

void freezes_while_loading() {
    AdaptiveResParams p;
    Loop l(p);
    for (int i = 0; i < 300; ++i) {
        const auto st = l.run(60.0f, 0, nullptr, true);
        CHECK(!st.changed);
    }
    CHECK(near(l.c.scale(), 1.0f));
    CHECK(l.c.active_samples() == 0);
    // After the loading screen, the settle samples pass before the first decision.
    for (uint32_t i = 0; i < p.settle_samples; ++i)
        CHECK(!l.run(60.0f).changed);
    // No budget or no GPU time: no decision either.
    AdaptiveResController c(p, 1.0f);
    for (int i = 0; i < 50; ++i) {
        CHECK(!c.step({60.0f, 0.0f, 1.0f, false}).changed);
        CHECK(!c.step({-1.0f, kTarget, 1.0f, false}).changed);
    }
    CHECK(c.active_samples() == 0);
}

void no_oscillation_on_noise() {
    AdaptiveResParams p;
    std::mt19937 rng(1234);
    Loop l(p);
    for (int i = 0; i < 200; ++i)
        l.run(25.0f, 0.10f, &rng);
    const uint64_t settled = l.changes;
    const float at = l.c.scale();
    for (int i = 0; i < 4000; ++i)
        l.run(25.0f, 0.10f, &rng);
    // +-10% noise on a steady scene: at most one more step after settling, and never a step back up.
    CHECK(l.changes - settled <= 1);
    CHECK(l.c.scale() <= at + 1e-4f);
    // A scene that swings between two loads every few seconds moves the scale only a few times per swing.
    Loop s(p);
    for (int cycle = 0; cycle < 20; ++cycle) {
        for (int i = 0; i < 20; ++i)
            s.run(22.0f, 0.05f, &rng);
        for (int i = 0; i < 20; ++i)
            s.run(18.0f, 0.05f, &rng);
    }
    CHECK(s.changes <= 12);
}

void new_budget_resets() {
    AdaptiveResParams p;
    AdaptiveResController c(p, 1.0f);
    for (int i = 0; i < 100; ++i)
        c.step({25.0f, kTarget, 1.0f, false});
    CHECK(near(c.scale(), 0.75f));
    // 30 fps: 33 ms; the scene fits at full size again, and the controller climbs back.
    for (int i = 0; i < 1000; ++i)
        c.step({25.0f, 2 * kTarget, 1.0f, false});
    CHECK(near(c.scale(), 1.0f));
}

void suggests_the_conservative_scale() {
    AdaptiveResParams p;
    AdaptiveResController c(p, 1.0f);
    // Two thirds of the time a light scene (full size fits), a third a heavy one (wants 0.6): the heavy one sets the
    // suggestion (settle samples after a change are not counted, hence a third rather than exactly a quarter).
    for (int i = 0; i < 300; ++i)
        c.step({10.0f, kTarget, 1.0f, false});
    for (int i = 0; i < 150; ++i)
        c.step({cost(41.0f, 1.0f), kTarget, 1.0f, false}); // sqrt(0.9 * 16.67 / 41) = 0.605 -> 0.6
    const float s = c.suggest();
    CHECK(s <= 0.625f && s >= 0.5f);
    AdaptiveResController empty(p, 1.0f);
    CHECK(near(empty.suggest(), 1.0f));
    // Room to spare under DLSS Quality's 0.667: the suggestion is the mode's own scale, not the bin under it (0.65).
    AdaptiveResParams q;
    q.ceiling = 0.6667f;
    AdaptiveResController light(q, 0.6667f);
    for (int i = 0; i < 100; ++i)
        light.step({cost(10.0f, 0.6667f), kTarget, 0.6667f, false});
    CHECK(near(light.suggest(), 0.6667f));
}

void boot_size_limit() {
    // 2560x1440 output, DLSS quality's 1707x960: a start of 60% caps it at 1536x864.
    uint32_t w = 1707, h = 960;
    adaptive_res_limit(2560, 1440, 0.6f, 0.5f, w, h);
    CHECK(w == 1536 && h == 864);
    // A start above the mode leaves the mode's size.
    w = 1707, h = 960;
    adaptive_res_limit(2560, 1440, 1.0f, 0.5f, w, h);
    CHECK(w == 1707 && h == 960);
    // Never under the floor...
    w = 1707, h = 960;
    adaptive_res_limit(2560, 1440, 0.3f, 0.5f, w, h);
    CHECK(w == 1280 && h == 720);
    // ... unless the mode itself is (ultra performance stays as it is).
    w = 853, h = 480;
    adaptive_res_limit(2560, 1440, 0.6f, 0.5f, w, h);
    CHECK(w == 853 && h == 480);
}

void settings() {
    AdaptiveResSettings s = adaptive_res_settings_from(nullptr, nullptr, nullptr);
    CHECK(!s.on && near(s.start, 1.0f) && near(s.floor, 0.5f));
    s = adaptive_res_settings_from("1", "80", "60");
    CHECK(s.on && near(s.start, 0.8f) && near(s.floor, 0.6f));
    s = adaptive_res_settings_from("on", "40", nullptr); // a start under the floor is the floor
    CHECK(s.on && near(s.start, 0.5f));
    s = adaptive_res_settings_from("0", "fast", "10"); // not numbers or out of range: defaults, clamped
    CHECK(!s.on && near(s.start, 1.0f) && near(s.floor, 0.25f));
}

// The live controller starts only once the game has asked for the render size, with that mode's scale as its
// ceiling, and starts over when the mode changes. Frames before (the splash) must not give it the full output.
void live_ceiling_follows_the_mode() {
    setenv("GFX_ADAPTIVE_RES", "1", 1); // before anything reads the settings
    CHECK(adaptive_res_settings().on);
    AdaptiveResFrame f;
    f.busy_ns = 8'000'000;
    f.refresh_ns = 16'666'667;
    uint64_t now = 1'000'000'000;
    for (int i = 0; i < 10; ++i)
        adaptive_res_observe(f, now += 100'000'000);
    CHECK(adaptive_res_live_ceiling() < 0);
    uint32_t w = 1707, h = 960; // DLSS Quality at 1440p
    adaptive_res_render_size(2560, 1440, w, h);
    adaptive_res_observe(f, now += 100'000'000);
    CHECK(near(adaptive_res_live_ceiling(), 0.667f, 0.002f));
    w = 1280, h = 720; // Performance
    adaptive_res_render_size(2560, 1440, w, h);
    adaptive_res_observe(f, now += 100'000'000);
    CHECK(near(adaptive_res_live_ceiling(), 0.5f, 0.002f));
}

} // namespace

int main() {
    lowers_in_bounded_steps();
    open_loop_from_a_fixed_run_scale();
    never_leaves_floor_and_ceiling();
    raises_slowly();
    freezes_while_loading();
    no_oscillation_on_noise();
    new_budget_resets();
    suggests_the_conservative_scale();
    boot_size_limit();
    settings();
    live_ceiling_follows_the_mode();
    std::puts("adaptive_res_test: ok");
    return 0;
}
