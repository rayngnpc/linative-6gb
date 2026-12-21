// Made-up numbers for the performance HUD (host/gfx/perf_hud.h), shared by its test (perf_hud_test.cpp) and the tool
// that draws it to PNG files (tools/perf_hud_render.cpp): what a run would feed it, without a run.
#pragma once

#include <cstdint>
#include <cstdio>

#include "gfx/perf_hud.h"

namespace hud_fixture {

using host::gfx::PerfHud;
using host::gfx::PerfHudStats;

inline constexpr int kKindCount = 3;
inline constexpr const char* kKinds[kKindCount] = {"play", "diag", "trouble"};

// The numbers of a run: 0 a player's (no frame ledger: vkx without a run folder), 1 a diagnostic run's (where the
// frame goes is known), 2 a run in trouble (card memory past its budget and paged out, shaders compiling).
inline PerfHudStats numbers(int kind, uint32_t w, uint32_t h) {
    PerfHudStats s;
    s.output_w = w, s.output_h = h;
    s.refresh_hz = 120, s.hdr = true, s.vrr = true;
    s.render_w = w * 2 / 3, s.render_h = h * 2 / 3;
    std::snprintf(s.upscaler, sizeof s.upscaler, "XeSS");
    s.frame_gen = 2, s.presented = 2;
    std::snprintf(s.frame_gen_name, sizeof s.frame_gen_name, "ANR FG");
    const uint64_t gb = 1ull << 30, mb = 1ull << 20;
    s.vram_used = 9 * gb + 860 * mb, s.vram_budget = 15 * gb + 600 * mb;
    s.vram_textures = 4 * gb + 215 * mb, s.vram_targets = 2 * gb + 100 * mb, s.vram_buffers = 1 * gb + 940 * mb,
    s.vram_host = 620 * mb;
    s.ram_used = 11 * gb + 200 * mb;
    s.draws = 8412, s.dispatches = 312, s.lists = 46;
    s.pipelines = 18204, s.pipelines_built = 40;
    s.io_bytes = 0;
    s.cache_limit = 4 * gb, s.cache_used = 3 * gb + 200 * mb;
    std::snprintf(s.adapter, sizeof s.adapter, "RTX 5090");
    std::snprintf(s.driver, sizeof s.driver, "620.73.04");
    std::snprintf(s.version, sizeof s.version, "1.7.5");
    if (kind >= 1)
        s.game_ms = 5.1f, s.render_ms = 3.4f, s.submit_ms = 1.9f, s.gpu_ms = 13.2f, s.pacing_ms = 0.3f;
    if (kind == 2) {
        s.vram_used = 15 * gb + 900 * mb, s.vram_over_budget = 300 * mb, s.vram_paged_out = 412 * mb;
        s.compiling = 3;
        s.frame_gen = 1, s.presented = 1, s.frame_gen_name[0] = 0;
        s.hdr = false;
        std::snprintf(s.adapter, sizeof s.adapter, "RX 9070 XT (RADV GFX1201)");
        std::snprintf(s.driver, sizeof s.driver, "Mesa 26.2.0-arch1.1");
    }
    return s;
}

// Eight seconds of frames into `hud`: a steady rate with the jitter of a real run, a few slow frames and one stall.
inline void run(PerfHud& hud, int kind, uint32_t w, uint32_t h) {
    PerfHudStats s = numbers(kind, w, h);
    const double base_ms = kind == 2 ? 21.0 : 14.1; // rendered frames: 71 a second (142 on screen with generation)
    uint64_t now = 1'000'000'000ull, seed = 0x2545f4914f6cdd1dull;
    hud.frame(now, s);
    for (uint64_t frame = 0; now < 9'000'000'000ull; ++frame) {
        seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
        double ms = base_ms * (0.94 + 0.12 * double(seed % 1000) / 1000.0);
        if (frame % 97 == 41)
            ms *= 1.9;
        if (frame % 233 == 120)
            ms *= 3.4;
        if (kind == 2 && frame % 29 == 7)
            ms *= 2.2;
        now += uint64_t(ms * 1e6);
        s.frame = 21650 + frame;
        s.draws = 8412 + uint32_t(seed % 90);
        s.pipelines_built = 40 + (kind == 2 ? frame / 6 : frame / 180);
        s.io_bytes = uint64_t(double(now) * 1e-9 * 38.4 * 1048576.0);
        s.cache_hits = frame * 26, s.cache_misses = frame * 4;
        s.cache_hit_bytes = uint64_t(double(now) * 1e-9 * 112.0 * 1048576.0);
        hud.frame(now, s);
    }
}

} // namespace hud_fixture
