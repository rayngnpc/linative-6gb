#pragma once

// Adaptive resolution: the render scale (render size over output size, per axis) that would hold the GPU's time per
// rendered frame under the frame's budget, from the GPU timeline's per-frame busy time (gpu_timeline.h).
//
// What the title allows (title 1.0.2.1, read from its code): it has no per-frame dynamic resolution.
// Its upscaler dispatch takes the render size from the colour target's own dimensions, and the targets are sized once,
// in the video-settings apply (0x1426192a0 -> 0x141de4030), through the upscaler's sizing slot 10 (vkx's
// dlss_sizing_slot10). Other code asks the same sizing again later (the function pointer at 0x147b98490), so an answer
// that changed mid-session would no longer match the targets the game made. The scale is therefore fixed for a run:
// GFX_ADAPTIVE_RES_START applies at boot (adaptive_res_render_size), and the controller runs live, logging the scale it
// would use (gfx.adaptive_res) and, for the next run's start, the scale it suggests.
//
// Variables (read once; the launcher's NATIV64_VKX_ADAPTIVE_RES* map onto them):
//   GFX_ADAPTIVE_RES        1: on (default off)
//   GFX_ADAPTIVE_RES_START  percent of each output dimension to render at most this run (default 100: the upscaler
//                           mode's own size); never below the floor
//   GFX_ADAPTIVE_RES_FLOOR  percent of each output dimension the scale never goes under (default 50, 25..100)

#include <array>
#include <cstdint>

namespace host::gfx {

struct AdaptiveResParams {
    float floor = 0.5f;   // lowest scale
    float ceiling = 1.0f; // highest: the upscaler mode's own scale
    float alpha = 0.3f;   // weight of a new sample in the smoothed cost
    float aim = 0.90f;    // a chosen scale's cost, as a share of the budget
    float over = 0.97f;   // lower (down to `aim`) once the smoothed cost at the scale is above this share of the budget...
    float under = 0.75f;  // ... raise only once it is below this share
    uint32_t down_samples = 3; // ... for this many samples in a row
    uint32_t up_samples = 10;
    float max_down = 0.05f; // the most one change moves the scale
    float max_up = 0.025f;
    float quantum = 0.025f;        // scales are multiples of this
    uint32_t settle_samples = 4;   // samples ignored after loading, a new budget, or a change
};

// One window of frames (about half a second).
struct AdaptiveResSample {
    float gpu_ms = -1;    // the GPU's mean busy time per rendered frame; < 0: not known
    float target_ms = 0;  // the budget per rendered frame; <= 0: none (nothing to aim at)
    float scale = 1;      // the render scale the frames ran at
    bool loading = false; // a loading screen: no decision
};

class AdaptiveResController {
  public:
    AdaptiveResController(const AdaptiveResParams& p, float start);

    struct Step {
        bool changed = false;
        float scale = 1;     // the controller's scale after this sample
        float cost_ms = -1;  // the smoothed GPU time per frame at that scale (estimate; -1: none yet)
        float desired = -1;  // the scale that would cost `aim` of the budget (-1: none)
        const char* why = ""; // "lower", "raise", "hold", "settle", "loading", "no_target", "no_gpu_time"
    };
    Step step(const AdaptiveResSample& s);

    float scale() const noexcept { return scale_; }
    // The scale to start the next run at: the desired scale that held for three quarters of the active samples (the
    // 25th percentile, rounded down to the quantum); the ceiling with no active samples.
    float suggest() const noexcept;
    uint64_t active_samples() const noexcept { return active_; }
    uint64_t changes() const noexcept { return changes_; }
    const AdaptiveResParams& params() const noexcept { return p_; }

  private:
    float clamp(float v) const noexcept;
    float quantize_down(float v) const noexcept;

    AdaptiveResParams p_;
    float scale_ = 1;
    float full_cost_ms_ = -1; // smoothed cost at scale 1 (cost scales with the pixels: cost(s) = full * s^2)
    float last_target_ms_ = 0;
    uint32_t settle_ = 0, over_ = 0, under_ = 0;
    bool lowering_ = false; // over the budget: lowering until the cost is down to the aim
    uint64_t active_ = 0, changes_ = 0;
    static constexpr uint32_t kBins = 41; // 0, 0.025 .. 1.0
    std::array<uint64_t, kBins> desired_bins_{};
};

// The settings read from the environment (once).
struct AdaptiveResSettings {
    bool on = false;
    float start = 1.0f;
    float floor = 0.5f;
};
AdaptiveResSettings adaptive_res_settings() noexcept;
// For tests: settings from explicit strings (null: unset), as the environment would give them.
AdaptiveResSettings adaptive_res_settings_from(const char* on, const char* start, const char* floor) noexcept;

// The render size for an output of out_w x out_h when the upscaler mode alone gives opt_w x opt_h: no larger than the
// mode's, no larger than `start` of the output, no smaller than `floor` of it (unless the mode's own is smaller).
void adaptive_res_limit(uint32_t out_w, uint32_t out_h, float start, float floor, uint32_t& w, uint32_t& h) noexcept;
// adaptive_res_limit with this run's settings; unchanged when adaptive resolution is off.
void adaptive_res_render_size(uint32_t out_w, uint32_t out_h, uint32_t& w, uint32_t& h) noexcept;

// The live side. A device with adaptive resolution on hands over each rendered frame's GPU busy time (the completion
// thread); every ~0.5 s the controller takes a sample and logs a change (gfx.adaptive_res), and a summary each minute
// and at adaptive_res_finish.
struct AdaptiveResFrame {
    uint64_t busy_ns = 0;
    uint64_t refresh_ns = 0;     // the display's refresh (0: not known)
    uint32_t presented = 1;      // pictures shown per rendered frame (frame generation: 2, 3, 4)
    float render_scale = 0;      // render over output, per axis (0: not known)
};
void adaptive_res_observe(const AdaptiveResFrame& f, uint64_t now_ns) noexcept;
void adaptive_res_set_loading_probe(bool (*probe)()) noexcept;
void adaptive_res_finish() noexcept;
// For tests: the live controller's ceiling (-1: no controller yet).
float adaptive_res_live_ceiling() noexcept;

} // namespace host::gfx
