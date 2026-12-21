#pragma once

// Card features (DESIGN.md, "Native PC & GPU features") checked at stop: a DLSS feature or Reflex the user turned on
// that the game gave a chance to run but that never ran, or ran on too few of its chances, is reported
// (gpu.feature_not_running). It is W until a live run shows healthy runs at these thresholds; then it becomes E and
// fails the run. A chance is counted from the game's own calls (its upscaler dispatch, its pre-HUD pass, its present),
// never inferred from timing; frames where the feature cannot apply (menus without an upscaler dispatch, a hidden
// window, a swapchain being recreated) are not chances.

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace host::gfx {

enum class Feature : uint8_t { DlssSr, DlssRr, DlssFg, DlssNr, Reflex };
const char* feature_name(Feature f) noexcept;

// One feature over the run: whether the user turned it on, how many chances the game gave it, how many it took.
struct FeatureUse {
    bool requested = false;
    uint64_t eligible = 0;
    uint64_t ran = 0;
};

struct FeatureRunInputs {
    FeatureUse sr;     // eligible: the game's upscaler dispatches; ran: SR or RR evaluates
    FeatureUse rr;     // eligible: the same dispatches; ran: RR evaluates
    FeatureUse fg;     // eligible: presents of 3D frames (FG inputs captured); ran: those that generated frames
    FeatureUse nr;     // eligible: the game's pre-HUD pass (the HUD-less hook) with NR on; ran: NR evaluates
    FeatureUse reflex; // eligible: presents while Reflex drives a swapchain; ran: vkLatencySleepNV sleeps
    // The game rendered its 3D world: top-level acceleration-structure build batches (the game's own builds, outside
    // the upscaler seam). With SR or NR on, world frames and no chance at all means its hook never fired.
    uint64_t world_frames = 0;
};

enum class FeatureFailure : uint8_t { NeverRan, LowShare };
const char* feature_failure_name(FeatureFailure r) noexcept;

struct FeatureVerdict {
    Feature feature;
    FeatureFailure reason;
    uint64_t eligible = 0;
    uint64_t ran = 0;
};

// Starting points, to be tuned from real runs: the share applies only once a feature had this many chances (a short
// run's transitions do not fail it), and below this share of its chances taken the feature counts as not running.
inline constexpr uint64_t kFeatureMinEligibleForShare = 60;
inline constexpr double kFeatureMinRanShare = 0.90;
// World frames needed before SR or NR with no chance at all counts as never ran (a run stopped while loading builds
// few or none).
inline constexpr uint64_t kFeatureMinWorldFrames = 60;

// The features that did not run, in Feature order. Reflex is judged by never-ran only: its sleeps follow the game's
// frame origin, not its presents, so their share is not a measure of Reflex working.
std::vector<FeatureVerdict> check_features(const FeatureRunInputs& in);

// Emits one gpu.feature_not_running (E) per verdict; returns how many it emitted.
size_t report_feature_verdicts(const std::vector<FeatureVerdict>& verdicts, const FeatureRunInputs& in);

// Chances and uses counted by the graphics layer where the game's calls arrive (relaxed: read once at stop).
struct FeatureUseCounters {
    std::atomic<uint64_t> upscaler_dispatches{0};  // DLSS evaluate ops (the game's upscaler dispatch)
    std::atomic<uint64_t> fg_eligible_frames{0};   // presents with FG inputs, window shown, swapchain settled
    std::atomic<uint64_t> fg_generating_frames{0}; // of them, presents that generated at least one frame
    std::atomic<uint64_t> nr_chances{0};           // the game's pre-HUD pass reached with DLSS NR on
};

} // namespace host::gfx
