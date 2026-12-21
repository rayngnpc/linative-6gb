// Filling the graphics layer's pipeline store from the shipped list (shipped.h), before the game ever starts.
//
// One build per stage, through the layer's prebuild entries (the same keyed store device slots 62 and 86 use):
//   - a compute program: its pipeline, under the root signature the game makes from its PRIV part;
//   - a vertex or mesh program: a depth-only pipeline, which builds its pre-rasterisation library;
//   - a pixel program: a pipeline with one of its partners from the cache, which builds its fragment library and
//     fast-links to the partner's (built first, so only the pixel program compiles).
// A library depends only on its program and a few flags (areas/design/pipeline-miss.md, 3.1): a fragment library on
// its targets' precision, dual-source blending and samples; a pre-rasterisation library on depth clip and conservative
// rasterisation. The cache records do not say which targets (q46), so the state comes from the game's own descriptions
// of the programs, captured by its runs (CapturedState): a pixel program is built once per distinct fragment key the
// game draws it with, a vertex or mesh program under each raster flag set the game or its cache records use. A program
// the capture does not name is built with the defaults (one 32-bit float target per output, no blending, one sample,
// solid, depth clip on) and its row says its state was guessed: the store then holds the right key only by chance (run
// 445: 47 pixel programs drawn to 8-bit and 10-bit targets compiled in play).
#pragma once

#include "os/file.h"
#include "shipped.h"

#include "gfx/desc/pipeline_desc.h"
#include "gfx/pipeline_capture.h"
#include "gfx/vk_config.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace host::app {

enum class FillStatus : uint8_t { not_asked, built, no_translation, failed, compile_limit };
const char* fill_status_name(FillStatus s);

struct StageOutcome {
    FillStatus status = FillStatus::not_asked;
    uint32_t us = 0; // the build's time
    std::string detail;
};

// The state the game draws each program with, from its captured descriptions (CapturedPipeline).
struct CapturedState {
    // By pixel program hash: one D3D-level description per distinct fragment-library key the game draws it with.
    std::unordered_map<uint64_t, std::vector<gfx::GraphicsPipelineDesc>> pixel;
    // By vertex or mesh program hash: the raster flag sets other than the defaults the game draws it under.
    std::unordered_map<uint64_t, std::vector<uint8_t>> raster;
    std::unordered_set<uint64_t> pre; // every vertex or mesh program the capture names
    size_t descriptions = 0;
};
CapturedState captured_state(const gfx::PipelineCapture& cap);
int run_prebuild_pgo(const std::filesystem::path& witness_file, const std::filesystem::path& rpf,
                     const std::filesystem::path& capture_file, const std::string& tag, unsigned threads);

// A stage's build description: the defaults, the vertex program's inputs from its own input signature, and for a pixel
// program either `state`'s targets, blend and samples or, without it, one 32-bit target per output it writes.
gfx::GraphicsPipelineDesc stage_desc(void* root, StageKind pre, const std::vector<uint8_t>& pre_c, uint64_t pre_hash,
                                     const std::vector<uint8_t>* ps_c, uint64_t ps_hash, uint8_t raster = 0,
                                     const gfx::GraphicsPipelineDesc* state = nullptr);

// What the capture changes in a fill of `L`: pixel stages it names (and their builds, one per variant), of them those
// whose guessed fragment key was none of the game's; vertex and mesh stages with raster flag sets it adds.
struct StatePlan {
    size_t pixel_captured = 0, pixel_builds = 0, pixel_changed = 0, pixel_guessed = 0;
    size_t pre_captured = 0, pre_raster_added = 0, pre_guessed = 0;
    size_t builds = 0; // library builds in all (a stage under each of its variants)
};
StatePlan plan_states(const std::filesystem::path& rpf, const ShippedList& L, const CapturedState& captured);
// Fast O(stages) state plan summary without inflating any DXBC containers from shaders.rpf.
StatePlan plan_states_fast(const ShippedList& L, const CapturedState& captured);

struct FillOptions {
    unsigned threads = 1;
    // When >= 0, arms CompileDeadline on each stage build and routes a timeout (exit 86) to this pipe with stage id.
    os::Fd timeout_report_fd = os::kNoFd;
    // Prior stage outcomes (e.g. from an earlier worker before a compile_limit restart), indexed by L.stages.
    const std::vector<StageOutcome>* prior = nullptr;
    // The game's state for each program (null or a program absent: the defaults, and the row says so).
    const CapturedState* captured = nullptr;
    // Why the translation provider has no translation of a program ("" when it has one or was not asked).
    std::function<std::string(uint64_t program_hash)> refusal_of;
    // Optional O(1) override schedule hint (defaults to active DiagConfig::override_schedule_hint when empty).
    std::function<gfx::OverrideScheduleHint(uint64_t program_hash)> override_hint;
    // Each stage as it finishes (from the worker that built it, serialised).
    std::function<void(uint32_t stage, const StageOutcome&)> done;
    // Every 10 s: how many have finished, of how many, after how long.
    std::function<void(size_t finished, size_t total, double seconds)> progress;
};

struct FillResult {
    std::vector<StageOutcome> outcome; // by stage index; not_asked for those not in the request
    size_t counts[4][5] = {};          // [StageKind][FillStatus]
    double seconds = 0;
    uint64_t peak_rss_mib = 0;
    bool store = false;                     // the device has the pipeline store (VK_KHR_pipeline_binary)
    uint32_t compiled = 0, restored = 0;    // store misses (driver compiles) and hits during the fill
    uint32_t transcoded = 0, unhandled = 0; // NVIDIA dictionary-compressed binaries transcoded / left verbatim
    std::vector<std::string> timing;        // where the time went (gfx/prepare_stats.h), "prepare: timing" lines
};

// A stage whose driver compile exceeded XLAT_HEAVY_LIMIT_S (exit 86) inside a supervised worker.
struct ShippedTimeoutEvent {
    uint32_t stage = 0;
    unsigned seconds = 0;
    size_t words = 0;
    std::string name;
};

// Runs `run_worker(report_fd, resumed)` in a forked child process (call before Vulkan starts in the parent).
// If the worker exits with kCompileLimitExit (86) and sends a CompileTimeout record on `report_fd`, invokes
// `record_timeout(ev)` and restarts the worker with `resumed = true` so the remaining stages finish warming the store.
int supervise_shipped_fill(const std::function<int(os::Fd report_fd, bool resumed)>& run_worker,
                           const std::function<bool(const ShippedTimeoutEvent&)>& record_timeout);

// Trims any partial trailing line (left if a worker was terminated mid-write) and appends `line` to `record_path`.
bool append_shipped_record_line(const std::filesystem::path& record_path, const std::string& line);

// Builds the stages `which` names (indexes into L.stages) on `dev` (a device from D3D12XboxCreateDevice), on the
// calling thread and `o.threads - 1` more.
FillResult fill_shipped(void* dev, const std::filesystem::path& rpf, const ShippedList& L,
                        const std::vector<uint32_t>& which, const FillOptions& o);

// `n` stages chosen evenly across container sizes (every stage when n is 0 or not less than the list).
std::vector<uint32_t> slice_across_sizes(const ShippedList& L, size_t n);

// Longest-Processing-Time (LPT) ordering for shipped fills: splits `which` into phase 1 (compute, vertex, mesh) and
// phase 2 (pixel, whose vertex/mesh partners must be built first), sorting each phase by container byte size
// descending with deterministic stage-index tie-breaking so the largest shaders start at t = 0.
struct ShippedFillSchedule {
    std::vector<uint32_t> pre_and_compute;
    std::vector<uint32_t> pixel;
};
inline ShippedFillSchedule schedule_shipped_stages_lpt(const ShippedList& L, const std::vector<uint32_t>& which) {
    ShippedFillSchedule sched;
    for (uint32_t s : which) {
        if (s < L.stages.size())
            (L.stages[s].kind == StageKind::pixel ? sched.pixel : sched.pre_and_compute).push_back(s);
    }
    auto by_size_desc = [&](uint32_t a, uint32_t b) {
        if (L.stages[a].size != L.stages[b].size)
            return L.stages[a].size > L.stages[b].size;
        return a < b;
    };
    std::sort(sched.pre_and_compute.begin(), sched.pre_and_compute.end(), by_size_desc);
    std::sort(sched.pixel.begin(), sched.pixel.end(), by_size_desc);
    return sched;
}

// Unified Leader/Follower SPIR-V wave schedule with override-size LPT for direct offline GPL fills:
// - Wave 1 holds one leader per `(kind, spirv_id)` (plus every un-overridden stage), sorted descending by
//   `(spirv_usize ? spirv_usize : st.size) * variant_multiplier` (tie-breaking by stage index ascending).
// - Wave 2 holds all followers sharing a `(kind, spirv_id)` with a Wave 1 leader, sorted by the same weight,
//   so each follower can run as soon as its leader has finished and all leaders have been dispatched.
struct ShippedFillWaves {
    std::vector<uint32_t> wave1;
    std::vector<uint32_t> wave2;
    // By wave1 position, the wave2 positions this leader releases. Omit singletons.
    std::unordered_map<size_t, std::vector<size_t>> followers;
};
ShippedFillWaves schedule_shipped_stages_waves(
    const ShippedList& L, const std::vector<uint32_t>& which, const CapturedState* captured = nullptr,
    const std::function<gfx::OverrideScheduleHint(uint64_t)>& override_hint = {}, bool prebuild_qsm = true);
void run_shipped_waves(const ShippedFillWaves& waves, unsigned threads, const std::function<void(uint32_t)>& build);

// The root signature the game creates for a program from its PRIV part (gfxProgramSet_Get, through device slot 16;
// gfxRootSignature_UnpackSerialize 0x1455ac630 serializes it to RTS0), once per key; nullptr with `why` when the
// program has no PRIV part or it does not decode.
void* program_root_signature(void* dev, const void* container, size_t bytes, std::string& why);

// The process's peak resident memory (VmHWM), in MiB.
uint64_t peak_rss_mib();

} // namespace host::app
