#pragma once

// perf-frametime gate 67: access census (diagnostic, opt-in; zero overhead when GFX_CENSUS is unset).
//
// GFX_CENSUS=<frame spec> (diag/frame_spec.h, e.g. busy+2400-2402) records, for every recording of those frames, the
// resources each "granule" (a run of at most kOpsPerGranule commands of one pass inside one recording) reads and
// writes, so a frame-graph scheduler can be designed from the real dataflow:
//   - compute dispatches bind a census variant (xlat::instrument_census) that ORs into the granule's GPU bitmaps:
//     descriptor slots read (bindless and tables, translated or native-v1), 64 KiB pages a translated shader loaded /
//     stored outside the heap, native SSBO indices read / written, storage image / texel indices written;
//   - the host adds what it knows exactly: table slots the program statically uses (FSSM) at their bound table, root
//     views (type from the root signature), render / depth targets of draws, copies and clears;
//   - draws are not instrumented: their shader reads are flagged unknown.
// At the recording's first completion the bitmaps are decoded against the resource heap (images by T# base address
// and shape, buffers by V# range) and written to $GFX_CENSUS_DIR/granules.tsv with the queue, submission serial and
// execution ticket (the frame's real order). GFX_CENSUS_MB (default 640) bounds the GPU bitmaps.

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace host::gfx {
class VkDeviceContext;
struct Recording;

namespace census {

constexpr uint32_t kOpsPerGranule = 32;

struct Granule {
    uint32_t pass = 0;
    uint32_t op_lo = 0, op_hi = 0;
    uint32_t dispatches = 0, draws = 0, traced = 0, untraced = 0;
    uint32_t flags = 0; // 1 dynamic/unknown table slots, 2 a draw (shader reads unknown), 4 untraced dispatch
    // the GPU bitmaps (compute granules): device address and host mapping, 0 / null until the first dispatch
    uint64_t gpu_va = 0;
    uint8_t* gpu_cpu = nullptr;
    uint64_t heap_game_va = 0, heap_bytes = 0; // the resource heap the slots index (host-readable copy)
    std::vector<uint32_t> table_slots;          // absolute slots the bound tables expose to the program (FSSM)
    std::vector<std::pair<uint64_t, uint32_t>> root_views; // (game address, D3D12 root parameter type 2/3/4)
    std::vector<std::string> writes, reads;     // host-known resource keys (targets, copies, clears)
    std::vector<uint64_t> programs;             // distinct program hashes (dispatch / draw stages)
    std::vector<uint64_t> untraced_programs;
};

struct RecCensus {
    double begin_ms = 0;    // wall clock at record_begin (progress lines)
    uint64_t frame = 0;
    uint32_t rec_id = 0;
    bool compute_family = false;
    std::vector<Granule> granules;
    std::mutex written_mu;
    bool written = false;
};

bool enabled() noexcept;
// gate 67c: GFX_CENSUS_GFX (a file of program hashes, one per line): graphics pipelines with a listed stage get an
// instrumented census variant at creation (pass 53's mesh / vertex / pixel programs)
bool gfx_wants(uint64_t program_hash) noexcept;
// The census variant of a graphics pipeline (registered where every graphics pipeline is created), or 0.
void gfx_register(uint64_t pipeline, uint64_t census_pipeline);
// gate 69: graphics pipeline libraries (GPL). The program hashes of the pipeline being built on this thread (set by
// build_graphics_gpl), whether they are listed, and a library's census twin.
struct GfxScope {
    GfxScope(uint64_t ms, uint64_t vs, uint64_t ps) noexcept;
    ~GfxScope();
    uint64_t saved[3];
};
bool gfx_scope_wanted() noexcept;
void lib_register(uint64_t lib, uint64_t census_lib);
uint64_t lib_lookup(uint64_t lib) noexcept;
uint64_t gfx_lookup(uint64_t pipeline) noexcept;
double wall_ms() noexcept; // milliseconds since the census's first use (progress lines, flushed one by one)
// Whether a recording of `frame` is censused (frame spec against the device's busy base).
bool active(VkDeviceContext& ctx, uint64_t frame) noexcept;
// Whether `frame` lies in the lead-in before the first census frame (GFX_CENSUS_LEAD frames, default 2400): pipelines
// dispatched then get their census variants built (in the background), so loading never competes with those builds.
bool prebuild(VkDeviceContext& ctx, uint64_t frame) noexcept;
// Whether a census frame's dispatches are GPU-instrumented (GFX_CENSUS_GPU=<frame spec>, default: every census frame;
// the others record what the host knows only).
bool gpu_frame(VkDeviceContext& ctx, uint64_t frame) noexcept;
// GPU bitmaps for one granule from the census arena (zeroed; header heap address / bytes set). False when the arena is
// exhausted or unavailable (the granule's dispatches stay untraced).
bool alloc_bitmaps(VkDeviceContext& ctx, uint64_t heap_final_va, uint64_t heap_bytes, uint64_t& gpu_va,
                   uint8_t*& cpu) noexcept;
// At the recording's first completion: queue it; a worker copies its bitmaps out of the (CPU-uncached) arena in one
// bulk read per granule, decodes and writes them, so the completion thread never waits on it.
void finish(const std::shared_ptr<RecCensus>& rc, uint32_t vk_queue, uint64_t vk_serial, uint64_t exec_ticket) noexcept;
void note_key(std::vector<std::string>& v, const std::string& key);
std::string image_key(uint64_t guest_va, uint32_t width, uint32_t height, uint32_t format);
std::string range_key(uint64_t va, uint64_t bytes);

} // namespace census
} // namespace host::gfx
