#pragma once
// Motion vector check on an F7 pair (two consecutive DLSS evaluations, render_sanity_sentinel.h): each pixel of the
// second frame is looked up in the first frame where its motion vector says it was, and the colour difference is
// measured. Correct motion vectors make that difference small where things move; if moving pixels match no better
// with their vectors than with zero motion, the vectors are wrong. Pure CPU code, used by tools/vkx_mv_reproject.cpp
// and tests/mv_reproject_test.cpp.
//
// Conventions (the ones the DLSS seam hands to DLSS, host/app/hooks/dlss_seam.cpp):
//   - Motion vectors point from the current pixel to where it was in the previous frame, in render pixels after
//     mv_scale: previous = current + mv * mv_scale (NVIDIA DLSS and AMD FidelityFX both define them this way).
//   - Jitter J is the dispatch's (already negated by the game): pixel p's centre samples the scene at p + 0.5 - J.
//     With motion vectors that leave jitter out (mv_jittered=0), pixel p of the current frame is found in the
//     previous frame at p + mv + (J_prev - J_cur), in pixel-centre index coordinates.
#include <cstdint>
#include <string>
#include <vector>

namespace host::gfx::mv_reproject {

struct Frame {
    uint32_t width = 0, height = 0;
    std::vector<float> rgb; // 3 per pixel; hdr: linear (compared after x / (1 + x)); else 0..1 as stored
    bool hdr = true;
    uint32_t mv_width = 0, mv_height = 0; // usually the render size
    std::vector<float> mv;                // 2 per pixel, as the game wrote them (before mv_scale)
    float mv_scale_x = 1.0f, mv_scale_y = 1.0f;
    float jitter_x = 0.0f, jitter_y = 0.0f;
    bool mv_jittered = false;
    uint64_t frame = 0;
};

struct Stats {
    uint64_t n = 0;
    double mean = 0, p50 = 0, p90 = 0, p99 = 0;
};

// One way of reading the vectors: mv * k with the axes optionally flipped, jitter compensated with sign
// `jitter_sign` (+1 as documented above, -1 reversed, 0 ignored).
struct Variant {
    std::string name;
    float k = 1.0f;
    bool flip_x = false, flip_y = false;
    int jitter_sign = 1;
    Stats all, moving, still;
    uint64_t offscreen = 0; // moving pixels whose lookup left the previous frame (left out of the stats)
};

struct Result {
    bool ok = false;
    std::string error;
    uint32_t width = 0, height = 0;
    uint64_t moving = 0, still = 0;
    float moving_px = 0.1f;
    std::vector<Variant> variants; // [0] is "mv" (as documented)
    // Error of "mv" per pixel (black = match, through red and yellow to white = the 99th percentile or more);
    // blue where the lookup left the frame.
    std::vector<uint8_t> error_rgba;
    // Moving pixels only: green where "mv" matches better than zero motion, red where worse, grey within 0.01;
    // still pixels black, off-frame blue.
    std::vector<uint8_t> better_rgba;
    std::string best;    // the variant with the lowest median error on moving pixels
    std::string verdict; // one line
};

// The standard variants: mv, mv without / with reversed jitter, zero, -mv, x or y flipped, 0.5x, 1.5x, 2x.
std::vector<Variant> standard_variants();

// `prev` is the first evaluation of the pair, `cur` the second; the vectors read are cur's.
Result reproject(const Frame& prev, const Frame& cur, float moving_px = 0.1f);

// The report as text (what the tool prints and writes).
std::string report(const Result& r, const Frame& prev, const Frame& cur);

// A key=value .txt from the capture (dlss_input_dump::describe): the value of `key`, or `fallback`.
std::string kv(const std::string& text, const char* key, const std::string& fallback = std::string());

} // namespace host::gfx::mv_reproject
