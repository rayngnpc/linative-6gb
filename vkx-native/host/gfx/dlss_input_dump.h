#pragma once
// The F7 developer capture of what DLSS is given (render_sanity_sentinel.h records the copies): turning the motion
// vector, colour and depth inputs read back from the GPU into files a person can look at. Pure CPU code (no device,
// no SDL), shared by the capture's worker thread and tests/dlss_input_dump_test.cpp.
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace host::gfx::dlss_dump {

// One motion vector per pixel, as the game wrote it (before mv_scale). False for a format this does not read
// (R16G16_SFLOAT, R32G32_SFLOAT, R16G16B16A16_SFLOAT and R32G32B32A32_SFLOAT: the first two channels).
bool decode_mv(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
               std::vector<float>& xy);

struct MvPicture {
    uint32_t width = 0, height = 0;
    // Direction as hue, length as brightness (scaled by `robust_max`); non-finite vectors magenta.
    std::vector<uint8_t> heat_rgba;
    // White where the vector is zero (|x| and |y| <= `zero_eps`), black where it moves, magenta where non-finite.
    std::vector<uint8_t> zero_rgba;
    float robust_max = 0.0f; // 99th percentile of the lengths of the moving, finite vectors (pixels after mv_scale)
    float max_len = 0.0f;    // longest finite vector (pixels after mv_scale)
    uint64_t pixels = 0, zero = 0, moving = 0, nonfinite = 0;
};

// `xy` from decode_mv. mv_scale converts the game's units to render pixels (as DLSS reads them: InMVScaleX/Y).
MvPicture picture_mv(const std::vector<float>& xy, uint32_t width, uint32_t height, float mv_scale_x,
                     float mv_scale_y, float zero_eps = 1e-6f);

// Colour as float RGB, 3 per pixel (8/10-bit formats as stored, 0..1; float formats linear). `hdr`: a float format.
bool decode_color(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                  std::vector<float>& rgb, bool& hdr);
// Colour preview: float formats tone mapped (x / (1 + x)) and gamma-encoded; 8-bit formats as they are. Empty when
// the format is not one render_sanity_sentinel copies.
std::vector<uint8_t> picture_color(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes);
// Depth preview: the finite range stretched to black..white (near = white for inverted depth). Empty when unknown.
std::vector<uint8_t> picture_depth(VkFormat fmt, uint32_t width, uint32_t height, const void* pixels, size_t bytes,
                                   bool inverted);

// An RGBA8 picture as PNG bytes (zlib deflate). Empty on failure.
std::vector<uint8_t> encode_png_rgba(uint32_t width, uint32_t height, const uint8_t* rgba);

struct Meta {
    uint64_t frame = 0;
    bool rr = false;
    uint32_t render_w = 0, render_h = 0, output_w = 0, output_h = 0;
    float jitter_x = 0.0f, jitter_y = 0.0f, mv_scale_x = 1.0f, mv_scale_y = 1.0f;
    bool low_res_mv = true, mv_jittered = false, inverted_depth = true, reset = false;
    // F7 pairs: which press, 0 = first / 1 = second evaluation, and the first one's frame (tools/vkx_mv_reproject)
    uint64_t pair_id = 0, pair_first_frame = 0;
    uint32_t pair_index = 0;
};
// The .txt beside a raw .bin: what it is and how to read it (rows are tightly packed: row_pitch = width * bpp).
std::string describe(const char* what, VkFormat fmt, uint32_t width, uint32_t height, uint32_t bpp, const Meta& m,
                     const MvPicture* mv = nullptr);

} // namespace host::gfx::dlss_dump
