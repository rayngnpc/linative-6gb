// The photo mode's PNG (vkx_screenshot_take): HDR10 pictures are tone mapped to sRGB, SDR ones written as they are.
#include "gfx/screenshot_tonemap.h"
#include "gfx/vk_present_internal.h"
#include <SDL3/SDL.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d %s\n", __LINE__, #x); return 1; } } while (0)

using namespace host::gfx::screenshot_tonemap;

// The PQ code of `nits` (ST 2084 inverse EOTF), as a 10-bit value.
static uint32_t pq10(float nits) {
    constexpr double m1 = 2610.0 / 16384.0, m2 = 2523.0 / 4096.0 * 128.0;
    constexpr double c1 = 3424.0 / 4096.0, c2 = 2413.0 / 4096.0 * 32.0, c3 = 2392.0 / 4096.0 * 32.0;
    const double y = std::pow(nits / 10000.0, m1);
    return uint32_t(std::lround(std::pow((c1 + c2 * y) / (1.0 + c3 * y), m2) * 1023.0));
}

static bool read_png(const std::string& path, std::vector<uint8_t>& rgba, int& w, int& h) {
    SDL_Surface* s = SDL_LoadPNG(path.c_str());
    if (!s)
        return false;
    SDL_Surface* c = SDL_ConvertSurface(s, SDL_PIXELFORMAT_RGBA32);
    SDL_DestroySurface(s);
    if (!c)
        return false;
    w = c->w;
    h = c->h;
    rgba.resize(size_t(w) * h * 4);
    for (int y = 0; y < h; ++y)
        std::memcpy(rgba.data() + size_t(y) * w * 4, static_cast<uint8_t*>(c->pixels) + size_t(y) * c->pitch,
                    size_t(w) * 4);
    SDL_DestroySurface(c);
    return true;
}

int main() {
    // The EOTF's ends and its 100-nit point.
    CHECK(pq_to_nits(0.0f) == 0.0f);
    CHECK(std::fabs(pq_to_nits(1.0f) - 10000.0f) < 1.0f);
    CHECK(std::fabs(pq_to_nits(float(pq10(100.0f)) / 1023.0f) - 100.0f) < 2.0f);
    // The roll-off: identity below the knee, below 1 above it, increasing.
    CHECK(roll_off(0.5f) == 0.5f && roll_off(0.8f) == 0.8f);
    CHECK(roll_off(1.0f) > 0.9f && roll_off(1.0f) < 1.0f && roll_off(50.0f) <= 1.0f && roll_off(2.0f) > roll_off(1.0f));

    uint8_t r = 0, g = 0, b = 0;
    pq10_to_srgb8(0, 0, 0, 203.0f, r, g, b);
    CHECK(r == 0 && g == 0 && b == 0);
    // Grey stays grey; half of paper white is mid-light sRGB; paper white is near the top; brighter clips to 255.
    const uint32_t half = pq10(101.5f);
    pq10_to_srgb8(half, half, half, 203.0f, r, g, b);
    CHECK(r == g && g == b && r > 170 && r < 195); // sRGB(0.5) = 188
    const uint32_t white = pq10(203.0f);
    pq10_to_srgb8(white, white, white, 203.0f, r, g, b);
    CHECK(r == g && g == b && r >= 240 && r < 255);
    pq10_to_srgb8(1023, 1023, 1023, 203.0f, r, g, b);
    CHECK(r == 255 && g == 255 && b == 255);
    // The paper white sets the scale: the same code is darker with a brighter white.
    uint8_t r2 = 0, g2 = 0, b2 = 0;
    pq10_to_srgb8(half, half, half, 400.0f, r2, g2, b2);
    CHECK(r2 < r && r2 < 188);
    // A saturated Rec.2020 red stays red in Rec.709.
    pq10_to_srgb8(pq10(150.0f), 0, 0, 203.0f, r, g, b);
    CHECK(r > 200 && g == 0 && b == 0);

    namespace fs = std::filesystem;
    std::string pattern = (fs::temp_directory_path() / "vkx-photo-XXXXXX").string();
    CHECK(mkdtemp(pattern.data()));
    const std::string png = pattern + "/photo.png";
    using host::gfx::vk_present_detail::write_png_rgba_from_pixels;
    // Two pixels of A2B10G10R10 (red in the low bits): HDR10 red, then HDR10 white at paper white.
    const uint32_t px10[2] = {pq10(150.0f) | (3u << 30), white | (white << 10) | (white << 20) | (3u << 30)};
    CHECK(write_png_rgba_from_pixels(png, 2, 1, reinterpret_cast<const uint8_t*>(px10), false,
                                     VK_FORMAT_A2B10G10R10_UNORM_PACK32, 203.0f));
    std::vector<uint8_t> got;
    int w = 0, h = 0;
    CHECK(read_png(png, got, w, h) && w == 2 && h == 1);
    CHECK(got[0] > 200 && got[1] == 0 && got[2] == 0 && got[3] == 255);
    CHECK(got[4] == got[5] && got[5] == got[6] && got[4] >= 240);
    CHECK(!fs::exists(png + ".tmp"));
    // The same in A2R10G10B10 (blue in the low bits): still red.
    const uint32_t px10r[1] = {(pq10(150.0f) << 20) | (3u << 30)};
    CHECK(write_png_rgba_from_pixels(png, 1, 1, reinterpret_cast<const uint8_t*>(px10r), false,
                                     VK_FORMAT_A2R10G10B10_UNORM_PACK32, 203.0f));
    CHECK(read_png(png, got, w, h) && got[0] > 200 && got[2] == 0);
    // SDR BGRA is written as it is.
    const uint8_t bgra[4] = {10, 20, 30, 0};
    CHECK(write_png_rgba_from_pixels(png, 1, 1, bgra, true, VK_FORMAT_B8G8R8A8_UNORM));
    CHECK(read_png(png, got, w, h) && got[0] == 30 && got[1] == 20 && got[2] == 10 && got[3] == 255);
    // Nothing to write, or a folder that does not exist: false, no file.
    CHECK(!write_png_rgba_from_pixels("", 1, 1, bgra, true, VK_FORMAT_B8G8R8A8_UNORM));
    CHECK(!write_png_rgba_from_pixels(pattern + "/none/p.png", 1, 1, bgra, true, VK_FORMAT_B8G8R8A8_UNORM));
    CHECK(!fs::exists(pattern + "/none"));
    fs::remove_all(pattern);
    std::puts("screenshot_test: ok");
    return 0;
}
