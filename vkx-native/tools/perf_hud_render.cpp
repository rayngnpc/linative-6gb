// Draws the performance HUD (host/gfx/perf_hud.h) to PNG files on the CPU: PerfHud's quads over a made-up picture,
// blended as perf_hud.frag blends them on an sRGB target. No window, no card: for looking at a layout change.
//
//     vkx_perf_hud_render OUT_DIR
//
// One file per level, picture size and set of numbers: the HUD's part of the picture, and the whole picture where
// that says more (the bar; a second corner). A bar wider than 2000 pixels is also written in three parts.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "gfx/perf_hud.h"
#include "perf_hud_fixture.h"

using namespace host::gfx;
using hud_fixture::run;

namespace {

struct Picture {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    Picture(int width, int height) : w(width), h(height), rgb(size_t(width) * size_t(height) * 3) {}
    uint8_t* at(int x, int y) { return rgb.data() + (size_t(y) * size_t(w) + size_t(x)) * 3; }
};

uint32_t crc32(const uint8_t* p, size_t n, uint32_t crc = 0) {
    static uint32_t table[256];
    if (!table[1])
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
    crc = ~crc;
    for (size_t i = 0; i < n; ++i)
        crc = table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
    return ~crc;
}

// A PNG of stored (uncompressed) deflate blocks.
bool write_png(const std::string& path, Picture& pic, int x0, int y0, int w, int h) {
    x0 = std::clamp(x0, 0, pic.w - 1), y0 = std::clamp(y0, 0, pic.h - 1);
    w = std::min(w, pic.w - x0), h = std::min(h, pic.h - y0);
    std::vector<uint8_t> raw;
    raw.reserve(size_t(h) * (size_t(w) * 3 + 1));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0);
        raw.insert(raw.end(), pic.at(x0, y0 + y), pic.at(x0, y0 + y) + size_t(w) * 3);
    }
    std::vector<uint8_t> z{0x78, 0x01};
    uint32_t a = 1, b = 0;
    for (size_t at = 0; at < raw.size();) {
        const size_t n = std::min<size_t>(65535, raw.size() - at);
        z.push_back(at + n == raw.size());
        z.push_back(uint8_t(n)), z.push_back(uint8_t(n >> 8)), z.push_back(uint8_t(~n)), z.push_back(uint8_t(~n >> 8));
        z.insert(z.end(), raw.begin() + std::ptrdiff_t(at), raw.begin() + std::ptrdiff_t(at + n));
        for (size_t i = at; i < at + n; ++i)
            a = (a + raw[i]) % 65521, b = (b + a) % 65521;
        at += n;
    }
    const uint32_t adler = b << 16 | a;
    for (int s = 24; s >= 0; s -= 8)
        z.push_back(uint8_t(adler >> s));
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f)
        return false;
    auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        std::vector<uint8_t> c(type, type + 4);
        c.insert(c.end(), data.begin(), data.end());
        const uint32_t n = uint32_t(data.size()), crc = crc32(c.data(), c.size());
        const uint8_t head[4] = {uint8_t(n >> 24), uint8_t(n >> 16), uint8_t(n >> 8), uint8_t(n)};
        const uint8_t tail[4] = {uint8_t(crc >> 24), uint8_t(crc >> 16), uint8_t(crc >> 8), uint8_t(crc)};
        std::fwrite(head, 1, 4, f), std::fwrite(c.data(), 1, c.size(), f), std::fwrite(tail, 1, 4, f);
    };
    std::fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
    chunk("IHDR", {uint8_t(w >> 24), uint8_t(w >> 16), uint8_t(w >> 8), uint8_t(w), uint8_t(h >> 24), uint8_t(h >> 16),
                   uint8_t(h >> 8), uint8_t(h), 8, 2, 0, 0, 0});
    chunk("IDAT", z);
    chunk("IEND", {});
    return std::fclose(f) == 0;
}

// The picture under the HUD: 0 a made-up scene (a bright sky over dark ground, so the panel is seen over both),
// 1 white, 2 black.
void fill(Picture& pic, int kind) {
    for (int y = 0; y < pic.h; ++y)
        for (int x = 0; x < pic.w; ++x) {
            uint8_t* p = pic.at(x, y);
            if (kind == 1) {
                p[0] = p[1] = p[2] = 255;
                continue;
            }
            if (kind == 2) {
                p[0] = p[1] = p[2] = 0;
                continue;
            }
            const double u = double(x) / pic.w, v = double(y) / pic.h;
            const double horizon = 0.58 + 0.03 * std::sin(u * 9.0);
            double r, g, b;
            if (v < horizon) { // sky, brighter towards the horizon and a sun at the right
                const double t = v / horizon, sun = std::exp(-((u - 0.72) * (u - 0.72) * 9 + (t - 0.8) * (t - 0.8) * 5));
                r = 70 + 150 * t + 60 * sun, g = 120 + 110 * t + 40 * sun, b = 190 + 55 * t;
            } else { // ground, with blocks of light
                const double t = (v - horizon) / (1 - horizon);
                const bool block = (int(u * 46) + int(t * 14)) % 5 == 0;
                r = 38 + 30 * t + (block ? 60 : 0), g = 44 + 26 * t + (block ? 50 : 0), b = 40 + 20 * t;
            }
            p[0] = uint8_t(std::clamp(r, 0.0, 255.0)), p[1] = uint8_t(std::clamp(g, 0.0, 255.0)),
            p[2] = uint8_t(std::clamp(b, 0.0, 255.0));
        }
}

struct Box {
    int x0 = 1 << 30, y0 = 1 << 30, x1 = -(1 << 30), y1 = -(1 << 30);
    int outside = 0; // quads that reach past the picture
};

// perf_hud.frag on an sRGB target: the colour as it is, over what is there, by alpha times coverage.
Box draw(Picture& pic, std::span<const PerfHudQuad> quads, const HudAtlas& atlas) {
    Box box;
    for (const PerfHudQuad& q : quads) {
        if (q.x < 0 || q.y < 0 || q.x + q.w > pic.w || q.y + q.h > pic.h)
            ++box.outside;
        box.x0 = std::min<int>(box.x0, q.x), box.y0 = std::min<int>(box.y0, q.y);
        box.x1 = std::max<int>(box.x1, q.x + q.w), box.y1 = std::max<int>(box.y1, q.y + q.h);
        for (int j = 0; j < q.h; ++j)
            for (int i = 0; i < q.w; ++i) {
                const int x = q.x + i, y = q.y + j;
                if (x < 0 || y < 0 || x >= pic.w || y >= pic.h)
                    continue;
                int cover = 255;
                if (q.u != PerfHudQuad::kSolid) {
                    const uint32_t u = q.u + uint32_t(i), v = q.v + uint32_t(j);
                    cover = u < atlas.width && v < atlas.height ? atlas.coverage[v * atlas.width + u] : 0;
                }
                const int a = q.a * cover; // 0..65025
                uint8_t* p = pic.at(x, y);
                const uint8_t c[3] = {q.r, q.g, q.b};
                for (int k = 0; k < 3; ++k)
                    p[k] = uint8_t((c[k] * a + p[k] * (65025 - a) + 32512) / 65025);
            }
    }
    return box;
}

const char* kCorners[] = {"tl", "tr", "bl", "br"};
int g_failed = 0;

// One file: `level` at w x h in `corner` over picture `scene`, its part of the picture (`whole`: all of it), with
// the notice and the settings panel over it when asked for.
void shot(const std::string& dir, PerfHudLevel level, uint32_t w, uint32_t h, int kind, PerfHudCorner corner,
          int scene, bool whole, bool notice = false, uint32_t transparency = 10) {
    PerfHud hud;
    run(hud, kind, w, h);
    Picture pic{int(w), int(h)};
    fill(pic, scene);
    const auto quads = hud.build(level, w, h, corner, transparency);
    Box box = draw(pic, quads, hud.atlas());
    std::string name = std::string(perf_hud_level_name(level)) + "-" + std::to_string(w) + "x" + std::to_string(h) +
                       "-" + hud_fixture::kKinds[kind];
    if (corner != PerfHudCorner::TopLeft)
        name += std::string("-") + kCorners[int(corner)];
    if (scene)
        name += scene == 1 ? "-white" : "-black";
    if (transparency != 10)
        name += "-t" + std::to_string(transparency);
    if (notice) {
        PerfHud other;
        const auto q = other.notice("Building shaders: 3 in progress, 128 done", w, h, corner,
                                    hud.notice_offset(corner, h));
        const Box nb = draw(pic, q, other.atlas());
        box.x0 = std::min(box.x0, nb.x0), box.y0 = std::min(box.y0, nb.y0);
        box.x1 = std::max(box.x1, nb.x1), box.y1 = std::max(box.y1, nb.y1);
        box.outside += nb.outside;
        name += "-notice";
    }
    if (quads.empty()) {
        std::printf("%-44s nothing drawn\n", name.c_str());
        return;
    }
    if (box.outside) {
        std::printf("%-44s %d quads reach past the picture\n", name.c_str(), box.outside);
        ++g_failed;
    }
    const int m = 28;
    const int x0 = whole ? 0 : std::max(0, box.x0 - m), y0 = whole ? 0 : std::max(0, box.y0 - m);
    const int cw = whole ? int(w) : box.x1 - box.x0 + 2 * m, ch = whole ? int(h) : box.y1 - box.y0 + 2 * m;
    write_png(dir + "/" + name + (whole ? "-whole" : "") + ".png", pic, x0, y0, cw, ch);
    std::printf("%-44s %zu quads, %d,%d %dx%d\n", name.c_str(), quads.size(), box.x0, box.y0, box.x1 - box.x0,
                box.y1 - box.y0);
    if (level == PerfHudLevel::Bar && !whole && w > 2000) // a wide bar in three parts, each at its own pixels
        for (int part = 0; part < 3; ++part)
            write_png(dir + "/" + name + "-part" + std::to_string(part + 1) + ".png", pic, int(w) * part / 3, 0,
                      int(w) / 3, ch);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s OUT_DIR\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const std::pair<uint32_t, uint32_t> sizes[] = {{1280, 720}, {1920, 1080}, {2560, 1440}, {3440, 1440}, {3840, 2160}};
    using L = PerfHudLevel;
    using C = PerfHudCorner;
    for (L level : {L::Fps, L::Bar, L::Frame, L::Full})
        for (auto [w, h] : sizes)
            for (int kind = 0; kind < 2; ++kind)
                shot(dir, level, w, h, kind, C::TopLeft, 0, false);
    // The run in trouble, the other pictures under it, the corners, the notice, and whole pictures.
    for (L level : {L::Bar, L::Frame, L::Full})
        shot(dir, level, 1920, 1080, 2, C::TopLeft, 0, false);
    for (L level : {L::Fps, L::Bar, L::Frame, L::Full}) {
        shot(dir, level, 1920, 1080, 1, C::TopLeft, 1, false);
        shot(dir, level, 1920, 1080, 1, C::TopLeft, 2, false);
        shot(dir, level, 1920, 1080, 1, C::TopLeft, 0, false, false, 60);
        shot(dir, level, 1920, 1080, 0, C::TopLeft, 0, true);
        shot(dir, level, 3440, 1440, 0, C::TopLeft, 0, true);
        shot(dir, level, 1920, 1080, 0, C::TopLeft, 0, false, true);
        shot(dir, level, 1920, 1080, 0, C::BottomRight, 0, true, true);
    }
    shot(dir, L::Full, 1920, 1080, 1, C::TopRight, 0, true);
    shot(dir, L::Full, 1280, 720, 1, C::BottomRight, 0, true);
    shot(dir, L::Bar, 1280, 720, 0, C::TopRight, 0, true, true);
    return g_failed ? 1 : 0;
}
