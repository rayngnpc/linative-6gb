// The performance HUD's layouts (host/gfx/perf_hud.h), without a device: the levels and the order F9 steps them in,
// the bar across the top, and that every level at every picture size draws inside the picture, inside its own bounds,
// and with no word over another.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "gfx/perf_hud.h"
#include "perf_hud_fixture.h"

using namespace host::gfx;

namespace {
int failures = 0;
uint64_t pictures = 0, quads_seen = 0, glyphs_seen = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

constexpr PerfHudLevel kShown[] = {PerfHudLevel::Fps, PerfHudLevel::Bar, PerfHudLevel::Frame, PerfHudLevel::Full};
constexpr PerfHudCorner kCorners[] = {PerfHudCorner::TopLeft, PerfHudCorner::TopRight, PerfHudCorner::BottomLeft,
                                      PerfHudCorner::BottomRight};
constexpr std::pair<uint32_t, uint32_t> kSizes[] = {{1280, 720},  {1280, 800},  {1920, 1080}, {2560, 1080},
                                                    {2560, 1440}, {3440, 1440}, {3840, 2160}, {5120, 2160}};

// A quad of type: a glyph's, and not a part of one of the atlas's shapes (the masks of rounded corners).
bool is_type(const PerfHudQuad& q, const HudAtlas& atlas) {
    if (q.u == PerfHudQuad::kSolid)
        return false;
    for (char c : {'a', 'b', 'c', 'd', 'e', 'B', 'C', 'D', 'E'}) {
        const HudGlyph& g = atlas.glyph(HudFont::Shape, uint32_t(c));
        if (g.present && q.u >= g.x && q.u < g.x + g.w && q.v >= g.y && q.v < g.y + g.h)
            return false;
    }
    return true;
}

// What must hold of any picture of the HUD: `quads` inside a width x height picture and inside `bounds`, its glyphs
// inside the atlas, and no glyph over another by more than the pixel neighbours in a word may share.
void check_picture(std::span<const PerfHudQuad> quads, const HudAtlas& atlas, uint32_t width, uint32_t height,
                   const PerfHud::Bounds& bounds, const std::string& name) {
    check(bounds.x >= 0 && bounds.y >= 0 && bounds.x + bounds.w <= int(width) && bounds.y + bounds.h <= int(height),
          name + ": bounds inside the picture");
    int outside = 0, out_of_bounds = 0, out_of_atlas = 0, over = 0;
    std::vector<const PerfHudQuad*> type;
    ++pictures;
    quads_seen += quads.size();
    for (const PerfHudQuad& q : quads) {
        outside += q.x < 0 || q.y < 0 || q.x + q.w > int(width) || q.y + q.h > int(height);
        out_of_bounds += q.x < bounds.x || q.y < bounds.y || q.x + q.w > bounds.x + bounds.w ||
                         q.y + q.h > bounds.y + bounds.h;
        if (q.u != PerfHudQuad::kSolid)
            out_of_atlas += q.u + q.w > atlas.width || q.v + q.h > atlas.height;
        if (is_type(q, atlas))
            type.push_back(&q);
    }
    glyphs_seen += type.size();
    const int slack = int(atlas.scale_milli >= 2000 ? 2 : 1);
    std::string first;
    for (size_t i = 0; i < type.size(); ++i)
        for (size_t j = i + 1; j < type.size(); ++j) {
            const PerfHudQuad &a = *type[i], &b = *type[j];
            const int w = std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x),
                      h = std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y);
            if (w > slack && h > slack) {
                if (!over++) {
                    char buf[96];
                    std::snprintf(buf, sizeof buf, " (first at %d,%d %ux%u and %d,%d %ux%u)", a.x, a.y, a.w, a.h, b.x,
                                  b.y, b.w, b.h);
                    first = buf;
                }
            }
        }
    check(!outside, name + ": " + std::to_string(outside) + " quads reach past the picture");
    check(!out_of_bounds, name + ": " + std::to_string(out_of_bounds) + " quads reach past bounds()");
    check(!out_of_atlas, name + ": " + std::to_string(out_of_atlas) + " glyphs reach past the atlas");
    check(!over, name + ": " + std::to_string(over) + " glyphs over one another" + first);
}

std::string name_of(PerfHudLevel level, uint32_t w, uint32_t h, int kind, PerfHudCorner corner) {
    return std::string(perf_hud_level_name(level)) + " " + std::to_string(w) + "x" + std::to_string(h) + " " +
           (kind < 0 ? "empty" : hud_fixture::kKinds[kind]) + " corner " + std::to_string(int(corner));
}

// The x of the bar's rules (the hairlines between its items): where its items are.
std::vector<int> rules(std::span<const PerfHudQuad> quads) {
    std::vector<int> xs;
    for (const PerfHudQuad& q : quads)
        if (q.u == PerfHudQuad::kSolid && q.w == 1 && q.h > 4 && q.r == 255 && q.a < 255)
            xs.push_back(q.x);
    return xs;
}

int count_items(const std::string& items) {
    int n = 0;
    for (std::string_view names : {"FPS ", "FRAME ", "1% LOW ", "GRAPH ", "GPU ", "GAME ", "RENDER ", "VRAM ", "RAM ",
                                   "UPSCALER ", "FRAME GEN ", "OUTPUT ", "CARD ", "DRAWS ", "SHADERS ", "DISK "})
        n += items.find(names) != std::string::npos;
    return n;
}

} // namespace

int main() {
    // The levels: the ABI's numbers (vkx.h VKX_HUD_*), their names, and F9's order.
    check(uint8_t(PerfHudLevel::Off) == 0 && uint8_t(PerfHudLevel::Fps) == 1 && uint8_t(PerfHudLevel::Frame) == 2 &&
              uint8_t(PerfHudLevel::Full) == 3 && uint8_t(PerfHudLevel::Bar) == 4,
          "the levels keep their numbers; the bar is 4");
    for (PerfHudLevel level : kShown)
        check(perf_hud_level(perf_hud_level_name(level)) == level, "a level's name gives the level back");
    check(perf_hud_level("bar") == PerfHudLevel::Bar && std::string_view(perf_hud_level_name(PerfHudLevel::Bar)) == "bar",
          "the bar's name");
    check(perf_hud_level("off") == PerfHudLevel::Off && perf_hud_level("loud") == PerfHudLevel::Off &&
              perf_hud_level("") == PerfHudLevel::Off,
          "off, and an unknown name, is Off");
    {
        const PerfHudLevel order[] = {PerfHudLevel::Off, PerfHudLevel::Bar, PerfHudLevel::Fps, PerfHudLevel::Frame,
                                      PerfHudLevel::Full, PerfHudLevel::Off};
        for (int i = 0; i + 1 < 6; ++i)
            check(next_perf_hud_level(order[i]) == order[i + 1], "F9: off, bar, fps, frame, full, off");
        check(next_perf_hud_level(PerfHudLevel(200)) == PerfHudLevel::Off, "a level out of range steps to Off");
    }

    // Every level, at every size, with every set of numbers, in every corner: drawn, inside the picture and its own
    // bounds, no word over another. Without any numbers yet (the first present) as well.
    for (auto [w, h] : kSizes)
        for (int kind = -1; kind < hud_fixture::kKindCount; ++kind) {
            PerfHud hud;
            if (kind < 0)
                hud.frame(1, {});
            else
                hud_fixture::run(hud, kind, w, h);
            for (PerfHudLevel level : kShown)
                for (PerfHudCorner corner : kCorners) {
                    const std::string name = name_of(level, w, h, kind, corner);
                    const auto quads = hud.build(level, w, h, corner);
                    check(!quads.empty(), name + ": drawn");
                    check(quads.size() <= 4096, name + ": at most 4096 quads");
                    if (quads.empty())
                        continue;
                    check_picture(quads, hud.atlas(), w, h, hud.bounds(), name);
                    const PerfHud::Bounds b = hud.bounds();
                    if (level == PerfHudLevel::Bar) {
                        check(b.x == 0 && b.y == 0 && b.w == int(w), name + ": the bar spans the top");
                        check(b.h * 20 <= int(h), name + ": the bar is a thin strip");
                    } else {
                        const bool right = corner == PerfHudCorner::TopRight || corner == PerfHudCorner::BottomRight,
                                   bottom = corner == PerfHudCorner::BottomLeft || corner == PerfHudCorner::BottomRight;
                        check((right ? b.x + b.w > int(w) / 2 : b.x < int(w) / 2) &&
                                  (bottom ? b.y + b.h > int(h) / 2 : b.y < int(h) / 2),
                              name + ": the panel is in its corner");
                        const int mx = right ? int(w) - b.x - b.w : b.x, my = bottom ? int(h) - b.y - b.h : b.y;
                        check(mx > 0 && mx == my, name + ": the same margin from both edges of its corner");
                    }
                    // The compile notice clears the HUD (the full level names the compiles itself).
                    if (level != PerfHudLevel::Full) {
                        PerfHud other;
                        const auto note = other.notice("Building shaders: 3 in progress, 128 done", w, h, corner,
                                                       hud.notice_offset(corner, h));
                        check(!note.empty(), name + ": the notice is drawn beside it");
                        for (const PerfHudQuad& q : note) {
                            check(q.x >= 0 && q.y >= 0 && q.x + q.w <= int(w) && q.y + q.h <= int(h),
                                  name + ": the notice inside the picture");
                            if (!(q.x >= b.x + b.w || q.x + q.w <= b.x || q.y >= b.y + b.h || q.y + q.h <= b.y)) {
                                check(false, name + ": the notice is over the HUD");
                                break;
                            }
                        }
                    }
                }
        }

    // The bar.
    {
        PerfHud hud;
        hud_fixture::run(hud, 1, 1920, 1080);
        const auto top_left = hud.build(PerfHudLevel::Bar, 1920, 1080, PerfHudCorner::TopLeft);
        const std::vector<PerfHudQuad> first(top_left.begin(), top_left.end());
        check(hud.bar_items().rfind("FPS RENDERED FRAME 1% LOW ", 0) == 0,
              "the bar starts with the frame rate, the rendered rate under frame generation, time and 1% low");
        check(hud.bar_items().find("GRAPH ") != std::string::npos && hud.bar_items().find("VRAM ") != std::string::npos &&
                  hud.bar_items().find("GPU ") != std::string::npos,
              "the bar at 1080p has the graph, card memory and the GPU's time");
        check(hud.footer().empty() && hud.card_row().empty(), "the bar has no footer or GPU row");
        check(hud.background().fill == 1 && hud.background().outline == 1 && hud.background().line == 0,
              "the bar's background is one strip and a hairline, with no coloured line");
        const auto bottom_right = hud.build(PerfHudLevel::Bar, 1920, 1080, PerfHudCorner::BottomRight);
        bool same = bottom_right.size() == first.size();
        for (size_t i = 0; same && i < first.size(); ++i)
            same = first[i].x == bottom_right[i].x && first[i].y == bottom_right[i].y;
        check(same, "the bar ignores the corner");
        check(hud.notice_offset(PerfHudCorner::BottomLeft, 1080) == 0 && hud.notice_offset(PerfHudCorner::TopLeft, 1080) > 0,
              "the notice moves down under the bar, and not at the bottom");
        const int items_1080 = count_items(hud.bar_items());

        // Narrower pictures hold fewer items, wider ones more; the frame rate is always there.
        PerfHud narrow, wide, tiny;
        hud_fixture::run(narrow, 1, 1280, 720);
        hud_fixture::run(wide, 1, 3440, 1440);
        hud_fixture::run(tiny, 1, 640, 480);
        narrow.build(PerfHudLevel::Bar, 1280, 720);
        wide.build(PerfHudLevel::Bar, 3440, 1440);
        const auto tiny_quads = tiny.build(PerfHudLevel::Bar, 640, 480);
        check(count_items(narrow.bar_items()) < items_1080 && items_1080 <= count_items(wide.bar_items()),
              "the bar holds what its width has room for");
        check(count_items(wide.bar_items()) >= 12, "an ultrawide bar holds the display, renderer and storage figures");
        check(narrow.bar_items().rfind("FPS RENDERED FRAME 1% LOW ", 0) == 0,
              "a 720p bar keeps the frame rate, the rendered rate, time and 1% low");
        PerfHud no_fg;
        hud_fixture::run(no_fg, 2, 1920, 1080);
        no_fg.build(PerfHudLevel::Bar, 1920, 1080);
        check(no_fg.bar_items().rfind("FPS FRAME 1% LOW ", 0) == 0, "without frame generation the bar has no rendered rate");
        check(!tiny_quads.empty() && tiny.bar_items().rfind("FPS ", 0) == 0, "a 640 pixel bar still has the frame rate");
        check_picture(tiny_quads, tiny.atlas(), 640, 480, tiny.bounds(), "bar 640x480");
        check(tiny.build(PerfHudLevel::Bar, 200, 100).empty() && tiny.bounds().w == 0,
              "a picture too small for the bar draws nothing");

        // The items stay where they are as the numbers change: a two-figure rate and a three-figure one.
        PerfHud slow, fast;
        PerfHudStats st = hud_fixture::numbers(0, 1920, 1080);
        st.presented = 1, st.frame_gen = 1;
        uint64_t now = 1'000'000'000ull;
        for (int i = 0; i < 400; ++i, now += 20'000'000ull) // 50 a second
            slow.frame(now, st);
        now = 1'000'000'000ull;
        for (int i = 0; i < 2000; ++i, now += 4'000'000ull) // 250 a second
            fast.frame(now, st);
        const auto slow_quads = slow.build(PerfHudLevel::Bar, 1920, 1080);
        const std::vector<int> slow_rules = rules(slow_quads);
        const auto fast_quads = fast.build(PerfHudLevel::Bar, 1920, 1080);
        check(slow.shown().fps < 99 && fast.shown().fps > 100, "a two-figure and a three-figure frame rate");
        check(slow_rules.size() >= 4 && slow_rules == rules(fast_quads), "the bar's items do not move with the numbers");
    }

    // The full level where the picture is too short for one column: it flows into a second, and still fits.
    {
        PerfHud tall, small;
        hud_fixture::run(tall, 1, 1920, 1080);
        hud_fixture::run(small, 1, 1280, 720);
        check(!tall.build(PerfHudLevel::Full, 1920, 1080).empty() && !small.build(PerfHudLevel::Full, 1280, 720).empty(),
              "the full level with every section fits 1080p and 720p");
        check(small.bounds().w > tall.bounds().w * 3 / 2 && small.bounds().h < tall.bounds().h,
              "at 720p the full level is wider and shorter: two columns");
        check(tall.bounds().h <= 1080 - 2 * tall.bounds().y, "at 1080p it is one column inside its margins");
        check(tall.footer() == "V1.7.5" && tall.card_row() == "RTX 5090 \xc2\xb7 Driver 620.73.04",
              "the full level's footer and GPU row");
        check(small.build(PerfHudLevel::Full, 400, 300).empty() && small.bounds().w == 0 &&
                  small.notice_offset(PerfHudCorner::TopLeft, 300) == 0,
              "a picture too small for the full level draws nothing, and the notice stays in its corner");
        // The smaller panels are no wider than they need to be, and grow with the level.
        const int full_h = tall.bounds().h;
        tall.build(PerfHudLevel::Frame, 1920, 1080);
        const PerfHud::Bounds frame = tall.bounds();
        tall.build(PerfHudLevel::Fps, 1920, 1080);
        const PerfHud::Bounds fps = tall.bounds();
        check(fps.h < frame.h && frame.h < full_h && fps.w <= frame.w, "each level is larger than the one before");
        check(fps.w <= 440 && fps.h <= 80, "the frame rate's panel stays small, with the rendered rate beside it");
        PerfHud no_fg;
        hud_fixture::run(no_fg, 2, 1920, 1080);
        no_fg.build(PerfHudLevel::Fps, 1920, 1080);
        check(no_fg.bounds().w <= 340 && no_fg.bounds().w < fps.w,
              "without frame generation the frame rate's panel has no rendered tile");
        check(tall.build(PerfHudLevel::Off, 1920, 1080).empty() && tall.bounds().w == 0, "off draws nothing");
    }

    // The transparency setting is the background's alone, also on a layout kept from the last refresh.
    {
        PerfHud hud;
        hud_fixture::run(hud, 1, 1920, 1080);
        for (PerfHudLevel level : kShown) {
            const std::string name = perf_hud_level_name(level);
            auto quads = hud.build(level, 1920, 1080);
            const PerfHud::Background bg = hud.background();
            const size_t edge = bg.fill + bg.outline, content = edge + bg.line;
            check(bg.fill >= 1 && bg.line == 0 && quads.size() > content, name + ": a background under the figures, no coloured line");
            if (quads.size() <= content)
                continue;
            bool defaults = true;
            for (size_t i = 0; i < content; ++i)
                defaults &= quads[i].a == (i < bg.fill ? 230 : i < edge ? 30 : 255);
            check(defaults, name + ": the default background is 90% opaque with a faint edge and its line whole");
            std::vector<uint8_t> rest;
            for (size_t i = content; i < quads.size(); ++i)
                rest.push_back(quads[i].a);
            for (auto [percent, alpha] : {std::pair{0, 255}, {50, 128}, {100, 0}, {10, 230}}) {
                quads = hud.build(level, 1920, 1080, PerfHudCorner::TopLeft, uint32_t(percent));
                bool ok = quads.size() == content + rest.size();
                for (size_t i = 0; ok && i < bg.fill; ++i)
                    ok = quads[i].a == alpha;
                for (size_t i = bg.fill; ok && i < content; ++i)
                    ok = percent == 100 ? quads[i].a == 0 : quads[i].a > 0;
                for (size_t i = content; ok && i < quads.size(); ++i)
                    ok = quads[i].a == rest[i - content];
                check(ok, name + ": only the background follows the transparency setting");
            }
        }
    }

    // The other pictures a PerfHud makes: the notice alone, a titled panel, the host's menu.
    for (auto [w, h] : kSizes) {
        PerfHud hud;
        const std::string size = std::to_string(w) + "x" + std::to_string(h);
        for (PerfHudCorner corner : kCorners) {
            const auto note = hud.notice("Building shaders: 12 in progress, 3456 done", w, h, corner);
            check(!note.empty(), "notice " + size + ": drawn");
            for (const PerfHudQuad& q : note)
                check(q.x >= 0 && q.y >= 0 && q.x + q.w <= int(w) && q.y + q.h <= int(h), "notice " + size + ": inside");
        }
        const HudRow rows[] = {{"Performance overlay", "Top bar", 1}, {"Overlay corner", "Top left", 0},
                               {"Changes apply now", "", 2},          {"Frame generation", "Paused", 3}};
        const auto panel = hud.panel("SETTINGS", rows, w, h, PerfHudCorner::TopLeft, true);
        check(!panel.empty(), "panel " + size + ": drawn");
        for (const PerfHudQuad& q : panel)
            check(q.x >= 0 && q.y >= 0 && q.x + q.w <= int(w) && q.y + q.h <= int(h), "panel " + size + ": inside");
    }

    // The settings menu's page strip: the current tab on the chosen fill (26, 76, 122), the others without one. The
    // fill moves with the page, the width stays, the strip stays inside the panel and the picture, and a panel
    // without a strip keeps its look.
    {
        const std::vector<std::string> tabs{"Upscaling", "Frame generation", "Display", "Game settings", "Performance",
                                            "Cheats"};
        const HudRow rows[] = {{"Upscaler", "DLSS", 1}, {"Render scale", "Quality", 0}};
        auto fills = [](std::span<const PerfHudQuad> q) {
            std::vector<int> xs;
            for (const PerfHudQuad& p : q)
                if (p.r == 26 && p.g == 76 && p.b == 122)
                    xs.push_back(p.x);
            return xs;
        };
        for (auto [w, h] : {std::pair<uint32_t, uint32_t>{1280, 720}, {1920, 1080}, {3440, 1440}}) {
            const std::string size = std::to_string(w) + "x" + std::to_string(h);
            PerfHud hud;
            int width = -1, last_x = -1;
            for (int page = 0; page < int(tabs.size()); ++page) {
                const auto q = hud.panel("SETTINGS", rows, w, h, PerfHudCorner::TopLeft, true, tabs, page);
                check(!q.empty(), "strip " + size + ": drawn");
                int x0 = 1 << 30, x1 = 0;
                for (const PerfHudQuad& p : q) {
                    x0 = std::min(x0, int(p.x));
                    x1 = std::max(x1, p.x + p.w);
                    check(p.x >= 0 && p.y >= 0 && p.x + p.w <= int(w) && p.y + p.h <= int(h), "strip " + size + ": inside");
                }
                check(width < 0 || x1 - x0 == width, "strip " + size + ": the width stays with the page");
                width = x1 - x0;
                const auto f = fills(q);
                check(!f.empty(), "strip " + size + ": the current tab is filled");
                const int at = f.empty() ? -1 : *std::min_element(f.begin(), f.end());
                check(at > last_x, "strip " + size + ": the fill moves with the page");
                last_x = at;
            }
            PerfHud plain_hud, no_tabs_hud;
            const auto plain = plain_hud.panel("SETTINGS", rows, w, h, PerfHudCorner::TopLeft, true);
            const auto none = no_tabs_hud.panel("SETTINGS", rows, w, h, PerfHudCorner::TopLeft, true, {}, -1);
            check(fills(plain).empty(), "plain " + size + ": no fill");
            check(plain.size() == none.size() &&
                      std::equal(plain.begin(), plain.end(), none.begin(), [](const PerfHudQuad& a, const PerfHudQuad& b) {
                          return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h && a.r == b.r;
                      }),
                  "plain " + size + ": a panel without a strip is unchanged");
        }
    }

    if (failures) {
        std::fprintf(stderr, "perf_hud_test: %d failed\n", failures);
        return 1;
    }
    std::printf("perf_hud_test: ok (%llu pictures, %llu quads, %llu glyphs)\n", (unsigned long long)pictures,
                (unsigned long long)quads_seen, (unsigned long long)glyphs_seen);
    return 0;
}
