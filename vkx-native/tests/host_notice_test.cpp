// The host's line over the game (abi/host_notice.h, vkx_notice_show): its duration, its replacement, its length limit,
// and its place across from the overlay's corner, clear of the compile notice. PerfHud lays the panels out; no device.
#include "host_notice.h"

#include <algorithm>
#include <cstdio>
#include <span>
#include <string>

static int failed = 0;
static void check(const char* name, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    failed += ok ? 0 : 1;
}

namespace {

struct Box {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

// The rectangle that all quads of a panel cover.
Box bounds(std::span<const host::gfx::PerfHudQuad> quads) {
    Box b{1 << 30, 1 << 30, -(1 << 30), -(1 << 30)};
    for (const auto& q : quads) {
        b.x0 = std::min(b.x0, int(q.x));
        b.y0 = std::min(b.y0, int(q.y));
        b.x1 = std::max(b.x1, int(q.x) + int(q.w));
        b.y1 = std::max(b.y1, int(q.y) + int(q.h));
    }
    return b;
}

bool apart(Box a, Box b) { return a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0; }

} // namespace

int main() {
    constexpr uint64_t kMs = 1'000'000ull; // nanoseconds per millisecond
    vkx::HostNotice n;
    check("nothing_at_first", !n.showing(0));
    n.show("Point 3 saved", 2000, 10 * kMs);
    check("shown_during_its_time", n.showing(10 * kMs) && n.showing(2009 * kMs) && n.text == "Point 3 saved");
    check("gone_after_its_time", !n.showing(2010 * kMs));
    n.show("two\nlines\n\n", 1000, 0);
    check("trailing_breaks_trimmed", n.text == "two\nlines");
    n.show("\n\n", 1000, 0);
    check("only_breaks_shows_nothing", !n.showing(1));
    n.show("Point 3 removed", 500, 100 * kMs);
    check("a_new_line_replaces_the_old", n.text == "Point 3 removed" && !n.showing(600 * kMs));
    n.show("", 500, 100 * kMs);
    check("an_empty_line_takes_it_away", !n.showing(100 * kMs));
    n.show("x", 0, 100 * kMs);
    check("zero_ms_takes_it_away", !n.showing(100 * kMs));
    n.show(nullptr, 500, 100 * kMs);
    check("no_line_takes_it_away", !n.showing(100 * kMs));

    // A long line is cut at the limit, and never inside a character (each "\xc3\xa9" is two bytes).
    std::string long_line;
    for (size_t i = 0; i < vkx::HostNotice::kMaxBytes; ++i)
        long_line += "\xc3\xa9";
    n.show(long_line.c_str(), 1000, 0);
    check("cut_at_the_limit", n.text.size() == vkx::HostNotice::kMaxBytes);
    n.show(("a" + long_line).c_str(), 1000, 0);
    check("cut_at_a_character_border",
          n.text.size() == vkx::HostNotice::kMaxBytes - 1 && (static_cast<unsigned char>(n.text.back()) & 0xC0) == 0x80);

    // At most kMaxLines lines are kept.
    std::string many;
    for (size_t i = 0; i < vkx::HostNotice::kMaxLines + 3; ++i)
        many += "line " + std::to_string(i) + "\n";
    n.show(many.c_str(), 1000, 0);
    check("lines_cut_at_the_limit", size_t(std::count(n.text.begin(), n.text.end(), '\n')) == vkx::HostNotice::kMaxLines - 1 &&
                                        n.text.ends_with("line 11"));

    // Twelve lines of 80 characters, as a script sends them, on a 1280x720 picture: inside it, clear of the compile
    // notice and of the full overlay in the overlay's corner, in every corner. Too large for a small picture.
    std::string block;
    for (size_t i = 0; i < vkx::HostNotice::kMaxLines; ++i)
        block += std::string(80, 'W') + (i + 1 < vkx::HostNotice::kMaxLines ? "\n" : "");
    using C = host::gfx::PerfHudCorner;
    bool all_apart = true, inside = true;
    for (C corner : {C::TopLeft, C::TopRight, C::BottomLeft, C::BottomRight}) {
        host::gfx::PerfHud compile, overlay, host_line;
        const auto a = bounds(compile.notice("Building shaders: 12 in progress, 340 done", 1280, 720, corner));
        const auto full = overlay.build(host::gfx::PerfHudLevel::Full, 1280, 720, corner);
        const auto q = host_line.notice(block, 1280, 720, vkx::host_notice_corner(corner));
        const Box b = bounds(q);
        inside = inside && !q.empty() && b.x0 >= 0 && b.y0 >= 0 && b.x1 <= 1280 && b.y1 <= 720;
        all_apart = all_apart && apart(a, b) && (full.empty() || apart(bounds(full), b));
    }
    check("several_lines_inside_1280x720", inside);
    check("clear_of_the_compile_notice_and_the_overlay", all_apart);
    // With the bar across the top, the lines at the top go under it (PerfHud::notice_offset).
    bool under_bar = true;
    for (C corner : {C::BottomLeft, C::BottomRight}) {
        host::gfx::PerfHud bar, host_line;
        const auto b = bar.build(host::gfx::PerfHudLevel::Bar, 1280, 720, corner);
        const C at = vkx::host_notice_corner(corner);
        const auto q = host_line.notice(block, 1280, 720, at, bar.notice_offset(at, 720));
        under_bar = under_bar && !q.empty() && (b.empty() || apart(bounds(b), bounds(q)));
    }
    check("clear_of_the_bar", under_bar);
    host::gfx::PerfHud small;
    check("not_drawn_on_a_too_small_picture", small.notice(block, 320, 240, C::BottomRight).empty());

    std::printf("%s: %d failed\n", failed ? "FAIL" : "PASS", failed);
    return failed ? 1 : 0;
}
