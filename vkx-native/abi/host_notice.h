// The host's lines over the game (vkx_notice_show, 0.52): the text, when it ends and the corner it is drawn in. The
// presenting thread draws it with PerfHud::notice, whatever the overlay's level. Header only, so the test needs no
// device.
#pragma once

#include "gfx/perf_hud.h"

#include <cstdint>
#include <string>

namespace vkx {

struct HostNotice {
    // The most lines kept (newline between them), and the most bytes of the text. Longer text is cut at a character
    // border. The panel holds a few short lines.
    static constexpr size_t kMaxLines = 12;
    static constexpr size_t kMaxBytes = 2048;

    std::string text;
    uint64_t until_ns = 0;

    // Show `line` from `now_ns` for `duration_ms`, in place of an earlier line. No line, an empty one or a duration of
    // 0 takes the line away.
    void show(const char* line, uint32_t duration_ms, uint64_t now_ns) {
        text.clear();
        until_ns = 0;
        if (!line || !line[0] || !duration_ms)
            return;
        size_t n = 0;
        while (n < kMaxBytes && line[n])
            ++n;
        // Cut before a continuation byte, so that no character is left half.
        if (line[n])
            while (n > 0 && (static_cast<unsigned char>(line[n]) & 0xC0) == 0x80)
                --n;
        text.assign(line, n);
        size_t newlines = 0;
        for (size_t i = 0; i < text.size(); ++i)
            if (text[i] == '\n' && ++newlines == kMaxLines) {
                text.resize(i);
                break;
            }
        // A trailing line break would draw an empty last row.
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r'))
            text.pop_back();
        if (text.empty())
            return;
        until_ns = now_ns + uint64_t(duration_ms) * 1'000'000ull;
    }

    bool showing(uint64_t now_ns) const { return !text.empty() && now_ns < until_ns; }
};

// The corner of the host's lines: the corner across from the overlay's (top and bottom, left and right swapped). The
// overlay and the compile notice are drawn in the overlay's corner, so the lines never cover them.
inline host::gfx::PerfHudCorner host_notice_corner(host::gfx::PerfHudCorner hud) {
    using C = host::gfx::PerfHudCorner;
    switch (hud) {
    case C::TopLeft:
        return C::BottomRight;
    case C::TopRight:
        return C::BottomLeft;
    case C::BottomLeft:
        return C::TopRight;
    case C::BottomRight:
        return C::TopLeft;
    }
    return C::BottomRight;
}

} // namespace vkx
