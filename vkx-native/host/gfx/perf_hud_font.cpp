#include "perf_hud_font.h"

#include <cstddef>

namespace host::gfx {
namespace {

// tools/make_perf_hud_font.py's output. The glyphs are renderings of Inter: Copyright (c) 2016 The Inter Project
// Authors (https://github.com/rsms/inter), SIL Open Font License 1.1, which permits embedding and redistribution.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
constexpr uint8_t kFile[] = {
#embed "perf_hud_font.bin"
};
#pragma clang diagnostic pop

// The symbols beyond ASCII, in their slots after it (HudAtlas::kSlots).
constexpr uint32_t kSymbols[] = {0x00d7, 0x00b7, 0x00b5, 0x00b0, 0x2013}; // x-times, middle dot, micro, degree, dash

constexpr int slot_of(uint32_t code_point) {
    if (code_point < 128)
        return int(code_point);
    for (uint32_t i = 0; i < sizeof kSymbols / sizeof kSymbols[0]; ++i)
        if (kSymbols[i] == code_point)
            return int(128 + i);
    return -1;
}

// Little-endian fields of the file.
constexpr uint32_t u16(size_t at) {
    return uint32_t(kFile[at]) | uint32_t(kFile[at + 1]) << 8;
}
constexpr uint32_t u32(size_t at) {
    return u16(at) | u16(at + 2) << 16;
}
constexpr size_t kHeader = 12, kScaleRecord = 24, kGlyphRecord = 16, kMaxScales = 4;

// The embedded file is checked when this is compiled, so reading it has no way to fail when the host runs: every
// table inside the file, every glyph of a known style and code point and inside its atlas.
constexpr bool file_is_sound() {
    if (sizeof kFile < kHeader || kFile[0] != 'P' || kFile[1] != 'H' || kFile[2] != 'U' || kFile[3] != 'D' ||
        u32(4) != 1)
        return false;
    const uint32_t scales = u32(8);
    if (scales == 0 || scales > kMaxScales || sizeof kFile < kHeader + kScaleRecord * scales)
        return false;
    for (uint32_t s = 0; s < scales; ++s) {
        const size_t rec = kHeader + kScaleRecord * s;
        const uint32_t width = u32(rec + 4), height = u32(rec + 8), atlas_at = u32(rec + 12), glyph_at = u32(rec + 16),
                       glyphs = u32(rec + 20);
        if (uint64_t(atlas_at) + uint64_t(width) * height > sizeof kFile ||
            uint64_t(glyph_at) + kGlyphRecord * uint64_t(glyphs) > sizeof kFile || width > 0xffff || height > 0xffff)
            return false;
        for (uint32_t i = 0; i < glyphs; ++i) {
            const size_t g = glyph_at + kGlyphRecord * size_t(i);
            if (kFile[g] >= kHudFonts || slot_of(u16(g + 6)) < 0 || u16(g + 8) + kFile[g + 1] > width ||
                u16(g + 10) + kFile[g + 2] > height)
                return false;
        }
    }
    return true;
}
static_assert(file_is_sound(), "perf_hud_font.bin is not a HUD font: regenerate it with tools/make_perf_hud_font.py");

} // namespace

struct HudFontFile {
    HudAtlas atlas[kMaxScales];
    uint32_t count = u32(8);

    HudFontFile() {
        for (uint32_t s = 0; s < count; ++s) {
            const size_t rec = kHeader + kScaleRecord * s;
            HudAtlas& a = atlas[s];
            a.scale_milli = u32(rec);
            a.width = u32(rec + 4);
            a.height = u32(rec + 8);
            a.coverage = kFile + u32(rec + 12);
            const uint32_t glyph_at = u32(rec + 16), glyphs = u32(rec + 20);
            for (uint32_t i = 0; i < glyphs; ++i) {
                const size_t g = glyph_at + kGlyphRecord * size_t(i);
                HudGlyph& out = a.glyphs_[kFile[g]][slot_of(u16(g + 6))];
                out.w = kFile[g + 1];
                out.h = kFile[g + 2];
                out.left = int8_t(kFile[g + 3]);
                out.top = int16_t(u16(g + 4));
                out.x = uint16_t(u16(g + 8));
                out.y = uint16_t(u16(g + 10));
                out.advance_64 = int32_t(u32(g + 12));
                out.present = true;
            }
        }
    }
};

namespace {
const HudFontFile& file() {
    static const HudFontFile f;
    return f;
}
} // namespace

const HudGlyph& HudAtlas::glyph(HudFont font, uint32_t code_point) const {
    const auto& row = glyphs_[size_t(font)];
    const int slot = slot_of(code_point);
    if (slot >= 0 && row[slot].present)
        return row[slot];
    return row['?'].present ? row['?'] : row[' '];
}

uint32_t hud_atlas_count() {
    return file().count;
}
const HudAtlas& hud_atlas(uint32_t index) {
    return file().atlas[index < file().count ? index : file().count - 1];
}
const HudAtlas& hud_atlas_for_rows(uint32_t rows) {
    const HudFontFile& f = file();
    uint32_t best = 0;
    // A scale fits when a 1080-row layout scaled by it is no taller than the picture (with the rounding a 1440-row
    // picture needs for 4/3).
    for (uint32_t s = 1; s < f.count; ++s)
        if (uint64_t(rows) * 1000 + 999 >= uint64_t(f.atlas[s].scale_milli) * 1080)
            best = s;
    return f.atlas[best];
}

} // namespace host::gfx
