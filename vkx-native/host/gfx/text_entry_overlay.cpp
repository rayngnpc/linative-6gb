#include "text_entry_overlay.h"
#include "diag/diag.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

#include "vk_backend.h"

namespace host::gfx {
namespace {

constexpr uint8_t kFont[95][16] = {
#include "overlay_font.inc"
};
constexpr uint32_t kScale = 2, kCellW = 8 * kScale, kCellH = 16 * kScale, kPad = 24;
constexpr uint8_t kBox[4] = {24, 26, 32, 255}, kEdge[4] = {200, 200, 210, 255}, kInk[4] = {255, 255, 255, 255},
                  kDim[4] = {170, 172, 180, 255}, kPreedit[4] = {170, 220, 255, 255},
                  kPreeditClause[4] = {255, 220, 120, 255};

using Glyph = std::array<uint8_t, 16>;

void fill(DialogPixels& p, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, const uint8_t c[4]) {
    for (uint32_t y = y0; y < std::min(p.h, y0 + h); ++y)
        for (uint32_t x = x0; x < std::min(p.w, x0 + w); ++x)
            std::memcpy(&p.rgba[(size_t(y) * p.w + x) * 4], c, 4);
}

std::vector<uint32_t> decode_utf8(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const auto b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80) {
            out.push_back(b0);
            ++i;
        } else if ((b0 & 0xe0) == 0xc0 && i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xc0) == 0x80) {
            const uint32_t cp = ((uint32_t(b0 & 0x1f) << 6) | uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3f));
            out.push_back(cp >= 0x80 ? cp : 0xfffdu);
            i += 2;
        } else if ((b0 & 0xf0) == 0xe0 && i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xc0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 2]) & 0xc0) == 0x80) {
            const uint32_t cp =
                ((uint32_t(b0 & 0x0f) << 12) | (uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3f) << 6) |
                 uint32_t(static_cast<unsigned char>(s[i + 2]) & 0x3f));
            out.push_back(cp >= 0x800 ? cp : 0xfffdu);
            i += 3;
        } else if ((b0 & 0xf8) == 0xf0 && i + 3 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xc0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 2]) & 0xc0) == 0x80 &&
                   (static_cast<unsigned char>(s[i + 3]) & 0xc0) == 0x80) {
            const uint32_t cp =
                ((uint32_t(b0 & 0x07) << 18) | (uint32_t(static_cast<unsigned char>(s[i + 1]) & 0x3f) << 12) |
                 (uint32_t(static_cast<unsigned char>(s[i + 2]) & 0x3f) << 6) |
                 uint32_t(static_cast<unsigned char>(s[i + 3]) & 0x3f));
            out.push_back(cp >= 0x10000 && cp <= 0x10ffff ? cp : 0xfffdu);
            i += 4;
        } else {
            out.push_back(0xfffdu);
            ++i;
        }
    }
    return out;
}

Glyph ascii_glyph(char c) {
    Glyph g{};
    const auto u = static_cast<unsigned char>(c);
    const size_t idx = (u >= 32 && u < 127) ? size_t(u - 32) : size_t('?' - 32);
    std::memcpy(g.data(), kFont[idx], 16);
    return g;
}

enum class Diacritic : uint8_t {
    None,
    Grave,
    Acute,
    Circumflex,
    Tilde,
    Diaeresis,
    Ring,
    Cedilla,
    Slash,
    Caron,
    Macron,
    DotAbove,
    Ogonek,
    Breve,
    DoubleAcute,
};

// Compose a crisp 8x16 accented letter from the DejaVu Sans Mono ASCII base glyph plus a diacritic mark.
Glyph compose_accented(char base, Diacritic d) {
    Glyph g = ascii_glyph(base);
    // Dotless 'i'/'j' base for top accents so the diacritic does not collide with the dot.
    if ((base == 'i' || base == 'j') && d != Diacritic::None && d != Diacritic::Cedilla && d != Diacritic::Ogonek) {
        g[2] = 0;
        g[3] = 0;
    }
    const bool upper = (base >= 'A' && base <= 'Z');
    const bool has_top =
        (d != Diacritic::None && d != Diacritic::Cedilla && d != Diacritic::Slash && d != Diacritic::Ogonek);
    // Shift uppercase bases down 1 row (rows 3..12 -> 4..13) when adding an above-letter mark so rows 0..3 stay clear.
    if (upper && has_top) {
        for (int y = 14; y >= 1; --y)
            g[size_t(y)] = g[size_t(y - 1)];
        g[0] = 0;
    }
    const size_t top = upper ? 0 : 1; // lowercase letters start at row 5; uppercase shifted to row 4
    switch (d) {
    case Diacritic::Grave:
        g[top] |= 0x30;
        g[top + 1] |= 0x18;
        g[top + 2] |= 0x0c;
        break;
    case Diacritic::Acute:
        g[top] |= 0x0c;
        g[top + 1] |= 0x18;
        g[top + 2] |= 0x30;
        break;
    case Diacritic::Circumflex:
        g[top] |= 0x18;
        g[top + 1] |= 0x24;
        g[top + 2] |= 0x42;
        break;
    case Diacritic::Tilde:
        g[top + 1] |= 0x32;
        g[top + 2] |= 0x4c;
        break;
    case Diacritic::Diaeresis:
        g[top + 1] |= 0x66;
        g[top + 2] |= 0x66;
        break;
    case Diacritic::Ring:
        g[top] |= 0x18;
        g[top + 1] |= 0x24;
        g[top + 2] |= 0x18;
        break;
    case Diacritic::Caron:
        g[top] |= 0x42;
        g[top + 1] |= 0x24;
        g[top + 2] |= 0x18;
        break;
    case Diacritic::Macron:
        g[top + 1] |= 0x7e;
        break;
    case Diacritic::DotAbove:
        g[top + 1] |= 0x18;
        g[top + 2] |= 0x18;
        break;
    case Diacritic::Breve:
        g[top] |= 0x42;
        g[top + 1] |= 0x3c;
        break;
    case Diacritic::DoubleAcute:
        g[top] |= 0x24;
        g[top + 1] |= 0x48;
        g[top + 2] |= 0x90;
        break;
    case Diacritic::Cedilla:
        g[13] |= 0x18;
        g[14] |= 0x0c;
        g[15] |= 0x38;
        break;
    case Diacritic::Ogonek:
        g[13] |= 0x0c;
        g[14] |= 0x10;
        g[15] |= 0x1c;
        break;
    case Diacritic::Slash:
        // Diagonal stroke across O/o/L/l.
        g[4] |= 0x04;
        g[5] |= 0x08;
        g[6] |= 0x10;
        g[7] |= 0x10;
        g[8] |= 0x20;
        g[9] |= 0x20;
        g[10] |= 0x40;
        g[11] |= 0x40;
        break;
    case Diacritic::None:
        break;
    }
    return g;
}

// 3x5 micro hex digits (0..F) used inside a bordered 8x16 cell for arbitrary non-Latin scripts (e.g. CJK/Kana/Hangul)
// so every code point renders distinctly instead of collapsing into '?'.
constexpr uint8_t kHex3x5[16][5] = {
    {7, 5, 5, 5, 7}, // 0
    {2, 6, 2, 2, 7}, // 1
    {7, 1, 7, 4, 7}, // 2
    {7, 1, 7, 1, 7}, // 3
    {5, 5, 7, 1, 1}, // 4
    {7, 4, 7, 1, 7}, // 5
    {7, 4, 7, 5, 7}, // 6
    {7, 1, 1, 2, 2}, // 7
    {7, 5, 7, 5, 7}, // 8
    {7, 5, 7, 1, 7}, // 9
    {2, 5, 7, 5, 5}, // A
    {6, 5, 6, 5, 6}, // B
    {7, 4, 4, 4, 7}, // C
    {6, 5, 5, 5, 6}, // D
    {7, 4, 6, 4, 7}, // E
    {7, 4, 6, 4, 4}, // F
};

Glyph hex_box_glyph(uint32_t cp) {
    Glyph g{};
    const uint32_t d0 = (cp >> 12) & 0xfu;
    const uint32_t d1 = (cp >> 8) & 0xfu;
    const uint32_t d2 = (cp >> 4) & 0xfu;
    const uint32_t d3 = cp & 0xfu;
    // Top/bottom bar framing two rows of 2 hex digits (fits cleanly in 8x16 with 1px gap).
    g[1] = 0x7e;
    for (size_t r = 0; r < 5; ++r)
        g[3 + r] = uint8_t((kHex3x5[d0][r] << 4) | kHex3x5[d1][r]);
    for (size_t r = 0; r < 5; ++r)
        g[9 + r] = uint8_t((kHex3x5[d2][r] << 4) | kHex3x5[d3][r]);
    g[15] = 0x7e;
    return g;
}

Glyph glyph_for_codepoint(uint32_t cp) {
    if (cp >= 0x20 && cp < 0x7f)
        return ascii_glyph(char(cp));
    if (cp == 0x00a0) // NBSP
        return ascii_glyph(' ');

    // Latin-1 Supplement (U+00A1..U+00FF) & Latin Extended-A (U+0100..U+017F) decompositions.
    struct AccentEntry {
        uint32_t cp;
        char base;
        Diacritic d;
    };
    static constexpr AccentEntry kAccents[] = {
        {0x00c0, 'A', Diacritic::Grave},
        {0x00c1, 'A', Diacritic::Acute},
        {0x00c2, 'A', Diacritic::Circumflex},
        {0x00c3, 'A', Diacritic::Tilde},
        {0x00c4, 'A', Diacritic::Diaeresis},
        {0x00c5, 'A', Diacritic::Ring},
        {0x00c7, 'C', Diacritic::Cedilla},
        {0x00c8, 'E', Diacritic::Grave},
        {0x00c9, 'E', Diacritic::Acute},
        {0x00ca, 'E', Diacritic::Circumflex},
        {0x00cb, 'E', Diacritic::Diaeresis},
        {0x00cc, 'I', Diacritic::Grave},
        {0x00cd, 'I', Diacritic::Acute},
        {0x00ce, 'I', Diacritic::Circumflex},
        {0x00cf, 'I', Diacritic::Diaeresis},
        {0x00d1, 'N', Diacritic::Tilde},
        {0x00d2, 'O', Diacritic::Grave},
        {0x00d3, 'O', Diacritic::Acute},
        {0x00d4, 'O', Diacritic::Circumflex},
        {0x00d5, 'O', Diacritic::Tilde},
        {0x00d6, 'O', Diacritic::Diaeresis},
        {0x00d8, 'O', Diacritic::Slash},
        {0x00d9, 'U', Diacritic::Grave},
        {0x00da, 'U', Diacritic::Acute},
        {0x00db, 'U', Diacritic::Circumflex},
        {0x00dc, 'U', Diacritic::Diaeresis},
        {0x00dd, 'Y', Diacritic::Acute},
        {0x00e0, 'a', Diacritic::Grave},
        {0x00e1, 'a', Diacritic::Acute},
        {0x00e2, 'a', Diacritic::Circumflex},
        {0x00e3, 'a', Diacritic::Tilde},
        {0x00e4, 'a', Diacritic::Diaeresis},
        {0x00e5, 'a', Diacritic::Ring},
        {0x00e7, 'c', Diacritic::Cedilla},
        {0x00e8, 'e', Diacritic::Grave},
        {0x00e9, 'e', Diacritic::Acute},
        {0x00ea, 'e', Diacritic::Circumflex},
        {0x00eb, 'e', Diacritic::Diaeresis},
        {0x00ec, 'i', Diacritic::Grave},
        {0x00ed, 'i', Diacritic::Acute},
        {0x00ee, 'i', Diacritic::Circumflex},
        {0x00ef, 'i', Diacritic::Diaeresis},
        {0x00f1, 'n', Diacritic::Tilde},
        {0x00f2, 'o', Diacritic::Grave},
        {0x00f3, 'o', Diacritic::Acute},
        {0x00f4, 'o', Diacritic::Circumflex},
        {0x00f5, 'o', Diacritic::Tilde},
        {0x00f6, 'o', Diacritic::Diaeresis},
        {0x00f8, 'o', Diacritic::Slash},
        {0x00f9, 'u', Diacritic::Grave},
        {0x00fa, 'u', Diacritic::Acute},
        {0x00fb, 'u', Diacritic::Circumflex},
        {0x00fc, 'u', Diacritic::Diaeresis},
        {0x00fd, 'y', Diacritic::Acute},
        {0x00ff, 'y', Diacritic::Diaeresis},
        // Common Latin Extended-A European letters (Polish, Czech, Hungarian, Turkish, Baltic, Romanian).
        {0x0100, 'A', Diacritic::Macron},
        {0x0101, 'a', Diacritic::Macron},
        {0x0102, 'A', Diacritic::Breve},
        {0x0103, 'a', Diacritic::Breve},
        {0x0104, 'A', Diacritic::Ogonek},
        {0x0105, 'a', Diacritic::Ogonek},
        {0x0106, 'C', Diacritic::Acute},
        {0x0107, 'c', Diacritic::Acute},
        {0x010c, 'C', Diacritic::Caron},
        {0x010d, 'c', Diacritic::Caron},
        {0x010e, 'D', Diacritic::Caron},
        {0x010f, 'd', Diacritic::Caron},
        {0x0112, 'E', Diacritic::Macron},
        {0x0113, 'e', Diacritic::Macron},
        {0x0118, 'E', Diacritic::Ogonek},
        {0x0119, 'e', Diacritic::Ogonek},
        {0x011a, 'E', Diacritic::Caron},
        {0x011b, 'e', Diacritic::Caron},
        {0x011e, 'G', Diacritic::Breve},
        {0x011f, 'g', Diacritic::Breve},
        {0x012a, 'I', Diacritic::Macron},
        {0x012b, 'i', Diacritic::Macron},
        {0x0130, 'I', Diacritic::DotAbove},
        {0x0141, 'L', Diacritic::Slash},
        {0x0142, 'l', Diacritic::Slash},
        {0x0143, 'N', Diacritic::Acute},
        {0x0144, 'n', Diacritic::Acute},
        {0x0147, 'N', Diacritic::Caron},
        {0x0148, 'n', Diacritic::Caron},
        {0x014c, 'O', Diacritic::Macron},
        {0x014d, 'o', Diacritic::Macron},
        {0x0150, 'O', Diacritic::DoubleAcute},
        {0x0151, 'o', Diacritic::DoubleAcute},
        {0x0158, 'R', Diacritic::Caron},
        {0x0159, 'r', Diacritic::Caron},
        {0x015a, 'S', Diacritic::Acute},
        {0x015b, 's', Diacritic::Acute},
        {0x015e, 'S', Diacritic::Cedilla},
        {0x015f, 's', Diacritic::Cedilla},
        {0x0160, 'S', Diacritic::Caron},
        {0x0161, 's', Diacritic::Caron},
        {0x0162, 'T', Diacritic::Cedilla},
        {0x0163, 't', Diacritic::Cedilla},
        {0x0164, 'T', Diacritic::Caron},
        {0x0165, 't', Diacritic::Caron},
        {0x016a, 'U', Diacritic::Macron},
        {0x016b, 'u', Diacritic::Macron},
        {0x016e, 'U', Diacritic::Ring},
        {0x016f, 'u', Diacritic::Ring},
        {0x0170, 'U', Diacritic::DoubleAcute},
        {0x0171, 'u', Diacritic::DoubleAcute},
        {0x0178, 'Y', Diacritic::Diaeresis},
        {0x0179, 'Z', Diacritic::Acute},
        {0x017a, 'z', Diacritic::Acute},
        {0x017b, 'Z', Diacritic::DotAbove},
        {0x017c, 'z', Diacritic::DotAbove},
        {0x017d, 'Z', Diacritic::Caron},
        {0x017e, 'z', Diacritic::Caron},
    };
    for (const auto& e : kAccents)
        if (e.cp == cp)
            return compose_accented(e.base, e.d);

    // Special Latin-1 / European / punctuation / currency glyphs.
    switch (cp) {
    case 0x00a1: // ¡
        return {0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00, 0x00};
    case 0x00a3: // £
        return {0x00, 0x00, 0x00, 0x1c, 0x36, 0x30, 0x30, 0x7c, 0x30, 0x30, 0x30, 0x62, 0x7e, 0x00, 0x00, 0x00};
    case 0x00a5: // ¥
        return {0x00, 0x00, 0x00, 0x66, 0x66, 0x3c, 0x18, 0x7e, 0x18, 0x7e, 0x18, 0x18, 0x18, 0x00, 0x00, 0x00};
    case 0x00b0: // °
        return {0x00, 0x00, 0x00, 0x18, 0x24, 0x24, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    case 0x00bf: // ¿
        return {0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x60, 0x42, 0x66, 0x3c, 0x00, 0x00, 0x00};
    case 0x00c6: // Æ
        return {0x00, 0x00, 0x00, 0x1f, 0x38, 0x28, 0x68, 0x6e, 0x78, 0xc8, 0xc8, 0xc8, 0xcf, 0x00, 0x00, 0x00};
    case 0x00e6: // æ
        return {0x00, 0x00, 0x00, 0x00, 0x00, 0x76, 0x09, 0x39, 0x6f, 0x48, 0x48, 0x69, 0x36, 0x00, 0x00, 0x00};
    case 0x00df: // ß
        return {0x00, 0x00, 0x3c, 0x66, 0x62, 0x62, 0x64, 0x6c, 0x66, 0x62, 0x62, 0x66, 0x6c, 0x00, 0x00, 0x00};
    case 0x0152: // Œ
        return {0x00, 0x00, 0x00, 0x3f, 0x68, 0xc8, 0xc8, 0xce, 0xc8, 0xc8, 0xc8, 0x68, 0x3f, 0x00, 0x00, 0x00};
    case 0x0153: // œ
        return {0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x69, 0xc9, 0xcf, 0xc8, 0xc8, 0x69, 0x36, 0x00, 0x00, 0x00};
    case 0x0131: // ı (dotless i)
        return {0x00, 0x00, 0x00, 0x00, 0x00, 0x38, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x7f, 0x00, 0x00, 0x00};
    case 0x2013: // –
        return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    case 0x2014: // —
        return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    case 0x2018:
    case 0x2019: // ‘ ’
        return ascii_glyph('\'');
    case 0x201c:
    case 0x201d: // “ ”
        return ascii_glyph('"');
    case 0x2022: // •
        return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x3c, 0x3c, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    case 0x2026: // …
        return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xdb, 0xdb, 0x00, 0x00, 0x00};
    case 0x20ac: // €
        return {0x00, 0x00, 0x00, 0x1e, 0x33, 0x60, 0x7c, 0x60, 0x7c, 0x60, 0x60, 0x33, 0x1e, 0x00, 0x00, 0x00};
    default:
        break;
    }

    // Any other Unicode code point (CJK, Kana, Hangul, Cyrillic, Greek, Emoji, etc.): render a distinct bordered hex
    // code-point tile rather than collapsing every non-ASCII character into '?'.
    return hex_box_glyph(cp);
}

void draw_glyph(DialogPixels& p, uint32_t x0, uint32_t y0, uint32_t cp, const uint8_t c[4]) {
    const Glyph g = glyph_for_codepoint(cp);
    for (uint32_t gy = 0; gy < 16; ++gy)
        for (uint32_t gx = 0; gx < 8; ++gx)
            if (g[gy] & (0x80 >> gx))
                fill(p, x0 + gx * kScale, y0 + gy * kScale, kScale, kScale, c);
}

// One line of UTF-8 text from x0, y0, at most `cells` code points: its last ones when longer.
void text(DialogPixels& p, uint32_t x0, uint32_t y0, const std::string& s, size_t cells, const uint8_t c[4]) {
    std::vector<uint32_t> cps = decode_utf8(s);
    const size_t start = cps.size() > cells ? cps.size() - cells : 0;
    for (size_t i = start; i < cps.size(); ++i)
        draw_glyph(p, x0 + uint32_t(i - start) * kCellW, y0, cps[i], c);
}

struct Staging {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool ensure(VkDeviceContext& ctx, Staging& s, VkDeviceSize bytes) {
    if (s.size >= bytes)
        return true;
    VkDevice dev = ctx.device();
    if (s.buffer) {
        vkDestroyBuffer(dev, s.buffer, nullptr);
        vkFreeMemory(dev, s.memory, nullptr);
        s = {};
    }
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (vkCreateBuffer(dev, &bi, nullptr, &s.buffer) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, s.buffer, &req);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(ctx.physical_device(), &mp);
    const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount && type == UINT32_MAX; ++i)
        if ((req.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
            type = i;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (type == UINT32_MAX || vkAllocateMemory(dev, &ai, nullptr, &s.memory) != VK_SUCCESS ||
        vkBindBufferMemory(dev, s.buffer, s.memory, 0) != VK_SUCCESS ||
        vkMapMemory(dev, s.memory, 0, VK_WHOLE_SIZE, 0, &s.mapped) != VK_SUCCESS) {
        if (s.memory)
            vkFreeMemory(dev, s.memory, nullptr);
        vkDestroyBuffer(dev, s.buffer, nullptr);
        s = {};
        return false;
    }
    s.size = bytes;
    return true;
}

} // namespace

DialogPixels rasterise_text_entry(const TextEntryDialog& d, uint32_t width, uint32_t height) {
    DialogPixels p;
    const uint32_t cells = 48; // the box's width in characters
    p.w = std::min(width > 2 * 16 ? width - 2 * 16 : 0u, cells * kCellW + 2 * kPad);
    p.h = 3 * kCellH + 2 * kPad + 2 * 12;
    if (p.w < 10 * kCellW + 2 * kPad || p.h + 32 > height)
        return {};
    const size_t fit = (p.w - 2 * kPad) / kCellW;
    p.x = (width - p.w) / 2;
    p.y = (height - p.h) / 2;
    p.rgba.resize(size_t(p.w) * p.h * 4);
    fill(p, 0, 0, p.w, p.h, kEdge);
    fill(p, 2, 2, p.w - 4, p.h - 4, kBox);
    text(p, kPad, kPad, d.title, fit, kInk);
    text(p, kPad, kPad + kCellH + 12, d.description, fit, kDim);
    const uint32_t ty = kPad + 2 * (kCellH + 12);
    fill(p, kPad - 6, ty - 4, p.w - 2 * kPad + 12, kCellH + 8, kEdge); // the field
    fill(p, kPad - 4, ty - 2, p.w - 2 * kPad + 8, kCellH + 4, kBox);

    // Committed text followed by any live IME preedit (rendered distinctly and underlined until committed).
    const std::vector<uint32_t> committed = decode_utf8(d.text);
    const std::vector<uint32_t> preedit = decode_utf8(d.preedit);
    const size_t total = committed.size() + preedit.size();
    const size_t visible_cap = fit - 1;
    const size_t scroll = total > visible_cap ? total - visible_cap : 0;

    for (size_t idx = scroll; idx < total; ++idx) {
        const uint32_t cx = kPad + uint32_t(idx - scroll) * kCellW;
        if (idx < committed.size()) {
            draw_glyph(p, cx, ty, committed[idx], kInk);
        } else {
            const size_t pi = idx - committed.size();
            const bool in_clause = d.preedit_length > 0 && int32_t(pi) >= d.preedit_start &&
                                   int32_t(pi) < d.preedit_start + d.preedit_length;
            const uint8_t* col = in_clause ? kPreeditClause : kPreedit;
            draw_glyph(p, cx, ty, preedit[pi], col);
            // Distinct underline across every IME preedit cell (thicker on the active composition clause).
            fill(p, cx, ty + kCellH - (in_clause ? 3u : 2u), kCellW, in_clause ? 3u : 2u, col);
        }
    }

    size_t caret_pos = total;
    if (!preedit.empty() && d.preedit_start >= 0 && size_t(d.preedit_start) <= preedit.size())
        caret_pos = committed.size() + size_t(d.preedit_start);
    const size_t caret_cell = caret_pos > scroll ? std::min(caret_pos - scroll, visible_cap) : 0;
    fill(p, kPad + uint32_t(caret_cell) * kCellW, ty + 2, 3, kCellH - 4, kInk); // the caret
    return p;
}

namespace {

float srgb_u8_to_linear(uint8_t c) noexcept {
    const float s = float(c) * (1.0f / 255.0f);
    return (s <= 0.04045f) ? (s / 12.92f) : std::pow((s + 0.055f) / 1.055f, 2.4f);
}

// SMPTE ST.2084 PQ OETF: normalized linear luminance Y in [0, 1] (1.0 == 10,000 nits) -> PQ code in [0, 1].
float linear_to_pq(float y) noexcept {
    const float v = std::clamp(y, 0.0f, 1.0f);
    constexpr float kM1 = 2610.0f / 16384.0f;
    constexpr float kM2 = (2523.0f / 4096.0f) * 128.0f;
    constexpr float kC1 = 3424.0f / 4096.0f;
    constexpr float kC2 = (2413.0f / 4096.0f) * 32.0f;
    constexpr float kC3 = (2392.0f / 4096.0f) * 32.0f;
    const float ym1 = std::pow(v, kM1);
    return std::pow((kC1 + kC2 * ym1) / (1.0f + kC3 * ym1), kM2);
}

uint16_t float32_to_f16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = bits & 0x7FFFFFu;
    if (exp <= 0)
        return uint16_t(sign);
    if (exp >= 31)
        return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (frac >> 13));
}

// `p` copied into `target` at (p.x, p.y) through `staging[slot]` (one per output ring slot, its previous use finished).
constexpr uint32_t kOverlayStagingSlots = VkDeviceContext::kMaxPresentRingSlots;

void upload(VkDeviceContext& ctx, VkCommandBuffer cmd, VkImage target, VkFormat format, uint32_t slot, DialogPixels p,
            Staging (&staging)[kOverlayStagingSlots], std::mutex& mu, const char* what) {
    const bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
    const bool rgba = format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB;
    const bool pq10_abgr = format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    const bool pq10_argb = format == VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    const bool f16_rgba = format == VK_FORMAT_R16G16B16A16_SFLOAT;
    if (!bgra && !rgba && !pq10_abgr && !pq10_argb && !f16_rgba) {
        static bool told = false;
        if (!told)
            DIAG(gpu_degraded, "type=overlay_format_unsupported what=%s vk_format=%d", what, int(format));
        told = true;
        return;
    }
    if (p.rgba.empty() || slot >= kOverlayStagingSlots)
        return;
    const size_t pixels = size_t(p.w) * p.h;
    const size_t upload_bytes = f16_rgba ? (pixels * 8) : (pixels * 4);
    std::lock_guard lk(mu);
    Staging& s = staging[slot];
    if (!ensure(ctx, s, upload_bytes))
        return;
    if (bgra || rgba) {
        if (bgra)
            for (size_t i = 0; i < p.rgba.size(); i += 4)
                std::swap(p.rgba[i], p.rgba[i + 2]);
        std::memcpy(s.mapped, p.rgba.data(), p.rgba.size());
    } else if (pq10_abgr || pq10_argb) {
        // Convert 8-bit sRGB overlay pixels -> linear Rec.709 -> linear Rec.2020 -> paper-white-scaled ST.2084 PQ
        // 10-bit.
        const float paper_white = ctx.display_hdr_state().paper_white_nits;
        const float scale = std::clamp(paper_white, 80.0f, 500.0f) / 10000.0f;
        auto* dst = static_cast<uint32_t*>(s.mapped);
        for (size_t i = 0; i < pixels; ++i) {
            const float r709 = srgb_u8_to_linear(p.rgba[i * 4 + 0]);
            const float g709 = srgb_u8_to_linear(p.rgba[i * 4 + 1]);
            const float b709 = srgb_u8_to_linear(p.rgba[i * 4 + 2]);
            const float r2020 = 0.6274040f * r709 + 0.3292820f * g709 + 0.0433136f * b709;
            const float g2020 = 0.0690970f * r709 + 0.9195400f * g709 + 0.0113612f * b709;
            const float b2020 = 0.0163916f * r709 + 0.0880132f * g709 + 0.8955950f * b709;
            const uint32_t rq = uint32_t(std::lround(linear_to_pq(r2020 * scale) * 1023.0f)) & 0x3FFu;
            const uint32_t gq = uint32_t(std::lround(linear_to_pq(g2020 * scale) * 1023.0f)) & 0x3FFu;
            const uint32_t bq = uint32_t(std::lround(linear_to_pq(b2020 * scale) * 1023.0f)) & 0x3FFu;
            const uint32_t aq = (p.rgba[i * 4 + 3] >= 128u) ? 3u : 0u;
            dst[i] =
                pq10_abgr ? (rq | (gq << 10) | (bq << 20) | (aq << 30)) : (bq | (gq << 10) | (rq << 20) | (aq << 30));
        }
    } else {
        // Linear scRGB float16 (1.0 = 80 nits; scale by paper_white / 80).
        const float scrgb_scale = std::clamp(ctx.display_hdr_state().paper_white_nits, 80.0f, 500.0f) / 80.0f;
        auto* dst = static_cast<uint16_t*>(s.mapped);
        for (size_t i = 0; i < pixels; ++i) {
            dst[i * 4 + 0] = float32_to_f16(srgb_u8_to_linear(p.rgba[i * 4 + 0]) * scrgb_scale);
            dst[i * 4 + 1] = float32_to_f16(srgb_u8_to_linear(p.rgba[i * 4 + 1]) * scrgb_scale);
            dst[i * 4 + 2] = float32_to_f16(srgb_u8_to_linear(p.rgba[i * 4 + 2]) * scrgb_scale);
            dst[i * 4 + 3] = float32_to_f16(float(p.rgba[i * 4 + 3]) * (1.0f / 255.0f));
        }
    }
    // After the earlier transfer writes to the same image (the blit, a drawing before this one): transfer to transfer.
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {int32_t(p.x), int32_t(p.y), 0};
    region.imageExtent = {p.w, p.h, 1};
    vkCmdCopyBufferToImage(cmd, s.buffer, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}

} // namespace

void draw_text_entry(VkDeviceContext& ctx, VkCommandBuffer cmd, VkImage target, VkFormat format, uint32_t width,
                     uint32_t height, uint32_t slot, const TextEntryDialog& dialog) {
    static std::mutex mu;
    static Staging staging[kOverlayStagingSlots];
    upload(ctx, cmd, target, format, slot, rasterise_text_entry(dialog, width, height), staging, mu, "text entry");
}

} // namespace host::gfx
